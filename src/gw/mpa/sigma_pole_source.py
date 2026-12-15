"""MPA pole sources, host/disk spill sub-tiling, validation, and census helpers (L1 leaf)."""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common.collectives import device_put_process_local_cached
from gw.ppm_accumulators import _run_priced
from gw.sigma_box_plan import pole_edge_selectors

from .poles import DiskPoleSource
from .sigma_windows import _stats_all_poles, summarize_sigma_poles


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


def _resolve_spill_scratch_dir(*objs) -> str | None:
    """Resolve explicit scratch directory from one or more QDiskSpill / DiskPoleStore objects."""
    for obj in objs:
        if obj is None:
            continue
        sdir = (
            getattr(obj, "scratch_dir", None)
            or getattr(obj, "_scratch_dir", None)
            or getattr(getattr(obj, "_scratch", None), "scratch_dir", None)
            or getattr(getattr(obj, "_scratch", None), "_scratch_dir", None)
        )
        if sdir:
            return str(sdir)
        p = getattr(obj, "path", None)
        if p:
            return os.path.dirname(os.path.abspath(os.fspath(p)))
    return None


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
        """Pack a 1-pole ``QHostSpill`` ``host_pole_source`` 1-q at a time into packed ``QHostSpill``s.

        Avoids materializing full ``(1, Q, mu, mu)`` on GPU during ``_pack_pole_fields`` (SF-A).
        """
        from common.collectives import (
            allocate_q_disk_spill,
            allocate_q_host_spill,
            is_disk_spill,
            is_q_spill,
            release_host_spill,
            release_q_slice,
            slice_host_spill,
            write_q_host_slice,
        )

        inst = cls.__new__(cls)
        inst.mesh_xy = mesh_xy
        sh_4d = NamedSharding(mesh_xy, P(None, None, "x", "y"))
        sh_3d = NamedSharding(mesh_xy, P(None, "x", "y"))
        mu_can = int(mu_basis.n_canonical)
        n_pk = int(mu_basis.n_packed)

        if getattr(host_pole_source, "disk_backed", False):
            # P1-1: never materialize full host QHostSpills or drop poles p >= 1 on DiskPoleSource!
            return host_pole_source.pack_to_disk(mu_basis, consume=bool(consume))

        def _pack_1q_spill(spill, *, is_omega: bool):
            if spill is None:
                return None, None
            if not is_q_spill(spill):
                return None, spill
            nq = int(spill.shape[0])
            dt = np.dtype(spill.dtype)
            should_pack = (not is_omega) or (len(spill.shape) >= 3 and tuple(int(v) for v in spill.shape[-2:]) == (mu_can, mu_can))
            out_shape = (nq, n_pk, n_pk) if should_pack else tuple(int(v) for v in spill.shape)
            out_sh = sh_3d if should_pack else spill.sharding
            if is_disk_spill(spill):
                out_spill = allocate_q_disk_spill(
                    out_shape, dt, out_sh,
                    scratch_dir=_resolve_spill_scratch_dir(spill, host_pole_source),
                    tag=("mpa_om_pack" if is_omega else "mpa_b_pack"),
                )
            else:
                out_spill = allocate_q_host_spill(out_shape, dt, out_sh)
            try:
                for q in range(nq):
                    sl = slice_host_spill(spill, q, q + 1)
                    packed_q = None
                    try:
                        packed_q = mu_basis.pack_operator(sl, consume=True) if should_pack else sl
                        write_q_host_slice(out_spill, q, packed_q, delete=True)
                    finally:
                        for _a in (packed_q, sl):
                            if isinstance(_a, jax.Array) and not _a.is_deleted():
                                _a.delete()
                    if consume:
                        release_q_slice(spill, q, q + 1)
                if is_disk_spill(out_spill):
                    out_spill.flush(agree=True)
                if consume and is_disk_spill(spill):
                    release_host_spill(spill)
            except BaseException:
                release_host_spill(out_spill)
                raise
            return (sh_4d, [out_spill]), None

        inst._om_spills, inst._om_passthrough = _pack_1q_spill(host_pole_source.Omega, is_omega=True)
        inst._b_spills, inst._b_passthrough = _pack_1q_spill(host_pole_source.B, is_omega=False)
        inst._d_spills, inst._d_passthrough = _pack_1q_spill(host_pole_source.B_odd, is_omega=False)
        return inst

    def _spill_field(self, arr, *, delete: bool):
        if arr is None or int(arr.ndim) != 4:
            return None, arr
        from common.collectives import (
            QHostSpill,
            allocate_q_host_spill,
            write_q_host_slice,
        )

        n_p, n_q, n_mu, n_nu = (int(s) for s in arr.shape)
        sh_4d = arr.sharding
        sh_3d = NamedSharding(self.mesh_xy, P(None, "x", "y"))
        dt = np.dtype(arr.dtype)
        shards = arr.addressable_shards
        slice_1pq = _slice_1pq_4d_program()
        spills: list[QHostSpill] = []
        for p in range(n_p):
            spill = allocate_q_host_spill((n_q, n_mu, n_nu), dt, sh_3d)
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
                    write_q_host_slice(spill, q, pq_arr, delete=True)
                finally:
                    if isinstance(pq_arr, jax.Array) and not pq_arr.is_deleted():
                        pq_arr.delete()
                    for sub in local_subs:
                        if isinstance(sub, jax.Array) and not sub.is_deleted():
                            sub.delete()
            spills.append(spill)
        if delete and not arr.is_deleted():
            arr.delete()
        return (sh_4d, spills), None

    def _read_field(self, bundle, passthrough, rs: int, S_mu: int, cs: int, S_nu: int, *,
                    consume: bool):
        if bundle is None:
            return passthrough
        sh_4d, spills = bundle
        if len(spills) == 1:
            return _q_host_spill_subtile_2d(
                spills[0], rs, S_mu, cs, S_nu, sh_4d, consume=bool(consume))
        parts = []
        try:
            for sp in spills:
                parts.append(
                    _q_host_spill_subtile_2d(
                        sp, rs, S_mu, cs, S_nu, sh_4d, consume=bool(consume))
                )
            return _concat_p_axis_4d_program(self.mesh_xy)(tuple(parts))
        finally:
            for pt in parts:
                if isinstance(pt, jax.Array) and not pt.is_deleted():
                    pt.delete()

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
        from common import collectives as _coll
        for attr in ("_om_spills", "_b_spills", "_d_spills"):
            bundle = getattr(self, attr, None)
            if bundle is not None:
                for sp in bundle[1]:
                    _coll.release_host_spill(sp)
            setattr(self, attr, None)


def _q_host_spill_row_slab(
    spill,
    slab_start: int,
    slab_rows: int,
    sharding_4d,
    *,
    consume: bool = False,
) -> jax.Array:
    """Stream local rows ``[slab_start, slab_start + slab_rows)`` from a 3D QHostSpill into 4D."""
    from common.collectives import stream_q_host_row_slab_4d

    return stream_q_host_row_slab_4d(
        spill, slab_start, slab_rows, sharding_4d, consume=bool(consume))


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
    """Stream local 2D sub-tile ``[rs:rs+S_mu, cs:cs+S_nu]`` from a 3D QHostSpill into 4D."""
    from common.collectives import stream_q_host_subtile_4d

    return stream_q_host_subtile_4d(
        spill, rs, S_mu, cs, S_nu, sharding_4d, consume=bool(consume))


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
        from file_io.mpa_store import refuse_bad_pole_fields
        from runtime.padding import padded_mu_extent

        self.host_staged = bool(host_staged)
        self.owns_disk_spills = False
        self.mesh_xy = mesh_xy
        self.already_packed = bool(already_packed)
        n_mu = int(axis.logical if n_mu_logical is None else n_mu_logical)
        sharding_4d = NamedSharding(mesh_xy, P(None, None, "x", "y"))
        self._sharding_4d = sharding_4d

        if self.host_staged:
            if not (_coll.is_q_spill(Omega_p) and _coll.is_q_spill(B_p)):
                raise TypeError(
                    "MemoryPoleSource(host_staged=True) requires QSpillBase (QHostSpill/QDiskSpill) inputs for Omega/B"
                )
            if B_odd_p is not None and not _coll.is_q_spill(B_odd_p):
                raise TypeError(
                    "MemoryPoleSource(host_staged=True) requires QSpillBase or None for B_odd"
                )
            raw_shape = tuple(int(n) for n in Omega_p.shape)
            if len(raw_shape) != 3 or tuple(int(n) for n in B_p.shape) != raw_shape or (
                    B_odd_p is not None and tuple(int(n) for n in B_odd_p.shape) != raw_shape):
                raise ValueError(
                    "MemoryPoleSource(host_staged=True): Omega/B/B_odd QSpills must share "
                    f"one (n_q, mu, nu) shape; got {raw_shape}, {tuple(B_p.shape)}, "
                    f"{None if B_odd_p is None else tuple(B_odd_p.shape)}"
                )
            shape = (1, *raw_shape)
            sharding_3d = NamedSharding(mesh_xy, P(None, "x", "y"))
            if self.already_packed and active_mask is not None:
                mask_np = np.asarray(active_mask, dtype=bool)
                if mask_np.ndim != 1 or shape[2:] != (mask_np.size, mask_np.size):
                    raise ValueError(
                        f"MemoryPoleSource: packed mu extent {shape[2:]} does not match "
                        f"active_mask length {mask_np.size}"
                    )
                if int(np.count_nonzero(mask_np)) != n_mu:
                    raise ValueError(
                        f"MemoryPoleSource: active_mask has {int(np.count_nonzero(mask_np))} "
                        f"active slots; expected n_mu = {n_mu}"
                    )
                mask_1d = mask_np
            else:
                n_pad = int(padded_mu_extent(n_mu, mesh_xy) if axis is None else axis.carrier)
                if shape[2:] != (n_pad, n_pad):
                    raise ValueError(
                        f"MemoryPoleSource: mu extent {shape[2:]} is not the store's "
                        f"read extent ({n_pad}, {n_pad}) for n_mu = {n_mu}"
                    )
                mask_1d = np.arange(n_pad) < n_mu

            nq_tot = raw_shape[0]
            def _alloc_pole_dst(src, tag: str):
                if _coll.is_disk_spill(src):
                    return _coll.allocate_q_disk_spill(
                        raw_shape, src.dtype, sharding_3d,
                        scratch_dir=_resolve_spill_scratch_dir(src, Omega_p, B_p, B_odd_p),
                        tag=tag,
                    )
                return _coll.allocate_q_host_spill(raw_shape, src.dtype, sharding_3d)

            _owned_dsts: list = []
            om_dst = b_dst = d_dst = None
            try:
                if consume and not isinstance(Omega_p, _coll.QDiskSpillRowView) and not isinstance(B_p, _coll.QDiskSpillRowView) and (
                    B_odd_p is None or not isinstance(B_odd_p, _coll.QDiskSpillRowView)
                ):
                    om_dst, b_dst, d_dst = Omega_p, B_p, B_odd_p
                else:
                    om_dst = _alloc_pole_dst(Omega_p, "pole_om")
                    _owned_dsts.append(om_dst)
                    b_dst = _alloc_pole_dst(B_p, "pole_b")
                    _owned_dsts.append(b_dst)
                    if B_odd_p is not None:
                        d_dst = _alloc_pole_dst(B_odd_p, "pole_bodd")
                        _owned_dsts.append(d_dst)

                _sharding_cpu_ok = (
                    Omega_p.sharding == sharding_3d
                    and B_p.sharding == sharding_3d
                    and (B_odd_p is None or B_odd_p.sharding == sharding_3d)
                    and set(mesh_xy.axis_names) == {"x", "y"}
                    and (int(mesh_xy.devices.size) == int(jax.device_count())
                         or _coll.process_count() <= 1)
                )
                _can_cpu_mask = (
                    _sharding_cpu_ok
                    and _coll.is_ram_q_host_spill(Omega_p)
                    and _coll.is_ram_q_host_spill(B_p)
                    and (B_odd_p is None or _coll.is_ram_q_host_spill(B_odd_p))
                )
                _can_cpu_disk_mask = (
                    _sharding_cpu_ok
                    and (not _can_cpu_mask)
                    and _coll.is_q_spill(Omega_p)
                    and _coll.is_q_spill(B_p)
                    and (B_odd_p is None or _coll.is_q_spill(B_odd_p))
                )
                if _can_cpu_mask:
                    idx_map = sharding_3d.addressable_devices_indices_map(raw_shape)
                    dev_masks = {}
                    for dev, slices in idx_map.items():
                        rm = mask_1d[slices[1]]
                        cm = mask_1d[slices[2]]
                        dev_masks[dev] = (rm, cm, bool(np.all(rm)), bool(np.all(cm)))

                    def _prepare_host_buf(buf, rm, cm, all_r, all_c, in_place: bool):
                        arr = np.asarray(buf)
                        if in_place:
                            if (all_r and all_c) or arr.flags.writeable:
                                return arr
                            # Read-only input with padding: check in threaded 16 MiB chunks so
                            # GPU-zeroed poles take 0 copies and 0 single-threaded host scans.
                            loc_r = int(arr.shape[1])
                            loc_c = int(arr.shape[2])
                            step_r = max(1, (16 << 20) // max(1, loc_c * int(arr.dtype.itemsize)))
                            chk_tasks = [
                                (arr[:, r0:min(loc_r, r0 + step_r), :],
                                 rm[r0:min(loc_r, r0 + step_r)], cm, all_r, all_c)
                                for r0 in range(0, loc_r, step_r)
                            ]
                            nw_chk = _cpu_pool_workers(len(chk_tasks), int(arr.nbytes))
                            if nw_chk > 1:
                                with ThreadPoolExecutor(max_workers=nw_chk) as pool:
                                    dirty = any(pool.map(lambda t: _pad_chunk_has_nonzero(*t), chk_tasks))
                            else:
                                dirty = any(_pad_chunk_has_nonzero(*t) for t in chk_tasks)
                            if not dirty:
                                return arr
                        out_arr = np.empty(arr.shape, dtype=arr.dtype, order="C")
                        _coll._parallel_copy_2d(out_arr, arr)
                        return out_arr

                    _CPU_CHUNK_BYTES = 16 * 1024 * 1024
                    local_counts = np.zeros((nq_tot, 2), dtype=np.int64)
                    val_tasks: list[tuple] = []
                    total_scan_bytes = 0
                    for q in range(nq_tot):
                        om_slot = _coll.q_host_spill_slot(Omega_p, q)
                        b_slot = _coll.q_host_spill_slot(B_p, q)
                        d_slot = None if B_odd_p is None else _coll.q_host_spill_slot(B_odd_p, q)
                        if om_slot is None or b_slot is None or (B_odd_p is not None and d_slot is None):
                            raise RuntimeError(
                                f"QHostSpill slot q={q} is unallocated or was already released"
                            )
                        if not consume:
                            _coll.init_q_host_spill_slot(om_dst, q)
                            _coll.init_q_host_spill_slot(b_dst, q)
                            if d_dst is not None:
                                _coll.init_q_host_spill_slot(d_dst, q)
                        for dev, om_buf in om_slot.items():
                            rm, cm, all_r, all_c = dev_masks[dev]
                            om_arr = _prepare_host_buf(om_buf, rm, cm, all_r, all_c, bool(consume))
                            b_arr = _prepare_host_buf(b_slot[dev], rm, cm, all_r, all_c, bool(consume))
                            d_arr = (
                                None if d_slot is None else
                                _prepare_host_buf(d_slot[dev], rm, cm, all_r, all_c, bool(consume))
                            )
                            _coll.set_q_host_spill_shard(om_dst, q, dev, om_arr)
                            _coll.set_q_host_spill_shard(b_dst, q, dev, b_arr)
                            if d_dst is not None and d_arr is not None:
                                _coll.set_q_host_spill_shard(d_dst, q, dev, d_arr)

                            local_rows = int(om_arr.shape[1])
                            local_cols = int(om_arr.shape[2])
                            chunk_rows = max(1, _CPU_CHUNK_BYTES // max(1, local_cols * 16))
                            total_scan_bytes += (
                                int(om_arr.nbytes) + int(b_arr.nbytes)
                                + (0 if d_arr is None else int(d_arr.nbytes))
                            )
                            need_zero = (
                                (not all_r or not all_c)
                                and (
                                    om_arr.flags.writeable
                                    or b_arr.flags.writeable
                                    or (d_arr is not None and d_arr.flags.writeable)
                                )
                            )
                            for r0 in range(0, local_rows, chunk_rows):
                                r1 = min(local_rows, r0 + chunk_rows)
                                val_tasks.append((
                                    q,
                                    om_arr[:, r0:r1, :],
                                    b_arr[:, r0:r1, :],
                                    None if d_arr is None else d_arr[:, r0:r1, :],
                                    rm[r0:r1],
                                    cm,
                                    True if not need_zero else all_r,
                                    True if not need_zero else all_c,
                                ))
                    n_workers = _cpu_pool_workers(len(val_tasks), total_scan_bytes)
                    if n_workers > 1:
                        with ThreadPoolExecutor(max_workers=n_workers) as pool:
                            val_results = list(
                                pool.map(
                                    lambda t: _zero_and_validate_pole_chunk(
                                        t[1], t[2], t[3], t[4], t[5], t[6], t[7]
                                    ),
                                    val_tasks,
                                )
                            )
                    else:
                        val_results = [
                            _zero_and_validate_pole_chunk(
                                t[1], t[2], t[3], t[4], t[5], t[6], t[7]
                            )
                            for t in val_tasks
                        ]
                    for (q, *_), (nf_c, bc_c) in zip(val_tasks, val_results):
                        local_counts[q, 0] += nf_c
                        local_counts[q, 1] += bc_c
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
                            n_nf = int(global_counts[q, 0])
                            n_bc = int(global_counts[q, 1])
                            if n_nf:
                                raise ValueError(
                                    f"{where} refuses {n_nf} non-finite pole/residue elements")
                            if n_bc:
                                raise ValueError(
                                    f"{where} refuses {n_bc} live poles with Re Omega <= 0 "
                                    "or Im Omega > 0")
                elif _can_cpu_disk_mask:
                    # Single-pass CPU disk-spill streaming via get_slot_host + 1-slot prefetch
                    # (0 GPU round-trips, O(1 slot) host RAM).
                    idx_map = sharding_3d.addressable_devices_indices_map(raw_shape)
                    dev_masks = {}
                    for dev, slices in idx_map.items():
                        rm = mask_1d[slices[1]]
                        cm = mask_1d[slices[2]]
                        dev_masks[dev] = (rm, cm, bool(np.all(rm)), bool(np.all(cm)))

                    _CPU_CHUNK_BYTES = 16 * 1024 * 1024
                    _disk_srcs = [
                        _s for _s in (Omega_p, B_p, B_odd_p)
                        if _s is not None and _coll.is_disk_spill(_s)
                    ]
                    for _s in _disk_srcs:
                        _s.flush(agree=True)
                    if nq_tot > 0:
                        for _s in _disk_srcs:
                            _s.prefetch(0)

                    def _slot_is_dirty(arr: np.ndarray, rm, cm, all_r: bool, all_c: bool) -> bool:
                        if all_r and all_c:
                            return False
                        loc_r = int(arr.shape[1])
                        loc_c = int(arr.shape[2])
                        step_r = max(1, _CPU_CHUNK_BYTES // max(1, loc_c * int(arr.dtype.itemsize)))
                        for r0 in range(0, loc_r, step_r):
                            if _pad_chunk_has_nonzero(arr[:, r0:min(loc_r, r0 + step_r), :],
                                                      rm[r0:min(loc_r, r0 + step_r)], cm, all_r, all_c):
                                return True
                        return False

                    local_counts = np.zeros((nq_tot, 2), dtype=np.int64)
                    om_inplace = (om_dst is Omega_p)
                    b_inplace = (b_dst is B_p)
                    d_inplace = (d_dst is B_odd_p)
                    om_is_disk = _coll.is_disk_spill(Omega_p)
                    b_is_disk = _coll.is_disk_spill(B_p)
                    d_is_disk = (B_odd_p is not None and _coll.is_disk_spill(B_odd_p))
                    om_dst_disk = _coll.is_disk_spill(om_dst)
                    b_dst_disk = _coll.is_disk_spill(b_dst)
                    d_dst_disk = (d_dst is not None and _coll.is_disk_spill(d_dst))

                    _sample_bytes = (
                        int(raw_shape[1]) * int(raw_shape[2]) * 16 * (3 if B_odd_p is not None else 2)
                        // max(1, int(mesh_xy.devices.size))
                    )
                    _n_slot_workers = _cpu_pool_workers(max(2, _sample_bytes // _CPU_CHUNK_BYTES), _sample_bytes)
                    _slot_pool = ThreadPoolExecutor(max_workers=_n_slot_workers) if _n_slot_workers > 1 else None
                    try:
                        for q in range(nq_tot):
                            om_slot = Omega_p.get_slot_host(q, agree=True) if om_is_disk else _coll.q_host_spill_slot(Omega_p, q)
                            b_slot = B_p.get_slot_host(q, agree=True) if b_is_disk else _coll.q_host_spill_slot(B_p, q)
                            d_slot = (
                                None if B_odd_p is None else
                                (B_odd_p.get_slot_host(q, agree=True) if d_is_disk else _coll.q_host_spill_slot(B_odd_p, q))
                            )
                            if om_slot is None or b_slot is None or (B_odd_p is not None and d_slot is None):
                                raise RuntimeError(f"QSpill slot q={q} is unallocated or was already released")
                            if q + 1 < nq_tot:
                                for _s in _disk_srcs:
                                    _s.prefetch(q + 1)

                            om_out_map: dict = {}
                            b_out_map: dict = {}
                            d_out_map: dict = {}
                            om_need_write = not om_inplace
                            b_need_write = not b_inplace
                            d_need_write = (d_dst is not None and not d_inplace)
                            if not om_inplace and not om_dst_disk:
                                _coll.init_q_host_spill_slot(om_dst, q)
                            if not b_inplace and not b_dst_disk:
                                _coll.init_q_host_spill_slot(b_dst, q)
                            if d_dst is not None and not d_inplace and not d_dst_disk:
                                _coll.init_q_host_spill_slot(d_dst, q)

                            q_tasks: list[tuple] = []
                            for dev, om_buf in om_slot.items():
                                rm, cm, all_r, all_c = dev_masks[dev]
                                om_arr = np.asarray(om_buf)
                                b_arr = np.asarray(b_slot[dev])
                                d_arr = None if d_slot is None else np.asarray(d_slot[dev])

                                if not om_is_disk and not (om_inplace and (all_r and all_c)):
                                    if (not om_inplace) or (not om_arr.flags.writeable and _slot_is_dirty(om_arr, rm, cm, all_r, all_c)):
                                        c_om = np.empty(om_arr.shape, dtype=om_arr.dtype, order="C")
                                        _coll._parallel_copy_2d(c_om, om_arr)
                                        om_arr = c_om
                                if not b_is_disk and not (b_inplace and (all_r and all_c)):
                                    if (not b_inplace) or (not b_arr.flags.writeable and _slot_is_dirty(b_arr, rm, cm, all_r, all_c)):
                                        c_b = np.empty(b_arr.shape, dtype=b_arr.dtype, order="C")
                                        _coll._parallel_copy_2d(c_b, b_arr)
                                        b_arr = c_b
                                if d_arr is not None and not d_is_disk and not (d_inplace and (all_r and all_c)):
                                    if (not d_inplace) or (not d_arr.flags.writeable and _slot_is_dirty(d_arr, rm, cm, all_r, all_c)):
                                        c_d = np.empty(d_arr.shape, dtype=d_arr.dtype, order="C")
                                        _coll._parallel_copy_2d(c_d, d_arr)
                                        d_arr = c_d

                                if om_inplace and om_dst_disk and not om_need_write and _slot_is_dirty(om_arr, rm, cm, all_r, all_c):
                                    om_need_write = True
                                if b_inplace and b_dst_disk and not b_need_write and _slot_is_dirty(b_arr, rm, cm, all_r, all_c):
                                    b_need_write = True
                                if d_arr is not None and d_inplace and d_dst_disk and not d_need_write and _slot_is_dirty(d_arr, rm, cm, all_r, all_c):
                                    d_need_write = True

                                om_out_map[dev] = om_arr
                                b_out_map[dev] = b_arr
                                if d_arr is not None:
                                    d_out_map[dev] = d_arr

                                local_rows = int(om_arr.shape[1])
                                local_cols = int(om_arr.shape[2])
                                chunk_rows = max(1, _CPU_CHUNK_BYTES // max(1, local_cols * 16))
                                need_zero = (
                                    (not all_r or not all_c)
                                    and (
                                        om_arr.flags.writeable
                                        or b_arr.flags.writeable
                                        or (d_arr is not None and d_arr.flags.writeable)
                                    )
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

                            if _slot_pool is not None and len(q_tasks) > 1:
                                q_res = list(_slot_pool.map(lambda t: _zero_and_validate_pole_chunk(*t), q_tasks))
                            else:
                                q_res = [_zero_and_validate_pole_chunk(*t) for t in q_tasks]
                            for nf_c, bc_c in q_res:
                                local_counts[q, 0] += nf_c
                                local_counts[q, 1] += bc_c

                            if om_dst_disk:
                                if om_need_write:
                                    om_dst.put_async(q, om_out_map)
                            else:
                                for dev, arr in om_out_map.items():
                                    _coll.set_q_host_spill_shard(om_dst, q, dev, arr)
                            if b_dst_disk:
                                if b_need_write:
                                    b_dst.put_async(q, b_out_map)
                            else:
                                for dev, arr in b_out_map.items():
                                    _coll.set_q_host_spill_shard(b_dst, q, dev, arr)
                            if d_dst is not None:
                                if d_dst_disk:
                                    if d_need_write:
                                        d_dst.put_async(q, d_out_map)
                                else:
                                    for dev, arr in d_out_map.items():
                                        _coll.set_q_host_spill_shard(d_dst, q, dev, arr)
                    finally:
                        if _slot_pool is not None:
                            _slot_pool.shutdown(wait=True)

                    for _dst in (om_dst, b_dst, d_dst):
                        if _dst is not None and _coll.is_disk_spill(_dst):
                            _dst.flush(agree=True)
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
                            n_nf = int(global_counts[q, 0])
                            n_bc = int(global_counts[q, 1])
                            if n_nf:
                                raise ValueError(
                                    f"{where} refuses {n_nf} non-finite pole/residue elements")
                            if n_bc:
                                raise ValueError(
                                    f"{where} refuses {n_bc} live poles with Re Omega <= 0 "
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
                    for q in range(nq_tot):
                        om_q = keep_fn(_coll.slice_host_spill(Omega_p, q, q + 1), *keep_extra)
                        b_q = keep_fn(_coll.slice_host_spill(B_p, q, q + 1), *keep_extra)
                        d_q = (
                            None if B_odd_p is None else
                            keep_fn(_coll.slice_host_spill(B_odd_p, q, q + 1), *keep_extra)
                        )
                        refuse_bad_pole_fields(
                            om_q[None], b_q[None], None if d_q is None else d_q[None],
                            where=f"MemoryPoleSource[host_staged, q={q}]",
                        )
                        _coll.write_q_host_slice(om_dst, q, om_q, delete=True)
                        _coll.write_q_host_slice(b_dst, q, b_q, delete=True)
                        if d_dst is not None and d_q is not None:
                            _coll.write_q_host_slice(d_dst, q, d_q, delete=True)
                    for _dst in (om_dst, b_dst, d_dst):
                        if _dst is not None and _coll.is_disk_spill(_dst):
                            _dst.flush(agree=True)
            except BaseException:
                for _od in _owned_dsts:
                    _coll.release_host_spill(_od)
                raise
            self.Omega = om_dst
            self.B = b_dst
            self.B_odd = d_dst
            _has_owned_disk = any(_coll.is_disk_spill(x) for x in _owned_dsts)
            self.owns_disk_spills = bool(owns_disk_spills) if owns_disk_spills is not None else _has_owned_disk
        else:
            shape = tuple(int(n) for n in Omega_p.shape)
            if len(shape) != 4 or tuple(B_p.shape) != shape or (
                    B_odd_p is not None and tuple(B_odd_p.shape) != shape):
                raise ValueError(
                    "MemoryPoleSource: Omega/B/B_odd must share one "
                    f"(n_p, n_q, mu, nu) shape; got {shape}, {tuple(B_p.shape)}, "
                    f"{None if B_odd_p is None else tuple(B_odd_p.shape)}")
            if self.already_packed and active_mask is not None:
                mask_np = np.asarray(active_mask, dtype=bool)
                if mask_np.ndim != 1 or shape[2:] != (mask_np.size, mask_np.size):
                    raise ValueError(
                        f"MemoryPoleSource: packed mu extent {shape[2:]} does not match "
                        f"active_mask length {mask_np.size}")
                if int(np.count_nonzero(mask_np)) != n_mu:
                    raise ValueError(
                        f"MemoryPoleSource: active_mask has {int(np.count_nonzero(mask_np))} "
                        f"active slots; expected n_mu = {n_mu}")
                mask_dev = device_put_process_local_cached(
                    mask_np, NamedSharding(mesh_xy, P()))
                keep_fn = _active_mu_fn(sharding_4d, consume)
                keep_extra = (mask_dev,)
            else:
                n_pad = int(padded_mu_extent(n_mu, mesh_xy) if axis is None else axis.carrier)
                if shape[2:] != (n_pad, n_pad):
                    raise ValueError(
                        f"MemoryPoleSource: mu extent {shape[2:]} is not the store's "
                        f"read extent ({n_pad}, {n_pad}) for n_mu = {n_mu}")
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

    def summarize_host_staged(self, branches, *, regularization_width_ry, edge_factor,
                              extra_edges=None):
        """Exact pole census over host-staged QHostSpill poles (0 B H2D on disjoint P(None,'x','y'))."""
        from common import collectives as _coll
        from .sigma_windows import _geometry

        if not self.host_staged:
            raise RuntimeError("summarize_host_staged called on resident MemoryPoleSource")
        nq = int(self.Omega.shape[0])
        _can_cpu_census = (
            _coll.is_q_spill(self.Omega)
            and _coll.is_q_spill(self.B)
            and (self.B_odd is None or _coll.is_q_spill(self.B_odd))
            and getattr(self.Omega.sharding, "mesh", None) == self.mesh_xy
            and getattr(self.Omega.sharding, "spec", None) == P(None, "x", "y")
            and self.B.sharding == self.Omega.sharding
            and (self.B_odd is None or self.B_odd.sharding == self.Omega.sharding)
            and set(self.mesh_xy.axis_names) == {"x", "y"}
            and (int(self.mesh_xy.devices.size) == int(jax.device_count())
                 or _coll.process_count() <= 1)
        )
        if _can_cpu_census:
            if self.B.shape != self.Omega.shape:
                raise ValueError("Omega_poles and B_poles must have identical shapes")
            _omega_max, _eta, _edges, selectors = _geometry(
                branches, regularization_width_ry, edge_factor)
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
            _CPU_CHUNK_BYTES = 16 * 1024 * 1024

            _om_disk = _coll.is_disk_spill(self.Omega)
            _b_disk = _coll.is_disk_spill(self.B)
            _d_disk = (self.B_odd is not None and _coll.is_disk_spill(self.B_odd))
            _any_disk = _om_disk or _b_disk or _d_disk
            if _any_disk:
                # Stream QDiskSpill 1 slot at a time via get_slot_host + 1-slot prefetch
                # (0 GPU round-trips, single disk pass, O(1 slot) host RAM).
                _disk_spills = [
                    _s for _s in (self.Omega, self.B, self.B_odd)
                    if _s is not None and _coll.is_disk_spill(_s)
                ]
                for _s in _disk_spills:
                    _s.flush(agree=True)
                if nq > 0:
                    for _s in _disk_spills:
                        _s.prefetch(0)
                _slot_bytes = (
                    int(self.Omega.shape[1]) * int(self.Omega.shape[2]) * 16
                    * (3 if self.B_odd is not None else 2)
                    // max(1, int(self.mesh_xy.devices.size))
                )
                n_workers = _cpu_pool_workers(max(2, _slot_bytes // _CPU_CHUNK_BYTES), _slot_bytes)
                _pool = ThreadPoolExecutor(max_workers=n_workers) if n_workers > 1 else None
                try:
                    for q in range(nq):
                        om_slot = self.Omega.get_slot_host(q, agree=True) if _om_disk else _coll.q_host_spill_slot(self.Omega, q)
                        b_slot = self.B.get_slot_host(q, agree=True) if _b_disk else _coll.q_host_spill_slot(self.B, q)
                        d_slot = (
                            None if self.B_odd is None else
                            (self.B_odd.get_slot_host(q, agree=True) if _d_disk else _coll.q_host_spill_slot(self.B_odd, q))
                        )
                        if om_slot is None or b_slot is None or (self.B_odd is not None and d_slot is None):
                            raise RuntimeError(
                                f"QSpill slot q={q} is unallocated or was already released"
                            )
                        if q + 1 < nq:
                            for _s in _disk_spills:
                                _s.prefetch(q + 1)
                        q_tasks: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
                        for dev, om_buf in om_slot.items():
                            om_arr = np.asarray(om_buf)
                            b_arr = np.asarray(b_slot[dev])
                            d_arr = None if d_slot is None else np.asarray(d_slot[dev])
                            local_rows = int(om_arr.shape[1])
                            local_cols = int(om_arr.shape[2])
                            chunk_rows = max(1, _CPU_CHUNK_BYTES // max(1, local_cols * 16))
                            for r0 in range(0, local_rows, chunk_rows):
                                r1 = min(local_rows, r0 + chunk_rows)
                                q_tasks.append((
                                    om_arr[:, r0:r1, :],
                                    b_arr[:, r0:r1, :],
                                    None if d_arr is None else d_arr[:, r0:r1, :],
                                ))
                        if _pool is not None and len(q_tasks) > 1:
                            q_results = list(_pool.map(
                                lambda t: _census_pole_chunk(t[0], t[1], t[2], sel_bounds, real_g_ok),
                                q_tasks,
                            ))
                        else:
                            q_results = [
                                _census_pole_chunk(t[0], t[1], t[2], sel_bounds, real_g_ok)
                                for t in q_tasks
                            ]
                        for (c_nf_om, c_nf_b, c_nf_d, c_nf_bres, c_n_bad,
                             c_has, c_amin, c_amax, c_gmin, c_gmax) in q_results:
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
                finally:
                    if _pool is not None:
                        _pool.shutdown(wait=True)
            else:
                census_tasks: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
                total_census_bytes = 0
                for q in range(nq):
                    om_slot = _coll.q_host_spill_slot(self.Omega, q)
                    b_slot = _coll.q_host_spill_slot(self.B, q)
                    d_slot = None if self.B_odd is None else _coll.q_host_spill_slot(self.B_odd, q)
                    if om_slot is None or b_slot is None or (self.B_odd is not None and d_slot is None):
                        raise RuntimeError(
                            f"QHostSpill slot q={q} is unallocated or was already released"
                        )
                    for dev, om_buf in om_slot.items():
                        om_arr = np.asarray(om_buf)
                        b_arr = np.asarray(b_slot[dev])
                        d_arr = None if d_slot is None else np.asarray(d_slot[dev])
                        local_rows = int(om_arr.shape[1])
                        local_cols = int(om_arr.shape[2])
                        chunk_rows = max(1, _CPU_CHUNK_BYTES // max(1, local_cols * 16))
                        total_census_bytes += (
                            int(om_arr.nbytes) + int(b_arr.nbytes)
                            + (0 if d_arr is None else int(d_arr.nbytes))
                        )
                        for r0 in range(0, local_rows, chunk_rows):
                            r1 = min(local_rows, r0 + chunk_rows)
                            census_tasks.append((
                                om_arr[:, r0:r1, :],
                                b_arr[:, r0:r1, :],
                                None if d_arr is None else d_arr[:, r0:r1, :],
                            ))
                n_workers = _cpu_pool_workers(len(census_tasks), total_census_bytes)
                if n_workers > 1:
                    with ThreadPoolExecutor(max_workers=n_workers) as pool:
                        census_results = list(pool.map(
                            lambda t: _census_pole_chunk(t[0], t[1], t[2], sel_bounds, real_g_ok),
                            census_tasks,
                        ))
                else:
                    census_results = [
                        _census_pole_chunk(t[0], t[1], t[2], sel_bounds, real_g_ok)
                        for t in census_tasks
                    ]
                for (c_nf_om, c_nf_b, c_nf_d, c_nf_bres, c_n_bad,
                     c_has, c_amin, c_amax, c_gmin, c_gmax) in census_results:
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

            # Fuse error counts (row 0) and per-selector bounds (rows 1..n_sel)
            # into ONE process all-gather.
            payload_local = np.empty((n_sel + 1, 5), dtype=np.float64)
            payload_local[0] = (nf_om, nf_b, nf_d, nf_bres, n_bad)
            if n_sel:
                payload_local[1:, 0] = has_sel.astype(np.float64)
                payload_local[1:, 1] = a_min
                payload_local[1:, 2] = a_max
                payload_local[1:, 3] = g_min
                payload_local[1:, 4] = g_max
            all_payload = _coll.all_gather_processes(payload_local)
            counts_glob = np.sum(all_payload[:, 0, :], axis=0, dtype=np.float64)
            bad_ds = []
            if int(counts_glob[0]):
                bad_ds.append("Omega_p")
            if int(counts_glob[1]):
                bad_ds.append("B_p")
            if self.B_odd is not None and int(counts_glob[2]):
                bad_ds.append("B_odd_p")
            if bad_ds:
                raise ValueError(
                    "MPA streamed pole slab contains non-finite payload before window "
                    f"planning/execution: pole_range=[0,1), datasets={bad_ds}"
                )
            if int(counts_glob[3]):
                raise ValueError(f"MPA fit contains {int(counts_glob[3])} nonfinite residues")
            if int(counts_glob[4]):
                raise ValueError(
                    f"MPA fit contains {int(counts_glob[4])} unsupported live poles with "
                    "Re Omega <= 0 or Im Omega > 0"
                )
            all_stats = all_payload[:, 1:, :]
            merged: dict = {}
            for s_idx, name in enumerate(sel_names):
                if not bool(np.any(all_stats[:, s_idx, 0] > 0.5)):
                    merged[name] = None
                else:
                    merged[name] = (
                        float(np.min(all_stats[:, s_idx, 1])),
                        float(np.max(all_stats[:, s_idx, 2])),
                        float(np.min(all_stats[:, s_idx, 3])),
                        float(np.max(all_stats[:, s_idx, 4])),
                    )
            return ((0, merged),)

        merged = {}
        for q in range(nq):
            om_q = _coll.slice_host_spill(self.Omega, q, q + 1)[None, ...]
            b_q = _coll.slice_host_spill(self.B, q, q + 1)[None, ...]
            d_q = (
                None if self.B_odd is None else
                _coll.slice_host_spill(self.B_odd, q, q + 1)[None, ...]
            )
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
            for arr in (om_q, b_q, d_q, b_res_q):
                if isinstance(arr, jax.Array) and not arr.is_deleted():
                    arr.delete()
        return ((0, merged),)

    def read_row_slab(self, slab_start: int, slab_rows: int, *, include_odd: bool = True,
                      consume: bool = False):
        """Stage one local-row slab ``[slab_start, slab_start + slab_rows)`` to devices."""
        if not self.host_staged:
            raise RuntimeError("read_row_slab called on resident MemoryPoleSource")
        if self.Omega is None or self.B is None:
            raise RuntimeError("MemoryPoleSource: host-staged poles were already released")
        om_s = None
        b_s = None
        d_s = None
        try:
            om_s = _q_host_spill_row_slab(
                self.Omega, slab_start, slab_rows, self._sharding_4d, consume=consume)
            b_s = _q_host_spill_row_slab(
                self.B, slab_start, slab_rows, self._sharding_4d, consume=consume)
            d_s = (
                _q_host_spill_row_slab(
                    self.B_odd, slab_start, slab_rows, self._sharding_4d, consume=consume)
                if (include_odd and self.B_odd is not None) else None
            )
            return om_s, b_s, d_s
        except BaseException:
            for arr in (d_s, b_s, om_s):
                if isinstance(arr, jax.Array) and not arr.is_deleted():
                    arr.delete()
            raise

    def read_subtile_2d(self, rs: int, S_mu: int, cs: int, S_nu: int, *,
                        include_odd: bool = True, consume: bool = False):
        """Stage one 2D sub-tile ``[rs:rs+S_mu, cs:cs+S_nu]`` from QHostSpill in ``<= 512 MiB`` strips."""
        if not self.host_staged:
            raise RuntimeError("read_subtile_2d called on resident MemoryPoleSource")
        if self.Omega is None or self.B is None:
            raise RuntimeError("MemoryPoleSource: host-staged poles were already released")
        om_s = None
        b_s = None
        d_s = None
        try:
            om_s = _q_host_spill_subtile_2d(
                self.Omega, rs, S_mu, cs, S_nu, self._sharding_4d, consume=consume)
            b_s = _q_host_spill_subtile_2d(
                self.B, rs, S_mu, cs, S_nu, self._sharding_4d, consume=consume)
            d_s = (
                _q_host_spill_subtile_2d(
                    self.B_odd, rs, S_mu, cs, S_nu, self._sharding_4d, consume=consume)
                if (include_odd and self.B_odd is not None) else None
            )
            return om_s, b_s, d_s
        except BaseException:
            for arr in (d_s, b_s, om_s):
                if isinstance(arr, jax.Array) and not arr.is_deleted():
                    arr.delete()
            raise

    def release(self):
        """Delete resident device or host-staged pole buffers once their final consumer finishes."""
        from common import collectives as _coll
        for name in ("Omega", "B", "B_odd"):
            _coll.release_host_spill(getattr(self, name, None))
            setattr(self, name, None)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return False

    def read(self, pole_slice=None, *, unfold=False, return_sharded=False,
             to_unit=None, include_odd=False, consume=False):
        from file_io.mpa_store import _pole_range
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


_POLE_SOURCE_TYPES = (MemoryPoleSource, DiskPoleSource)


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
