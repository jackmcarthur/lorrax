import os
import time
from typing import NamedTuple
from dataclasses import replace
from functools import lru_cache

import numpy as np
import jax
from lxkit import ordered_psum
import jax.numpy as jnp
import jax.experimental.multihost_utils  # noqa: F401  (sync_global_devices)
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common import Meta
from common.log import get_logger, message

log = get_logger(__name__)

from common import timing
from common.gamma_matrices import current_fit_terms
from common.collectives import (
    device_put_process_local as _device_put_process_local,
)
from runtime import debug_print_enabled

# Canonical boolean env grammar for this layer (same recognised token set
# as file_io._slab_io_ffi._env_flag and the one isdf.core imports, plus an
# announcement for anything outside it).
# See gw/gw_config.py's module comment and tools/lint/test_env_grammar.py for
# the drift gate.
from .gw_config import ZETA_RCOND_DEFAULT

from isdf.core import (
    c_q_from_psi_sm,
    factor_c_q,
    _resolve_solver_kind,
    zeta_factor_resident,
)


@lru_cache(maxsize=16)
def _add_pad_diagonal_program(mesh_xy, n: int):
    """Cached sharded pad-diagonal addition kernel (no global matrix gather)."""
    from jax import shard_map
    px, py = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])
    mu_loc, nu_loc = n // px, n // py

    def _local(c, pad_rows_full, inv_n):
        rows = jax.lax.axis_index('x') * mu_loc + jnp.arange(mu_loc)
        cols = jax.lax.axis_index('y') * nu_loc + jnp.arange(nu_loc)
        on_diag = rows[:, None] == cols[None, :]
        local_trace = jnp.sum(jnp.where(on_diag[None], c, 0), axis=(-2, -1))
        trace = ordered_psum(local_trace, ('x', 'y'))     # rank order, any placement (lxkit)
        scale = (trace.real * inv_n).astype(c.dtype)
        pad_here = jnp.take(pad_rows_full, rows)
        mask = (on_diag & pad_here[:, None]).astype(c.dtype)
        return c + scale[:, None, None] * mask[None]

    return jax.jit(shard_map(
        _local, mesh=mesh_xy, in_specs=(P(None, 'x', 'y'), P(), P()),
        out_specs=P(None, 'x', 'y'), check_vma=False))


@lru_cache(maxsize=8)
def _conj_donate_program(mesh_xy):
    """Cached donating complex conjugate on the G-sharded ψ(G) carrier."""
    g_spec = NamedSharding(mesh_xy, P(None, None, None, ('x', 'y')))
    return jax.jit(jnp.conj, out_shardings=g_spec, donate_argnums=0)


def add_pad_diagonal_sharded(C, active_mask, n_logical, *, mesh_xy):
    """``C + (tr C / n_logical) diag(~active_mask)`` with every operand a rank-local tile.

    ``C`` is ``(nq, n, n)`` at ``P(None, 'x', 'y')``.  Each rank sums the
    global-diagonal entries that fall inside its own ``(mu_X, nu_Y)`` tile
    (a tile touches the diagonal only where its row and column ranges
    overlap), ``psum`` gives ``tr C`` per q, and the pad diagonal is the
    same row-equals-column test masked by the pad rows of the tile.  The
    values equal the former replicated ``trace``/``diag`` expression; only
    the summation order of the trace differs (per-rank partials, then the
    mesh reduction).  No ``(n, n)`` or ``(nq, n, n)`` value is formed
    outside the rank's tile.
    """
    nq, n, n2 = (int(v) for v in C.shape)
    px, py = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])
    if n != n2 or n % px or n % py:
        raise ValueError(
            "add_pad_diagonal_sharded: C must be a square (nq, n, n) carrier "
            f"with n divisible by the mesh; got {tuple(C.shape)} on {px}x{py}")
    pad_host = ~np.asarray(active_mask, dtype=bool)
    if pad_host.shape != (n,):
        raise ValueError(
            f"add_pad_diagonal_sharded: active_mask has shape {pad_host.shape}, want ({n},)")
    rep = NamedSharding(mesh_xy, P())
    pad = _device_put_process_local(pad_host, rep)
    inv_n = _device_put_process_local(np.float64(1.0 / float(n_logical)), rep)
    return _add_pad_diagonal_program(mesh_xy, n)(C, pad, inv_n)


from common.gpu_utils import format_host_mem_line as _host_mem


class ZetaChannel(NamedTuple):
    """One ζ channel of a route-G fit: its vertex, factor and output."""
    vertex: int              # μ_L of γ̃^{μ_L}: 0 charge, 1..3 the currents
    L_q: object              # the whole-tile factor (B, C⁺ or LU)
    lu_piv: object           # the LU pivots ('lu' seam), else None
    solver_kind: str
    write: bool              # write ``zeta_q_G`` into ``output_file``
    output_file: str


def route_g_sample_operands(sphere_par, fft_grid, rows, lattice):
    """``(g3, x)``: the operands of the route-G centroid samples
    ``ψ_{nks}(r_μ) = Σ_G c e^{2πi(k+G)·x_μ}/√N`` (``isdf.zeta_mubatch``).

    ``sphere_par (n_par, ngk)`` is the flat FFT-box cell of each parent
    sphere slot (``≥ N_r`` on a pad slot), ``rows (n_μ, 3)`` integer rows on
    ``lattice``.  Returns ``g3 (n_par, ngk, 3) int32`` (pad slots 0) and
    ``x = rows / lattice`` ``(n_μ, 3)`` float64.  On the FFT box ``g3`` is the
    box residue of each G, exact at box cells (``x`` a multiple of ``1/N``);
    on any other lattice it is the signed Miller index.
    """
    from file_io.centroids import rows_to_frac
    fgv = np.asarray(fft_grid, dtype=np.int64).reshape(3)
    if tuple(int(v) for v in np.asarray(lattice).reshape(3)) == tuple(fgv.tolist()):
        flat = np.where(sphere_par < int(np.prod(fgv)), sphere_par, 0)
        g3 = np.stack([flat // (fgv[1] * fgv[2]), (flat // fgv[2]) % fgv[1],
                       flat % fgv[2]], axis=-1).astype(np.int32)
    else:
        from common.gvec_fft_box import box_cells_to_miller, refuse_nyquist_slots
        refuse_nyquist_slots(sphere_par, fgv, "route-G zeta fit")
        g3 = box_cells_to_miller(np.asarray(sphere_par), fgv)[0]
    return g3, rows_to_frac(rows, lattice)


def _resolve_nb_l_split(w_l: np.ndarray, *, equal_windows: bool, nb_p: int) -> int | None:
    """Return the split index ``nb_l_split`` when ``w_l[nb_l_split:] == 0`` for 2-phase Stage-0 scan."""
    if equal_windows:
        return None
    nz = np.flatnonzero(np.asarray(w_l) != 0.0)
    if nz.size == 0:
        return None
    end = int(nz[-1]) + 1
    return end if 0 < end < int(nb_p) else None


def resolve_zeta_q_sphere(
    wfn, sym, meta, centroid_indices, *,
    write_ibz_only: bool, zeta_cutoff_ry: float | None,
    transverse: bool = False, announce_fallback: bool = True,
):
    """Resolve stored q rows, q-fractions, and per-q ζ sphere tables (shared by Tiers 1–3)."""
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import bgw_integer_q_to_fractional
    from common.coulomb_sphere import compute_per_q_bare_coulomb_components
    from vcoul import CoulombGeometry

    kgrid = tuple(int(v) for v in meta.kgrid)
    nq = int(np.prod(kgrid))
    use_ibz = bool(write_ibz_only)
    if use_ibz and getattr(sym, 'q_irr_full_idx', None) is not None:
        from .qgrid_symmetry import resolve_qgrid_symmetry_tables
        _res = resolve_qgrid_symmetry_tables(
            sym=sym, centroid_indices=centroid_indices,
            lattice=meta.mu_basis.lattice, translations=wfn.translations,
            context=("bispinor transverse ζ̃_T IBZ write"
                     if transverse else "ζ̃ IBZ write"),
            announce_fallback=(announce_fallback and not transverse),
        )
        if not _res.use_ibz:
            if transverse:
                raise RuntimeError(
                    "Bispinor transverse zeta_T IBZ-write requested, but the "
                    f"transverse centroid set fails the orbit-closure check: {_res.reason}.  "
                    "Regenerate the transverse centroid file with "
                    "``centroid.kmeans_cli --density-mode current``.")
            use_ibz = False
    elif use_ibz:
        use_ibz = False

    if use_ibz:
        q_irr_full_idx = sym.q_irr_full_idx
        n_q_disk = int(q_irr_full_idx.shape[0])
        q_irr_frac = bgw_integer_q_to_fractional(sym.q_irr_kgrid_int, kgrid)
    else:
        q_irr_full_idx = None
        n_q_disk = nq
        q_irr_frac = bgw_integer_q_to_fractional(sym.kvecs_asints, kgrid)

    if zeta_cutoff_ry is None or int(meta.sys_dim) == 0:
        raise ValueError(
            "G-flat ζ writer requires a ζ sphere — pass zeta_cutoff_ry.")
    sphere_pkg = compute_per_q_bare_coulomb_components(
        fft_grid=meta.fft_grid, bvec=CoulombGeometry.from_wfn(wfn).bvec,
        q_irr_frac=q_irr_frac, vcoul_cutoff_ry=float(zeta_cutoff_ry),
        sys_dim=int(meta.sys_dim))
    return dict(
        write_ibz_only=use_ibz,
        q_irr_full_idx=q_irr_full_idx,
        n_q_disk=n_q_disk,
        q_irr_frac=q_irr_frac,
        sphere_idx_padded=sphere_pkg["sphere_idx_padded"],
        gvec_components=sphere_pkg["gvec_components_padded"],
        ngk_per_q=sphere_pkg["ngk_per_q"],
        ngkmax=int(sphere_pkg["ngkmax"]),
    )


def _finalize_zeta_files(
    *, channels, stores, zetas, mesh_xy, meta, Q: int, ngkmax: int,
    defer_zeta_write: bool, print_fn,
):
    """Write deferred or eager ``zeta_q_G`` datasets for every channel, one handle at a time."""
    for ch, store in zip(channels, stores):
        zeta_g = zetas[int(ch.vertex)]
        if ch.write:
            from file_io.slab_io import SlabIO
            t_w = time.perf_counter()
            with timing.section("zeta_fit.mubatch.write_zeta"):
                with SlabIO(ch.output_file, mode='a', mesh=mesh_xy) as zeta_io:
                    zeta_io.create_dataset(
                        'zeta_q_G', shape=(Q, int(meta.n_rmu), ngkmax),
                        dtype=np.complex128)
                    if not defer_zeta_write:
                        zeta_g.write_file(zeta_io, print_fn=print_fn)
                from common.collectives import barrier
                barrier("zeta_writes_complete", print_fn=print_fn)
            if defer_zeta_write:
                zeta_g.pending_file = {"complete": False, "provenance": None}
            else:
                from common.production_report import emit_file_written
                emit_file_written(
                    os.path.basename(ch.output_file),
                    os.path.abspath(ch.output_file),
                    elapsed_s=time.perf_counter() - t_w,
                    dims=f"n_q = {Q}, n_mu = {int(meta.n_rmu)}, n_gvec = {ngkmax}",
                )
            log.debug(f"  μ-batch ζ file (μ_L={ch.vertex}) prepared in "
                      f"{time.perf_counter() - t_w:.2f}s")
        log.debug(store.receipt())


def _fit_mubatch(
    *, wfn, meta, centroid_indices, mesh_xy, plan, parent_psi,
    band_range_full, bispinor, bispinor_lift, k_unfold_plan,
    weight_l_face, weight_r_face, channels, vertex_terms,
    distrib_la_batched_route, n_rmu_solve,
    q_irr_full_idx, q_neg_idx, q_frac, sphere_idx, ngk_per_q,
    mu_basis, gvec_components, scratch_dir, print_fn, defer_zeta_write=False,
    precompiled_route_g=None, precomputed_tables=None,
    precompile_n_keep=None, precompile_sym=None,
    precompile_v_host_spill: bool = False,
    charge_rank_text=None,
    release_host_psi: bool = True,
    precomputed_zstores: dict | None = None,
    psi_nmu_parent=None,
    stage_plan=None,
    room_bytes: int | None = None,
):
    """The μ-batch fit: Z^{μ_L}_q(G) of every channel by batches, C⁻¹ on the sphere.

    See docs/architecture/zeta_fit_mubatch.md.  ``plan`` is the planner's
    :class:`gw.gflat_memory_model.MuBatchPlan`; ``channels`` the
    :class:`ZetaChannel` list.  The channels share every stage of a batch but
    the k-convolution and the accumulate; each has its own Z store.  Writes
    ``zeta_q_G`` into each channel's file G tile by G tile, one file at a
    time, and returns ``({μ_L: ZetaG}, n_batches_run, n_batches)``.
    """
    from isdf import zeta_mubatch as zmb
    from common.wfn_transforms import psi_cylinder_tables
    from runtime.padding import mesh_divisor, padded_axis

    P_ = int(mesh_divisor(mesh_xy))
    nk = int(meta.nk_tot)
    ns = int(meta.nspinor)
    mu_pad = int(meta.n_rmu_padded)
    fft_grid = tuple(int(v) for v in meta.fft_grid)
    Q = int(sphere_idx.shape[0])
    ngkmax = int(sphere_idx.shape[1])
    kgrid = tuple(int(v) for v in meta.kgrid)
    vertices = tuple(int(ch.vertex) for ch in channels)

    if precomputed_zstores is not None:
        # Tier-3 single-read handoff: ZStore(s) were already accumulated across
        # the outer right-window passes during WFN streaming.
        stores = [precomputed_zstores[int(ch.vertex)] for ch in channels]
        zetas = {}
        for ch, store in zip(channels, stores):
            zetas[int(ch.vertex)] = zmb.ZetaG(
                store, mesh=mesh_xy, L_q=ch.L_q, lu_piv=ch.lu_piv,
                solver_kind=ch.solver_kind,
                batched_route=distrib_la_batched_route,
                n_rmu_solve=n_rmu_solve, n_rmu=int(meta.n_rmu), mu_basis=mu_basis,
                ngk_per_q=ngk_per_q, gvec_components=gvec_components,
                path=ch.output_file, print_fn=print_fn)
        _finalize_zeta_files(
            channels=channels, stores=stores, zetas=zetas,
            mesh_xy=mesh_xy, meta=meta, Q=Q, ngkmax=ngkmax,
            defer_zeta_write=defer_zeta_write, print_fn=print_fn)
        n_b = int(stores[0].n_batch) if stores else 0
        return zetas, n_b, n_b

    # The fit window's LOGICAL bands: band_range_full is the P-padded transport
    # range, whose tail past the user's last band is an exact-zero pad on the
    # faces (PsiGStore zeroes it the same way); route G reads the file, so it
    # stops at the logical edge and the pad weights are zero.
    b_lo = int(band_range_full[0])
    b_hi = min(int(band_range_full[1]),
               int(getattr(meta, "b_id_4_user", 0) or band_range_full[1]))
    nb = b_hi - b_lo
    from common.stage_plan import ensure_stage_plan as _ensure_stage_plan
    stage_plan = _ensure_stage_plan(
        "isdf.fit_mubatch", mesh_xy=mesh_xy, stage_plan=stage_plan, room_bytes=room_bytes,
    )
    rep = NamedSharding(mesh_xy, P())
    axis = int(np.argmax(fft_grid))
    q_sel_arr = (np.arange(nk, dtype=np.int32) if q_irr_full_idx is None
                 else np.asarray(q_irr_full_idx, dtype=np.int32))

    # ---- conj ψ(G) of the raw parents, G slots over the mesh -------------
    with timing.section("zeta_fit.mubatch.psi_G"):
        _pd = k_unfold_plan.sym.parent_k_domain
        if parent_psi is None:
            from common.psi_G_store import load_parent_psi_G
            _load_host = (getattr(plan, "source", "resident") in ("host", "host_passes"))
            parent_psi = load_parent_psi_G(
                wfn=wfn, mesh_xy=mesh_xy, meta=meta, band_range=(b_lo, b_hi),
                band_chunk=int(plan.band_chunk), centroid_indices=None,
                placement=("host" if _load_host else "device"),
                store_conj=_load_host,
                bispinor=bool(bispinor),
                bispinor_lift=(bispinor_lift if bispinor else None),
                k_domain=_pd, print_fn=print_fn,
                room_bytes=int(stage_plan.entry_room_bytes))
        _br = tuple(int(v) for v in parent_psi.band_range)
        if _br[0] != b_lo or _br[1] < b_hi:
            raise ValueError(
                f"_fit_mubatch: the ψ(G) store holds bands {_br}, the fit "
                f"window is {(b_lo, b_hi)}")
        use_host_psi = (getattr(parent_psi, "psi_G", None) is None)
        n_par, nb_p, ns_psi, ngk_c = parent_psi.global_shape(mesh_xy)
        ngk_l = ngk_c // P_
        host_tiles = None
        zero_small_spinors = False
        if use_host_psi:
            host_tiles = parent_psi.local_host_tiles(mesh_xy)
            if not getattr(parent_psi, "conjugated", False):
                if release_host_psi:
                    for _t in host_tiles.values():
                        np.conjugate(_t, out=_t)
                    parent_psi = parent_psi._replace(conjugated=True)
                else:
                    host_tiles = {xy: np.conjugate(_t) for xy, _t in host_tiles.items()}
            cbar = None
            from common.bispinor_init import LARGE_BLOCK_LIFT
            zero_small_spinors = bool(
                ns_psi == 4 and ns == 4 and vertices == (0,)
                and bispinor_lift == LARGE_BLOCK_LIFT)
        else:
            cbar = _conj_donate_program(mesh_xy)(parent_psi.psi_G)
        sphere_par = np.asarray(jax.device_get(parent_psi.sphere_index), dtype=np.int64)
        ngk_psi = ngk_c
        s_ax = padded_axis(ngk_c, P_, name="route-G ψ sphere slots")
        kv = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
        kin = np.rint(kv * np.asarray(kgrid)).astype(int) % np.asarray(kgrid)
        if not np.array_equal(np.ravel_multi_index(kin.T, kgrid), np.arange(nk)):
            raise ValueError("_fit_mubatch: the loader's full-BZ rows are not the "
                             "C-order k grid the k-convolution assumes")
        kpar = np.asarray(k_unfold_plan.k_parent_frac, dtype=np.float64)
        from common.wfn_layout import PSI_NMU_SPEC
        from common.bispinor_init import LARGE_BLOCK_LIFT
        from distrib_la import ensure_sharding as _ensure_sharding
        _on_grid = (tuple(int(v) for v in k_unfold_plan.lattice) == fft_grid)
        _zero_small_face = bool(
            ns == 4 and vertices == (0,) and bispinor_lift == LARGE_BLOCK_LIFT
        )
        _face_b0 = int(getattr(meta, "b_id_0", b_lo))
        if b_lo < _face_b0:
            raise ValueError(
                f"_fit_mubatch: fit band_range_full={band_range_full} starts before "
                f"parent face band origin meta.b_id_0={_face_b0}"
            )
        _band_offset = b_lo - _face_b0
        _use_psi_face = (
            psi_nmu_parent is not None
            and _band_offset >= 0
            and int(psi_nmu_parent.shape[0]) == n_par
            and int(psi_nmu_parent.shape[3]) == mu_pad
            and int(psi_nmu_parent.shape[1]) >= _band_offset + nb
            and int(psi_nmu_parent.shape[2]) >= ns
        )
        _face_is_packed = (getattr(meta, "mu_basis", None) is not None)
        if _use_psi_face:
            psi_nmu_parent = _ensure_sharding(
                psi_nmu_parent, NamedSharding(mesh_xy, PSI_NMU_SPEC))
            g3 = None
            x_cent = None
        else:
            g3, x_cent = route_g_sample_operands(
                sphere_par, fft_grid, centroid_indices, k_unfold_plan.lattice)
            g3 = _device_put_process_local(
                g3, NamedSharding(mesh_xy, P(None, ('x', 'y'), None)))
        pslot, phase, anti = zmb.typed_child_G_tables(
            k_unfold_plan, fft_grid=fft_grid, lattice=k_unfold_plan.lattice,
            sphere_par=sphere_par,
            gvec_child=np.asarray(wfn.gvecs(k="full_bz")),
            ngk_child=np.asarray(wfn.ngk_valid(k="full_bz")), k_child=kv)
        unf = tuple(_device_put_process_local(np.asarray(a), rep) for a in (
            np.asarray(k_unfold_plan.irr_idx, np.int32),
            np.asarray(k_unfold_plan.sym_idx, np.int32), anti,
            np.asarray(k_unfold_plan.spin_action_full, np.complex128), pslot, phase, kv))
        if precomputed_tables is not None:
            cyl, zt_pre = precomputed_tables
        else:
            cyl = psi_cylinder_tables(wfn.box_index(k="full_bz"), fft_grid, axis,
                                      ngkmax=int(wfn.ngkmax))
            zt_pre = None
    def _pad_band_weights(wf):
        arr = np.asarray(jax.device_get(wf))
        vals = arr[_band_offset:_band_offset + nb]
        if int(vals.shape[0]) != nb:
            raise ValueError(
                f"_fit_mubatch: band weights slice [{_band_offset}:{_band_offset + nb}) "
                f"has length {int(vals.shape[0])}, expected {nb} (face length {int(arr.shape[0])})"
            )
        return (vals if nb_p == nb else np.pad(vals, (0, nb_p - nb))), arr
    (w_l, _wl_face_host), (w_r, _wr_face_host) = (
        _pad_band_weights(weight_l_face), _pad_band_weights(weight_r_face)
    )
    if debug_print_enabled() and jax.process_index() == 0:
        log.debug(f"[mubatch_dbg] route G bands {b_lo}:{b_hi} (carrier {nb_p}) "
                 f"w_l={w_l.real.tolist()} w_r={w_r.real.tolist()} "
                 f"face weights {_wl_face_host.tolist()} / "
                 f"{_wr_face_host.tolist()}")

    # ---- the named pads shared by kernel, store and finalize --------------
    q_axis = padded_axis(Q, P_, name="μ-batch stored q rows")
    g_axis = padded_axis(ngkmax, int(plan.g_tile), name="μ-batch ζ-sphere G tiles")
    zt = (zt_pre if zt_pre is not None
          else zmb.zeta_plane_tables(gvec_components, ngk_per_q, fft_grid, axis, g_axis))
    from gw.gflat_memory_model import (log_mubatch_plan, route_g_plane_chunk,
                                       zstore_layout, _ZSTORE_HOST_FRAC)
    plane_from_col = np.asarray(jax.device_get(cyl[2]))
    canon = np.asarray(k_unfold_plan.layout.axis.packed_to_canonical)
    ops = (_device_put_process_local(w_l, rep), _device_put_process_local(w_r, rep),
           _device_put_process_local(kpar, rep))
    rank_sh = NamedSharding(mesh_xy, P(('x', 'y')))
    tabs = (tuple(_device_put_process_local(np.asarray(a), rep) for a in cyl[:2]),
            tuple(_device_put_process_local(a, rep) for a in zt))
    d_own_sh = NamedSharding(mesh_xy, P(None, None, ('x', 'y'), None, None))

    def launch_args(beta, mb):
        slots = mb.mu[beta].astype(np.int32)
        live = (slots >= 0).astype(np.float64)
        lt = tuple(_device_put_process_local(a, rank_sh)
                   for a in (mb.left_perm[beta], mb.left_L[beta]))
        if _use_psi_face:
            face_slots = (
                slots if _face_is_packed
                else np.where(slots >= 0, canon[np.clip(slots, 0, None)], -1).astype(np.int32)
            )
            return (cbar, *ops, psi_nmu_parent, _device_put_process_local(face_slots, rep),
                    _device_put_process_local(live, rep), *tabs, unf, lt)
        xmu = x_cent[canon[np.clip(slots, 0, None)]] * live[:, None]
        return (cbar, *ops, g3, _device_put_process_local(xmu, rep),
                _device_put_process_local(live, rep), *tabs, unf, lt)

    equal_windows = bool(np.array_equal(w_l, w_r))
    nb_l_split = _resolve_nb_l_split(w_l, equal_windows=equal_windows, nb_p=nb_p)
    n_lr_fit = 1 if equal_windows else 2
    builds = {}

    def _planes_abs_args(mb):
        S_ = jax.ShapeDtypeStruct
        d_abs = S_(
            (n_par, ns, P_ * n_lr_fit * int(mb.c), ns, P_ * ngk_l + 1),
            jnp.complex128, sharding=d_own_sh)
        lt_abs = tuple(
            S_(a.shape, a.dtype, sharding=rank_sh)
            for a in (mb.left_perm[0], mb.left_L[0])
        )
        return (d_abs, ops[2], *tabs, unf, lt_abs)

    def build(c_max, n_blk=None):
        """The batch executable at ``c_max`` rows per owner (runtime.aot_memory.check_chunk)."""
        mb = zmb.best_owner_orbit_batches(k_unfold_plan, mu_pad, P_, c_max=int(c_max))
        c_out, n_blk_ = route_g_plane_chunk(plan, int(mb.c), P_)
        n_blk = n_blk_ if n_blk is None else int(n_blk)
        pre_key = (int(c_max), int(n_blk))
        if precompiled_route_g is not None and pre_key in precompiled_route_g:
            mb_p, c_out_p, n_blk_p, kern_args, kernel, fut = precompiled_route_g.pop(pre_key)
            with timing.section("zeta_fit.mubatch.compile"):
                compiled = fut.result()
            builds[int(c_max)] = (mb_p, c_out_p, n_blk_p, kern_args, kernel, compiled)
            return compiled
        planes_args = dict(
            mesh=mesh_xy, kgrid=kgrid, fft_grid=fft_grid, ns=ns, b=int(mb.b),
            q_sel=q_sel_arr, q_axis=q_axis, q_neg=q_neg_idx, qvec_frac=q_frac,
            n_col=int(cyl[0].shape[1]), n_s=int(cyl[0].shape[2]),
            plane_from_col=plane_from_col, n_pg=int(plan.r_sub),
            axis=axis, n_src=n_par, vertices=vertices, c_out=c_out, n_blk=n_blk,
            vertex_terms=vertex_terms, equal_windows=equal_windows, zc_static=zt[0],
        )
        kern_args = dict(
            planes_args,
            n_pc=int(plan.p_chunk(int(mb.b))),
            nb_l_split=nb_l_split,
            use_psi_face=_use_psi_face,
            on_grid=_on_grid,
            zero_small_spinors=_zero_small_face,
            band_offset=_band_offset,
        )
        from runtime.aot_memory import cached_compile
        if use_host_psi:
            kernel = zmb.make_route_g_planes_kernel(**planes_args)
            with timing.section("zeta_fit.mubatch.compile"):
                compiled = cached_compile(kernel, *_planes_abs_args(mb))
        else:
            kernel = zmb.make_route_g_kernel(**kern_args)
            with timing.section("zeta_fit.mubatch.compile"):
                compiled = cached_compile(kernel, *launch_args(0, mb))
        builds[int(c_max)] = (mb, c_out, n_blk, kern_args, kernel, compiled)
        return compiled

    # The plan's batch working set at c rows per owner, with the owner plane
    # stage those rows run (gflat_memory_model.route_g_plane_chunk), is the
    # analytic price; its executable is checked before the first batch runs
    # (runtime.aot_memory.check_chunk), the widest orbit the smallest chunk.
    # The lookahead batch keeps one more output live.
    from runtime.aot_memory import check_chunk, compiled_new_bytes, step_up

    pipe_room = None

    def _extra_bytes(c_val, compiled):
        rows_bytes = int(compiled.memory_analysis().output_size_in_bytes)
        if not use_host_psi:
            return rows_bytes
        rec = builds.get(int(c_val))
        mb_c = (rec[0] if rec is not None
                else zmb.best_owner_orbit_batches(k_unfold_plan, mu_pad, P_, c_max=int(c_val)))
        n_pc_c = int(plan.p_chunk(int(mb_c.b)))
        nb_c_1_c, nb_c_2_c = zmb.route_g_band_chunk_widths(
            n_pc=n_pc_c, ns=ns, b=int(mb_c.b), ngk_l=ngk_l, nb_tot=nb_p,
            nb_l_split=nb_l_split, equal_windows=equal_windows, psi_source='host',
            room_bytes=pipe_room)
        d_bytes_c = 16 * n_par * ns * (n_lr_fit * int(mb_c.c)) * ns * (P_ * ngk_l + 1)
        s0_peak_c = zmb.route_g_host_stage0_peak_bytes(
            n_src=n_par, n_pc=n_pc_c, ns=ns, b=int(mb_c.b), c=int(mb_c.c),
            ngk_l=ngk_l, P=P_, nb_c_max=max(nb_c_1_c, nb_c_2_c),
            equal_windows=equal_windows, rows_bytes=rows_bytes,
            fft_box_vol=(0 if _use_psi_face else int(np.prod(fft_grid))))
        return max(d_bytes_c + rows_bytes, s0_peak_c - compiled_new_bytes(compiled))

    n_pg_plan = int(plan.r_sub)
    at = lambda c: plan.working_set(P_ * c, n_pg_plan, *route_g_plane_chunk(plan, c, P_))
    ws0 = plan.working_set(0, n_pg_plan, 0, 1)
    c_min = int(plan.min_c)
    c_plan = max(c_min, int(plan.b) // P_)
    # The secant from the smallest chunk (no smaller chunk ever runs); at
    # c_plan = c_min no chunk is re-solved and the slope is unused.
    slope = (at(c_plan) - at(c_min)) / (c_plan - c_min) if c_plan > c_min else 0.0
    with timing.section("zeta_fit.mubatch.memcheck"):
        planned = build(c_plan)
        from common.gpu_utils import device_budget_bytes
        from lxkit import memory
        device_budget_bytes()
        # Every existing argument and ambient family (notably the charge
        # faces during a current fit) is already in the allocator's floor.
        # compiled_new_bytes adds only new work and the lookahead output;
        # do not subtract the analytic resident floor or arguments again.
        room = int(stage_plan.entry_room_bytes)
        pipe_room = int(stage_plan.bucketed_room_bytes)
        check = check_chunk(
            c_plan, build=build, stage="zeta route-G mu batch", minimum=c_min,
            fixed=at(c_plan) - c_plan * slope - ws0, per_unit=slope,
            room=room, compiled=planned,
            extra=_extra_bytes)
    # check_chunk compares the largest figure any rank read, so every rank
    # built and returns the same chunk.
    agreed = check.chunk
    mb, c_out, n_blk, kern_args, kernel, batch_executable = builds[agreed]
    # Over the room, the plane axis steps up in blocks while that lowers the
    # compiled batch (past that the source stage binds), in lockstep, so the
    # slow path stays reachable.
    n_grp = -(-int(plan.n_planes) // n_pg_plan)
    check_bytes = check.price if check.recompiled else check.compiled_bytes
    n_run, batch_executable = step_up(
        n_blk, n_grp, compiled=batch_executable,
        # the fewest blocks ≥ v holding fewer plane groups each (the kernel's ceil(n_grp / n_blk))
        snap=lambda v: v if v < 2 else -(-n_grp // (-(-n_grp // (v - 1)) - 1)),
        build=lambda n: build(agreed, n_blk=n), room=room,
        figure=lambda ex: compiled_new_bytes(ex, extra=_extra_bytes(agreed, ex)),
        stage="zeta route-G mu batch, plane blocks",
        initial_bytes=check_bytes)
    # The stage's price: the batch executable's compiled figure beside the resident set (the
    # analytic working set only chose the chunk).
    fit_new_bytes = compiled_new_bytes(batch_executable, extra=_extra_bytes(agreed, batch_executable))
    memory.book(memory.priced(fit_new_bytes,
        "route-G mu batch executable (memory_analysis + FFT plans + outputs)", increment=True))
    if n_run != n_blk:
        kern_args = dict(kern_args, n_blk=n_run)
        n_blk = n_run
        if not use_host_psi:
            kernel = zmb.make_route_g_kernel(**kern_args)
    builds.clear()
    b = int(mb.b)
    log.debug(f"  μ-batch executable: new bytes/rank analytic {check.analytic / 1e9:.2f} GB, "
             f"compiled {check.compiled_bytes / 1e9:.2f} GB (read in {check.seconds:.3f} s)"
             f"{' (recompiled at ' + str(agreed) + ' rows per owner)' if agreed != c_plan else ''}")
    del check
    split_kernels = {}
    if debug_print_enabled() and not use_host_psi:
        # Debug split timers: the same kernel truncated after each stage.
        for stage in ('source', 'planes', 'kconv'):
            split_kernels[stage] = zmb.make_route_g_kernel(**kern_args, stop_at=stage)
    # Compilation and WFN loading may have consumed the proposal's host headroom.
    _n_loc_dev = len(mesh_xy.local_devices) if getattr(mesh_xy, "local_devices", None) else 1
    host_budget = min(
        plan.host_budget_bytes,
        float(stage_plan.host_budget_bytes) * (float(_ZSTORE_HOST_FRAC) / 0.90),
    )
    if jax.default_backend() == 'cpu':
        # NumPy stores share CPU RAM with the pre-admitted batch; their pages
        # commit only as it writes, so a later live-room read alone is too late.
        from runtime.aot_memory import agreed_chunk
        devices = jax.local_device_count()
        fit_host_bytes = -agreed_chunk(-int(fit_new_bytes) * devices) / float(_n_loc_dev)
        host_budget = max(
            0.0,
            min(host_budget, float(room) * devices / float(_n_loc_dev))
            - fit_host_bytes,
        )
    store_bytes, placement = zstore_layout(
        Q, int(mb.n_batch) * b, int(g_axis.carrier), n_vertex=len(vertices),
        n_ranks=P_, host_budget_bytes=host_budget)
    from common.collectives import tier_pin_policy as _tier_pin_pol
    if _tier_pin_pol() == "host" and placement == "disk":
        placement = "host"
    resolved_plan = replace(
        plan, b=b, n_batch=int(mb.n_batch), c_out=int(c_out), n_blk=int(n_blk),
        store_bytes=store_bytes, placement=placement, host_budget_bytes=host_budget)
    # Preserve the proposal object; only storage/report metadata is resolved here.
    log_mubatch_plan(
        resolved_plan, summary=True,
        fit="transverse" if vertices != (0,) else "charge" if bispinor else None)
    stores = [zmb.ZStore(
        mesh=mesh_xy, q_axis=q_axis, mu_pad=mu_pad, g_axis=g_axis, b=b,
        placement=resolved_plan.placement,
        packed_from_slot=mb.slot_of_packed, n_batch=int(mb.n_batch),
        scratch_path=os.path.join(
            scratch_dir, "zeta_Z_store.scratch.h5" if v == 0
            else f"zeta_Z_store_mu{v}.scratch.h5")) for v in vertices]
    _fit_succeeded = False
    try:
        n_batch = int(mb.n_batch)
        log.debug(f"  μ-batch fit (route G): {n_batch} batches of {b} centroids "
                 f"(whole orbits per owner; planned {int(plan.b)}; planes {c_out} "
                 f"of each owner's {int(mb.c)} rows at a time, {n_blk} plane block(s), "
                 f"stage 0 in {-(-n_par // kern_args['n_pc'])} parent chunk(s)), "
                 f"{int(plan.r_sub)} planes per group, "
                 f"{n_par} parent k -> {nk}, ψ sphere {ngk_psi} "
                 f"slots ({s_ax.carrier // P_}/rank), channels μ_L={list(vertices)}, "
                 f"Z store {resolved_plan.placement}")

        log.debug(_host_mem("fit start"))
        from common.progress import LoopProgress
        _fit_title = (
            "ISDF basis fit zeta_q,mu(G)"
            if tuple(vertices) == (0,) else
            f"ISDF transverse basis fit zeta_q,mu(G) (mu_L={','.join(str(v) for v in vertices)})"
        )
        progress = LoopProgress(n_batch, title=_fit_title,
                                item_name="mu-batch",
                                max_updates=min(n_batch, 10)).start()
        t_batch = 0.0
        n_run = 0

        host_pipeline = None
        if use_host_psi:
            host_pipeline = zmb.RouteGHostPipeline(
                mesh=mesh_xy, fft_grid=fft_grid, ns=ns, b=b,
                n_src=n_par, n_pc=int(kern_args['n_pc']), ngk_l=ngk_l, nb_l_tot=nb_p,
                planes_ex=batch_executable, equal_windows=equal_windows,
                nb_l_split=nb_l_split,
                use_psi_face=_use_psi_face,
                psi_face_shape=(
                    tuple(int(s) for s in psi_nmu_parent.shape) if _use_psi_face else None
                ),
                on_grid=_on_grid,
                zero_small_spinors=_zero_small_face,
                band_offset=_band_offset,
                room_bytes=pipe_room,
            )

        def launch(beta):
            """Dispatch batch β (asynchronous); the caller writes it later."""
            if use_host_psi:
                slots = mb.mu[beta].astype(np.int32)
                live = (slots >= 0).astype(np.float64)
                lt = tuple(_device_put_process_local(a, rank_sh)
                           for a in (mb.left_perm[beta], mb.left_L[beta]))
                if _use_psi_face:
                    face_slots = (
                        slots if _face_is_packed
                        else np.where(slots >= 0, canon[np.clip(slots, 0, None)], -1).astype(np.int32)
                    )
                    return host_pipeline.run_batch(
                        host_tiles, ops[0], ops[1], ops[2], None, None,
                        _device_put_process_local(live, rep),
                        *tabs, unf, lt,
                        zero_small_spinors=(_zero_small_face if _use_psi_face else zero_small_spinors),
                        psi_nmu_parent=psi_nmu_parent,
                        slots=_device_put_process_local(face_slots, rep),
                    )
                xmu = x_cent[canon[np.clip(slots, 0, None)]] * live[:, None]
                return host_pipeline.run_batch(
                    host_tiles, ops[0], ops[1], ops[2], g3,
                    _device_put_process_local(xmu, rep),
                    _device_put_process_local(live, rep),
                    *tabs, unf, lt,
                    zero_small_spinors=zero_small_spinors,
                )
            return batch_executable(*launch_args(beta, mb))

        if debug_print_enabled():
            # The collectives of one batch, read from the compiled HLO: the
            # stage-0 loop body's psum and all-to-all appear once and run per parent chunk.
            hlo = batch_executable.as_text()
            n_coll = {k: hlo.count(k + '(') + hlo.count(k + '-start(')
                      for k in ('all-to-all', 'all-reduce', 'all-gather',
                                'reduce-scatter', 'collective-permute')}
            log.debug(f"[mubatch_dbg] route G collectives in the batch HLO (stage 0 once, run per "
                      f"parent chunk): {n_coll}")
        # Pre-construct ZetaG handles so post-loop V-contraction / wedge-packing
        # XLA compilations can overlap with the GPU mubatch loop below.
        zetas = {}
        for ch, store in zip(channels, stores):
            zetas[int(ch.vertex)] = zmb.ZetaG(
                store, mesh=mesh_xy, L_q=ch.L_q, lu_piv=ch.lu_piv,
                solver_kind=ch.solver_kind,
                batched_route=distrib_la_batched_route,
                n_rmu_solve=n_rmu_solve, n_rmu=int(meta.n_rmu), mu_basis=mu_basis,
                ngk_per_q=ngk_per_q, gvec_components=gvec_components,
                path=ch.output_file, print_fn=print_fn)

        def _overlap_post_mubatch_compiles():
            if vertices == (0,):
                from common.collectives import is_q_spill as _is_vq_spill
                z0 = zetas[0]
                ch0 = channels[0]
                _v_spill_ahead = bool(precompile_v_host_spill or _is_vq_spill(z0.L_q))
                if (precompile_n_keep is not None
                        and z0.solver_kind in ('rank_truncate', 'inverse')):
                    z0.precompile_contract_v_ahead(
                        int(precompile_n_keep),
                        with_v=True,
                        with_zeta_io=bool(ch0.write and defer_zeta_write),
                        room_hint=room,
                        consume_fit_factor=True,
                        return_host_spill=_v_spill_ahead,
                        stage_plan=stage_plan)
                if precompile_sym is not None:
                    from .gw_init import precompile_coulomb_wedge_ahead
                    precompile_coulomb_wedge_ahead(
                        sym=precompile_sym, centroid_indices=centroid_indices,
                        meta=meta, mesh_xy=mesh_xy,
                        return_host_spill=_v_spill_ahead)

        def _log_split_timing(beta_i: int) -> None:
            if not (split_kernels and beta_i in (1, 2)):
                return
            args = launch_args(beta_i, mb)
            t_stage = {}
            for stage, kfn in list(split_kernels.items()) + [('full', kernel)]:
                ts = time.perf_counter()
                jax.block_until_ready(kfn(*args))
                t_stage[stage] = time.perf_counter() - ts
            names = ['source', 'planes', 'kconv', 'full']
            log.debug(
                f"[mubatch_dbg] batch {beta_i + 1} route-G split (s): "
                + " ".join(
                    f"{n}={t_stage[n] - (t_stage[names[i - 1]] if i else 0.0):.3f}"
                    for i, n in enumerate(names)
                )
                + f" total={t_stage['full']:.3f}"
            )

        pending = None
        rows = None
        _h2d_summary = None
        _loop_failed = False
        _st0_rank_local_lookahead = (
            len(stores) == 1
            and bool(getattr(stores[0], "_is_rank_local_disk", False))
            and float(resolved_plan.hwm_bytes) <= float(resolved_plan.budget_bytes)
        )
        _single_async = (
            len(stores) == 1
            and getattr(stores[0], "placement", "") == "disk"
            and bool(getattr(stores[0], "async_write_enabled", False))
            and (not _st0_rank_local_lookahead)
        )
        try:
            with timing.section("zeta_fit.mubatch.loop"):
                if _single_async:
                    st0 = stores[0]
                    for beta in range(n_batch):
                        t0 = time.perf_counter()
                        rows = launch(beta)
                        if beta == 0:
                            _overlap_post_mubatch_compiles()
                        if getattr(st0, "_uses_rank_local_slots", False):
                            rows = (st0.prepare_rows(rows[0], consume=True),)
                        if use_host_psi:
                            jax.block_until_ready(rows)
                        r0 = rows[0]
                        rows = None
                        with timing.section("zeta_fit.mubatch.zstore_write"):
                            st0.write_batch(beta, r0, consume_rows=True)
                        r0 = None
                        t_batch += time.perf_counter() - t0
                        n_run += 1
                        progress.step()
                        if n_run % 10 == 0:
                            log.debug(_host_mem(f"after μ-batch {n_run}"))
                        _log_split_timing(beta)
                        if debug_print_enabled():
                            log.debug(f"[mubatch_dbg] batch={beta + 1}/{n_batch} "
                                     f"{1e3 * (time.perf_counter() - t0):.0f}ms "
                                     f"write_total={sum(st.t_write for st in stores):.2f}s")
                    with timing.section("zeta_fit.mubatch.zstore_write"):
                        st0.sync()
                else:
                    # One batch of lookahead: β+1 is on the device while β is written.
                    # Pre-tile host-placed rows right after launch(β) (donating r) so
                    # _tile_rows executes BEFORE launch(β+1) on the GPU stream and
                    # write_batch(β) runs pure D2H overlapped behind launch(β+1).
                    def _launch_tiled(beta_i: int):
                        out = launch(beta_i)
                        uniq = len({id(x) for x in out}) == len(out)
                        return tuple(
                            st.prepare_rows(r, consume=uniq) if hasattr(st, "prepare_rows") else r
                            for st, r in zip(stores, out)
                        )

                    pending = _launch_tiled(0)
                    _overlap_post_mubatch_compiles()
                    for beta in range(n_batch):
                        t0 = time.perf_counter()
                        rows = pending
                        if use_host_psi:
                            # Wait for planes_ex(beta) to finish and free D(beta)/Fa(beta)
                            # before Stage 0(beta+1) allocates D(beta+1), while still
                            # overlapping store.write_batch(beta, rows) with planes_ex(beta+1).
                            jax.block_until_ready(rows)
                        pending = _launch_tiled(beta + 1) if beta + 1 < n_batch else None
                        leaf_ids = [
                            id(a) for r_item in rows
                            for a in (r_item if isinstance(r_item, tuple) else (r_item,))
                        ]
                        rows_uniq = len(set(leaf_ids)) == len(leaf_ids)
                        with timing.section("zeta_fit.mubatch.zstore_write"):
                            for store, r in zip(stores, rows):
                                store.write_batch(beta, r, consume_rows=rows_uniq)
                                if len(stores) > 1:
                                    store.sync()          # one handle's collective writes at a time
                        # r would otherwise retain the last output across the next launch.
                        del r
                        rows = None
                        t_batch += time.perf_counter() - t0
                        n_run += 1
                        progress.step()
                        if n_run % 10 == 0:
                            log.debug(_host_mem(f"after μ-batch {n_run}"))
                        _log_split_timing(beta)
                        if debug_print_enabled():
                            log.debug(f"[mubatch_dbg] batch={beta + 1}/{n_batch} "
                                     f"{1e3 * (time.perf_counter() - t0):.0f}ms "
                                     f"write_total={sum(st.t_write for st in stores):.2f}s")
                    with timing.section("zeta_fit.mubatch.zstore_write"):
                        for st in stores:
                            st.sync()
        except BaseException:
            _loop_failed = True
            raise
        finally:
            for _st in stores:
                if hasattr(_st, "_wait_async"):
                    _st._wait_async(suppress_error=_loop_failed)
            if rows is not None:
                jax.block_until_ready(rows)
                rows = None
            if pending is not None:
                jax.block_until_ready(pending)
                pending = None
            if host_pipeline is not None:
                if host_pipeline.h2d_chunks > 0:
                    _h2d_summary = (
                        f"{host_pipeline.h2d_bytes / 1e9:.2f} GB in {host_pipeline.h2d_chunks} chunks "
                        f"(enqueue {host_pipeline.h2d_enqueue_s:.2f} s)"
                    )
                host_pipeline.close()
                host_pipeline = None
            if use_host_psi and release_host_psi and parent_psi is not None:
                parent_psi.release()
        _fit_details = []
        if charge_rank_text:
            _fit_details.append(("effective rank", charge_rank_text))
        if _h2d_summary is not None:
            _fit_details.append(("host psi H2D", _h2d_summary))
        progress.finish(details=tuple(_fit_details))
        cbar = None
        log.debug(_host_mem("pre-V_q (Z store full)"))
        log.debug(f"  μ-batch timing: {n_run} batches {t_batch:.2f}s (store write incl. "
                 f"the wait on the in-flight batch {sum(st.t_write for st in stores):.2f}s, "
                 f"{resolved_plan.placement}, overlapped with the next batch)")

        # ---- ζ = C⁻¹ Z, held lazily; written only for a file consumer --------
        _finalize_zeta_files(
            channels=channels, stores=stores, zetas=zetas,
            mesh_xy=mesh_xy, meta=meta, Q=Q, ngkmax=ngkmax,
            defer_zeta_write=defer_zeta_write, print_fn=print_fn)
        _fit_succeeded = True
        return zetas, n_run, n_batch
    finally:
        if not _fit_succeeded:
            for _st in stores:
                if hasattr(_st, "close"):
                    try:
                        _st.close(collective=False, suppress_error=True)
                    except TypeError:
                        try:
                            _st.close()
                        except BaseException as _exc:
                            log.debug("error unwind: ZStore.close() failed: %s", _exc)
                    except BaseException as _exc:
                        log.debug("error unwind: ZStore.close() failed: %s", _exc)


def _cct_factor_peak_bytes(
    n_q_disk: int,
    n_rmu_padded: int,
    px: int,
    py: int,
    vertices,
    *,
    b_host_staged: bool,
) -> float:
    """Estimate per-rank GPU peak during ``zeta_fit.CCT + cholesky`` for ``psi_G`` spill check.

    When ``b_host_staged=True`` (1-q host-streamed ``C_q`` + 1-q ``eigh``),
    charge holds at most ``~5 * M`` on GPU (``C_1q + eigh workspace/vectors + B_1q``)
    rather than ``3.5 * Q * M``, avoiding unnecessary ``psi_G`` spills.  Any
    extra non-charge transverse channels remain full-``q`` resident.
    """
    one_q_tile_bytes = float((int(n_rmu_padded) // int(px)) * (int(n_rmu_padded) // int(py)) * 16)
    verts = tuple(int(v) for v in vertices)
    if b_host_staged and (0 in verts):
        extra_v = sum(1 for v in verts if v != 0)
        charge_1q_peak = 5.0 * one_q_tile_bytes
        trans_peak = (
            float(n_q_disk) * one_q_tile_bytes * (2.5 + extra_v)
            if extra_v > 0 else 0.0
        )
        return max(charge_1q_peak, trans_peak)
    return float(n_q_disk) * one_q_tile_bytes * (2.5 + len(verts))


def should_stage_charge_cct_host(
    mesh_xy: Mesh,
    *,
    n_q_disk: int,
    n_rmu_padded: int,
    faces_bytes: float,
    mubatch_plan=None,
    psi_g_dev_bytes: float = 0.0,
    ctx1_pending_bytes: float | None = None,
    linalg: str | None = None,
) -> bool:
    """Single source of truth for charge-channel ``C_q`` / ``B_q`` host staging.

    Shared by :func:`fit_zeta_to_h5` and :mod:`gw.gw_init` (``precompile_cct_ahead``)
    so ahead-of-time CCT compilation always matches the runtime ``return_q_host_spill``
    flag without a cold main-thread recompile.  Aligned with ``common/memory_plan.py``
    and the ``zeta_fit.cholesky`` peak estimator (includes ``ctx1_pending`` and
    resident ``psi_G_dev``, avoiding the 3.6 GB cuSOLVERMp context tax when
    local-batch fits under ``linalg != "distributed"``).
    """
    from common.collectives import tier_pin_policy as _tier_pin_pol
    from distrib_la import mesh_platform as _mesh_platform
    from gw.stage_inventory import effective_linalg_resident_peak as _eff_linalg_peak

    tier_pin = _tier_pin_pol()
    if hasattr(mesh_xy, "devices"):
        _plat = _mesh_platform(mesh_xy)
    else:
        _ld = getattr(mesh_xy, "local_devices", ())
        _d0 = _ld[0] if _ld else None
        _p0 = str(getattr(_d0, "platform", "cpu")).lower()
        _k0 = str(getattr(_d0, "device_kind", "")).lower()
        if _p0 == "cpu":
            _plat = "cpu"
        elif "amd" in _k0 or "rocm" in _k0 or "rocm" in _p0 or "hip" in _p0:
            _plat = "ROCM"
        else:
            _plat = "CUDA"
    is_cpu = (_plat == "cpu")
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    ranks = max(1, px * py)
    m_bytes = 16.0 * float(n_rmu_padded) * float(n_rmu_padded) / float(ranks)
    is_cuda = (_plat == "CUDA")
    budget_est = (
        float(mubatch_plan.budget_bytes)
        if (mubatch_plan is not None and getattr(mubatch_plan, "budget_bytes", 0))
        else 0.0
    )
    if ctx1_pending_bytes is not None:
        ctx_extra = max(0.0, float(ctx1_pending_bytes))
    elif (not is_cpu) and ranks > 1:
        from lxkit import memory as _lx_mem
        ctx_extra = float(_lx_mem.contexts().at(ranks))
    else:
        ctx_extra = 0.0
    psi_dev = max(0.0, float(psi_g_dev_bytes))
    tiles_mesh = (int(n_rmu_padded) % px == 0 and int(n_rmu_padded) % py == 0)
    res_peak = _eff_linalg_peak(
        psi_dev_bytes=psi_dev,
        faces_bytes=float(faces_bytes),
        m_bytes=m_bytes,
        n_q=int(n_q_disk),
        ranks=ranks,
        is_cuda=is_cuda,
        ctx_bytes=ctx_extra,
        linalg=linalg,
        tiles_mesh=tiles_mesh,
        budget_bytes=(budget_est if budget_est > 0.0 else None),
    )
    fac_needs_1q_host = bool(
        (not is_cpu)
        and (int(n_q_disk) > 1)
        and (budget_est > 0.0)
        and (res_peak > budget_est)
    )
    b_plan_staged = bool(getattr(mubatch_plan, "b_host_staged", False))
    if tier_pin == "gpu" and not fac_needs_1q_host:
        b_plan_staged = False
    return bool(b_plan_staged or fac_needs_1q_host)


def _estimate_live_host_bytes_for_cct(
    parent_psi,
    precomputed_zstores,
    channels,
) -> float:
    """Measure live process-local host bytes before deciding ``C_q`` ``QDiskSpill``."""
    from common.collectives import is_q_spill, q_host_spill_nbytes

    total = 0.0
    if parent_psi is not None:
        htiles = getattr(parent_psi, "host_tiles", None)
        if isinstance(htiles, dict) and htiles:
            total += float(sum(int(getattr(b, "nbytes", 0)) for b in htiles.values()))
        else:
            htile = getattr(parent_psi, "host_tile", None)
            if htile is not None:
                total += float(int(getattr(htile, "nbytes", 0)))
        spilled_shards = getattr(parent_psi, "shards", None)
        if isinstance(spilled_shards, (list, tuple)):
            total += float(sum(
                int(getattr(b, "nbytes", 0))
                for _, b in spilled_shards
                if b is not None
            ))
        elif isinstance(spilled_shards, dict):
            total += float(sum(
                int(getattr(b, "nbytes", 0))
                for b in spilled_shards.values()
                if b is not None
            ))
    if isinstance(precomputed_zstores, dict):
        for zs in precomputed_zstores.values():
            if zs is None:
                continue
            zhost = getattr(zs, "_host", None)
            if isinstance(zhost, dict):
                total += float(sum(int(getattr(b, "nbytes", 0)) for b in zhost.values()))
            zsp = getattr(zs, "_zspill", None)
            if zsp is not None:
                total += float(int(getattr(zsp, "nbytes_host", 0) or 0))
    for ch in channels or ():
        lq = getattr(ch, "L_q", None)
        if is_q_spill(lq):
            total += float(q_host_spill_nbytes(lq))
    return total


def _drain_precompiled_futures(precompiled: dict | None) -> None:
    """Cancel and wait on any unconsumed ``compile_ahead`` futures."""
    if not isinstance(precompiled, dict) or not precompiled:
        return
    pending = []
    for entry in list(precompiled.values()):
        fut = entry[-1] if isinstance(entry, tuple) and entry else None
        if fut is not None and hasattr(fut, "cancel"):
            try:
                if not fut.cancel():
                    pending.append(fut)
            except BaseException as exc:
                log.debug("error unwind: precompiled future.cancel() failed: %s", exc)
    precompiled.clear()
    if pending:
        from concurrent.futures import wait as _wait_futs
        try:
            _wait_futs(pending)
        except BaseException as exc:
            log.debug("error unwind: waiting on precompiled futures failed: %s", exc)


def _release_spilled_parent_psi_on_error(parent_psi_obj, *, spilled: bool) -> None:
    """Release spilled host shards (or restored device ``psi_G`` owned by spill) on error."""
    if parent_psi_obj is None:
        return
    if not (spilled or hasattr(parent_psi_obj, "restore")):
        return
    from common.collectives import release_host_spill

    if hasattr(parent_psi_obj, "release"):
        try:
            parent_psi_obj.release()
        except BaseException as exc:
            log.debug("error unwind: parent_psi.release() failed: %s", exc)
    sp = getattr(parent_psi_obj, "_spill", None)
    if sp is not None:
        try:
            release_host_spill(sp)
        except BaseException as exc:
            log.debug("error unwind: release_host_spill(parent_psi._spill) failed: %s", exc)
        try:
            parent_psi_obj._spill = None
        except AttributeError:
            pass
    if spilled:
        psi_g = getattr(parent_psi_obj, "psi_G", None)
        if psi_g is not None:
            try:
                release_host_spill(psi_g)
            except BaseException as exc:
                log.debug("error unwind: release_host_spill(parent_psi.psi_G) failed: %s", exc)


def _release_tier3_slab(buf, *, keep=()) -> None:
    """Release a Tier-3 slab (host tile dict, device ``jax.Array``, or nested tuple/list).

    Guards against deleting already-deleted arrays, JAX tracers, duplicate references,
    or any object explicitly listed in ``keep`` (aliasing guard).
    """
    if buf is None:
        return
    keep_ids: set[int] = set()

    def _collect_keep(obj) -> None:
        if obj is None or id(obj) in keep_ids:
            return
        keep_ids.add(id(obj))
        if isinstance(obj, dict):
            for v in obj.values():
                _collect_keep(v)
        elif isinstance(obj, (tuple, list)):
            for v in obj:
                _collect_keep(v)

    for k in keep:
        _collect_keep(k)

    seen: set[int] = set()

    def _walk(obj) -> None:
        if obj is None or id(obj) in seen or id(obj) in keep_ids:
            return
        seen.add(id(obj))
        if isinstance(obj, dict):
            vals = list(obj.values())
            obj.clear()
            for v in vals:
                _walk(v)
            return
        if isinstance(obj, (tuple, list)):
            for v in obj:
                _walk(v)
            return
        if isinstance(obj, jax.core.Tracer):
            return
        if hasattr(obj, "delete") and callable(obj.delete):
            is_del = getattr(obj, "is_deleted", None)
            if callable(is_del):
                if not is_del():
                    obj.delete()
            else:
                obj.delete()

    _walk(buf)


def _release_fit_channels_and_zstores(
    channels,
    precomputed_zstores,
    *,
    precompiled_route_g: dict | None = None,
    parent_psi=None,
    parent_psi_for_fit=None,
    parent_psi_spilled: bool = False,
) -> None:
    """Best-effort error-unwind cleanup of fitted channels, ZStores, spilled parent_psi, and futures."""
    from common.collectives import release_host_spill

    _drain_precompiled_futures(precompiled_route_g)
    _release_spilled_parent_psi_on_error(parent_psi, spilled=parent_psi_spilled)
    if parent_psi_for_fit is not None and parent_psi_for_fit is not parent_psi:
        _release_spilled_parent_psi_on_error(parent_psi_for_fit, spilled=parent_psi_spilled)
    for ch in channels or ():
        try:
            release_host_spill(getattr(ch, "L_q", None))
        except BaseException as exc:
            log.debug("error unwind: release_host_spill(L_q) failed: %s", exc)
        try:
            release_host_spill(getattr(ch, "lu_piv", None))
        except BaseException as exc:
            log.debug("error unwind: release_host_spill(lu_piv) failed: %s", exc)
    if isinstance(precomputed_zstores, dict):
        for zs in list(precomputed_zstores.values()):
            if zs is not None and hasattr(zs, "close"):
                try:
                    zs.close(collective=False, suppress_error=True)
                except TypeError:
                    try:
                        zs.close()
                    except BaseException as exc:
                        log.debug("error unwind: ZStore.close() failed: %s", exc)
                except BaseException as exc:
                    log.debug("error unwind: ZStore.close() failed: %s", exc)


def fit_zeta_to_h5(
    wfn,
    sym,
    meta: Meta,
    centroid_indices: jax.Array,
    mesh_xy: Mesh,
    output_files: dict,
    *,
    band_range_left: tuple[int, int] | None = None,
    band_range_right: tuple[int, int] | None = None,
    band_norms: np.ndarray | None = None,
    bispinor: bool = False,
    bispinor_lift: str | None = None,
    solver_kind: str = 'auto',
    zeta_rcond: float = ZETA_RCOND_DEFAULT,
    distrib_la_batched_route: str = "auto",
    write_ibz_only: bool = True,
    zeta_cutoff_ry: float | None = None,
    k_unfold_plan=None,
    psi_nmu_parent: jax.Array | None = None,
    psi_mun_parent: jax.Array | None = None,
    psi_faces_carrier=None,
    layout="face",
    mubatch_plan=None,
    parent_psi=None,
    write_zeta_file: bool = True,
    defer_zeta_write: bool = False,
    current_basis_rows=None,
    release_host_psi: bool = True,
    precomputed_zstores: dict | None = None,
    precompile_v_host_spill: bool = False,
    print_fn=print,
    stage_plan=None,
    room_bytes: int | None = None,
):
    """Fit canonical q-IBZ ζ for each channel of ``output_files`` on route G.

    ``current_basis_rows`` (``symmetry_maps.select_current_basis``; None is
    Cartesian) is the basis the current channels are fitted in: channel c
    trains on Σ_i B_ci ψ†α^iψ (``common.gamma_matrices.current_fit_terms``).

    ``output_files`` maps μ_L to its ζ file: ``{0: path}`` for the charge
    channel, ``{1: …, 2: …, 3: …}`` (or the missing subset) for the bispinor
    current channels, which share one μ-batch loop
    (docs/architecture/zeta_fit_mubatch.md).  Each channel owns its C_q, its
    factor and its file.  Returns ``(peak_bytes, {μ_L: ZetaG})``.

    ``defer_zeta_write`` leaves an incomplete header/dataset until the first
    ``ZetaG.contract_v`` pass writes exactly the ζ tiles it uses in V. The
    charge GW caller supplies its provenance before that pass completes.
    """
    if k_unfold_plan is None or psi_nmu_parent is None:
        raise ValueError("fit_zeta_to_h5 requires a typed plan and raw-parent psi_nmu face.")
    if mubatch_plan is None:
        raise ValueError("fit_zeta_to_h5 requires the route-G μ-batch plan "
                         "(gw.gflat_memory_model.plan_zeta_route_g).")
    if band_norms is not None:
        raise NotImplementedError("Raw-parent zeta fitting does not support pseudobands.")
    if (int(psi_nmu_parent.shape[0]) != int(k_unfold_plan.n_parent)
            or int(psi_nmu_parent.shape[3]) != int(k_unfold_plan.n_centroid_packed)):
        raise ValueError("fit_zeta_to_h5: parent face extent differs from its typed plan.")
    if psi_mun_parent is not None and (
            int(psi_mun_parent.shape[0]) != int(k_unfold_plan.n_parent)
            or int(psi_mun_parent.shape[2]) != int(k_unfold_plan.n_centroid_packed)):
        raise ValueError("fit_zeta_to_h5: parent face extent differs from its typed plan.")
    vertices = tuple(sorted(int(v) for v in output_files))
    if not vertices or (vertices != (0,) and 0 in vertices) or any(
            v not in (0, 1, 2, 3) for v in vertices):
        raise ValueError(
            f"fit_zeta_to_h5: channels {vertices} must be (0,) (charge) or a "
            "subset of the current channels (1, 2, 3).")
    if defer_zeta_write and vertices != (0,):
        raise ValueError("Only the charge channel can defer its ζ file to its V pass.")
    transverse = vertices != (0,)

    # Two μ extents (common/meta.py): ``n_rmu`` is the LOGICAL centroid count
    # (the file extent); ``n_rmu_padded`` the in-memory carrier.  The dense
    # factor/solve extent is the whole carrier when the packed centroid order
    # interleaves its pad slots per shard (the pad diagonal below keeps them
    # inert), the logical prefix otherwise.
    n_rmu = meta.n_rmu
    n_rmu_padded = meta.n_rmu_padded
    n_rmu_solve = int(getattr(meta, 'mu_solve_extent', n_rmu))
    mu_basis = getattr(meta, 'mu_basis', None)
    n_rtot = meta.n_rtot
    nk_tot = meta.nk_tot
    kgrid = meta.kgrid
    nqx, nqy, nqz = kgrid
    nq = nqx * nqy * nqz

    if band_range_left is None:
        band_range_left = (meta.b_id_0, meta.b_id_3)
    if band_range_right is None:
        band_range_right = (meta.b_id_0, meta.b_id_4)

    # The production fit uses asymmetric serving windows: L (the bra leg)
    # holds all occupied states plus the Sigma conduction window, R (the ket
    # leg) every band in the sums.  Complex conjugation swaps those ordered
    # endpoints, so LR alone is not a conjugation-closed training space.
    # Complete the *normal equations* before factor/solve; no fitted zeta,
    # V, or W is projected downstream.  The q involution is owned by the
    # symmetry service and passed into neutral ``isdf.core``.  The current
    # channels apply one vertex to both legs, so RL at q is the conjugate of
    # LR at -q for them as for the charge; their chi reverse order and the
    # COH empty branch read bands [b3, b4) on the bra leg (2026-09-26).
    _b_hi_user = int(getattr(meta, "b_id_4_user", 0) or 0)
    _left_log = (
        int(band_range_left[0]),
        min(int(band_range_left[1]), _b_hi_user) if _b_hi_user > 0 else int(band_range_left[1]),
    )
    _right_log = (
        int(band_range_right[0]),
        min(int(band_range_right[1]), _b_hi_user) if _b_hi_user > 0 else int(band_range_right[1]),
    )
    _complete_pairs = (_left_log != _right_log)
    if _complete_pairs:
        from ffi import _services
        _services.ensure_on_path()
        from symmetry_maps import q_negation_index
        _q_neg_idx = q_negation_index(kgrid)
        log.debug(f"  Pair training domain (μ_L={list(vertices)}): ordered "
              "LR + RL (conjugation-closed normal equations)")
    else:
        _q_neg_idx = None

    band_range_full = (min(band_range_left[0], band_range_right[0]),
                       max(band_range_left[1], band_range_right[1]))
    nb_left = band_range_left[1] - band_range_left[0]
    nb_right = band_range_right[1] - band_range_right[0]
    nb_full = band_range_full[1] - band_range_full[0]
    log.debug(f"\n  Zeta fitting (route G, μ_L={list(vertices)}): {nb_full} bands "
             f"({nb_left} left + {nb_right} right)")
    for v in vertices:
        log.debug(f"  Output μ_L={v}: {output_files[v]}")

    # ── Finalize write_ibz_only BEFORE any IBZ slicing ──────────────────
    # C_q is sliced to IBZ rows below and Z_q to IBZ rows inside the kernel;
    # the two MUST agree.  The orbit-closure fallback can flip
    # write_ibz_only=False for the charge channel; the current channels
    # cannot fall back (the V_q orchestrator assumes IBZ ζ̃_T), so they
    # refuse with a hint.  One resolution point: gw.qgrid_symmetry.
    if write_ibz_only and getattr(sym, 'q_irr_full_idx', None) is not None:
        from .qgrid_symmetry import resolve_qgrid_symmetry_tables
        _res = resolve_qgrid_symmetry_tables(
            sym=sym, centroid_indices=centroid_indices,
            lattice=meta.mu_basis.lattice, translations=wfn.translations,
            context=("bispinor transverse ζ̃_T IBZ write"
                     if transverse else "ζ̃ IBZ write"),
            announce_fallback=not transverse,
        )
        if not _res.use_ibz:
            if transverse:
                raise RuntimeError(
                    f"Bispinor transverse zeta_T (mu_L={list(vertices)}) "
                    f"IBZ-write requested, but the transverse centroid set "
                    f"fails the orbit-closure check under the WFN sym group: "
                    f"{_res.reason}.  Regenerate the transverse centroid "
                    f"file with ``centroid.kmeans_cli --density-mode "
                    f"current`` (orbit-aware by default for ntran>1) so the "
                    f"set is closed under the spatial sym group.")
            write_ibz_only = False

    # Band windows as 0/1 weights over the face band extent (C_q and Z_q alike).
    _nb_face, _ns_face = int(psi_nmu_parent.shape[1]), int(psi_nmu_parent.shape[2])
    if psi_mun_parent is not None and (
            int(psi_mun_parent.shape[1]) != _ns_face
            or int(psi_mun_parent.shape[3]) != _nb_face):
        raise ValueError("fit_zeta_to_h5: parent face band/spin extents differ.")
    _face_b0 = int(getattr(meta, "b_id_0", band_range_full[0]))
    if int(band_range_full[0]) < _face_b0:
        raise ValueError(
            f"fit_zeta_to_h5: fit band_range_full={band_range_full} starts before "
            f"parent face band origin meta.b_id_0={_face_b0}"
        )
    _b_hi_face = min(
        int(band_range_full[1]),
        int(getattr(meta, "b_id_4_user", 0) or band_range_full[1]),
    )
    if (_b_hi_face - _face_b0) > _nb_face:
        raise ValueError(
            f"fit_zeta_to_h5: fit window [{band_range_full[0]}, {_b_hi_face}) exceeds "
            f"parent face bands [{_face_b0}, {_face_b0 + _nb_face})"
        )
    _off = _face_b0
    _idx = np.arange(_nb_face)
    weight_l_face = jnp.asarray(np.where(
        (_idx >= _left_log[0] - _off)
        & (_idx < _left_log[1] - _off), 1.0, 0.0), dtype=jnp.float64)
    weight_r_face = jnp.asarray(np.where(
        (_idx >= _right_log[0] - _off)
        & (_idx < _right_log[1] - _off), 1.0, 0.0), dtype=jnp.float64)
    flat_shard = NamedSharding(mesh_xy, P(None, 'x', 'y'))

    # ---- q rows, the per-q ζ sphere (shared by every channel) ------------
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import bgw_integer_q_to_fractional
    if write_ibz_only:
        q_irr_full_idx = sym.q_irr_full_idx
        n_q_disk = int(q_irr_full_idx.shape[0])
        # BGW wrap THEN divide by kgrid, the V_q kernel's phase convention.
        q_irr_frac = bgw_integer_q_to_fractional(sym.q_irr_kgrid_int, meta.kgrid)
        log.debug(f"  q-IBZ reduction: {n_q_disk} IBZ q-points / {nq} full-BZ "
                 f"(disk shrink {nq / max(1, n_q_disk):.1f}×)")
    else:
        q_irr_full_idx = None
        n_q_disk = nq
        q_irr_frac = bgw_integer_q_to_fractional(sym.kvecs_asints, meta.kgrid)
        log.warning(f"zeta q axis stored on the full BZ ({nq} q-points)",
                    extra=message(
                        "zeta_q_full_bz",
                        lines=("the zeta file is stored on every q, not the "
                               "q-IBZ: write_ibz_only = false, or the q-IBZ "
                               "closure check failed",)))
    if zeta_cutoff_ry is None or int(meta.sys_dim) == 0:
        raise ValueError(
            "G-flat ζ writer requires a ζ sphere — pass zeta_cutoff_ry to "
            "fit_zeta_to_h5.")
    # The per-q WFN.h5-style sphere {G : |q+G|² ≤ zeta_cutoff}; ``zeta_cutoff_ry``
    # (≥ the bare-Coulomb cutoff, checked in gw_init.fit_zeta) defines it on disk.
    # The Cartesian reciprocal rows come off the vcoul public API's geometry.
    from common.coulomb_sphere import compute_per_q_bare_coulomb_components
    from vcoul import CoulombGeometry
    _sphere_pkg = compute_per_q_bare_coulomb_components(
        fft_grid=meta.fft_grid, bvec=CoulombGeometry.from_wfn(wfn).bvec,
        q_irr_frac=q_irr_frac, vcoul_cutoff_ry=float(zeta_cutoff_ry),
        sys_dim=int(meta.sys_dim))
    _gflat_sphere_idx_padded = _sphere_pkg["sphere_idx_padded"]
    _gflat_gvec_components = _sphere_pkg["gvec_components_padded"]
    _gflat_ngk_per_q = _sphere_pkg["ngk_per_q"]
    _gflat_ngkmax = int(_sphere_pkg["ngkmax"])
    if jax.process_index() == 0:
        log.debug(f"  G-flat ζ sphere: ngkmax={_gflat_ngkmax}, "
                 f"min ngk={int(_gflat_ngk_per_q.min())}, "
                 f"max ngk={int(_gflat_ngk_per_q.max())} "
                 f"({_gflat_ngkmax / float(n_rtot):.3%} of n_rtot)")

    from file_io.slab_io import SlabIO
    from file_io.mf_header import copy_mf_header
    from file_io.isdf_header import IsdfHeader, write_isdf_header
    _wfn_src_path = getattr(wfn, '_filename', None)
    if _wfn_src_path is None:
        raise ValueError(
            "fit_zeta_to_h5: wfn must expose '_filename' (the source "
            "WFN.h5 path) so mf_header can be copied verbatim into "
            "zeta_q.h5.")
    _cent_idx_np = np.asarray(jax.device_get(centroid_indices), dtype=np.int32)
    if _cent_idx_np.shape != (n_rmu, 3):
        raise ValueError(
            f"fit_zeta_to_h5: centroid_indices has shape "
            f"{_cent_idx_np.shape}, expected ({n_rmu}, 3).")
    # A ζ file is written only for a consumer that reads it: restart / reuse
    # (write_restart_tensors), or a four-current V_q that forms some tiles
    # from files (a family accepted for reuse).  The caller decides.
    _write_file = bool(write_zeta_file)

    # ========== per channel: C_q, its factor, its file ==========
    from distrib_la import gemm_plan as _gemm_plan, ensure_sharding
    _mu_gemm = int(k_unfold_plan.n_centroid_packed)
    # C's enclosing JIT compiles this GEMM; standalone dummy warmup would
    # compile and execute it again without reusing that executable.
    _face_gemm = _gemm_plan(
        mesh_xy, m=_mu_gemm * _ns_face, k=_nb_face, n=_mu_gemm * _ns_face,
        nq=int(k_unfold_plan.n_parent), dtype=jnp.complex128, layout=layout,
        warmup=False)
    log.debug(f"  {_face_gemm.describe()}")
    # Overlap route-G mubatch kernel compilation with CCT + cholesky below.
    _precompiled_route_g = {}
    _precomputed_tables = None
    _precompile_n_keep = None
    _vertex_terms = tuple(current_fit_terms(v, current_basis_rows) for v in vertices)
    _has_psi_data = (
        precomputed_zstores is None
        and parent_psi is not None
        and (getattr(parent_psi, "psi_G", None) is not None
             or bool(getattr(parent_psi, "host_tiles", None))
             or getattr(parent_psi, "host_tile", None) is not None)
    )
    if _has_psi_data:
        from isdf import zeta_mubatch as _zmb
        from common.wfn_transforms import psi_cylinder_tables as _psi_cyl_tables
        from common.jax_compile_cache import compile_ahead as _compile_ahead
        from runtime.padding import mesh_divisor as _mesh_div, padded_axis as _padded_axis
        from gw.gflat_memory_model import route_g_plane_chunk as _route_g_plane_chunk
        _P = int(_mesh_div(mesh_xy))
        _fft_grid = tuple(int(v) for v in meta.fft_grid)
        _axis = int(np.argmax(_fft_grid))
        _Q_pre = int(_gflat_sphere_idx_padded.shape[0])
        _ngkmax_pre = int(_gflat_sphere_idx_padded.shape[1])
        _q_ax_pre = _padded_axis(_Q_pre, _P, name="μ-batch stored q rows")
        _g_ax_pre = _padded_axis(_ngkmax_pre, int(mubatch_plan.g_tile), name="μ-batch ζ-sphere G tiles")
        _cyl_pre = _psi_cyl_tables(
            wfn.box_index(k="full_bz"), _fft_grid, _axis, ngkmax=int(wfn.ngkmax))
        _zt_pre = _zmb.zeta_plane_tables(
            _gflat_gvec_components, _gflat_ngk_per_q, _fft_grid, _axis, _g_ax_pre)
        _precomputed_tables = (_cyl_pre, _zt_pre)
        _plane_from_col_pre = np.asarray(jax.device_get(_cyl_pre[2]))
        _n_par_pre, _nb_p_pre, _ns_pre, _ngk_c_pre = parent_psi.global_shape(mesh_xy)
        _use_host_pre = (getattr(parent_psi, "psi_G", None) is None)
        _b_lo_pre = int(band_range_full[0])
        _b_hi_pre = min(int(band_range_full[1]),
                        int(getattr(meta, "b_id_4_user", 0) or band_range_full[1]))
        _nb_pre = _b_hi_pre - _b_lo_pre
        _band_off_pre = _b_lo_pre - _face_b0
        _wl_pre = np.asarray(jax.device_get(weight_l_face))[_band_off_pre:_band_off_pre + _nb_pre]
        _wr_pre = np.asarray(jax.device_get(weight_r_face))[_band_off_pre:_band_off_pre + _nb_pre]
        if _nb_p_pre != _nb_pre:
            _wl_pre = np.pad(_wl_pre, (0, _nb_p_pre - _nb_pre))
            _wr_pre = np.pad(_wr_pre, (0, _nb_p_pre - _nb_pre))
        _eq_win_pre = bool(np.array_equal(_wl_pre, _wr_pre))
        _nb_l_split_pre = _resolve_nb_l_split(_wl_pre, equal_windows=_eq_win_pre, nb_p=_nb_p_pre)
        _c_plan_pre = max(int(mubatch_plan.min_c), int(mubatch_plan.b) // _P)
        _mb_pre = _zmb.best_owner_orbit_batches(
            k_unfold_plan, int(n_rmu_padded), _P, c_max=int(_c_plan_pre))
        _c_out_pre, _n_blk_pre = _route_g_plane_chunk(mubatch_plan, int(_mb_pre.c), _P)
        _q_sel_pre = (np.arange(nk_tot, dtype=np.int32) if q_irr_full_idx is None
                      else np.asarray(q_irr_full_idx, dtype=np.int32))
        _planes_args_pre = dict(
            mesh=mesh_xy, kgrid=tuple(int(v) for v in kgrid), fft_grid=_fft_grid,
            ns=int(meta.nspinor), b=int(_mb_pre.b),
            q_sel=_q_sel_pre, q_axis=_q_ax_pre, q_neg=_q_neg_idx,
            qvec_frac=q_irr_frac,
            n_col=int(_cyl_pre[0].shape[1]), n_s=int(_cyl_pre[0].shape[2]),
            plane_from_col=_plane_from_col_pre, n_pg=int(mubatch_plan.r_sub),
            axis=_axis, n_src=_n_par_pre, vertices=vertices,
            c_out=_c_out_pre, n_blk=_n_blk_pre,
            vertex_terms=_vertex_terms, equal_windows=_eq_win_pre,
            zc_static=_zt_pre[0])
        from common.bispinor_init import LARGE_BLOCK_LIFT as _LBL_PRE
        from common.wfn_layout import PSI_NMU_SPEC as _PSI_NMU_SPEC_PRE
        _on_grid_pre = (tuple(int(v) for v in k_unfold_plan.lattice) == _fft_grid)
        _zero_small_pre = bool(
            int(meta.nspinor) == 4 and vertices == (0,) and bispinor_lift == _LBL_PRE
        )
        _use_psi_face_pre = (
            psi_nmu_parent is not None
            and _band_off_pre >= 0
            and int(psi_nmu_parent.shape[0]) == _n_par_pre
            and int(psi_nmu_parent.shape[3]) == int(n_rmu_padded)
            and int(psi_nmu_parent.shape[1]) >= _band_off_pre + _nb_pre
            and int(psi_nmu_parent.shape[2]) >= int(meta.nspinor)
        )
        _kern_args_pre = dict(
            _planes_args_pre,
            n_pc=int(mubatch_plan.p_chunk(int(_mb_pre.b))),
            nb_l_split=_nb_l_split_pre,
            use_psi_face=_use_psi_face_pre,
            on_grid=_on_grid_pre,
            zero_small_spinors=_zero_small_pre,
            band_offset=_band_off_pre)
        _rep_sh = NamedSharding(mesh_xy, P())
        _rank_sh = NamedSharding(mesh_xy, P(('x', 'y')))
        _g_sh = NamedSharding(mesh_xy, P(None, None, None, ('x', 'y')))
        _g3_sh = NamedSharding(mesh_xy, P(None, ('x', 'y'), None))
        _d_own_sh_pre = NamedSharding(mesh_xy, P(None, None, ('x', 'y'), None, None))
        _ngk_child_pre = int(wfn.gvecs(k="full_bz").shape[1])
        _spin_shape_pre = tuple(int(v) for v in np.asarray(k_unfold_plan.spin_action_full).shape)
        _S = jax.ShapeDtypeStruct
        _unf_abs_pre = (
            _S((nk_tot,), jnp.int32, sharding=_rep_sh),
            _S((nk_tot,), jnp.int32, sharding=_rep_sh),
            _S((nk_tot,), jnp.bool_, sharding=_rep_sh),
            _S(_spin_shape_pre, jnp.complex128, sharding=_rep_sh),
            _S((nk_tot, _ngk_child_pre), jnp.int32, sharding=_rep_sh),
            _S((nk_tot, _ngk_child_pre), jnp.complex128, sharding=_rep_sh),
            _S((nk_tot, 3), jnp.float64, sharding=_rep_sh),
        )
        _cyl_abs_pre = tuple(
            _S(np.asarray(a).shape, np.asarray(a).dtype, sharding=_rep_sh) for a in _cyl_pre[:2])
        _zt_abs_pre = tuple(_S(a.shape, a.dtype, sharding=_rep_sh) for a in _zt_pre)
        _lt_abs_pre = tuple(
            _S(a.shape, a.dtype, sharding=_rank_sh)
            for a in (_mb_pre.left_perm[0], _mb_pre.left_L[0]))
        if _use_host_pre:
            _n_lr_pre = 1 if _eq_win_pre else 2
            _kern_pre = _zmb.make_route_g_planes_kernel(**_planes_args_pre)
            _abs_args = (
                _S((_n_par_pre, int(meta.nspinor), _P * _n_lr_pre * int(_mb_pre.c),
                    int(meta.nspinor), _ngk_c_pre + 1), jnp.complex128, sharding=_d_own_sh_pre),
                _S((_n_par_pre, 3), jnp.float64, sharding=_rep_sh),
                _cyl_abs_pre,
                _zt_abs_pre,
                _unf_abs_pre,
                _lt_abs_pre,
            )
        else:
            _kern_pre = _zmb.make_route_g_kernel(**_kern_args_pre)
            _psi_abs_pre = _S(
                (_n_par_pre, _nb_p_pre, _ns_pre, _ngk_c_pre),
                parent_psi.psi_G.dtype, sharding=_g_sh)
            _abs_args = (
                _psi_abs_pre,
                _S((_nb_p_pre,), _wl_pre.dtype, sharding=_rep_sh),
                _S((_nb_p_pre,), _wr_pre.dtype, sharding=_rep_sh),
                _S((_n_par_pre, 3), jnp.float64, sharding=_rep_sh),
                (
                    _S(tuple(int(s) for s in psi_nmu_parent.shape),
                       psi_nmu_parent.dtype, sharding=NamedSharding(mesh_xy, _PSI_NMU_SPEC_PRE))
                    if _use_psi_face_pre
                    else _S((_n_par_pre, _ngk_c_pre, 3), jnp.int32, sharding=_g3_sh)
                ),
                (
                    _S((int(_mb_pre.b),), jnp.int32, sharding=_rep_sh)
                    if _use_psi_face_pre
                    else _S((int(_mb_pre.b), 3), jnp.float64, sharding=_rep_sh)
                ),
                _S((int(_mb_pre.b),), jnp.float64, sharding=_rep_sh),
                _cyl_abs_pre,
                _zt_abs_pre,
                _unf_abs_pre,
                _lt_abs_pre,
            )
        _fut_pre = _compile_ahead(_kern_pre, *_abs_args)
        _precompiled_route_g[(int(_c_plan_pre), int(_n_blk_pre))] = (
            _mb_pre, _c_out_pre, _n_blk_pre, _kern_args_pre, _kern_pre, _fut_pre)
    try:
        if vertices == (0,):
            from .v_q_g_flat import (
                _resolve_ibz_q_list, _one_leg_columns, _head_slot_table, _head_shell)
            _ibz_pre = _resolve_ibz_q_list(
                sym=sym, centroid_indices=_cent_idx_np,
                kgrid=kgrid, lattice=meta.mu_basis.lattice, context="V_q g-flat precompile")
            _, _qf_pre, _, _rows_pre, _, _, _red_pre = _ibz_pre
            _one_leg_pre = (
                _one_leg_columns(
                    _gflat_gvec_components, sym=sym, sym_idx=_rows_pre,
                    q_irr_frac=q_irr_frac, kgrid=kgrid, fft_grid=meta.fft_grid)[0]
                if (_red_pre and write_ibz_only) else None)
            _bvec_pre = CoulombGeometry.from_wfn(wfn).bvec
            _head_pre = (
                _head_slot_table(
                    q_irr_frac, _gflat_gvec_components, sys_dim=int(meta.sys_dim),
                    bvec=_bvec_pre,
                    cell_volume=meta.cell_volume,
                    bdot=(np.asarray(wfn.bdot, dtype=np.float64)
                          if int(meta.sys_dim) == 0 else None),
                    fft_grid=meta.fft_grid,
                    bare_coulomb_cutoff_ry=float(zeta_cutoff_ry)).sel
                if int(meta.sys_dim) == 3 else None)
            from .lr_channels import lr_channel_slots, slab_vq_lr_gset, slab_vq_lr_slots
            _lr_pre = (
                lr_channel_slots(
                    q_irr_frac, _gflat_gvec_components,
                    bvec=_bvec_pre, sys_dim=int(meta.sys_dim),
                    ngk_per_q=_gflat_ngk_per_q, strict=False)[0]
                if int(meta.sys_dim) in (2, 3) else None)
            _vq_lr_pre = None
            if int(meta.sys_dim) == 2:
                _irr_pre = _ibz_pre[2]
                _perm_pre = _ibz_pre[4]
                _sym_idx_pre = _rows_pre
                _q_full_pre = None
                if _red_pre and _perm_pre is not None:
                    from .qgrid_symmetry import qgrid_trs_policy_for
                    from symmetry_maps import bgw_integer_q_to_fractional
                    _pol_pre = qgrid_trs_policy_for(
                        sym=sym, irr_idx_q=_irr_pre, sym_idx_q=_rows_pre,
                        kgrid=tuple(kgrid), n_sym_spatial=len(_perm_pre) // 2,
                        context="V_q g-flat precompile vq_lr")
                    _sym_idx_pre = _pol_pre.unfold_sym_idx
                    _nkx, _nky, _nkz = (int(x) for x in kgrid)
                    _q_full_pre = bgw_integer_q_to_fractional(
                        np.array(
                            [(qx, qy, qz) for qx in range(_nkx)
                             for qy in range(_nky) for qz in range(_nkz)],
                            dtype=np.int32,
                        ),
                        kgrid,
                    )
                _g_vq_pre, _ = slab_vq_lr_gset(
                    _bvec_pre,
                    q_irr_frac=(q_irr_frac if _red_pre else None),
                    q_full_frac=_q_full_pre,
                    irr_idx=(_irr_pre if _red_pre else None),
                    sym_idx=(_sym_idx_pre if _red_pre else None),
                    sym_matrices=(getattr(sym, "sym_matrices", None) if _red_pre else None),
                    n_sym_spatial=(len(_perm_pre) // 2 if (_red_pre and _perm_pre is not None) else None),
                )
                _vq_lr_pre = slab_vq_lr_slots(
                    _gflat_gvec_components, _g_vq_pre, ngk_per_q=_gflat_ngk_per_q)
            _precompile_n_keep = int(_head_shell(n_q_disk, _one_leg_pre, _head_pre, _lr_pre, _vq_lr_pre).shape[1])
    except BaseException:
        _release_fit_channels_and_zstores(
            (), precomputed_zstores, precompiled_route_g=_precompiled_route_g,
        )
        raise

    _parent_psi_spilled = False
    _parent_psi_for_fit = None
    channels = []
    _charge_rank = None
    try:
        _is_cpu_mesh = all(
            getattr(d, "platform", "cpu") == "cpu" for d in mesh_xy.local_devices
        )
        _px_sp, _py_sp = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])
        _P_sp = max(1, _px_sp * _py_sp)
        _faces_bytes = float(
            (psi_mun_parent.size * psi_mun_parent.dtype.itemsize if psi_mun_parent is not None else 0)
            + (psi_nmu_parent.size * psi_nmu_parent.dtype.itemsize if psi_nmu_parent is not None else 0)
        ) / _P_sp
        # Compute charge-channel CCT host-staging ONCE before deciding parent_psi.psi_G
        # spill so _cct_factor_peak_bytes, fit_zeta_to_h5, precompile_cct_ahead, and
        # memory_plan.py all use the exact same b_host_staged decision.
        _c_host_staged_charge = bool(
            0 in vertices
            and should_stage_charge_cct_host(
                mesh_xy,
                n_q_disk=n_q_disk,
                n_rmu_padded=n_rmu_padded,
                faces_bytes=_faces_bytes,
                mubatch_plan=mubatch_plan,
            )
        )
        if (not _is_cpu_mesh
                and precomputed_zstores is None
                and parent_psi is not None
                and getattr(parent_psi, "psi_G", None) is not None):
            from .gw_init import should_spill_parent_psi_during_cct, spill_parent_psi_g
            _psi_g_bytes = float(parent_psi.psi_G.size * parent_psi.psi_G.dtype.itemsize) / _P_sp
            _cct_factor_bytes = _cct_factor_peak_bytes(
                n_q_disk,
                n_rmu_padded,
                _px_sp,
                _py_sp,
                vertices,
                b_host_staged=_c_host_staged_charge,
            )
            if mubatch_plan is not None and getattr(mubatch_plan, "budget_bytes", 0):
                _sp_budget = float(mubatch_plan.budget_bytes)
            else:
                from common.gpu_utils import device_budget_bytes
                _sp_budget = float(device_budget_bytes())
            _mesh_plat = getattr(mesh_xy.local_devices[0], "platform", None)
            if should_spill_parent_psi_during_cct(
                    _psi_g_bytes, _cct_factor_bytes, _faces_bytes, _sp_budget,
                    backend=_mesh_plat):
                log.info(
                    f"  [ISDF spill] spilling parent_psi.psi_G ({_psi_g_bytes / 1e9:.2f} GB/rank) "
                    f"to host across zeta_fit.CCT + cholesky (psi_G + CCT/factor + faces = "
                    f"{(_psi_g_bytes + _cct_factor_bytes + _faces_bytes) / 1e9:.2f} GB/rank > "
                    f"0.75 * {_sp_budget / 1e9:.2f} GB/rank)"
                )
                parent_psi = spill_parent_psi_g(parent_psi)
                _parent_psi_spilled = True

        from common.stage_plan import ensure_stage_plan as _ensure_stage_plan
        _fit_stage_plan = _ensure_stage_plan(
            "isdf.fit_zeta", mesh_xy=mesh_xy, stage_plan=stage_plan, room_bytes=room_bytes,
        )
        for v in vertices:
            with timing.section("zeta_fit.CCT"):
                # γ̃^{μ_L} on both endpoints after the typed unfold: C_q is the
                # channel's interpolation metric (Hermitian indefinite for μ_L ≠ 0).
                terms = current_fit_terms(v, current_basis_rows)
                _bname = 'Cartesian' if current_basis_rows is None else 'circular'
                log.debug(f"  C_q on raw parents ({'charge γ̃^0=I' if v == 0 else f'current channel {v}'}"
                         f"{'' if v == 0 else f', {_bname} basis: ' + ' + '.join(f'({w:.3g})U{i}{j}' for w, i, j in terms)}): "
                         f"{k_unfold_plan.n_parent} -> {nk_tot} k rows")
                C_q = None
                # Complete every Cartesian pair's bounded column tile before
                # weighting it, as route G completes the corresponding Z pair.
                # This is linear-equivalent for real weights and essential for
                # complex circular weights. Only the stored q rows are assembled.
                # Multi-term channels hoist D_l/D_r SUMMA GEMMs across all terms
                # in one pass and fuse pad-diagonal regularization directly.
                need_pad_diag = (n_rmu_solve == n_rmu_padded and n_rmu_padded > n_rmu)
                from common.collectives import (
                    disk_q_spill_policy as _disk_q_pol,
                    is_q_spill as _is_q_spill,
                    release_host_spill as _release_host_spill,
                    should_use_disk_q_spill as _should_disk_q,
                    tier_pin_policy as _tier_pin_pol,
                )
                _tier_pin_v = _tier_pin_pol()
                _c_px, _c_py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
                _c_ranks = max(1, _c_px * _c_py)
                _c_m_bytes = 16.0 * float(n_rmu_padded) * float(n_rmu_padded) / float(_c_ranks)
                _c_qm_bytes = float(n_q_disk) * _c_m_bytes
                from distrib_la import mesh_platform as _mesh_platform_c
                _c_is_cuda = (_mesh_platform_c(mesh_xy) == "CUDA")
                _c_n_loc = max(1, len(mesh_xy.local_devices))
                _c_host_staged = bool(v == 0 and _c_host_staged_charge)
                _c_disk_spill = False
                _c_disk_dir = None
                if _c_host_staged:
                    _c_host_budget = None
                    if _disk_q_pol() == "auto" and _tier_pin_v == "auto" and not _is_cpu_mesh:
                        _c_host_budget = float(_fit_stage_plan.host_budget_bytes) * float(_c_n_loc) * (0.80 / 0.90)
                    if isinstance(precomputed_zstores, dict):
                        for _zs in precomputed_zstores.values():
                            if _zs is not None and hasattr(_zs, "sync"):
                                _zs.sync()
                    _c_live_host = _estimate_live_host_bytes_for_cct(
                        parent_psi, precomputed_zstores, channels,
                    )
                    from runtime.aot_memory import agreed_chunk as _agreed_chunk
                    _c_live_host = float(-_agreed_chunk(-int(_c_live_host)))
                    _c_disk_spill = _should_disk_q(
                        qm_bytes=_c_qm_bytes * float(_c_n_loc),
                        host_budget_bytes=_c_host_budget,
                        live_host_bytes=_c_live_host,
                        is_cpu=_is_cpu_mesh,
                    )
                    if _c_disk_spill:
                        _out_ref = output_files.get(v) or next(iter(output_files.values()), "")
                        _c_disk_dir = (
                            os.path.dirname(os.path.abspath(_out_ref))
                            if _out_ref
                            else os.path.join(os.getcwd(), "tmp")
                        )
                # Transverse channels (v != 0) use LU/inverse and need regularized
                # pad diagonals when interleaved; charge (v == 0) uses rank_truncate
                # eigh and excludes pad modes identically via pad_mask across GPU,
                # QHostSpill, and QDiskSpill (never injects fake pad eigenvalues).
                _pass_pad_diag = bool(need_pad_diag and v != 0)
                C_q = c_q_from_psi_sm(
                    kgrid=kgrid, mesh_xy=mesh_xy,
                    psi_mun_parent=psi_mun_parent, psi_nmu_parent=psi_nmu_parent,
                    weight_l=weight_l_face, weight_r=weight_r_face,
                    gemm=_face_gemm, k_unfold_plan=k_unfold_plan,
                    q_rows=q_irr_full_idx,
                    q_neg_idx=_q_neg_idx,
                    pad_active_mask=(mu_basis.active_mask if _pass_pad_diag else None),
                    n_logical=(float(n_rmu) if _pass_pad_diag else None),
                    equal_windows=(not _complete_pairs),
                    terms=terms,
                    return_q_host_spill=_c_host_staged,
                    use_disk_spill=_c_disk_spill,
                    disk_spill_dir=_c_disk_dir,
                    stage_plan=_fit_stage_plan)
                if _is_q_spill(C_q):
                    if tuple(int(s) for s in C_q.shape) != (n_q_disk, n_rmu_padded, n_rmu_padded):
                        _release_host_spill(C_q)
                        raise ValueError(
                            f"CCT host-stream C_q shape {tuple(C_q.shape)} != "
                            f"{(n_q_disk, n_rmu_padded, n_rmu_padded)}"
                        )
                    C_q_flat = C_q
                    del C_q
                else:
                    # The producer already returns this face. An eager constraint
                    # would copy the complete stored-q stack despite matching layout.
                    C_q_flat = ensure_sharding(
                        C_q.reshape(n_q_disk, n_rmu_padded, n_rmu_padded), flat_shard)
                    del C_q
                    # Completion and q selection already occurred on each bounded
                    # column tile. The mean pad diagonal commutes with that linear
                    # completion; factor/conditioning checks see the same stored rows.
                    timing.stage_wait(C_q_flat)

            with timing.section("zeta_fit.cholesky"):
                # The charge channel's rank-truncated pseudo-inverse B (on the face,
                # ζ = B(BᴴZ) per G tile there), or a current channel's whole-tile
                # pivoted LU on the q owners.
                _kind = 'lu' if v != 0 else _resolve_solver_kind(
                    0, solver_kind,
                    n_rmu=n_rmu_solve, nq=int(C_q_flat.shape[0]))
                from isdf import cplus
                from .screening import vacate_psi_faces_for_class2 as _vacate_psi_faces
                cplus.take_rank()                  # drop a stale rank (another fit's)
                _vac_carrier = (
                    psi_faces_carrier
                    if (v == 0 and not bispinor and _kind == "rank_truncate"
                        and psi_faces_carrier is not None)
                    else None
                )
                _eigh_peak_est = 0.0
                _eigh_budget = None
                _eigh_host_growth = 0.0
                _eigh_room = None
                if _vac_carrier is not None:
                    _eigh_px, _eigh_py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
                    _eigh_ranks = max(1, _eigh_px * _eigh_py)
                    _eigh_mu = int(n_rmu_padded)
                    _eigh_n2 = 16.0 * float(_eigh_mu) * float(_eigh_mu)
                    _eigh_m = _eigh_n2 / float(_eigh_ranks)
                    _eigh_qm = float(n_q_disk) * _eigh_m
                    _c_nmu = getattr(_vac_carrier, "psi_nmu", None)
                    _c_mun = getattr(_vac_carrier, "psi_mun", None)
                    _eigh_f = (
                        float(
                            int(np.prod(_c_nmu.shape)) * int(np.dtype(_c_nmu.dtype).itemsize)
                            + (
                                int(np.prod(_c_mun.shape)) * int(np.dtype(_c_mun.dtype).itemsize)
                                if isinstance(_c_mun, jax.Array) else 0
                            )
                        ) / float(_eigh_ranks)
                        if isinstance(_c_nmu, jax.Array)
                        else 0.0
                    )
                    _eigh_psi_dev = (
                        float(
                            int(np.prod(parent_psi.psi_G.shape))
                            * int(np.dtype(parent_psi.psi_G.dtype).itemsize)
                        ) / float(_eigh_ranks)
                        if (parent_psi is not None
                            and getattr(parent_psi, "psi_G", None) is not None)
                        else 0.0
                    )
                    if mubatch_plan is not None and getattr(mubatch_plan, "budget_bytes", 0):
                        _eigh_budget = float(mubatch_plan.budget_bytes)
                    else:
                        from common.gpu_utils import device_budget_bytes as _dev_budget_b
                        _eigh_budget = float(_dev_budget_b())
                    from lxkit import memory as _lx_mem
                    from gw.stage_inventory import (
                        effective_linalg_resident_peak as _eff_linalg_peak,
                    )
                    _eigh_ctx = float(_lx_mem.contexts().at(_eigh_ranks)) if _eigh_ranks > 1 else 0.0
                    _linalg_mode = (
                        "distributed" if (_lx_mem.force_distributed_la() and _eigh_ranks > 1)
                        else "auto"
                    )
                    _tiles_mesh = (_eigh_mu % _eigh_px == 0 and _eigh_mu % _eigh_py == 0)
                    _c_is_host = _is_q_spill(C_q_flat)
                    _dist_mult = (
                        (3.0 if n_q_disk > 1 else 4.0) if _c_is_cuda
                        else (5.0 if n_q_disk > 1 else 6.0)
                    )
                    _dist_extra = _dist_mult * _eigh_m + _eigh_ctx
                    _host_dist_peak = _eigh_psi_dev + _eigh_f + _dist_extra + _eigh_m
                    _host_local_peak = _eigh_psi_dev + _eigh_f + 5.5 * _eigh_n2 + _eigh_m
                    _host_local_ok = False
                    if _linalg_mode != "distributed" and _tiles_mesh:
                        from distrib_la import decide_route as _dla_decide_route
                        if _eigh_budget <= 0.0 or _host_local_peak <= _eigh_budget:
                            _host_room = (
                                None if _eigh_budget <= 0.0
                                else max(0, int(_eigh_budget - _eigh_psi_dev - _eigh_f - _eigh_m))
                            )
                            _dec_host = _dla_decide_route(
                                "eigh", nb=max(1, int(n_q_disk)), n=_eigh_mu,
                                dtype=np.complex128, mesh=mesh_xy,
                                room=_host_room,
                                whole_mesh_available=(_eigh_ranks > 1), record=False,
                            )
                            _host_local_ok = bool(_dec_host.local_batch)
                    if _c_is_host:
                        # C_q_flat is already in QHostSpill / QDiskSpill and consume=True reuses it
                        # in-place for B_host (0 B net new host allocation). Evaluate 0 B ctx
                        # round-chunked / 1-q local-batch peak before charging _eigh_ctx.
                        _eigh_peak_est = (
                            min(_host_local_peak, _host_dist_peak)
                            if _host_local_ok else _host_dist_peak
                        )
                        _eigh_host_growth = 0.0
                    else:
                        _res_est = _eff_linalg_peak(
                            psi_dev_bytes=_eigh_psi_dev,
                            faces_bytes=_eigh_f,
                            m_bytes=_eigh_m,
                            n_q=int(n_q_disk),
                            ranks=_eigh_ranks,
                            is_cuda=_c_is_cuda,
                            ctx_bytes=_eigh_ctx,
                            linalg=_linalg_mode,
                            tiles_mesh=_tiles_mesh,
                            budget_bytes=_eigh_budget,
                        )
                        _will_1q_spill = (
                            n_q_disk > 1 and _eigh_budget > 0.0 and _res_est > _eigh_budget
                        )
                        _eigh_peak_est = (
                            (min(_host_local_peak, _host_dist_peak)
                             if _host_local_ok else _host_dist_peak)
                            if _will_1q_spill else _res_est
                        )
                        _eigh_host_growth = (
                            0.0 if (_will_1q_spill and _c_disk_spill)
                            else (_eigh_qm if _will_1q_spill else 0.0)
                        )
                    if not _is_cpu_mesh:
                        _eigh_room = float(max(0, int(_fit_stage_plan.entry_room_bytes)))
                    psi_nmu_parent = None
                    psi_mun_parent = None
                _charge_pad_mask = (
                    (~np.asarray(mu_basis.active_mask, dtype=bool))
                    if (v == 0 and need_pad_diag and mu_basis is not None)
                    else None
                )
                try:
                    with _vacate_psi_faces(
                        _vac_carrier,
                        mesh_xy,
                        estimated_peak_with_f=_eigh_peak_est,
                        budget_bytes=_eigh_budget,
                        pending_host_growth_bytes=_eigh_host_growth,
                        room_bytes=_eigh_room,
                        stage_label="zeta_fit.cholesky (eigh)",
                    ):
                        try:
                            _factor = factor_c_q(
                                C_q_flat, mesh_xy, vertex_mu_L=v,
                                n_rmu_logical=(
                                    int(n_rmu)
                                    if (v == 0 and _charge_pad_mask is not None)
                                    else n_rmu_solve
                                ),
                                pad_mask=_charge_pad_mask,
                                solver_kind=_kind,
                                zeta_rcond=zeta_rcond, consume=(v == 0),
                                return_q_host_spill=_c_host_staged,
                                use_disk_spill=_c_disk_spill,
                                disk_spill_dir=_c_disk_dir,
                                stage_plan=_fit_stage_plan)
                        except BaseException:
                            # Release C_q_flat BEFORE vacate_psi_faces.__exit__ restores psi_nmu to GPU.
                            _release_host_spill(C_q_flat)
                            raise
                finally:
                    if _vac_carrier is not None:
                        psi_nmu_parent = _vac_carrier.psi_nmu
                        psi_mun_parent = _vac_carrier.psi_mun
                if v == 0:
                    # The charge cut's kept rank, read on the host by its report.
                    _charge_rank = cplus.take_rank()
                # The charge factor is one array (or QHostSpill/QDiskSpill); a current factor is (factor, piv).
                L_q, lu_piv = _factor if v != 0 else (_factor, None)
                if v != 0 and lu_piv is None:
                    _kind = 'inverse'      # the mesh route: C⁻¹ on the face (core.transverse_factor_layout)
                _is_b_host = _is_q_spill(L_q)
                if not _is_b_host:
                    timing.stage_wait(L_q)
                log.debug(f"  μ_L={v} factor: {_kind} -> "
                         f"{'hoisted pivoted LU' if lu_piv is not None else 'C^-1 on the face' if _kind == 'inverse' else 'B staged (QSpill)' if _is_b_host else 'B on the face'} "
                         f"{tuple(L_q.shape)}, back-solve {'on the q owners' if lu_piv is not None else 'on the face'}")
            with timing.section("zeta_fit.factor_residency"):
                L_q, lu_piv = zeta_factor_resident(
                    L_q, lu_piv, mesh_xy, solver_kind=_kind)
            del C_q_flat

            # zeta_q.h5 carries the source WFN's mf_header verbatim and an
            # isdf_header with the ζ-specific metadata.  SlabIO(mode='w') creates
            # the inode collectively so H5Fcreate applies the Lustre striping
            # hints (a rank-0 h5py create took the directory default: 1 stripe,
            # one ROMIO aggregator at P>1, measured 2026-08-07); rank 0 then
            # appends both header groups with mode='a'.  The ζ dataset is appended
            # after the loop, one file at a time (_fit_mubatch).
            if _write_file:
                path = output_files[v]
                _isdf_hdr = IsdfHeader.build(
                    r_mu_fft_idx=_cent_idx_np, fft_grid=meta.fft_grid,
                    lattice=meta.mu_basis.lattice,
                    density='scalar' if v == 0 else 'current', vertex_mu_L=v,
                    zeta_layout='G_flat', gvec_components=_gflat_gvec_components,
                    ngk_per_q=_gflat_ngk_per_q, zeta_cutoff_ry=float(zeta_cutoff_ry))
                _ngk_max_est = int(np.max(_gflat_ngk_per_q)) if np.size(_gflat_ngk_per_q) else 1
                _zeta_expected_bytes = (
                    16 * max(1, int(q_irr_frac.shape[0]))
                    * max(1, int(n_rmu_solve))
                    * max(1, _ngk_max_est)
                )
                with timing.section("zeta_fit.write_headers"):
                    with SlabIO(path, mode='w', mesh=mesh_xy,
                                expected_bytes=_zeta_expected_bytes):
                        pass
                    def headers():
                        copy_mf_header(_wfn_src_path, path, dst_mode='a')
                        write_isdf_header(path, _isdf_hdr, mode='a')
                    from common.collectives import rank0_transaction
                    rank0_transaction(path, stage="zeta_fit_headers", write=headers)
            channels.append(ZetaChannel(v, L_q, lu_piv, _kind, _write_file, output_files[v]))
        del _face_gemm
        if (_parent_psi_spilled or hasattr(parent_psi, "restore")) and precomputed_zstores is None:
            with timing.section("zeta_fit.restore_parent_psi"):
                parent_psi = parent_psi.restore()

        _charge_rank_text = None
        if _charge_rank is not None:
            from isdf import cplus
            _charge_rank_text = cplus.rank_text(_charge_rank)
        _parent_psi_for_fit = parent_psi
        if (release_host_psi and _parent_psi_for_fit is not None
                and getattr(_parent_psi_for_fit, "host_tiles", None)):
            # Drop the extra single-device host_tile alias so parent_psi.release()
            # reclaims the host tiles immediately at the end of the mu-batch loop.
            _parent_psi_for_fit = _parent_psi_for_fit._replace(host_tile=None)
        parent_psi = None
        _mubatch_stage_plan = (
            _fit_stage_plan.with_updates(
                entry_room_bytes=max(0, int(_fit_stage_plan.entry_room_bytes) - int(_psi_g_bytes))
            )
            if _parent_psi_spilled else _fit_stage_plan
        )
        t_mb0 = time.perf_counter()
        zetas, n_run, n_total = _fit_mubatch(
            wfn=wfn, meta=meta, centroid_indices=centroid_indices,
            mesh_xy=mesh_xy, plan=mubatch_plan, parent_psi=_parent_psi_for_fit,
            band_range_full=band_range_full, bispinor=bispinor,
            bispinor_lift=bispinor_lift, k_unfold_plan=k_unfold_plan,
            weight_l_face=weight_l_face, weight_r_face=weight_r_face,
            channels=channels,
            vertex_terms=_vertex_terms,
            distrib_la_batched_route=distrib_la_batched_route,
            n_rmu_solve=n_rmu_solve, q_irr_full_idx=q_irr_full_idx,
            q_neg_idx=_q_neg_idx, q_frac=q_irr_frac,
            sphere_idx=_gflat_sphere_idx_padded, ngk_per_q=_gflat_ngk_per_q,
            mu_basis=mu_basis, gvec_components=_gflat_gvec_components,
            scratch_dir=os.path.dirname(os.path.abspath(output_files[vertices[0]])),
            print_fn=print_fn, defer_zeta_write=defer_zeta_write,
            precompiled_route_g=_precompiled_route_g,
            precomputed_tables=_precomputed_tables,
            precompile_n_keep=_precompile_n_keep,
            precompile_sym=sym,
            precompile_v_host_spill=bool(
                precompile_v_host_spill or getattr(mubatch_plan, "b_host_staged", False)
            ),
            charge_rank_text=_charge_rank_text,
            release_host_psi=release_host_psi,
            precomputed_zstores=precomputed_zstores,
            psi_nmu_parent=psi_nmu_parent,
            stage_plan=_mubatch_stage_plan)
        _parent_psi_for_fit = None
    except BaseException:
        _release_fit_channels_and_zstores(
            channels,
            precomputed_zstores,
            precompiled_route_g=_precompiled_route_g,
            parent_psi=parent_psi,
            parent_psi_for_fit=_parent_psi_for_fit,
            parent_psi_spilled=_parent_psi_spilled,
        )
        raise
    finally:
        _drain_precompiled_futures(_precompiled_route_g)
    # ``isdf_header/zeta_is_done`` is the file's own claim that the writer
    # finished.
    for ch in channels:
        if zetas[ch.vertex].pending_file is not None:
            zetas[ch.vertex].pending_file["complete"] = True
        elif ch.write:
            from file_io.isdf_header import mark_zeta_done
            from common.collectives import rank0_transaction
            rank0_transaction(ch.output_file, stage="zeta_fit_complete",
                              write=lambda: mark_zeta_done(ch.output_file))
    _track_peak_mb = 0
    try:
        _st = jax.local_devices()[0].memory_stats() or {}
        _track_peak_mb = int(_st.get("peak_bytes_in_use", 0) or 0)
    except (AttributeError, IndexError, NotImplementedError, RuntimeError, TypeError, ValueError) as _mem_exc:
        log.debug("fit_zeta_to_h5: device memory_stats() unavailable: %s", _mem_exc)
    log.debug(f"  Zeta output μ_L={list(vertices)} (n_q_disk={n_q_disk}, "
             f"n_rmu={n_rmu}); μ-batch fit {time.perf_counter() - t_mb0:.1f}s, "
             f"device peak {_track_peak_mb / 1e9:.2f} GB")
    return _track_peak_mb, zetas


# ===========================================================================
# Tier 3: Single-WFN-read interleaved right-window passes -> ZStore(s)
# ===========================================================================

def _resolve_tier3_r_splits(
    b_l_end: int, b_r_end: int, n_r_passes: int, *,
    b_read_start: int, chunk_w: int,
    r_pass_splits: list[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    """Build a disjoint ordered partition of ``[b_l_end, b_r_end)`` for Tier 3."""
    b_l_end = int(b_l_end)
    b_r_end = int(b_r_end)
    if r_pass_splits is not None:
        splits = [(int(a), int(b)) for a, b in r_pass_splits]
        if not splits:
            raise ValueError("r_pass_splits must be non-empty")
        cur = b_l_end
        for idx, (a, b) in enumerate(splits):
            if a != cur or b < a or (idx > 0 and b == a):
                raise ValueError(
                    f"r_pass_splits must be a contiguous partition of "
                    f"[{b_l_end}, {b_r_end}) (optional empty pass 0 for R_1==L); got {splits!r}")
            cur = b
        if cur != b_r_end:
            raise ValueError(
                f"r_pass_splits ends at {cur}, expected {b_r_end}: {splits!r}")
        return splits
    nb_extra = b_r_end - b_l_end
    if nb_extra <= 0:
        return []
    M = max(1, int(n_r_passes))
    if M == 1:
        return [(b_l_end, b_r_end)]
    if nb_extra == 1:
        # Pass 0: R_1 = L (empty extra, include_l_in_r=1.0); Pass 1: the single extra band.
        return [(b_l_end, b_l_end), (b_l_end, b_r_end)]
    M = min(M, nb_extra)
    cuts = [b_l_end] + [b_l_end + (nb_extra * m) // M for m in range(1, M)] + [b_r_end]
    cw = max(1, int(chunk_w))
    if nb_extra >= 2 * cw:
        # Align interior boundaries to WFN read-chunk edges when wide enough so
        # g_chunk is consumed cleanly without mid-chunk straddling.
        for m in range(1, M):
            snapped = int(b_read_start) + int(round((cuts[m] - int(b_read_start)) / cw)) * cw
            if cuts[m - 1] < snapped < cuts[m + 1]:
                cuts[m] = snapped
    return [(cuts[m], cuts[m + 1]) for m in range(M)]


class _Tier3ChannelRunner:
    """Compiled Tier-3 route-G kernel + ZStore(s) for one channel family (charge or current)."""

    def __init__(
        self,
        *,
        wfn,
        meta,
        centroid_indices,
        mesh_xy: Mesh,
        plan,
        k_unfold_plan,
        vertices: tuple[int, ...],
        vertex_terms,
        q_irr_full_idx,
        q_neg_idx,
        q_frac,
        sphere_idx,
        ngk_per_q,
        gvec_components,
        scratch_dir: str,
        sidx_np: np.ndarray,
        ngk_c: int,
        nb_l_car: int,
        nb_r_car: int,
        is_host_passes: bool,
        ns_out: int,
        zero_small_spinors: bool = False,
        zstore_placement: str | None = None,
        symmetric_mode: bool = False,
        host_budget_cap: float | None = None,
        acc_face_shape: tuple[int, int, int, int] | None = None,
        fin_face_shape: tuple[int, int, int, int] | None = None,
        stage_plan=None,
        room_bytes: int | None = None,
    ):
        from isdf import zeta_mubatch as zmb
        from common.wfn_transforms import psi_cylinder_tables
        from gw.gflat_memory_model import (
            log_mubatch_plan, route_g_plane_chunk, zstore_layout, _ZSTORE_HOST_FRAC,
        )
        from runtime.aot_memory import (
            agreed_chunk, cached_compile, check_chunk, compiled_new_bytes, step_up,
        )
        from runtime.padding import mesh_divisor, padded_axis
        from common.gpu_utils import device_budget_bytes
        from lxkit import memory
        from common.stage_plan import ensure_stage_plan as _ensure_stage_plan
        stage_plan = _ensure_stage_plan(
            "isdf.tier3_runner", mesh_xy=mesh_xy, stage_plan=stage_plan, room_bytes=room_bytes,
        )

        self.mesh_xy = mesh_xy
        self.meta = meta
        self.plan = plan
        self.vertices = tuple(int(v) for v in vertices)
        self.is_host_passes = bool(is_host_passes)
        self.ns_out = int(ns_out)
        self.zero_small_spinors = bool(zero_small_spinors)
        self.nb_l_car = int(nb_l_car)
        self.nb_r_car = int(nb_r_car)
        self.symmetric_mode = bool(symmetric_mode)

        P_ = int(mesh_divisor(mesh_xy))
        self.P = P_
        nk = int(meta.nk_tot)
        mu_pad = int(meta.n_rmu_padded)
        fft_grid = tuple(int(v) for v in meta.fft_grid)
        axis = int(np.argmax(fft_grid))
        Q = int(sphere_idx.shape[0])
        ngkmax = int(sphere_idx.shape[1])
        kgrid = tuple(int(v) for v in meta.kgrid)
        n_par = int(sidx_np.shape[0])
        ngk_l = int(ngk_c) // P_
        self.ngk_l = ngk_l
        self.rep = NamedSharding(mesh_xy, P())
        self.rank_sh = NamedSharding(mesh_xy, P(('x', 'y')))
        self.q_sel_arr = (
            np.arange(nk, dtype=np.int32) if q_irr_full_idx is None
            else np.asarray(q_irr_full_idx, dtype=np.int32)
        )
        self.q_neg_idx = q_neg_idx
        self.q_axis = padded_axis(Q, P_, name="μ-batch stored q rows")
        self.g_axis = padded_axis(ngkmax, int(plan.g_tile), name="μ-batch ζ-sphere G tiles")

        kv = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
        kin = np.rint(kv * np.asarray(kgrid)).astype(int) % np.asarray(kgrid)
        if not np.array_equal(np.ravel_multi_index(kin.T, kgrid), np.arange(nk)):
            raise ValueError("Tier-3 runner: full-BZ rows are not in C-order k-grid layout")
        kpar = np.asarray(k_unfold_plan.k_parent_frac, dtype=np.float64)
        self.use_psi_face = (
            acc_face_shape is not None
            and int(acc_face_shape[0]) == n_par
            and int(acc_face_shape[2]) >= self.ns_out
            and int(acc_face_shape[3]) == mu_pad
        )
        self._face_is_packed = (getattr(meta, "mu_basis", None) is not None)
        self._acc_face_shape = tuple(int(v) for v in acc_face_shape) if self.use_psi_face else None
        self._fin_face_shape = (
            tuple(int(v) for v in (fin_face_shape if fin_face_shape is not None else acc_face_shape))
            if self.use_psi_face else None
        )
        self._main_face_layout = "nmu" if self.symmetric_mode else "acc_yx"
        self._main_face_shape = (
            self._fin_face_shape if self.symmetric_mode else self._acc_face_shape
        )
        self._diag_face_layout = "acc_yx"
        self._diag_face_shape = self._acc_face_shape
        self._active_psi_face = None
        self._active_face_b0_l: int = 0
        self._active_face_b0_r: int = 0
        if self.use_psi_face:
            self.g3 = None
            self.x_cent = None
        else:
            g3, x_cent = route_g_sample_operands(
                sidx_np, fft_grid, centroid_indices, k_unfold_plan.lattice)
            self.g3 = _device_put_process_local(
                g3, NamedSharding(mesh_xy, P(None, ('x', 'y'), None)))
            self.x_cent = x_cent
        self.canon = np.asarray(k_unfold_plan.layout.axis.packed_to_canonical)
        self.kpar_dev = _device_put_process_local(kpar, self.rep)

        pslot, phase, anti = zmb.typed_child_G_tables(
            k_unfold_plan, fft_grid=fft_grid, lattice=k_unfold_plan.lattice,
            sphere_par=sidx_np,
            gvec_child=np.asarray(wfn.gvecs(k="full_bz")),
            ngk_child=np.asarray(wfn.ngk_valid(k="full_bz")), k_child=kv)
        self.unf = tuple(_device_put_process_local(np.asarray(a), self.rep) for a in (
            np.asarray(k_unfold_plan.irr_idx, np.int32),
            np.asarray(k_unfold_plan.sym_idx, np.int32), anti,
            np.asarray(k_unfold_plan.spin_action_full, np.complex128), pslot, phase, kv))
        cyl = psi_cylinder_tables(
            wfn.box_index(k="full_bz"), fft_grid, axis, ngkmax=int(wfn.ngkmax))
        zt = zmb.zeta_plane_tables(gvec_components, ngk_per_q, fft_grid, axis, self.g_axis)
        plane_from_col = np.asarray(jax.device_get(cyl[2]))
        self.tabs = (
            tuple(_device_put_process_local(np.asarray(a), self.rep) for a in cyl[:2]),
            tuple(_device_put_process_local(a, self.rep) for a in zt),
        )

        # Build abstract args for single upfront compile + check_chunk + step_up.
        S = jax.ShapeDtypeStruct
        g_sh = NamedSharding(mesh_xy, P(None, None, None, ('x', 'y')))
        d_own_sh = NamedSharding(mesh_xy, P(None, None, ('x', 'y'), None, None))
        if not self.is_host_passes:
            psi_abs_lr = (
                S((n_par, self.nb_l_car, self.ns_out, int(ngk_c)), jnp.complex128, sharding=g_sh),
                S((n_par, self.nb_r_car, self.ns_out, int(ngk_c)), jnp.complex128, sharding=g_sh),
            )
            psi_abs_diag = S((n_par, self.nb_l_car, self.ns_out, int(ngk_c)), jnp.complex128, sharding=g_sh)
        wl_abs = S((self.nb_l_car,), jnp.float64, sharding=self.rep)
        wr_abs = S((self.nb_r_car,), jnp.float64, sharding=self.rep)
        inc_abs = S((), jnp.float64, sharding=self.rep)

        def _abs_launch(mb_loc, *, diag: bool = False):
            lt_abs = tuple(
                S(a.shape, a.dtype, sharding=self.rank_sh)
                for a in (mb_loc.left_perm[0], mb_loc.left_L[0])
            )
            if self.is_host_passes:
                n_lr_loc = 1 if diag else 2
                d_abs = S(
                    (n_par, self.ns_out, P_ * n_lr_loc * int(mb_loc.c), self.ns_out, int(ngk_c) + 1),
                    jnp.complex128, sharding=d_own_sh)
                return (d_abs, self.kpar_dev, *self.tabs, self.unf, lt_abs)
            live_abs = S((int(mb_loc.b),), jnp.float64, sharding=self.rep)
            if self.use_psi_face:
                face_lay = self._diag_face_layout if diag else self._main_face_layout
                face_sh_shape = self._diag_face_shape if diag else self._main_face_shape
                face_spec = (
                    P(None, None, None, ('y', 'x')) if face_lay == "acc_yx"
                    else P(None, 'x', None, 'y')
                )
                face_abs = S(face_sh_shape, jnp.complex128, sharding=NamedSharding(mesh_xy, face_spec))
                slots_abs = S((int(mb_loc.b),), jnp.int32, sharding=self.rep)
                i32_abs = S((), jnp.int32, sharding=self.rep)
                if diag:
                    return (psi_abs_diag, wl_abs, wl_abs, self.kpar_dev, face_abs,
                            (slots_abs, i32_abs), live_abs, *self.tabs, self.unf, lt_abs)
                return (psi_abs_lr, wl_abs, wr_abs, self.kpar_dev, face_abs,
                        (slots_abs, i32_abs, i32_abs), live_abs, *self.tabs, self.unf, lt_abs, inc_abs)
            xmu_abs = S((int(mb_loc.b), 3), jnp.float64, sharding=self.rep)
            if diag:
                return (psi_abs_diag, wl_abs, wl_abs, self.kpar_dev, self.g3,
                        xmu_abs, live_abs, *self.tabs, self.unf, lt_abs)
            return (psi_abs_lr, wl_abs, wr_abs, self.kpar_dev, self.g3,
                    xmu_abs, live_abs, *self.tabs, self.unf, lt_abs, inc_abs)

        builds = {}

        def _make_planes_args(mb_loc, c_out_loc, n_blk_loc, *, diag: bool = False):
            return dict(
                mesh=mesh_xy, kgrid=kgrid, fft_grid=fft_grid, ns=self.ns_out, b=int(mb_loc.b),
                q_sel=self.q_sel_arr, q_axis=self.q_axis,
                q_neg=(None if diag else self.q_neg_idx), qvec_frac=q_frac,
                n_col=int(cyl[0].shape[1]), n_s=int(cyl[0].shape[2]),
                plane_from_col=plane_from_col, n_pg=int(plan.r_sub),
                axis=axis, n_src=n_par, vertices=self.vertices,
                c_out=c_out_loc, n_blk=n_blk_loc,
                vertex_terms=vertex_terms,
                equal_windows=bool(diag), zc_static=zt[0],
            )

        self.on_grid = (tuple(int(v) for v in k_unfold_plan.lattice) == fft_grid)

        def _make_kern_args(mb_loc, c_out_loc, n_blk_loc, *, diag: bool = False):
            pa = _make_planes_args(mb_loc, c_out_loc, n_blk_loc, diag=diag)
            ka = dict(
                pa,
                n_pc=int(plan.p_chunk(int(mb_loc.b))),
                split_lr_psi=(not diag),
                use_psi_face=self.use_psi_face,
                face_layout=(self._diag_face_layout if diag else self._main_face_layout),
                dynamic_band_offset=self.use_psi_face,
                zero_small_spinors=self.zero_small_spinors,
                on_grid=self.on_grid,
            )
            return ka

        def build(c_max, n_blk=None):
            mb_loc = zmb.best_owner_orbit_batches(k_unfold_plan, mu_pad, P_, c_max=int(c_max))
            c_out_loc, n_blk_ = route_g_plane_chunk(plan, int(mb_loc.c), P_)
            n_blk_loc = n_blk_ if n_blk is None else int(n_blk)
            ka = _make_kern_args(mb_loc, c_out_loc, n_blk_loc, diag=False)
            if self.is_host_passes:
                kern = zmb.make_route_g_planes_kernel(
                    **_make_planes_args(mb_loc, c_out_loc, n_blk_loc, diag=False))
            else:
                kern = zmb.make_route_g_kernel(**ka)
            with timing.section("zeta_fit.mubatch.compile"):
                comp = cached_compile(kern, *_abs_launch(mb_loc, diag=False))
            builds[int(c_max)] = (mb_loc, c_out_loc, n_blk_loc, ka, kern, comp)
            return comp

        pipe_room_t3 = None

        def _extra_t3(c_val, compiled):
            rows_bytes = int(compiled.memory_analysis().output_size_in_bytes)
            if not self.is_host_passes:
                return rows_bytes
            rec = builds.get(int(c_val))
            mb_c = (rec[0] if rec is not None
                    else zmb.best_owner_orbit_batches(k_unfold_plan, mu_pad, P_, c_max=int(c_val)))
            n_pc_c = int(plan.p_chunk(int(mb_c.b)))
            nb_c_1_c, nb_c_2_c = zmb.route_g_band_chunk_widths(
                n_pc=n_pc_c, ns=self.ns_out, b=int(mb_c.b), ngk_l=ngk_l,
                nb_tot=self.nb_l_car, nb_r_tot=self.nb_r_car,
                split_lr_psi=True, psi_source='host',
                room_bytes=pipe_room_t3)
            d_bytes_c = 16 * n_par * self.ns_out * (2 * int(mb_c.c)) * self.ns_out * (int(ngk_c) + 1)
            s0_peak_c = zmb.route_g_host_stage0_peak_bytes(
                n_src=n_par, n_pc=n_pc_c, ns=self.ns_out, b=int(mb_c.b), c=int(mb_c.c),
                ngk_l=ngk_l, P=P_, nb_c_max=max(nb_c_1_c, nb_c_2_c),
                equal_windows=False, rows_bytes=rows_bytes,
                fft_box_vol=(0 if self.use_psi_face else int(np.prod(fft_grid))))
            return max(d_bytes_c + rows_bytes, s0_peak_c - compiled_new_bytes(compiled))

        n_pg_plan = int(plan.r_sub)
        at = lambda c: plan.working_set(P_ * c, n_pg_plan, *route_g_plane_chunk(plan, c, P_))
        ws0 = plan.working_set(0, n_pg_plan, 0, 1)
        c_min = int(plan.min_c)
        c_plan = max(c_min, int(plan.b) // P_)
        slope = (at(c_plan) - at(c_min)) / (c_plan - c_min) if c_plan > c_min else 0.0
        with timing.section("zeta_fit.mubatch.memcheck"):
            planned = build(c_plan)
            device_budget_bytes()
            room = int(stage_plan.entry_room_bytes)
            pipe_room_t3 = int(stage_plan.bucketed_room_bytes)
            chk = check_chunk(
                c_plan, build=build, stage="zeta route-G Tier-3 mu batch",
                minimum=c_min, fixed=at(c_plan) - c_plan * slope - ws0,
                per_unit=slope, room=room, compiled=planned,
                extra=_extra_t3)
        agreed = chk.chunk
        mb, c_out, n_blk, kern_args, _kernel, batch_ex = builds[agreed]
        n_grp = -(-int(plan.n_planes) // n_pg_plan)
        check_bytes = chk.price if chk.recompiled else chk.compiled_bytes
        n_run_blk, batch_ex = step_up(
            n_blk, n_grp, compiled=batch_ex,
            snap=lambda v: v if v < 2 else -(-n_grp // (-(-n_grp // (v - 1)) - 1)),
            build=lambda n: build(agreed, n_blk=n), room=room,
            figure=lambda ex: compiled_new_bytes(ex, extra=_extra_t3(agreed, ex)),
            stage="zeta route-G Tier-3 mu batch, plane blocks",
            initial_bytes=check_bytes)
        fit_new_bytes = compiled_new_bytes(batch_ex, extra=_extra_t3(agreed, batch_ex))
        memory.book(memory.priced(
            fit_new_bytes, "route-G Tier-3 mu batch executable", increment=True))
        if n_run_blk != n_blk:
            kern_args = dict(kern_args, n_blk=n_run_blk)
            n_blk = n_run_blk
        builds.clear()

        self.mb = mb
        self.c_out = int(c_out)
        self.n_blk = int(n_blk)
        self.kern_args = kern_args
        self.batch_executable = batch_ex
        self.host_pipeline = None
        self.diag_executable = None
        self.diag_host_pipeline = None
        self.diag_kern_args = None
        if self.is_host_passes:
            self.host_pipeline = zmb.RouteGHostPipeline(
                mesh=mesh_xy, fft_grid=fft_grid, ns=self.ns_out, b=int(mb.b),
                n_src=n_par, n_pc=int(kern_args['n_pc']), ngk_l=ngk_l,
                nb_l_tot=self.nb_l_car, planes_ex=batch_ex,
                equal_windows=False, split_lr_psi=True, nb_r_tot=self.nb_r_car,
                use_psi_face=self.use_psi_face,
                psi_face_shape=self._main_face_shape,
                face_layout=self._main_face_layout,
                zero_small_spinors=self.zero_small_spinors,
                on_grid=self.on_grid,
                room_bytes=pipe_room_t3,
            )
        if self.symmetric_mode:
            self.diag_kern_args = _make_kern_args(mb, self.c_out, self.n_blk, diag=True)
            if self.is_host_passes:
                diag_kern = zmb.make_route_g_planes_kernel(
                    **_make_planes_args(mb, self.c_out, self.n_blk, diag=True))
            else:
                diag_kern = zmb.make_route_g_kernel(**self.diag_kern_args)
            self.diag_executable = cached_compile(diag_kern, *_abs_launch(mb, diag=True))
            if self.is_host_passes:
                self.diag_host_pipeline = zmb.RouteGHostPipeline(
                    mesh=mesh_xy, fft_grid=fft_grid, ns=self.ns_out, b=int(mb.b),
                    n_src=n_par, n_pc=int(kern_args['n_pc']), ngk_l=ngk_l,
                    nb_l_tot=self.nb_l_car, planes_ex=self.diag_executable,
                    equal_windows=True, split_lr_psi=False,
                    use_psi_face=self.use_psi_face,
                    psi_face_shape=self._diag_face_shape,
                    face_layout=self._diag_face_layout,
                    zero_small_spinors=self.zero_small_spinors,
                    on_grid=self.on_grid,
                    room_bytes=pipe_room_t3,
                )

        b = int(mb.b)
        host_budget = min(
            plan.host_budget_bytes,
            float(stage_plan.host_budget_bytes) * (float(_ZSTORE_HOST_FRAC) / 0.90),
        )
        if host_budget_cap is not None:
            host_budget = max(0.0, min(host_budget, float(host_budget_cap)))
        if jax.default_backend() == 'cpu':
            fit_host_bytes = -agreed_chunk(-int(fit_new_bytes))
            host_budget = max(0.0, min(host_budget, float(room))
                              - fit_host_bytes)
        store_bytes, placement = zstore_layout(
            Q, int(mb.n_batch) * b, int(self.g_axis.carrier),
            n_vertex=len(self.vertices), n_ranks=P_, host_budget_bytes=host_budget)
        from common.collectives import tier_pin_policy as _t3_tier_pin
        if zstore_placement is not None:
            placement = str(zstore_placement)
        elif _t3_tier_pin() == "host" and placement == "disk":
            placement = "host"
        self.resolved_plan = replace(
            plan, b=b, n_batch=int(mb.n_batch), c_out=self.c_out, n_blk=self.n_blk,
            store_bytes=store_bytes, placement=placement, host_budget_bytes=host_budget)
        log_mubatch_plan(
            self.resolved_plan, summary=True,
            fit="transverse" if self.vertices != (0,) else "charge" if int(meta.nspinor) == 4 else None)
        self.stores = {
            v: zmb.ZStore(
                mesh=mesh_xy, q_axis=self.q_axis, mu_pad=mu_pad, g_axis=self.g_axis, b=b,
                placement=placement, packed_from_slot=mb.slot_of_packed,
                n_batch=int(mb.n_batch),
                scratch_path=os.path.join(
                    scratch_dir,
                    "zeta_Z_store.scratch.h5" if v == 0 else f"zeta_Z_store_mu{v}.scratch.h5"))
            for v in self.vertices
        }
        self._store_list = [self.stores[v] for v in self.vertices]

    def _prepare_device_psi(self, arr):
        """Adapt a 4-spinor device slab for a 2-spinor or LARGE_BLOCK_LIFT charge channel."""
        ns_in = int(arr.shape[2])
        if ns_in == self.ns_out and not self.zero_small_spinors:
            return arr
        if self.ns_out < ns_in:
            from .gw_init import _slice_charge_spinors
            return _slice_charge_spinors(self.mesh_xy)(arr)
        # LARGE_BLOCK_LIFT: zero spinors 2: without donating shared slab.
        from .gw_init import _zero_small_spinors_copy
        return _zero_small_spinors_copy(self.mesh_xy)(arr)

    def set_live_face(self, psi_face, *, face_b0_l: int = 0, face_b0_r: int = 0) -> None:
        """Bind the active Stage-0 centroid face accumulator/array for the next ``run_pass``."""
        self._active_psi_face = psi_face
        self._active_face_b0_l = int(face_b0_l)
        self._active_face_b0_r = int(face_b0_r)

    def _batch_operands(self, beta: int):
        slots = self.mb.mu[beta].astype(np.int32)
        live = (slots >= 0).astype(np.float64)
        lt = tuple(
            _device_put_process_local(a, self.rank_sh)
            for a in (self.mb.left_perm[beta], self.mb.left_L[beta])
        )
        if self.use_psi_face:
            face_slots = (
                slots if self._face_is_packed
                else np.where(slots >= 0, self.canon[np.clip(slots, 0, None)], -1).astype(np.int32)
            )
            return (_device_put_process_local(face_slots, self.rep),
                    _device_put_process_local(live, self.rep), lt)
        xmu = self.x_cent[self.canon[np.clip(slots, 0, None)]] * live[:, None]
        return (_device_put_process_local(xmu, self.rep),
                _device_put_process_local(live, self.rep), lt)

    def take_stores(self) -> dict:
        """Transfer ownership of populated ``ZStore`` instances to caller and detach from runner."""
        stores = self.stores
        self.stores = {}
        self._store_list = []
        return stores

    def close(self) -> None:
        """Release host pipelines and close any un-transferred ``ZStore`` scratch handles."""
        first_err: BaseException | None = None
        if self.host_pipeline is not None:
            try:
                self.host_pipeline.close()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if self.diag_host_pipeline is not None:
            try:
                self.diag_host_pipeline.close()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        stores = self.stores
        self.stores = {}
        self._store_list = []
        for st in list(stores.values()):
            if st is not None and hasattr(st, "close"):
                try:
                    st.close()
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc
        if first_err is not None:
            raise first_err

    def run_pass(
        self,
        *,
        l_len: int,
        r_len: int,
        psi_l,
        psi_r,
        include_l_in_r: float,
        accumulate: bool,
        diag: bool = False,
        pass_idx: int = 0,
        n_passes: int = 1,
    ) -> None:
        """Execute one Tier-3 outer pass over all μ-batches and accumulate into ZStore(s)."""
        from common.progress import LoopProgress

        n_batch = int(self.mb.n_batch)
        w_l = np.zeros((self.nb_l_car,), dtype=np.float64)
        w_l[:int(l_len)] = 1.0
        w_l_dev = _device_put_process_local(w_l, self.rep)

        _ch_tag = (
            "" if tuple(self.vertices) == (0,)
            else f" (mu_L={','.join(str(v) for v in self.vertices)})"
        )
        _pass_title = f"ISDF Tier-3 pass {int(pass_idx) + 1}/{int(n_passes)}{_ch_tag}"
        _pass_prog = LoopProgress(
            n_batch,
            title=_pass_title,
            item_name="mu-batch",
            max_updates=min(n_batch, 10),
            quiet_single=True,
        )
        _active_pipe = (
            (self.diag_host_pipeline if diag else self.host_pipeline)
            if self.is_host_passes else None
        )
        _h2d_b0 = _active_pipe.h2d_bytes if _active_pipe is not None else 0
        _h2d_c0 = _active_pipe.h2d_chunks if _active_pipe is not None else 0
        _h2d_s0 = _active_pipe.h2d_enqueue_s if _active_pipe is not None else 0.0

        pending = None
        rows = None
        _pass_failed = False
        active_face = self._active_psi_face
        fb0_l = int(self._active_face_b0_l)
        fb0_r = int(self._active_face_b0_r)
        if self.use_psi_face and active_face is None:
            raise RuntimeError(
                "_Tier3ChannelRunner.run_pass: use_psi_face=True requires set_live_face() "
                "before calling run_pass"
            )
        _st0_rank_local_lookahead = (
            len(self._store_list) == 1
            and bool(getattr(self._store_list[0], "_is_rank_local_disk", False))
            and float(self.resolved_plan.hwm_bytes) <= float(self.resolved_plan.budget_bytes)
        )
        _single_async_pass = (
            len(self._store_list) == 1
            and (not accumulate)
            and getattr(self._store_list[0], "placement", "") == "disk"
            and bool(getattr(self._store_list[0], "async_write_enabled", False))
            and (not _st0_rank_local_lookahead)
        )
        try:
            with timing.section("zeta_fit.tier3.pass"):
                if diag:
                    if self.is_host_passes:
                        if self.use_psi_face:
                            def launch(beta):
                                slots_d, live_d, lt = self._batch_operands(beta)
                                return self.diag_host_pipeline.run_batch(
                                    psi_l, w_l_dev, w_l_dev, self.kpar_dev, None,
                                    None, live_d, *self.tabs, self.unf, lt,
                                    l_len=int(l_len),
                                    zero_small_spinors=self.zero_small_spinors,
                                    psi_nmu_parent=active_face,
                                    slots=slots_d,
                                    face_b0_l=fb0_l,
                                )
                        else:
                            def launch(beta):
                                xmu_d, live_d, lt = self._batch_operands(beta)
                                return self.diag_host_pipeline.run_batch(
                                    psi_l, w_l_dev, w_l_dev, self.kpar_dev, self.g3,
                                    xmu_d, live_d, *self.tabs, self.unf, lt,
                                    l_len=int(l_len),
                                    zero_small_spinors=self.zero_small_spinors,
                                )
                    else:
                        psi_op = self._prepare_device_psi(psi_l)
                        if self.use_psi_face:
                            fb0_l_dev = _device_put_process_local(np.int32(fb0_l), self.rep)

                            def launch(beta):
                                slots_d, live_d, lt = self._batch_operands(beta)
                                return self.diag_executable(
                                    psi_op, w_l_dev, w_l_dev, self.kpar_dev, active_face,
                                    (slots_d, fb0_l_dev), live_d, *self.tabs, self.unf, lt)
                        else:
                            def launch(beta):
                                xmu_d, live_d, lt = self._batch_operands(beta)
                                return self.diag_executable(
                                    psi_op, w_l_dev, w_l_dev, self.kpar_dev, self.g3,
                                    xmu_d, live_d, *self.tabs, self.unf, lt)
                else:
                    w_r = np.zeros((self.nb_r_car,), dtype=np.float64)
                    w_r[:int(r_len)] = 1.0
                    w_r_dev = _device_put_process_local(w_r, self.rep)
                    if self.is_host_passes:
                        inc_f = float(include_l_in_r)
                        if self.use_psi_face:
                            def launch(beta):
                                slots_d, live_d, lt = self._batch_operands(beta)
                                return self.host_pipeline.run_batch(
                                    psi_l, w_l_dev, w_r_dev, self.kpar_dev, None,
                                    None, live_d, *self.tabs, self.unf, lt,
                                    host_tiles_r=psi_r,
                                    include_l_in_r=inc_f,
                                    l_len=int(l_len),
                                    r_len=int(r_len),
                                    zero_small_spinors=self.zero_small_spinors,
                                    psi_nmu_parent=active_face,
                                    slots=slots_d,
                                    face_b0_l=fb0_l,
                                    face_b0_r=fb0_r,
                                )
                        else:
                            def launch(beta):
                                xmu_d, live_d, lt = self._batch_operands(beta)
                                return self.host_pipeline.run_batch(
                                    psi_l, w_l_dev, w_r_dev, self.kpar_dev, self.g3,
                                    xmu_d, live_d, *self.tabs, self.unf, lt,
                                    host_tiles_r=psi_r,
                                    include_l_in_r=inc_f,
                                    l_len=int(l_len),
                                    r_len=int(r_len),
                                    zero_small_spinors=self.zero_small_spinors,
                                )
                    else:
                        inc_dev = _device_put_process_local(np.float64(include_l_in_r), self.rep)
                        psi_op = (
                            self._prepare_device_psi(psi_l),
                            self._prepare_device_psi(psi_r),
                        )
                        if self.use_psi_face:
                            fb0_l_dev = _device_put_process_local(np.int32(fb0_l), self.rep)
                            fb0_r_dev = _device_put_process_local(np.int32(fb0_r), self.rep)

                            def launch(beta):
                                slots_d, live_d, lt = self._batch_operands(beta)
                                return self.batch_executable(
                                    psi_op, w_l_dev, w_r_dev, self.kpar_dev, active_face,
                                    (slots_d, fb0_l_dev, fb0_r_dev), live_d, *self.tabs, self.unf, lt, inc_dev)
                        else:
                            def launch(beta):
                                xmu_d, live_d, lt = self._batch_operands(beta)
                                return self.batch_executable(
                                    psi_op, w_l_dev, w_r_dev, self.kpar_dev, self.g3,
                                    xmu_d, live_d, *self.tabs, self.unf, lt, inc_dev)

                _pass_prog.start()
                if _single_async_pass:
                    st0 = self._store_list[0]
                    for beta in range(n_batch):
                        rows = launch(beta)
                        if getattr(st0, "_uses_rank_local_slots", False):
                            rows = (st0.prepare_rows(rows[0], consume=True),)
                        if self.is_host_passes:
                            jax.block_until_ready(rows)
                        r0 = rows[0]
                        rows = None
                        with timing.section("zeta_fit.mubatch.zstore_write"):
                            st0.write_batch(beta, r0, accumulate=False, consume_rows=True)
                        r0 = None
                        _pass_prog.step()
                    with timing.section("zeta_fit.mubatch.zstore_write"):
                        st0.sync()
                elif (
                    accumulate
                    and len(self._store_list) == 1
                    and getattr(self._store_list[0], "placement", "") == "disk"
                    and hasattr(self._store_list[0], "batch_prefetch_session")
                ):
                    st0 = self._store_list[0]
                    with st0.batch_prefetch_session() as _batch_pf_active:
                        if _batch_pf_active and _st0_rank_local_lookahead:
                            # 1-batch GPU/I/O overlap: planes_ex(beta+1) runs on GPU while
                            # write_batch(beta, accumulate=True) runs strip-pipelined D2H + POSIX RMW!
                            def _launch_p2_tiled(beta_i: int):
                                out = launch(beta_i)
                                return (st0.prepare_rows(out[0], consume=True),)

                            if n_batch > 0:
                                st0.prefetch_batch(0)
                                pending = _launch_p2_tiled(0)
                            for beta in range(n_batch):
                                rows = pending
                                if self.is_host_passes:
                                    jax.block_until_ready(rows)
                                if beta + 1 < n_batch:
                                    st0.prefetch_batch(beta + 1)
                                    pending = _launch_p2_tiled(beta + 1)
                                else:
                                    pending = None
                                r0 = rows[0]
                                rows = None
                                with timing.section("zeta_fit.mubatch.zstore_write"):
                                    st0.write_batch(
                                        beta, r0, accumulate=True, consume_rows=True,
                                    )
                                r0 = None
                                _pass_prog.step()
                            with timing.section("zeta_fit.mubatch.zstore_write"):
                                st0.sync()
                        elif _batch_pf_active:
                            if n_batch > 0:
                                st0.prefetch_batch(0)
                            for beta in range(n_batch):
                                rows = launch(beta)
                                if getattr(st0, "_uses_rank_local_slots", False):
                                    rows = (st0.prepare_rows(rows[0], consume=True),)
                                if self.is_host_passes:
                                    jax.block_until_ready(rows)
                                r0 = rows[0]
                                rows = None
                                with timing.section("zeta_fit.mubatch.zstore_write"):
                                    st0.write_batch(
                                        beta, r0, accumulate=True, consume_rows=True,
                                    )
                                r0 = None
                                if beta + 1 < n_batch:
                                    st0.prefetch_batch(beta + 1)
                                _pass_prog.step()
                            with timing.section("zeta_fit.mubatch.zstore_write"):
                                st0.sync()
                        else:
                            pending = launch(0)
                            for beta in range(n_batch):
                                rows = pending
                                if self.is_host_passes:
                                    jax.block_until_ready(rows)
                                pending = launch(beta + 1) if beta + 1 < n_batch else None
                                with timing.section("zeta_fit.mubatch.zstore_write"):
                                    st0.write_batch(beta, rows[0], accumulate=True)
                                rows = None
                                _pass_prog.step()
                            st0.sync()
                else:
                    def _launch_pass_tiled(beta_i: int):
                        out = launch(beta_i)
                        uniq = len({id(x) for x in out}) == len(out)
                        return tuple(
                            st.prepare_rows(r, consume=uniq) if hasattr(st, "prepare_rows") else r
                            for st, r in zip(self._store_list, out)
                        )

                    pending = _launch_pass_tiled(0)
                    for beta in range(n_batch):
                        rows = pending
                        if self.is_host_passes:
                            jax.block_until_ready(rows)
                        pending = _launch_pass_tiled(beta + 1) if beta + 1 < n_batch else None
                        leaf_ids = [
                            id(a) for r_item in rows
                            for a in (r_item if isinstance(r_item, tuple) else (r_item,))
                        ]
                        rows_uniq = len(set(leaf_ids)) == len(leaf_ids)
                        with timing.section("zeta_fit.mubatch.zstore_write"):
                            for st, r in zip(self._store_list, rows):
                                st.write_batch(
                                    beta, r, accumulate=accumulate,
                                    consume_rows=rows_uniq,
                                )
                                if len(self._store_list) > 1:
                                    st.sync()
                        del r
                        rows = None
                        _pass_prog.step()
                    for st in self._store_list:
                        st.sync()
        except BaseException:
            _pass_failed = True
            raise
        finally:
            self._active_psi_face = None
            for _st in self._store_list:
                if hasattr(_st, "_wait_async"):
                    _st._wait_async(suppress_error=_pass_failed)
            if rows is not None:
                jax.block_until_ready(rows)
                rows = None
            if pending is not None:
                jax.block_until_ready(pending)
                pending = None
        _pass_details = ()
        if _active_pipe is not None:
            _dc = _active_pipe.h2d_chunks - _h2d_c0
            if _dc > 0:
                _db = _active_pipe.h2d_bytes - _h2d_b0
                _ds = _active_pipe.h2d_enqueue_s - _h2d_s0
                _pass_details = ((
                    "host psi H2D",
                    f"{_db / 1e9:.2f} GB in {_dc} chunks (enqueue {_ds:.2f} s)",
                ),)
        _pass_prog.finish(details=_pass_details)


def stream_parent_psi_and_zstores(
    *,
    wfn,
    meta,
    centroid_indices,
    mesh_xy: Mesh,
    plan,
    k_unfold_plan,
    band_range_read: tuple[int, int],
    band_range_left: tuple[int, int],
    band_range_right: tuple[int, int],
    vertices: tuple[int, ...],
    vertex_terms,
    q_irr_full_idx,
    q_neg_idx,
    q_frac,
    sphere_idx,
    ngk_per_q,
    gvec_components,
    scratch_dir: str,
    bispinor: bool = False,
    bispinor_lift: str | None = None,
    primary_zero_small_spinors: bool | None = None,
    k_domain: str = "ibz",
    centroid_lattice=None,
    load_meta=None,
    load_centroid_indices=None,
    load_centroid_lattice=None,
    extra_centroid_families=(),
    extra_channel_groups=(),
    on_chunk=None,
    on_g_chunk_observe=None,
    mu_tile_bytes: int = 256 * 2**20,
    zstore_placement: str | None = None,
    r_pass_splits: list[tuple[int, int]] | None = None,
    single_face: bool = False,
    print_fn=print,
    stage_plan=None,
    room_bytes: int | None = None,
):
    """Tier-3 single-WFN-read interleaved centroid face + ZStore builder.

    Reads ``WFN.h5`` ONCE across ``band_range_read``, continuously accumulates
    centroid faces (and Hartree ``on_chunk``) across the full read window
    including any ``[b4_fit, b4_full)`` tail, and executes ``M >= 1`` disjoint
    right-window route-G passes into :class:`ZStore` (host or disk) while
    holding only ``psi_L + psi_R_slab`` in host RAM (``host_passes``) or CPU
    JAX arrays (``device_passes``).
    """
    from types import SimpleNamespace
    from common.psi_G_store import (
        _gslot_insert_kernel, _gslot_zeros_kernel, _mesh_device_coords,
        _pad_sphere_index, load_parent_psi_G,
    )
    from common.collectives import device_put_process_local_cached
    from runtime.padding import mesh_divisor, padded_axis

    P_ = int(mesh_divisor(mesh_xy))
    fft_grid = tuple(int(v) for v in meta.fft_grid)
    n_rtot = int(np.prod(fft_grid))
    k_spec = "ibz" if k_domain == "ibz" else "full_bz"
    n_par = int(wfn.nkpts) if k_spec == "ibz" else int(meta.nk_tot)
    g_axis_psi = padded_axis(int(wfn.ngkmax), P_, name="ψ(G) G-slot carrier")
    ngk_c = int(g_axis_psi.carrier)
    ngk_l = ngk_c // P_
    sidx_np = _pad_sphere_index(wfn.box_index(k=k_spec), ngk_c, n_rtot)
    _load_meta = meta if load_meta is None else load_meta
    _load_cent = centroid_indices if load_centroid_indices is None else load_centroid_indices
    _load_lat = centroid_lattice if load_centroid_lattice is None else load_centroid_lattice
    ns_load = int(_load_meta.nspinor) if bispinor else int(wfn.nspinor)
    for grp in extra_channel_groups:
        ns_load = max(ns_load, int(grp.get("ns_out", ns_load)))
    eff_bispinor = bool(bispinor or ns_load == 4)
    if eff_bispinor:
        if bispinor_lift is not None:
            eff_lift = bispinor_lift
        else:
            from common.four_current_model import resolve_four_current_representation
            eff_lift = resolve_four_current_representation(True, None).charge_lift
    else:
        eff_lift = None

    b0_read, b1_read = (int(v) for v in band_range_read)
    b0_l, b1_l = (int(v) for v in band_range_left)
    b0_r, b1_r = (int(v) for v in band_range_right)
    b_hi_user = min(b1_r, int(getattr(meta, "b_id_4_user", 0) or b1_r))
    b1_l_log = min(b1_l, b_hi_user)
    if b0_l != b0_r or not (b0_read <= b0_l < b1_l_log <= b_hi_user <= b1_read):
        raise ValueError(
            f"stream_parent_psi_and_zstores: incompatible band ranges "
            f"read={band_range_read}, left={band_range_left}, right={band_range_right}")

    is_host_passes = (str(getattr(plan, "source", "host_passes")) != "device_passes")
    symmetric_mode = (b1_l_log == b_hi_user)
    w_chunk = int(padded_axis(int(plan.band_chunk), P_, name="ψ(G) band chunk").carrier)

    if symmetric_mode:
        from ffi import _services
        _services.ensure_on_path()
        from symmetry_maps import q_negation_index
        q_neg_eff = q_neg_idx if q_neg_idx is not None else q_negation_index(meta.kgrid)
        nb_total_fit = b_hi_user - b0_l
        if nb_total_fit < 2 or int(getattr(plan, "n_r_passes", 2)) <= 1:
            M = 1
            sym_blocks = [(b0_l, b_hi_user)]
        else:
            M = max(2, min(int(getattr(plan, "n_r_passes", 2)), nb_total_fit))
            sym_cuts = [b0_l] + [b0_l + (nb_total_fit * m) // M for m in range(1, M)] + [b_hi_user]
            sym_blocks = [(sym_cuts[m], sym_cuts[m + 1]) for m in range(M)]
        nb_l_car = max(hi - lo for lo, hi in sym_blocks)
        nb_r_car = nb_l_car
        log.info(
            f"  [ISDF Tier-3 symmetric] L == R [{b0_l}, {b_hi_user}) split into "
            f"M={M} blocks {sym_blocks} (diagonal passes during initial WFN read, "
            f"off-diagonal a<b passes re-read slab S_b)."
        )
    else:
        q_neg_eff = q_neg_idx
        if q_neg_eff is None:
            from ffi import _services
            _services.ensure_on_path()
            from symmetry_maps import q_negation_index
            q_neg_eff = q_negation_index(meta.kgrid)
        r_splits = _resolve_tier3_r_splits(
            b1_l_log, b_hi_user, int(getattr(plan, "n_r_passes", 2)),
            b_read_start=b0_read, chunk_w=w_chunk, r_pass_splits=r_pass_splits)
        nb_l_log = b1_l_log - b0_l
        nb_l_car = max(1, nb_l_log)
        max_r_len = max((hi - lo for lo, hi in r_splits), default=1)
        nb_r_car = max(1, max_r_len)
        log.info(
            f"  [ISDF Tier-3] {plan.source}: L=[{b0_l}, {b1_l_log}) + "
            f"{len(r_splits)} disjoint R passes {r_splits} (1x WFN read)"
        )

    from common.bispinor_init import LARGE_BLOCK_LIFT
    from gw.gflat_memory_model import _ZSTORE_HOST_FRAC as _T3_ZSTORE_HOST_FRAC
    from common.stage_plan import ensure_stage_plan as _ensure_stage_plan
    stage_plan = _ensure_stage_plan(
        "isdf.tier3_stream", mesh_xy=mesh_xy, stage_plan=stage_plan, room_bytes=room_bytes,
    )
    _t3_room_bytes = int(stage_plan.entry_room_bytes)
    primary_zero_small = (
        bool(primary_zero_small_spinors)
        if primary_zero_small_spinors is not None else
        bool(ns_load == 4 and int(meta.nspinor) == 4 and tuple(vertices) == (0,)
             and eff_lift == LARGE_BLOCK_LIFT)
    )
    # Coordinate per-device host RAM budget across live Tier-3 psi slabs + ALL
    # channel runners (charge + transverse) so demand-paged ZStores never jointly
    # exceed host RAM (all quantities uniformly in per-device bytes).
    _psi_slab_bands = nb_l_car if (symmetric_mode and len(sym_blocks) == 1) else (nb_l_car + nb_r_car)
    _psi_slab_host_bytes = (
        float(n_par * _psi_slab_bands * ns_load * ngk_l * 16)
        if is_host_passes else 0.0
    )
    _b_host_reserve = (
        float(16 * int(sphere_idx.shape[0]) * int(meta.n_rmu_padded) ** 2 // P_)
        if getattr(plan, "b_host_staged", False) else 0.0
    )
    _rem_host_budget = max(
        0.0,
        float(stage_plan.host_budget_bytes) * (float(_T3_ZSTORE_HOST_FRAC) / 0.90)
        - max(_psi_slab_host_bytes, _b_host_reserve),
    )
    import contextlib
    from common.collectives import _parallel_copy_2d
    from runtime.padding import padded_mu_extent as _padded_mu_extent

    _nb_read_len = b1_read - b0_read
    _nb_c_read = int(padded_axis(_nb_read_len, P_, name="ψ(G) read band carrier").carrier)
    _px_mesh = int(mesh_xy.shape["x"])
    _nb_fin_read = (
        _nb_read_len if (_px_mesh <= 1 or _nb_read_len % _px_mesh == 0)
        else -(-_nb_read_len // _px_mesh) * _px_mesh
    )
    _fam_metas = (
        ([_load_meta] if _load_cent is not None else [])
        + [fam["meta"] for fam in extra_centroid_families]
    )

    def _runner_face_info(r_meta):
        f_idx = None
        for idx_m, fm in enumerate(_fam_metas):
            if fm is r_meta:
                f_idx = idx_m
                break
        if f_idx is None:
            r_mu_p = int(r_meta.n_rmu_padded)
            r_ns_m = int(r_meta.nspinor)
            for idx_m, fm in enumerate(_fam_metas):
                if int(fm.n_rmu_padded) == r_mu_p and int(fm.nspinor) == r_ns_m:
                    f_idx = idx_m
                    break
        if f_idx is None:
            return None, None, None
        m_f = _fam_metas[f_idx]
        mb_f = getattr(m_f, "mu_basis", None)
        mu_f = int(mb_f.n_packed) if mb_f is not None else int(_padded_mu_extent(int(m_f.n_rmu), mesh_xy))
        if mu_f != int(r_meta.n_rmu_padded):
            return None, None, None
        ns_f = int(m_f.nspinor)
        return (
            f_idx,
            (n_par, _nb_c_read, ns_f, mu_f),
            (n_par, _nb_fin_read, ns_f, mu_f),
        )

    _primary_fam_idx, _primary_acc_sh, _primary_fin_sh = _runner_face_info(meta)

    with contextlib.ExitStack() as _runner_stack:
        primary_runner = _Tier3ChannelRunner(
            wfn=wfn, meta=meta, centroid_indices=centroid_indices, mesh_xy=mesh_xy,
            plan=plan, k_unfold_plan=k_unfold_plan, vertices=vertices,
            vertex_terms=vertex_terms, q_irr_full_idx=q_irr_full_idx,
            q_neg_idx=q_neg_eff, q_frac=q_frac, sphere_idx=sphere_idx,
            ngk_per_q=ngk_per_q, gvec_components=gvec_components,
            scratch_dir=scratch_dir, sidx_np=sidx_np, ngk_c=ngk_c,
            nb_l_car=nb_l_car, nb_r_car=nb_r_car,
            is_host_passes=is_host_passes, ns_out=int(meta.nspinor),
            zero_small_spinors=primary_zero_small,
            zstore_placement=zstore_placement, symmetric_mode=symmetric_mode,
            host_budget_cap=_rem_host_budget,
            acc_face_shape=_primary_acc_sh,
            fin_face_shape=_primary_fin_sh,
            stage_plan=stage_plan)
        _runner_stack.callback(primary_runner.close)
        if primary_runner.resolved_plan.placement == "host":
            _rem_host_budget = max(0.0, _rem_host_budget - float(primary_runner.resolved_plan.store_bytes))
        extra_runners = []
        extra_fam_indices = []
        for grp in extra_channel_groups:
            _ef_idx, _ef_acc_sh, _ef_fin_sh = _runner_face_info(grp["meta"])
            _rnr = _Tier3ChannelRunner(
                wfn=wfn, meta=grp["meta"], centroid_indices=grp["centroid_indices"],
                mesh_xy=mesh_xy, plan=grp["plan"], k_unfold_plan=grp["k_unfold_plan"],
                vertices=grp["vertices"], vertex_terms=grp["vertex_terms"],
                q_irr_full_idx=grp["q_irr_full_idx"], q_neg_idx=q_neg_eff,
                q_frac=grp["q_frac"], sphere_idx=grp["sphere_idx"],
                ngk_per_q=grp["ngk_per_q"], gvec_components=grp["gvec_components"],
                scratch_dir=grp["scratch_dir"], sidx_np=sidx_np, ngk_c=ngk_c,
                nb_l_car=nb_l_car, nb_r_car=nb_r_car,
                is_host_passes=is_host_passes,
                ns_out=int(grp.get("ns_out", grp["meta"].nspinor)),
                zero_small_spinors=bool(grp.get("zero_small_spinors", False)),
                zstore_placement=grp.get("zstore_placement", zstore_placement),
                symmetric_mode=symmetric_mode,
                host_budget_cap=_rem_host_budget,
                acc_face_shape=_ef_acc_sh,
                fin_face_shape=_ef_fin_sh,
                stage_plan=stage_plan)
            _runner_stack.callback(_rnr.close)
            if _rnr.resolved_plan.placement == "host":
                _rem_host_budget = max(0.0, _rem_host_budget - float(_rnr.resolved_plan.store_bytes))
            extra_runners.append(_rnr)
            extra_fam_indices.append(_ef_idx)
        all_runners = [primary_runner, *extra_runners]
        all_runner_fam_indices = [_primary_fam_idx, *extra_fam_indices]
        _runner_stack.callback(wfn.release_read_staging)

        coords = _mesh_device_coords(mesh_xy)
        rep = NamedSharding(mesh_xy, P())
        gspec_p = P(None, None, None, ('x', 'y'))

        def _alloc_slab(nb_slab: int):
            if is_host_passes:
                from common.collectives import _advise_hugepage
                out = {}
                for xy in coords.values():
                    buf = np.empty((n_par, int(nb_slab), ns_load, ngk_l), np.complex128)
                    _advise_hugepage(buf)
                    out[xy] = buf
                return out
            return _gslot_zeros_kernel(
                mesh_xy, ((n_par, int(nb_slab), ns_load, ngk_c),), (gspec_p,))()

        def _zero_slab(buf, nb_slab: int, *, valid_len: int = 0):
            if is_host_passes:
                v_i = max(0, int(valid_len))
                if v_i < int(nb_slab):
                    for arr in buf.values():
                        arr[:, v_i:].fill(0.0)
                return buf
            _release_slab(buf)
            return _alloc_slab(nb_slab)

        def _start_conj_chunk(raw_dev):
            """Launch non-blocking GPU conjugate (+ <=512 MiB async D2H on host-pass tier)."""
            conj_dev = _conj_donate_program(mesh_xy)(raw_dev)
            started = False
            if is_host_passes:
                from common.collectives import prefetch_small_shards_to_host_async
                started = bool(prefetch_small_shards_to_host_async(conj_dev))
            return conj_dev, started

        def _finish_conj_chunk(conj_dev, d2h_started: bool = True):
            """Wrap conjugated chunk for direct zero-extra-copy streaming into Tier-3 host slabs."""
            if not is_host_passes:
                return conj_dev
            return (conj_dev, bool(d2h_started), {})

        def _release_conj_src(src_data):
            if is_host_passes and isinstance(src_data, tuple) and len(src_data) == 3:
                conj_dev, _, host_cache = src_data
                host_cache.clear()
                if hasattr(conj_dev, "delete") and not conj_dev.is_deleted():
                    conj_dev.delete()
                return
            if (not is_host_passes) and hasattr(src_data, "delete") and not src_data.is_deleted():
                src_data.delete()

        def _discard_pending_g(pending):
            if pending is None:
                return
            _p_dev = pending[2]
            if hasattr(_p_dev, "delete") and not _p_dev.is_deleted():
                _p_dev.delete()

        _TIER3_D2H_STRIP_BYTES = 64 << 20

        def _copy_into_slab(dst, src_data, src0: int, dst0: int, n_copy: int):
            if n_copy <= 0:
                return dst
            if is_host_passes:
                s_sl = slice(src0, src0 + n_copy)
                d_sl = slice(dst0, dst0 + n_copy)
                if isinstance(src_data, dict):
                    for xy, arr in src_data.items():
                        _parallel_copy_2d(dst[xy][:, d_sl], arr[:, s_sl])
                    return dst
                conj_dev, d2h_started, host_cache = src_data
                from common.collectives import _dynamic_slice_dim, _strip_schedule
                for sh in conj_dev.addressable_shards:
                    xy = coords[id(sh.device)]
                    if getattr(sh.device, "platform", "") == "cpu":
                        # Zero-copy host view straight into dst; conj_dev stays live until _release_conj_src.
                        _parallel_copy_2d(dst[xy][:, d_sl], np.asarray(sh.data)[:, s_sl])
                        continue
                    shard_bytes = int(np.prod(sh.data.shape)) * int(np.dtype(sh.data.dtype).itemsize)
                    if d2h_started or shard_bytes <= _TIER3_D2H_STRIP_BYTES:
                        arr = host_cache.get(xy)
                        if arr is None:
                            arr = np.asarray(sh.data)
                            host_cache[xy] = arr
                        _parallel_copy_2d(dst[xy][:, d_sl], arr[:, s_sl])
                    else:
                        # > 512 MiB chunk without async D2H: stream bounded <= 64 MiB k-strips
                        # straight into dst without allocating a full-chunk temporary NumPy copy.
                        k_tot = int(sh.data.shape[0])
                        per_k_bytes = max(1, int(np.prod(sh.data.shape[1:])) * int(np.dtype(sh.data.dtype).itemsize))
                        k_step = max(1, min(k_tot, _TIER3_D2H_STRIP_BYTES // per_k_bytes))
                        for src_k0, keep_from, dst_k0 in _strip_schedule(k_tot, k_step):
                            sub = _dynamic_slice_dim(sh.data, 0, src_k0, k_step)
                            try:
                                sub_np = np.asarray(sub)
                                if keep_from > 0:
                                    sub_np = sub_np[keep_from:]
                                k_len = int(sub_np.shape[0])
                                _parallel_copy_2d(
                                    dst[xy][dst_k0 : dst_k0 + k_len, d_sl],
                                    sub_np[:, s_sl],
                                )
                            finally:
                                if hasattr(sub, "delete") and not sub.is_deleted():
                                    sub.delete()
                return dst
            return _gslot_insert_kernel(mesh_xy, int(n_copy))(
                dst, src_data,
                device_put_process_local_cached(np.int32(src0), rep),
                device_put_process_local_cached(np.int32(dst0), rep))

        def _release_slab(buf, *, keep=()):
            _release_tier3_slab(buf, keep=keep)

        def _bind_live_faces(face_tuple, *, face_b0_l: int, face_b0_r: int = 0) -> None:
            if face_tuple is None:
                return
            for rnr, f_idx in zip(all_runners, all_runner_fam_indices):
                if f_idx is not None and f_idx < len(face_tuple) and hasattr(rnr, "set_live_face"):
                    rnr.set_live_face(
                        face_tuple[f_idx],
                        face_b0_l=face_b0_l,
                        face_b0_r=face_b0_r,
                    )

        if symmetric_mode:
            # Symmetric L == R Tier 3: diagonal passes during the 1st read + off-diagonal a < b.
            n_sym_passes = len(sym_blocks) * (len(sym_blocks) + 1) // 2
            slab_cur = _alloc_slab(nb_l_car)
            state = {"slab": slab_cur, "blk_idx": 0, "pending_g": None, "face_accs": None}

            def _on_face_accs_sym(acc_ys):
                state["face_accs"] = acc_ys

            def _apply_sym_chunk(lo_p: int, wc_p: int, conj_dev_p, d2h_started_p: bool = True):
                src_data = _finish_conj_chunk(conj_dev_p, d2h_started_p)
                try:
                    while state["blk_idx"] < len(sym_blocks):
                        idx_b = state["blk_idx"]
                        s0, s1 = sym_blocks[idx_b]
                        if lo_p + wc_p <= s0:
                            break
                        f0, l0 = max(lo_p, s0), min(lo_p + wc_p, s1)
                        if l0 > f0:
                            if f0 == s0:
                                state["slab"] = _zero_slab(
                                    state["slab"], nb_l_car, valid_len=(s1 - s0))
                            state["slab"] = _copy_into_slab(
                                state["slab"], src_data, f0 - lo_p, f0 - s0, l0 - f0)
                        if lo_p + wc_p >= s1:
                            _bind_live_faces(
                                state["face_accs"],
                                face_b0_l=(s0 - b0_read),
                                face_b0_r=(s0 - b0_read),
                            )
                            for rnr in all_runners:
                                rnr.run_pass(
                                    l_len=s1 - s0, r_len=0, psi_l=state["slab"], psi_r=None,
                                    include_l_in_r=0.0, accumulate=(idx_b > 0), diag=True,
                                    pass_idx=idx_b, n_passes=n_sym_passes)
                            state["blk_idx"] += 1
                        else:
                            break
                finally:
                    _release_conj_src(src_data)

            def _sym_completes_block(lo_c: int, wc_c: int) -> bool:
                idx_b = state["blk_idx"]
                return idx_b < len(sym_blocks) and (lo_c + wc_c >= sym_blocks[idx_b][1])

            def _on_g_chunk_sym(lo: int, wc: int, g_box: list):
                if state["pending_g"] is not None:
                    pend = state["pending_g"]
                    state["pending_g"] = None
                    _apply_sym_chunk(*pend)
                if state["blk_idx"] >= len(sym_blocks):
                    # Trailing [b4_fit, b4_full) tail (zeta_nband < b4): faces only!
                    raw = g_box.pop()
                    if hasattr(raw, "delete") and is_host_passes and not raw.is_deleted():
                        raw.delete()
                    return
                conj_dev, d2h_started = _start_conj_chunk(g_box.pop())
                if _sym_completes_block(lo, wc) or (is_host_passes and not d2h_started):
                    # Flush immediately at pass boundaries or when chunk > 512 MiB (no async D2H overlap).
                    _apply_sym_chunk(lo, wc, conj_dev, d2h_started)
                else:
                    # Interior chunk: overlap GPU conj + async D2H behind next WFN.h5 read!
                    state["pending_g"] = (lo, wc, conj_dev, d2h_started)

            try:
                loaded = load_parent_psi_G(
                    wfn=wfn, mesh_xy=mesh_xy, meta=_load_meta,
                    band_range=band_range_read, band_chunk=w_chunk,
                    centroid_indices=_load_cent, centroid_lattice=_load_lat,
                    extra_centroid_families=extra_centroid_families,
                    on_chunk=on_chunk, on_g_chunk=_on_g_chunk_sym,
                    on_g_chunk_observe=on_g_chunk_observe,
                    on_face_accs=_on_face_accs_sym,
                    placement="none", bispinor=eff_bispinor,
                    bispinor_lift=eff_lift, k_domain=k_domain,
                    mu_tile_bytes=mu_tile_bytes, single_face=bool(single_face),
                    print_fn=print_fn,
                    room_bytes=_t3_room_bytes)
                if state["pending_g"] is not None:
                    pend = state["pending_g"]
                    state["pending_g"] = None
                    _apply_sym_chunk(*pend)
                _release_slab(state["slab"])
                state["slab"] = None
                # Off-diagonal pairs (a < b): load S_a and S_b with placement='host'/'device'.
                _fin_faces_sym = (
                    ([loaded.faces[0]] if (_load_cent is not None and isinstance(loaded.faces, tuple)) else [])
                    + [ef[0] for ef in (getattr(loaded, "extra_faces", None) or ()) if isinstance(ef, tuple)]
                )
                load_place = "host" if is_host_passes else "device"
                off_pass_idx = len(sym_blocks)
                for a_idx, (a0, a1) in enumerate(sym_blocks):
                    if a_idx + 1 >= len(sym_blocks):
                        break
                    psi_a = None
                    try:
                        pa = load_parent_psi_G(
                            wfn=wfn, mesh_xy=mesh_xy, meta=_load_meta,
                            band_range=(a0, a1), band_chunk=w_chunk,
                            centroid_indices=None, placement=load_place,
                            store_conj=is_host_passes,
                            bispinor=eff_bispinor,
                            bispinor_lift=eff_lift, k_domain=k_domain,
                            show_progress=False,
                            print_fn=lambda *_a, **_k: None,
                            room_bytes=_t3_room_bytes)
                        if is_host_passes:
                            pa_tiles = pa.local_host_tiles(mesh_xy)
                            want_a = (n_par, int(nb_l_car), ns_load, ngk_l)
                            if (
                                (a1 - a0) == int(nb_l_car)
                                and all(tuple(t.shape) == want_a for t in pa_tiles.values())
                            ):
                                psi_a = dict(pa_tiles)
                                _pa_ht = getattr(pa, "host_tiles", None)
                                if isinstance(_pa_ht, dict):
                                    _pa_ht.clear()
                            else:
                                psi_a = _alloc_slab(nb_l_car)
                                psi_a = _zero_slab(psi_a, nb_l_car, valid_len=(a1 - a0))
                                psi_a = _copy_into_slab(psi_a, pa_tiles, 0, 0, a1 - a0)
                                pa.release()
                        else:
                            conj_a = _conj_donate_program(mesh_xy)(pa.psi_G)
                            try:
                                psi_a = _alloc_slab(nb_l_car)
                                psi_a = _copy_into_slab(psi_a, conj_a, 0, 0, a1 - a0)
                            finally:
                                _release_slab(conj_a, keep=(psi_a,))
                                del conj_a
                        del pa
                        for b_idx in range(a_idx + 1, len(sym_blocks)):
                            b0_, b1_ = sym_blocks[b_idx]
                            psi_b = None
                            try:
                                pb = load_parent_psi_G(
                                    wfn=wfn, mesh_xy=mesh_xy, meta=_load_meta,
                                    band_range=(b0_, b1_), band_chunk=w_chunk,
                                    centroid_indices=None, placement=load_place,
                                    store_conj=is_host_passes,
                                    bispinor=eff_bispinor,
                                    bispinor_lift=eff_lift, k_domain=k_domain,
                                    show_progress=False,
                                    print_fn=lambda *_a, **_k: None,
                                    room_bytes=_t3_room_bytes)
                                if is_host_passes:
                                    pb_tiles = pb.local_host_tiles(mesh_xy)
                                    want_b = (n_par, int(nb_r_car), ns_load, ngk_l)
                                    if (
                                        (b1_ - b0_) == int(nb_r_car)
                                        and all(tuple(t.shape) == want_b for t in pb_tiles.values())
                                    ):
                                        psi_b = dict(pb_tiles)
                                        _pb_ht = getattr(pb, "host_tiles", None)
                                        if isinstance(_pb_ht, dict):
                                            _pb_ht.clear()
                                    else:
                                        psi_b = _alloc_slab(nb_r_car)
                                        psi_b = _zero_slab(psi_b, nb_r_car, valid_len=(b1_ - b0_))
                                        psi_b = _copy_into_slab(psi_b, pb_tiles, 0, 0, b1_ - b0_)
                                        pb.release()
                                else:
                                    conj_b = _conj_donate_program(mesh_xy)(pb.psi_G)
                                    try:
                                        psi_b = _alloc_slab(nb_r_car)
                                        psi_b = _copy_into_slab(psi_b, conj_b, 0, 0, b1_ - b0_)
                                    finally:
                                        _release_slab(conj_b, keep=(psi_b, psi_a))
                                        del conj_b
                                del pb
                                _bind_live_faces(
                                    _fin_faces_sym if _fin_faces_sym else None,
                                    face_b0_l=(a0 - b0_read),
                                    face_b0_r=(b0_ - b0_read),
                                )
                                for rnr in all_runners:
                                    rnr.run_pass(
                                        l_len=a1 - a0, r_len=b1_ - b0_,
                                        psi_l=psi_a, psi_r=psi_b,
                                        include_l_in_r=0.0, accumulate=True, diag=False,
                                        pass_idx=off_pass_idx, n_passes=n_sym_passes)
                                off_pass_idx += 1
                            finally:
                                _release_slab(psi_b, keep=(psi_a,))
                                psi_b = None
                    finally:
                        _release_slab(psi_a)
                        psi_a = None
            finally:
                _discard_pending_g(state.get("pending_g"))
                state["pending_g"] = None
                _release_slab(state.get("slab"))
            return SimpleNamespace(
                faces=loaded.faces,
                extra_faces=loaded.extra_faces,
                zstores=(
                    primary_runner.take_stores()
                    if hasattr(primary_runner, "take_stores") else primary_runner.stores
                ),
                extra_zstores=[
                    r.take_stores() if hasattr(r, "take_stores") else r.stores
                    for r in extra_runners
                ],
                resolved_plan=primary_runner.resolved_plan,
                extra_resolved_plans=[r.resolved_plan for r in extra_runners],
                n_passes=len(sym_blocks),
            )

        # Asymmetric L != R Tier 3: strictly 1x WFN read across all M right passes!
        psi_l_buf = _alloc_slab(nb_l_car)
        if is_host_passes:
            psi_l_buf = _zero_slab(psi_l_buf, nb_l_car, valid_len=nb_l_log)
        psi_r_buf = _alloc_slab(nb_r_car)
        state = {"psi_l": psi_l_buf, "psi_r": psi_r_buf, "pass_idx": 0, "pending_g": None, "face_accs": None}

        def _on_face_accs_asym(acc_ys):
            state["face_accs"] = acc_ys

        def _apply_asym_chunk(lo_p: int, wc_p: int, conj_dev_p, d2h_started_p: bool = True):
            src_data = _finish_conj_chunk(conj_dev_p, d2h_started_p)
            try:
                # Step A: accumulate into psi_L over [b0_l, b1_l_log).
                f_l, l_l = max(lo_p, b0_l), min(lo_p + wc_p, b1_l_log)
                if l_l > f_l:
                    state["psi_l"] = _copy_into_slab(
                        state["psi_l"], src_data, f_l - lo_p, f_l - b0_l, l_l - f_l)

                # Step B: fill and fire completed right-window passes in order.
                while state["pass_idx"] < len(r_splits):
                    m = state["pass_idx"]
                    r0, r1 = r_splits[m]
                    if r0 == r1:
                        # Empty right extra pass (R_1 == L): fires once psi_L is complete.
                        if lo_p + wc_p < b1_l_log:
                            break
                        state["psi_r"] = _zero_slab(state["psi_r"], nb_r_car, valid_len=0)
                        _bind_live_faces(
                            state["face_accs"],
                            face_b0_l=(b0_l - b0_read),
                            face_b0_r=(r0 - b0_read),
                        )
                        for rnr in all_runners:
                            rnr.run_pass(
                                l_len=nb_l_log, r_len=0,
                                psi_l=state["psi_l"], psi_r=state["psi_r"],
                                include_l_in_r=(1.0 if m == 0 else 0.0),
                                accumulate=(m > 0), diag=False,
                                pass_idx=m, n_passes=len(r_splits))
                        state["pass_idx"] += 1
                        continue
                    if lo_p + wc_p <= r0:
                        break
                    f_r, l_r = max(lo_p, r0), min(lo_p + wc_p, r1)
                    if l_r > f_r:
                        if f_r == r0:
                            state["psi_r"] = _zero_slab(
                                state["psi_r"], nb_r_car, valid_len=(r1 - r0))
                        state["psi_r"] = _copy_into_slab(
                            state["psi_r"], src_data, f_r - lo_p, f_r - r0, l_r - f_r)
                    if lo_p + wc_p >= r1:
                        _bind_live_faces(
                            state["face_accs"],
                            face_b0_l=(b0_l - b0_read),
                            face_b0_r=(r0 - b0_read),
                        )
                        for rnr in all_runners:
                            rnr.run_pass(
                                l_len=nb_l_log, r_len=r1 - r0,
                                psi_l=state["psi_l"], psi_r=state["psi_r"],
                                include_l_in_r=(1.0 if m == 0 else 0.0),
                                accumulate=(m > 0), diag=False,
                                pass_idx=m, n_passes=len(r_splits))
                        state["pass_idx"] += 1
                        continue
                    break
            finally:
                _release_conj_src(src_data)

        def _asym_completes_pass(lo_c: int, wc_c: int) -> bool:
            m = state["pass_idx"]
            if m >= len(r_splits):
                return False
            r0, r1 = r_splits[m]
            if r0 == r1:
                return (lo_c + wc_c) >= b1_l_log
            return (lo_c + wc_c) >= r1

        def _on_g_chunk_asym(lo: int, wc: int, g_box: list):
            if state["pending_g"] is not None:
                pend = state["pending_g"]
                state["pending_g"] = None
                _apply_asym_chunk(*pend)
            if state["pass_idx"] >= len(r_splits) and lo >= b1_l_log:
                # Trailing [b4_fit, b4_full) tail (zeta_nband < b4): faces only!
                raw = g_box.pop()
                if hasattr(raw, "delete") and is_host_passes and not raw.is_deleted():
                    raw.delete()
                return
            conj_dev, d2h_started = _start_conj_chunk(g_box.pop())
            if _asym_completes_pass(lo, wc) or (is_host_passes and not d2h_started):
                # Flush immediately at pass boundaries or when chunk > 512 MiB (no async D2H overlap).
                _apply_asym_chunk(lo, wc, conj_dev, d2h_started)
            else:
                # Interior chunk: overlap GPU conj + async D2H behind next WFN.h5 read!
                state["pending_g"] = (lo, wc, conj_dev, d2h_started)

        try:
            loaded = load_parent_psi_G(
                wfn=wfn, mesh_xy=mesh_xy, meta=_load_meta,
                band_range=band_range_read, band_chunk=w_chunk,
                centroid_indices=_load_cent, centroid_lattice=_load_lat,
                extra_centroid_families=extra_centroid_families,
                on_chunk=on_chunk, on_g_chunk=_on_g_chunk_asym,
                on_g_chunk_observe=on_g_chunk_observe,
                on_face_accs=_on_face_accs_asym,
                placement="none", bispinor=eff_bispinor,
                bispinor_lift=eff_lift, k_domain=k_domain,
                mu_tile_bytes=mu_tile_bytes, single_face=bool(single_face),
                print_fn=print_fn,
                room_bytes=_t3_room_bytes)
            if state["pending_g"] is not None:
                pend = state["pending_g"]
                state["pending_g"] = None
                _apply_asym_chunk(*pend)
            if state["pass_idx"] != len(r_splits):
                raise RuntimeError(
                    f"stream_parent_psi_and_zstores: completed {state['pass_idx']}/"
                    f"{len(r_splits)} right passes for splits {r_splits!r}")
        finally:
            _discard_pending_g(state.get("pending_g"))
            state["pending_g"] = None
            _release_slab(state.get("psi_l"))
            _release_slab(state.get("psi_r"))
            state["psi_l"] = state["psi_r"] = None

        return SimpleNamespace(
            faces=loaded.faces,
            extra_faces=loaded.extra_faces,
            zstores=(
                primary_runner.take_stores()
                if hasattr(primary_runner, "take_stores") else primary_runner.stores
            ),
            extra_zstores=[
                r.take_stores() if hasattr(r, "take_stores") else r.stores
                for r in extra_runners
            ],
            resolved_plan=primary_runner.resolved_plan,
            extra_resolved_plans=[r.resolved_plan for r in extra_runners],
            n_passes=len(r_splits),
        )
