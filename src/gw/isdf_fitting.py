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


def _host_mem(label):
    """Rank-local host line: this process's VmRSS and the node's MemAvailable."""
    from common.gpu_utils import get_host_memory_available_gb
    from isdf.core import host_rss_gb
    avail = get_host_memory_available_gb()
    return (f"  [host mem] {label}: RSS {host_rss_gb():.1f} GiB, node MemAvailable "
            f"{'?' if avail is None else f'{avail:.1f}'} GB")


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


def _fit_mubatch(
    *, wfn, meta, centroid_indices, mesh_xy, plan, parent_psi,
    band_range_full, bispinor, bispinor_lift, k_unfold_plan,
    weight_l_face, weight_r_face, channels, vertex_terms,
    distrib_la_batched_route, n_rmu_solve,
    q_irr_full_idx, q_neg_idx, q_frac, sphere_idx, ngk_per_q,
    mu_basis, gvec_components, scratch_dir, print_fn, defer_zeta_write=False,
    precompiled_route_g=None, precomputed_tables=None,
    precompile_n_keep=None, precompile_sym=None,
    charge_rank_text=None,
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
    from runtime.padding import mesh_divisor, pad_to_axis, padded_axis

    P_ = int(mesh_divisor(mesh_xy))
    nk = int(meta.nk_tot)
    ns = int(meta.nspinor)
    mu_pad = int(meta.n_rmu_padded)
    fft_grid = tuple(int(v) for v in meta.fft_grid)
    Q = int(sphere_idx.shape[0])
    ngkmax = int(sphere_idx.shape[1])
    kgrid = tuple(int(v) for v in meta.kgrid)
    vertices = tuple(int(ch.vertex) for ch in channels)
    # The fit window's LOGICAL bands: band_range_full is the P-padded transport
    # range, whose tail past the user's last band is an exact-zero pad on the
    # faces (PsiGStore zeroes it the same way); route G reads the file, so it
    # stops at the logical edge and the pad weights are zero.
    b_lo = int(band_range_full[0])
    b_hi = min(int(band_range_full[1]),
               int(getattr(meta, "b_id_4_user", 0) or band_range_full[1]))
    nb = b_hi - b_lo
    rep = NamedSharding(mesh_xy, P())
    axis = int(np.argmax(fft_grid))

    # ---- conj ψ(G) of the raw parents, G slots over the mesh -------------
    # The pair GEMM runs on the parents; each owner unfolds its pair
    # projectors to the full zone with the plan's typed transport in G space
    # (zmb.typed_child_G_tables: the exact Fourier image of the r-space
    # transport C_q and the faces use -- rotation as a G permutation, the
    # grid-snapped τ phase, spinor U, conjugation on antiunitary rows).
    with timing.section("zeta_fit.mubatch.psi_G"):
        _pd = k_unfold_plan.sym.parent_k_domain
        if parent_psi is None:
            # The one ψ read (common.psi_G_store.load_parent_psi_G) when the
            # caller did not hand its G-slot store over with the faces.
            from common.psi_G_store import load_parent_psi_G
            parent_psi = load_parent_psi_G(
                wfn=wfn, mesh_xy=mesh_xy, meta=meta, band_range=(b_lo, b_hi),
                band_chunk=int(plan.band_chunk), centroid_indices=None,
                placement="device", bispinor=bool(bispinor),
                bispinor_lift=(bispinor_lift if bispinor else None),
                k_domain=_pd, print_fn=print_fn)
        _br = tuple(int(v) for v in parent_psi.band_range)
        if _br[0] != b_lo or _br[1] < b_hi:
            raise ValueError(
                f"_fit_mubatch: the ψ(G) store holds bands {_br}, the fit "
                f"window is {(b_lo, b_hi)}")
        n_par, nb_p, _, ngk_c = (int(v) for v in parent_psi.psi_G.shape)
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
        g3, x_cent = route_g_sample_operands(
            sphere_par, fft_grid, centroid_indices, k_unfold_plan.lattice)
        g3 = jax.make_array_from_callback(
            g3.shape, NamedSharding(mesh_xy, P(None, ('x', 'y'), None)),
            lambda idx: g3[idx])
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
        vals = np.asarray(jax.device_get(wf))[:nb]
        return vals if nb_p == nb else np.pad(vals, (0, nb_p - nb))
    w_l, w_r = _pad_band_weights(weight_l_face), _pad_band_weights(weight_r_face)
    if debug_print_enabled() and jax.process_index() == 0:
        log.debug(f"[mubatch_dbg] route G bands {b_lo}:{b_hi} (carrier {nb_p}) "
                 f"w_l={w_l.real.tolist()} w_r={w_r.real.tolist()} "
                 f"face weights {np.asarray(jax.device_get(weight_l_face)).tolist()} / "
                 f"{np.asarray(jax.device_get(weight_r_face)).tolist()}")

    # ---- the named pads shared by kernel, store and finalize --------------
    q_axis = padded_axis(Q, P_, name="μ-batch stored q rows")
    g_axis = padded_axis(ngkmax, int(plan.g_tile), name="μ-batch ζ-sphere G tiles")
    zt = (zt_pre if zt_pre is not None
          else zmb.zeta_plane_tables(gvec_components, ngk_per_q, fft_grid, axis, g_axis))
    # μ-owned rows: rank p owns slots p·c + [0, c) of every batch, whole
    # orbits per owner (the owner unfolds its own pair projectors).
    # The planner floors the bins at the widest orbit; the owner streams its
    # rows through the planes at the planned width (or warns and runs).
    from gw.gflat_memory_model import (log_mubatch_plan, route_g_plane_chunk,
                                       zstore_layout, _ZSTORE_HOST_FRAC)
    plane_from_col = np.asarray(jax.device_get(cyl[2]))
    canon = np.asarray(k_unfold_plan.layout.axis.packed_to_canonical)
    ops = (_device_put_process_local(w_l, rep), _device_put_process_local(w_r, rep),
           _device_put_process_local(kpar, rep))
    rank_sh = NamedSharding(mesh_xy, P(('x', 'y')))
    tabs = (tuple(_device_put_process_local(np.asarray(a), rep) for a in cyl[:2]),
            tuple(_device_put_process_local(a, rep) for a in zt))

    def launch_args(beta, mb):
        slots = mb.mu[beta]
        live = (slots >= 0).astype(np.float64)
        xmu = x_cent[canon[np.clip(slots, 0, None)]] * live[:, None]
        lt = tuple(jax.make_array_from_callback(a.shape, rank_sh, lambda i, a=a: a[i])
                   for a in (mb.left_perm[beta], mb.left_L[beta]))
        return (cbar, *ops, g3, _device_put_process_local(xmu, rep),
                _device_put_process_local(live, rep), *tabs, unf, lt)

    equal_windows = bool(np.array_equal(w_l, w_r))
    builds = {}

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
        kern_args = dict(
            mesh=mesh_xy, kgrid=kgrid, fft_grid=fft_grid, ns=ns, b=int(mb.b),
            q_sel=q_irr_full_idx, q_axis=q_axis, q_neg=q_neg_idx, qvec_frac=q_frac,
            n_col=int(cyl[0].shape[1]), n_s=int(cyl[0].shape[2]),
            plane_from_col=plane_from_col, n_pg=int(plan.r_sub),
            axis=axis, n_src=n_par, vertices=vertices, c_out=c_out, n_blk=n_blk,
            n_pc=int(plan.p_chunk(int(mb.b))), vertex_terms=vertex_terms,
            equal_windows=equal_windows, zc_static=zt[0])
        kernel = zmb.make_route_g_kernel(**kern_args)
        from runtime.aot_memory import cached_compile
        with timing.section("zeta_fit.mubatch.compile"):
            compiled = cached_compile(kernel, *launch_args(0, mb))
        builds[int(c_max)] = (mb, c_out, n_blk, kern_args, kernel, compiled)
        return compiled

    # The plan's batch working set at c rows per owner, with the owner plane
    # stage those rows run (gflat_memory_model.route_g_plane_chunk), is the
    # analytic price; its executable is checked before the first batch runs
    # (runtime.aot_memory.check_chunk), the widest orbit the smallest chunk.
    # The lookahead batch keeps one more output live.
    from runtime.aot_memory import check_chunk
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
        room = int(memory.room(bucketed=False))
        check = check_chunk(
            c_plan, build=build, stage="zeta route-G mu batch", minimum=c_min,
            fixed=at(c_plan) - c_plan * slope - ws0, per_unit=slope,
            room=room, compiled=planned,
            extra=lambda c, compiled: int(compiled.memory_analysis().output_size_in_bytes))
    # check_chunk compares the largest figure any rank read, so every rank
    # built and returns the same chunk.
    agreed = check.chunk
    mb, c_out, n_blk, kern_args, kernel, batch_executable = builds[agreed]
    # Over the room, the plane axis steps up in blocks while that lowers the
    # compiled batch (past that the source stage binds), in lockstep, so the
    # slow path stays reachable.
    from runtime.aot_memory import compiled_new_bytes, step_up
    n_grp = -(-int(plan.n_planes) // n_pg_plan)
    check_bytes = check.price if check.recompiled else check.compiled_bytes
    n_run, batch_executable = step_up(
        n_blk, n_grp, compiled=batch_executable,
        # the fewest blocks ≥ v holding fewer plane groups each (the kernel's ceil(n_grp / n_blk))
        snap=lambda v: v if v < 2 else -(-n_grp // (-(-n_grp // (v - 1)) - 1)),
        build=lambda n: build(agreed, n_blk=n), room=room,
        figure=lambda ex: compiled_new_bytes(
            ex, extra=int(ex.memory_analysis().output_size_in_bytes)),
        stage="zeta route-G mu batch, plane blocks",
        initial_bytes=check_bytes)
    # The stage's price: the batch executable's compiled figure beside the resident set (the
    # analytic working set only chose the chunk).
    fit_new_bytes = compiled_new_bytes(batch_executable, extra=int(
        batch_executable.memory_analysis().output_size_in_bytes))
    memory.book(memory.priced(fit_new_bytes,
        "route-G mu batch executable (memory_analysis + FFT plans + outputs)", increment=True))
    if n_run != n_blk:
        kern_args = dict(kern_args, n_blk=n_run)
        n_blk, kernel = n_run, zmb.make_route_g_kernel(**kern_args)
    builds.clear()
    b = int(mb.b)
    log.debug(f"  μ-batch executable: new bytes/rank analytic {check.analytic / 1e9:.2f} GB, "
             f"compiled {check.compiled_bytes / 1e9:.2f} GB (read in {check.seconds:.3f} s)"
             f"{' (recompiled at ' + str(agreed) + ' rows per owner)' if agreed != c_plan else ''}")
    del check
    split_kernels = {}
    if debug_print_enabled():
        # Debug split timers: the same kernel truncated after each stage.
        for stage in ('source', 'planes', 'kconv'):
            split_kernels[stage] = zmb.make_route_g_kernel(**kern_args, stop_at=stage)
    # Compilation and WFN loading may have consumed the proposal's host headroom.
    from common.gpu_utils import host_bytes_per_process
    host_budget = min(plan.host_budget_bytes, host_bytes_per_process(_ZSTORE_HOST_FRAC))
    if jax.default_backend() == 'cpu':
        # NumPy stores share CPU RAM with the pre-admitted batch; their pages
        # commit only as it writes, so a later live-room read alone is too late.
        from runtime.aot_memory import agreed_chunk
        devices = jax.local_device_count()
        fit_host_bytes = -agreed_chunk(-int(fit_new_bytes) * devices)
        host_budget = max(0.0, min(host_budget, memory.room(bucketed=False) * devices)
                          - fit_host_bytes)
    store_bytes, placement = zstore_layout(
        Q, int(mb.n_batch) * b, int(g_axis.carrier), n_vertex=len(vertices),
        n_ranks=P_, host_budget_bytes=host_budget)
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

    def launch(beta):
        """Dispatch batch β (asynchronous); the caller writes it later."""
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
            z0 = zetas[0]
            ch0 = channels[0]
            if (precompile_n_keep is not None
                    and z0.solver_kind in ('rank_truncate', 'inverse')):
                z0.precompile_contract_v_ahead(
                    int(precompile_n_keep),
                    with_v=True,
                    with_zeta_io=bool(ch0.write and defer_zeta_write),
                    room_hint=room)
            if precompile_sym is not None:
                from .gw_init import precompile_coulomb_wedge_ahead
                precompile_coulomb_wedge_ahead(
                    sym=precompile_sym, centroid_indices=centroid_indices,
                    meta=meta, mesh_xy=mesh_xy)

    with timing.section("zeta_fit.mubatch.loop"):
        # One batch of lookahead: β+1 is on the device while β is written.
        pending = launch(0)
        _overlap_post_mubatch_compiles()
        for beta in range(n_batch):
            t0 = time.perf_counter()
            rows = pending
            pending = launch(beta + 1) if beta + 1 < n_batch else None
            for store, r in zip(stores, rows):
                store.write_batch(beta, r)
                if len(stores) > 1:
                    store.sync()          # one handle's collective writes at a time
            # r would otherwise retain the last output across the next launch.
            del r, rows
            t_batch += time.perf_counter() - t0
            n_run += 1
            progress.step()
            if n_run % 10 == 0:
                log.debug(_host_mem(f"after μ-batch {n_run}"))
            if split_kernels and beta in (1, 2):
                args = launch_args(beta, mb)
                t_stage = {}
                for stage, kfn in list(split_kernels.items()) + [('full', kernel)]:
                    ts = time.perf_counter()
                    jax.block_until_ready(kfn(*args))
                    t_stage[stage] = time.perf_counter() - ts
                names = ['source', 'planes', 'kconv', 'full']
                log.debug(f"[mubatch_dbg] batch {beta + 1} route-G split (s): " + " ".join(
                    f"{n}={t_stage[n] - (t_stage[names[i - 1]] if i else 0.0):.3f}"
                    for i, n in enumerate(names)) + f" total={t_stage['full']:.3f}")
            if debug_print_enabled():
                log.debug(f"[mubatch_dbg] batch={beta + 1}/{n_batch} "
                         f"{1e3 * (time.perf_counter() - t0):.0f}ms "
                         f"write_total={sum(st.t_write for st in stores):.2f}s")
    _fit_details = (("effective rank", charge_rank_text),) if charge_rank_text else ()
    progress.finish(details=_fit_details)
    cbar = None
    log.debug(_host_mem("pre-V_q (Z store full)"))
    log.debug(f"  μ-batch timing: {n_run} batches {t_batch:.2f}s (store write incl. "
             f"the wait on the in-flight batch {sum(st.t_write for st in stores):.2f}s, "
             f"{resolved_plan.placement}, overlapped with the next batch)")

    # ---- ζ = C⁻¹ Z, held lazily; written only for a file consumer --------
    for ch, store in zip(channels, stores):
        zeta_g = zetas[int(ch.vertex)]
        if ch.write:
            # ONE ζ file open at a time: the SlabIO writer is asynchronous
            # and its writes are collective MPI-IO, so two handles with
            # queued writes can reach MPI in different orders on different
            # ranks and deadlock (CrI3 6x6 bispinor, three files open at
            # once: rc 137 after 25 min in H5Fclose).  Open, write, close.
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
                # Persist the very ζ tiles that the first V pass contracts;
                # a separately compiled C+ application need not round alike.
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
    return zetas, n_run, n_batch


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
    distrib_la_batched_route: str = "batch_reshard",
    write_ibz_only: bool = True,
    zeta_cutoff_ry: float | None = None,
    k_unfold_plan=None,
    psi_nmu_parent: jax.Array | None = None,
    psi_mun_parent: jax.Array | None = None,
    layout="face",
    mubatch_plan=None,
    parent_psi=None,
    write_zeta_file: bool = True,
    defer_zeta_write: bool = False,
    current_basis_rows=None,
    print_fn=print,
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
    if k_unfold_plan is None or psi_nmu_parent is None or psi_mun_parent is None:
        raise ValueError("fit_zeta_to_h5 requires a typed plan and both raw-parent faces.")
    if mubatch_plan is None:
        raise ValueError("fit_zeta_to_h5 requires the route-G μ-batch plan "
                         "(gw.gflat_memory_model.plan_zeta_route_g).")
    if band_norms is not None:
        raise NotImplementedError("Raw-parent zeta fitting does not support pseudobands.")
    if (int(psi_mun_parent.shape[0]) != int(k_unfold_plan.n_parent)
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
    _complete_pairs = tuple(band_range_left) != tuple(band_range_right)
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
    _ns_face, _nb_face = int(psi_mun_parent.shape[1]), int(psi_mun_parent.shape[3])
    if (int(psi_nmu_parent.shape[1]) != _nb_face
            or int(psi_nmu_parent.shape[2]) != _ns_face):
        raise ValueError("fit_zeta_to_h5: parent face band/spin extents differ.")
    _off = int(band_range_full[0])
    _idx = np.arange(_nb_face)
    weight_l_face = jnp.asarray(np.where(
        (_idx >= band_range_left[0] - _off)
        & (_idx < band_range_left[1] - _off), 1.0, 0.0), dtype=jnp.float64)
    weight_r_face = jnp.asarray(np.where(
        (_idx >= band_range_right[0] - _off)
        & (_idx < band_range_right[1] - _off), 1.0, 0.0), dtype=jnp.float64)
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
    if parent_psi is not None and hasattr(parent_psi, "psi_G"):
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
        _n_par_pre, _nb_p_pre, _ns_pre, _ngk_c_pre = (int(v) for v in parent_psi.psi_G.shape)
        _b_lo_pre = int(band_range_full[0])
        _b_hi_pre = min(int(band_range_full[1]),
                        int(getattr(meta, "b_id_4_user", 0) or band_range_full[1]))
        _nb_pre = _b_hi_pre - _b_lo_pre
        _wl_pre = np.asarray(jax.device_get(weight_l_face))[:_nb_pre]
        _wr_pre = np.asarray(jax.device_get(weight_r_face))[:_nb_pre]
        if _nb_p_pre != _nb_pre:
            _wl_pre = np.pad(_wl_pre, (0, _nb_p_pre - _nb_pre))
            _wr_pre = np.pad(_wr_pre, (0, _nb_p_pre - _nb_pre))
        _eq_win_pre = bool(np.array_equal(_wl_pre, _wr_pre))
        _c_plan_pre = max(int(mubatch_plan.min_c), int(mubatch_plan.b) // _P)
        _mb_pre = _zmb.best_owner_orbit_batches(
            k_unfold_plan, int(n_rmu_padded), _P, c_max=int(_c_plan_pre))
        _c_out_pre, _n_blk_pre = _route_g_plane_chunk(mubatch_plan, int(_mb_pre.c), _P)
        _kern_args_pre = dict(
            mesh=mesh_xy, kgrid=tuple(int(v) for v in kgrid), fft_grid=_fft_grid,
            ns=int(meta.nspinor), b=int(_mb_pre.b),
            q_sel=q_irr_full_idx, q_axis=_q_ax_pre, q_neg=_q_neg_idx,
            qvec_frac=q_irr_frac,
            n_col=int(_cyl_pre[0].shape[1]), n_s=int(_cyl_pre[0].shape[2]),
            plane_from_col=_plane_from_col_pre, n_pg=int(mubatch_plan.r_sub),
            axis=_axis, n_src=_n_par_pre, vertices=vertices,
            c_out=_c_out_pre, n_blk=_n_blk_pre,
            n_pc=int(mubatch_plan.p_chunk(int(_mb_pre.b))),
            vertex_terms=_vertex_terms, equal_windows=_eq_win_pre,
            zc_static=_zt_pre[0])
        _kern_pre = _zmb.make_route_g_kernel(**_kern_args_pre)
        _rep_sh = NamedSharding(mesh_xy, P())
        _rank_sh = NamedSharding(mesh_xy, P(('x', 'y')))
        _g_sh = NamedSharding(mesh_xy, P(None, None, None, ('x', 'y')))
        _g3_sh = NamedSharding(mesh_xy, P(None, ('x', 'y'), None))
        _ngk_child_pre = int(wfn.gvecs(k="full_bz").shape[1])
        _spin_shape_pre = tuple(int(v) for v in np.asarray(k_unfold_plan.spin_action_full).shape)
        _S = jax.ShapeDtypeStruct
        _abs_args = (
            _S((_n_par_pre, _nb_p_pre, _ns_pre, _ngk_c_pre), parent_psi.psi_G.dtype, sharding=_g_sh),
            _S((_nb_p_pre,), _wl_pre.dtype, sharding=_rep_sh),
            _S((_nb_p_pre,), _wr_pre.dtype, sharding=_rep_sh),
            _S((_n_par_pre, 3), jnp.float64, sharding=_rep_sh),
            _S((_n_par_pre, _ngk_c_pre, 3), jnp.int32, sharding=_g3_sh),
            _S((int(_mb_pre.b), 3), jnp.float64, sharding=_rep_sh),
            _S((int(_mb_pre.b),), jnp.float64, sharding=_rep_sh),
            tuple(_S(np.asarray(a).shape, np.asarray(a).dtype, sharding=_rep_sh) for a in _cyl_pre[:2]),
            tuple(_S(a.shape, a.dtype, sharding=_rep_sh) for a in _zt_pre),
            (
                _S((nk_tot,), jnp.int32, sharding=_rep_sh),
                _S((nk_tot,), jnp.int32, sharding=_rep_sh),
                _S((nk_tot,), jnp.bool_, sharding=_rep_sh),
                _S(_spin_shape_pre, jnp.complex128, sharding=_rep_sh),
                _S((nk_tot, _ngk_child_pre), jnp.int32, sharding=_rep_sh),
                _S((nk_tot, _ngk_child_pre), jnp.complex128, sharding=_rep_sh),
                _S((nk_tot, 3), jnp.float64, sharding=_rep_sh),
            ),
            tuple(_S(a.shape, a.dtype, sharding=_rank_sh)
                  for a in (_mb_pre.left_perm[0], _mb_pre.left_L[0])),
        )
        _fut_pre = _compile_ahead(_kern_pre, *_abs_args)
        _precompiled_route_g[(int(_c_plan_pre), int(_n_blk_pre))] = (
            _mb_pre, _c_out_pre, _n_blk_pre, _kern_args_pre, _kern_pre, _fut_pre)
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
        from .lr_channels import lr_channel_slots
        _lr_pre = (
            lr_channel_slots(
                q_irr_frac, _gflat_gvec_components,
                bvec=_bvec_pre, sys_dim=int(meta.sys_dim),
                ngk_per_q=_gflat_ngk_per_q, strict=False)[0]
            if int(meta.sys_dim) in (2, 3) else None)
        _precompile_n_keep = int(_head_shell(n_q_disk, _one_leg_pre, _head_pre, _lr_pre).shape[1])

    _parent_psi_spilled = False
    if parent_psi is not None and getattr(parent_psi, "psi_G", None) is not None:
        from .gw_init import should_spill_parent_psi_during_cct, spill_parent_psi_g
        _px_sp, _py_sp = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])
        _P_sp = max(1, _px_sp * _py_sp)
        _psi_g_bytes = float(parent_psi.psi_G.size * parent_psi.psi_G.dtype.itemsize) / _P_sp
        _faces_bytes = float(
            psi_mun_parent.size * psi_mun_parent.dtype.itemsize
            + psi_nmu_parent.size * psi_nmu_parent.dtype.itemsize
        ) / _P_sp
        # Reflect true post-scan Stage 1 eigh peak (~3.5 * n_q * tile for scalar charge,
        # plus 1 factor per extra vertex channel) so parent_psi.psi_G spills reliably when tight.
        _cct_factor_bytes = float(
            n_q_disk * (n_rmu_padded // _px_sp) * (n_rmu_padded // _py_sp)
            * 16 * (2.5 + len(vertices))
        )
        if mubatch_plan is not None and getattr(mubatch_plan, "budget_bytes", 0):
            _sp_budget = float(mubatch_plan.budget_bytes)
        else:
            from common.gpu_utils import device_budget_bytes
            _sp_budget = float(device_budget_bytes())
        if should_spill_parent_psi_during_cct(
                _psi_g_bytes, _cct_factor_bytes, _faces_bytes, _sp_budget):
            log.info(
                f"  [ISDF spill] spilling parent_psi.psi_G ({_psi_g_bytes / 1e9:.2f} GB/rank) "
                f"to host across zeta_fit.CCT + cholesky (psi_G + CCT/factor + faces = "
                f"{(_psi_g_bytes + _cct_factor_bytes + _faces_bytes) / 1e9:.2f} GB/rank > "
                f"0.75 * {_sp_budget / 1e9:.2f} GB/rank)"
            )
            parent_psi = spill_parent_psi_g(parent_psi)
            _parent_psi_spilled = True

    channels = []
    _charge_rank = None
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
            C_q = c_q_from_psi_sm(
                kgrid=kgrid, mesh_xy=mesh_xy,
                psi_mun_parent=psi_mun_parent, psi_nmu_parent=psi_nmu_parent,
                weight_l=weight_l_face, weight_r=weight_r_face,
                gemm=_face_gemm, k_unfold_plan=k_unfold_plan,
                q_rows=q_irr_full_idx,
                q_neg_idx=_q_neg_idx,
                pad_active_mask=(mu_basis.active_mask if need_pad_diag else None),
                n_logical=(float(n_rmu) if need_pad_diag else None),
                equal_windows=(not _complete_pairs),
                terms=terms)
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
            cplus.take_rank()                  # drop a stale rank (another fit's)
            _factor = factor_c_q(
                C_q_flat, mesh_xy, vertex_mu_L=v,
                n_rmu_logical=n_rmu_solve, solver_kind=_kind,
                zeta_rcond=zeta_rcond, consume=(v == 0))
            if v == 0:
                # The charge cut's kept rank, read on the host by its report.
                _charge_rank = cplus.take_rank()
            # The charge factor is one array; a current factor is (factor, piv).
            L_q, lu_piv = _factor if v != 0 else (_factor, None)
            if v != 0 and lu_piv is None:
                _kind = 'inverse'      # the mesh route: C⁻¹ on the face (core.transverse_factor_layout)
            timing.stage_wait(L_q)
            log.debug(f"  μ_L={v} factor: {_kind} -> "
                     f"{'hoisted pivoted LU' if lu_piv is not None else 'C^-1 on the face' if _kind == 'inverse' else 'B on the face'} "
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
            with timing.section("zeta_fit.write_headers"):
                with SlabIO(path, mode='w', mesh=mesh_xy):
                    pass
                def headers():
                    copy_mf_header(_wfn_src_path, path, dst_mode='a')
                    write_isdf_header(path, _isdf_hdr, mode='a')
                from common.collectives import rank0_transaction
                rank0_transaction(path, stage="zeta_fit_headers", write=headers)
        channels.append(ZetaChannel(v, L_q, lu_piv, _kind, _write_file, output_files[v]))
    del _face_gemm
    if _parent_psi_spilled or hasattr(parent_psi, "restore"):
        with timing.section("zeta_fit.restore_parent_psi"):
            parent_psi = parent_psi.restore()
    if mubatch_plan is not None and getattr(mubatch_plan, "placement", None) == "host":
        from .gw_init import check_zstore_host_ram
        check_zstore_host_ram(float(mubatch_plan.store_bytes))

    _charge_rank_text = None
    if _charge_rank is not None:
        from isdf import cplus
        _charge_rank_text = cplus.rank_text(_charge_rank)
    t_mb0 = time.perf_counter()
    zetas, n_run, n_total = _fit_mubatch(
        wfn=wfn, meta=meta, centroid_indices=centroid_indices,
        mesh_xy=mesh_xy, plan=mubatch_plan, parent_psi=parent_psi,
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
        charge_rank_text=_charge_rank_text)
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
    except Exception:
        pass
    log.debug(f"  Zeta output μ_L={list(vertices)} (n_q_disk={n_q_disk}, "
             f"n_rmu={n_rmu}); μ-batch fit {time.perf_counter() - t_mb0:.1f}s, "
             f"device peak {_track_peak_mb / 1e9:.2f} GB")
    return _track_peak_mb, zetas
