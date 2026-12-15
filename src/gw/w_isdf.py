"""Screen charge and current response with typed parent transport and q-IBZ operators.

Facade + χ₀ orchestration module.  Leaf implementations live in:
- :mod:`gw.chi0_kernels` — χ₀ minimax, fractional-contour, 2D sub-tile, and mode-11 kernels
- :mod:`gw.w_dyson` — symmetric-root Dyson primitives, unified W solve, and 1-q host-staged Dyson
- :mod:`gw.w_photon` — static four-current / Dirac photon response and coupled screening
"""
from ffi import _services
_services.ensure_on_path()
from distrib_la import mesh_key as _mesh_key
import sys as _sys
import time
import types as _types
import weakref
from functools import partial

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

import numpy as np

from common.log import get_logger

log = get_logger(__name__)

from common.collectives import (
    device_put_process_local,
    device_put_process_local_cached,
    device_put_process_tiles,
)
from common.jax_compile_cache import ensure_jax_compile_cache
from .efermi import band_in_occupation_window
from .minimax_screening import MinimaxNodes
from . import chi0_kernels as _chi0_kernels
from . import w_dyson as _w_dyson
from . import w_photon as _w_photon
from .chi0_kernels import (
    _FRACTIONAL_PAIR_TILE,
    _cached_sharded_c128_zeros_program,
    _chi_face_panel_count,
    _get_chi_fractional_contour_kernel,
    _get_chi_fractional_q_kernel_face,
    _get_chi_minimax_kernel,
    _get_chi_minimax_kernel_subtile_2d,
    _get_chi_resident_zeros_fn,
    _get_chi_subtile_resident_updater,
    _normalize_selected_q,
    _parent_face_unfold_operands,
    _place_on_carrier,
    _validate_q_neg_involution,
    choose_chi_subtile_2d,
)


def _chi_parent_face_kwargs(wfns) -> dict:
    """Return Green-function shape and typed raw-parent transport arguments."""
    from .wavefunction_bundle import green_face_kernel_kwargs
    return green_face_kernel_kwargs(wfns)


def _chi_layout_operands(wfns, eref):
    """Select face operands and physical valence/conduction masks for the minimax response."""
    s = wfns.slices
    carrier = wfns.green_parent
    if carrier is None:
        carrier = wfns
    mask_v = carrier.band_mask(s.val)
    mask_c = carrier.band_mask(s.cond)
    eref_f = float(eref)
    if eref_f == 0.0:
        enk_full = carrier.enk
    else:
        enk_h = np.asarray(jax.device_get(carrier.enk), dtype=np.dtype(carrier.enk.dtype)) - eref_f
        enk_full = _place_on_carrier(enk_h, carrier.enk, cached=False)
    psi_mun_op = carrier.psi_nmu if carrier.psi_mun is None else carrier.psi_mun
    return (psi_mun_op, carrier.psi_nmu,
            mask_v, mask_c, enk_full)


# ----------------------------------------------------------------------------
# Gapped imaginary-time response (step occupations): host prep and wrappers.
# Every public entry below builds its nodes through ``_minimax_chi_operands``
# and runs the one kernel through ``_run_minimax_chi``.
# ----------------------------------------------------------------------------

def _gap_edges(wfns, energy_reference):
    """Return ``(eref, vmax, cmin)``: the step partition's valence maximum and conduction minimum about ``energy_reference``, host floats in Ry.

    This zero-temperature imaginary-time producer is bounded only for a
    positive gap: every node factor ``e^{-(e_c - e_v) tau}`` and the prefold
    ``e^{-tau E_gap}`` decay when ``cmin > vmax`` and grow without bound for
    an overlapping valence/conduction pair.  The gap is checked here, on the
    replicated energy table every rank reads, so the refusal is collective.
    """
    s = wfns.slices
    eref = 0.0 if energy_reference is None else float(energy_reference)
    enk_v_host = np.asarray(jax.device_get(wfns.enk[:, s.val]), dtype=np.float64) - eref
    enk_c_host = np.asarray(jax.device_get(wfns.enk[:, s.cond]), dtype=np.float64) - eref
    vmax, cmin = float(np.max(enk_v_host)), float(np.min(enk_c_host))
    if not cmin > vmax:
        raise ValueError(
            "GATE chi0_laplace_needs_gap: the zero-temperature imaginary-time "
            "chi0 received overlapping valence and conduction energies.\n"
            f"  got:  cmin - vmax = {cmin - vmax!r} Ry over slices.val / "
            "slices.cond\n"
            "  want: cmin - vmax > 0\n"
            "  why:  the node factors e^{-(e_c - e_v) tau} of an overlapping "
            "pair grow with tau; the sum diverges instead of converging\n"
            "  fix:  a gapless system takes the fractional-occupation routes "
            "(compute_mode = mpa on a WFN whose occupations make it a metal)\n"
            "  doc:  docs/theory/bispinor-gw.md#dyson")
    return eref, vmax, cmin


def _minimax_chi_operands(wfns, eref, vmax, cmin, t, alpha):
    """Pack complex128 nodes with the face operands and the two edge references."""
    ref = wfns.enk
    nodes = MinimaxNodes(
        t=_place_on_carrier(np.asarray(t, dtype=np.complex128), ref),
        alpha=_place_on_carrier(np.asarray(alpha, dtype=np.complex128), ref),
    )
    return (
        nodes, *_chi_layout_operands(wfns, eref),
        _place_on_carrier(np.asarray(vmax, dtype=np.float64), ref),
        _place_on_carrier(np.asarray(cmin, dtype=np.float64), ref),
    )


# One-shot metadata handoff from precompile_chi0 -> compute_chi0 (zero device arrays)
# so compile-time table allocations never cause compute_chi0 to re-plan a different 2D grid.
# Keyed by weakref.ref(k_unfold_plan) with weakref.finalize eviction (never raw id()).
_CHI_PRECOMPILED_SUBTILE_ROOM: dict = {}
#: Bounded compiled-executable cache for ``_run_minimax_chi``'s ``prepare_green_operands``
#: path, keyed by ``(id(selected), sum_layout, abstract_leaf_signatures)``.
#: Each value stores ``(selected, executable)`` so ``id(selected)`` stays pinned while cached.
_MINIMAX_CHI_EXEC_CACHE: dict = {}
_MINIMAX_CHI_EXEC_CACHE_MAX = 64


def clear_chi_precompile_cache() -> None:
    """Clear the precompile_chi0 -> compute_chi0 handoff and minimax executable caches."""
    _CHI_PRECOMPILED_SUBTILE_ROOM.clear()
    _MINIMAX_CHI_EXEC_CACHE.clear()


try:
    import runtime as _runtime_hooks
    if hasattr(_runtime_hooks, "register_stage_cache_hook"):
        _runtime_hooks.register_stage_cache_hook(
            "gw.w_isdf.clear_chi_precompile_cache", clear_chi_precompile_cache,
        )
except (ImportError, AttributeError, RuntimeError) as _hook_exc:
    log.debug("register_stage_cache_hook skipped for clear_chi_precompile_cache: %s", _hook_exc)


def _run_minimax_chi(wfns, meta, mesh_xy, args, *, n_out=1,
                     complex_contour=False, compile_only=False,
                     selected_q=None, q_neg_idx=None,
                     return_host_spill: bool = False,
                     out_spill=None,
                     _force_chi_subtile_2d: tuple[int, int] | None = None):
    """Execute, or only lower and compile, the gapped response kernel on ``args``.

    The kernel is sized from the carrier ``_chi_layout_operands`` hands it:
    the raw parents with their unfold plan when present, else the full-k faces.
    When 1x1 resident ``"axis"`` does not fit HBM, automatically cascades to 2D
    ``(μ_b, ν_c)`` sub-tile ``"axis"`` (streaming directly into a ``QHostSpill``
    in ``<= 512 MiB`` strips when ``return_host_spill=True``), falling back to
    ``"face"`` only if orbit cuts cannot fit.
    """
    ensure_jax_compile_cache()
    from .subtile_stream import is_psi_nmu_sharding
    left_is_nmu = (args[1] is args[2]) or is_psi_nmu_sharding(args[1])
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    nk = int(kgrid[0] * kgrid[1] * kgrid[2])
    real_times = not np.any(np.imag(np.asarray(jax.device_get(args[0].t))))
    pkwargs = _chi_parent_face_kwargs(wfns)
    k_unfold_plan = pkwargs.get("k_unfold_plan")
    face_shape = pkwargs.get("face_shape")
    right_face_shape = pkwargs.get("right_face_shape")
    can_subtile_fused = (
        face_shape is not None
        and right_face_shape is None
        and k_unfold_plan is not None
        and not isinstance(k_unfold_plan, tuple)
    )
    chi_plan = None
    if can_subtile_fused:
        from distrib_la import mesh_platform as _mesh_platform

        n_q_out = nk if selected_q is None else len(tuple(selected_q))
        if _force_chi_subtile_2d is not None:
            chi_plan = choose_chi_subtile_2d(
                mesh_xy=mesh_xy, kgrid=kgrid, k_unfold_plan=k_unfold_plan,
                face_shape=face_shape, n_out=int(n_out), n_q_out=int(n_q_out),
                complex_contour=bool(complex_contour), real_times=bool(real_times),
                out_host_spill=bool(return_host_spill),
                _force_chi_subtile_2d=_force_chi_subtile_2d,
            )
        elif str(_mesh_platform(mesh_xy)).upper() != "CPU":
            from common.gpu_utils import device_budget_bytes
            from lxkit import memory as _mem

            nk_in_p, nb_full_p, n_rmu_p, ns_p = (int(v) for v in face_shape)
            ranks_p = max(1, int(mesh_xy.size))
            f_est = (
                (1.0 if left_is_nmu else 2.0)
                * 16.0 * float(nk_in_p) * float(nb_full_p) * float(ns_p) * float(n_rmu_p)
                / float(ranks_p)
            )
            qm_est = float(n_q_out) * 16.0 * float(n_rmu_p) * float(n_rmu_p) / float(ranks_p)
            residents_est = f_est if bool(return_host_spill) else (qm_est + f_est)
            b_cur = float(device_budget_bytes())
            live_cur = float(_mem.room(bucketed=False)) if _mem.run() else None
            room_cur = max(
                0.0,
                min(b_cur - residents_est, live_cur) if live_cur is not None else (b_cur - residents_est),
            )
            try:
                plan_ref = weakref.ref(k_unfold_plan)
            except TypeError:
                plan_ref = None
            pre_key = (
                (
                    _mesh_key(mesh_xy), kgrid, int(n_out), int(n_q_out),
                    bool(complex_contour), bool(real_times), bool(return_host_spill),
                    tuple(int(v) for v in face_shape), plan_ref,
                )
                if plan_ref is not None else None
            )
            if compile_only:
                chi_plan = choose_chi_subtile_2d(
                    mesh_xy=mesh_xy, kgrid=kgrid, k_unfold_plan=k_unfold_plan,
                    face_shape=face_shape, n_out=int(n_out), n_q_out=int(n_q_out),
                    complex_contour=bool(complex_contour), real_times=bool(real_times),
                    out_host_spill=bool(return_host_spill),
                    budget_bytes=b_cur, F_bytes=residents_est, live_room_bytes=room_cur,
                )
                if pre_key is not None:
                    _CHI_PRECOMPILED_SUBTILE_ROOM[pre_key] = (b_cur, room_cur, chi_plan)
                    weakref.finalize(
                        k_unfold_plan, _CHI_PRECOMPILED_SUBTILE_ROOM.pop, pre_key, None,
                    )
            else:
                pre_hit = (
                    _CHI_PRECOMPILED_SUBTILE_ROOM.pop(pre_key, None)
                    if (pre_key is not None and plan_ref is not None and plan_ref() is k_unfold_plan)
                    else None
                )
                _pre_plan = pre_hit[2] if pre_hit is not None else None
                _pre_peak = getattr(_pre_plan, "peak_bytes", None)
                if (
                    pre_hit is not None
                    and abs(pre_hit[0] - b_cur) <= 1.0
                    and (
                        (_pre_peak is not None and room_cur > 0.0 and float(_pre_peak) <= 0.90 * room_cur)
                        or (_pre_peak is None and (pre_hit[1] <= 0.0 or room_cur >= 0.85 * pre_hit[1]))
                    )
                ):
                    chi_plan = _pre_plan
                else:
                    chi_plan = choose_chi_subtile_2d(
                        mesh_xy=mesh_xy, kgrid=kgrid, k_unfold_plan=k_unfold_plan,
                        face_shape=face_shape, n_out=int(n_out), n_q_out=int(n_q_out),
                        complex_contour=bool(complex_contour), real_times=bool(real_times),
                        out_host_spill=bool(return_host_spill),
                        budget_bytes=b_cur, F_bytes=residents_est, live_room_bytes=room_cur,
                    )
    if chi_plan is not None:
        from common.collectives import (
            allocate_q_host_spill,
            is_disk_spill,
            release_host_spill,
            write_q_host_subtile,
        )
        from .production_report import log_stage_row
        from .subtile_stream import run_chi_subtile_2d_axis

        n_q_out = nk if selected_q is None else len(tuple(selected_q))
        if not compile_only:
            _spill_tag = ", host-spill" if return_host_spill else ""
            log_stage_row(
                "layout",
                f"axis ({chi_plan.n_row_slabs}x{chi_plan.n_col_slabs} sub-tiles, "
                f"S={chi_plan.S_rows}x{chi_plan.S_cols}, R={chi_plan.R}{_spill_tag})",
            )
        nk_in, nb_full, n_rmu, ns = (int(v) for v in face_shape)
        _in_layout = getattr(wfns, "layout", "face")
        sub_kern = _get_chi_minimax_kernel_subtile_2d(
            mesh_xy, kgrid, nk, int(n_out), bool(complex_contour), face_shape,
            k_unfold_plan=k_unfold_plan, plan_2d=chi_plan,
            real_times=bool(real_times), selected_q=selected_q, q_neg_idx=q_neg_idx)
        psi_mun, psi_nmu = args[1], args[2]
        if compile_only:
            run_chi_subtile_2d_axis(
                psi_mun, psi_nmu, chi_plan,
                mesh_xy=mesh_xy, ns=ns,
                on_tile_fn=None,
                input_layout=_in_layout,
                compile_only=True,
                on_compile_only_fn=lambda out_r_abs, out_c_abs, rw0, cspec0: (
                    sub_kern.lower(args[0], out_r_abs, out_c_abs, *args[3:], rw0, cspec0).compile()
                ),
            )
            return None

        nat = NamedSharding(mesh_xy, P(None, "x", "y"))
        hosts: list = []
        owned_hosts: list = []
        accs: list = []
        upd_res = None
        try:
            if return_host_spill:
                if out_spill is not None:
                    if int(n_out) == 1:
                        hosts.append(out_spill)
                    elif isinstance(out_spill, (tuple, list)) and len(out_spill) == int(n_out):
                        hosts.extend(out_spill)
                    else:
                        raise ValueError(
                            f"_run_minimax_chi: out_spill must be a sequence of length "
                            f"n_out={int(n_out)}, got {type(out_spill).__name__}"
                        )
                else:
                    for _ in range(int(n_out)):
                        h_new = allocate_q_host_spill(
                            (n_q_out, n_rmu, n_rmu), np.complex128, nat, preallocate=True,
                        )
                        hosts.append(h_new)
                        owned_hosts.append(h_new)
            else:
                _z_fn = _get_chi_resident_zeros_fn(mesh_xy, n_q_out, n_rmu)
                for _ in range(int(n_out)):
                    accs.append(_z_fn())
                upd_res = _get_chi_subtile_resident_updater(
                    mesh_xy, chi_plan.S_rows, chi_plan.S_cols,
                )

            def _on_minimax_tile(
                _c_idx, _b_idx, psi_left_b, psi_right_c, rw_d, cspec_d,
                *, rs, rlo, rhi, cs, clo, chi_c, rs_d, rlo_d, rhi_d, cs_d, clo_d, chi_d,
            ):
                sub_out = None
                try:
                    sub_out = sub_kern(args[0], psi_left_b, psi_right_c, *args[3:], rw_d, cspec_d)
                    sub_planes = (sub_out,) if int(n_out) == 1 else sub_out
                    if return_host_spill:
                        for o in range(int(n_out)):
                            write_q_host_subtile(
                                hosts[o], sub_planes[o], rs, rlo, rhi, cs, clo, chi_c, delete=True,
                            )
                    else:
                        for o in range(int(n_out)):
                            accs[o] = upd_res(
                                accs[o], sub_planes[o], rs_d, rlo_d, rhi_d, cs_d, clo_d, chi_d,
                            )
                        jax.block_until_ready(accs)
                finally:
                    for leaf in jax.tree.leaves(sub_out):
                        if isinstance(leaf, jax.Array) and not leaf.is_deleted():
                            leaf.delete()

            run_chi_subtile_2d_axis(
                psi_mun, psi_nmu, chi_plan,
                mesh_xy=mesh_xy, ns=ns,
                on_tile_fn=_on_minimax_tile,
                input_layout=_in_layout,
            )
        except BaseException:
            for h in owned_hosts:
                release_host_spill(h)
            hosts.clear()
            owned_hosts.clear()
            for a in accs:
                if isinstance(a, jax.Array) and not a.is_deleted():
                    a.delete()
            accs.clear()
            raise
        if return_host_spill:
            for h in hosts:
                if is_disk_spill(h):
                    h.flush(agree=True)
            return hosts[0] if int(n_out) == 1 else tuple(hosts)
        return accs[0] if int(n_out) == 1 else tuple(accs)

    def _finalize_chi_spill(res):
        if not return_host_spill:
            return res
        from common.collectives import (
            is_disk_spill,
            release_host_spill,
            spill_to_q_host,
            write_q_host_slice,
        )
        if int(n_out) == 1:
            if out_spill is not None:
                if (is_disk_spill(out_spill)
                        and tuple(int(s) for s in out_spill.shape) != tuple(int(s) for s in res.shape)):
                    out_spill.reset_for_reuse(
                        tuple(int(s) for s in res.shape), np.dtype(res.dtype), res.sharding,
                    )
                write_q_host_slice(out_spill, 0, res, delete=True)
                if is_disk_spill(out_spill):
                    out_spill.flush(agree=True)
                return out_spill
            return spill_to_q_host(res, delete=True)
        if out_spill is not None:
            if not isinstance(out_spill, (tuple, list)) or len(out_spill) != int(n_out):
                raise ValueError(
                    f"_run_minimax_chi: out_spill must be a sequence of length "
                    f"n_out={int(n_out)}, got {type(out_spill).__name__}"
                )
            for plane, sp in zip(res, out_spill):
                if (is_disk_spill(sp)
                        and tuple(int(s) for s in sp.shape) != tuple(int(s) for s in plane.shape)):
                    sp.reset_for_reuse(
                        tuple(int(s) for s in plane.shape), np.dtype(plane.dtype), plane.sharding,
                    )
                write_q_host_slice(sp, 0, plane, delete=True)
                if is_disk_spill(sp):
                    sp.flush(agree=True)
            return tuple(out_spill)
        spilled: list = []
        try:
            for plane in res:
                spilled.append(spill_to_q_host(plane, delete=True))
            return tuple(spilled)
        except BaseException:
            for sp in spilled:
                release_host_spill(sp)
            for plane in res:
                release_host_spill(plane)
            raise

    kernel = _get_chi_minimax_kernel(
        mesh_xy, kgrid, n_out=n_out, complex_contour=complex_contour,
        real_times=real_times, selected_q=selected_q, q_neg_idx=q_neg_idx,
        left_is_nmu=left_is_nmu, **pkwargs)
    if hasattr(kernel, "row_plan"):

        from .subtile_stream import prepare_green_operands

        selected_R_box: list[int] = [int(getattr(kernel, "R", kernel.row_plan.rows))]

        def build(sum_layout, prepared):
            selected = _get_chi_minimax_kernel(
                mesh_xy, kgrid, n_out=n_out, complex_contour=complex_contour,
                real_times=real_times, sum_layout=sum_layout,
                selected_q=selected_q, q_neg_idx=q_neg_idx,
                left_is_nmu=(left_is_nmu and sum_layout == "face"),
                **pkwargs)
            selected_R_box[0] = int(getattr(selected, "R", selected.row_plan.rows))
            exec_args = (args[0], *prepared, *args[3:])
            sel_ref = weakref.ref(selected)
            exec_key = (
                sel_ref,
                str(sum_layout),
                tuple(
                    (
                        tuple(int(d) for d in leaf.shape),
                        str(leaf.dtype),
                        getattr(leaf, "sharding", None),
                    )
                    for leaf in jax.tree.leaves(exec_args)
                ),
            )
            executable = _MINIMAX_CHI_EXEC_CACHE.get(exec_key)
            if executable is None:
                executable = selected.lower(*exec_args).compile()
                if len(_MINIMAX_CHI_EXEC_CACHE) >= _MINIMAX_CHI_EXEC_CACHE_MAX:
                    _MINIMAX_CHI_EXEC_CACHE.pop(next(iter(_MINIMAX_CHI_EXEC_CACHE)))
                _MINIMAX_CHI_EXEC_CACHE[exec_key] = executable
                weakref.finalize(selected, _MINIMAX_CHI_EXEC_CACHE.pop, exec_key, None)
            return executable, [executable], selected.native_scratch

        sum_layout, prepared, executable = prepare_green_operands(
            args[1:3], mesh_xy, build, label="Minimax response", compile_only=compile_only)
        if compile_only:
            return None

        from .production_report import log_stage_row
        if sum_layout == "axis":
            log_stage_row("layout", f"axis (R={selected_R_box[0]})")
        else:
            _nk_in, _nb_f, _n_rmu, _ns = (int(v) for v in face_shape)
            _n_pan = _chi_face_panel_count(
                nk_in=_nk_in, nb_full=_nb_f, n_rmu=_n_rmu, ns=_ns,
                R=selected_R_box[0], mesh_xy=mesh_xy)
            log_stage_row("layout", f"face (SUMMA, R={selected_R_box[0]}, {_n_pan} panels)")

        def _release_axis_prepared():
            borrowed = {id(a) for a in args[1:3]}
            for arr in jax.tree.leaves(prepared):
                if isinstance(arr, jax.Array) and id(arr) not in borrowed and not arr.is_deleted():
                    arr.delete()

        try:
            out = executable(args[0], *prepared, *args[3:])
        except BaseException:
            if sum_layout == "axis":
                try:
                    live_prepared = [
                        a for a in jax.tree.leaves(prepared)
                        if isinstance(a, jax.Array) and not a.is_deleted()
                    ]
                    if live_prepared:
                        jax.block_until_ready(live_prepared)
                except BaseException as _sync_exc:
                    log.debug("error unwind: block_until_ready(prepared) failed: %s", _sync_exc)
                _release_axis_prepared()
            raise
        if sum_layout == "axis":
            # Explicitly release freshly-placed axis banks before Dyson begins
            # so they never overlap asynchronously with W.compile / W.exec.
            jax.block_until_ready(out)
            _release_axis_prepared()
        return _finalize_chi_spill(out)
    if compile_only:
        kernel.lower(*args).compile()
        return None
    out = kernel(*args)
    return _finalize_chi_spill(out)


def _laplace_chi_args(wfns, quad, energy_reference):
    """Real-node operands with the one-orientation prefold in the weights; see docs/theory/bispinor-gw.md#dyson."""
    eref, vmax, cmin = _gap_edges(wfns, energy_reference)
    E_gap = cmin - vmax
    tau = np.asarray(quad.tau, dtype=np.float64)
    # Fold the one-orientation prefactor (-exp(-τ·E_gap)) into α.  The
    # kernel adds A_R + conj(A_R), the two ordered particle-hole
    # orientations, before this weight is applied.
    alpha_chi = -1.0 * np.asarray(quad.alpha, dtype=np.float64) * np.exp(-tau * E_gap)
    return _minimax_chi_operands(wfns, eref, vmax, cmin, tau, alpha_chi)


def compute_chi0(wfns, quad, meta, mesh_xy, *, energy_reference=0.0, selected_q=None,
                 return_host_spill: bool = False,
                 out_spill=None,
                 _force_chi_subtile_2d: tuple[int, int] | None = None):
    """Compute χ₀(q) from a wavefunction bundle and minimax quadrature; see docs/theory/bispinor-gw.md#dyson."""
    return _run_minimax_chi(
        wfns, meta, mesh_xy, _laplace_chi_args(wfns, quad, energy_reference),
        selected_q=selected_q, return_host_spill=bool(return_host_spill),
        out_spill=out_spill,
        _force_chi_subtile_2d=_force_chi_subtile_2d)


def precompile_chi0(wfns, quad, meta, mesh_xy, *, energy_reference=None, selected_q=None,
                    return_host_spill: bool = False,
                    _force_chi_subtile_2d: tuple[int, int] | None = None):
    """AOT lower+compile of the χ₀ minimax kernel at the real input shapes/shardings — warms the JAX in-process cache so the first ``compute_chi0`` call is execution-only; see docs/theory/bispinor-gw.md#dyson."""
    if len(np.asarray(quad.tau)) == 0:
        return  # compute_chi0 falls through to a static-zeros path — nothing to compile
    _run_minimax_chi(wfns, meta, mesh_xy,
                     _laplace_chi_args(wfns, quad, energy_reference),
                     compile_only=True, selected_q=selected_q,
                     return_host_spill=bool(return_host_spill),
                     _force_chi_subtile_2d=_force_chi_subtile_2d)


def _chi0_imag_ordered_kernel_args(wfns, quad, energy_reference):
    """Nodes/operands of the ordered imaginary-axis route (see below)."""
    if getattr(quad, "alpha_odd", None) is None:
        raise ValueError(
            "GATE chi0_imag_ordered_needs_odd_kernel: the ordered response "
            "received no odd quadrature weights.\n"
            "  got:  quad.alpha_odd = None\n"
            "  want: build_imag_probe_response_rule(..., with_odd_kernel = true)\n"
            "  why:  without odd weights the time-reversal-odd response "
            "channel is zero by construction\n"
            "  doc:  docs/theory/gn-ppm-nonhermitian.md")
    eref, vmax, cmin = _gap_edges(wfns, energy_reference)
    E_gap = cmin - vmax
    tau = np.asarray(quad.tau, dtype=np.float64)
    alpha = np.asarray(quad.alpha, dtype=np.float64)
    beta = np.asarray(quad.alpha_odd, dtype=np.float64)
    if tau.shape != alpha.shape or tau.shape != beta.shape:
        raise ValueError(
            "chi0_imag_ordered: tau, alpha and alpha_odd must share one "
            f"node axis; got {tau.shape}, {alpha.shape}, {beta.shape}")
    # gamma_l = -(alpha_l - i beta_l) e^{-tau_l E_gap}: the resolvent
    # -1/(x + i omega_p) of the kernel's OWN orientation (the -Delta pole,
    # docs/theory/gn-ppm-nonhermitian.md section 2).  The conjugate partner
    # receives conj(gamma) through the q-negated conjugate below.
    gamma = -(alpha - 1j * beta) * np.exp(-tau * E_gap)
    return _minimax_chi_operands(wfns, eref, vmax, cmin, tau, gamma)


def compute_chi0_imag_ordered(wfns, quad, meta, mesh_xy, *, q_neg_index,
                              energy_reference=0.0, selected_q=None,
                              return_host_spill: bool = False,
                              out_spill=None,
                              _force_chi_subtile_2d: tuple[int, int] | None = None):
    """χ₀(q; iω_p) with BOTH particle-hole orientations carrying their own frequency weight — the route for a deck whose measured time-reversal verdict is false; see docs/theory/bispinor-gw.md#dyson."""
    args = _chi0_imag_ordered_kernel_args(wfns, quad, energy_reference)
    nk = int(meta.nkx) * int(meta.nky) * int(meta.nkz)
    if selected_q is not None:
        q_neg = _validate_q_neg_involution(
            q_neg_index, nk, caller="compute_chi0_imag_ordered")
        q_sel = _normalize_selected_q(
            selected_q, nk, caller="compute_chi0_imag_ordered")
        q_neg_sel = tuple(int(q_neg[q]) for q in q_sel)
        return _run_minimax_chi(
            wfns, meta, mesh_xy, args, complex_contour=True,
            selected_q=q_sel, q_neg_idx=q_neg_sel,
            return_host_spill=bool(return_host_spill),
            out_spill=out_spill,
            _force_chi_subtile_2d=_force_chi_subtile_2d)
    if return_host_spill or _force_chi_subtile_2d is not None:
        q_neg = _validate_q_neg_involution(
            q_neg_index, nk, caller="compute_chi0_imag_ordered")
        return _run_minimax_chi(
            wfns, meta, mesh_xy, args, complex_contour=True,
            q_neg_idx=tuple(int(q) for q in q_neg),
            return_host_spill=bool(return_host_spill),
            out_spill=out_spill,
            _force_chi_subtile_2d=_force_chi_subtile_2d)
    F_q = _run_minimax_chi(wfns, meta, mesh_xy, args, complex_contour=True)
    # On the imaginary axis -conj(z) = z: the partner is the same sweep.
    qs, ps = _q_negation_pairs(
        q_neg_index, F_q.shape[0], caller="compute_chi0_imag_ordered", carrier_ref=F_q)
    return _complete_ordered_self(F_q, qs, ps)


def precompile_chi0_imag_ordered(wfns, quad, meta, mesh_xy, *,
                                 q_neg_index=None, energy_reference=None,
                                 selected_q=None,
                                 return_host_spill: bool = False,
                                 _force_chi_subtile_2d: tuple[int, int] | None = None):
    """AOT sibling of :func:`compute_chi0_imag_ordered` (compiles the exact
    same executable, including IBZ selection and ordered completion when
    ``selected_q`` is provided)."""
    if len(np.asarray(quad.tau)) == 0:
        return
    args = _chi0_imag_ordered_kernel_args(wfns, quad, energy_reference)
    q_sel = None
    q_neg_sel = None
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    nk = int(kgrid[0] * kgrid[1] * kgrid[2])
    if selected_q is not None:
        if q_neg_index is None:
            from symmetry_maps import q_negation_index
            q_neg_index = q_negation_index(kgrid)
        q_neg = _validate_q_neg_involution(
            q_neg_index, nk, caller="precompile_chi0_imag_ordered")
        q_sel = _normalize_selected_q(
            selected_q, nk, caller="precompile_chi0_imag_ordered")
        q_neg_sel = tuple(int(q_neg[q]) for q in q_sel)
    elif return_host_spill or _force_chi_subtile_2d is not None:
        if q_neg_index is None:
            from symmetry_maps import q_negation_index
            q_neg_index = q_negation_index(kgrid)
        q_neg = _validate_q_neg_involution(
            q_neg_index, nk, caller="precompile_chi0_imag_ordered")
        q_neg_sel = tuple(int(q) for q in q_neg)
    _run_minimax_chi(wfns, meta, mesh_xy, args, complex_contour=True,
                     compile_only=True, selected_q=q_sel, q_neg_idx=q_neg_sel,
                     return_host_spill=bool(return_host_spill),
                     _force_chi_subtile_2d=_force_chi_subtile_2d)


def _q_negation_operand(q_neg_index, nq, *, caller, carrier_ref=None):
    """Authenticate the full flat-q negation involution and place it as int32."""
    q_neg = np.asarray(q_neg_index)
    nq = int(nq)
    if (q_neg.shape != (nq,)
            or np.any(q_neg < 0) or np.any(q_neg >= nq)
            or not np.array_equal(q_neg[q_neg], np.arange(nq))):
        raise ValueError(
            f"{caller}: q_neg_index must be an involution over the full "
            f"flat-q axis [0, {nq}); got shape {q_neg.shape}.")
    arr = np.asarray(q_neg, dtype=np.int32)
    return _place_on_carrier(arr, carrier_ref) if carrier_ref is not None else jnp.asarray(arr)


def _q_negation_pairs(q_neg_index, nq, *, caller, carrier_ref=None):
    """Validate the flat-q involution and return disjoint ``(qs, ps)`` pairs with ``qs <= ps``."""
    q_neg = np.asarray(q_neg_index)
    nq = int(nq)
    if (q_neg.shape != (nq,)
            or np.any(q_neg < 0) or np.any(q_neg >= nq)
            or not np.array_equal(q_neg[q_neg], np.arange(nq))):
        raise ValueError(
            f"{caller}: q_neg_index must be an involution over the full "
            f"flat-q axis [0, {nq}); got shape {q_neg.shape}.")
    qs = np.nonzero(np.arange(nq) <= q_neg)[0].astype(np.int32)
    ps = q_neg[qs].astype(np.int32)
    if carrier_ref is not None:
        return _place_on_carrier(qs, carrier_ref), _place_on_carrier(ps, carrier_ref)
    return jnp.asarray(qs, dtype=jnp.int32), jnp.asarray(ps, dtype=jnp.int32)


@partial(jax.jit, donate_argnums=(0,))
def _complete_ordered(F_q_z, F_q_reflected, q_neg):
    """``F_q(z) + conj(F_{-q}(-conj(z)))``; donates ``F_q_z`` in place (distinct buffers)."""
    return F_q_z + jnp.conj(jnp.take(F_q_reflected, q_neg, axis=0))


@partial(jax.jit, donate_argnums=(0,))
def _complete_ordered_self(F_q, qs, ps):
    """In-place ``F_q + conj(F_{-q})`` over disjoint involution pairs ``(qs, ps)`` (1× peak)."""
    def _step(i, arr):
        q, p = qs[i], ps[i]
        fq = jax.lax.dynamic_slice_in_dim(arr, q, 1, axis=0)
        fp = jax.lax.dynamic_slice_in_dim(arr, p, 1, axis=0)
        nq_val = fq + jnp.conj(fp)
        np_val = fp + jnp.conj(fq)
        arr = jax.lax.dynamic_update_slice_in_dim(arr, nq_val, q, axis=0)
        return jax.lax.dynamic_update_slice_in_dim(arr, np_val, p, axis=0)
    return jax.lax.fori_loop(0, qs.shape[0], _step, F_q)


@partial(jax.jit, donate_argnums=(0, 1))
def _complete_ordered_pair(F_q_z, F_q_reflected, qs, ps):
    """In-place paired completion of ``(F_q(z), F_q(-conj(z)))`` over disjoint ``(qs, ps)``."""
    def _step(i, carry):
        a, b = carry
        q, p = qs[i], ps[i]
        aq = jax.lax.dynamic_slice_in_dim(a, q, 1, axis=0)
        ap = jax.lax.dynamic_slice_in_dim(a, p, 1, axis=0)
        bq = jax.lax.dynamic_slice_in_dim(b, q, 1, axis=0)
        bp = jax.lax.dynamic_slice_in_dim(b, p, 1, axis=0)
        a = jax.lax.dynamic_update_slice_in_dim(a, aq + jnp.conj(bp), q, axis=0)
        a = jax.lax.dynamic_update_slice_in_dim(a, ap + jnp.conj(bq), p, axis=0)
        b = jax.lax.dynamic_update_slice_in_dim(b, bq + jnp.conj(ap), q, axis=0)
        b = jax.lax.dynamic_update_slice_in_dim(b, bp + jnp.conj(aq), p, axis=0)
        return a, b
    return jax.lax.fori_loop(0, qs.shape[0], _step, (F_q_z, F_q_reflected))


def _chi0_contour_alpha_rows(tau, weight_rows, frequency_sign, z_values,
                             E_gap):
    """Complete contour weights for both independent-particle resolvents; see docs/theory/bispinor-gw.md#dyson."""
    tau = np.asarray(tau, dtype=np.complex128)
    weight_rows = np.asarray(weight_rows, dtype=np.complex128)
    frequency_sign = np.asarray(frequency_sign)
    z_values = np.asarray(z_values, dtype=np.complex128)
    if (tau.ndim != 1 or z_values.ndim != 1 or z_values.size == 0 or
            frequency_sign.shape != tau.shape or
            weight_rows.shape != (z_values.size, tau.size)):
        raise ValueError(
            "chi0 contour requires tau/sign (L,), z (n_out,), and "
            "weight_rows (n_out,L)")
    if not np.all(np.isin(frequency_sign, (-1, 1))):
        raise ValueError("chi0 contour frequency_sign must contain only +/-1")
    exponent = -tau[None, :] * (
        float(E_gap) - frequency_sign[None, :] * z_values[:, None])
    return -weight_rows * np.exp(exponent)


def _chi0_contour_kernel_args(wfns, tau, weight_rows, frequency_sign,
                              z_values, energy_reference):
    """Prepare complex-frequency rows and the existing sharded operands."""
    eref, vmax, cmin = _gap_edges(wfns, energy_reference)
    tau = np.asarray(tau, dtype=np.complex128)
    alpha_rows = _chi0_contour_alpha_rows(
        tau, weight_rows, frequency_sign, z_values, cmin - vmax)
    return _minimax_chi_operands(
        wfns, eref, vmax, cmin, tau,
        alpha_rows[0] if alpha_rows.shape[0] == 1 else alpha_rows,
    ), alpha_rows.shape[0]


def compute_chi0_contour(wfns, tau, weight_rows, frequency_sign, z_values,
                         meta, mesh_xy, *, energy_reference=0.0):
    """Evaluate several complex-frequency chi0 values in one node sweep; see docs/theory/bispinor-gw.md#dyson."""
    args, n_out = _chi0_contour_kernel_args(
        wfns, tau, weight_rows, frequency_sign, z_values, energy_reference)
    return _run_minimax_chi(wfns, meta, mesh_xy, args, n_out=n_out,
                            complex_contour=True)


def compute_chi0_contour_ordered(
    wfns,
    time,
    weights,
    z_values,
    meta,
    mesh_xy,
    *,
    q_neg_index,
    energy_reference=0.0,
    return_reflected=False,
):
    """Evaluate magnetic contour samples with both ordered orientations; see docs/theory/bispinor-gw.md#dyson."""
    time = np.asarray(time, dtype=np.float64)
    weights = np.asarray(weights, dtype=np.float64)
    z = np.asarray(z_values, dtype=np.complex128)
    if (time.ndim != 1 or time.size == 0 or weights.shape != time.shape
            or z.ndim != 1 or z.size == 0):
        raise ValueError(
            "compute_chi0_contour_ordered: time/weights must be nonempty "
            f"(L,) arrays and z_values a nonempty (n_z,) array; got "
            f"{time.shape}, {weights.shape}, {z.shape}.")
    if (not np.all(np.isfinite(time)) or not np.all(np.isfinite(weights))
            or not np.all(np.isfinite(z)) or np.any(time <= 0.0)
            or np.any(np.imag(z) <= 0.0)):
        raise ValueError(
            "GATE chi0_contour_ordered_domain: nodes and weights must be "
            "finite, every time node must be positive, and every z value "
            "must be finite with Im(z) > 0. FALSE case: the damped-line "
            "quadrature and upper-half-plane MPA samples satisfy all three "
            "conditions.")

    # The reflected point remains in the upper half plane.  Both rows use
    # the kernel's native ``-1/(z+Delta)`` orientation: negative imaginary
    # time, frequency sign -1, and weights -i*h.  This is the orientation
    # whose imaginary-axis limit is exactly compute_chi0_imag_ordered's
    # ``-(alpha-i*beta)`` carrier.  Their partner relation is applied only
    # after this single response-kernel invocation.
    z_sweep = np.concatenate((z, -np.conj(z)))
    tau = -1j * time
    signs = -np.ones(time.size, dtype=np.int8)
    weight_rows = np.broadcast_to(
        -1j * weights, (z_sweep.size, time.size))

    args, n_out = _chi0_contour_kernel_args(
        wfns, tau, weight_rows, signs, z_sweep, energy_reference)
    orientations = _run_minimax_chi(wfns, meta, mesh_xy, args, n_out=n_out,
                                    complex_contour=True)
    if not isinstance(orientations, tuple):  # n_out == 2*n_z >= 2
        orientations = (orientations,)

    ori = list(orientations)
    del orientations
    if not return_reflected:
        q_neg_jax = _q_negation_operand(
            q_neg_index, ori[0].shape[0],
            caller="compute_chi0_contour_ordered", carrier_ref=ori[0])
        completed = []
        for i in range(z.size):
            a, b = ori[i], ori[z.size + i]
            ori[i] = ori[z.size + i] = None
            completed.append(_complete_ordered(a, b, q_neg_jax))
            del a, b
        return completed[0] if z.size == 1 else tuple(completed)
    qs, ps = _q_negation_pairs(
        q_neg_index, ori[0].shape[0],
        caller="compute_chi0_contour_ordered", carrier_ref=ori[0])
    completed, reflected = [], []
    for i in range(z.size):
        a, b = ori[i], ori[z.size + i]
        ori[i] = ori[z.size + i] = None
        p_i, r_i = _complete_ordered_pair(a, b, qs, ps)
        completed.append(p_i)
        reflected.append(r_i)
        del a, b
    primary = completed[0] if z.size == 1 else tuple(completed)
    reflected_out = reflected[0] if z.size == 1 else tuple(reflected)
    return primary, reflected_out


# ----------------------------------------------------------------------------
# Finite-temperature Matsubara response (Fermi-Dirac occupations).
# The gapped producer above is its beta -> infinity instance on the same kernel.
# ----------------------------------------------------------------------------

#: Largest |f_kn - FD(e_kn)| the finite-temperature producer accepts; the Fermi-
#: Dirac owner never clamps its table, so this is a consistency bound, not a dial.
MATSUBARA_OCCUPATION_TOLERANCE = 1e-10

#: Endpoint fields the Matsubara producer can contract today.  Current carriers
#: (CT/TT) enter the same producer through this argument.
MATSUBARA_VERTICES = ("charge",)

#: SC hold bandwidth margin (eV) added to :func:`matsubara_rule` on SC runs so
#: minor map-to-map QP bandwidth drift reuses the same tau node count with zero
#: kernel recompiles.  One-shot GW runs with zero padding.
MATSUBARA_HOLD_PAD_EV = 4.0


def matsubara_rule(wfns, occupation_state, nu_indices, *, rel_tol,
                   bandwidth_pad_ev: float = 0.0, hold_session: dict | None = None):
    """Resolve beta, mu, the live band count and the service tau rule for one occupation state.

    Returns ``(beta, mu, live_stop, rule)``.  ``beta = 1 / smearing_width_ry`` of a
    Fermi-Dirac state (no deck key); ``live_stop`` is the chi band window end
    (``slices.cond.stop``); the rule is ``minimax.matsubara_response_rule`` over
    the live bandwidth.  Refuses any family but Fermi-Dirac and an occupation
    table that is not Fermi-Dirac at that (mu, beta).

    When ``hold_session`` (an SC quadrature session dict) is provided, the first
    map pads the bandwidth by ``MATSUBARA_HOLD_PAD_EV`` (4 eV) and caches the
    certified rule; subsequent maps whose live bandwidth stays within the held
    bandwidth reuse the exact rule (preserving ``len(rule["t"])`` and avoiding
    XLA recompiles).  One-shot calls (``hold_session=None, bandwidth_pad_ev=0``)
    are unchanged.
    """
    import minimax
    from common.units import RYD_TO_EV

    family = getattr(occupation_state, "smearing_family", None)
    if family != "fd":
        raise ValueError(
            "GATE chi0_matsubara_needs_fermi_dirac: the finite-temperature producer "
            "received a non-Fermi-Dirac occupation state.\n"
            f"  got:  occupation_state.smearing_family = {family!r}\n"
            "  want: 'fd' (beta = 1 / occ_smearing_width_ry)\n"
            "  why:  KMS bounds every tau factor only for Fermi-Dirac occupations; "
            "Methfessel-Paxton breaks it, and a step table is the gapped producer's beta -> infinity case\n"
            "  doc:  docs/architecture/fractional_chi0_response_face.md")
    beta = 1.0 / float(occupation_state.smearing_width_ry)
    mu = float(occupation_state.mu_ry)
    live_stop = int(wfns.slices.cond.stop)
    b4_logical = getattr(wfns.slices, "b4_logical", None)
    if b4_logical is not None and int(b4_logical) > 0:
        live_stop = min(live_stop, int(b4_logical) - int(wfns.slices.b0))
    energies = np.asarray(jax.device_get(wfns.enk), dtype=np.float64)[:, :live_stop]
    occupied = np.asarray(jax.device_get(occupation_state.f_kn), dtype=np.float64)[:, :live_stop]
    if occupied.shape != energies.shape:
        raise ValueError(
            "GATE chi0_matsubara_occupation_extent: the occupation table does not "
            "cover the chi band window.\n"
            f"  got:  f_kn[:, :{live_stop}] {occupied.shape} against enk {energies.shape}\n"
            "  want: one occupation per (k, band) of wfns.enk up to slices.cond.stop\n"
            "  why:  every tau factor is rebuilt from these energies and checked "
            "against this table")
    fermi_dirac = np.exp(-np.logaddexp(0.0, beta * (energies - mu)))
    mismatch = float(np.max(np.abs(occupied - fermi_dirac)))
    if not mismatch <= MATSUBARA_OCCUPATION_TOLERANCE:
        raise ValueError(
            "GATE chi0_matsubara_occupations: the occupation table is not Fermi-Dirac "
            "at the state's (mu, beta).\n"
            f"  got:  max|f - FD| = {mismatch!r} over the chi band window\n"
            f"  want: <= {MATSUBARA_OCCUPATION_TOLERANCE!r}\n"
            "  why:  the tau factors are rebuilt from energies; a different table would "
            "describe another state")
    raw_bw = float(energies.max() - energies.min())
    if hold_session is not None:
        key = (tuple(int(n) for n in nu_indices), float(beta), float(rel_tol))
        held = hold_session.get(key)
        if held is not None and raw_bw <= float(held["bandwidth_ry"]):
            return beta, mu, live_stop, held["rule"]
        pad_ev = float(bandwidth_pad_ev) if float(bandwidth_pad_ev) > 0.0 else MATSUBARA_HOLD_PAD_EV
        bw = raw_bw + pad_ev / RYD_TO_EV
        rule = minimax.matsubara_response_rule(beta, bw, nu_indices, rel_tol=rel_tol)
        hold_session[key] = {"bandwidth_ry": bw, "rule": rule}
        return beta, mu, live_stop, rule
    bw = raw_bw + (float(bandwidth_pad_ev) / RYD_TO_EV if float(bandwidth_pad_ev) > 0.0 else 0.0)
    rule = minimax.matsubara_response_rule(beta, bw, nu_indices, rel_tol=rel_tol)
    return beta, mu, live_stop, rule


def compute_chi0_matsubara(wfns, meta, mesh_xy, *, occupation_state, nu_indices,
                           rel_tol, vertex="charge", ordered=False):
    """chi0(q; i nu_n) at bosonic Matsubara frequencies from one finite-temperature tau sweep; see docs/architecture/fractional_chi0_response_face.md.

    ``nu_n = 2 pi n / beta`` with ``beta = 1 / smearing_width_ry`` of a Fermi-Dirac
    occupation state.  Every Green factor is KMS-bounded, ``f e^{(e-mu)tau}`` and
    ``(1-f) e^{-(e-mu)tau}`` in (0, 1] for tau in [0, beta]: no mask, no energy
    partition, no subtraction, and ``f_m - f_n`` (including the Fermi-surface
    ``-df/de`` at ``n = 0``) appears only after the transform.  Exact at the
    Matsubara points only.  ``vertex`` names the endpoint field (``"charge"``
    today).  ``ordered=True`` returns the physical orientation ``FT_q[chi]``
    (time reversal measured broken); otherwise the incumbent trace.  Returns
    one flat-q ``(nq, mu, mu)`` array per index (a tuple for several), sharded
    ``P(None, 'x', 'y')``.
    """
    if vertex not in MATSUBARA_VERTICES:
        raise ValueError(
            "GATE chi0_matsubara_vertex: got vertex "
            f"{vertex!r}; want one of {MATSUBARA_VERTICES}; why: current carriers "
            "enter this producer once their endpoint fields are gated")
    hold_session = getattr(meta, "matsubara_rule_session", None)
    if hold_session is None and getattr(meta, "tangential_response_rules", None) is not None:
        hold_session = meta.tangential_response_rules.setdefault("matsubara", {})
    beta, mu, live_stop, rule = matsubara_rule(
        wfns, occupation_state, nu_indices, rel_tol=rel_tol,
        hold_session=hold_session)
    carrier = wfns.green_parent if wfns.green_parent is not None else wfns
    weights = -np.asarray(rule["weights"], dtype=np.complex128)
    n_out = int(weights.shape[0])
    rep = NamedSharding(mesh_xy, P())
    nodes = MinimaxNodes(
        t=device_put_process_local_cached(np.asarray(rule["t"], dtype=np.complex128), rep),
        alpha=device_put_process_local_cached(
            np.asarray(weights[0] if n_out == 1 else weights, dtype=np.complex128), rep))
    ensure_jax_compile_cache()
    from .subtile_stream import is_psi_nmu_sharding
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    psi_mun_in = carrier.psi_nmu if carrier.psi_mun is None else carrier.psi_mun
    left_is_nmu = (carrier.psi_mun is None) or is_psi_nmu_sharding(psi_mun_in)
    kernel = _get_chi_minimax_kernel(
        mesh_xy, kgrid, n_out=n_out, occupations="fermi_dirac", ordered=ordered,
        left_is_nmu=left_is_nmu, **_chi_parent_face_kwargs(wfns))
    values = kernel(
        nodes, psi_mun_in, carrier.psi_nmu, carrier.enk,
        carrier.band_mask(slice(0, live_stop)),
        device_put_process_local_cached(np.asarray(beta, dtype=np.float64), rep),
        device_put_process_local_cached(np.asarray(mu, dtype=np.float64), rep))
    return values[0] if n_out == 1 else values


def chi_band_stop(meta, wfns):
    """Local end of the chi0/W band sum: ``Meta.b_id_4_chi_user - b0``.

    The one owner of the chi band window for the finite-occupation routes
    (the logical top, no mesh pad; the tangential bank's census reads the
    same edge).  None when ``meta`` carries no band edges: the whole carrier.
    """
    top = getattr(meta, "b_id_4_chi_user", None)
    return None if top is None else int(top) - int(wfns.slices.b0)


def _occupation_support_slices(occupations, band_stop=None):
    """Smallest contiguous f and (1-f) band supports inside the chi band window; see docs/architecture/fractional_chi0_response_face.md.

    ``band_stop`` (:func:`chi_band_stop`) ends both supports at the chi band
    sum's top; None reads every band of the table.
    """
    occ = np.asarray(jax.device_get(occupations), dtype=np.float64)
    if occ.ndim != 2:
        raise ValueError(
            "fractional contour occupations must have shape (nk, nb), got "
            + str(occ.shape))
    if band_stop is not None:
        occ = occ[:, :int(band_stop)]
    f_support = np.any(band_in_occupation_window(occ), axis=0)
    u_support = np.any(band_in_occupation_window(1.0 - occ), axis=0)
    if not np.any(f_support) or not np.any(u_support):
        raise ValueError(
            "fractional contour chi0 needs at least one band with a nonzero "
            "float64 weight on each side (gw.efermi.band_in_occupation_window); "
            "check the occupation table")
    f_idx = np.flatnonzero(f_support)
    u_idx = np.flatnonzero(u_support)
    return (
        slice(int(f_idx[0]), int(f_idx[-1]) + 1),
        slice(int(u_idx[0]), int(u_idx[-1]) + 1),
    )


def _chi0_fractional_contour_args(
    wfns,
    time_nodes,
    weight_rows,
    z_values,
    occupations,
    energy_reference,
    band_stop=None,
):
    """Prepare final band weights on the occupied and unoccupied support windows."""
    time_nodes = np.asarray(time_nodes, dtype=np.float64)
    z_values = np.asarray(z_values, dtype=np.complex128)
    if time_nodes.ndim != 1 or time_nodes.size == 0:
        raise ValueError(
            "fractional contour time_nodes must be a nonempty 1-D array")
    if not np.all(np.isfinite(time_nodes)) or np.any(time_nodes < 0.0):
        raise ValueError(
            "fractional contour time_nodes must be finite and nonnegative")
    if z_values.ndim != 1 or z_values.size == 0:
        raise ValueError(
            "fractional contour z_values must be a nonempty 1-D array")
    if np.any(z_values.imag <= 0.0):
        raise ValueError(
            "fractional retarded contour requires Im(z) > 0; static chi0 is "
            "compute_chi0_matsubara at nu_indices=(0,)")

    weights = np.asarray(weight_rows, dtype=np.complex128)
    if weights.ndim == 1:
        if weights.shape != time_nodes.shape:
            raise ValueError(
                "fractional contour 1-D weights must match time_nodes")
        weights = np.broadcast_to(
            weights[None, :], (z_values.size, time_nodes.size))
    if weights.shape != (z_values.size, time_nodes.size):
        raise ValueError(
            "fractional contour weights must have shape (n_z, n_time)")
    projection_rows = weights * np.exp(
        1j * z_values[:, None] * time_nodes[None, :])

    occ_full = wfns.occ if occupations is None else occupations
    if tuple(occ_full.shape) != tuple(wfns.enk.shape):
        raise ValueError(
            "fractional contour occupation shape {} does not match energies "
            "{}".format(occ_full.shape, wfns.enk.shape))
    f_slice, u_slice = _occupation_support_slices(occ_full, band_stop)
    eref = 0.0 if energy_reference is None else float(energy_reference)
    # Invert occupations before masking so excluded bands retain zero weight.
    nb_full = int(wfns.slices.nb_full)
    idx = np.arange(nb_full)
    occ_h = np.asarray(jax.device_get(occ_full), dtype=np.float64)
    f_ind = ((idx >= f_slice.start) & (idx < f_slice.stop)).astype(np.float64)
    u_ind = ((idx >= u_slice.start) & (idx < u_slice.stop)).astype(np.float64)
    occ_f_h = np.ascontiguousarray(occ_h * f_ind[None, :], dtype=np.float64)
    occ_u_h = np.ascontiguousarray((1.0 - occ_h) * u_ind[None, :], dtype=np.float64)
    ref = wfns.enk
    t_d = _place_on_carrier(np.asarray(time_nodes, dtype=np.float64), ref)
    proj_d = _place_on_carrier(np.asarray(projection_rows, dtype=np.complex128), ref, cached=False)
    eref_d = _place_on_carrier(np.asarray(eref, dtype=np.float64), ref)
    carrier = wfns.green_parent
    if carrier is not None:
        # Raw parents: the packed parent faces and the parents' rows of
        # the (star-invariant) energy and weight tables; the kernel built
        # with the matching ``k_unfold_plan`` transports G to full k.
        plan = carrier.plan
        occ_f_face = _place_on_carrier(occ_f_h, ref, cached=False)
        occ_u_face = _place_on_carrier(occ_u_h, ref, cached=False)
        args = (
            t_d,
            proj_d,
            carrier.psi_nmu if carrier.psi_mun is None else carrier.psi_mun,
            carrier.psi_nmu,
            carrier.enk,
            plan.parent_rows(occ_f_face),
            plan.parent_rows(occ_u_face),
            eref_d,
        )
        return args, z_values.size
    args = (
        t_d,
        proj_d,
        wfns.psi_nmu if wfns.psi_mun is None else wfns.psi_mun,
        wfns.psi_nmu,
        wfns.enk,
        _place_on_carrier(occ_f_h, ref, cached=False),
        _place_on_carrier(occ_u_h, ref, cached=False),
        eref_d,
    )
    return args, z_values.size


def compute_chi0_contour_fractional(
    wfns,
    time_nodes,
    weight_rows,
    z_values,
    meta,
    mesh_xy,
    *,
    occupations=None,
    energy_reference=0.0,
    ordered=False,
):
    """Evaluate retarded finite-occupation chi0 at complex frequencies; see docs/architecture/fractional_chi0_response_face.md.

    ``ordered=True`` (time reversal measured broken) returns the physical
    orientation ``FT_q[chi]`` on every full-grid row; the incumbent trace,
    ``FT_q[chi^T]``, is kept bit for bit otherwise (equal under time reversal).
    """
    ensure_jax_compile_cache()
    from .subtile_stream import is_psi_nmu_sharding
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    args, n_out = _chi0_fractional_contour_args(
        wfns,
        time_nodes,
        weight_rows,
        z_values,
        occupations,
        energy_reference,
        chi_band_stop(meta, wfns),
    )
    left_is_nmu = (args[2] is args[3]) or is_psi_nmu_sharding(args[2])
    kernel = _get_chi_fractional_contour_kernel(
        mesh_xy, kgrid, n_out, ordered=ordered, left_is_nmu=left_is_nmu,
        **_chi_parent_face_kwargs(wfns))
    values = kernel(*args)
    return values[0] if n_out == 1 else values


def occupation_support_bandwidth(energies_kn_ry, occupations_kn, band_stop=None):
    """Largest transition energy over the occupation supports inside the chi band window, Ry; see docs/architecture/fractional_chi0_response_face.md."""
    e = np.asarray(jax.device_get(energies_kn_ry), dtype=np.float64)
    f_slice, u_slice = _occupation_support_slices(occupations_kn, band_stop)
    return float(np.max(e[:, u_slice]) - np.min(e[:, f_slice]))


def compute_chi0_direct_fractional(
    wfns,
    z_values,
    meta,
    mesh_xy,
    *,
    occupation_state,
    kminq_rows,
    nb_logical=None,
    progress_fn=None,
    ordered=False,
):
    """Exact finite-occupation chi0 at selected nonzero complex frequencies; see docs/architecture/fractional_chi0_response_face.md."""
    e_host = np.asarray(jax.device_get(wfns.enk), dtype=np.float64)
    f_all_host = np.asarray(jax.device_get(occupation_state.f_kn), dtype=np.float64)
    if f_all_host.shape != e_host.shape:
        raise ValueError(
            f"direct fractional chi occupations {f_all_host.shape} do not match energies {e_host.shape}")
    if int(e_host.shape[0]) != int(meta.nk_tot):
        raise ValueError(
            f"direct fractional chi has nk={e_host.shape[0]}, expected meta.nk_tot={meta.nk_tot}")
    nb = int(e_host.shape[1])
    nb_log = nb if nb_logical is None else int(nb_logical)
    if not (0 < nb_log <= nb):
        raise ValueError(f"direct fractional chi needs 0 < nb_logical <= {nb}; got {nb_logical}")
    kmq = np.asarray(kminq_rows, dtype=np.int32)
    if kmq.ndim != 2 or kmq.shape[1] != int(e_host.shape[0]):
        raise ValueError(
            f"direct fractional chi kminq_rows must have shape (n_q, nk={e_host.shape[0]}); got {kmq.shape}")
    if ordered:
        if not np.all(np.sort(kmq, axis=1) == np.arange(kmq.shape[1])[None, :]):
            raise ValueError(
                "GATE direct_fractional_ordered_rows: got a kminq row that is "
                "not a permutation of the full k grid; want one full-grid "
                "k-q map per q row; why: the physical orientation gathers "
                "the -q row through the inverse permutation")
        kmq = np.argsort(kmq, axis=1, kind="stable").astype(np.int32)
    z = np.asarray(z_values, dtype=np.complex128)
    if z.ndim != 1 or not z.size or not np.all(np.isfinite(z)):
        raise ValueError("direct fractional chi z_values must be a finite nonempty vector")
    if np.any(z == 0.0):
        raise ValueError(
            "GATE direct_fractional_needs_nonzero_z: the band-pair scan "
            "evaluates chi0 at nonzero frequencies only.\n"
            f"  got:  z_values = {z!r}\n"
            "  want: every z != 0 (the MPA metal near-origin sample)\n"
            "  why:  static chi0 has one producer, compute_chi0_matsubara at "
            "nu_indices=(0,) (Fermi-Dirac), whose tau factors carry the "
            "Fermi-surface -df/dE without a divided difference\n"
            "  doc:  docs/architecture/fractional_chi0_response_face.md")
    nb_full = int(wfns.slices.nb_full)
    if nb_full < nb:
        raise ValueError(
            f"compute_chi0_direct_fractional(layout='face'): the loaded face carrier "
            f"covers only {nb_full} bands, fewer than the {nb} in energies/occupations")
    from .subtile_stream import is_psi_nmu_sharding
    carrier = wfns.green_parent
    plan = None if carrier is None else carrier.plan
    psi_mun_raw, psi_nmu_in = (
        (wfns.psi_mun, wfns.psi_nmu) if carrier is None
        else (carrier.psi_mun, carrier.psi_nmu))
    left_is_nmu = (psi_mun_raw is None) or is_psi_nmu_sharding(psi_mun_raw)
    psi_mun_in = psi_nmu_in if psi_mun_raw is None else psi_mun_raw
    f_host = f_all_host[:, :nb_log]
    occ_cols = np.nonzero(np.any(np.abs(f_host) > 0.0, axis=0))[0]
    unocc_cols = np.nonzero(np.any(np.abs(1.0 - f_host) > 0.0, axis=0))[0]
    if occ_cols.size == 0 or unocc_cols.size == 0:
        nmu_y = int(psi_nmu_in.shape[3])
        nmu_x = nmu_y if left_is_nmu else int(psi_mun_in.shape[2])
        zshape = (int(kmq.shape[0]), nmu_x, nmu_y) if z.size == 1 else (int(z.size), int(kmq.shape[0]), nmu_x, nmu_y)
        zspec = P(None, "x", "y") if z.size == 1 else P(None, None, "x", "y")
        zsharding = NamedSharding(mesh_xy, zspec)
        local_z = tuple(int(s) for s in zsharding.shard_shape(zshape))
        if int(np.prod(local_z, dtype=np.int64)) * 16 <= (16 << 20):
            buf = np.zeros(local_z, dtype=np.complex128)
            return device_put_process_tiles(zshape, zsharding, lambda _idx: buf)
        return _cached_sharded_c128_zeros_program(mesh_xy, zshape, z.size != 1)()
    occ_lo, occ_hi = int(occ_cols[0]), int(occ_cols[-1]) + 1
    unocc_lo, unocc_hi = int(unocc_cols[0]), int(unocc_cols[-1]) + 1
    bpad = nb_full - nb
    rep = NamedSharding(mesh_xy, P())
    e_full_h = np.pad(e_host, ((0, 0), (0, bpad))) if bpad else e_host
    f_full_h = np.pad(f_all_host, ((0, 0), (0, bpad))) if bpad else f_all_host
    e_full = device_put_process_local(np.ascontiguousarray(e_full_h), rep)
    f_full = device_put_process_local(np.ascontiguousarray(f_full_h), rep)
    tables = () if plan is None else _parent_face_unfold_operands(plan, mesh_xy)[0]
    kernel = _get_chi_fractional_q_kernel_face(
        mesh_xy, nb_full=nb_full, occ_lo=occ_lo, occ_hi=occ_hi,
        unocc_lo=unocc_lo, unocc_hi=unocc_hi, pair_tile=_FRACTIONAL_PAIR_TILE,
        n_z=z.size, n_q=kmq.shape[0], k_unfold_plan=plan, layout=wfns.layout,
        ordered=ordered, left_is_nmu=left_is_nmu)
    started = time.monotonic()
    values = kernel(psi_mun_in, psi_nmu_in,
                    device_put_process_local_cached(kmq, rep),
                    e_full, f_full,
                    device_put_process_local_cached(z, rep), *tables)
    if progress_fn is not None:
        values.block_until_ready()
        progress_fn(len(kmq), len(kmq), time.monotonic() - started)
    return values[0] if z.size == 1 else values



_CHI0_REEXPORTS = (
    "ChiSubTile2DPlan", "_BoundTail", "_CHARGE_KCONV", "_CHI_DIRECT_SUBTILE_2D_KERNEL_CACHE",
    "_CHI_SUBTILE_2D_KERNEL_CACHE", "_COMPILED", "_FRACTIONAL_PAIR_TILE", "_PARENT_UNFOLD_OPERANDS",
    "_PARENT_UNFOLD_SPECS", "_PASS_PLANS", "_PHOTON_KCONV", "_PHOTON_PASS_PLANS", "_STREAM_KERNELS",
    "_STREAM_PROGRAMS", "_cached_sharded_c128_zeros_program", "_charge_stream_kconv",
    "_charge_window_kconv", "_chi_face_panel_count", "_chi_minimax_kernel_cache", "_chi_row_bytes_for",
    "_complete_static_vertex_orientations", "_contract_chi_orientations", "_contract_chi_vertices",
    "_direct_pass_plan", "_fractional_pair_scan_face", "_get_chi_direct_kernel_subtile_2d",
    "_get_chi_direct_resident_zeros_fn", "_get_chi_direct_subtile_resident_updater",
    "_get_chi_fractional_contour_kernel", "_get_chi_fractional_contour_kernel_face",
    "_get_chi_fractional_q_kernel_face", "_get_chi_minimax_kernel", "_get_chi_minimax_kernel_face",
    "_get_chi_minimax_kernel_fused", "_get_chi_minimax_kernel_subtile_2d",
    "_get_chi_resident_zeros_fn", "_get_chi_subtile_resident_updater", "_normalize_selected_q",
    "_parent_face_unfold_operands", "_photon_chi_kconvs", "_photon_pass_plans",
    "_photon_stream_kconvs", "_place_on_carrier", "_place_photon_kconv_tables",
    "_release_evicted_programs", "_unfold_tables_from_operands", "_validate_q_neg_involution",
    "charge_kconv_table_bytes", "choose_chi_subtile_2d", "photon_segments",
    "placed_kconv_tables_live", "plan_chi_subtile_2d",
)
_DYSON_REEXPORTS = (
    "_PINNED_BURST_FLUSH_BYTES", "_dyson_route", "_dyson_route_plan", "_get_w_solve_fn",
    "_post_cusolvermp_lu_chunk_room", "_require_w_operand_geometry", "_resolve_w_solve_fn",
    "_run_1q_host_staged_dyson", "_sym_dyson_add_hh_1q_program", "_sym_dyson_finish_wc_1q_program",
    "_sym_dyson_prep_1q_program", "_sym_dyson_slope_1q_program", "_w_solve_cache",
    "_w_solve_pref_scalar", "_writer_d2h_done_on_submit", "compute_response_moments",
    "dyson_contexts", "dyson_lu_workspace", "dyson_q_chunk", "dyson_room", "dyson_route_prices",
    "dyson_sym_1q_donated", "dyson_sym_pair", "dyson_sym_slope_1q", "dyson_sym_sweep_1q",
    "dyson_sym_wc", "precompile_solve_w", "produce_w_bank", "response_coulomb_powers", "solve_w",
)
_PHOTON_REEXPORTS = (
    "STATIC_PHOTON_BARE_CURRENT_CONTACT", "STATIC_PHOTON_BARE_CURRENT_MODEL",
    "STATIC_PHOTON_NO_PAIR_MODEL", "StaticPhotonResponse", "_WARD_SUBTRACTED_NO_PAIR",
    "_complete_static_photon_head", "_get_photon_charge_restore", "_load_static_photon_hall",
    "_photon_charge_restore_cache", "_read_static_photon_body", "_report_static_photon_body",
    "_require_current_chi_endpoints", "_resolve_static_photon_policy", "_screen_static_photon_body",
    "_subtract_static_tt_contact", "_take_q_rows_jit", "compute_experimental_no_pair_photon_chi0",
    "compute_no_pair_dirac_current_blocks", "compute_static_photon_response",
    "photon_blocks_full_q", "photon_charge_for_restart",
)
_FACADE_OWNERS = {
    **{name: _chi0_kernels for name in _CHI0_REEXPORTS},
    **{name: _w_dyson for name in _DYSON_REEXPORTS},
    **{name: _w_photon for name in _PHOTON_REEXPORTS},
}
for _sym_name, _sym_owner in _FACADE_OWNERS.items():
    globals()[_sym_name] = getattr(_sym_owner, _sym_name)
del _sym_name, _sym_owner

__all__ = [
    "_CHI_PRECOMPILED_SUBTILE_ROOM", "_chi0_contour_alpha_rows", "_chi0_contour_kernel_args",
    "_chi0_fractional_contour_args", "_chi0_imag_ordered_kernel_args", "_chi_layout_operands",
    "_chi_parent_face_kwargs", "_complete_ordered", "_complete_ordered_pair",
    "_complete_ordered_self", "_gap_edges", "_laplace_chi_args", "_minimax_chi_operands",
    "_occupation_support_slices", "_q_negation_operand", "_q_negation_pairs", "_run_minimax_chi",
    "MATSUBARA_HOLD_PAD_EV", "MATSUBARA_OCCUPATION_TOLERANCE", "MATSUBARA_VERTICES",
    "chi_band_stop", "clear_chi_precompile_cache", "compute_chi0", "compute_chi0_contour",
    "compute_chi0_contour_fractional", "compute_chi0_contour_ordered",
    "compute_chi0_direct_fractional", "compute_chi0_imag_ordered", "compute_chi0_matsubara",
    "matsubara_rule", "occupation_support_bandwidth", "precompile_chi0",
    "precompile_chi0_imag_ordered",
    *_CHI0_REEXPORTS,
    *_DYSON_REEXPORTS,
    *_PHOTON_REEXPORTS,
]


class _WIsdfFacadeModule(_types.ModuleType):
    """Synchronize re-exported attribute lookups and monkeypatches with their owning submodules."""

    def __getattribute__(self, name: str):
        if not (name.startswith("__") and name.endswith("__")):
            owner = _FACADE_OWNERS.get(name)
            if owner is not None:
                return getattr(owner, name)
        return super().__getattribute__(name)

    def __setattr__(self, name: str, value) -> None:
        owner = _FACADE_OWNERS.get(name)
        if owner is not None:
            setattr(owner, name, value)
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        owner = _FACADE_OWNERS.get(name)
        if owner is not None and hasattr(owner, name):
            delattr(owner, name)
        super().__delattr__(name)


_sys.modules[__name__].__class__ = _WIsdfFacadeModule
