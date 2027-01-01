"""Bare Coulomb (V_q), head channel, wedge packing, and statistics kernels for GW init.

L1 leaf submodule extracted from :mod:`gw.gw_init` (zero back-edges to
:mod:`gw.gw_init`).  Owns ``compute_V_q``, ``_build_head_channel``,
``precompile_coulomb_wedge_ahead``, wedge/pack/stats programs, and the shared
``_COULOMB_AHEAD`` precompile registry.
"""
import math
import os
import sys
from functools import lru_cache

import jax
from lxkit import ordered_psum, ordered_sum
import jax.numpy as jnp
import numpy as np

import common.timing as timing
from common import jax_profile, q_store, stage_plan as _stage_plan_mod
from common.collectives import barrier
from common.log import get_logger, record
from file_io.isdf_header import off_box_lattice
from file_io.restart_bundle import open_zeta as ZetaLoader
from .gw_config import (
	uses_bare_tt_gamma_head,
	uses_coupled_photon_head,
	uses_direct_bispinor_tangential_head,
)
from ffi import _services  # noqa: F401  (path bootstrap -- see _services.py)

_services.ensure_on_path()

from vcoul import CoulombGeometry  # noqa: E402

# Keep the canonical "gw.gw_init" logger so warning/audit capture remains unified.
log = get_logger("gw.gw_init")


def _build_head_channel(zeta_io, *, cfg, meta, wfn, bvec, mesh_xy, sym,
                        centroid_indices, vcoul_cutoff_ry, print_fn=print):
	"""Build a q != 0 Coulomb head channel only when a consumer needs it.

	The exact/default combination returns ``None`` before anything is read,
	so the shipped path costs one string comparison.  A non-default
	``mc_average_placement`` reads
	the ζ head-slot columns (``v_q_g_flat.compute_head_channel_zeta``), pairs
	them with the head-slot ``v`` table, expands the per-IBZ-q scalars onto
	the full BZ, and optionally re-sources the mini-BZ enhancement from a
	BerkeleyGW ``vcoul`` dump.

	``schur_avg`` is refused HERE rather than at the solve, so a deck that
	asks for it fails in the first minute of the run instead of after χ₀.
	"""
	from .head_channel import (PLACEMENT_OFF, HeadChannel,
	                           head_ratio_from_bgw_dump,
	                           refuse_if_unimplemented)

	mode = str(getattr(cfg.head, 'mc_average_placement', PLACEMENT_OFF))
	if mode == PLACEMENT_OFF:
		return None
	refuse_if_unimplemented(mode)
	if int(meta.sys_dim) != 3:
		raise NotImplementedError(
			f"mc_average_placement = {mode!r} is a 3D-bulk knob (it moves the "
			f"mini-BZ average of 8*pi/|q+G|^2 onto W's head channel); this "
			f"deck has sys_dim = {int(meta.sys_dim)}.  The 2D f2d->0 "
			f"regularisation already removes the divergence at G=0, so there "
			f"is no q != 0 head slot for the rescale to act on.")

	from .v_q_g_flat import compute_head_channel_zeta
	g_head, table, full_to_irr_idx = compute_head_channel_zeta(
		zeta_io,
		kgrid=meta.kgrid, fft_grid=meta.fft_grid,
		centroid_lattice=meta.mu_basis.lattice,
		bvec=bvec, cell_volume=meta.cell_volume,
		mesh_xy=mesh_xy, sys_dim=meta.sys_dim,
		bdot=(np.asarray(wfn.bdot, dtype=np.float64)
		      if meta.sys_dim == 0 else None),
		bare_coulomb_cutoff_ry=vcoul_cutoff_ry,
		mc_average_vcoul_body=cfg.head.mc_average_vcoul_body,
		sym=sym, centroid_indices=centroid_indices,
		verbose=(jax.process_index() == 0),
	)
	# IBZ -> full BZ for the per-q scalars.  |q+G| is a class function of
	# the shell and the tied-set MEAN makes <v> one too, so the expansion is
	# a gather, not an unfold: v(q) == v(S q) exactly.
	idx = np.asarray(full_to_irr_idx, dtype=np.int64)
	v_bare = np.asarray(table.v_bare)[idx]
	v_avg = np.asarray(table.v_avg)[idx]
	len2 = np.asarray(table.len2)[idx]
	mult = np.asarray(table.mult)[idx]
	# What V ACTUALLY carries in those slots — the same predicate
	# ``v_q_g_flat`` gates ``v_head_fn`` on.
	v_in_V = (v_avg if (cfg.head.mc_average_vcoul_body and meta.sys_dim == 3)
	          else v_bare)
	if getattr(meta, 'mu_basis', None) is not None:
		# zeta-file order -> the run's packed centroid order (I/O seam).
		g_head = meta.mu_basis.pack_axis(g_head, 2)
	hc = HeadChannel(g_head=g_head, v_bare=v_bare, v_avg=v_avg,
	                 v_in_V=v_in_V, mult=mult, len2=len2, mode=mode)
	dump = getattr(cfg.head, 'mc_average_placement_vcoul', None)
	if dump:
		hc = head_ratio_from_bgw_dump(dump, hc, bvec=bvec)
	log.debug(hc.summary())
	return hc


def _vcoul_bvec_and_cutoff(cfg, wfn):
    """The Coulomb geometry's ``bvec`` and the bare-Coulomb cutoff (Ry)."""
    bvec = CoulombGeometry.from_wfn(wfn).bvec
    if cfg.head.bare_coulomb_cutoff is None:
        return bvec, float(wfn.ecutwfc)
    return bvec, float(cfg.head.bare_coulomb_cutoff)


def resolve_screened_coulomb_cutoff(
    cfg,
    wfn=None,
    *,
    bare_ry: float | None = None,
) -> tuple[float, float, bool]:
    """Validate and resolve ``(bare_ry, scr_ry, split_v_scr)`` for ``screened_coulomb_cutoff``.

    Fast path: returns ``(bare_ry, bare_ry, False)`` when unset or within ``1e-12`` Ry
    of ``bare_ry`` so default runs incur zero extra compute, RAM, or disk.
    """
    head = getattr(cfg, "head", None)
    if bare_ry is None:
        cfg_bare = getattr(head, "bare_coulomb_cutoff", None)
        if cfg_bare is not None:
            bare_f = float(cfg_bare)
        elif wfn is not None and getattr(wfn, "ecutwfc", None) is not None:
            bare_f = float(wfn.ecutwfc)
        else:
            raise ValueError(
                "resolve_screened_coulomb_cutoff: bare_coulomb_cutoff and wfn.ecutwfc are both unavailable."
            )
    else:
        bare_f = float(bare_ry)

    raw_scr = getattr(head, "screened_coulomb_cutoff", None)
    if raw_scr is None:
        return bare_f, bare_f, False

    try:
        scr_f = float(raw_scr)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"GATE screened_coulomb_cutoff_invalid: got screened_coulomb_cutoff = {raw_scr!r}; "
            "want a finite positive cutoff in Ry."
        ) from exc
    if not math.isfinite(scr_f) or scr_f <= 0.0:
        raise ValueError(
            f"GATE screened_coulomb_cutoff_invalid: got screened_coulomb_cutoff = {raw_scr!r}; "
            "want a finite positive cutoff in Ry."
        )
    if scr_f > bare_f + 1e-12:
        raise ValueError(
            f"GATE screened_coulomb_cutoff_exceeds_bare: got screened_coulomb_cutoff = "
            f"{scr_f:.6g} Ry > bare_coulomb_cutoff = {bare_f:.6g} Ry; "
            "want screened_coulomb_cutoff <= bare_coulomb_cutoff."
        )
    if abs(scr_f - bare_f) <= 1e-12:
        return bare_f, bare_f, False

    # Split cutoff is active: gate unsupported mode combinations cleanly.
    if bool(getattr(cfg, "bispinor", False) or getattr(cfg, "bispinor_mode", False)):
        bgw = str(getattr(cfg, "bispinor_gw", "") or "").strip().lower()
        if bgw != "bare_transverse":
            raise ValueError(
                f"GATE screened_coulomb_cutoff_bispinor_full: got bispinor = true with "
                f"bispinor_gw = {bgw!r} and split screened_coulomb_cutoff = {scr_f:.6g} Ry; "
                "want bispinor_gw = 'bare_transverse' (or unset screened_coulomb_cutoff)."
            )
    scr_src = str(
        getattr(cfg, "screening_source", None)
        or getattr(getattr(cfg, "screening", None), "source", None)
        or ""
    ).strip().lower()
    if scr_src == "bgw_epsmat":
        raise ValueError(
            f"GATE screened_coulomb_cutoff_bgw_epsmat: screened_coulomb_cutoff = {scr_f:.6g} Ry "
            "cannot be combined with screening_source = 'bgw_epsmat'."
        )
    diag = getattr(
        getattr(cfg, "screening", None),
        "diagrams",
        getattr(cfg, "screening_diagrams", "w_rpa"),
    )
    diag_s = str(getattr(diag, "value", diag) or "w_rpa").strip().lower()
    if diag_s != "w_rpa":
        raise ValueError(
            f"GATE screened_coulomb_cutoff_w_bse: screened_coulomb_cutoff = {scr_f:.6g} Ry "
            f"requires screening_diagrams = 'w_rpa'; got {diag_s!r}."
        )
    return bare_f, scr_f, True


def is_split_screened_coulomb(cfg, wfn=None, *, bare_ry: float | None = None) -> bool:
    """Return True iff ``cfg`` uses a split ``screened_coulomb_cutoff < bare_coulomb_cutoff``."""
    head = getattr(cfg, "head", None)
    if getattr(head, "screened_coulomb_cutoff", None) is None:
        return False
    _, _, split = resolve_screened_coulomb_cutoff(cfg, wfn, bare_ry=bare_ry)
    return split


_ACTIVE_SCREENED_COULOMB: dict | None = None
_PENDING_BISPINOR_CC_SCR = None
_PENDING_BISPINOR_CC_HYB_SR = None


def hybrid_sr_screening_parameter(cfg, wfn, *, sys_dim: int | None = None) -> float:
    """Return the HSE short-range ``mu > 0`` (bohr^-1) when ``V_q_hyb_sr`` is needed, else ``0.0``.

    Triggered ONLY when:
    * the starting-point WFN is a range-separated hybrid (``exx_fraction > 0``
      and ``screening_parameter > 0`` from ``file_io.hybrid_metadata``),
    * the GW run computes the ``q -> 0`` head (``needs_screening``,
      ``head_correction != 'off'``, ``screening.source != 'bgw_epsmat'``), and
    * ``sys_dim`` is 2 or 3 (G-flat ``V_q`` path).

    Semilocal functionals (PBE/LDA) and global hybrids (PBE0/HF, ``mu = 0``)
    return ``0.0`` (exact no-op; global hybrids reuse bare ``V_qmunu``).
    """
    if cfg is None or wfn is None:
        return 0.0
    sd = int(getattr(cfg, "sys_dim", 3) if sys_dim is None else sys_dim)
    if sd not in (2, 3):
        return 0.0
    cmode = getattr(cfg, "compute_mode", None)
    if hasattr(cmode, "needs_screening"):
        needs_scr = bool(cmode.needs_screening)
    else:
        cmode_val = str(getattr(cmode, "value", cmode or "tangential")).strip().lower()
        needs_scr = cmode_val != "x_only"
    if not needs_scr:
        return 0.0
    head_cfg = getattr(cfg, "head", None)
    raw_hc = (
        getattr(head_cfg, "correction", getattr(head_cfg, "head_correction", "full"))
        if head_cfg is not None else "full"
    )
    if str(getattr(raw_hc, "value", raw_hc)).strip().lower() == "off":
        return 0.0
    scr_cfg = getattr(cfg, "screening", None)
    scr_src = str(getattr(scr_cfg, "source", "compute") or "compute").strip().lower()
    if scr_src == "bgw_epsmat":
        return 0.0
    try:
        from file_io.hybrid_metadata import resolve_wfn_hybrid_metadata
        hyb = resolve_wfn_hybrid_metadata(wfn, warn=False)
    except (ImportError, OSError, AttributeError, ValueError) as exc:
        log.debug("  [gw_init_vcoul] hybrid metadata probe skipped: %s", exc)
        return 0.0
    if not hyb.is_range_separated:
        return 0.0
    return float(hyb.screening_parameter)


def register_screened_coulomb(
    V_q_scr,
    *,
    split: bool,
    scr_ry: float | None = None,
    bare_ry: float | None = None,
    tensors_filename: str | None = None,
) -> None:
    """Register the active Stage 1 ``V_q_scr`` operator (or ``split=False`` identity marker)."""
    global _ACTIVE_SCREENED_COULOMB
    _ACTIVE_SCREENED_COULOMB = {
        "V_q_scr": V_q_scr if split else None,
        "split": bool(split),
        "scr_ry": None if scr_ry is None else float(scr_ry),
        "bare_ry": None if bare_ry is None else float(bare_ry),
        "tensors_filename": None if tensors_filename is None else str(tensors_filename),
    }


def clear_screened_coulomb() -> None:
    """Clear the active Stage 1 ``V_q_scr`` registry slot without deleting live consumer arrays."""
    global _ACTIVE_SCREENED_COULOMB, _PENDING_BISPINOR_CC_SCR, _PENDING_BISPINOR_CC_HYB_SR
    _ACTIVE_SCREENED_COULOMB = None
    _PENDING_BISPINOR_CC_SCR = None
    _PENDING_BISPINOR_CC_HYB_SR = None


def _match_v_scr_shape(v_bare, v_scr):
    """Return ``v_scr`` aligned to ``v_bare``'s wrapper kind (QirrOperator vs raw), or ``None``."""
    from symmetry_maps import QirrOperator

    if v_scr is None:
        return None
    bare_is_op = isinstance(v_bare, QirrOperator)
    scr_is_op = isinstance(v_scr, QirrOperator)
    if bare_is_op and scr_is_op:
        if tuple(int(s) for s in v_scr.values.shape) == tuple(int(s) for s in v_bare.values.shape):
            return v_scr
        return None
    if (not bare_is_op) and scr_is_op:
        if tuple(int(s) for s in v_scr.values.shape) == tuple(int(s) for s in v_bare.shape):
            return v_scr.values
        return None
    if bare_is_op and (not scr_is_op):
        if tuple(int(s) for s in v_scr.shape) == tuple(int(s) for s in v_bare.values.shape):
            import dataclasses as _dc
            return _dc.replace(v_bare, values=v_scr)
        return None
    if tuple(int(s) for s in v_scr.shape) == tuple(int(s) for s in v_bare.shape):
        return v_scr
    return None


def resolve_screened_coulomb(
    V_q_bare,
    *,
    V_q_scr=None,
    config=None,
    meta=None,
    tensors_filename: str | None = None,
    mesh_xy=None,
):
    """Resolve ``(V_q_scr, is_split)`` for any screening consumer.

    Zero-overhead fast path returns ``(V_q_bare, False)`` whenever
    ``screened_coulomb_cutoff`` is unset or equal to ``bare_coulomb_cutoff``.
    """
    if V_q_scr is not None:
        return V_q_scr, (V_q_scr is not V_q_bare)

    head = getattr(config, "head", None) if config is not None else None
    scr_cfg = getattr(head, "screened_coulomb_cutoff", None)
    bare_cfg = getattr(head, "bare_coulomb_cutoff", None)
    if config is not None and scr_cfg is None:
        return V_q_bare, False
    if config is not None and bare_cfg is not None and abs(float(scr_cfg) - float(bare_cfg)) <= 1e-12:
        return V_q_bare, False

    reg = _ACTIVE_SCREENED_COULOMB
    if reg is not None:
        scr_match = (scr_cfg is None) or (abs(float(scr_cfg) - float(reg["scr_ry"])) <= 1e-9)
        if scr_match:
            if not reg["split"]:
                return V_q_bare, False
            matched = _match_v_scr_shape(V_q_bare, reg["V_q_scr"])
            if matched is not None:
                return matched, True

    if config is None:
        return V_q_bare, False

    # Fallback: load lazy/disk V_qmunu_scr from tensors_filename if available.
    tpath = tensors_filename
    if not tpath and reg is not None:
        tpath = reg.get("tensors_filename")
    if tpath and os.path.isfile(str(tpath)) and mesh_xy is not None:
        from file_io.restart_bundle import DiskVStaticSource
        from file_io.commit_state import open_h5_settled, rank0_read_payload
        from symmetry_maps import QirrOperator

        def _probe():
            with open_h5_settled(str(tpath), "r") as f:
                if "V_qmunu_scr" not in f or not bool(f.attrs.get("V_scr_ready", False)):
                    return None
                ds = f["V_qmunu_scr"]
                return tuple(int(s) for s in ds.shape), str(ds.dtype)

        info = rank0_read_payload(str(tpath), stage="vcoul.probe_v_scr", read=_probe, mesh=mesh_xy)
        if info is not None:
            ds_shape, ds_dt = info
            bare_vals = V_q_bare.values if isinstance(V_q_bare, QirrOperator) else V_q_bare
            if int(ds_shape[0]) == int(bare_vals.shape[0]):
                from runtime.padding import padded_mu_extent
                n_can = int(padded_mu_extent(int(ds_shape[-1]), mesh_xy))
                disk_src = DiskVStaticSource(
                    path=os.fspath(tpath),
                    dataset_name="V_qmunu_scr",
                    shape=(int(ds_shape[0]), n_can, n_can),
                    dtype=np.dtype(ds_dt),
                    mesh_xy=mesh_xy,
                    mu_logical=int(ds_shape[-1]),
                    n_can=n_can,
                    disk_rows=tuple(range(int(ds_shape[0]))),
                    mu_basis=getattr(meta, "mu_basis", None),
                )
                if isinstance(V_q_bare, QirrOperator):
                    import dataclasses as _dc
                    return _dc.replace(V_q_bare, values=disk_src), True
                return disk_src, True

    raise ValueError(
        f"GATE screened_coulomb_missing_v_scr: config requests split "
        f"screened_coulomb_cutoff = {scr_cfg!r} Ry, but V_q_scr was neither "
        "passed explicitly, registered by Stage 1, nor present in the restart bundle."
    )


def _spill_hl_fit_factor_off_device(
    zeta_io,
    mesh_xy,
    *,
    meta=None,
    force: bool = False,
    check_room: bool = False,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
) -> bool:
    """Spill a live ``ZetaG.L_q`` off GPU to ``QHostSpill`` / ``QDiskSpill`` via :mod:`common.q_store`."""
    if not hasattr(zeta_io, "contract_v"):
        return False
    lq_store = q_store.try_wrap_q_store(getattr(zeta_io, "L_q", None), mesh_xy=mesh_xy)
    if lq_store is None or not lq_store.is_resident:
        return False
    spec = getattr(lq_store.sharding, "spec", None)
    if spec is not None and len(spec) > 0 and spec[0] is not None:
        return False
    if (not force) and not any(getattr(d, "platform", "cpu") != "cpu" for d in mesh_xy.local_devices):
        return False
    qm_bytes = float(lq_store.nbytes_total()) / float(max(1, int(mesh_xy.size)))
    if check_room and not force:
        try:
            room, _ = _stage_plan_mod.resolve_room(
                "gw_init.hl_ppm_fit_factor_prespill",
                mesh_xy=mesh_xy, stage_plan=stage_plan, room_bytes=room_bytes,
            )
            if room > 0 and 3.0 * qm_bytes <= float(room):
                return False
        except Exception:
            return False
    from common.q_sweep import allocate_q_spill_output
    out_store = allocate_q_spill_output(
        lq_store.shape, lq_store.dtype, lq_store.sharding,
        qm_bytes=qm_bytes, source_hint=(getattr(meta, "tmp_dir", None),),
        tag="hl_ppm_lq", as_q_store=True,
    )
    try:
        for qi in range(lq_store.n_q):
            out_store.put_device(qi, lq_store.get_device(qi, qi + 1, mesh_xy=mesh_xy, copy_if_resident=True), delete=True)
        if out_store.tier == "disk":
            out_store.flush(agree=True)
    except BaseException:
        out_store.release()
        raise
    zeta_io.L_q = out_store.raw
    lq_store.release()
    log.debug(
        f"  [HL-PPM] spilled retained ZetaG.L_q ({qm_bytes / 1e9:.2f} GB/rank) "
        f"off device -> {'QDiskSpill' if out_store.tier == 'disk' else 'QHostSpill'}"
    )
    return True


def _maybe_prespill_fit_factor_for_two_pass(
    zeta_io,
    *,
    return_host_spill: bool,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
    meta=None,
) -> None:
    """Spill a live route-G device ``L_q`` once before 2-pass Stage 1E when 1-q host will run."""
    if not hasattr(zeta_io, "contract_v"):
        return
    lq_store = q_store.try_wrap_q_store(getattr(zeta_io, "L_q", None))
    if lq_store is None or not lq_store.is_resident:
        return
    q_cnt = int(getattr(getattr(zeta_io, "store", None), "Q", 1))
    if q_cnt <= 1 and not return_host_spill:
        return
    mesh = getattr(zeta_io, "mesh", None)
    qm_bytes = float(lq_store.nbytes_total()) / float(max(1, int(mesh.size)) if mesh is not None else 1)
    should_spill = bool(return_host_spill)
    if not should_spill:
        try:
            room, _ = _stage_plan_mod.resolve_room(
                "gw_init.two_pass_vq_prespill",
                mesh_xy=mesh, stage_plan=stage_plan, room_bytes=room_bytes,
            )
            should_spill = 3.0 * qm_bytes > float(room)
        except Exception:
            should_spill = False
    if should_spill:
        from common.q_sweep import allocate_q_spill_output
        out_store = allocate_q_spill_output(
            lq_store.shape, lq_store.dtype, lq_store.sharding,
            qm_bytes=qm_bytes,
            source_hint=(
                getattr(meta, "tmp_dir", None),
                getattr(zeta_io, "scratch_dir", None),
                getattr(zeta_io, "tmp_dir", None),
            ),
            tag="two_pass_lq",
            as_q_store=True,
        )
        try:
            out_store.put_device(0, lq_store.materialize_device(consume=True), delete=True)
            if out_store.tier == "disk":
                out_store.flush(agree=True)
        except BaseException:
            out_store.release()
            raise
        zeta_io.L_q = out_store.raw


def _bispinor_charge_tile(zeta_g, *, cfg, meta, wfn, sym, centroid_indices,
                          mesh_xy, print_fn=print):
    """The four-current V_q's CC tile from the charge fit's live ζ; closes it."""
    global _PENDING_BISPINOR_CC_SCR, _PENDING_BISPINOR_CC_HYB_SR
    from .v_q_bispinor import compute_bispinor_cc_tile
    from .v_q_g_flat import compute_all_V_q_g_flat
    from .restart_q_storage import take_pre_unfold
    bvec, vcoul_cutoff_ry = _vcoul_bvec_and_cutoff(cfg, wfn)
    bare_ry, scr_ry, split_v_scr = resolve_screened_coulomb_cutoff(
        cfg, wfn, bare_ry=vcoul_cutoff_ry
    )
    hyb_sr_mu = hybrid_sr_screening_parameter(cfg, wfn, sys_dim=meta.sys_dim)
    _PENDING_BISPINOR_CC_SCR = None
    _PENDING_BISPINOR_CC_HYB_SR = None
    _cent_idx_np = (
        np.asarray(jax.device_get(centroid_indices), dtype=np.int32)
        if centroid_indices is not None else None
    )
    _cc_stage_plan: _stage_plan_mod.StagePlan | None = None
    if hyb_sr_mu > 0.0 or split_v_scr:
        try:
            _cc_stage_plan = _stage_plan_mod.plan_stage_memory(
                "gw_init.bispinor_cc", mesh_xy=mesh_xy, host_budget_override=0,
            )
        except Exception:
            _cc_stage_plan = None
    try:
        if hyb_sr_mu > 0.0:
            _maybe_prespill_fit_factor_for_two_pass(
                zeta_g, return_host_spill=False, stage_plan=_cc_stage_plan, meta=meta,
            )
            _saved_pending_hyb = getattr(zeta_g, "pending_file", None)
            if hasattr(zeta_g, "pending_file"):
                zeta_g.pending_file = None
            try:
                with timing.section("gw_jax.V_q_compute_cc_hyb_sr"):
                    v_hyb_cc, _ = compute_all_V_q_g_flat(
                        zeta_g,
                        kgrid=meta.kgrid, fft_grid=meta.fft_grid,
                        bvec=bvec, cell_volume=meta.cell_volume,
                        mesh_xy=mesh_xy, sys_dim=meta.sys_dim,
                        bare_coulomb_cutoff_ry=bare_ry,
                        bdot=(np.asarray(wfn.bdot, dtype=np.float64)
                              if meta.sys_dim == 0 else None),
                        g_chunk=(int(cfg.memory.vq_g_chunk_size)
                                 if cfg.memory.vq_g_chunk_size > 0 else None),
                        sym=sym,
                        centroid_indices=_cent_idx_np,
                        centroid_lattice=meta.mu_basis.lattice,
                        mc_average_vcoul_body=False,
                        consume_fit_factor=False,
                        retain_wedge=True,
                        write_g0=False,
                        capture_bare_lr_channels=False,
                        capture_head_channel=False,
                        capture_vq_lr=False,
                        pre_unfold_name="V_qmunu_hyb_sr",
                        screening_parameter=hyb_sr_mu,
                    )
                take_pre_unfold("V_qmunu_hyb_sr")
                _PENDING_BISPINOR_CC_HYB_SR = v_hyb_cc
            finally:
                if hasattr(zeta_g, "pending_file"):
                    zeta_g.pending_file = _saved_pending_hyb
        if split_v_scr:
            _maybe_prespill_fit_factor_for_two_pass(
                zeta_g, return_host_spill=False, stage_plan=_cc_stage_plan, meta=meta,
            )
            _saved_pending = getattr(zeta_g, "pending_file", None)
            if hasattr(zeta_g, "pending_file"):
                zeta_g.pending_file = None
            try:
                with timing.section("gw_jax.V_q_compute_cc_scr"):
                    v_scr_cc, _ = compute_all_V_q_g_flat(
                        zeta_g,
                        kgrid=meta.kgrid, fft_grid=meta.fft_grid,
                        bvec=bvec, cell_volume=meta.cell_volume,
                        mesh_xy=mesh_xy, sys_dim=meta.sys_dim,
                        bare_coulomb_cutoff_ry=scr_ry,
                        bdot=(np.asarray(wfn.bdot, dtype=np.float64)
                              if meta.sys_dim == 0 else None),
                        g_chunk=(int(cfg.memory.vq_g_chunk_size)
                                 if cfg.memory.vq_g_chunk_size > 0 else None),
                        sym=sym,
                        centroid_indices=_cent_idx_np,
                        centroid_lattice=meta.mu_basis.lattice,
                        mc_average_vcoul_body=cfg.head.mc_average_vcoul_body,
                        consume_fit_factor=False,
                        retain_wedge=True,
                        write_g0=False,
                        capture_bare_lr_channels=False,
                        capture_head_channel=False,
                        capture_vq_lr=False,
                        pre_unfold_name="V_qmunu_scr",
                    )
                _PENDING_BISPINOR_CC_SCR = v_scr_cc
            finally:
                if hasattr(zeta_g, "pending_file"):
                    zeta_g.pending_file = _saved_pending
        with timing.section("gw_jax.V_q_compute_cc"):
            return compute_bispinor_cc_tile(
                zeta_g, mesh_xy=mesh_xy, kgrid=meta.kgrid,
                fft_grid=meta.fft_grid, bvec=bvec,
                cell_volume=meta.cell_volume, sys_dim=meta.sys_dim,
                n_rmu_C=int(meta.n_rmu),
                bare_coulomb_cutoff_ry=bare_ry,
                bdot=(np.asarray(wfn.bdot, dtype=np.float64)
                      if meta.sys_dim == 0 else None),
                g_chunk=(int(cfg.memory.vq_g_chunk_size)
                         if cfg.memory.vq_g_chunk_size > 0 else None),
                sym=sym,
                centroid_C_idx=_cent_idx_np,
                centroid_lattice_C=meta.mu_basis.lattice,
                mc_average_vcoul_body=cfg.head.mc_average_vcoul_body,
                print_fn=print_fn)
    finally:
        zeta_g.close()


def _bispinor_tt_head(cfg):
    """Whether the four-current V's TT tiles carry the Γ mini-BZ head."""
    return (uses_bare_tt_gamma_head(cfg)
            or uses_direct_bispinor_tangential_head(cfg))


def _bispinor_v_policy(cfg, meta):
    """The deck policy a bispinor V file is stamped with and checked against."""
    from file_io import coulomb_policy_from_config
    from file_io.tagged_arrays import format_coulomb_policy
    from .v_q_bispinor import V_QMUNU_HEAD_RULE
    return {"coulomb_policy": format_coulomb_policy(
                coulomb_policy_from_config(cfg, meta)),
            "tt_head_correction": bool(_bispinor_tt_head(cfg)),
            "head_rule": V_QMUNU_HEAD_RULE}


def _bispinor_current_tiles(zetas_T, *, cfg, meta_T, wfn, sym, centroid_T_idx,
                            mesh_xy, print_fn=print):
    """The four-current V_q's six TT tiles from the current fit's live ζ."""
    from .v_q_bispinor import compute_bispinor_tt_tiles
    bvec, vcoul_cutoff_ry = _vcoul_bvec_and_cutoff(cfg, wfn)
    with timing.section("gw_jax.V_q_compute_tt"):
        return compute_bispinor_tt_tiles(
            zetas_T, mesh_xy=mesh_xy, kgrid=meta_T.kgrid,
            fft_grid=meta_T.fft_grid, bvec=bvec,
            cell_volume=meta_T.cell_volume, sys_dim=meta_T.sys_dim,
            n_rmu_T=int(meta_T.n_rmu),
            bare_coulomb_cutoff_ry=vcoul_cutoff_ry,
            bdot=(np.asarray(wfn.bdot, dtype=np.float64)
                  if meta_T.sys_dim == 0 else None),
            g_chunk=(int(cfg.memory.vq_g_chunk_size)
                     if cfg.memory.vq_g_chunk_size > 0 else None),
            sym=sym,
            centroid_T_idx=np.asarray(jax.device_get(centroid_T_idx),
                                      dtype=np.int32),
            centroid_lattice_T=meta_T.mu_basis.lattice,
            tt_head_correction=_bispinor_tt_head(cfg),
            current_basis_rows=meta_T.current_basis_rows,
            mc_average_vcoul_body=cfg.head.mc_average_vcoul_body,
            print_fn=print_fn)


def _vcoul_geometry_and_budget(
        cfg, mem_est, print_fn, wfn):
    """Produce the existing Coulomb geometry, cutoff and memory allowance."""
    bvec, vcoul_cutoff_ry = _vcoul_bvec_and_cutoff(cfg, wfn)
    if mem_est is None:
        mem_est = {}
    log.debug(f"    V_q bare cutoff: {vcoul_cutoff_ry:.1f} Ry")
    log.debug(f"    V_q budget:    0.9 x (memory_per_device_gb {cfg.memory.per_device_gb:.2f} GB "
             f"less the live bytes at V_q)")
    return bvec, vcoul_cutoff_ry


def _vcoul_transverse_inputs(
        cfg, zeta_h5_path, *, mesh=None):
    """Produce the authenticated transverse zeta paths for Coulomb projection."""
    from file_io.commit_state import rank0_read_payload
    from file_io.paths import resolve_zeta_path
    zeta_dir = os.path.dirname(getattr(zeta_h5_path, 'path', zeta_h5_path))
    zeta_T_paths = [
        resolve_zeta_path(zeta_dir, mu_l=mu_L, for_write=False) for mu_L in (1, 2, 3)
    ]
    tt_from_fit = getattr(zeta_h5_path, 'tt', None) is not None
    if cfg.bispinor and not tt_from_fit:
        _missing = rank0_read_payload(
            zeta_dir,
            stage="vcoul_transverse.exists",
            read=lambda: [p for p in zeta_T_paths if not os.path.exists(p)],
            mesh=mesh,
        )
    else:
        _missing = []
    bispinor_ready = bool(cfg.bispinor and (tt_from_fit or not _missing))
    if cfg.bispinor and not bispinor_ready:
        raise FileNotFoundError(
            f"bispinor = true, but {len(_missing)} of 3 transverse ζ files "
            f"are missing:\n  "
            + "\n  ".join(_missing)
            + f"\nRefusing to fall back to a scalar V_q: that would drop "
            f"Σ^B and return non-bispinor physics from a bispinor deck "
            f"with no symptom in any output.  Either the ζ fit did not run "
            f"for the transverse channel (check that fit_zeta received "
            f"cfg.centroids_file_current) or the files were removed after "
            f"it did.  Re-run the fit, or set bispinor = false if a scalar "
            f"run is what you want."
        )
    return zeta_dir, zeta_T_paths, bispinor_ready


def _cc_tile_from_in_memory_capture(cap, *, n_rmu_C: int, mesh_xy):
    """Build ``QirrOperator`` for the bispinor CC tile from the live pre-unfold capture.

    Avoids the redundant write-then-read of ``v_q_bispinor.h5`` when the CC
    tile is already resident on ``mesh_xy`` in canonical centroid order (and
    reuses the exact device buffer already live in the capture sink, adding
    zero extra device memory).  Returns ``None`` if the capture is absent or
    does not match the expected carrier geometry.
    """
    if cap is None or cap.X_ibz is None or int(cap.n_rmu_logical) != int(n_rmu_C):
        return None
    from jax.sharding import NamedSharding, PartitionSpec as P
    from runtime.padding import padded_mu_axis
    from symmetry_maps import QirrOperator

    cap_can = cap.canonical() if cap.mu_basis is not None else cap
    X = cap_can.X_ibz
    if not isinstance(X, jax.Array) or X.ndim != 3 or X.is_deleted():
        return None
    carrier = int(padded_mu_axis(int(n_rmu_C), mesh_xy).carrier)
    want_sh = NamedSharding(mesh_xy, P(None, "x", "y"))
    if tuple(int(s) for s in X.shape[1:]) != (carrier, carrier) or X.sharding != want_sh:
        return None
    tables = cap_can.tables().logical(int(n_rmu_C)).padded(carrier)
    return QirrOperator.from_tables(X, tables)


def _compute_photon_vq(
        bvec, centroid_indices, cfg, mesh_xy, meta, print_fn, sym, vcoul_cutoff_ry, wfn,
        zeta_T_paths, zeta_dir, zeta_h5_path, *, write_v_file=True,
        extra_out: dict | None = None):
    """Produce the four-current Coulomb tiles and their charge and Gamma views.

    ``write_v_file`` is ``restart_tensor_writes_enabled``: without it the tiles
    stay in the process (``v_q_bispinor.ResidentBispinorV``) and ``tmp/`` gets
    no ``v_q_bispinor.h5``; the run's V consumers resolve either through
    ``v_q_bispinor.bispinor_v_source``."""
    from .v_q_bispinor import (
        tile_dataset_name,
    )
    from file_io.centroids import read_centroid_table as _read_centroid_table
    _cents_curr_path = cfg.paths.centroids_file_current
    _, _cent_T_idx_np, _lattice_T, _n_rmu_T_table = _read_centroid_table(
        _cents_curr_path, meta.fft_grid)
    _cent_T_idx_for_orchestrator = np.asarray(
        _cent_T_idx_np, dtype=np.int32)
    _cent_C_idx_for_orchestrator = (
        np.asarray(jax.device_get(centroid_indices),
                   dtype=np.int32)
        if centroid_indices is not None else None)
    from file_io.paths import resolve_v_bispinor_path
    bispinor_h5_path = resolve_v_bispinor_path(zeta_dir, for_write=True)
    log.debug(f"\n  [bispinor] V_q^{{μ_L,ν_L}} → {bispinor_h5_path}")
    from contextlib import nullcontext
    from .v_q_bispinor import BispinorFitV
    from .restart_q_storage import take_pre_unfold
    global _PENDING_BISPINOR_CC_SCR, _PENDING_BISPINOR_CC_HYB_SR
    bare_ry, scr_ry, split_v_scr = resolve_screened_coulomb_cutoff(
        cfg, wfn, bare_ry=vcoul_cutoff_ry
    )
    hyb_sr_mu = hybrid_sr_screening_parameter(cfg, wfn, sys_dim=meta.sys_dim)
    # Tiles the fits formed from their live ζ; a family accepted for reuse is
    # read from its ζ files.
    fit_v = zeta_h5_path if isinstance(zeta_h5_path, BispinorFitV) else None
    cc_tile = None if fit_v is None else fit_v.cc
    tt_tiles = None if fit_v is None else fit_v.tt
    zeta_C_path = getattr(zeta_h5_path, 'path', zeta_h5_path)
    _lat_C_off = off_box_lattice(meta.mu_basis.lattice, meta.fft_grid)
    _lat_T_off = off_box_lattice(_lattice_T, meta.fft_grid)
    n_rmu_T = int(fit_v.n_rmu_T) if tt_tiles is not None else int(_n_rmu_T_table)
    n_rmu_C = int(meta.n_rmu)
    opened = lambda path, skip, lat_off: (
        nullcontext() if skip
        else ZetaLoader(path, mesh=mesh_xy, centroid_lattice=lat_off))
    V_q_scr_raw = None
    V_q_hyb_sr_raw = None
    with timing.section("gw_jax.V_q_compute"), \
         jax_profile.trace_section("V_q_compute_bispinor"):
        from .v_q_bispinor import compute_V_q_bispinor_g_flat_to_h5
        with opened(zeta_C_path, cc_tile is not None, _lat_C_off) as zc, \
             opened(zeta_T_paths[0], tt_tiles is not None, _lat_T_off) as zt1, \
             opened(zeta_T_paths[1], tt_tiles is not None, _lat_T_off) as zt2, \
             opened(zeta_T_paths[2], tt_tiles is not None, _lat_T_off) as zt3:
            for _zt_path, _zt in zip(zeta_T_paths, (zt1, zt2, zt3)):
                if _zt is not None and int(_zt.n_rmu_disk) != n_rmu_T:
                    raise ValueError(
                        f"{_zt_path} has n_rmu_disk={int(_zt.n_rmu_disk)}, "
                        f"expected n_rmu_T={n_rmu_T} from {_cents_curr_path}.")
            if hyb_sr_mu > 0.0:
                if _PENDING_BISPINOR_CC_HYB_SR is not None:
                    V_q_hyb_sr_raw = _PENDING_BISPINOR_CC_HYB_SR
                    _PENDING_BISPINOR_CC_HYB_SR = None
                elif zc is not None:
                    from .v_q_g_flat import compute_all_V_q_g_flat
                    V_q_hyb_sr_raw, _ = compute_all_V_q_g_flat(
                        zc,
                        kgrid=meta.kgrid, fft_grid=meta.fft_grid,
                        bvec=bvec, cell_volume=meta.cell_volume,
                        mesh_xy=mesh_xy, sys_dim=meta.sys_dim,
                        bare_coulomb_cutoff_ry=bare_ry,
                        bdot=(np.asarray(wfn.bdot, dtype=np.float64)
                              if meta.sys_dim == 0 else None),
                        g_chunk=(int(cfg.memory.vq_g_chunk_size)
                                 if cfg.memory.vq_g_chunk_size > 0 else None),
                        sym=sym,
                        centroid_indices=_cent_C_idx_for_orchestrator,
                        centroid_lattice=meta.mu_basis.lattice,
                        mc_average_vcoul_body=False,
                        consume_fit_factor=False,
                        retain_wedge=True,
                        write_g0=False,
                        capture_bare_lr_channels=False,
                        capture_head_channel=False,
                        capture_vq_lr=False,
                        pre_unfold_name="V_qmunu_hyb_sr",
                        screening_parameter=hyb_sr_mu,
                    )
                    take_pre_unfold("V_qmunu_hyb_sr")
            if extra_out is not None and V_q_hyb_sr_raw is not None:
                extra_out["V_q_hyb_sr"] = V_q_hyb_sr_raw
            if split_v_scr:
                if _PENDING_BISPINOR_CC_SCR is not None:
                    V_q_scr_raw = _PENDING_BISPINOR_CC_SCR
                    _PENDING_BISPINOR_CC_SCR = None
                elif zc is not None:
                    from .v_q_g_flat import compute_all_V_q_g_flat
                    V_q_scr_raw, _ = compute_all_V_q_g_flat(
                        zc,
                        kgrid=meta.kgrid, fft_grid=meta.fft_grid,
                        bvec=bvec, cell_volume=meta.cell_volume,
                        mesh_xy=mesh_xy, sys_dim=meta.sys_dim,
                        bare_coulomb_cutoff_ry=scr_ry,
                        bdot=(np.asarray(wfn.bdot, dtype=np.float64)
                              if meta.sys_dim == 0 else None),
                        g_chunk=(int(cfg.memory.vq_g_chunk_size)
                                 if cfg.memory.vq_g_chunk_size > 0 else None),
                        sym=sym,
                        centroid_indices=_cent_C_idx_for_orchestrator,
                        centroid_lattice=meta.mu_basis.lattice,
                        mc_average_vcoul_body=cfg.head.mc_average_vcoul_body,
                        consume_fit_factor=False,
                        retain_wedge=True,
                        write_g0=False,
                        capture_bare_lr_channels=False,
                        capture_head_channel=False,
                        capture_vq_lr=False,
                        pre_unfold_name="V_qmunu_scr",
                    )
            bispinor_v, photon_g0_vectors = compute_V_q_bispinor_g_flat_to_h5(
                zeta_C_loader=zc,
                zeta_T_loaders=(zt1, zt2, zt3),
                output_h5_path=bispinor_h5_path,
                mesh_xy=mesh_xy, kgrid=meta.kgrid,
                fft_grid=meta.fft_grid, bvec=bvec,
                cell_volume=meta.cell_volume,
                sys_dim=meta.sys_dim,
                n_rmu_C=n_rmu_C, n_rmu_T=n_rmu_T,
                bare_coulomb_cutoff_ry=bare_ry,
                bdot=(np.asarray(wfn.bdot, dtype=np.float64)
                       if meta.sys_dim == 0 else None),
                g_chunk=(int(cfg.memory.vq_g_chunk_size)
                         if cfg.memory.vq_g_chunk_size > 0 else None),
                print_fn=print_fn,
                sym=sym,
                centroid_C_idx=_cent_C_idx_for_orchestrator,
                centroid_T_idx=_cent_T_idx_for_orchestrator,
                centroid_lattice_C=meta.mu_basis.lattice,
                centroid_lattice_T=_lattice_T,
                use_ibz=True,
                tt_head_correction=_bispinor_tt_head(cfg),
                policy=_bispinor_v_policy(cfg, meta),
                cc_tile=cc_tile, tt_tiles=tt_tiles,
                current_basis_rows=meta.current_basis_rows,
                mc_average_vcoul_body=cfg.head.mc_average_vcoul_body,
                resident=not write_v_file,
            )
    from .restart_q_storage import peek_pre_unfold
    V_q_raw = _cc_tile_from_in_memory_capture(
        peek_pre_unfold("V_qmunu"), n_rmu_C=n_rmu_C, mesh_xy=mesh_xy)
    if V_q_raw is not None:
        log.debug("  [bispinor] reusing in-memory CC tile (0 v_q_bispinor.h5 readback)")
    else:
        from file_io.restart_bundle import read_photon_charge
        V_q_raw = read_photon_charge(bispinor_v, mesh_xy, retain_wedge=True)
    if not split_v_scr:
        V_q_scr_raw = V_q_raw
    elif V_q_scr_raw is None:
        raise ValueError(
            "GATE screened_coulomb_missing_v_scr: bispinor bare_transverse split "
            "screened_coulomb_cutoff failed to produce V_q_scr."
        )
    # Both views stay on the canonical file carrier, as on the scalar route:
    # Validation and restart I/O keep this order; the final wedge seam packs.
    G0_all = photon_g0_vectors[0]
    if not (uses_coupled_photon_head(cfg)
            or uses_direct_bispinor_tangential_head(cfg)):
        photon_g0_vectors = None

    head_channel = None
    if str(getattr(cfg.head, 'mc_average_placement', 'off')) != 'off':
        raise NotImplementedError(
            "mc_average_placement is not wired on the bispinor route.  Run "
            "with bispinor = false, or leave mc_average_placement = off.")
    return V_q_raw, V_q_scr_raw, G0_all, head_channel, photon_g0_vectors


def zeta_read_after_v(cfg) -> bool:
    """Whether a stage after V reads ζ(G): the HL-PPM projection and the band tail of W do."""
    mode = getattr(cfg, "compute_mode", None)
    return (str(getattr(mode, "value", mode) or "").strip().lower() == "hl_ppm"
            or bool(getattr(getattr(cfg, "screening", None), "w_band_tail", False)))


def close_live_zeta(zeta, *, error: BaseException | None = None) -> None:
    """Release a live ζ and complete its file; with ``error`` nothing is agreed or committed
    (the other ranks may not get here)."""
    if error is not None and hasattr(zeta, "finish_file"):
        zeta.close(error=error)
    else:
        zeta.close()


#: Part of a node's memory that must stay free beside a ζ copy that later stages read.  What
#: they need themselves follows ``MemAvailable``, so they adapt; this is their floor.
_ZETA_COPY_LEAVES = 0.25


def _zeta_copy_may_stay(zeta) -> bool:
    """Whether the ζ in host memory may wait there for a later reader, or for its file (agreed).

    Without a file the copy is all there is, and it stays.  Otherwise what the node still has
    free, with the copy in it, decides; where it is short, the file is finished at once and
    the later readers use that.
    """
    if not zeta.in_file:
        return True
    from common.collectives import reduce_scalar_processes
    from common.gpu_utils import (
        _processes_on_this_node, get_host_memory_total_gb, host_bytes_per_process)
    free, total = float(host_bytes_per_process(1.0)), get_host_memory_total_gb()
    share = 0.0 if total is None else 1e9 * float(total) / _processes_on_this_node()
    return reduce_scalar_processes(float(free >= _ZETA_COPY_LEAVES * share), op="and") > 0.0


def _zeta_file_in_host_memory(path, meta, mesh_xy):
    """The ζ of a reused file, read once into host memory (``ZetaG.from_file``), or None.

    V then comes from the copy G tile by G tile, on any number of GPUs, and the stages that
    read ζ later find it there.  None where the hosts cannot hold it or the file is not one
    plain block: the collective reader takes it then, whole q's on the devices.
    """
    from common.gpu_utils import host_bytes_per_process
    from isdf.zeta_mubatch import ZetaG
    from .gflat_memory_model import _ZSTORE_HOST_FRAC, zeta_g_tile
    if all(getattr(d, "platform", "cpu") == "cpu" for d in mesh_xy.local_devices):
        return None                      # host and device memory are one: nothing to gain
    with ZetaLoader(path, mesh=mesh_xy,
                    centroid_lattice=off_box_lattice(meta.mu_basis.lattice, meta.fft_grid)) as zl:
        if str(zl.zeta_layout) != 'G_flat':
            return None
        head = dict(n_rmu=int(zl.n_rmu), ngk_per_q=np.asarray(zl.ngk_per_q),
                    gvec_components=np.asarray(zl.gvec_components))
    n_q, _, n_g = head["gvec_components"].shape
    mu_pad, ranks = int(meta.mu_basis.n_packed), max(1, int(mesh_xy.size))
    here = 16.0 * n_q * mu_pad * n_g * len(mesh_xy.local_devices) / ranks
    if here > float(host_bytes_per_process(_ZSTORE_HOST_FRAC)):
        return None
    with timing.section("v_q.zeta_file_read"):
        zeta = ZetaG.from_file(
            path, mesh=mesh_xy, mu_basis=meta.mu_basis, mu_pad=mu_pad,
            g_tile=zeta_g_tile(n_q, mu_pad, n_g, mesh_xy), **head)
    if zeta is not None:
        from common.production_report import emit_milestone
        emit_milestone("Read zeta_q,mu(G) into host memory", elapsed_s=zeta.read_seconds,
                       details=(("size", f"{16e-9 * n_q * head['n_rmu'] * n_g:.1f} GB"),))
    return zeta


def _compute_scalar_vq(
        bgw_v_grid_fn, bvec, centroid_indices, cfg, mesh_xy, meta, print_fn, sym,
        vcoul_cutoff_ry, wfn, zeta_h5_path, *, write_v_file: bool = True,
        return_host_spill: bool = False, extra_out: dict | None = None,
        stage_plan: _stage_plan_mod.StagePlan | None = None):
    """Produce the scalar Coulomb operator (and optional split ``V_q_scr``) and live head views."""
    from .compute_vcoul import compute_all_V_q
    from .v_q_g_flat import compute_all_V_q_g_flat
    import contextlib
    bare_ry, scr_ry, split_v_scr = resolve_screened_coulomb_cutoff(
        cfg, wfn, bare_ry=vcoul_cutoff_ry
    )
    _adot = (
        np.asarray(wfn.adot, dtype=np.float64)
        if getattr(wfn, "adot", None) is not None else None
    )
    if not hasattr(zeta_h5_path, 'contract_v'):
        zeta_h5_path = _zeta_file_in_host_memory(zeta_h5_path, meta, mesh_xy) or zeta_h5_path
    # The μ-batch fit's ZetaG (Z store + C⁺) stands in for the file reader.
    _zeta_ctx = (contextlib.nullcontext(zeta_h5_path)
                 if hasattr(zeta_h5_path, 'contract_v')
                 else ZetaLoader(zeta_h5_path, mesh=mesh_xy,
                                 centroid_lattice=off_box_lattice(
                                     meta.mu_basis.lattice, meta.fft_grid)))
    _basis = getattr(meta, 'mu_basis', None)
    _keep_packed_v = bool(
        (not write_v_file)
        and return_host_spill
        and hasattr(zeta_h5_path, 'contract_v')
        and getattr(zeta_h5_path, 'mu_basis', None) is _basis
        and _basis is not None
        and not getattr(_basis, 'is_identity', False)
    )
    _want_zeta_later = zeta_read_after_v(cfg)
    # From a host store they read ζ itself, which the V pass leaves there; from a store on
    # scratch disk they solve it once more, and the factor has to stay.
    _holds = bool(getattr(zeta_h5_path, "can_hold_zeta", False))
    if _holds:
        zeta_h5_path.keep_zeta = _want_zeta_later
    _retain_hl_zeta = bool(
        _want_zeta_later
        and hasattr(zeta_h5_path, "contract_v")
        and not _holds
        and getattr(zeta_h5_path, "pending_file", None) is None
    )
    _zeta_goes_on = False                # its owner closes it: a later reader, or the file's writer
    V_q_scr_raw = None
    _vq_ok = False
    try:
        with timing.section("gw_jax.V_q_compute"), jax_profile.trace_section("V_q_compute"):
            with _zeta_ctx as zeta_io:
                _cent_idx_np = (
                    np.asarray(jax.device_get(centroid_indices),
                               dtype=np.int32)
                    if centroid_indices is not None else None)
                _lr_cent_md5 = None
                if _cent_idx_np is not None:
                    from file_io.wfn_basis import centroid_table_md5 as _vc_cent_md5
                    _lr_cent_md5 = _vc_cent_md5(_cent_idx_np, meta.mu_basis.lattice, meta.fft_grid)
                _zeta_cut = getattr(cfg.head, "zeta_cutoff", None)
                _lr_zcut_ry = (
                    float(_zeta_cut) if _zeta_cut is not None
                    else (float(wfn.ecutwfc) if getattr(wfn, "ecutwfc", None) is not None else None)
                )
                _lr_wfn_id = None
                try:
                    from common.parallel_transport import wfn_fingerprint as _vc_wfn_fp
                    _lr_wfn_id = str(_vc_wfn_fp(wfn))
                except Exception:
                    _lr_wfn_id = None
                _g_chunk = int(cfg.memory.vq_g_chunk_size)
                _is_gflat = getattr(zeta_io, 'zeta_layout', None) == 'G_flat'
                _hyb_sr_mu = hybrid_sr_screening_parameter(cfg, wfn, sys_dim=meta.sys_dim)
                _vq_stage_plan = stage_plan
                if (
                    _vq_stage_plan is None
                    and _is_gflat
                    and (_hyb_sr_mu > 0.0 or split_v_scr or _retain_hl_zeta)
                ):
                    try:
                        _vq_stage_plan = _stage_plan_mod.plan_stage_memory(
                            "gw_init.scalar_vq", mesh_xy=mesh_xy, host_budget_override=0,
                        )
                    except Exception:
                        _vq_stage_plan = None
                if _is_gflat and _hyb_sr_mu > 0.0:
                    from .restart_q_storage import take_pre_unfold as _take_hyb_pre
                    _maybe_prespill_fit_factor_for_two_pass(
                        zeta_io,
                        return_host_spill=bool(return_host_spill),
                        stage_plan=_vq_stage_plan,
                        meta=meta,
                    )
                    log.info(
                        f"  [V_q hybrid SR] screening_parameter = {_hyb_sr_mu:.6g} bohr^-1: "
                        "contracting short-range HSE Coulomb V_q_hyb_sr for head velocity commutator"
                    )
                    _saved_pending_hyb = getattr(zeta_io, "pending_file", None)
                    if hasattr(zeta_io, "pending_file"):
                        zeta_io.pending_file = None
                    try:
                        with timing.section("gw_jax.V_q_hyb_sr_compute"):
                            V_q_hyb_sr_raw, _ = compute_all_V_q_g_flat(
                                zeta_io,
                                kgrid=meta.kgrid, fft_grid=meta.fft_grid,
                                bvec=bvec, cell_volume=meta.cell_volume,
                                mesh_xy=mesh_xy,
                                sys_dim=meta.sys_dim,
                                bdot=np.asarray(wfn.bdot, dtype=np.float64)
                                    if meta.sys_dim == 0 else None,
                                bare_coulomb_cutoff_ry=bare_ry,
                                bgw_v_grid_fn=None,
                                mc_average_vcoul_body=False,
                                g_chunk=(_g_chunk if _g_chunk > 0 else None),
                                sym=sym,
                                centroid_indices=_cent_idx_np,
                                centroid_lattice=meta.mu_basis.lattice,
                                consume_fit_factor=False,
                                retain_wedge=True,
                                return_host_spill=bool(return_host_spill),
                                keep_packed_v=_keep_packed_v,
                                write_g0=False,
                                capture_bare_lr_channels=False,
                                capture_head_channel=False,
                                capture_vq_lr=False,
                                pre_unfold_name="V_qmunu_hyb_sr",
                                screening_parameter=_hyb_sr_mu,
                            )
                        _take_hyb_pre("V_qmunu_hyb_sr")
                        if extra_out is not None:
                            extra_out["V_q_hyb_sr"] = V_q_hyb_sr_raw
                    finally:
                        if hasattr(zeta_io, "pending_file"):
                            zeta_io.pending_file = _saved_pending_hyb
                if split_v_scr:
                    if not _is_gflat:
                        raise NotImplementedError(
                            "screened_coulomb_cutoff requires G_flat zeta layout; "
                            f"got {getattr(zeta_io, 'zeta_layout', None)!r}."
                        )
                    # Spill live device L_q once before Pass 1 when 1-q host will run.
                    _maybe_prespill_fit_factor_for_two_pass(
                        zeta_io,
                        return_host_spill=bool(return_host_spill),
                        stage_plan=_vq_stage_plan,
                        meta=meta,
                    )
                    log.info(
                        f"  [V_q 2-pass] screened_coulomb_cutoff = {scr_ry:.2f} Ry "
                        f"< bare_coulomb_cutoff = {bare_ry:.2f} Ry: Pass 1 (V_q_scr) -> Pass 2 (V_q_bare)"
                    )
                    # Pass 1 (V_q_scr): detach pending_file so zeta_q.h5 is NOT written yet;
                    # skip high-G zero tiles; do NOT consume L_q or capture bare LR/head/vq_lr.
                    _saved_pending = getattr(zeta_io, "pending_file", None)
                    if hasattr(zeta_io, "pending_file"):
                        zeta_io.pending_file = None
                    try:
                        with timing.section("gw_jax.V_q_scr_compute"):
                            V_q_scr_raw, _ = compute_all_V_q_g_flat(
                                zeta_io,
                                kgrid=meta.kgrid, fft_grid=meta.fft_grid,
                                bvec=bvec, cell_volume=meta.cell_volume,
                                mesh_xy=mesh_xy,
                                sys_dim=meta.sys_dim,
                                bdot=np.asarray(wfn.bdot, dtype=np.float64)
                                    if meta.sys_dim == 0 else None,
                                bare_coulomb_cutoff_ry=scr_ry,
                                bgw_v_grid_fn=None,
                                mc_average_vcoul_body=cfg.head.mc_average_vcoul_body,
                                g_chunk=(_g_chunk if _g_chunk > 0 else None),
                                sym=sym,
                                centroid_indices=_cent_idx_np,
                                centroid_lattice=meta.mu_basis.lattice,
                                consume_fit_factor=False,
                                retain_wedge=True,
                                return_host_spill=bool(return_host_spill),
                                keep_packed_v=_keep_packed_v,
                                write_g0=False,
                                capture_bare_lr_channels=False,
                                capture_head_channel=False,
                                capture_vq_lr=False,
                                pre_unfold_name="V_qmunu_scr",
                            )
                    finally:
                        if hasattr(zeta_io, "pending_file"):
                            zeta_io.pending_file = _saved_pending
                    # Pass 2 (V_q_bare): pending_file restored; writes zeta once if requested,
                    # captures G0, W0_lr_bare, head_channel, zeta_vq_lr, and frees L_q.
                    V_q_raw, G0_all = compute_all_V_q_g_flat(
                        zeta_io,
                        kgrid=meta.kgrid, fft_grid=meta.fft_grid,
                        bvec=bvec, cell_volume=meta.cell_volume,
                        mesh_xy=mesh_xy,
                        sys_dim=meta.sys_dim,
                        bdot=np.asarray(wfn.bdot, dtype=np.float64)
                            if meta.sys_dim == 0 else None,
                        bare_coulomb_cutoff_ry=bare_ry,
                        bgw_v_grid_fn=bgw_v_grid_fn,
                        mc_average_vcoul_body=cfg.head.mc_average_vcoul_body,
                        g_chunk=(_g_chunk if _g_chunk > 0 else None),
                        sym=sym,
                        centroid_indices=_cent_idx_np,
                        centroid_lattice=meta.mu_basis.lattice,
                        consume_fit_factor=(not _retain_hl_zeta),
                        retain_wedge=True,
                        return_host_spill=bool(return_host_spill),
                        keep_packed_v=_keep_packed_v,
                        centroid_md5=_lr_cent_md5,
                        zeta_cutoff=_lr_zcut_ry,
                        wfn_id=_lr_wfn_id,
                        write_g0=True,
                        capture_bare_lr_channels=True,
                        capture_head_channel=True,
                        capture_vq_lr=True,
                        pre_unfold_name="V_qmunu",
                        adot=_adot,
                    )
                elif _is_gflat:
                    if _retain_hl_zeta:
                        _spill_hl_fit_factor_off_device(
                            zeta_io, mesh_xy, meta=meta,
                            force=bool(return_host_spill), check_room=True,
                            stage_plan=_vq_stage_plan,
                        )
                    V_q_raw, G0_all = compute_all_V_q_g_flat(
                        zeta_io,
                        kgrid=meta.kgrid, fft_grid=meta.fft_grid,
                        bvec=bvec, cell_volume=meta.cell_volume,
                        mesh_xy=mesh_xy,
                        sys_dim=meta.sys_dim,
                        bdot=np.asarray(wfn.bdot, dtype=np.float64)
                            if meta.sys_dim == 0 else None,
                        bare_coulomb_cutoff_ry=bare_ry,
                        bgw_v_grid_fn=bgw_v_grid_fn,
                        mc_average_vcoul_body=cfg.head.mc_average_vcoul_body,
                        g_chunk=(_g_chunk if _g_chunk > 0 else None),
                        sym=sym,
                        centroid_indices=_cent_idx_np,
                        centroid_lattice=meta.mu_basis.lattice,
                        consume_fit_factor=(not _retain_hl_zeta),
                        retain_wedge=True,
                        return_host_spill=bool(return_host_spill),
                        keep_packed_v=_keep_packed_v,
                        centroid_md5=_lr_cent_md5,
                        zeta_cutoff=_lr_zcut_ry,
                        wfn_id=_lr_wfn_id,
                        adot=_adot,
                    )
                    V_q_scr_raw = V_q_raw
                else:
                    V_q_raw, G0_all = compute_all_V_q(
                        zeta_io,
                        kgrid=meta.kgrid, fft_grid=meta.fft_grid,
                        bvec=bvec, cell_volume=meta.cell_volume,
                        mesh_xy=mesh_xy,
                        sys_dim=meta.sys_dim,
                        bdot=np.asarray(wfn.bdot, dtype=np.float64)
                            if meta.sys_dim == 0 else None,
                        mc_average_vcoul_body=cfg.head.mc_average_vcoul_body,
                        bare_coulomb_cutoff=bare_ry,
                        bgw_v_grid_fn=bgw_v_grid_fn,
                        sym=sym,
                        centroid_indices=_cent_idx_np,
                        centroid_lattice=meta.mu_basis.lattice,
                        g_chunk_size=_g_chunk,
                        consume_fit_factor=(not _retain_hl_zeta),
                        retain_wedge=True,
                        return_host_spill=bool(return_host_spill),
                    )
                    V_q_scr_raw = V_q_raw
                    # Enrich bare LR capture from compute_all_V_q with full provenance stamps.
                    from .restart_q_storage import (
                        deposit_bare_lr_channels as _dep_lr,
                        peek_bare_lr_channels as _peek_lr,
                    )
                    _bare_cap = _peek_lr()
                    if _bare_cap is not None:
                        _patched = dict(_bare_cap)
                        if _lr_cent_md5 and not _patched.get("centroid_md5"):
                            _patched["centroid_md5"] = str(_lr_cent_md5)
                        if _lr_zcut_ry is not None and _patched.get("zeta_cutoff") is None:
                            _patched["zeta_cutoff"] = float(_lr_zcut_ry)
                        if _lr_wfn_id and not _patched.get("wfn_id"):
                            _patched["wfn_id"] = str(_lr_wfn_id)
                        _dep_lr(_patched)
                head_channel = _build_head_channel(
                    zeta_io, cfg=cfg, meta=meta, wfn=wfn, bvec=bvec,
                    mesh_xy=mesh_xy, sym=sym,
                    centroid_indices=_cent_idx_np,
                    vcoul_cutoff_ry=bare_ry,
                    print_fn=print_fn)
                if extra_out is not None and _want_zeta_later:
                    if _retain_hl_zeta:
                        # Free GPU HBM of retained ZetaG.L_q before Stage 2 Screening
                        # and Stage 3 Sigma_x so HL-PPM matches gn_ppm HBM envelope.
                        _spill_hl_fit_factor_off_device(
                            zeta_io, mesh_xy, meta=meta,
                            force=bool(return_host_spill), check_room=False,
                            stage_plan=_vq_stage_plan,
                        )
                    _zeta_goes_on = _retain_hl_zeta or (
                        getattr(zeta_h5_path, "holds_zeta", False)
                        and _zeta_copy_may_stay(zeta_h5_path))
                    extra_out["hl_zeta_source"] = (
                        zeta_h5_path if _zeta_goes_on
                        else getattr(zeta_h5_path, "path", zeta_h5_path)
                    )
                elif extra_out is not None and getattr(zeta_h5_path, "writing", False):
                    _zeta_goes_on = _zeta_copy_may_stay(zeta_h5_path)
                    extra_out["zeta_file_writer"] = zeta_h5_path if _zeta_goes_on else None
        _vq_ok = True
    finally:
        if hasattr(zeta_h5_path, 'contract_v') and not (_zeta_goes_on and _vq_ok):
            close_live_zeta(zeta_h5_path, error=None if _vq_ok else sys.exc_info()[1])
    return V_q_raw, V_q_scr_raw, G0_all, head_channel


_COULOMB_AHEAD: dict = {}


@lru_cache(maxsize=8)
def _select_q_rows_program(rows_tuple):
    """Cached canonical representative row selector; metadata only."""
    from symmetry_maps import QirrOperator
    rows = np.asarray(rows_tuple, dtype=np.int32)

    @jax.jit
    def select(values):
        return QirrOperator.of(values).at_rows(rows)
    return select


@lru_cache(maxsize=8)
def _pack_coulomb_program(basis, spec, consume: bool = False):
    """Cached canonical-to-packed centroid operator packer; metadata only."""
    donate = (0,) if (consume and basis is not None) else ()

    def pack(values):
        return values if basis is None else basis.pack_operator(values, spec=spec)
    return jax.jit(pack, donate_argnums=donate)


def precompile_coulomb_wedge_ahead(
    *, sym, centroid_indices, meta, mesh_xy, n_q_full: int | None = None,
    consume: bool = True, return_host_spill: bool = False,
):
    """Overlap ``_select_q_rows_program`` and ``_pack_coulomb_program`` compiles with mubatch."""
    from common.jax_compile_cache import compile_ahead
    from jax.sharding import NamedSharding, PartitionSpec as P
    from runtime.padding import padded_mu_extent
    from .v_q_g_flat import q_wedge

    wedge = q_wedge(sym=sym, centroid_indices=centroid_indices, meta=meta,
                    context="bare V on the q wedge")
    basis = getattr(meta, 'mu_basis', None)
    mu_canon = int(padded_mu_extent(int(meta.n_rmu), mesh_xy))
    spec = P(None, 'x', 'y')
    face = NamedSharding(mesh_xy, spec)
    S = jax.ShapeDtypeStruct
    futs = []
    if wedge is not None:
        tables = wedge[0]
        rows_tuple = tuple(int(v) for v in np.asarray(tables['full_rows']))
        n_q_sel = len(rows_tuple)
        if (not return_host_spill) and n_q_full is not None and int(n_q_full) > n_q_sel:
            sel = _select_q_rows_program(rows_tuple)
            sel_shape = (int(n_q_full), mu_canon, mu_canon)
            sel_key = ('select', rows_tuple, sel_shape, face)
            if sel_key not in _COULOMB_AHEAD:
                _COULOMB_AHEAD[sel_key] = compile_ahead(
                    sel, S(sel_shape, jnp.complex128, sharding=face))
                futs.append(_COULOMB_AHEAD[sel_key])
    else:
        n_q_sel = int(n_q_full) if n_q_full is not None else int(meta.nk_tot)
    if basis is not None and not getattr(basis, 'is_identity', False):
        pack_consume = True if return_host_spill else bool(consume)
        pack = _pack_coulomb_program(basis, spec, consume=pack_consume)
        pack_shape = (1 if return_host_spill else n_q_sel, mu_canon, mu_canon)
        pack_key = ('pack', basis, spec, pack_shape, face, pack_consume)
        if pack_key not in _COULOMB_AHEAD:
            _COULOMB_AHEAD[pack_key] = compile_ahead(
                pack, S(pack_shape, jnp.complex128, sharding=face))
            futs.append(_COULOMB_AHEAD[pack_key])
    return futs


def _select_coulomb_q_rows(
    V_full,
    *,
    sym,
    centroid_indices,
    meta,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
):
    """Select canonical representative rows before the full parent is released.

    Return the array and the existing packed-basis q tables separately. The
    driver assigns this result before packing, so its full-zone input has no
    remaining owner when the packing program allocates its staging buffers.
    All-q validation and restart I/O have already consumed that input.
    """
    from symmetry_maps import QirrOperator
    from lxkit import memory
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes
    from .v_q_g_flat import q_wedge
    wedge = q_wedge(sym=sym, centroid_indices=centroid_indices, meta=meta,
                    context="bare V on the q wedge")
    if wedge is None:
        return V_full, None
    tables = wedge[0]
    if isinstance(V_full, QirrOperator):
        basis = getattr(meta, 'mu_basis', None)
        if (basis is not None and not getattr(basis, 'is_identity', False)
                and getattr(V_full.values, '_vq_packed_basis', None) is basis):
            if not V_full.same_wedge(QirrOperator(values=None, **tables)):
                raise ValueError("GATE bare_coulomb_q_identity: packed producer tables differ")
            return V_full.values, tables
        canonical = q_wedge(sym=sym, centroid_indices=centroid_indices, meta=meta,
                            context="canonical bare V on the q wedge", canonical=True)
        if canonical is None or not V_full.same_wedge(
                QirrOperator(values=None, **canonical[0])):
            raise ValueError("GATE bare_coulomb_q_identity: canonical producer tables differ")
        return V_full.values, tables
    from common import collectives
    rows_tuple = tuple(int(v) for v in np.asarray(tables['full_rows']))
    v_store = q_store.wrap_q_store(V_full)
    v_base = v_store.backing if isinstance(v_store, q_store.QStoreRowView) else v_store
    if isinstance(v_base, q_store.Hdf5ReadOnlyQStore):
        return V_full.select_rows(rows_tuple), tables
    if not v_store.is_resident:
        if v_store.tier == "disk":
            if rows_tuple == tuple(range(v_store.n_q)):
                selected_spill = V_full
            else:
                sdir = collectives.resolve_scratch_dir(
                    v_store.scratch_dir, getattr(meta, "tmp_dir", None),
                )
                dst_store = q_store.allocate_q_store(
                    (len(rows_tuple), *v_store.shape[1:]),
                    v_store.dtype, v_store.sharding, tier="disk", scratch_dir=sdir, tag="vq_sel",
                )
                try:
                    for dst_q, (_src_q, (slot_map,)) in enumerate(
                        q_store.iter_q_store_slots(v_store, q_indices=rows_tuple, flush_in=True)
                    ):
                        dst_store.put_host(dst_q, slot_map)
                    dst_store.flush(agree=True)
                except BaseException:
                    dst_store.release()
                    raise
                selected_spill = dst_store.raw
        else:
            selected_spill = collectives.view_q_spill_rows(V_full, rows_tuple)
        if hasattr(V_full, "_vq_packed_basis"):
            selected_spill._vq_packed_basis = V_full._vq_packed_basis
        from .v_q_g_flat import _valid_vq_gpu_stats
        _gstats = _valid_vq_gpu_stats(V_full)
        if _gstats is not None:
            _rows_idx = np.asarray(rows_tuple, dtype=np.int64)
            selected_spill._vq_gpu_stats = {
                "shape": tuple(int(s) for s in selected_spill.shape),
                **{k: np.ascontiguousarray(_gstats[k][_rows_idx], dtype=np.float64)
                   for k in ("n_bad", "n_nan", "max_abs_fin", "max_abs_raw",
                             "max_2abs_imag", "max_abs_real_fin")},
            }
        return selected_spill, tables
    select = _select_q_rows_program(rows_tuple)
    sel_key = ('select', rows_tuple, tuple(V_full.shape), V_full.sharding)
    fut = _COULOMB_AHEAD.pop(sel_key, None)
    compiled = fut.result() if fut is not None else select.lower(V_full).compile()
    need = -agreed_chunk(-compiled_new_bytes(compiled))
    ranks = int(V_full.sharding.mesh.size)
    source = "canonical Coulomb representative rows"
    admit_room, _ = _stage_plan_mod.resolve_room(
        "gw_init.select_coulomb_rows", mesh_xy=V_full.sharding.mesh, stage_plan=stage_plan, room_bytes=room_bytes,
    )
    memory.admit(source,
                 [(source, memory.priced(0, source, spread=need*ranks,
                                         ranks=ranks))],
                 admit_room)
    selected = compiled(V_full)
    # Completion is needed for the memory handoff, independently of timing:
    # the caller can now drop the last full-zone reference before packing.
    jax.block_until_ready(selected)
    return selected, tables


def _coulomb_on_wedge(
    V_selected,
    *,
    q_tables,
    meta,
    consume: bool = False,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
):
    """Pack selected canonical rows and attach the existing q-wedge tables."""
    from common.q_sweep import allocate_q_spill_output, staged_q_sweep
    from symmetry_maps import QirrOperator
    from lxkit import memory
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes
    basis = getattr(meta, 'mu_basis', None)
    v_store = q_store.wrap_q_store(V_selected)
    v_base = v_store.backing if isinstance(v_store, q_store.QStoreRowView) else v_store
    if isinstance(v_base, q_store.Hdf5ReadOnlyQStore):
        v_lazy = V_selected.with_basis(basis)
        return (QirrOperator.of(v_lazy) if q_tables is None
                else QirrOperator(values=v_lazy, **q_tables))
    if (basis is None or getattr(basis, 'is_identity', False)
            or getattr(V_selected, '_vq_packed_basis', None) is basis):
        return (QirrOperator.of(V_selected) if q_tables is None
                else QirrOperator(values=V_selected, **q_tables))
    spec = v_store.sharding.spec
    if not v_store.is_resident:
        nq = v_store.n_q
        n_can = int(v_store.shape[1])
        n_packed = int(basis.n_packed)
        v_dtype = v_store.dtype
        v_sh = v_store.sharding
        pack_1q = _pack_coulomb_program(basis, spec, consume=True)
        pack_key_1q = ('pack', basis, spec, (1, n_can, n_can), v_sh, True)
        fut_1q = _COULOMB_AHEAD.pop(pack_key_1q, None)
        one_abs = jax.ShapeDtypeStruct((1, n_can, n_can), jnp.dtype(v_dtype), sharding=v_sh)
        compiled_1q = fut_1q.result() if fut_1q is not None else pack_1q.lower(one_abs).compile()
        need = -agreed_chunk(-compiled_new_bytes(compiled_1q))
        ranks = int(v_sh.mesh.size)
        source = "canonical Coulomb centroid packing (1-q host-staged)"
        admit_room, _ = _stage_plan_mod.resolve_room(
            "gw_init.coulomb_wedge_pack_1q", mesh_xy=v_sh.mesh, stage_plan=stage_plan, room_bytes=room_bytes,
        )
        memory.admit(source,
                     [(source, memory.priced(0, source, spread=need * ranks,
                                             ranks=ranks))],
                     admit_room)
        slice_bytes = (max(n_can, n_packed) ** 2 * int(v_dtype.itemsize)) // max(1, ranks)
        overlap = bool(admit_room >= int(need) + 2 * int(slice_bytes))
        _in_is_disk = v_store.tier == "disk"
        _pack_qm_bytes = float(nq) * float(n_packed * n_packed * int(v_dtype.itemsize)) / float(max(1, ranks))
        _pack_live_host = (
            0.0 if consume
            else float(-agreed_chunk(-int(v_store.host_resident_bytes())))
        )
        packed_store = allocate_q_spill_output(
            (nq, n_packed, n_packed), v_dtype, v_sh,
            qm_bytes=_pack_qm_bytes, live_host_bytes=_pack_live_host,
            host_fraction=0.80, force_disk=(True if _in_is_disk else None),
            source_hint=(V_selected, getattr(meta, "tmp_dir", None)),
            tag="vq_packed",
            as_q_store=True,
        )
        from .v_q_g_flat import _valid_vq_gpu_stats
        in_stats = _valid_vq_gpu_stats(V_selected)

        def _pack_step(chunk_in, _qc, _pc, _reload):
            v_pk = compiled_1q(chunk_in[0])
            if not overlap:
                jax.block_until_ready(v_pk)
            return v_pk

        staged_q_sweep(
            range(nq), mesh_xy=v_sh.mesh, batch_q=1,
            inputs=(v_store,),
            consume_inputs=(frozenset({0}) if consume else frozenset()),
            outputs=(packed_store,),
            step_fn=_pack_step,
            overlap_d2h=overlap,
        )
        if consume and _in_is_disk:
            v_store.release()
        packed_host = packed_store.raw
        packed_host._vq_packed_basis = basis
        _n_log_pack = int(getattr(basis, "n_logical", getattr(meta, "n_rmu", n_can)))
        _dropped_pad_slots = bool(n_can > _n_log_pack or n_packed < n_can)
        if in_stats is not None and not _dropped_pad_slots:
            packed_host._vq_gpu_stats = {
                "shape": tuple(int(s) for s in packed_host.shape),
                **{k: np.array(in_stats[k], copy=True)
                   for k in ("n_bad", "n_nan", "max_abs_fin", "max_abs_raw",
                             "max_2abs_imag", "max_abs_real_fin")},
            }
        return (QirrOperator.of(packed_host) if q_tables is None
                else QirrOperator(values=packed_host, **q_tables))
    pack = _pack_coulomb_program(basis, spec, consume=consume)
    pack_key = ('pack', basis, spec, tuple(V_selected.shape), V_selected.sharding, bool(consume))
    fut = _COULOMB_AHEAD.pop(pack_key, None)
    compiled = fut.result() if fut is not None else pack.lower(V_selected).compile()
    need = -agreed_chunk(-compiled_new_bytes(compiled))
    ranks = int(V_selected.sharding.mesh.size)
    source = "canonical Coulomb centroid packing"
    admit_room, _ = _stage_plan_mod.resolve_room(
        "gw_init.coulomb_wedge_pack", mesh_xy=V_selected.sharding.mesh, stage_plan=stage_plan, room_bytes=room_bytes,
    )
    memory.admit(source,
                 [(source, memory.priced(0, source, spread=need*ranks,
                                         ranks=ranks))],
                 admit_room)
    packed = compiled(V_selected)
    timing.stage_wait(packed)
    if consume:
        v_store.release()
    return (QirrOperator.of(packed) if q_tables is None
            else QirrOperator(values=packed, **q_tables))


def _gamma_row_and_trace(values, q0_rep: int = 0):
    """Extract row ``values[q0_rep]`` and its real trace in one small cached JIT."""
    v_store = q_store.try_wrap_q_store(values)
    if v_store is not None and not v_store.is_resident:
        from jax.sharding import NamedSharding, PartitionSpec as P
        from common.collectives import device_put_process_local_cached
        mesh = v_store.sharding.mesh
        v_row = v_store.get_device(int(q0_rep), int(q0_rep) + 1, mesh_xy=mesh)
        try:
            q0_zero = device_put_process_local_cached(
                np.int32(0), NamedSharding(mesh, P()))
            trace_dev, gamma = _gamma_row_trace_program(mesh, int(v_store.shape[-1]))(
                v_row, q0_zero)
            tr_val = float(np.asarray(jax.device_get(trace_dev)))
        finally:
            if isinstance(v_row, jax.Array) and not v_row.is_deleted():
                v_row.delete()
            del v_row
        return gamma, tr_val
    if isinstance(values, jax.Array) and hasattr(getattr(values, 'sharding', None), 'mesh'):
        from jax.sharding import NamedSharding, PartitionSpec as P
        from common.collectives import device_put_process_local_cached
        mesh = values.sharding.mesh
        q0_idx = device_put_process_local_cached(
            np.int32(q0_rep), NamedSharding(mesh, P()))
        trace_dev, gamma = _gamma_row_trace_program(mesh, int(values.shape[-1]))(
            values, q0_idx)
        return gamma, float(np.asarray(jax.device_get(trace_dev)))
    gamma = values[int(q0_rep)]
    if isinstance(gamma, np.ndarray):
        return gamma, float(np.trace(gamma).real)
    return gamma, float(ordered_sum(jnp.diagonal(gamma)).real)


def _finite_max_abs_slice(view: np.ndarray) -> tuple[int, int, float]:
    """Exact ``(n_bad, n_nan, max_abs)`` on one host slice via L2-tiled ``re*re + im*im`` (0 extra RAM)."""
    if not view.size:
        return 0, 0, 0.0
    is_cpx = np.iscomplexobj(view)
    item_b = max(1, int(view.dtype.itemsize))
    tile_elems = max(1, (1 << 20) // item_b)
    rel_tol = 1.0e-6 if (is_cpx and view.real.dtype == np.float32) else 2.0e-15
    n_bad = 0
    n_nan = 0
    best_abs = 0.0
    best_mag2 = 0.0

    def _scan_tile(sub: np.ndarray) -> None:
        nonlocal n_bad, n_nan, best_abs, best_mag2
        if not sub.size:
            return
        if is_cpx:
            re = sub.real
            im = sub.imag
            with np.errstate(over="ignore", invalid="ignore"):
                mag2 = re * re
                mag2 += im * im
            tile_max2 = float(np.max(mag2))
            if math.isfinite(tile_max2):
                if tile_max2 > best_mag2:
                    best_mag2 = tile_max2
                    cand = sub[mag2 >= tile_max2 * (1.0 - rel_tol)]
                    m_val = float(np.max(np.abs(cand))) if cand.size else math.sqrt(tile_max2)
                    if m_val > best_abs:
                        best_abs = m_val
                elif tile_max2 > 0.0 and tile_max2 >= best_mag2 * (1.0 - rel_tol):
                    idx = int(np.argmax(mag2))
                    m_val = float(np.abs(sub.reshape(-1)[idx]))
                    if m_val > best_abs:
                        best_abs = m_val
                elif tile_max2 == 0.0 and best_mag2 == 0.0:
                    if np.any(re != 0.0) or np.any(im != 0.0):
                        m_val = float(np.max(np.abs(sub)))
                        if m_val > best_abs:
                            best_abs = m_val
            else:
                fin = np.isfinite(re) & np.isfinite(im)
                nan = np.isnan(re) | np.isnan(im)
                n_bad += int(re.size - np.count_nonzero(fin))
                n_nan += int(np.count_nonzero(nan))
                if np.any(fin):
                    m_val = float(np.max(np.abs(sub[fin])))
                    if m_val > best_abs:
                        best_abs = m_val
                        best_mag2 = m_val * m_val
        else:
            tile_max = float(np.max(np.abs(sub)))
            if math.isfinite(tile_max):
                if tile_max > best_abs:
                    best_abs = tile_max
            else:
                fin = np.isfinite(sub)
                nan = np.isnan(sub)
                n_bad += int(sub.size - np.count_nonzero(fin))
                n_nan += int(np.count_nonzero(nan))
                if np.any(fin):
                    m_val = float(np.max(np.abs(sub[fin])))
                    if m_val > best_abs:
                        best_abs = m_val

    if view.flags.c_contiguous:
        flat = view.reshape(-1)
        n_tot = int(flat.size)
        for off in range(0, n_tot, tile_elems):
            _scan_tile(flat[off:off + tile_elems])
    else:
        rows = view.reshape(-1, view.shape[-1])
        r_step = max(1, tile_elems // max(1, int(rows.shape[1])))
        for r0 in range(0, int(rows.shape[0]), r_step):
            _scan_tile(rows[r0:r0 + r_step])
    return n_bad, n_nan, best_abs


def _host_spill_per_parent_finite_stats(values) -> np.ndarray:
    """Exact per-parent ``(3, n_parents)`` = ``[n_bad, n_nan, max_abs]`` on host (0 B GPU)."""
    from .v_q_g_flat import _valid_vq_gpu_stats

    gpu_stats = _valid_vq_gpu_stats(values)
    if gpu_stats is not None:
        return np.stack((
            gpu_stats["n_bad"],
            gpu_stats["n_nan"],
            gpu_stats["max_abs_fin"],
        ), axis=0)

    from common.collectives import _host_copy_workers, _host_pool_map, all_gather_processes, iter_q_spill_slots

    nq = int(values.shape[0])
    n_bad_loc = np.zeros((nq,), dtype=np.float64)
    n_nan_loc = np.zeros((nq,), dtype=np.float64)
    max_abs_loc = np.zeros((nq,), dtype=np.float64)
    n_workers = _host_copy_workers()
    for q, (slot,) in iter_q_spill_slots(values, flush_in=True, skip_missing=True):
        if not slot:
            continue
        q_tasks: list[np.ndarray] = []
        q_bytes = 0
        for buf in slot.values():
            arr = np.asarray(buf)
            if not arr.size:
                continue
            q_bytes += int(arr.nbytes)
            if n_workers > 1 and arr.nbytes >= (4 << 20):
                if arr.ndim >= 2 and arr.shape[0] == 1 and arr.shape[1] > 1:
                    n_rows = int(arr.shape[1])
                    step = (n_rows + min(n_workers, n_rows) - 1) // min(n_workers, n_rows)
                    for r0 in range(0, n_rows, step):
                        q_tasks.append(arr[:, r0:min(n_rows, r0 + step)])
                elif arr.ndim >= 1 and arr.shape[0] > 1:
                    n_rows = int(arr.shape[0])
                    step = (n_rows + min(n_workers, n_rows) - 1) // min(n_workers, n_rows)
                    for r0 in range(0, n_rows, step):
                        q_tasks.append(arr[r0:min(n_rows, r0 + step)])
                else:
                    q_tasks.append(arr)
            else:
                q_tasks.append(arr)
        eff_w = min(n_workers, len(q_tasks)) if (len(q_tasks) > 1 and n_workers > 1 and q_bytes >= (4 << 20)) else 1
        results = _host_pool_map(_finite_max_abs_slice, q_tasks, workers=eff_w)
        for nb_i, nn_i, m_val in results:
            n_bad_loc[q] += float(nb_i)
            n_nan_loc[q] += float(nn_i)
            if m_val > max_abs_loc[q]:
                max_abs_loc[q] = m_val

    gathered = np.asarray(
        all_gather_processes(np.stack((n_bad_loc, n_nan_loc, max_abs_loc), axis=0)),
        dtype=np.float64,
    )
    return np.stack((
        np.sum(gathered[:, 0, :], axis=0),
        np.sum(gathered[:, 1, :], axis=0),
        np.max(gathered[:, 2, :], axis=0),
    ), axis=0)


def _reciprocity_strip_stats(
    chunk_q: np.ndarray, chunk_n: np.ndarray | None, is_self: bool,
) -> tuple[float, float]:
    """Compute ``(dev_max, scale_max)`` on a <= 16 MiB host strip with zero full-shard temp."""
    if not chunk_q.size:
        return 0.0, 0.0
    tile_elems = max(1, (16 << 20) // max(1, int(chunk_q.dtype.itemsize)))
    best_dev = 0.0
    best_scale = 0.0
    q_flat = chunk_q.reshape(-1)
    n_flat = None if chunk_n is None else chunk_n.reshape(-1)
    n_tot = int(q_flat.size)
    is_c = np.iscomplexobj(chunk_q)
    for off in range(0, n_tot, tile_elems):
        sub_q = q_flat[off:off + tile_elems]
        s_val = float(np.max(np.abs(sub_q)))
        if s_val > best_scale:
            best_scale = s_val
        if is_self:
            if is_c:
                d_val = float(np.max(2.0 * np.abs(sub_q.imag)))
                if d_val > best_dev:
                    best_dev = d_val
        elif n_flat is not None:
            sub_n = n_flat[off:off + tile_elems]
            sn_val = float(np.max(np.abs(sub_n)))
            if sn_val > best_scale:
                best_scale = sn_val
            d_val = float(np.max(np.abs(sub_q - np.conj(sub_n))))
            if d_val > best_dev:
                best_dev = d_val
    return best_dev, best_scale


def _host_spill_whole_zone_reciprocity(values, kgrid) -> tuple[float, float]:
    """Exact full-BZ ``(max|V(q) - conj(V(-q))|, max|V(q)|)`` on ``QSpillBase`` (0 B GPU).

    Streams 16 MiB row strips across worker threads with 1-slot disk prefetch.
    """
    from common.collectives import _host_copy_workers, _host_pool_map, all_gather_processes, as_q_spill_view
    from symmetry_maps import q_negation_index

    v_view = as_q_spill_view(values)
    v_view.flush(agree=True)
    neg = np.asarray(q_negation_index(tuple(int(v) for v in kgrid)), dtype=np.int64)
    nq = int(v_view.shape[0])
    pair_qs = [q for q in range(nq) if q <= int(neg[q])]
    n_workers = _host_copy_workers()
    strip_bytes = 16 << 20
    dev_loc = 0.0
    scale_loc = 0.0
    read_err: OSError | None = None
    try:
        if pair_qs and v_view.slot_valid(pair_qs[0]):
            v_view.prefetch(pair_qs[0])
        for idx, q in enumerate(pair_qs):
            if not v_view.slot_valid(q):
                continue
            slot_q = v_view.get_slot_host(q, agree=False)
            qn = int(neg[q])
            is_self = (q == qn)
            if not is_self and v_view.slot_valid(qn):
                v_view.prefetch(qn)
                slot_n = v_view.get_slot_host(qn, agree=False)
            else:
                slot_n = None
            if idx + 1 < len(pair_qs) and v_view.slot_valid(pair_qs[idx + 1]):
                v_view.prefetch(pair_qs[idx + 1])
            q_tasks: list[tuple[np.ndarray, np.ndarray | None, bool]] = []
            q_bytes = 0
            for dev, buf_q in slot_q.items():
                arr_q = np.asarray(buf_q)
                if not arr_q.size:
                    continue
                q_bytes += int(arr_q.nbytes)
                arr_n = (
                    np.asarray(slot_n[dev])
                    if (not is_self and slot_n is not None and dev in slot_n)
                    else None
                )
                if arr_q.ndim >= 2 and arr_q.shape[0] == 1 and arr_q.shape[1] > 1:
                    n_rows = int(arr_q.shape[1])
                    step = max(1, strip_bytes // max(1, int(arr_q.nbytes) // n_rows))
                    for r0 in range(0, n_rows, step):
                        r1 = min(n_rows, r0 + step)
                        q_tasks.append((arr_q[:, r0:r1], None if arr_n is None else arr_n[:, r0:r1], is_self))
                elif arr_q.ndim >= 1 and arr_q.shape[0] > 1:
                    n_rows = int(arr_q.shape[0])
                    step = max(1, strip_bytes // max(1, int(arr_q.nbytes) // n_rows))
                    for r0 in range(0, n_rows, step):
                        r1 = min(n_rows, r0 + step)
                        q_tasks.append((arr_q[r0:r1], None if arr_n is None else arr_n[r0:r1], is_self))
                else:
                    q_tasks.append((arr_q, arr_n, is_self))
            eff_w = min(n_workers, len(q_tasks)) if (len(q_tasks) > 1 and n_workers > 1 and q_bytes >= (4 << 20)) else 1
            results = _host_pool_map(lambda t: _reciprocity_strip_stats(*t), q_tasks, workers=eff_w)
            for d_val, s_val in results:
                if d_val > dev_loc:
                    dev_loc = d_val
                if s_val > scale_loc:
                    scale_loc = s_val
    except OSError as exc:
        read_err = exc

    v_view.check_errors(agree=True, stage="gw_init_vcoul.reciprocity")
    if read_err is not None:
        raise read_err

    gathered = np.asarray(
        all_gather_processes(np.asarray([dev_loc, scale_loc], dtype=np.float64)),
        dtype=np.float64,
    )
    return (
        max((float(row[0]) for row in gathered), default=0.0),
        max((float(row[1]) for row in gathered), default=0.0),
    )


def _finalize_vq_views(
        G0_all, V_q_raw, head_channel, meta, photon_g0_vectors, print_fn,
        *, stage_plan: _stage_plan_mod.StagePlan | None = None):
    """Validate every canonical q row before restart I/O and wedge packing."""
    from common.collectives import (
        device_put_process_local_cached, gather_to_host as _gather_to_host,
    )
    from jax.sharding import NamedSharding, PartitionSpec as P
    G0_gathered = _gather_to_host(G0_all)
    G0 = G0_gathered
    while G0.ndim > 1:
        G0 = G0[0]
    log.debug(f"\n  V_q computed:")
    from symmetry_maps import QirrOperator
    log.debug(f"    Shape: {getattr(V_q_raw, 'shape', None)}")
    from common import sanity
    if isinstance(V_q_raw, QirrOperator):
        stats, pair, gamma, _vq0_trace, herm = _canonical_coulomb_stats(
            V_q_raw, tuple(meta.kgrid), return_gamma_checks=True,
            return_gamma=False, stage_plan=stage_plan)
    else:
        _v_raw_st = q_store.try_wrap_q_store(V_q_raw)
        if _v_raw_st is not None and not _v_raw_st.is_resident:
            mesh = _v_raw_st.sharding.mesh
            n_mu = int(_v_raw_st.shape[-1])
            v0 = _v_raw_st.get_device(0, 1, mesh_xy=mesh)
            try:
                q0_zero = device_put_process_local_cached(np.int32(0), NamedSharding(mesh, P()))
                g_scalars = np.asarray(jax.device_get(
                    _gamma_row_stats_program(mesh, n_mu, sanity.sanity_enabled(), False)(v0, q0_zero)
                ))
            finally:
                if isinstance(v0, jax.Array) and not v0.is_deleted():
                    v0.delete()
                del v0
            gamma = None
            _vq0_trace = float(g_scalars[0])
            herm = (float(g_scalars[1]), float(g_scalars[2]))
            if sanity.sanity_enabled():
                per_p = _host_spill_per_parent_finite_stats(V_q_raw)
                size = int(np.prod(_v_raw_st.shape))
                stats = (
                    int(np.sum(np.rint(per_p[0]).astype(np.int64))),
                    int(np.sum(np.rint(per_p[1]).astype(np.int64))),
                    float(np.max(per_p[2])) if per_p.shape[1] else 0.0,
                    size,
                )
                pair = _host_spill_whole_zone_reciprocity(V_q_raw, meta.kgrid)
            else:
                stats = (0, 0, 0.0, int(np.prod(_v_raw_st.shape)))
                pair = (0.0, 0.0)
        else:
            stats, pair, herm = None, None, None
            gamma, _vq0_trace = _gamma_row_and_trace(V_q_raw, 0)
    log.debug(f"    V_q=0 trace: {_vq0_trace:.4f}")
    if stats is None:
        sanity.check_finite("V_q", V_q_raw, print_fn=print_fn)
    else:
        sanity.report_finite_stats("V_q", stats, print_fn=print_fn)
    sanity.check_positive("V_q[q=0] trace", _vq0_trace, print_fn=print_fn)
    if herm is None:
        sanity.check_hermitian("V_q[q=0]", gamma, print_fn=print_fn)
    elif sanity.sanity_enabled():
        sanity.report_hermitian_residual("V_q[q=0]", *herm, print_fn=print_fn)
    if pair is not None:
        sanity.report_q_conjugate_residual("V_q[all q]", *pair, rtol=1e-5,
                                          print_fn=print_fn)
    elif not isinstance(V_q_raw, QirrOperator):
        sanity.check_q_conjugate_reciprocity(
            "V_q[all q]", V_q_raw, tuple(meta.kgrid), rtol=1e-5,
            print_fn=print_fn)
    sanity.check_finite("V_q G0 (ζ_μ(G=0) at q=0)", G0, print_fn=print_fn)
    return V_q_raw, G0, head_channel, photon_g0_vectors


def _gamma_trace_fn(mesh, n_mu: int):
    """Exact real trace of an ``(n_mu, n_mu)`` operator sharded on ``P('x', 'y')``."""
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    px, py = int(mesh.shape['x']), int(mesh.shape['y'])
    if n_mu % px == 0 and n_mu % py == 0:
        rx, ry = n_mu // px, n_mu // py

        def _trace_local(a):
            rows = jax.lax.axis_index('x') * rx + jnp.arange(rx)
            cols = jax.lax.axis_index('y') * ry + jnp.arange(ry)
            loc = jnp.sum(jnp.where(rows[:, None] == cols[None, :], a, 0))
            return ordered_psum(loc, ('x', 'y')).real

        return shard_map(_trace_local, mesh=mesh, in_specs=P('x', 'y'),
                         out_specs=P(), check_vma=False)
    return lambda a: ordered_sum(jnp.diagonal(a)).real


def _gamma_herm_fn(mesh):
    """Exact ``(max|g0 - g0^H|, max|g0|)`` on ``(n_mu, n_mu)`` at ``P('x', 'y')``.

    On a square mesh each rank transposes its own tile and swaps across the
    diagonal via ``to_transpose_partner`` (one ``ppermute`` of ``M`` bytes,
    O(1/P) per rank).  A bare ``g0 - jnp.conj(g0.T)`` let XLA GSPMD all-gather
    two full ``(N_mu, N_mu)`` copies (65 GB/rank on 192-atom MoS2).
    """
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import to_transpose_partner
    px, py = int(mesh.shape['x']), int(mesh.shape['y'])
    if px == py:
        def _herm_local(g0):
            g0_h = to_transpose_partner(jnp.conj(g0.T), px)
            dev = jnp.max(jnp.abs(g0 - g0_h)).astype(jnp.float64)
            scale = jnp.max(jnp.abs(g0)).astype(jnp.float64)
            return jax.lax.pmax(jnp.stack((dev, scale)), ('x', 'y'))

        return shard_map(_herm_local, mesh=mesh, in_specs=P('x', 'y'),
                         out_specs=P(), check_vma=False)
    spec = NamedSharding(mesh, P('x', 'y'))

    def _herm_rect(g0):
        g0_h = jax.lax.with_sharding_constraint(jnp.conj(g0.T), spec)
        return jnp.stack((
            jnp.max(jnp.abs(g0 - g0_h)).astype(jnp.float64),
            jnp.max(jnp.abs(g0)).astype(jnp.float64),
        ))

    return _herm_rect


@lru_cache(maxsize=8)
def _gamma_row_trace_program(mesh, n_mu: int):
    """Cached table-free Gamma row extract + real trace (~2 KB HLO, no unfold)."""
    gamma_trace = _gamma_trace_fn(mesh, int(n_mu))

    @jax.jit
    def gamma_stats(values, q0_idx):
        g0 = jax.lax.dynamic_index_in_dim(values, q0_idx, axis=0, keepdims=False)
        return jnp.asarray(gamma_trace(g0), jnp.float64), g0

    return gamma_stats


@lru_cache(maxsize=8)
def _gamma_row_stats_program(mesh, n_mu: int, check_herm: bool, return_gamma: bool):
    """Cached table-free Gamma row trace + optional Hermiticity (and optional g0 copy)."""
    gamma_trace = _gamma_trace_fn(mesh, int(n_mu))
    gamma_herm = _gamma_herm_fn(mesh) if check_herm else None

    @jax.jit
    def gamma_stats(values, q0_idx):
        g0 = jax.lax.dynamic_index_in_dim(values, q0_idx, axis=0, keepdims=False)
        trace = jnp.asarray([gamma_trace(g0)], jnp.float64)
        herm = gamma_herm(g0) if gamma_herm is not None else jnp.zeros(2, jnp.float64)
        scalars = jnp.concatenate((trace, herm))
        return (scalars, g0) if return_gamma else scalars

    return gamma_stats


@lru_cache(maxsize=8)
def _gamma_unfold_stats_program(key, mesh, check_herm: bool, return_gamma: bool):
    """Unfold ``q = 0`` once to compute Gamma trace + optional Hermiticity (and optional g0)."""
    template = key.rebuild(None)
    n_mu = int(template.sym_perm.shape[-1])
    gamma_trace = _gamma_trace_fn(mesh, n_mu)
    gamma_herm = _gamma_herm_fn(mesh) if check_herm else None

    @jax.jit
    def gamma_stats(values, q0_row):
        g0 = template.with_values(values).unfold(mesh, rows=q0_row)[0]
        trace = jnp.asarray([gamma_trace(g0)], jnp.float64)
        herm = gamma_herm(g0) if gamma_herm is not None else jnp.zeros(2, jnp.float64)
        scalars = jnp.concatenate((trace, herm))
        return (scalars, g0) if return_gamma else scalars

    return gamma_stats


@lru_cache(maxsize=8)
def _canonical_coulomb_stats_program(key, mesh, width, dtype, finite_check, pair_check):
    """Single-q ``lax.scan`` all-q finite + reciprocity program; O(M) temp, cached metadata only."""
    del width, dtype  # kept in cache key for caller compatibility; scan length is rows.shape[0]
    template = key.rebuild(None)
    gamma_trace = (None if (finite_check or pair_check)
                   else _gamma_trace_fn(mesh, int(template.sym_perm.shape[-1])))

    @jax.jit
    def stats(values, rows, negative, valid):
        op = template.with_values(values)

        def step(acc, item):
            q_i, neg_i, valid_i = item
            forward = op.unfold(mesh, rows=q_i[None])
            masked = jnp.where(valid_i, forward, 0)
            if finite_check:
                if jnp.iscomplexobj(masked):
                    re, im = jnp.real(masked), jnp.imag(masked)
                    fin = jnp.isfinite(re) & jnp.isfinite(im)
                    nan = jnp.isnan(re) | jnp.isnan(im)
                else:
                    fin = jnp.isfinite(masked)
                    nan = jnp.isnan(masked)
                mag = jnp.where(fin, jnp.abs(masked), 0.0)
                n_bad = jnp.sum(~fin).astype(jnp.float64)
                n_nan = jnp.sum(nan).astype(jnp.float64)
                max_abs = jnp.max(mag).astype(jnp.float64)
            else:
                n_bad = n_nan = jnp.float64(0.0)
                max_abs = (jnp.asarray(gamma_trace(forward[0]), jnp.float64)
                           if gamma_trace is not None else jnp.float64(0.0))
            if pair_check:
                def _unfold_neg(_):
                    reverse = op.unfold(mesh, rows=neg_i[None])
                    return jnp.max(jnp.abs(forward - jnp.conj(reverse))).astype(jnp.float64)

                def _self_or_skip(_):
                    self_diff = (2.0 * jnp.max(jnp.abs(jnp.imag(forward))).astype(jnp.float64)
                                 if jnp.iscomplexobj(forward) else jnp.float64(0.0))
                    return jnp.where(neg_i == q_i, self_diff, jnp.float64(0.0))

                # |V(q) - conj(V(-q))| is symmetric in (q, -q): unfold the partner only once
                # for q < neg[q], use 2*|Im(V(q))| for self-negative q == neg[q], and skip q > neg[q].
                pair_diff = jax.lax.cond(
                    valid_i & (q_i < neg_i), _unfold_neg, _self_or_skip, operand=None)
                pair_diff = jnp.where(valid_i, pair_diff, jnp.float64(0.0))
                pair_scale = jnp.where(
                    valid_i, jnp.max(jnp.abs(forward)).astype(jnp.float64), jnp.float64(0.0))
            else:
                pair_diff = pair_scale = jnp.float64(0.0)
            new_acc = jnp.stack((
                acc[0] + n_bad,
                acc[1] + n_nan,
                jnp.maximum(acc[2], max_abs),
                jnp.maximum(acc[3], pair_diff),
                jnp.maximum(acc[4], pair_scale),
            ))
            return new_acc, None

        totals, _ = jax.lax.scan(
            step, jnp.zeros(5, jnp.float64), (rows, negative, valid), unroll=1)
        return totals

    return stats


@lru_cache(maxsize=8)
def _parent_finite_stats_program(mesh):
    """Per-parent ``(n_bad, n_nan, max_abs)`` on ``P(None, 'x', 'y')`` (O(1) temp, zero unfold)."""
    from jax import shard_map
    from jax.sharding import PartitionSpec as P

    def _local(v):
        if jnp.iscomplexobj(v):
            re, im = jnp.real(v), jnp.imag(v)
            fin = jnp.isfinite(re) & jnp.isfinite(im)
            nan = jnp.isnan(re) | jnp.isnan(im)
        else:
            fin = jnp.isfinite(v)
            nan = jnp.isnan(v)
        mag = jnp.where(fin, jnp.abs(v), 0.0)
        n_bad_p = jax.lax.psum(
            jnp.sum(~fin, axis=(1, 2)).astype(jnp.float64), ("x", "y"))  # exact-reduce: exact integer count in float64
        n_nan_p = jax.lax.psum(
            jnp.sum(nan, axis=(1, 2)).astype(jnp.float64), ("x", "y"))  # exact-reduce: exact integer count in float64
        max_abs_p = jax.lax.pmax(
            jnp.max(mag, axis=(1, 2)).astype(jnp.float64), ("x", "y"))
        return jnp.stack((n_bad_p, n_nan_p, max_abs_p), axis=0)

    return jax.jit(shard_map(
        _local, mesh=mesh, in_specs=P(None, "x", "y"),
        out_specs=P(), check_vma=False))


def _canonical_coulomb_full_floor_bytes(
    n_full: int, n_mu: int, dtype, ranks: int, *, reciprocity: bool,
) -> int:
    """Zero-compile analytic lower bound on ``_canonical_coulomb_stats_program`` per-rank bytes."""
    m_bytes = (int(n_mu) * int(n_mu) * int(np.dtype(dtype).itemsize)) // max(1, int(ranks))
    if int(n_full) > 1:
        return 2 * m_bytes if reciprocity else m_bytes
    return m_bytes if reciprocity else 0


def _canonical_coulomb_stats(
    operator,
    kgrid,
    *,
    reciprocity=True,
    return_gamma_checks=False,
    return_gamma=True,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
):
    """Exact full-zone finite/reciprocity/Gamma totals in O(M) per-rank temporary memory.

    The canonical parents remain ``V_qirr(mu_X,nu_Y)``. Gamma trace and
    Hermiticity run ONCE on ``q = 0`` (directly on ``values[irr_idx[0]]`` when
    ``sym_idx[0] == 0``, else one single-row unfold) with a square-mesh
    diagonal ``ppermute`` instead of a replicated transpose. Full-zone finite
    and ``q <-> -q`` reciprocity checks run in one ``lax.scan`` at width 1,
    skipping the second unfold for self-negative ``q == -q`` and ``q > -q``.
    """
    with timing.section("coulomb.validate"):
        from symmetry_maps import QirrTables, QirrOperator, q_negation_index
        from common.collectives import (
            device_put_process_local, device_put_process_local_cached,
        )
        from jax.sharding import NamedSharding, PartitionSpec as P
        from lxkit import memory
        from runtime.aot_memory import compiled_new_bytes
        from common import sanity
        values = operator.values
        v_store = q_store.wrap_q_store(values, mesh_xy=getattr(getattr(values, "sharding", None), "mesh", None))
        v_is_spill = not v_store.is_resident
        mesh = v_store.sharding.mesh
        if (operator.n_full != int(np.prod(kgrid)) or len(v_store.shape) != 3
                or v_store.shape[-2] != v_store.shape[-1]):
            raise ValueError("GATE bare_coulomb_q_identity: wrong full q or matrix extent")
        auth_val = (
            jax.ShapeDtypeStruct(v_store.shape, v_store.dtype, sharding=v_store.sharding)
            if v_is_spill else values
        )
        authenticated = QirrOperator.from_tables(auth_val, QirrTables(
            operator.irr_idx, operator.sym_idx, operator.q_irr_frac,
            operator.sym_perm, operator.L_table, operator.n_sym_spatial))
        if not operator.same_wedge(authenticated):
            raise ValueError("GATE bare_coulomb_q_identity: invalid representative rows")
        checks = sanity.sanity_enabled()
        n_mu = int(v_store.shape[-1])
        size = operator.n_full * n_mu * n_mu
        replicated = NamedSharding(mesh, P())
        q0_is_id = int(operator.sym_idx[0]) == 0
        if v_is_spill:
            # 1-q QStore validation: <= 1*M GPU peak for Gamma trace/Hermiticity
            # and zero GPU memory for all-parent finite checks (<= 2*M under strict).
            from symmetry_maps import unfold_isdf_operator as _unfold_op
            p0 = int(operator.irr_idx[0])
            v_p0 = v_store.get_device(p0, p0 + 1, mesh_xy=mesh)
            q0_row_dev = v_p0
            try:
                if not q0_is_id:
                    q0_row_dev = _unfold_op(
                        v_p0,
                        irr_idx=np.asarray([0], dtype=np.int32),
                        sym_idx=np.asarray([int(operator.sym_idx[0])], dtype=np.int32),
                        sym_perm=operator.sym_perm,
                        L_table=operator.L_table,
                        q_irr_frac=np.asarray(operator.q_irr_frac, dtype=np.float64)[p0:p0 + 1],
                        mesh_xy=mesh,
                        n_sym_spatial=int(operator.n_sym_spatial),
                        trs_rule=operator.trs_rule,
                    )
                q0_zero = device_put_process_local_cached(np.int32(0), replicated)
                raw_g = _gamma_row_stats_program(
                    mesh, n_mu, bool(checks), bool(return_gamma)
                )(q0_row_dev, q0_zero)
                if return_gamma:
                    g_scalars_dev, gamma = raw_g
                else:
                    g_scalars_dev, gamma = raw_g, None
                g_scalars = np.asarray(jax.device_get(g_scalars_dev))
            finally:
                if q0_row_dev is not v_p0 and isinstance(q0_row_dev, jax.Array) and not q0_row_dev.is_deleted():
                    q0_row_dev.delete()
                if isinstance(v_p0, jax.Array) and not v_p0.is_deleted():
                    v_p0.delete()
                del q0_row_dev, v_p0
            vq0_trace = float(g_scalars[0])
            herm = (float(g_scalars[1]), float(g_scalars[2]))
            if not checks:
                log.debug(
                    f"  canonical Coulomb validation: route=gamma_only_host_spill "
                    f"(sanity off, n_parents={v_store.n_q}, n_full={int(operator.n_full)})",
                    extra=record(
                        "coulomb.validate", route="gamma_only",
                        n_parents=v_store.n_q, n_full=int(operator.n_full),
                        reciprocity=bool(reciprocity), reciprocity_checked=False,
                    ),
                )
                out = ((0, 0, 0.0, size), (0.0, 0.0), gamma)
                return (*out, vq0_trace, (0.0, 0.0)) if return_gamma_checks else out

            per_parent = _host_spill_per_parent_finite_stats(values)
            mult = np.bincount(
                np.asarray(operator.irr_idx, dtype=np.int64),
                minlength=v_store.n_q,
            )
            used = mult > 0
            n_bad = int(np.sum(mult * np.rint(per_parent[0]).astype(np.int64)))
            n_nan = int(np.sum(mult * np.rint(per_parent[1]).astype(np.int64)))
            max_abs = float(np.max(per_parent[2][used])) if np.any(used) else 0.0
            stats = (n_bad, n_nan, max_abs, size)
            if not (sanity.sanity_strict() and reciprocity):
                log.debug(
                    f"  canonical Coulomb validation: route=parents_host_spill ({v_store.n_q} wedge "
                    f"parents, n_full={int(operator.n_full)}, reciprocity_checked=False)",
                    extra=record(
                        "coulomb.validate", route="parents",
                        n_parents=v_store.n_q, n_full=int(operator.n_full),
                        reciprocity=bool(reciprocity), reciprocity_checked=False,
                    ),
                )
                if reciprocity:
                    from common.log import message as _log_msg
                    log.warning(
                        "  canonical Coulomb all-q validation: skipped full-BZ q <-> -q reciprocity "
                        "for host-staged V_q (checked wedge parents finite + q=0 trace/Hermiticity; "
                        "set LORRAX_SANITY=strict to force 1-q full-BZ unfold)",
                        extra=_log_msg(
                            "coulomb_reciprocity_skipped",
                            kind="NOTE",
                            lines=("checked wedge parents finite + q=0 trace/Hermiticity; "
                                   "set LORRAX_SANITY=strict to force 1-q full-BZ unfold",),
                        ),
                    )
                    pair = None
                else:
                    pair = (0.0, 0.0)
                out = (stats, pair, gamma)
                return (*out, vq0_trace, herm) if return_gamma_checks else out

            # Strict mode: stream 1-q pair reciprocity at <= 2*M GPU peak (zero monolithic restore).
            negative = np.asarray(q_negation_index(kgrid), np.int64)
            sym_perm_arr = np.asarray(operator.sym_perm)
            L_tbl_arr = np.asarray(operator.L_table)
            q_frac_arr = np.asarray(operator.q_irr_frac, dtype=np.float64)
            id_perm = np.arange(n_mu)
            id_sym0 = np.array_equal(sym_perm_arr[0], id_perm) and not np.any(L_tbl_arr[0])

            def _unfold_one(q_idx_full: int):
                p_i = int(operator.irr_idx[q_idx_full])
                sym_i = int(operator.sym_idx[q_idx_full])
                vp = v_store.get_device(p_i, p_i + 1, mesh_xy=mesh)
                if sym_i == 0 and id_sym0:
                    return vp
                out = None
                try:
                    out = _unfold_op(
                        vp,
                        irr_idx=np.asarray([0], dtype=np.int32),
                        sym_idx=np.asarray([sym_i], dtype=np.int32),
                        sym_perm=sym_perm_arr,
                        L_table=L_tbl_arr,
                        q_irr_frac=q_frac_arr[p_i:p_i + 1],
                        mesh_xy=mesh,
                        n_sym_spatial=int(operator.n_sym_spatial),
                        trs_rule=operator.trs_rule,
                    )
                    return out
                finally:
                    if isinstance(vp, jax.Array) and out is not vp and not vp.is_deleted():
                        vp.delete()
                    del vp

            pair_diff = 0.0
            pair_scale = max_abs
            pairs = [
                (q_i, int(negative[q_i]))
                for q_i in range(int(operator.n_full))
                if q_i <= int(negative[q_i])
            ]
            if pairs:
                v_store.prefetch(int(operator.irr_idx[pairs[0][0]]))
            for idx, (q_i, neg_i) in enumerate(pairs):
                fwd = _unfold_one(q_i)
                if q_i != neg_i:
                    v_store.prefetch(int(operator.irr_idx[neg_i]))
                rev = None
                try:
                    if q_i == neg_i:
                        if idx + 1 < len(pairs):
                            v_store.prefetch(int(operator.irr_idx[pairs[idx + 1][0]]))
                        if jnp.iscomplexobj(fwd):
                            d_val = float(np.asarray(jax.device_get(2.0 * jnp.max(jnp.abs(jnp.imag(fwd))))))
                            if d_val > pair_diff:
                                pair_diff = d_val
                    else:
                        rev = _unfold_one(neg_i)
                        if idx + 1 < len(pairs):
                            v_store.prefetch(int(operator.irr_idx[pairs[idx + 1][0]]))
                        d_val = float(np.asarray(jax.device_get(jnp.max(jnp.abs(fwd - jnp.conj(rev))))))
                        if d_val > pair_diff:
                            pair_diff = d_val
                finally:
                    if rev is not None and isinstance(rev, jax.Array) and not rev.is_deleted():
                        rev.delete()
                    if isinstance(fwd, jax.Array) and not fwd.is_deleted():
                        fwd.delete()
                    del fwd, rev
            out = (stats, (pair_diff, pair_scale), gamma)
            return (*out, vq0_trace, herm) if return_gamma_checks else out
        if not checks:
            if q0_is_id and return_gamma:
                gamma, vq0_trace = _gamma_row_and_trace(values, int(operator.irr_idx[0]))
            elif q0_is_id:
                q0_idx = device_put_process_local_cached(np.int32(operator.irr_idx[0]), replicated)
                res = np.asarray(jax.device_get(
                    _gamma_row_stats_program(mesh, n_mu, False, False)(values, q0_idx)))
                gamma, vq0_trace = None, float(res[0])
            else:
                q0_row = device_put_process_local_cached(np.asarray([0], np.int32), replicated)
                raw = _gamma_unfold_stats_program(
                    operator.wedge_key(), mesh, False, bool(return_gamma))(values, q0_row)
                if return_gamma:
                    res_dev, gamma = raw
                else:
                    res_dev, gamma = raw, None
                vq0_trace = float(np.asarray(jax.device_get(res_dev))[0])
            log.debug(
                f"  canonical Coulomb validation: route=gamma_only "
                f"(sanity off, n_parents={int(values.shape[0])}, n_full={int(operator.n_full)})",
                extra=record(
                    "coulomb.validate", route="gamma_only",
                    n_parents=int(values.shape[0]), n_full=int(operator.n_full),
                    reciprocity=bool(reciprocity), reciprocity_checked=False,
                ),
            )
            out = ((0, 0, 0.0, size), (0.0, 0.0), gamma)
            return (*out, vq0_trace, (0.0, 0.0)) if return_gamma_checks else out

        # Gamma trace + Hermiticity ONCE on q = 0 (O(M) diagonal ppermute, no all-gather).
        if q0_is_id:
            q0_idx = device_put_process_local_cached(np.int32(operator.irr_idx[0]), replicated)
            raw_g = _gamma_row_stats_program(
                mesh, n_mu, True, bool(return_gamma))(values, q0_idx)
        else:
            q0_row = device_put_process_local_cached(np.asarray([0], np.int32), replicated)
            raw_g = _gamma_unfold_stats_program(
                operator.wedge_key(), mesh, True, bool(return_gamma))(values, q0_row)
        if return_gamma:
            g_scalars_dev, gamma = raw_g
        else:
            g_scalars_dev, gamma = raw_g, None
        g_scalars = np.asarray(jax.device_get(g_scalars_dev))
        vq0_trace = float(g_scalars[0])
        herm = (float(g_scalars[1]), float(g_scalars[2]))

        # Full all-q finite + reciprocity in ONE width-1 lax.scan (O(M) temp), with
        # a zero-unfold per-parent fallback when room is tight (disabled under strict).
        from runtime.aot_memory import ModuleDoesNotFit, agreed_chunks

        def _is_fit_failure(exc: Exception) -> bool:
            return isinstance(exc, ModuleDoesNotFit) or (
                isinstance(exc, RuntimeError) and "RESOURCE_EXHAUSTED" in str(exc)
            )

        full_state: dict = {}
        parent_state: dict = {}

        def _price_full():
            compiled = None
            args_d = None
            fail_exc = None
            try:
                negative = np.asarray(q_negation_index(kgrid), np.int32)
                rows_d = device_put_process_local(np.arange(operator.n_full, dtype=np.int32), replicated)
                neg_d = device_put_process_local(negative, replicated)
                valid_d = device_put_process_local(np.ones(operator.n_full, dtype=bool), replicated)
                program = _canonical_coulomb_stats_program(
                    operator.wedge_key(), mesh, operator.n_full, str(values.dtype), True,
                    bool(reciprocity))
                compiled = program.lower(values, rows_d, neg_d, valid_d).compile()
                args_d = (rows_d, neg_d, valid_d)
            except Exception as exc:
                if not _is_fit_failure(exc):
                    raise
                fail_exc = exc
            ok, neg_need = agreed_chunks(
                0 if fail_exc is not None else 1,
                0 if fail_exc is not None else -compiled_new_bytes(compiled),
            )
            if ok == 0:
                raise (
                    fail_exc if fail_exc is not None
                    else ModuleDoesNotFit("peer rank refused canonical Coulomb full-BZ validation")
                )
            full_state["compiled"] = compiled
            full_state["args"] = args_d
            return memory.priced(0, "canonical Coulomb all-q validation",
                                 spread=(-neg_need) * int(mesh.size), ranks=int(mesh.size))

        def _price_parents():
            compiled = None
            fail_exc = None
            try:
                compiled = _parent_finite_stats_program(mesh).lower(values).compile()
            except Exception as exc:
                if not _is_fit_failure(exc):
                    raise
                fail_exc = exc
            ok, neg_need = agreed_chunks(
                0 if fail_exc is not None else 1,
                0 if fail_exc is not None else -compiled_new_bytes(compiled),
            )
            if ok == 0:
                raise (
                    fail_exc if fail_exc is not None
                    else ModuleDoesNotFit("peer rank refused canonical Coulomb parent validation")
                )
            parent_state["compiled"] = compiled
            return memory.priced(0, "canonical Coulomb parent finite validation",
                                 spread=(-neg_need) * int(mesh.size), ranks=int(mesh.size))

        routes = [(1, _price_full)]
        if not sanity.sanity_strict():
            routes.append(("parents", _price_parents))
        admit_room, _ = _stage_plan_mod.resolve_room(
            "gw_init.coulomb_validate", mesh_xy=mesh, stage_plan=stage_plan, room_bytes=room_bytes,
        )
        if (
            len(routes) > 1
            and _canonical_coulomb_full_floor_bytes(
                int(operator.n_full), n_mu, values.dtype, int(mesh.size),
                reciprocity=bool(reciprocity),
            ) > int(admit_room)
        ):
            routes = [("parents", _price_parents)]
        route = memory.admit(
            "canonical Coulomb all-q validation",
            routes,
            admit_room,
        )
        if route == "parents":
            full_state.clear()
            compiled_p = parent_state.pop("compiled")
            per_parent = np.asarray(jax.device_get(compiled_p(values)), dtype=np.float64)
            mult = np.bincount(
                np.asarray(operator.irr_idx, dtype=np.int64),
                minlength=int(values.shape[0]),
            )
            used = mult > 0
            n_bad = int(np.sum(mult * np.rint(per_parent[0]).astype(np.int64)))
            n_nan = int(np.sum(mult * np.rint(per_parent[1]).astype(np.int64)))
            max_abs = float(np.max(per_parent[2][used])) if np.any(used) else 0.0
            stats = (n_bad, n_nan, max_abs, size)
            log.debug(
                f"  canonical Coulomb validation: route=parents ({int(values.shape[0])} wedge "
                f"parents, n_full={int(operator.n_full)}, reciprocity_checked=False)",
                extra=record(
                    "coulomb.validate", route="parents",
                    n_parents=int(values.shape[0]), n_full=int(operator.n_full),
                    reciprocity=bool(reciprocity), reciprocity_checked=False,
                ),
            )
            if reciprocity:
                from common.log import message as _log_msg
                log.warning(
                    "  canonical Coulomb all-q validation: skipped full-BZ q <-> -q reciprocity "
                    "to fit device room (checked wedge parents finite + q=0 trace/Hermiticity; "
                    "set LORRAX_SANITY=strict to force full-BZ unfold)",
                    extra=_log_msg(
                        "coulomb_reciprocity_skipped",
                        kind="NOTE",
                        lines=("checked wedge parents finite + q=0 trace/Hermiticity; "
                               "set LORRAX_SANITY=strict to force full-BZ unfold",),
                    ),
                )
                pair = None
            else:
                pair = (0.0, 0.0)
            out = (stats, pair, gamma)
            return (*out, vq0_trace, herm) if return_gamma_checks else out

        parent_state.clear()
        compiled = full_state["compiled"]
        rows_d, neg_d, valid_d = full_state["args"]
        full_state.clear()
        numbers = np.asarray(jax.device_get(compiled(values, rows_d, neg_d, valid_d)))
        log.debug(
            f"  canonical Coulomb validation: route=full ({int(operator.n_full)} full-BZ q, "
            f"n_parents={int(values.shape[0])}, reciprocity={bool(reciprocity)})",
            extra=record(
                "coulomb.validate", route="full",
                n_parents=int(values.shape[0]), n_full=int(operator.n_full),
                reciprocity=bool(reciprocity), reciprocity_checked=bool(reciprocity),
            ),
        )
        out = ((int(numbers[0]), int(numbers[1]), float(numbers[2]), size),
               (float(numbers[3]), float(numbers[4])), gamma)
        return (*out, vq0_trace, herm) if return_gamma_checks else out


def _fsync_path(path) -> None:
	"""Flush one written file path without stalling every filesystem on the node."""
	if not path or not isinstance(path, (str, os.PathLike)):
		return
	try:
		fd = os.open(os.fspath(path), os.O_RDONLY)
	except OSError:
		return
	try:
		os.fsync(fd)
	except OSError:
		pass
	finally:
		os.close(fd)


def _flush_zeta_files_if_disk(zeta_h5_path, cfg, *, mesh=None) -> None:
	"""Flush disk-backed zeta files with targeted fsync; skip for in-memory fits."""
	from file_io.commit_state import rank0_read_payload
	# Pure in-memory ZetaG (scalar route G) or in-memory BispinorFitV: no files written to disk.
	is_in_memory_scalar = hasattr(zeta_h5_path, 'contract_v') and not cfg.bispinor
	is_in_memory_bispinor = (
		getattr(zeta_h5_path, 'tt', None) is not None
		and getattr(zeta_h5_path, 'cc', None) is not None
	)
	if is_in_memory_scalar or is_in_memory_bispinor:
		return
	base_path = getattr(zeta_h5_path, 'path', zeta_h5_path)
	if not isinstance(base_path, (str, os.PathLike)):
		return
	def _discover_disk_zeta_paths():
		found = []
		if os.path.exists(base_path):
			found.append(os.fspath(base_path))
		if cfg.bispinor:
			from file_io.paths import resolve_zeta_path
			zeta_dir = os.path.dirname(os.fspath(base_path))
			for mu_L in (1, 2, 3):
				p = resolve_zeta_path(zeta_dir, mu_l=mu_L, for_write=False)
				if os.path.exists(p):
					found.append(p)
		return found
	paths = rank0_read_payload(
		base_path, stage="zeta_flush.exists",
		read=_discover_disk_zeta_paths, mesh=mesh)
	if not paths:
		return
	from common.collectives import rank0_transaction

	def _fsync_all():
		for p in paths:
			_fsync_path(p)

	rank0_transaction(base_path, stage="zeta_flush", write=_fsync_all)


def compute_V_q(zeta_h5_path, wfn, meta, mesh_xy, cfg, mem_est=None, print_fn=print, bgw_v_grid_fn=None, sym=None, centroid_indices=None, *, write_v_file=True, return_host_spill: bool = False, return_v_scr: bool = False, extra_out: dict | None = None, stage_plan: _stage_plan_mod.StagePlan | None = None):
	"""Produce bare Coulomb (and optional split ``V_q_scr``) and head views; see docs/theory/bispinor-gw.md#dyson."""
	photon_g0_vectors = None

	_flush_zeta_files_if_disk(zeta_h5_path, cfg, mesh=mesh_xy)
	(bvec, vcoul_cutoff_ry) = _vcoul_geometry_and_budget(
	    cfg, mem_est, print_fn, wfn)
	(zeta_dir, zeta_T_paths, bispinor_ready) = _vcoul_transverse_inputs(
	    cfg, zeta_h5_path, mesh=mesh_xy)
	if bispinor_ready:
	    if hasattr(zeta_h5_path, 'contract_v'):
	        # The four-current tiles read the charge ζ file the fit wrote.
	        zeta_h5_path.close()
	        zeta_h5_path = zeta_h5_path.path
	    (V_q_raw, V_q_scr_raw, G0_all, head_channel, photon_g0_vectors) = _compute_photon_vq(
	        bvec, centroid_indices, cfg, mesh_xy, meta, print_fn, sym, vcoul_cutoff_ry, wfn,
	        zeta_T_paths, zeta_dir, zeta_h5_path, write_v_file=write_v_file,
	        extra_out=extra_out)
	else:
	    (V_q_raw, V_q_scr_raw, G0_all, head_channel) = _compute_scalar_vq(
	        bgw_v_grid_fn, bvec, centroid_indices, cfg, mesh_xy, meta, print_fn, sym,
	        vcoul_cutoff_ry, wfn, zeta_h5_path, write_v_file=write_v_file,
	        return_host_spill=bool(return_host_spill),
	        extra_out=extra_out,
	        stage_plan=stage_plan)
	V_q_fin, G0_fin, hc_fin, pg0_fin = _finalize_vq_views(
	    G0_all, V_q_raw, head_channel, meta, photon_g0_vectors, print_fn,
	    stage_plan=stage_plan)
	if return_v_scr:
	    return V_q_fin, (V_q_fin if V_q_scr_raw is V_q_raw else V_q_scr_raw), G0_fin, hc_fin, pg0_fin
	return V_q_fin, G0_fin, hc_fin, pg0_fin
