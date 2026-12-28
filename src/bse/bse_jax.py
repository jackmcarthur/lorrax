"""BSE JAX entry points and CLI wrappers."""
from __future__ import annotations

import os
import time

from runtime import debug_print, initialize_communicator_stack

import common.timing as timing
from common.log import get_logger, record
from common.units import RYD_TO_EV
from runtime.run_session import RunSession

from .bse_deck import (DeckError, Key, check_dipole_operator, check_fine_grid_keys, deck_params,
                       eqp_file, key_of, note_extended_kernel, omega_count,
                       read_settings, refuse_retired_keys, refuse_retired_solver,
                       spin_kernel)

log = get_logger(__name__)

from typing import TYPE_CHECKING

RUNTIME = None
_DEPS_LOADED = False
_DEFERRED_EXPORTS = frozenset({
    "jax", "DEFAULT_MODE", "DEGENERACY_TOL_RY", "MODES",
    "ScientificProductionReport", "kv_block_lines", "manual_stage", "stage_row",
    "emit_file_written", "emit_milestone", "Setting", "policy",
    "bgw_spin_kernel", "create_mesh_2d", "create_mesh_xy_from_flags",
    "_find_restart_file",
    "bse_method_rows", "bse_results_lines", "deck_flag_rows",
    "emit_bse_htransform_card", "spectrum_rows", "window_direct_gap",
})

if TYPE_CHECKING:
    from typing import Any
    _LAZY: Any = None
    jax = DEFAULT_MODE = DEGENERACY_TOL_RY = MODES = _LAZY
    ScientificProductionReport = kv_block_lines = manual_stage = stage_row = _LAZY
    emit_file_written = emit_milestone = Setting = policy = _LAZY
    bgw_spin_kernel = create_mesh_2d = create_mesh_xy_from_flags = _LAZY
    _find_restart_file = write_eigenvectors_stream = _LAZY
    bse_method_rows = bse_results_lines = deck_flag_rows = _LAZY
    emit_bse_htransform_card = spectrum_rows = window_direct_gap = _LAZY


def _load_deps():
    global _DEPS_LOADED
    if _DEPS_LOADED:
        return
    import jax
    from common.band_degeneracy import DEFAULT_MODE, DEGENERACY_TOL_RY, MODES
    from common.preprocessing_output import (ScientificProductionReport,
                                             kv_block_lines, manual_stage,
                                             stage_row)
    from common.production_report import emit_file_written, emit_milestone
    from common.report_blocks import Setting
    from common.scientific_output import policy
    from .bse_preconditioner import bgw_spin_kernel
    from .bse_ring_comm import create_mesh_2d, create_mesh_xy_from_flags
    from .bse_deck import find_restart_file as _find_restart_file
    from .report_lines import (bse_method_rows, bse_results_lines, deck_flag_rows,
                               emit_bse_htransform_card, spectrum_rows,
                               window_direct_gap)

    _ns = locals()
    for _k in _DEFERRED_EXPORTS:
        globals().setdefault(_k, _ns[_k])
    _DEPS_LOADED = True


def _ensure_runtime():
    global RUNTIME
    if RUNTIME is None:
        RUNTIME = initialize_communicator_stack(print_fn=debug_print)
    _load_deps()
    return RUNTIME


def _resolve_mesh(px, py):
    _ensure_runtime()
    return create_mesh_xy_from_flags(px, py)


def __getattr__(name: str):
    if name == "BSE_KEYS":
        return _bse_keys()
    if name == "write_eigenvectors_stream":
        from .bse_io import write_eigenvectors_stream as _fn
        globals()[name] = _fn
        return _fn
    if name in _DEFERRED_EXPORTS:
        _load_deps()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

#: The report's major-stage table: hierarchical ``(label, parent, children)`` or flat.
_LOAD_CHILDREN = (
    ("restart I/O", "bse.load.restart_io"),
    ("static W(0) build", "bse.load.static_w_build"),
    ("fine-grid densify", "bse.load.densify"),
)
_SOLVE_CHILDREN = (
    ("matvec build", "bse.solve.matvec_build"),
    ("W_q -> W_R IFFT", "bse.solve.W_ifft"),
    ("exact diagonal", "bse.solve.exact_diag"),
    ("Davidson iterate", "bse.solve.iterate"),
)
_STAGES = (
    ("read inputs & assemble matvec", "bse.load", _LOAD_CHILDREN),
    ("Davidson diagonalization", "bse.eigensolve", _SOLVE_CHILDREN),
    ("exciton dipoles", "bse.exciton_dipoles"),
    ("eigenvector write", "bse.write_eigenvectors"),
    ("eigenvalues & spectra write", "bse.write_roots", "bse.write_spectra"),
    ("Haydock absorption", "bse.haydock"),
)


def _read_deck_params_or_empty(
    input_file: str, *, where: str, strict_existing: bool = False,
) -> dict:
    """Read deck parameters via ``deck_params`` without swallowing parse/gate errors."""
    try:
        params, _ = deck_params(input_file)
        return params
    except (DeckError, ValueError):
        raise
    except Exception as exc:  # noqa: BLE001
        if "GATE " in str(exc):
            raise
        if strict_existing and input_file and os.path.exists(str(input_file)):
            raise
        log.warning(
            "  [%s] could not read deck %s (%s); using empty deck defaults.",
            where, input_file, exc,
        )
        return {}


def _bse_stages(args, *, has_kgrid_fine: bool | None = None):
    """Stage labels for the TIMING table matching the actual BSE run path."""
    if has_kgrid_fine is None:
        _dk_params = _read_deck_params_or_empty(args.input, where="_bse_stages")
        has_kgrid_fine = bool(_dk_params.get("kgrid_fine"))
    load_lbl = ("inputs, H-transform & matvec" if has_kgrid_fine
                else "read inputs & assemble matvec")
    solve_lbl = (
        "Davidson diagonalization" if getattr(args, "tda", True) else
        "structure-preserving Davidson"
        if getattr(args, "full_bse_solver", "davidson") == "davidson"
        else "dense BSE diagonalization"
    )
    return (
        (load_lbl, "bse.load", _LOAD_CHILDREN),
        (solve_lbl, "bse.eigensolve", _SOLVE_CHILDREN),
        ("exciton dipoles", "bse.exciton_dipoles"),
        ("eigenvector write", "bse.write_eigenvectors"),
        ("eigenvalues & spectra write", "bse.write_roots", "bse.write_spectra"),
        ("Haydock absorption", "bse.haydock"),
    )


def _host_replica(array):
    """A replicated or process-local energy table as a host array, read from
    this process's own buffer (no collective); ``None`` for a sharded one."""
    _load_deps()
    import numpy as np
    try:
        if getattr(array, "is_fully_addressable", True):
            return np.asarray(jax.device_get(array))
        if array.sharding.is_fully_replicated:
            return np.asarray(array.addressable_data(0))
    except Exception:                                    # noqa: BLE001 — report only
        return None
    return None


#: Default lower floor (eV) and grid spacing (eV) when ``omega_range_ev`` is auto-sized.
_AUTO_OMEGA_MIN_UPPER_EV = 15.0
_AUTO_OMEGA_DEFAULT_STEP_EV = 0.01


def _window_max_transition_ev(data, n_val: int, n_cond: int) -> float | None:
    """Maximum independent-particle transition ``max(E_c - E_v)`` (eV) from replicated tables."""
    import numpy as np
    eps_v, eps_c = _host_replica(data["eps_v"]), _host_replica(data["eps_c"])
    if eps_v is None or eps_c is None:
        return None
    ev = np.asarray(eps_v[:, :int(n_val)], dtype=np.float64).real
    ec = np.asarray(eps_c[:, :int(n_cond)], dtype=np.float64).real
    if ev.size == 0 or ec.size == 0:
        return None
    de_max_ry = float(np.max(np.max(ec, axis=1) - np.min(ev, axis=1)))
    return de_max_ry * RYD_TO_EV if np.isfinite(de_max_ry) else None


def auto_omega_max_ev(
    energies_ev,
    *,
    broadening_ev: float = 0.1,
    ip_transitions_ev=None,
    omega_min_ev: float = 0.0,
    min_upper_ev: float = _AUTO_OMEGA_MIN_UPPER_EV,
) -> float:
    """Auto-size the absorption upper energy bound (eV) when ``omega_range_ev`` is omitted.

    Covers all solved exciton eigenvalues (and independent-particle transitions when
    available) plus comfortable broadening padding ``max(2.0, 8 * broadening_ev)``,
    floored at ``max(min_upper_ev, omega_min_ev + 1.0)`` and rounded up neatly to
    whole eV so wide-gap insulators (LiF, MgO, hBN) are never truncated at 15 eV.
    """
    import math
    import numpy as np

    peaks: list[float] = []
    for arr in (energies_ev, ip_transitions_ev):
        if arr is None:
            continue
        vals = np.asarray(arr, dtype=np.float64).reshape(-1)
        finite = vals[np.isfinite(vals)]
        if finite.size:
            peaks.append(float(np.max(finite)))
    peak_ev = max(peaks) if peaks else 0.0
    pad_ev = max(2.0, 8.0 * max(0.0, float(broadening_ev)))
    raw_hi = max(float(min_upper_ev), float(omega_min_ev) + 1.0, peak_ev + pad_ev)
    return float(math.ceil(raw_hi - 1e-9))


def _resolve_auto_omega(
    energies_ev,
    *,
    spectrum: dict | None = None,
    haydock: dict | None = None,
    ip_transitions_ev=None,
) -> tuple[dict | None, dict | None]:
    """Resolve auto-sized omega grids for ``spectrum`` / ``haydock`` while honoring explicit ranges verbatim."""
    if haydock is not None and haydock.get("omega_max_auto"):
        haydock = dict(haydock)
        h_min = float(haydock["omega_min_ev"])
        h_max = auto_omega_max_ev(
            energies_ev,
            broadening_ev=float(haydock["eta_ev"]),
            ip_transitions_ev=ip_transitions_ev,
            omega_min_ev=h_min,
        )
        h_step = float(haydock.get("delta_ev") or _AUTO_OMEGA_DEFAULT_STEP_EV)
        haydock["omega_max_ev"] = h_max
        haydock["n_omega"] = omega_count(h_min, h_max, h_step)
    if spectrum is not None and (spectrum.get("omega_max_auto") or spectrum.get("omegas_ev") is None):
        import numpy as np
        spectrum = dict(spectrum)
        s_min = float(spectrum.get("omega_min_ev", 0.0))
        s_max = auto_omega_max_ev(
            energies_ev,
            broadening_ev=float(spectrum["width_ev"]),
            ip_transitions_ev=ip_transitions_ev,
            omega_min_ev=s_min,
        )
        s_step = float(spectrum.get("delta_ev") or _AUTO_OMEGA_DEFAULT_STEP_EV)
        s_n = omega_count(s_min, s_max, s_step)
        spectrum["omega_max_ev"] = s_max
        spectrum["n_omega"] = s_n
        spectrum["omegas_ev"] = np.linspace(s_min, s_max, s_n)
    return spectrum, haydock


def _outer_decode_v_real(data: dict) -> bool:
    """True iff BSE ``W_R`` runs as ``float64`` (else ``complex128``) for outer-decode prewarm."""
    w_r = data.get("W_R")
    if w_r is not None:
        dt = getattr(w_r, "dtype", None)
        return getattr(dt, "kind", None) != "c"
    return bool(data.get("w_r_static_real", False))


def _window_gap(data, n_val: int, n_cond: int):
    """``(E_gap Ry, k 1-based)`` of the solved window, for RESULTS only."""
    _load_deps()
    eps_v, eps_c = _host_replica(data["eps_v"]), _host_replica(data["eps_c"])
    if eps_v is None or eps_c is None:
        return None
    return window_direct_gap(eps_v, eps_c, n_val=n_val, n_cond=n_cond)


def _preview_lanczos(
    input_file: str,
    n_val: int,
    n_cond: int,
    n_eig: int = 5,
    write_eigs: int | None = None,
    write_noeh_transitions: bool = False,
    dipole_file: str | None = None,
    dipole_position_fix: bool = False,
    helicity_table: bool = False,
    max_lanczos_iter: int | None = None,
    include_W: bool = True,
    eqp_file: str | None = None,
    qp_rotations_file: str | None = None,
    n_occ: int | None = None,
    davidson_m_max: int | None = None,
    davidson_precond: str = "exact",
    davidson_tol_mev: float = 0.01,
    davidson_margin: int = 8,
    davidson_margin_tol_mev: float | None = None,
    davidson_olsen: bool = False,
    davidson_eps_shift: float | None = None,
    tda: bool = True,
    degeneracy_mode: str | None = None,
    degeneracy_tol_ry: float | None = None,
    haydock: dict | None = None,
    spectrum: dict | None = None,
    cell_volume: float | None = None,
    kgrid: tuple | None = None,
    report=None,
    full_bse_solver: str = "davidson",
    full_bse_instability: str = "refuse",
    exchange_channel: str | None = None,
    exciton_weights: tuple | None = None,
    sym=None,
    wfn=None,
) -> dict:
    _load_deps()
    if degeneracy_mode is None:
        degeneracy_mode = DEFAULT_MODE
    if degeneracy_tol_ry is None:
        degeneracy_tol_ry = DEGENERACY_TOL_RY
    full_davidson = not tda and full_bse_solver == "davidson"
    if not tda and not full_davidson and kgrid is not None:
        # GATE nontda_dense_size before the restart load and the W transform.
        from math import prod
        from .bse_densify import _resolve_kgrid_fine
        from .bse_nontda import refuse_dense_window
        refuse_dense_window(n_cond, n_val, prod(
            _resolve_kgrid_fine(None, input_file) or kgrid), create_mesh_2d())
    restart_file = _find_restart_file(input_file)
    # ONE solve path on any mesh (1x1 included): the sharded loader and
    # ``solve_bse_sharded`` on the trial-stack matvec.  The single-device
    # ``solve_bse`` / ``bse_serial`` twin was deleted with C10 (2026-09-24).
    _htransform_rank_records = []
    _htransform_quality_records = []

    # Sharded ring matvec — parallelises (μ,ν) and avoids per-iter
    # 3D-FFT of W_q (precomputes W_R once outside the Lanczos loop).
    from .bse_io import load_bse_data_from_restart_sharded
    from .bse_solve import solve_bse_sharded
    mesh_xy = create_mesh_2d()
    # n_occ-aware band split: load_bse_data_from_restart_sharded
    # auto-detects valence by ``mean_enk < fermi_energy``; user-given
    # n_occ replaces that detection identically to _load_ring_subset.
    # We pass fermi_energy=0.0 (default) and rely on enk_full's reference.
    run_eigensolve = int(n_eig) > 0
    if not run_eigensolve:
        write_eigs = None
    has_post_stage = (dipole_file is not None) or (write_eigs is not None)
    n_stages = 1 + int(run_eigensolve) + int(has_post_stage) + int(haydock is not None)
    _stage_idx = 1
    with manual_stage(_stage_idx, n_stages, "Reading inputs and assembling BSE matvec",
                      name="bse.load") as stage:
        _t_load0 = time.perf_counter()
        data = load_bse_data_from_restart_sharded(
            restart_file, n_val=n_val, n_cond=n_cond, mesh_xy=mesh_xy,
            input_file=input_file, n_occ=n_occ,
            degeneracy_mode=degeneracy_mode,
            degeneracy_tol_ry=degeneracy_tol_ry,
            htransform_rank_record_fn=_htransform_rank_records.append,
            htransform_quality_record_fn=(
                _htransform_quality_records.append),
            eqp_file=eqp_file,
            qp_rotations_file=qp_rotations_file,
            velocity_file=dipole_file,
            velocity_position_fix=dipole_position_fix,
            q0_head="diagonal",       # operands via bse_head.head_shifted_eps_c
            need_W=include_W,         # local_fields: no W read, rebuilt or kept
            coupling_legs=not tda,    # TDA: psi_c_Y / psi_v_X are never read
            cell_volume=cell_volume,
            exchange_channel=exchange_channel,
            sym=sym,
            wfn=wfn,
        )
        qp_rotation = data.get("qp_rotation")
        grid_x, grid_y = mesh_xy.devices.shape
        # EQP override on enk_full (BGW eqp1.dat semantics).  A kgrid_fine
        # bundle took the QP energies inside its htransform; re-slicing the
        # coarse restart here would put coarse ε on the fine k axis.
        n_occ_eqp = None
        if eqp_file is not None and not data["densified"]:
            # Re-slice the band window on the eqp-corrected energies. Uses the
            # loader-CLAMPED band counts (data['n_val']/data['n_cond']), not the
            # raw CLI n_val/n_cond, so an over-request can't slice out of bounds.
            from .bse_io import apply_eqp_and_reslice_bands
            data["eps_v"], data["eps_c"], n_occ_eqp = apply_eqp_and_reslice_bands(
                restart_file, eqp_file, input_file,
                int(data["n_val"]), int(data["n_cond"]), n_occ, grid_x,
                grid_y, degeneracy_mode=degeneracy_mode,
                degeneracy_tol_ry=degeneracy_tol_ry, wfn=wfn, mesh_xy=mesh_xy)
        nkx = data["nkx"]; nky = data["nky"]; nkz = data["nkz"]
        nk = nkx * nky * nkz
        nv_l, nc_l = int(data["n_val"]), int(data["n_cond"])
        n_occ_bse = int(data["n_occ"]) if data.get("n_occ") is not None else None
        req_nv = int(n_val) if n_val is not None else nv_l
        req_nc = int(n_cond) if n_cond is not None else nc_l
        snapped_txt = (
            f" [widened from {req_nv}v x {req_nc}c for multiplet closure]"
            if (nv_l != req_nv or nc_l != req_nc) else ""
        )
        if qp_rotation is not None:
            from .bse_qp_rotation import report_lines
            log.debug("QP-rotated basis", extra=record(
                "bse.qp_rotation", lines=list(report_lines(qp_rotation))))
        # Shared abbreviated H-transform card (when densified via kgrid_fine)
        from common.scientific_output import (htransform_quality_lines,
                                              spectral_compression_lines)
        for receipt in _htransform_rank_records:
            log.debug("BSE-grid htransform spectral compression", extra=record(
                "bse.htransform.spectral_compression",
                lines=spectral_compression_lines(receipt)))
        for receipt in _htransform_quality_records:
            log.debug("BSE-grid htransform interpolation quality", extra=record(
                "bse.htransform.quality", lines=htransform_quality_lines(receipt)))
        if _htransform_rank_records or _htransform_quality_records:
            co_shift = tuple(float(x) for x in getattr(wfn, "shift", (0.0, 0.0, 0.0))) if wfn is not None else (0.0, 0.0, 0.0)
            fi_shift = tuple(float(x) for x in data.get("k_shift", (0.0, 0.0, 0.0)))
            emit_bse_htransform_card(
                coarse_grid=kgrid,
                coarse_shift=co_shift,
                fine_grid=(nkx, nky, nkz),
                fine_shift=fi_shift,
                rank_records=_htransform_rank_records,
                quality_records=_htransform_quality_records,
            )
        if data.get("htransform_layout"):
            stage_row("layout", data["htransform_layout"])
        # Assembled BSE matvec operator summary
        if n_occ_bse is not None:
            band_desc = (
                f"val [{n_occ_bse - nv_l + 1}:{n_occ_bse}] ({nv_l}), "
                f"cond [{n_occ_bse + 1}:{n_occ_bse + nc_l}] ({nc_l}){snapped_txt}"
            )
        else:
            band_desc = f"{nv_l} valence, {nc_l} conduction{snapped_txt}"
        n_phys_tr = nv_l * nc_l * nk
        n_pad_tr = int(data["n_cond_pad"]) * int(data["n_val_pad"]) * nk
        tr_desc = f"{n_phys_tr:,} ({nv_l}v x {nc_l}c x {nk} k)"
        if n_pad_tr != n_phys_tr:
            tr_desc += f"; {n_pad_tr:,} mesh-padded"
        matvec_details: list[tuple[str, str]] = [
            ("bands", band_desc),
            ("transitions", tr_desc),
        ]
        if include_W:
            w_series = str(data.get("w0_series") or data.get("screening_diagrams") or "w_rpa")
            w_src = f"{w_series} static W(0)"
            if data.get("q0_head_text"):
                w_src += f"; {data['q0_head_text']}"
            matvec_details.append(("direct W(0)", w_src))
        emit_milestone(
            "Assembled BSE matvec operator",
            elapsed_s=time.perf_counter() - _t_load0,
            details=matvec_details,
        )
        stage.result(f"BSE matvec ready ({nv_l}v x {nc_l}c x {nkx}x{nky}x{nkz} k = "
                     f"{n_phys_tr:,} transitions)")
    nc_pad = int(data["n_cond_pad"])
    nv_pad = int(data["n_val_pad"])
    # The window this run is ACTUALLY solving, read off the loader — which
    # clamped the request to what the file holds and then, under an
    # explicit ``band_degeneracy = snap``, may have widened it outward past
    # a cut multiplet.  Everything downstream that needs to name
    # bands uses these, never the ``n_val``/``n_cond`` arguments: those are
    # the request, and the request is stale the moment the guard fires.
    n_val_eff = int(data["n_val"])
    n_cond_eff = int(data["n_cond"])
    if include_W and (run_eigensolve or haydock is not None):
        try:
            from ffi import fft as _ffi_fft
            _ffi_fft.prewarm_bse_kgrid(
                mesh_xy, (nkx, nky, nkz),
                ns=int(data["psi_c_X"].shape[2]),
                leader_partition=True,
                n_val=n_val_eff, n_cond=n_cond_eff, tda=bool(tda),
                v_real=_outer_decode_v_real(data),
                include_grid=False,
                include_outer_decode=True,
            )
        except Exception as _pw_exc:  # noqa: BLE001
            log.debug(f"[bse] NVRTC outer-decode prewarm skipped: {_pw_exc}")
    bse_dim = nc_pad * nv_pad * nk
    if max_lanczos_iter is None:
        max_lanczos_iter = max(30, min(200, bse_dim // 2))
    # ``max_lanczos_iter`` is the iteration cap of the Davidson (either one).
    block_max_iter = max(1, max_lanczos_iter)
    # ONE row for the eigensolve — compile + every iteration.  It
    # is the number worth comparing across decks, and the only honest way
    # to say "the BSE solve cost X" (the matvec itself runs many times
    # and must NOT be timed per call).
    stage2_title = (
        "Davidson iterative diagonalization" if tda else
        "Structure-preserving Davidson diagonalization" if full_davidson else
        "Dense full-BSE diagonalization"
    )
    stopped = None
    stability_rows = ()
    if run_eigensolve:
        _stage_idx += 1
        with manual_stage(_stage_idx, n_stages, stage2_title,
                          name="bse.eigensolve") as _sec:
            n_phys_states = n_val_eff * n_cond_eff * nk
            stage_row(
                "problem",
                f"{nc_pad}c x {nv_pad}v x {nk}k = {bse_dim} states (mesh {grid_x}x{grid_y})",
            )
            if full_davidson:
                stage_row(
                    "solver",
                    f"structure-preserving Davidson: {int(n_eig)} roots (+{int(davidson_margin)} margin), "
                    f"<= {block_max_iter} iters, tol {float(davidson_tol_mev):g} meV, "
                    f"{davidson_precond} precond (indefinite: {full_bse_instability})",
                )
            elif not tda:
                stage_row(
                    "solver",
                    f"dense full-BSE solve ({bse_dim} states, K z = omega Sigma z)",
                )
            else:
                stage_row(
                    "solver",
                    f"Davidson: {int(n_eig)} roots (+{int(davidson_margin)} margin), "
                    f"<= {block_max_iter} iters, tol {float(davidson_tol_mev):g} meV "
                    f"({davidson_precond} precond)",
                )
            eigenvalues, eigenvectors, _ = solve_bse_sharded(
                data, mesh_xy, n_eig=n_eig, max_iter=block_max_iter,
                include_W=include_W, tda=tda,
                davidson_m_max=davidson_m_max,
                davidson_eps_shift_Ry=(1e-3 if davidson_eps_shift is None
                                       else davidson_eps_shift),
                davidson_precond=davidson_precond,
                davidson_olsen=davidson_olsen,
                davidson_tol_Ry=float(davidson_tol_mev) / (RYD_TO_EV * 1.0e3),
                davidson_margin=int(davidson_margin),
                davidson_margin_tol_Ry=(None if davidson_margin_tol_mev is None else
                                        float(davidson_margin_tol_mev) / (RYD_TO_EV * 1.0e3)),
                keep_W_R=haydock is not None or bool(exciton_weights),
                full_solver=full_bse_solver, full_on_indefinite=full_bse_instability,
                show_progress=True,
            )
            _sec.watch(eigenvalues, eigenvectors)
            if tda:
                stopped = _davidson_report(n_eig=n_eig, tol_mev=float(davidson_tol_mev),
                                           budget=block_max_iter, dim=bse_dim)
            if full_davidson:
                stopped, stability_rows = _full_davidson_report()
            elif not tda:
                from .bse_nontda import LAST_DENSE as _dense_snap
                if _dense_snap:
                    stability_rows = ((
                        "stability",
                        f"positive definite (dense {_dense_snap['route']}); "
                        f"symplectic residual max|X^H X - Y^H Y - I| = {float(_dense_snap['symplectic_residual']):.2e}",
                    ),)
            for sk, sv in stability_rows:
                stage_row(sk, sv)
            eigenvalues_host = jax.device_get(eigenvalues).real
            _sec.result(
                stopped if stopped else
                f"{int(n_eig)} eigenstates of the {n_phys_states:,}-state "
                + ("TDA" if tda else "full") + " BSE"
            )
    else:
        import numpy as np
        eigenvalues = None
        eigenvectors = None
        eigenvalues_host = np.zeros((0,), dtype=np.float64)

    def occupied_bands() -> int:
        """How many bands lie below the window's conduction bands, counted as the loader does."""
        from file_io.restart_bundle import read_metadata
        from .bse_io import resolve_n_occ
        return n_occ_eqp if n_occ_eqp is not None else resolve_n_occ(
            read_metadata(restart_file)["energies"], n_occ=n_occ, input_file=input_file, wfn=wfn, mesh=mesh_xy)
    gradient_file = None
    if exciton_weights:
        # The slopes of these states' energy, for the forces (gw.forces).
        from .bse_gradient import FILE, exciton_gradient, write_exciton_gradient
        with timing.section("bse.exciton_gradient", announce=True, label="Slopes of the exciton energy"):
            gradient_file = write_exciton_gradient(
                FILE, exciton_gradient(data, mesh_xy, eigenvectors, eigenvalues_host, exciton_weights,
                                       tda=tda, include_w=include_W),
                data, mesh_xy, n_occ=occupied_bands())
        emit_file_written(FILE, os.path.abspath(FILE),
                          dims=f"weights {', '.join(f'{w:g}' for w in exciton_weights)} of the lowest states")
    # No second Davidson solve runs on this payload; release the q=0 W slice
    # (~2 GB/rank on MoS2 8x8) before post-processing and Haydock.
    data.pop("_W_q0_for_precond", None)
    if run_eigensolve:
        log.debug(f"Lowest {n_eig} eigenvalues (Ry): {eigenvalues_host}")
        log.debug(f"Lowest {n_eig} eigenvalues (eV): {eigenvalues_host * RYD_TO_EV}")

    helicity_lines = ()
    dipoles = d_alpha = de_op = dipole_attrs = None
    n_write = 0
    if has_post_stage:
        _stage_idx += 1
        _post_title = (
            "Absorption and post-processing" if run_eigensolve
            else "Optical dipole matrix elements"
        )
        with manual_stage(_stage_idx, n_stages, _post_title, name="bse.output") as _out:
            if dipole_file is not None:
                from .absorption_common import (build_dipole_vector_bse,
                                                exciton_dipoles_distributed,
                                                window_dipoles,
                                                window_transition_energies)
                from .bse_window import _parse_wfn_path
                with timing.section("bse.exciton_dipoles", announce=True) as _sec_dip:
                    d_alpha, de_cv = window_dipoles(
                        data, dipole_file, n_occ=occupied_bands(),
                        wfn_path=_parse_wfn_path(input_file), wfn=wfn)
                    # The noeh spectra sit at the operator's own (QP) transitions, not at
                    # the velocity's (DFT) energies that divide the dipoles.
                    de_op = window_transition_energies(data)
                    if de_op.shape != tuple(de_cv.shape):
                        raise ValueError(f"window transitions {de_op.shape} vs dipoles {tuple(de_cv.shape)}")
                    if data["densified"]:
                        dipole_attrs = {
                            "route": data["dipoles"]["route"],
                            "source": data["dipoles"]["source"],
                            "velocity": data["dipoles"]["velocity"],
                            "on_grid_rel": data["dipoles"]["on_grid_rel"]}
                    if run_eigensolve:
                        dipoles = exciton_dipoles_distributed(
                            eigenvectors, build_dipole_vector_bse(
                                d_alpha, n_cond_pad=nc_pad, n_val_pad=nv_pad),
                            int(n_eig))
                if run_eigensolve:
                    emit_milestone(
                        "Computed exciton dipoles <0|r|S>",
                        elapsed_s=getattr(_sec_dip, "elapsed", None),
                        details=(
                            ("states", f"{int(dipoles.shape[0])} from {os.path.basename(str(dipole_file))}"),
                        ),
                    )
                    if helicity_table and report is not None:
                        from .absorption_common import helicity_table_lines
                        helicity_lines = tuple(helicity_table_lines(
                            eigenvalues_host[:dipoles.shape[0]] * RYD_TO_EV, dipoles, nk))
            if write_eigs is not None and run_eigensolve:
                n_write = n_eig if write_eigs < 0 else min(write_eigs, n_eig)
                from .bse_io import write_eigenvectors_stream
                from .bse_window import _parse_wfn_path
                with timing.section("bse.write_eigenvectors", announce=True) as _sec_w:
                    write_eigenvectors_stream(
                        "eigenvectors.h5",
                        eigenvalues,
                        eigenvectors,
                        n_val_eff,
                        n_cond_eff,
                        nkx,
                        nky,
                        nkz,
                        n_write,
                        use_tda=tda,
                        dipoles=None if dipoles is None else dipoles[:n_write],
                        qp_rotations_file=(None if qp_rotation is None
                                           else qp_rotation["path"]),
                        dipole_attrs=dipole_attrs,
                        k_shift=tuple(data.get("k_shift", (0.0, 0.0, 0.0))),
                        spin_kernel=bgw_spin_kernel(int(data["psi_c_X"].shape[2]), include_W,
                                                   channel=data.get("exchange_channel", "singlet")),
                        wfn_path=_parse_wfn_path(input_file),
                        wfn_grid=not data["densified"],
                        mesh_xy=mesh_xy,
                    )
                _evec_size = (
                    os.path.getsize("eigenvectors.h5")
                    if (jax.process_index() == 0 and os.path.exists("eigenvectors.h5"))
                    else None
                )
                emit_file_written(
                    "eigenvectors.h5",
                    os.path.abspath("eigenvectors.h5"),
                    size_bytes=_evec_size,
                    elapsed_s=getattr(_sec_w, "elapsed", None),
                    dims=f"{int(n_write)} states x ({n_cond_eff}c x {n_val_eff}v x {nk} k)",
                    note=("full (X, Y)" if not tda else "TDA")
                    + (" + <0|r|S>" if dipoles is not None else ""),
                )
            _out.result(
                f"eigenvectors.h5: {int(n_write)} states"
                + (" with <0|r|S>" if dipoles is not None else "")
                if (write_eigs is not None and run_eigensolve) else
                (f"<0|r|S> for {int(dipoles.shape[0])} states"
                 if dipoles is not None else
                 f"window dipoles ready ({n_val_eff}v x {n_cond_eff}c x {nk} k)")
            )

    energies_ev = eigenvalues_host[:n_eig] * RYD_TO_EV
    if ((haydock is not None and haydock.get("omega_max_auto"))
            or (spectrum is not None and (spectrum.get("omega_max_auto") or spectrum.get("omegas_ev") is None))):
        max_ip_ev = _window_max_transition_ev(data, n_val_eff, n_cond_eff)
        spectrum, haydock = _resolve_auto_omega(
            energies_ev, spectrum=spectrum, haydock=haydock, ip_transitions_ev=max_ip_ev,
        )

    # Run Haydock BEFORE rank-0 root/spectrum file writes so peer ranks do not
    # sit idle waiting at Haydock's first collective while rank 0 writes .dat files.
    haydock_files = []
    haydock_steps_done = 0
    if haydock is not None:
        # ε₂(ω) by the Haydock recursion on THIS payload: the loaded bundle,
        # the eigensolve's W_R (keep_W_R) and the same matvec, so the second
        # process's startup, load (htransform + densify on kgrid_fine), W
        # transform and compiles are not paid again.
        import numpy as np
        from .absorption_common import (build_dipole_vector_bse,
                                        polarization_directions, project_dipoles)
        from .absorption_haydock import (HAYDOCK_DEFAULT_TOL, haydock_coefficients,
                                         write_haydock_outputs)
        from .bse_window import _parse_wfn_path
        directions, labels = polarization_directions(
            haydock["polarization"], _parse_wfn_path(input_file), wfn=wfn)
        hay_terminator = bool(haydock.get("terminator", True))
        hay_tol = float(haydock.get("tol", HAYDOCK_DEFAULT_TOL))
        hay_max_iter = int(haydock["n_iter"])
        omegas_hay_ry = (
            np.linspace(
                float(haydock["omega_min_ev"]),
                float(haydock["omega_max_ev"]),
                int(haydock["n_omega"]),
            )
            / RYD_TO_EV
        )
        eta_hay_ry = float(haydock["eta_ev"]) / RYD_TO_EV
        with manual_stage(n_stages, n_stages, "Haydock absorption",
                          name="bse.haydock") as _hay:
            stage_row(
                "recursion",
                f"{len(labels)} block(s) ({' '.join(labels)}) x <= {hay_max_iter} steps "
                f"(tol {hay_tol:g}, terminator {'on' if hay_terminator else 'off'}) "
                f"on the eigensolve's payload",
            )
            d_block = project_dipoles(build_dipole_vector_bse(
                d_alpha, n_cond_pad=nc_pad, n_val_pad=nv_pad), directions)
            alphas, betas, norms, hay_info = haydock_coefficients(
                data, mesh_xy, d_block, hay_max_iter,
                omegas_Ry=omegas_hay_ry, eta_Ry=eta_hay_ry,
                tol=hay_tol, terminator=hay_terminator, return_info=True)
            haydock_steps_done = int(hay_info["steps_done"])
            stage_row("convergence", str(hay_info["summary"]))
            hay_meta = {
                "haydock_max_iter": hay_max_iter,
                "haydock_converged": bool(hay_info["converged"]),
                "haydock_stop_reason": str(hay_info["reason"]),
                "haydock_tol": hay_tol,
                "haydock_max_rel_diff": (
                    float("nan") if hay_info["max_rel_diff"] is None
                    else float(hay_info["max_rel_diff"])
                ),
            }
            if data["densified"]:
                hay_meta.update({
                    "dipole_route": data["dipoles"]["route"],
                    "dipole_source": data["dipoles"]["source"],
                    "dipole_on_grid_rel": data["dipoles"]["on_grid_rel"],
                })
            haydock_files = write_haydock_outputs(
                out_prefix=haydock["out_prefix"], directions=directions,
                labels=labels, alphas=alphas,
                betas=betas, norms=norms, d_alpha=d_alpha, de_cv=de_op,
                V_cell=float(cell_volume), nk=nk, eta_eV=haydock["eta_ev"],
                n_spin=int(haydock["n_spin"]),
                n_spinor=int(data["psi_c_X"].shape[2]),
                omega_min_eV=haydock["omega_min_ev"],
                omega_max_eV=haydock["omega_max_ev"],
                n_omega=int(haydock["n_omega"]), no_eps1=haydock["no_eps1"],
                n_iter=haydock_steps_done,
                terminator=hay_terminator,
                metadata=hay_meta)
            _hay.result(f"{haydock['out_prefix']}.h5, {haydock_steps_done}/{hay_max_iter} steps, "
                        f"eta {haydock['eta_ev']:.4f} eV")

    # Every root, in BerkeleyGW's own files (with its dipoles when computed).
    # Per-transition ASCII ``eigenvalues*_noeh.dat`` is opt-in via
    # ``write_noeh_transitions = true`` because on dense fine grids it can
    # write gigabytes of ASCII (the broadened ``absorption*_noeh.dat`` spectrum
    # is always written whenever ``dipole_file`` is provided).
    noeh = None
    if d_alpha is not None and bool(write_noeh_transitions):
        from .absorption_common import window_band_energies
        ec_ry, ev_ry = window_band_energies(data)
        noeh = (ec_ry * RYD_TO_EV, ev_ry * RYD_TO_EV, d_alpha)
    roots_files = []
    if run_eigensolve:
        with timing.section("bse.write_roots") as _sec_roots:
            roots_files = _write_all_roots(
                input_file, energies_ev, dipoles, nk, noeh=noeh,
                polarization=(spectrum or haydock or {}).get("polarization"),
                triplet=bgw_spin_kernel(int(data["psi_c_X"].shape[2]), include_W,
                                       channel=data.get("exchange_channel", "singlet")) == 0,
                wfn=wfn)
        if roots_files:
            emit_file_written(
                _files_text(roots_files),
                os.path.abspath(str(roots_files[0])),
                elapsed_s=getattr(_sec_roots, "elapsed", None),
                dims=f"{int(n_eig)} roots",
            )
    spectrum_files = []
    if dipoles is not None and spectrum is not None:
        # BerkeleyGW's absorption_eh.dat / absorption_noeh.dat from the solved
        # states and the window transitions (complete below the highest root).
        from .absorption_common import polarization_directions, write_state_spectra
        from .bse_window import _parse_wfn_path
        with timing.section("bse.write_spectra") as _sec_spec:
            directions, labels = polarization_directions(
                spectrum["polarization"], _parse_wfn_path(input_file), wfn=wfn)
            spectrum_files = write_state_spectra(
                energies_Ry=eigenvalues_host[:n_eig], exciton_dipoles=dipoles,
                d_alpha=d_alpha, de_cv=de_op, directions=directions, labels=labels,
                V_cell=float(cell_volume), nk=nk, n_spinor=int(data["psi_c_X"].shape[2]),
                width_eV=spectrum["width_ev"], kind=spectrum["kind"],
                omegas_eV=spectrum["omegas_ev"], no_eps1=spectrum["no_eps1"],
                prefix=spectrum["prefix"])
        if spectrum_files:
            emit_file_written(
                _files_text(spectrum_files),
                os.path.abspath(str(spectrum_files[0])),
                elapsed_s=getattr(_sec_spec, "elapsed", None),
                dims=f"{len(spectrum_files)} spectrum files ({spectrum['kind']}, eta {spectrum['width_ev']:g} eV)",
            )
        log.debug(f"absorption spectra from {int(n_eig)} states: {', '.join(spectrum_files)}")

    if report is not None:
        # RESULTS: the exciton table, the window's lowest direct transition
        # and the binding of S1 against it, the oscillator strengths when
        # computed.  The harness reads every S row on the rank-0 stdout, so
        # stdout keeps the untrimmed table; the main log lists at most 20.
        gap = _window_gap(data, n_val_eff, n_cond_eff)
        kind = "QP" if (eqp_file is not None or qp_rotation is not None) else "DFT"
        spectra = spectrum_rows(
            spectrum_files,
            kind=(spectrum or {}).get("kind", "gaussian"),
            width_ev=(spectrum or {}).get("width_ev", 0.0), n_states=int(n_eig),
            complete_ev=float(energies_ev.max()) if energies_ev.size else float("nan"),
            haydock_files=haydock_files,
            haydock_eta_ev=(haydock or {}).get("eta_ev", 0.0),
            haydock_steps=haydock_steps_done if haydock_steps_done else (haydock or {}).get("n_iter", 0))

        _win_extra = (
            (("band window", f"{n_val_eff}v x {n_cond_eff}c (widened from {int(n_val)}v x {int(n_cond)}c "
                             "for multiplet closure)"),)
            if (n_val is not None and n_cond is not None
                and (n_val_eff != int(n_val) or n_cond_eff != int(n_cond))) else ()
        )

        def results(trim):
            return bse_results_lines(
                energies_ev,
                gap=None if gap is None else (gap[0] * RYD_TO_EV, gap[1], kind),
                dipoles=dipoles, n_k=nk, helicity=helicity_lines,
                eigenvectors=(None if write_eigs is None else
                              f"eigenvectors.h5, {int(n_write)} states"
                              + (" with <0|r|S>" if dipoles is not None else "")),
                roots_file=_files_text(roots_files), trim=trim,
                extra_rows=_win_extra
                + (() if not data.get("q0_head_text") else
                   (("q = 0 head", str(data["q0_head_text"])),))
                + (() if stopped is None else (("eigensolve", stopped),))
                + tuple(stability_rows) + tuple(spectra))
        _emit_results(report, results(True), results(False))

    _centroids_file = None
    _p = _read_deck_params_or_empty(input_file, where="_preview_lanczos")
    _cf = _p.get("centroids_file")
    if _cf:
        _centroids_file = (_cf if os.path.isabs(str(_cf))
                           else os.path.join(os.path.dirname(os.path.abspath(input_file)), str(_cf)))

    return {
        "n_val": int(n_val_eff),
        "n_cond": int(n_cond_eff),
        "nk": int(nk),
        "bse_dim": int(bse_dim),
        "restart_file": str(restart_file),
        "centroids_file": _centroids_file,
        "eigenvector_file": "eigenvectors.h5" if write_eigs is not None else None,
        "gradient_file": gradient_file,
        "haydock_file": (None if haydock is None
                         else f"{haydock['out_prefix']}.h5"),
        "roots_files": tuple(roots_files),
        # eigenvalues*_noeh.dat: written beside the roots files whenever the
        # window dipoles are (absorption_common.write_bgw_eigenvalues_noeh
        # names them by the same rule).
        "noeh_files": (tuple(str(p).replace(".dat", "_noeh.dat") for p in roots_files)
                       if noeh is not None else ()),
        "spectrum_files": tuple(spectrum_files),
        "haydock_files": tuple(haydock_files or ()),
    }


def _davidson_report(*, n_eig, tol_mev, budget, dim):
    """The Davidson stop as one log line and the RESULTS ``eigensolve`` row;
    any stop but CONVERGED refuses (``GATE davidson_converged``,
    ``bse_solve.davidson_stop_line``) before the driver writes anything."""
    from .bse_solve import davidson_stop_line
    return davidson_stop_line(
        n_eig=n_eig, tol_mev=tol_mev, budget=budget,
        cap=(f"the cap is solver_max_iter, default max(30, min(200, dim // 2)) = "
             f"{max(30, min(200, int(dim) // 2))} at dim {int(dim)}"),
        refused="No eigenvector, spectrum or Haydock output was written.",
        fix="raise solver_max_iter or davidson_m_max, or loosen davidson_tol_mev")


def _full_davidson_report():
    """The full-BSE Davidson's stop line (the RESULTS ``eigensolve`` row) and
    its ``stability`` rows, from ``bse_nontda.LAST_DAVIDSON``.  The solve has
    already refused any stop but CONVERGED (``GATE nontda_davidson_converged``)
    and, unless ``full_bse_instability = continue``, an indefinite stability
    matrix (``GATE sp_davidson_definite``).  The rows give ``lam_min`` of
    ``K = [[A, B], [B*, A*]]`` in meV and every unstable (complex) or
    non-positive root the solve found; those are not among the roots written."""
    import numpy as np
    from .bse_nontda import LAST_DAVIDSON as run, release_last_davidson_vectors
    ry_mev = RYD_TO_EV * 1.0e3
    lam, n_special = float(run["lam_min_ry"]) * ry_mev, int(run["n_special"])
    rows = [("stability", f"lam_min(K) = {lam:.6g} meV: " + (
        "K = [[A, B], [B*, A*]] is positive definite on the solved space" if n_special == 0
        and run["info"]["indefinite_at"] is None else
        "K = [[A, B], [B*, A*]] is NOT positive definite, the reference state is unstable"))]
    for j, w in enumerate(np.asarray(run["omega_ry"])[:n_special]):
        w = complex(w) * ry_mev
        rows.append((f"unstable root {j + 1}", f"omega = {w.real:+.6f} {w.imag:+.6f} i meV; "
                     "not written to the eigenvalue or eigenvector files"))
    line = run["line"]
    release_last_davidson_vectors()
    return line, tuple(rows)


def _files_text(paths) -> str:
    """``eigenvalues.dat`` or ``eigenvalues_b1.dat .. _b3.dat`` (empty if none)."""
    names = [os.path.basename(str(p)) for p in paths]
    if not names:
        return ""
    return names[0] if len(names) == 1 else f"{names[0]} .. {names[-1]}"


def _write_all_roots(input_file, energies_ev, dipoles, nk: int, *, noeh=None,
                     polarization=None, triplet=False, wfn=None) -> list[str]:
    """Every root to BerkeleyGW's ``eigenvalues.dat`` (energies, or the dipole
    along a deck ``polarization``) or, with dipoles and no ``polarization``,
    its three-axis ``eigenvalues_b1.dat`` .. ``_b3.dat``
    (``absorption_common.write_bgw_eigenvalues``), rank 0 writing.  The
    header's ``vol`` is ``N_k`` times the deck WFN's cell volume and its
    ``nspin, nspinor`` that WFN's.  ``noeh`` ``(ec_eV, ev_eV, d_alpha)`` also
    writes the window transitions to ``eigenvalues*_noeh.dat``
    (``absorption_common.write_bgw_eigenvalues_noeh``); those paths are not
    returned.  Returns the paths (on every rank)."""
    _load_deps()
    from file_io.commit_state import open_h5_settled
    from .absorption_common import (eigenvalue_file_names, polarization_directions,
                                    write_bgw_eigenvalues, write_bgw_eigenvalues_noeh)
    from .bse_window import _parse_wfn_path
    wfn_path = _parse_wfn_path(input_file)
    directions, labels = polarization_directions(polarization, wfn_path, wfn=wfn)
    if wfn is not None:
        celvol = float(wfn.cell_volume)
        n_spin = int(wfn.nspin)
        n_spinor = int(wfn.nspinor)
    else:
        with open_h5_settled(wfn_path, "r") as f:
            celvol = float(f["mf_header/crystal/celvol"][()])
            n_spin = int(f["mf_header/kpoints/nspin"][()])
            n_spinor = int(f["mf_header/kpoints/nspinor"][()])
    if noeh is not None:
        write_bgw_eigenvalues_noeh(".", *noeh, n_spin=n_spin, n_spinor=n_spinor,
                                   vol_supercell=float(nk) * celvol,
                                   directions=directions, labels=labels)
    from common.collectives import rank0_transaction
    paths = (["eigenvalues.dat"] if dipoles is None else
             eigenvalue_file_names(labels))
    rank0_transaction(
        paths[0],
        stage="bse.write_bgw_eigenvalues",
        write=lambda: write_bgw_eigenvalues(
            ".", energies_ev, dipoles, n_spin=n_spin,
            n_spinor=n_spinor,
            vol_supercell=float(nk) * celvol,
            directions=directions, labels=labels,
            triplet=triplet,
        ),
    )
    return paths


def _emit_results(report, log_lines, stdout_lines) -> None:
    """RESULTS: ``log_lines`` to the main log, ``stdout_lines`` to the live
    stdout (one block when they agree, as they do up to 20 roots)."""
    if list(log_lines) == list(stdout_lines):
        report.emit_lines(log_lines)
        return
    stdout = report.stdout
    report.stdout = lambda _line: None
    try:
        report.emit_lines(log_lines)
    finally:
        report.stdout = stdout
    if report.rank == 0:
        for line in stdout_lines:
            stdout(line)



def build_parser():
    """The BSE command line: the deck, the device mesh and the output names.

    Every physics setting is a deck key (``BSE_KEYS``, BerkeleyGW's
    absorption.x names); an old physics flag refuses before this parser runs
    (``runtime.renames.CLI_FLAGS``)."""
    import argparse

    parser = argparse.ArgumentParser(
        allow_abbrev=False, description="BSE eigensolve; settings are deck keys "
        "(BerkeleyGW absorption.x names) in the deck passed with -i")
    parser.add_argument("-i", "--input", help="the GW deck, which also carries the BSE keys")
    parser.add_argument("--px", type=int, default=None,
                        help="mesh rows; default = the run's square startup "
                             "mesh")
    parser.add_argument("--py", type=int, default=None,
                        help="mesh columns; must equal --px, and px*py must "
                             "be the job's device count")
    parser.add_argument("--report-file", default=None,
                        help="human-readable run report (default: bse.out)")
    parser.add_argument("--out-prefix", default=None,
                        help="prefix of the absorption files (default: absorption)")
    return parser


def _settings_parser():
    """The BSE deck-settings schema and defaults (never parsed from CLI)."""
    import argparse
    from common.band_degeneracy import DEFAULT_MODE, DEGENERACY_TOL_RY, MODES

    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--n-val", type=int, default=4)
    parser.add_argument("--n-cond", type=int, default=4)
    parser.add_argument("--band-degeneracy", choices=MODES, default=DEFAULT_MODE)
    parser.add_argument("--degeneracy-tol-ry", type=float,
                        default=DEGENERACY_TOL_RY, dest="degeneracy_tol_ry")
    parser.add_argument("--n-eig", type=int, default=5)
    parser.add_argument("--tda", action="store_true")
    parser.add_argument("--rpa", action="store_true")
    parser.add_argument("--bse", action="store_true")
    parser.add_argument("--write-eigs", nargs="?", const=-1, type=int)
    parser.add_argument("--exciton-weights", type=float, nargs="+", default=None)
    parser.add_argument("--write-noeh-transitions", action="store_true", default=False)
    parser.add_argument("--dipole", default=None)
    parser.add_argument("--dipole-position-fix", action="store_true")
    parser.add_argument("--helicity-table", action="store_true")
    parser.add_argument("--max-lanczos-iter", type=int, default=None)
    parser.add_argument("--solver", choices=("davidson",), default="davidson")
    parser.add_argument("--davidson-precond", choices=("bare", "exact", "auto"), default="exact")
    parser.add_argument("--davidson-tol-mev", type=float, default=0.01)
    parser.add_argument("--davidson-margin", type=int, default=8)
    parser.add_argument("--davidson-margin-tol-mev", type=float, default=None)
    parser.add_argument("--davidson-olsen", action="store_true")
    parser.add_argument("--davidson-eps-shift", type=float, default=None)
    parser.add_argument("--davidson-m-max", type=int, default=None)
    parser.add_argument("--full-bse-solver", choices=("dense", "davidson"), default="davidson")
    parser.add_argument("--full-bse-instability", choices=("refuse", "continue"), default="refuse")
    parser.add_argument("--haydock-iter", type=int, default=0)
    parser.add_argument("--haydock-pol", default="xyz")
    parser.add_argument("--haydock-eta-ev", type=float, default=0.1)
    parser.add_argument("--haydock-omega-min-ev", type=float, default=0.0)
    parser.add_argument("--haydock-omega-max-ev", type=float, default=None)
    parser.add_argument("--haydock-n-omega", type=int, default=1500)
    parser.add_argument("--haydock-n-spin", type=int, default=1)
    parser.add_argument("--haydock-no-eps1", action="store_true")
    parser.add_argument("--haydock-out-prefix", default="absorption_haydock")
    parser.add_argument("--haydock-terminator", action="store_true")
    parser.add_argument("--haydock-tol", type=float, default=1.0e-3)
    parser.add_argument("--eqp", type=str, default=None)
    parser.add_argument("--qp-rotations", default=None)
    parser.add_argument("--n-occ", type=int, default=None)
    parser.add_argument("--degeneracy-check-override", action="store_true")
    # TDA (BerkeleyGW's default; full_bse opts out) and the screened kernel
    # (D + w V - W; local_fields = true drops W) are the defaults.
    parser.set_defaults(tda=True, bse=True, haydock_terminator=True)
    parser.add_argument("--haydock", action="store_true")
    parser.add_argument("--number-iterations", type=int, default=None)
    parser.add_argument("--delta-frequency", type=float, default=None)
    parser.add_argument("--polarization", default=None)
    parser.add_argument("--lorentzian-broadening", action="store_true")
    parser.add_argument("--gaussian-broadening", action="store_true")
    return parser


def _write_eigenvectors(n: int):
    """BerkeleyGW's ``write_eigenvectors``: 0 none, < 0 every computed state, > 0 that many."""
    return None if n == 0 else -1 if n < 0 else n


_BSE_KEYS_CACHE = None


def _bse_keys() -> dict:
    """Deck key -> settings attribute (built lazily so ``common.band_degeneracy`` stays off import)."""
    if "BSE_KEYS" in globals():
        return globals()["BSE_KEYS"]
    global _BSE_KEYS_CACHE
    if _BSE_KEYS_CACHE is None:
        from common.band_degeneracy import MODES
        _BSE_KEYS_CACHE = {
            "number_val_bands_fine": Key("n_val", "int"),
            "number_cond_bands_fine": Key("n_cond", "int"),
            "highest_occupied_band": Key("n_occ", "int"),
            "band_degeneracy": Key("band_degeneracy", choices=tuple(MODES)),
            "degeneracy_check_override": Key("degeneracy_check_override", "bool"),
            "degeneracy_tol_ry": Key("degeneracy_tol_ry", "float"),
            "qp_rotations_file": Key("qp_rotations", "path"),
            "dipole_file": Key("dipole", "path"),
            "dipole_position_fix": Key("dipole_position_fix", "bool"),
            "full_bse": Key("tda", "bool", convert=lambda full: not full),
            "full_bse_solver": Key("full_bse_solver", choices=("dense", "davidson")),
            "full_bse_instability": Key("full_bse_instability", choices=("refuse", "continue")),
            "local_fields": Key("rpa", "bool"),
            "number_eigenvalues": Key("n_eig", "int"),
            "write_eigenvectors": Key("write_eigs", "int", convert=_write_eigenvectors),
            "exciton_weights": Key("exciton_weights", "floats"),
            "write_noeh_transitions": Key("write_noeh_transitions", "bool"),
            "helicity_table": Key("helicity_table", "bool"),
            "solver": Key("solver", choices=("davidson",)),
            "solver_max_iter": Key("max_lanczos_iter", "int"),
            "davidson_precond": Key("davidson_precond", choices=("bare", "exact", "auto")),
            "davidson_tol_mev": Key("davidson_tol_mev", "float"),
            "davidson_margin": Key("davidson_margin", "int"),
            "davidson_margin_tol_mev": Key("davidson_margin_tol_mev", "float"),
            "davidson_olsen": Key("davidson_olsen", "bool"),
            "davidson_eps_shift": Key("davidson_eps_shift", "float"),
            "davidson_m_max": Key("davidson_m_max", "int"),
            "haydock": Key("haydock", "bool"),
            "number_iterations": Key("number_iterations", "int"),
            "haydock_terminator": Key("haydock_terminator", "bool"),
            "haydock_tol": Key("haydock_tol", "float"),
            "energy_resolution": Key("haydock_eta_ev", "float"),
            "omega_min_ev": Key("haydock_omega_min_ev", "float"),
            "omega_max_ev": Key("haydock_omega_max_ev", "float"),
            "delta_frequency": Key("delta_frequency", "float"),
            "no_eps1": Key("haydock_no_eps1", "bool"),
            "lorentzian_broadening": Key("lorentzian_broadening", "bool"),
            "gaussian_broadening": Key("gaussian_broadening", "bool"),
            "polarization": Key("polarization", "floats"),
        }
    return _BSE_KEYS_CACHE

#: Deck keys the other BSE drivers also read (bse.exciton_bands, bse.bsemat_cli).  One deck serves them all, so a route of
#: this driver that does not read one of these leaves it alone.
_SHARED_KEYS = frozenset({
    "number_val_bands_fine", "number_cond_bands_fine", "highest_occupied_band",
    "band_degeneracy", "degeneracy_check_override", "degeneracy_tol_ry",
    "dipole_file", "dipole_position_fix", "number_eigenvalues", "solver",
    "solver_max_iter", "davidson_tol_mev", "number_iterations",
    "haydock_terminator", "haydock_tol",
    "energy_resolution", "omega_min_ev", "omega_max_ev", "delta_frequency", "no_eps1",
    "polarization", "lorentzian_broadening", "gaussian_broadening",
})

#: The Davidson settings ``full_bse_solver = davidson`` reads (with the shared
#: ``davidson_tol_mev`` and ``solver_max_iter``).
_FULL_DAVIDSON_DESTS = frozenset({
    "davidson_precond", "davidson_olsen", "davidson_eps_shift", "davidson_m_max",
    "davidson_tol_mev", "davidson_margin", "davidson_margin_tol_mev"})


def _detect_eqp_auto(input_file: str, params: dict, named: set) -> bool:
    """True when the deck uses automatic QP discovery (explicit ``auto``/``true`` or omitted in TOML ``[bse]``)."""
    if params.get("_toml_source"):
        try:
            from common.deck_toml import load_toml_deck
            raw = load_toml_deck(input_file)
            bse_tbl = raw.get("bse", {})
            exp_lower = {str(k).lower() for k in raw.get("expert", {})}
            if "eqp_corrections" in bse_tbl:
                val = bse_tbl["eqp_corrections"]
                return val is True or str(val).strip().lower() == "auto"
            if "bse" in raw and not (exp_lower & {"eqp_corrections", "eqp_co_corrections", "qp_rotations_file"}):
                return True
        except Exception:  # noqa: BLE001
            return False
        return False
    for key in ("eqp_corrections", "eqp_co_corrections"):
        if key in named:
            raw = str(params.get(key, "") or "").strip().lower()
            if raw in ("", "true", "yes", "on", "1", ".true.", "t"):
                return True
    return False


def _deck_settings(input_file, parser):
    """``(args, named)``: the settings the deck's BSE keys give, checked.

    ``named`` is the set of deck keys the deck names.  A deck key this driver
    cannot use refuses through ``parser.error``.
    """
    schema = _settings_parser()
    try:
        params, named = deck_params(input_file)
        refuse_retired_keys(params, named)
        refuse_retired_solver(params, named)
        args, named = read_settings(
            input_file, schema.parse_args([]), _bse_keys(),
            required=("number_val_bands_fine", "number_cond_bands_fine"),
            params=params, named=named)
        from gw.gw_config import require_deck_keys
        require_deck_keys(named, "band_request", "number_bands", "centroids_file",
                          error=DeckError)
        args.eqp = eqp_file(params, named, input_file)
        args.eqp_auto = _detect_eqp_auto(input_file, params, named)
        if args.degeneracy_check_override:
            if "band_degeneracy" in named and args.band_degeneracy != "off":
                raise DeckError("`degeneracy_check_override` is band_degeneracy = off; "
                                "the deck also sets band_degeneracy = "
                                f"{args.band_degeneracy}")
            args.band_degeneracy = "off"
        args.haydock_iter = (int(args.number_iterations)
                             if args.haydock and args.number_iterations else
                             _HAYDOCK_DEFAULT_ITER if args.haydock else 0)
        args.omega_max_auto = "omega_max_ev" not in named
        if not args.omega_max_auto and float(args.haydock_omega_max_ev) <= float(args.haydock_omega_min_ev):
            raise DeckError(
                f"`omega_max_ev` ({args.haydock_omega_max_ev}) must exceed "
                f"`omega_min_ev` ({args.haydock_omega_min_ev})"
            )
        if args.delta_frequency is not None:
            if float(args.delta_frequency) <= 0.0:
                raise DeckError(f"deck key `delta_frequency` must be > 0 eV, got {args.delta_frequency}")
            if not args.omega_max_auto:
                args.haydock_n_omega = omega_count(args.haydock_omega_min_ev,
                                                   args.haydock_omega_max_ev,
                                                   float(args.delta_frequency))
        _deck_dir = os.path.dirname(os.path.abspath(input_file))
        if args.dipole:
            from .bse_deck import resolve_dipole_path
            args.dipole, _ = resolve_dipole_path(_deck_dir, args.dipole)
        if args.qp_rotations:
            from .bse_deck import resolve_qp_rotations_file
            args.qp_rotations = resolve_qp_rotations_file(_deck_dir, args.qp_rotations)
        check_dipole_operator(params, named, args.dipole)
        check_fine_grid_keys(params, named)
        kernel = spin_kernel(params, named, _wfn_path_from_deck(input_file, params))
        args.rpa, args.spin_channel = not kernel["include_w"], kernel["channel"]
        args.kernel_label = kernel["label"]
        args.kernel_name = "spinor" if kernel["nspinor"] == 2 else kernel["channel"]
        note_extended_kernel(params, named, log)
    except DeckError as exc:
        parser.error(str(exc))
    return schema, args, named


def _wfn_path_from_deck(input_file: str, params=None) -> str:
    """Resolve ``wfn_file`` beside ``input_file`` without importing ``bse_window`` (JAX)."""
    input_dir = os.path.dirname(os.path.abspath(input_file))
    raw = params if params is not None else deck_params(input_file)[0]
    wfn_file = str(raw.get("wfn_file", "WFN.h5") or "WFN.h5").strip()
    return wfn_file if os.path.isabs(wfn_file) else os.path.join(input_dir, wfn_file)


def _cli_bootstrap(argv=None):
    """Parse CLI flags (zero HDF5/deck reads) and start runtime before ``RunSession``."""
    import sys
    parser = build_parser()
    raw = list(sys.argv[1:] if argv is None else argv)
    cli = parser.parse_args(raw)
    if cli.input is None:
        parser.error("Default run requires -i/--input.")
    _ensure_runtime()
    return raw, os.path.abspath(cli.report_file or "bse.out")


def _parse_args_timed(raw):
    """Parse deck settings + HDF5 spin-kernel check inside ``RunSession`` under ``bse.load`` timing."""
    import common.timing as _timing
    with _timing.section("bse.load"):
        return parse_args(raw)


def _parse_args_with_runtime(argv=None):
    """Parse CLI flags first (JAX-free ``--help``), start runtime, then read deck/HDF5."""
    raw, _ = _cli_bootstrap(argv)
    return parse_args(raw)


#: Haydock steps when ``haydock = true`` names no ``number_iterations``
#: (the Haydock default).
_HAYDOCK_DEFAULT_ITER = 200


def parse_args(argv=None):
    """``(route, args)``: the command line, then the deck's BSE keys, checked."""
    import sys
    parser = build_parser()
    raw = list(sys.argv[1:] if argv is None else argv)
    cli = parser.parse_args(raw)
    if cli.input is None:
        parser.error("Default run requires -i/--input.")
    schema, args, named = _deck_settings(cli.input, parser)
    args.input, args.px, args.py = cli.input, cli.px, cli.py
    args.report_file = cli.report_file
    if cli.out_prefix is not None:
        # --out-prefix P names the spectra P_*.dat and the Haydock files P_haydock*
        args.haydock_out_prefix = f"{cli.out_prefix}_haydock"
    args.deck_named = frozenset(named)
    by_key = key_of(_bse_keys())
    name = lambda dest: "eqp_corrections" if dest == "eqp" else by_key(dest)  # noqa: E731
    route = "lanczos"
    if args.eqp is not None and args.qp_rotations is not None:
        parser.error("eqp_corrections and qp_rotations_file are two descriptions "
                     "of the QP state: the first relabels DFT bands with diagonal "
                     "QP energies, the second rotates them into the eigenbasis of "
                     "H_QP; choose one")
    if args.tda:
        full_only = sorted(
            f"`{dest}`" for dest in ("full_bse_solver", "full_bse_instability")
            if getattr(args, dest) != schema.get_default(dest)
            or (dest == "full_bse_solver" and "full_bse_solver" in named))
        if full_only:
            parser.error(
                f"{', '.join(full_only)} {'is' if len(full_only) == 1 else 'are'} read "
                f"with full_bse = true only (the Tamm-Dancoff eigensolve is selected by "
                f"`solver`) and would be ignored; set full_bse = true or drop "
                f"{'it' if len(full_only) == 1 else 'them'}")
    else:
        # full_bse = true takes bse_solve.solve_bse_sharded -> bse_nontda.  Its
        # dense solve (full_bse_solver = dense, the reference) reads n_eig and the
        # kernel only; full_bse_solver = davidson (the default) reads
        # _FULL_DAVIDSON_DESTS too.
        # The same unread-key rule as above.
        full_davidson = args.full_bse_solver == "davidson"
        read = _FULL_DAVIDSON_DESTS if full_davidson else frozenset()
        unread = sorted(
            f"`{name(dest)}`"
            for dest in _FULL_DAVIDSON_DESTS
            if dest not in read and name(dest) not in _SHARED_KEYS
            and getattr(args, dest) != schema.get_default(dest))
        if unread:
            parser.error(
                f"{', '.join(unread)} {'is' if len(unread) == 1 else 'are'} not "
                f"read by full_bse_solver = dense (the dense structure-preserving solve "
                f"returns the lowest n_eig roots with no Davidson "
                f"iteration) and would be ignored; drop "
                f"{'it' if len(unread) == 1 else 'them'}, set full_bse_solver = davidson "
                f"for the full-BSE Davidson, or set full_bse = false "
                f"for the eigensolve that reads {'it' if len(unread) == 1 else 'them'}")
        # The keys other BSE drivers share are left alone by the rule above.  The
        # dense solve reads neither the iteration cap nor ``davidson_tol_mev``.
        shared_unread = []
        if not full_davidson:
            for dest in ("max_lanczos_iter", "davidson_tol_mev"):
                if getattr(args, dest) != schema.get_default(dest):
                    shared_unread.append((
                        name(dest), "the dense solve has no iteration; set "
                                    "full_bse_solver = davidson to read it, or drop it"))
        if shared_unread:
            parser.error(
                ", ".join(f"`{key}`" for key, _ in shared_unread)
                + f" {'is' if len(shared_unread) == 1 else 'are'} not read by full_bse = true"
                + ("" if full_davidson else " with full_bse_solver = dense")
                + " and would be ignored: "
                + "; ".join(f"`{key}`: {why}" for key, why in shared_unread))
        if not full_davidson and args.full_bse_instability != "refuse":
            parser.error(
                "`full_bse_instability` is read by full_bse_solver = davidson only: the "
                "dense solve refuses a K = [[A, B], [B*, A*]] that is not positive "
                "definite and has no continued solve; set full_bse_solver = davidson "
                "or drop it")
    if args.davidson_margin < 0:
        parser.error("davidson_margin must be >= 0")
    if (args.davidson_margin_tol_mev is not None
            and args.davidson_margin_tol_mev < args.davidson_tol_mev):
        parser.error("davidson_margin_tol_mev is a looser lock for the margin "
                     "roots: it must be >= davidson_tol_mev")
    if args.haydock_iter < 0:
        parser.error("number_iterations must be > 0")
    import math
    if not math.isfinite(float(args.haydock_tol)) or float(args.haydock_tol) < 0.0:
        parser.error("haydock_tol must be a finite number >= 0")
    if args.n_eig <= 0 and args.haydock_iter <= 0:
        parser.error("number_eigenvalues must be >= 1 unless haydock = true")
    if args.haydock_iter > 0:
        if not args.tda or args.dipole is None:
            parser.error("haydock = true runs the TDA Haydock recursion seeded "
                         "by the window dipoles: it needs the TDA (no full_bse) "
                         "and dipole_file")
        if args.rpa:
            parser.error("haydock = true runs the screened "
                         "recursion (D + w V - W): drop local_fields")
        if args.qp_rotations is not None:
            parser.error("haydock = true on a qp_rotations_file bundle is not "
                         "supported")
    if args.lorentzian_broadening and args.gaussian_broadening:
        parser.error("lorentzian_broadening and gaussian_broadening name two "
                     "profiles; keep one (the default is gaussian, as BerkeleyGW's "
                     "diagonalization)")
    args.spectrum_prefix = "absorption" if cli.out_prefix is None else cli.out_prefix
    if args.helicity_table and args.dipole is None:
        parser.error("helicity_table reports the per-state dipoles: it needs "
                     "dipole_file")
    return route, args


def settings_rows(args, *, source) -> tuple:
    """The BSE SETTINGS rows from the deck's BSE keys; ``source(*keys)`` says
    whether the deck names a key (``bse_deck.deck_source``)."""
    from common.report_blocks import Setting
    use_tda = args.tda
    include_w = not (args.rpa or not args.bse)
    basis_file = args.qp_rotations or args.eqp
    full_davidson = not use_tda and args.full_bse_solver == "davidson"
    rows = (
        Setting("full_bse", "off" if use_tda else "on", source("full_bse"),
                "Tamm-Dancoff Hermitian BSE" if use_tda else
                "full resonant-antiresonant BSE"),
        Setting("kernel", getattr(args, "kernel_name", "singlet") if include_w else "local_fields",
                source("spin_singlet", "spin_triplet", "local_fields", "spinor"),
                getattr(args, "kernel_label", "")),
        (Setting("full_bse_solver", "davidson", source("full_bse_solver"),
                 f"structure-preserving Davidson (paired trial vectors over the pair applier "
                 f"A X + B conj(X)): block of {int(args.n_eig)} roots + up to "
                 f"{int(args.davidson_margin)} margin, {args.davidson_precond} diagonal "
                 f"preconditioner paired as [D; -D]; no dense assembly")
         if full_davidson else
         Setting("solver", "dense" if not use_tda else
                 str(args.solver),
                 "derived" if not use_tda else source("solver"),
                 ("dense structure-preserving solve of the assembled A and B (host eigh); "
                  "no iteration, so no Davidson setting is read"
                  if not use_tda else
                  f"block of {int(args.n_eig)} roots + up to {int(args.davidson_margin)} "
                  f"margin, {args.davidson_precond} "
                  f"diagonal preconditioner; trial-stack matvec"))),
        (None if not use_tda and not full_davidson else   # the dense full solve has no stopping rule
         Setting("davidson_tol_mev", f"{float(args.davidson_tol_mev):g}",
                 source("davidson_tol_mev"),
                 "stop when every root's residual is below this (meV)")),
        (Setting("full_bse_instability", str(args.full_bse_instability),
                 source("full_bse_instability"),
                 "K = [[A, B], [B*, A*]] not positive definite: the run refuses with the "
                 "measured lam_min" if args.full_bse_instability == "refuse" else
                 "K = [[A, B], [B*, A*]] not positive definite: the solve continues, reports "
                 "the unstable roots and writes the positive ones above them")
         if full_davidson else None),
        Setting("qp_rotations_file" if args.qp_rotations else "eqp_corrections",
                os.path.basename(str(basis_file)) if basis_file else "none",
                source("qp_rotations_file", "eqp_corrections", "eqp_co_corrections"),
                "QP-rotated bands, eigenstates of the GW H_QP" if args.qp_rotations
                else "DFT bands, diagonal QP energies" if args.eqp
                else "DFT bands and energies"),
        Setting("band_degeneracy", str(args.band_degeneracy),
                source("band_degeneracy", "degeneracy_check_override"),
                f"tolerance {float(args.degeneracy_tol_ry) * RYD_TO_EV * 1.0e3:.3f} meV"),
    ) + ((Setting("number_iterations", str(int(args.haydock_iter)),
                  source("haydock", "number_iterations"),
                  f"Haydock eps2 ({'b1 b2 b3' if args.polarization is None else 'e'}) "
                  f"on the eigensolve's payload, "
                  f"eta {float(args.haydock_eta_ev):g} eV"),)
         if getattr(args, "haydock_iter", 0) else ())
    return tuple(row for row in rows if row is not None)


def _haydock_settings(args) -> dict | None:
    """The Haydock deck keys as ``_preview_lanczos``'s ``haydock`` bundle (None: off)."""
    if args.haydock_iter <= 0:
        return None
    auto_max = bool(getattr(args, "omega_max_auto", args.haydock_omega_max_ev is None))
    delta_ev = (None if getattr(args, "delta_frequency", None) is None
                else float(args.delta_frequency))
    return {"n_iter": int(args.haydock_iter), "polarization": args.polarization,
            "eta_ev": float(args.haydock_eta_ev),
            "omega_min_ev": float(args.haydock_omega_min_ev),
            "omega_max_ev": None if auto_max else float(args.haydock_omega_max_ev),
            "omega_max_auto": auto_max,
            "delta_ev": delta_ev,
            "n_omega": int(args.haydock_n_omega), "n_spin": int(args.haydock_n_spin),
            "no_eps1": bool(args.haydock_no_eps1),
            "terminator": bool(getattr(args, "haydock_terminator", True)),
            "tol": float(getattr(args, "haydock_tol", 1.0e-3)),
            "out_prefix": str(args.haydock_out_prefix)}


def _spectrum_settings(args) -> dict | None:
    """The absorption_eh/noeh settings (None without dipole_file); TDA and full BSE alike."""
    if args.dipole is None:
        return None
    import numpy as np
    auto_max = bool(getattr(args, "omega_max_auto", args.haydock_omega_max_ev is None))
    omega_min = float(args.haydock_omega_min_ev)
    delta_ev = (None if getattr(args, "delta_frequency", None) is None
                else float(args.delta_frequency))
    omega_max = None if auto_max else float(args.haydock_omega_max_ev)
    omegas_ev = (None if auto_max
                 else np.linspace(omega_min, omega_max, int(args.haydock_n_omega)))
    return {"polarization": args.polarization,
            "width_ev": float(args.haydock_eta_ev),
            "kind": "lorentzian" if args.lorentzian_broadening else "gaussian",
            "omega_min_ev": omega_min,
            "omega_max_ev": omega_max,
            "omega_max_auto": auto_max,
            "delta_ev": delta_ev,
            "n_omega": int(args.haydock_n_omega),
            "omegas_ev": omegas_ev,
            "no_eps1": bool(args.haydock_no_eps1),
            "prefix": args.spectrum_prefix}


def _file_rows(result, wfn_path, args):
    """The OUTPUT FILES rows: what the run read and wrote."""
    rows = [("GW/BSE restart", "read", result["restart_file"]),
            ("wavefunctions", "read", wfn_path)]
    if result.get("centroids_file"):
        rows.append(("centroid coordinates", "read", result["centroids_file"]))
    rows += [(label, "written", path) for label, path in (
        ("exciton eigenvectors", result["eigenvector_file"]),
        ("exciton gradient", result.get("gradient_file")),
        ("Haydock absorption", result["haydock_file"])) if path]
    rows += [("exciton energies", "written", path)
             for path in result["roots_files"]]
    rows += [("window transitions", "written", path)
             for path in result.get("noeh_files", ())]
    rows += [("absorption spectrum", "written", path)
             for path in result.get("spectrum_files", ())]
    rows += [("Haydock absorption", "written", path)
             for path in result.get("haydock_files", ())]
    dipole = getattr(args, "dipole", None)
    rows += [(label, "read", path) for label, path in (
        ("dipole matrix elements", dipole),
        ("QP corrections", args.eqp),
        ("QP rotations", args.qp_rotations)) if path]
    rows.append(("input deck", "read", args.input))
    return rows


def _estimate_bse_n_mu(
    params: dict, args, *, restart_file: str | None = None, mesh=None,
) -> int:
    """Delegate to canonical ``bse.bse_io.estimate_restart_n_mu`` (rank-0 read + broadcast)."""
    from .bse_io import estimate_restart_n_mu
    return estimate_restart_n_mu(params, args, restart_file=restart_file, mesh=mesh)


def _estimate_bse_htransform_dims(
    input_file: str,
    wfn,
    args,
    *,
    restart_file: str | None,
    n_mu_est: int,
) -> tuple[int | None, int | None, int]:
    """Fast host-only estimate of ``(ht_nb_fit, ht_rank, wfn_fi_q_chunk)`` for densified BSE MEMORY PLAN."""
    try:
        import math
        from file_io.restart_bundle import read_downfold_provenance
        from gw.gw_config import read_lorrax_input, resolve_band_request
        from isdf.galerkin import KMEANS_ABOVE, htransform_node_budget
        from .bse_densify import _resolve_coarse_valence_window, coarse_conduction_count

        cfg = read_lorrax_input(input_file)
        resolve_band_request(cfg, wfn, lambda *_a, **_kw: None)
        is_downfolded = (
            restart_file is not None
            and os.path.isfile(str(restart_file))
            and read_downfold_provenance(str(restart_file)) is not None
        )
        cfg = _resolve_coarse_valence_window(
            cfg,
            wfn=wfn,
            n_val=int(args.n_val),
            qp_rotations_file=getattr(args, "qp_rotations", None),
            is_downfolded=bool(is_downfolded),
            htransform_a_band=None,
            log_fn=lambda *_a, **_kw: None,
        )
        nc_coarse = coarse_conduction_count(
            cfg, int(args.n_cond), log_fn=lambda *_a, **_kw: None,
        )
        nval_fit = int(cfg.get("nval") or int(args.n_val))
        ncond_fit = (int(nc_coarse) if nc_coarse is not None
                     else int(cfg.get("ncond") or int(args.n_cond)))
        ht_nb_fit = max(int(args.n_val) + int(args.n_cond), nval_fit + ncond_fit)
        nspinor = int(getattr(wfn, "nspinor", 1) or 1)
        nelec = int(getattr(wfn, "nelec", 0) or 0)
        b0 = max(0, nelec - nval_fit) if nelec > 0 else 0
        atom_types = getattr(wfn, "atom_types", None)
        n_atoms = (int(len(atom_types))
                   if atom_types is not None and len(atom_types) > 0 else None)
        fft_grid = getattr(wfn, "fft_grid", None)
        n_rtot = (int(math.prod(int(x) for x in fft_grid))
                  if fft_grid is not None else None)
        budget_cap = n_rtot if bool(is_downfolded) else int(n_mu_est)
        budget = htransform_node_budget(
            n_bands=ht_nb_fit,
            nspinor=nspinor,
            n_atoms=n_atoms,
            cell_volume=getattr(wfn, "cell_volume", None),
            n_semicore=0.0,
            refined=(b0 == 0),
            max_nodes=budget_cap,
        )
        want = int(budget.n_nodes)
        if not bool(is_downfolded) and int(n_mu_est) <= KMEANS_ABOVE * want:
            n_nodes_est = int(n_mu_est)
        else:
            n_nodes_est = want
        ht_rank = max(1, n_nodes_est * nspinor)
        q_chunk = int(cfg.get("wfn_fi_q_chunk") or 0)
        return ht_nb_fit, ht_rank, q_chunk
    except Exception:  # noqa: BLE001
        return None, None, 0


def _report_environment(report, args):
    """Open the wavefunction and emit METHOD, INPUT FILES, WAVEFUNCTIONS, MEMORY PLAN."""
    _ensure_runtime()
    import common.timing as _timing
    import numpy as np
    from common.memory_plan import build_bse_memory_plan, device_memory_limits
    from wfn_loader import WfnLoader
    with _timing.section("bse.load"):
        return _report_environment_body(report, args, np, build_bse_memory_plan,
                                        device_memory_limits, WfnLoader)


def _report_environment_body(report, args, np, build_bse_memory_plan,
                             device_memory_limits, WfnLoader):
    wfn_path = _wfn_path_from_deck(args.input)
    wfn = WfnLoader(wfn_path, mesh=RUNTIME.mesh)
    try:
        from .bse_window import refuse_metallic_bse_wfn
        refuse_metallic_bse_wfn(wfn, where="bse_jax")
        sym = wfn.symmetry()
        params = _read_deck_params_or_empty(
            args.input, where="_report_environment_body", strict_existing=True,
        )
        deck_mem_gb = float(params.get("memory_per_device_gb") or 0.0)
        from common.gpu_utils import resolve_device_budget_gb
        resolve_device_budget_gb(deck_mem_gb)
        # Best-effort background NVRTC prewarm on BSE k-grid right at WFN open
        # (matches gw_jax.py so BSE overlaps header/kfft precompile with loading).
        try:
            from ffi import fft as _ffi_fft
            _ns_pw = int(getattr(wfn, "nspinor", 1) or 1)
            _coarse_pw = tuple(int(x) for x in wfn.kgrid)
            _pw_grids = [_coarse_pw]
            _kf_raw = params.get("kgrid_fine")
            if _kf_raw:
                _kf_toks = [int(t) for t in str(_kf_raw).replace(",", " ").split()]
                if len(_kf_toks) == 3 and min(_kf_toks) >= 1:
                    _fine_pw = tuple(_kf_toks)
                    if _fine_pw != _coarse_pw:
                        _pw_grids.append(_fine_pw)
            for _pw_kgrid in _pw_grids:
                _ffi_fft.prewarm_bse_kgrid(
                    RUNTIME.mesh, _pw_kgrid, ns=_ns_pw, leader_partition=True,
                    n_val=int(args.n_val), n_cond=int(args.n_cond), tda=bool(args.tda),
                    include_outer_decode=True,
                )
        except Exception as _pw_exc:  # noqa: BLE001
            log.debug(f"[bse] NVRTC k-grid prewarm skipped: {_pw_exc}")
        from common.input_preflight import InputFileSpec, validate_input_files
        from common.report_blocks import symmetry_inline_text

        kgrid_fine = params.get("kgrid_fine")
        kshift_fine = params.get("kgrid_fine_shift", "")
        report.heading("Method")
        report.emit_lines(kv_block_lines(bse_method_rows(
            args, kgrid_coarse=tuple(int(x) for x in wfn.kgrid),
            kgrid_fine=kgrid_fine, kshift_fine=kshift_fine,
        )))
        # Upfront INPUT FILES preflight right before WAVEFUNCTIONS (WFN.h5).
        _in_dir = os.path.dirname(os.path.abspath(args.input))
        _n_occ_req = int(args.n_occ) if getattr(args, "n_occ", None) is not None else int(getattr(wfn, "nelec", 0) or 0)
        _min_b = (_n_occ_req + int(args.n_cond)) if _n_occ_req > 0 else None
        _grid = tuple(int(x) for x in wfn.kgrid)
        _nb_wfn = int(np.asarray(wfn.energies).shape[-1])
        _specs: list[InputFileSpec] = [
            InputFileSpec("input deck", args.input, kind="deck", required=True),
            InputFileSpec("wavefunctions", str(wfn_path), kind="wfn", required=True,
                          note=f"{_grid[0]}x{_grid[1]}x{_grid[2]} ({int(sym.nk_red)} IBZ), {_nb_wfn} bands"),
        ]
        from file_io.commit_state import rank0_read_payload

        def _resolve_rst():
            try:
                return _find_restart_file(args.input)
            except (FileNotFoundError, OSError, ValueError):
                return None

        _rst_path = rank0_read_payload(
            args.input, stage="bse.find_restart_file", read=_resolve_rst,
        )
        _specs.append(InputFileSpec(
            "GW/BSE restart", _rst_path, kind="restart", required=True,
            need_W=not (bool(args.rpa) or not bool(args.bse)),
        ))
        _cent_raw = params.get("centroids_file")
        if _cent_raw:
            _cent_p = _cent_raw if os.path.isabs(str(_cent_raw)) else os.path.join(_in_dir, str(_cent_raw))
            _specs.append(InputFileSpec("ISDF centroids", _cent_p, kind="centroids", required=True))
        if args.eqp:
            _specs.append(InputFileSpec(
                "QP corrections", str(args.eqp), kind="eqp", required=True,
                min_bands=_min_b, expected_nk=int(sym.nk_tot),
            ))
        if args.qp_rotations:
            _specs.append(InputFileSpec(
                "QP rotations", str(args.qp_rotations), kind="qp_rotations", required=True,
                min_bands=_min_b,
            ))
        if args.dipole:
            _specs.append(InputFileSpec(
                "dipole matrix elements", str(args.dipole), kind="dipole", required=True,
                min_bands=_min_b, expected_nk=int(sym.nk_tot),
                expected_nspinor=int(getattr(wfn, "nspinor", 1) or 1),
            ))
        report.input_files_card(validate_input_files(_specs, strict=True, stage="bse.input_preflight"))
        report.electronic_structure(
            wfn=wfn, sym=sym, source_name=os.path.basename(str(wfn_path)),
            sys_dim=params.get("sys_dim"), include_time_reversal=False,
            extra_rows=(("symmetries", symmetry_inline_text(sym)),),
        )
        budget_b, limit_b, total_b, backend, mesh_shape = device_memory_limits(report.runtime)
        n_mu_est = _estimate_bse_n_mu(
            params, args, restart_file=_rst_path,
            mesh=getattr(report.runtime, "mesh", None),
        )
        kgrid_coarse = tuple(int(x) for x in wfn.kgrid)
        kgrid_fine_t = None
        nk_coarse = int(sym.nk_tot)
        nk_bse = nk_coarse
        densified = False
        if kgrid_fine:
            try:
                parts = [int(x) for x in str(kgrid_fine).replace(",", " ").split()[:3]]
                if len(parts) == 3:
                    kgrid_fine_t = (parts[0], parts[1], parts[2])
                    nk_bse = parts[0] * parts[1] * parts[2]
                    densified = nk_bse > nk_coarse
            except Exception as exc:  # noqa: BLE001
                log.debug("kgrid_fine estimate parse skipped: %s", exc)
        ht_nb_fit = ht_rank = None
        wfn_fi_q_chunk = 0
        if densified:
            ht_nb_fit, ht_rank, wfn_fi_q_chunk = _estimate_bse_htransform_dims(
                args.input, wfn, args, restart_file=_rst_path, n_mu_est=n_mu_est,
            )
        m_max_est = int(args.davidson_m_max or max(10 * int(args.n_eig), 2 * (int(args.n_eig) + int(args.davidson_margin))))
        plan = build_bse_memory_plan(
            nk_bse=nk_bse, n_val=int(args.n_val), n_cond=int(args.n_cond),
            n_mu=n_mu_est, nspinor=int(getattr(wfn, "nspinor", 1) or 1),
            tda=bool(args.tda), n_roots=int(args.n_eig), max_subspace=m_max_est,
            mesh_shape=mesh_shape, budget_bytes=budget_b, limit_bytes=limit_b,
            total_bytes=total_b, backend=backend,
            include_w=not (bool(args.rpa) or not bool(args.bse)),
            densified=densified,
            nk_coarse=nk_coarse if densified else None,
            ht_nb_fit=ht_nb_fit,
            ht_rank=ht_rank,
            wfn_fi_q_chunk=wfn_fi_q_chunk,
            kgrid_coarse=kgrid_coarse if densified else None,
            kgrid_fine=kgrid_fine_t if densified else None,
        )
        report.memory_plan(plan)
        report.environment(wfn=wfn, lines=(
            "Transition data: distributed band and centroid blocks on X x Y",
            "Eigensolve path: " + (
                policy(args.solver, ("davidson",)) if args.tda else
                "structure-preserving Davidson, full BSE" if args.full_bse_solver == "davidson"
                else "dense structure-preserving solve, full BSE"),
            "Eigenvectors   : " + (
                "written to a separate numerical artifact"
                + (" with per-state dipoles <0|r|S>" if args.dipole else "")
                + (" and their in-plane helicity table" if args.helicity_table
                   else "")
                if args.write_eigs is not None else "not requested"),
        ))
    except BaseException:
        wfn.close()
        raise
    return wfn_path, wfn, sym


def _run_bse_with_wfn(report, args, use_tda, wfn, sym):
    with wfn:
        return _preview_lanczos(
            args.input,
            args.n_val,
            args.n_cond,
            n_eig=args.n_eig,
            write_eigs=args.write_eigs,
            write_noeh_transitions=bool(args.write_noeh_transitions),
            dipole_file=args.dipole,
            dipole_position_fix=args.dipole_position_fix,
            helicity_table=args.helicity_table,
            max_lanczos_iter=args.max_lanczos_iter,
            include_W=not (args.rpa or not args.bse),
            eqp_file=args.eqp,
            qp_rotations_file=args.qp_rotations,
            n_occ=args.n_occ,
            davidson_m_max=args.davidson_m_max,
            davidson_precond=args.davidson_precond,
            davidson_olsen=args.davidson_olsen,
            davidson_eps_shift=args.davidson_eps_shift,
            davidson_tol_mev=args.davidson_tol_mev,
            davidson_margin=args.davidson_margin,
            davidson_margin_tol_mev=args.davidson_margin_tol_mev,
            degeneracy_mode=args.band_degeneracy,
            degeneracy_tol_ry=args.degeneracy_tol_ry,
            tda=use_tda,
            haydock=_haydock_settings(args),
            spectrum=_spectrum_settings(args),
            cell_volume=float(wfn.cell_volume),
            kgrid=tuple(int(n) for n in wfn.kgrid),
            report=report,
            full_bse_solver=args.full_bse_solver,
            full_bse_instability=args.full_bse_instability,
            exchange_channel=getattr(args, "spin_channel", None),
            exciton_weights=args.exciton_weights,
            sym=sym,
            wfn=wfn,
        )


def main(argv=None) -> int:
    raw, report_path = _cli_bootstrap(argv)

    # Non-TDA (full BSE) now flows through the same preview via the
    # ``solve_bse_sharded(tda=False)`` dispatch -> ``bse_nontda`` (structure-
    # preserving definite-pencil / product solve).  TDA stays the default.
    with RunSession(RUNTIME, "bse", ScientificProductionReport, report_path,
                    stages=_STAGES, driver="bse",
                    purpose="Bethe-Salpeter eigensolve") as run:
        _, args = _parse_args_timed(raw)
        # Omitted --px/--py = the run's canonical square mesh, not 1x1.  A shape
        # that is not the job's refuses here, above the solve.
        mesh_xy = _resolve_mesh(args.px, args.py)
        args.px, args.py = tuple(int(n) for n in mesh_xy.devices.shape)
        use_tda = args.tda
        run._stages = _bse_stages(args)
        report = run.report
        report.begin(input_file=args.input)
        report.devices(mesh_role="BSE transition axes c x v")
        report.flags(deck_flag_rows(args.input) if report._verbose() else ())
        wfn_path, wfn, sym = _report_environment(report, args)
        result = _run_bse_with_wfn(report, args, use_tda, wfn, sym)
        run.complete(files=_file_rows(result, wfn_path, args))
    return 0


def cli_main(argv=None) -> int:
    """CLI entry point: validate argv before runtime startup, then run and finalize."""
    from runtime.cli_seam import refuse_bad_argv
    refuse_bad_argv(build_parser(), argv)
    from runtime import run_main_and_finalize
    rc = run_main_and_finalize(main, argv)
    return 0 if rc is None else int(rc)


if __name__ == "__main__":
    cli_main()
