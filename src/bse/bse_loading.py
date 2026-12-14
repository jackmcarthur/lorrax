"""BSE window, padding and head assembly on the shared bundle reader."""
from __future__ import annotations

from functools import lru_cache
import os
from typing import Optional

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.collectives import device_put_process_local
import common.timing as timing
from runtime.padding import padded_mu_extent
from common.band_degeneracy import (DEFAULT_MODE, DEGENERACY_TOL_RY,
                                    resolve_band_window)

from .bse_densify import (_interpolate_bse_data_to_grid,
                          _read_lorrax_input_quietly, _resolve_kgrid_fine,
                          _resolve_kgrid_fine_shift,
                          resolve_w_head_densify)
from .bse_head import _inject_q0_head, _resolve_head_params
from .bse_preconditioner import (compute_pair_amplitude_sharded,
                                 exchange_spin_weight)
from .bse_window import (PAD_EPS_GUARD_RY, _log0, _parse_wfn_path, resolve_n_occ,
                         assert_bse_window_in_zeta_training)
from common.log import get_logger

log = get_logger(__name__)


_HOIST_M_MAX_BYTES_PER_RANK = 256 << 20


def should_hoist_pair_amplitude(
    nk: int,
    nv: int,
    nc: int,
    n_mu: int,
    mesh_xy,
    *,
    coupling_legs: bool = False,
) -> bool:
    """Decide whether to hoist ``M(k,c,v,mu)`` or use factorized TDA exchange.

    Always returns ``True`` when ``coupling_legs=True`` (full non-TDA BSE) or
    when ``LORRAX_BSE_FACTORIZED_EXCHANGE=0``. Returns ``False`` when
    ``LORRAX_BSE_FACTORIZED_EXCHANGE=1`` or when hoisted ``M`` exceeds
    256 MiB/rank (e.g. ``MoS2 8x8`` 256x256 at P=16 where ``M`` is 26.6 GB/rank).
    """
    if coupling_legs:
        return True
    env = os.environ.get("LORRAX_BSE_FACTORIZED_EXCHANGE", "").strip().lower()
    if env in ("0", "false", "no", "off"):
        return True
    if hasattr(mesh_xy, "shape"):
        px = int(mesh_xy.shape["x"])
        py = int(mesh_xy.shape["y"])
        if (int(nc) % px != 0 or int(nv) % py != 0
                or int(n_mu) % px != 0 or int(n_mu) % py != 0):
            return True
        ranks = max(1, px * py)
    else:
        ranks = max(1, int(getattr(mesh_xy, "size", mesh_xy)))
    if env in ("1", "true", "yes", "on"):
        return False
    m_bytes_per_rank = 16.0 * int(nk) * int(nv) * int(nc) * int(n_mu) / ranks
    return m_bytes_per_rank <= float(_HOIST_M_MAX_BYTES_PER_RANK)


@lru_cache(maxsize=16)
def _post_load_prep_jit(
    mesh_xy: Mesh,
    pad_v: int,
    pad_c: int,
    coupling_legs: bool,
    hoist_m: bool = True,
):
    """Fused post-load preparation: band-axis zero-padding, Y-reshard, and M or factorized slices."""
    sh_x = NamedSharding(mesh_xy, P(None, None, None, "x"))
    sh_y = NamedSharding(mesh_xy, P(None, None, None, "y"))
    sh_m = NamedSharding(mesh_xy, P(None, "x", "y", None))

    if coupling_legs:
        def _prep_full(pv, pc):
            if pad_v:
                pv = jnp.pad(pv, ((0, 0), (0, pad_v), (0, 0), (0, 0)))
            if pad_c:
                pc = jnp.pad(pc, ((0, 0), (0, pad_c), (0, 0), (0, 0)))
            pv_y = jax.lax.with_sharding_constraint(pv, sh_y)
            pc_y = jax.lax.with_sharding_constraint(pc, sh_y)
            M = compute_pair_amplitude_sharded(pc, pv_y, mesh_xy)
            return pv, pc, pv_y, pc_y, M

        return jax.jit(_prep_full, in_shardings=(sh_x, sh_x),
                       out_shardings=(sh_x, sh_x, sh_y, sh_y, sh_m))

    if hoist_m:
        def _prep_tda(pv, pc):
            if pad_v:
                pv = jnp.pad(pv, ((0, 0), (0, pad_v), (0, 0), (0, 0)))
            if pad_c:
                pc = jnp.pad(pc, ((0, 0), (0, pad_c), (0, 0), (0, 0)))
            pv_y = jax.lax.with_sharding_constraint(pv, sh_y)
            M = compute_pair_amplitude_sharded(pc, pv_y, mesh_xy)
            return pc, pv_y, M

        return jax.jit(_prep_tda, in_shardings=(sh_x, sh_x),
                       out_shardings=(sh_x, sh_y, sh_m))

    sh_c_y_cx = NamedSharding(mesh_xy, P(None, "x", None, "y"))
    sh_v_x_vy = NamedSharding(mesh_xy, P(None, "y", None, "x"))

    def _prep_tda_factorized(pv, pc):
        if pad_v:
            pv = jnp.pad(pv, ((0, 0), (0, pad_v), (0, 0), (0, 0)))
        if pad_c:
            pc = jnp.pad(pc, ((0, 0), (0, pad_c), (0, 0), (0, 0)))
        pv_y = jax.lax.with_sharding_constraint(pv, sh_y)
        pc_y_cx = jax.lax.with_sharding_constraint(pc, sh_c_y_cx)
        pv_x_vy = jax.lax.with_sharding_constraint(pv, sh_v_x_vy)
        return pc, pv_y, pc_y_cx, pv_x_vy

    return jax.jit(_prep_tda_factorized, in_shardings=(sh_x, sh_x),
                   out_shardings=(sh_x, sh_y, sh_c_y_cx, sh_v_x_vy))


def refuse_zero_head_densify(whead_ry_bohr3: float, fine_grid) -> None:
    """GATE kgrid_fine_zero_head: a densified W needs a nonzero q -> 0 head.

    On the fine grid the srlr model restores the small-q attraction at every
    fine q != 0, while the Gamma head is scaled to the bundle's own whead; with
    whead = 0 (GW head_correction = off) the QP energies keep no head and the
    neutral-excitation cancellation breaks (NiO 4^3 -> 12^3: d-d -0.42 eV
    against the head-on bundle, an a/n drift).
    """
    if float(whead_ry_bohr3) == 0.0:
        raise ValueError(
            f"GATE kgrid_fine_zero_head: got kgrid_fine = {tuple(fine_grid)} on an "
            f"ISDF tensor file whose screened head whead = 0 (GW head_correction = "
            f"off); want a head-on GW run.  why: the fine grid adds back the small-q "
            f"attraction but not the head in the QP energies, so excitons sink as "
            f"1/N_k^(1/3).  fix: rerun GW with head_correction on, or solve on the "
            f"GW grid (no kgrid_fine).")


def require_band_counts(n_val, n_cond, n_occ: int, nb_total: int) -> tuple[int, int]:
    """GATE bse_band_count: the window asked for must fit in the ISDF tensor file.

    ``n_val`` valence bands below the ``n_occ``-th and ``n_cond`` conduction
    bands above it, out of the file's ``nb_total`` bands.  ``None`` takes every
    band the file holds on that side (the GW chi0 window of the ladder and the
    W(0) cross-check).  A count above what the file holds is refused, not cut:
    the band count a result is reported with must be the one solved.
    """
    have_v, have_c = int(n_occ), int(nb_total) - int(n_occ)
    n_val = have_v if n_val is None else int(n_val)
    n_cond = have_c if n_cond is None else int(n_cond)
    if n_val > have_v or n_cond > have_c:
        raise ValueError(
            f"GATE bse_band_count: got {n_val} valence and {n_cond} conduction bands "
            f"(number_val_bands_fine / number_cond_bands_fine; number_val_bands / "
            f"number_cond_bands for the kernel export); the ISDF tensor file holds "
            f"{int(nb_total)} bands with {have_v} occupied, so at most {have_v} valence "
            f"and {have_c} conduction bands.  why: the band count a result is reported "
            f"with must be the one solved; cutting it to what the file holds would "
            f"make a band-convergence statement from the input file false.  fix: ask for at most {have_v} valence "
            f"and {have_c} conduction bands, or rerun GW with more bands.")
    return n_val, n_cond


def require_q0_head(restart_file, input_file, *, head_vector: bool, cell_volume,
                    vhead, whead, w_series: str = "w_rpa") -> None:
    """GATE bse_q0_head: every piece of the q = 0 head the run takes must resolve.

    ``vhead`` / ``whead`` are the resolved scalars, ``None`` when missing and
    ``False`` when this load does not take that channel (no exchange head
    asked for; no screened direct term).  A file written by the current GW
    code always holds ``G0_mu_nu`` and, beside a stored W0, ``vhead`` and
    ``whead``; a GW run with ``head_correction = off`` writes them as zeros,
    which is a head-less run and passes (:func:`q0_head_absent_text`).  So a
    missing piece is an old, partial or hand-made file, or an unreadable WFN,
    and the head the GW run used cannot be reproduced here.
    """
    missing, fixes = [], []
    if not head_vector:
        missing.append("the ISDF G = 0 vector G0_mu_nu")
        fixes.append("rewrite the ISDF tensor file with the current GW code (it always "
                     "writes G0_mu_nu)")
    else:
        if cell_volume is None:
            missing.append("the cell volume (wfn_file = "
                           f"{_parse_wfn_path(input_file) if input_file else '?'} "
                           "could not be read)")
            fixes.append("point wfn_file at the GW run's readable WFN.h5")
        absent = [name for name, value in (("vhead", vhead), (
            "whead" if w_series == "w_rpa" else "whead_ladder", whead)) if value is None]
        if absent:
            missing.append(" and ".join(absent) + " (no input-file override, none in "
                           "the ISDF tensor file)")
            fixes.append("rerun GW with write_restart_tensors = true so the head is "
                         "written beside W0, or give vhead / whead_0freq in the input "
                         "file (the GW run's values, from its report)")
    if missing:
        raise ValueError(
            f"GATE bse_q0_head: got {restart_file} without {'; '.join(missing)}; want "
            f"the q = 0 head the GW run used.  why: the head is the whole q -> 0 part of "
            f"the exchange (vhead) and of the screened direct term (whead / (Omega N_k)); "
            f"without it the binding energies are not those of the GW run's interaction.  "
            f"fix: {'; '.join(fixes)}.")


def q0_head_absent_text(vhead, whead, head_src: str):
    """The report text of a run with no q = 0 head, or ``None`` when it has one.

    No head: every channel taken is exactly zero, which is what a GW run with
    ``head_correction = off`` writes (``gw.head_correction.HeadResolver.at``).
    """
    used = [complex(vhead)] if vhead is not None else []
    if whead is not None:
        used.append(complex(np.asarray(whead).reshape(-1)[0]))
    if not used or any(value != 0 for value in used):
        return None
    if "deck" in str(head_src):
        return "no q = 0 head: the input file sets vhead / whead_0freq to zero"
    return ("no q = 0 head: the GW run was made without it (head_correction = off; "
            "the ISDF tensor file holds a zero head)")


def no_w_operand(mesh_xy: Mesh) -> jax.Array:
    """The W slot of a kernel without the screened direct term: a (p_x, p_y, 1, 1, 1)
    zero tile at ``P('x','y',None,None,None)``.  No matvec reads it (``kernel='rpa'``
    traces no W term); it only fills the signature, so no W tile is resident."""
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    return device_put_process_local(
        np.zeros((px, py, 1, 1, 1), dtype=np.complex128),
        NamedSharding(mesh_xy, P("x", "y", None, None, None)))


def _pad_last_axis(x: jax.Array, target: int) -> jax.Array:
    pad = target - x.shape[-1]
    if pad <= 0:
        return x
    pad_width = [(0, 0)] * x.ndim
    pad_width[-1] = (0, pad)
    return jnp.pad(x, pad_width, mode="constant")


def _pad_last_two_axes(x: jax.Array, target: int) -> jax.Array:
    pad0 = target - x.shape[-2]
    pad1 = target - x.shape[-1]
    if pad0 <= 0 and pad1 <= 0:
        return x
    pad_width = [(0, 0)] * x.ndim
    pad_width[-2] = (0, max(0, pad0))
    pad_width[-1] = (0, max(0, pad1))
    return jnp.pad(x, pad_width, mode="constant")


def _pad_first_two_axes(x: jax.Array, target: int) -> jax.Array:
    pad0 = target - x.shape[0]
    pad1 = target - x.shape[1]
    if pad0 <= 0 and pad1 <= 0:
        return x
    pad_width = [(0, 0)] * x.ndim
    pad_width[0] = (0, max(0, pad0))
    pad_width[1] = (0, max(0, pad1))
    return jnp.pad(x, pad_width, mode="constant")
















# ---------------------------------------------------------------------------
# SlabIO transport for the sharded BSE loader
# ---------------------------------------------------------------------------
# The tile geometry below is DELIBERATELY the tile geometry the serial readers
# compute.  The memory contract is unchanged and is the point: per-rank tiles,
# nothing larger than one rank's tile materialised anywhere, no allgather (an
# allgather is a refusal, not a fallback — owner ruling 2026-08-05).  Only who
# moves the bytes changes.  The serial readers are memory-correct and ~17x
# slower (0.17 GiB/s at P=4, CLAIMS 76, against 2.919 GiB/s for the phdf5 tile
# path at 16 ranks, CLAIMS 69): serial POSIX h5py issues one rank's W_q tile as
# nq × μ/px short row-runs, one at a time, with no collective buffering.
#
# SlabIO needs the phdf5 FFI and refuses outright where it is unavailable —
# there is no router and no allgather tier left to hand back — so the serial
# readers stay reachable as the only fallback.














def load_bse_data_from_restart_sharded(
    restart_file: str,
    n_val: Optional[int] = 4,
    n_cond: Optional[int] = 4,
    fermi_energy: float = 0.0,
    mesh_xy: Optional[Mesh] = None,
    pad_bands: bool = True,
    use_nohead: bool = False,
    *,
    input_file: Optional[str] = None,
    cell_volume: Optional[float] = None,
    n_occ: Optional[int] = None,
    inject_head: bool = True,
    inject_w_head: bool | None = None,
    load_v_full: bool = False,
    load_v_qirr: bool = False,
    native_grid_only: bool = False,
    kgrid_fine=None,
    w_head_densify=None,
    w_head_gamma_cell: str = "fine",
    degeneracy_mode: str = DEFAULT_MODE,
    degeneracy_tol_ry: float = DEGENERACY_TOL_RY,
    distrib_la_batched_route: str | None = None,
    htransform_a_band: int | None = None,
    htransform_rank_record_fn=None,
    htransform_quality_record_fn=None,
    eqp_file: Optional[str] = None,
    qp_rotations_file: Optional[str] = None,
    velocity_file: Optional[str] = None,
    velocity_full_window: bool = False,
    velocity_pair_rule: str = "mask",
    velocity_pair_gap_ev: float = 0.05,
    velocity_position_fix: bool = False,
    q0_head: str = "rank1",
    need_W: bool = True,
    coupling_legs: bool = True,
    exchange_channel: str | None = None,
    w_series: Optional[str] = None,
    sym=None,
    wfn=None,
) -> dict:
    """Load BSE tensors from canonical gw_jax restart state (psi_parent_y/enk_full).

    ``n_val`` / ``n_cond`` above what the file holds are refused
    (:func:`require_band_counts`); ``None`` takes every band on that side.

    ``exchange_channel`` is recorded in the returned plain-array bundle.
    None resolves the existing optical deck choice, or singlet without a
    deck. Density-screening callers explicitly select charge singlet; they
    do not inherit an optical triplet choice from a shared input file.

    ``need_W=False`` (a kernel without the screened direct term: the RPA,
    ``local_fields``) never reads, rebuilds or densifies W: ``data["W_q"]`` is
    :func:`no_w_operand`, a (p_x, p_y, 1, 1, 1) zero tile in W's sharding that
    fills the matvec signature's slot, ``data["w_loaded"]`` is False, and the
    screened q = 0 head is not taken (``whead`` belongs to W).  A bundle with no
    W0 then loads too.

    ``coupling_legs=False`` (a TDA consumer) returns ``psi_c_Y`` and
    ``psi_v_X`` as ``None``: the TDA matvec reads ψ_c on 'x' and ψ_v on 'y'
    alone, so the two other layouts (each N_k·n·n_s·N_μ/√P per rank) are
    dropped once ``M`` is built.  The coupling block (full BSE) needs them.

    ``qp_rotations_file`` (``qp_rotations_file``) puts the window in the GW
    run's QP basis (``bse.bse_qp_rotation``): the window is resolved on the
    QP ladder, ψ is read for the whole rotation block and rotated, eq. (2),
    and ε are the matched QP energies.  ``data["qp_rotation"]`` carries the
    window's U columns for the dipoles; it is ``None`` on the DFT basis.

    ``kgrid_fine`` (``(nx,ny,nz)`` / ``"nx ny nz"`` / ``None``) turns on
    fine-grid densification: when set and DIFFERENT from the coarse restart
    grid, the ENTIRE bundle (ψ, QP ε, V_Q exchange, W direct) is interpolated
    onto that grid via :func:`_interpolate_bse_data_to_grid` BEFORE returning,
    so every downstream solver runs on the fine grid transparently.  When
    ``None`` the value is read from the cohsex.in ``kgrid_fine`` key (via
    ``input_file``); unset or == the coarse grid → the coarse bundle is
    returned byte-identically (fast path untouched).
    ``native_grid_only=True`` loads the restart grid without consulting BSE
    fine-grid/shift settings. The GW density ladder uses this to preserve
    the native GW response grid even when the deck also configures a later
    interpolated optical calculation. Optical readers keep the default False.

    ``eqp_file`` (``eqp_corrections``) enters the htransform on the densified path, so
    the fine ε are quasiparticle; ``data["densified"]`` tells the caller
    whether it still owes the coarse QP re-slice
    (``bse_window.apply_eqp_and_reslice_bands``).

    ``velocity_file`` (``dipole_file``) is read only on the densified path: the
    coarse WFN's ``dipole.h5``, carried through the same htransform as ψ, and
    ``data["dipoles"]`` holds the window dipoles in the fine ψ gauge
    (``bse_densify.densified_dipoles``).  Off it, the driver slices the file
    itself (``absorption_common.window_dipoles``).  ``velocity_full_window``
    also keeps the velocity over every window pair and its own band
    energies (``data["dipoles"]["v_window"]``, ``["e_dft_window"]``), which
    the TD-aGW system builder (``tdagw.td_system``) needs; off by default.
    With it the window position ``["r_window"]`` comes too (in the fine
    states of a QP f(H) with ``eqp_file`` only under
    ``velocity_position_fix``), its same-occupation pairs by
    ``velocity_pair_rule`` / ``velocity_pair_gap_ev``
    (``bse_densify.densified_dipoles``' ``pair_rule`` / ``pair_gap_ev``).
    ``velocity_position_fix`` (``dipole_position_fix``, opt-in) applies
    ``densified_dipoles``' exact-position fix under ``eqp_file``; off, the
    dipoles are ``v/ΔE_RQ`` and a QP/DFT mixing receipt is logged.

    ``inject_head=False`` returns the head-LESS V_q0 / W_q bodies exactly as
    stored on disk (the rank-1 q=0 head from vhead/whead is NOT added). Used by
    body-vs-body diagnostics such as the W(0) resolvent cross-check, where both
    sides must be head-less (bse_w_exact ``--compare-w0``).
    ``inject_w_head`` independently selects the screened direct head; None
    inherits ``inject_head``. A density ladder uses False/True to omit the
    external macroscopic Hartree head while retaining its internal static
    direct head. Explicit True requires a resolved screened head and volume.

    ``load_v_full=True`` additionally reads the FULL exchange tensor
    ``V_qmunu`` at every q as ``data['V_q_full']`` (μ, ν, nkx, nky, nkz),
    P('x','y',None,None,None) — same layout as ``W_q``.  The finite-q W_q
    resolvent (``bse_w_exact --compare-wq``) picks the tile
    ``V_q_full[:, :, qx, qy, qz]`` (NO head at q≠0) as the screening V and as
    the comparison target ``W_q[...,q] - V_q_full[...,q]``.  Default False keeps
    the q=0 path byte-identical.
    """
    if mesh_xy is None:
        raise ValueError("mesh_xy is required for sharded load")
    if native_grid_only and kgrid_fine is not None:
        raise ValueError("native_grid_only=True does not accept an explicit kgrid_fine; "
                         "choose the native restart grid or an optical fine grid")
    from file_io.commit_state import rank0_read_payload
    if eqp_file is not None and not rank0_read_payload(
        eqp_file, stage="bse_loading.eqp.isfile",
        read=lambda: os.path.isfile(eqp_file), mesh=mesh_xy,
    ):
        raise FileNotFoundError(
            f"GATE bse_missing_eqp: eqp_corrections file not found: {eqp_file}")
    if qp_rotations_file is not None and not rank0_read_payload(
        qp_rotations_file, stage="bse_loading.qp_rot.isfile",
        read=lambda: os.path.isfile(qp_rotations_file), mesh=mesh_xy,
    ):
        raise FileNotFoundError(
            f"GATE bse_missing_qp_rotations: qp_rotations_file not found: {qp_rotations_file}")
    if exchange_channel is None:
        exchange_channel = "singlet"
        if input_file is not None and rank0_read_payload(
            input_file, stage="bse_loading.input.isfile",
            read=lambda: os.path.isfile(input_file), mesh=mesh_xy,
        ):
            from .bse_deck import deck_params, spin_kernel
            params, named = deck_params(input_file)
            exchange_channel = spin_kernel(params, named, _parse_wfn_path(input_file))["channel"]
    exchange_spin_weight(1, exchange_channel)  # validate before payload I/O

    from common.collectives import _require_addressable
    _require_addressable(mesh_xy, origin="BSE restart reader")
    from file_io.restart_bundle import (read_metadata, read_bse_payload,
                                        refuse_mpa_static_w, require_ladder_w0,
                                        resolve_bse_w_series)
    # Which stored W(0) the direct term reads: the deck's bse_screening_diagrams
    # (w_rpa: W0_qmunu; w_bse: the ladder W(0) of a w_bse GW run).  A caller
    # that needs one series names it (the ladder's rung passes w_rpa).
    if not need_W:
        w_series = "w_rpa"
    elif w_series is None:
        w_series = resolve_bse_w_series(
            _read_lorrax_input_quietly(input_file) if input_file else None)
    # ONE rank-0 metadata open + broadcast (consolidates MPA check + metadata +
    # W0 provenance + wavefunction/parent receipts into a single serial open).
    with timing.section("bse.load.restart_io"):
        header = rank0_read_payload(
            restart_file, stage="bse_loading.read_metadata",
            read=lambda: read_metadata(restart_file, w_series=w_series),
            mesh=mesh_xy)
    if need_W:
        if ("gw_compute_mode" in header
                and getattr(refuse_mpa_static_w, "__module__", "") == "file_io.restart_bundle"):
            if header["gw_compute_mode"] == "mpa":
                raise ValueError(
                    f"GATE bse_mpa_w0: {restart_file} was written by compute_mode = mpa, "
                    "whose W comes from the pole fit; the BSE needs the static W(0) of a "
                    "static GW run; fix: rerun GW on this deck with compute_mode = cohsex "
                    "(or gn_ppm, hl_ppm) and write_restart_tensors = true, and point the "
                    "BSE at that restart.")
        else:
            refuse_mpa_static_w(restart_file)        # GATE bse_mpa_w0
    header_for_payload = header
    if w_series == "w_bse":
        require_ladder_w0(restart_file)              # GATE bse_ladder_w0
        header_for_payload = {**header, "ladder_w0_checked": True}
    enk_full = header["energies"]
    nkx, nky, nkz = (int(n) for n in header["grid"])
    # P0-12: Authenticate restart Coulomb policy, kgrid, and nspinor against the
    # BSE deck & WFN unconditionally — even when need_W=False / densify_pending=True.
    _bse_params = _read_lorrax_input_quietly(input_file) if input_file else None
    _restart_cp = header.get("coulomb_policy")
    if _bse_params is not None and isinstance(_restart_cp, dict):
        _cp_bad = []
        if _bse_params.get("sys_dim") is not None and _restart_cp.get("sys_dim"):
            if str(int(_bse_params["sys_dim"])) != str(_restart_cp["sys_dim"]).strip():
                _cp_bad.append(
                    f"sys_dim: restart={_restart_cp['sys_dim']!r} vs deck={int(_bse_params['sys_dim'])!r}"
                )
        for _bool_k in ("mc_average_vcoul_body", "use_bgw_vcoul"):
            if _bse_params.get(_bool_k) is not None and _restart_cp.get(_bool_k):
                _deck_b = str(_bse_params[_bool_k]).strip().lower() in ("true", "1", "yes")
                _file_b = str(_restart_cp[_bool_k]).strip().lower() in ("true", "1", "yes")
                if _deck_b != _file_b:
                    _cp_bad.append(f"{_bool_k}: restart={_file_b} vs deck={_deck_b}")
        if _bse_params.get("bare_coulomb_cutoff") not in (None, "") and _restart_cp.get("bare_coulomb_cutoff"):
            try:
                _deck_c = float(_bse_params["bare_coulomb_cutoff"])
                _file_c = float(_restart_cp["bare_coulomb_cutoff"])
                if abs(_deck_c - _file_c) > 1e-6:
                    _cp_bad.append(f"bare_coulomb_cutoff: restart={_file_c} vs deck={_deck_c}")
            except (TypeError, ValueError):
                pass
        if _cp_bad:
            raise ValueError(
                f"GATE bse_coulomb_policy: {restart_file} disagrees with BSE deck "
                f"{input_file!r} ({'; '.join(_cp_bad)}); regenerate the GW restart "
                "with matching Coulomb settings."
            )
    if wfn is not None:
        if getattr(wfn, "kgrid", None) is not None:
            _wfn_kg = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
            if _wfn_kg != (nkx, nky, nkz):
                raise ValueError(
                    f"GATE bse_restart_kgrid_mismatch: {restart_file} has "
                    f"kgrid={(nkx, nky, nkz)} vs WFN kgrid={_wfn_kg}."
                )
        _fam_ch = (header.get("family_shapes") or {}).get("charge")
        if _fam_ch is not None and len(_fam_ch) >= 3 and getattr(wfn, "nspinor", None) is not None:
            _r_ns = int(_fam_ch[2])
            _w_ns = int(wfn.nspinor)
            if _r_ns != _w_ns and not (_r_ns == 4 and _w_ns == 2):
                raise ValueError(
                    f"GATE bse_restart_nspinor_mismatch: {restart_file} has "
                    f"nspinor={_r_ns} vs WFN nspinor={_w_ns}."
                )
    n_rmu = header["centroid_count"]
    n_rmu_pad = padded_mu_extent(n_rmu, mesh_xy)
    # Without the direct term no W is read, and no screened head is taken.
    w0_ready = header["screened_ready"] and need_W
    screened_w = None
    built_head = None
    if need_W and not w0_ready:
        if header["head_vector"] is None:
            raise ValueError("GATE bse_static_w_head_vector: missing ISDF G=0 vector; regenerate the restart")
        from gw.static_screening import build_static_w_from_restart
        with timing.section("bse.load.static_w_build"):
            screened_w, built_head, cell_volume = build_static_w_from_restart(
                restart_file, input_file, mesh_xy, print_fn=_log0)
        w0_ready = True
    n_occ = resolve_n_occ(enk_full, n_occ=n_occ, input_file=input_file,
        fermi_energy=fermi_energy if fermi_energy != 0.0 else None, wfn=wfn)
    n_val, n_cond = require_band_counts(n_val, n_cond, n_occ,
                                        header["logical_band_count"])
    if n_val <= 0 or n_cond <= 0:
        raise ValueError("BSE window contains no valence or conduction states")
    # ── Is a coarse→fine densification pending?  Resolved before the window
    # (the QP-rotated basis has no densified route yet) and before the head
    # injection, because C1 (the default) hands the densifier the
    # head-EXCLUDED body and re-attaches the head per fine q afterwards, so on
    # a densifying run the rank-1 whead must NOT go on now.
    fine_grid = None if native_grid_only else _resolve_kgrid_fine(kgrid_fine, input_file)
    fine_shift = (0., 0., 0.) if native_grid_only else _resolve_kgrid_fine_shift(input_file)
    if fine_grid is None and any(fine_shift):
        raise ValueError("kgrid_fine_shift shifts kgrid_fine, which the deck does not set")
    densify_pending = (fine_grid is not None
                       and (fine_grid != (nkx, nky, nkz) or any(fine_shift)))
    if densify_pending and w_series == "w_bse":
        raise ValueError(
            "GATE bse_ladder_w0_fine_grid: got bse_screening_diagrams = w_bse with "
            f"kgrid_fine = {fine_grid}; want the native grid.  why: the fine-grid W "
            "interpolation splits off the long-range channels of the RPA W0 (W0_lr) "
            "and its head tensor, and the ladder W(0) stores neither.  fix: run the "
            "native grid, or set bse_screening_diagrams = w_rpa.")
    qp_rotation = None
    if qp_rotations_file is None:
        n_val, n_cond = resolve_band_window(enk_full, n_occ, n_val, n_cond,
            tol_ry=degeneracy_tol_ry, mode=degeneracy_mode,
            where="load_bse_data_from_restart_sharded", log=_log0)
        assert_bse_window_in_zeta_training(header, n_occ-n_val, n_occ+n_cond)
        read_val = np.arange(n_occ-n_val, n_occ)
        read_cond = np.arange(n_occ, n_occ+n_cond)
        eps_v_host = np.asarray(enk_full[:, read_val])
        eps_c_host = np.asarray(enk_full[:, read_cond])
    else:
        if densify_pending and velocity_full_window:
            raise ValueError(
                f"GATE bse_qp_rotations_k_grid: got qp_rotations_file with "
                f"kgrid_fine = {fine_grid} and the full-window velocity "
                f"(TD-aGW); want the BSE window dipoles only.  why: the "
                f"vv'/cc' velocity and position of the QP f(H) fine states "
                f"are not validated on this route.  fix: run TD-aGW on the "
                f"native grid, or on a restart built from WFN_qp.h5.")
        # Under kgrid_fine the artifact is read here for its window only: the
        # window counts QP states, and the densifier rotates the htransform's
        # compact states (f(H_QP), bse_densify).  ψ is not read on that route.
        from .bse_qp_rotation import load_qp_rotation
        qp_rotation = load_qp_rotation(
            restart_file, input_file, qp_rotations_file, header=header,
            n_occ=n_occ, n_val=n_val, n_cond=n_cond,
            degeneracy_mode=degeneracy_mode,
            degeneracy_tol_ry=degeneracy_tol_ry, log=_log0,
            mesh_xy=mesh_xy, sym=sym, wfn=wfn)
        n_val, n_cond = qp_rotation["n_val"], qp_rotation["n_cond"]
        q0, q1 = qp_rotation["band_range"]
        read_val, read_cond = np.arange(q0, n_occ), np.arange(n_occ, q1)
        eps_v_host = np.asarray(qp_rotation["eps_v"])
        eps_c_host = np.asarray(qp_rotation["eps_c"])
    grid_x, grid_y = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    g0_X = g0_Y = None
    vhead_restart = header["bare_head"]
    whead_restart = header["screened_head"]
    if built_head is not None:
        vhead_restart = built_head.vc0
        whead_restart = np.asarray([built_head.wcoul0])
    if header["head_vector"] is not None:
        from runtime.padding import pad_to_axis, padded_mu_axis
        g0 = pad_to_axis(header["head_vector"], padded_mu_axis(n_rmu, mesh_xy), axis=-1)
        g0_X = device_put_process_local(g0, NamedSharding(mesh_xy, P("x")))
        g0_Y = device_put_process_local(g0, NamedSharding(mesh_xy, P("y")))
    # A pending densification replaces ψ and M whole (the fine htransform
    # builds both), so the coarse ψ is not read at all.
    # When qp_rotation holds IBZ U_mnk matching the restart's parent k rows,
    # rotate the IBZ parents BEFORE star-unfolding so we only unfold the
    # (nv, nc) rotated window instead of the entire Σ block [q0, q1).
    rotate_before_unfold = (
        qp_rotation is not None
        and not densify_pending
        and bool(qp_rotation.get("u_is_ibz", False))
        and header.get("parent_k_rows") is not None
        and int(np.size(header["parent_k_rows"])) < int(nkx * nky * nkz)
        and np.array_equal(
            np.asarray(header["parent_k_rows"], dtype=np.int64),
            np.asarray(qp_rotation["kirr"], dtype=np.int64))
    )
    want_v_qirr = bool(load_v_qirr and not load_v_full)
    payload_kwargs = dict(
        nohead=use_nohead, full_exchange=bool(load_v_full or want_v_qirr),
        screened_w=screened_w, screened=need_W, read_psi=not densify_pending,
        w_series=w_series, sym=sym, header=header_for_payload)
    if want_v_qirr:
        payload_kwargs["full_exchange_mode"] = "qirr"
    if rotate_before_unfold:
        payload_kwargs["unfold_psi"] = False
    with timing.section("bse.load.restart_io"):
        psi_v_X, psi_c_X, V_q0, W_q, V_q_loaded = read_bse_payload(
            restart_file, input_file, mesh_xy, read_val, read_cond,
            **payload_kwargs)
    V_q_irr = V_q_loaded if want_v_qirr else None
    V_q_full = None if want_v_qirr else V_q_loaded
    screened_w = None                # relaid out as W_q: one W layout survives
    if not need_W:
        W_q = no_w_operand(mesh_xy)
    if qp_rotation is not None and not densify_pending:
        from .bse_qp_rotation import rotate_window_psi
        psi_v_X, psi_c_X = rotate_window_psi(
            psi_v_X, psi_c_X, qp_rotation, mesh_xy, log=_log0)
        if rotate_before_unfold:
            from file_io.restart_bundle import unfold_parent_faces
            psi_v_X, psi_c_X = unfold_parent_faces(
                (psi_v_X, psi_c_X), restart_file, input_file, mesh_xy,
                family="charge", sym=sym, header=header_for_payload)

    if pad_bands:
        # ψ pad = 0 (bilinear ⇒ inert, and it is what decouples the pad
        # block); ε pad = signed sentinel (diagonal of a diagonalisation).
        # Pad tiny host ε in NumPy (zero XLA compiles) and fuse ψ padding +
        # Y-reshard + pair amplitude M into ONE cached post-load prep JIT.
        pad_v = (-int(eps_v_host.shape[1])) % grid_y
        pad_c = (-int(eps_c_host.shape[1])) % grid_x
        if pad_v:
            eps_v_host = np.pad(eps_v_host, ((0, 0), (0, pad_v)),
                                constant_values=-PAD_EPS_GUARD_RY)
        if pad_c:
            eps_c_host = np.pad(eps_c_host, ((0, 0), (0, pad_c)),
                                constant_values=PAD_EPS_GUARD_RY)
    else:
        pad_v = 0
        pad_c = 0
    n_val_pad = int(eps_v_host.shape[1])
    n_cond_pad = int(eps_c_host.shape[1])
    # Replicated on the mesh: a single-device ε meeting the sharded solver
    # operands would compile a reshard program per shape.
    eps_v, eps_c = (device_put_process_local(e, NamedSharding(mesh_xy, P()))
                    for e in (eps_v_host, eps_c_host))
    psi_v_Y = psi_c_Y = M = psi_c_Y_cX = psi_v_X_vY = None
    if not densify_pending:
        hoist_m = should_hoist_pair_amplitude(
            nkx * nky * nkz, n_val_pad, n_cond_pad, n_rmu_pad, mesh_xy,
            coupling_legs=bool(coupling_legs))
        prep_fn = _post_load_prep_jit(
            mesh_xy, pad_v, pad_c, bool(coupling_legs), hoist_m=hoist_m)
        if coupling_legs:
            psi_v_X, psi_c_X, psi_v_Y, psi_c_Y, M = prep_fn(psi_v_X, psi_c_X)
        elif hoist_m:
            psi_c_X, psi_v_Y, M = prep_fn(psi_v_X, psi_c_X)
            psi_v_X = None
            psi_c_Y = None
        else:
            psi_c_X, psi_v_Y, psi_c_Y_cX, psi_v_X_vY = prep_fn(psi_v_X, psi_c_X)
            psi_v_X = None
            psi_c_Y = None
            M = None
            log.info(
                "BSE-sharded: factorized TDA exchange enabled "
                "(hoisted M would be %.2f GB/rank; using %.3f GB/rank 2D slices)",
                16.0 * (nkx * nky * nkz) * n_val_pad * n_cond_pad * n_rmu_pad
                / max(1, int(mesh_xy.size)) / 1e9,
                16.0 * (nkx * nky * nkz) * (n_val_pad + n_cond_pad)
                * int(psi_c_X.shape[2]) * n_rmu_pad
                / max(1, int(mesh_xy.size)) / 1e9,
            )

    resolve_w_head_densify(                  # refuses a retired mode by name
        w_head_densify, _read_lorrax_input_quietly(input_file))
    defer_whead = densify_pending
    head_channel = None
    q0_head_ry = 0.0
    apply_w_head = inject_head if inject_w_head is None else bool(inject_w_head)

    if inject_w_head is True and (not need_W or not w0_ready or g0_X is None):
        raise ValueError("GATE bse_screened_head: an explicitly requested screened head "
                         "requires screened W0 and its G=0 vector")
    q0_head_text = None
    if inject_head or apply_w_head:
        vhead = whead = None
        head_src = "none"
        if g0_X is not None:
            vhead, whead, cell_volume, head_src = _resolve_head_params(
                input_file, vhead_restart, whead_restart, cell_volume, wfn=wfn)
        vhead = vhead if inject_head else None
        whead = whead if apply_w_head else None
        if inject_w_head is True and (whead is None or cell_volume is None):
            raise ValueError("GATE bse_screened_head: an explicitly requested screened head "
                             "requires whead and cell_volume (Bohr^3)")
        # whead belongs to W: needed when the direct term runs on a screened W.
        need_whead = apply_w_head and need_W and w0_ready
        require_q0_head(
            restart_file, input_file, head_vector=g0_X is not None,
            cell_volume=cell_volume, vhead=vhead if inject_head else False,
            whead=whead if need_whead else False, w_series=w_series)
        # whead goes on a SCREENED W or nowhere — same gate, same helper,
        # as the single-device loader.  Freshly loaded V_q0/W_q are donated so
        # the rank-1 update runs in place without copying the 5D W_q tile
        # (unless a test stub supplied shared caller-owned arrays).
        can_donate = getattr(read_bse_payload, "__module__", "") == "file_io.restart_bundle"
        V_q0, W_q, q0_head_ry, head_str = _inject_q0_head(
            V_q0, W_q, g0_X, g0_Y, vhead, whead, cell_volume,
            w0_ready=w0_ready, nk=nkx * nky * nkz, q0_head=q0_head,
            defer_whead=defer_whead, donate=can_donate)
        q0_head_text = q0_head_absent_text(
            vhead, whead if need_whead else None, head_src)
        if q0_head_text is None:
            q0_head_text = f"{head_str} [source: {head_src}]"
            log.info(f"BSE-sharded: q=0 head injected (rank-1, dual-sharded G0, "
                     f"V_cell={cell_volume:.2f}): {q0_head_text}")
        else:
            log.info(f"BSE-sharded: {q0_head_text}")
        if defer_whead and w0_ready and whead is not None:
            refuse_zero_head_densify(complex(whead[0]).real, fine_grid)
            head_channel = {
                "whead": float(complex(whead[0]).real),
                "cell_volume": float(cell_volume),
                "gamma_cell": w_head_gamma_cell,
                "static_sample": built_head,
                "q0_head": q0_head,
            }

    from .bse_davidson_helpers import w_q_is_real_in_r
    _w_r_static_real = bool(need_W and W_q is not None and w_q_is_real_in_r(W_q, mesh_xy))
    data = {
        "psi_c_X": psi_c_X,
        "psi_c_Y": psi_c_Y,
        "psi_v_X": psi_v_X,
        "psi_v_Y": psi_v_Y,
        "M": M,
        "psi_c_Y_cX": psi_c_Y_cX,
        "psi_v_X_vY": psi_v_X_vY,
        "eps_c": eps_c,
        "eps_v": eps_v,
        "W_q": W_q,
        "V_q0": V_q0,
        "V_q_full": V_q_full,
        "V_q_irr": V_q_irr,
        "g0_X": g0_X,
        "g0_Y": g0_Y,
        "nkx": nkx,
        "nky": nky,
        "nkz": nkz,
        "n_rmu": n_rmu,
        "n_rmu_pad": n_rmu_pad,
        "n_val": n_val,
        "n_cond": n_cond,
        "n_val_pad": n_val_pad,
        "n_cond_pad": n_cond_pad,
        "fermi_energy": fermi_energy,
        "qp_rotation": qp_rotation,
        # The q = 0 head this load took, as one report line (None: no head
        # asked for, inject_head = inject_w_head = False).
        "q0_head_text": q0_head_text,
        # Where W's screened q=0 head lives (bse_head module docstring):
        # "rank1" on the W tile (default), or "diagonal" as q0_head_ry (Ry),
        # which operators read through bse_head.head_shifted_eps_c.  The
        # densifier replaces q0_head_ry on a "diagonal" bundle.
        "q0_head": q0_head,
        "q0_head_ry": q0_head_ry,
        "w_loaded": bool(need_W),
        "w_r_static_real": _w_r_static_real,
        "_w_r_static_real_verified": True,
        "exchange_channel": exchange_channel,
    }
    # The bundle holds the only references: the densifier pops the coarse W
    # and frees it once the fine W exists.
    V_q_irr_coarse = V_q_irr if densify_pending else None
    W_q = V_q0 = V_q_full = V_q_irr = None

    # ── kgrid_fine coarse→fine densification ─────────────────────────────
    # Unset or == the coarse grid → the coarse bundle above is returned
    # UNTOUCHED.  That is the on-grid byte-identity guarantee, and it is
    # structural rather than measured.
    if densify_pending:
        if input_file is None:
            raise ValueError(
                "kgrid_fine densification needs input_file (cohsex.in) to run "
                "the htransform ψ/ε and vq_interp V_Q interpolation.")
        with timing.section("bse.load.densify"):
            data = _interpolate_bse_data_to_grid(
                data, fine_grid, restart_file, input_file, mesh_xy,
                head_channel=head_channel,
                distrib_la_batched_route=distrib_la_batched_route,
                htransform_a_band=htransform_a_band,
                htransform_rank_record_fn=htransform_rank_record_fn,
                htransform_quality_record_fn=htransform_quality_record_fn,
                eqp_file=None if eqp_file is None else os.path.abspath(eqp_file),
                qp_rotations_file=(None if qp_rotation is None
                                   else qp_rotation["path"]),
                velocity_file=(None if velocity_file is None
                               else os.path.abspath(velocity_file)),
                velocity_full_window=bool(velocity_full_window),
                velocity_pair_rule=str(velocity_pair_rule),
                velocity_position_fix=bool(velocity_position_fix),
                velocity_pair_gap_ev=float(velocity_pair_gap_ev),
                fine_shift=fine_shift,
                coupling_legs=bool(coupling_legs),
                wfn=wfn,
                sym=sym)
        if V_q_irr_coarse is not None and data.get("V_q_coarse") is None:
            data["V_q_coarse"] = V_q_irr_coarse
        V_q_irr_coarse = None
    # A densified bundle's ε already carry ``eqp_file``; the drivers re-slice
    # the coarse restart's QP energies only when this is False.
    data["densified"] = bool(densify_pending)
    data.setdefault("k_shift", (0.0, 0.0, 0.0))
    data.setdefault("psi_c_Y_cX", None)
    data.setdefault("psi_v_X_vY", None)
    if not coupling_legs:
        # The TDA matvec reads ψ_c on 'x' and ψ_v on 'y' only; the other two
        # layouts feed the coupling block alone, and M (or factorized slices) is built.
        data["psi_c_Y"] = data["psi_v_X"] = None
    return data






def _load_ring_subset(restart_file, n_val, n_cond, px, py, eqp_file=None,
                      n_occ=None, input_file=None, degeneracy_mode=DEFAULT_MODE,
                      degeneracy_tol_ry=DEGENERACY_TOL_RY):
    """Adapt the shared BSE payload to the serial matvec's array names."""
    from common.collectives import resolve_mesh
    from .bse_window import apply_eqp_and_reslice_bands
    mesh_xy = resolve_mesh()
    data = load_bse_data_from_restart_sharded(
        restart_file, n_val, n_cond, mesh_xy=mesh_xy, input_file=input_file,
        n_occ=n_occ, degeneracy_mode=degeneracy_mode,
        degeneracy_tol_ry=degeneracy_tol_ry, eqp_file=eqp_file)
    if eqp_file is not None and not data["densified"]:
        data["eps_v"], data["eps_c"], _ = apply_eqp_and_reslice_bands(
            restart_file, eqp_file, input_file, data["n_val"], data["n_cond"],
            n_occ, px, py, degeneracy_mode=degeneracy_mode,
            degeneracy_tol_ry=degeneracy_tol_ry, mesh_xy=mesh_xy)
    data["psi_c"], data["psi_v"] = data["psi_c_X"], data["psi_v_X"]
    data["nk"] = data["nkx"] * data["nky"] * data["nkz"]
    shape = (1, data["n_cond_pad"], data["n_val_pad"], data["nk"])
    key = jax.random.PRNGKey(0)
    data["X"] = jax.random.normal(key, shape) + 1j*jax.random.normal(key, shape)
    return data
