"""Static four-current / Dirac photon response and coupled charge-current screening."""
from dataclasses import dataclass
from functools import partial
import os

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

import numpy as np

from common.log import get_logger, message

log = get_logger(__name__)

from common.bispinor_init import NO_PAIR_DIRAC_CURRENT_MODEL
from common.collectives import device_put_process_local_cached
from common.jax_compile_cache import ensure_jax_compile_cache
from .minimax_screening import MinimaxNodes
from .chi0_kernels import (
    _get_chi_minimax_kernel,
    _place_on_carrier,
)
from .w_dyson import solve_w


def _require_current_chi_endpoints(wfns_left, wfns_right):
    """Authenticate the paired raw-parent face, spin and band extents."""
    if wfns_left.layout != wfns_right.layout:
        raise ValueError(
            "compute_no_pair_dirac_current_block endpoint layouts differ: "
            f"{wfns_left.layout!r} vs {wfns_right.layout!r}")
    if wfns_left.layout not in ("face", "axis"):
        raise ValueError(
            "compute_no_pair_dirac_current_block requires "
            "the canonical face layout")
    if wfns_right.slices != wfns_left.slices or tuple(
            wfns_right.enk.shape) != tuple(wfns_left.enk.shape):
        raise ValueError(
            "chi endpoint bundles must share band slices and energy-table "
            f"shape; got left={wfns_left.slices}/{wfns_left.enk.shape}, "
            f"right={wfns_right.slices}/{wfns_right.enk.shape}")
    left, right = wfns_left.green_parent, wfns_right.green_parent
    if left is None or right is None:
        raise ValueError("Four-current response requires two raw-parent carriers.")
    if left.psi_mun.shape[1] != 4 or right.psi_nmu.shape[2] != 4:
        raise ValueError("Four-current vertices require four spin components.")
    return left, right


def compute_no_pair_dirac_current_blocks(
    wfns_left, wfns_right, quad, meta, mesh_xy, *,
    vertex_pairs, energy_reference=0.0,
):
    """Integrate one centroid-family class with shared Greens and return q-IBZ blocks."""
    left, right = _require_current_chi_endpoints(wfns_left, wfns_right)
    ensure_jax_compile_cache()
    from ffi.fft import wait_prewarm_ready
    wait_prewarm_ready()
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))

    s = wfns_left.slices
    enk_v = wfns_left.enk[:, s.val]
    enk_c = wfns_left.enk[:, s.cond]
    eref = 0.0 if energy_reference is None else float(energy_reference)
    enk_v_host = np.asarray(jax.device_get(enk_v), dtype=np.float64) - eref
    enk_c_host = np.asarray(jax.device_get(enk_c), dtype=np.float64) - eref
    vmax = float(np.max(enk_v_host))
    cmin = float(np.min(enk_c_host))
    E_gap = cmin - vmax

    tau = np.asarray(quad.tau, dtype=np.float64)
    # Fold the one-orientation prefactor (-exp(-τ·E_gap)) into alpha.  The
    # kernel adds the exact forward and reverse ordered transitions before
    # the final q FFT; retaining the historical -2 here would double count.
    alpha_chi = -1.0 * np.asarray(quad.alpha, dtype=np.float64) * np.exp(-tau * E_gap)
    rep = NamedSharding(mesh_xy, P())
    nodes = MinimaxNodes(
        t=device_put_process_local_cached(np.asarray(tau, dtype=np.complex128), rep),
        alpha=device_put_process_local_cached(np.asarray(alpha_chi, dtype=np.complex128), rep),
    )

    from .wavefunction_bundle import green_face_kernel_kwargs
    left_shape = green_face_kernel_kwargs(wfns_left)["face_shape"]
    right_shape = green_face_kernel_kwargs(wfns_right)["face_shape"]
    kernel = _get_chi_minimax_kernel(
        mesh_xy, kgrid, layout=left.layout, face_shape=left_shape,
        right_face_shape=right_shape, vertex_pairs=vertex_pairs,
        k_unfold_plan=(left.plan, right.plan))
    mask_v = left.plan.parent_rows(wfns_left.band_mask(s.val))
    mask_c = left.plan.parent_rows(wfns_left.band_mask(s.cond))
    if eref == 0.0:
        left_enk = left.enk
    else:
        left_enk = _place_on_carrier(
            np.asarray(jax.device_get(left.enk), dtype=np.dtype(left.enk.dtype)) - eref,
            left.enk, cached=False)
    args = (nodes, left.psi_mun, right.psi_nmu, mask_v, mask_c,
            left_enk,
            device_put_process_local_cached(np.asarray(vmax, dtype=np.float64), rep),
            device_put_process_local_cached(np.asarray(cmin, dtype=np.float64), rep))
    from common.gamma_matrices import gamma_perm_phase
    vertices = []
    for A, B in vertex_pairs:
        perm_l, phase_l = gamma_perm_phase(A)
        perm_r, phase_r = gamma_perm_phase(B)
        vertices.append((
            device_put_process_local_cached(np.asarray(perm_l, dtype=np.int32), rep),
            device_put_process_local_cached(np.conj(np.asarray(phase_l, dtype=np.complex128)), rep),
            device_put_process_local_cached(np.asarray(perm_r, dtype=np.int32), rep),
            device_put_process_local_cached(np.conj(np.asarray(phase_r, dtype=np.complex128)), rep),
        ))
    full = kernel(*args, tuple(vertices))
    rows = device_put_process_local_cached(np.asarray(left.plan.sym.q_irr_full_idx, dtype=np.int32), rep)
    return tuple(_take_q_rows_jit(block, rows) for block in full)


@jax.jit
def _take_q_rows_jit(block, rows):
    return jnp.take(block, rows, axis=0)


_WARD_SUBTRACTED_NO_PAIR = "ward_subtracted_no_pair"

STATIC_PHOTON_NO_PAIR_MODEL = NO_PAIR_DIRAC_CURRENT_MODEL


@partial(jax.jit, donate_argnums=(0,))
def _subtract_static_tt_contact(chi_tt):
    """Subtract the Γ contact on q-IBZ before its typed star transport."""
    corrected = chi_tt - chi_tt[0:1]
    # Make the q=0 cancellation structural rather than roundoff-dependent.
    return corrected.at[0].set(jnp.zeros_like(corrected[0]))


def compute_experimental_no_pair_photon_chi0(
    wfns_charge, wfns_transverse, quad, meta, mesh_xy, layout, *,
    current_contact: str = _WARD_SUBTRACTED_NO_PAIR,
    energy_reference=0.0,
):
    """Build all sixteen no-pair blocks with an experimental TT proxy; see docs/architecture/four_current_wiring.md (Stage 3a)."""
    from .photon_layout import pack_photon_operator

    layout.assert_mesh(mesh_xy)
    if current_contact != _WARD_SUBTRACTED_NO_PAIR:
        raise ValueError(
            "full static photon response currently requires "
            f"current_contact={_WARD_SUBTRACTED_NO_PAIR!r}; "
            f"got {current_contact!r}")
    if (wfns_charge.layout != wfns_transverse.layout
            or wfns_charge.layout not in ("face", "axis")):
        raise ValueError(
            "full four-current response requires matching face or axis layouts "
            "for charge and transverse endpoint bundles; "
            f"got {wfns_charge.layout!r}/{wfns_transverse.layout!r}")
    from .wavefunction_bundle import padded_centroid_extent
    n_c = padded_centroid_extent(wfns_charge)
    n_t = padded_centroid_extent(wfns_transverse)
    if (n_c != layout.carrier_extent(0) or
            n_t != layout.carrier_extent(1)):
        raise ValueError(
            "photon layout padded extents do not match wavefunction "
            f"bundles: layout C/T=({layout.carrier_extent(0)},"
            f"{layout.carrier_extent(1)}), wfns C/T=({n_c},{n_t})")
    nq = len(wfns_charge.green_parent.plan.sym.q_irr_full_idx)
    families = (wfns_charge, wfns_transverse,
                wfns_transverse, wfns_transverse)
    classes = tuple(tuple((A, B) for A in left for B in right)
                    for left in ((0,), (1, 2, 3)) for right in ((0,), (1, 2, 3)))
    pending_classes = iter(classes)
    blocks = {}

    def get_block(A, B):
        if not blocks:
            pairs = next(pending_classes)
            values = compute_no_pair_dirac_current_blocks(
                families[A], families[B], quad, meta, mesh_xy,
                vertex_pairs=pairs, energy_reference=energy_reference)
            blocks.update(zip(pairs, values))
        chi_ab = blocks.pop((A, B))
        if A and B:
            return _subtract_static_tt_contact(chi_ab)
        return chi_ab

    order = tuple(pair for pairs in classes for pair in pairs)
    return pack_photon_operator(get_block, nq, layout, mesh_xy, block_order=order)


#: Provenance of the unscreened-current packed body.  The bare-transverse
#: family declares NO current response model: the fifteen current blocks of
#: chi are zero, not approximated.
STATIC_PHOTON_BARE_CURRENT_MODEL = "bare_breit_no_current_response_v1"
STATIC_PHOTON_BARE_CURRENT_CONTACT = "none: current channels unscreened"


@dataclass(frozen=True)
class StaticPhotonResponse:
    """Declared no-pair full-body static photon response and provenance."""

    layout: object
    V_packed: jax.Array
    W_packed: jax.Array
    current_contact: str
    #: The approximation stamp: ``gamma_completed_*`` when the Gamma-cell
    #: completion ran, ``DEBUG_headless_*`` under ``head_correction = off``
    #: (see :func:`compute_static_photon_response`).  Required: no
    #: constructor may leave it at a default naming a mode that no longer
    #: exists.
    approximation: str
    head_completion: object | None = None
    current_model: str = STATIC_PHOTON_NO_PAIR_MODEL
    qgrid_policy: object = None
    family_plans: tuple = ()


def photon_blocks_full_q(packed, keys, *, layout, family_plans, qgrid_policy, stream=False):
    """Restore each source once and apply the canonical Lorentz mixing for one class.

    ``stream`` restores one source block at a time and mixes it into ``keys``
    before the next, so the live full-q tiles are the keys' plus one source
    (a one-block panel of TT: 2 tiles, not the class's 9 restored sources).
    """
    from symmetry_maps import unfold_isdf_operator, mix_lorentz_blocks
    from symmetry_maps import bgw_integer_q_to_fractional
    from .photon_layout import photon_block_view
    a, b = map(bool, keys[0])
    if any((bool(A), bool(B)) != (a, b) for A, B in keys):
        raise ValueError("A photon restore must contain one endpoint shape class.")
    left, right = family_plans[a], family_plans[b]
    sym, mesh, policy = left.sym, left.mesh_xy, qgrid_policy
    qfrac = bgw_integer_q_to_fractional(sym.q_irr_kgrid_int, policy.kgrid)
    pairs = tuple((C, D) for C in ((1, 2, 3) if a else (0,))
                  for D in ((1, 2, 3) if b else (0,)))
    parent_blocks = jnp.stack([photon_block_view(packed, layout, C, D, mesh)
                               for C, D in pairs])

    def restore(source):
        return unfold_isdf_operator(
            source, irr_idx=sym.irr_idx_q, sym_idx=policy.unfold_sym_idx,
            sym_perm=left.sym_perm, L_table=left.L_table,
            right_sym_perm=right.sym_perm, right_L_table=right.L_table,
            q_irr_frac=qfrac, mesh_xy=mesh, n_sym_spatial=policy.n_sym_spatial,
            axis_local_sym_perm=left.centroid_local_perm,
            right_axis_local_sym_perm=right.centroid_local_perm)

    if stream:
        total = None
        for i, pair in enumerate(pairs):
            mixed = mix_lorentz_blocks({pair: restore(parent_blocks[i])}, sym=sym,
                                       sym_idx=policy.unfold_sym_idx, mesh_xy=mesh, keys=keys)
            total = mixed if total is None else {k: total[k] + mixed[k] for k in total}
            # The next source is restored only after this one is mixed in.
            total, parent_blocks = jax.lax.optimization_barrier((total, parent_blocks))
        yield from total.items()
        return
    restored = jax.lax.map(restore, parent_blocks)
    sources = {pair: restored[i] for i, pair in enumerate(pairs)}
    yield from mix_lorentz_blocks(sources, sym=sym, sym_idx=policy.unfold_sym_idx,
                                 mesh_xy=mesh, keys=keys).items()


_photon_charge_restore_cache: list = []


def _get_photon_charge_restore(layout, family_plans, policy):
    """Cached JIT restore of full-zone CC block for :func:`photon_charge_for_restart`."""
    plans = tuple(family_plans)
    for entry_layout, entry_plans, entry_policy, fn in _photon_charge_restore_cache:
        if entry_layout is layout and entry_plans == plans and entry_policy is policy:
            return fn

    @jax.jit
    def restore(packed):
        return next(photon_blocks_full_q(
            packed, ((0, 0),), layout=layout,
            family_plans=plans, qgrid_policy=policy))[1]

    if len(_photon_charge_restore_cache) >= 8:
        _photon_charge_restore_cache.pop(0)
    _photon_charge_restore_cache.append((layout, plans, policy, restore))
    return restore


def photon_charge_for_restart(response, meta):
    """Capture screened CC on its producer q parents for I/O.

    Returns ``(restore, head)``: ``restore()`` is the whole-zone CC block,
    called by the writer only when the file stores the full zone; a wedge
    file stores the captured parents and nothing restores them here.

    The charge block is a scalar Lorentz component with packed centroid axes.
    Its Gamma completion is already in the operator; a consumer must not add
    another screened rank-one head. The bare interaction remains the separate
    canonical GW body, so its bare head is retained in the scalar receipt.
    """
    from symmetry_maps import bgw_integer_q_to_fractional
    from .photon_layout import photon_block_view
    from .restart_q_storage import deposit_pre_unfold
    from .head_correction import HeadSample, HeadResponseKind

    plan = response.family_plans[0]
    sym, policy = plan.sym, response.qgrid_policy
    parents = photon_block_view(
        response.W_packed, response.layout, 0, 0, plan.mesh_xy)
    deposit_pre_unfold(
        "W0_qmunu", parents, n_rmu_logical=int(meta.n_rmu),
        q_irr_frac=bgw_integer_q_to_fractional(
            sym.q_irr_kgrid_int, policy.kgrid),
        irr_idx_q=sym.irr_idx_q, sym_idx_q=policy.unfold_sym_idx,
        sym_perm=plan.sym_perm, L_table=plan.L_table,
        n_sym_spatial=policy.n_sym_spatial, mu_basis=meta.mu_basis,
        owns_payload=True)

    restore = _get_photon_charge_restore(
        response.layout, response.family_plans, policy)

    completion = response.head_completion
    head = HeadSample(
        vc0=(complex(completion.bare_D_mean[0, 0])
             if completion is not None else 0.0j),
        wcoul0=0.0j, omega=0.0j, S_cart=None,
        source=("packed photon CC: screened Gamma completion embedded in body"
                if completion is not None else "packed photon CC: head_correction=off"),
        response_kind=(HeadResponseKind.FULL_LOCAL_FIELDS
                       if completion is not None else HeadResponseKind.OFF))
    return (lambda: restore(response.W_packed)), head


def _load_static_photon_hall(
    config, meta, mesh_xy, wfn, wfn_fingerprint_binding, *,
    screen_current: bool, print_fn=print,
):
    """Load/authenticate the optional Hall artifact and gate its model; see docs/architecture/four_current_wiring.md (Stage 3b)."""
    hall_path = str(config.paths.static_gauge_hall_file).strip()
    hall_group = ""
    if hall_path:
        from file_io.onebody import resolve_onebody_path
        hall_path, hall_group = resolve_onebody_path(
            config.input_dir,
            hall_path,
            component="hall",
            legacy_name="static_gauge_hall.h5",
            mesh=mesh_xy,
        )
    else:
        from file_io.commit_state import agreed_path_exists
        from file_io.onebody import ONEBODY_FILENAME, probe_onebody_components
        _ob_path = os.path.join(config.input_dir, ONEBODY_FILENAME)
        if agreed_path_exists(_ob_path, is_file=True, mesh=mesh_xy):
            _hinfo = probe_onebody_components(_ob_path, mesh=mesh_xy).get("hall")
            if _hinfo and _hinfo.get("present") and _hinfo.get("complete"):
                hall_path, hall_group = _ob_path, "hall"
    if not hall_path:
        log.info(
            "  [photon head] Hall term: sigma_H = 0 (no "
            "static_gauge_hall_file named).  For a Chern-trivial "
            "insulator the static Hall coefficient is exactly zero; "
            "supply the artifact from get_dipole_mtxels "
            "--static-gauge-hall-only to include a measured value.")
        return None

    from file_io.static_gauge_head import load_static_gauge_hall_artifact
    from gw.qsgw_head import head_hall_operator_stamps
    hall = load_static_gauge_hall_artifact(
        hall_path,
        mesh_xy=mesh_xy,
        wfn=wfn,
        expected_band_start=int(meta.b_id_0),
        expected_band_stop=int(meta.b_id_4_chi_user),
        expected_nk_tot=int(meta.nk_tot),
        expected_operator=head_hall_operator_stamps(config, meta=meta),
        wfn_fingerprint_binding=wfn_fingerprint_binding,
        group=hall_group,
    )
    sigma_h = np.asarray(jax.device_get(hall.sigma_H), dtype=np.float64)
    if not bool(screen_current) and np.any(sigma_h != 0.0):
        raise ValueError(
            "GATE packed_bare_transverse_hall_unavailable: a nonzero Hall "
            "artifact has no channel in the bare-transverse model.\n"
            f"  got:  static_gauge_hall_file = {hall_path}, "
            f"sigma_H = {sigma_h.tolist()} bohr^-1\n"
            "  want: an authenticated artifact with sigma_H = [0, 0, 0], "
            "an unnamed static_gauge_hall_file, or "
            "bispinor_gw = full_static_cohsex\n"
            "  why:  bare_transverse declares chi_TT = chi_CT = 0, hence "
            "W_CT = 0 at every finite q; a nonzero Gamma-only CT/TC block "
            "would not be a limit of that model\n"
            "  doc:  docs/input_reference.md, static_gauge_hall_file.")
    if jax.process_index() == 0:
        suffix = (
            " (exact zero is compatible with bare_transverse)"
            if not bool(screen_current) else "")
        log.info(
            "  [photon head] Hall term: sigma_H = "
            f"{sigma_h.tolist()} bohr^-1 from authenticated {hall_path}"
            f"{suffix}")
    return hall


def _resolve_static_photon_policy(
        config, screen_current, dyson_solver, W_charge, wfn, photon_g0_vectors,
        wf_binding_charge, wf_binding_transverse, wfn_fingerprint_binding, wfns_charge,
        wfns_transverse, meta, mesh_xy, print_fn):
    """Produce the validated photon head policy and authenticated Hall input."""
    from .gw_config import (
        BispinorGWMode, HeadCorrection,
        coerce_bispinor_gw_mode, packed_bare_transverse_route,
        packed_photon_screens_current)
    if config is None:
        raise ValueError(
            "packed static photon response requires the run config: the "
            "head policy, the photon mode and the Hall artifact path are "
            "read from it, never defaulted here")
    head_policy = config.head.correction
    if head_policy not in (HeadCorrection.OFF, HeadCorrection.FULL):
        raise ValueError(
            "packed static photon response accepts only head_correction="
            f"full (the default) or the DEBUG value off; got {head_policy!r}")
    coupled_head = head_policy is HeadCorrection.FULL
    photon_mode = coerce_bispinor_gw_mode(
        getattr(config, "bispinor_gw", BispinorGWMode.BARE_TRANSVERSE))
    screen_current = bool(screen_current)
    if screen_current != packed_photon_screens_current(config):
        raise ValueError(
            "packed static photon response received screen_current="
            f"{screen_current} for bispinor_gw={photon_mode.value!r}; the "
            "selector is resolved once by "
            "gw_config.packed_photon_screens_current and must not be "
            "restated at the call site")
    if not screen_current:
        if photon_mode is not BispinorGWMode.BARE_TRANSVERSE:
            raise ValueError(
                "the unscreened-current packed route serves only "
                f"bare_transverse; got {photon_mode.value!r}")
        route_taken, route_reason = packed_bare_transverse_route(config)
        if not route_taken:
            raise ValueError(
                "packed static photon response reached with "
                f"bispinor_gw={photon_mode.value!r} outside its envelope: "
                f"{route_reason}")
        if W_charge is None:
            raise ValueError(
                "the packed bare-transverse route requires the incumbent "
                "scalar W(omega=0) on the charge block; refusing to build a "
                "second charge screening owner here")
    elif photon_mode is not BispinorGWMode.FULL_STATIC_COHSEX:
        raise ValueError(
            "packed static photon response received bispinor_gw="
            f"{photon_mode.value!r}")
    elif W_charge is not None:
        raise ValueError(
            "full_static_cohsex screens the charge block inside the packed "
            "Dyson solve; an external W_charge would be ignored")
    hall = None
    if coupled_head:
        if (wfn is None or photon_g0_vectors is None
                or wf_binding_charge is None
                or wf_binding_transverse is None
                or wfn_fingerprint_binding is None):
            raise ValueError(
                "the packed static photon completion requires the fresh "
                "WFN, four Gamma vectors, and both wavefunction-basis "
                "bindings")
        for binding, carrier, role in (
                (wf_binding_charge, wfns_charge, "charge"),
                (wf_binding_transverse, wfns_transverse, "transverse")):
            if (binding.wavefunctions is not carrier
                    or binding.receipt.role != role):
                raise ValueError(
                    f"packed static photon {role} wavefunction binding does "
                    "not name the supplied carrier")
        hall = _load_static_photon_hall(
            config, meta, mesh_xy, wfn, wfn_fingerprint_binding,
            screen_current=screen_current, print_fn=print_fn)
    else:
        log.warning(
            "Gamma-cell head disabled by head_correction=off on the packed "
            "static photon route",
            extra=message(
                "photon_head_off",
                lines=("the packed static photon V and W keep a zero q=Gamma, "
                       "G=0 slot: no bare <D> insertion, no charge S00/wing "
                       "head, no Hall term",
                       "a k-grid convergence / debugging setting, NOT a "
                       "production calculation"),
                fix="head_correction = full"))
    return coupled_head, screen_current, hall, head_policy


def _read_static_photon_body(
        wfns_charge, wfns_transverse, meta, bispinor_v_q_path, mesh_xy, mu_bases):
    """Produce the parent-family plans, q policy and packed bare photon operator."""
    from .photon_layout import (
        PhotonBasisLayout,
        pack_photon_operator,
    )
    from .v_q_bispinor import ZERO_TILES
    from file_io.restart_bundle import BispinorVqReader
    plans = (wfns_charge.green_parent.plan, wfns_transverse.green_parent.plan)
    sym = plans[0].sym
    from .qgrid_symmetry import qgrid_trs_policy_for
    policy = qgrid_trs_policy_for(
        sym=sym, irr_idx_q=sym.irr_idx_q, sym_idx_q=sym.sym_idx_q,
        kgrid=tuple(meta.kgrid), n_sym_spatial=plans[0].n_sym_spatial,
        context="packed photon response")
    nq = len(sym.q_irr_full_idx)
    with BispinorVqReader(bispinor_v_q_path, mesh_xy, mu_bases=mu_bases,
                         family_plans=plans) as reader:
        if reader.n_q_total != nq:
            raise ValueError("Photon V and response disagree on q-IBZ extent.")
        layout = PhotonBasisLayout.from_centroid_extents(
            plans[0].n_centroid_packed, plans[1].n_centroid_packed, mesh_xy,
            packed=True)
        V_packed = pack_photon_operator(
            lambda A, B: None if (A, B) in ZERO_TILES else reader.get_tile(A, B),
            nq, layout, mesh_xy)
    return plans, sym, policy, nq, layout, V_packed


def _report_static_photon_body(
        screen_current, current_contact, head_policy, layout, nq, print_fn):
    """Report the resolved photon model and resident operator size."""
    if jax.process_index() == 0:
        # MEASURED at the site, per lane C's design note: the packed body is
        # the resident carrier of BOTH modes and is new to the bare route.
        n_packed = int(layout.packed_extent)
        n_ranks = max(int(jax.process_count()), 1)
        body_bytes = 16.0 * nq * n_packed * n_packed / n_ranks
        log.info(
            "  [photon response] DECLARED no-pair model "
            "Psi=(Psi_L,(alpha_FS/2)*sigma.p*Psi_L), "
            "j=c*Psi^dagger*alpha*Psi; "
            + ("bubble-screened Breit; "
               f"current_contact={current_contact}; "
               if screen_current else
               "BARE Breit (chi_TT = chi_CT = 0: no current blocks, no "
               "packed Dyson solve); ")
            + f"head_correction={head_policy.value}")
        log.debug(
            f"  [photon response] packed body N_packed={n_packed} "
            f"(n_C={layout.carrier_extent(0)} + 3*n_T="
            f"{layout.carrier_extent(1)}), nq={nq}: "
            f"{body_bytes / 1e9:.4f} GB/rank resident for EACH of V and W")


def _screen_static_photon_body(
        screen_current, wfns_charge, wfns_transverse, quad, meta, mesh_xy, layout,
        current_contact, energy_reference, V_packed, distrib_la_batched_route, W_charge,
        sym, nq, dyson_solver, print_fn):
    """Produce the screened packed operator on the existing photon basis."""
    from .photon_layout import pack_photon_operator, photon_block_view
    from .v_q_bispinor import ZERO_TILES
    if screen_current:
        chi_packed = compute_experimental_no_pair_photon_chi0(
            wfns_charge, wfns_transverse, quad, meta, mesh_xy, layout,
            current_contact=current_contact,
            energy_reference=energy_reference)

        W_packed = solve_w(
            V_packed, chi_packed, meta, mesh_xy,
            dyson_solver=dyson_solver,
            # Direct sum of already-padded C/T channel blocks: unlike the
            # scalar carrier, this space has no one logical prefix to mask.
            n_rmu_logical=int(layout.packed_extent),
            distrib_la_batched_route=distrib_la_batched_route)
        # The bare Hartree/exchange stage that follows does not depend on W
        # and could otherwise begin allocating its Green/operator workspaces
        # while the asynchronous distributed LU still owns A, RHS and donated
        # chi.  Finish the response here, inside its timing/lifetime boundary.
        W_packed.block_until_ready()
    else:
        # chi_TT = chi_CT = 0 makes the packed Dyson equation block diagonal:
        #     W_packed = diag((1 - D_00 chi_00)^-1 D_00, D_TT),  W_CT = 0.
        # Neither the fifteen current blocks of chi nor the (n_C + 3 n_T)^2
        # solve is built.  The CC block was solved by the incumbent scalar
        # owner at n_C; the rest of W is V, block for block, through the sole
        # packer -- one local write per block, no gather.
        # The screened branch checks this inside
        # compute_experimental_no_pair_photon_chi0; the bare branch builds no
        # chi, so assert it here rather than let photon_sigma fail on a
        # block/bundle shape mismatch several stages later.
        from .wavefunction_bundle import padded_centroid_extent
        n_c = padded_centroid_extent(wfns_charge)
        n_t = padded_centroid_extent(wfns_transverse)
        if (n_c != layout.carrier_extent(0) or n_t != layout.carrier_extent(1)):
            raise ValueError(
                "photon layout padded extents do not match wavefunction "
                f"bundles: layout C/T=({layout.carrier_extent(0)},"
                f"{layout.carrier_extent(1)}), wfns C/T=({n_c},{n_t})")
        # Screening keeps W on its q wedge, the rows of sym.q_irr_full_idx.
        import dataclasses as _dc
        from common import collectives as _coll
        from file_io.restart_bundle import is_disk_v_source as _is_disk_v
        from .cohsex_sigma import interaction_operator

        W_op = interaction_operator(W_charge)
        _w_vals = W_op.values
        _temp_w_dev = None
        if _coll.is_host_spill(_w_vals):
            if hasattr(_w_vals, "is_deleted") and _w_vals.is_deleted():
                raise ValueError(
                    "GATE static_photon_w_charge_missing: host-staged W_charge spill "
                    "is empty or already released; supply a live static charge W(0)."
                )
            _temp_w_dev = _coll.restore_any_host_spill(_w_vals, consume=False)
            W_op = _dc.replace(W_op, values=_temp_w_dev)
        elif _is_disk_v(_w_vals):
            _temp_w_dev = _w_vals.materialize_device()
            W_op = _dc.replace(W_op, values=_temp_w_dev)
        W_cc = None
        try:
            W_cc = (W_op.values if np.array_equal(np.asarray(W_op.full_rows),
                                                  np.asarray(sym.q_irr_full_idx))
                    else jnp.take(W_op.unfold(mesh_xy), jnp.asarray(sym.q_irr_full_idx), axis=0))
            expected_cc = layout.block_shape(nq, 0, 0)
            if tuple(W_cc.shape) != expected_cc:
                raise ValueError(
                    "the packed bare-transverse route needs the incumbent scalar "
                    f"W on the CC block: expected {expected_cc} from the photon "
                    f"layout, got {tuple(W_cc.shape)}.  The charge centroid "
                    "padding of the scalar and packed paths must agree.")
            W_cc = jax.lax.with_sharding_constraint(
                W_cc.astype(V_packed.dtype),
                NamedSharding(mesh_xy, P(None, "x", "y")))

            def _bare_W_block(A, B):
                if (int(A), int(B)) == (0, 0):
                    return W_cc
                if (int(A), int(B)) in ZERO_TILES:
                    # Coulomb-gauge zero: V_CT = 0 and chi_CT = 0, so W_CT = 0.
                    return None
                return photon_block_view(V_packed, layout, A, B, mesh_xy)

            W_packed = pack_photon_operator(
                _bare_W_block, nq, layout, mesh_xy)
            W_packed.block_until_ready()
        finally:
            if W_cc is not None and W_cc is not _w_vals:
                _coll.release_host_spill(W_cc)
            if _temp_w_dev is not None and _temp_w_dev is not _w_vals:
                _coll.release_host_spill(_temp_w_dev)
            del W_cc, _temp_w_dev
    # This packed path bypasses screening._gate_w, so apply its two valid
    # static stage invariants here through the shared sanity owner.  Full-q
    # scalar reciprocity is deliberately not borrowed: Lorentz current
    # channels transform as vectors and require their own derived relation.
    from common import sanity
    sanity.refuse_nonfinite("static packed photon W", W_packed)
    if not sanity.check_hermitian(
            "static packed photon W[q=0]", W_packed[0], rtol=1.0e-6,
            always=True):
        raise ValueError(
            "static packed photon W[q=0] failed the canonical Hermiticity "
            "gate before coupled head/body folding")
    return W_packed


def _complete_static_photon_head(
        coupled_head, V_packed, W_packed, wfns_charge, config, mesh_xy, wfn, meta, layout,
        hall, wfn_fingerprint_binding, photon_g0_vectors, plans, print_fn):
    """Produce the Gamma-completed photon operators and their completion receipt."""
    from common import sanity
    head_completion = None
    if coupled_head:
        from vcoul import (
            CoulombGeometry, get_kernel, slab_minibz_photon_cubature)
        from .head_correction import complete_static_slab_photon_q0
        from .static_gauge_response import (
            build_static_photon_head_response)

        response = build_static_photon_head_response(
            wfns_charge,
            input_dir=config.input_dir,
            mesh=mesh_xy,
            wfn=wfn,
            meta=meta,
            config=config,
            layout=layout,
            hall_transaction=hall,
            wfn_fingerprint_binding=wfn_fingerprint_binding,
        )
        if len(photon_g0_vectors) != 4:
            raise ValueError(
                "the packed static photon completion requires four "
                "literal-Gamma vectors")
        # The Γ rows in the photon operator's Cartesian blocks, from the
        # fit-basis G=0 vectors (the one rotation owner).
        from .photon_direct_head import packed_gamma_vectors
        g0_X, g0_Y = packed_gamma_vectors(
            photon_g0_vectors, layout, mesh_xy,
            current_basis_rows=meta.current_basis_rows)
        geometry = CoulombGeometry.from_wfn(wfn)
        cubature = slab_minibz_photon_cubature(
            get_kernel(2), geometry, tuple(int(v) for v in meta.kgrid))
        V_packed, W_packed, head_completion = (
            complete_static_slab_photon_q0(
                V_packed, W_packed, response, g0_X, g0_Y, cubature,
                mesh_xy=mesh_xy, family_plans=plans))
        jax.block_until_ready((V_packed, W_packed))
        sanity.refuse_nonfinite(
            "Gamma-completed static photon V", V_packed)
        sanity.refuse_nonfinite(
            "Gamma-completed static photon W", W_packed)
        log.info(
            "  [photon head] Gamma-cell completion applied: bare <D> "
            "into V, charge S00/wing head into W; hall_source="
            f"{response.hall_source}; ward={head_completion.ward_residual:.3e}, "
            f"hermiticity={head_completion.hermiticity_residual:.3e}, "
            "dyson_forward_bound="
            f"{head_completion.max_dyson_forward_error_bound:.3e}")
    return V_packed, W_packed, head_completion


def compute_static_photon_response(
    wfns_charge, wfns_transverse, quad, bispinor_v_q_path,
    meta, mesh_xy, *,
    screen_current: bool,
    mu_bases,
    W_charge=None,
    wfn=None,
    config=None,
    photon_g0_vectors=None,
    wf_binding_charge=None,
    wf_binding_transverse=None,
    wfn_fingerprint_binding=None,
    current_contact: str = _WARD_SUBTRACTED_NO_PAIR,
    energy_reference=0.0,
    dyson_solver: str = "auto",
    distrib_la_batched_route: str = "auto",
    print_fn=print,
) -> StaticPhotonResponse:
    """Produce the static photon response; see docs/architecture/four_current_wiring.md (Stage 3a)."""
    (coupled_head, screen_current, hall, head_policy) = _resolve_static_photon_policy(
        config, screen_current, dyson_solver, W_charge, wfn, photon_g0_vectors,
        wf_binding_charge, wf_binding_transverse, wfn_fingerprint_binding, wfns_charge,
        wfns_transverse, meta, mesh_xy, print_fn)
    (plans, sym, policy, nq, layout, V_packed) = _read_static_photon_body(
        wfns_charge, wfns_transverse, meta, bispinor_v_q_path, mesh_xy, mu_bases)
    _report_static_photon_body(
        screen_current, current_contact, head_policy, layout, nq, print_fn)
    (W_packed) = _screen_static_photon_body(
        screen_current, wfns_charge, wfns_transverse, quad, meta, mesh_xy, layout,
        current_contact, energy_reference, V_packed, distrib_la_batched_route, W_charge,
        sym, nq, dyson_solver, print_fn)
    (V_packed, W_packed, head_completion) = _complete_static_photon_head(
        coupled_head, V_packed, W_packed, wfns_charge, config, mesh_xy, wfn, meta, layout,
        hall, wfn_fingerprint_binding, photon_g0_vectors, plans, print_fn)

    if screen_current:
        return StaticPhotonResponse(
            layout=layout, V_packed=V_packed, W_packed=W_packed,
            current_contact=current_contact,
            qgrid_policy=policy, family_plans=plans,
            head_completion=head_completion,
            current_model=STATIC_PHOTON_NO_PAIR_MODEL,
            approximation=(
                "gamma_completed_no_pair_static_photon_v1"
                if coupled_head
                else "DEBUG_headless_no_pair_static_photon_v1"),
        )
    return StaticPhotonResponse(
        layout=layout, V_packed=V_packed, W_packed=W_packed,
        current_contact=STATIC_PHOTON_BARE_CURRENT_CONTACT,
        qgrid_policy=policy, family_plans=plans,
        head_completion=head_completion,
        current_model=STATIC_PHOTON_BARE_CURRENT_MODEL,
        approximation=(
            "gamma_completed_bare_transverse_photon_v1"
            if coupled_head
            else "DEBUG_headless_bare_transverse_photon_v1"),
    )
