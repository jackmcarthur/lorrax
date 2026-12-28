"""``vcoul`` — the bare and truncated Coulomb interaction, as pure math.

Everything LORRAX knows about ``v(q+G)``: the three truncation schemes,
the mini-BZ Voronoi averaging that regularises the q→0 head, the
bare-Coulomb sphere predicate, and the BerkeleyGW ``vcoul``-file parity
surface.  Numbers in, numbers out — no decks, no HDF5, no ``wfn`` loader,
no ``Meta``.  The deck keys, the head-resolver ladder and the file paths
stay in ``gw``; this package is what they compute WITH.

THE PACKAGE IS THE PUBLIC API.  Everything a consumer needs is a top-level name
here; importing ``vcoul.<submodule>`` from lorrax is a layering violation
the monorepo's ``tools/lint/test_layering.py`` fails on.

Dependencies: numpy and jax, plus **optional** scipy (the scrambled-Sobol
generator, quarantined in :mod:`vcoul.minibz` behind an announce-or-refuse
gate — see :func:`minibz_voronoi_batches`).  Nothing here imports lorrax,
which ``services/vcoul/tests/test_vcoul_import_isolation.py`` measures in
a process where lorrax is absent.

WHO CALLS WHAT
--------------
``get_kernel(sys_dim)`` → ``Bulk3D`` / ``Slab2D`` / ``Box0D``
    The dimension dispatch.  Each kernel implements exactly one
    arithmetic method, ``_v_bare_per_q``; everything
    dimension-INDEPENDENT (the per-q loop, the ``vcoul_cutoff_ry`` mask,
    the ``argmin |q+G|`` head-slot injection, the ``(n_q, ngkmax)``
    float64 contract) lives once in ``v_qG_table``.  So there is exactly
    one ``v(q+G)`` formula per dimensionality in the tree.
``v_qG_table(kernel, q_irr_frac, gvec_components, *, geometry, ...)``
    THE production ``v(q+G)`` driver.  ``gw.compute_vcoul.compute_v_q_per_G``
    is a thin dispatcher over it (reached from
    ``gw.v_q_g_flat.compute_all_V_q_g_flat`` and
    ``gw.v_q_bispinor``); ``v_qG_single`` is the single-q complex128
    wrapper over the same driver, which is what ``kernel.v_qG`` calls.
``CoulombGeometry(bvec, cell_volume, bdot=None, fft_grid=None)``
    The four numbers every routine here needs, with ``blat * bvec``
    taken ONCE (``from_wfn``) instead of at five call sites.
``q0_average(geometry, kgrid, ...)`` on any kernel
    The ``(vc0_mean, wcoul0)`` pair at q→0.  ``gw.vcoul.compute_q0_averages``
    is the deck-facing wrapper (called by ``gw.head_correction``'s
    HeadResolver in both the epshead and the anisotropic-S(ω) flavour).
    **The slab (``sys_dim = 2``) evaluates it on the exact Wigner--Seitz
    polygon cubature** ``slab_minibz_photon_cubature`` issues below
    (``Q0_RULE_EXACT``) — ONE q→0 cell-average owner shared with the packed
    bispinor Γ completion.
    The bulk (``sys_dim = 3``) keeps its incumbent Sobol + Baldereschi
    sphere rule: the polygon construction is two-dimensional.
``minibz_voronoi_batches`` / ``minibz_average`` / ``minibz_inscribed_sphere_r2``
    The BGW ``Common/minibzaverage.f90`` port.  Used by the 3D and 2D
    ``q0_average`` above, and directly by ``bse.vq_interp.minibz_head_vlr``
    for the 2D slab per-Q exchange head.
``minibz_moment_tensor(shift_cart, dq_batches, ...)``
    The SECOND moment ``M_ab = <v(q) q_a q_b>_cell`` on the same draws and
    the same two BGW branches as ``minibz_average`` — six numbers instead
    of one, which is what the BSE exchange head's cell average actually
    needs (``LT_HEAD_PROBLEM.md`` §3).  Bare units, like the scalar.
``iter_minibz_photon_samples(kernel, geometry, kgrid, ...)``
    Streams one Sobol replicate and one fixed-size chunk at a time, returning
    Cartesian q together with the raw bare Coulomb-gauge kernel in the fixed
    ``(C,Tx,Ty,Tz)`` basis.  It is the sample provider for a caller that must
    complete a coupled q0 solve before averaging; it contains no screened
    response physics and applies no cell-volume factor.
``slab_minibz_photon_cubature(kernel, geometry, kgrid)``
    The production screened-head provider: one authenticated receipt binding
    the true mini-lattice Wigner--Seitz polygon, seven geometric radial
    panels with an 16/24/32 Duffy--Gauss ladder, cell volume, reciprocal
    lattice/k-grid identity, normalized weights, and physical/padded solve counts.
``slab_minibz_graded_photon_cubature(kernel, geometry, kgrid)``
    The same canonical receipt; the direct four-current head
    (``gw.photon_direct_head``) uses this entry.
``build_v_head_miniBZ_fn_3d(kgrid, bvec, cell_volume, ...)``
    The 3D body head as a FUNCTION of the Cartesian ``K = q+G``, which
    ``v_qG_table`` evaluates at every ``argmin |q+G|`` slot (all of them
    when the argmin ties, and they all get the tied set's mean).  One
    live call site, double-gated on ``mc_average_vcoul_body and
    sys_dim == 3``.  It replaced the per-q ``(nkx, nky, nkz)`` table
    ``build_v_head_miniBZ_avg_3d`` on 2026-08-08: a per-q scalar is
    attached to ``q_frac @ bvec``, which is not the argmin ``q+G`` on 12
    of Si's 64 q, so that shape could not express the fix.
``build_miniBZ_dq_cart(kgrid, bvec, ...)``
    The centrosymmetric ``{δq} = {−δq}`` mini-BZ draw the head above
    averages over — on the public API because the closure is a correctness
    requirement of the injection, not an implementation detail.
``lr_channels(q_frac, *, bvec, sys_dim, n_z)`` / ``lr_kernel`` / ``ws_shift``
    The long-range channels — the plane waves whose v(q+G) is non-analytic
    in q (bulk: the WS slot; slab: the WS slot with its G_z shells) — and
    their kernel at any q.  The SR/LR W densifier (``gw.lr_channels``,
    ``bse.bse_densify``) splits W on them.
``bare_coulomb_sphere_indices`` / ``bare_coulomb_sphere_mask``
    "Which G are in q's sphere".  ``common.coulomb_sphere`` pads the
    answer into the WFN.h5 sentinel layout; the padding is the FFT box's
    business, not Coulomb's.
``compute_vcoul_box``
    The Wigner-Seitz cell-box FFT (BGW ``Common/trunc_cell_box.f90``),
    the 0-D kernel's arithmetic.  numpy only.
``read_bgw_vcoul`` / ``fill_v_grid_for_q`` / ``BGWVcoulTable``
    The BGW ``vcoul``-file parity surface, behind ``use_bgw_vcoul``.
"""

from __future__ import annotations

import importlib

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # geometry
    "CoulombGeometry": ("vcoul.geometry", "CoulombGeometry"),
    # dispatch + the v(q+G) driver
    "SysDim": ("vcoul.base", "SysDim"),
    "CoulombKernel": ("vcoul.base", "CoulombKernel"),
    "get_kernel": ("vcoul.base", "get_kernel"),
    "v_qG_table": ("vcoul.base", "v_qG_table"),
    "v_qG_single": ("vcoul.base", "v_qG_single"),
    "HeadSlotTable": ("vcoul.base", "HeadSlotTable"),
    "head_slot_table": ("vcoul.base", "head_slot_table"),
    # long-range channels (W densification)
    "LRChannels": ("vcoul.long_range", "LRChannels"),
    "lr_channels": ("vcoul.long_range", "lr_channels"),
    "lr_kernel": ("vcoul.long_range", "lr_kernel"),
    "ws_shift": ("vcoul.long_range", "ws_shift"),
    "inscribed_radius": ("vcoul.long_range", "inscribed_radius"),
    "Bulk3D": ("vcoul.bulk_3d", "Bulk3D"),
    "Slab2D": ("vcoul.slab_2d", "Slab2D"),
    "Box0D": ("vcoul.box_0d", "Box0D"),
    "ShortRangeHSE": ("vcoul.hse_sr", "ShortRangeHSE"),
    "hse_sr_coulomb_ry": ("vcoul.hse_sr", "hse_sr_coulomb_ry"),
    "hse_sr_q0_value_ry": ("vcoul.hse_sr", "hse_sr_q0_value_ry"),
    # the slab q->0 cell-average rule
    "Q0_RULE_EXACT": ("vcoul.slab_2d", "Q0_RULE_EXACT"),
    "SlabQ0Certificate": ("vcoul.slab_2d", "SlabQ0Certificate"),
    "slab_2d_truncation_factor": ("vcoul.slab_2d", "slab_2d_truncation_factor"),
    # standalone host quadrature owner
    "GAUSS_LEGENDRE_INTERVAL_PROVENANCE": ("vcoul.quadrature", "GAUSS_LEGENDRE_INTERVAL_PROVENANCE"),
    "gauss_legendre_interval": ("vcoul.quadrature", "gauss_legendre_interval"),
    # mini-BZ sampling / averaging (includes _minibz_kernel_bare for bse.vq_interp)
    "COULOMB_GAUGE_TT_SIGN": ("vcoul.minibz", "COULOMB_GAUGE_TT_SIGN"),
    "SlabMinibzPhotonReceipt": ("vcoul.minibz", "SlabMinibzPhotonReceipt"),
    "apply_transverse_projector": ("vcoul.minibz", "apply_transverse_projector"),
    "transverse_projector": ("vcoul.minibz", "transverse_projector"),
    "wrap_points_to_voronoi": ("vcoul.minibz", "wrap_points_to_voronoi"),
    "minibz_voronoi_batches": ("vcoul.minibz", "minibz_voronoi_batches"),
    "sample_minibz_qpoints": ("vcoul.minibz", "sample_minibz_qpoints"),
    "minibz_inscribed_sphere_r2": ("vcoul.minibz", "minibz_inscribed_sphere_r2"),
    "minibz_coulomb_moment": ("vcoul.minibz", "minibz_coulomb_moment"),
    "minibz_cell_nodes": ("vcoul.minibz", "minibz_cell_nodes"),
    "minibz_average": ("vcoul.minibz", "minibz_average"),
    "minibz_moment_tensor": ("vcoul.minibz", "minibz_moment_tensor"),
    "_minibz_kernel_bare": ("vcoul.minibz", "_minibz_kernel_bare"),
    "iter_minibz_photon_samples": ("vcoul.minibz", "iter_minibz_photon_samples"),
    "scalar_resolvent_head": ("vcoul.resolvent_head", "scalar_resolvent_head"),
    "bulk_photon_D_raw": ("vcoul.minibz", "bulk_photon_D_raw"),
    "slab_minibz_photon_cubature": ("vcoul.minibz", "slab_minibz_photon_cubature"),
    "slab_minibz_graded_photon_cubature": ("vcoul.minibz", "slab_minibz_graded_photon_cubature"),
    "validate_slab_minibz_photon_receipt": ("vcoul.minibz", "validate_slab_minibz_photon_receipt"),
    "build_miniBZ_dq_cart": ("vcoul.minibz", "build_miniBZ_dq_cart"),
    "build_v_head_miniBZ_fn_3d": ("vcoul.minibz", "build_v_head_miniBZ_fn_3d"),
    "minibz_frac_to_cart": ("vcoul.minibz", "minibz_frac_to_cart"),
    "minibz_cell_affine": ("vcoul.minibz", "minibz_cell_affine"),
    # the sphere predicate & FFT-box geometry
    "fft_box_axes": ("vcoul.sphere", "fft_box_axes"),
    "fft_box_g2": ("vcoul.sphere", "fft_box_g2"),
    "fft_box_g_cart": ("vcoul.sphere", "fft_box_g_cart"),
    "fft_box_miller": ("vcoul.sphere", "fft_box_miller"),
    "bare_coulomb_sphere_mask": ("vcoul.sphere", "bare_coulomb_sphere_mask"),
    "bare_coulomb_sphere_indices": ("vcoul.sphere", "bare_coulomb_sphere_indices"),
    # 0-D cell box
    "compute_vcoul_box": ("vcoul.box_fft", "compute_vcoul_box"),
    # BGW parity
    "BGWVcoulTable": ("vcoul.bgw_parity", "BGWVcoulTable"),
    "read_bgw_vcoul": ("vcoul.bgw_parity", "read_bgw_vcoul"),
    "fill_v_grid_for_q": ("vcoul.bgw_parity", "fill_v_grid_for_q"),
}


def __getattr__(name: str):
    spec = _LAZY_EXPORTS.get(name)
    if spec is not None:
        mod_name, attr_name = spec
        val = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

__all__ = [
    # geometry
    "CoulombGeometry",
    # dispatch + the v(q+G) driver
    "SysDim", "CoulombKernel", "get_kernel", "v_qG_table", "v_qG_single",
    "HeadSlotTable", "head_slot_table",
    # long-range channels (W densification)
    "LRChannels", "lr_channels", "lr_kernel", "ws_shift", "inscribed_radius",
    "Bulk3D", "Slab2D", "Box0D",
    "ShortRangeHSE", "hse_sr_coulomb_ry", "hse_sr_q0_value_ry",
    # the slab q->0 cell-average rule
    "Q0_RULE_EXACT", "SlabQ0Certificate", "slab_2d_truncation_factor",
    # standalone host quadrature owner
    "GAUSS_LEGENDRE_INTERVAL_PROVENANCE", "gauss_legendre_interval",
    # mini-BZ sampling / averaging
    "COULOMB_GAUGE_TT_SIGN",
    "SlabMinibzPhotonReceipt",
    "apply_transverse_projector",
    "transverse_projector",
    "wrap_points_to_voronoi", "minibz_voronoi_batches",
    "sample_minibz_qpoints", "minibz_inscribed_sphere_r2",
    "minibz_coulomb_moment", "minibz_cell_nodes",
    "minibz_average", "minibz_moment_tensor", "_minibz_kernel_bare",
    "iter_minibz_photon_samples",
    "scalar_resolvent_head",
    "bulk_photon_D_raw",
    "slab_minibz_photon_cubature",
    "slab_minibz_graded_photon_cubature",
    "validate_slab_minibz_photon_receipt",
    "build_miniBZ_dq_cart", "build_v_head_miniBZ_fn_3d",
    "minibz_frac_to_cart", "minibz_cell_affine",
    # the sphere predicate & FFT-box geometry
    "fft_box_axes", "fft_box_g2", "fft_box_g_cart",
    "fft_box_miller", "bare_coulomb_sphere_mask",
    "bare_coulomb_sphere_indices",
    # 0-D cell box
    "compute_vcoul_box",
    # BGW parity
    "BGWVcoulTable", "read_bgw_vcoul", "fill_v_grid_for_q",
]
