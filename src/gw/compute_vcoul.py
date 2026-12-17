"""Host-side bare-Coulomb helpers + the V_q dispatcher.

After the 2026-07-02 r-space/FFT-tile deletion this module holds only
what the live G-flat V_q path needs:

* :func:`compute_v_q_per_G` — evaluate ``v(q+G)`` at the writer's per-q
  WFN.h5-style G-sphere (the ``isdf_header/gvec_components`` table).
  This is the only ``v`` builder the G-flat contract consumes.  Since
  2026-08-06 it is a **thin dispatcher** over
  :func:`gw.coulomb.base.v_qG_table`: the arithmetic lives once per
  dimensionality in :mod:`gw.coulomb`, shared with that package's
  ``CoulombKernel.v_qG``.  There is no second implementation to keep in
  step any more.
* :func:`build_v_head_miniBZ_fn_3d` — the 3D mini-BZ-averaged Coulomb
  head ``<v(K + δq)>_miniBZ`` as a function of the Cartesian ``K = q+G``,
  injected into ``compute_v_q_per_G`` for bulk systems.  It LIVES in
  ``vcoul.minibz`` and is re-exported here (production
  ``gw.v_q_g_flat`` imports it from the public API since the 2026-08-07
  replumb; this path remains for the head-draw guard and sibling
  branches).
* :func:`compute_all_V_q` — the thin dispatcher: for a G-flat on-disk ζ
  it hands off to :func:`gw.v_q_g_flat.compute_all_V_q_g_flat`; any
  other layout raises ``NotImplementedError``.

The actual V_q contract (``V_q[μ,ν] = Σ_G conj(ζ̃_μ) v(q+G) ζ̃_ν``,
G-chunked) lives in ``gw.v_q_g_flat`` / ``gw.v_q_bispinor``; nothing in
this file does FFTs or μ × ν tiling any more.
"""

from typing import Callable, Optional

import h5py
import numpy as np
import jax
from jax.sharding import Mesh

from file_io.paths import resolve_input_path
from ffi import _services      # noqa: F401  (path bootstrap; dies with the
from common.log import get_logger

log = get_logger(__name__)

                               # owner's workspace fix -- see _services.py)

_services.ensure_on_path()

#: The 3D mini-BZ body head.  Lives in :func:`vcoul.minibz` since
#: 2026-08-07 and is re-exported here VERBATIM — including the seed=42 /
#: nmc=2**18 defaults, which the ``si_bse_debug`` frozen reference pins.
#: ``tests/test_vcoul_minibz_head_draw.py`` imports it from THIS path
#: (the head-draw guard doubles as shim coverage); ``gw.v_q_g_flat``
#: imports the public API since the 2026-08-07 replumb.
from vcoul import (                                         # noqa: E402,F401
    build_miniBZ_dq_cart,
    build_v_head_miniBZ_fn_3d,
)


def compute_v_q_per_G(
    q_irr_frac: np.ndarray,
    gvec_components: np.ndarray,
    *,
    bvec: np.ndarray,
    cell_volume: float,
    sys_dim: int,
    vcoul_cutoff_ry: float | None = None,
    bdot: np.ndarray | None = None,
    fft_grid: np.ndarray | None = None,
    v_head_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    screening_parameter: float = 0.0,
) -> np.ndarray:
    """Compute ``v(q+G)`` at the per-q WFN.h5-style G-list.

    Evaluates the bare (optionally 2D-truncated) Coulomb ``v(q+G)`` — or, when
    ``screening_parameter > 0``, the short-range HSE erfc-screened Coulomb
    ``(8 pi / |q+G|^2) (1 - exp(-|q+G|^2 / (4 mu^2))) / cell_volume`` (with the
    ``|q+G| = 0`` slot zeroed for analytical head injection) — directly on the
    per-q ``gvec_components`` table (rather than a full FFT grid).  Returns one
    ``(ngkmax,)`` row of ``v(q+G)`` per q in ``q_irr_frac``.

    Pad slots in ``gvec_components`` (sentinel Miller index
    ``(-nx/2, -ny/2, -nz/2)``) get whatever ``v`` is at that
    position — caller need not zero them because the contract uses
    ζ̃ = 0 at those slots.

    Parameters
    ----------
    q_irr_frac : ``(n_q, 3)`` float64
        Fractional q-vectors in BGW-wrap convention (already divided
        by kgrid).
    gvec_components : ``(n_q, 3, ngkmax)`` int32
        Per-q Miller indices from ``isdf_header.gvec_components``.
    bvec, cell_volume, sys_dim, vcoul_cutoff_ry, bdot, fft_grid
        Coulomb geometry / truncation.  ``vcoul_cutoff_ry`` zeroes
        ``v`` at G's with |q+G|² past the cutoff (== V_q's bare-Coulomb
        cutoff; may be < the ζ-sphere cutoff that built
        ``gvec_components``).  ``bdot`` / ``fft_grid`` are read only by
        the 0-D box kernel.
    v_head_fn : callable or None, optional
        Mini-BZ head-slot evaluator for bare 3D Coulomb.  Ignored when
        ``screening_parameter > 0`` (the short-range HSE kernel is finite at
        ``q -> 0`` and has no integrable singularity).
    screening_parameter : float, optional
        Range-separation inverse length ``mu >= 0`` in ``bohr^-1``.  ``0.0``
        (default) uses the bare ``get_kernel(sys_dim)`` path identically.

    Returns
    -------
    v_q_per_G : ``(n_q, ngkmax)`` float64
        ``v(q+G)`` evaluated at every (q, G) in the components table.

    Notes
    -----
    This is a *host-side* helper — the per-q ``v(q+G)`` is built once
    at consumer setup and pushed to device.  Not jitted; not sharded.
    For very large ngkmax this could be vectorised across q on device,
    but it's a one-shot cost per V_q run.

    Since 2026-08-06 this is a **thin dispatcher** over the single
    ``v(q+G)`` driver — since the 2026-08-07 audit-arm consensus it goes
    straight to :func:`vcoul.v_qG_table`; the arithmetic lives once per
    dimensionality in ``vcoul.{bulk_3d,slab_2d,box_0d,hse_sr}`` and is
    shared with :meth:`CoulombKernel.v_qG`.
    """
    mu = float(screening_parameter)
    if not np.isfinite(mu) or mu < 0.0:
        raise ValueError(
            f"compute_v_q_per_G: screening_parameter must be finite and >= 0; got {screening_parameter!r}"
        )
    if mu > 0.0:
        from vcoul import CoulombGeometry, ShortRangeHSE, v_qG_table
        return v_qG_table(
            ShortRangeHSE(mu, zero_q0=True), q_irr_frac, gvec_components,
            geometry=CoulombGeometry(bvec=bvec, cell_volume=cell_volume,
                                     bdot=bdot, fft_grid=fft_grid),
            vcoul_cutoff_ry=vcoul_cutoff_ry,
            v_head_fn=None,
        )
    if sys_dim not in (0, 2, 3):
        raise NotImplementedError(
            f"compute_v_q_per_G: sys_dim must be 0 / 2 / 3; got {sys_dim}")
    # Straight to the public API (audit-arm consensus, 2026-08-07): the loose
    # arguments here ARE the CoulombGeometry fields, so hopping through
    # the gw.coulomb shim adapter was a redundant double translation —
    # and the only src/ site that reached a shim submodule.
    from vcoul import CoulombGeometry, get_kernel, v_qG_table
    return v_qG_table(
        get_kernel(sys_dim), q_irr_frac, gvec_components,
        geometry=CoulombGeometry(bvec=bvec, cell_volume=cell_volume,
                                 bdot=bdot, fft_grid=fft_grid),
        vcoul_cutoff_ry=vcoul_cutoff_ry,
        v_head_fn=v_head_fn,
    )


def compute_all_V_q(
    zeta_io,
    *,
    kgrid: tuple[int, int, int],
    fft_grid: tuple[int, int, int],
    bvec: np.ndarray,
    cell_volume: float,
    mesh_xy: Mesh,
    sys_dim: int = 2,
    bdot: np.ndarray | None = None,
    mc_average_vcoul_body: bool = True,
    bare_coulomb_cutoff: float | None = None,
    bgw_v_grid_fn=None,
    verbose: bool = True,
    sym=None,
    centroid_indices: np.ndarray | None = None,
    centroid_lattice=None,
    g_chunk_size: int = 0,              # 0 = auto v_q_g_flat._plan_vq_tiles
    consume_fit_factor: bool = False,
    retain_wedge: bool = False,
    return_host_spill: bool = False,
) -> tuple[jax.Array, jax.Array]:
    """Compute V_qmunu(q,μ,ν) and g0_μ(q) at q=0 from a sharded ζ HDF5.

    Thin dispatcher over the single live V_q path.  When the on-disk
    ``ζ`` is in **G-flat** layout — the only thing
    :func:`fit_zeta_to_h5` writes — this routes to
    :func:`gw.v_q_g_flat.compute_all_V_q_g_flat`: per-q, G-chunked
    contract on the writer's per-q WFN.h5-style sphere (no FFT, no
    shared-sphere conversion, no μ × ν tiling).  Any other on-disk
    layout raises :class:`NotImplementedError` — the legacy r-space
    tile path (``gw/v_q_tile.py``) was deleted 2026-07-02.

    Working-set memory is the V tile, one ζ̃ q-tile and one G panel per
    operand, all ÷P; the q-tile and the auto panel width are sized from the
    live V_q memory budget (``v_q_g_flat._plan_vq_tiles``), so there is no
    byte-budget knob.
    """
    # G-flat dispatch — when the loader carries the new per-q sphere
    # components, hand off to the G-flat orchestrator (synchronous q-tile
    # reads; every q in one read whenever they fit the budget).
    if getattr(zeta_io, 'zeta_layout', None) == 'G_flat':
        from .v_q_g_flat import compute_all_V_q_g_flat
        return compute_all_V_q_g_flat(
            zeta_io,
            kgrid=kgrid, fft_grid=fft_grid,
            bvec=bvec, cell_volume=cell_volume,
            mesh_xy=mesh_xy,
            sys_dim=sys_dim, bdot=bdot,
            bare_coulomb_cutoff_ry=bare_coulomb_cutoff,
            bgw_v_grid_fn=bgw_v_grid_fn,
            mc_average_vcoul_body=mc_average_vcoul_body,
            g_chunk=(int(g_chunk_size) if g_chunk_size > 0 else None),
            verbose=verbose, sym=sym,
            centroid_indices=centroid_indices,
            centroid_lattice=centroid_lattice,
            consume_fit_factor=consume_fit_factor,
            retain_wedge=retain_wedge,
            return_host_spill=return_host_spill,
        )

    raise NotImplementedError(
        "compute_all_V_q: only the G-flat zeta layout is supported. "
        "fit_zeta_to_h5 writes G_flat exclusively; the r-space tile path "
        "was removed 2026-07-02.")


# ---------------------------------------------------------------------------
# Optional BGW vcoul override (moved from gw/gw_driver_helpers.py 2026-07-09
# — flag-gated diagnostic that belongs with the V_q machinery it feeds).
# ---------------------------------------------------------------------------

def build_bgw_v_grid_fn(
    config, *,
    wfn,
    sym,
    input_dir: str,
    print_fn=print,
) -> Optional[Callable[[tuple], np.ndarray]]:
    """Build the optional BGW vcoul override closure (or None).

    When ``config.head.use_bgw_vcoul`` is set the GW driver substitutes
    BGW's MC-averaged ``v(q+G)`` for LORRAX's internal head-only
    mini-BZ average — this enables bit-reproducible BGW comparisons.
    The returned callable maps a fractional q-tuple to a dense G-grid
    of Coulomb values; pass it through to ``compute_V_q``.

    Returns ``None`` when the override is disabled, so callers can do
    ``bgw_v_grid_fn = build_bgw_v_grid_fn(...)`` unconditionally.
    """
    from file_io.commit_state import open_h5_settled
    head = config.head
    if not head.use_bgw_vcoul:
        return None
    if head.bgw_vcoul_file is None:
        raise ValueError(
            "head.use_bgw_vcoul=true requires head.bgw_vcoul_file to be set"
        )

    from file_io import read_bgw_vcoul, fill_v_grid_for_q

    bgw_path = resolve_input_path(input_dir, head.bgw_vcoul_file)
    log.info(f"  BGW vcoul override: loading {bgw_path}")
    bgw_table = read_bgw_vcoul(bgw_path)
    log.debug(
        f"    {bgw_table.q_fracs.shape[0]} unique q-points, "
        f"G counts per q: {[len(g) for g in bgw_table.G_miller_per_q]}"
    )

    cell_volume = float(wfn.cell_volume)
    fft_grid = tuple(int(x) for x in wfn.fft_grid)

    # BGW's vcoul file only stores unique IBZ q's; mapping LORRAX's
    # full-BZ q to those needs the full crystal sym group.  A nosym WFN
    # stores only identity in mf_header/symmetry/mtrx, so allow pulling
    # the 48 ops from an aux sym-reduced WFN when provided.
    if head.bgw_vcoul_sym_wfn:
        aux_path = resolve_input_path(input_dir, head.bgw_vcoul_sym_wfn)
        with open_h5_settled(aux_path, "r") as fsym:
            sym_real = np.asarray(
                fsym["mf_header/symmetry/mtrx"][:], dtype=np.int32)
        log.debug(f"    crystal sym ops loaded from {aux_path}: {sym_real.shape[0]}")
        sym_mats_k = sym_real.transpose(0, 2, 1).copy()
    else:
        sym_mats_k = np.asarray(sym.sym_mats_k, dtype=np.int32)

    def bgw_v_grid_fn(q_frac_tuple):
        return fill_v_grid_for_q(
            bgw_table, q_frac_tuple, fft_grid, cell_volume,
            sym_mats_k=sym_mats_k,
        )

    return bgw_v_grid_fn
