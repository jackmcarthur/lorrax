"""BSE interpolation setup — fine-k wfn recovery via standard htransform.

Top-level entry point for the BSE-interpolation handoff. Takes the
coarse-grid htransform outputs (``ctilde``, ``B_at_mu``, ``enk_sigma``)
plus a finer uniform k-grid spec, and produces wfns at the
already-selected coarse-grid centroids on the fine grid via the
standard htransform pipeline:

    fH_R, L_R  = build_fH_R(ctilde, enk_sigma, kgrid_co,       # one program:
                            backmap=Φ^T)                      # node-pair kernel and
    L_R        = ifft_k Φ^T_k (−f(E_k)) C̃_k†                  # back-map kernel
    X_q        = Σ_R Σ_T w_ij e^{-2πi q·(R+LT)} X_R           # per-pair WS sum
    (lam, c)   = top_block_eigh(fH_q, C̃ of nearest coarse k)  # fitted f(ε), eigvecs in C̃'s frame
    ψ_n,q(r_μ) = [L_q c_n,q]_μ / (−lam_n)                    # at the centroids (exact on-grid)

``Φ^T`` are the fitted states at the ISDF centroids (the back-map targets:
the nodes themselves when the nodes are the centroids).

The resulting wfns are returned as the canonical X/Y-sharded bundle
used elsewhere in LORRAX (matching ``load_centroids_band_chunked``),
ready to drop in as a BSE interpolation input.

This module deliberately stays narrow: it calls the core htransform
routines (``build_fH_R``, ``node_pair_table``, ``newton_inv``) and
adds only the fine-grid k-list construction, the per-q top-block path, and
the X/Y reshard.
"""

from __future__ import annotations

import time
from types import SimpleNamespace
from functools import partial

import numpy as np
import jax
import jax.numpy as jnp
from jax import lax, shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from ffi import _services      # noqa: F401  (path bootstrap; dies with the
                                 # owner's workspace fix -- see _services.py)

_services.ensure_on_path()

from distrib_la import mesh_key as _mesh_key   # noqa: E402
from common.log import get_logger, message
from common.collectives import (
    device_put_process_local,
    is_host_spill,
    release_host_spill,
)
# Physical target and q counts need not divide the process grid. The
# projection and bundle epilogue below keep their legal carriers until the
# explicit output layout is established; fit_sharding is not their padding.
from common.sharding_fit import fit_sharding as _fit
from runtime.padding import padded_axis
# The (i,j)-face → q-batch move below is a layout change XLA cannot lower in
# one step; ``common.staged_reshard`` is the two-all_to_all staging that makes
# it legal.  See the block at ``fH_q(qbatch)``.
from common.staged_reshard import (
    batch_to_face_reshard,
    concatenate_sharded_axis,
)

from .fh_interp import (
    NODE_ROUTES,
    TOP_BLOCK_PAD,
    _herm_q_local,
    _size_qbatched_batch,
    ibz_unfold_cache_key,
    _newton_inv_masked,
    admit_node_route,
    build_fH_R,
    coarse_start_block,
    compile_and_price,
    log_top_block,
    newton_inv,
    node_fold_box,
    node_fourier,
    node_fourier_1r_stream,
    node_fourier_grid,
    node_pair_table,
    node_route_map,
    pair_ws_grid_plan,
    pair_ws_grid_plan_uses_fft,
    require_newton_converged,
    should_force_face_route,
    start_columns,
    top_block_eigh,
    top_block_pad,
)

# ``logger``, not ``log``: ``compute_wfns_fi`` names its ``log_fn`` seam ``log``.
logger = get_logger(__name__)


_BSE_CHUNK_KERNELS: dict = {}


def estimate_qbat_bytes(
    *,
    rank: int,
    t_carrier: int,
    nb_co: int,
    bs: int,
    ndev: int,
    nk_co: int = 1,
    use_grid_fft: bool = False,
    grid_plan: dict | None = None,
    n_box: int | None = None,
    fine_grid: tuple[int, int, int] | None = None,
    box_shape: tuple[int, int, int] | None = None,
) -> tuple[float, float]:
    """Return ``(total_bytes, new_bytes)`` per rank for ``q-batched`` ``_chunk_q``.

    Delegates to :func:`common.memory_plan.estimate_htransform_qbat_bytes` so
    runtime route admission and top-of-log ``MEMORY PLAN`` share one formula.
    """
    from common.memory_plan import estimate_htransform_qbat_bytes

    return estimate_htransform_qbat_bytes(
        rank=rank,
        t_carrier=t_carrier,
        nb_co=nb_co,
        bs=bs,
        ndev=ndev,
        nk_co=nk_co,
        use_grid_fft=use_grid_fft,
        grid_plan=grid_plan,
        n_box=n_box,
        fine_grid=fine_grid,
        box_shape=box_shape,
        top_block_pad=top_block_pad(nb_co),
    )


@jax.jit
def _newton_inv_real(f_params, lam):
    """Single compiled Newton inverse over traced ``f_params = [a_f, n_f, shift]``."""
    return newton_inv(f_params[0], f_params[1], f_params[2], lam.real)


def _parse_kgrid_fine(spec) -> tuple[int, int, int]:
    """Accept '8 8 1', '8,8,1', or a tuple/list."""
    if isinstance(spec, (tuple, list)):
        parts = list(spec)
    else:
        parts = str(spec).replace(',', ' ').split()
    if len(parts) != 3:
        raise ValueError(f"kgrid_fine must have 3 entries, got {spec!r}")
    return tuple(int(x) for x in parts)


def parse_kgrid_shift(spec) -> tuple[float, float, float]:
    """``kgrid_fine_shift``: kgrid.x's dk, ``"dx dy dz"`` in fractions of one
    fine-grid step, each reduced to [0, 1).  Empty or None -> (0, 0, 0)."""
    if spec is None or (isinstance(spec, str) and not spec.strip()):
        return (0.0, 0.0, 0.0)
    parts = list(spec) if isinstance(spec, (tuple, list)) else \
        str(spec).replace(',', ' ').split()
    if len(parts) != 3:
        raise ValueError(f"kgrid_fine_shift takes three numbers dx dy dz (kgrid.x's dk, "
                         f"in fractions of one fine-grid step), got {spec!r}")
    vals = tuple(float(str(x).replace('d', 'e').replace('D', 'e')) for x in parts)
    if not all(np.isfinite(vals)):
        raise ValueError(f"kgrid_fine_shift must be finite, got {spec!r}")
    return tuple(float(v % 1.0) for v in vals)


def uniform_kgrid_frac(kgrid: tuple[int, int, int],
                       shift=(0.0, 0.0, 0.0)) -> np.ndarray:
    """The uniform k grid k_i = (i + dk)/N in crystal coords, C order (ix
    slowest), wrapped to (-0.5, 0.5]; ``shift`` is kgrid.x's dk (fractions of
    one step).  Host float64."""
    nx, ny, nz = kgrid
    dx, dy, dz = (float(s) for s in shift)
    ix = (np.arange(nx, dtype=np.float64) + dx) / nx
    iy = (np.arange(ny, dtype=np.float64) + dy) / ny
    iz = (np.arange(nz, dtype=np.float64) + dz) / nz
    grid = np.stack(np.meshgrid(ix, iy, iz, indexing='ij'), axis=-1).reshape(-1, 3)
    return (grid + 0.5) % 1.0 - 0.5


def uniform_kgrid_ibz_frac(kgrid: tuple[int, int, int], sym,
                           shift=(0.0, 0.0, 0.0), *, tol: float = 1e-8):
    """Reduce a uniform fine grid ``kgrid`` (with ``shift``) to its crystal IBZ.

    Uses only active symmetries of ``sym`` that map the shifted grid onto
    itself.  Returns ``(q_irr_frac, irr_idx, sym_idx, kirr_fullids)`` where
    ``S[sym_idx[q]] @ q_irr_frac[irr_idx[q]] == q_full[q] (mod 1)``.
    """
    q_full = uniform_kgrid_frac(kgrid, shift)
    nq = int(q_full.shape[0])
    if sym is None or nq == 0:
        idx = np.arange(nq, dtype=np.int32)
        return q_full, idx, np.zeros(nq, dtype=np.int32), idx
    sym_mats_k = np.asarray(getattr(sym, "sym_mats_k", ()), dtype=np.int64)
    if sym_mats_k.ndim != 3 or sym_mats_k.shape[0] == 0:
        idx = np.arange(nq, dtype=np.int32)
        return q_full, idx, np.zeros(nq, dtype=np.int32), idx
    active = getattr(sym, "active_symmetry_rows", None)
    active_rows = (np.arange(sym_mats_k.shape[0], dtype=np.int32)
                   if active is None else np.asarray(active, dtype=np.int32))
    kg = np.asarray(kgrid, dtype=np.float64).reshape(3)
    sh = np.asarray(shift, dtype=np.float64).reshape(3)
    # Build integer key map for O(1) lookup of S @ q on the shifted grid.
    key_of = {}
    for i in range(nq):
        coords = np.rint(q_full[i] * kg - sh).astype(np.int64) % np.asarray(kgrid, dtype=np.int64)
        key_of[(int(coords[0]), int(coords[1]), int(coords[2]))] = i
    # Keep only active ops preserving the shifted fine grid.
    valid_rows = []
    for r in active_rows:
        S = sym_mats_k[int(r)]
        if np.any((np.asarray(kgrid, dtype=np.int64)[:, None] * S) % np.asarray(kgrid, dtype=np.int64)[None, :] != 0):
            continue
        q0_rot = S @ (sh / kg)
        d0 = q0_rot * kg - sh
        if float(np.max(np.abs(d0 - np.rint(d0)))) <= tol:
            valid_rows.append(int(r))
    if not valid_rows:
        idx = np.arange(nq, dtype=np.int32)
        return q_full, idx, np.zeros(nq, dtype=np.int32), idx

    irr_idx = np.full(nq, -1, dtype=np.int32)
    sym_idx = np.full(nq, -1, dtype=np.int32)
    kirr_list: list[int] = []
    kg_i = np.asarray(kgrid, dtype=np.int64)
    for i in range(nq):
        if irr_idx[i] >= 0:
            continue
        r_id = len(kirr_list)
        kirr_list.append(i)
        qi = q_full[i]
        irr_idx[i] = r_id
        sym_idx[i] = valid_rows[0]
        for s_row in valid_rows:
            q_rot = sym_mats_k[s_row].astype(np.float64) @ qi
            c = np.rint(q_rot * kg - sh).astype(np.int64) % kg_i
            j = key_of.get((int(c[0]), int(c[1]), int(c[2])), -1)
            if j >= 0 and irr_idx[j] < 0:
                irr_idx[j] = r_id
                sym_idx[j] = s_row
    kirr = np.asarray(kirr_list, dtype=np.int32)
    return q_full[kirr], irr_idx, sym_idx, kirr


#: The f-shoulder tripwire's floor on ``min_k |f(ε_b)| / max|f|``, over the
#: bands ``compute_wfns_fi`` RETURNS.  Default 0.0 — refuse only when a
#: returned band's f is EXACTLY zero somewhere in the zone, which is the
#: measured failure and not a tolerance judgement.
FI_FSHOULDER_TOL_DEFAULT = 0.0


def _f_shoulder_gate(f_eps, b_min: int, b_max: int, shift: float, log_fn,
                     rank: int | None = None,
                     where: str = "compute_wfns_fi"):
    """REFUSE when a RETURNED band is invisible to ``fH`` at some k.

    THE MECHANISM, in one sentence: ``f`` is identically zero for ε ≥
    ``shift`` and ``htransform._f_params_from_energies`` sets ``shift =
    max_k ε[nb−1]``, so the top band of the htransform's own window
    contributes EXACTLY NOTHING to ``fH = Σ_n f(ε_n) c_n c_nᴴ`` at the k that
    attains that maximum, and ``f`` vanishes to second order approaching it
    — which puts a whole SHOULDER of bands below the top at a per-cent or
    less of fH's weight.  Those eigenvector slots are degenerate with fH's
    own ``(rank − nb)``-dimensional null space and ``eigh`` fills them with
    arbitrary directions out of it.  The returned ψ for such a band is not
    slightly wrong; it is a different vector.

    WHY A GATE AND NOT A DOC LINE.  This cost five lanes.  The representation
    was fine every time — ``ctilde`` orthonormality 8.9e-15 and the Galerkin
    residual 4.3e-15 on the parent where the tile null read 140 — so every
    instrument the tree already had exonerated the htransform, correctly, and
    the defect was in the REQUEST.  Measured signature
    (``tests/known_failures/2026-08-11-fifth-wall-is-the-f-transform-shoulder.md``
    §2), from the runs' own ``enk_sigma``:

        dp2628n20  nb 20, ZERO guards:  bands 16..19 read min_k |f|/max|f| =
                   0.000000, exactly zero at 3 k each; α-space overlap
                   ‖O[m,:]‖ collapses to 0.23…0.27; tile null 1.267.
        p2628n52   nb 52, ZERO guards:  bands 50, 51 zero at 8 k each.
        The bands that SURVIVE never get closer to zero than ~4e-4 of
        max|f| and come back at ‖O[m,:]‖ = 1.000000 at every k.

    So the good and the bad are separated by four decades with nothing in
    between, and a floor at exactly zero is the whole discrimination.

    THE FIX IS GUARD BANDS, not a wider tolerance: widen the htransform
    window ABOVE what you ask back (``initialize_wfns(n_guard_bands=…)``,
    ``bse.vq_interp.refit_prepare``), so the shoulder lands on bands nobody
    reads.  ``b_min``/``b_max`` index ``ctilde``'s band axis, which is the
    same axis ``f_eps`` carries and — ``f`` being monotone in ε — the same
    ascending-eigenvalue slice the caller takes out of ``fH_q``.
    """
    tol = FI_FSHOULDER_TOL_DEFAULT
    fa = np.abs(np.asarray(f_eps, dtype=np.float64))     # (nb_co, nk_co)
    fmax = float(fa.max()) if fa.size else 0.0
    if fmax <= 0.0:
        raise ValueError(
            f"{where}: max|f(ε)| over the whole htransform window is "
            "zero — every band is at or above the f-transform's shift, so fH "
            "is identically zero and its eigenvectors are pure noise.  This "
            "is an energy-array problem (a zeroed or sentinel enk_sigma), "
            "not a window one.")
    ratio = fa[b_min:b_max, :].min(axis=1) / fmax        # per RETURNED band
    n_zero_k = int((fa[b_min:b_max, :] == 0.0).sum())
    worst_b = int(np.argmin(ratio)) + b_min
    worst = float(ratio.min())
    n_guard = int(fa.shape[0]) - int(b_max)
    if log_fn is not None:
        log_fn(f"  [gate] f-shoulder over the RETURNED bands "
               f"[{b_min}, {b_max}) of {int(fa.shape[0])} "
               f"({n_guard} guard band(s) above): "
               f"min_b min_k |f(ε_b)|/max|f| = {worst:.6e} at band {worst_b} "
               f"(shift = {shift:.8f} Ry; {n_zero_k} exactly-zero (band, k) "
               f"slot(s) in the returned window)")
    if worst <= tol:
        raise ValueError(
            f"{where}: band {worst_b} of the RETURNED window "
            f"[{b_min}, {b_max}) is invisible to fH — "
            f"min_k |f(ε_{worst_b})|/max|f| = {worst:.6e} at or below the "
            f"{tol:.1e} floor, with {n_zero_k} exactly-zero (band, k) slot(s) "
            f"in the window.  f(ε) ≡ 0 for ε ≥ shift = {shift:.8f} Ry "
            f"(= max_k ε of the TOP band of ctilde's own window), so this "
            f"band contributes nothing to fH = Σ_n f(ε_n) c_n c_nᴴ at those "
            f"k; its eigenvector slot is degenerate with fH's "
            + (f"{int(rank) - int(fa.shape[0])}-dimensional "
               if rank is not None else "")
            + f"null space and eigh fills it with an arbitrary direction out "
            f"of that space. "
            f"The returned ψ for that band is a DIFFERENT VECTOR, not an "
            f"approximate one, and every pair density built from it is wrong "
            f"— measured at 1.267 on a 5.0e-02 tile-null bracket.\n"
            f"  THE FIX IS GUARD BANDS, and it is the ONLY fix: widen the "
            f"htransform window above what you ask back, so the shoulder "
            f"lands on bands nobody reads.  There are currently {n_guard}; "
            f"how many you need is the DEPTH OF THE DEAD SET printed above "
            f"({n_zero_k} exactly-zero (band, k) slots), which was four bands "
            f"on a 20-band window and two on a 52-band one.  In a deck: raise "
            f"``number_cond_bands_coarse`` (or ``ncond``) above the window you "
            f"return (``number_cond_bands_fine``, the ζ-fit window).  In code: "
            f"``htransform.initialize_wfns(n_guard_bands=…)``, which "
            f"``bse.vq_interp.refit_prepare`` drives from "
            f"``--refit-guard-bands``.")
    return worst


def resolve_conduction_window(enk_sigma, *, nb_window: int, nval_in: int,
                              n_cond: int, tol_ry: float, mode: str,
                              input_file: str, log_fn=print):
    """``(b_min, b_max, n_guard)``: the BSE conduction bands inside the fH.

    fH is built from every band of ``ctilde`` and only the sub-window
    ``[b_min, b_max)`` is returned, so a full-band ``ctilde`` gives a full-band
    fH however few conduction bands the BSE keeps, and the kept bands sit
    strictly inside it, guarded above.  A sliver window whose top edge cuts a
    near-degenerate (Kramers) pair rings 100–1000 meV off-grid.  The window is
    two-sided: a wider one asks the nodal basis to represent more states (the
    metric eps of the fit and the node count per fitted band), which the
    all-coarse transformed-energy receipt and the consumer's on-grid energy
    gate measure.

    ``nb_window`` is the band count of the htransform fH (``ctilde``);
    ``enk_sigma`` is its ``(nb, nk)`` energies, window-relative like
    ``b_min = nval_in`` and ``b_max = nval_in + n_cond``.  The window must fit (it refuses otherwise), and its edges are
    checked for a cut multiplet (``common.band_degeneracy``, report-only:
    ``b_max`` is pinned to the loader's ``n_cond``, and widening it here would
    desynchronise the conduction caches from the BSE window).  ``n_guard`` is
    the conduction bands above the selection: fewer than 4 lets the top edge
    ring off-grid; more than 16 asks the nodal basis to represent states the
    kernel never uses.  Both warn.
    """
    from common.band_degeneracy import check_band_window
    nb_window = int(nb_window)
    b_min, b_max = int(nval_in), int(nval_in) + int(n_cond)
    n_guard = nb_window - b_max
    if b_max > nb_window:
        raise ValueError(
            f"BSE conduction window [{b_min},{b_max}) exceeds the htransform "
            f"fH window ({nb_window} bands): raise nband in {input_file} to "
            f">= {b_max}, or drop number_cond_bands_fine to <= {nb_window - int(nval_in)}")
    check_band_window(
        np.asarray(enk_sigma).T, b_min, b_max, tol_ry=tol_ry, mode=mode,
        where="exciton_bands htransform conduction window", log=log_fn)
    if n_guard < 4:
        logger.warning(
            f"only {n_guard} conduction guard band(s) above the BSE selection",
            extra=message(
                id="bse_guard_bands_few",
                found=("conduction guard bands", n_guard),
                needs="at least 4: a selection boundary near a Kramers pair "
                      "can ring off-grid",
                fix=f"widen the input's ncond/nband (>= {b_max + 4} bands)"))
    if n_guard > 16:
        logger.warning(
            f"htransform fH spans {nb_window} bands with {n_guard} "
            f"conduction guards above the BSE window",
            extra=message(
                id="bse_guard_bands_many",
                found=("conduction guard bands", n_guard),
                needs="a window no wider than 16 guards: a LARGE interp "
                      "window is not automatically more accurate",
                fix="keep nband just above the BSE window unless both the "
                    "all-coarse transformed-energy receipt and this driver's "
                    "on-grid energy gate remain controlled"))
    log_fn(f"  full-band htransform: fH over {nb_window} bands "
           f"({int(nval_in)}v + {nb_window - int(nval_in)}c); BSE conduction "
           f"[{b_min},{b_max}) = {int(n_cond)} band(s) + {n_guard} guard(s)")
    return b_min, b_max, n_guard


def _project_fine_wfns(lam, U, L, b_min, b_max, nspinor, n_mu, n_mu_out):
    """Project nodal states directly to a legal padded spin/centroid carrier.

    The back-map packs physical targets at ``s*n_mu + mu``. Reindexing that
    flat padded carrier avoids an unshardable intermediate of width n_mu;
    every added centroid is exactly zero, independently of target pad data.
    """
    c = U[..., b_min:b_max]
    # Scale the skinny (..., rank, nb_fi) eigenvectors before multiplying by
    # L (..., t_carrier, rank) — avoids a full (..., t_carrier, nb_fi) division pass.
    # Guard against zero or positive Gibbs overshoot (f(eps) < 0 on fitted window).
    neg_lam = -lam[..., None, b_min:b_max]
    lam_floor = jnp.maximum(
        1e-12 * jnp.max(jnp.abs(neg_lam), axis=-1, keepdims=True), 1e-12
    )
    valid_lam = neg_lam > lam_floor
    scaled_c = jnp.where(valid_lam, c / jnp.where(valid_lam, neg_lam, 1.0), 0.0)
    nodal = L @ scaled_c
    if n_mu_out == n_mu:
        # Keep the original projection when its physical width already tiles.
        targets = nodal[..., :nspinor*n_mu, :].reshape(
            nodal.shape[:-2] + (nspinor, n_mu_out, c.shape[-1]))
    else:
        spin = jnp.arange(nspinor)[:, None]
        mu = jnp.arange(n_mu_out)[None, :]
        indices = jnp.where(mu < n_mu, spin*n_mu+mu, 0).reshape(-1)
        targets = jnp.take(nodal, indices, axis=-2)
        targets = targets.reshape(nodal.shape[:-2] + (nspinor, n_mu_out, c.shape[-1]))
        targets = jnp.where((mu < n_mu)[..., None], targets, 0)

    return lam[..., b_min:b_max], jnp.moveaxis(targets, -1, -3), c


def compute_wfns_fi(
    *,
    ctilde: jax.Array,
    B_at_mu,
    enk_sigma: jax.Array,
    kgrid_co: tuple[int, int, int],
    kgrid_fine=None,
    band_window_fi: tuple[int, int],
    mesh_xy: Mesh,
    a_band_index: int | None = None,
    batch_size: int | None = None,
    q_list=None,
    kgrid_shift=None,
    return_coeffs: bool = False,
    n_mu_out: int | None = None,
    use_low_mem_eigh: bool = False,
    htransform_quality_record_fn=None,
    log_fn=None,
    sym=None,
    ibz_fine: bool = False,
    need_x: bool = True,
):
    """Recover ψ at the ISDF centroids on a finer uniform k-grid — or on an
    EXPLICIT list of arbitrary q (the arbitrary-Q generalization,
    arbitrary_q_bse.md §1/§2a: e.g. the shifted grid {k + Q}).

    Args:
        ctilde:    (nk_co, nb, rank) orthonormal nodal coefficients C̃_k.
                   ``build_fH_R`` consumes paired rank-sharded views, so this
                   may arrive rank-sharded or replicated.
        B_at_mu:   :class:`isdf.galerkin.NodalInterp` — the nodal values,
                   the states at the centroids (the back-map targets) and
                   the geometry; ``shape`` = (rank, ns, n_μ).
        enk_sigma: (nb, nk_co) DFT band energies in Ry.
        kgrid_co:  (nkx, nky, nkz) coarse uniform k-grid.
        kgrid_fine:  (nkx_fi, nky_fi, nkz_fi) fine k-grid; tuple/list/string.
                   Mutually exclusive with ``q_list``.
        band_window_fi: (b_min, b_max) — sub-window of the htransform band
                   axis to RETURN on the fine grid (0-based, exclusive end).
                   fH is ALWAYS built from every band in ``ctilde``; this
                   window only selects which eigenpairs are returned, so the
                   returned bands sit interior to fH, guarded above.  The
                   top-block solve converges exactly these returned bands
                   (the guards above are not read; the topmost ones sit at
                   f = 0 beside the null space and need not converge).
        mesh_xy:   ('x','y') device mesh.
        a_band_index: optional band index for the f-transform 'a' parameter
                   (defaults to the top of the htransform window).
        batch_size: q-points per chunk (deck key ``wfn_fi_q_chunk``);
                   ``None`` / ``<= 0`` (the DEFAULT) means N_q_co =
                   prod(kgrid_co): one chunk then costs, on the q-batched
                   route, the bytes of fH_R itself, which the run has already
                   afforded.  Rounded UP to a multiple of the device count so
                   the q axis splits.
        q_list:    optional (nq, 3) fractional q — evaluate at exactly these
                   points instead of a uniform grid (wrapped to (−0.5, 0.5]).
        kgrid_shift: with ``kgrid_fine``, kgrid.x's dk ``(dx, dy, dz)`` in
                   fractions of one fine-grid step: k_i = (i + dk)/N.
        n_mu_out: optional output centroid carrier, at least the physical
                   target count and divisible by both mesh axes. Defaults to
                   their least common multiple above that count. Padding is
                   exact zero inside the priced projection program.
        return_coeffs: also return the eigenvector coefficients
                   ``.coeffs_fi`` (nk_fi, rank, nb_fi), rank-sharded over
                   all mesh ranks (y,x) (the canonical Galerkin rank carrier).
        need_x:    when ``True`` (default), also build the X-sharded transpose
                   view ``.psi_rmuT_X`` ``(nk_fi, mu_out, nb_fi, ns)`` at
                   ``P(None, 'x', None, None)``.  Pass ``False`` when the
                   consumer reads only ``.psi_rmu_Y`` (e.g. ``bse_densify``),
                   skipping the second all-to-all and returning
                   ``.psi_rmuT_X = None``.
        use_low_mem_eigh: the deck's ``linalg = distributed``: no rank may
                   hold a whole (rank, rank) matrix, so only the face route
                   is admitted.  Otherwise ``lxkit.memory`` admits the
                   q-batched route (whole matrices of a rank's own q rows,
                   one batched solve) where its compiled program fits the
                   room, else the face route (one q at a time, every matrix
                   tiled over the mesh) — the mesh backup of route
                   completeness (GATE nmu2_no_backup).
        log_fn:    optional logger.

    Returns:
        SimpleNamespace bundle (matching ``file_io.tagged_arrays`` convention):
            .n_mu_logical: physical target count (B_at_mu geometry unchanged)
            .n_mu_carrier: padded centroid extent of both wavefunction views
            .psi_rmu_Y:  (nk_fi, nb_fi, ns, mu_out)  P(None, None, None, 'y')
            .psi_rmuT_X: (nk_fi, mu_out, nb_fi, ns)  P(None, 'x', None, None)
            .enk_full:   (nk_fi, nb_fi)           recovered DFT energies (Ry)
                                                  via ``newton_inv`` of fH_q eigvals
            .lam_fi:     (nk_fi, nb_fi)           raw fH_q eigenvalues (= f(ε_n,q))
            .coeffs_fi:  (nk_fi, rank, nb_fi)     only when ``return_coeffs``
            .q_frac:     (nk_fi, 3) host float64  fractional q of each row,
                                                  wrapped to (−0.5, 0.5]

    Both wfn copies live on-device and are sharding-distinct so any
    contraction over (n_μ) along either mesh axis stays local.
    """
    log = log_fn if log_fn is not None else (lambda *a, **kw: None)
    if (kgrid_fine is None) == (q_list is None):
        raise ValueError("pass exactly one of kgrid_fine / q_list")
    nb_co = int(ctilde.shape[1])
    rank = int(ctilde.shape[2])
    # Galerkin fit/read always supply this rank carrier. Keeping the returned
    # coefficient bank rank-sharded avoids a ragged-q replication fallback.
    if return_coeffs and rank % int(mesh_xy.size):
        raise ValueError('fine-wavefunction coefficients require the canonical Galerkin '
                         'rank carrier padded over all mesh ranks')
    nspinor = int(B_at_mu.shape[1])
    n_mu = int(B_at_mu.shape[2])
    # Both canonical views shard mu, on different axes. The source geometry
    # remains physical; only its returned wavefunction carrier is padded.
    mu_divisor = int(np.lcm(int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])))
    mu_out = (-(-n_mu//mu_divisor)*mu_divisor if n_mu_out is None else int(n_mu_out))
    if n_mu < 1 or mu_out < n_mu or mu_out % mu_divisor:
        raise ValueError("fine wavefunction centroid carrier must contain the targets and tile both mesh axes")

    b_min, b_max = int(band_window_fi[0]), int(band_window_fi[1])
    nb_fi = b_max - b_min
    if nb_fi <= 0 or b_min < 0 or b_max > nb_co:
        raise ValueError(
            f"band_window_fi {band_window_fi} not a valid sub-range of the "
            f"{nb_co} fitted bands")

    nk_co = int(kgrid_co[0]) * int(kgrid_co[1]) * int(kgrid_co[2])
    ibz_unfold = getattr(B_at_mu, "ibz_unfold", None)
    nk_ctilde = int(ctilde.shape[0])
    ctilde_is_ibz = (ibz_unfold is not None
                     and nk_ctilde == int(ibz_unfold.nk_irr) < nk_co
                     and int(ibz_unfold.nk_tot) == nk_co)
    if nk_ctilde != nk_co and not ctilde_is_ibz:
        raise ValueError(
            f"kgrid_co {tuple(kgrid_co)} implies N_q_co={nk_co} but ctilde has "
            f"{nk_ctilde} k-points; the q-chunk default and "
            f"build_fH_R's ifft-reshape both read this extent.")
    ibz_for_start = ibz_unfold if ctilde_is_ibz else None
    from runtime.padding import mesh_divisor
    _ndev = mesh_divisor(mesh_xy)

    ibz_fine_map = None
    if q_list is None:
        kgrid_fine = _parse_kgrid_fine(kgrid_fine)
        nq_full = kgrid_fine[0] * kgrid_fine[1] * kgrid_fine[2]
        kgrid_shift = parse_kgrid_shift(kgrid_shift)
        if ibz_fine and sym is not None:
            q_irr_fi, irr_fi, sym_fi, kirr_fi = uniform_kgrid_ibz_frac(
                kgrid_fine, sym, kgrid_shift)
            if int(q_irr_fi.shape[0]) < nq_full:
                q_list = q_irr_fi
                nq = int(q_irr_fi.shape[0])
                ibz_fine_map = SimpleNamespace(
                    kgrid_fine=kgrid_fine, kgrid_shift=kgrid_shift,
                    nq_full=nq_full, q_irr_frac=q_irr_fi,
                    irr_idx=irr_fi, sym_idx=sym_fi, kirr_fullids=kirr_fi)
                _q_desc = (
                    f"{kgrid_co} → {kgrid_fine} IBZ ({nq}/{nq_full} q-pts"
                    + (f", shift {kgrid_shift}" if any(kgrid_shift) else "") + ")"
                )
            else:
                nq = nq_full
                _q_desc = (
                    f"{kgrid_co} → {kgrid_fine} ({nq} q-pts"
                    + (f", shift {kgrid_shift}" if any(kgrid_shift) else "") + ")"
                )
        else:
            nq = nq_full
            _q_desc = (
                f"{kgrid_co} → {kgrid_fine} ({nq} q-pts"
                + (f", shift {kgrid_shift}" if any(kgrid_shift) else "") + ")"
            )
    else:
        q_list = np.asarray(q_list, dtype=np.float64).reshape(-1, 3)
        nq = q_list.shape[0]
        _q_desc = f"{kgrid_co} → explicit q-list ({nq} q-pts)"

    # ── fH_R and the back-map L_R: one admitted program ───────────────────
    fH_R, (a_f, n_f, shift), _f_eps, _active_R, L_R = build_fH_R(
        ctilde, enk_sigma, kgrid_co, mesh_xy,
        a_band_index=a_band_index, log_fn=log,
        quality_record_fn=htransform_quality_record_fn,
        backmap=B_at_mu.target_values,
        ibz_unfold=ibz_unfold)
    _f_shoulder_gate(_f_eps, b_min, b_max, shift, log, rank=rank)
    ws_table = node_pair_table(B_at_mu, kgrid_co, mesh_xy)
    ws_code, ws_target = ws_table["code"], ws_table["target_code"]
    stream_eval = bool(
        is_host_spill(fH_R) or is_host_spill(L_R)
        or is_host_spill(ws_code) or is_host_spill(ws_target)
    )
    rep = NamedSharding(mesh_xy, P())
    columns = device_put_process_local(start_columns(rank, nb_co), rep)

    # ── Separate q-batched vs face batch sizing ──────────────────────────
    # On q-batched: round to a multiple of P and cap local matrices/rank to
    # <= 35% of room so large k-grids (e.g. Fe 20^3) stay on q-batched.
    # On face: NEVER pad batch_size to P (bs = nq when non-streamed, zero
    # wasted serial face solves even when nq << P).
    from common.gpu_utils import shared_device_room
    t_carrier_n = int(B_at_mu.target_values.shape[2])
    _qbat_room = shared_device_room("bse_setup.qbat_route")
    _qbat_room_f = float(_qbat_room) if isinstance(_qbat_room, (int, float, np.integer, np.floating)) else 0.0
    _per_q_bytes = max(
        1,
        2 * 16 * int(rank) * int(rank)
        + 16 * int(t_carrier_n) * int(rank)
        + 5 * 16 * int(rank) * int(nb_co + top_block_pad(nb_co)),
    )
    _bs_req = None
    if batch_size is None or int(batch_size) <= 0:
        if _qbat_room_f > 0.0:
            bs_qbat = _size_qbatched_batch(nq, _ndev, _per_q_bytes, _qbat_room_f)
            _bs_origin = f"auto room-sized (N_q_co={nk_co})"
        else:
            _raw_default = min(nk_co, nq) if nq > 0 else nk_co
            bs_qbat = padded_axis(
                _raw_default, mesh_xy, name="BSE q batch",
                spec=P(("x", "y"), None, None), axis=0).carrier
            _bs_origin = f"default min(N_q_co={nk_co}, nq={nq})"
    else:
        _bs_req = int(batch_size)
        bs_qbat = padded_axis(
            _bs_req, mesh_xy, name="BSE q batch",
            spec=P(("x", "y"), None, None), axis=0).carrier
        _bs_origin = f"wfn_fi_q_chunk={_bs_req}"

    # Face route: NEVER pad batch_size to P, respect explicit batch_size when
    # given, and cap by 0.35 * room across both output carriers (lam, psi, c)
    # and any streamed face inputs so huge fine grids cannot OOM on face outputs.
    _py_face = max(1, int(mesh_xy.shape["y"]))
    _face_out_q_bytes = (
        8 * int(nb_fi)
        + 16 * int(nb_fi) * int(nspinor) * (-(-int(mu_out) // _py_face))
        + (16 * int(nb_fi) * (-(-int(rank) // max(_ndev, 1))) if return_coeffs else 0)
    )
    _face_in_q_bytes = (
        (16 * int(rank) * (int(rank) + int(t_carrier_n)) + max(_ndev, 1) - 1)
        // max(_ndev, 1)
        if stream_eval else 0
    )
    _face_q_bytes = max(1, _face_out_q_bytes + _face_in_q_bytes)
    _face_base = max(1, min(nq, _bs_req)) if (_bs_req is not None and nq > 0) else nq
    if _qbat_room_f > 0.0 and _face_base > 0:
        bs_face = max(1, min(_face_base, int(0.35 * _qbat_room_f // _face_q_bytes)))
    else:
        bs_face = _face_base
    if _bs_req is not None:
        _bs_face_origin = (
            f"face, {_bs_origin}, room-capped"
            if bs_face < _face_base else f"face, {_bs_origin}"
        )
    elif bs_face < nq:
        _bs_face_origin = f"face room-capped, nq={nq}"
    else:
        _bs_face_origin = f"face unpadded, nq={nq}"

    use_grid_fft = (q_list is None) and (not stream_eval)
    grid_plan = None
    if q_list is None:
        q_all_np = uniform_kgrid_frac(kgrid_fine, kgrid_shift)
        if use_grid_fft:
            grid_plan = pair_ws_grid_plan(ws_table, kgrid_fine, kgrid_shift)
    else:
        q_all_np = (np.asarray(q_list, dtype=np.float64) + 0.5) % 1.0 - 0.5
        grid_plan = None

    # Compute _force_face BEFORE deciding whether to fold box_fH/box_L so
    # face-routed runs evaluate pair_ws_grid_plan_uses_fft at q_count=1
    # (mirroring orbital.py) and never waste HBM folding an unused WS box.
    analytic_qbat_bytes, analytic_qbat_new = estimate_qbat_bytes(
        rank=rank,
        t_carrier=t_carrier_n,
        nb_co=nb_co,
        bs=bs_qbat,
        ndev=_ndev,
        nk_co=1 if stream_eval else nk_co,
        use_grid_fft=use_grid_fft,
        grid_plan=grid_plan,
    )
    _force_face = should_force_face_route(
        analytic_qbat_new, _qbat_room_f, use_low_mem_eigh=use_low_mem_eigh)
    if _force_face and not use_low_mem_eigh:
        log(f"  bse_setup: routing fH_q to 'face' (q-batched workspace "
            f"{analytic_qbat_new / 1e9:.2f} GB, total {analytic_qbat_bytes / 1e9:.2f} GB "
            f"> 90% of {_qbat_room_f / 1e9:.2f} GB room)")

    if use_grid_fft:
        _n_box = int(grid_plan["n_box"])
        _p_dev = max(1, int(_ndev))
        _box_fH_b = 16.0 * float(_n_box) * float(rank) * float(rank) / float(_p_dev)
        _box_L_b = 16.0 * float(_n_box) * float(t_carrier_n) * float(rank) / float(_p_dev)
        _fold_peak_need = (_box_fH_b + _box_L_b) + _box_fH_b
        _ws_room = shared_device_room("bse_setup.ws_box")
        _ws_room_f = float(_ws_room) if isinstance(_ws_room, (int, float, np.integer, np.floating)) else 0.0
        _fft_q_count = 1 if _force_face else bs_qbat
        if not pair_ws_grid_plan_uses_fft(grid_plan, _fft_q_count, aligned_start=True):
            log(f"  bse_setup: skipping WS-box fold (n_box={_n_box}, "
                f"fine_grid={kgrid_fine}, q-chunk={_fft_q_count} falls into Regime D "
                f"direct contraction with no FFT speedup); using compact fH_R/L_R Fourier sum")
            use_grid_fft = False
            grid_plan = None
        elif _ws_room_f > 0.0 and _fold_peak_need > 0.45 * _ws_room_f:
            log(f"  bse_setup: skipping WS-box fold (n_box={_n_box}, "
                f"box_fH+box_L={(_box_fH_b + _box_L_b) / 1e9:.2f} GB, "
                f"fold peak ~{_fold_peak_need / 1e9:.2f} GB > 45% of "
                f"{_ws_room_f / 1e9:.2f} GB room); using compact fH_R/L_R Fourier sum")
            use_grid_fft = False
            grid_plan = None
        else:
            box_fH = node_fold_box(fH_R, ws_code, grid_plan, mesh_xy)
            jax.block_until_ready(box_fH)
            if isinstance(fH_R, jax.Array) and not fH_R.is_deleted():
                fH_R.delete()
            del fH_R
            box_L = node_fold_box(L_R, ws_target, grid_plan, mesh_xy)
            jax.block_until_ready(box_L)
            if isinstance(L_R, jax.Array) and not L_R.is_deleted():
                L_R.delete()
            del L_R
        if not use_grid_fft:
            analytic_qbat_bytes, analytic_qbat_new = estimate_qbat_bytes(
                rank=rank,
                t_carrier=t_carrier_n,
                nb_co=nb_co,
                bs=bs_qbat,
                ndev=_ndev,
                nk_co=nk_co,
                use_grid_fft=False,
                grid_plan=None,
            )
            _prev_force_face = _force_face
            _force_face = should_force_face_route(
                analytic_qbat_new, _qbat_room_f, use_low_mem_eigh=use_low_mem_eigh)
            if _force_face and not _prev_force_face and not use_low_mem_eigh:
                log(f"  bse_setup: routing fH_q to 'face' after skipping WS-box fold "
                    f"(q-batched workspace {analytic_qbat_new / 1e9:.2f} GB, "
                    f"total {analytic_qbat_bytes / 1e9:.2f} GB > 90% of {_qbat_room_f / 1e9:.2f} GB room)")
            elif (not _force_face) and _prev_force_face:
                log(f"  bse_setup: restoring q-batched route after skipping WS-box fold "
                    f"(q-batched workspace {analytic_qbat_new / 1e9:.2f} GB <= 90% of "
                    f"{_qbat_room_f / 1e9:.2f} GB room)")

    def _prep_q_carrier(bs_cur: int):
        n_pad_c = padded_axis(nq, int(bs_cur), name="BSE setup q batch").pad
        if q_list is None:
            q_pad_c = (q_all_np[np.arange(nq + int(n_pad_c)) % nq]
                       if n_pad_c else q_all_np)
        else:
            q_pad_c = (np.pad(q_all_np, ((0, int(n_pad_c)), (0, 0)))
                       if n_pad_c else q_all_np)
        return int(bs_cur), device_put_process_local(q_pad_c, rep)

    bs, q_pad = _prep_q_carrier(bs_face if _force_face else bs_qbat)
    _batch_note = (
        f"q-chunk={bs} [{_bs_face_origin}]"
        if _force_face else
        f"q-chunk={bs} [{_bs_origin}]"
    )
    log(f"  bse_setup: {_q_desc}, bands [{b_min}, {b_max}) of {nb_co} fitted, "
        f"rank {rank}, {_batch_note}")
    px, py = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])

    def _project(lam, U, L, b_min, b_max):
        """Band-window slice + ψ_n,q(r_μ) = [L_q c_n,q]_μ / (−lam_n).

        ``L`` is the back-map ``L_q`` (t_carrier, rank): exact on-grid, and
        the division only touches returned window bands, which the
        f-shoulder gate keeps away from ``f = 0``.
        """
        return _project_fine_wfns(lam, U, L, b_min, b_max, nspinor, n_mu, mu_out)

    f_params_dev = device_put_process_local(
        np.array([a_f, n_f, shift], dtype=np.float64), rep)
    axes = tuple(mesh_xy.axis_names)
    face_psi_sh = NamedSharding(mesh_xy, P(None, None, None, 'y'))
    face_coeff_sh = (NamedSharding(mesh_xy, P(None, ('y', 'x'), None))
                     if return_coeffs else None)
    out_shardings_face = (rep, face_psi_sh, face_coeff_sh, rep, rep)

    def _q_shardings_for(bs_cur: int):
        out_sh_q = (
            _fit(mesh_xy, P(('x', 'y'), None), (bs_cur, nb_fi), "bse_setup.lam"),
            _fit(mesh_xy, P(('x', 'y'), None, None, None),
                 (bs_cur, nb_fi, nspinor, mu_out), "bse_setup.psi"),
            (_fit(mesh_xy, P(('x', 'y'), None, None), (bs_cur, rank, nb_fi),
                  "bse_setup.coeffs") if return_coeffs else None),
            _fit(mesh_xy, P(('x', 'y'), None), (bs_cur, nb_fi), "bse_setup.e"),
            rep, rep, rep)
        q_x0 = _fit(mesh_xy, P(('x', 'y'), None, None),
                    (bs_cur, rank, int(columns.shape[1]) + nb_co),
                    "bse_setup.start_block")
        return out_sh_q, q_x0

    def _build_q_local_solver():
        def _local_solve(fH_q_l, L_q_l, x0_l, f_params_l):
            fH_q_h = _herm_q_local(fH_q_l)
            lam_all, U, steps_l, res_l = top_block_eigh(
                fH_q_h, x0_l, (b_min, b_max))
            lam_b, psi_b, c_b = _project(lam_all, U, L_q_l, b_min, b_max)
            e_b, inv_res_l = _newton_inv_masked(
                f_params_l[0], f_params_l[1], f_params_l[2], lam_b.real)
            steps_g = lax.pmax(steps_l, axis_name=axes)
            res_pair = lax.pmax(jnp.stack((res_l, inv_res_l)), axis_name=axes)
            if return_coeffs:
                return lam_b, psi_b, c_b, e_b, steps_g, res_pair[0], res_pair[1]
            return lam_b, psi_b, e_b, steps_g, res_pair[0], res_pair[1]

        out_specs = (
            (P(('x', 'y'), None), P(('x', 'y'), None, None, None),
             P(('x', 'y'), None, None), P(('x', 'y'), None),
             P(), P(), P())
            if return_coeffs else
            (P(('x', 'y'), None), P(('x', 'y'), None, None, None),
             P(('x', 'y'), None), P(), P(), P()))
        return shard_map(
            _local_solve, mesh=mesh_xy,
            in_specs=(P(('x', 'y'), None, None), P(('x', 'y'), None, None),
                      P(('x', 'y'), None, None), P()),
            out_specs=out_specs, check_vma=False)

    _mesh_id = _mesh_key(mesh_xy)

    def _admit_bse_chunk(bs_cur: int, q_pad_cur, *, force_face_only: bool,
                         compile_only_face: bool = False):
        if force_face_only or compile_only_face:
            out_shardings_q, q_batch_x0 = None, None
        else:
            out_shardings_q, q_batch_x0 = _q_shardings_for(bs_cur)
        if stream_eval:
            q_mat_sh = NamedSharding(mesh_xy, P(('x', 'y'), None, None))
            face_sh = NamedSharding(mesh_xy, P(None, 'x', 'y'))

            def _program(route):
                """One Class-II 1-R streamed chunk solver on ``route``."""
                if route == "q-batched":
                    _sharded_solve = _build_q_local_solver()

                    @partial(jax.jit, out_shardings=out_shardings_q)
                    def _chunk_stream_q(fH_q_raw, L_q, q_batch, ctilde_in,
                                        columns_in, f_params_in):
                        x0 = jax.lax.with_sharding_constraint(
                            coarse_start_block(ctilde_in, kgrid_co, q_batch, columns_in,
                                               ibz_unfold=ibz_for_start),
                            q_batch_x0)
                        out = _sharded_solve(
                            jax.lax.with_sharding_constraint(fH_q_raw, q_mat_sh),
                            jax.lax.with_sharding_constraint(L_q, q_mat_sh),
                            x0, f_params_in)
                        if return_coeffs:
                            return out
                        return out[0], out[1], None, out[2], out[3], out[4], out[5]
                    return _chunk_stream_q

                @partial(jax.jit, out_shardings=out_shardings_face)
                def _chunk_stream_face(fH_q_face, L_q_face, q_batch, ctilde_in,
                                       columns_in, _f_params_in):
                    def one(fH_one, L_one, q_one):
                        x0 = coarse_start_block(ctilde_in, kgrid_co, q_one, columns_in,
                                                ibz_unfold=ibz_for_start)
                        lam, U, steps, res = top_block_eigh(
                            fH_one, x0, (b_min, b_max), mesh_xy=mesh_xy)
                        lam, psi, c = _project(lam, U, L_one, b_min, b_max)
                        return lam, psi, c if return_coeffs else None, steps, res

                    return node_route_map(
                        "face", one,
                        jax.lax.with_sharding_constraint(fH_q_face, face_sh),
                        jax.lax.with_sharding_constraint(L_q_face, face_sh),
                        q_batch)
                return _chunk_stream_face

            _ckey = ("bse_setup_stream_chunk", _mesh_id, tuple(int(v) for v in kgrid_co),
                     int(bs_cur), int(rank), int(t_carrier_n), int(nb_co),
                     int(b_min), int(b_max), int(nspinor), int(n_mu), int(mu_out),
                     bool(return_coeffs), ibz_unfold_cache_key(ibz_for_start))

            def _cached_program(route):
                k = (_ckey, route)
                fn = _BSE_CHUNK_KERNELS.get(k)
                if fn is None:
                    fn = _BSE_CHUNK_KERNELS[k] = _program(route)
                return fn

            _probe_sh = face_sh if (force_face_only or compile_only_face) else q_mat_sh
            _probe_fh = jax.ShapeDtypeStruct((bs_cur, rank, rank), ctilde.dtype, sharding=_probe_sh)
            _probe_L = jax.ShapeDtypeStruct((bs_cur, t_carrier_n, rank), ctilde.dtype, sharding=_probe_sh)
            _ops = (_probe_fh, _probe_L, q_pad_cur[:bs_cur], ctilde, columns, f_params_dev)
            if compile_only_face:
                ex, _ = compile_and_price((_ckey, "face"), lambda: _cached_program("face"), _ops)
                return "face", ex
            return admit_node_route(
                f"htransform fine-q fH(q) 1-R streamed top block ({rank}^2, q-chunk {bs_cur})",
                _cached_program,
                _ops,
                rank=rank, mesh_xy=mesh_xy,
                routes=("face",) if force_face_only else NODE_ROUTES,
                cache_key=_ckey,
                analytic_bytes=None if force_face_only else analytic_qbat_bytes)
        if use_grid_fft:
            def _program(route):
                """One uniform-grid chunk via WS-box-pruned 3D/2D FFT + q-local top-block solve."""
                if route == "q-batched":
                    _sharded_solve = _build_q_local_solver()

                    @partial(jax.jit, out_shardings=out_shardings_q)
                    def _chunk_q(q_batch, q_start, box_fH_in, box_L_in, ctilde_in,
                                 columns_in, f_params_in):
                        x0 = jax.lax.with_sharding_constraint(
                            coarse_start_block(ctilde_in, kgrid_co, q_batch, columns_in,
                                               ibz_unfold=ibz_for_start),
                            q_batch_x0)
                        fH_q_raw = node_fourier_grid(
                            box_fH_in, grid_plan, ws_table, mesh_xy, route="q-batched",
                            hermitian=False, q_start=q_start, q_count=bs_cur, aligned_start=True)
                        L_q = node_fourier_grid(
                            box_L_in, grid_plan, ws_table, mesh_xy, route="q-batched",
                            hermitian=False, q_start=q_start, q_count=bs_cur, aligned_start=True)
                        out = _sharded_solve(fH_q_raw, L_q, x0, f_params_in)
                        if return_coeffs:
                            return out
                        return out[0], out[1], None, out[2], out[3], out[4], out[5]
                    return _chunk_q

                @partial(jax.jit, out_shardings=out_shardings_face)
                def _chunk_face(q_batch, q_start, box_fH_in, box_L_in, ctilde_in,
                                columns_in, _f_params_in):
                    def one(q, q_idx):
                        x0 = coarse_start_block(ctilde_in, kgrid_co, q, columns_in,
                                                ibz_unfold=ibz_for_start)
                        fH_q = node_fourier_grid(
                            box_fH_in, grid_plan, ws_table, mesh_xy, route="face",
                            hermitian=True, q_start=q_idx[0], q_count=1)
                        lam, U, steps, res = top_block_eigh(
                            fH_q, x0, (b_min, b_max), mesh_xy=mesh_xy)
                        L_q = node_fourier_grid(
                            box_L_in, grid_plan, ws_table, mesh_xy, route="face",
                            hermitian=False, q_start=q_idx[0], q_count=1)
                        lam, psi, c = _project(lam, U, L_q, b_min, b_max)
                        return lam, psi, c if return_coeffs else None, steps, res

                    q_indices = q_start + jnp.arange(bs_cur, dtype=jnp.int32)
                    return node_route_map("face", one, q_batch, q_indices)
                return _chunk_face

            _q0_probe = device_put_process_local(np.int32(0), rep)
            _ckey = ("bse_setup_grid_chunk", _mesh_id, tuple(int(v) for v in kgrid_co),
                     grid_plan["cache_key"], int(bs_cur), int(rank), int(nb_co),
                     int(b_min), int(b_max), int(nspinor), int(n_mu), int(mu_out),
                     bool(return_coeffs), ibz_unfold_cache_key(ibz_for_start))

            def _cached_program(route):
                k = (_ckey, route)
                fn = _BSE_CHUNK_KERNELS.get(k)
                if fn is None:
                    fn = _BSE_CHUNK_KERNELS[k] = _program(route)
                return fn

            _ops = (q_pad_cur[:bs_cur], _q0_probe, box_fH, box_L, ctilde, columns, f_params_dev)
            if compile_only_face:
                ex, _ = compile_and_price((_ckey, "face"), lambda: _cached_program("face"), _ops)
                return "face", ex
            return admit_node_route(
                f"htransform fine-q fH(q) WS-FFT top block ({rank}^2, q-chunk {bs_cur})",
                _cached_program,
                _ops,
                rank=rank, mesh_xy=mesh_xy,
                routes=("face",) if force_face_only else NODE_ROUTES,
                cache_key=_ckey,
                analytic_bytes=None if force_face_only else analytic_qbat_bytes)

        def _program(route):
            """One chunk on ``route``: Fourier sum → q-local top-block solve + projection."""
            if route == "q-batched":
                _sharded_solve = _build_q_local_solver()

                @partial(jax.jit, out_shardings=out_shardings_q)
                def _chunk_q(q_batch, fH_R, L_R, code, target_code, ctilde,
                             columns, f_params_in):
                    x0 = jax.lax.with_sharding_constraint(
                        coarse_start_block(ctilde, kgrid_co, q_batch, columns,
                                           ibz_unfold=ibz_for_start),
                        q_batch_x0)
                    fH_q_raw = node_fourier(
                        q_batch, fH_R, code, ws_table, mesh_xy,
                        route="q-batched", hermitian=False)
                    L_q = node_fourier(
                        q_batch, L_R, target_code, ws_table, mesh_xy,
                        route="q-batched", hermitian=False)
                    out = _sharded_solve(fH_q_raw, L_q, x0, f_params_in)
                    if return_coeffs:
                        return out
                    return out[0], out[1], None, out[2], out[3], out[4], out[5]
                return _chunk_q

            @partial(jax.jit, out_shardings=out_shardings_face)
            def _chunk_face(q_batch, fH_R, L_R, code, target_code, ctilde,
                            columns, _f_params_in):
                def one(q):
                    x0 = coarse_start_block(ctilde, kgrid_co, q, columns,
                                            ibz_unfold=ibz_for_start)
                    lam, U, steps, res = top_block_eigh(
                        node_fourier(q, fH_R, code, ws_table, mesh_xy, route="face"),
                        x0, (b_min, b_max), mesh_xy=mesh_xy)
                    L = node_fourier(q, L_R, target_code, ws_table, mesh_xy,
                                     route="face", hermitian=False)
                    lam, psi, c = _project(lam, U, L, b_min, b_max)
                    return lam, psi, c if return_coeffs else None, steps, res
                return node_route_map("face", one, q_batch)
            return _chunk_face

        _ckey = ("bse_setup_chunk", _mesh_id, tuple(int(v) for v in kgrid_co),
                 int(bs_cur), int(rank), int(nb_co), int(b_min), int(b_max),
                 int(nspinor), int(n_mu), int(mu_out), bool(return_coeffs),
                 ws_table["_cache_key"], ibz_unfold_cache_key(ibz_for_start))

        def _cached_program(route):
            k = (_ckey, route)
            fn = _BSE_CHUNK_KERNELS.get(k)
            if fn is None:
                fn = _BSE_CHUNK_KERNELS[k] = _program(route)
            return fn

        _ops = (q_pad_cur[:bs_cur], fH_R, L_R, ws_code, ws_target, ctilde,
                columns, f_params_dev)
        if compile_only_face:
            ex, _ = compile_and_price((_ckey, "face"), lambda: _cached_program("face"), _ops)
            return "face", ex
        return admit_node_route(
            f"htransform fine-q fH(q) top block ({rank}^2, q-chunk {bs_cur})",
            _cached_program, _ops, rank=rank, mesh_xy=mesh_xy,
            routes=("face",) if force_face_only else NODE_ROUTES,
            cache_key=_ckey,
            analytic_bytes=None if force_face_only else analytic_qbat_bytes)

    route, _chunk = _admit_bse_chunk(bs, q_pad, force_face_only=_force_face)
    if (not _force_face) and route == "face" and bs != bs_face:
        old_bs = bs
        bs, q_pad = _prep_q_carrier(bs_face)
        # Growing the face chunk (bs_face > old_bs) increases output-carrier HBM,
        # so admit the resized program through admit_node_route(..., routes=("face",)).
        route, _chunk = _admit_bse_chunk(
            bs, q_pad, force_face_only=True, compile_only_face=(bs <= old_bs))
        log(f"  bse_setup: resized face q-chunk {old_bs} -> {bs} [{_bs_face_origin}]")
    fused_newton = (route == "q-batched")
    if route == "face":
        _layout_text = "face (dist-eigh)"
    elif use_grid_fft and grid_plan is not None:
        _bsh = tuple(int(v) for v in grid_plan["box_shape"])
        _layout_text = f"q-batched (ws-box {_bsh[0]}x{_bsh[1]}x{_bsh[2]}, qc={bs})"
    else:
        _layout_text = f"q-batched (compact, qc={bs})"
    log(f"  layout  {_layout_text}")
    log(f"  fH_q route {route}" + (" [WS-box-pruned FFT]" if use_grid_fft else "")
        + (" [Class-II 1-R streamed]" if stream_eval else "")
        + (" [q-local shard_map fused]" if fused_newton else "")
        + f": {nq} q in {q_pad.shape[0] // bs} chunk(s) of "
        f"{bs}" + (f" ({bs // _ndev} whole ({rank}, {rank}) matrices per rank)"
                   if route == "q-batched" else
                   f", one q at a time, ({rank}, {rank}) tiled over {px}x{py}")
        + ("  [linalg = distributed]" if use_low_mem_eigh else ""))

    lam_chunks, e_chunks, psi_chunks, c_chunks = [], [], [], []
    block_stats, inv_res_list = [], []
    from common.progress import LoopProgress
    _n_chunks = max(1, (q_pad.shape[0] + bs - 1) // bs)
    _fi_prog = LoopProgress(
        _n_chunks, title="fine-grid f(H) interpolation",
        item_name="k-chunk", max_updates=min(_n_chunks, 10),
        quiet_single=True).start()
    t_loop, logged = time.time(), 0
    for i in range(0, q_pad.shape[0], bs):
        if stream_eval:
            q_sl = q_pad[i:i + bs]
            fH_q_s = node_fourier_1r_stream(
                q_sl, fH_R, ws_code, ws_table, mesh_xy,
                route=route, hermitian=(route == "face"))
            L_q_s = node_fourier_1r_stream(
                q_sl, L_R, ws_target, ws_table, mesh_xy,
                route=route, hermitian=False)
            out_s = _chunk(fH_q_s, L_q_s, q_sl, ctilde, columns, f_params_dev)
            jax.block_until_ready(out_s[1])
            for tmp_m in (fH_q_s, L_q_s):
                if isinstance(tmp_m, jax.Array) and not tmp_m.is_deleted():
                    tmp_m.delete()
        elif use_grid_fft:
            q0_dev = device_put_process_local(np.int32(i), rep)
            out_s = _chunk(
                q_pad[i:i + bs], q0_dev, box_fH, box_L, ctilde, columns,
                f_params_dev)
        else:
            out_s = _chunk(
                q_pad[i:i + bs], fH_R, L_R, ws_code, ws_target, ctilde,
                columns, f_params_dev)
        if fused_newton:
            lam_s, psi_s, c_s, e_s, steps, res, inv_r = out_s
            e_chunks.append(e_s)
            inv_res_list.append(inv_r)
        else:
            lam_s, psi_s, c_s, steps, res = out_s
        block_stats.append((steps, res))
        lam_chunks.append(lam_s)
        psi_chunks.append(psi_s)
        if return_coeffs:
            c_chunks.append(c_s)
        # One sync per chunk: each chunk's executable materialises a
        # (bs, rank, rank) fH_q (q-batched) inside it, and N chunks in flight
        # would hold N such transients (two OOMs in this module's history).
        if not stream_eval:
            jax.block_until_ready(psi_s)
        _fi_prog.step()
        done = min(i + bs, nq)
        if done - logged >= max(32, bs) or done >= nq:
            logged = done
            dt = time.time() - t_loop
            log(f"    fH_q top-block {done}/{nq} q  {dt:.0f}s  "
                f"{1e3 * dt / max(done, 1):.0f} ms/q")
    _fi_prog.finish()
    _stats_host = jax.device_get(block_stats)
    log_top_block(log, f"fine-grid fH_q, returned bands [{b_min}, {b_max})",
                  nb_co,
                  [s for s, _ in _stats_host],
                  [r for _, r in _stats_host])
    if use_grid_fft:
        for _arr in (box_fH, box_L):
            if isinstance(_arr, jax.Array) and not _arr.is_deleted():
                _arr.delete()
        del box_fH, box_L
    else:
        for _arr in (fH_R, L_R):
            if is_host_spill(_arr):
                release_host_spill(_arr)
            elif isinstance(_arr, jax.Array) and not _arr.is_deleted():
                _arr.delete()
        del fH_R, L_R
    # Retain the legal q carrier until the explicit-output epilogue.  When a
    # single chunk covers all q, avoid an extra full-payload copy and sync;
    # when joining multiple chunks along the sharded q axis, use
    # concatenate_sharded_axis so psi/coeffs stay split across all ranks.
    if len(lam_chunks) == 1:
        lam_fi, psi_fi = lam_chunks[0], psi_chunks[0]
        energies_fi = e_chunks[0] if fused_newton else None
        coeffs_fi = c_chunks[0] if return_coeffs else None
    elif route == "face":
        lam_fi = jnp.concatenate(lam_chunks, axis=0)
        energies_fi = jnp.concatenate(e_chunks, axis=0) if fused_newton else None
        psi_fi = jnp.concatenate(psi_chunks, axis=0)
        coeffs_fi = jnp.concatenate(c_chunks, axis=0) if return_coeffs else None
        jax.block_until_ready((lam_fi, psi_fi, coeffs_fi))
    else:
        lam_fi = jnp.concatenate(lam_chunks, axis=0)
        energies_fi = jnp.concatenate(e_chunks, axis=0) if fused_newton else None
        psi_fi = concatenate_sharded_axis(
            psi_chunks, 0, mesh_xy, P(('x', 'y'), None, None, None))
        coeffs_fi = (concatenate_sharded_axis(
            c_chunks, 0, mesh_xy, P(('x', 'y'), None, None))
            if return_coeffs else None)
        jax.block_until_ready((lam_fi, psi_fi, coeffs_fi))
    del lam_chunks, e_chunks, psi_chunks, c_chunks, lam_s, psi_s, c_s

    # ── Newton-invert lam_fi → DFT-equivalent energies ───────────────────
    if fused_newton:
        inverse_residual = float(np.max(jax.device_get(inv_res_list)))
    else:
        energies_fi, inverse_residual = _newton_inv_real(f_params_dev, lam_fi)
        inverse_residual = float(inverse_residual)
    require_newton_converged(
        inverse_residual, where="compute_wfns_fi")

    # ── Reshard into the canonical (Y, X) wfn-bundle layout ──────────────
    # Matches ``common.wfn_transforms.load_centroids_band_chunked``:
    #   psi_rmu_Y:  (nk, nb, ns, n_μ)   P(None, None, None, 'y')   — n_μ on Y
    #   psi_rmuT_X: (nk, n_μ, nb, ns)   P(None, 'x', None, None)   — n_μ on X
    # Both views use the legal centroid carrier produced inside _project;
    # neither can drop its mu axis because of a prime physical target count.
    out_Y = _fit(mesh_xy, P(None, None, None, 'y'),
                 (nq, nb_fi, nspinor, mu_out),
                 "bse_setup.psi_rmu_Y")
    out_X = (_fit(mesh_xy, P(None, 'x', None, None),
                  (nq, mu_out, nb_fi, nspinor),
                  "bse_setup.psi_rmuT_X")
             if need_x else None)

    coeff_sh = NamedSharding(mesh_xy, P(None, ('y', 'x'), None))

    def _build_bundle():
        # The existing staged mover guarantees one shard per intermediate.
        # A direct q-product -> mu-axis constraint can replicate all of psi.
        to_face = batch_to_face_reshard(mesh_xy)
        band_spin = nb_fi*nspinor
        band_carrier = -(-band_spin//mu_divisor)*mu_divisor
        coeff_bands = -(-nb_fi//int(mesh_xy.shape['x']))*int(mesh_xy.shape['x'])

        @partial(jax.jit, out_shardings=(out_Y, out_X, rep, rep,
                                        coeff_sh if return_coeffs else None))
        def _make_bundle(psi, energies, lam, coeffs):
            packed = psi.reshape(psi.shape[0], band_spin, mu_out)
            packed = jnp.pad(packed, ((0, 0), (0, band_carrier-band_spin), (0, 0)))
            # Face first, then gather only bands; mu remains split throughout.
            py = jax.lax.with_sharding_constraint(to_face(packed),
                NamedSharding(mesh_xy, P(None, None, 'y')))
            psi_Y = py[:nq, :band_spin].reshape(nq, nb_fi, nspinor, mu_out)
            if out_X is not None:
                px = jax.lax.with_sharding_constraint(
                    to_face(jnp.swapaxes(packed, -1, -2)),
                    NamedSharding(mesh_xy, P(None, 'x', None)))
                psi_X = px[:nq, :, :band_spin].reshape(nq, mu_out, nb_fi, nspinor)
            else:
                psi_X = None
            if return_coeffs:
                cp = jnp.pad(jnp.swapaxes(coeffs, -1, -2),
                    ((0, 0), (0, coeff_bands-nb_fi), (0, 0)))
                cf = jnp.swapaxes(to_face(cp), -1, -2)
                # Move only x from bands to rank; y remains on rank. The
                # product order is therefore (y,x), with no full C replica.
                c = jax.lax.with_sharding_constraint(cf, coeff_sh)[:nq, :, :nb_fi]
            else:
                c = None
            return psi_Y, psi_X, energies[:nq], lam[:nq], c
        return _make_bundle

    def _build_bundle_face():
        @partial(jax.jit, out_shardings=(out_Y, out_X, rep, rep,
                                         coeff_sh if return_coeffs else None))
        def _make_bundle_face(psi, energies, lam, coeffs):
            psi_Y = jax.lax.with_sharding_constraint(psi[:nq], out_Y)
            if out_X is not None:
                psi_X = jax.lax.with_sharding_constraint(
                    jnp.moveaxis(psi[:nq], -1, 1), out_X)
            else:
                psi_X = None
            c = (jax.lax.with_sharding_constraint(coeffs[:nq], coeff_sh)
                 if return_coeffs else None)
            return psi_Y, psi_X, energies[:nq], lam[:nq], c
        return _make_bundle_face

    # Every closed-over carrier/output choice belongs to this geometry key.
    bundle_key = ("make_bundle", _mesh_id, route, int(nq), int(nb_fi), int(nspinor),
                  int(mu_out), int(rank), bool(return_coeffs), bool(need_x))
    arguments = (psi_fi, energies_fi, lam_fi, coeffs_fi)
    executable, needed = compile_and_price(
        bundle_key,
        _build_bundle_face if route == "face" else _build_bundle,
        arguments,
    )
    from lxkit import memory
    memory.admit('fine wavefunction bundle', (('staged q/centroid redistribution',
        memory.priced(0, 'compiled fine-wavefunction epilogue',
            spread=needed*int(mesh_xy.size), ranks=int(mesh_xy.size))),),
        memory.room(bucketed=False))
    psi_rmu_Y, psi_rmuT_X, energies_fi, lam_fi, coeffs_fi = executable(*arguments)
    del arguments, psi_fi

    x_desc = "None (need_x=False)" if psi_rmuT_X is None else str(psi_rmuT_X.shape)
    log(f"  bundle: psi_rmu_Y={psi_rmu_Y.shape}, psi_rmuT_X={x_desc}")
    out = SimpleNamespace(
        n_mu_logical=n_mu, n_mu_carrier=mu_out,
        psi_rmu_Y=psi_rmu_Y,
        psi_rmuT_X=psi_rmuT_X,
        enk_full=energies_fi,
        lam_fi=lam_fi,
        layout=_layout_text,
    )
    if return_coeffs:
        out.coeffs_fi = coeffs_fi
    out.q_frac = q_all_np
    if ibz_fine_map is not None:
        out.ibz_fine_map = ibz_fine_map
    return out
