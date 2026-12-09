"""QSGW Σ_xc build, the one-shot update_H seam, and SC-COHSEX diagnostics.

The post-self-energy plumbing in ``gw_jax`` accepts replicated or
band-sharded ``(nk, nb, nb)`` arrays.  The dynamic correlation's on-shell
pair ``(2, k, m_X, n_Y)`` and any matrix derived from it retain their band
tiles; diagonal-only operations extract and return only the bounded
``(nk, nb)`` diagonal.  Everything in this module is structured around that
seam:

- :func:`solve_qp` is the one-shot pass-through ``Σ_xc + V_H``; no QP
  equation is solved anywhere (Σ is read at the present energies).
- :func:`build_qsgw_sigma_xc` is a JIT'd JAX kernel that takes the
  on-device sharded on-shell pair ``Σ_mn(E_m)``, ``Σ_mn(E_n)``
  (``ppm_sigma.OnShellSigma``) and returns the Hermitised QSGW Σ_xc in the
  selected replicated or two-axis band-sharded layout.
"""

from __future__ import annotations


import numpy as np
from functools import lru_cache

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.units import RYD_TO_EV
from common.log import get_logger

log = get_logger(__name__)



# ---------------------------------------------------------------------------
# Vectorised per-(k, n) ω-axis linear interpolation — shared helper
# ---------------------------------------------------------------------------




def omega_coverage(omega_grid: np.ndarray,
                   eval_kn: np.ndarray) -> tuple[np.ndarray, int, float]:
    """``(covered_mask, n_uncovered, fraction_uncovered)`` for an ω request.

    ``covered_mask[k, n]`` is True where ``eval_kn[k, n]`` lies inside
    ``[ω_min, ω_max]``, the sampled range Σ(E) is read in rather than
    replaced by Σ(ω = 0).  Interior
    holes in a patched grid are a different question and are owned by
    :func:`assert_omega_grid_covers`; this answers the outer one.
    """
    omega = np.asarray(omega_grid, dtype=np.float64)
    arr = np.asarray(eval_kn, dtype=np.float64)
    covered = (arr >= float(omega[0])) & (arr <= float(omega[-1]))
    n_out = int(np.count_nonzero(~covered))
    frac = float(n_out) / float(arr.size) if arr.size else 0.0
    return covered, n_out, frac


def sigma_eval_omega(omega_grid: np.ndarray, eval_kn: np.ndarray,
                     policy: str) -> tuple[np.ndarray, np.ndarray]:
    """``(omega_read_kn, covered_kn)``: where each QSGW Sigma(E) evaluation
    reads, under ``sigma_out_of_grid`` (docs/self_consistency.md §4).

    The coverage is :func:`omega_coverage`'s, the one classification the Sigma
    build, the SC grid growth and the sum-band tail mask all read.  A covered
    energy reads itself.  An uncovered one reads the nearest grid edge under
    ``clamp`` and omega = 0 under ``static``; under ``cover`` the SC growth has
    already covered every protected identity, so what remains uncovered is a
    frozen-core band (decoupled from H) and reads omega = 0.
    """
    covered = omega_coverage(omega_grid, eval_kn)[0]
    omega = np.asarray(omega_grid, dtype=np.float64)
    e = np.asarray(eval_kn, dtype=np.float64)
    if policy == "clamp":
        return np.clip(e, float(omega[0]), float(omega[-1])), covered
    if policy in ("cover", "static"):
        return np.where(covered, e, 0.0), covered
    raise ValueError(f"sigma_out_of_grid must be cover, clamp or static; got {policy!r}")




def interp_along_omega(
    values_w_kn: np.ndarray,
    omega_grid: np.ndarray,
    eval_kn: np.ndarray,
    *,
    context: str = "",
    print_fn=None,
) -> np.ndarray:
    """Linearly interpolate ``values_w_kn[ω, k, n]`` along ω at per-(k, n) points ``eval_kn``.

    An evaluation energy outside the sampled grid takes the static value at
    ω = 0 (owner rule 2026-09-22: the grid covers the manifold of interest and
    everything else falls back to Σ(ω=0)); ω = 0 must lie inside the grid.
    With ``print_fn``, one counted line names how many cells fell back.

    values_w_kn : (nω, nk, nb); omega_grid : (nω,) increasing, the same
    reference as ``eval_kn`` (E_F-relative); returns (nk, nb).
    """
    idx_lo, idx_hi, w_hi = _omega_interp_slots(
        omega_grid, eval_kn, context=context, print_fn=print_fn)
    k_idx = np.arange(idx_lo.shape[0])[:, None]
    n_idx = np.arange(idx_lo.shape[1])[None, :]
    return ((1.0 - w_hi) * values_w_kn[idx_lo, k_idx, n_idx]
            + w_hi * values_w_kn[idx_hi, k_idx, n_idx])


def _omega_interp_slots(omega_grid, eval_kn, *, context="", print_fn=None):
    """``(idx_lo, idx_hi, w_hi)``, each (nk, nb): the two grid slots every
    (k, n) reads and the upper slot's weight (:func:`interp_along_omega`)."""
    omega = np.asarray(omega_grid, dtype=np.float64)
    eval_arr = np.asarray(eval_kn, dtype=np.float64)
    if not float(omega[0]) <= 0.0 <= float(omega[-1]):
        raise ValueError(
            f"interp_along_omega: the Sigma(omega=0) fallback needs omega = 0 inside the grid "
            f"[{float(omega[0]):.3f}, {float(omega[-1]):.3f}]")
    covered, n_out, frac = omega_coverage(omega, eval_arr)
    if n_out and print_fn is not None:
        where = f" [{context}]" if context else ""
        log.info(f"  omega coverage{where}: {n_out} of {eval_arr.size} ({100.0 * frac:.1f}%) "
                 f"evaluation energies outside [{float(omega[0]):.3f}, {float(omega[-1]):.3f}] "
                 f"use Sigma(omega=0).")
    e = np.where(covered, eval_arr, 0.0)
    idx_hi = np.clip(np.searchsorted(omega, e, side="left"), 1, omega.size - 1)
    idx_lo = idx_hi - 1
    denom = np.where(omega[idx_hi] > omega[idx_lo], omega[idx_hi] - omega[idx_lo], 1.0)
    w_hi = (e - omega[idx_lo]) / denom
    return idx_lo, idx_hi, w_hi


def interp_sigma_diag_along_omega(
    sigma_w_kij,
    mesh_xy,
    omega_grid: np.ndarray,
    eval_kn: np.ndarray,
    *,
    band_axis=None,
    add_w_kn: np.ndarray | None = None,
    scale: float | None = None,
    context: str = "",
    print_fn=None,
) -> np.ndarray:
    """:func:`interp_along_omega` of the band diagonal of a Σ(ω) cube.

    The same numbers as extracting the (nω, nk, nb) diagonal, adding
    ``add_w_kn`` (the head diagonal: a host array or the closed-form
    ``HeadSigmaDiag``, read at the two slots), multiplying by ``scale`` and
    interpolating, element for element.  Only the two ω slots each (k, n)
    reads leave the cube (:func:`sigma_diag_at_omega_slots`), so no
    (nω, nk, nb) array is made on the host or replicated on the devices.
    """
    idx_lo, idx_hi, w_hi = _omega_interp_slots(
        omega_grid, eval_kn, context=context, print_fn=print_fn)
    lo, hi = sigma_diag_at_omega_slots(
        sigma_w_kij, mesh_xy, np.stack([idx_lo, idx_hi]), band_axis=band_axis)
    if add_w_kn is not None and hasattr(add_w_kn, "at_slots"):
        # The closed-form head (head_correction.HeadSigmaDiag): its value at
        # the two slots, the same cell arithmetic as its full array.
        add_lo, add_hi = add_w_kn.at_slots(np.stack([idx_lo, idx_hi]))
        lo, hi = lo + add_lo, hi + add_hi
    elif add_w_kn is not None:
        k_idx = np.arange(idx_lo.shape[0])[:, None]
        n_idx = np.arange(idx_lo.shape[1])[None, :]
        lo = lo + add_w_kn[idx_lo, k_idx, n_idx]
        hi = hi + add_w_kn[idx_hi, k_idx, n_idx]
    if scale is not None:
        lo, hi = lo * scale, hi * scale
    return (1.0 - w_hi) * lo + w_hi * hi


def sigma_grid_edge_ambiguity(
    at_zero_kn_ev: np.ndarray,
    at_edge_kn_ev: np.ndarray,
    omega_range_ev,
    e_kn_ev: np.ndarray,
    growth_window_ev: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """States whose QSGW diagonal fixed point is not unique at a grid edge.

    The out-of-grid rule above (and :func:`build_qsgw_sigma_xc`) makes the
    QSGW map DISCONTINUOUS at each sampled-grid edge ω_e: a state inside the
    grid takes Σ_c,nn(E_n), a state outside takes Σ_c,nn(0), so its diagonal
    jumps by

        Δ_n = Re Σ_c,nn(0) − Re Σ_c,nn(ω_e)      (ω_e = the nearer edge).

    In the diagonal model E = A + Σ(E), when the jump carries a state OUTWARD
    (Δ_n > 0 at the top edge, Δ_n < 0 at the bottom) a state within |Δ_n| of
    the edge, on either side, has a self-consistent partner on the other
    side: two fixed points, and the one the loop reaches depends on its path.
    That is what is flagged.  An inward jump leaves no fixed point within
    |Δ_n| outside the edge (such a state maps back inside), so a converged
    state there cannot occur and an inside state is unique.  Measured: Fe 4^3 bispinor H-point states at
    E-μ = +9.8 (inside, Σ(E)) and +11.7 eV (outside, Σ(0)) around a +10 eV
    edge, Δ = 1.87 eV, one branch per accelerator (sandbox claim 2688).

    No threshold: the band is the jump itself.  Parameters are the diagonal
    Σ_c,nn(0) and Σ_c,nn(ω_e) ``(nk, nb)`` (eV, complex or real; the on-shell
    ``zero`` and ``edge`` tables, ``ppm_sigma.on_shell_request``), the sampled
    range ``(ω_min, ω_max)`` and the evaluation energies ``(nk, nb)``, all on
    the same E_F-relative reference.  Returns ``(ambiguous_kn, jump_kn_ev)``.

    ``growth_window_ev`` is the SC loop's padded window (``scissor.
    sc_padded_window_ev``): a state inside it GROWS the grid instead of
    leaving it, so the Σ(E)/Σ(0) switch sits at the outer of the grid edge
    and the window edge.  Where the window reaches past the grid, Σ there is
    unsampled and the sampled edge value stands in for it (an estimate).
    Fe 4^3 at +28 eV: without this, 12 states near the +28 grid edge were
    flagged at map 0 although the grid would have grown under them.
    """
    e = np.asarray(e_kn_ev, dtype=np.float64)
    at_zero, at_edge = (np.real(np.asarray(a)) for a in (at_zero_kn_ev, at_edge_kn_ev))
    if at_zero.shape != e.shape or at_edge.shape != e.shape:
        raise ValueError(
            f"sigma_grid_edge_ambiguity: Sigma diagonals {at_zero.shape}/{at_edge.shape} "
            f"do not match the energies {e.shape}")
    lo, hi = float(omega_range_ev[0]), float(omega_range_ev[-1])
    if growth_window_ev is not None:
        lo, hi = min(lo, float(growth_window_ev[0])), max(hi, float(growth_window_ev[1]))
    use_top = np.abs(e - hi) <= np.abs(e - lo)
    edge = np.where(use_top, hi, lo)
    jump = at_zero - at_edge
    outward = np.where(use_top, jump > 0.0, jump < 0.0)
    ambiguous = outward & (np.abs(e - edge) < np.abs(jump))
    return ambiguous, jump


# ---------------------------------------------------------------------------
# ω-grid hole refusal for solved QP energies (host NumPy)
# ---------------------------------------------------------------------------

def assert_omega_grid_covers(E_kn_ry, in_grid_mask, omega_grid_ry, *,
                             context):
    """Refuse solved QP energies inside a hole of a patched ω grid.

    A patched grid (``sigma_omega_patches_ev``) has interior gaps by
    design — that is what makes the MPA crossing rule's cost independent
    of the dynamic range.  The Σ(ω)→E piecewise-linear interpolation is
    silent about a hole: an energy in the gap would be interpolated
    across it and come back plausible-looking and wrong.  So a hole is
    detected from the grid itself (a step above 3× the median step) and
    an in-grid-classified energy strictly inside one — more than one
    median step from both hole edges — is a refusal that names the
    energy and the fix (widen or add a patch).  Contiguous grids have
    no holes and return immediately.
    """
    omega = np.asarray(omega_grid_ry, dtype=np.float64)
    if omega.size < 2:
        return
    steps = np.diff(omega)
    ref = float(np.median(steps))
    holes = np.nonzero(steps > 3.0 * ref)[0]
    if holes.size == 0:
        return
    E = np.asarray(E_kn_ry, dtype=np.float64)
    mask = np.asarray(in_grid_mask, dtype=bool)
    for i in holes:
        lo, hi = float(omega[i] + ref), float(omega[i + 1] - ref)
        inside = mask & (E > lo) & (E < hi)
        if np.any(inside):
            worst = float(E[inside].flat[0])
            raise ValueError(
                f"GATE omega_grid_hole ({context}): "
                f"{int(np.sum(inside))} in-grid QP energies sit inside "
                f"the ω-grid hole ({lo * RYD_TO_EV:.2f}, "
                f"{hi * RYD_TO_EV:.2f}) eV — e.g. "
                f"{worst * RYD_TO_EV:.3f} eV — where Σ(ω) would be "
                "interpolated across the gap.  FALSE case: every solved "
                "QP energy lies on a grid patch.  Widen the nearest "
                "sigma_omega_patches_ev patch (QP energies drift between "
                "QSGW iterations; leave headroom).")


# ---------------------------------------------------------------------------
# Static-operator diagonal extraction from a band-sharded (k, m_X, n_Y)
# ---------------------------------------------------------------------------

def is_band_sharded_sigma_omega(a) -> bool:
    """True iff ``a`` is a 4-D jax.Array actually partitioned on its (m, n)
    band axes (the ``sigma_omega_layout=sharded`` tile cube).

    Layout is read off the array itself — the single source of truth
    (QUALITY_PATTERNS #3) — so consumers cannot disagree with the producer
    about which path a given tensor took.  A replicated / single-device /
    numpy Σ_c returns False and takes the historical code paths untouched.
    """
    sharding = getattr(a, "sharding", None)
    spec = getattr(sharding, "spec", None)
    if spec is None or getattr(a, "ndim", 0) != 4:
        return False
    spec = tuple(spec) + (None,) * (4 - len(tuple(spec)))
    return spec[2] is not None or spec[3] is not None


def _is_band_sharded_static(a) -> bool:
    """True when a static ``(nk,nb,nb)`` operator partitions a band axis."""
    spec = getattr(getattr(a, "sharding", None), "spec", None)
    if spec is None or getattr(a, "ndim", 0) != 3:
        return False
    spec = tuple(spec) + (None,) * (3 - len(tuple(spec)))
    return spec[1] is not None or spec[2] is not None


# Kernel cache: one jit'd extractor per mesh.  Module-scope (NOT a
# closure inside the caller) so SC iterations hit the pjit cache instead
# of retracing+recompiling a fresh function object every call.
_EXTRACT_DIAG_KERNEL_CACHE: dict[int, object] = {}

# Sharded-layout siblings (one per mesh): the diagonal-only extractor and
# the band-diagonal adder used by the ``sigma_omega_layout=sharded`` path.
_EXTRACT_DIAG_SHARDED_KERNEL_CACHE: dict[int, object] = {}
_EXTRACT_DIAG_SLOTS_KERNEL_CACHE: dict[int, object] = {}
_ADD_BAND_DIAG_KERNEL_CACHE: dict[tuple[int, bool], object] = {}
_ADD_BAND_DIAG_ROWS_KERNEL_CACHE: dict[tuple[int, bool], object] = {}
_SET_BAND_DIAG_KERNEL_CACHE: dict[int, object] = {}


def _extract_diag_sharded_kernel(mesh_xy: Mesh):
    """Diagonal of a P(None,None,'x','y')-sharded Σ_c WITHOUT materializing
    the full cube on any device.

    Structural (inside shard_map, where the partitioner cannot hoist a
    gather — QUALITY_PATTERNS #4): each shard extracts the global-diagonal
    elements it owns (the (m, n) intersection with the diagonal), everything
    else contributes exact zeros, and ONE psum over both mesh axes
    replicates the (nω, nk, nb) diagonal — n_ω·nk·nb·16 B (5.4 MB at
    nb=512, nb² → nb vs the full-cube gather).  Every diagonal element is
    owned by exactly one shard, so the psum adds a value to exact zeros —
    movement-only up to IEEE ``x + 0.0`` (bit-exact for every x ≠ -0.0).

    Requires a SQUARE global band extent with both axes divisible by their
    mesh axis (m/p_x, n/p_y integral) — guaranteed by the sharded layout's
    resolve-time divisibility refusal (no mesh pad reaches this path).
    """
    key = id(mesh_xy)
    fn = _EXTRACT_DIAG_SHARDED_KERNEL_CACHE.get(key)
    if fn is None:
        from functools import partial
        from jax import shard_map

        p_x = int(mesh_xy.shape['x'])

        @jax.jit
        @partial(shard_map, mesh=mesh_xy,
                 in_specs=P(None, None, 'x', 'y'),
                 out_specs=P(None, None, None),
                 check_vma=False)
        def _diag_sharded(tile):
            ix = jax.lax.axis_index('x')
            iy = jax.lax.axis_index('y')
            mb = tile.shape[2]
            nbl = tile.shape[3]
            nb = mb * p_x                       # square global extent
            i = jnp.arange(nb)
            a = i - ix * mb
            b = i - iy * nbl
            own = (a >= 0) & (a < mb) & (b >= 0) & (b < nbl)
            a_c = jnp.clip(a, 0, mb - 1)
            b_c = jnp.clip(b, 0, nbl - 1)
            vals = tile[:, :, a_c, b_c]         # (nω, nk, nb) local gather
            vals = jnp.where(own[None, None, :], vals,
                             jnp.zeros((), dtype=tile.dtype))
            return jax.lax.psum(vals, axis_name=('x', 'y'))  # exact-reduce: one owner per diagonal element

        fn = _diag_sharded
        _EXTRACT_DIAG_SHARDED_KERNEL_CACHE[key] = fn
    return fn


def sigma_diag_at_omega_slots(sigma_w_kij, mesh_xy: Mesh, slots_s_kn, *,
                              band_axis=None) -> np.ndarray:
    """``Σ[slots[s, k, n], k, n, n]`` on the host, shape (n_slot, nk, nb_logical).

    ``slots_s_kn`` is a host integer table (n_slot, nk, nb_logical) of ω
    indices, the same on every rank.  On the band-sharded cube each shard
    gathers the diagonal elements it owns at those slots and one psum
    replicates (n_slot, nk, nb): the values :func:`extract_sigma_diag_replicated`
    would return at those slots (one owner plus exact zeros), without the
    (nω, nk, nb) diagonal on any device or host.  A cube that is not
    band-sharded keeps the full-diagonal read.
    """
    if hasattr(sigma_w_kij, "at_omega_slots"):
        # ppm_sigma.BandDiagonalSlots: the diagonal without its cube.
        return sigma_w_kij.at_omega_slots(slots_s_kn)
    slots = np.asarray(slots_s_kn)
    n_logical = int(slots.shape[-1])
    k_idx = np.arange(slots.shape[1])[None, :, None]
    n_idx = np.arange(n_logical)[None, None, :]
    if not is_band_sharded_sigma_omega(sigma_w_kij):
        diagonal = np.asarray(extract_sigma_diag_replicated(sigma_w_kij, mesh_xy))
        return diagonal[slots, k_idx, n_idx]

    from common.collectives import device_put_process_local
    key = id(mesh_xy)
    fn = _EXTRACT_DIAG_SLOTS_KERNEL_CACHE.get(key)
    if fn is None:
        from functools import partial
        from jax import shard_map

        p_x = int(mesh_xy.shape['x'])

        @jax.jit
        @partial(shard_map, mesh=mesh_xy,
                 in_specs=(P(None, None, 'x', 'y'), P(None, None, None)),
                 out_specs=P(None, None, None),
                 check_vma=False)
        def _diag_slots(tile, slot):
            # The ownership rule of ``_extract_diag_sharded_kernel``.
            ix = jax.lax.axis_index('x')
            iy = jax.lax.axis_index('y')
            mb = tile.shape[2]
            nbl = tile.shape[3]
            i = jnp.arange(mb * p_x)            # square global extent
            a = i - ix * mb
            b = i - iy * nbl
            own = (a >= 0) & (a < mb) & (b >= 0) & (b < nbl)
            a_c = jnp.clip(a, 0, mb - 1)[None, None, :]
            b_c = jnp.clip(b, 0, nbl - 1)[None, None, :]
            k = jnp.arange(tile.shape[1])[None, :, None]
            vals = tile[slot, k, a_c, b_c]      # (n_slot, nk, nb) local gather
            vals = jnp.where(own[None, None, :], vals,
                             jnp.zeros((), dtype=tile.dtype))
            return jax.lax.psum(vals, axis_name=('x', 'y'))  # exact-reduce: one owner per diagonal element

        fn = _diag_slots
        _EXTRACT_DIAG_SLOTS_KERNEL_CACHE[key] = fn

    # Padded carrier bands read slot 0 and are dropped below.
    carrier = int(sigma_w_kij.shape[-1])
    on_carrier = np.zeros(slots.shape[:-1] + (carrier,), dtype=np.int32)
    on_carrier[..., :n_logical] = slots
    slot_rep = device_put_process_local(
        on_carrier, NamedSharding(mesh_xy, P(None, None, None)))
    return np.asarray(fn(sigma_w_kij, slot_rep))[..., :n_logical]


def add_band_diag_sharded(sigma_w_kij: jax.Array, diag_w_kn, *,
                          donate: bool = False) -> jax.Array:
    """``Σ += diag(d)`` on a P(None,None,'x','y')-sharded Σ_c — rank-local.

    The analytic q→0 head is band-diagonal; on the sharded layout it is
    injected straight into each rank's tile (zero communication, and the
    dense (nω, nk, nb, nb) head tensor is never materialized anywhere).
    Element-for-element this performs the same IEEE add the replicated
    path's dense ``Σ + head`` performs on the diagonal; off-diagonal
    elements are left untouched (the dense path adds exact 0.0 there).

    ``diag_w_kn`` is host numpy (nω, nk, nb), bit-identical on every rank
    by construction (pure function of replicated inputs) — placed with
    ``device_put_process_local`` per the AA.1 rule.

    ``donate=True`` hands ``sigma_w_kij``'s buffer to the result (the select
    is elementwise, so XLA writes it in place) and deletes the input: the
    caller must not read it again.  The Σ finalize uses this so the body
    and the head-added cube are not both resident (Na 8^3 [-100,+150] eV:
    2 x 14.12 GiB).
    """
    from common.collectives import device_put_process_local

    mesh_xy = sigma_w_kij.sharding.mesh
    key = (id(mesh_xy), bool(donate))
    fn = _ADD_BAND_DIAG_KERNEL_CACHE.get(key)
    if fn is None:
        from functools import partial
        from jax import shard_map

        @partial(jax.jit, donate_argnums=(0,) if donate else ())
        @partial(shard_map, mesh=mesh_xy,
                 in_specs=(P(None, None, 'x', 'y'), P(None, None, None)),
                 out_specs=P(None, None, 'x', 'y'),
                 check_vma=False)
        def _add_diag(tile, diag):
            # One elementwise select, not a scatter-add: XLA:GPU lowers
            # ``tile.at[:, :, a, b].add`` through a transposed copy of the
            # whole tile, a third tile-sized buffer beside input and output
            # (the Na 8^3 [-100,+150] eV OOM, 14.12 GiB).  Diagonal slots
            # take the same IEEE ``x + d``; off-diagonal slots are returned
            # untouched.
            ix = jax.lax.axis_index('x')
            iy = jax.lax.axis_index('y')
            mb, nbl = tile.shape[2], tile.shape[3]
            rows = ix * mb + jnp.arange(mb)
            cols = iy * nbl + jnp.arange(nbl)
            on_diagonal = rows[:, None] == cols[None, :]
            d_rows = jnp.take(diag, rows, axis=2)[..., :, None]
            return jnp.where(on_diagonal[None, None, :, :],
                             tile + d_rows, tile)

        fn = _add_diag
        _ADD_BAND_DIAG_KERNEL_CACHE[key] = fn

    diag_rep = device_put_process_local(
        np.ascontiguousarray(np.asarray(diag_w_kn, dtype=np.complex128)),
        NamedSharding(mesh_xy, P(None, None, None)))
    return fn(sigma_w_kij, diag_rep)


def add_band_diag_rows_sharded(sigma_w_kij: jax.Array, band_rows, *,
                               donate: bool = False) -> jax.Array:
    """:func:`add_band_diag_sharded` with the diagonal supplied by band rows.

    ``band_rows(start, stop)`` returns the host (nω, nk, stop - start) slab
    of carrier rows [start, stop), a pure function of replicated inputs.  Each
    process evaluates the rows of its own tiles only and places them
    P(None, None, 'x'): the (nω, nk, nb) diagonal is on no host and is not
    replicated on the devices (1/p_x of it per device).  The add is the same
    IEEE ``x + d`` on the same slots.
    """
    mesh_xy = sigma_w_kij.sharding.mesh
    key = (id(mesh_xy), bool(donate))
    fn = _ADD_BAND_DIAG_ROWS_KERNEL_CACHE.get(key)
    if fn is None:
        from functools import partial
        from jax import shard_map

        @partial(jax.jit, donate_argnums=(0,) if donate else ())
        @partial(shard_map, mesh=mesh_xy,
                 in_specs=(P(None, None, 'x', 'y'), P(None, None, 'x')),
                 out_specs=P(None, None, 'x', 'y'),
                 check_vma=False)
        def _add_diag_rows(tile, diag):
            # The elementwise select of ``add_band_diag_sharded``; ``diag``
            # is already this tile's rows.
            ix = jax.lax.axis_index('x')
            iy = jax.lax.axis_index('y')
            mb, nbl = tile.shape[2], tile.shape[3]
            rows = ix * mb + jnp.arange(mb)
            cols = iy * nbl + jnp.arange(nbl)
            on_diagonal = rows[:, None] == cols[None, :]
            return jnp.where(on_diagonal[None, None, :, :],
                             tile + diag[..., :, None], tile)

        fn = _add_diag_rows
        _ADD_BAND_DIAG_ROWS_KERNEL_CACHE[key] = fn

    shape = tuple(int(n) for n in sigma_w_kij.shape[:3])

    def _rows(index):
        start, stop, _ = index[2].indices(shape[2])
        return np.ascontiguousarray(
            np.asarray(band_rows(start, stop), dtype=np.complex128))

    diag_x = jax.make_array_from_callback(
        shape, NamedSharding(mesh_xy, P(None, None, 'x')), _rows)
    return fn(sigma_w_kij, diag_x)


def set_band_diag_sharded(sigma_w_kij: jax.Array, diag_w_kn) -> jax.Array:
    """Replace the diagonal of a band-sharded matrix without gathering it.

    ``sigma_w_kij`` is ``(nlead,nk,nb,nb)`` with
    ``P(None,None,'x','y')``.  Each device updates only the intersection of
    its local band tile with the global diagonal; off-diagonal values and the
    input/output sharding are unchanged.  The only replicated operand is the
    bounded ``(nlead,nk,nb)`` diagonal.
    """
    from common.collectives import device_put_process_local

    if not is_band_sharded_sigma_omega(sigma_w_kij):
        raise ValueError(
            "set_band_diag_sharded requires a 4-D band-sharded matrix")
    diag_np = np.asarray(diag_w_kn, dtype=np.dtype(sigma_w_kij.dtype))
    if diag_np.shape != tuple(int(v) for v in sigma_w_kij.shape[:3]):
        raise ValueError(
            "replacement diagonal shape must match (nlead,nk,nb): "
            f"got {diag_np.shape}, expected {sigma_w_kij.shape[:3]}")

    mesh_xy = sigma_w_kij.sharding.mesh
    key = id(mesh_xy)
    fn = _SET_BAND_DIAG_KERNEL_CACHE.get(key)
    if fn is None:
        from functools import partial
        from jax import shard_map

        @jax.jit
        @partial(shard_map, mesh=mesh_xy,
                 in_specs=(P(None, None, 'x', 'y'), P(None, None, None)),
                 out_specs=P(None, None, 'x', 'y'),
                 check_vma=False)
        def _set_diag(tile, diag):
            ix = jax.lax.axis_index('x')
            iy = jax.lax.axis_index('y')
            mb, nbl = tile.shape[2], tile.shape[3]
            rows = ix * mb + jnp.arange(mb)
            cols = iy * nbl + jnp.arange(nbl)
            diagonal_tile = rows[:, None] == cols[None, :]
            replacement = jnp.take(diag, rows, axis=2)[..., :, None]
            return jnp.where(
                diagonal_tile[None, None, :, :], replacement, tile)

        fn = _set_diag
        _SET_BAND_DIAG_KERNEL_CACHE[key] = fn

    diag_rep = device_put_process_local(
        np.ascontiguousarray(diag_np),
        NamedSharding(mesh_xy, P(None, None, None)))
    return fn(sigma_w_kij, diag_rep)


def _extract_diag_kernel(mesh_xy: Mesh):
    key = id(mesh_xy)
    fn = _EXTRACT_DIAG_KERNEL_CACHE.get(key)
    if fn is None:
        rep_3d = NamedSharding(mesh_xy, P(None, None, None))
        rep_4d = NamedSharding(mesh_xy, P(None, None, None, None))

        @jax.jit
        def _extract(M):
            M_full = jax.lax.with_sharding_constraint(M, rep_4d)
            # FANCY-INDEX THE DIAGONAL, do not mask for it.  XLA:CPU lowers
            # ``einsum('...ii->...i')`` to a broadcast + select over the WHOLE
            # operand — 169.125 MiB of temporaries on the mos2_4x4 cube, 390 GB
            # at nk=144/nb=2000/nω=41.  Measured 169.125 -> 0.000 MiB.
            i = jnp.arange(M_full.shape[-1])
            diag = M_full[..., i, i]
            return jax.lax.with_sharding_constraint(diag, rep_3d)

        fn = _extract
        _EXTRACT_DIAG_KERNEL_CACHE[key] = fn
    return fn


def extract_sigma_diag_replicated(
    sigma_w_kij: jax.Array,
    mesh_xy: Mesh,
) -> jax.Array:
    """Pull ``Σ[..., n, n]`` from a sharded matrix-valued ω-tensor.

    Input ``sigma_w_kij`` is sharded ``P(None, None, 'x', 'y')`` for
    ``(nω, nk, nb, nb)``.  The (m, n) axes are on **different** mesh
    axes, so a naive ``einsum('...ii->...i')`` computes a per-shard
    block-diagonal which is the global diagonal only on the
    ``ix == iy`` shards — off-diagonal mesh shards silently produce
    garbage off-diagonal values.  We sidestep that by forcing an
    allgather of the full ω-tensor onto each device before the trace.

    Memory note: the materialised tensor is ``nω · nk · nb² · 16 B``
    per device (≈ 270 MB for MoS2 4×4×1, 80 bands, 41 ω-points).  Fits
    comfortably in the 28 GB device budget.

    Sharded layout (``sigma_omega_layout=sharded``): when the input is
    genuinely band-partitioned (read off ``sigma_w_kij.sharding`` — the
    array itself is the source of truth), the shard_map specialisation
    extracts ONLY the diagonal and psums it (nω·nk·nb·16 B moved instead
    of the full cube).  The replicated input keeps the historical kernel
    bit-for-bit untouched.
    """
    if is_band_sharded_sigma_omega(sigma_w_kij):
        return _extract_diag_sharded_kernel(mesh_xy)(sigma_w_kij)
    return _extract_diag_kernel(mesh_xy)(sigma_w_kij)


def static_sigma_diag_to_host(sigma_knn, mesh_xy: Mesh) -> np.ndarray:
    """Return only a static operator's bounded ``(nk,nb)`` diagonal.

    A canonical ``P(None,'x','y')`` input stays tiled: it is promoted by a
    length-one leading axis and uses the sharded diagonal psum.  A
    replicated/local input retains the historical host diagonal.  Any other
    matrix-axis partition refuses instead of causing an implicit all-gather.
    """
    from common.collectives import gather_to_host

    if not isinstance(sigma_knn, jax.Array):
        host = np.asarray(sigma_knn)
        if host.ndim != 3 or int(host.shape[1]) != int(host.shape[2]):
            raise ValueError(
                "static Sigma diagonal extraction requires (nk,nb,nb); got "
                f"{host.shape}")
        return np.diagonal(host, axis1=1, axis2=2).copy()

    arr = sigma_knn
    if arr.ndim != 3 or int(arr.shape[1]) != int(arr.shape[2]):
        raise ValueError(
            "static Sigma diagonal extraction requires (nk,nb,nb); got "
            f"{arr.shape}")
    spec = getattr(getattr(arr, "sharding", None), "spec", None)
    if spec is not None:
        spec = tuple(spec) + (None,) * (3 - len(tuple(spec)))
        if spec[1] is not None or spec[2] is not None:
            if spec != (None, "x", "y"):
                raise ValueError(
                    "static Sigma diagonal extraction requires canonical "
                    "P(None,'x','y') band sharding; got "
                    f"PartitionSpec{spec}")
            arr4 = jax.lax.with_sharding_constraint(
                jnp.expand_dims(arr, axis=0),
                NamedSharding(mesh_xy, P(None, None, "x", "y")))
            return np.asarray(gather_to_host(
                _extract_diag_sharded_kernel(mesh_xy)(arr4)))[0]
        if spec[0] is not None:
            # k-sharded (e.g. P(('x', 'y'), None, None)): extract the bounded
            # (nk, nb) diagonal locally along k, then gather only the diagonal
            # (never gather the full (nk, nb, nb) operator).
            return np.asarray(gather_to_host(
                jnp.diagonal(arr, axis1=1, axis2=2)))
        shards = getattr(arr, "addressable_shards", None)
        if shards:
            host = np.asarray(shards[0].data)
            return np.diagonal(host, axis1=1, axis2=2).copy()
    host = np.asarray(gather_to_host(arr))
    return np.diagonal(host, axis1=1, axis2=2).copy()


# ---------------------------------------------------------------------------
# QSGW Σ_xc build — the sharded on-shell pair → selected layout
# ---------------------------------------------------------------------------

# Kernel cache: one jit'd QSGW-build kernel per mesh (the index/weight
# arrays are runtime args; only the selected output sharding closes over the
# mesh).  Module-scope for the same reason as
# ``_extract_diag_kernel``: a closure inside ``build_qsgw_sigma_xc``
# retraced+recompiled the full (nω, nk, nb, nb) gather every SC
# iteration.
_QSGW_BUILD_KERNEL_CACHE: dict[tuple[int, bool], object] = {}


def _qsgw_build_kernel(mesh_xy: Mesh, *, replicated_output: bool):
    key = (id(mesh_xy), bool(replicated_output))
    fn = _QSGW_BUILD_KERNEL_CACHE.get(key)
    if fn is None:
        out_3d = NamedSharding(
            mesh_xy,
            P(None, None, None) if replicated_output
            else P(None, "x", "y"))

        @jax.jit
        def _kernel(sig_w, sig_x, ilo, ihi, wlo, whi):
            # ilo/ihi/wlo/whi: (nk, nb) replicated; sig_w: (nω, nk, nb_m_X, nb_n_Y).
            # A[k, m, n] = Σ_c[idx[k, m], k, m, n] (interp at E_m(k))
            # B[k, m, n] = Σ_c[idx[k, n], k, m, n] (interp at E_n(k))
            full = sig_w.shape  # (nω, nk, nb, nb)
            # ONE ω SLOT, NOT THE WHOLE CUBE.  ``take_along_axis`` returns the
            # index tensor's shape and the ``[0]`` below keeps only slot 0, so
            # broadcasting the indices to ``full`` built four (nω, nk, nb, nb)
            # int tensors to produce an (nk, nb, nb) result — 656.03 MiB of
            # temporaries on the mos2_4x4 deck for a 4.00 MiB output, 1.51 TB
            # at nk=144/nb=2000/nω=41.  Measured 656.031 -> 16.031 MiB.
            one = (1,) + tuple(full[1:])

            ilo_m = jnp.broadcast_to(ilo[None, :, :, None], one)
            ihi_m = jnp.broadcast_to(ihi[None, :, :, None], one)
            A_lo = jnp.take_along_axis(sig_w, ilo_m, axis=0)[0]
            A_hi = jnp.take_along_axis(sig_w, ihi_m, axis=0)[0]
            A = wlo[:, :, None] * A_lo + whi[:, :, None] * A_hi

            ilo_n = jnp.broadcast_to(ilo[None, :, None, :], one)
            ihi_n = jnp.broadcast_to(ihi[None, :, None, :], one)
            B_lo = jnp.take_along_axis(sig_w, ilo_n, axis=0)[0]
            B_hi = jnp.take_along_axis(sig_w, ihi_n, axis=0)[0]
            B = wlo[:, None, :] * B_lo + whi[:, None, :] * B_hi

            sigma_c = 0.5 * (A + B)

            # Half-sum, then add static Σ_x.  Historical callers request a
            # replicated matrix before Hermitisation.  The fixed-Sigma evSC
            # loop instead keeps the matrix on both band axes: its next
            # operation is a distributed eigh, so gathering it here would
            # create exactly the O(nb^2)-per-rank object that loop avoids.
            from common.collectives import transpose_xy
            t_mesh = (mesh_xy if (not replicated_output
                                  and int(mesh_xy.shape["x"]) == int(mesh_xy.shape["y"]))
                      else None)
            M = sigma_c + sig_x
            M = jax.lax.with_sharding_constraint(M, out_3d)
            Mh = 0.5 * (M + jnp.conj(transpose_xy(M, t_mesh)))
            return jax.lax.with_sharding_constraint(Mh, out_3d)

        fn = _kernel
        _QSGW_BUILD_KERNEL_CACHE[key] = fn
    return fn


def _build_qsgw_sigma_xc_grid(sigma_c_omega_ry, sigma_x_kij_ry, omega, E, mesh_xy, *,
                              replicated_output, band_axis, out_of_grid):
    """:func:`build_qsgw_sigma_xc` of an omega-grid Sigma (``sigma_omega_grid_debug``).

    ``sigma_c_omega_ry`` is the ``(nω, nk, nb, nb)`` cube on the E_F-relative
    grid ``omega`` (eV); A[k, m, n] = Σ_c(E_m(k)) and B[k, m, n] = Σ_c(E_n(k))
    are interpolated linearly along ω (:func:`_qsgw_build_kernel`), with the
    same out-of-grid read rule (:func:`sigma_eval_omega`).
    """
    if sigma_c_omega_ry.ndim != 4:
        raise ValueError(
            f"sigma_c_omega_ry must have shape (nω, nk, nb, nb); "
            f"got {sigma_c_omega_ry.shape}.")
    if sigma_x_kij_ry.ndim != 3:
        raise ValueError(
            f"sigma_x_kij_ry must have shape (nk, nb, nb); "
            f"got {sigma_x_kij_ry.shape}.")
    n_omega, nk, nb, nb2 = sigma_c_omega_ry.shape
    logical_nb = nb
    if band_axis is not None:
        from runtime.padding import authenticate_axis, pad_square, pad_to_axis
        authenticate_axis(
            sigma_c_omega_ry, band_axis, axis=-2,
            where="QSGW Sigma_c consumer")
        authenticate_axis(
            sigma_c_omega_ry, band_axis, axis=-1,
            where="QSGW Sigma_c consumer")
        logical_nb = int(band_axis.logical)
        if E.shape != (nk, logical_nb):
            raise ValueError(
                f"e_qp_kn_ev must have logical shape ({nk}, {logical_nb}); "
                f"got {E.shape}.")
        sigma_x_kij_ry = pad_square(sigma_x_kij_ry, band_axis)
        E = np.asarray(pad_to_axis(
            jnp.asarray(E), band_axis, axis=-1))
    if nb != nb2 or sigma_x_kij_ry.shape != (nk, nb, nb):
        raise ValueError(
            f"shape mismatch: sigma_c={sigma_c_omega_ry.shape}, "
            f"sigma_x={sigma_x_kij_ry.shape}")
    if E.shape != (nk, nb):
        raise ValueError(
            f"e_qp_kn_ev must have shape ({nk}, {nb}); got {E.shape}.")
    # Linear-interp index/weight arrays, host-side then pushed replicated.
    omega_lo = float(omega[0])
    omega_hi = float(omega[-1])
    # sigma_out_of_grid decides where an uncovered energy reads; the grid is
    # E_F-relative, so omega = 0 is E_F and must be sampled for cover/static.
    if out_of_grid != "clamp" and not omega_lo <= 0.0 <= omega_hi:
        raise ValueError(
            f"build_qsgw_sigma_xc: the Sigma(omega=0) fallback needs omega = 0 inside "
            f"[{omega_lo:.3f}, {omega_hi:.3f}] eV")
    E_clamped, inside = sigma_eval_omega(omega, E, out_of_grid)
    n_clipped = int(np.count_nonzero(~inside[:, :logical_nb]))
    idx_hi = np.clip(np.searchsorted(omega, E_clamped, side="left"),
                     1, n_omega - 1)
    idx_lo = idx_hi - 1
    ω_lo = omega[idx_lo]
    ω_hi = omega[idx_hi]
    denom = np.where(ω_hi > ω_lo, ω_hi - ω_lo, 1.0)
    w_hi = (E_clamped - ω_lo) / denom
    w_lo = 1.0 - w_hi

    rep_2d = NamedSharding(mesh_xy, P(None, None))
    # Numpy → replicated, placed PROCESS-LOCALLY: a bare ``jax.device_put``
    # of host numpy onto a multi-process replicated sharding silently runs
    # multihost ``assert_equal`` — four hidden P-linear all-gathers of
    # (nk, nb) tables on every QSGW build (AO-sweep straggler class,
    # scorecard AA.1/Y.5; converted 2026-07-28).  The idx/w tables are pure
    # deterministic functions (np.searchsorted/clip) of the replicated E and
    # ω inputs — bit-identical on every rank by construction, which is
    # device_put_process_local's documented precondition;
    # LORRAX_CHECK_REPLICA=1 restores the assertion.  (``jnp.asarray`` wrap
    # would be worse still — a single-device staging that turns device_put
    # into an all-reduce.)
    from common.collectives import device_put_process_local
    idx_lo_j = device_put_process_local(idx_lo.astype(np.int32), rep_2d)
    idx_hi_j = device_put_process_local(idx_hi.astype(np.int32), rep_2d)
    w_lo_j   = device_put_process_local(w_lo.astype(np.complex128), rep_2d)
    w_hi_j   = device_put_process_local(w_hi.astype(np.complex128), rep_2d)

    sigma_xc_qsgw = _qsgw_build_kernel(
        mesh_xy, replicated_output=bool(replicated_output))(
        sigma_c_omega_ry, sigma_x_kij_ry,
        idx_lo_j, idx_hi_j, w_lo_j, w_hi_j,
    )
    from common.timing import stage_wait
    stage_wait(sigma_xc_qsgw)   # a timing-only wait (LORRAX_STAGE_SYNC)
    if band_axis is not None:
        from runtime.padding import strip_axis
        if replicated_output:
            sigma_xc_qsgw = strip_axis(
                strip_axis(sigma_xc_qsgw, band_axis, axis=-2),
                band_axis, axis=-1)
        elif band_axis.pad:
            sigma_xc_qsgw = _strip_qsgw_to_logical(
                sigma_xc_qsgw, int(band_axis.logical), mesh_xy)

    diagnostics = {
        "n_clipped": float(n_clipped),
        "frac_clipped": (
            float(n_clipped) / float(nk * logical_nb)
            if nk * logical_nb else 0.0),
        "omega_min_ev": omega_lo,
        "omega_max_ev": omega_hi,
    }
    return sigma_xc_qsgw, diagnostics


def check_on_shell_reads(table_ev, want_ev, *, what):
    """``GATE on_shell_reads``: an on-shell table holds the energies a reader asks for.

    The on-shell Sigma was evaluated at energies fixed before its sweep
    (``ppm_sigma.on_shell_request``); a reader that now asks for others would
    get Sigma at the wrong energy with nothing to interpolate.  The tables
    round-trip eV -> Ry -> eV, hence the 1e-9 eV tolerance.
    """
    table, want = np.asarray(table_ev, np.float64), np.asarray(want_ev, np.float64)
    if table.shape != want.shape or not np.allclose(table, want, rtol=0.0, atol=1.0e-9):
        drift = (np.inf if table.shape != want.shape
                 else float(np.max(np.abs(table - want), initial=0.0)))
        raise ValueError(
            f"GATE on_shell_reads ({what}): the on-shell Sigma was evaluated at other "
            f"energies (max |dE| = {drift:.3e} eV, shapes {table.shape} vs {want.shape}); "
            "the read energies must be the ones given to the Sigma sweep")


@lru_cache(maxsize=16)
def _strip_qsgw_kernel(mesh_xy: Mesh, logical_nb: int, keep_sharded: bool):
    spec = P(None, "x", "y") if keep_sharded else P(None, None, None)
    return jax.jit(
        lambda x: x[:, :logical_nb, :logical_nb],
        out_shardings=NamedSharding(mesh_xy, spec),
    )


def _strip_qsgw_to_logical(arr: jax.Array, logical_nb: int, mesh_xy: Mesh) -> jax.Array:
    """Strip carrier pad back to ``(nk, logical_nb, logical_nb)`` while keeping
    ``P(None, 'x', 'y')`` whenever ``logical_nb`` divides the mesh."""
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    keep_sharded = (logical_nb % px == 0 and logical_nb % py == 0)
    return _strip_qsgw_kernel(mesh_xy, int(logical_nb), keep_sharded)(arr)


@lru_cache(maxsize=8)
def _qsgw_on_shell_kernel(mesh_xy: Mesh, replicated_output: bool):
    from common.collectives import transpose_xy
    out_3d = NamedSharding(
        mesh_xy, P(None, None, None) if replicated_output else P(None, "x", "y"))
    t_mesh = (mesh_xy if (not replicated_output
                          and int(mesh_xy.shape["x"]) == int(mesh_xy.shape["y"]))
              else None)

    @jax.jit
    def _kernel(pair, sig_x):
        # The QSGW ansatz with the reads made by the sweep itself:
        # pair[0] = Sigma_mn(E_m), pair[1] = Sigma_mn(E_n).
        M = jax.lax.with_sharding_constraint(0.5 * (pair[0] + pair[1]) + sig_x, out_3d)
        Mh = 0.5 * (M + jnp.conj(transpose_xy(M, t_mesh)))
        return jax.lax.with_sharding_constraint(Mh, out_3d)
    return _kernel


def build_qsgw_sigma_xc(
    sigma_c,
    sigma_x_kij_ry: jax.Array,
    omega_ev: np.ndarray,
    e_qp_kn_ev: np.ndarray,
    mesh_xy: Mesh,
    *,
    replicated_output: bool = True,
    band_axis=None,
    out_of_grid: str = "cover",
) -> tuple[jax.Array, dict[str, float]]:
    """Build the static Hermitian QSGW Σ_xc[k, m, n] from an on-shell Sigma
    (or, ``sigma_omega_grid_debug``, from the Σ_c(ω) cube: :func:`_build_qsgw_sigma_xc_grid`).

    Implements the standard QSGW ansatz

        Σ_xc^QSGW_ij(k) = ½[ Σ_xc_ij(k, E_i(k)) + Σ_xc_ij(k, E_j(k)) ]ʰ

    where ``[·]ʰ`` denotes the Hermitian part.  Σ_xc = Σ_c + Σ_x; Σ_x is
    ω-independent so it is added once.  ``sigma_c`` is a
    ``ppm_sigma.OnShellSigma``: its pair holds Σ_mn at the read energies
    :func:`sigma_eval_omega` gives for ``e_qp_kn_ev`` on the sampled range
    ``omega_ev`` (both E_F-relative) under ``out_of_grid``, which is checked
    (``GATE on_shell_reads``) rather than assumed.  No interpolation.

    The result is replicated by default; ``replicated_output=False`` returns
    ``P(None,'x','y')`` and performs the Hermitian transpose collectively
    (the fixed-Sigma consumers that feed a distributed eigensolver).

    Returns ``(sigma_xc_qsgw_kij_ry, diagnostics)``; ``diagnostics`` has
    ``n_clipped`` (count of ``E_kn`` outside ``[ω_min, ω_max]``) and
    ``omega_min/max_ev``.
    """
    omega = np.asarray(omega_ev, dtype=np.float64)
    E = np.asarray(e_qp_kn_ev, dtype=np.float64)
    from .ppm_sigma import is_on_shell
    if not is_on_shell(sigma_c):
        return _build_qsgw_sigma_xc_grid(
            sigma_c, sigma_x_kij_ry, omega, E, mesh_xy,
            replicated_output=replicated_output, band_axis=band_axis,
            out_of_grid=out_of_grid)
    if sigma_c.pair is None:
        raise ValueError("build_qsgw_sigma_xc: a diagonal-only on-shell Sigma has no pair")
    read, inside = sigma_eval_omega(omega, E, out_of_grid)
    check_on_shell_reads(sigma_c.request.table_ev("pair"), read, what="QSGW pair")
    n_clipped = int(np.count_nonzero(~inside))
    if band_axis is not None:
        from runtime.padding import authenticate_axis, pad_square
        authenticate_axis(sigma_c.pair, band_axis, axis=-1, where="QSGW on-shell Sigma_c")
        sigma_x_kij_ry = pad_square(sigma_x_kij_ry, band_axis)
    out = _qsgw_on_shell_kernel(mesh_xy, bool(replicated_output))(sigma_c.pair, sigma_x_kij_ry)
    from common.timing import stage_wait
    stage_wait(out)   # a timing-only wait (LORRAX_STAGE_SYNC)
    if band_axis is not None:
        from runtime.padding import strip_axis
        if replicated_output:
            out = strip_axis(strip_axis(out, band_axis, axis=-2), band_axis, axis=-1)
        elif band_axis.pad:
            out = _strip_qsgw_to_logical(out, int(band_axis.logical), mesh_xy)
    nk, nb = E.shape
    return out, {
        "n_clipped": float(n_clipped),
        "frac_clipped": float(n_clipped) / float(nk * nb) if nk * nb else 0.0,
        "omega_min_ev": float(omega[0]), "omega_max_ev": float(omega[-1])}


# ---------------------------------------------------------------------------
# The opt-in QSGW cube write — one implementation, two seams
# ---------------------------------------------------------------------------

def write_qsgw_sigma_cube(
    sigma_omega_h5_path,
    sigma_xc_qsgw_kij_ry,
    *,
    config,
    star_already_selected: bool = False,
    print_fn=print,
) -> bool:
    """Append ``sigma_xc_qsgw_kij_ev`` to a ``sigma_mnk.h5`` just written.

    No-op unless the deck sets ``write_qsgw_datasets`` (see
    ``gw_config._DEFAULTS`` for what the appendix is and why it is off by
    default).  Returns whether anything was written.

    TWO CALL SITES, AND THEY ARE NOT INTERCHANGEABLE.  Each hands over
    a QSGW build — Σ_x + Σ_c^QSGW, already Hermitised by
    :func:`build_qsgw_sigma_xc`'s closing ``½(M + M†)`` — at the one
    moment its own path has the build that goes into H, in the basis the
    file's other cubes are in:

    * ``gw.sigma_dispatch.compute_sigma_xc``, immediately after the QSGW
      build, on the one-shot path where ``finalize_dynamic_sigma``
      created the file a few statements earlier.  Gated there on the same
      ``write_sigma_omega_h5`` flag that decided whether the file was
      written at all, so it cannot fire during an SC iteration (which
      passes False and writes nothing).
    * ``gw.sc_iteration.dump_sigma_omega_h5_final``, right after the
      converged single write, and BEFORE ``run_sc_driver`` rotates the
      matrix back to the DFT basis.

    A replicated cube is appended by rank 0.  A band-sharded cube
    (``P(None,'x','y')``) is appended collectively through ``SlabIO`` without
    gathering ``(nk, nb, nb)`` onto rank 0.
    """
    if not bool(getattr(config, "write_qsgw_datasets", False)):
        return False
    if not sigma_omega_h5_path or sigma_xc_qsgw_kij_ry is None:
        return False
    from common.collectives import barrier
    from file_io import append_qsgw_datasets_h5
    from file_io.sigma_output import append_qsgw_cube_slab_h5

    if _is_band_sharded_static(sigma_xc_qsgw_kij_ry):
        append_qsgw_cube_slab_h5(
            sigma_omega_h5_path,
            "sigma_xc_qsgw_kij_ev",
            RYD_TO_EV * sigma_xc_qsgw_kij_ry,
            star_already_selected=star_already_selected,
            print_fn=print_fn)
        barrier("qsgw_sigma_cube_append_sharded")
        return True

    if jax.process_index() == 0:
        append_qsgw_datasets_h5(
            sigma_omega_h5_path,
            {"sigma_xc_qsgw_kij_ev":
                RYD_TO_EV * np.asarray(sigma_xc_qsgw_kij_ry)},
            star_already_selected=star_already_selected,
            print_fn=print_fn)
    barrier("qsgw_sigma_cube_append")
    return True


# ---------------------------------------------------------------------------
# update_H — the one-shot qp_solver seam
# ---------------------------------------------------------------------------

def solve_qp(
    qp_solver,
    sigma_result,
    kin_ion: jax.Array,
    *,
    config,
    mesh_xy: Mesh,
    print_fn=print,
) -> jax.Array:
    """``update_H[Σ; one_shot_dft]`` — turn a :class:`~gw.sigma_dispatch.SigmaResult`
    into ``sigma_total = Σ_xc + V_H`` (Ry) whose eigh yields the QP
    eigenstates.

    The full-matrix QSGW-Hermitianised Σ_xc was already evaluated at E_DFT
    inside ``compute_sigma_xc`` (the same call the SC iteration map makes),
    so this is a pass-through: no QP equation is solved.  Its ``eigh``
    result is distinct from the fixed-DFT-state diagonal G0W0 result written
    to ``eqp0.dat``.  Static modes (X_ONLY / COHSEX) land here too:
    ``sigma_xc_kij_ry`` is the mode's total Σ_xc by construction.
    ``self_consistent`` is NOT handled here — the SC driver owns its own
    loop, which evaluates Σ at each map's own energies (``sc_iteration``).
    """
    from .gw_config import QPSolver, qp_solver_semantics

    del kin_ion, mesh_xy
    if qp_solver is not QPSolver.ONE_SHOT_DFT:
        raise ValueError(
            f"solve_qp: qp_solver = {qp_solver.value} is not a one-shot "
            "solver; self_consistent runs through run_sc_driver.")
    if (config.compute_mode.is_dynamic
            and sigma_result.sigma_c_omega_kij_ry is not None):
        log.info(
            "  QP solver: one_shot_dft — "
            + qp_solver_semantics(QPSolver.ONE_SHOT_DFT).description)
    return sigma_result.sigma_xc_kij_ry + sigma_result.v_h_kij_ry


# ---------------------------------------------------------------------------
# QP-energy comparison plot
# ---------------------------------------------------------------------------

def plot_qp_energy_comparison(
    output_png: str,
    e_ref_kn_ev: np.ndarray,
    e_static_kn_ev: np.ndarray,
    e_dyn0_kn_ev: np.ndarray,
    e_diag_sc_kn_ev: np.ndarray,
) -> str:
    """Scatter + k=0 trend of QP energies for the three approximations."""
    import matplotlib.pyplot as plt

    x = np.asarray(e_ref_kn_ev, dtype=np.float64).reshape(-1)
    y_static = np.asarray(e_static_kn_ev, dtype=np.float64).reshape(-1)
    y_dyn0 = np.asarray(e_dyn0_kn_ev, dtype=np.float64).reshape(-1)
    y_diag = np.asarray(e_diag_sc_kn_ev, dtype=np.float64).reshape(-1)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    axes[0].scatter(x, y_static, s=10, alpha=0.6, label="Static COHSEX")
    axes[0].scatter(x, y_dyn0, s=10, alpha=0.6, label="Bare X + Σ_c(0)")
    axes[0].scatter(x, y_diag, s=10, alpha=0.6, label="Diagonal SC Σ(E)")
    mn = float(min(np.min(x), np.min(y_static), np.min(y_dyn0), np.min(y_diag)))
    mx = float(max(np.max(x), np.max(y_static), np.max(y_dyn0), np.max(y_diag)))
    axes[0].plot([mn, mx], [mn, mx], "k--", lw=1)
    axes[0].set_xlabel("Reference energy (eV)")
    axes[0].set_ylabel("QP energy (eV)")
    axes[0].legend(fontsize=8)
    axes[0].set_title("All (k, n)")

    b = np.arange(e_ref_kn_ev.shape[1])
    axes[1].plot(b, e_static_kn_ev[0], "-o", ms=3, label="Static COHSEX")
    axes[1].plot(b, e_dyn0_kn_ev[0], "-o", ms=3, label="Bare X + Σ_c(0)")
    axes[1].plot(b, e_diag_sc_kn_ev[0], "-o", ms=3, label="Diagonal SC Σ(E)")
    axes[1].set_xlabel("Band index")
    axes[1].set_ylabel("Energy at k = 0 (eV)")
    axes[1].set_title("k = 0")
    axes[1].legend(fontsize=8)

    fig.savefig(output_png, dpi=160)
    plt.close(fig)
    return output_png


# ---------------------------------------------------------------------------
# Managed-file cleanup — shared by the SC loop's disk-bounded artifacts
# ---------------------------------------------------------------------------

def remove_managed(dir_path, pattern, *, keep=(), barrier_tag, print_fn=print):
    """Rank-0 scan-and-unlink of managed entries, then a collective barrier.

    Removes every entry of ``dir_path`` whose NAME fullmatches ``pattern``
    and whose full path is not in ``keep``, on rank 0 only; all ranks then
    meet at ``barrier_tag`` so the directory looks the same everywhere on
    return.  A matching directory (a per-map scratch generation) is removed
    with its contents.  Returns the removed names (empty off rank 0).  Shared
    by ``sc_iteration._clear_sc_eqp_snapshots``,
    ``gw.mpa.model.retain_iteration_artifacts`` and the tangential exports and
    scratch; each caller owns its own regex, keep-set and report line.
    """
    import os
    import re
    import shutil
    from common.collectives import barrier, process_rank

    managed = re.compile(pattern)
    keep = set(keep)
    root = os.path.abspath(os.fspath(dir_path))
    removed = []
    if process_rank() == 0 and os.path.isdir(root):
        for name in os.listdir(root):
            path = os.path.join(root, name)
            if managed.fullmatch(name) and path not in keep:
                if os.path.isdir(path) and not os.path.islink(path):
                    shutil.rmtree(path)
                else:
                    os.remove(path)
                removed.append(name)
    barrier(barrier_tag, print_fn=print_fn)
    return removed


__all__ = [
    "build_qsgw_sigma_xc",
    "check_on_shell_reads",
    "extract_sigma_diag_replicated",
    "static_sigma_diag_to_host",
    "interp_along_omega",
    "interp_sigma_diag_along_omega",
    "sigma_diag_at_omega_slots",
    "omega_coverage",
    "plot_qp_energy_comparison",
    "remove_managed",
    "sigma_grid_edge_ambiguity",
    "sigma_eval_omega",
    "write_qsgw_sigma_cube",
]
