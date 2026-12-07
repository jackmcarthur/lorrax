"""The Coulomb refinement stage of the centroid selection (``kmeans_cli --refine coulomb``).

The physics, in order (B_DESIGN sections 1-8; the paper's Eqs. 3-8):

1. the wavefunction file must be usable: the full uniform k grid (:func:`grid_kpoints`), one occupied band count
   at every k (:func:`occupied_count`), the charge channel (:func:`require_charge_channel`);
2. ``v_q(G)``: the bare Coulomb kernel of the GW run, slab truncation included, from the production V_q builder
   with the deck's Coulomb keys (:func:`coulomb_table`); a key the refinement cannot honour refuses by name;
3. one q per star with its multiplicity, from the operations the symmetry service certifies for the GW q-grid
   reduction of the selection (:func:`q_stars`);
4. Coulomb-coloured probes ``sum_p |xi_p(G)|^2 = v_q(G)`` (``refine_probes.draw_probes``), projected on the pair
   densities of the band windows (``refine_probes.project_probes``);
5. L-BFGS descent of ``J = 1/2 (J_v + J_x)`` over the reduced orbit variables, every trial on the fine invariant
   lattice (``refine_descent.refine_points`` with ``refine_objective.value_and_grad``);
6. the closure verdict of the RESULT under the wavefunction's operations, by the service, before anything is written.

Host side (L1): no ``jax.sharding`` here; the mesh programs are ``refine_objective`` and ``refine_probes``.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

_VHEAD_CACHE: dict = {}         # bounded (max 2 entries) cache of q0_average bare head scalar

N_DETERMINISTIC_PROBES = 1      # the largest v_q(G) (the head at q = 0) carried exactly; B_DESIGN section 9
STOP_RULE = (5, 0.03)           # (iterates, relative decrease of J): speed campaign's default, notes/O.md line 1
RIDGE_REL = 1e-9                # lambda_q = RIDGE_REL tr(G_q) / N; inherited, tuned by nothing (B_DESIGN 9, 12)
OCC_TOL = 1e-6                  # an occupation within this of 0 or 1 is filled or empty, as GW's insulator test
TAU_DENOMINATOR = 48            # largest denominator a fractional translation is snapped to (exact fractions)
TAU_SNAP_TOL = 1e-6             # ... when it is this close: the space-group finder's own tolerance
DEVICE_FRACTION = 0.85          # share of a card the memory estimate may fill
DESCENT_OVERHEAD = 1.3          # NiO, 4224 points: 36.4 GB measured over 29 GB of the arrays below (one case)
#: ``n_centroids auto`` with the refinement: the set grows while the residual J_v the refinement reaches exceeds
#: ``GROW_SLACK`` times the J_v of the tolerance, at most ``GROW_ROUNDS`` times, each by the ratio of the
#: phase-space floors at the two residuals, kept between ``GROW_STEP``.  The map J_v(eps) held on every class
#: measured, also where the count did not (cells with deep kept shells: HfO2, LaAlO3, CsAu, MoS2, 1.05 to 1.74
#: times short at 5 meV), and the refinement's J_v is the exact one (exact / refined J_v 1.01 to 1.16 on seven sets,
#: Si on 3x3x3 and the MoS2 slab among them).  The check costs one evaluation, a growth round one selection and
#: refinement.  The floor ratio understates the step for hard shells (HfO2 with 4f: 1.18, 1.10, 1.10 per round, still
#: 8.5 meV after three), hence at least 1.15 per round and five rounds.
GROW_SLACK, GROW_ROUNDS, GROW_STEP = 1.15, 5, (1.15, 1.60)


def _refuse(name: str, got: str, want: str, why: str, fix: str):
    raise ValueError(f"GATE {name}: got: {got}; want: {want}; why: {why}; fix: {fix}")


def grid_kpoints(kpts_stored, kgrid, shift) -> np.ndarray:
    """The exact nodes ``(i + shift) / kgrid`` of the uniform grid that the stored k list is, in the stored order.

    ``kpts_stored (n_k, 3)`` crystal coordinates as the file has them (often rounded to nine digits); ``kgrid (3,)``
    ints; ``shift (3,)`` in grid steps.  Returns ``(n_k, 3) float64``.  A stored k is IDENTIFIED with its nearest
    node, in the same reciprocal-lattice image as stored (the wavefunction loader pairs every k with its own G list,
    so wrapping k into [0, 1) here would shift its Miller indices); the list is accepted iff that map, taken modulo
    the grid, is a bijection onto the whole grid (an integer test).  With exact nodes
    ``k + q - k[kq]`` is an exact integer vector, which the probe projection and the Fourier series of the probe
    couplings need.  Refuses ``GATE refine_wfn_kgrid`` otherwise.
    """
    k = np.asarray(kpts_stored, dtype=np.float64).reshape(-1, 3)
    n = np.asarray(kgrid, dtype=np.int64)
    s = np.asarray(shift, dtype=np.float64)
    node = np.rint(k * n - s).astype(np.int64)          # NOT wrapped: the loader pairs each k with its own G list
    idx = node % n
    keys, counts = np.unique(np.ravel_multi_index(tuple(idx.T), tuple(n)), return_counts=True)
    if len(k) != int(n.prod()) or keys.size != len(k):
        twice = np.unravel_index(keys[counts > 1][:1], tuple(n)) if np.any(counts > 1) else None
        got = (f"{len(k)} k-points on {keys.size} distinct nodes"
               + (f" (node {[int(v[0]) for v in twice]} is stored more than once)" if twice else ""))
        _refuse("refine_wfn_kgrid", got, f"each of the {int(n.prod())} nodes of the {n.tolist()} grid with shift "
                f"{s.tolist()} exactly once", "pair densities couple k to k + q, and both must be nodes of one "
                "uniform grid", "write the wavefunctions on the full uniform grid, or use --refine none")
    return (node + s) / n


def occupied_count(occupations) -> int:
    """Number of occupied bands, the same at every k: the projector ``D`` of the exchange term ``J_x``.

    ``occupations (..., n_k, n_band)`` as the file stores them.  Refuses ``GATE refine_occupations`` unless every
    entry is within ``OCC_TOL`` of 0 or 1 (GW's insulator test) and every k (and spin) fills the same lowest bands:
    with smeared or k-dependent filling ``D`` is not a projector on a band window and ``J_x`` as defined is not the
    exchange residual.
    """
    occ = np.asarray(occupations, dtype=np.float64)
    occ = occ.reshape(-1, occ.shape[-1])
    count = int(round(float(occ[0].sum())))
    want = np.arange(occ.shape[-1]) < count
    bad = np.flatnonzero(np.any(np.abs(occ - want[None, :]) > OCC_TOL, axis=1))
    if bad.size:
        _refuse("refine_occupations", f"k-point {int(bad[0])} with occupations {occ[bad[0]].tolist()}",
                f"the lowest {count} bands filled (occupations within {OCC_TOL:g} of 1 and 0) at every k, as at the first",
                "J_x is the exchange residual of an occupied band window", "use --refine none for a metal or a "
                "smeared calculation")
    return count


def exact_translations(tau) -> np.ndarray:
    """``tau (n_sym, 3)`` with every component within ``TAU_SNAP_TOL`` of a fraction of denominator at most
    ``TAU_DENOMINATOR`` replaced by that fraction (others unchanged).

    The space-group finder accepts translations to 1e-6, the point lattice needs them to a hundredth of a step
    (2e-8 at 484000 points): a screw axis read as 1/2 + 5e-8 would otherwise refuse the lattice.
    """
    from fractions import Fraction
    t = np.asarray(tau, dtype=np.float64).copy()
    for idx in np.ndindex(t.shape):
        frac = Fraction(float(t[idx])).limit_denominator(TAU_DENOMINATOR)
        if abs(float(frac) - float(t[idx])) <= TAU_SNAP_TOL:
            t[idx] = float(frac)
    return t


def require_charge_channel(density_mode: str) -> None:
    """Refuse ``GATE refine_density_mode`` for the transverse (current) set: the objective is the Coulomb energy of
    the fit residual of CHARGE pair densities."""
    if density_mode != "scalar":
        _refuse("refine_density_mode", f"--density-mode {density_mode}", "--density-mode scalar",
                "the Coulomb objective is defined for charge pair densities; the transverse set has another kernel",
                "use --refine none for the transverse set")


def coulomb_table(deck, wfn, qpts, miller) -> np.ndarray:
    """``v_q(G)`` of the GW run at the crystal ``q + G``: ``(n_q, n_g) float64``, Ry / Omega (bohr^-3 Ry).

    ``deck``: the GW deck (``gw.gw_config.read_lorrax_input``); ``wfn``: the loader (``blat``, ``bvec``,
    ``cell_volume``, ``ecutwfc``, ``kgrid``); ``qpts (n_q, 3)`` crystal; ``miller (n_g, 3)`` int signed.

    The table is the production one: ``gw.compute_vcoul.compute_v_q_per_G`` (the ``vcoul`` service's
    ``v_qG_table`` for the deck's ``sys_dim``: 3 bulk ``8 pi / |q+G|^2``, 2 the Ismail-Beigi slab
    ``8 pi / |q+G|^2 [1 - exp(-z_c |q+G|_xy) cos(z_c (q+G)_z)]``, ``z_c = pi / b3_z``), masked at
    ``bare_coulomb_cutoff`` (``ecutwfc`` when unset), with the mini-BZ head-slot value of
    ``gw.v_q_g_flat.v_head_fn_in_V`` at every q != 0 (``mc_average_vcoul_body``, 3D only), exactly as
    ``compute_all_V_q_g_flat`` builds it.  The one slot that table leaves at zero, ``q + G = 0``, is a separate
    rank-1 term in GW with the bare head ``vhead`` (deck) or the kernel's own q -> 0 cell average
    (``q0_average``: Sobol + optional analytic sphere in 3D, the exact Wigner-Seitz polygon on a slab); it is
    given that value / Omega here, so the head pair densities weigh in J as they do in Sigma_x; with
    ``head_correction = off`` (no Gamma contribution in the run) it stays zero, as in the run.

    Refuses ``GATE refine_coulomb_settings`` for a deck setting this kernel does not reproduce: no deck,
    ``sys_dim`` other than 2 or 3, ``use_bgw_vcoul``, ``mc_average_placement`` other than ``off``,
    ``bgw_metal_q0_treatment`` other than ``exact``.  A global factor of the kernel cancels in J; its shape
    does not.
    """
    if deck is None:
        _refuse("refine_coulomb_settings", "no GW deck (-i)", "the deck the GW run will read",
                "J weighs the fit residual by the Coulomb kernel of that run (sys_dim, bare_coulomb_cutoff, "
                "mc_average_vcoul_body, vhead), which only the deck names", "pass -i <deck>, or use --refine none")
    sys_dim = deck.get("sys_dim")
    unsupported = [f"{key} = {deck.get(key)}" for key, want in (
        ("use_bgw_vcoul", False), ("mc_average_placement", "off"), ("bgw_metal_q0_treatment", "exact"))
        if str(deck.get(key, want)).strip().lower() != str(want).lower()]
    if sys_dim is None or int(sys_dim) not in (2, 3) or unsupported:
        got = (f"sys_dim = {sys_dim}" if sys_dim is None or int(sys_dim) not in (2, 3)
               else ", ".join(unsupported))
        _refuse("refine_coulomb_settings", got, "sys_dim 2 or 3, use_bgw_vcoul = false, mc_average_placement = off, "
                "bgw_metal_q0_treatment = exact", "the refinement weighs by the kernel GW builds itself; a kernel "
                "read from a BerkeleyGW file or moved onto the W head channel is not that kernel",
                "use --refine none for this deck")
    sys_dim = int(sys_dim)
    from gw.compute_vcoul import compute_v_q_per_G
    from gw.v_q_g_flat import v_head_fn_in_V
    from vcoul import CoulombGeometry, get_kernel

    try:
        return _coulomb_values(deck, wfn, qpts, miller, int(sys_dim), compute_v_q_per_G, v_head_fn_in_V,
                               CoulombGeometry, get_kernel)
    except ValueError as err:
        if str(err).startswith("GATE "):
            raise
        _refuse("refine_coulomb_settings", f"the Coulomb service refused this deck and cell: {err}",
                "a kernel the service builds for this cell", "J weighs by the kernel GW builds",
                "fix the deck or cell as the message says, or use --refine none")


def _coulomb_values(deck, wfn, qpts, miller, sys_dim, compute_v_q_per_G, v_head_fn_in_V, CoulombGeometry,
                    get_kernel):
    """The body of :func:`coulomb_table` once the deck is accepted (same arguments; v in Ry / Omega)."""
    from gw.head_correction import resolve_head_override
    geometry = CoulombGeometry.from_wfn(wfn)
    kgrid = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
    cutoff = deck.get("bare_coulomb_cutoff")
    cutoff = float(wfn.ecutwfc) if cutoff is None else float(cutoff)
    qpts = np.asarray(qpts, dtype=np.float64).reshape(-1, 3)
    miller = np.asarray(miller, dtype=np.int32).reshape(-1, 3)
    head_fn = v_head_fn_in_V(mc_average_vcoul_body=bool(deck.get("mc_average_vcoul_body", True)),
                             sys_dim=sys_dim, kgrid=kgrid, bvec=geometry.bvec, cell_volume=geometry.cell_volume)
    v = compute_v_q_per_G(qpts, np.broadcast_to(miller.T[None], (len(qpts), 3, len(miller))),
                          bvec=geometry.bvec, cell_volume=geometry.cell_volume, sys_dim=sys_dim,
                          vcoul_cutoff_ry=cutoff, v_head_fn=head_fn)
    v = np.array(np.real(v), dtype=np.float64)
    zero = np.all(np.abs(qpts[:, None, :] + miller[None, :, :]) < 1e-12, axis=-1)          # q + G = 0 slots
    # GW's head policy (gw_config._input_head): head_correction = off, or the legacy do_G0 = false (GW maps it to
    # off, or refuses a deck that also names head_correction = full), leaves the q + G = 0 slot out of the run
    head_on = (str(deck.get("head_correction", "full")).strip().lower() != "off"
               and bool(deck.get("do_G0", True)))
    if np.any(zero) and head_on:
        override = resolve_head_override(deck, 0.0)        # GW's rule: vhead counts only beside whead_0freq
        vhead = None if override is None else override.vc0
        if vhead is None:
            analytic_sphere = bool(deck.get("head_minibz_average", False))
            bvec_bytes = np.ascontiguousarray(geometry.bvec, dtype=np.float64).tobytes()
            vhead_key = (int(sys_dim), bvec_bytes, float(geometry.cell_volume), kgrid, analytic_sphere)
            vhead = _VHEAD_CACHE.get(vhead_key)
            if vhead is None:
                raw = get_kernel(sys_dim).q0_average(
                    geometry, kgrid, epshead=1.0,
                    **({"analytic_sphere": True} if analytic_sphere else {}))[0]
                vhead = float(np.real(complex(raw)))
                if len(_VHEAD_CACHE) >= 2:
                    _VHEAD_CACHE.clear()
                _VHEAD_CACHE[vhead_key] = vhead
        v[zero] = float(np.real(complex(vhead))) / geometry.cell_volume
    return v


def q_stars(sym, rows, fft_grid):
    """One q per star and its multiplicity, from the operations the service certifies for the GW q-grid reduction.

    ``sym``: the loader's ``SymMaps`` (``sym_matrices``, ``translations`` = BGW ``tnp``, ``irr_idx_q``,
    ``sym_idx_q``, ``q_irr_full_idx``); ``rows (N, 3)`` the selection on ``fft_grid``.  Returns
    ``(qs (n_star,) int, weights (n_star,) float64, use_ibz bool)``: rows of the full q grid (the full-k row
    order of ``sym``) and star sizes.  ``symmetry_maps.resolve_qgrid_symmetry`` is the call GW makes for its
    own q wedge on this set (``gw.qgrid_symmetry.resolve_qgrid_symmetry_tables``): when it accepts the IBZ,
    J summed over one q per star with multiplicities equals J over the full grid on a closed set; otherwise
    every q is evaluated (correct, n_q / n_star times the cost).  No tolerance is set here.
    """
    from gw.qgrid_symmetry import resolve_qgrid_symmetry_tables
    res = resolve_qgrid_symmetry_tables(sym=sym, centroid_indices=np.asarray(rows, dtype=np.int32),
                                        lattice=fft_grid, context="Coulomb refinement q stars")
    n_q = len(np.asarray(sym.irr_idx_q))
    if not res.use_ibz:
        return np.arange(n_q), np.ones(n_q), False
    reps = np.asarray(sym.q_irr_full_idx, dtype=np.int64)
    parent = np.asarray(sym.irr_idx_q, dtype=np.int64)                  # (n_q,) star of every full-grid q
    weights = np.array([np.count_nonzero(parent == parent[r]) for r in reps], dtype=np.float64)
    if weights.sum() != n_q:
        raise AssertionError(f"q stars do not partition the grid: sizes {weights.tolist()} for {n_q} q")
    return reps, weights, True


def _pair_q_table(kpts, kgrid, shift):
    """``kq (n_k, n_k) int32``: row ``j`` of the full q grid (``q_j = node_j - shift``), column k: index of
    ``k + q_j``; and ``qpts (n_k, 3)`` crystal.  Integer arithmetic on the grid nodes."""
    n = np.asarray(kgrid, dtype=np.int64)
    node = np.rint(np.asarray(kpts) * n - np.asarray(shift, dtype=np.float64)).astype(np.int64) % n
    flat = np.ravel_multi_index(tuple(node.T), tuple(n))
    where = np.empty(int(n.prod()), dtype=np.int64)
    where[flat] = np.arange(len(flat))
    kq = np.stack([where[np.ravel_multi_index(tuple(((node + node[j]) % n).T), tuple(n))]
                   for j in range(len(node))]).astype(np.int32)
    return kq, node / n


def _probe_sphere(fft_grid):
    """Signed Miller indices of every FFT-box cell, ``(n_rtot, 3) int32`` (fftfreq convention)."""
    axes = [np.fft.fftfreq(int(m), 1.0 / int(m)).astype(np.int32) for m in fft_grid]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)


def grow_to_tolerance(args, rule, densities, wfn, sym, receipt, n_written, row, *, place, refine):
    """``n_centroids auto`` with the refinement: grow the set while the refinement's J_v exceeds ``GROW_SLACK``
    times the tolerance's J_v (``rule.residual``), bulk and slab alike (a MoS2 monolayer kept at 3.2 times its target
    residual gave 8.3 meV).  Each round places the density start at ``N`` times the ratio
    of the phase-space floors at the two residuals (kept within ``GROW_STEP``) and refines it: ``place(n)`` returns
    ``(start, n)`` and ``start`` goes to ``refine`` as it is, one set of rows or the rows of several seeds of which
    ``refine`` keeps the lowest J (so a round ranks its seeds as the first placement did).  Returns the last
    refined namespace (``rows``, ``lattice``, ``receipt``, with ``grown_from`` and ``rounds`` in the receipt), or
    ``None`` when the first set already meets the tolerance."""
    from .count_rule import phase_space_floor
    target = float(rule.residual)
    j_v = float(receipt.get("j_v_end", 0.0))
    if not densities or j_v <= GROW_SLACK * target:
        row("count check", f"J_v {j_v:.2e} after the refinement; {target:.2e} needed for "
                           f"{rule.tolerance_mev:g} meV: kept")
        return None
    n0, n_now, best, rounds = int(n_written), int(n_written), None, 0
    while j_v > GROW_SLACK * target and rounds < GROW_ROUNDS:
        floors = phase_space_floor(densities["left"], densities["right"], float(wfn.cell_volume),
                                   left_bands=rule.L, right_bands=rule.B, n_atoms=rule.n_atoms,
                                   residuals=[target, j_v]).floors
        step = min(max(floors[0] / max(floors[1], 1.0), GROW_STEP[0]), GROW_STEP[1])
        n_new = int(np.ceil(n_now * step))
        row("count check", f"J_v {j_v:.2e} after the refinement; {target:.2e} needed for "
                           f"{rule.tolerance_mev:g} meV: {n_now} -> {n_new} points")
        rows_in, _ = place(n_new)
        best = refine(rows_in)
        rounds += 1
        n_now = int(np.asarray(best.rows).shape[0])
        j_v = float(best.receipt.get("j_v_end", 0.0))
    best.receipt.update(grown_from=n0, rounds=rounds)
    row("count check", f"J_v {j_v:.2e} at {n_now} points after {rounds} growth round"
                       f"{'s' if rounds > 1 else ''}"
                       + ("" if j_v <= GROW_SLACK * target else "; still above the tolerance's J_v"))
    return best


def device_bytes_estimate(*, n_k: int, n_band: int, n_s: int, n_g: int, n_points: int, n_q: int,
                          n_probes: int, n_left: int, n_right: int, n_dev: int,
                          limit_bytes: float | None = None) -> float:
    """Estimated peak bytes per card of the refinement (complex128 arrays; an estimate, not a bound).

    Descent: three Gram stacks ``3 n_k (n_s N)^2``, psi(G) of the window hull ``n_k n_band n_s n_G``,
    the wavefunctions at the points and their adjoint ``2 n_k n_band n_s N``, the couplings ``n_q P n_k L B``
    times ``DESCENT_OVERHEAD``.  Projection: psi(G), the couplings and the block budgets of ``refine_probes``.
    When ``limit_bytes`` is given (live ``refine_policy``), accounts for the kernels' actual multi-GPU
    k/q sharding (``shard_mode='k'`` when replicated ``psi`` exceeds 15% of HBM), ``stream_k='auto'``
    (streaming Grams instead of holding ``3 n_k (n_s N)^2`` when over 25% of HBM), and adaptive probe
    block budgets.  The larger of the two.
    """
    from .refine_probes import _BATCH_BYTES, _BLOCK_BYTES
    c16 = 16.0
    nd = max(int(n_dev), 1)
    psi_full = n_k * n_band * n_s * n_g * c16
    if limit_bytes is None:
        couplings = n_q * n_probes * n_k * n_left * n_right * c16 / (nd if n_q % nd == 0 else 1)
        descent = (3 * n_k * (n_s * n_points) ** 2 * c16 + psi_full
                   + 2 * n_k * n_band * n_s * n_points * c16 + couplings)
        projection = psi_full + couplings + 1.5 * (_BLOCK_BYTES + _BATCH_BYTES)
        return max(DESCENT_OVERHEAD * descent, projection)

    lim = float(limit_bytes)
    nk_loc = -(-int(n_k) // nd)
    nq_loc = -(-int(n_q) // nd)
    psi_dev = (nk_loc * n_band * n_s * n_g * c16) if (nd > 1 and psi_full > 0.15 * lim) else psi_full
    couplings = nq_loc * n_probes * n_k * n_left * n_right * c16
    grams_full = 3 * n_k * (n_s * n_points) ** 2 * c16
    # stream_k='auto' activates above 25% HBM, leaving only per-q Cholesky + adjoint (4 nq_loc N^2).
    grams_dev = (4 * nq_loc * (n_points ** 2) * c16) if grams_full > 0.25 * lim else grams_full
    descent = grams_dev + psi_dev + 2 * n_k * n_band * n_s * n_points * c16 + couplings
    blk_b = min(float(_BLOCK_BYTES), 0.15 * lim)
    bat_b = min(float(_BATCH_BYTES), 0.14 * lim)
    projection = psi_dev + couplings + 1.25 * (blk_b + bat_b)
    return max(DESCENT_OVERHEAD * descent, projection)


def _device_limit(deck):
    """Bytes of one card: the deck's ``memory_per_device_gb`` when set, else the device's own limit, else None."""
    gb = float((deck or {}).get("memory_per_device_gb", 0.0) or 0.0)
    if gb > 0:
        return gb * 1e9
    try:
        import jax
        stats = jax.devices()[0].memory_stats() or {}
        return float(stats["bytes_limit"]) if "bytes_limit" in stats else None
    except Exception:                                                  # CPU or no stats: no check
        return None


def is_bispinor(deck) -> bool:
    """The deck runs the four-current (bispinor) GW, whose every centroid set GW reads as FFT-box cells."""
    value = (deck or {}).get("bispinor", False)
    return value is True or str(value).strip().lower() in ("true", "1", "yes", ".true.")


def refine_policy(args, wfn, deck, windows, fft_grid, group, n_points, mesh, *, strict: bool):
    """Whether the refinement runs: ``(True, None)``, or ``(False, reason)`` for ``--refine auto``.

    ``strict`` (``--refine coulomb``): a failed condition refuses by name instead.  The conditions, all decided
    before the selection is spent: the charge channel; a GW input file that is not bispinor; the static refusals
    of :func:`preflight` (options, occupations, the deck's Coulomb settings); the full uniform k grid; a point
    lattice the group maps onto itself; and :func:`device_bytes_estimate` for ``n_points`` within
    ``DEVICE_FRACTION`` of a card.  ``windows`` as :func:`refine_selection`; ``group = (Rinv, tau)`` or ``(None,
    None)``.
    """
    from common.gvec_fft_box import refuse_residue_overflow
    from symmetry_maps import fine_lattice

    def skip(gate, got, want, why, fix):
        if strict:
            _refuse(gate, got, want, why, fix)
        return False, got

    if args.density_mode != "scalar":
        if strict:
            require_charge_channel(args.density_mode)
        return False, "the current channel is not refined"
    if deck is None and not strict:
        return False, "no GW input file (-i): J weighs by its Coulomb kernel"
    if is_bispinor(deck):
        return skip("refine_bispinor", "a bispinor input file (bispinor = true)", "a scalar or spinor input file",
                    "GW reads every centroid set of a bispinor deck as FFT-box cells",
                    "use --refine none for this deck")
    try:
        preflight(args, wfn, deck, windows)
        kgrid = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
        shift = np.asarray(wfn.shift, dtype=np.float64).reshape(-1)[:3]
        grid_kpoints(wfn.kvecs(k="full_bz"), kgrid, shift)
        Rinv, tau = group
        if Rinv is None:
            Rinv, tau = np.eye(3, dtype=np.int64)[None], np.zeros((1, 3))
        refuse_residue_overflow(fft_grid, fine_lattice(fft_grid, Rinv, exact_translations(tau)),
                                "kmeans_cli --refine coulomb")
    except ValueError as err:
        text = str(err)
        if strict or not text.startswith("GATE "):
            raise
        return False, text[len("GATE "):].split("; want:")[0][:160]
    limit = _device_limit(deck)
    if limit:
        (l0, l1), (r0, r1) = windows
        n_k = int(np.asarray(wfn.kvecs(k="full_bz")).shape[0])
        est = device_bytes_estimate(
            n_k=n_k, n_band=max(l1, r1) - min(l0, r0), n_s=int(wfn.nspinor), n_g=int(wfn.ngkmax),
            n_points=int(n_points), n_q=n_k, n_probes=int(args.refine_probes), n_left=l1 - l0, n_right=r1 - r0,
            n_dev=int(mesh.devices.size), limit_bytes=limit)
        if est > DEVICE_FRACTION * limit:
            return skip("refine_memory", f"about {est / 1e9:.0f} GB per card for {int(n_points)} points on {n_k} k "
                        f"({limit / 1e9:.0f} GB available)", f"at most {DEVICE_FRACTION:.0%} of a card",
                        "the Gram stacks grow as N^2 n_k and every card holds them",
                        "fewer points, or select on a coarser k grid of the same cell (the positions serve the "
                        "dense grid), or --refine none")
    return True, None


def preflight(args, wfn, deck, windows) -> None:
    """The refusals of ``--refine coulomb`` that need no selection; ``kmeans_cli`` runs them before k-means.

    ``windows`` as :func:`refine_selection`.  Refuses ``refine_options``, ``refine_density_mode``,
    ``refine_occupations``, ``refine_coulomb_settings`` (the deck, and the Coulomb service on this cell: the
    kernel is built once at q = 0, G = 0, the slot that also exercises the head).
    """
    if int(args.refine_probes) < 2 or int(args.refine_iterations) < 1:
        _refuse("refine_options", f"--refine-probes {args.refine_probes}, --refine-iterations {args.refine_iterations}",
                "probes >= 2 (one deterministic plus at least one random) and iterations >= 1",
                "the probe estimate needs a random probe and the descent an iterate", "raise the value")
    require_charge_channel(args.density_mode)
    n_occ = occupied_count(wfn.occs)
    (l0, l1), (r0, r1) = windows
    h0, h1 = min(l0, r0), max(l1, r1)
    if not h0 <= n_occ <= h1:
        _refuse("refine_occupations", f"{n_occ} occupied bands", f"an occupied count inside the band hull "
                f"[{h0}, {h1}) of the windows", "J_x projects the right window on the occupied bands",
                "widen --fit-window to the occupied bands, or use --refine none")
    coulomb_table(deck, wfn, np.zeros((1, 3)), np.zeros((1, 3), dtype=np.int32))


@dataclass
class RefineContext:
    """Shared host tables, wavefunction reader, and per-q-set probe cache across starts and growth rounds."""
    Rinv: np.ndarray
    tau: np.ndarray
    kpts: np.ndarray
    k_node_dev: float
    left_rel: tuple[int, int]
    right_rel: tuple[int, int]
    n_occ_rel: int
    psi: np.ndarray | None
    read_psi_G: object
    miller: np.ndarray
    live: np.ndarray
    kq_all: np.ndarray
    q_all: np.ndarray
    probe_miller_all: np.ndarray
    avec: np.ndarray
    sym_group: tuple | None
    energies: np.ndarray | None
    k_hint: tuple | None
    fine: tuple[int, int, int]
    by_q_key: dict = field(default_factory=dict)

    def release(self) -> None:
        """Drop cached problem couplings and host wavefunction references."""
        self.by_q_key.clear()
        self.psi = None
        self.read_psi_G = None


def prepare_refine_context(args, wfn, sym, fft_grid, *, group, windows, deck, mesh, log) -> RefineContext:
    """Build a reusable :class:`RefineContext` shared across all ``n_starts`` and ``grow_to_tolerance`` rounds.

    Loads ``psi(G)`` once with a stable ``read_psi_G`` function identity so every 1-slot cache in
    ``refine_objective`` and ``refine_probes`` hits across repeated :func:`refine_selection` calls.
    """
    from common.gvec_fft_box import box_cells_to_miller, refuse_nyquist_slots, refuse_residue_overflow
    from symmetry_maps import fine_lattice

    preflight(args, wfn, deck, windows)
    Rinv, tau = group
    if Rinv is None:
        Rinv, tau = np.eye(3, dtype=np.int64)[None], np.zeros((1, 3))
    else:
        Rinv = np.asarray(Rinv, dtype=np.int64)
    tau = exact_translations(tau)
    kgrid = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
    shift = np.asarray(wfn.shift, dtype=np.float64).reshape(-1)[:3]
    kvecs_full = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
    kpts = grid_kpoints(kvecs_full, kgrid, shift)
    k_node_dev = float(np.max(np.abs(kvecs_full - kpts)))
    n_occ = occupied_count(wfn.occs)
    (l0, l1), (r0, r1) = windows
    h0, h1 = min(l0, r0), max(l1, r1)

    # psi(G) of the window hull for every full-zone k, host-resident once (read behind io_callback)
    psi = np.asarray(wfn.load_process_local(bands=(h0, h1), k="full_bz"))         # (n_k, n_band, n_s, n_G)

    def _read_psi_k(k):
        return psi[int(k)]

    cells = np.asarray(wfn.box_index(k="full_bz"))
    refuse_nyquist_slots(cells, fft_grid, "kmeans_cli --refine coulomb")
    miller, live = box_cells_to_miller(cells, fft_grid)

    kq_all, q_all = _pair_q_table(kpts, kgrid, shift)
    probe_miller_all = _probe_sphere(fft_grid)
    avec = np.asarray(wfn.avec, dtype=np.float64) * float(wfn.alat)                  # bohr, rows = a_i
    sym_group = None
    if len(Rinv) > 1:
        R_mat = np.rint(np.linalg.inv(np.asarray(Rinv, dtype=np.float64))).astype(np.int64)
        sym_group = (R_mat, np.asarray(Rinv, dtype=np.int64), np.asarray(tau, dtype=np.float64), avec)
    energies = None
    wfn_el = getattr(wfn, "energies", None)
    if wfn_el is not None:
        el_np = np.asarray(wfn_el, dtype=np.float64)
        irr_k = np.asarray(sym.irr_idx_k, dtype=np.int64)
        if el_np.ndim == 3 and el_np.shape[0] >= 1 and el_np.shape[2] >= h1:
            energies = np.ascontiguousarray(el_np[0, irr_k, h0:h1])
    irr_idx_k = getattr(sym, "irr_idx_k", None)
    sym_idx_k = getattr(sym, "sym_idx_k", None)
    k_hint = (
        (np.asarray(irr_idx_k, dtype=np.int32), np.asarray(sym_idx_k, dtype=np.int32))
        if irr_idx_k is not None and sym_idx_k is not None
        else None
    )
    fine = fine_lattice(fft_grid, Rinv, tau)
    refuse_residue_overflow(fft_grid, fine, "kmeans_cli --refine coulomb")              # int32 phase residues
    return RefineContext(
        Rinv=Rinv, tau=tau, kpts=kpts, k_node_dev=k_node_dev,
        left_rel=(l0 - h0, l1 - h0), right_rel=(r0 - h0, r1 - h0), n_occ_rel=n_occ - h0,
        psi=psi, read_psi_G=_read_psi_k, miller=miller, live=live,
        kq_all=kq_all, q_all=q_all, probe_miller_all=probe_miller_all,
        avec=avec, sym_group=sym_group, energies=energies, k_hint=k_hint, fine=fine,
    )


#: ``--band-weight GAMMA`` (experimental, 0 = off).  The exchange error of a band is first order in its fit residual
#: times its own exchange integral, and J weighs every pair density alike, so compact semicore bands end with the
#: largest errors (CsAu at 5 meV asked: Au 5p 23 meV where the valence bands have 2.8 meV).  With GAMMA > 0 the descent
#: runs on wavefunctions scaled band by band, which weighs the pair density of bands m, n by ``(s_m s_n)^2``.  Bands are
#: grouped by gaps that hold at every k; a group of left-window bands below the valence group gets
#: ``s = (T_g / T_val)^(GAMMA / 4)``, ``T`` the group's mean kinetic energy (compactness: exchange integrals scale as
#: the inverse radius, the square root of T), so a pair density inside one shell weighs ``(T_g / T_val)^GAMMA``
#: times more.  The receipt's J_v and J_x, which the count check reads, stay those of the unweighted problem.
BAND_GAP_RY = 0.5 / 13.605693


def band_scale(ctx: RefineContext, gamma: float):
    """Scale factors of ``--band-weight`` for the hull bands of ``ctx``: ``(scale (n_band,) float64, lines)``.

    ``scale`` is 1 everywhere when ``gamma <= 0``, the file has no energies, or no gap separates a group from the
    valence group inside the left window.  ``lines`` say what was done, one per group that is scaled.  The factors
    are rounded to six digits so that every process scales by the same numbers.
    """
    n_k, n_band = int(ctx.psi.shape[0]), int(ctx.psi.shape[1])
    scale = np.ones(n_band)
    if gamma <= 0.0:
        return scale, []
    if ctx.energies is None:
        return scale, ["no band energies in the file: unit weights"]
    l0, l1 = (int(v) for v in ctx.left_rel)
    top = min(int(ctx.n_occ_rel), l1) - 1                               # highest occupied band of the left window
    e = np.asarray(ctx.energies, dtype=np.float64)[:, :n_band]         # (n_k, n_band) Ry
    lo, hi = e.min(axis=0), e.max(axis=0)
    cuts = [l0] + [b + 1 for b in range(l0, top) if lo[b + 1] - hi[b] > BAND_GAP_RY] + [top + 1]
    groups = [(cuts[i], cuts[i + 1]) for i in range(len(cuts) - 1)]
    if top <= l0 or len(groups) < 2:
        return scale, ["one group of occupied left-window bands (no gap below the valence bands): unit weights"]
    bvec = 2.0 * np.pi * np.linalg.inv(np.asarray(ctx.avec, dtype=np.float64)).T       # rows b_i, bohr^-1
    kin = np.zeros(top + 1 - l0)
    for k in range(n_k):
        g = (np.asarray(ctx.kpts[k], dtype=np.float64)[None, :] + ctx.miller[k]) @ bvec
        g2 = np.where(ctx.live[k], np.einsum("ga,ga->g", g, g), 0.0)                   # (n_G,)
        kin += 0.5 * (np.sum(np.abs(ctx.psi[k, l0:top + 1]) ** 2, axis=1) @ g2)       # Ha per band
    kin /= n_k
    a_val, b_val = groups[-1]
    t_val = float(np.mean(kin[a_val - l0:b_val - l0]))
    lines = []
    for a, b in groups[:-1]:
        t_g = float(np.mean(kin[a - l0:b - l0]))
        if t_g <= t_val:
            continue
        f = float(f"{(t_g / t_val) ** (gamma / 4.0):.6g}")
        scale[a:b] = f
        lines.append(f"bands {a + 1}-{b} (hull): T {t_g:.2f} Ha against {t_val:.2f} Ha of the valence group; "
                     f"s = {f:g}, pair weight in the shell {f ** 4:.3g}")
    return scale, lines or ["no group more compact than the valence group: unit weights"]


def weighted_context(ctx: RefineContext, scale) -> RefineContext:
    """A copy of ``ctx`` whose wavefunctions are scaled band by band (``scale (n_band,)``): the same windows, tables
    and lattice, its own probe cache and a second host copy of psi(G)."""
    from dataclasses import replace
    psi_w = ctx.psi * np.asarray(scale, dtype=np.float64)[None, :, None, None]

    def _read_psi_k(k):
        return psi_w[int(k)]

    return replace(ctx, psi=psi_w, read_psi_G=_read_psi_k, by_q_key={})


def _problem_of(ctx: RefineContext, args, wfn, sym, rows, fft_grid, deck, mesh):
    """``(qs, weights, use_ibz, n_g, problem, seconds of the projection)`` of ``ctx`` for the q set of ``rows``: one
    per star (service-certified operations) or all, v_q(G) of the GW run on the box sphere; projected once per q set
    and context."""
    import time

    from .refine_objective import RefineProblem
    from .refine_probes import draw_probes, project_probes

    n_probe = int(args.refine_probes)
    qs, weights, use_ibz = q_stars(sym, rows, fft_grid)
    q_key = (bool(use_ibz), tuple(int(x) for x in qs))
    cached = ctx.by_q_key.get(q_key)
    if cached is not None:
        qs, weights, use_ibz, n_g, problem, _ = cached
        return qs, weights, use_ibz, n_g, problem, 0.0
    v = coulomb_table(deck, wfn, ctx.q_all[qs], ctx.probe_miller_all)
    keep = np.any(v > 0.0, axis=0)
    probe_miller, v = ctx.probe_miller_all[keep], v[:, keep]
    n_g = int(len(probe_miller))
    xi = draw_probes(np.sqrt(v), n_random=n_probe - N_DETERMINISTIC_PROBES, n_det=N_DETERMINISTIC_PROBES,
                     seed=int(args.seed))
    extra = {"k_hint": ctx.k_hint} if "k_hint" in RefineProblem._fields else {}
    problem = RefineProblem(
        read_psi_G=ctx.read_psi_G, miller=ctx.miller, live=ctx.live, kpts=ctx.kpts, kq=ctx.kq_all[qs],
        couplings=None, q_weight=weights, left=ctx.left_rel, right=ctx.right_rel, n_occ=ctx.n_occ_rel,
        ridge_rel=RIDGE_REL, sym_group=ctx.sym_group, energies=ctx.energies, **extra)
    t_p0 = time.perf_counter()
    couplings = project_probes(problem, ctx.q_all[qs], probe_miller, xi, fft_grid=fft_grid, mesh=mesh)
    problem = problem._replace(couplings=couplings)
    t_probe = time.perf_counter() - t_p0
    ctx.by_q_key[q_key] = (qs, weights, use_ibz, n_g, problem, t_probe)
    return qs, weights, use_ibz, n_g, problem, t_probe


def refine_selection(args, wfn, sym, rows, fft_grid, *, group, windows, deck, mesh, log, accept_cap=False,
                     context: RefineContext | None = None, score_context: RefineContext | None = None):
    """``kmeans_cli --refine coulomb``: the orbit-closed selection moved downhill in J (module docstring).

    Parameters
    ----------
    args : the selector's namespace (``density_mode``, ``seed``, ``refine_iterations``, ``refine_probes``).
    wfn, sym : the loader and its ``SymMaps``.
    rows : ``(N, 3) int64`` the selection, closed under ``group``, on ``fft_grid``.
    group : ``(Rinv (n_sym, 3, 3) int, tau (n_sym, 3))`` the decorated atomic group of the selection
        (``u' = Rinv u + tau``), or ``(None, None)`` for a literal set (identity only).
    windows : ``((l0, l1), (r0, r1))`` 0-based half-open band windows (the selection's prune windows).
    deck : the GW deck (:func:`coulomb_table`).  mesh : the run's ``('x', 'y')`` mesh.  log : rank-0 logger.
    accept_cap : keep the last iterate when the iteration cap comes first (``--refine auto``).
    context : optional :class:`RefineContext` built by :func:`prepare_refine_context` to share wavefunctions,
        probe projections, and device caches across starts and growth rounds.
    score_context : with ``--band-weight``, the unweighted context while ``context`` holds the scaled
        wavefunctions: the descent runs on ``context``, and the receipt's ``j_v_end`` and ``j_x_end`` are one
        evaluation of the unweighted problem at the refined rows (``weighted`` keeps the descent's own three).

    Returns ``SimpleNamespace(rows (N, 3) int64, lattice (M1, M2, M3), receipt dict)``; ``rows`` keep the input
    order and N.  Refuses (B_DESIGN section 8): ``refine_density_mode``, ``refine_wfn_kgrid``,
    ``refine_occupations``, ``refine_coulomb_settings``, ``centroid_orbit_closure`` (input not closed under
    ``group``; or the result not closed under the wavefunction's operations when the input was),
    ``refine_point_count``, ``refine_not_converged``.
    """
    import time
    from types import SimpleNamespace

    from symmetry_maps import CLOSURE_TOL_DEFAULT, verify_centroid_orbit_closure

    from .refine_descent import refine_points
    from .refine_objective import value_and_grad

    t0 = time.perf_counter()
    ctx = (prepare_refine_context(args, wfn, sym, fft_grid, group=group, windows=windows, deck=deck, mesh=mesh, log=log)
           if context is None else context)
    Rinv, tau, fine = ctx.Rinv, ctx.tau, ctx.fine
    n_probe = int(args.refine_probes)

    qs, weights, use_ibz, n_g, problem, t_probe = _problem_of(ctx, args, wfn, sym, rows, fft_grid, deck, mesh)

    # descent on the fine invariant lattice, a multiple of the FFT box on every axis; every evaluation at lattice rows
    use_orbit_grad = len(Rinv) > 1
    last_eval: dict[bytes, tuple[float, float]] = {}

    def objective(trial, lattice):
        out = value_and_grad(problem, trial, lattice, mesh=mesh, orbit_grad=use_orbit_grad)
        key = np.ascontiguousarray(trial, dtype=np.int64).tobytes()
        if key in last_eval:
            last_eval.pop(key)
        elif len(last_eval) >= 32:
            last_eval.pop(next(iter(last_eval)))
        last_eval[key] = (float(out.j_v), float(out.j_x))
        return out.value, out.grad

    t_desc = time.perf_counter()
    res = refine_points(objective, rows, fft_grid, Rinv, tau, ctx.avec, fine_lattice=fine,
                        max_iters=int(args.refine_iterations), stop=STOP_RULE, accept_cap=accept_cap)
    t_desc = time.perf_counter() - t_desc
    # every rank ran the host descent on the replicated J and gradient: one set, or a refusal (32-byte digests)
    import hashlib
    from common.collectives import all_gather_processes
    every = all_gather_processes(np.frombuffer(hashlib.sha256(np.ascontiguousarray(
        res.rows, dtype=np.int64).tobytes()).digest(), dtype=np.uint8))
    if np.any(every != every[0]):
        _refuse("refine_rank_agreement", f"{len(np.unique(every, axis=0))} different refined sets on "
                f"{len(every)} processes", "the same rows on every process", "each process runs the host L-BFGS "
                "on the same replicated J and gradient; host arithmetic that differs between processes changes "
                "the path, and the file would depend on the rank that writes it",
                "rerun with the same threads per process; report it; --refine none writes the selection")

    # the verdict of the RESULT under the wavefunction's operations, by the service (A2's reader tolerance)
    n_tran = int(np.asarray(sym.sym_matrices).shape[0])
    verdict = [verify_centroid_orbit_closure(
        r / np.asarray(m, dtype=np.float64), np.asarray(sym.sym_matrices)[:n_tran],
        tnp=np.asarray(sym.translations)[:n_tran], tol=min(CLOSURE_TOL_DEFAULT, 0.25 / float(max(m))))
        for r, m in ((rows, fft_grid), (res.rows, res.lattice))]
    if verdict[0].closed and not verdict[1].closed:
        _refuse("centroid_orbit_closure", f"refined set: worst image residual {verdict[1].worst_residual:.3g} "
                f"(operation {verdict[1].worst_op})", f"closed under the {n_tran} operations of the wavefunction "
                "file, as the selection was", "degeneracies are exact only on closed sets",
                "this is a bug of the refinement: report it; --refine none writes the selection")
    hist = res.history
    last = (hist[-1 - STOP_RULE[0]] - hist[-1]) / hist[-1 - STOP_RULE[0]] if len(hist) > STOP_RULE[0] else 0.0
    hit = last_eval.get(np.ascontiguousarray(res.rows, dtype=np.int64).tobytes())
    if hit is not None:
        j_v_end, j_x_end = hit
    else:
        final = value_and_grad(problem, res.rows, res.lattice, mesh=mesh, orbit_grad=use_orbit_grad)
        j_v_end, j_x_end = float(final.j_v), float(final.j_x)
    weighted = None
    if score_context is not None:            # --band-weight: the count check reads the unweighted residuals
        weighted = (float(res.value), float(j_v_end), float(j_x_end))
        plain, t_plain = _problem_of(score_context, args, wfn, sym, rows, fft_grid, deck, mesh)[4:]
        final = value_and_grad(plain, res.rows, res.lattice, mesh=mesh, orbit_grad=use_orbit_grad)
        j_v_end, j_x_end = float(final.j_v), float(final.j_x)
        t_probe += t_plain
        log.info(f"  [refine] band-weighted descent: J' -> {weighted[0]:.6e} (J'_v {weighted[1]:.3e}, J'_x "
                 f"{weighted[2]:.3e}); unweighted at the refined rows: J {float(final.value):.6e}, J_v {j_v_end:.3e}, "
                 f"J_x {j_x_end:.3e}")
    receipt = dict(j_start=res.value_start, j_end=res.value, j_v_end=j_v_end, j_x_end=j_x_end, weighted=weighted,
                   evals=res.n_evals, iterates=len(hist) - 1,
                   last_decrease=float(last), stop=res.stop, probes=(n_probe - N_DETERMINISTIC_PROBES, N_DETERMINISTIC_PROBES),
                   q_eval=len(qs), n_q=len(ctx.q_all), use_ibz=use_ibz, seed=int(args.seed), sys_dim=int(deck["sys_dim"]),
                   n_g=n_g, lattice=tuple(res.lattice), closed_wfn_ops=bool(verdict[1].closed),
                   n_wfn_ops=n_tran, n_set_ops=int(len(Rinv)), seconds=time.perf_counter() - t0,
                   seconds_probes=t_probe, seconds_descent=t_desc,
                   k_node_dev=ctx.k_node_dev)
    log.info(f"  [refine] J {res.value_start:.6e} -> {res.value:.6e} in {res.n_evals} evaluations "
             f"({len(hist) - 1} iterates, stopped by: {res.stop}; last {STOP_RULE[0]}-iterate decrease {last:.3g}, "
             f"rule < {STOP_RULE[1]:g}); "
             f"probes {n_probe - N_DETERMINISTIC_PROBES}+{N_DETERMINISTIC_PROBES} on {n_g} G, "
             f"q {len(qs)}/{len(ctx.q_all)} ({'stars of the certified operations' if use_ibz else 'full grid'}), "
             f"sys_dim {int(deck['sys_dim'])}; lattice {res.lattice}; closed under the {n_tran} wavefunction "
             f"operations: {verdict[1].closed}; {receipt['seconds']:.1f} s (probes {t_probe:.1f} s, "
             f"descent {t_desc:.1f} s); stored k off the grid nodes by at most {receipt['k_node_dev']:.2e}")
    return SimpleNamespace(rows=res.rows, lattice=tuple(res.lattice), receipt=receipt)


def receipt_line(receipt) -> str:
    """The provenance line the refined centroid file carries (one line, after the selection's header)."""
    return (f"refine: coulomb J {receipt['j_start']:.6e} -> {receipt['j_end']:.6e}, {receipt['evals']} evaluations, "
            f"{receipt['iterates']} iterates, stopped by: {receipt['stop']}, last {STOP_RULE[0]}-iterate decrease "
            f"{receipt['last_decrease']:.3g} (rule < {STOP_RULE[1]:g}), probes {receipt['probes'][0]}+{receipt['probes'][1]}, "
            f"q stars {receipt['q_eval']}/{receipt['n_q']}, sys_dim {receipt['sys_dim']}, seed {receipt['seed']}")
