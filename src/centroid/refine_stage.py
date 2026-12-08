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


def _prefilter_coulomb_g(qpts: np.ndarray, miller: np.ndarray, bvec: np.ndarray, cutoff: float) -> np.ndarray | None:
    """Return indices of candidate ``miller`` rows that can satisfy ``|q + G|^2 <= cutoff`` for at least one ``q``.

    Exact ``0.00e+00`` parity with unfiltered ``v_qG_table``: keeps a relative ``1e-6`` + ``1e-9`` margin
    above ``cutoff`` (well beyond ``head_tie_rtol = 1e-9``), always preserves ``q + G = 0`` slots, and
    returns ``None`` when ``miller`` is tiny or ``bvec`` is singular.
    """
    n_g = int(miller.shape[0])
    n_q = int(qpts.shape[0])
    if n_g <= 256 or n_q == 0 or not np.isfinite(cutoff) or cutoff <= 0.0:
        return None
    bvec_f = np.asarray(bvec, dtype=np.float64)
    if bvec_f.shape != (3, 3) or not np.all(np.isfinite(bvec_f)) or abs(float(np.linalg.det(bvec_f))) <= 1e-18:
        return None
    cut_tol = float(cutoff) * (1.0 + 1e-6) + 1e-9
    q_cart = qpts @ bvec_f                                                      # (n_q, 3)
    q_max = float(np.max(np.linalg.norm(q_cart, axis=1)))
    r_cut = float(np.sqrt(cut_tol)) + q_max
    # Tier 1: integer bounding box |G_a| <= r_cut * ||inv(bvec_f)[:, a]||
    inv_norm = np.linalg.norm(np.linalg.inv(bvec_f), axis=0)
    g_lim = np.ceil(r_cut * inv_norm).astype(np.int64) + 1
    in_box = ((np.abs(miller[:, 0]) <= g_lim[0])
              & (np.abs(miller[:, 1]) <= g_lim[1])
              & (np.abs(miller[:, 2]) <= g_lim[2]))
    idx = np.flatnonzero(in_box)
    if idx.size == 0:
        return np.array([0], dtype=np.intp)
    # Tier 2: |G_cart|^2 <= r_cut^2 sphere filter
    g_cart = miller[idx].astype(np.float64) @ bvec_f                            # (n_box, 3)
    g2 = np.einsum("ij,ij->i", g_cart, g_cart)
    in_sph = g2 <= (r_cut * r_cut)
    idx = idx[in_sph]
    if idx.size == 0:
        return np.array([0], dtype=np.intp)
    g_cart = g_cart[in_sph]
    g2 = g2[in_sph]
    # Tier 3: exact per-q |q + G|^2 = |G|^2 + |q|^2 + 2 q . G <= cut_tol
    q2 = np.einsum("ij,ij->i", q_cart, q_cart)                                  # (n_q,)
    keep = np.zeros(idx.size, dtype=bool)
    for qi in range(n_q):
        d2 = g2 + q2[qi] + 2.0 * (g_cart @ q_cart[qi])
        keep |= (d2 <= cut_tol)
    idx = idx[keep]
    return idx if idx.size > 0 else np.array([0], dtype=np.intp)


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
    keep_idx = _prefilter_coulomb_g(qpts, miller, geometry.bvec, cutoff)
    if keep_idx is not None and keep_idx.size < len(miller):
        m_sub = miller[keep_idx]
        v_sub = compute_v_q_per_G(qpts, np.broadcast_to(m_sub.T[None], (len(qpts), 3, len(m_sub))),
                                  bvec=geometry.bvec, cell_volume=geometry.cell_volume, sys_dim=sys_dim,
                                  vcoul_cutoff_ry=cutoff, v_head_fn=head_fn)
        v_sub = np.array(np.real(v_sub), dtype=np.float64)
        zero_sub = np.all(np.abs(qpts[:, None, :] + m_sub[None, :, :]) < 1e-12, axis=-1)
    else:
        keep_idx = None
        v_sub = compute_v_q_per_G(qpts, np.broadcast_to(miller.T[None], (len(qpts), 3, len(miller))),
                                  bvec=geometry.bvec, cell_volume=geometry.cell_volume, sys_dim=sys_dim,
                                  vcoul_cutoff_ry=cutoff, v_head_fn=head_fn)
        v_sub = np.array(np.real(v_sub), dtype=np.float64)
        zero_sub = np.all(np.abs(qpts[:, None, :] + miller[None, :, :]) < 1e-12, axis=-1)  # q + G = 0 slots
    # GW's head policy (gw_config._input_head): head_correction = off, or the legacy do_G0 = false (GW maps it to
    # off, or refuses a deck that also names head_correction = full), leaves the q + G = 0 slot out of the run
    head_on = (str(deck.get("head_correction", "full")).strip().lower() != "off"
               and bool(deck.get("do_G0", True)))
    if np.any(zero_sub) and head_on:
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
        v_sub[zero_sub] = float(np.real(complex(vhead))) / geometry.cell_volume
    if keep_idx is None:
        return v_sub
    v = np.zeros((len(qpts), len(miller)), dtype=np.float64)
    v[:, keep_idx] = v_sub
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
    of the phase-space floors at the two residuals (kept within ``GROW_STEP``) and refines it.  Returns the last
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
    if limit and not bool(getattr(args, "refine_face", False)):     # the face step prices itself (refine_face)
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
    trs_allowed: bool = False
    ibz_table: object = None
    band_sketch: tuple | None = None        # ((bands, kept) of the left, occupied and empty blocks) or None

    def release(self) -> None:
        """Drop cached problem couplings and host wavefunction references."""
        self.by_q_key.clear()
        self.psi = None
        self.read_psi_G = None
        self.ibz_table = None


def _unfold_child_psi_G(psi_ibz: np.ndarray, tbl, ki: int, miller: np.ndarray,
                        live: np.ndarray, kpts: np.ndarray) -> np.ndarray:
    """Unfold one child ``k = ki`` on host from IBZ parent ``psi_ibz`` matching ``WfnLoader`` to ``< 1e-15``."""
    from .refine_objective import _G_PACK_OFF, _pack_g_int64

    p_slot = int(tbl.k_to_ibz[ki])
    p_ik = int(tbl.parent_k[p_slot])
    c_p = psi_ibz[p_slot]
    if ki == p_ik:
        return c_p
    lv0 = live[p_ik]
    lvc = live[ki]
    g0 = miller[p_ik, lv0].astype(np.int64)
    gc = miller[ki, lvc].astype(np.int64)
    ng0, ngc = len(g0), len(gc)
    Rs = np.rint(tbl.R_k[ki]).astype(np.int64)
    taus = tbl.tau_k[ki]
    tr = bool(tbl.is_trs[ki])
    sign = -1 if tr else 1
    gs = np.rint(kpts[ki] - sign * (kpts[p_ik] @ tbl.R_k[ki])).astype(np.int64)
    gp = sign * (g0 @ Rs) - gs[None, :]
    if ng0 > 0 and ngc > 0 and max(int(np.max(np.abs(gc))), int(np.max(np.abs(gp)))) < int(_G_PACK_OFF):
        c_keys = _pack_g_int64(gc)
        c_ord = np.argsort(c_keys)
        c_sorted = c_keys[c_ord]
        gp_keys = _pack_g_int64(gp)
        pos = np.searchsorted(c_sorted, gp_keys, side="right") - 1
        in_b = pos >= 0
        safe_pos = np.where(in_b, pos, 0)
        hit = in_b & (c_sorted[safe_pos] == gp_keys)
        dst = np.where(hit, c_ord[safe_pos], -1)
    else:
        gmap = {(int(r[0]), int(r[1]), int(r[2])): j for j, r in enumerate(gc)}
        dst = np.array([gmap.get((int(r[0]), int(r[1]), int(r[2])), -1) for r in gp], dtype=np.int64)
    c_src = np.conj(c_p[:, :, lv0]) if tr else c_p[:, :, lv0]
    if np.any(np.abs(taus) > 1e-14):
        ph_tau = np.exp((-2j * np.pi) * ((kpts[ki][None, :] + gp.astype(np.float64)) @ taus))
        c_src = c_src * ph_tau[None, None, :]
    blks = tbl.u_blocks[ki]
    if blks is not None:
        c_src = c_src * complex(blks[0][2][0, 0])
    if c_p.shape[1] > 1:
        c_src = tbl.D_spin[ki] @ c_src
    out = np.zeros_like(c_p)
    valid = dst >= 0
    lvc_pos = np.flatnonzero(lvc)
    out[:, :, lvc_pos[dst[valid]]] = c_src[:, :, valid]
    return out


_SHARD_HOST_WFN_BYTES = 1 << 30  # > 1 GiB WFN at P > 1 uses rank-local k/ng host slices (O(WFN / P))


_SKETCH_STREAM = 4242     # offset of the generator seed of the band sketch


def parse_sketch(text):
    """``--refine-sketch L,O,V`` -> ``(L, O, V)`` non-negative ints, or ``None`` when unset or all zero."""
    if text is None or str(text).strip() == "":
        return None
    parts = [int(x) for x in str(text).split(",")]
    if len(parts) != 3 or min(parts) < 0:
        raise ValueError(f"--refine-sketch takes three non-negative integers L,O,V; got {text!r}")
    return tuple(parts) if any(parts) else None


def sketch_plan(left, right, n_occ: int, sizes, *, seed: int):
    """Band blocks and mixing matrices of the stochastic-orbital sketch (EXPERIMENTAL, ``--refine-sketch``).

    ``left``, ``right``: half-open band windows on one band axis; ``n_occ``: right bands below it are occupied;
    ``sizes = (K_L, K_O, K_V)``.  The three blocks are the left window, the occupied right bands and the empty right
    bands.  A block of ``n`` bands with ``0 < K < n`` is replaced by ``K`` combinations
    ``phi_s = sqrt(n / K) sum_b conj(Q[b, s]) psi_b`` with ``Q (n, K)`` the orthonormal columns of a complex
    Gaussian matrix, the same at every k: ``E[Q Q^dag] = (K / n) 1``, so ``sum_s |phi_s><phi_s|`` is an unbiased
    estimate of the block's projector.  The pair Gram ``G_q = sum_k A^L_k o A^R_k+q`` is bilinear in the two
    projectors and the right-hand sides are linear in each, so with independent blocks both keep their expectation.
    ``K = 0`` or ``K >= n`` keeps the block as it is.

    Returns ``(blocks, left', right', n_occ')``: ``blocks`` a list of ``(lo, hi, mix or None)`` in the order left,
    occupied, empty (``mix (K, n) complex128``), and the windows of the new band axis, on which the left block comes
    first, then the occupied block, then the empty one.  With ``K_L = K_O = 0`` and both windows starting at one
    band, the exact bands up to the top of the left window and of the occupied bands are held once, as on the
    unsketched axis, and only the bands above them are replaced (the first block then spans them and the second is
    empty).  Host numpy; one seed gives one sketch on every rank.
    """
    (l0, l1), (r0, r1) = (int(v) for v in left), (int(v) for v in right)
    o1 = min(max(int(n_occ), r0), r1)
    rng = np.random.default_rng(int(seed) + _SKETCH_STREAM)
    k_l, k_o, k_v = (int(k) for k in sizes)
    keep = max(l1, o1)
    if k_l == 0 and k_o == 0 and l0 == r0 and 0 < k_v < r1 - keep:
        # only the empty bands above the left window are sketched: the exact bands are held once and serve the
        # left window and the bottom of the right window, as on the unsketched band axis
        n = r1 - keep
        g = rng.standard_normal((n, k_v)) + 1j * rng.standard_normal((n, k_v))
        q, _ = np.linalg.qr(g)
        blocks = [(l0, keep, None), (keep, keep, None), (keep, r1, np.sqrt(n / float(k_v)) * q.conj().T)]
        return blocks, (0, l1 - l0), (0, keep - l0 + k_v), o1 - l0
    blocks, counts = [], []
    for (lo, hi), k in zip(((l0, l1), (r0, o1), (o1, r1)), sizes):
        n = hi - lo
        if 0 < int(k) < n:
            g = rng.standard_normal((n, int(k))) + 1j * rng.standard_normal((n, int(k)))
            q, _ = np.linalg.qr(g)
            blocks.append((lo, hi, np.sqrt(n / float(k)) * q.conj().T))
            counts.append(int(k))
        else:
            blocks.append((lo, hi, None))
            counts.append(max(n, 0))
    n_l, n_o, n_v = counts
    return blocks, (0, n_l), (n_l, n_l + n_o + n_v), n_l + n_o


def apply_sketch(psi_k, blocks, *, on_device: bool = False) -> np.ndarray:
    """``psi_k (n_band, n_s, n_G)`` of one k -> the sketched band axis ``(sum of block sizes, n_s, n_G)``.

    ``on_device``: form the combinations on this process's device (the product is ``K n n_s n_G`` operations per
    block; on the host it took seconds per k on CrI3)."""
    parts = []
    for lo, hi, mix in blocks:
        if hi <= lo:
            continue
        if mix is None:
            parts.append(psi_k[lo:hi])
        elif on_device:
            import jax.numpy as jnp
            n, ns, ng = psi_k[lo:hi].shape
            out = jnp.asarray(mix) @ jnp.asarray(np.ascontiguousarray(psi_k[lo:hi]).reshape(n, ns * ng))
            parts.append(np.asarray(out).reshape(mix.shape[0], ns, ng))
            del out
        else:
            parts.append(np.tensordot(mix, psi_k[lo:hi], axes=(1, 0)))
    return np.concatenate(parts, axis=0)


_SPREAD_CHUNK_BYTES = 4 << 30


def mix_matrix(blocks, n_band: int) -> np.ndarray:
    """The sketch as one matrix ``(n_band', n_band)``: ``apply_sketch(psi, blocks) = M @ psi`` on the band axis
    (identity rows for a block kept exact, the block's mixing rows otherwise)."""
    rows = []
    for lo, hi, mix in blocks:
        if hi <= lo:
            continue
        if mix is None:
            m = np.zeros((hi - lo, int(n_band)), dtype=np.complex128)
            m[np.arange(hi - lo), np.arange(lo, hi)] = 1.0
        else:
            m = np.zeros((mix.shape[0], int(n_band)), dtype=np.complex128)
            m[:, lo:hi] = mix
        rows.append(m)
    return np.concatenate(rows, axis=0)


def _sketch_from_stash(stash: dict, blocks, h0: int, h1: int, nk: int, mesh) -> np.ndarray:
    """Sketched bands of every k ``(nk, n_band', n_s, n_G)`` on every process, straight from the k-means stash.

    The stash holds, per chunk of k and of bands, this process's band shards on the host.  Each chunk goes to
    the devices band-sharded as it was loaded; every device multiplies its bands by its columns of the mixing
    matrix, and one ordered sum over the devices gives every process the chunk's sketched bands.  Only those
    come back to the host.  The stash is emptied.
    """
    import jax
    import jax.numpy as jnp
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec
    from common.collectives import device_put_process_local, ordered_psum

    axes = tuple(mesh.axis_names)
    n_dev = int(mesh.devices.size)
    ns, ng = int(stash["nspinor"]), int(stash["ngkmax"])
    h0, h1 = int(h0), int(h1)
    m_full = mix_matrix(blocks, h1 - h0)
    nb_new = int(m_full.shape[0])
    band_sh = NamedSharding(mesh, PartitionSpec(None, axes, None, None))
    mix_sh = NamedSharding(mesh, PartitionSpec(None, axes))

    dev_sh = NamedSharding(mesh, PartitionSpec(axes))

    def local_add(acc_loc, mix_loc, x_loc):     # this device's bands of one chunk into its own partial sum
        kc, bl = x_loc.shape[0], x_loc.shape[1]
        part = jnp.einsum("sb,kbr->ksr", mix_loc, x_loc.reshape(kc, bl, ns * ng)).reshape(kc, nb_new, ns, ng)
        return acc_loc + part[None]

    def local_sum(acc_loc):                     # one ordered sum over the devices: the same array everywhere
        return ordered_psum(acc_loc[0], axes) if n_dev > 1 else acc_loc[0]

    add = jax.jit(shard_map(
        local_add, mesh=mesh,
        in_specs=(PartitionSpec(axes), PartitionSpec(None, axes), PartitionSpec(None, axes, None, None)),
        out_specs=PartitionSpec(axes), check_vma=False))
    total = jax.jit(shard_map(local_sum, mesh=mesh, in_specs=(PartitionSpec(axes),), out_specs=PartitionSpec(),
                              check_vma=False))
    out = np.zeros((int(nk), nb_new, ns, ng), dtype=np.complex128)
    shards_map = stash["shards"]
    acc, acc_k = None, None

    def flush():
        if acc is not None:
            res = total(acc)
            out[acc_k[0]:acc_k[1]] = np.asarray(res.addressable_data(0))
            res.delete()
            acc.delete()

    for c0, c1, lo, hi, _, _ in stash["chunks"]:
        local_parts = shards_map.pop((c0, lo))
        j0, j1 = max(int(lo), h0), min(int(hi), h1)
        if j1 <= j0:
            continue
        if acc_k != (int(c0), int(c1)):
            flush()
            acc_k = (int(c0), int(c1))
            acc = jax.jit(lambda: jnp.zeros((n_dev, acc_k[1] - acc_k[0], nb_new, ns, ng), jnp.complex128),
                          out_shardings=dev_sh)()
        loc_cat = local_parts[0] if len(local_parts) == 1 else np.concatenate(local_parts, axis=1)
        del local_parts
        arr_b = jax.make_array_from_process_local_data(band_sh, loc_cat)
        del loc_cat
        mix_chunk = np.zeros((nb_new, int(arr_b.shape[1])), dtype=np.complex128)
        mix_chunk[:, j0 - int(lo):j1 - int(lo)] = m_full[:, j0 - h0:j1 - h0]
        new = add(acc, device_put_process_local(mix_chunk, mix_sh), arr_b)
        arr_b.delete()
        acc.delete()
        acc = new
    flush()
    return out


def _spread_sketched(local_full: dict, blocks, nk: int, shape, mesh) -> np.ndarray:
    """Sketch this process's k and give every process the sketched bands of every k.

    ``local_full`` maps each k of this process to its full window ``(n_band, n_s, n_G)`` (emptied here); returns
    the host array ``(nk, n_band', n_s, n_G)`` on every process.  The sketched bands cross between processes on
    the devices, a few GiB at a time, so no process reads another's k from the file.
    """
    import jax
    from jax.sharding import NamedSharding, PartitionSpec

    nb, ns, ng = (int(v) for v in shape)
    n_dev = int(mesh.devices.size)
    nk_pad = -(-int(nk) // n_dev) * n_dev
    nk_loc = nk_pad // n_dev
    local_ords = _process_local_device_ordinals(mesh)
    local = np.zeros((len(local_ords) * nk_loc, nb, ns, ng), dtype=np.complex128)
    n_full = max(hi for _, hi, _ in blocks)
    for i, oi in enumerate(local_ords):
        for j in range(nk_loc):
            ki = oi * nk_loc + j
            if ki < int(nk):
                local[i * nk_loc + j] = apply_sketch(local_full.pop(ki), blocks, on_device=True)
            else:
                # a padding k: the same device products on zeros, so every process compiles the same programs
                apply_sketch(np.zeros((n_full, ns, ng), dtype=np.complex128), blocks, on_device=True)
    if jax.process_count() == 1:
        return np.ascontiguousarray(local[:int(nk)])
    axes = tuple(mesh.axis_names)
    by_k = NamedSharding(mesh, PartitionSpec(axes))
    everywhere = jax.jit(lambda x: x, out_shardings=NamedSharding(mesh, PartitionSpec()))
    out = np.empty((int(nk), nb, ns, ng), dtype=np.complex128)
    step = max(1, int(_SPREAD_CHUNK_BYTES // max(1, nk_pad * ns * ng * 16)))
    for b0 in range(0, nb, step):
        b1 = min(nb, b0 + step)
        arr = jax.make_array_from_process_local_data(by_k, np.ascontiguousarray(local[:, b0:b1]))
        rep = everywhere(arr)
        arr.delete()
        out[:, b0:b1] = np.asarray(rep.addressable_data(0))[:int(nk)]
        rep.delete()
    return out


def sample_q(q_all, n_keep: int, *, seed: int):
    """EXPERIMENTAL ``--refine-q N``: ``N`` of the q points for the sketched descent.

    q = 0 is always kept with weight 1; the other ``N - 1`` are drawn without replacement from the rest and
    weighted ``(n_q - 1) / (N - 1)``, so the weighted sum over the kept q is an unbiased estimate of the sum
    over all.  ``N <= 0`` or ``N >= n_q`` keeps every q with unit weight.  Returns ``(indices, weights)``.
    """
    q_arr = np.asarray(q_all, dtype=np.float64)
    nq = int(len(q_arr))
    n_keep = int(n_keep)
    if n_keep <= 0 or n_keep >= nq:
        return np.arange(nq), np.ones(nq)
    frac = q_arr - np.rint(q_arr)
    zero = int(np.argmin(np.abs(frac).sum(axis=1)))
    if n_keep == 1:
        return np.array([zero]), np.ones(1)
    rng = np.random.default_rng(int(seed) + _SKETCH_STREAM + 1)
    rest = np.sort(rng.choice(np.setdiff1d(np.arange(nq), [zero]), size=n_keep - 1, replace=False))
    idx = np.concatenate([[zero], rest]).astype(np.int64)
    w = np.concatenate([[1.0], np.full(n_keep - 1, (nq - 1) / float(n_keep - 1))])
    order = np.argsort(idx)
    return idx[order], w[order]


def descent_options(args) -> dict:
    """EXPERIMENTAL ``--refine-nufft W,SIGMA,FRACTION``: evaluate the orbitals at the points by the non-uniform FFT
    from grids computed once (kernel half-width ``W``, oversampling ``SIGMA``), with the wavefunctions sharded over
    k and the grids allowed ``FRACTION`` of a card.  Returns the keyword arguments for the device descent."""
    text = getattr(args, "refine_nufft", None)
    if text is None or str(text).strip() == "":
        return {}
    w, sigma, fraction = str(text).split(",")
    from . import refine_objective as ro
    ro._STEP1_NUFFT_HBM_FRACTION = float(fraction)
    return dict(use_nufft_psi=True, nufft_w=int(w), nufft_sigma=float(sigma), shard_mode="k")


def _logged_descent_options(args, problem, mesh, log) -> dict:
    opts = descent_options(args)
    line = orbital_route_text(args, problem, mesh) if opts else ""
    if line:
        log.info(line)
    return opts


def orbital_route_text(args, problem, mesh) -> str:
    """One log line: whether the grids of ``--refine-nufft`` fit (interpolation from grids built once) or the
    descent falls back to an FFT of every band at every evaluation."""
    text = getattr(args, "refine_nufft", None)
    if text is None or str(text).strip() == "":
        return ""
    from . import es_nufft as en
    from . import refine_objective as ro
    w, sigma, fraction = str(text).split(",")
    w, sigma = int(w), float(sigma)
    live = np.asarray(problem.live, dtype=bool)
    miller = np.where(live[..., None], np.asarray(problem.miller, dtype=np.int32), np.int32(0))
    g_bounds = ro._g_bounds_from_miller(miller, live)
    nb, ns, _ = (int(v) for v in np.shape(problem.read_psi_G(0)))
    nk = int(len(live))
    n_dev = int(mesh.devices.size)
    budget = int(ro._rank_hbm_budget_bytes(mesh))
    fits = ro._nufft_precomp_fits(nk, nb, ns, g_bounds, n_dev, "k", budget, nufft_w=w, nufft_sigma=sigma)
    grid = en.oversampled_grid(g_bounds, w=w, sigma=sigma)
    per_dev = -(-nk // n_dev) * en.nufft_grid_bytes(nb * ns, g_bounds, w=w, sigma=sigma) / 2.0 ** 30
    route = ("interpolated from grids built once" if fits
             else "grids do NOT fit: an FFT of every band at every evaluation")
    return (f"  [refine] orbitals at the points: {route}; kernel {2 * w} per axis, oversampling {sigma:g}, grid "
            f"{tuple(int(v) for v in grid)}, {per_dev:.1f} GiB per device against "
            f"{float(fraction) * budget / 2.0 ** 30:.1f} allowed")


def _load_host_free_dev(wfn, *, bands: tuple[int, int], k) -> np.ndarray:
    """Call ``wfn.load_process_local`` and immediately free its single-device JAX copy after host transfer."""
    arr = wfn.load_process_local(bands=bands, k=k)
    out = np.array(arr, dtype=np.complex128, copy=True)
    if hasattr(arr, "delete"):
        try:
            arr.delete()
        except Exception:
            pass
    return out


def _process_local_device_ordinals(mesh) -> list[int]:
    """Flat mesh ordinals owned by the current JAX process."""
    import jax
    proc = jax.process_index()
    ords = [i for i, d in enumerate(mesh.devices.flat) if d.process_index == proc]
    return ords if ords else [0]


def _make_sharded_ibz_reader(wfn, used_irr: np.ndarray, ibz_table, h0: int, h1: int,
                             miller: np.ndarray, live: np.ndarray, kpts: np.ndarray,
                             mesh, preloaded_psi: dict | None = None):
    """Build an ``O(WFN_ibz / P)`` ng-sharded host IBZ reader (plus 1-slot lazy fallback for full-k reads)."""
    import jax
    from wfn_loader import IBZRows
    from .refine_objective import _reshard_stash_to_local_host

    nk_ibz = int(ibz_table.nk_ibz)
    nb_hull = int(h1) - int(h0)
    ns = int(wfn.nspinor)
    ng = int(wfn.ngkmax)
    n_dev = int(mesh.devices.size)
    ng_pad = -(-ng // n_dev) * n_dev
    ng_loc = ng_pad // n_dev
    local_ords = _process_local_device_ordinals(mesh)
    g_lo = local_ords[0] * ng_loc
    g_hi = min(ng, (local_ords[-1] + 1) * ng_loc)

    use_stash = (preloaded_psi is not None and bool(preloaded_psi.get("shards"))
                 and int(preloaded_psi["union_lo"]) <= int(h0) and int(h1) <= int(preloaded_psi["union_hi"])
                 and np.array_equal(np.asarray(preloaded_psi["parents"], dtype=np.int64), used_irr))
    if use_stash:
        if jax.process_count() == 1:
            psi_full = _reshard_stash_to_local_host(preloaded_psi, h0, h1, mesh, "full")
            preloaded_psi.clear()
            psi_ng = np.ascontiguousarray(psi_full[:, :, :, g_lo:g_hi])
            del psi_full
        else:
            psi_ng, g_lo, g_hi = _reshard_stash_to_local_host(preloaded_psi, h0, h1, mesh, "ng")
            preloaded_psi.clear()
    else:
        psi_ng = np.zeros((nk_ibz, nb_hull, ns, max(0, g_hi - g_lo)), dtype=np.complex128)
        b_chunk = min(nb_hull, max(1, (256 << 20) // max(1, ns * ng * 16)))
        for p_slot, raw_k in enumerate(used_irr):
            k_one = IBZRows((int(raw_k),))
            for b0 in range(h0, h1, b_chunk):
                b1 = min(b0 + b_chunk, h1)
                slab = _load_host_free_dev(wfn, bands=(b0, b1), k=k_one)
                if g_hi > g_lo:
                    psi_ng[p_slot, b0 - h0:b1 - h0] = slab[0, :, :, g_lo:g_hi]
                del slab

    parent_map = {int(ibz_table.parent_k[p]): p for p in range(nk_ibz)}
    raw_by_slot = [int(x) for x in used_irr]
    lazy_slot: dict[int, np.ndarray] = {}

    def _read_full_k(ki: int) -> np.ndarray:
        hit = lazy_slot.get(ki)
        if hit is not None:
            return hit
        p_slot = parent_map.get(ki)
        if p_slot is not None:
            arr = _load_host_free_dev(wfn, bands=(h0, h1), k=IBZRows((raw_by_slot[p_slot],)))[0]
        else:
            arr = _load_host_free_dev(wfn, bands=(h0, h1), k=[ki])[0]
        lazy_slot.clear()
        lazy_slot[ki] = arr
        return arr

    def _read_psi_ibz_sharded(k):
        return _read_full_k(int(k))

    def _read_slice(k, s0: int, s1: int):
        ki = int(k)
        p_slot = parent_map.get(ki)
        if p_slot is not None and g_lo <= s0 and s1 <= g_hi:
            return psi_ng[p_slot, :, :, s0 - g_lo:s1 - g_lo]
        return _read_full_k(ki)[:, :, s0:s1]

    _read_psi_ibz_sharded.psi_shape = (nb_hull, ns, ng)
    _read_psi_ibz_sharded.read_slice = _read_slice
    return psi_ng, _read_psi_ibz_sharded


def _make_sharded_full_reader(wfn, nk: int, h0: int, h1: int, mesh, *,
                              preloaded_psi: dict | None = None,
                              can_use_stash: bool = False):
    """Build an ``O(WFN / P)`` k-sharded host full-BZ reader (plus 1-slot lazy fallback for non-local k)."""
    import jax
    from .refine_objective import _reshard_stash_to_local_host

    nb_hull = int(h1) - int(h0)
    ns = int(wfn.nspinor)
    ng = int(wfn.ngkmax)
    n_dev = int(mesh.devices.size)
    nk_pad = -(-nk // n_dev) * n_dev
    nk_loc = nk_pad // n_dev
    local_ords = _process_local_device_ordinals(mesh)
    local_ks = sorted({k for oi in local_ords for k in range(oi * nk_loc, min(nk, (oi + 1) * nk_loc))})

    use_stash = (can_use_stash and preloaded_psi is not None and bool(preloaded_psi.get("shards"))
                 and int(preloaded_psi["union_lo"]) <= int(h0) and int(h1) <= int(preloaded_psi["union_hi"]))
    if use_stash:
        if jax.process_count() == 1:
            psi_full = _reshard_stash_to_local_host(preloaded_psi, h0, h1, mesh, "full")
            preloaded_psi.clear()
            k_cache = {ki: np.ascontiguousarray(psi_full[ki]) for ki in local_ks}
            del psi_full
        else:
            k_cache = _reshard_stash_to_local_host(preloaded_psi, h0, h1, mesh, "k")
            preloaded_psi.clear()
    else:
        k_cache = {}
        for ki in local_ks:
            k_cache[ki] = _load_host_free_dev(wfn, bands=(h0, h1), k=[ki])[0]

    lazy_other: dict[int, np.ndarray] = {}

    def _read_psi_k_sharded(k):
        ki = int(k)
        hit = k_cache.get(ki)
        if hit is not None:
            return hit
        hit = lazy_other.get(ki)
        if hit is not None:
            return hit
        arr = _load_host_free_dev(wfn, bands=(h0, h1), k=[ki])[0]
        lazy_other.clear()
        lazy_other[ki] = arr
        return arr

    _read_psi_k_sharded.psi_shape = (nb_hull, ns, ng)
    return k_cache, _read_psi_k_sharded


def prepare_refine_context(args, wfn, sym, fft_grid, *, group, windows, deck, mesh, log,
                           preloaded_psi: dict | None = None) -> RefineContext:
    """Build a reusable :class:`RefineContext` shared across all ``n_starts`` and ``grow_to_tolerance`` rounds.

    Loads only the ``nk_ibz`` parent wavefunctions via ``wfn_loader.IBZRows`` and builds ``IBZKTable`` directly
    from ``SymMaps`` (< 1 ms, zero full-BZ WFN scan/load) whenever supported; falls back cleanly to ``k="full_bz"``.
    For large WFNs (``> 1 GiB``) at ``n_dev > 1``, loads only each rank's local ``k``- or ``ng``-slice
    (``O(WFN / P)`` host RAM) and reuses ``preloaded_psi`` from ``sampling_metric`` when available.
    """
    import jax
    from common.gvec_fft_box import box_cells_to_miller, refuse_nyquist_slots, refuse_residue_overflow
    from symmetry_maps import fine_lattice
    from wfn_loader import IBZRows

    from .refine_objective import _reshard_stash_to_local_host, build_ibz_k_table_from_sym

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
    nb_hull = h1 - h0
    left_rel = (l0 - h0, l1 - h0)
    right_rel = (r0 - h0, r1 - h0)
    n_occ_rel = n_occ - h0
    # EXPERIMENTAL: stochastic orbitals for the left, occupied and empty band blocks (--refine-sketch L,O,V)
    sketch_sizes = parse_sketch(getattr(args, "refine_sketch", None))
    use_sketch = sketch_sizes is not None

    cells = np.asarray(wfn.box_index(k="full_bz"))
    refuse_nyquist_slots(cells, fft_grid, "kmeans_cli --refine coulomb")
    miller, live = box_cells_to_miller(cells, fft_grid)

    energies = None
    el_ibz_full = None
    wfn_el = getattr(wfn, "energies", None)
    irr_idx_k = getattr(sym, "irr_idx_k", None)
    sym_idx_k = getattr(sym, "sym_idx_k", None)
    if wfn_el is not None and irr_idx_k is not None:
        el_np = np.asarray(wfn_el, dtype=np.float64)
        irr_k = np.asarray(irr_idx_k, dtype=np.int64)
        if el_np.ndim == 3 and el_np.shape[0] >= 1 and el_np.shape[2] >= h1:
            energies = np.ascontiguousarray(el_np[0, irr_k, h0:h1])
            used_irr_el = np.unique(irr_k)
            el_ibz_full = np.ascontiguousarray(el_np[0, used_irr_el])

    trs_allowed = bool(getattr(sym, "trs_allowed", False))
    n_dev = int(mesh.devices.size)
    ns_wfn = int(wfn.nspinor)
    ng_wfn = int(wfn.ngkmax)
    ibz_table = None
    psi = None
    read_psi_G = None
    if irr_idx_k is not None and sym_idx_k is not None and not use_sketch:
        used_irr = np.unique(np.asarray(irr_idx_k, dtype=np.int64))
        if len(used_irr) < len(kpts):
            try:
                ibz_sel = IBZRows(tuple(int(x) for x in used_irr))
                k_raw_stored = np.asarray(wfn.kvecs(k=ibz_sel), dtype=np.float64)
                kg_arr = np.asarray(kgrid, dtype=np.float64)
                k_raw_exact = (np.rint(k_raw_stored * kg_arr - shift) + shift) / kg_arr
                ibz_table = build_ibz_k_table_from_sym(
                    sym, kpts, left_rel, right_rel, n_occ_rel, nb_hull,
                    nspinor=ns_wfn, k_raw_exact=k_raw_exact,
                    energies_full=el_ibz_full, h0=h0,
                )
                if ibz_table is not None:
                    ibz_bytes = int(ibz_table.nk_ibz) * nb_hull * ns_wfn * ng_wfn * 16
                    if n_dev > 1 and ibz_bytes > _SHARD_HOST_WFN_BYTES:
                        psi, read_psi_G = _make_sharded_ibz_reader(
                            wfn, used_irr, ibz_table, h0, h1, miller, live, kpts, mesh,
                            preloaded_psi=preloaded_psi)
                    else:
                        use_stash = (preloaded_psi is not None and bool(preloaded_psi.get("shards"))
                                     and jax.process_count() == 1
                                     and int(preloaded_psi["union_lo"]) <= h0 and h1 <= int(preloaded_psi["union_hi"])
                                     and np.array_equal(np.asarray(preloaded_psi["parents"], dtype=np.int64), used_irr))
                        if use_stash:
                            psi = _reshard_stash_to_local_host(preloaded_psi, h0, h1, mesh, "full")
                            preloaded_psi.clear()
                        else:
                            psi = _load_host_free_dev(wfn, bands=(h0, h1), k=ibz_sel)
                        parent_map = {int(ibz_table.parent_k[p]): p for p in range(ibz_table.nk_ibz)}

                        def _read_psi_ibz(k):
                            ki = int(k)
                            slot = parent_map.get(ki)
                            if slot is not None:
                                return psi[slot]
                            return _unfold_child_psi_G(psi, ibz_table, ki, miller, live, kpts)

                        _read_psi_ibz.psi_shape = (nb_hull, ns_wfn, ng_wfn)
                        read_psi_G = _read_psi_ibz
            except (TypeError, ValueError, KeyError, AttributeError):
                ibz_table = None
                psi = None
                read_psi_G = None

    if read_psi_G is None:
        # Full-BZ path (|G|=1 supercells, nosym CrI3, or loader lacking IBZRows)
        nk_full = len(kpts)
        full_bytes = nk_full * nb_hull * ns_wfn * ng_wfn * 16
        can_use_stash = (
            preloaded_psi is not None and bool(preloaded_psi.get("shards"))
            and int(wfn.nkpts) == nk_full
            and irr_idx_k is not None and sym_idx_k is not None
            and np.array_equal(np.asarray(irr_idx_k, dtype=np.int64), np.arange(nk_full))
            and np.all(np.asarray(sym_idx_k, dtype=np.int64) == 0)
            and np.array_equal(np.asarray(preloaded_psi["parents"], dtype=np.int64), np.arange(nk_full))
        )
        if use_sketch:
            # each process sketches the full window of its own k (from the k-means stash when it serves, else read
            # from the file) and receives the sketched bands of the other k through the devices
            blocks, left_rel, right_rel, n_occ_rel = sketch_plan(left_rel, right_rel, n_occ_rel, sketch_sizes,
                                                                  seed=int(args.seed))
            n_before = [hi - lo for lo, hi, _ in blocks]
            n_after = [n if mix is None else int(mix.shape[0]) for (lo, hi, mix), n in zip(blocks, n_before)]
            nb_hull = max(left_rel[1], right_rel[1])
            if (can_use_stash and int(preloaded_psi["union_lo"]) <= h0 and h1 <= int(preloaded_psi["union_hi"])):
                psi = _sketch_from_stash(preloaded_psi, blocks, h0, h1, nk_full, mesh)
                preloaded_psi.clear()
            else:
                local_full, _ = _make_sharded_full_reader(
                    wfn, nk_full, h0, h1, mesh, preloaded_psi=preloaded_psi, can_use_stash=False)
                psi = _spread_sketched(local_full, blocks, nk_full, (nb_hull, ns_wfn, ng_wfn), mesh)
                del local_full
            energies = None
            log.info("  [refine] band sketch: left, occupied and empty blocks of "
                     f"{n_before[0]}, {n_before[1]} and {n_before[2]} bands as {n_after[0]}, {n_after[1]} and "
                     f"{n_after[2]} ({'/'.join('exact' if m is None else 'random combinations' for _, _, m in blocks)}); "
                     f"{nb_hull} bands in the descent, every k and q")

            def _read_psi_k(k):
                return psi[int(k)]

            _read_psi_k.psi_shape = (nb_hull, ns_wfn, ng_wfn)
            read_psi_G = _read_psi_k
        elif n_dev > 1 and full_bytes > _SHARD_HOST_WFN_BYTES:
            psi, read_psi_G = _make_sharded_full_reader(
                wfn, nk_full, h0, h1, mesh, preloaded_psi=preloaded_psi, can_use_stash=can_use_stash)
        else:
            if (can_use_stash and jax.process_count() == 1
                    and int(preloaded_psi["union_lo"]) <= h0 and h1 <= int(preloaded_psi["union_hi"])):
                psi = _reshard_stash_to_local_host(preloaded_psi, h0, h1, mesh, "full")
                preloaded_psi.clear()
            else:
                psi = _load_host_free_dev(wfn, bands=(h0, h1), k="full_bz")

            def _read_psi_k(k):
                return psi[int(k)]

            _read_psi_k.psi_shape = (nb_hull, ns_wfn, ng_wfn)
            read_psi_G = _read_psi_k
    if preloaded_psi is not None:
        preloaded_psi.clear()

    kq_all, q_all = _pair_q_table(kpts, kgrid, shift)
    probe_miller_all = _probe_sphere(fft_grid)
    avec = np.asarray(wfn.avec, dtype=np.float64) * float(wfn.alat)                  # bohr, rows = a_i
    sym_group = None
    if len(Rinv) > 1 and not use_sketch:
        R_mat = np.rint(np.linalg.inv(np.asarray(Rinv, dtype=np.float64))).astype(np.int64)
        sym_group = (R_mat, np.asarray(Rinv, dtype=np.int64), np.asarray(tau, dtype=np.float64), avec)
    k_hint = (
        (np.asarray(irr_idx_k, dtype=np.int32), np.asarray(sym_idx_k, dtype=np.int32))
        if irr_idx_k is not None and sym_idx_k is not None and not use_sketch
        else None
    )
    if use_sketch:
        # the combinations do not transform as bands do: no symmetry reduction of k inside the objective
        trs_allowed, ibz_table = False, None
    fine = fine_lattice(fft_grid, Rinv, tau)
    refuse_residue_overflow(fft_grid, fine, "kmeans_cli --refine coulomb")              # int32 phase residues
    return RefineContext(
        Rinv=Rinv, tau=tau, kpts=kpts, k_node_dev=k_node_dev,
        left_rel=left_rel, right_rel=right_rel, n_occ_rel=n_occ_rel,
        psi=psi, read_psi_G=read_psi_G, miller=miller, live=live,
        kq_all=kq_all, q_all=q_all, probe_miller_all=probe_miller_all,
        avec=avec, sym_group=sym_group, energies=energies, k_hint=k_hint, fine=fine,
        trs_allowed=trs_allowed, ibz_table=ibz_table,
        band_sketch=tuple(zip(n_before, n_after)) if use_sketch else None,
    )


def refine_selection(args, wfn, sym, rows, fft_grid, *, group, windows, deck, mesh, log, accept_cap=False,
                     context: RefineContext | None = None):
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

    Returns ``SimpleNamespace(rows (N, 3) int64, lattice (M1, M2, M3), receipt dict)``; ``rows`` keep the input
    order and N.  Refuses (B_DESIGN section 8): ``refine_density_mode``, ``refine_wfn_kgrid``,
    ``refine_occupations``, ``refine_coulomb_settings``, ``centroid_orbit_closure`` (input not closed under
    ``group``; or the result not closed under the wavefunction's operations when the input was),
    ``refine_point_count``, ``refine_not_converged``.
    """
    import time
    from types import SimpleNamespace

    from symmetry_maps import CLOSURE_TOL_DEFAULT, verify_centroid_orbit_closure

    from .refine_objective import RefineProblem, refine_points_device_accelerated
    from .refine_probes import draw_probes, project_probes

    t0 = time.perf_counter()
    ctx = (prepare_refine_context(args, wfn, sym, fft_grid, group=group, windows=windows, deck=deck, mesh=mesh, log=log)
           if context is None else context)
    Rinv, tau, fine = ctx.Rinv, ctx.tau, ctx.fine
    n_probe = int(args.refine_probes)

    # q: one per star (service-certified operations) or all; v_q(G) of the GW run on the box sphere
    qs, weights, use_ibz = q_stars(sym, rows, fft_grid)
    if ctx.band_sketch is not None:
        # the sketched pair set is not symmetric under the operations: every q, unit weights
        # (or the random subset of --refine-q, weighted to the same expectation)
        qs, weights = sample_q(ctx.q_all, int(getattr(args, "refine_q", 0) or 0), seed=int(args.seed))
        use_ibz = False
        if len(qs) < len(ctx.q_all):
            log.info(f"  [refine] q sample: {len(qs)} of {len(ctx.q_all)} q points, indices "
                     f"{[int(x) for x in qs]}, weights {[round(float(x), 3) for x in weights]}")
    q_key = (bool(use_ibz), tuple(int(x) for x in qs))
    cached = ctx.by_q_key.get(q_key)
    if cached is not None:
        qs, weights, use_ibz, n_g, problem, _ = cached
        t_probe = 0.0
    else:
        v = coulomb_table(deck, wfn, ctx.q_all[qs], ctx.probe_miller_all)
        keep = np.any(v > 0.0, axis=0)
        probe_miller, v = ctx.probe_miller_all[keep], v[:, keep]
        n_g = int(len(probe_miller))
        xi = draw_probes(np.sqrt(v), n_random=n_probe - N_DETERMINISTIC_PROBES, n_det=N_DETERMINISTIC_PROBES,
                         seed=int(args.seed))
        extra = {}
        if "k_hint" in RefineProblem._fields:
            extra["k_hint"] = ctx.k_hint
        if "trs_allowed" in RefineProblem._fields:
            extra["trs_allowed"] = ctx.trs_allowed
        if "ibz_table" in RefineProblem._fields:
            extra["ibz_table"] = ctx.ibz_table
        problem = RefineProblem(
            read_psi_G=ctx.read_psi_G, miller=ctx.miller, live=ctx.live, kpts=ctx.kpts, kq=ctx.kq_all[qs],
            couplings=None, q_weight=weights, left=ctx.left_rel, right=ctx.right_rel, n_occ=ctx.n_occ_rel,
            ridge_rel=RIDGE_REL, sym_group=ctx.sym_group, energies=ctx.energies, **extra)
        t_p0 = time.perf_counter()
        couplings = project_probes(problem, ctx.q_all[qs], probe_miller, xi, fft_grid=fft_grid, mesh=mesh)
        problem = problem._replace(couplings=couplings)
        t_probe = time.perf_counter() - t_p0
        ctx.by_q_key[q_key] = (qs, weights, use_ibz, n_g, problem, t_probe)

    # GPU-resident L-BFGS descent on the fine invariant lattice (zero per-iteration host syncs, zero trailing eval)
    use_orbit_grad = len(Rinv) > 1
    t_desc = time.perf_counter()
    if bool(getattr(args, "refine_face", False)):
        # EXPERIMENT --refine-face: the step of refine_face (mu x mu objects on the 2-D mesh, q owners by
        # distrib_la's batch layout) under the host L-BFGS
        from .refine_descent import refine_points
        from .refine_face import value_and_grad_face
        if ctx.band_sketch is None:
            _refuse("refine_face_sketch", "--refine-face without --refine-sketch", "a band sketch",
                    "the step keeps the orbitals of every band at the points on every device",
                    "add --refine-sketch L,O,V")
        opts = _logged_descent_options(args, problem, mesh, log)
        orbitals = (int(opts["nufft_w"]), float(opts["nufft_sigma"])) if opts else "direct"
        seen: dict[bytes, tuple] = {}
        t_eval = [0.0, 0]

        def objective(trial, lattice):
            t_e = time.perf_counter()
            out = value_and_grad_face(problem, trial, lattice, mesh=mesh, orbitals=orbitals,
                                      route=str(getattr(args, "refine_face_route", "auto")))
            t_eval[0] += time.perf_counter() - t_e
            t_eval[1] += 1
            if t_eval[1] == 1:
                t_eval.append(t_eval[0])
            if len(seen) >= 32:
                seen.pop(next(iter(seen)))
            seen[np.ascontiguousarray(trial, dtype=np.int64).tobytes()] = (float(out.j_v), float(out.j_x))
            return out.value, out.grad

        res = refine_points(objective, rows, fft_grid, Rinv, tau, ctx.avec, fine_lattice=fine,
                            max_iters=int(args.refine_iterations), stop=STOP_RULE, accept_cap=accept_cap)
        hit = seen.get(np.ascontiguousarray(res.rows, dtype=np.int64).tobytes())
        if hit is None:
            final = value_and_grad_face(problem, res.rows, res.lattice, mesh=mesh, orbitals=orbitals,
                                        route=str(getattr(args, "refine_face_route", "auto")))
            hit = (float(final.j_v), float(final.j_x))
        j_v_end, j_x_end = hit
        first = t_eval[2] if len(t_eval) > 2 else 0.0
        later = (t_eval[0] - first) / max(1, t_eval[1] - 1)
        from . import refine_face as _rf
        how, streamed = _rf._STATE.get("last_route", ("?", False))
        log.info(f"  [refine] face step: {t_eval[1]} evaluations, first {first:.2f} s (with its compile and the "
                 f"grids), then {later:.3f} s each; orbitals {'interpolated' if opts else 'plane-wave sum'}; "
                 f"factorization by the {'q owners' if how == 'owners' else 'whole mesh'}"
                 f"{'; Gram tiles rebuilt per q' if streamed else ''}")
    else:
        res, j_v_end, j_x_end = refine_points_device_accelerated(
            problem, rows, fft_grid, Rinv, tau, ctx.avec, mesh=mesh, fine_lattice=fine,
            max_iters=int(args.refine_iterations), stop=STOP_RULE, accept_cap=accept_cap, orbit_grad=use_orbit_grad,
            **_logged_descent_options(args, problem, mesh, log))
    t_desc = time.perf_counter() - t_desc
    # every rank ran the device descent on the replicated J and gradient: one set, or a refusal (32-byte digests)
    import hashlib
    from common.collectives import all_gather_processes
    every = all_gather_processes(np.frombuffer(hashlib.sha256(np.ascontiguousarray(
        res.rows, dtype=np.int64).tobytes()).digest(), dtype=np.uint8))
    if np.any(every != every[0]):
        _refuse("refine_rank_agreement", f"{len(np.unique(every, axis=0))} different refined sets on "
                f"{len(every)} processes", "the same rows on every process", "each process runs the device L-BFGS "
                "on the same replicated J and gradient; arithmetic that differs between processes changes "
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
    receipt = dict(j_start=res.value_start, j_end=res.value, j_v_end=j_v_end, j_x_end=j_x_end,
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
