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

from dataclasses import dataclass, field, replace
import math

import numpy as np

_VHEAD_CACHE: dict = {}         # bounded (max 4 entries) cache of q0_average bare head scalar

N_DETERMINISTIC_PROBES = 1      # the largest v_q(G) (the head at q = 0) carried exactly; B_DESIGN section 9
VIRTUAL_SKETCH_TARGET = 256     # real orthonormalized virtual-band sketch dimension for n_vir > target
STOP_RULE = (5, 0.03)           # (iterates, relative decrease of J): speed campaign's default, notes/O.md line 1
RIDGE_REL = 1e-9                # lambda_q = RIDGE_REL tr(G_q) / N; inherited, tuned by nothing (B_DESIGN 9, 12)
OCC_TOL = 1e-6                  # an occupation within this of 0 or 1 is filled or empty, as GW's insulator test
TAU_DENOMINATOR = 48            # largest denominator a fractional translation is snapped to (exact fractions)
TAU_SNAP_TOL = 1e-6             # ... when it is this close: the space-group finder's own tolerance
DEVICE_FRACTION = 0.85          # share of a card the memory estimate may fill
DESCENT_OVERHEAD = 1.3          # NiO, 4224 points: 36.4 GB measured over 29 GB of the arrays below (one case)


def _refuse(name: str, got: str, want: str, why: str, fix: str):
    raise ValueError(f"GATE {name}: got: {got}; want: {want}; why: {why}; fix: {fix}")


NEAR_GAP_EV = 10.0            # the bands the tolerance speaks for: left bands above VBM - 10 eV (count_rule)
RY_EV = 13.605693122994


def near_gap_bands(energies, left, n_occ):
    """``(L,) bool``: the left bands whose k-mean energy lies above ``VBM - NEAR_GAP_EV``.

    ``energies (n_k, n_band) float64`` Ry on the band axis of the window hull (``RefineContext.energies``),
    ``left`` the left window and ``n_occ`` the occupied count on that axis.  ``None`` when the file carries no
    energies or the hull holds no occupied band (every left band then counts).
    """
    if energies is None:
        return None
    e = np.asarray(energies, dtype=np.float64)
    l0, l1 = (int(v) for v in left)
    if e.ndim != 2 or not 0 < int(n_occ) <= e.shape[1] or l1 > e.shape[1]:
        return None
    vbm = float(np.max(e[:, int(n_occ) - 1]))
    return np.mean(e[:, l0:l1], axis=0) > vbm - NEAR_GAP_EV / RY_EV


def orbit_mean(caps, k_class):
    """``caps (n_k, ...)`` averaged over the k of each class (``k_class (n_k,)`` labels), written to every k of it."""
    caps = np.asarray(caps, dtype=np.float64)
    labels = np.asarray(k_class)
    out = np.empty_like(caps)
    for c in np.unique(labels):
        sel = labels == c
        out[sel] = caps[sel].mean(axis=0)
    return out


def exchange_score(band_caps, near, *, q_weight_sum: float, k_class=None) -> dict:
    """The error of the fitted exchange of a point set, by k and band, as the refinement's probes see it (meV).

    ``band_caps (n_k, L, 3)`` of ``RefineValue``: per k and left band ``m`` the sums over q, occupied ``n`` and
    probes of ``|c|^2``, ``|c^|^2`` and ``Re conj(c) c^`` (``c^`` the fitted couplings).  The probes carry
    ``v_q(G)`` in Ry / Omega, so ``|Sigma_x|`` of ``(m, k)`` is ``col0 / sum_q w_q`` Ry and

        signed[k, m] = (col1 - col0) / sum_q w_q             (fitted - exact) |Sigma_x| of the band at k
        resid[k, m]  = (col0 - 2 col2 + col1) / sum_q w_q    Coulomb norm of the fit residual of its pairs

    ``J_x`` is ``sum resid / sum |Sigma_x|``: it holds the residual's size only.  ``signed`` also holds the cross
    term ``-2 Re <fit | v | residual>``, which the sum over all pairs cancels (so J cannot see it) and one band
    keeps; at J of 1e-5 it is 20 to 50 times the residual term.  ``k_class (n_k,)``: with one q per star the
    sums belong to ``(m, k)`` only after their mean over the orbit of k (labels of the k orbits under the
    operations of the q stars); ``None`` for the full q grid.  ``near (L,) bool`` picks the bands within
    ``NEAR_GAP_EV`` of the gap (``None``: all).  Returns, in meV, ``near_rms`` and ``near_max`` over k and the
    near bands (the quantity a GW run reports), ``near_kmean`` (rms over the near bands of the k-mean),
    ``all_rms``, ``near_resid`` (rms of ``resid``); ``near_sx`` (mean ``|Sigma_x|`` of the near bands, eV),
    ``near_bands`` and the array ``signed (n_k, L)``.  Probe noise adds to ``near_rms`` in quadrature.
    """
    caps = np.asarray(band_caps, dtype=np.float64)
    if k_class is not None:
        caps = orbit_mean(caps, k_class)
    scale = 1e3 * RY_EV / float(q_weight_sum)
    signed = scale * (caps[..., 1] - caps[..., 0])
    resid = scale * (caps[..., 0] - 2.0 * caps[..., 2] + caps[..., 1])
    n_l = caps.shape[1]
    sel = np.ones(n_l, dtype=bool) if near is None or not np.any(near) else np.asarray(near, dtype=bool)
    rms = lambda a: float(np.sqrt(np.mean(np.square(a)))) if a.size else 0.0
    return dict(near_rms=rms(signed[:, sel]), near_max=float(np.max(np.abs(signed[:, sel]))),
                near_kmean=rms(signed[:, sel].mean(axis=0)), all_rms=rms(signed), near_resid=rms(resid[:, sel]),
                near_sx=float(1e-3 * scale * np.mean(caps[:, sel, 0])), near_bands=int(np.count_nonzero(sel)),
                signed=signed)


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


def resolve_refine_probes(requested, n_q: int, n_g: int = 0) -> int:
    """Probe count per q: explicit ``requested`` when > 0, else 16 for compact spheres (``n_g <= 16384``,
    matching near-gap-score calibration) or adaptive ``max(8, min(16, ceil(64 / n_q)))`` for heavy cutoffs."""
    if requested is None or int(requested) <= 0:
        if 0 < int(n_g) <= 16384:
            return 16
        return max(8, min(16, int(math.ceil(64.0 / max(1, int(n_q))))))
    return int(requested)


def _target_k_axis(n: int) -> int:
    n = int(n)
    for d in (4, 3, 5, 6, 7, 8):
        if n > d and n % d == 0:
            return d
    return n


def _choose_refine_kgrid(kgrid, sym, shift=None) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Choose symmetry-preserving downsampled ``(kgrid_c, stride)`` for Coulomb refinement."""
    kg = tuple(int(v) for v in np.asarray(kgrid).reshape(-1)[:3])
    target = tuple(_target_k_axis(n) for n in kg)
    stride = tuple(kg[a] // target[a] for a in range(3))
    if stride == (1, 1, 1):
        return kg, (1, 1, 1)
    mats = getattr(sym, "sym_mats_k", None)
    if mats is not None:
        s_arr = np.asarray(mats, dtype=np.int64)
        active = getattr(sym, "active_symmetry_rows", None)
        if active is not None and s_arr.ndim == 3:
            s_arr = s_arr[np.asarray(active, dtype=np.int64)]
        if s_arr.ndim == 3 and s_arr.shape[1:] == (3, 3):
            target_arr = np.asarray(target, dtype=np.int64)
            if np.any((target_arr[None, :, None] * s_arr) % target_arr[None, None, :] != 0):
                return kg, (1, 1, 1)
            if shift is not None:
                sh = np.asarray(shift, dtype=np.float64).reshape(-1)[:3]
                if np.any(np.abs(sh) > 1e-12):
                    k0 = sh / np.asarray(kg, dtype=np.float64)
                    dk = ((np.einsum("sab,b->sa", s_arr.astype(np.float64), k0) - k0[None, :])
                          * target_arr.astype(np.float64)[None, :])
                    if np.any(np.abs(dk - np.rint(dk)) > 1e-9):
                        return kg, (1, 1, 1)
    return target, stride


def _build_virtual_sketch(nb_hull: int, l_top: int, *, target: int = VIRTUAL_SKETCH_TARGET,
                          seed: int = 0) -> np.ndarray | None:
    """Real orthonormalized sketch ``S (target, n_vir) float64`` for virtual bands ``[l_top, nb_hull)``."""
    n_vir = int(nb_hull) - int(l_top)
    r = int(target)
    if n_vir <= r or r <= 0:
        return None
    rng = np.random.default_rng(int(seed) + 20261207)
    q_sk, _ = np.linalg.qr(rng.standard_normal((n_vir, r)), mode="reduced")
    return np.ascontiguousarray(q_sk.T * np.sqrt(float(n_vir) / float(r)), dtype=np.float64)


def coulomb_table(deck, wfn, qpts, miller, *, kgrid: tuple[int, int, int] | None = None) -> np.ndarray:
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
                               CoulombGeometry, get_kernel, kgrid=kgrid)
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


def _kernel_vhead(get_kernel, sys_dim: int, geometry, kgrid: tuple[int, int, int], *,
                  analytic_sphere: bool = False) -> float:
    """Cached bare q -> 0 mini-BZ head average ``<v>_mBZ`` (Ry * bohr^3) for ``(sys_dim, geometry, kgrid)``."""
    bvec_bytes = np.ascontiguousarray(geometry.bvec, dtype=np.float64).tobytes()
    vhead_key = (int(sys_dim), bvec_bytes, float(geometry.cell_volume), tuple(int(v) for v in kgrid),
                 bool(analytic_sphere))
    vhead = _VHEAD_CACHE.get(vhead_key)
    if vhead is None:
        raw = get_kernel(sys_dim).q0_average(
            geometry, kgrid, epshead=1.0,
            **({"analytic_sphere": True} if analytic_sphere else {}))[0]
        vhead = float(np.real(complex(raw)))
        if len(_VHEAD_CACHE) >= 4:
            _VHEAD_CACHE.clear()
        _VHEAD_CACHE[vhead_key] = vhead
    return vhead


def _coulomb_values(deck, wfn, qpts, miller, sys_dim, compute_v_q_per_G, v_head_fn_in_V, CoulombGeometry,
                    get_kernel, *, kgrid: tuple[int, int, int] | None = None):
    """The body of :func:`coulomb_table` once the deck is accepted (same arguments; v in Ry / Omega)."""
    from gw.head_correction import resolve_head_override
    geometry = CoulombGeometry.from_wfn(wfn)
    kgrid_full = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
    kgrid = kgrid_full if kgrid is None else tuple(int(v) for v in kgrid)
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
        analytic_sphere = bool(deck.get("head_minibz_average", False))
        if vhead is None:
            vhead = _kernel_vhead(get_kernel, sys_dim, geometry, kgrid, analytic_sphere=analytic_sphere)
        elif kgrid != kgrid_full:
            use_sphere = analytic_sphere and int(sys_dim) == 3
            v_ref = _kernel_vhead(get_kernel, sys_dim, geometry, kgrid, analytic_sphere=use_sphere)
            v_full = _kernel_vhead(get_kernel, sys_dim, geometry, kgrid_full, analytic_sphere=use_sphere)
            if v_full > 0.0:
                vhead = complex(vhead) * (v_ref / v_full)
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


def q_stars_for_context(sym, rows, lattice, ctx: RefineContext):
    """``q_stars`` on the context's refinement grid (exact passthrough to :func:`q_stars` when un-downsampled)."""
    if ctx.coarse_k_idx is None or ctx.kgrid_refine == ctx.kgrid_full:
        return q_stars(sym, rows, lattice)
    from gw.qgrid_symmetry import resolve_qgrid_symmetry_tables
    res = resolve_qgrid_symmetry_tables(sym=sym, centroid_indices=np.asarray(rows, dtype=np.int32),
                                        lattice=lattice, context="Coulomb refinement q stars")
    n_qc = len(ctx.q_all)
    if not res.use_ibz:
        return np.arange(n_qc, dtype=np.int64), np.ones(n_qc, dtype=np.float64), False
    kg_f = np.asarray(ctx.kgrid_full, dtype=np.int64)
    kg_c = np.asarray(ctx.kgrid_refine, dtype=np.int64)
    stride = kg_f // kg_c
    node_c = np.rint(np.asarray(ctx.q_all, dtype=np.float64) * kg_c).astype(np.int64) % kg_c
    node_f = (node_c * stride) % kg_f
    parent_full = np.asarray(sym.irr_idx_q, dtype=np.int64)
    sym_nodes = getattr(sym, "kvecs_asints", None)
    if sym_nodes is not None:
        sn = np.asarray(sym_nodes, dtype=np.int64) % kg_f
        s_flat = np.ravel_multi_index(tuple(sn.T), tuple(kg_f))
        where_sym = np.full(int(kg_f.prod()), -1, dtype=np.int64)
        where_sym[s_flat] = np.arange(len(s_flat), dtype=np.int64)
        q_full_idx = where_sym[np.ravel_multi_index(tuple(node_f.T), tuple(kg_f))]
    else:
        q_full_idx = np.ravel_multi_index(tuple(node_f.T), tuple(kg_f))
    if np.any(q_full_idx < 0) or np.any(q_full_idx >= len(parent_full)):
        return np.arange(n_qc, dtype=np.int64), np.ones(n_qc, dtype=np.float64), False
    parent_c = parent_full[q_full_idx]
    _, first_idx, counts = np.unique(parent_c, return_index=True, return_counts=True)
    order = np.argsort(first_idx)
    reps = first_idx[order].astype(np.int64)
    weights = counts[order].astype(np.float64)
    if int(weights.sum()) != n_qc:
        return np.arange(n_qc, dtype=np.int64), np.ones(n_qc, dtype=np.float64), False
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


def refine_policy(args, wfn, deck, windows, fft_grid, group, n_points, mesh, *, strict: bool, sym=None):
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
        h0, h1 = min(l0, r0), max(l1, r1)
        nb_hull = h1 - h0
        left_rel = (l0 - h0, l1 - h0)
        right_rel = (r0 - h0, r1 - h0)
        kgrid_c, _ = _choose_refine_kgrid(kgrid, sym, shift=shift)
        n_k = int(np.prod(kgrid_c))
        n_occ_eff = occupied_count(wfn.occs) if (getattr(wfn, "occs", None) is not None and nb_hull > VIRTUAL_SKETCH_TARGET) else l1
        l_top = max(l1 - h0, n_occ_eff - h0)
        n_r_eff_cand = min(right_rel[1], l_top + VIRTUAL_SKETCH_TARGET) - right_rel[0]
        can_sketch = (
            right_rel[0] <= l_top
            and (nb_hull - l_top) > VIRTUAL_SKETCH_TARGET
            and (n_points is None
                 or n_k * (left_rel[1] - left_rel[0]) * n_r_eff_cand >= 4 * int(n_points))
        )
        nb_eff = (l_top + VIRTUAL_SKETCH_TARGET) if can_sketch else nb_hull
        n_right_eff = n_r_eff_cand if can_sketch else (r1 - r0)
        n_probes = resolve_refine_probes(getattr(args, "refine_probes", None), n_k, n_g=int(wfn.ngkmax))
        est = device_bytes_estimate(
            n_k=n_k, n_band=nb_eff, n_s=int(wfn.nspinor), n_g=int(wfn.ngkmax),
            n_points=int(n_points), n_q=n_k, n_probes=n_probes, n_left=l1 - l0, n_right=n_right_eff,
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
    rp = getattr(args, "refine_probes", None)
    if (rp is not None and int(rp) < 2) or int(args.refine_iterations) < 1:
        _refuse("refine_options", f"--refine-probes {rp}, --refine-iterations {args.refine_iterations}",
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
    """Shared host tables, wavefunction reader, and per-q-set probe cache across starts."""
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
    kgrid_full: tuple[int, int, int] = (1, 1, 1)
    kgrid_refine: tuple[int, int, int] = (1, 1, 1)
    coarse_k_idx: np.ndarray | None = None
    k_class: np.ndarray | None = None

    def release(self) -> None:
        """Drop cached problem couplings, host wavefunction references, and device refine caches."""
        self.by_q_key.clear()
        self.psi = None
        self.read_psi_G = None
        self.ibz_table = None
        from .refine_objective import release_refine_caches
        release_refine_caches()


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


def _sketch_psi_bands(arr: np.ndarray, l_top: int, s_vir: np.ndarray | None) -> np.ndarray:
    """Apply real virtual-band sketch ``s_vir (r_v, n_vir)`` to ``arr (..., nb_hull, ns, ng)``."""
    if s_vir is None:
        return arr
    r_v, n_vir = s_vir.shape
    lead = arr.shape[:-3]
    ns, ng = arr.shape[-2], arr.shape[-1]
    out = np.empty(lead + (l_top + r_v, ns, ng), dtype=np.complex128)
    out[..., :l_top, :, :] = arr[..., :l_top, :, :]
    vir = arr[..., l_top:, :, :]
    if not lead:
        out[l_top:] = (s_vir @ vir.reshape(n_vir, -1)).reshape(r_v, ns, ng)
    else:
        for idx in np.ndindex(lead):
            out[idx][l_top:] = (s_vir @ vir[idx].reshape(n_vir, -1)).reshape(r_v, ns, ng)
    return out


def _load_one_k_sketched(wfn, h0: int, h1: int, k_spec, l_top: int, s_vir: np.ndarray | None,
                         g_lo: int | None = None, g_hi: int | None = None) -> np.ndarray:
    """Load one k-point ``k_spec`` as ``(nb_eff, ns, ng_slice)`` with chunked virtual-band sketching."""
    nb_hull = int(h1) - int(h0)
    ns = int(wfn.nspinor)
    ng = int(wfn.ngkmax)
    sl = slice(g_lo, g_hi) if g_lo is not None else slice(None)
    ng_out = max(0, int(g_hi) - int(g_lo)) if g_lo is not None else ng
    if s_vir is None:
        if g_lo is None:
            return _load_host_free_dev(wfn, bands=(h0, h1), k=k_spec)[0]
        out = np.zeros((nb_hull, ns, ng_out), dtype=np.complex128)
        b_chunk = min(nb_hull, max(1, (256 << 20) // max(1, ns * ng * 16)))
        for b0 in range(h0, h1, b_chunk):
            b1 = min(b0 + b_chunk, h1)
            slab = _load_host_free_dev(wfn, bands=(b0, b1), k=k_spec)
            if ng_out > 0:
                out[b0 - h0:b1 - h0] = slab[0, :, :, sl]
            del slab
        return out
    r_v = int(s_vir.shape[0])
    out = np.zeros((l_top + r_v, ns, ng_out), dtype=np.complex128)
    b_chunk = min(nb_hull, max(1, (256 << 20) // max(1, ns * ng * 16)))
    h_mid = int(h0) + int(l_top)
    for b0 in range(h0, h_mid, b_chunk):
        b1 = min(b0 + b_chunk, h_mid)
        slab = _load_host_free_dev(wfn, bands=(b0, b1), k=k_spec)
        if ng_out > 0:
            out[b0 - h0:b1 - h0] = slab[0, :, :, sl]
        del slab
    for b0 in range(h_mid, h1, b_chunk):
        b1 = min(b0 + b_chunk, h1)
        slab = _load_host_free_dev(wfn, bands=(b0, b1), k=k_spec)
        if ng_out > 0:
            sub = slab[0, :, :, sl].reshape(b1 - b0, -1)
            out[l_top:] += (s_vir[:, b0 - h_mid:b1 - h_mid] @ sub).reshape(r_v, ns, ng_out)
        del slab
    return out


def _restrict_ibz_table_to_coarse(tbl, used_irr_full: np.ndarray, keep_k: np.ndarray):
    """Restrict a full-BZ ``IBZKTable`` to coarse k-indices ``keep_k``; returns ``(tbl_c, used_irr_c)`` or ``(None, None)``."""
    if tbl is None:
        return None, None
    keep = np.asarray(keep_k, dtype=np.int64)
    full_to_c = {int(kf): ic for ic, kf in enumerate(keep)}
    p_full_for_keep = tbl.k_to_ibz[keep]
    if not all(int(tbl.parent_k[int(p)]) in full_to_c for p in p_full_for_keep):
        return None, None
    used_p, k_to_ibz_c = np.unique(p_full_for_keep, return_inverse=True)
    nk_c, nk_ibz_c = int(keep.size), int(used_p.size)
    if nk_ibz_c >= nk_c:
        return None, None
    parent_k_c = np.array([full_to_c[int(tbl.parent_k[int(p)])] for p in used_p], dtype=np.int32)
    used_irr_c = np.asarray(used_irr_full, dtype=np.int64)[used_p]
    r_grp, tau_grp, trs_grp, kp_grp, g2u, d_grp = (
        tbl.R_grp, tbl.tau_grp, tbl.trs_grp, tbl.k_perm_grp, tbl.grp_to_uniq, tbl.D_spin_grp,
    )
    if kp_grp is not None:
        if all(int(kp_grp[g, int(kf)]) in full_to_c for g in range(len(kp_grp)) for kf in keep):
            kp_grp = np.array(
                [[full_to_c[int(kp_grp[g, int(kf)])] for kf in keep] for g in range(len(kp_grp))],
                dtype=np.int32,
            )
        else:
            r_grp = tau_grp = trs_grp = kp_grp = g2u = d_grp = None
    tbl_c = replace(
        tbl,
        nk=nk_c, nk_ibz=nk_ibz_c, parent_k=parent_k_c, k_to_ibz=k_to_ibz_c.astype(np.int32),
        R_k=np.ascontiguousarray(tbl.R_k[keep]), tau_k=np.ascontiguousarray(tbl.tau_k[keep]),
        is_trs=np.ascontiguousarray(tbl.is_trs[keep]), D_spin=np.ascontiguousarray(tbl.D_spin[keep]),
        u_blocks=[tbl.u_blocks[int(kf)] for kf in keep],
        k_to_uniq=np.ascontiguousarray(tbl.k_to_uniq[keep]),
        k_parent_vec=np.ascontiguousarray(tbl.k_parent_vec[keep]),
        R_grp=r_grp, tau_grp=tau_grp, trs_grp=trs_grp, k_perm_grp=kp_grp,
        grp_to_uniq=g2u, D_spin_grp=d_grp,
        ibz_kg0_phase=(None if tbl.ibz_kg0_phase is None else np.ascontiguousarray(tbl.ibz_kg0_phase[keep])),
    )
    return tbl_c, used_irr_c


def _sketch_ibz_table(tbl, nb_eff: int, l_top: int):
    """Adapt ``IBZKTable`` to real virtual-band sketching (exact parent->child unfold; clears G_q Reynolds)."""
    if tbl is None:
        return None
    if not getattr(tbl, "is_sym_exact", False):
        if any(blks is not None and any(b1 > l_top for _, b1, _ in blks) for blks in tbl.u_blocks):
            return None
        new_u = list(tbl.u_blocks)
    else:
        new_u = []
        for blks in tbl.u_blocks:
            if blks is None:
                new_u.append(None)
                continue
            if (len(blks) > 0
                    and all(b1 - b0 == 1 and b0 == idx for idx, (b0, b1, _) in enumerate(blks))
                    and all(abs(complex(u[0, 0]) - complex(blks[0][2][0, 0])) <= 1e-13 for _, _, u in blks)):
                blk1 = np.array([[complex(blks[0][2][0, 0])]], dtype=np.complex128)
                new_u.append([(b, b + 1, blk1) for b in range(int(nb_eff))])
            else:
                return None
    return replace(
        tbl, nb=int(nb_eff), u_blocks=new_u,
        R_grp=None, tau_grp=None, trs_grp=None, k_perm_grp=None,
        grp_to_uniq=None, D_spin_grp=None,
    )


def _match_stash_parents(preloaded_psi: dict | None, wanted_parents: np.ndarray,
                         h0: int, h1: int) -> np.ndarray | None:
    """Return stash slot indices for ``wanted_parents`` if ``preloaded_psi`` covers ``[h0, h1)`` and all parents."""
    if preloaded_psi is None or not preloaded_psi.get("shards"):
        return None
    if not (int(preloaded_psi["union_lo"]) <= int(h0) and int(h1) <= int(preloaded_psi["union_hi"])):
        return None
    stash_parents = np.asarray(preloaded_psi["parents"], dtype=np.int64)
    pos = {int(p): i for i, p in enumerate(stash_parents)}
    wanted = np.asarray(wanted_parents, dtype=np.int64)
    if not all(int(p) in pos for p in wanted):
        return None
    return np.array([pos[int(p)] for p in wanted], dtype=np.int64)


def _make_sharded_ibz_reader(wfn, used_irr: np.ndarray, ibz_table, h0: int, h1: int,
                             miller: np.ndarray, live: np.ndarray, kpts: np.ndarray,
                             mesh, preloaded_psi: dict | None = None, *,
                             k_indices: np.ndarray | None = None,
                             l_top: int = 0, s_vir: np.ndarray | None = None):
    """Build an ``O(WFN_ibz / P)`` ng-sharded host IBZ reader (plus 1-slot lazy fallback for full-k reads)."""
    import jax
    from wfn_loader import IBZRows
    from .refine_objective import _load_sketched_sharded_gpu, _reshard_stash_to_local_host

    nk_ibz = int(ibz_table.nk_ibz)
    nb_hull = int(h1) - int(h0)
    nb_eff = l_top + int(s_vir.shape[0]) if s_vir is not None else nb_hull
    ns = int(wfn.nspinor)
    ng = int(wfn.ngkmax)
    n_dev = int(mesh.devices.size)
    ng_pad = -(-ng // n_dev) * n_dev
    ng_loc = ng_pad // n_dev
    local_ords = _process_local_device_ordinals(mesh)
    g_lo = local_ords[0] * ng_loc
    g_hi = min(ng, (local_ords[-1] + 1) * ng_loc)

    stash_slots = _match_stash_parents(preloaded_psi, used_irr, h0, h1)
    if stash_slots is not None:
        if jax.process_count() == 1:
            psi_full = _reshard_stash_to_local_host(
                preloaded_psi, h0, h1, mesh, "full", parent_slots=stash_slots)
            preloaded_psi.clear()
            psi_ng = np.ascontiguousarray(psi_full[:, :, :, g_lo:g_hi])
            del psi_full
        else:
            psi_ng, g_lo, g_hi = _reshard_stash_to_local_host(
                preloaded_psi, h0, h1, mesh, "ng", parent_slots=stash_slots)
            preloaded_psi.clear()
        if s_vir is not None:
            psi_ng = _sketch_psi_bands(psi_ng, l_top, s_vir)
    elif hasattr(wfn, "load") and getattr(wfn, "_mesh", None) is not None and int(wfn._mesh.devices.size) == n_dev:
        psi_ng, g_lo, g_hi = _load_sketched_sharded_gpu(
            wfn, h0, h1, IBZRows(tuple(int(x) for x in used_irr)), nk_ibz, l_top, s_vir, mesh, "ng")
    else:
        psi_ng = np.zeros((nk_ibz, nb_eff, ns, max(0, g_hi - g_lo)), dtype=np.complex128)
        for p_slot, raw_k in enumerate(used_irr):
            psi_ng[p_slot] = _load_one_k_sketched(
                wfn, h0, h1, IBZRows((int(raw_k),)), l_top, s_vir, g_lo=g_lo, g_hi=g_hi)

    parent_map = {int(ibz_table.parent_k[p]): p for p in range(nk_ibz)}
    raw_by_slot = [int(x) for x in used_irr]
    lazy_slot: dict[int, np.ndarray] = {}

    def _read_full_k(ki: int) -> np.ndarray:
        if g_lo == 0 and g_hi == ng:
            p_slot = parent_map.get(ki)
            if p_slot is not None:
                return psi_ng[p_slot]
            return _unfold_child_psi_G(psi_ng, ibz_table, ki, miller, live, kpts)
        hit = lazy_slot.get(ki)
        if hit is not None:
            return hit
        p_slot = parent_map.get(ki)
        if p_slot is not None:
            arr = _load_one_k_sketched(wfn, h0, h1, IBZRows((raw_by_slot[p_slot],)), l_top, s_vir)
        else:
            wfn_k = ki if k_indices is None else int(k_indices[ki])
            arr = _load_one_k_sketched(wfn, h0, h1, [wfn_k], l_top, s_vir)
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

    _read_psi_ibz_sharded.psi_shape = (nb_eff, ns, ng)
    _read_psi_ibz_sharded.read_slice = _read_slice
    return psi_ng, _read_psi_ibz_sharded


def _make_sharded_full_reader(wfn, nk: int, h0: int, h1: int, mesh, *,
                              preloaded_psi: dict | None = None,
                              can_use_stash: bool = False,
                              stash_slots: np.ndarray | None = None,
                              k_indices: np.ndarray | None = None,
                              l_top: int = 0, s_vir: np.ndarray | None = None):
    """Build an ``O(WFN / P)`` k-sharded host full-BZ reader (plus 1-slot lazy fallback)."""
    import jax
    from .refine_objective import _load_sketched_sharded_gpu, _reshard_stash_to_local_host

    nb_hull = int(h1) - int(h0)
    nb_eff = l_top + int(s_vir.shape[0]) if s_vir is not None else nb_hull
    ns = int(wfn.nspinor)
    ng = int(wfn.ngkmax)
    n_dev = int(mesh.devices.size)
    local_ords = _process_local_device_ordinals(mesh)
    if stash_slots is None and can_use_stash:
        wanted = np.arange(nk, dtype=np.int64) if k_indices is None else np.asarray(k_indices, dtype=np.int64)
        stash_slots = _match_stash_parents(preloaded_psi, wanted, h0, h1)

    nk_pad = -(-nk // n_dev) * n_dev
    nk_loc = nk_pad // n_dev
    local_ks = sorted({k for oi in local_ords for k in range(oi * nk_loc, min(nk, (oi + 1) * nk_loc))})
    if stash_slots is not None:
        if jax.process_count() == 1:
            psi_full = _reshard_stash_to_local_host(
                preloaded_psi, h0, h1, mesh, "full", parent_slots=stash_slots)
            preloaded_psi.clear()
            k_cache = {ki: _sketch_psi_bands(np.ascontiguousarray(psi_full[ki]), l_top, s_vir) for ki in local_ks}
            del psi_full
        else:
            raw_cache = _reshard_stash_to_local_host(
                preloaded_psi, h0, h1, mesh, "k", parent_slots=stash_slots)
            preloaded_psi.clear()
            k_cache = ({ki: _sketch_psi_bands(v, l_top, s_vir) for ki, v in raw_cache.items()}
                       if s_vir is not None else raw_cache)
    elif hasattr(wfn, "load") and getattr(wfn, "_mesh", None) is not None and int(wfn._mesh.devices.size) == n_dev:
        k_spec = "full_bz" if k_indices is None else [int(x) for x in k_indices]
        k_cache = _load_sketched_sharded_gpu(wfn, h0, h1, k_spec, nk, l_top, s_vir, mesh, "k")
    else:
        k_cache = {}
        for ki in local_ks:
            wfn_k = ki if k_indices is None else int(k_indices[ki])
            k_cache[ki] = _load_one_k_sketched(wfn, h0, h1, [wfn_k], l_top, s_vir)

    lazy_other: dict[int, np.ndarray] = {}

    def _read_psi_k_sharded(k):
        ki = int(k)
        hit = k_cache.get(ki)
        if hit is not None:
            return hit
        hit = lazy_other.get(ki)
        if hit is not None:
            return hit
        wfn_k = ki if k_indices is None else int(k_indices[ki])
        arr = _load_one_k_sketched(wfn, h0, h1, [wfn_k], l_top, s_vir)
        lazy_other.clear()
        lazy_other[ki] = arr
        return arr

    _read_psi_k_sharded.psi_shape = (nb_eff, ns, ng)
    return k_cache, _read_psi_k_sharded


def prepare_refine_context(args, wfn, sym, fft_grid, *, group, windows, deck, mesh, log,
                           preloaded_psi: dict | None = None,
                           downsample_k: bool = True, sketch_virtual: bool = True,
                           n_points: int | None = None) -> RefineContext:
    """Build a reusable :class:`RefineContext` shared across all ``n_starts``.

    Loads only the ``nk_ibz`` parent wavefunctions via ``wfn_loader.IBZRows`` and builds ``IBZKTable`` directly
    from ``SymMaps`` (< 1 ms, zero full-BZ WFN scan/load) whenever supported; falls back cleanly to ``k="full_bz"``.
    Applies symmetry-preserving k-grid downsampling (``downsample_k``) and real orthonormalized virtual-band
    sketching (``sketch_virtual``) while keeping 100% exact plane waves.
    For large WFNs (``> 1 GiB``) at ``n_dev > 1``, loads only each rank's local ``k``- or ``ng``-slice
    (``O(WFN / P)`` host RAM) and reuses ``preloaded_psi`` from ``sampling_metric`` when available.
    """
    import jax
    from common.gvec_fft_box import box_cells_to_miller, refuse_nyquist_slots, refuse_residue_overflow
    from symmetry_maps import fine_lattice
    from wfn_loader import IBZRows

    from .refine_objective import _load_sketched_sharded_gpu, _reshard_stash_to_local_host, build_ibz_k_table_from_sym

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
    kpts_full = grid_kpoints(kvecs_full, kgrid, shift)
    k_node_dev = float(np.max(np.abs(kvecs_full - kpts_full)))

    kgrid_c, stride = _choose_refine_kgrid(kgrid, sym, shift=shift) if downsample_k else (kgrid, (1, 1, 1))
    coarse_k_idx = None
    if stride != (1, 1, 1):
        kg_arr_i = np.asarray(kgrid, dtype=np.int64)
        st_arr_i = np.asarray(stride, dtype=np.int64)
        node_full = np.rint(kpts_full * kg_arr_i - shift).astype(np.int64) % kg_arr_i
        keep_k = np.flatnonzero(np.all(node_full % st_arr_i == 0, axis=1))
        if keep_k.size == int(np.prod(kgrid_c)):
            coarse_k_idx = keep_k.astype(np.int64)
        else:
            kgrid_c, stride = kgrid, (1, 1, 1)
    kpts = kpts_full if coarse_k_idx is None else np.ascontiguousarray(kpts_full[coarse_k_idx])
    if coarse_k_idx is not None and log is not None:
        log.info(f"  [refine] k-grid downsample: {kgrid} -> {kgrid_c} "
                 f"(stride {stride}, nk {len(kpts_full)} -> {len(kpts)})")

    n_occ = occupied_count(wfn.occs)
    (l0, l1), (r0, r1) = windows
    h0, h1 = min(l0, r0), max(l1, r1)
    nb_hull = h1 - h0
    left_rel = (l0 - h0, l1 - h0)
    right_rel = (r0 - h0, r1 - h0)
    n_occ_rel = n_occ - h0

    l_top = max(int(left_rel[1]), int(n_occ_rel))
    s_vir = None
    if sketch_virtual and right_rel[0] <= l_top:
        s_cand = _build_virtual_sketch(nb_hull, l_top, seed=int(getattr(args, "seed", 0)))
        if s_cand is not None:
            n_l = int(left_rel[1]) - int(left_rel[0])
            n_r_eff = min(int(right_rel[1]), l_top + int(s_cand.shape[0])) - int(right_rel[0])
            pair_dim = len(kpts) * n_l * n_r_eff
            if n_points is not None and pair_dim < 4 * int(n_points):
                if log is not None:
                    log.info(f"  [refine] virtual-band sketch skipped: pair dim {pair_dim} "
                             f"< 4 * {int(n_points)} points")
            else:
                s_vir = s_cand
    nb_eff = l_top + int(s_vir.shape[0]) if s_vir is not None else nb_hull
    right_rel_eff = (right_rel[0], min(right_rel[1], nb_eff)) if s_vir is not None else right_rel
    if s_vir is not None and log is not None:
        log.info(f"  [refine] virtual-band sketch: [0..{l_top}) exact + [{l_top}..{nb_hull}) -> "
                 f"{s_vir.shape[0]} (nb {nb_hull} -> {nb_eff})")

    cells = np.asarray(wfn.box_index(k="full_bz"))
    refuse_nyquist_slots(cells, fft_grid, "kmeans_cli --refine coulomb")
    miller, live = box_cells_to_miller(cells, fft_grid)
    if coarse_k_idx is not None:
        miller = np.ascontiguousarray(miller[coarse_k_idx])
        live = np.ascontiguousarray(live[coarse_k_idx])

    energies = None
    el_ibz_full = None
    wfn_el = getattr(wfn, "energies", None)
    irr_idx_k = getattr(sym, "irr_idx_k", None)
    sym_idx_k = getattr(sym, "sym_idx_k", None)
    if wfn_el is not None and irr_idx_k is not None:
        el_np = np.asarray(wfn_el, dtype=np.float64)
        irr_k = np.asarray(irr_idx_k, dtype=np.int64)
        if el_np.ndim == 3 and el_np.shape[0] >= 1 and el_np.shape[2] >= h1:
            e_hi = (h0 + l_top) if s_vir is not None else h1
            energies = np.ascontiguousarray(el_np[0, irr_k, h0:e_hi])
            if coarse_k_idx is not None:
                energies = np.ascontiguousarray(energies[coarse_k_idx])
            used_irr_el = np.unique(irr_k)
            el_ibz_full = np.ascontiguousarray(el_np[0, used_irr_el])
    k_class = (
        np.ascontiguousarray(np.asarray(irr_idx_k, dtype=np.int64)[coarse_k_idx])
        if (irr_idx_k is not None and coarse_k_idx is not None)
        else (np.ascontiguousarray(np.asarray(irr_idx_k, dtype=np.int64))
              if irr_idx_k is not None else None)
    )

    trs_allowed = bool(getattr(sym, "trs_allowed", False))
    n_dev = int(mesh.devices.size)
    ns_wfn = int(wfn.nspinor)
    ng_wfn = int(wfn.ngkmax)
    ibz_table = None
    psi = None
    read_psi_G = None
    if irr_idx_k is not None and sym_idx_k is not None:
        used_irr = np.unique(np.asarray(irr_idx_k, dtype=np.int64))
        if len(used_irr) < len(kpts_full):
            try:
                ibz_sel = IBZRows(tuple(int(x) for x in used_irr))
                k_raw_stored = np.asarray(wfn.kvecs(k=ibz_sel), dtype=np.float64)
                kg_arr = np.asarray(kgrid, dtype=np.float64)
                k_raw_exact = (np.rint(k_raw_stored * kg_arr - shift) + shift) / kg_arr
                ibz_table = build_ibz_k_table_from_sym(
                    sym, kpts_full, left_rel, right_rel, n_occ_rel, nb_hull,
                    nspinor=ns_wfn, k_raw_exact=k_raw_exact,
                    energies_full=el_ibz_full, h0=h0,
                )
                used_irr_use = used_irr
                if ibz_table is not None and coarse_k_idx is not None:
                    ibz_table, used_irr_use = _restrict_ibz_table_to_coarse(ibz_table, used_irr, coarse_k_idx)
                if ibz_table is not None and s_vir is not None:
                    ibz_table = _sketch_ibz_table(ibz_table, nb_eff, l_top)
                if ibz_table is not None:
                    ibz_sel_use = IBZRows(tuple(int(x) for x in used_irr_use))
                    ibz_bytes = int(ibz_table.nk_ibz) * nb_eff * ns_wfn * ng_wfn * 16
                    if n_dev > 1 and ibz_bytes > _SHARD_HOST_WFN_BYTES:
                        psi, read_psi_G = _make_sharded_ibz_reader(
                            wfn, used_irr_use, ibz_table, h0, h1, miller, live, kpts, mesh,
                            preloaded_psi=preloaded_psi, k_indices=coarse_k_idx, l_top=l_top, s_vir=s_vir)
                    else:
                        stash_slots = _match_stash_parents(preloaded_psi, used_irr_use, h0, h1)
                        has_col_load = (hasattr(wfn, "load") and getattr(wfn, "_mesh", None) is not None
                                        and int(wfn._mesh.devices.size) == n_dev)
                        if stash_slots is not None:
                            psi = _reshard_stash_to_local_host(
                                preloaded_psi, h0, h1, mesh, "full", parent_slots=stash_slots)
                            preloaded_psi.clear()
                            if s_vir is not None:
                                psi = _sketch_psi_bands(psi, l_top, s_vir)
                        elif (s_vir is not None or jax.process_count() > 1) and has_col_load:
                            psi = _load_sketched_sharded_gpu(
                                wfn, h0, h1, ibz_sel_use, int(ibz_table.nk_ibz), l_top, s_vir, mesh, "full")
                        elif s_vir is not None:
                            psi = np.empty((int(ibz_table.nk_ibz), nb_eff, ns_wfn, ng_wfn), dtype=np.complex128)
                            for p_slot, raw_k in enumerate(used_irr_use):
                                psi[p_slot] = _load_one_k_sketched(
                                    wfn, h0, h1, IBZRows((int(raw_k),)), l_top, s_vir)
                        else:
                            psi = _load_host_free_dev(wfn, bands=(h0, h1), k=ibz_sel_use)
                        parent_map = {int(ibz_table.parent_k[p]): p for p in range(ibz_table.nk_ibz)}

                        def _read_psi_ibz(k):
                            ki = int(k)
                            slot = parent_map.get(ki)
                            if slot is not None:
                                return psi[slot]
                            return _unfold_child_psi_G(psi, ibz_table, ki, miller, live, kpts)

                        _read_psi_ibz.psi_shape = (nb_eff, ns_wfn, ng_wfn)
                        read_psi_G = _read_psi_ibz
            except (TypeError, ValueError, KeyError, AttributeError):
                ibz_table = None
                psi = None
                read_psi_G = None

    if read_psi_G is None:
        # Full-BZ path (|G|=1 supercells, nosym CrI3, coarse fallback, or loader lacking IBZRows)
        nk_use = len(kpts)
        full_bytes = nk_use * nb_eff * ns_wfn * ng_wfn * 16
        wanted_full_k = np.arange(len(kpts_full), dtype=np.int64) if coarse_k_idx is None else coarse_k_idx
        full_stash_slots = None
        if (preloaded_psi is not None and bool(preloaded_psi.get("shards"))
                and irr_idx_k is not None and sym_idx_k is not None
                and int(wfn.nkpts) == len(kpts_full)
                and np.array_equal(np.asarray(irr_idx_k, dtype=np.int64), np.arange(len(kpts_full)))
                and np.all(np.asarray(sym_idx_k, dtype=np.int64) == 0)):
            full_stash_slots = _match_stash_parents(preloaded_psi, wanted_full_k, h0, h1)
        if n_dev > 1 and full_bytes > _SHARD_HOST_WFN_BYTES:
            psi, read_psi_G = _make_sharded_full_reader(
                wfn, nk_use, h0, h1, mesh, preloaded_psi=preloaded_psi,
                can_use_stash=(full_stash_slots is not None), stash_slots=full_stash_slots,
                k_indices=coarse_k_idx, l_top=l_top, s_vir=s_vir)
        else:
            has_col_load = (hasattr(wfn, "load") and getattr(wfn, "_mesh", None) is not None
                            and int(wfn._mesh.devices.size) == n_dev)
            if full_stash_slots is not None:
                psi = _reshard_stash_to_local_host(
                    preloaded_psi, h0, h1, mesh, "full", parent_slots=full_stash_slots)
                preloaded_psi.clear()
                if s_vir is not None:
                    psi = _sketch_psi_bands(psi, l_top, s_vir)
            elif (s_vir is not None or jax.process_count() > 1) and has_col_load:
                k_spec_f = "full_bz" if coarse_k_idx is None else [int(x) for x in coarse_k_idx]
                psi = _load_sketched_sharded_gpu(wfn, h0, h1, k_spec_f, nk_use, l_top, s_vir, mesh, "full")
            elif s_vir is not None:
                psi = np.empty((nk_use, nb_eff, ns_wfn, ng_wfn), dtype=np.complex128)
                for ki in range(nk_use):
                    wfn_k = ki if coarse_k_idx is None else int(coarse_k_idx[ki])
                    psi[ki] = _load_one_k_sketched(wfn, h0, h1, [wfn_k], l_top, s_vir)
            elif coarse_k_idx is not None:
                psi = _load_host_free_dev(wfn, bands=(h0, h1), k=[int(x) for x in coarse_k_idx])
            else:
                psi = _load_host_free_dev(wfn, bands=(h0, h1), k="full_bz")

            def _read_psi_k(k):
                return psi[int(k)]

            _read_psi_k.psi_shape = (nb_eff, ns_wfn, ng_wfn)
            read_psi_G = _read_psi_k
    if preloaded_psi is not None:
        preloaded_psi.clear()

    shift_c = shift / np.asarray(stride, dtype=np.float64)
    kq_all, q_all = _pair_q_table(kpts, kgrid_c, shift_c)
    probe_miller_all = _probe_sphere(fft_grid)
    avec = np.asarray(wfn.avec, dtype=np.float64) * float(wfn.alat)                  # bohr, rows = a_i
    sym_group = None
    if len(Rinv) > 1:
        R_mat = np.rint(np.linalg.inv(np.asarray(Rinv, dtype=np.float64))).astype(np.int64)
        sym_group = (R_mat, np.asarray(Rinv, dtype=np.int64), np.asarray(tau, dtype=np.float64), avec)
    k_hint = (
        (np.asarray(irr_idx_k, dtype=np.int32), np.asarray(sym_idx_k, dtype=np.int32))
        if (coarse_k_idx is None and irr_idx_k is not None and sym_idx_k is not None)
        else None
    )
    fine = fine_lattice(fft_grid, Rinv, tau)
    refuse_residue_overflow(fft_grid, fine, "kmeans_cli --refine coulomb")              # int32 phase residues
    return RefineContext(
        Rinv=Rinv, tau=tau, kpts=kpts, k_node_dev=k_node_dev,
        left_rel=left_rel, right_rel=right_rel_eff, n_occ_rel=n_occ_rel,
        psi=psi, read_psi_G=read_psi_G, miller=miller, live=live,
        kq_all=kq_all, q_all=q_all, probe_miller_all=probe_miller_all,
        avec=avec, sym_group=sym_group, energies=energies, k_hint=k_hint, fine=fine,
        trs_allowed=trs_allowed, ibz_table=ibz_table,
        kgrid_full=kgrid, kgrid_refine=kgrid_c, coarse_k_idx=coarse_k_idx, k_class=k_class,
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
        probe projections, and device caches across starts.

    Returns ``SimpleNamespace(rows (N, 3) int64, lattice (M1, M2, M3), receipt dict)``; ``rows`` keep the input
    order and N.  Refuses (B_DESIGN section 8): ``refine_density_mode``, ``refine_wfn_kgrid``,
    ``refine_occupations``, ``refine_coulomb_settings``, ``centroid_orbit_closure`` (input not closed under
    ``group``; or the result not closed under the wavefunction's operations when the input was),
    ``refine_point_count``, ``refine_not_converged``.
    """
    import time
    from types import SimpleNamespace

    from symmetry_maps import CLOSURE_TOL_DEFAULT, verify_centroid_orbit_closure

    from .refine_descent import refine_points_device
    from .refine_objective import RefineProblem, band_caps
    from .refine_probes import draw_probes, project_probes

    t0 = time.perf_counter()
    ctx = (prepare_refine_context(args, wfn, sym, fft_grid, group=group, windows=windows, deck=deck, mesh=mesh, log=log,
                                  n_points=int(len(rows)))
           if context is None else context)
    Rinv, tau, fine = ctx.Rinv, ctx.tau, ctx.fine

    # q: one per star (service-certified operations) or all; v_q(G) of the GW run on the box sphere
    qs, weights, use_ibz = q_stars_for_context(sym, rows, fft_grid, ctx)
    n_probe = resolve_refine_probes(getattr(args, "refine_probes", None), len(ctx.q_all), n_g=int(wfn.ngkmax))
    q_key = (bool(use_ibz), tuple(int(x) for x in qs), int(n_probe))
    cached = ctx.by_q_key.get(q_key)
    if cached is not None:
        qs, weights, use_ibz, n_g, problem, _ = cached
        t_probe = 0.0
    else:
        v = coulomb_table(deck, wfn, ctx.q_all[qs], ctx.probe_miller_all, kgrid=ctx.kgrid_refine)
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
        couplings = project_probes(problem, ctx.q_all[qs], probe_miller, xi, fft_grid=fft_grid, mesh=mesh,
                                   keep_padded=True)
        problem = problem._replace(couplings=couplings)
        t_probe = time.perf_counter() - t_p0
        ctx.by_q_key[q_key] = (qs, weights, use_ibz, n_g, problem, t_probe)

    # GPU-resident L-BFGS descent on the fine invariant lattice (zero per-iteration host syncs)
    use_orbit_grad = len(Rinv) > 1
    t_desc = time.perf_counter()
    res, j_v_end, j_x_end = refine_points_device(
        problem, rows, fft_grid, Rinv, tau, ctx.avec, mesh=mesh, fine_lattice=fine,
        max_iters=int(args.refine_iterations), stop=STOP_RULE, accept_cap=accept_cap, orbit_grad=use_orbit_grad)
    caps_end = band_caps(problem, res.rows, res.lattice, mesh=mesh, ibz=True)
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
    # the exchange error of the result, band by band, as the probes see it (one forward pass on res.rows)
    k_class = None
    if use_ibz:
        if ctx.k_class is not None and len(ctx.k_class) == len(ctx.kpts):
            k_class = ctx.k_class
        elif ctx.k_hint is not None and len(ctx.k_hint[0]) == len(ctx.kpts):
            k_class = np.asarray(ctx.k_hint[0])
        else:
            k_class = np.zeros(len(ctx.kpts), dtype=np.int64)
    score = exchange_score(caps_end, near_gap_bands(ctx.energies, ctx.left_rel, ctx.n_occ_rel),
                           q_weight_sum=float(np.sum(weights)), k_class=k_class)
    receipt = dict(j_start=res.value_start, j_end=res.value, j_v_end=j_v_end, j_x_end=j_x_end,
                   evals=res.n_evals, iterates=len(hist) - 1,
                   last_decrease=float(last), stop=res.stop, probes=(n_probe - N_DETERMINISTIC_PROBES, N_DETERMINISTIC_PROBES),
                   q_eval=len(qs), n_q=len(ctx.q_all), use_ibz=use_ibz, seed=int(args.seed), sys_dim=int(deck["sys_dim"]),
                   n_g=n_g, lattice=tuple(res.lattice), closed_wfn_ops=bool(verdict[1].closed),
                   n_wfn_ops=n_tran, n_set_ops=int(len(Rinv)), seconds=time.perf_counter() - t0,
                   seconds_probes=t_probe, seconds_descent=t_desc,
                   k_node_dev=ctx.k_node_dev,
                   x_near=score["near_rms"], x_near_max=score["near_max"], x_near_kmean=score["near_kmean"],
                   x_all=score["all_rms"], x_near_resid=score["near_resid"], x_near_sx=score["near_sx"],
                   x_near_bands=score["near_bands"], x_signed=score["signed"])
    log.info(f"  [refine] J {res.value_start:.6e} -> {res.value:.6e} in {res.n_evals} evaluations "
             f"({len(hist) - 1} iterates, stopped by: {res.stop}; last {STOP_RULE[0]}-iterate decrease {last:.3g}, "
             f"rule < {STOP_RULE[1]:g}); "
             f"probes {n_probe - N_DETERMINISTIC_PROBES}+{N_DETERMINISTIC_PROBES} on {n_g} G, "
             f"q {len(qs)}/{len(ctx.q_all)} ({'stars of the certified operations' if use_ibz else 'full grid'}), "
             f"sys_dim {int(deck['sys_dim'])}; lattice {res.lattice}; closed under the {n_tran} wavefunction "
             f"operations: {verdict[1].closed}; {receipt['seconds']:.1f} s (probes {t_probe:.1f} s, "
             f"descent {t_desc:.1f} s); stored k off the grid nodes by at most {receipt['k_node_dev']:.2e}")
    log.info(f"  [refine] exchange error by the probes: {score['near_rms']:.2f} meV rms (max {score['near_max']:.2f}) "
             f"over k and the {score['near_bands']} left bands within {NEAR_GAP_EV:g} eV of the gap (mean |Sigma_x| "
             f"{score['near_sx']:.2f} eV; rms of the k-means {score['near_kmean']:.2f}), {score['all_rms']:.2f} meV "
             f"over all {score['signed'].shape[1]}; residual norm of the near-gap bands {score['near_resid']:.3f} meV")
    return SimpleNamespace(rows=res.rows, lattice=tuple(res.lattice), receipt=receipt)


def receipt_line(receipt) -> str:
    """The provenance line the refined centroid file carries (one line, after the selection's header)."""
    return (f"refine: coulomb J {receipt['j_start']:.6e} -> {receipt['j_end']:.6e}, {receipt['evals']} evaluations, "
            f"{receipt['iterates']} iterates, stopped by: {receipt['stop']}, last {STOP_RULE[0]}-iterate decrease "
            f"{receipt['last_decrease']:.3g} (rule < {STOP_RULE[1]:g}), probes {receipt['probes'][0]}+{receipt['probes'][1]}, "
            f"q stars {receipt['q_eval']}/{receipt['n_q']}, sys_dim {receipt['sys_dim']}, seed {receipt['seed']}")
