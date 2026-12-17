"""The Coulomb refinement stage of the centroid selection (``kmeans_cli --refine coulomb``).

The physics, in order (B_DESIGN sections 1-8; the paper's Eqs. 3-8):

1. the wavefunction file must be usable: the full uniform k grid (:func:`grid_kpoints`), one occupied band count
   at every k (:func:`occupied_count`), and a supported channel (:func:`require_refine_channel`: charge ``scalar``,
   or transverse current ``current`` on a spinor wavefunction);
2. ``v_q(G)``: the bare Coulomb kernel of the GW run, slab truncation included, from the production V_q builder
   with the deck's Coulomb keys (:func:`coulomb_table`); a key the refinement cannot honour refuses by name;
3. one q per star with its multiplicity, from the operations the symmetry service certifies for the GW q-grid
   reduction of the selection (:func:`q_stars`);
4. Coulomb-coloured probes ``sum_p |xi_p(G)|^2 = v_q(G)`` (``refine_probes.draw_probes``), projected on the pair
   densities of the band windows (``refine_probes.project_probes``);
5. L-BFGS descent of ``J = 1/2 (J_v + J_x)`` over the reduced orbit variables, every trial on the fine invariant
   lattice (``refine_descent.refine_points_scipy`` with ``refine_face.value_and_grad_face``);
6. the closure verdict of the RESULT under the wavefunction's operations, by the service, before anything is written.

``--refine-step face`` (the default; ``kernel`` selects the path above): the same stage on a band SKETCH and on
the step of ``refine_face``, for sizes the kernel cannot hold (:func:`_face_context`,
:func:`_refine_selection_face`).  What changes: the file's full k grid with every q at unit weight (no k-grid
downsampling, no IBZ table, no symmetry reduction: random band combinations do not transform as bands do); the
wavefunction intake (the sketched bands and the exact bands of the estimate are formed on the devices,
:func:`face_bands`; no process loads a band window, and the kernel's whole-window stash is not made; with the
full k grid in the file they are formed while the sampling stage sweeps the file for the k-means weight,
:func:`keep_face_bands`, and the file is not read again); the band sketch is sized by the point count and
lowered until the step fits a card (:func:`face_sketch_sizes`); step 4 draws two probe sets: the descent's
(``FACE_PROBES`` per q unless ``--refine-probes`` is given) on the sketched pairs, and ``VALIDATION_PROBES``
independent ones, never descended on, on the sketched pairs and on the exact pairs of the estimate (left bands
within ``NEAR_GAP_EV`` of the gap against the occupied right bands); step 5 is the balanced host L-BFGS on
``J`` itself (``refine_descent.refine_points_face``; ``FACE_DESCENT == "balanced"``) on
``refine_face.value_and_grad_face``, which reads the sketched bands only.  The exchange-error estimate is
``refine_face.exchange_sums_face`` with the validation probes: one more solve of the size of an evaluation and
the exact bands summed over their plane waves, once per start at the result (and at every
``STOP_CHECK_EVERY``-th accepted iterate under ``--refine-stop-at``); it speaks for the near-gap bands only.
The two solves per q run on the q owners whenever a pair Gram with its working copies fits one, and on the whole
mesh (distrib_la's distributed LU solve) only when it does not (``refine_face.route_verdict``, decided before
any band is read; ``--refine-face-route`` forces one).  The memory gate is :func:`face_bytes_estimate`, for
the route taken.  Receipt and log lines are those of the kernel path, with the near-gap figure alone.

Host side (L1): no ``jax.sharding`` here; the mesh programs are ``refine_probes``,
``refine_face`` and ``refine_sketch``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np

_VHEAD_CACHE: dict = {}         # bounded (max 4 entries) cache of q0_average bare head scalar

N_DETERMINISTIC_PROBES = 1      # the largest v_q(G) (the head at q = 0) carried exactly; B_DESIGN section 9
VIRTUAL_SKETCH_TARGET = 256     # floor virtual-band sketch dimension (scales via virtual_sketch_target)
STOP_RULE = (5, 0.03)           # (iterates, relative decrease of J): speed campaign's default, notes/O.md line 1
RIDGE_REL = 1e-9                # lambda_q = RIDGE_REL tr(G_q) / N; inherited, tuned by nothing (B_DESIGN 9, 12)
OCC_TOL = 1e-6                  # an occupation within this of 0 or 1 is filled or empty, as GW's insulator test
TAU_DENOMINATOR = 48            # largest denominator a fractional translation is snapped to (exact fractions)
TAU_SNAP_TOL = 1e-6             # ... when it is this close: the space-group finder's own tolerance
DEVICE_FRACTION = 0.85          # share of a card the memory estimate may fill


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

    Delegates to :func:`symmetry_maps.exact_translations` (single authoritative owner).
    """
    from symmetry_maps import exact_translations as _exact_translations
    return _exact_translations(tau, tol=TAU_SNAP_TOL, max_denominator=TAU_DENOMINATOR)


def _fmt_mev(val: float) -> str:
    """Format an energy magnitude (meV or eV): ``0.42`` for charge scale, ``0.0042`` / ``3.10e-05`` for current scale."""
    v = float(val)
    av = abs(v)
    if not math.isfinite(v) or av == 0.0 or av >= 0.05:
        return f"{v:.2f}"
    if av >= 1.0e-4:
        return f"{v:.4f}"
    return f"{v:.2e}"


_fmt_ev = _fmt_mev


def _channel_spec(args, wfn) -> tuple[bool, int, tuple[int, ...]]:
    """Return ``(is_current, n_s_eff, vertices)`` for ``args.density_mode``."""
    is_curr = str(getattr(args, "density_mode", "scalar") or "scalar") == "current"
    if is_curr:
        return True, 4, (1, 2, 3)
    return False, int(wfn.nspinor), (0,)


def require_refine_channel(density_mode: str, nspinor: int | None = None) -> None:
    """Accept ``scalar`` (charge) and ``current`` (transverse current on ``nspinor == 2``); refuse otherwise."""
    mode = str(density_mode or "scalar")
    if mode not in ("scalar", "current"):
        _refuse("refine_density_mode", f"--density-mode {mode}", "--density-mode scalar or current",
                "Coulomb refinement is defined for the charge (scalar) and transverse current (current) channels",
                "use --density-mode scalar or --density-mode current")
    if mode == "current" and nspinor is not None and int(nspinor) != 2:
        _refuse("refine_density_mode", f"--density-mode current with nspinor = {int(nspinor)}",
                "nspinor = 2 (spinor wavefunctions lifted to 4-component RKB bispinors)",
                "the transverse current pair densities psi^dag alpha^i psi require 2-component spinor wavefunctions",
                "run --density-mode scalar, or supply a spinor wavefunction file")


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


def virtual_sketch_target(n_points: int | None, n_k: int) -> int:
    """Dynamic virtual-band sketch target ``max(VIRTUAL_SKETCH_TARGET, 2 * K)``.

    ``K = ceil_16(sqrt(4 * N_mu / (3 * n_k)))`` matches :func:`refine_sketch.default_sketch`,
    keeping ``VIRTUAL_SKETCH_TARGET`` (256) as the floor for small/medium cells while scaling
    cleanly on huge supercells (e.g. 1,000-atom Gamma-only).
    """
    floor = int(VIRTUAL_SKETCH_TARGET)
    if n_points is None or int(n_points) <= 0:
        return floor
    from .refine_sketch import default_sketch
    k = default_sketch(int(n_points), max(1, int(n_k)))[0]
    return max(floor, 2 * int(k))


def _build_virtual_sketch(nb_hull: int, l_top: int, *, target: int = VIRTUAL_SKETCH_TARGET,
                          seed: int = 0) -> np.ndarray | None:
    """Real orthonormalized sketch ``S (target, n_vir) float64`` for virtual bands ``[l_top, nb_hull)``."""
    n_vir = int(nb_hull) - int(l_top)
    r = int(target)
    if n_vir <= r or r <= 0:
        return None
    from .refine_sketch import _qr_q_reduced
    rng = np.random.default_rng(int(seed) + 20261207)
    q_sk = _qr_q_reduced(rng.standard_normal((n_vir, r)))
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
    ``sys_dim`` other than 2 or 3, ``use_bgw_vcoul``, ``mc_average_placement`` other than ``off``.
    A global factor of the kernel cancels in J; its shape does not.
    """
    if deck is None:
        _refuse("refine_coulomb_settings", "no GW deck (-i)", "the deck the GW run will read",
                "J weighs the fit residual by the Coulomb kernel of that run (sys_dim, bare_coulomb_cutoff, "
                "mc_average_vcoul_body, vhead), which only the deck names", "pass -i <deck>, or use --refine none")
    sys_dim = deck.get("sys_dim")
    unsupported = [f"{key} = {deck.get(key)}" for key, want in (
        ("use_bgw_vcoul", False), ("mc_average_placement", "off"))
        if str(deck.get(key, want)).strip().lower() != str(want).lower()]
    if sys_dim is None or int(sys_dim) not in (2, 3) or unsupported:
        got = (f"sys_dim = {sys_dim}" if sys_dim is None or int(sys_dim) not in (2, 3)
               else ", ".join(unsupported))
        _refuse("refine_coulomb_settings", got, "sys_dim 2 or 3, use_bgw_vcoul = false, mc_average_placement = off",
                "the refinement weighs by the kernel GW builds itself; a kernel "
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


def _device_limit(deck):
    """Bytes of one card, ONE number on every process: the deck's ``memory_per_device_gb`` when set, else the
    smallest limit that any process's own devices report, else None (CPU, or a device without statistics).

    Every process decides :func:`refine_policy` for itself, and under ``--refine auto`` the decision picks the
    start and the weight of the whole selection, so it must be the same decision everywhere.  It was not:
    ``jax.devices()[0]`` is the first device of the RUN, which belongs to process 0, so only process 0 read a
    limit; the others got None, skipped the memory check and went on to the refinement's density start while
    process 0 took the pool start of ``refine none``.  The next collective read then compiled different programs
    (``GATE cross_rank_compile_agreement`` on ``jit__alloc_device_zeros`` in Feature weight, seen whenever auto
    chose none at more than one process).  Each process now reads its own devices and the processes agree on the
    minimum through the host control store (no device program)."""
    gb = float((deck or {}).get("memory_per_device_gb", 0.0) or 0.0)
    if gb > 0:
        return gb * 1e9
    try:
        import jax
        limits = [float((d.memory_stats() or {}).get("bytes_limit", 0.0) or 0.0) for d in jax.local_devices()]
        mine = min(limits) if limits else 0.0
    except Exception:                                                  # CPU or no stats: no check
        mine = 0.0
    from common.collectives import all_gather_processes
    every = np.asarray(all_gather_processes(np.array([mine], dtype=np.float64)), dtype=np.float64).reshape(-1)
    return float(every.min()) if every.size and float(every.min()) > 0.0 else None


# ── the face step (sole supported refinement step): band sketch, intake, orbital interpolation ────────────────────
REFINE_STEPS = ("face",)        # --refine-step: only the 2-D face step (refine_face) is supported
REFINE_STEP_DEFAULT = "face"    # ... also for a caller whose arguments carry no refine_step
FACE_NUFFT = (6, 1.5)           # orbital interpolation: kernel half-width 6 (12 pts/axis, exp(-beta)=1.2e-11 kills cusp) and oversampling 1.5
FACE_GRID_FRACTION = 0.45       # share of a card the interpolation grids may fill
FACE_GRID_MIN_PW = 20000        # grids only when a k has at least this many plane waves
FACE_PROBES = 4                 # probes per q of the descent on the face step, unless --refine-probes is given
VALIDATION_PROBES = 8           # probes per q of the face step's estimate, independent of the descent's
VALIDATION_SEED = 104729        # offset of their seed: another stream than the descent's probes
STOP_CHECK_EVERY = 5            # --refine-stop-at on the face step: the estimate at every 5th accepted iterate
FACE_KEEP_FRACTION = 0.25       # share of a card one k chunk of the bands kept from the weight sweep may fill
FACE_DESCENT = "balanced"       # the face step's host descent: "balanced" (balanced L-BFGS on J itself,
#                                 refine_descent.refine_points_face) or "host" (the log-J L-BFGS of
#                                 refine_descent.refine_points, the kernel step's under --refine-stop-at)


def refine_step(args) -> str:
    """``--refine-step``: ``"face"`` (sole supported step: ``refine_face.value_and_grad_face`` on a band sketch).
    Arguments without the attribute get ``"face"``; retired/unknown values refuse ``GATE refine_options``."""
    step = str(getattr(args, "refine_step", None) or REFINE_STEP_DEFAULT)
    if step not in REFINE_STEPS:
        _refuse("refine_options", f"--refine-step {step}", " or ".join(REFINE_STEPS),
                "the retired 'kernel' step was removed; only the 2-D face step is supported",
                "use --refine-step face or drop --refine-step")
    return step


def probe_count(args) -> int:
    """Probes per q of the descent ON THE FACE STEP: ``--refine-probes`` when it was given (the parser's default
    is ``None``), otherwise ``FACE_PROBES`` (4, the setting of the measured runs); the estimate has
    ``VALIDATION_PROBES`` further probes of its own."""
    given = getattr(args, "refine_probes", None)
    return int(given) if given is not None and int(given) > 0 else FACE_PROBES


def step_options(args) -> None:
    """Refuse (``GATE refine_options``) an unsupported step, malformed sketch, or unknown factorization route.
    :func:`refine_policy` calls this outside its ``auto`` handling, so ``--refine auto`` refuses too instead of
    writing the unrefined selection with the option ignored."""
    refine_step(args)
    sketch_text = getattr(args, "refine_sketch", None)
    route = str(getattr(args, "refine_face_route", None) or "auto")
    from .refine_sketch import parse_sketch
    try:
        parse_sketch(sketch_text)
    except ValueError as err:
        _refuse("refine_options", str(err), "three non-negative integers L,O,V (0 keeps a block exact)",
                "they are the numbers of random band combinations of the left, occupied and empty blocks",
                "fix the value, or drop --refine-sketch for the rule")
    if route not in ("auto", "owners", "mesh"):
        _refuse("refine_options", f"--refine-face-route {route}", "auto, owners or mesh",
                "these are the two places the pair Gram can be factored", "name one of them")


@dataclass
class FaceBands:
    """What the face step runs on: the band axis of the descent and the exact bands of the estimate.

    ``carried (n_k, n_sketch + n_exact, n_s, n_G)`` host complex128 on every process: the sketched bands
    (``refine_sketch.sketch_plan``: left block, occupied block, empty block) followed by the exact bands the
    exchange-error estimate needs (``refine_sketch.exact_bands``: the JUDGED left bands, those within
    ``NEAR_GAP_EV`` of the gap, then the occupied right bands).  ``read_sketch`` / ``read_exact``: ``k ->
    (n_band, n_s, n_G)`` views of it.  (Bands kept from the weight sweep, :class:`KeptBands`: the array has the
    rows of the sketch they were kept with; the sketched bands are its first ``n_sketch`` rows, the exact
    bands its last ``n_exact``, and the rows between are unused.)  ``left``, ``right``, ``n_occ``: the windows
    on the sketched band axis;
    ``left_e`` (the judged bands), ``right_e`` (the occupied right bands), ``n_occ_e``: the windows of the exact
    pairs on the exact band axis; ``judged``: the judged bands as indices into the left window.  ``sizes``: the
    ``(K_L, K_O, K_V)`` asked and ``by_rule`` whether the rule chose them (``lowered_from``: the rule's K when
    the memory estimate lowered it, :func:`face_sketch_sizes`); ``blocks``: per block ``(bands, kept, exact?)``;
    ``intake``: how the bands were read (one phrase for the log).
    """
    carried: np.ndarray | None
    read_sketch: object
    read_exact: object
    left: tuple
    right: tuple
    n_occ: int
    left_e: tuple
    right_e: tuple
    n_occ_e: int
    sizes: tuple
    by_rule: bool
    blocks: tuple
    intake: str
    judged: np.ndarray | None = None
    lowered_from: int | None = None
    pairs_per_point: float | None = None        # n_k x left x right bands of the descent per point
    unique_exact_bands: np.ndarray | None = None
    judged_in_unique: np.ndarray | None = None
    occ_in_unique: np.ndarray | None = None
    occ_in_judged: np.ndarray | None = None

    @property
    def n_sketch(self) -> int:
        return max(int(self.left[1]), int(self.right[1]))

    @property
    def n_exact(self) -> int:
        return max(int(self.left_e[1]), int(self.right_e[1]))

    @property
    def n_judged(self) -> int:
        return int(self.left_e[1]) - int(self.left_e[0])

    def text(self) -> str:
        """The ``[refine] band sketch`` line."""
        before, after = [b[0] for b in self.blocks], [b[1] for b in self.blocks]
        kinds = "/".join("exact" if b[2] else "random combinations" for b in self.blocks)
        sizes = ",".join(str(int(v)) for v in self.sizes)
        how = "by the rule" if self.by_rule else "from --refine-sketch"
        if self.lowered_from is not None:
            how += f", lowered from {int(self.lowered_from)} to {int(self.sizes[0])} for memory"
        pairs = "" if self.pairs_per_point is None else f", {self.pairs_per_point:.1f} pairs per point"
        return ("  [refine] band sketch: left, occupied and empty blocks of "
                f"{before[0]}, {before[1]} and {before[2]} bands as {after[0]}, {after[1]} and {after[2]} ({kinds}; "
                f"sizes {sizes} {how}); {self.n_sketch} bands "
                f"in the descent{pairs}, every k and q with unit weight, no symmetry reduction; the estimate on the "
                f"{self.n_judged} left bands within {NEAR_GAP_EV:g} eV of the gap x {self.n_exact - self.n_judged} "
                f"occupied right bands, exact; read as {self.intake}")


FULL_GRID_K_TOL = 1e-6          # a file row is a k of the grid when they agree to this, up to a reciprocal vector


def full_grid_rows(wfn, sym, kvecs_full, cells_full, fft_grid=None):
    """The file row that holds each k of the full grid, when the file stores the whole grid: ``(rows (n_k,)
    int64, None)``; otherwise ``(None, why)`` with the condition that failed (one phrase, for the log).

    Raw rows can be read band-sharded, without unfolding, when
    * the file has as many k rows as the grid has k;
    * the symmetry maps reach every k of the grid from one row by the first (identity) operation:
      ``sym.sym_idx_k`` all 0 and ``sym.irr_idx_k`` a permutation of the rows.  The symmetry service lists the
      grid in its own order (the last index fastest) whatever the order of the file, so the permutation is
      the identity only for a file written in that order;
    * row ``rows[i]`` is k ``i`` up to a reciprocal vector (a file may write 2/3 as -1/3), within
      ``FULL_GRID_K_TOL``;
    * its coefficients are those of k ``i`` slot by slot: the same live slots, and plane-wave lists that are
      equal, or that differ by that one reciprocal vector (the loader then relabels the cells of the row and
      keeps its slots, so the coefficients of the row serve unchanged with the grid's tables).

    ``kvecs_full (n_k, 3)`` and ``cells_full (n_k, n_G)``: ``wfn.kvecs`` and ``wfn.box_index`` of ``"full_bz"``;
    ``fft_grid``: the FFT box (``wfn.fft_grid`` when not given), read only for a row written outside the zone.
    Host tables only: the same answer on every process.
    """
    irr, op = getattr(sym, "irr_idx_k", None), getattr(sym, "sym_idx_k", None)
    nk = int(len(kvecs_full))
    n_file = int(getattr(wfn, "nkpts", -1))
    if irr is None or op is None:
        return None, "the symmetry maps name no file row for the k of the grid"
    if n_file != nk:
        return None, f"the file stores {n_file} k for the {nk} k of the grid"
    rows = np.asarray(irr, dtype=np.int64).reshape(-1)
    if (len(rows) != nk or not np.array_equal(np.sort(rows), np.arange(nk))
            or np.any(np.asarray(op, dtype=np.int64) != 0)):
        return None, (f"the symmetry maps reach the {nk} k of the grid from {len(np.unique(rows))} rows of the "
                      "file by operations of the crystal")
    from wfn_loader import IBZRows
    raw = IBZRows(tuple(range(nk)))
    k_raw = np.asarray(wfn.kvecs(k=raw), dtype=np.float64)
    cells_raw = np.asarray(wfn.box_index(k=raw))
    cells_full = np.asarray(cells_full)
    if k_raw.shape != np.shape(kvecs_full) or cells_raw.shape != cells_full.shape:
        return None, "the file's k and plane-wave tables have other shapes than the grid's"
    off = k_raw[rows] - np.asarray(kvecs_full, dtype=np.float64)
    shift = np.rint(off)
    miss = np.abs(off - shift).max(axis=1)
    if miss.max() > FULL_GRID_K_TOL:
        i = int(np.argmax(miss))
        return None, (f"row {int(rows[i])} of the file is not k {i} of the grid (they differ by {miss[i]:.1e} "
                      "of a reciprocal vector)")
    cells_raw = cells_raw[rows]
    if not np.array_equal(cells_raw, cells_full):
        grid = fft_grid if fft_grid is not None else getattr(wfn, "fft_grid", None)
        same = False
        if grid is not None and np.any(shift != 0.0):
            from common.gvec_fft_box import box_cells_to_miller
            n = np.asarray([int(v) for v in np.asarray(grid).reshape(-1)[:3]], dtype=np.int64)
            m_full, live_full = box_cells_to_miller(cells_full, tuple(int(v) for v in n))
            m_raw, live_raw = box_cells_to_miller(cells_raw, tuple(int(v) for v in n))
            if np.array_equal(live_full, live_raw):
                moved = (np.asarray(m_full, dtype=np.int64) - np.asarray(m_raw, dtype=np.int64)
                         - shift.astype(np.int64)[:, None, :]) % n
                same = not np.any(moved[np.asarray(live_full, dtype=bool)])
        if not same:
            return None, "the plane-wave lists of the file's rows are not those of the grid's k slot by slot"
    return rows, None


def file_holds_full_grid(wfn, sym, kvecs_full, cells_full) -> bool:
    """Whether the file stores every k of the full grid as raw rows (:func:`full_grid_rows` finds them)."""
    return full_grid_rows(wfn, sym, kvecs_full, cells_full)[0] is not None


@dataclass
class KeptBands:
    """The face step's bands, formed while the sampling stage sweeps the file for the k-means weight.

    The weight sweep (``sampling_metric.build_feature_metric_diagonal``) loads every band chunk of the windows
    band-sharded on the devices, exactly as the face step's intake would read them again.  ``mixer``
    (``refine_sketch.ChunkMixer``) is handed to it as ``band_sink`` and mixes the chunks there, with the
    intake's device programs.  The point count, and with it the K of the rule, is not known yet, so the bands
    are mixed with ``sizes``: ``SKETCH_KEPT`` (64, 64, 128) combinations, or the sizes of ``--refine-sketch``.
    :meth:`take` then gives the carried bands of the sketch the stage wants: its combinations are the first of
    the kept ones (``refine_sketch.block_mix``).  The exact bands of the estimate (``bands``: the judged left
    bands, then the occupied right bands, relative to the hull) are kept in the same pass.

    What each process holds on its host from the sweep to the end of the refinement: ``n_k (kept sketch rows +
    exact bands) n_s n_G`` complex128 (CrI3 144/1018 on 9 k: 256 + 186 rows, 10.4 GB against the 7.4 GB of
    the intake at K = 32).  Above ``refine_sketch.KEEP_HOST_BYTES`` (16 GiB) nothing is kept
    (:func:`keep_face_bands`) and the intake reads the file.
    """
    mixer: object
    blocks: list
    sizes: tuple
    bands: np.ndarray
    hull: tuple
    left_rel: tuple
    right_rel: tuple
    n_occ_rel: int
    seed: int
    declined: str | None = None         # why nothing is kept (``mixer`` is then ``None`` from the start)
    unique_bands: np.ndarray | None = None
    judged_in_unique: np.ndarray | None = None
    occ_in_unique: np.ndarray | None = None
    occ_in_judged: np.ndarray | None = None

    def take(self, *, hull, left_rel, right_rel, n_occ_rel, seed, blocks, bands):
        """``(carried, n_sketch, exact_at, text)`` for the sketch ``blocks`` (``refine_sketch.sketch_plan``) and
        the exact bands ``bands``, or ``(None, 0, 0, why not)``: the kept bands were mixed for other windows,
        another seed or other exact bands; the sweep did not show the mixer every k and band; or the sketch
        wanted is not a part of the kept one (more combinations than kept, ``refine_sketch.narrow_reason``).

        ``carried (n_k, rows, n_s, n_G)``: the kept array itself, narrowed in place: its first ``n_sketch``
        rows are the sketched band axis, the exact bands start at row ``exact_at``.  One taker: afterwards this
        object holds nothing (on a refusal the kept bands are freed)."""
        from .refine_sketch import ShardedCarriedBands, narrow_kept, narrow_reason

        mixer, self.mixer = self.mixer, None
        if mixer is None:
            return None, 0, 0, (self.declined or "they were taken before")
        mine = (self.hull, self.left_rel, self.right_rel, self.n_occ_rel, self.seed)
        theirs = (tuple(int(v) for v in hull), tuple(int(v) for v in left_rel), tuple(int(v) for v in right_rel),
                  int(n_occ_rel), int(seed))
        if mine != theirs:
            why = "they were kept for other windows or another seed"
        elif not np.array_equal(np.asarray(bands), self.bands):
            why = "they were kept with other exact bands"
        else:
            why = narrow_reason(self.blocks, blocks)
        carried = None if why is not None else mixer.result()
        if why is None and carried is None:
            why = str(mixer.declined)
        if why is None and isinstance(carried, ShardedCarriedBands):
            why = narrow_reason(self.blocks, blocks, allow_exact_to_sketch=False)
        if why is not None:
            mixer.drop()
            return None, 0, 0, why
        if isinstance(carried, ShardedCarriedBands):
            if self.unique_bands is not None and self.judged_in_unique is not None and self.occ_in_unique is not None:
                raw_exact_at = int(mixer.n_rows) - len(self.unique_bands)
                carried = carried.with_exact_dedup(
                    raw_exact_at, self.unique_bands, self.judged_in_unique, self.occ_in_unique,
                    occ_in_judged=self.occ_in_judged,
                )
                exact_at = raw_exact_at
            else:
                exact_at = int(mixer.n_rows) - len(self.bands)
            needs_narrow = any(
                hi > lo and ((mk is None) != (mt is None)
                             or (mk is not None and mt is not None and int(mk.shape[0]) != int(mt.shape[0])))
                for (lo, hi, mk), (_, _, mt) in zip(self.blocks, blocks)
            )
            if needs_narrow:
                carried, n_sketch, exact_at = carried.narrow_view(self.blocks, blocks, exact_at)
            else:
                n_sketch = exact_at
        else:
            exact_at = int(mixer.n_rows) - len(self.bands)
            n_sketch = narrow_kept(carried, self.blocks, blocks)
        mixer.out = None                                # the array now belongs to the caller
        kept = ",".join(str(int(v)) for v in self.sizes)
        mode_tag = ", row-sharded" if isinstance(carried, ShardedCarriedBands) else ""
        return carried, n_sketch, exact_at, (f"the bands the weight sweep kept (its band-sharded chunks, mixed on "
                                             f"the devices there with sketch {kept}{mode_tag} in about "
                                             f"{mixer.seconds:.1f} s; the file is not read again)")

    def drop(self) -> None:
        """Free what was kept (a run that ends before the refinement)."""
        mixer, self.mixer = self.mixer, None
        if mixer is not None:
            mixer.drop()


def _trs_k_map(kpts: np.ndarray, sym) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Exact time-reversal k-point pairing on ``kpts (n_k, 3)`` when ``sym.trs_allowed`` is True.

    Returns ``(parent_k_idx, k_to_pos, k_is_conj, trim_mask, k_minus_idx)`` where:
    - ``parent_k_idx (nk_trs,)``: indices into ``kpts`` of the TRS-irreducible representatives;
    - ``k_to_pos (n_k,)``: slot in ``0..nk_trs-1`` of each full-BZ k's representative;
    - ``k_is_conj (n_k,) bool``: True when ``k = -parent`` (non-TRIM partner);
    - ``trim_mask (nk_trs,) bool``: True when representative ``p`` is a TRIM point (``2 k in Z^3``);
    - ``k_minus_idx (n_k,)``: index in ``0..n_k-1`` of ``-k (mod 1)``.
    Returns ``None`` when TRS is not allowed or ``-k`` does not close on ``kpts`` (e.g. shifted grid).
    """
    if not bool(getattr(sym, "trs_allowed", False)):
        return None
    kp = np.asarray(kpts, dtype=np.float64)
    nk = len(kp)
    k_minus = np.empty(nk, dtype=np.int64)
    for i in range(nk):
        diff = kp + kp[i][None, :]
        dist = np.max(np.abs(diff - np.rint(diff)), axis=1)
        j = int(np.argmin(dist))
        if dist[j] > 1e-6:
            return None
        k_minus[i] = j
    if not np.array_equal(k_minus[k_minus], np.arange(nk, dtype=np.int64)):
        return None
    parents = []
    pos_of = {}
    k_to_pos = np.empty(nk, dtype=np.int32)
    k_is_conj = np.zeros(nk, dtype=bool)
    trim = []
    for i in range(nk):
        j = int(k_minus[i])
        rep = min(i, j)
        if rep not in pos_of:
            pos_of[rep] = len(parents)
            parents.append(rep)
            trim.append(i == j)
        k_to_pos[i] = pos_of[rep]
        k_is_conj[i] = (i != rep)
    return (np.asarray(parents, dtype=np.int64), k_to_pos, k_is_conj,
            np.asarray(trim, dtype=bool), k_minus)


def trs_irreducible_k_count(kpts: np.ndarray, sym) -> int:
    """Exact TRS-irreducible k/q count on ``kpts (n_k, 3)`` (e.g. 8 for all-TRIM ``2x2x2``, 5 for ``3x3x1``)."""
    kp = np.asarray(kpts, dtype=np.float64)
    nk = int(kp.shape[0])
    info = _trs_k_map(kp, sym) if sym is not None else None
    return int(len(info[0])) if info is not None else nk


def _trs_q_selection(q_all: np.ndarray, sym, *, allow_trs: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Select TRS-irreducible q-points from ``q_all (n_q, 3)``: ``(qs, weights, is_trim, reduced)``.

    Pairs ``(q, -q)`` (``w = 2``) and keeps TRIM ``q`` (``2 q in Z^3``, ``w = 1``).  Exact to ``1e-15`` when
    orbitals are TRS-paired (real orthonormal sketch + TRIM pairing).
    """
    nq = len(q_all)
    if not allow_trs or not bool(getattr(sym, "trs_allowed", False)):
        return np.arange(nq, dtype=np.int64), np.ones(nq, dtype=np.float64), np.ones(nq, dtype=bool), False
    qa = np.asarray(q_all, dtype=np.float64)
    qs, weights, is_trim = [], [], []
    seen = set()
    for i in range(nq):
        if i in seen:
            continue
        diff = qa + qa[i][None, :]
        dist = np.max(np.abs(diff - np.rint(diff)), axis=1)
        j = int(np.argmin(dist))
        if dist[j] > 1e-6:
            return np.arange(nq, dtype=np.int64), np.ones(nq, dtype=np.float64), np.ones(nq, dtype=bool), False
        seen.add(i)
        seen.add(j)
        qs.append(i)
        weights.append(1.0 if i == j else 2.0)
        is_trim.append(i == j)
    reduced = len(qs) < nq
    return np.asarray(qs, dtype=np.int64), np.asarray(weights, dtype=np.float64), np.asarray(is_trim, dtype=bool), reduced


def _trs_ibz_raw_rows(wfn, sym, kvecs_full, cells_full):
    """Detect pure-TRS IBZ files (e.g. ZG supercells with ``|G|=1``, ``trs_allowed=True`` and ``nk_ibz < nk_full``).

    Returns ``(raw_rows_for_ibz, full_to_ibz_slot, full_is_conj, ibz_full_k_idx, trim_mask, k_minus)`` or ``None``.
    Enables zero-second-read ``ChunkMixer`` intake and ``(nk_ibz, b)``-sharded NUFFT grids on IBZ WFN files.
    """
    if not bool(getattr(sym, "trs_allowed", False)):
        return None
    irr = getattr(sym, "irr_idx_k", None)
    op = getattr(sym, "sym_idx_k", None)
    n_file = int(getattr(wfn, "nkpts", -1))
    nk = int(len(kvecs_full))
    if irr is None or op is None or n_file <= 0 or n_file >= nk:
        return None
    irr_a = np.asarray(irr, dtype=np.int64).reshape(-1)
    op_a = np.asarray(op, dtype=np.int64).reshape(-1)
    if len(irr_a) != nk or len(op_a) != nk:
        return None
    # Verify spatial sym ops on all k are identity (or identity+TRS): check TRS flag on sym if present,
    # and verify each full-BZ k matches either +k_raw[irr[k]] or -k_raw[irr[k]] (mod Z^3).
    from wfn_loader import IBZRows
    raw = IBZRows(tuple(range(n_file)))
    k_raw = np.asarray(wfn.kvecs(k=raw), dtype=np.float64)
    if k_raw.shape[0] != n_file:
        return None
    kf = np.asarray(kvecs_full, dtype=np.float64)
    # Check that each unique irr row corresponds to a unique parent k in kf and its partner is -k (mod Z^3)
    k_minus = np.empty(nk, dtype=np.int64)
    for i in range(nk):
        diff = kf + kf[i][None, :]
        dist = np.max(np.abs(diff - np.rint(diff)), axis=1)
        j = int(np.argmin(dist))
        if dist[j] > FULL_GRID_K_TOL:
            return None
        k_minus[i] = j
    used_rows = np.unique(irr_a)
    if len(used_rows) != n_file:
        return None
    row_to_slot = {int(r): s for s, r in enumerate(used_rows)}
    full_to_slot = np.array([row_to_slot[int(r)] for r in irr_a], dtype=np.int32)
    full_is_conj = np.zeros(nk, dtype=bool)
    ibz_full_k = np.full(n_file, -1, dtype=np.int64)
    trim_mask = np.zeros(n_file, dtype=bool)
    for i in range(nk):
        r = int(irr_a[i])
        s = row_to_slot[r]
        d_pos = np.max(np.abs((kf[i] - k_raw[r]) - np.rint(kf[i] - k_raw[r])))
        d_neg = np.max(np.abs((kf[i] + k_raw[r]) - np.rint(kf[i] + k_raw[r])))
        if d_pos <= FULL_GRID_K_TOL:
            if ibz_full_k[s] < 0:
                ibz_full_k[s] = i
            full_is_conj[i] = False
            if i == int(k_minus[i]):
                trim_mask[s] = True
        elif d_neg <= FULL_GRID_K_TOL:
            full_is_conj[i] = True
        else:
            return None
    if np.any(ibz_full_k < 0):
        return None
    # Verify cells of parent rows match raw file cells (allowing reciprocal shift)
    cells_raw = np.asarray(wfn.box_index(k=raw))
    cells_full = np.asarray(cells_full)
    if cells_raw.shape[1] != cells_full.shape[1]:
        return None
    grid = getattr(wfn, "fft_grid", None)
    for s, r in enumerate(used_rows):
        ki = int(ibz_full_k[s])
        if not np.array_equal(cells_raw[r], cells_full[ki]):
            off = k_raw[r] - kf[ki]
            sh = np.rint(off).astype(np.int64)
            if grid is None or not np.any(sh != 0):
                return None
            from common.gvec_fft_box import box_cells_to_miller
            n_box = np.asarray([int(v) for v in np.asarray(grid).reshape(-1)[:3]], dtype=np.int64)
            m_f, lv_f = box_cells_to_miller(cells_full[ki:ki + 1], tuple(int(v) for v in n_box))
            m_r, lv_r = box_cells_to_miller(cells_raw[r:r + 1], tuple(int(v) for v in n_box))
            if not np.array_equal(lv_f, lv_r):
                return None
            moved = (m_f.astype(np.int64) - m_r.astype(np.int64) - sh[None, None, :]) % n_box
            if np.any(moved[lv_f.astype(bool)]):
                return None
    return used_rows, full_to_slot, full_is_conj, ibz_full_k, trim_mask, k_minus


def keep_face_bands(args, wfn, sym, mesh, *, windows, deck, n_points_hint: int | None = None,
                    cells_full=None) -> KeptBands | None:
    """Before the weight sweep: the :class:`KeptBands` whose ``mixer`` the sweep is to feed, or ``None``.

    Supports BOTH full-grid raw files AND pure-TRS IBZ files (such as 80 Ry 8x8 ZG MoS2 with 5 IBZ rows).
    Automatically activates row-sharded ``O(1/P)`` ``ChunkMixer(sharded=True)`` whenever replicated storage
    would exceed ``KEEP_HOST_BYTES`` or ``on_device`` budget, eliminating second reads of 1+ TB WFN files.
    """
    if refine_step(args) != "face":
        return None
    from .refine_sketch import (ChunkMixer, carried_rows,
                                exact_bands, keep_device_budget_bytes,
                                keep_host_budget_bytes, parse_sketch, sketch_kept_for_problem,
                                sketch_plan, unique_exact_bands)

    (l0, l1), (r0, r1) = windows
    h0, h1 = min(l0, r0), max(l1, r1)
    n_occ = occupied_count(wfn.occs)
    left_rel, right_rel, n_occ_rel = (l0 - h0, l1 - h0), (r0 - h0, r1 - h0), n_occ - h0
    kvecs_full = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
    if cells_full is None:
        cells_full = np.asarray(wfn.box_index(k="full_bz"))
    else:
        cells_full = np.asarray(cells_full)
    rows, _ = full_grid_rows(wfn, sym, kvecs_full, cells_full)
    trs_ibz = None
    if rows is None:
        trs_ibz = _trs_ibz_raw_rows(wfn, sym, kvecs_full, cells_full)
        if trs_ibz is None:
            return None
        rows = trs_ibz[0]
    nk_full = len(kvecs_full)
    asked = parse_sketch(getattr(args, "refine_sketch", None))
    if asked is not None:
        sizes = asked
    else:
        k_need = sketch_kept_for_problem(n_points_hint, nk_full)
        sizes = (k_need, k_need, 2 * k_need)
    use_real = (trs_ibz is not None) or bool(getattr(sym, "trs_allowed", False) and _trs_k_map(kvecs_full, sym) is not None and len(_trs_k_map(kvecs_full, sym)[0]) < nk_full)
    near = near_gap_bands(_hull_energies(wfn, sym, h0, h1), left_rel, n_occ_rel)
    blocks, _, _, _ = sketch_plan(left_rel, right_rel, n_occ_rel, sizes, seed=int(args.seed), real=use_real)
    judged, occupied = exact_bands(left_rel, right_rel, n_occ_rel, near)
    bands = np.concatenate([judged, occupied])
    unique_bands, judged_in_unique, occ_in_unique, occ_in_judged = unique_exact_bands(judged, occupied)
    limit = _device_limit(deck)
    on_device = keep_device_budget_bytes(limit, fraction=FACE_KEEP_FRACTION)
    host_cap = keep_host_budget_bytes()
    n_k_mix = len(rows)
    if trs_ibz is not None:
        slot_of_row = np.arange(n_k_mix, dtype=np.int64)
        if not np.array_equal(rows, np.arange(n_k_mix)):
            slot_of_row = np.full(int(wfn.nkpts), -1, dtype=np.int64)
            slot_of_row[rows] = np.arange(n_k_mix)
    else:
        slot_of_row = np.empty(len(rows), dtype=np.int64)
        slot_of_row[rows] = np.arange(len(rows))
    _, ns_eff, _ = _channel_spec(args, wfn)
    n_sk_rows = sum((hi - lo) if mix is None else int(mix.shape[0]) for lo, hi, mix in blocks if hi > lo)
    n_rows_rep = n_sk_rows + len(bands)
    rep_host_bytes = n_k_mix * n_rows_rep * ns_eff * int(wfn.ngkmax) * 16
    rep_dev_1k = 3 * n_rows_rep * ns_eff * int(wfn.ngkmax) * 16
    use_sharded = int(mesh.devices.size) > 1 and (rep_host_bytes > host_cap or rep_dev_1k > on_device)
    m_rows = carried_rows(blocks, h1 - h0, unique_bands if use_sharded else bands)
    mixer = ChunkMixer(m_rows, h0, n_k_mix, ns_eff, int(wfn.ngkmax), mesh,
                       device_bytes=on_device,
                       row_slots=None if np.array_equal(slot_of_row, np.arange(n_k_mix)) else slot_of_row,
                       sharded=use_sharded)
    kept = KeptBands(mixer=mixer, blocks=blocks, sizes=tuple(int(v) for v in sizes), bands=bands, hull=(h0, h1),
                     left_rel=left_rel, right_rel=right_rel, n_occ_rel=int(n_occ_rel), seed=int(args.seed),
                     unique_bands=(unique_bands if use_sharded else None),
                     judged_in_unique=(judged_in_unique if use_sharded else None),
                     occ_in_unique=(occ_in_unique if use_sharded else None),
                     occ_in_judged=(occ_in_judged if use_sharded else None))
    kept.trs_ibz = trs_ibz
    kept.real_sketch = use_real
    if mixer.host_bytes > host_cap:
        kept.mixer = None
        kept.declined = (f"they would take {mixer.host_bytes / 2.0 ** 30:.1f} GiB on the host of every process, "
                         f"above the {host_cap / 2.0 ** 30:.0f} GiB kept")
    return kept


def face_bands(args, wfn, sym, mesh, *, hull, left_rel, right_rel, n_occ_rel, kvecs_full, cells, n_points,
               near=None, sizes=None, lowered_from=None, kept=None, miller=None, live=None,
               card_bytes: float | None = None) -> FaceBands:
    """Sketch the band windows and read the carried bands (``refine_sketch``) for the face step.

    Supports:
    * kept bands from the weight sweep (full-grid OR pure-TRS IBZ, replicated OR row-sharded ``O(1/P)`` host RAM);
    * band-sharded chunks of full-grid OR pure-TRS IBZ raw rows (automatically row-sharded when replicated would
      exceed ``KEEP_HOST_BYTES``);
    * general unfolded fallback via band-chunked ``spread_mixed(..., load_k_chunk=...)`` (``<= 256 MiB`` host peak).
    When TRS reduction is active (``sym.trs_allowed`` with ``nk_trs < nk_full``), uses real orthonormal ``Q`` with
    exact TRIM pairing (:func:`refine_sketch.trs_pair_trim_blocks`) so ``G_{-q} = conj(G_q)`` holds to ``1e-16``.
    """
    from .refine_sketch import (ShardedCarriedBands, apply_trs_G, balanced_carried_rows, carried_rows,
                                default_sketch, exact_bands, keep_host_budget_bytes, mix_band_chunks,
                                parse_sketch, sketch_plan, spread_mixed, trs_pair_trim_blocks,
                                unique_exact_bands)

    h0, h1 = (int(v) for v in hull)
    nk = int(len(kvecs_full))
    asked = parse_sketch(getattr(args, "refine_sketch", None))
    if asked is not None:
        sizes, lowered_from = asked, None
    elif sizes is None:
        sizes, lowered_from = default_sketch(int(n_points), nk), None

    # Check if TRS reduction applies (reduces stored k & evaluated q by ~1.8x on 3x3x1, no-op on 2x2x2).
    # Real orthonormal sketch is required whenever pure-TRS IBZ unfolding or TRS q-reduction applies
    # (real M commutes with antilinear T on -k for both even and odd sketch sizes).
    # TRS q-reduction (G_{-q} = conj(G_q)) additionally requires even sketched blocks for exact TRIM pairing.
    trs_k_info = _trs_k_map(kvecs_full, sym)
    trs_ibz = _trs_ibz_raw_rows(wfn, sym, kvecs_full, cells)
    real_sketch = (trs_ibz is not None) or (trs_k_info is not None and len(trs_k_info[0]) < nk)

    blocks, left, right, n_occ = sketch_plan(left_rel, right_rel, n_occ_rel, sizes, seed=int(args.seed),
                                             real=real_sketch)
    has_odd_sketch = any((m is not None) and (int(m.shape[0]) % 2 != 0) for _, _, m in blocks)
    use_trs = real_sketch and not has_odd_sketch
    judged, occupied = exact_bands(left_rel, right_rel, n_occ_rel, near)
    bands = np.concatenate([judged, occupied])
    unique_bands, judged_in_unique, occ_in_unique, occ_in_judged = unique_exact_bands(judged, occupied)
    is_curr, ns, _ = _channel_spec(args, wfn)
    ng = int(wfn.ngkmax)
    lift = None
    if is_curr:
        from common.bispinor_init import RAW_KINETIC_BALANCE_LIFT
        lift = RAW_KINETIC_BALANCE_LIFT
    n_sk = max(int(left[1]), int(right[1]))
    n_ex = len(bands)
    carried, exact_at, not_kept = None, n_sk, ""
    stored_is_trs_ibz = False
    if kept is not None:
        carried, n_narrow, exact_at, text = kept.take(hull=(h0, h1), left_rel=left_rel, right_rel=right_rel,
                                                      n_occ_rel=n_occ_rel, seed=int(args.seed), blocks=blocks,
                                                      bands=bands)
        if carried is None:
            exact_at, not_kept = n_sk, f" (the bands of the weight sweep were not used: {text})"
        elif n_narrow != n_sk:
            raise ValueError(f"the kept bands were narrowed to {n_narrow} rows for a band axis of {n_sk}")
        else:
            intake = text
            stored_is_trs_ibz = getattr(kept, "trs_ibz", None) is not None
    file_rows, why_unfolded = (None, None) if carried is not None else full_grid_rows(wfn, sym, kvecs_full, cells)
    if carried is not None:
        pass
    elif file_rows is not None or trs_ibz is not None:
        from common.wfn_layout import band_sphere_spec
        from wfn_loader import IBZRows
        spec = band_sphere_spec()
        if file_rows is not None:
            read_rows = file_rows
            stored_is_trs_ibz = False
        else:
            read_rows = trs_ibz[0]
            stored_is_trs_ibz = True

        def load(lo, hi, rows):
            kw = dict(bands=(int(lo), int(hi)), k=IBZRows(tuple(int(r) for r in rows)), sharding=spec)
            if is_curr:
                kw.update(bispinor=True, bispinor_lift=lift)
            return wfn.load(**kw)

        rep_bytes = len(read_rows) * (n_sk + len(bands)) * ns * ng * 16
        use_sharded = int(mesh.devices.size) > 1 and rep_bytes > keep_host_budget_bytes()
        if use_sharded:
            m_mat, sketch_phys, exact_phys = balanced_carried_rows(
                blocks, h1 - h0, unique_bands, int(mesh.devices.size))
        else:
            m_mat = carried_rows(blocks, h1 - h0, bands)
            sketch_phys = exact_phys = None
        carried = mix_band_chunks(load, m_mat, h0, read_rows, ns, ng, mesh, sharded=use_sharded)
        if use_sharded:
            carried = carried.with_exact_dedup(
                n_sk, unique_bands, judged_in_unique, occ_in_unique, occ_in_judged=occ_in_judged,
                sketch_phys=sketch_phys, exact_phys=exact_phys,
            )
        tag = " (TRS IBZ rows, row-sharded)" if (stored_is_trs_ibz and use_sharded) else (
            " (TRS IBZ rows)" if stored_is_trs_ibz else (" (row-sharded)" if use_sharded else ""))
        intake = f"band-sharded chunks of the file{tag}, mixed on the devices" + not_kept
    else:
        import jax
        from wfn_loader import WfnLoader

        rep_bytes = nk * (n_sk + len(bands)) * ns * ng * 16
        use_sharded = int(mesh.devices.size) > 1 and rep_bytes > keep_host_budget_bytes()
        one_k_bytes = (h1 - h0) * ns * ng * 16
        # Real WfnLoader supports collective PHDF5 reads + on-device symmetry unfolding for any full-BZ
        # k-list.  Route multi-process or large unfolded loads through mix_band_chunks so all P GPUs read
        # unique IBZ parents once, unfold on GPU, mix via cuBLAS, and bound host RAM to O(1/P) when sharded.
        use_collective_unfold = isinstance(wfn, WfnLoader) and (
            use_sharded or one_k_bytes > (512 << 20) or int(jax.process_count()) > 1
        )
        if use_collective_unfold:
            from common.wfn_layout import band_sphere_spec
            spec = band_sphere_spec()

            def load_unfolded(lo, hi, rows):
                kw = dict(bands=(int(lo), int(hi)), k=tuple(int(r) for r in rows), sharding=spec)
                if is_curr:
                    kw.update(bispinor=True, bispinor_lift=lift)
                return wfn.load(**kw)

            if use_sharded:
                m_mat, sketch_phys, exact_phys = balanced_carried_rows(
                    blocks, h1 - h0, unique_bands, int(mesh.devices.size))
            else:
                m_mat = carried_rows(blocks, h1 - h0, bands)
                sketch_phys = exact_phys = None
            carried = mix_band_chunks(load_unfolded, m_mat, h0, range(nk), ns, ng, mesh, sharded=use_sharded)
            if use_sharded:
                carried = carried.with_exact_dedup(
                    n_sk, unique_bands, judged_in_unique, occ_in_unique, occ_in_judged=occ_in_judged,
                    sketch_phys=sketch_phys, exact_phys=exact_phys,
                )
            tag = " (unfolded on devices, row-sharded)" if use_sharded else " (unfolded on devices)"
            intake = f"band-sharded chunks of the file{tag}, mixed on the devices ({why_unfolded})" + not_kept
        else:
            def load_k(k):
                return _load_host_free_dev(wfn, bands=(h0, h1), k=[int(k)], bispinor=is_curr, bispinor_lift=lift)[0]

            def load_k_chunk(k, lo, hi):
                return _load_host_free_dev(wfn, bands=(h0 + int(lo), h0 + int(hi)), k=[int(k)],
                                           bispinor=is_curr, bispinor_lift=lift)[0]

            # Use band-chunked unfolded loading when one full k exceeds 512 MiB host RAM, and row-sharded
            # ShardedCarriedBands whenever replicated host storage would exceed keep_host_budget_bytes().
            carried = spread_mixed(
                load_k, blocks, unique_bands if use_sharded else bands, nk, (h1 - h0, ns, ng), mesh,
                load_k_chunk=load_k_chunk if one_k_bytes > (512 << 20) else None,
                card_bytes=card_bytes,
                sharded=use_sharded,
            )
            if use_sharded:
                carried = carried.with_exact_dedup(
                    n_sk, unique_bands, judged_in_unique, occ_in_unique, occ_in_judged=occ_in_judged,
                )
            sh_tag = ", row-sharded" if use_sharded else ""
            intake = (f"each process the window of its own k (unfolded by the loader), mixed on its device{sh_tag}"
                      + f" ({why_unfolded})" + not_kept)

    # Separate pure-TRS IBZ storage unfolding (storage_trs_meta) from TRS q-reduction + TRIM pairing (trs_k_meta):
    # on a pure-TRS IBZ file with an odd --refine-sketch, carried holds only nk_ibz rows and MUST still be
    # unfolded to full-BZ via exact T (valid for any real sketch M), while TRIM pairing and q-reduction stay off.
    if stored_is_trs_ibz and (miller is None or live is None):
        grid_shape = getattr(wfn, "fft_grid", None)
        if grid_shape is not None:
            from common.gvec_fft_box import box_cells_to_miller
            n_box = tuple(int(v) for v in np.asarray(grid_shape).reshape(-1)[:3])
            miller, live = box_cells_to_miller(np.asarray(cells), n_box)

    ibz_info = trs_ibz if trs_ibz is not None else getattr(kept, "trs_ibz", None)
    storage_trs_meta = None
    if stored_is_trs_ibz and ibz_info is not None:
        _, full_to_slot, full_is_conj, ibz_full_k, trim_mask, k_minus = ibz_info
        storage_trs_meta = (ibz_full_k, full_to_slot, full_is_conj, trim_mask, k_minus)
    elif use_trs and miller is not None and live is not None and trs_k_info is not None:
        ibz_full_k, full_to_slot, full_is_conj, trim_mask, k_minus = trs_k_info
        storage_trs_meta = (ibz_full_k, full_to_slot, full_is_conj, trim_mask, k_minus)

    # Apply exact TRIM TRS pairing on sketched blocks ONLY when TRS q-reduction is active
    # (ensures G_{-q} = conj(G_q) to 1e-16 even at Gamma with arbitrary complex DFT phases!)
    trs_k_meta = storage_trs_meta if (use_trs and miller is not None and live is not None) else None

    if trs_k_meta is not None and not isinstance(carried, ShardedCarriedBands):
        ibz_full_k, full_to_slot, full_is_conj, trim_mask, _ = trs_k_meta
        for s_idx, is_trim in enumerate(trim_mask):
            if is_trim:
                k_f = int(ibz_full_k[s_idx])
                slot = s_idx if stored_is_trs_ibz else k_f
                carried[slot, :n_sk] = trs_pair_trim_blocks(
                    carried[slot, :n_sk], blocks, miller[k_f], live[k_f], kvecs_full[k_f])
        if not stored_is_trs_ibz:
            # Enforce exact phi_{-k} = T(phi_{+k}) on sketched blocks for non-TRIM pairs too
            for kf in range(nk):
                if full_is_conj[kf]:
                    kp = int(ibz_full_k[int(full_to_slot[kf])])
                    carried[kf, :n_sk] = apply_trs_G(
                        carried[kp, :n_sk], miller[kp], live[kp], kvecs_full[kp],
                        miller[kf], live[kf], kvecs_full[kf])

    # Build readers supporting BOTH replicated ndarray and row-sharded ShardedCarriedBands + TRS IBZ unfolding
    if isinstance(carried, ShardedCarriedBands):
        # Lockstep in-place TRIM TRS pairing once across ALL ranks (closes P0-1..4!)
        if trs_k_meta is not None:
            ibz_full_k, full_to_slot, full_is_conj, trim_mask, _ = trs_k_meta
            for s_idx, is_trim in enumerate(trim_mask):
                if is_trim:
                    k_f = int(ibz_full_k[s_idx])
                    slot = s_idx if stored_is_trs_ibz else k_f
                    carried.apply_trim_pairing_inplace(slot, blocks, miller[k_f], live[k_f], kvecs_full[k_f])

        # Build canonical per-full-k mapping arrays for lockstep ShardedCarriedBands consumers:
        # slot_of_k[k] -> slot in carried, is_conj_of_k[k] -> whether to apply T, k_par_of_k[k] -> parent full-k idx.
        if storage_trs_meta is not None:
            ibz_fk, f2s, f_conj, _, _ = storage_trs_meta
            slot_of_k = np.array(
                [int(f2s[ki]) if stored_is_trs_ibz else int(ibz_fk[int(f2s[ki])]) for ki in range(nk)],
                dtype=np.int64,
            )
            is_conj_of_k = np.asarray(f_conj, dtype=bool)
            k_par_of_k = np.array([int(ibz_fk[int(f2s[ki])]) for ki in range(nk)], dtype=np.int64)
        else:
            slot_of_k = np.arange(nk, dtype=np.int64)
            is_conj_of_k = np.zeros(nk, dtype=bool)
            k_par_of_k = np.arange(nk, dtype=np.int64)

        def _get_sketch_k(k: int) -> np.ndarray:
            ki = int(k)
            arr = carried.gather_rows_lockstep(int(slot_of_k[ki]), 0, n_sk)
            if is_conj_of_k[ki] and miller is not None and live is not None:
                kp = int(k_par_of_k[ki])
                arr = apply_trs_G(arr, miller[kp], live[kp], kvecs_full[kp],
                                  miller[ki], live[ki], kvecs_full[ki])
            return arr

        def _get_exact_k(k: int) -> np.ndarray:
            ki = int(k)
            arr = carried.gather_rows_lockstep(int(slot_of_k[ki]), exact_at, exact_at + n_ex)
            if is_conj_of_k[ki] and miller is not None and live is not None:
                kp = int(k_par_of_k[ki])
                arr = apply_trs_G(arr, miller[kp], live[kp], kvecs_full[kp],
                                  miller[ki], live[ki], kvecs_full[ki])
            return arr

        def read_sketch(k):
            return _get_sketch_k(int(k))

        def read_exact(k):
            return _get_exact_k(int(k))

        # Attach lockstep sharded carrier metadata for _grids_kb_sharded, _orbital_source, _exact_values, project_probes
        read_sketch.sharded_carrier = (carried, 0, n_sk, slot_of_k, is_conj_of_k, k_par_of_k)
        read_exact.sharded_carrier = (carried, exact_at, n_ex, slot_of_k, is_conj_of_k, k_par_of_k)
    elif stored_is_trs_ibz and storage_trs_meta is not None:
        ibz_fk, f2s, f_conj, _, _ = storage_trs_meta

        def read_sketch(k):
            ki = int(k)
            sl = int(f2s[ki])
            arr = carried[sl, :n_sk]
            if f_conj[ki] and miller is not None and live is not None:
                kp = int(ibz_fk[sl])
                return apply_trs_G(arr, miller[kp], live[kp], kvecs_full[kp],
                                   miller[ki], live[ki], kvecs_full[ki])
            return arr

        def read_exact(k):
            ki = int(k)
            sl = int(f2s[ki])
            arr = carried[sl, exact_at:]
            if f_conj[ki] and miller is not None and live is not None:
                kp = int(ibz_fk[sl])
                return apply_trs_G(arr, miller[kp], live[kp], kvecs_full[kp],
                                   miller[ki], live[ki], kvecs_full[ki])
            return arr
    else:
        def read_sketch(k):
            return carried[int(k), :n_sk]

        def read_exact(k):
            return carried[int(k), exact_at:]

    read_sketch.psi_shape = (n_sk, ns, ng)
    read_exact.psi_shape = (n_ex, ns, ng)
    read_exact.exact_dedup = (unique_bands, judged_in_unique, occ_in_unique, occ_in_judged)
    if storage_trs_meta is not None and len(storage_trs_meta[0]) < nk:
        read_sketch.trs_k_indices = storage_trs_meta[0]
        read_sketch.trs_k_parent_pos = storage_trs_meta[1]
        read_sketch.trs_k_is_conj = storage_trs_meta[2]
        read_sketch.trs_k_minus = storage_trs_meta[4]
        if isinstance(carried, ShardedCarriedBands) or stored_is_trs_ibz:
            read_exact.trs_k_indices = storage_trs_meta[0]
            read_exact.trs_k_parent_pos = storage_trs_meta[1]
            read_exact.trs_k_is_conj = storage_trs_meta[2]
            read_exact.trs_k_minus = storage_trs_meta[4]

    summary = tuple((hi - lo, (hi - lo) if mix is None else int(mix.shape[0]), mix is None)
                    for lo, hi, mix in blocks)
    n_j, n_o = len(judged), len(occupied)
    fb = FaceBands(carried=carried, read_sketch=read_sketch, read_exact=read_exact, left=left, right=right,
                   n_occ=int(n_occ), left_e=(0, n_j), right_e=(n_j, n_j + n_o), n_occ_e=n_j + n_o,
                   sizes=tuple(int(v) for v in sizes), by_rule=asked is None, blocks=summary, intake=intake,
                   judged=judged - int(left_rel[0]),
                   lowered_from=None if lowered_from is None else int(lowered_from),
                   unique_exact_bands=unique_bands, judged_in_unique=judged_in_unique,
                   occ_in_unique=occ_in_unique, occ_in_judged=occ_in_judged)
    fb.trs_k_meta = trs_k_meta
    fb.use_trs = bool(trs_k_meta is not None and len(trs_k_meta[0]) < nk)
    return fb


def orbital_route(live, miller, n_bands: int, n_s: int, n_dev: int, limit_bytes: float,
                  *, n_k_stored: int | None = None, g_bounds=None, n_pw: int | None = None):
    """Where the face step takes the orbitals at the points from: ``(orbitals, text)``."""
    from . import es_nufft as en
    from .refine_face import grid_bytes_per_device
    from .refine_probes import _g_bounds_from_miller

    w, sigma = FACE_NUFFT
    live = np.asarray(live, dtype=bool)
    if g_bounds is None:
        safe = np.where(live[..., None], np.asarray(miller, dtype=np.int32), np.int32(0))
        g_bounds = _g_bounds_from_miller(safe, live)
    if n_pw is None:
        n_pw = int(live.sum(axis=1).max()) if live.size else 0
    nk_s = len(live) if n_k_stored is None else int(n_k_stored)
    per_dev = grid_bytes_per_device(nk_s, int(n_bands) * int(n_s), g_bounds, n_dev, w, sigma)
    allowed = FACE_GRID_FRACTION * float(limit_bytes)
    grid = tuple(int(v) for v in en.oversampled_grid(g_bounds, w=w, sigma=sigma))
    sizes = (f"kernel {2 * w} per axis, oversampling {sigma:g}, grid {grid}, {per_dev / 2.0 ** 30:.1f} GiB per "
             f"device against {allowed / 2.0 ** 30:.1f} allowed")
    if int(n_pw) >= FACE_GRID_MIN_PW:
        if per_dev <= allowed:
            return (int(w), float(sigma)), f"  [refine] orbitals at the points: interpolated from grids built once; {sizes}"
        return (int(w), float(sigma)), (
            f"  [refine] orbitals at the points: streamed NUFFT grids (host-spilled, exceeds "
            f"{allowed / 2.0 ** 30:.1f} GiB/dev); {sizes}"
        )
    why = f"at most {int(n_pw)} plane waves per k, fewer than {FACE_GRID_MIN_PW}"
    return "direct", (f"  [refine] orbitals at the points: plane-wave sum at every evaluation, sharded over k "
                      f"({why}); {sizes}")


def face_orbit_bytes(orbitals, live, miller, n_bands: int, n_s: int, n_points: int, n_dev: int,
                     *, n_k_stored: int | None = None, limit_bytes: float | None = None,
                     g_bounds=None) -> float:
    """Bytes per card of the face step's orbital source (``(k, b)``-sharded / streamed NUFFT grids or chunked direct)."""
    from .refine_face import (
        _EXACT_PHASE_BYTES, _U_GRID_RESIDENT_FRACTION, _kb_grid_layout, grid_bytes_per_device,
    )
    from .refine_probes import _g_bounds_from_miller

    live = np.asarray(live, dtype=bool)
    n_k, n_g = live.shape
    nk_s = n_k if n_k_stored is None else int(n_k_stored)
    if orbitals == "direct":
        k_loc = -(-nk_s // max(1, int(n_dev)))
        return 16.0 * k_loc * int(n_bands) * int(n_s) * n_g + min(48.0 * n_g * int(n_points), float(_EXACT_PHASE_BYTES))
    if g_bounds is None:
        safe = np.where(live[..., None], np.asarray(miller, dtype=np.int32), np.int32(0))
        g_bounds = _g_bounds_from_miller(safe, live)
    n_ch = int(n_bands) * int(n_s)
    raw = float(grid_bytes_per_device(nk_s, n_ch, g_bounds, n_dev,
                                      int(orbitals[0]), float(orbitals[1])))
    if limit_bytes is not None and raw > _U_GRID_RESIDENT_FRACTION * float(limit_bytes):
        _, _, _, n_slots = _kb_grid_layout(nk_s, n_ch, max(1, int(n_dev)))
        slots_per_dev = max(1, n_slots // max(1, int(n_dev)))
        if slots_per_dev > 1:
            slot_bytes = raw / float(slots_per_dev)
            u_budget = _U_GRID_RESIDENT_FRACTION * float(limit_bytes)
            k_res = max(1, min(slots_per_dev, int(u_budget // max(1.0, slot_bytes))))
            return float(k_res) * slot_bytes
    return raw


def face_bytes_estimate(*, n_k: int, n_s: int, n_g: int, n_points: int, n_q: int, n_probes: int, n_validation: int,
                        sketch, n_sketch: int, n_judged: int, n_occ: int, mesh_shape, orbit_bytes: float,
                        limit_bytes: float, route: str = "owners", q_group: int = 0,
                        solver_bytes: float = 0.0, cholesky_mesh: bool = True,
                        provider_context_bytes: float = 0.0, n_k_stored: int | None = None) -> float:
    """Estimated peak bytes per card of the face step (zero ``N x pairs``, zero ``dX/du``, subtiled 1-q Gram).

    * **Zero ``N x pairs``**: factored k-streamed GEMMs bound contraction scratch to ``<= _CONTRACTION_TILE_BYTES``
      (128 MiB) plus the ``(P, n_k, K_L, K_R)`` coupling slice instead of ``3 * 16 * n_k K_L K_R N``.
    * **Zero ``dX/du``**: pullback uses ``es_nufft.pull_bloch_nufft`` / chunked direct pullback, so ``at_points``
      holds ``X`` and ``gX`` only (``2 * X / P`` point-sharded on Cholesky mesh, ``2 * X`` on owners).
    * **Whole-mesh Cholesky (`1-q`)**: subtiled Gram (``1.15 * tile + 4 * _SUBTILE_BYTES``), single in-place
      ``potrf`` + ``2 * potrs`` (``1.25 * tile + solver_bytes + provider_context_bytes``), and 64-band streamed
      exact validation.  Strictly ``O(1)`` weak-scaling per GPU!
    """
    from .refine_face import (
        _CAPS_TILE_BYTES, _CONTRACTION_TILE_BYTES, _EXACT_GRID_TILE_BYTES,
        _EXACT_NUFFT_MIN_PW, _EXACT_PHASE_BYTES, _SUBTILE_BYTES, MESH_FACE_COPIES,
        _gram_panel_cap_bytes,
    )
    from .refine_probes import _BATCH_BYTES, _BLOCK_BYTES

    c16 = 16.0
    px, py = (max(int(v), 1) for v in mesh_shape)
    nd = px * py
    lim = float(limit_bytes)
    lcm = int(np.lcm(px, py))
    on_mesh = route == "mesh"
    use_chol = on_mesh and bool(cholesky_mesh) and (px == py)
    if use_chol:
        from distrib_la import potrf_padded_tile
        n_pad = -(-int(n_points) // nd) * nd
        if px > 1 and (n_pad // px) > 256:
            n_pad = potrf_padded_tile(n_pad // px, multiple=py, min_block=128) * px
    else:
        n_pad = -(-int(n_points) // lcm) * lcm
    nq_loc, nk_loc = -(-int(n_q) // nd), -(-int(n_k) // nd)
    li, lj = n_pad // px, n_pad // py
    tile = li * lj * c16

    # Bounded zero-N*pairs contraction transient (128 MiB GEMM tile + 1-q pair coupling buffer)
    pair_coup = max(int(n_probes), int(n_validation)) * n_k * int(sketch[0]) * int(sketch[1]) * c16
    contraction = float(_CONTRACTION_TILE_BYTES) + 2.0 * pair_coup

    if use_chol:
        # Subtiled all-q TRS Gram (with hoisted panels <= panel_cap + 512 MiB all-q scratch)
        # and in-place 1-q potrf + 2*potrs
        nk_trs_est = max(1, min(int(n_k), int(n_k_stored if n_k_stored is not None else n_q)))
        panels_raw = 2.0 * nk_trs_est * int(n_sketch) * n_s * max(li, lj) * c16
        panel_cap = float(_gram_panel_cap_bytes(lim))
        panels = panels_raw if panels_raw <= panel_cap else (2.0 * int(n_sketch) * n_s * max(li, lj) * c16)
        allq_scratch = max(4.0 * float(_SUBTILE_BYTES), float(512 << 20))
        gram = 1.15 * tile + panels + allq_scratch
        solve = 1.25 * tile + float(solver_bytes) + float(provider_context_bytes) + contraction
        at_points = 2.0 * int(n_sketch) * n_k * n_s * n_pad * c16 / nd
        # Streamed 64-band exact validation (point-sharded xo_loc + 64-band xl_loc + Gen-2 transient u_grid)
        ex_band_tile = min(64, max(1, int(n_judged)))
        ex_transient = (min(float(_EXACT_GRID_TILE_BYTES), 0.25 * lim)
                        if int(n_g) >= int(_EXACT_NUFFT_MIN_PW)
                        else min(48.0 * n_g * int(n_points), float(_EXACT_PHASE_BYTES)))
        exact = (nk_loc * ex_band_tile * n_s * n_g * c16
                 + n_k * (ex_band_tile + int(n_occ)) * n_s * n_pad * c16 / nd
                 + ex_transient + float(_CAPS_TILE_BYTES))
    elif on_mesh:
        stack = max(1, min(int(q_group or 1), int(n_q)))
        kept = ((n_k + 2) * n_s ** 2 + 2 * stack) * tile
        gram = kept if kept <= 0.6 * lim else (3 * n_s ** 2 + 2 * stack) * tile
        solve = max(MESH_FACE_COPIES * stack * tile + float(solver_bytes) + float(provider_context_bytes),
                    stack * tile + contraction)
        at_points = 2.0 * int(n_sketch) * n_k * n_s * int(n_points) * c16
        n_exact = int(n_judged) + int(n_occ)
        exact = (nk_loc * n_exact * n_s * n_g * c16 + n_k * n_exact * n_s * int(n_points) * c16
                 + min(48.0 * n_g * int(n_points), float(_EXACT_PHASE_BYTES)) + float(_CAPS_TILE_BYTES))
    else:
        stack = int(n_q)
        kept = ((n_k + 2) * n_s ** 2 + 2 * stack) * tile
        gram = kept if kept <= 0.6 * lim else (3 * n_s ** 2 + 2 * stack) * tile
        solve = (nq_loc + 2) * float(n_pad) ** 2 * c16 + contraction
        at_points = 2.0 * int(n_sketch) * n_k * n_s * int(n_points) * c16
        n_exact = int(n_judged) + int(n_occ)
        exact = (nk_loc * n_exact * n_s * n_g * c16 + n_k * n_exact * n_s * int(n_points) * c16
                 + min(48.0 * n_g * int(n_points), float(_EXACT_PHASE_BYTES)) + float(_CAPS_TILE_BYTES))

    descent = float(orbit_bytes) + at_points + max(gram, solve, exact)
    budgets = 1.25 * (min(float(_BLOCK_BYTES), 0.15 * lim) + min(float(_BATCH_BYTES), 0.14 * lim))

    def projection(n_band, n_l, n_r, probes):
        psi_full = n_k * n_band * n_s * n_g * c16
        psi_dev = (nk_loc * n_band * n_s * n_g * c16) if (nd > 1 and psi_full > 0.15 * lim) else psi_full
        # When project_probes auto-streams psi (psi_dev > 15% lim), only the block/batch budgets & couplings reside
        if nd > 1 and psi_dev > 0.25 * lim:
            psi_dev = 0.15 * lim
        return psi_dev + nq_loc * probes * n_k * n_l * n_r * c16 + budgets

    return max(descent,
               projection(int(n_sketch), int(sketch[0]), int(sketch[1]), max(int(n_probes), int(n_validation))),
               projection(int(n_judged) + int(n_occ), int(n_judged), int(n_occ), int(n_validation)))


def face_sketch_sizes(args, wfn, windows, fft_grid, n_points, mesh, limit, *, n_judged=None, sym=None,
                      miller=None, live=None, g_bounds=None):
    """The band sketch of this run and what the face step needs with it: ``(sizes, by_rule, lowered_from, bytes)``."""
    from common.gvec_fft_box import box_cells_to_miller

    from .refine_probes import _g_bounds_from_miller
    from .refine_sketch import default_sketch, fitted_sketch, parse_sketch, sketch_plan_counts

    (l0, l1), (r0, r1) = windows
    h0 = min(l0, r0)
    left_rel, right_rel, n_occ_rel = (l0 - h0, l1 - h0), (r0 - h0, r1 - h0), occupied_count(wfn.occs) - h0
    kvecs_full = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
    n_k = int(kvecs_full.shape[0])
    asked = parse_sketch(getattr(args, "refine_sketch", None))
    if limit is None:
        return (default_sketch(int(n_points), n_k) if asked is None else asked), asked is None, None, None
    o1 = min(max(int(n_occ_rel), right_rel[0]), right_rel[1])
    if miller is None or live is None:
        miller, live = box_cells_to_miller(np.asarray(wfn.box_index(k="full_bz")), fft_grid)
    live_b = np.asarray(live, dtype=bool)
    if g_bounds is None:
        safe = np.where(live_b[..., None], np.asarray(miller, dtype=np.int32), np.int32(0))
        g_bounds = _g_bounds_from_miller(safe, live_b)
    n_pw = int(live_b.sum(axis=1).max()) if live_b.size else 0
    _, n_s, verts = _channel_spec(args, wfn)
    n_dev = int(mesh.devices.size)
    judged = (l1 - l0) if n_judged is None else int(n_judged)
    n_k_stored = trs_irreducible_k_count(kvecs_full, sym)
    n_q_eff = len(verts) * n_k_stored
    from . import refine_face as _face
    how, q_group, refusal = _face.route_verdict(int(n_points), n_q_eff, mesh,
                                                str(getattr(args, "refine_face_route", None) or "auto"), limit)
    use_chol = False
    solver = 0.0
    ctx_bytes = 0.0
    if how == "mesh" and refusal is None:
        n_pad_m = _face._padded_extent(int(n_points), mesh, for_mesh=True)
        name_m, _ = _face.mesh_provider(mesh, n_pad_m)
        use_chol = _face._use_mesh_cholesky(mesh, name_m)
        solver = _face.mesh_workspace_bytes(mesh, n_pad_m if use_chol else _face._padded_extent(int(n_points), mesh),
                                            cholesky=use_chol)
        ctx_bytes = _face._provider_contexts(mesh)

    def estimate(sizes) -> float:
        _, left, right, _ = sketch_plan_counts(left_rel, right_rel, n_occ_rel, sizes)
        n_sketch = max(int(left[1]), int(right[1]))
        orbitals, _ = orbital_route(live_b, miller, n_sketch, n_s, n_dev, limit,
                                    n_k_stored=n_k_stored, g_bounds=g_bounds, n_pw=n_pw)
        return face_bytes_estimate(
            n_k=n_k, n_s=n_s, n_g=int(wfn.ngkmax), n_points=int(n_points), n_q=n_q_eff, n_probes=probe_count(args),
            n_validation=VALIDATION_PROBES, sketch=(left[1] - left[0], right[1] - right[0]), n_sketch=n_sketch,
            n_judged=judged, n_occ=max(0, o1 - right_rel[0]), mesh_shape=(mesh.shape["x"], mesh.shape["y"]),
            orbit_bytes=face_orbit_bytes(orbitals, live_b, miller, n_sketch, n_s, int(n_points), n_dev,
                                         n_k_stored=n_k_stored, limit_bytes=limit, g_bounds=g_bounds),
            limit_bytes=limit, route=how, q_group=q_group, solver_bytes=solver,
            cholesky_mesh=use_chol, provider_context_bytes=ctx_bytes, n_k_stored=n_k_stored)

    if asked is not None:
        return asked, False, None, estimate(asked)
    sizes, lowered_from = fitted_sketch(int(n_points), n_k, lambda s: estimate(s) <= DEVICE_FRACTION * limit)
    return sizes, True, lowered_from, estimate(sizes)


def _hull_energies(wfn, sym, h0: int, h1: int):
    """``(n_k, h1 - h0) float64`` band energies (Ry) of the hull at every full-zone k, or ``None`` when the file
    carries none (or fewer bands)."""
    energies = None
    wfn_el = getattr(wfn, "energies", None)
    if wfn_el is not None:
        el_np = np.asarray(wfn_el, dtype=np.float64)
        irr_k = np.asarray(sym.irr_idx_k, dtype=np.int64)
        if el_np.ndim == 3 and el_np.shape[0] >= 1 and el_np.shape[2] >= h1:
            energies = np.ascontiguousarray(el_np[0, irr_k, h0:h1])
    return energies


def refine_policy(args, wfn, deck, windows, fft_grid, group, n_points, mesh, *, strict: bool, sym=None,
                  miller=None, live=None, g_bounds=None):
    """Whether the refinement runs: ``(True, None)``, or ``(False, reason)`` for ``--refine auto``.

    ``strict`` (``--refine coulomb``): a failed condition refuses by name instead.  The conditions, all decided
    before the selection is spent: the charge or current channel (current requires ``nspinor == 2``); the static refusals
    of :func:`preflight` (options, occupations, the deck's Coulomb settings); the full uniform k grid; a point
    lattice the group maps onto itself; and :func:`device_bytes_estimate` for ``n_points`` within
    ``DEVICE_FRACTION`` of a card (``--refine-step face``: :func:`face_bytes_estimate` at the band sketch of
    :func:`face_sketch_sizes`, which lowers the rule's K to as little as 32 first).  ``windows`` as
    :func:`refine_selection`; ``group = (Rinv, tau)`` or ``(None, None)``.
    """
    from common.gvec_fft_box import refuse_residue_overflow
    from symmetry_maps import fine_lattice

    def skip(gate, got, want, why, fix):
        if strict:
            _refuse(gate, got, want, why, fix)
        return False, got

    step_options(args)                      # a misused option of the face step refuses under auto as well
    if deck is None and not strict:
        return False, "no GW input file (-i): J weighs by its Coulomb kernel"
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
    face_route = str(getattr(args, "refine_face_route", None) or "auto")
    if face_route == "mesh":
        # a route named on the command line that this mesh cannot run is refused under auto as well, as any
        # option that cannot be honoured: the whole mesh needs distrib_la's distributed LU solve
        from . import refine_face as _face
        name, why_not = _face.mesh_provider(mesh, _face._padded_extent(int(n_points or 1), mesh))
        if name is None:
            _refuse("refine_face_route", f"--refine-face-route mesh on a device mesh where distrib_la's distributed "
                    f"solve_lu does not resolve ({why_not})", "a mesh with that solver (CUDA: cuSOLVERMp; CPU: a "
                    "build with ScaLAPACK)", "on the whole-mesh route the pair Grams stay spread over the devices "
                    "and the library solves there; the q owners are the only route on this mesh",
                    "drop the option (auto takes the q owners), or --refine-face-route owners")
    if limit:
        # the face step has its own arrays (band sketch, Gram tiles on the mesh, whole matrices on the
        # q owners or the solver's copies on the mesh) on the file's full k grid; the rule's band sketch is
        # lowered as far as 1.5 pairs per point (never below K = 32) before the refinement is given up
        from . import refine_face as _face
        from .refine_sketch import SKETCH_FLOOR_PAIRS, SKETCH_MIN
        kvecs_full = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
        n_k = int(kvecs_full.shape[0])
        _, _, verts = _channel_spec(args, wfn)
        n_q_eff = len(verts) * trs_irreducible_k_count(kvecs_full, sym)
        how, _, refusal = _face.route_verdict(int(n_points), n_q_eff, mesh, face_route, limit)
        if refusal is not None:
            return skip("refine_memory", f"{int(n_points)} points on {n_k} k with the face step "
                        f"({limit / 1e9:.0f} GB per card, --refine-face-route {face_route}): {refusal}",
                        "the pair Grams of every q solved on their q owners or on the whole mesh",
                        "the step needs two solves with every pair Gram: whole matrices on a q owner, or the "
                        "matrices spread over the devices under distrib_la's distributed LU solve",
                        "fewer points, more devices, or --refine none")
        sizes, by_rule, _, est = face_sketch_sizes(
            args, wfn, windows, fft_grid, int(n_points), mesh, limit, sym=sym,
            miller=miller, live=live, g_bounds=g_bounds)
        if est > DEVICE_FRACTION * limit:
            sketch = ",".join(str(int(v)) for v in sizes)
            smallest = ("the smallest of the rule" if int(sizes[0]) <= SKETCH_MIN else
                        f"the smallest with {SKETCH_FLOOR_PAIRS:g} pairs per point")
            holds = ("a q owner whole N x N matrices" if how == "owners" else
                     "the copies of one q group that the whole-mesh solve needs")
            return skip("refine_memory", f"about {est / 1e9:.0f} GB per card for {int(n_points)} points on {n_k} k "
                        f"with the face step ({limit / 1e9:.0f} GB available) at band sketch {sketch}, "
                        f"{smallest if by_rule else 'from --refine-sketch'}",
                        f"at most {DEVICE_FRACTION:.0%} of a card",
                        f"a card holds its Gram tiles (N^2 n_k over the devices), {holds} "
                        "and the pair values at the points (n_k K_L K_R N), and every card the orbital grids of "
                        "its k", "fewer points, " + ("" if by_rule else "a smaller --refine-sketch, ")
                        + "more devices, or --refine none")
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
    step_options(args)
    require_refine_channel(args.density_mode, getattr(wfn, "nspinor", None))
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
    kgrid_full: tuple[int, int, int] = (1, 1, 1)
    kgrid_refine: tuple[int, int, int] = (1, 1, 1)
    coarse_k_idx: np.ndarray | None = None
    k_class: np.ndarray | None = None
    # ``left_rel``, ``right_rel``, ``n_occ_rel`` and ``energies`` above stay those of the ORIGINAL band axis
    # (the estimate speaks of its left bands); the windows of the sketched axis are in ``face``.
    face: FaceBands | None = None
    orbitals: object = "direct"             # refine_face's ``orbitals``: "direct" or (w, sigma)
    card_bytes: float | None = None         # the bytes of one card every process agreed on (refine_face.card_bytes)
    # per q set: (the pairs of the descent with the VALIDATION couplings, the exact pairs with them or None)
    validation_by_q_key: dict = field(default_factory=dict)
    # When True (production kmeans_cli), compact ShardedCarriedBands in place to drop sketched rows once
    # probe projections and the cached orbital source (_STATE['sources']) have consumed them.
    allow_sketch_eviction: bool = False

    def release(self) -> None:
        """Drop cached problem couplings, host wavefunction references, and device refine caches."""
        self.by_q_key.clear()
        self.validation_by_q_key.clear()
        self.psi = None
        self.read_psi_G = None
        if self.face is not None:
            from . import refine_face
            self.face = None
            refine_face.release()           # the orbital sources and q tables on the devices
        from .refine_probes import release_refine_caches
        release_refine_caches()


def _load_host_free_dev(wfn, *, bands: tuple[int, int], k, bispinor: bool = False, bispinor_lift=None) -> np.ndarray:
    """Load process-local ``psi(G)`` onto host, using ``as_numpy=True`` when supported to avoid H2D+D2H."""
    kw = dict(bands=bands, k=k)
    if bispinor:
        kw.update(bispinor=True, bispinor_lift=bispinor_lift)
    try:
        arr = wfn.load_process_local(**kw, as_numpy=True)
    except TypeError as exc:
        if "as_numpy" not in str(exc):
            raise
        arr = wfn.load_process_local(**kw)
    if isinstance(arr, np.ndarray):
        return np.ascontiguousarray(arr, dtype=np.complex128)
    out = np.array(arr, dtype=np.complex128, copy=True)
    if hasattr(arr, "delete"):
        try:
            arr.delete()
        except Exception:
            pass
    return out


def _face_context(args, wfn, sym, fft_grid, *, Rinv, tau, kgrid, shift, kvecs_full, kpts, k_node_dev, windows,
                  deck, mesh, log, n_points, kept, miller=None, live=None, g_bounds=None, cells=None) -> RefineContext:
    """The :class:`RefineContext` of the face step, the default (:func:`prepare_refine_context` has run
    the preflight and resolved the group and the grid nodes ``kpts`` of the file's full k grid).

    The band sketch for ``n_points`` (:func:`face_sketch_sizes`), the sketched bands and the exact bands of the
    estimate on the host of every process (:func:`face_bands`: from ``kept``, or read from the file), where the
    orbitals at the points come from (:func:`orbital_route`), and the tables of every k and q of the grid.  No
    k-grid downsampling, no IBZ table and no symmetry reduction: random band combinations do not transform as
    bands do.  ``left_rel``, ``right_rel``, ``n_occ_rel`` and ``energies`` of the context are those of the
    ORIGINAL band axis; the windows of the sketched axis are in ``face``.
    """
    from common.gvec_fft_box import box_cells_to_miller, refuse_nyquist_slots, refuse_residue_overflow
    from symmetry_maps import fine_lattice

    from .refine_face import card_bytes, route_text, route_verdict
    from .refine_probes import _g_bounds_from_miller

    if n_points is None:
        _refuse("refine_options", "--refine-step face without the point count", "n_points of the selection",
                "the rule sizes the band sketch by the point count", "pass n_points to prepare_refine_context")
    n_occ = occupied_count(wfn.occs)
    (l0, l1), (r0, r1) = windows
    h0, h1 = min(l0, r0), max(l1, r1)
    left_rel, right_rel, n_occ_rel = (l0 - h0, l1 - h0), (r0 - h0, r1 - h0), n_occ - h0
    if cells is None:
        cells = np.asarray(wfn.box_index(k="full_bz"))
    else:
        cells = np.asarray(cells)
    refuse_nyquist_slots(cells, fft_grid, "kmeans_cli --refine coulomb")
    if miller is None or live is None:
        miller, live = box_cells_to_miller(cells, fft_grid)
    live_b = np.asarray(live, dtype=bool)
    if g_bounds is None:
        safe = np.where(live_b[..., None], np.asarray(miller, dtype=np.int32), np.int32(0))
        g_bounds = _g_bounds_from_miller(safe, live_b)
    n_pw = int(live_b.sum(axis=1).max()) if live_b.size else 0
    # the estimate is made for the left bands the tolerance speaks of (within NEAR_GAP_EV of the gap)
    energies = _hull_energies(wfn, sym, h0, h1)
    near = near_gap_bands(energies, left_rel, n_occ_rel)
    # the sketch: --refine-sketch, or the rule's K for this count, lowered while the step would not fit a card
    limit = _device_limit(deck)
    # one card, the same number on every process: every choice of a device program on this step reads it (the
    # orbital source here; in refine_face the Gram tiles kept or rebuilt per q, the route and its q groups)
    card = card_bytes(mesh, limit)
    # where the two solves per q run (the q owners, or the whole mesh when a matrix does not fit one), decided
    # before any band is read; a route that cannot run refuses here by name
    face_route = str(getattr(args, "refine_face_route", None) or "auto")
    _, n_s_eff, verts = _channel_spec(args, wfn)
    n_v = len(verts)
    n_q_eff = n_v * trs_irreducible_k_count(kvecs_full, sym)
    how, _, refusal = route_verdict(int(n_points), n_q_eff, mesh, face_route, card)
    if refusal is not None:
        _refuse("refine_face_route", f"{int(n_points)} points on the {how!r} route (--refine-face-route "
                f"{face_route}): {refusal}", "the pair Grams of every q solved on their q owners or on the whole "
                "mesh", "the step needs two solves with every pair Gram",
                "fewer points, more memory per card, more devices, or --refine none")
    n_judged = int(np.count_nonzero(near)) if near is not None and np.any(near) else l1 - l0
    sizes, _, lowered_from, est_bytes = face_sketch_sizes(
        args, wfn, windows, fft_grid, int(n_points), mesh, limit, n_judged=n_judged, sym=sym,
        miller=miller, live=live_b, g_bounds=g_bounds)
    face = face_bands(args, wfn, sym, mesh, hull=(h0, h1), left_rel=left_rel, right_rel=right_rel,
                      n_occ_rel=n_occ_rel, kvecs_full=kvecs_full, cells=cells, n_points=int(n_points), near=near,
                      sizes=sizes, lowered_from=lowered_from, kept=kept, miller=miller, live=live_b,
                      card_bytes=card)
    from .refine_sketch import pairs_per_point
    face.pairs_per_point = pairs_per_point(len(kpts), face.left[1] - face.left[0], face.right[1] - face.right[0],
                                           int(n_points))
    trs_k_idx = getattr(face.read_sketch, "trs_k_indices", None)
    nk_stored = len(trs_k_idx) if trs_k_idx is not None else len(kpts)
    orbitals, orbitals_text = orbital_route(live_b, miller, face.n_sketch, n_s_eff, int(mesh.devices.size),
                                            card, n_k_stored=nk_stored, g_bounds=g_bounds, n_pw=n_pw)
    kq_all, q_all = _pair_q_table(kpts, kgrid, shift)
    qs_trs, _, _, trs_q_reduced = _trs_q_selection(q_all, sym, allow_trs=bool(getattr(face, "use_trs", False)))
    if log is not None:
        log.info(face.text())
        log.info(orbitals_text)
        log.info(route_text(int(n_points), n_v * len(qs_trs), mesh, face_route, card))
        from .refine_face import _padded_extent
        n_pad_l = _padded_extent(int(n_points), mesh, for_mesh=(how == "mesh"))
        est_txt = f"{est_bytes / 1e9:.1f} GB/card" if est_bytes else "unbounded"
        v_txt = f" x {n_v} vertices" if n_v > 1 else ""
        trs_txt = (f", TRS k {nk_stored}/{len(kpts)} q {len(qs_trs)}/{len(q_all)}{v_txt}" if trs_q_reduced
                   else (f", q {len(qs_trs)}{v_txt}" if n_v > 1 else ""))
        storage = "local derivatives when resident" if (how == "owners" and orbitals != "direct") else "zero-dX"
        log.info(f"  [refine] layout: route={how}, N={int(n_points)} (N_pad={n_pad_l}), "
                 f"K={face.sizes[0]} ({face.pairs_per_point:.1f} pairs/pt), zero-pairs/{storage}{trs_txt}, "
                 f"descent={FACE_DESCENT}, est {est_txt}")
    fine = fine_lattice(fft_grid, Rinv, tau)
    refuse_residue_overflow(fft_grid, fine, "kmeans_cli --refine coulomb")
    return RefineContext(
        Rinv=Rinv, tau=tau, kpts=kpts, k_node_dev=k_node_dev,
        left_rel=left_rel, right_rel=right_rel, n_occ_rel=n_occ_rel,
        psi=face.carried, read_psi_G=face.read_sketch, miller=miller, live=live,
        kq_all=kq_all, q_all=q_all, probe_miller_all=_probe_sphere(fft_grid),
        avec=np.asarray(wfn.avec, dtype=np.float64) * float(wfn.alat),
        sym_group=None, energies=energies, k_hint=None, fine=fine,
        trs_allowed=bool(getattr(face, "use_trs", False)),
        kgrid_full=kgrid, kgrid_refine=kgrid, face=face, orbitals=orbitals, card_bytes=card,
    )


def prepare_refine_context(args, wfn, sym, fft_grid, *, group, windows, deck, mesh, log,
                           preloaded_psi: dict | None = None,
                           downsample_k: bool = True, sketch_virtual: bool = True,
                           n_points: int | None = None, kept: KeptBands | None = None,
                           miller=None, live=None, g_bounds=None, cells=None) -> RefineContext:
    """Build a reusable face-step :class:`RefineContext` shared across all ``n_starts``.

    Delegates to :func:`_face_context` (the file's full k grid, the band sketch of :mod:`centroid.refine_sketch`;
    ``n_points`` sizes the sketch and is required; ``kept``, from :func:`keep_face_bands`, are the bands the
    weight sweep mixed so that the file is not read here). ``downsample_k`` and ``sketch_virtual`` are retained
    as ignored keyword arguments for call-site compatibility.
    """
    del downsample_k, sketch_virtual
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

    if preloaded_psi is not None:
        preloaded_psi.clear()
    return _face_context(args, wfn, sym, fft_grid, Rinv=Rinv, tau=tau, kgrid=kgrid, shift=shift,
                         kvecs_full=kvecs_full, kpts=kpts_full, k_node_dev=k_node_dev, windows=windows,
                         deck=deck, mesh=mesh, log=log, n_points=n_points, kept=kept,
                         miller=miller, live=live, g_bounds=g_bounds, cells=cells)


def _refine_selection_face(args, wfn, sym, rows, fft_grid, *, ctx: RefineContext, deck, mesh, log, accept_cap,
                           t0: float):
    """:func:`refine_selection` on the face step, the default (``ctx.face`` set; same arguments and return).

    Every k and q of the file's grid with unit weight and no symmetry reduction (the sketched pair set is not
    symmetric under the operations).  Two sets of probes: the descent's on the sketched pairs, what J and its
    gradient see; and ``VALIDATION_PROBES`` of another seed stream, which the points are never moved on, on the
    sketched pairs and on the exact pairs (judged left bands x occupied right bands).  The descent is the balanced
    host L-BFGS of ``refine_descent.refine_points_face`` on ``refine_face.value_and_grad_face``; the estimate is
    ``refine_face.exchange_sums_face`` with the validation probes, once at the result, and with
    ``--refine-stop-at`` at every ``STOP_CHECK_EVERY``-th accepted iterate.
    """
    import hashlib
    import time
    from types import SimpleNamespace

    from common.collectives import all_gather_processes
    from symmetry_maps import CLOSURE_TOL_DEFAULT, verify_centroid_orbit_closure

    from . import refine_face as _face
    from . import refine_probes as _rp
    from .face_projection import project_pair
    from .refine_probes import RefineProblem, draw_probes, project_probes, release_refine_caches, split_probe_couplings

    face = ctx.face
    if getattr(args, "require_probe_rms", None) is not None and (
            face.n_judged <= 0 or face.n_exact <= face.n_judged):
        _refuse("refine_probe_rms", "empty validation window",
                "near-gap left bands and occupied right bands",
                "an empty exchange sample cannot certify the RMS bound",
                "expand the fit windows or drop --require-probe-rms")
    Rinv, tau, fine = ctx.Rinv, ctx.tau, ctx.fine
    is_curr, _, vertices = _channel_spec(args, wfn)
    n_v = len(vertices)
    n_probe = probe_count(args)
    qs, weights, q_is_trim, use_trs_q = _trs_q_selection(
        ctx.q_all, sym, allow_trs=bool(ctx.trs_allowed and getattr(face, "use_trs", False)))
    use_ibz = bool(use_trs_q)
    q_key = (bool(use_ibz), tuple(int(x) for x in qs))
    cached = ctx.by_q_key.get(q_key)
    validation, exact = ctx.validation_by_q_key.get(q_key, (None, None))
    face_route = str(getattr(args, "refine_face_route", None) or "auto")
    how_est = _face.factor_route(len(rows), n_v * len(qs), mesh, face_route, ctx.card_bytes)
    keep_pad_c = (how_est == "mesh") and (int(mesh.devices.size) > 1)
    if cached is not None:
        qs, weights, use_ibz, n_g, problem, _ = cached
        t_probe = 0.0
    else:
        qpts = ctx.q_all[qs]
        v = coulomb_table(deck, wfn, qpts, ctx.probe_miller_all, kgrid=ctx.kgrid_refine)
        keep = np.any(v > 0.0, axis=0)
        probe_miller, v = ctx.probe_miller_all[keep], v[:, keep]
        n_g = int(len(probe_miller))
        xi = draw_probes(np.sqrt(v), n_random=n_probe - N_DETERMINISTIC_PROBES, n_det=N_DETERMINISTIC_PROBES,
                         seed=int(args.seed))
        kq_sel = ctx.kq_all[qs]
        xi_val = draw_probes(np.sqrt(v), n_random=VALIDATION_PROBES - N_DETERMINISTIC_PROBES,
                             n_det=N_DETERMINISTIC_PROBES, seed=int(args.seed) + VALIDATION_SEED)
        problem = RefineProblem(
            read_psi_G=face.read_sketch, miller=ctx.miller, live=ctx.live, kpts=ctx.kpts, kq=kq_sel,
            couplings=None, q_weight=weights, left=face.left, right=face.right, n_occ=face.n_occ,
            ridge_rel=RIDGE_REL)
        t_p0 = time.perf_counter()
        # Fuse Call 1 (validation probes) + Call 2 (descent probes) into ONE sweep over the sketched rows!
        xi_both = np.concatenate([xi_val, xi], axis=1)
        exact = None
        if face.n_exact > face.n_judged:
            exact = RefineProblem(
                read_psi_G=face.read_exact, miller=ctx.miller, live=ctx.live, kpts=ctx.kpts, kq=kq_sel,
                couplings=None, q_weight=weights, left=face.left_e, right=face.right_e, n_occ=face.n_occ_e,
                ridge_rel=RIDGE_REL)
        pair = project_pair(
            problem, exact, qpts, probe_miller, xi_both, xi_val,
            fft_grid=fft_grid, mesh=mesh, card_bytes=ctx.card_bytes, keep_padded=keep_pad_c,
            cache=_rp._SHARDED_PROBE_CACHE, vertices=vertices,
        )
        if pair is None:
            c_both = project_probes(problem, qpts, probe_miller, xi_both, fft_grid=fft_grid, mesh=mesh,
                                    keep_padded=keep_pad_c, card_bytes=ctx.card_bytes, vertices=vertices)
            c_ex = None
        else:
            c_both, c_ex = pair
            del pair
        c_val, c_des = split_probe_couplings(c_both, int(xi_val.shape[1]), mesh, keep_padded=keep_pad_c)
        kq_slots = np.tile(kq_sel, (n_v, 1)) if is_curr else kq_sel
        w_slots = np.tile(weights, n_v) if is_curr else weights
        qv_slots = np.repeat(np.asarray(vertices, dtype=np.int32), len(qs)) if is_curr else None
        validation = problem._replace(kq=kq_slots, q_weight=w_slots, q_vertex=qv_slots, couplings=c_val)
        problem = problem._replace(kq=kq_slots, q_weight=w_slots, q_vertex=qv_slots, couplings=c_des)
        if exact is not None:
            if c_ex is None:
                c_ex = project_probes(exact, qpts, probe_miller, xi_val, fft_grid=fft_grid, mesh=mesh,
                                      keep_padded=keep_pad_c, card_bytes=ctx.card_bytes, vertices=vertices)
            c_ex_out = c_ex if keep_pad_c else _face._on_this_process(c_ex, mesh)
            if c_ex_out is not c_ex:
                _face._safe_delete_arr(c_ex)
            exact = exact._replace(kq=kq_slots, q_weight=w_slots, q_vertex=qv_slots, couplings=c_ex_out)
            del c_ex, c_ex_out
        ctx.validation_by_q_key[q_key] = (validation, exact)
        release_refine_caches()
        t_probe = time.perf_counter() - t_p0
        ctx.by_q_key[q_key] = (qs, weights, use_ibz, n_g, problem, t_probe)
        # In production kmeans_cli (allow_sketch_eviction=True), pre-populate the cached orbital source
        # and immediately compact ShardedCarriedBands in place to evict dead sketched rows before L_host
        # and all-q Gram spills allocate (saves O(n_sketch / P) host RAM on every rank with zero copy spike).
        if ctx.allow_sketch_eviction and face.n_sketch > 0:
            from .refine_sketch import ShardedCarriedBands
            if isinstance(face.carried, ShardedCarriedBands):
                _face._orbital_source(
                    problem, mesh, ctx.orbitals, ctx.card_bytes, n_points_hint=int(len(rows)),
                )
                freed_sk = face.carried.drop_sketch_rows(face.n_sketch)
                if freed_sk > 0 and log is not None:
                    log.debug(
                        "  [refine] evicted %d sketched rows from ShardedCarriedBands (freed %.2f GiB/rank)",
                        int(face.n_sketch), freed_sk / float(1 << 30),
                    )

    # --refine-stop-at F: end the descent at the first checked iterate whose estimate is at or below F x --tolerance
    raw_stop_at = float(getattr(args, "refine_stop_at", 0.0) or 0.0)
    if is_curr and raw_stop_at > 0.0:
        if log is not None:
            log.info("  [refine] --refine-stop-at is ignored in current mode "
                     "(--tolerance is on the charge Sigma_x scale, not transverse exchange)")
        stop_at = 0.0
    else:
        stop_at = raw_stop_at * float(getattr(args, "tolerance", 5.0))
    t_face = dict(seconds=0.0, evals=0, first=0.0, estimate=0.0, estimates=0)
    last_eval: dict[bytes, tuple] = {}
    estimated: dict[bytes, tuple] = {}

    def key_of(trial) -> bytes:
        return np.ascontiguousarray(trial, dtype=np.int64).tobytes()

    def estimate(trial, lattice):
        key = key_of(trial)
        if key not in estimated:
            t_e = time.perf_counter()
            if exact is None:
                got = (np.zeros((len(ctx.kpts), face.n_judged, 3)), float("nan"), float("nan"))
            else:
                out = _face.exchange_sums_face(validation, exact, trial, lattice, mesh=mesh,
                                               orbitals=ctx.orbitals, route=face_route, budget=ctx.card_bytes)
                bc = out.band_caps
                # Under TRS q-reduction, pair c_q(k) and c_{-q}(k) = c_q(-k) so per-k band_caps is exact!
                if use_trs_q and getattr(face, "trs_k_meta", None) is not None:
                    k_minus = face.trs_k_meta[4]
                    bc = 0.5 * (bc + bc[k_minus])
                got = (bc, float(out.j_v), float(out.j_x))
            t_face["estimate"] += time.perf_counter() - t_e
            t_face["estimates"] += 1
            if len(estimated) >= 4:
                estimated.pop(next(iter(estimated)))
            estimated[key] = got
        return estimated[key]

    from common.progress import LoopProgress
    _max_iters_i = max(1, int(args.refine_iterations))
    _desc_prog = LoopProgress(
        _max_iters_i,
        title="Coulomb refinement descent",
        item_name="eval",
        max_updates=10,
        quiet_single=True,
        max_interval_s=15.0,
    ).start()

    def on_eval(phase: str, trial, out, dt: float) -> None:
        if t_face["evals"] == 0:
            t_face["first"] = dt
        t_face["seconds"] += dt
        t_face["evals"] += 1
        if phase == "b":
            if len(last_eval) >= 32:
                last_eval.pop(next(iter(last_eval)))
            last_eval[key_of(trial)] = (float(out.j_v), float(out.j_x))
        _ev_n = int(t_face["evals"])
        if _ev_n <= _max_iters_i:
            _j_val = float(getattr(out, "j_v", float("nan"))) + float(getattr(out, "j_x", 0.0))
            _desc_prog.step(note=f"phase {phase} eval {_ev_n} (J={_j_val:.3e})")

    # the estimate costs an evaluation and the exact bands' sum: at every STOP_CHECK_EVERY-th accepted iterate
    accepted = [0]
    w_sum_stop = float(np.sum(weights))

    def estimate_meets(trial) -> bool:
        accepted[0] += 1
        if accepted[0] % STOP_CHECK_EVERY:
            return False
        return float(exchange_score(estimate(trial, fine)[0], None, q_weight_sum=w_sum_stop)["near_rms"]) <= stop_at

    met = estimate_meets if stop_at > 0.0 else None
    t_desc = time.perf_counter()
    # Deterministic 2-phase continuation ([Gamma, diag-edge]@1e-9 -> all-q@1e-9) when enabled
    # (auto on dense grids n_q >= 8 & max_iters >= 8, or explicit args.refine_two_phase=True for n_q >= 3),
    # descending with the balanced L-BFGS on J (FACE_DESCENT) and keeping L_host warm for final validation.
    try:
        res = _face.refine_face_two_phase(
            problem, rows, fft_grid, Rinv, tau, ctx.avec,
            mesh=mesh, fine_lattice=fine, max_iters=int(args.refine_iterations), stop=STOP_RULE,
            orbitals=ctx.orbitals, route=face_route, budget=ctx.card_bytes, method=FACE_DESCENT,
            accept_cap=accept_cap, met=met, two_phase=getattr(args, "refine_two_phase", None),
            on_eval=on_eval,
        )
    finally:
        _desc_prog.finish()
    t_desc = time.perf_counter() - t_desc
    # every rank ran the host descent on the replicated J and gradient: one set, or a refusal (32-byte digests)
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
    hit = last_eval.get(key_of(res.rows))
    if hit is None:                         # the result's evaluation left the cache: J_v and J_x of the descent
        final = _face.value_and_grad_face(problem, res.rows, res.lattice, mesh=mesh, orbitals=ctx.orbitals,
                                          route=face_route, budget=ctx.card_bytes)
        hit = (float(final.j_v), float(final.j_x))
    j_v_end, j_x_end = hit
    # the estimate of the result (computed already when the stop rule ended the descent on these rows)
    caps_end, j_v_val, j_x_val = estimate(res.rows, res.lattice)
    later = (t_face["seconds"] - t_face["first"]) / max(1, t_face["evals"] - 1)
    how, streamed = _face._STATE.get("last_route", ("?", False))
    on_mesh = _face._STATE.get("last_mesh") if how == "mesh" else None
    tp_info = _face._STATE.get("last_two_phase") or {}
    allq_gram = bool(on_mesh is not None and int(on_mesh.get("allq_gram_passes", 0)) > 0)
    if how == "owners":
        solved = "q owners"
    elif on_mesh is None:
        solved = "whole mesh"
    elif on_mesh.get("algo") == "cholesky":
        n_trim = int(on_mesh.get("real_trim_q", 0))
        trim_note = f", real TRIM q {n_trim}/{n_v * len(qs)}" if n_trim > 0 else ""
        solved = (f"whole mesh (1-q Cholesky + 2x potrs by {on_mesh['provider']}, "
                  f"PCG hits {on_mesh.get('pcg_hits', 0)} / refreshes {on_mesh.get('pcg_refreshes', 0)}, "
                  f"max res {on_mesh.get('max_rel_res', 0.0):.2e}{trim_note})")
    else:
        solved = (f"whole mesh (two LU solves per q by {on_mesh['provider']}, the q in {on_mesh['groups']} "
                  f"group{'s' if on_mesh['groups'] != 1 else ''})")
    gram_note = "; all-q subtile Gram" if allq_gram else ("; Gram tiles rebuilt per q" if streamed else "")
    tp_note = (
        f"; two-phase ({int(tp_info.get('evals_a', 0))}+{int(tp_info.get('evals_b', 0))} evals, "
        f"ridge_a={float(tp_info.get('ridge_a', _face.FACE_PHASE_A_RIDGE)):g})"
        if tp_info.get("used") else ""
    )
    grids = ctx.orbitals != "direct"
    log.info(f"  [refine] face step: {t_face['evals']} evaluations, first {t_face['first']:.2f} s (with its "
             f"compile and the {'grids' if grids else 'tables'}), then {later:.3f} s each; orbitals "
             f"{'interpolated' if grids else 'plane-wave sum'}; factorization by the {solved}"
             f"{gram_note}; the estimate "
             + (f"at every {STOP_CHECK_EVERY}th accepted iterate and at the result" if stop_at > 0.0
                else "once, at the result")
             + f": {t_face['estimates']} in {t_face['estimate']:.2f} s (one solve with the validation "
               f"right-hand sides and the exact bands summed over their plane waves, each){tp_note}")
    # the sums exist for the judged (near-gap) left bands only: every row counts, there is no all-band figure
    score = exchange_score(caps_end, None, q_weight_sum=float(np.sum(weights)), k_class=None)
    score["all_rms"] = float("nan")
    receipt = dict(j_start=res.value_start, j_end=res.value, j_v_end=j_v_end, j_x_end=j_x_end,
                   evals=res.n_evals, iterates=len(hist) - 1,
                   last_decrease=float(last), stop=res.stop, probes=(n_probe - N_DETERMINISTIC_PROBES, N_DETERMINISTIC_PROBES),
                   q_eval=len(qs), n_q=len(ctx.q_all), n_vertices=n_v, use_ibz=use_ibz, seed=int(args.seed), sys_dim=int(deck["sys_dim"]),
                   n_g=n_g, lattice=tuple(res.lattice), closed_wfn_ops=bool(verdict[1].closed),
                   n_wfn_ops=n_tran, n_set_ops=int(len(Rinv)), seconds=time.perf_counter() - t0,
                   seconds_probes=t_probe, seconds_descent=t_desc,
                   k_node_dev=ctx.k_node_dev,
                   x_near=score["near_rms"], x_near_max=score["near_max"], x_near_kmean=score["near_kmean"],
                   x_all=score["all_rms"], x_near_resid=score["near_resid"], x_near_sx=score["near_sx"],
                   x_near_bands=score["near_bands"], x_signed=score["signed"],
                   step="face", descent=FACE_DESCENT, sketch=tuple(face.sizes), sketch_bands=int(face.n_sketch),
                   exact_bands=int(face.n_exact), x_bands=np.asarray(face.judged, dtype=np.int64),
                   validation_probes=(VALIDATION_PROBES - N_DETERMINISTIC_PROBES, N_DETERMINISTIC_PROBES),
                   j_v_validation=j_v_val, j_x_validation=j_x_val, estimates=int(t_face["estimates"]),
                   two_phase=bool((_face._STATE.get("last_two_phase") or {}).get("used", False)))
    v_tag = f", {n_v} current vertices" if is_curr else ""
    log.info(f"  [refine] J {res.value_start:.6e} -> {res.value:.6e} in {res.n_evals} evaluations "
             f"({len(hist) - 1} iterates, stopped by: {res.stop}; last {STOP_RULE[0]}-iterate decrease {last:.3g}, "
             f"rule < {STOP_RULE[1]:g}); "
             f"probes {n_probe - N_DETERMINISTIC_PROBES}+{N_DETERMINISTIC_PROBES} on {n_g} G, "
             f"q {len(qs)}/{len(ctx.q_all)} ({'TRS' if use_ibz else 'full grid'}{v_tag}), "
             f"sys_dim {int(deck['sys_dim'])}; lattice {res.lattice}; closed under the {n_tran} wavefunction "
             f"operations: {verdict[1].closed}; {receipt['seconds']:.1f} s (probes {t_probe:.1f} s, "
             f"descent {t_desc:.1f} s); stored k off the grid nodes by at most {receipt['k_node_dev']:.2e}")
    sx_label = "|Sigma_x,TT|" if is_curr else "|Sigma_x|"
    log.info(f"  [refine] exchange error by {VALIDATION_PROBES} validation probes (not the descent's): "
             f"{_fmt_mev(score['near_rms'])} meV rms (max {_fmt_mev(score['near_max'])}) "
             f"over k and the {score['near_bands']} left bands within {NEAR_GAP_EV:g} eV of the gap (mean {sx_label} "
             f"{_fmt_ev(score['near_sx'])} eV; rms of the k-means {_fmt_mev(score['near_kmean'])}), near-gap bands only; "
             f"residual norm of the near-gap bands {_fmt_mev(score['near_resid'])} meV; J_v {j_v_val:.3e}, J_x "
             f"{j_x_val:.3e} of this fit on the validation probes")
    return SimpleNamespace(rows=res.rows, lattice=tuple(res.lattice), receipt=receipt)


def refine_selection(args, wfn, sym, rows, fft_grid, *, group, windows, deck, mesh, log, accept_cap=False,
                     context: RefineContext | None = None):
    """``kmeans_cli --refine coulomb``: the orbit-closed selection moved downhill in J on the 2-D face step.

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

    t0 = time.perf_counter()
    ctx = (prepare_refine_context(args, wfn, sym, fft_grid, group=group, windows=windows, deck=deck, mesh=mesh, log=log,
                                  n_points=int(len(rows)))
           if context is None else context)
    if ctx.face is None:
        _refuse("refine_options", "RefineContext without face data", "a face-step RefineContext",
                "the retired 'kernel' step was removed; only the 2-D face step is supported",
                "build the context via prepare_refine_context(..., n_points=len(rows))")
    return _refine_selection_face(args, wfn, sym, rows, fft_grid, ctx=ctx, deck=deck, mesh=mesh, log=log,
                                  accept_cap=accept_cap, t0=t0)


def receipt_line(receipt) -> str:
    """The provenance line the refined centroid file carries (one line, after the selection's header)."""
    n_v = int(receipt.get("n_vertices", 1) or 1)
    v_txt = f" x {n_v} vertices" if n_v > 1 else ""
    return (f"refine: coulomb J {receipt['j_start']:.6e} -> {receipt['j_end']:.6e}, {receipt['evals']} evaluations, "
            f"{receipt['iterates']} iterates, stopped by: {receipt['stop']}, last {STOP_RULE[0]}-iterate decrease "
            f"{receipt['last_decrease']:.3g} (rule < {STOP_RULE[1]:g}), probes {receipt['probes'][0]}+{receipt['probes'][1]}, "
            f"q stars {receipt['q_eval']}/{receipt['n_q']}{v_txt}, sys_dim {receipt['sys_dim']}, seed {receipt['seed']}")
