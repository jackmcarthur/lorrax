"""Coulomb refinement stage of centroid selection (``kmeans_cli --refine coulomb``).

Host-side L1 orchestrator (no ``jax.sharding`` here; mesh programs live in ``refine_probes``,
``refine_face``, and ``refine_sketch``): preflight/policy gating, bare Coulomb table construction,
face-step memory/sketch sizing, band intake (weight-sweep kept bands, raw/unfolded chunk mixing,
and pure-TRS IBZ unfolding), probe projection, descent orchestration, and symmetry-closure receipts.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import math
import time
from types import SimpleNamespace

import numpy as np

# ── Shared stage & face-step constants ───────────────────────────────────────────────────────────────────────────────
_VHEAD_CACHE: dict = {}
N_DETERMINISTIC_PROBES, VIRTUAL_SKETCH_TARGET, STOP_RULE, RIDGE_REL = 1, 256, (5, 0.03), 1e-9
OCC_TOL, TAU_DENOMINATOR, TAU_SNAP_TOL, DEVICE_FRACTION = 1e-6, 48, 1e-6, 0.85
NEAR_GAP_EV, RY_EV, FULL_GRID_K_TOL = 10.0, 13.605693122994, 1e-6
REFINE_STEPS, REFINE_STEP_DEFAULT = ("face",), "face"
FACE_NUFFT, FACE_GRID_FRACTION, FACE_GRID_MIN_PW = (6, 1.5), 0.45, 20000
FACE_PROBES, VALIDATION_PROBES, VALIDATION_SEED = 4, 8, 104729
STOP_CHECK_EVERY, FACE_KEEP_FRACTION, FACE_DESCENT = 5, 0.25, "balanced"


def _refuse(name: str, got: str, want: str, why: str, fix: str):
    raise ValueError(f"GATE {name}: got: {got}; want: {want}; why: {why}; fix: {fix}")


# ── Energy/score helpers, grid & occupation gates, channel/probe/k-grid utilities ────────────────────────────────────
def near_gap_bands(energies, left, n_occ):
    """``(L,) bool`` mask of left bands whose k-mean energy exceeds ``VBM - NEAR_GAP_EV``, or ``None``."""
    if energies is None:
        return None
    e, (l0, l1) = np.asarray(energies, dtype=np.float64), (int(left[0]), int(left[1]))
    if e.ndim != 2 or not 0 < int(n_occ) <= e.shape[1] or l1 > e.shape[1]:
        return None
    return np.mean(e[:, l0:l1], axis=0) > float(np.max(e[:, int(n_occ) - 1])) - NEAR_GAP_EV / RY_EV

def orbit_mean(caps, k_class):
    """Average ``caps (n_k, ...)`` over each class in ``k_class (n_k,)`` and scatter back."""
    caps, labels = np.asarray(caps, dtype=np.float64), np.asarray(k_class)
    out = np.empty_like(caps)
    for c in np.unique(labels):
        sel = labels == c
        out[sel] = caps[sel].mean(axis=0)
    return out

def exchange_score(band_caps, near, *, q_weight_sum: float, k_class=None) -> dict:
    """Exchange fit error (meV) by k and left band from ``band_caps (n_k, L, 3)``."""
    caps = orbit_mean(band_caps, k_class) if k_class is not None else np.asarray(band_caps, dtype=np.float64)
    scale = 1e3 * RY_EV / float(q_weight_sum)
    signed, resid = scale * (caps[..., 1] - caps[..., 0]), scale * (caps[..., 0] - 2.0 * caps[..., 2] + caps[..., 1])
    sel = np.ones(caps.shape[1], dtype=bool) if near is None or not np.any(near) else np.asarray(near, dtype=bool)
    rms = lambda a: float(np.sqrt(np.mean(np.square(a)))) if a.size else 0.0
    return dict(near_rms=rms(signed[:, sel]), near_max=float(np.max(np.abs(signed[:, sel]))),
                near_kmean=rms(signed[:, sel].mean(axis=0)), all_rms=rms(signed), near_resid=rms(resid[:, sel]),
                near_sx=float(1e-3 * scale * np.mean(caps[:, sel, 0])), near_bands=int(np.count_nonzero(sel)), signed=signed)

def grid_kpoints(kpts_stored, kgrid, shift) -> np.ndarray:
    """Snap stored full-BZ k-points to exact uniform-grid nodes ``(i + shift) / kgrid`` in stored order."""
    k = np.asarray(kpts_stored, dtype=np.float64).reshape(-1, 3)
    n, s = np.asarray(kgrid, dtype=np.int64), np.asarray(shift, dtype=np.float64)
    node = np.rint(k * n - s).astype(np.int64)
    keys, counts = np.unique(np.ravel_multi_index(tuple((node % n).T), tuple(n)), return_counts=True)
    if len(k) != int(n.prod()) or keys.size != len(k):
        twice = np.unravel_index(keys[counts > 1][:1], tuple(n)) if np.any(counts > 1) else None
        got = f"{len(k)} k-points on {keys.size} distinct nodes" + (f" (node {[int(v[0]) for v in twice]} is stored more than once)" if twice else "")
        _refuse("refine_wfn_kgrid", got, f"each of the {int(n.prod())} nodes of the {n.tolist()} grid with shift {s.tolist()} exactly once",
                "pair densities couple k to k + q, and both must be nodes of one uniform grid",
                "write the wavefunctions on the full uniform grid, or use --refine none")
    return (node + s) / n

def occupied_count(occupations) -> int:
    """Return uniform insulator occupied band count, or refuse ``GATE refine_occupations``."""
    occ = np.asarray(occupations, dtype=np.float64)
    occ = occ.reshape(-1, occ.shape[-1])
    count = int(round(float(occ[0].sum())))
    bad = np.flatnonzero(np.any(np.abs(occ - (np.arange(occ.shape[-1]) < count)[None, :]) > OCC_TOL, axis=1))
    if bad.size:
        _refuse("refine_occupations", f"k-point {int(bad[0])} with occupations {occ[bad[0]].tolist()}",
                f"the lowest {count} bands filled (occupations within {OCC_TOL:g} of 1 and 0) at every k, as at the first",
                "J_x is the exchange residual of an occupied band window", "use --refine none for a metal or a smeared calculation")
    return count

def exact_translations(tau) -> np.ndarray:
    from symmetry_maps import exact_translations as _exact_translations
    return _exact_translations(tau, tol=TAU_SNAP_TOL, max_denominator=TAU_DENOMINATOR)

def _fmt_mev(val: float) -> str:
    v = float(val); av = abs(v)
    return f"{v:.2f}" if (not math.isfinite(v) or av == 0.0 or av >= 0.05) else (f"{v:.4f}" if av >= 1.0e-4 else f"{v:.2e}")

_fmt_ev = _fmt_mev

def _channel_spec(args, wfn) -> tuple[bool, int, tuple[int, ...]]:
    return (True, 4, (1, 2, 3)) if str(getattr(args, "density_mode", "scalar") or "scalar") == "current" else (False, int(wfn.nspinor), (0,))

def require_refine_channel(density_mode: str, nspinor: int | None = None) -> None:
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
    if requested is not None and int(requested) > 0:
        return int(requested)
    return 16 if 0 < int(n_g) <= 16384 else max(8, min(16, int(math.ceil(64.0 / max(1, int(n_q))))))

def _target_k_axis(n: int) -> int:
    return next((d for d in (4, 3, 5, 6, 7, 8) if int(n) > d and int(n) % d == 0), int(n))

def _choose_refine_kgrid(kgrid, sym, shift=None) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    """Choose symmetry-preserving downsampled ``(kgrid_c, stride)`` for Coulomb refinement."""
    kg = tuple(int(v) for v in np.asarray(kgrid).reshape(-1)[:3])
    target = tuple(_target_k_axis(n) for n in kg)
    stride = tuple(kg[a] // target[a] for a in range(3))
    mats = getattr(sym, "sym_mats_k", None) if stride != (1, 1, 1) else None
    if mats is not None:
        s_arr = np.asarray(mats, dtype=np.int64)
        active = getattr(sym, "active_symmetry_rows", None)
        if active is not None and s_arr.ndim == 3:
            s_arr = s_arr[np.asarray(active, dtype=np.int64)]
        if s_arr.ndim == 3 and s_arr.shape[1:] == (3, 3):
            t_arr = np.asarray(target, dtype=np.int64)
            if np.any((t_arr[None, :, None] * s_arr) % t_arr[None, None, :] != 0):
                return kg, (1, 1, 1)
            if shift is not None and np.any(np.abs(sh := np.asarray(shift, dtype=np.float64).reshape(-1)[:3]) > 1e-12):
                k0 = sh / np.asarray(kg, dtype=np.float64)
                dk = (np.einsum("sab,b->sa", s_arr.astype(np.float64), k0) - k0[None, :]) * t_arr.astype(np.float64)[None, :]
                if np.any(np.abs(dk - np.rint(dk)) > 1e-9):
                    return kg, (1, 1, 1)
    return target, stride

def virtual_sketch_target(n_points: int | None, n_k: int) -> int:
    floor = int(VIRTUAL_SKETCH_TARGET)
    if n_points is None or int(n_points) <= 0:
        return floor
    from .refine_sketch import default_sketch
    return max(floor, 2 * int(default_sketch(int(n_points), max(1, int(n_k)))[0]))

def _build_virtual_sketch(nb_hull: int, l_top: int, *, target: int = VIRTUAL_SKETCH_TARGET, seed: int = 0) -> np.ndarray | None:
    n_vir, r = int(nb_hull) - int(l_top), int(target)
    if n_vir <= r or r <= 0:
        return None
    from .refine_sketch import _qr_q_reduced
    return np.ascontiguousarray(_qr_q_reduced(np.random.default_rng(int(seed) + 20261207).standard_normal((n_vir, r))).T * np.sqrt(float(n_vir) / float(r)), dtype=np.float64)


# ── Bare Coulomb kernel table, q stars, pair-q tables & agreed card limit ────────────────────────────────────────────
def coulomb_table(deck, wfn, qpts, miller, *, kgrid: tuple[int, int, int] | None = None) -> np.ndarray:
    """Production GW bare Coulomb kernel ``v_q(G)`` in Ry / Omega: ``(n_q, n_g) float64``."""
    if deck is None:
        _refuse("refine_coulomb_settings", "no GW deck (-i)", "the deck the GW run will read",
                "J weighs the fit residual by the Coulomb kernel of that run (sys_dim, bare_coulomb_cutoff, mc_average_vcoul_body, vhead), which only the deck names",
                "pass -i <deck>, or use --refine none")
    sys_dim = deck.get("sys_dim")
    bad = [f"{k} = {deck.get(k)}" for k, want in (("use_bgw_vcoul", False), ("mc_average_placement", "off"))
           if str(deck.get(k, want)).strip().lower() != str(want).lower()]
    if sys_dim is None or int(sys_dim) not in (2, 3) or bad:
        _refuse("refine_coulomb_settings", f"sys_dim = {sys_dim}" if (sys_dim is None or int(sys_dim) not in (2, 3)) else ", ".join(bad),
                "sys_dim 2 or 3, use_bgw_vcoul = false, mc_average_placement = off",
                "the refinement weighs by the kernel GW builds itself; a kernel read from a BerkeleyGW file or moved onto the W head channel is not that kernel",
                "use --refine none for this deck")
    from gw.compute_vcoul import compute_v_q_per_G
    from gw.v_q_g_flat import v_head_fn_in_V
    from vcoul import CoulombGeometry, get_kernel
    try:
        return _coulomb_values(deck, wfn, qpts, miller, int(sys_dim), compute_v_q_per_G, v_head_fn_in_V, CoulombGeometry, get_kernel, kgrid=kgrid)
    except ValueError as err:
        if str(err).startswith("GATE "):
            raise
        _refuse("refine_coulomb_settings", f"the Coulomb service refused this deck and cell: {err}",
                "a kernel the service builds for this cell", "J weighs by the kernel GW builds", "fix the deck or cell as the message says, or use --refine none")

def _prefilter_coulomb_g(qpts: np.ndarray, miller: np.ndarray, bvec: np.ndarray, cutoff: float) -> np.ndarray | None:
    """Candidate ``miller`` indices that can satisfy ``|q + G|^2 <= cutoff`` for at least one ``q``."""
    bvec_f = np.asarray(bvec, dtype=np.float64)
    if int(miller.shape[0]) <= 256 or int(qpts.shape[0]) == 0 or not np.isfinite(cutoff) or cutoff <= 0.0:
        return None
    if bvec_f.shape != (3, 3) or not np.all(np.isfinite(bvec_f)) or abs(float(np.linalg.det(bvec_f))) <= 1e-18:
        return None
    cut_tol, q_cart = float(cutoff) * (1.0 + 1e-6) + 1e-9, qpts @ bvec_f
    r_cut = float(np.sqrt(cut_tol)) + float(np.max(np.linalg.norm(q_cart, axis=1)))
    g_lim = np.ceil(r_cut * np.linalg.norm(np.linalg.inv(bvec_f), axis=0)).astype(np.int64) + 1
    idx = np.flatnonzero(np.all(np.abs(miller) <= g_lim[None, :], axis=1))
    if idx.size == 0:
        return np.array([0], dtype=np.intp)
    g_cart = miller[idx].astype(np.float64) @ bvec_f
    g2 = np.einsum("ij,ij->i", g_cart, g_cart)
    sph = g2 <= r_cut * r_cut
    idx, g_cart, g2 = idx[sph], g_cart[sph], g2[sph]
    if idx.size == 0:
        return np.array([0], dtype=np.intp)
    q2, keep = np.einsum("ij,ij->i", q_cart, q_cart), np.zeros(idx.size, dtype=bool)
    for qi in range(len(q_cart)):
        keep |= (g2 + q2[qi] + 2.0 * (g_cart @ q_cart[qi])) <= cut_tol
    return idx[keep] if np.any(keep) else np.array([0], dtype=np.intp)

def _kernel_vhead(get_kernel, sys_dim: int, geometry, kgrid: tuple[int, int, int], *, analytic_sphere: bool = False) -> float:
    """Cached bare ``q -> 0`` mini-BZ head average ``<v>_mBZ`` (Ry * bohr^3)."""
    key = (int(sys_dim), np.ascontiguousarray(geometry.bvec, dtype=np.float64).tobytes(),
           float(geometry.cell_volume), tuple(int(v) for v in kgrid), bool(analytic_sphere))
    if (vhead := _VHEAD_CACHE.get(key)) is None:
        raw = get_kernel(sys_dim).q0_average(geometry, kgrid, epshead=1.0, **({"analytic_sphere": True} if analytic_sphere else {}))[0]
        vhead = float(np.real(complex(raw)))
        if len(_VHEAD_CACHE) >= 4:
            _VHEAD_CACHE.clear()
        _VHEAD_CACHE[key] = vhead
    return vhead

def _coulomb_values(deck, wfn, qpts, miller, sys_dim, compute_v_q_per_G, v_head_fn_in_V, CoulombGeometry,
                    get_kernel, *, kgrid: tuple[int, int, int] | None = None):
    """Evaluate bare Coulomb kernel ``v_q(G)`` (Ry / Omega) on ``qpts`` and ``miller``."""
    from gw.head_correction import resolve_head_override
    geometry, kgrid_full = CoulombGeometry.from_wfn(wfn), tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3])
    kgrid = kgrid_full if kgrid is None else tuple(int(v) for v in kgrid)
    cutoff = float(wfn.ecutwfc) if deck.get("bare_coulomb_cutoff") is None else float(deck.get("bare_coulomb_cutoff"))
    qpts, miller = np.asarray(qpts, dtype=np.float64).reshape(-1, 3), np.asarray(miller, dtype=np.int32).reshape(-1, 3)
    head_fn = v_head_fn_in_V(mc_average_vcoul_body=bool(deck.get("mc_average_vcoul_body", True)),
                             sys_dim=sys_dim, kgrid=kgrid, bvec=geometry.bvec, cell_volume=geometry.cell_volume)
    keep_idx = _prefilter_coulomb_g(qpts, miller, geometry.bvec, cutoff)
    use_sub = keep_idx is not None and keep_idx.size < len(miller)
    m_use = miller[keep_idx] if use_sub else miller
    v_sub = np.array(np.real(compute_v_q_per_G(
        qpts, np.broadcast_to(m_use.T[None], (len(qpts), 3, len(m_use))),
        bvec=geometry.bvec, cell_volume=geometry.cell_volume, sys_dim=sys_dim,
        vcoul_cutoff_ry=cutoff, v_head_fn=head_fn)), dtype=np.float64)
    zero_sub = np.all(np.abs(qpts[:, None, :] + m_use[None, :, :]) < 1e-12, axis=-1)
    if np.any(zero_sub) and str(deck.get("head_correction", "full")).strip().lower() != "off" and bool(deck.get("do_G0", True)):
        override = resolve_head_override(deck, 0.0)
        vhead, analytic = (None if override is None else override.vc0), bool(deck.get("head_minibz_average", False))
        if vhead is None:
            vhead = _kernel_vhead(get_kernel, sys_dim, geometry, kgrid, analytic_sphere=analytic)
        elif kgrid != kgrid_full:
            use_sph = analytic and int(sys_dim) == 3
            v_full = _kernel_vhead(get_kernel, sys_dim, geometry, kgrid_full, analytic_sphere=use_sph)
            if v_full > 0.0:
                vhead = complex(vhead) * (_kernel_vhead(get_kernel, sys_dim, geometry, kgrid, analytic_sphere=use_sph) / v_full)
        v_sub[zero_sub] = float(np.real(complex(vhead))) / geometry.cell_volume
    if not use_sub:
        return v_sub
    v = np.zeros((len(qpts), len(miller)), dtype=np.float64)
    v[:, keep_idx] = v_sub
    return v

def q_stars(sym, rows, fft_grid):
    """One q per star and its multiplicity from the GW q-grid symmetry service."""
    from gw.qgrid_symmetry import resolve_qgrid_symmetry_tables
    res = resolve_qgrid_symmetry_tables(sym=sym, centroid_indices=np.asarray(rows, dtype=np.int32),
                                        lattice=fft_grid, context="Coulomb refinement q stars")
    n_q = len(np.asarray(sym.irr_idx_q))
    if not res.use_ibz:
        return np.arange(n_q), np.ones(n_q), False
    reps, parent = np.asarray(sym.q_irr_full_idx, dtype=np.int64), np.asarray(sym.irr_idx_q, dtype=np.int64)
    weights = np.array([np.count_nonzero(parent == parent[r]) for r in reps], dtype=np.float64)
    if weights.sum() != n_q:
        raise AssertionError(f"q stars do not partition the grid: sizes {weights.tolist()} for {n_q} q")
    return reps, weights, True

def _pair_q_table(kpts, kgrid, shift):
    """Build integer ``kq (n_k, n_k) int32`` (index of ``k + q_j``) and crystal ``qpts (n_k, 3)``."""
    n = np.asarray(kgrid, dtype=np.int64)
    node = np.rint(np.asarray(kpts) * n - np.asarray(shift, dtype=np.float64)).astype(np.int64) % n
    where = np.empty(int(n.prod()), dtype=np.int64)
    where[np.ravel_multi_index(tuple(node.T), tuple(n))] = np.arange(len(node))
    return np.stack([where[np.ravel_multi_index(tuple(((node + node[j]) % n).T), tuple(n))] for j in range(len(node))]).astype(np.int32), node / n

def _probe_sphere(fft_grid):
    return np.stack(np.meshgrid(*[np.fft.fftfreq(int(m), 1.0 / int(m)).astype(np.int32) for m in fft_grid], indexing="ij"), axis=-1).reshape(-1, 3)

def _device_limit(deck):
    """Cross-process agreed per-device byte limit (deck override, else global min local ``bytes_limit``)."""
    if (gb := float((deck or {}).get("memory_per_device_gb", 0.0) or 0.0)) > 0:
        return gb * 1e9
    try:
        import jax
        limits = [float((d.memory_stats() or {}).get("bytes_limit", 0.0) or 0.0) for d in jax.local_devices()]
        mine = min(limits) if limits else 0.0
    except Exception:                                                  # CPU or missing stats: skip memory gate
        mine = 0.0
    from common.collectives import all_gather_processes
    every = np.asarray(all_gather_processes(np.array([mine], dtype=np.float64)), dtype=np.float64).reshape(-1)
    return float(every.min()) if every.size and float(every.min()) > 0.0 else None


# ── Face-step options, band intake, TRS pairing & carried-band readers ───────────────────────────────────────────────
def refine_step(args) -> str:
    step = str(getattr(args, "refine_step", None) or REFINE_STEP_DEFAULT)
    if step not in REFINE_STEPS:
        _refuse("refine_options", f"--refine-step {step}", " or ".join(REFINE_STEPS),
                "the retired 'kernel' step was removed; only the 2-D face step is supported", "use --refine-step face or drop --refine-step")
    return step

def probe_count(args) -> int:
    given = getattr(args, "refine_probes", None)
    return int(given) if given is not None and int(given) > 0 else FACE_PROBES

def step_options(args) -> None:
    refine_step(args)
    route = str(getattr(args, "refine_face_route", None) or "auto")
    from .refine_sketch import parse_sketch
    try:
        parse_sketch(getattr(args, "refine_sketch", None))
    except ValueError as err:
        _refuse("refine_options", str(err), "three non-negative integers L,O,V (0 keeps a block exact)",
                "they are the numbers of random band combinations of the left, occupied and empty blocks", "fix the value, or drop --refine-sketch for the rule")
    if route not in ("auto", "owners", "mesh"):
        _refuse("refine_options", f"--refine-face-route {route}", "auto, owners or mesh",
                "these are the two places the pair Gram can be factored", "name one of them")

def _window_hull(windows, wfn):
    (l0, l1), (r0, r1) = windows
    h0, h1, n_occ = min(l0, r0), max(l1, r1), occupied_count(wfn.occs)
    return (h0, h1), (l0 - h0, l1 - h0), (r0 - h0, r1 - h0), n_occ - h0, n_occ


@dataclass
class FaceBands:
    """Sketched descent bands and exact near-gap validation bands for the face step."""
    carried: np.ndarray | None; read_sketch: object; read_exact: object
    left: tuple; right: tuple; n_occ: int; left_e: tuple; right_e: tuple; n_occ_e: int
    sizes: tuple; by_rule: bool; blocks: tuple; intake: str
    judged: np.ndarray | None = None; lowered_from: int | None = None; pairs_per_point: float | None = None
    unique_exact_bands: np.ndarray | None = None; judged_in_unique: np.ndarray | None = None
    occ_in_unique: np.ndarray | None = None; occ_in_judged: np.ndarray | None = None
    trs_k_meta: tuple | None = None; use_trs: bool = False

    @property
    def n_sketch(self) -> int: return max(int(self.left[1]), int(self.right[1]))
    @property
    def n_exact(self) -> int: return max(int(self.left_e[1]), int(self.right_e[1]))
    @property
    def n_judged(self) -> int: return int(self.left_e[1]) - int(self.left_e[0])

    def text(self) -> str:
        before, after = [b[0] for b in self.blocks], [b[1] for b in self.blocks]
        kinds = "/".join("exact" if b[2] else "random combinations" for b in self.blocks)
        sizes = ",".join(str(int(v)) for v in self.sizes)
        how = ("by the rule" if self.by_rule else "from --refine-sketch") + (
            f", lowered from {int(self.lowered_from)} to {int(self.sizes[0])} for memory" if self.lowered_from is not None else "")
        pairs = "" if self.pairs_per_point is None else f", {self.pairs_per_point:.1f} pairs per point"
        return (f"  [refine] band sketch: left, occupied and empty blocks of {before[0]}, {before[1]} and {before[2]} bands "
                f"as {after[0]}, {after[1]} and {after[2]} ({kinds}; sizes {sizes} {how}); {self.n_sketch} bands in the "
                f"descent{pairs}, every k and q with unit weight, no symmetry reduction; the estimate on the {self.n_judged} "
                f"left bands within {NEAR_GAP_EV:g} eV of the gap x {self.n_exact - self.n_judged} occupied right bands, "
                f"exact; read as {self.intake}")


def _cells_match_shifted(cells_raw, cells_full, shift, grid) -> bool:
    if np.array_equal(cells_raw, cells_full):
        return True
    if grid is None or not np.any(shift != 0):
        return False
    from common.gvec_fft_box import box_cells_to_miller
    n = np.asarray([int(v) for v in np.asarray(grid).reshape(-1)[:3]], dtype=np.int64)
    m_f, lv_f = box_cells_to_miller(cells_full, tuple(int(v) for v in n))
    m_r, lv_r = box_cells_to_miller(cells_raw, tuple(int(v) for v in n))
    if not np.array_equal(lv_f, lv_r):
        return False
    moved = (np.asarray(m_f, dtype=np.int64) - np.asarray(m_r, dtype=np.int64) - np.asarray(shift, dtype=np.int64)[:, None, :]) % n
    return not np.any(moved[np.asarray(lv_f, dtype=bool)])

def full_grid_rows(wfn, sym, kvecs_full, cells_full, fft_grid=None):
    """Map full-BZ k-points to raw file rows when the file stores the full grid without symmetry folding."""
    irr, op = getattr(sym, "irr_idx_k", None), getattr(sym, "sym_idx_k", None)
    nk, n_file = int(len(kvecs_full)), int(getattr(wfn, "nkpts", -1))
    if irr is None or op is None:
        return None, "the symmetry maps name no file row for the k of the grid"
    if n_file != nk:
        return None, f"the file stores {n_file} k for the {nk} k of the grid"
    rows = np.asarray(irr, dtype=np.int64).reshape(-1)
    if len(rows) != nk or not np.array_equal(np.sort(rows), np.arange(nk)) or np.any(np.asarray(op, dtype=np.int64) != 0):
        return None, f"the symmetry maps reach the {nk} k of the grid from {len(np.unique(rows))} rows of the file by operations of the crystal"
    from wfn_loader import IBZRows
    raw = IBZRows(tuple(range(nk)))
    k_raw, cells_raw, cells_full = np.asarray(wfn.kvecs(k=raw), dtype=np.float64), np.asarray(wfn.box_index(k=raw)), np.asarray(cells_full)
    if k_raw.shape != np.shape(kvecs_full) or cells_raw.shape != cells_full.shape:
        return None, "the file's k and plane-wave tables have other shapes than the grid's"
    off = k_raw[rows] - np.asarray(kvecs_full, dtype=np.float64)
    shift, miss = np.rint(off), np.abs(off - np.rint(off)).max(axis=1)
    if miss.max() > FULL_GRID_K_TOL:
        i = int(np.argmax(miss))
        return None, f"row {int(rows[i])} of the file is not k {i} of the grid (they differ by {miss[i]:.1e} of a reciprocal vector)"
    if not _cells_match_shifted(cells_raw[rows], cells_full, shift.astype(np.int64), fft_grid if fft_grid is not None else getattr(wfn, "fft_grid", None)):
        return None, "the plane-wave lists of the file's rows are not those of the grid's k slot by slot"
    return rows, None

def file_holds_full_grid(wfn, sym, kvecs_full, cells_full) -> bool:
    return full_grid_rows(wfn, sym, kvecs_full, cells_full)[0] is not None

def _k_minus_map(kpts: np.ndarray, tol: float = 1e-6) -> np.ndarray | None:
    kp = np.asarray(kpts, dtype=np.float64)
    nk = len(kp)
    km = np.empty(nk, dtype=np.int64)
    for i in range(nk):
        diff = kp + kp[i][None, :]
        dist = np.max(np.abs(diff - np.rint(diff)), axis=1)
        j = int(np.argmin(dist))
        if dist[j] > tol:
            return None
        km[i] = j
    return km if np.array_equal(km[km], np.arange(nk, dtype=np.int64)) else None

def _trs_k_map(kpts: np.ndarray, sym) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    """Exact time-reversal k-point pairing ``(parents, k_to_pos, k_is_conj, trim_mask, k_minus)`` or ``None``."""
    km = _k_minus_map(kpts) if bool(getattr(sym, "trs_allowed", False)) else None
    if km is None:
        return None
    idx = np.arange(len(km), dtype=np.int64)
    parents, rep_of = np.flatnonzero(idx <= km).astype(np.int64), np.minimum(idx, km)
    return parents, np.searchsorted(parents, rep_of).astype(np.int32), (idx != rep_of), (parents == km[parents]), km

def trs_irreducible_k_count(kpts: np.ndarray, sym) -> int:
    kp = np.asarray(kpts, dtype=np.float64)
    info = _trs_k_map(kp, sym) if sym is not None else None
    return int(len(info[0])) if info is not None else int(kp.shape[0])

def _trs_q_selection(q_all: np.ndarray, sym, *, allow_trs: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    nq = len(q_all)
    km = _k_minus_map(q_all) if (allow_trs and bool(getattr(sym, "trs_allowed", False))) else None
    if km is None:
        return np.arange(nq, dtype=np.int64), np.ones(nq, dtype=np.float64), np.ones(nq, dtype=bool), False
    qs = np.flatnonzero(np.arange(nq) <= km).astype(np.int64)
    is_trim = qs == km[qs]
    return qs, np.where(is_trim, 1.0, 2.0), is_trim, len(qs) < nq

def _trs_ibz_raw_rows(wfn, sym, kvecs_full, cells_full):
    """Detect pure-TRS IBZ files (``nk_ibz < nk_full``, identity + TRS only); return metadata tuple or ``None``."""
    irr, op = getattr(sym, "irr_idx_k", None), getattr(sym, "sym_idx_k", None)
    n_file, nk = int(getattr(wfn, "nkpts", -1)), int(len(kvecs_full))
    if not bool(getattr(sym, "trs_allowed", False)) or irr is None or op is None or not (0 < n_file < nk):
        return None
    irr_a, op_a = np.asarray(irr, dtype=np.int64).reshape(-1), np.asarray(op, dtype=np.int64).reshape(-1)
    used_rows = np.unique(irr_a)
    if len(irr_a) != nk or len(op_a) != nk or len(used_rows) != n_file:
        return None
    from wfn_loader import IBZRows
    raw = IBZRows(tuple(range(n_file)))
    k_raw, kf = np.asarray(wfn.kvecs(k=raw), dtype=np.float64), np.asarray(kvecs_full, dtype=np.float64)
    k_minus = _k_minus_map(kf, tol=FULL_GRID_K_TOL) if k_raw.shape[0] == n_file else None
    if k_minus is None:
        return None
    full_to_slot, kr_of_k = np.searchsorted(used_rows, irr_a).astype(np.int32), k_raw[irr_a]
    is_pos = np.max(np.abs((kf - kr_of_k) - np.rint(kf - kr_of_k)), axis=1) <= FULL_GRID_K_TOL
    is_neg = (~is_pos) & (np.max(np.abs((kf + kr_of_k) - np.rint(kf + kr_of_k)), axis=1) <= FULL_GRID_K_TOL)
    if not np.all(is_pos | is_neg):
        return None
    ibz_full_k = np.full(n_file, -1, dtype=np.int64)
    for i in np.flatnonzero(is_pos):
        if ibz_full_k[int(full_to_slot[i])] < 0:
            ibz_full_k[int(full_to_slot[i])] = int(i)
    cells_raw, cells_full = np.asarray(wfn.box_index(k=raw)), np.asarray(cells_full)
    if np.any(ibz_full_k < 0) or cells_raw.shape[1] != cells_full.shape[1]:
        return None
    mismatch = np.any(cells_raw[used_rows] != cells_full[ibz_full_k], axis=1)
    if np.any(mismatch):
        sh = np.rint(k_raw[used_rows] - kf[ibz_full_k]).astype(np.int64)
        if np.any(mismatch & ~np.any(sh != 0, axis=1)) or not _cells_match_shifted(
                cells_raw[used_rows[mismatch]], cells_full[ibz_full_k[mismatch]], sh[mismatch], getattr(wfn, "fft_grid", None)):
            return None
    return used_rows, full_to_slot, is_neg, ibz_full_k, (ibz_full_k == k_minus[ibz_full_k]), k_minus


@dataclass
class KeptBands:
    """Face-step sketched & exact bands accumulated during the feature-weight sweep."""
    mixer: object; blocks: list; sizes: tuple; bands: np.ndarray
    hull: tuple; left_rel: tuple; right_rel: tuple; n_occ_rel: int; seed: int
    declined: str | None = None
    unique_bands: np.ndarray | None = None; judged_in_unique: np.ndarray | None = None
    occ_in_unique: np.ndarray | None = None; occ_in_judged: np.ndarray | None = None
    trs_ibz: tuple | None = None; real_sketch: bool = False

    def take(self, *, hull, left_rel, right_rel, n_occ_rel, seed, blocks, bands):
        from .refine_sketch import ShardedCarriedBands, narrow_kept, narrow_reason
        mixer, self.mixer = self.mixer, None
        if mixer is None:
            return None, 0, 0, (self.declined or "they were taken before")
        theirs = (tuple(int(v) for v in hull), tuple(int(v) for v in left_rel), tuple(int(v) for v in right_rel), int(n_occ_rel), int(seed))
        why = ("they were kept for other windows or another seed" if (self.hull, self.left_rel, self.right_rel, self.n_occ_rel, self.seed) != theirs
               else "they were kept with other exact bands" if not np.array_equal(np.asarray(bands), self.bands)
               else narrow_reason(self.blocks, blocks))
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
                exact_at = int(mixer.n_rows) - len(self.unique_bands)
                carried = carried.with_exact_dedup(exact_at, self.unique_bands, self.judged_in_unique, self.occ_in_unique, occ_in_judged=self.occ_in_judged)
            else:
                exact_at = int(mixer.n_rows) - len(self.bands)
            needs_narrow = any(hi > lo and ((mk is None) != (mt is None) or (mk is not None and mt is not None and int(mk.shape[0]) != int(mt.shape[0])))
                               for (lo, hi, mk), (_, _, mt) in zip(self.blocks, blocks))
            carried, n_sketch, exact_at = carried.narrow_view(self.blocks, blocks, exact_at) if needs_narrow else (carried, exact_at, exact_at)
        else:
            exact_at = int(mixer.n_rows) - len(self.bands)
            n_sketch = narrow_kept(carried, self.blocks, blocks)
        mixer.out = None
        kept = ",".join(str(int(v)) for v in self.sizes)
        mode_tag = ", row-sharded" if isinstance(carried, ShardedCarriedBands) else ""
        return carried, n_sketch, exact_at, (
            f"the bands the weight sweep kept (its band-sharded chunks, mixed on the devices there with sketch {kept}{mode_tag} in about {mixer.seconds:.1f} s; the file is not read again)")

    def drop(self) -> None:
        mixer, self.mixer = self.mixer, None
        if mixer is not None:
            mixer.drop()


def _plan_band_axis(left_rel, right_rel, n_occ_rel, sizes, seed: int, near, kvecs_full, sym, trs_ibz):
    from .refine_sketch import exact_bands, sketch_plan, unique_exact_bands
    trs_k_info = _trs_k_map(kvecs_full, sym)
    real_sketch = (trs_ibz is not None) or (trs_k_info is not None and len(trs_k_info[0]) < len(kvecs_full))
    blocks, left, right, n_occ = sketch_plan(left_rel, right_rel, n_occ_rel, sizes, seed=seed, real=real_sketch)
    judged, occupied = exact_bands(left_rel, right_rel, n_occ_rel, near)
    return trs_k_info, real_sketch, blocks, left, right, n_occ, judged, occupied, np.concatenate([judged, occupied]), unique_exact_bands(judged, occupied)

def keep_face_bands(args, wfn, sym, mesh, *, windows, deck, n_points_hint: int | None = None, cells_full=None) -> KeptBands | None:
    """Create a :class:`KeptBands` band sink for the feature-weight sweep, or ``None`` if unfolded."""
    if refine_step(args) != "face":
        return None
    from .refine_sketch import (
        ChunkMixer, carried_rows, keep_device_budget_bytes, keep_host_budget_bytes, parse_sketch, sketch_kept_for_problem,
    )
    (h0, h1), left_rel, right_rel, n_occ_rel, _ = _window_hull(windows, wfn)
    kvecs_full = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
    cells_full = np.asarray(wfn.box_index(k="full_bz") if cells_full is None else cells_full)
    rows, trs_ibz = full_grid_rows(wfn, sym, kvecs_full, cells_full)[0], None
    if rows is None:
        trs_ibz = _trs_ibz_raw_rows(wfn, sym, kvecs_full, cells_full)
        if trs_ibz is None:
            return None
        rows = trs_ibz[0]
    asked = parse_sketch(getattr(args, "refine_sketch", None))
    sizes = asked if asked is not None else (lambda k: (k, k, 2 * k))(sketch_kept_for_problem(n_points_hint, len(kvecs_full)))
    near = near_gap_bands(_hull_energies(wfn, sym, h0, h1), left_rel, n_occ_rel)
    _, use_real, blocks, _, _, _, _, _, bands, (unique_b, j_in_u, o_in_u, o_in_j) = _plan_band_axis(
        left_rel, right_rel, n_occ_rel, sizes, int(args.seed), near, kvecs_full, sym, trs_ibz)
    on_device, host_cap, n_k_mix = keep_device_budget_bytes(_device_limit(deck), fraction=FACE_KEEP_FRACTION), keep_host_budget_bytes(), len(rows)
    slot_of_row = (np.full(int(wfn.nkpts), -1, dtype=np.int64) if (trs_ibz is not None and not np.array_equal(rows, np.arange(n_k_mix)))
                   else np.empty(n_k_mix, dtype=np.int64))
    slot_of_row[rows] = np.arange(n_k_mix)
    _, ns_eff, _ = _channel_spec(args, wfn)
    n_rows_rep = sum((hi - lo) if mix is None else int(mix.shape[0]) for lo, hi, mix in blocks if hi > lo) + len(bands)
    use_sharded = int(mesh.devices.size) > 1 and (
        n_k_mix * n_rows_rep * ns_eff * int(wfn.ngkmax) * 16 > host_cap or 3 * n_rows_rep * ns_eff * int(wfn.ngkmax) * 16 > on_device)
    mixer = ChunkMixer(
        carried_rows(blocks, h1 - h0, unique_b if use_sharded else bands), h0, n_k_mix, ns_eff, int(wfn.ngkmax), mesh,
        device_bytes=on_device, row_slots=None if np.array_equal(slot_of_row, np.arange(n_k_mix)) else slot_of_row, sharded=use_sharded)
    kept = KeptBands(
        mixer=mixer, blocks=blocks, sizes=tuple(int(v) for v in sizes), bands=bands, hull=(h0, h1),
        left_rel=left_rel, right_rel=right_rel, n_occ_rel=int(n_occ_rel), seed=int(args.seed),
        unique_bands=unique_b if use_sharded else None, judged_in_unique=j_in_u if use_sharded else None,
        occ_in_unique=o_in_u if use_sharded else None, occ_in_judged=o_in_j if use_sharded else None,
        trs_ibz=trs_ibz, real_sketch=use_real)
    if mixer.host_bytes > host_cap:
        kept.mixer = None
        kept.declined = f"they would take {mixer.host_bytes / 2.0 ** 30:.1f} GiB on the host of every process, above the {host_cap / 2.0 ** 30:.0f} GiB kept"
    return kept

def _mix_chunked_carried(wfn, blocks, n_hull: int, n_sk: int, h0: int, rows, bands, dedup,
                         ns: int, ng: int, mesh, *, use_sharded: bool, is_curr: bool, lift, raw_ibz: bool):
    from common.wfn_layout import band_sphere_spec
    from wfn_loader import IBZRows
    from .refine_sketch import balanced_carried_rows, carried_rows, mix_band_chunks
    spec = band_sphere_spec()
    def _load(lo, hi, ks):
        k_arg = IBZRows(tuple(int(r) for r in ks)) if raw_ibz else tuple(int(r) for r in ks)
        return wfn.load(bands=(int(lo), int(hi)), k=k_arg, sharding=spec, **({"bispinor": True, "bispinor_lift": lift} if is_curr else {}))
    unique_b, j_in_u, o_in_u, o_in_j = dedup
    m_mat, sk_p, ex_p = balanced_carried_rows(blocks, n_hull, unique_b, int(mesh.devices.size)) if use_sharded else (carried_rows(blocks, n_hull, bands), None, None)
    carried = mix_band_chunks(_load, m_mat, h0, rows, ns, ng, mesh, sharded=use_sharded)
    return carried.with_exact_dedup(n_sk, unique_b, j_in_u, o_in_u, occ_in_judged=o_in_j, sketch_phys=sk_p, exact_phys=ex_p) if use_sharded else carried

def _make_face_readers(carried, *, blocks, n_sk: int, exact_at: int, n_ex: int, nk: int, ns: int, ng: int,
                       stored_is_trs_ibz: bool, storage_trs_meta, trs_k_meta, miller, live, kvecs_full, dedup):
    """Apply TRS TRIM/partner symmetry and build ``(read_sketch, read_exact)`` with carrier metadata."""
    from .refine_sketch import ShardedCarriedBands, apply_trs_G, trs_pair_trim_blocks
    is_sharded = isinstance(carried, ShardedCarriedBands)
    if trs_k_meta is not None:
        ibz_fk, f2s, f_conj, trim_mask, _ = trs_k_meta
        for s_idx in np.flatnonzero(trim_mask):
            k_f, slot = int(ibz_fk[s_idx]), (int(s_idx) if stored_is_trs_ibz else int(ibz_fk[s_idx]))
            if is_sharded:
                carried.apply_trim_pairing_inplace(slot, blocks, miller[k_f], live[k_f], kvecs_full[k_f])
            else:
                carried[slot, :n_sk] = trs_pair_trim_blocks(carried[slot, :n_sk], blocks, miller[k_f], live[k_f], kvecs_full[k_f])
        if not is_sharded and not stored_is_trs_ibz:
            for kf in np.flatnonzero(f_conj):
                kp = int(ibz_fk[int(f2s[kf])])
                carried[kf, :n_sk] = apply_trs_G(carried[kp, :n_sk], miller[kp], live[kp], kvecs_full[kp], miller[kf], live[kf], kvecs_full[kf])
    _trs = lambda arr, ki, kp, c: apply_trs_G(arr, miller[kp], live[kp], kvecs_full[kp], miller[ki], live[ki], kvecs_full[ki]) if (c and miller is not None and live is not None) else arr
    if is_sharded:
        if storage_trs_meta is not None:
            ibz_fk, f2s, f_conj, _, _ = storage_trs_meta
            slot_of_k = np.array([int(f2s[ki]) if stored_is_trs_ibz else int(ibz_fk[int(f2s[ki])]) for ki in range(nk)], dtype=np.int64)
            is_conj_of_k, k_par_of_k = np.asarray(f_conj, dtype=bool), np.asarray(ibz_fk[f2s], dtype=np.int64)
        else:
            slot_of_k = k_par_of_k = np.arange(nk, dtype=np.int64); is_conj_of_k = np.zeros(nk, dtype=bool)
        def _mk_sh(r0: int, cnt: int):
            def _read(k):
                ki = int(k)
                return _trs(carried.gather_rows_lockstep(int(slot_of_k[ki]), r0, r0 + cnt), ki, int(k_par_of_k[ki]), bool(is_conj_of_k[ki]))
            _read.sharded_carrier = (carried, r0, cnt, slot_of_k, is_conj_of_k, k_par_of_k)
            return _read
        read_sketch, read_exact = _mk_sh(0, n_sk), _mk_sh(exact_at, n_ex)
    elif stored_is_trs_ibz and storage_trs_meta is not None:
        ibz_fk, f2s, f_conj, _, _ = storage_trs_meta
        _mk_ibz = lambda sl_r: (lambda k: _trs(carried[int(f2s[int(k)]), sl_r], int(k), int(ibz_fk[int(f2s[int(k)])]), bool(f_conj[int(k)])))
        read_sketch, read_exact = _mk_ibz(slice(None, n_sk)), _mk_ibz(slice(exact_at, None))
    else:
        read_sketch, read_exact = (lambda k: carried[int(k), :n_sk]), (lambda k: carried[int(k), exact_at:])
    read_sketch.psi_shape, read_exact.psi_shape, read_exact.exact_dedup = (n_sk, ns, ng), (n_ex, ns, ng), dedup
    if storage_trs_meta is not None and len(storage_trs_meta[0]) < nk:
        for fn in ((read_sketch, read_exact) if (is_sharded or stored_is_trs_ibz) else (read_sketch,)):
            fn.trs_k_indices, fn.trs_k_parent_pos, fn.trs_k_is_conj, fn.trs_k_minus = (
                storage_trs_meta[0], storage_trs_meta[1], storage_trs_meta[2], storage_trs_meta[4])
    return read_sketch, read_exact

def face_bands(args, wfn, sym, mesh, *, hull, left_rel, right_rel, n_occ_rel, kvecs_full, cells, n_points,
               near=None, sizes=None, lowered_from=None, kept=None, miller=None, live=None, card_bytes: float | None = None) -> FaceBands:
    """Sketch band windows and acquire carried bands (kept, band-sharded raw/collective, or per-process unfolded)."""
    from .refine_sketch import default_sketch, keep_host_budget_bytes, parse_sketch, spread_mixed

    (h0, h1), nk = (int(hull[0]), int(hull[1])), int(len(kvecs_full))
    asked = parse_sketch(getattr(args, "refine_sketch", None))
    if asked is not None:
        sizes, lowered_from = asked, None
    elif sizes is None:
        sizes, lowered_from = default_sketch(int(n_points), nk), None
    trs_ibz = _trs_ibz_raw_rows(wfn, sym, kvecs_full, cells)
    trs_k_info, real_sketch, blocks, left, right, n_occ, judged, occupied, bands, dedup = _plan_band_axis(
        left_rel, right_rel, n_occ_rel, sizes, int(args.seed), near, kvecs_full, sym, trs_ibz)
    unique_b, j_in_u, o_in_u, o_in_j = dedup
    use_trs = real_sketch and not any((m is not None) and (int(m.shape[0]) % 2 != 0) for _, _, m in blocks)
    is_curr, ns, _ = _channel_spec(args, wfn)
    ng, lift = int(wfn.ngkmax), None
    if is_curr:
        from common.bispinor_init import RAW_KINETIC_BALANCE_LIFT
        lift = RAW_KINETIC_BALANCE_LIFT
    n_sk, n_ex = max(int(left[1]), int(right[1])), len(bands)
    carried, exact_at, not_kept, stored_is_trs_ibz = None, n_sk, "", False
    if kept is not None:
        carried, n_narrow, exact_at, text = kept.take(
            hull=(h0, h1), left_rel=left_rel, right_rel=right_rel, n_occ_rel=n_occ_rel, seed=int(args.seed), blocks=blocks, bands=bands)
        if carried is None:
            exact_at, not_kept = n_sk, f" (the bands of the weight sweep were not used: {text})"
        elif n_narrow != n_sk:
            raise ValueError(f"the kept bands were narrowed to {n_narrow} rows for a band axis of {n_sk}")
        else:
            intake, stored_is_trs_ibz = text, getattr(kept, "trs_ibz", None) is not None
    file_rows, why_unfolded = (None, None) if carried is not None else full_grid_rows(wfn, sym, kvecs_full, cells)
    if carried is None and (file_rows is not None or trs_ibz is not None):
        read_rows, stored_is_trs_ibz = (file_rows, False) if file_rows is not None else (trs_ibz[0], True)
        use_sharded = int(mesh.devices.size) > 1 and len(read_rows) * (n_sk + n_ex) * ns * ng * 16 > keep_host_budget_bytes()
        carried = _mix_chunked_carried(wfn, blocks, h1 - h0, n_sk, h0, read_rows, bands, dedup, ns, ng, mesh,
                                       use_sharded=use_sharded, is_curr=is_curr, lift=lift, raw_ibz=True)
        tag = (" (TRS IBZ rows, row-sharded)" if (stored_is_trs_ibz and use_sharded) else
               " (TRS IBZ rows)" if stored_is_trs_ibz else (" (row-sharded)" if use_sharded else ""))
        intake = f"band-sharded chunks of the file{tag}, mixed on the devices" + not_kept
    elif carried is None:
        import jax
        from wfn_loader import WfnLoader
        use_sharded, one_k_bytes = int(mesh.devices.size) > 1 and nk * (n_sk + n_ex) * ns * ng * 16 > keep_host_budget_bytes(), (h1 - h0) * ns * ng * 16
        if isinstance(wfn, WfnLoader) and (use_sharded or one_k_bytes > (512 << 20) or int(jax.process_count()) > 1):
            carried = _mix_chunked_carried(wfn, blocks, h1 - h0, n_sk, h0, range(nk), bands, dedup, ns, ng, mesh,
                                           use_sharded=use_sharded, is_curr=is_curr, lift=lift, raw_ibz=False)
            intake = f"band-sharded chunks of the file ({'unfolded on devices, row-sharded' if use_sharded else 'unfolded on devices'}), mixed on the devices ({why_unfolded})" + not_kept
        else:
            load_k = lambda k: _load_host_free_dev(wfn, bands=(h0, h1), k=[int(k)], bispinor=is_curr, bispinor_lift=lift)[0]
            load_kc = lambda k, lo, hi: _load_host_free_dev(wfn, bands=(h0 + int(lo), h0 + int(hi)), k=[int(k)], bispinor=is_curr, bispinor_lift=lift)[0]
            carried = spread_mixed(load_k, blocks, unique_b if use_sharded else bands, nk, (h1 - h0, ns, ng), mesh,
                                   load_k_chunk=load_kc if one_k_bytes > (512 << 20) else None, card_bytes=card_bytes, sharded=use_sharded)
            if use_sharded:
                carried = carried.with_exact_dedup(n_sk, unique_b, j_in_u, o_in_u, occ_in_judged=o_in_j)
            intake = f"each process the window of its own k (unfolded by the loader), mixed on its device{', row-sharded' if use_sharded else ''} ({why_unfolded})" + not_kept
    if stored_is_trs_ibz and (miller is None or live is None) and getattr(wfn, "fft_grid", None) is not None:
        from common.gvec_fft_box import box_cells_to_miller
        miller, live = box_cells_to_miller(np.asarray(cells), tuple(int(v) for v in np.asarray(wfn.fft_grid).reshape(-1)[:3]))
    ibz_info = trs_ibz if trs_ibz is not None else getattr(kept, "trs_ibz", None)
    storage_trs_meta = ((ibz_info[3], ibz_info[1], ibz_info[2], ibz_info[4], ibz_info[5]) if (stored_is_trs_ibz and ibz_info is not None)
                        else trs_k_info if (use_trs and miller is not None and live is not None and trs_k_info is not None) else None)
    trs_k_meta = storage_trs_meta if (use_trs and miller is not None and live is not None) else None
    read_sketch, read_exact = _make_face_readers(
        carried, blocks=blocks, n_sk=n_sk, exact_at=exact_at, n_ex=n_ex, nk=nk, ns=ns, ng=ng,
        stored_is_trs_ibz=stored_is_trs_ibz, storage_trs_meta=storage_trs_meta, trs_k_meta=trs_k_meta,
        miller=miller, live=live, kvecs_full=kvecs_full, dedup=dedup)
    summary = tuple((hi - lo, (hi - lo) if mix is None else int(mix.shape[0]), mix is None) for lo, hi, mix in blocks)
    n_j, n_o = len(judged), len(occupied)
    return FaceBands(
        carried=carried, read_sketch=read_sketch, read_exact=read_exact, left=left, right=right, n_occ=int(n_occ),
        left_e=(0, n_j), right_e=(n_j, n_j + n_o), n_occ_e=n_j + n_o, sizes=tuple(int(v) for v in sizes),
        by_rule=asked is None, blocks=summary, intake=intake, judged=judged - int(left_rel[0]),
        lowered_from=None if lowered_from is None else int(lowered_from), unique_exact_bands=unique_b,
        judged_in_unique=j_in_u, occ_in_unique=o_in_u, occ_in_judged=o_in_j,
        trs_k_meta=trs_k_meta, use_trs=bool(trs_k_meta is not None and len(trs_k_meta[0]) < nk))


# ── Orbital routing, memory estimation, policy & preflight ───────────────────────────────────────────────────────────
def _resolve_g_bounds(live_b: np.ndarray, miller, g_bounds=None):
    if g_bounds is not None:
        return g_bounds
    from .refine_probes import _g_bounds_from_miller
    return _g_bounds_from_miller(np.where(live_b[..., None], np.asarray(miller, dtype=np.int32), np.int32(0)), live_b)

def _resolve_miller_live(wfn, fft_grid, *, cells=None, miller=None, live=None, g_bounds=None):
    if miller is None or live is None:
        from common.gvec_fft_box import box_cells_to_miller
        miller, live = box_cells_to_miller(np.asarray(wfn.box_index(k="full_bz") if cells is None else cells), fft_grid)
    live_b = np.asarray(live, dtype=bool)
    return miller, live, live_b, _resolve_g_bounds(live_b, miller, g_bounds), (int(live_b.sum(axis=1).max()) if live_b.size else 0)

def orbital_route(live, miller, n_bands: int, n_s: int, n_dev: int, limit_bytes: float,
                  *, n_k_stored: int | None = None, g_bounds=None, n_pw: int | None = None):
    """Choose orbital evaluation mode ``(orbitals, log_text)`` (resident/streamed NUFFT or direct PW sum)."""
    from . import es_nufft as en
    from .refine_face import grid_bytes_per_device
    (w, sigma), live_b = FACE_NUFFT, np.asarray(live, dtype=bool)
    g_bounds = _resolve_g_bounds(live_b, miller, g_bounds)
    n_pw_i = int(live_b.sum(axis=1).max()) if (n_pw is None and live_b.size) else int(n_pw or 0)
    per_dev = grid_bytes_per_device(len(live_b) if n_k_stored is None else int(n_k_stored), int(n_bands) * int(n_s), g_bounds, n_dev, w, sigma)
    allowed = FACE_GRID_FRACTION * float(limit_bytes)
    grid = tuple(int(v) for v in en.oversampled_grid(g_bounds, w=w, sigma=sigma))
    sizes = f"kernel {2 * w} per axis, oversampling {sigma:g}, grid {grid}, {per_dev / 2.0 ** 30:.1f} GiB per device against {allowed / 2.0 ** 30:.1f} allowed"
    if n_pw_i >= FACE_GRID_MIN_PW:
        mode = "interpolated from grids built once" if per_dev <= allowed else f"streamed NUFFT grids (host-spilled, exceeds {allowed / 2.0 ** 30:.1f} GiB/dev)"
        return (int(w), float(sigma)), f"  [refine] orbitals at the points: {mode}; {sizes}"
    return "direct", f"  [refine] orbitals at the points: plane-wave sum at every evaluation, sharded over k (at most {n_pw_i} plane waves per k, fewer than {FACE_GRID_MIN_PW}); {sizes}"

def face_orbit_bytes(orbitals, live, miller, n_bands: int, n_s: int, n_points: int, n_dev: int,
                     *, n_k_stored: int | None = None, limit_bytes: float | None = None, g_bounds=None) -> float:
    from .refine_face import _EXACT_PHASE_BYTES, _U_GRID_RESIDENT_FRACTION, _kb_grid_layout, grid_bytes_per_device
    live_b = np.asarray(live, dtype=bool)
    n_k, n_g = live_b.shape
    nk_s = n_k if n_k_stored is None else int(n_k_stored)
    if orbitals == "direct":
        return 16.0 * (-(-nk_s // max(1, int(n_dev)))) * int(n_bands) * int(n_s) * n_g + min(48.0 * n_g * int(n_points), float(_EXACT_PHASE_BYTES))
    n_ch = int(n_bands) * int(n_s)
    raw = float(grid_bytes_per_device(nk_s, n_ch, _resolve_g_bounds(live_b, miller, g_bounds), n_dev, int(orbitals[0]), float(orbitals[1])))
    if limit_bytes is not None and raw > _U_GRID_RESIDENT_FRACTION * float(limit_bytes):
        slots_per_dev = max(1, _kb_grid_layout(nk_s, n_ch, max(1, int(n_dev)))[3] // max(1, int(n_dev)))
        if slots_per_dev > 1:
            slot_b = raw / float(slots_per_dev)
            return float(max(1, min(slots_per_dev, int((_U_GRID_RESIDENT_FRACTION * float(limit_bytes)) // max(1.0, slot_b))))) * slot_b
    return raw

def face_bytes_estimate(*, n_k: int, n_s: int, n_g: int, n_points: int, n_q: int, n_probes: int, n_validation: int,
                        sketch, n_sketch: int, n_judged: int, n_occ: int, mesh_shape, orbit_bytes: float,
                        limit_bytes: float, route: str = "owners", q_group: int = 0, solver_bytes: float = 0.0,
                        cholesky_mesh: bool = True, provider_context_bytes: float = 0.0, n_k_stored: int | None = None) -> float:
    """Estimated peak device bytes per card of the face step (zero ``N x pairs``, zero ``dX/du``, subtiled 1-q Gram)."""
    from .refine_face import (
        _CAPS_TILE_BYTES, _CONTRACTION_TILE_BYTES, _EXACT_GRID_TILE_BYTES, _EXACT_NUFFT_MIN_PW,
        _EXACT_PHASE_BYTES, _SUBTILE_BYTES, MESH_FACE_COPIES, _gram_panel_cap_bytes,
    )
    from .refine_probes import _BATCH_BYTES, _BLOCK_BYTES
    c16, (px, py), lim = 16.0, (max(int(mesh_shape[0]), 1), max(int(mesh_shape[1]), 1)), float(limit_bytes)
    nd, lcm, on_mesh = px * py, int(np.lcm(px, py)), (route == "mesh")
    use_chol = on_mesh and bool(cholesky_mesh) and (px == py)
    if use_chol:
        from distrib_la import potrf_padded_tile
        n_pad = -(-int(n_points) // nd) * nd
        if px > 1 and (n_pad // px) > 256:
            n_pad = potrf_padded_tile(n_pad // px, multiple=py, min_block=128) * px
    else:
        n_pad = -(-int(n_points) // lcm) * lcm
    nq_loc, nk_loc, li, lj = -(-int(n_q) // nd), -(-int(n_k) // nd), n_pad // px, n_pad // py
    tile = li * lj * c16
    contraction = float(_CONTRACTION_TILE_BYTES) + 2.0 * max(int(n_probes), int(n_validation)) * n_k * int(sketch[0]) * int(sketch[1]) * c16
    if use_chol:
        nk_trs_est, p_1k = max(1, min(int(n_k), int(n_k_stored if n_k_stored is not None else n_q))), 2.0 * int(n_sketch) * n_s * max(li, lj) * c16
        gram = 1.15 * tile + (nk_trs_est * p_1k if nk_trs_est * p_1k <= float(_gram_panel_cap_bytes(lim)) else p_1k) + max(4.0 * float(_SUBTILE_BYTES), float(512 << 20))
        solve, at_points = 1.25 * tile + float(solver_bytes) + float(provider_context_bytes) + contraction, 2.0 * int(n_sketch) * n_k * n_s * n_pad * c16 / nd
        ex_b = min(64, max(1, int(n_judged)))
        ex_t = min(float(_EXACT_GRID_TILE_BYTES), 0.25 * lim) if int(n_g) >= int(_EXACT_NUFFT_MIN_PW) else min(48.0 * n_g * int(n_points), float(_EXACT_PHASE_BYTES))
        exact = nk_loc * ex_b * n_s * n_g * c16 + n_k * (ex_b + int(n_occ)) * n_s * n_pad * c16 / nd + ex_t + float(_CAPS_TILE_BYTES)
    else:
        stack = max(1, min(int(q_group or 1), int(n_q))) if on_mesh else int(n_q)
        kept_g = ((n_k + 2) * n_s ** 2 + 2 * stack) * tile
        gram = kept_g if kept_g <= 0.6 * lim else (3 * n_s ** 2 + 2 * stack) * tile
        solve = (max(MESH_FACE_COPIES * stack * tile + float(solver_bytes) + float(provider_context_bytes), stack * tile + contraction)
                 if on_mesh else (nq_loc + 2) * float(n_pad) ** 2 * c16 + contraction)
        at_points, n_exact = 2.0 * int(n_sketch) * n_k * n_s * int(n_points) * c16, int(n_judged) + int(n_occ)
        exact = nk_loc * n_exact * n_s * n_g * c16 + n_k * n_exact * n_s * int(n_points) * c16 + min(48.0 * n_g * int(n_points), float(_EXACT_PHASE_BYTES)) + float(_CAPS_TILE_BYTES)
    descent = float(orbit_bytes) + at_points + max(gram, solve, exact)
    budgets = 1.25 * (min(float(_BLOCK_BYTES), 0.15 * lim) + min(float(_BATCH_BYTES), 0.14 * lim))
    def proj(n_b, n_l, n_r, probes):
        psi_f = n_k * n_b * n_s * n_g * c16
        psi_d = (nk_loc * n_b * n_s * n_g * c16) if (nd > 1 and psi_f > 0.15 * lim) else psi_f
        return (0.15 * lim if (nd > 1 and psi_d > 0.25 * lim) else psi_d) + nq_loc * probes * n_k * n_l * n_r * c16 + budgets
    return max(descent, proj(int(n_sketch), int(sketch[0]), int(sketch[1]), max(int(n_probes), int(n_validation))),
               proj(int(n_judged) + int(n_occ), int(n_judged), int(n_occ), int(n_validation)))

def face_sketch_sizes(args, wfn, windows, fft_grid, n_points, mesh, limit, *, n_judged=None, sym=None, miller=None, live=None, g_bounds=None):
    """Size the band sketch against device memory: ``(sizes, by_rule, lowered_from, bytes)``."""
    from . import refine_face as _face
    from .refine_sketch import default_sketch, fitted_sketch, parse_sketch, sketch_plan_counts
    _, left_rel, right_rel, n_occ_rel, _ = _window_hull(windows, wfn)
    kvecs_full = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
    n_k, asked = int(kvecs_full.shape[0]), parse_sketch(getattr(args, "refine_sketch", None))
    if limit is None:
        return (default_sketch(int(n_points), n_k) if asked is None else asked), asked is None, None, None
    o1 = min(max(int(n_occ_rel), right_rel[0]), right_rel[1])
    miller, live, live_b, g_bounds, n_pw = _resolve_miller_live(wfn, fft_grid, miller=miller, live=live, g_bounds=g_bounds)
    _, n_s, verts = _channel_spec(args, wfn)
    n_dev, judged = int(mesh.devices.size), ((windows[0][1] - windows[0][0]) if n_judged is None else int(n_judged))
    n_k_stored = trs_irreducible_k_count(kvecs_full, sym)
    n_q_eff = len(verts) * n_k_stored
    how, q_group, refusal = _face.route_verdict(int(n_points), n_q_eff, mesh, str(getattr(args, "refine_face_route", None) or "auto"), limit)
    use_chol = solver = ctx_bytes = 0.0
    if how == "mesh" and refusal is None:
        n_pad_m = _face._padded_extent(int(n_points), mesh, for_mesh=True)
        use_chol = _face._use_mesh_cholesky(mesh, _face.mesh_provider(mesh, n_pad_m)[0])
        solver = _face.mesh_workspace_bytes(mesh, n_pad_m if use_chol else _face._padded_extent(int(n_points), mesh), cholesky=use_chol)
        ctx_bytes = _face._provider_contexts(mesh)
    def estimate(sizes) -> float:
        _, left, right, _ = sketch_plan_counts(left_rel, right_rel, n_occ_rel, sizes)
        n_sketch = max(int(left[1]), int(right[1]))
        orbitals, _ = orbital_route(live_b, miller, n_sketch, n_s, n_dev, limit, n_k_stored=n_k_stored, g_bounds=g_bounds, n_pw=n_pw)
        return face_bytes_estimate(
            n_k=n_k, n_s=n_s, n_g=int(wfn.ngkmax), n_points=int(n_points), n_q=n_q_eff, n_probes=probe_count(args),
            n_validation=VALIDATION_PROBES, sketch=(left[1] - left[0], right[1] - right[0]), n_sketch=n_sketch,
            n_judged=judged, n_occ=max(0, o1 - right_rel[0]), mesh_shape=(mesh.shape["x"], mesh.shape["y"]),
            orbit_bytes=face_orbit_bytes(orbitals, live_b, miller, n_sketch, n_s, int(n_points), n_dev,
                                         n_k_stored=n_k_stored, limit_bytes=limit, g_bounds=g_bounds),
            limit_bytes=limit, route=how, q_group=q_group, solver_bytes=solver,
            cholesky_mesh=bool(use_chol), provider_context_bytes=ctx_bytes, n_k_stored=n_k_stored)
    if asked is not None:
        return asked, False, None, estimate(asked)
    sizes, lowered_from = fitted_sketch(int(n_points), n_k, lambda s: estimate(s) <= DEVICE_FRACTION * limit)
    return sizes, True, lowered_from, estimate(sizes)

def _hull_energies(wfn, sym, h0: int, h1: int):
    wfn_el = getattr(wfn, "energies", None)
    if wfn_el is None:
        return None
    el_np = np.asarray(wfn_el, dtype=np.float64)
    return np.ascontiguousarray(el_np[0, np.asarray(sym.irr_idx_k, dtype=np.int64), h0:h1]) if (el_np.ndim == 3 and el_np.shape[0] >= 1 and el_np.shape[2] >= h1) else None

def refine_policy(args, wfn, deck, windows, fft_grid, group, n_points, mesh, *, strict: bool, sym=None,
                  miller=None, live=None, g_bounds=None):
    """Decide whether Coulomb refinement runs: ``(True, None)``, ``(False, reason)`` for auto, or raise ``GATE``."""
    from common.gvec_fft_box import refuse_residue_overflow
    from symmetry_maps import fine_lattice
    def skip(gate, got, want, why, fix):
        if strict:
            _refuse(gate, got, want, why, fix)
        return False, got
    step_options(args)
    if deck is None and not strict:
        return False, "no GW input file (-i): J weighs by its Coulomb kernel"
    try:
        preflight(args, wfn, deck, windows)
        grid_kpoints(wfn.kvecs(k="full_bz"), tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3]), np.asarray(wfn.shift, dtype=np.float64).reshape(-1)[:3])
        Rinv, tau = group if group[0] is not None else (np.eye(3, dtype=np.int64)[None], np.zeros((1, 3)))
        refuse_residue_overflow(fft_grid, fine_lattice(fft_grid, Rinv, exact_translations(tau)), "kmeans_cli --refine coulomb")
    except ValueError as err:
        if strict or not str(err).startswith("GATE "):
            raise
        return False, str(err)[len("GATE "):].split("; want:")[0][:160]
    limit, face_route = _device_limit(deck), str(getattr(args, "refine_face_route", None) or "auto")
    if face_route == "mesh":
        from . import refine_face as _face
        name, why_not = _face.mesh_provider(mesh, _face._padded_extent(int(n_points or 1), mesh))
        if name is None:
            _refuse("refine_face_route", f"--refine-face-route mesh on a device mesh where distrib_la's distributed solve_lu does not resolve ({why_not})",
                    "a mesh with that solver (CUDA: cuSOLVERMp; CPU: a build with ScaLAPACK)",
                    "on the whole-mesh route the pair Grams stay spread over the devices and the library solves there; the q owners are the only route on this mesh",
                    "drop the option (auto takes the q owners), or --refine-face-route owners")
    if limit:
        from . import refine_face as _face
        from .refine_sketch import SKETCH_FLOOR_PAIRS, SKETCH_MIN
        kvecs_full = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
        n_k, (_, _, verts) = int(kvecs_full.shape[0]), _channel_spec(args, wfn)
        how, _, refusal = _face.route_verdict(int(n_points), len(verts) * trs_irreducible_k_count(kvecs_full, sym), mesh, face_route, limit)
        if refusal is not None:
            return skip("refine_memory", f"{int(n_points)} points on {n_k} k with the face step ({limit / 1e9:.0f} GB per card, --refine-face-route {face_route}): {refusal}",
                        "the pair Grams of every q solved on their q owners or on the whole mesh",
                        "the step needs two solves with every pair Gram: whole matrices on a q owner, or the matrices spread over the devices under distrib_la's distributed LU solve",
                        "fewer points, more devices, or --refine none")
        sizes, by_rule, _, est = face_sketch_sizes(args, wfn, windows, fft_grid, int(n_points), mesh, limit, sym=sym, miller=miller, live=live, g_bounds=g_bounds)
        if est > DEVICE_FRACTION * limit:
            sketch = ",".join(str(int(v)) for v in sizes)
            smallest = "the smallest of the rule" if int(sizes[0]) <= SKETCH_MIN else f"the smallest with {SKETCH_FLOOR_PAIRS:g} pairs per point"
            holds = "a q owner whole N x N matrices" if how == "owners" else "the copies of one q group that the whole-mesh solve needs"
            return skip("refine_memory", f"about {est / 1e9:.0f} GB per card for {int(n_points)} points on {n_k} k with the face step ({limit / 1e9:.0f} GB available) at band sketch {sketch}, {smallest if by_rule else 'from --refine-sketch'}",
                        f"at most {DEVICE_FRACTION:.0%} of a card",
                        f"a card holds its Gram tiles (N^2 n_k over the devices), {holds} and the pair values at the points (n_k K_L K_R N), and every card the orbital grids of its k",
                        "fewer points, " + ("" if by_rule else "a smaller --refine-sketch, ") + "more devices, or --refine none")
    return True, None

def preflight(args, wfn, deck, windows) -> None:
    """Static preflight checks independent of centroid selection."""
    rp = getattr(args, "refine_probes", None)
    if (rp is not None and int(rp) < 2) or int(args.refine_iterations) < 1:
        _refuse("refine_options", f"--refine-probes {rp}, --refine-iterations {args.refine_iterations}",
                "probes >= 2 (one deterministic plus at least one random) and iterations >= 1",
                "the probe estimate needs a random probe and the descent an iterate", "raise the value")
    step_options(args)
    require_refine_channel(args.density_mode, getattr(wfn, "nspinor", None))
    (h0, h1), _, _, _, n_occ = _window_hull(windows, wfn)
    if not h0 <= n_occ <= h1:
        _refuse("refine_occupations", f"{n_occ} occupied bands", f"an occupied count inside the band hull [{h0}, {h1}) of the windows",
                "J_x projects the right window on the occupied bands", "widen --fit-window to the occupied bands, or use --refine none")
    coulomb_table(deck, wfn, np.zeros((1, 3)), np.zeros((1, 3), dtype=np.int32))


# ── Context preparation & refinement execution ───────────────────────────────────────────────────────────────────────
@dataclass
class RefineContext:
    """Shared host tables, wavefunction reader, and per-q-set probe cache across starts."""
    Rinv: np.ndarray; tau: np.ndarray; kpts: np.ndarray; k_node_dev: float
    left_rel: tuple[int, int]; right_rel: tuple[int, int]; n_occ_rel: int
    psi: np.ndarray | None; read_psi_G: object; miller: np.ndarray; live: np.ndarray
    kq_all: np.ndarray; q_all: np.ndarray; probe_miller_all: np.ndarray; avec: np.ndarray
    sym_group: tuple | None; energies: np.ndarray | None; k_hint: tuple | None; fine: tuple[int, int, int]
    by_q_key: dict = field(default_factory=dict); trs_allowed: bool = False
    kgrid_full: tuple[int, int, int] = (1, 1, 1); kgrid_refine: tuple[int, int, int] = (1, 1, 1)
    coarse_k_idx: np.ndarray | None = None; k_class: np.ndarray | None = None
    face: FaceBands | None = None; orbitals: object = "direct"; card_bytes: float | None = None
    validation_by_q_key: dict = field(default_factory=dict); allow_sketch_eviction: bool = False

    def release(self) -> None:
        self.by_q_key.clear(); self.validation_by_q_key.clear(); self.psi = self.read_psi_G = None
        if self.face is not None:
            from . import refine_face
            self.face = None; refine_face.release()
        from .refine_probes import release_refine_caches
        release_refine_caches()


def _load_host_free_dev(wfn, *, bands: tuple[int, int], k, bispinor: bool = False, bispinor_lift=None) -> np.ndarray:
    """Load process-local ``psi(G)`` onto host via ``as_numpy=True`` when supported, freeing any temporary device buffer."""
    kw = dict(bands=bands, k=k, **({"bispinor": True, "bispinor_lift": bispinor_lift} if bispinor else {}))
    try:
        arr = wfn.load_process_local(**kw, as_numpy=True)
    except TypeError as exc:
        if "as_numpy" not in str(exc):
            raise
        arr = wfn.load_process_local(**kw)
    if isinstance(arr, np.ndarray):
        return np.ascontiguousarray(arr, dtype=np.complex128)
    out = np.array(arr, dtype=np.complex128, copy=True)
    if hasattr(arr, "delete") and not (callable(getattr(arr, "is_deleted", None)) and arr.is_deleted()):
        try:
            arr.delete()
        except (RuntimeError, ValueError) as exc:
            from common.log import get_logger
            get_logger(__name__).debug("_load_host_free_dev: buffer delete skipped (%s)", exc)
    return out

def _face_context(args, wfn, sym, fft_grid, *, Rinv, tau, kgrid, shift, kvecs_full, kpts, k_node_dev, windows,
                  deck, mesh, log, n_points, kept, miller=None, live=None, g_bounds=None, cells=None) -> RefineContext:
    """Build the face-step :class:`RefineContext` (band sketch, carried bands, orbital route, full-grid tables)."""
    from common.gvec_fft_box import refuse_nyquist_slots, refuse_residue_overflow
    from symmetry_maps import fine_lattice
    from .refine_face import _padded_extent, card_bytes, route_text, route_verdict
    from .refine_sketch import pairs_per_point

    if n_points is None:
        _refuse("refine_options", "--refine-step face without the point count", "n_points of the selection",
                "the rule sizes the band sketch by the point count", "pass n_points to prepare_refine_context")
    (h0, h1), left_rel, right_rel, n_occ_rel, _ = _window_hull(windows, wfn)
    cells = np.asarray(wfn.box_index(k="full_bz") if cells is None else cells)
    refuse_nyquist_slots(cells, fft_grid, "kmeans_cli --refine coulomb")
    miller, live, live_b, g_bounds, n_pw = _resolve_miller_live(wfn, fft_grid, cells=cells, miller=miller, live=live, g_bounds=g_bounds)
    energies = _hull_energies(wfn, sym, h0, h1)
    near, limit = near_gap_bands(energies, left_rel, n_occ_rel), _device_limit(deck)
    card, face_route = card_bytes(mesh, limit), str(getattr(args, "refine_face_route", None) or "auto")
    _, n_s_eff, verts = _channel_spec(args, wfn)
    n_v = len(verts)
    how, _, refusal = route_verdict(int(n_points), n_v * trs_irreducible_k_count(kvecs_full, sym), mesh, face_route, card)
    if refusal is not None:
        _refuse("refine_face_route", f"{int(n_points)} points on the {how!r} route (--refine-face-route {face_route}): {refusal}",
                "the pair Grams of every q solved on their q owners or on the whole mesh",
                "the step needs two solves with every pair Gram", "fewer points, more memory per card, more devices, or --refine none")
    n_judged = int(np.count_nonzero(near)) if near is not None and np.any(near) else (windows[0][1] - windows[0][0])
    sizes, _, lowered_from, est_bytes = face_sketch_sizes(
        args, wfn, windows, fft_grid, int(n_points), mesh, limit, n_judged=n_judged, sym=sym, miller=miller, live=live_b, g_bounds=g_bounds)
    face = face_bands(
        args, wfn, sym, mesh, hull=(h0, h1), left_rel=left_rel, right_rel=right_rel, n_occ_rel=n_occ_rel, kvecs_full=kvecs_full,
        cells=cells, n_points=int(n_points), near=near, sizes=sizes, lowered_from=lowered_from, kept=kept, miller=miller, live=live_b, card_bytes=card)
    face.pairs_per_point = pairs_per_point(len(kpts), face.left[1] - face.left[0], face.right[1] - face.right[0], int(n_points))
    trs_k_idx = getattr(face.read_sketch, "trs_k_indices", None)
    nk_stored = len(trs_k_idx) if trs_k_idx is not None else len(kpts)
    orbitals, orbitals_text = orbital_route(live_b, miller, face.n_sketch, n_s_eff, int(mesh.devices.size), card,
                                            n_k_stored=nk_stored, g_bounds=g_bounds, n_pw=n_pw)
    kq_all, q_all = _pair_q_table(kpts, kgrid, shift)
    qs_trs, _, _, trs_q_reduced = _trs_q_selection(q_all, sym, allow_trs=bool(face.use_trs))
    if log is not None:
        log.info(face.text()); log.info(orbitals_text); log.info(route_text(int(n_points), n_v * len(qs_trs), mesh, face_route, card))
        v_txt = f" x {n_v} vertices" if n_v > 1 else ""
        trs_txt = (f", TRS k {nk_stored}/{len(kpts)} q {len(qs_trs)}/{len(q_all)}{v_txt}" if trs_q_reduced else (f", q {len(qs_trs)}{v_txt}" if n_v > 1 else ""))
        storage = "local derivatives when resident" if (how == "owners" and orbitals != "direct") else "zero-dX"
        log.info(f"  [refine] layout: route={how}, N={int(n_points)} (N_pad={_padded_extent(int(n_points), mesh, for_mesh=(how == 'mesh'))}), "
                 f"K={face.sizes[0]} ({face.pairs_per_point:.1f} pairs/pt), zero-pairs/{storage}{trs_txt}, descent={FACE_DESCENT}, "
                 f"est {f'{est_bytes / 1e9:.1f} GB/card' if est_bytes else 'unbounded'}")
    fine = fine_lattice(fft_grid, Rinv, tau)
    refuse_residue_overflow(fft_grid, fine, "kmeans_cli --refine coulomb")
    return RefineContext(
        Rinv=Rinv, tau=tau, kpts=kpts, k_node_dev=k_node_dev, left_rel=left_rel, right_rel=right_rel, n_occ_rel=n_occ_rel,
        psi=face.carried, read_psi_G=face.read_sketch, miller=miller, live=live, kq_all=kq_all, q_all=q_all,
        probe_miller_all=_probe_sphere(fft_grid), avec=np.asarray(wfn.avec, dtype=np.float64) * float(wfn.alat),
        sym_group=None, energies=energies, k_hint=None, fine=fine, trs_allowed=bool(face.use_trs),
        kgrid_full=kgrid, kgrid_refine=kgrid, face=face, orbitals=orbitals, card_bytes=card)

def prepare_refine_context(args, wfn, sym, fft_grid, *, group, windows, deck, mesh, log,
                           preloaded_psi: dict | None = None, downsample_k: bool = True, sketch_virtual: bool = True,
                           n_points: int | None = None, kept: KeptBands | None = None, miller=None, live=None, g_bounds=None, cells=None) -> RefineContext:
    """Build a reusable face-step :class:`RefineContext` shared across starts."""
    del downsample_k, sketch_virtual
    preflight(args, wfn, deck, windows)
    Rinv, tau = (np.eye(3, dtype=np.int64)[None], np.zeros((1, 3))) if group[0] is None else (np.asarray(group[0], dtype=np.int64), group[1])
    kgrid, shift = tuple(int(v) for v in np.asarray(wfn.kgrid).reshape(-1)[:3]), np.asarray(wfn.shift, dtype=np.float64).reshape(-1)[:3]
    kvecs_full = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
    kpts_full = grid_kpoints(kvecs_full, kgrid, shift)
    if preloaded_psi is not None:
        preloaded_psi.clear()
    return _face_context(args, wfn, sym, fft_grid, Rinv=Rinv, tau=exact_translations(tau), kgrid=kgrid, shift=shift,
                         kvecs_full=kvecs_full, kpts=kpts_full, k_node_dev=float(np.max(np.abs(kvecs_full - kpts_full))),
                         windows=windows, deck=deck, mesh=mesh, log=log, n_points=n_points, kept=kept,
                         miller=miller, live=live, g_bounds=g_bounds, cells=cells)

def _project_face_couplings(args, wfn, deck, ctx: RefineContext, *, qs, weights, is_curr: bool, vertices,
                            fft_grid, mesh, keep_pad_c: bool, n_probe: int, n_rows: int, log):
    """Draw and project descent + independent validation probes onto sketched and exact near-gap pairs."""
    from . import refine_face as _face, refine_probes as _rp
    from .face_projection import project_pair
    from .refine_probes import RefineProblem, draw_probes, project_probes, release_refine_caches, split_probe_couplings

    face, n_v, qpts = ctx.face, len(vertices), ctx.q_all[qs]
    v = coulomb_table(deck, wfn, qpts, ctx.probe_miller_all, kgrid=ctx.kgrid_refine)
    keep = np.any(v > 0.0, axis=0)
    probe_miller, sqrt_v, kq_sel = ctx.probe_miller_all[keep], np.sqrt(v[:, keep]), ctx.kq_all[qs]
    xi = draw_probes(sqrt_v, n_random=n_probe - N_DETERMINISTIC_PROBES, n_det=N_DETERMINISTIC_PROBES, seed=int(args.seed))
    xi_val = draw_probes(sqrt_v, n_random=VALIDATION_PROBES - N_DETERMINISTIC_PROBES, n_det=N_DETERMINISTIC_PROBES, seed=int(args.seed) + VALIDATION_SEED)
    problem = RefineProblem(read_psi_G=face.read_sketch, miller=ctx.miller, live=ctx.live, kpts=ctx.kpts, kq=kq_sel,
                            couplings=None, q_weight=weights, left=face.left, right=face.right, n_occ=face.n_occ, ridge_rel=RIDGE_REL)
    exact = (RefineProblem(read_psi_G=face.read_exact, miller=ctx.miller, live=ctx.live, kpts=ctx.kpts, kq=kq_sel,
                           couplings=None, q_weight=weights, left=face.left_e, right=face.right_e, n_occ=face.n_occ_e, ridge_rel=RIDGE_REL)
             if face.n_exact > face.n_judged else None)
    t_p0, xi_both = time.perf_counter(), np.concatenate([xi_val, xi], axis=1)
    pair = project_pair(problem, exact, qpts, probe_miller, xi_both, xi_val, fft_grid=fft_grid, mesh=mesh,
                        card_bytes=ctx.card_bytes, keep_padded=keep_pad_c, cache=_rp._SHARDED_PROBE_CACHE, vertices=vertices)
    c_both, c_ex = (project_probes(problem, qpts, probe_miller, xi_both, fft_grid=fft_grid, mesh=mesh,
                                   keep_padded=keep_pad_c, card_bytes=ctx.card_bytes, vertices=vertices), None) if pair is None else pair
    c_val, c_des = split_probe_couplings(c_both, int(xi_val.shape[1]), mesh, keep_padded=keep_pad_c)
    slot_kw = dict(kq=np.tile(kq_sel, (n_v, 1)) if is_curr else kq_sel, q_weight=np.tile(weights, n_v) if is_curr else weights,
                   q_vertex=np.repeat(np.asarray(vertices, dtype=np.int32), len(qs)) if is_curr else None)
    validation, problem = problem._replace(couplings=c_val, **slot_kw), problem._replace(couplings=c_des, **slot_kw)
    if exact is not None:
        if c_ex is None:
            c_ex = project_probes(exact, qpts, probe_miller, xi_val, fft_grid=fft_grid, mesh=mesh,
                                  keep_padded=keep_pad_c, card_bytes=ctx.card_bytes, vertices=vertices)
        c_ex_out = c_ex if keep_pad_c else _face._on_this_process(c_ex, mesh)
        if c_ex_out is not c_ex:
            _face._safe_delete_arr(c_ex)
        exact = exact._replace(couplings=c_ex_out, **slot_kw)
    release_refine_caches()
    t_probe = time.perf_counter() - t_p0
    if ctx.allow_sketch_eviction and face.n_sketch > 0:
        from .refine_sketch import ShardedCarriedBands
        if isinstance(face.carried, ShardedCarriedBands):
            _face._orbital_source(problem, mesh, ctx.orbitals, ctx.card_bytes, n_points_hint=n_rows)
            freed_sk = face.carried.drop_sketch_rows(face.n_sketch)
            if freed_sk > 0 and (dbg := getattr(log, "debug", None)) is not None:
                dbg("  [refine] evicted %d sketched rows from ShardedCarriedBands (freed %.2f GiB/rank)", int(face.n_sketch), freed_sk / float(1 << 30))
    return int(len(probe_miller)), problem, validation, exact, t_probe

def _verify_rank_and_closure(res, rows, fft_grid, sym):
    """Verify cross-rank SHA-256 agreement and wavefunction symmetry closure on the refined set."""
    from common.collectives import all_gather_processes
    from symmetry_maps import CLOSURE_TOL_DEFAULT, verify_centroid_orbit_closure
    every = all_gather_processes(np.frombuffer(hashlib.sha256(np.ascontiguousarray(res.rows, dtype=np.int64).tobytes()).digest(), dtype=np.uint8))
    if np.any(every != every[0]):
        _refuse("refine_rank_agreement", f"{len(np.unique(every, axis=0))} different refined sets on {len(every)} processes", "the same rows on every process",
                "each process runs the host L-BFGS on the same replicated J and gradient; host arithmetic that differs between processes changes the path, and the file would depend on the rank that writes it",
                "rerun with the same threads per process; report it; --refine none writes the selection")
    n_tran = int(np.asarray(sym.sym_matrices).shape[0])
    verdict = [verify_centroid_orbit_closure(r / np.asarray(m, dtype=np.float64), np.asarray(sym.sym_matrices)[:n_tran],
                                             tnp=np.asarray(sym.translations)[:n_tran], tol=min(CLOSURE_TOL_DEFAULT, 0.25 / float(max(m))))
               for r, m in ((rows, fft_grid), (res.rows, res.lattice))]
    if verdict[0].closed and not verdict[1].closed:
        _refuse("centroid_orbit_closure", f"refined set: worst image residual {verdict[1].worst_residual:.3g} (operation {verdict[1].worst_op})",
                f"closed under the {n_tran} operations of the wavefunction file, as the selection was",
                "degeneracies are exact only on closed sets", "this is a bug of the refinement: report it; --refine none writes the selection")
    return n_tran, verdict[1]

def _format_face_step_log(t_face: dict, ctx: RefineContext, n_v: int, n_qs: int, stop_at: float, _face) -> str:
    later = (t_face["seconds"] - t_face["first"]) / max(1, t_face["evals"] - 1)
    how, streamed = _face._STATE.get("last_route", ("?", False))
    on_mesh, tp_info = (_face._STATE.get("last_mesh") if how == "mesh" else None), (_face._STATE.get("last_two_phase") or {})
    if how == "owners":
        solved = "q owners"
    elif on_mesh is None:
        solved = "whole mesh"
    elif on_mesh.get("algo") == "cholesky":
        n_trim = int(on_mesh.get("real_trim_q", 0))
        solved = (f"whole mesh (1-q Cholesky + 2x potrs by {on_mesh['provider']}, PCG hits {on_mesh.get('pcg_hits', 0)} / refreshes {on_mesh.get('pcg_refreshes', 0)}, "
                  f"max res {on_mesh.get('max_rel_res', 0.0):.2e}" + (f", real TRIM q {n_trim}/{n_v * n_qs}" if n_trim > 0 else "") + ")")
    else:
        solved = f"whole mesh (two LU solves per q by {on_mesh['provider']}, the q in {on_mesh['groups']} group{'s' if on_mesh['groups'] != 1 else ''})"
    gram_note = "; all-q subtile Gram" if (on_mesh is not None and int(on_mesh.get("allq_gram_passes", 0)) > 0) else ("; Gram tiles rebuilt per q" if streamed else "")
    tp_note = (f"; two-phase ({int(tp_info.get('evals_a', 0))}+{int(tp_info.get('evals_b', 0))} evals, ridge_a={float(tp_info.get('ridge_a', _face.FACE_PHASE_A_RIDGE)):g})"
               if tp_info.get("used") else "")
    grids = ctx.orbitals != "direct"
    when = f"at every {STOP_CHECK_EVERY}th accepted iterate and at the result" if stop_at > 0.0 else "once, at the result"
    return (f"  [refine] face step: {t_face['evals']} evaluations, first {t_face['first']:.2f} s (with its compile and "
            f"the {'grids' if grids else 'tables'}), then {later:.3f} s each; orbitals {'interpolated' if grids else 'plane-wave sum'}; "
            f"factorization by the {solved}{gram_note}; the estimate {when}: {t_face['estimates']} in {t_face['estimate']:.2f} s "
            f"(one solve with the validation right-hand sides and the exact bands summed over their plane waves, each){tp_note}")

def _refine_selection_face(args, wfn, sym, rows, fft_grid, *, ctx: RefineContext, deck, mesh, log, accept_cap, t0: float):
    """Run Coulomb refinement on the 2-D face step with independent validation-probe scoring."""
    from common.progress import LoopProgress
    from . import refine_face as _face

    face = ctx.face
    if getattr(args, "require_probe_rms", None) is not None and (face.n_judged <= 0 or face.n_exact <= face.n_judged):
        _refuse("refine_probe_rms", "empty validation window", "near-gap left bands and occupied right bands",
                "an empty exchange sample cannot certify the RMS bound", "expand the fit windows or drop --require-probe-rms")
    Rinv, tau, fine = ctx.Rinv, ctx.tau, ctx.fine
    is_curr, _, vertices = _channel_spec(args, wfn)
    n_v, n_probe = len(vertices), probe_count(args)
    qs, weights, _, use_trs_q = _trs_q_selection(ctx.q_all, sym, allow_trs=bool(ctx.trs_allowed and getattr(face, "use_trs", False)))
    use_ibz, q_key = bool(use_trs_q), (bool(use_trs_q), tuple(int(x) for x in qs))
    face_route = str(getattr(args, "refine_face_route", None) or "auto")
    keep_pad_c = _face.factor_route(len(rows), n_v * len(qs), mesh, face_route, ctx.card_bytes) == "mesh" and int(mesh.devices.size) > 1
    cached, (validation, exact) = ctx.by_q_key.get(q_key), ctx.validation_by_q_key.get(q_key, (None, None))
    if cached is not None:
        qs, weights, use_ibz, n_g, problem, _ = cached; t_probe = 0.0
    else:
        n_g, problem, validation, exact, t_probe = _project_face_couplings(
            args, wfn, deck, ctx, qs=qs, weights=weights, is_curr=is_curr, vertices=vertices,
            fft_grid=fft_grid, mesh=mesh, keep_pad_c=keep_pad_c, n_probe=n_probe, n_rows=int(len(rows)), log=log)
        ctx.validation_by_q_key[q_key], ctx.by_q_key[q_key] = (validation, exact), (qs, weights, use_ibz, n_g, problem, t_probe)

    raw_stop_at = float(getattr(args, "refine_stop_at", 0.0) or 0.0)
    if is_curr and raw_stop_at > 0.0:
        if log is not None:
            log.info("  [refine] --refine-stop-at is ignored in current mode (--tolerance is on the charge Sigma_x scale, not transverse exchange)")
        stop_at = 0.0
    else:
        stop_at = raw_stop_at * float(getattr(args, "tolerance", 5.0))

    t_face, last_eval, estimated = dict(seconds=0.0, evals=0, first=0.0, estimate=0.0, estimates=0), {}, {}
    key_of = lambda trial: np.ascontiguousarray(trial, dtype=np.int64).tobytes()
    def estimate(trial, lattice):
        key = key_of(trial)
        if key not in estimated:
            t_e = time.perf_counter()
            if exact is None:
                got = (np.zeros((len(ctx.kpts), face.n_judged, 3)), float("nan"), float("nan"))
            else:
                out = _face.exchange_sums_face(validation, exact, trial, lattice, mesh=mesh, orbitals=ctx.orbitals, route=face_route, budget=ctx.card_bytes)
                bc = 0.5 * (out.band_caps + out.band_caps[face.trs_k_meta[4]]) if (use_trs_q and getattr(face, "trs_k_meta", None) is not None) else out.band_caps
                got = (bc, float(out.j_v), float(out.j_x))
            t_face["estimate"] += time.perf_counter() - t_e; t_face["estimates"] += 1
            if len(estimated) >= 4:
                estimated.pop(next(iter(estimated)))
            estimated[key] = got
        return estimated[key]

    max_iters_i = max(1, int(args.refine_iterations))
    desc_prog = LoopProgress(max_iters_i, title="Coulomb refinement descent", item_name="eval", max_updates=10, quiet_single=True, max_interval_s=15.0).start()
    def on_eval(phase: str, trial, out, dt: float) -> None:
        if t_face["evals"] == 0:
            t_face["first"] = dt
        t_face["seconds"] += dt; t_face["evals"] += 1
        if phase == "b":
            if len(last_eval) >= 32:
                last_eval.pop(next(iter(last_eval)))
            last_eval[key_of(trial)] = (float(out.j_v), float(out.j_x))
        if int(t_face["evals"]) <= max_iters_i:
            desc_prog.step(note=f"phase {phase} eval {int(t_face['evals'])} (J={float(getattr(out, 'j_v', float('nan'))) + float(getattr(out, 'j_x', 0.0)):.3e})")

    accepted, w_sum = [0], float(np.sum(weights))
    def estimate_meets(trial) -> bool:
        accepted[0] += 1
        return (accepted[0] % STOP_CHECK_EVERY == 0) and (float(exchange_score(estimate(trial, fine)[0], None, q_weight_sum=w_sum)["near_rms"]) <= stop_at)

    t_desc = time.perf_counter()
    try:
        res = _face.refine_face_two_phase(
            problem, rows, fft_grid, Rinv, tau, ctx.avec, mesh=mesh, fine_lattice=fine, max_iters=int(args.refine_iterations),
            stop=STOP_RULE, orbitals=ctx.orbitals, route=face_route, budget=ctx.card_bytes, method=FACE_DESCENT,
            accept_cap=accept_cap, met=(estimate_meets if stop_at > 0.0 else None), two_phase=getattr(args, "refine_two_phase", None), on_eval=on_eval)
    finally:
        desc_prog.finish()
    t_desc = time.perf_counter() - t_desc

    n_tran, verdict_end = _verify_rank_and_closure(res, rows, fft_grid, sym)
    hist = res.history
    last = (hist[-1 - STOP_RULE[0]] - hist[-1]) / hist[-1 - STOP_RULE[0]] if len(hist) > STOP_RULE[0] else 0.0
    if (hit := last_eval.get(key_of(res.rows))) is None:
        final = _face.value_and_grad_face(problem, res.rows, res.lattice, mesh=mesh, orbitals=ctx.orbitals, route=face_route, budget=ctx.card_bytes)
        hit = (float(final.j_v), float(final.j_x))
    (j_v_end, j_x_end), (caps_end, j_v_val, j_x_val) = hit, estimate(res.rows, res.lattice)
    score = exchange_score(caps_end, None, q_weight_sum=w_sum, k_class=None)
    score["all_rms"] = float("nan")
    receipt = dict(
        j_start=res.value_start, j_end=res.value, j_v_end=j_v_end, j_x_end=j_x_end, evals=res.n_evals, iterates=len(hist) - 1,
        last_decrease=float(last), stop=res.stop, probes=(n_probe - N_DETERMINISTIC_PROBES, N_DETERMINISTIC_PROBES),
        q_eval=len(qs), n_q=len(ctx.q_all), n_vertices=n_v, use_ibz=use_ibz, seed=int(args.seed), sys_dim=int(deck["sys_dim"]),
        n_g=n_g, lattice=tuple(res.lattice), closed_wfn_ops=bool(verdict_end.closed), n_wfn_ops=n_tran, n_set_ops=int(len(Rinv)),
        seconds=time.perf_counter() - t0, seconds_probes=t_probe, seconds_descent=t_desc, k_node_dev=ctx.k_node_dev,
        x_near=score["near_rms"], x_near_max=score["near_max"], x_near_kmean=score["near_kmean"], x_all=score["all_rms"],
        x_near_resid=score["near_resid"], x_near_sx=score["near_sx"], x_near_bands=score["near_bands"], x_signed=score["signed"],
        step="face", descent=FACE_DESCENT, sketch=tuple(face.sizes), sketch_bands=int(face.n_sketch), exact_bands=int(face.n_exact),
        x_bands=np.asarray(face.judged, dtype=np.int64), validation_probes=(VALIDATION_PROBES - N_DETERMINISTIC_PROBES, N_DETERMINISTIC_PROBES),
        j_v_validation=j_v_val, j_x_validation=j_x_val, estimates=int(t_face["estimates"]),
        two_phase=bool((_face._STATE.get("last_two_phase") or {}).get("used", False)))
    v_tag, sx_label = (f", {n_v} current vertices" if is_curr else ""), ("|Sigma_x,TT|" if is_curr else "|Sigma_x|")
    log.info(_format_face_step_log(t_face, ctx, n_v, len(qs), stop_at, _face))
    log.info(f"  [refine] J {res.value_start:.6e} -> {res.value:.6e} in {res.n_evals} evaluations ({len(hist) - 1} iterates, "
             f"stopped by: {res.stop}; last {STOP_RULE[0]}-iterate decrease {last:.3g}, rule < {STOP_RULE[1]:g}); "
             f"probes {n_probe - N_DETERMINISTIC_PROBES}+{N_DETERMINISTIC_PROBES} on {n_g} G, q {len(qs)}/{len(ctx.q_all)} "
             f"({'TRS' if use_ibz else 'full grid'}{v_tag}), sys_dim {int(deck['sys_dim'])}; lattice {res.lattice}; "
             f"closed under the {n_tran} wavefunction operations: {verdict_end.closed}; {receipt['seconds']:.1f} s "
             f"(probes {t_probe:.1f} s, descent {t_desc:.1f} s); stored k off the grid nodes by at most {receipt['k_node_dev']:.2e}")
    log.info(f"  [refine] exchange error by {VALIDATION_PROBES} validation probes (not the descent's): "
             f"{_fmt_mev(score['near_rms'])} meV rms (max {_fmt_mev(score['near_max'])}) over k and the {score['near_bands']} "
             f"left bands within {NEAR_GAP_EV:g} eV of the gap (mean {sx_label} {_fmt_ev(score['near_sx'])} eV; rms of the "
             f"k-means {_fmt_mev(score['near_kmean'])}), near-gap bands only; residual norm of the near-gap bands "
             f"{_fmt_mev(score['near_resid'])} meV; J_v {j_v_val:.3e}, J_x {j_x_val:.3e} of this fit on the validation probes")
    return SimpleNamespace(rows=res.rows, lattice=tuple(res.lattice), receipt=receipt)

def refine_selection(args, wfn, sym, rows, fft_grid, *, group, windows, deck, mesh, log, accept_cap=False, context: RefineContext | None = None):
    """Move an orbit-closed centroid selection downhill in J on the 2-D face step."""
    t0 = time.perf_counter()
    ctx = (prepare_refine_context(args, wfn, sym, fft_grid, group=group, windows=windows, deck=deck, mesh=mesh, log=log, n_points=int(len(rows)))
           if context is None else context)
    if ctx.face is None:
        _refuse("refine_options", "RefineContext without face data", "a face-step RefineContext",
                "the retired 'kernel' step was removed; only the 2-D face step is supported", "build the context via prepare_refine_context(..., n_points=len(rows))")
    return _refine_selection_face(args, wfn, sym, rows, fft_grid, ctx=ctx, deck=deck, mesh=mesh, log=log, accept_cap=accept_cap, t0=t0)

def receipt_line(receipt) -> str:
    n_v = int(receipt.get("n_vertices", 1) or 1)
    v_txt = f" x {n_v} vertices" if n_v > 1 else ""
    return (f"refine: coulomb J {receipt['j_start']:.6e} -> {receipt['j_end']:.6e}, {receipt['evals']} evaluations, "
            f"{receipt['iterates']} iterates, stopped by: {receipt['stop']}, last {STOP_RULE[0]}-iterate decrease "
            f"{receipt['last_decrease']:.3g} (rule < {STOP_RULE[1]:g}), probes {receipt['probes'][0]}+{receipt['probes'][1]}, "
            f"q stars {receipt['q_eval']}/{receipt['n_q']}{v_txt}, sys_dim {receipt['sys_dim']}, seed {receipt['seed']}")
