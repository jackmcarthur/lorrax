"""Band-window dynamical Sigma_c and non-equilibrium populations (TD-aGW).

Extracted from ``gw.ppm_sigma`` (docs/theory/td_agw_dynamical.md §1.2-1.6 and
§9 item 5). All public and tested symbols are re-exported from ``gw.ppm_sigma``.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, replace
from functools import lru_cache
from typing import TYPE_CHECKING
import weakref

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common.units import RYD_TO_EV
from .ppm_windows import branches_for_omega_grid

if TYPE_CHECKING:
    from .ppm_sigma import OnShellRequest


# ---------------------------------------------------------------------------
#  Band populations of a non-equilibrium state, and the Σ τ sweep on a window
#  (TD-aGW, docs/theory/td_agw_dynamical.md §1.2-1.4 and §9 item 5)
# ---------------------------------------------------------------------------

def _population_state(populations, meta, shape):
    """The occupation projector's duck-typed state for band populations ``f`` (nk, nb).

    ``gw.cohsex_sigma.build_Gij`` reads ``f_kn`` and ``n_electrons`` (capacity
    weighted); the count is the populations' own, so the projector refuses a
    population outside the Sigma window (its Hartree-density guard).
    """
    from types import SimpleNamespace
    from .cohsex_sigma import _spin_capacity
    f = np.asarray(jax.device_get(populations), dtype=np.float64)
    if f.shape != tuple(shape):
        raise ValueError(f"GATE ppm_sigma_population_shape: got {f.shape}; want {tuple(shape)} "
                         "(the wfns' full band table); fix: pass every band's population")
    return SimpleNamespace(f_kn=f, n_electrons=_spin_capacity(meta) * float(np.sum(f))
                           / float(meta.nk_tot))


def _population_branches(omega_ry, enk_full, efermi, populations, internal=None,
                         particle_weights=None):
    """Causal branches of band populations: valence weight f, conduction 1 - f, energies unclipped.

    ``gw.mpa.sigma._branches``' occupation-state form on the PPM frame
    ``efermi``: a hole in a valence band sits on the conduction branch at its
    own (negative) energy, which the step split's clipped ``E_cond`` could not
    represent.  ``internal`` (nk, nb) bool keeps only those intermediate states
    in both branches (:class:`InternalBands`); None keeps every band.
    ``particle_weights`` (nk, nb) real: the conduction (particle) branch's
    weights where they are not 1 - f — a non-diagonal internal line's
    (:func:`_window_lines`); None is 1 - f.
    A branch keeps a band where its own weight is nonzero.
    """
    f = jnp.asarray(populations, dtype=jnp.float64)
    cw = 1.0 - f if particle_weights is None else jnp.asarray(particle_weights, jnp.float64)
    energy = jnp.asarray(enk_full, dtype=jnp.float64) - efermi
    if internal is None:
        return branches_for_omega_grid(
            omega_ry, E_cond=energy, H_val=-energy, cond_mask=(cw != 0.0), val_mask=(f != 0.0),
            cond_weight=cw, val_weight=f)
    keep = jnp.asarray(internal, dtype=bool)
    return branches_for_omega_grid(
        omega_ry, E_cond=energy, H_val=-energy, cond_mask=(cw != 0.0) & keep,
        val_mask=(f != 0.0) & keep, cond_weight=jnp.where(keep, cw, 0.0),
        val_weight=jnp.where(keep, f, 0.0))


@dataclass(frozen=True)
class InternalBands:
    """A restriction of the Σ sweep's intermediate-state band sum (TD-aGW, td_agw_dynamical.md §1.6).

    At fixed screening each causal branch is linear in the internal weights
    (particle 1 - f_n, hole f_n), and so is the invalid-pole term's screened
    exchange (occupied projector diag f), so Σ[f] = Σ[internal] + Σ[rest]
    exactly.  ``mask`` (nk, nb_full) bool selects the internal bands n of both
    branches and of that projector; the windows are planned on their energies
    alone.  ``coulomb_hole``: whether the invalid-pole term's Coulomb hole
    (population independent, over every band) is in this part; exactly one
    part of a split carries it.
    """
    mask: np.ndarray
    coulomb_hole: bool

    def weights(self, populations):
        """The populations seen by the occupied projector: f on the internal bands, 0 elsewhere."""
        f = np.asarray(jax.device_get(populations), np.float64)
        return np.where(np.broadcast_to(np.asarray(self.mask, bool), f.shape), f, 0.0)


def window_sigma_plan(config, *, head=None, session=None, frequencies_abs_ry=None,
                      window_only: bool = False, host_enk=None, host_occ=None) -> dict:
    """The held plan of :func:`window_sigma_c` from a GW run's config.

    ``head``: the run's ``head_correction.HeadSigmaDiag`` (frozen q -> 0 head,
    evaluated at the instantaneous energies and populations), or None.
    ``session``: the fixed quadrature session dict (``mpa.sigma``'s
    ``fixed_quadrature_session``: rules fitted once and reused while the
    windows stay inside their padded boxes), or None (a one-shot plan, as the
    GW run's).  ``frequencies_abs_ry``: absolute frequencies (Ry) the windows
    are planned on in addition to the window's own energies (the GW run's
    on-shell list reproduces its window plan exactly), or None.
    ``window_only``: the windows are planned on the window's own on-shell
    energies alone.  The rows of the Sigma band prefix outside the window,
    which the sweep evaluates and nobody reads (§9 item 6), take the energy
    of the window's first band at their k, so they add no frequency.
    ``host_enk`` / ``host_occ``: optional cached host copies of ``wfns.enk``
    and ``wfns.occ`` (float64) to avoid repeated D2H syncs across refreshes.
    """
    if window_only and frequencies_abs_ry is not None:
        raise ValueError(
            "GATE window_sigma_plan_frequencies: got window_only with an added frequency "
            "list; want one planning rule; fix: drop frequencies_abs_ry")
    return dict(ppm_cfg=config.ppm, sigma_cfg=config.sigma, mpa_cfg=config.mpa,
                ansatz=config.compute_mode, screening_diagrams=config.screening.diagrams,
                omega_grid_ry=np.asarray(config.omega_grid_ry, np.float64),
                omega_range_ev=np.asarray(config.omega_grid_ev, np.float64),
                out_of_grid=config.sigma.out_of_grid, head=head, session=session,
                frequencies_abs_ry=(None if frequencies_abs_ry is None else
                                    np.asarray(frequencies_abs_ry, np.float64)),
                window_only=bool(window_only),
                host_enk=(None if host_enk is None else np.asarray(host_enk, np.float64)),
                host_occ=(None if host_occ is None else np.asarray(host_occ, np.float64)))


@lru_cache(maxsize=16)
def _window_rotation_fn(n_a, nmu_sharding, mun_sharding, full_nmu, full_mun):
    """psi_A -> psi_A U on both faces, every other band untouched (Eq. 2)."""
    na = int(n_a)

    def rotate(psi_nmu, psi_mun, U, keep, b_lo):
        keep_n = keep.astype(psi_nmu.dtype)
        sub_n = jax.lax.dynamic_slice_in_dim(psi_nmu, b_lo, na, axis=1)
        sub_m = jax.lax.dynamic_slice_in_dim(psi_mun, b_lo, na, axis=3)
        rot_n = jnp.einsum("kmsu,kmi->kisu", sub_n, U.astype(psi_nmu.dtype))
        rot_m = jnp.einsum("ksum,kmi->ksui", sub_m, U.astype(psi_mun.dtype))
        psi_nmu = jax.lax.dynamic_update_slice_in_dim(
            psi_nmu * keep_n[None, :, None, None], rot_n, b_lo, axis=1)
        psi_mun = jax.lax.dynamic_update_slice_in_dim(
            psi_mun * keep_n[None, None, None, :], rot_m, b_lo, axis=3)
        return psi_nmu, psi_mun
    return jax.jit(rotate, out_shardings=(nmu_sharding, mun_sharding))


@lru_cache(maxsize=16)
def _window_rotation_nmu_fn(n_a, nmu_sharding, full_nmu):
    """psi_A -> psi_A U on psi_nmu only (1× parent storage, Eq. 2)."""
    na = int(n_a)

    def rotate(psi_nmu, U, keep, b_lo):
        keep_n = keep.astype(psi_nmu.dtype)
        sub_n = jax.lax.dynamic_slice_in_dim(psi_nmu, b_lo, na, axis=1)
        rot_n = jnp.einsum("kmsu,kmi->kisu", sub_n, U.astype(psi_nmu.dtype))
        return jax.lax.dynamic_update_slice_in_dim(
            psi_nmu * keep_n[None, :, None, None], rot_n, b_lo, axis=1)
    return jax.jit(rotate, out_shardings=nmu_sharding)


def _rotate_faces(psi_nmu, psi_mun, U, b_lo, keep):
    from common.collectives import device_put_process_local_cached
    sh = psi_nmu.sharding
    rep = NamedSharding(sh.mesh, P()) if isinstance(sh, NamedSharding) else sh
    u_dev = device_put_process_local_cached(U, rep)
    keep_dev = device_put_process_local_cached(keep, rep)
    blo_dev = device_put_process_local_cached(np.int32(b_lo), rep)
    if psi_mun is None:
        fn = _window_rotation_nmu_fn(
            int(U.shape[-1]), psi_nmu.sharding, tuple(psi_nmu.shape),
        )
        return fn(psi_nmu, u_dev, keep_dev, blo_dev), None
    fn = _window_rotation_fn(int(U.shape[-1]), psi_nmu.sharding, psi_mun.sharding,
                             tuple(psi_nmu.shape), tuple(psi_mun.shape))
    return fn(psi_nmu, psi_mun, u_dev, keep_dev, blo_dev)


#: The internal-line pairings of a non-diagonal line (``window_sigma_c``'s ``pairing``,
#: td_agw_dynamical.md §1.5, Eq. 8c): ``symmetric``, 1/2 {g(e'), C} in both tables, or
#: ``vertex``, each external index with the internal index on its own vertex.
LINE_PAIRINGS = ("symmetric", "vertex")


@lru_cache(maxsize=8)
def _line_insert_fn(b_lo, n_a, n_blocks, n_pad, nmu_spec, mun_spec, mesh_xy, full_nmu, full_mun):
    """Both layouts with other panels' window columns inserted after the window (Eq. 8c).

    [0, b_hi) of ``base`` | columns [b_lo, b_hi) of each of the ``n_blocks`` extra
    panels | n_pad zero columns | [b_hi, nb) of ``base``, b_hi = b_lo + n_a: the extra
    internal columns of a non-diagonal line (:func:`_window_lines`).  Both layouts hold
    non-conjugated orbitals.
    """
    lo, hi = int(b_lo), int(b_lo) + int(n_a)
    out = (NamedSharding(mesh_xy, nmu_spec), NamedSharding(mesh_xy, mun_spec))

    def build(base_nmu, base_mun, extra_nmu, extra_mun):
        pad_n = jnp.zeros(base_nmu.shape[:1] + (int(n_pad),) + base_nmu.shape[2:], base_nmu.dtype)
        pad_m = jnp.zeros(base_mun.shape[:3] + (int(n_pad),), base_mun.dtype)
        nmu = jnp.concatenate([base_nmu[:, :hi]] + [x[:, lo:hi] for x in extra_nmu]
                              + [pad_n, base_nmu[:, hi:]], axis=1)
        mun = jnp.concatenate([base_mun[..., :hi]] + [x[..., lo:hi] for x in extra_mun]
                              + [pad_m, base_mun[..., hi:]], axis=-1)
        return nmu, mun
    return jax.jit(build, out_shardings=out)


def _insert_columns(base, extras, b_lo, n_a, mesh_xy):
    """(nmu, mun, n_pad) of :func:`_line_insert_fn` for face pairs ``base`` and ``extras``;
    the ``n_pad`` zero columns keep the band axis a multiple of both mesh axes (the faces
    shard it over x and y)."""
    import math
    div = math.lcm(*(int(n) for n in mesh_xy.devices.shape))
    n_pad = (-(int(base[0].shape[1]) + len(extras) * int(n_a))) % div
    fn = _line_insert_fn(int(b_lo), int(n_a), len(extras), int(n_pad), base[0].sharding.spec,
                         base[1].sharding.spec, mesh_xy, tuple(base[0].shape),
                         tuple(base[1].shape))
    nmu, mun = fn(base[0], base[1], [x[0] for x in extras], [x[1] for x in extras])
    return nmu, mun, int(n_pad)


def _line_live(C):
    """(nk, n_A) bool: state m is live on the line C when max_n |C_mn| clears the
    occupation floor (``gw.efermi.band_in_occupation_window``, the one band-inclusion
    predicate).  At a diagonal C it is the populations' liveness."""
    from .efermi import band_in_occupation_window
    return np.asarray(band_in_occupation_window(np.max(np.abs(C), axis=-1)), bool)


def _line_head(head, table_ry, win, C_h, C_p):
    """The q -> 0 head of a non-diagonal line on the window (Ry): (val, cond, static).

    At q -> 0 the pair densities are band diagonal, so the head pairs each external
    index with the internal index on its own vertex (m = i, n = j): with line C a
    branch's head is C_ij h_i in the first table and C_ij h_j in the second, h its value
    at unit weight (:func:`_head_branch_rows`: the hole part at f = 1, the particle part
    at f = 0), in either pairing; its static-W limit is C_h s(1) + (1 - C_h) s(0).  At a
    diagonal C it is the populations' head.  val, cond (2, nk, n, n); static (nk, n, n).
    """
    n = C_h.shape[-1]
    occ = np.asarray(head.occupations)
    h_one, _, s_one = _head_branch_rows(replace(head, occupations=np.ones_like(occ)),
                                        table_ry, win)
    _, p_zero, s_zero = _head_branch_rows(replace(head, occupations=np.zeros_like(occ)),
                                          table_ry, win)
    two = lambda C, h: np.stack([C * h[:, :, None], C * h[:, None, :]])
    static = C_h * s_one[:, :, None] + (np.eye(n)[None] - C_h) * s_zero[:, :, None]
    return two(C_h, h_one), two(C_p, p_zero), static


def _window_lines(rho, pairing, *, line_carrier, line_sweep, census, head_rows, faces, b_lo,
                  n_a, nk, enk_t, occ, pop, plan, block4, block3, first, static_limit,
                  static_kernels, mesh_xy):
    """``window_sigma_c``'s outputs for a non-diagonal internal line (§1.5, Eq. 8c).

    The hole line C_h = rho' and the particle line C_p = 1 - rho' of the window, in the
    instantaneous basis of ``faces`` (psi' = psi U), enter the tau sweep as G = L diag(w)
    R^H with no occupation in w: w is 1 on a branch's live states (:func:`_line_live`),
    0 elsewhere.  The Sigma box needs live states in both branches of every sweep, so
    the particle line is the identity block (L = R = psi') minus the hole panels:
    G_L[1 - rho'] = psi' w psi'^H - psi' w rho' psi'^H.  ``vertex``: two sweeps, G_L
    (window columns L = psi', R = psi' rho') and G_R (L = psi' rho', R = psi'), each with
    an identity block of n_A columns inserted after the window (hole weight 0, particle
    +1; the window columns hole +1, particle -1); Sigma_ij(e_i) of both branches from
    G_L, Sigma_ij(e_j) from G_R.  ``symmetric``: one sweep, the G_L and G_R columns and
    the identity block side by side (3 n_A internal columns; hole 1/2, 1/2, 0; particle
    -1/2, -1/2, 1), both tables 1/2 (G_L + G_R).  The inserted columns sit inside the
    Sigma window, so the hole sweep's occupied projector, which gives the static term and
    the static limit, is psi' rho' psi'^H.  The head is :func:`_line_head`'s.  Each sweep
    has its own held session (``plan['line_sessions']``).
    """
    from common.collectives import gather_to_host
    win = slice(b_lo, b_lo + n_a)
    b_hi = b_lo + n_a
    nb = int(pop.shape[1])
    lines = dict(val=rho, cond=np.eye(n_a)[None] - rho)
    live = {name: _line_live(C).astype(np.float64) for name, C in lines.items()}
    sessions = None if plan.get("session") is None else plan.setdefault("line_sessions", {})
    plan_for = lambda key: plan if sessions is None else dict(
        plan, session=sessions.setdefault(key, {}))
    keep = np.ones(int(faces[0].shape[1]))
    hole = _rotate_faces(faces[0], faces[1], rho, b_lo, keep)        # psi' rho' on the window
    if pairing == "vertex":
        # (side, extra face blocks, panel source, hole weights, particle weights) per block
        todo = [("L", [faces], (None, "right")), ("R", [faces], ("left", None))]
        w_h, w_p = [1.0, 0.0], [-1.0, 1.0]
    else:
        todo = [("S", [hole, faces], (None, "right"))]
        w_h, w_p = [0.5, 0.5, 0.0], [-0.5, -0.5, 1.0]
    tabs, runs, src = {}, [], None
    e_w = enk_t[:, win]
    for side, extras, which in todo:
        nmu, mun, n_pad = _insert_columns(faces, extras, b_lo, n_a, mesh_xy)
        n_blk = len(extras)
        n_ins = n_blk * n_a + n_pad
        # the panel side carries psi' rho' on the window and psi' on every inserted block
        p_nmu, p_mun, _ = _insert_columns(hole, [faces] * n_blk, b_lo, n_a, mesh_xy)
        if side == "S":                  # faces [psi', psi' rho', psi']: R = [psi' rho', psi', psi']
            panels = (None, p_nmu)
        else:
            panels = (None, p_nmu) if which[1] == "right" else (p_mun, None)
        ins = lambda a, blks: np.concatenate([a[:, :b_hi]] + blks + [a[:, b_hi:]], axis=1)
        enk_l = ins(enk_t, [e_w] * n_blk + [np.repeat(e_w[:, :1], n_pad, axis=1)])
        occ_l = ins(occ, [occ[:, win]] * n_blk + [np.repeat(occ[:, b_lo:b_lo + 1], n_pad, 1)])
        mask = np.zeros((nk, nb + n_ins), bool)
        val_w = np.zeros((nk, nb + n_ins))
        cond_w = np.zeros((nk, nb + n_ins))
        for blk in range(n_blk + 1):
            cols = slice(b_lo, b_hi) if blk == 0 else slice(b_hi + (blk - 1) * n_a,
                                                             b_hi + blk * n_a)
            mask[:, cols] = True
            val_w[:, cols] = w_h[blk] * live["val"]
            cond_w[:, cols] = w_p[blk] * live["cond"]
        ib = InternalBands(mask=mask, coulomb_hole=False)
        ln = line_carrier((nmu, mun), panels, n_ins, enk_l, occ_l)
        res, req = line_sweep(ln, val_w, cond_w, ib, plan_for(f"line_{side}"),
                              keep_branches=True)
        runs.append(dict(name=side, sweep=census(), efermi_ry=float(res.efermi_ry),
                         nb_sigma=int(ln[2].nb_sigma), n_insert=int(n_ins)))
        t = {name: np.array(gather_to_host(block4(first(res.branches[name]).pair)))
             for name in ("val", "cond")}
        for name in ("val", "cond"):
            if side == "R":
                tabs[name][1] = t[name][1]
            else:
                tabs[name] = t[name]
        if src is None:
            term = getattr(res.sigma_c_kij, "term", None)
            tabs["static"] = (np.zeros((nk, n_a, n_a), np.complex128) if term is None else
                              np.asarray(gather_to_host(block3(term))))
            src = dict(line=ln, pop=val_w, ib=ib, request=req, efermi_ry=float(res.efermi_ry))
    frames = {r["efermi_ry"] for r in runs}
    if len(frames) != 1:
        raise ValueError(f"GATE window_sigma_lines: the line sweeps' omega frames differ "
                         f"({sorted(frames)} Ry)")
    efermi, req = src["efermi_ry"], src["request"]
    hr = head_rows(efermi, enk_t, pop, b_hi)
    h_static = np.zeros((nk, n_a, n_a), np.complex128)
    if hr is not None:
        hv, hc, h_static = _line_head(hr, req.tables_ry[req.slot("pair")], win,
                                      lines["val"], lines["cond"])
        tabs["val"] = tabs["val"] + hv
        tabs["cond"] = tabs["cond"] + hc
    pair = tabs["cond"] + tabs["val"] + tabs["static"][None]
    sw = [r["sweep"] for r in runs]
    out = dict(pair=pair, diag=np.einsum("kii->ki", pair[0]), efermi_ry=efermi, request=req,
               carrier=dict(slices=src["line"][2], nb_sigma=runs[0]["nb_sigma"]),
               branch_pair=tabs,
               sweep=dict(n_windows=sum(x["n_windows"] for x in sw),
                          window_tau_pairs=sum(x["window_tau_pairs"] for x in sw),
                          distinct_tau=sum(x["distinct_tau"] for x in sw),
                          windows=[(f"{r['name']}:{n_}", c_) for r in runs
                                   for n_, c_ in r["sweep"]["windows"]],
                          held=all(x["held"] for x in sw), rebuilds=sum(x["rebuilds"] for x in sw),
                          lines=[dict(name=r["name"], n_insert=r["n_insert"], **r["sweep"])
                                 for r in runs]),
               full_rho=dict(pairing=pairing, n_insert=int(runs[0]["n_insert"]),
                             max_offdiag=float(np.max(np.abs(
                                 rho - np.einsum("kii->ki", rho)[:, :, None] * np.eye(n_a)[None]))),
                             live=dict(val=int(np.sum(live["val"])), cond=int(np.sum(live["cond"])))))
    if static_limit:
        from .cohsex_sigma import _build_occ_kn
        wfns_t, meta_t = src["line"][0], src["line"][1]
        sigma_sx, _, W_all = static_kernels(wfns_t, meta_t)
        state = _population_state(src["ib"].weights(src["pop"]), meta_t, src["pop"].shape)
        sx = np.asarray(gather_to_host(block3(sigma_sx(wfns_t, _build_occ_kn(meta_t, mesh_xy, state),
                                                       W_all))))
        # the head's static limit is a matrix on a non-diagonal line: it is folded into sx
        out["static_limit"] = dict(sx=sx + h_static, head=np.zeros((nk, n_a)))
    return out


def _window_rho(window: dict, U, f, internal, omit_frozen):
    """The window's rho' (instantaneous basis) of a full-ρ internal line, Hermitized, or None.

    Refused unless the sweep is the active part's (the frozen bands' populations never
    change) and the populations are rho''s diagonal.
    """
    rho = window.get("rho")
    if rho is None:
        return None
    if internal != "active" or omit_frozen:
        raise ValueError(
            f"GATE window_sigma_full_rho: got rho with internal={internal!r}, omit_frozen="
            f"{bool(omit_frozen)}; want internal='active' (the full-ρ internal line is the "
            "window's own bands); fix: sweep the frozen part on the populations")
    rho = np.asarray(rho, np.complex128)
    if rho.shape != U.shape:
        raise ValueError(f"GATE window_sigma_shapes: got rho {rho.shape}; want {U.shape}")
    rh = np.conj(np.swapaxes(rho, -1, -2))
    scale = max(1.0, float(np.max(np.abs(rho))))
    if float(np.max(np.abs(rho - rh))) > 1e-10 * scale:
        raise ValueError("GATE window_sigma_rho_hermitian: rho' is not Hermitian (max|rho - "
                         f"rho^H| = {float(np.max(np.abs(rho - rh))):.3e}); fix: pass the state's "
                         "density matrix in the instantaneous basis")
    rho = 0.5 * (rho + rh)
    d = np.real(np.einsum("kii->ki", rho))
    if float(np.max(np.abs(d - f))) > 1e-10:
        raise ValueError("GATE window_sigma_rho_populations: f is not diag(rho') (max diff "
                         f"{float(np.max(np.abs(d - f))):.3e}); fix: pass f = diag(rho')")
    return rho


def _with_frequencies(request: OnShellRequest, extra_ry) -> OnShellRequest:
    """The request planned on its own energies united with ``extra_ry`` (Ry, its frame).

    The sweep reads each parent-row table entry at ``parent_index`` of the
    united list (``OnShellRequest.parent_ry``)."""
    freqs = np.unique(np.concatenate([request.frequencies_ry, np.asarray(extra_ry, np.float64)]))
    index = np.searchsorted(freqs, request.parent_ry).astype(np.int32)
    if not np.array_equal(freqs[index], request.parent_ry):
        raise ValueError("GATE window_sigma_frequencies: a table energy is not on the united list")
    return replace(request, frequencies_ry=freqs, parent_index=index)


@lru_cache(maxsize=16)
def _window_block_fn(mesh_xy, n_a, ndim):
    """The window block [b_lo, b_lo + n_a)^2 of a band-sharded Sigma, replicated."""
    na = int(n_a)
    ax0 = int(ndim) - 2
    ax1 = int(ndim) - 1
    rep = NamedSharding(mesh_xy, P())

    def _slice_win(a, b_lo):
        sub = jax.lax.dynamic_slice_in_dim(a, b_lo, na, axis=ax0)
        return jax.lax.dynamic_slice_in_dim(sub, b_lo, na, axis=ax1)
    return jax.jit(_slice_win, out_shardings=rep)


def _head_branch_rows(head, table_ry, win):
    """The q -> 0 head on the window at one on-shell table, split by its occupation weights.

    ``head`` (``gw.head_correction.HeadSigmaDiag``) is sum_p pref_p [f/(d + z_p) +
    (1 - f)/(d - z_p)], linear in the occupation f of its own band: the hole part
    f A is f times its value at f = 1, the particle part (1 - f) B is 1 - f times its
    value at f = 0, both from ``HeadSigmaDiag.on_shell`` (the readers' one
    arithmetic).  ``static`` is its static-W limit, sum_p pref_p (2 f - 1)/z_p (the
    head's COHSEX: -f W_h(0) + W_h(0)/2 per cell).  Host (nk, n_A) each, Ry.
    """
    e = np.asarray(head.enk_ry)[:, win]
    f = np.asarray(head.occupations)[:, win]
    t = np.asarray(table_ry)[:, win]
    hole = f * replace(head, enk_ry=e, occupations=np.ones_like(f)).on_shell(t)[0]
    particle = (1.0 - f) * replace(head, enk_ry=e, occupations=np.zeros_like(f)).on_shell(t)[0]
    pref = np.asarray(head.residues_ry) / (float(head.cell_volume) * float(head.nk_tot))
    z = np.asarray(head.poles_ry, np.complex128).reshape(-1)
    static = (2.0 * f - 1.0) * complex(np.sum(pref / z)) if z.size else np.zeros_like(hole)
    return hole, particle, static


def add_window_parts(a: dict, b: dict) -> dict:
    """The window Sigma of a split band sum: :func:`window_sigma_c`'s outputs of two parts added.

    ``a`` and ``b`` are one window's outputs on complementary ``internal`` sets
    (:class:`InternalBands`: the frozen part held from t0 and a refresh's active
    part).  Every table adds (``pair``, ``diag``, ``onshell``, ``omega``, each
    ``branch_pair`` and ``static_limit`` table); the request, carrier and frame
    are ``b``'s (the frames must agree); ``sweep`` is ``b``'s with both parts'
    censuses under ``parts``.
    """
    if float(a["efermi_ry"]) != float(b["efermi_ry"]):
        raise ValueError("GATE window_sigma_parts: the parts' omega frames differ "
                         f"({a['efermi_ry']!r} vs {b['efermi_ry']!r} Ry)")
    out = dict(b)
    for key in ("pair", "diag", "onshell", "omega", "branch_pair", "static_limit"):
        if (key in a) != (key in b):
            raise ValueError(f"GATE window_sigma_parts: {key!r} in one part only")
        if key in b:
            out[key] = ({name: a[key][name] + b[key][name] for name in b[key]}
                        if isinstance(b[key], dict) else a[key] + b[key])
    out["sweep"] = dict(b.get("sweep") or {}, parts=[a.get("sweep"), b.get("sweep")])
    return out


def tangential_window_source(model: dict, meta, *, efermi_ry: float) -> dict:
    """The ``poles`` argument of :func:`window_sigma_c` for a scalar tangential model.

    ``model`` is the screening handle (``path``, ``identity``, ``digest``, ``K``) of
    ``gw.tangential_screening.screen_tangential_poles``; ``meta`` the bundle whose
    ``tangential_recipe`` and ``tangential_capacity`` built it (the Σ stage's
    eta gate and model validation read them); ``efermi_ry`` the omega frame of the
    run's tangential Σ stage (``efermi.resolve_sigma_efermi_ry``).
    """
    return dict(member="tangential", model=dict(model), meta=meta, efermi_ry=float(efermi_ry))


def fresh_tangential_capacity(meta, mesh_xy):
    """A shallow copy of ``meta`` with its own tangential capacity ledger, no stage live.

    The ledger (``gw.tangential_recipe.CapacityLedger``) prices one map's phases
    under unique stage names; a window Sigma or a static-W call after the GW run
    (TD-aGW, every refresh) is its own phase, so each gets a fresh ledger with no
    upstream reservation live (the run's bank and constructor are gone by then).
    """
    import copy
    from common.gpu_utils import device_budget_bytes
    from .tangential_recipe import CapacityLedger
    out = copy.copy(meta)
    out.tangential_capacity = CapacityLedger(out, mesh_xy=mesh_xy,
                                              device_budget_bytes=int(device_budget_bytes()))
    out.tangential_capacity.live_stages = ()
    return out


def _tangential_window_run(wfns_t, source, meta_t, mesh_xy, plan, pop, internal_bands, *,
                           request_for, omega_grid_ry, keep_branches, print_fn, particle=None):
    """One window sweep of a tangential model: the run's tangential Σ stage on the window carrier.

    ``gw.mpa.sigma.compute_sigma_c_mpa_omega_grid`` (``sigma_w_model =
    "tangential"``) with the causal branches of the band populations ``pop``
    (:func:`_population_branches`, restricted to ``internal_bands``; ``particle``
    the conduction weights where they are not 1 - pop, a non-diagonal line's),
    the run's ω frame, broadening and quadrature, and the plan's held session.
    Returns the executor's result with ``efermi_ry`` set to the frame.
    """
    from .mpa.sigma import compute_sigma_c_mpa_omega_grid
    from .ppm_sigma import _mpa_sweep_kwargs
    model, efermi = source["model"], float(source["efermi_ry"])
    cfg = plan["sigma_cfg"]
    request = None if request_for is None else request_for(efermi)
    omega = omega_grid_ry if request is None else request.frequencies_ry
    s = wfns_t.slices
    # The tangential executor's branches run over the Σ band sum (``slices.sigma_sum``,
    # gw.mpa.sigma._branches), which the faces carry; ``pop`` is on ``slices.full``.
    nb_all = int(np.asarray(jax.device_get(wfns_t.enk)).shape[1])
    cols = np.arange(nb_all)[s.full]
    sel = np.searchsorted(cols, np.arange(nb_all)[s.sigma_sum])
    w = pop if internal_bands is None else internal_bands.weights(pop)
    cw = None if particle is None else (
        np.asarray(particle, np.float64) if internal_bands is None
        else internal_bands.weights(particle))
    branches = _population_branches(
        omega, np.asarray(jax.device_get(wfns_t.enk), np.float64)[:, s.sigma_sum], efermi,
        np.asarray(w)[:, sel],
        internal=None if internal_bands is None else
        np.broadcast_to(np.asarray(internal_bands.mask, bool), np.shape(w))[:, sel],
        particle_weights=None if cw is None else np.asarray(cw)[:, sel])
    res = compute_sigma_c_mpa_omega_grid(
        wfns_t, model["path"], meta_t, mesh_xy, sigma_w_model="tangential",
        fit_identity=model["identity"], fit_digest=model["digest"],
        **_mpa_sweep_kwargs(
            cfg, plan["mpa_cfg"], plan["screening_diagrams"],
            efermi_ry=efermi, request=request,
            omega_grid_ry=None if request is not None else omega_grid_ry,
            branches=branches, fixed_quadrature_session=plan.get("session"),
            keep_branches=keep_branches, print_fn=print_fn))
    return replace(res, efermi_ry=efermi)


def window_sigma_c(wfns, poles, window: dict, plan: dict, *, meta, mesh_xy, omega_ry=None,
                   omit_frozen: bool = False, branches: bool = False,
                   static_limit: bool = False, internal: str | None = None,
                   keep_frozen=None, static_limit_wc0=None, pairing: str = "symmetric",
                   print_fn=None) -> dict:
    """Sigma^c of a band window at an instantaneous state, from a pole model (Ry).

    docs/theory/td_agw_dynamical.md §1.2-1.5 (Eqs. 2-3, 8) and §9 item 5.  The GW
    run's own Σ τ sweep (:func:`compute_sigma_c_ppm_omega_grid` and the shared
    executor ``gw.mpa.sigma``) on a carrier that differs from the run's only
    in the window: its faces are rotated, psi_A -> psi_A U (one n_A x n_A
    rotation per k), its energies are the instantaneous e and its branch
    weights the populations f (valence f, conduction 1 - f).  Every other
    band keeps its equilibrium energy and step occupation, and G(tau) of
    every band is composed at every node from the stored centroid faces;
    no G(tau) is stored.  No file is read or written; only the window block
    of each result leaves the devices.

    Parameters
    ----------
    wfns : the GW run's ``Wavefunctions`` bundle (raw-parent faces of every band
        at the centroids, ``green_parent``; energies ``enk`` and step
        occupations ``occ``, Ry).  Held for the run, never modified.  Its parent
        rows must be the full zone (a general drive breaks the point group).
    poles : :class:`PPMBuildResult` (:func:`fit_pole_model` / :func:`screening_update`), or a
        tangential source, :func:`tangential_window_source`: the scalar tangential model
        of a GW run (or of a refit at other occupations) swept by the run's own
        tangential Σ stage (``gw.mpa.sigma.compute_sigma_c_mpa_omega_grid`` with
        ``sigma_w_model = "tangential"``); it has no invalid modes, so its
        ``branch_pair['static']`` is zero.
    window : ``dict(b_lo, U, e, f)`` — the active window [b_lo, b_lo + n_A) on the
        bundle's band axis: U (nk, n_A, n_A) the instantaneous orbitals'
        columns in the band basis, e (nk, n_A) their energies (Ry, the
        bundle's absolute frame), f (nk, n_A) their populations; full-k rows
        in the bundle's k order.  Optional ``rho`` (nk, n_A, n_A): the window's
        density matrix rho' = U^H rho U in the instantaneous basis (f its
        diagonal; ``internal = "active"`` only): the internal line is then the
        full-ρ one, hole rho'_mn and particle (1 - rho')_mn, contracted as G = L
        diag(w) R^H on the panels psi' and psi' C with the energy pairing
        ``pairing`` (td_agw_dynamical.md §1.5, Eqs. 8a and 8c; :func:`_window_lines`).
        At a diagonal rho' it is the populations' sweep to rounding.  Optional
        ``e_frozen`` (nk, nb_full) Ry, the bundle's absolute frame: the internal
        energies of the bands outside the window (default the bundle's ``enk``).
    plan : :func:`window_sigma_plan`.
    meta, mesh_xy : the run's.
    omega_ry : optional (n_omega,) frequencies measured from the body's omega
        reference (returned as ``efermi_ry``): the matrix Sigma^c_ij(omega)
        is also evaluated there (the grid route).
    omit_frozen : CONTROL VARIANT ONLY — the frozen bands are dropped from G.
    branches : also return each causal branch's pair tables from the SAME sweep
        (``keep_branches``): ``branch_pair`` = dict(cond, val, static), cond the
        particle branch (weight 1 - f, residue R_+, retarded broadening), val the
        hole branch (weight f, R_-, time-ordered broadening: E - e + Omega - i eta),
        each with its part of the head (:func:`_head_branch_rows`), and static the
        invalid-pole static term's block (nk, n_A, n_A), Hermitian and frequency
        independent: pair = cond + val + static to rounding.
    static_limit : also return ``static_limit`` = dict(sx, head): the static-W limit
        of the populations' screened exchange, sx (nk, n_A, n_A) = the window block
        of -<G_occ W^c(0)> with W^c(0) = W(0) - V on every mode (the invalid-pole
        kernels with no mode masked), and head (nk, n_A) its head part
        (:func:`_head_branch_rows`).  At fixed screening the populations enter the
        static limit of the GN-PPM Sigma only through these (the COH half and the
        D/Omega term are population independent).
    internal : None (every band of the Σ sum as an intermediate state: the
        incumbent), ``"active"`` (the window's own bands [b_lo, b_hi), with the
        head and the invalid-pole term's screened exchange of their populations)
        or ``"frozen"`` (every other band, with the invalid-pole term's Coulomb
        hole; no head).  At fixed poles the two parts add up to the whole sum
        (:class:`InternalBands`), and with ``dress = "none"`` the frozen part
        never changes: the frozen-W refresh sweeps the active part only
        (td_agw_dynamical.md §1.5-1.6).
    keep_frozen : with ``internal = "frozen"`` only: (nb_full,) bool, the frozen
        bands kept in the sum (a truncation; its error is measured, not bounded).
    pairing : :data:`LINE_PAIRINGS`, read with ``rho`` only: ``"symmetric"`` (1/2
        {g(e'), C} in both tables, Eq. 8a) or ``"vertex"`` (Sigma_ij(e_i) from G_L,
        Sigma_ij(e_j) from G_R, Eq. 8c).  With ``rho`` the head's static limit is a
        matrix and sits in ``static_limit['sx']`` (``head`` zero).
    static_limit_wc0 : with ``static_limit`` only: the W^c(0) of the static limit,
        (nq, mu, mu) as ``poles.Wc0_q`` (default ``poles.Wc0_q``; required for a
        tangential source, whose static value is its model's,
        ``gw.mpa.sigma.tangential_static_wc``).  A refreshed-screening collision term
        sweeps the poles of W(t) and subtracts the static limit of the run's W0, the
        part K drho already holds (td_agw_dynamical.md §7.1).

    Returns
    -------
    dict with ``pair`` (2, nk, n_A, n_A): Sigma^c_ij(e_i), Sigma^c_ij(e_j) in the
    instantaneous basis (body, invalid-pole static term and head);
    ``onshell`` (nk, n_A, n_A): U Sigma~ U^H with Sigma~ = 1/2 (pair_0 + pair_1), the
    complex on-shell operator of Eq. 8 in the band basis (no Hermitian
    projection; its Hermitian part is the operator of sigma-on-shell.md);
    ``diag`` (nk, n_A): Sigma^c_ii(e_i); ``omega`` (n_omega, nk, n_A, n_A) in the band
    basis when ``omega_ry`` is given; ``efermi_ry``; ``request`` (the on-shell
    tables); ``carrier`` = dict(slices, nb_sigma), the rotated carrier's band
    slices and the Σ window [0, nb_sigma) the sweep ran on; ``branch_pair`` /
    ``static_limit`` on request.  ``pair``,
    ``branch_pair`` and ``static_limit`` are in the instantaneous basis (the
    columns of U); ``onshell`` and ``omega`` in the band basis.  ``sweep``: the
    on-shell sweep's window plan (``gw.quadrature_log``): ``n_windows``,
    ``window_tau_pairs``, ``distinct_tau``, ``windows`` [(name, n_tau)].  With ``rho``, the
    line sweeps' totals and ``lines`` (each sweep's census); ``full_rho`` (or None)
    = dict(pairing, n_insert, max_offdiag, live).

    The Sigma band window is [0, b_lo + n_A): the invalid-pole static term's
    occupied projector (``cohsex_sigma.build_Gij``) needs every occupied band
    inside it.  Projecting only the window is design item 6 (separate encode
    and decode faces).
    """
    from . import ppm_sigma as _ppm_sigma
    from .wavefunction_bundle import BandSlices
    p = print if print_fn is None else print_fn
    quiet = (lambda *a, **k: None) if print_fn is None else print_fn
    carrier = wfns.green_parent
    kplan = None if carrier is None else carrier.plan
    nk = int(meta.nk_tot)
    if kplan is None or int(kplan.n_parent) != nk or not np.array_equal(
            np.asarray(kplan.irr_idx), np.arange(nk)):
        raise ValueError(
            "GATE window_sigma_full_zone: got a bundle whose parents are not the full zone "
            f"(n_parent={None if kplan is None else int(kplan.n_parent)}, nk={nk}); want "
            "one parent per k (a general drive breaks the point group); fix: run the GW "
            "parent on an identity-only grid, as runs/CrI3/516")
    s = wfns.slices
    b_lo = int(window["b_lo"])
    U = np.asarray(window["U"], np.complex128)
    e = np.asarray(window["e"], np.float64)
    f = np.asarray(window["f"], np.float64)
    n_a = int(U.shape[-1])
    b_hi = b_lo + n_a
    if U.shape != (nk, n_a, n_a) or e.shape != (nk, n_a) or f.shape != (nk, n_a):
        raise ValueError(f"GATE window_sigma_shapes: got U {U.shape}, e {e.shape}, f {f.shape}; "
                         f"want ({nk}, {n_a}, {n_a}) and ({nk}, {n_a})")
    if not (int(s.b2) - int(s.b0) <= b_hi <= int(s.nb_sigma_sum)) or b_lo < 0:
        raise ValueError(f"GATE window_sigma_bands: window [{b_lo}, {b_hi}) must close above "
                         f"the LUMO ({int(s.b2) - int(s.b0)}) inside the Sigma sum "
                         f"({int(s.nb_sigma_sum)})")
    win = slice(b_lo, b_hi)
    _host_ref = plan.get("_host_tables_ref")
    if plan.get("host_enk") is not None and plan.get("host_occ") is not None and _host_ref is None:
        enk = np.asarray(plan["host_enk"], np.float64)
        occ = np.asarray(plan["host_occ"], np.float64)
    elif _host_ref is not None and _host_ref() is wfns:
        enk = plan["_host_enk"]
        occ = plan["_host_occ"]
    else:
        _enk_h, _occ_h = jax.device_get((wfns.enk, wfns.occ))
        enk = np.asarray(_enk_h, np.float64)
        occ = np.asarray(_occ_h, np.float64)
        try:
            plan["_host_tables_ref"] = weakref.ref(wfns)
            plan["_host_enk"] = enk
            plan["_host_occ"] = occ
        except TypeError:
            pass
    enk_t = enk.copy()
    if window.get("e_frozen") is not None:
        e_fz = np.asarray(window["e_frozen"], np.float64)
        if e_fz.shape != enk.shape:
            raise ValueError(f"GATE window_sigma_shapes: got e_frozen {e_fz.shape}; want "
                             f"{enk.shape} (the bundle's energy table)")
        enk_t = e_fz.copy()
    enk_t[:, win] = e
    pop = occ[:, s.full].copy()
    pop[:, win] = f
    keep = np.ones(int(carrier.psi_nmu.shape[1]))
    if omit_frozen:
        keep[:] = 0.0
        keep[win] = 1.0
    internal_bands = None
    if internal is not None:
        if internal not in ("active", "frozen"):
            raise ValueError(f"GATE window_sigma_internal: got {internal!r}; want None, "
                             "'active' or 'frozen'")
        active = np.zeros(pop.shape, bool)
        active[:, win] = True
        mask = active if internal == "active" else ~active
        if keep_frozen is not None:
            if internal != "frozen":
                raise ValueError("GATE window_sigma_keep_frozen: a truncation of the frozen "
                                 "sum needs internal='frozen'")
            mask = mask & np.broadcast_to(np.asarray(keep_frozen, bool), pop.shape)
        internal_bands = InternalBands(mask=mask, coulomb_hole=(internal == "frozen"))
    rho_w = _window_rho(window, U, f, internal, omit_frozen)
    if rho_w is not None and (pairing not in LINE_PAIRINGS or omega_ry is not None
                              or not branches):
        raise ValueError(
            f"GATE window_sigma_full_rho: got rho with pairing={pairing!r}, omega_ry "
            f"{'set' if omega_ry is not None else 'None'}, branches={bool(branches)}; want "
            f"pairing in {LINE_PAIRINGS}, no omega grid, branches=True (the line sweeps "
            "return their branch tables); fix: pass branches=True and drop omega_ry")
    psi_nmu, psi_mun = _rotate_faces(carrier.psi_nmu, carrier.psi_mun, U, b_lo, keep)
    if rho_w is not None and psi_mun is None:
        psi_mun = _ppm_sigma._window_nmu_to_mun_face(psi_nmu, wfns, mesh_xy)
    rep = NamedSharding(mesh_xy, P(None, None))
    from common.collectives import device_put_process_local
    put = lambda a: device_put_process_local(np.ascontiguousarray(a), rep)
    rows = np.asarray(kplan.parent_full_rows if kplan.parent_full_rows is not None
                      else np.arange(nk))
    spm = isinstance(poles, dict) and poles.get("member") == "tangential"
    if spm and static_limit and static_limit_wc0 is None:
        raise ValueError("GATE window_sigma_static_wc0: got a tangential source without "
                         "static_limit_wc0; want the model's W^c(0) (gw.mpa.sigma."
                         "tangential_static_wc); fix: pass static_limit_wc0")
    meta_src = poles.get("meta", meta) if spm else meta
    head = None if internal == "frozen" else plan.get("head")

    def line_carrier(faces, panels=(None, None), n_ins=0, enk_l=enk_t, occ_l=None):
        """(wfns_t, meta_t, slices_t, enk_l): one sweep's carrier, the rotated faces with
        ``n_ins`` columns inserted after the window and the line's G panels."""
        occ_c = carrier.occ if occ_l is None else put(occ_l[rows])
        carrier_t = replace(carrier, psi_nmu=faces[0], psi_mun=faces[1],
                            enk=put(enk_l[rows]), occ=occ_c,
                            green_left=panels[0], green_right=panels[1])
        if n_ins:
            top = lambda edge: (int(edge) or int(s.b4))
            chi = top(s.b4_chi)
            slices_t = BandSlices.from_band_edges(
                s.b0, min(int(s.b1), int(s.b0) + b_hi), s.b2, int(s.b0) + b_hi + n_ins,
                int(s.b4) + n_ins, b4_chi=chi + (n_ins if chi > int(s.b0) + b_hi else 0),
                b4_sigma=top(s.b4_sigma) + n_ins, b4_logical=top(s.b4_logical) + n_ins)
        else:
            slices_t = BandSlices.from_band_edges(
                s.b0, min(int(s.b1), int(s.b0) + b_hi), s.b2, int(s.b0) + b_hi, s.b4,
                b4_chi=s.b4_chi, b4_sigma=s.b4_sigma, b4_logical=s.b4_logical)
        # The Sigma stage reads the parent carrier only; full-k faces, if the
        # bundle holds any, would be the unrotated window and are dropped.
        wfns_t = replace(wfns, enk=put(enk_l), slices=slices_t, green_parent=carrier_t,
                         psi_nmu=None, psi_mun=None)
        if occ_l is not None:
            wfns_t = replace(wfns_t, occ=put(occ_l))
        meta_t = dataclasses.replace(meta_src, b_id_3=int(meta.b_id_0) + b_hi + n_ins)
        if n_ins:
            lo = int(meta.b_id_0) + b_hi
            shift = lambda edge: int(edge) + (n_ins if int(edge) > lo else 0)
            meta_t = dataclasses.replace(
                meta_t, b_id_4=int(meta_src.b_id_4) + n_ins,
                b_id_4_user=int(meta_src.b_id_4_user or meta_src.b_id_4) + n_ins,
                b_id_4_chi=shift(meta_src.b_id_4_chi), b_id_4_sigma=shift(meta_src.b_id_4_sigma))
        if spm:
            # The tangential Σ stage reads the map's recipe and census, set on the run's
            # metadata as attributes outside its fields (gw_jax), which dataclasses.replace
            # does not carry (its __post_init__ rederives nb_sigma and the band edges from
            # b_id_3); its capacity ledger is this call's own.
            for name in ("tangential_recipe", "tangential_census", "tangential_state_identity"):
                if hasattr(meta_src, name):
                    setattr(meta_t, name, getattr(meta_src, name))
            meta_t = fresh_tangential_capacity(meta_t, mesh_xy)
        return wfns_t, meta_t, slices_t, enk_l

    def line_sweep(line, pop_l, part_l, ib_l, plan_l, omega_grid=None, keep_branches=False):
        """One Σ sweep on a line carrier: on shell (``omega_grid`` None) or on that grid
        (the debug route).  Returns (result, the on-shell request or None)."""
        wfns_t, meta_t, slices_t, enk_l = line
        nb_sig = int(slices_t.nb_sigma)
        built = {}

        def request_for(efermi_ry):
            e_rel = (enk_l[:, :nb_sig] - float(efermi_ry)) * RYD_TO_EV
            if plan_l.get("window_only"):
                e_rel = e_rel.copy()
                e_rel[:, :b_lo] = e_rel[:, b_lo:b_lo + 1]
            req = _ppm_sigma.on_shell_request(
                e_eval_rel_ev=e_rel, e_dft_rel_ev=e_rel,
                omega_range_ev=plan_l["omega_range_ev"],
                out_of_grid=plan_l["out_of_grid"],
                irr_idx=np.asarray(kplan.irr_idx), n_parent=int(kplan.n_parent))
            if plan_l.get("frequencies_abs_ry") is not None:
                req = _with_frequencies(req, plan_l["frequencies_abs_ry"] - float(efermi_ry))
            built["request"] = req
            return req

        if spm:
            # each Sigma evaluation (the on-shell pair, the grid) is its own capacity phase:
            # the ledger's stage names are unique per ledger, so every call gets a fresh one
            res = _tangential_window_run(
                wfns_t, poles, fresh_tangential_capacity(meta_t, mesh_xy), mesh_xy, plan_l,
                pop_l, ib_l, request_for=request_for if omega_grid is None else None,
                omega_grid_ry=omega_grid, keep_branches=keep_branches, print_fn=quiet,
                particle=part_l)
        else:
            res = _ppm_sigma.compute_sigma_c_ppm_omega_grid(
                wfns_t, poles, meta_t, mesh_xy, ppm_cfg=plan_l["ppm_cfg"],
                sigma_cfg=plan_l["sigma_cfg"], mpa_cfg=plan_l["mpa_cfg"],
                ansatz=plan_l["ansatz"], screening_diagrams=plan_l["screening_diagrams"],
                plan=None, fixed_quadrature_session=plan_l.get("session"),
                request_for=request_for if omega_grid is None else None,
                omega_grid_ry=omega_grid, populations=pop_l, internal=ib_l,
                keep_branches=keep_branches, print_fn=quiet, particle_weights=part_l)
        return res, built.get("request")

    def census():
        from .quadrature_log import sigma_plan
        geometry = sigma_plan()[0] or {}
        return dict(n_windows=int(geometry.get("n_windows", 0)),
                    window_tau_pairs=int(geometry.get("window_tau_pairs", 0)),
                    distinct_tau=int(geometry.get("distinct_tau_count", 0)),
                    windows=[(str(w["name"]), int(w["node_count"]))
                             for b in geometry.get("branches", ()) for w in b["windows"]],
                    held=bool(geometry.get("sc_fixed_quadrature", False)),
                    rebuilds=int(geometry.get("sc_fixed_rebuilds_this_iteration", 0)))

    def head_rows(efermi_ry, enk_l, pop_l, nb_sig):
        return None if head is None else replace(
            head, enk_ry=enk_l[:, :nb_sig], occupations=pop_l[:, :nb_sig],
            efermi_ry=float(efermi_ry))

    from common.collectives import device_put_process_local_cached, gather_to_host
    _blo_dev = device_put_process_local_cached(np.int32(b_lo), NamedSharding(mesh_xy, P()))
    _block4_fn = _window_block_fn(mesh_xy, n_a, 4)
    _block3_fn = _window_block_fn(mesh_xy, n_a, 3)
    block4 = lambda a: _block4_fn(a, _blo_dev)
    block3 = lambda a: _block3_fn(a, _blo_dev)
    first = lambda x: x.point(0) if hasattr(x, "point") else x
    Uh = np.conj(np.swapaxes(U, -1, -2))
    if rho_w is not None:
        out = _window_lines(
            rho_w, pairing, line_carrier=line_carrier, line_sweep=line_sweep, census=census,
            head_rows=head_rows, faces=(psi_nmu, psi_mun), b_lo=b_lo, n_a=n_a, nk=nk,
            enk_t=enk_t, occ=occ, pop=pop, plan=plan, mesh_xy=mesh_xy, block4=block4,
            block3=block3, first=first, static_limit=static_limit,
            static_kernels=lambda wfns_t, meta_t: _ppm_sigma._invalid_static_kernels(
                wfns_t, poles.Wc0_q if static_limit_wc0 is None else static_limit_wc0, True,
                meta_t, mesh_xy, None if spm else poles.q_wedge))
        S = 0.5 * (out["pair"][0] + out["pair"][1])
        out.update(onshell=U @ S @ Uh)
        p(f"  window Sigma_c: bands [{b_lo}, {b_hi}) on the Sigma window "
          f"[0, {out['carrier']['nb_sigma']}), max|Sigma_ii(e_i)| = "
          f"{float(np.max(np.abs(out['diag']))) * RYD_TO_EV:.6f} eV, branches kept, internal "
          f"bands {internal}, full-rho internal line ({pairing} pairing, "
          f"{len(out['sweep']['lines'])} sweeps), {out['sweep']['distinct_tau']} tau in "
          f"{out['sweep']['n_windows']} windows")
        return out
    line = line_carrier((psi_nmu, psi_mun))
    wfns_t, meta_t, slices_t, _ = line
    nb_sig = int(slices_t.nb_sigma)
    res, request = line_sweep(line, pop, None, internal_bands, plan, keep_branches=bool(branches))
    sweep = census()
    hr = head_rows(res.efermi_ry, enk_t, pop, nb_sig)
    # The pole executor returns a band-count cube (count 0: the window's sum); the
    # tangential executor (gw.mpa.sigma) its OnShellSigma directly.
    point = first(res.sigma_c_kij).with_head(hr)
    pair = np.asarray(gather_to_host(block4(point.pair)))
    diag = np.einsum("kii->ki", pair[0])
    S = 0.5 * (pair[0] + pair[1])
    out = dict(pair=pair, diag=diag, onshell=U @ S @ Uh, efermi_ry=float(res.efermi_ry),
               request=request, carrier=dict(slices=slices_t, nb_sigma=nb_sig),
               sweep=sweep, full_rho=None)
    if branches or static_limit:
        table = request.tables_ry[request.slot("pair")]
        hole, particle, head_static = (
            _head_branch_rows(hr, table, win) if hr is not None else
            (np.zeros((nk, n_a)),) * 3)
    if branches:
        from .mpa.sigma import BRANCH_SPACES
        tabs = {space: np.array(gather_to_host(block4(first(res.branches[space]).pair)))
                for space in BRANCH_SPACES}
        idx = np.arange(n_a)
        tabs["val"][:, :, idx, idx] += hole[None]
        tabs["cond"][:, :, idx, idx] += particle[None]
        term = getattr(res.sigma_c_kij, "term", None)
        tabs["static"] = (np.zeros((nk, n_a, n_a), np.complex128) if term is None else
                          np.asarray(gather_to_host(block3(term))))
        out["branch_pair"] = tabs
    if static_limit:
        from .cohsex_sigma import _build_occ_kn
        sigma_sx, _, W_all = _ppm_sigma._invalid_static_kernels(
            wfns_t, poles.Wc0_q if static_limit_wc0 is None else static_limit_wc0, True,
            meta_t, mesh_xy, None if spm else poles.q_wedge)
        state = _population_state(pop if internal_bands is None else
                                  internal_bands.weights(pop), meta_t, pop.shape)
        sx = sigma_sx(wfns_t, _build_occ_kn(meta_t, mesh_xy, state), W_all)
        out["static_limit"] = dict(sx=np.asarray(gather_to_host(block3(sx))), head=head_static)
    if omega_ry is not None:
        grid = np.asarray(omega_ry, np.float64)
        res_w, _ = line_sweep(line, pop, None, internal_bands, plan, omega_grid=grid)
        cube = first(res_w.sigma_c_kij)
        Sw = np.asarray(gather_to_host(block4(cube)))
        hr_w = head_rows(res_w.efermi_ry, enk_t, pop, nb_sig)
        if hr_w is not None:
            hw = replace(hr_w, omega_grid_ry=grid).band_rows(b_lo, b_hi)
            Sw = Sw + np.einsum("wki,ij->wkij", hw, np.eye(n_a))
        out["omega"] = U[None] @ Sw @ Uh[None]
    p(f"  window Sigma_c: bands [{b_lo}, {b_hi}) on the Sigma window [0, {nb_sig}), "
      f"max|Sigma_ii(e_i)| = {float(np.max(np.abs(diag))) * RYD_TO_EV:.6f} eV"
      + (" (control variant: frozen bands omitted from G)" if omit_frozen else "")
      + (", branches kept" if branches else "")
      + ("" if internal is None else f", internal bands {internal}")
      + f", {sweep['distinct_tau']} tau in {sweep['n_windows']} windows")
    return out
