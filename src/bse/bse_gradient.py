"""Slopes of exciton energies in all that the BSE reads from the GW run, for forces on atoms.

The Tamm-Dancoff energy of excitons ``S`` with weights ``p_S`` that sum to one,

    Omega = sum_S p_S <X_S| eps_c - eps_v + w_x V - W(0) |X_S> ,

is an explicit function of the band energies, of the orbitals at the interpolation points and of ``W(0)``.  The
amplitudes need no slope: each ``X_S`` is an eigenvector, so ``Omega`` feels a change of it in second order.  With
the pair amplitude ``T_S(mu, nu; R)``, the electron at point ``mu``, the hole at ``nu`` and ``R`` between their cells,

    <W> = sum_R sum_(mu nu) W_R(mu, nu) |T(mu, nu; R)|^2 ,      <V> = rho^+ V rho ,

:func:`_direct_program` and :func:`_exchange_program` are these two functions, and JAX differentiates them.  The
slope in ``W`` is minus the *pair distribution*: where electron and hole are, relative to each other.  The solver's
own product runs through device callbacks that have no transpose, so :func:`exciton_gradient` checks that the energy
made here is the eigenvalue the solver found.

``exciton_gradient.h5`` goes to :mod:`gw.forces` (deck key ``gw_density_file``), whose backward pass carries the slopes
to all atoms at once.  The other direction, a GW run that writes how W changes, would need one matrix per atom and
direction.  Deck key: ``exciton_weights``.  Theory: docs/theory/exciton-forces.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import prod, sqrt

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from common.log import get_logger
from common.units import RYD_TO_EV

log = get_logger(__name__)

FILE = "exciton_gradient.h5"
#: Largest difference (Ry) between the energy that is differentiated and the solver's.
_ENERGY_ERROR = 1.0e-5
#: Excitons closer than this (Ry) count as one level.
_ONE_LEVEL = 1.0e-4
#: Share of the device budget the pair amplitudes of one exciton may take, with their slopes.
_TILE_SHARE = 0.15

_X = P("x", "y", None)                                              # (c, v, k)
_AT_X, _AT_Y = P(None, None, None, "x"), P(None, None, None, "y")   # orbitals (k, n, s, point), all bands
_C_AT_Y, _V_AT_X = P(None, "x", None, "y"), P(None, "y", None, "x")  # the same, bands split as well
_FACE, _PAIRS = P("x", "y"), P(None, "x", "y")                      # (point, point), and with R


def _compiled(mesh, local, in_specs, out_specs, **options):
    return jax.jit(shard_map(local, mesh=mesh, in_specs=in_specs, out_specs=out_specs, check_vma=False), **options)


def _all(x, name: str, axis: int):
    return lax.all_gather(x, name, axis=axis, tiled=True)


@lru_cache(maxsize=4)
def _direct_program(mesh, kgrid: tuple, rows: int):
    """``-p <W>`` of one exciton: ``(energy, d/dpsi_c, d/dpsi_v, total + d/dW_R)``, ``rows`` points ``mu`` at a time."""
    from ffi.fft import make_local_kfft_klead
    from lxkit import ordered_psum
    nk = prod(kgrid)
    inv_sqrt_nk = 1.0 / sqrt(nk)
    transform = make_local_kfft_klead(mesh, kgrid, kind="ifftn", norm="ortho")

    def local(p, x, psi_c, psi_v, w_r, total_w):
        x = _all(_all(x, "x", 0), "y", 1)
        psi_v_conj = jnp.conj(psi_v)
        alpha = -p * inv_sqrt_nk
        n, n_nu = w_r.shape[:2]

        def tile(total, start):                                     # the last one starts early, repeats left out
            first = jnp.minimum(start, n - rows)
            new = first + jnp.arange(rows) >= start
            c = lax.dynamic_slice_in_dim(psi_c, first, rows, axis=3) * new
            w = jnp.moveaxis(
                lax.dynamic_slice_in_dim(w_r, first, rows, axis=0).reshape(rows, n_nu, nk), -1, 0,
            ).real                                                  # real: W_(-q) = W_q^*
            u = jnp.einsum("kcsm,cvk->kvsm", c, x)
            t = transform(jnp.einsum("kvsm,kvtn->ksmtn", u, psi_v_conj))
            g_w = alpha * jnp.sum(t.real**2 + t.imag**2, axis=(1, 3))
            e = jnp.sum(w * g_w)
            # Analytical Wirtinger backward (dE = Re sum g dz; symmetric ifftn has transform^T == transform).
            g_a = transform(((2.0 * alpha) * w)[:, None, :, None, :] * jnp.conj(t))
            g_u = jnp.einsum("ksmtn,kvtn->kvsm", g_a, psi_v_conj)
            g_c = jnp.einsum("kvsm,cvk->kcsm", g_u, x)
            g_v = jnp.conj(jnp.einsum("ksmtn,kvsm->kvtn", g_a, u))

            def add(a, b, axis):
                old = lax.dynamic_slice_in_dim(a, first, rows, axis=axis)
                return lax.dynamic_update_slice_in_dim(a, old + b, first, axis=axis)
            return (total[0] + e, add(total[1], g_c * new, 3), total[2] + g_v, add(total[3], g_w, 1)), None
        start = jnp.zeros((), dtype=jnp.float64), jnp.zeros_like(psi_c), jnp.zeros_like(psi_v), total_w
        (e, g_c, g_v, g_w), _ = lax.scan(tile, start, jnp.arange(0, n, rows), unroll=1)
        return ordered_psum(e, ("x", "y")), ordered_psum(g_c, "y"), ordered_psum(g_v, "x"), g_w
    return _compiled(mesh, local, (P(), _X, _AT_X, _AT_Y, P("x", "y", None, None, None), _PAIRS),
                     (P(), _AT_X, _AT_Y, _PAIRS), donate_argnums=(5,))


@lru_cache(maxsize=2)
def _exchange_program(mesh):
    """``p <V>`` of one exciton: ``(energy, d/dpsi_c, d/dpsi_v)``.

    ``rho(mu) = sum psi_c psi_v^* X`` is made twice, split along either axis of the mesh, each time with the
    orbitals as the direct term leaves their slopes.
    """
    from lxkit import ordered_psum

    def local(p, x, psi_c, psi_v, psi_c_y, psi_v_x, v):
        by_c, by_v = _all(x, "x", 0), _all(x, "y", 1)
        part_x, back_c = jax.vjp(lambda c: jnp.einsum(
            "kcsm,cvk,kvsm->m", c, by_c, jnp.conj(psi_v_x)), psi_c)
        part_y, back_v = jax.vjp(lambda u: jnp.einsum(
            "kcsn,cvk,kvsn->n", psi_c_y, by_v, jnp.conj(u)), psi_v)
        rho_x, rho_y = ordered_psum(part_x, "y"), ordered_psum(part_y, "x")
        u_x = ordered_psum(v @ rho_y, "y")
        u_y = ordered_psum(jnp.conj(v).T @ rho_x, "x")
        energy = p * ordered_psum(jnp.vdot(rho_x, u_x).real, "x")
        # V is Hermitian: d(rho^+ V rho) = 2 Re (V rho)^* . d rho
        return (energy, ordered_psum(back_c(2.0 * p * jnp.conj(u_x))[0], "y"),
                ordered_psum(back_v(2.0 * p * jnp.conj(u_y))[0], "x"))
    return _compiled(mesh, local, (P(), _X, _AT_X, _AT_Y, _C_AT_Y, _V_AT_X, _FACE), (P(), _AT_X, _AT_Y))


@lru_cache(maxsize=2)
def _w_r_imag_check_program(mesh):
    """Return ``(max|Im(W_R)|, max|W_R|)`` across all ranks on ``P('x', 'y', None, None, None)``."""
    def local(w_r):
        max_im = jnp.max(jnp.abs(jnp.imag(w_r))) if jnp.iscomplexobj(w_r) else jnp.zeros((), dtype=jnp.float64)
        max_abs = jnp.max(jnp.abs(w_r))
        return lax.pmax(jnp.stack([max_im, max_abs]), ("x", "y"))

    return _compiled(mesh, local, (P("x", "y", None, None, None),), P())


def _to_host_f64(x) -> np.ndarray:
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(x) if isinstance(x, jax.Array) else x, dtype=np.float64)


def _check_insulator_occupations(data: dict) -> None:
    """Require integer insulator occupations ``f_v == 1, f_c == 0`` when occupation data is present."""
    n_v = int(data.get("n_val", 0))
    n_c = int(data.get("n_cond", 0))
    fv = data.get("f_v", data.get("occ_v"))
    fc = data.get("f_c", data.get("occ_c"))
    if fv is None and fc is None and data.get("occ") is not None:
        occ_all = _to_host_f64(data["occ"])
        if occ_all.ndim >= 2:
            n_occ_d = data.get("n_occ")
            if n_occ_d is not None and int(n_occ_d) >= n_v and occ_all.shape[-1] >= int(n_occ_d) + n_c:
                no = int(n_occ_d)
                fv = occ_all[..., no - n_v:no]
                fc = occ_all[..., no:no + n_c]
            elif occ_all.shape[-1] >= n_v + n_c and n_v > 0 and n_c > 0:
                fv = occ_all[..., :n_v]
                fc = occ_all[..., n_v:n_v + n_c]
    val_err = 0.0
    cond_err = 0.0
    if fv is not None:
        fv_arr = _to_host_f64(fv)
        if n_v > 0 and fv_arr.ndim >= 2:
            fv_arr = fv_arr[..., :n_v]
        if fv_arr.size:
            val_err = float(np.max(np.abs(fv_arr - 1.0))) if np.all(np.isfinite(fv_arr)) else np.inf
    if fc is not None:
        fc_arr = _to_host_f64(fc)
        if n_c > 0 and fc_arr.ndim >= 2:
            fc_arr = fc_arr[..., :n_c]
        if fc_arr.size:
            cond_err = float(np.max(np.abs(fc_arr))) if np.all(np.isfinite(fc_arr)) else np.inf
    if val_err > 1.0e-6 or cond_err > 1.0e-6:
        raise ValueError(
            f"GATE exciton_gradient_occupations: got: non-integer occupations "
            f"(max|f_v - 1| = {val_err:.3e}, max|f_c| = {cond_err:.3e}); "
            "want: integer insulator occupations (f_v == 1, f_c == 0 within 1e-6); "
            "why: TDA exciton gradients require a gapped insulator with integer band occupations; "
            "fix: run on an insulating WFN without fractional smearing or drop exciton_weights."
        )


def _refuse(data, tda: bool, include_w: bool) -> None:
    why = None
    if not tda or not include_w:
        why = ("full_bse or local_fields", "the Tamm-Dancoff problem with W", "only its energy is written here")
    elif data["densified"]:
        why = ("kgrid_fine", "the k grid of the GW run", "slopes on interpolated orbitals have no way back yet")
    else:
        kshift = data.get("k_shift")
        if kshift is None:
            kshift = data.get("kshift")
        if kshift is not None:
            kshift_arr = np.asarray(kshift, dtype=float).ravel()
            if kshift_arr.size and np.any(np.abs(kshift_arr) > 1.0e-12):
                why = (
                    f"shifted k-grid kshift={tuple(float(v) for v in kshift_arr)}",
                    "an unshifted Gamma-centered k-grid (0, 0, 0)",
                    "exciton_gradient.h5 and forces require an unshifted k-grid containing Gamma",
                    "use an unshifted k-grid or drop exciton_weights.",
                )
    if why:
        fix = why[3] if len(why) > 3 else "drop one of the two keys."
        raise ValueError(f"GATE exciton_gradient: got: exciton_weights with {why[0]}; want: {why[1]}; why: {why[2]}; "
                         f"fix: {fix}")
    q0_head = data.get("q0_head")
    if q0_head != "diagonal":
        raise ValueError(
            f"GATE exciton_gradient_q0_head: got: q0_head = {q0_head!r}; want: 'diagonal'; "
            "why: exciton_gradient differentiates W_R without a rank-1 q = 0 head baked into W so the "
            "diagonal q = 0 head cancels identically against the GW carrier head; "
            "fix: load BSE data with q0_head='diagonal'."
        )
    nspin = data.get("nspin")
    if nspin is None and data.get("wfn") is not None:
        nspin = getattr(data["wfn"], "nspin", None)
    if nspin is not None and int(nspin) != 1:
        raise ValueError(
            f"GATE exciton_gradient_spin: got: nspin = {int(nspin)}; want: nspin == 1; "
            "why: exciton gradients and GW forces assume a single spin channel (spin-unpolarized or "
            "non-magnetic spinor); fix: use an nspin = 1 WFN or drop exciton_weights."
        )
    trs_holds = data.get("trs_holds")
    if trs_holds is None and data.get("wfn") is not None:
        trs_holds = getattr(data["wfn"], "trs_holds", None)
    if trs_holds is None and data.get("sym") is not None:
        trs_holds = getattr(data["sym"], "trs_allowed", None)
    if trs_holds is False:
        raise ValueError(
            "GATE exciton_gradient_trs: got: trs_holds = False (broken time-reversal symmetry); "
            "want: trs_holds = True; why: exciton_gradient assumes real-space W_R(mu, nu) is real "
            "(W_{-q} = W_q^*) and matches GW forces' time-reversal-symmetric contract; "
            "fix: use a time-reversal-symmetric calculation or drop exciton_weights."
        )
    _check_insulator_occupations(data)


def exciton_gradient(data: dict, mesh, amplitudes, energies, weights, *, tda=True, include_w=True) -> dict:
    """The slopes of ``sum_S p_S Omega_S``; ``data`` as loaded, with ``W_R``.

    ``amplitudes`` ``(S, 1, c, v, k)``, ``energies`` (Ry) and ``weights`` of the lowest states.  Returns, with bands of
    the window counted from its lowest,

    * ``density_matrix`` ``(k, m, n)``: ``dOmega = sum P[m, n] <n|dH|m>`` for the one-particle part;
    * ``psi_c``, ``psi_v`` ``(k, band, s, point)``: ``dOmega = 2 Re sum conj(d psi) slope``;
    * ``pairs`` ``(R, mu, nu)``: ``dOmega = - sum_R sum_q e^(2 pi i q R) dW_q(mu, nu) pairs_R(mu, nu)``;
    * ``exchange``, ``direct`` (Ry), and ``virial`` ``(k, band)``: ``Re <psi_n|slope_n>``, which only the same
      orbitals reproduce.
    """
    from common.collectives import gather_to_host
    from common.gpu_utils import device_budget_bytes
    from .bse_head import head_shifted_eps_c
    from .bse_preconditioner import exchange_spin_weight
    _refuse(data, tda, include_w)
    kgrid = tuple(int(data[f"nk{a}"]) for a in "xyz")
    nk, p = prod(kgrid), np.asarray(weights, float)
    if not p.any() or (p < 0.0).any() or len(p) > len(energies):
        raise ValueError(
            f"GATE exciton_weights: got: {len(p)} weights {p.tolist()} for {len(energies)} solved states; want: "
            "one per state from the lowest up, none negative, one positive; why: they are the probabilities of the "
            "excitons; fix: raise number_eigenvalues or shorten the list.")
    p, energies = p / p.sum(), np.asarray(energies, float)
    split = (np.diff(energies) < _ONE_LEVEL) & (np.abs(np.diff(np.pad(p, (0, len(energies) - len(p))))) > 1.0e-6)
    if split.any():
        bad_states = (np.flatnonzero(split) + 1).tolist()
        raise ValueError(
            f"GATE exciton_weights_degeneracy: got: unequal weights across degenerate exciton states "
            f"{bad_states} (splitting < {_ONE_LEVEL:.1e} Ry); want: equal weights on every member of a "
            "degenerate exciton level; why: individual eigenvectors inside a degenerate exciton manifold are "
            "gauge-dependent, so only the gradient of the equal-weight multiplet trace is well-defined; "
            "fix: give every state in the degenerate level the same weight in exciton_weights.")
    max_weighted = int(np.flatnonzero(p > 0.0).max())
    if max_weighted == len(energies) - 1:
        log.warning(
            f"exciton_weights: highest weighted exciton (state {max_weighted + 1}) is the last solved "
            f"state ({len(energies)}); cannot verify that state {max_weighted + 1} is not degenerate with "
            f"state {max_weighted + 2}. Consider raising number_eigenvalues by at least 1.")
    psi_c, psi_v, w_r = data["psi_c_X"], data["psi_v_Y"], data["W_R"]
    if jnp.iscomplexobj(w_r):
        max_im, max_abs = (float(v) for v in np.asarray(gather_to_host(_w_r_imag_check_program(mesh)(w_r))))
        if not (np.isfinite(max_im) and np.isfinite(max_abs)) or max_im > 1.0e-8 * max(max_abs, 1.0e-30):
            raise ValueError(
                f"GATE exciton_gradient_complex_w: got: max|Im(W_R)| = {max_im:.3e} "
                f"(max|W_R| = {max_abs:.3e}, ratio = {max_im / max(max_abs, 1.0e-30):.3e} > 1.0e-08); "
                "want: real-valued W_R(mu, nu) (W_{-q} = W_q^*); "
                "why: exciton_gradient takes W_R.real and writes real float64 pair_distribution; "
                "fix: ensure time-reversal-symmetric / charge-reciprocal static W(0) with W_{-q} = W_q^*.")
    n_s, n_mu, n_nu = psi_c.shape[2], psi_c.shape[3] // mesh.shape["x"], psi_v.shape[3] // mesh.shape["y"]
    room = _TILE_SHARE * float(device_budget_bytes()) / (16.0 * 5 * nk * n_s**2 * n_nu)
    spin = exchange_spin_weight(n_s, data["exchange_channel"]) / nk
    direct = _direct_program(mesh, kgrid, max(1, min(n_mu, int(room))))
    exchange = _exchange_program(mesh) if spin != 0.0 else None
    pairs = jnp.zeros((nk, psi_c.shape[3], psi_v.shape[3]), dtype=jnp.float64, device=NamedSharding(mesh, _PAIRS))
    n_v, n_c = int(data["n_val"]), int(data["n_cond"])
    rep = NamedSharding(mesh, P())
    dm_cc = jnp.zeros((nk, int(amplitudes.shape[2]), int(amplitudes.shape[2])), dtype=jnp.complex128, device=rep)
    dm_vv = jnp.zeros((nk, int(amplitudes.shape[3]), int(amplitudes.shape[3])), dtype=jnp.complex128, device=rep)
    dm_accum = _dm_accum_program(mesh)
    n_c_i, n_v_i = np.int32(n_c), np.int32(n_v)
    slopes, parts = [jnp.zeros_like(a) for a in (psi_c, psi_v)], np.zeros(2)
    for s in np.flatnonzero(p):
        x = amplitudes[s, 0]
        dm_cc, dm_vv = dm_accum(dm_cc, dm_vv, p[s], x, n_c_i, n_v_i)
        e_w, *of_w, pairs = direct(p[s], x, psi_c, psi_v, w_r, pairs)
        if spin != 0.0:
            e_v, *of_v = exchange(p[s] * spin, x, psi_c, psi_v, data["psi_c_Y_cX"], data["psi_v_X_vY"], data["V_q0"])
            slopes = [a + b + c for a, b, c in zip(slopes, of_w, of_v)]
            parts += [float(gather_to_host(e_v)), float(gather_to_host(e_w))]
        else:
            slopes = [a + b for a, b in zip(slopes, of_w)]
            parts[1] += float(gather_to_host(e_w))
    # Omega = sum P[m, n] h[n, m]: electrons, and holes with the other sign.
    dm_cc_h, dm_vv_h = (np.asarray(gather_to_host(a)) for a in (dm_cc, dm_vv))
    dm = np.zeros((nk, n_v + n_c, n_v + n_c), dtype=np.complex128)
    dm[:, n_v:, n_v:] = dm_cc_h[:, :n_c, :n_c]
    dm[:, :n_v, :n_v] = dm_vv_h[:, :n_v, :n_v]
    # JAX: dE = Re sum g d psi. Keep psi_c/psi_v sharded on device (never gather O(n_k * nb * n_mu) to host).
    half_c, half_v = (0.5 * jnp.conj(g) for g in slopes)
    on_c = np.asarray(gather_to_host(_virial_program(mesh, "x")(psi_c, half_c)))
    on_v = np.asarray(gather_to_host(_virial_program(mesh, "y")(psi_v, half_v)))
    out = dict(
        density_matrix=dm, psi_c=half_c[:, :n_c], psi_v=half_v[:, :n_v], kgrid=kgrid, weights=p,
        pairs=pairs * (-1.0 / sqrt(nk)), exchange=float(parts[0]), direct=float(parts[1]),
        virial=np.concatenate([on_v[:, :n_v], on_c[:, :n_c]], axis=1),
        omega=float(p @ energies[:len(p)]))
    eps = np.concatenate([np.asarray(gather_to_host(e))[:, :n] for e, n in (
        (data["eps_v"], n_v), (head_shifted_eps_c(data["eps_c"], data), n_c))], axis=1)
    out["bands"] = float(np.einsum("knn,kn->", dm, eps).real)
    error = out["bands"] + out["exchange"] + out["direct"] - out["omega"]
    if not abs(error) < _ENERGY_ERROR:
        raise ValueError(
            f"GATE exciton_gradient_energy: got: {out['omega']:.8f} Ry from the solver and {error:+.1e} Ry more from "
            f"the function that is differentiated; want: {_ENERGY_ERROR:.0e}; why: the slopes would belong to another "
            "energy; fix: a tighter davidson_tol_mev, else a defect, please report it.")
    log.info(f"  exciton gradient: Omega {out['omega'] * RYD_TO_EV:.5f} eV = bands {out['bands'] * RYD_TO_EV:.5f} + "
             f"exchange {out['exchange'] * RYD_TO_EV:.5f} + direct {out['direct'] * RYD_TO_EV:.5f}")
    return out


@lru_cache(maxsize=2)
def _dm_accum_program(mesh):
    """Stream one exciton ``x (c, v, k)`` into device ``(dm_cc (k, c, c), dm_vv (k, v, v))``."""
    from lxkit import ordered_psum

    def local(dm_cc, dm_vv, weight, x, n_c, n_v):
        c_loc, v_loc = int(x.shape[0]), int(x.shape[1])
        c_live = (lax.axis_index("x") * c_loc + jnp.arange(c_loc, dtype=jnp.int32)) < n_c
        v_live = (lax.axis_index("y") * v_loc + jnp.arange(v_loc, dtype=jnp.int32)) < n_v
        x_live = jnp.where(c_live[:, None, None] & v_live[None, :, None], x, 0.0)
        by_c, by_v = _all(x_live, "x", 0), _all(x_live, "y", 1)
        d_cc = ordered_psum(weight * jnp.einsum("cvk,dvk->kcd", by_c, jnp.conj(by_c)), "y").astype(jnp.complex128)
        d_vv = ordered_psum(-weight * jnp.einsum("cvk,cuk->kvu", jnp.conj(by_v), by_v), "x").astype(jnp.complex128)
        return dm_cc + d_cc, dm_vv + d_vv

    return _compiled(mesh, local, (P(), P(), P(), _X, P(), P()), (P(), P()), donate_argnums=(0, 1))


@lru_cache(maxsize=2)
def _virial_program(mesh, axis: str):
    """``Re <psi_n|slope_n>`` ``(k, band)`` reduced deterministically along sharded axis ``axis``."""
    from lxkit import ordered_psum
    spec = P(None, None, None, axis)

    def local(psi, slope):
        return ordered_psum(jnp.sum(jnp.conj(psi) * slope, axis=(2, 3)).real, axis)

    return _compiled(mesh, local, (spec, spec), P())


def read_between(path: str, n_k: int) -> np.ndarray | None:
    """``H_QP`` (Ry) ``(n_k, n, n)`` between filled and empty bands, if ``path`` has diagonalized the two apart."""
    from file_io.commit_state import open_h5_settled
    with open_h5_settled(path, "r") as f:
        if "qp_rotations/between" not in f:
            return None
        found = np.asarray(f["qp_rotations/between"][()], np.complex128)
    if len(found) != n_k:
        raise ValueError(f"GATE qp_rotations_between: got: {len(found)} k points in {path}; want: {n_k}, the whole grid; why: "
                         "the part between filled and empty bands is not unfolded; fix: a GW run without symmetry.")
    return found


def write_exciton_gradient(path: str, found: dict, data: dict, mesh, *, n_occ: int) -> str:
    """``exciton_gradient.h5``; ``pair_distribution`` and ``psi_slope`` are written collectively via ``SlabIO``."""
    from common.collectives import collective_atomic_file_transaction
    from file_io.commit_state import assert_committed, open_h5_settled
    from file_io.slab_io import SlabIO
    from .bse_window import _generate_kpts_grid
    n_v, n_mu, dm = int(data["n_val"]), int(data["n_rmu"]), found["density_matrix"]
    psi_v, psi_c = found["psi_v"], found["psi_c"]
    nk = int(prod(found["kgrid"]))
    n_c = int(psi_c.shape[1])
    n_s = int(psi_v.shape[2])
    first, shape = n_occ - n_v, (nk, n_mu, n_mu)
    slope_shape = (nk, n_v + n_c, n_s, n_mu)
    density = np.zeros((nk, first + dm.shape[1]))                    # weights of the lowest bands
    density[:, first:] = np.einsum("knn->kn", dm).real
    turned = {}
    if data.get("qp_rotation") is not None:                          # the window holds quasiparticle states
        from file_io.commit_state import rank0_read_payload
        from file_io.restart_bundle import read_qp_rotations_artifact
        rot_path = data["qp_rotation"]["path"]

        def _read_rot():
            made = read_qp_rotations_artifact(rot_path)
            u_loc = made["U_mnk"]
            e_loc = np.asarray(made["E_qp_nk_rydberg"], float)
            between_loc = read_between(rot_path, len(u_loc))
            return u_loc, e_loc, between_loc

        u, rot_energy, between = rank0_read_payload(
            rot_path, stage="bse.exciton_gradient.qp_rotations", read=_read_rot, mesh=mesh,
        )
        lo = int(data["qp_rotation"]["band_range"][0])
        rel_first = first - lo
        if not (0 <= rel_first and rel_first + dm.shape[1] <= u.shape[2]):
            raise ValueError(
                f"GATE exciton_gradient_qp_rotation: got: BSE window [{first}, {first + dm.shape[1]}) outside "
                f"qp_rotations band range [{lo}, {lo + u.shape[2]}); want: BSE window contained in qp_rotations; "
                "why: negative or out-of-bounds slicing into U_mnk silently maps wrong states; "
                "fix: align qp_rotations_file band window to cover the BSE nval/ncond window."
            )
        turned = dict(rotation=u, rotation_energy=rot_energy)
        if between is not None:
            turned["rotation_between"] = between
        own, density = u[:, :, rel_first:rel_first + dm.shape[1]], np.zeros((shape[0], lo + u.shape[1]))
        density[:, lo:] = np.einsum("kim,kmn,kin->ki", own, dm, own.conj()).real
    small = dict(density=density, density_matrix=dm, virial=found["virial"], exciton_weights=found["weights"], **turned,
                 kpts=_generate_kpts_grid(*found["kgrid"], (0.0, 0.0, 0.0)))
    numbers = {k: found[k] for k in ("omega", "bands", "exchange", "direct")} | dict(
        units="Ry", first_band=first, kgrid=np.asarray(found["kgrid"]), **({"rotation_first": lo} if turned else {}))
    expected_bytes = 8 * prod(shape) + 16 * prod(slope_shape)

    def write(staging):
        with SlabIO(staging, mode="w", mesh=mesh, expected_bytes=expected_bytes) as io:
            io.create_dataset("pair_distribution", shape=shape, dtype=np.float64, attrs=numbers)
            io.write_slab("pair_distribution", found["pairs"], offset=(0, 0, 0))
            io.create_dataset("psi_slope", shape=slope_shape, dtype=np.complex128, attrs={"storage": "slab"})
            io.write_slab("psi_slope", psi_v, offset=(0, 0, 0, 0), valid_shape=(nk, n_v, n_s, n_mu))
            io.write_slab("psi_slope", psi_c, offset=(0, n_v, 0, 0), valid_shape=(nk, n_c, n_s, n_mu))
            for name, value in small.items():
                io.write_attr(name, value)

    def validate(staging):
        with open_h5_settled(staging, "r") as f:
            assert_committed(f, path=staging)
    collective_atomic_file_transaction(path, stage="bse.exciton_gradient", write=write, validate_file=validate)
    return path


@dataclass(frozen=True)
class ExcitonGradient:
    """Contents of ``exciton_gradient.h5`` (energies in Ry, bands counting from ``first``)."""

    path: str
    first: int
    omega: float
    bands: float
    exchange: float
    direct: float
    kgrid: tuple[int, int, int]
    kpts: np.ndarray                 # (n_k, 3) fractional
    density_matrix: np.ndarray       # (n_k, n, n)
    psi_slope: np.ndarray | None     # (n_k, n, nspinor, n_mu), or None when deferred (load_slope=False)
    virial: np.ndarray               # (n_k, n)
    k_order: np.ndarray | None = None
    psi_slope_shape: tuple[int, int, int, int] | None = None
    psi_slope_is_dataset: bool = True
    #: With ``qp_rotations_file`` the bands of the window are quasiparticle states: ``<band|state>``, energies, first band.
    rotation: np.ndarray | None = None
    rotation_energy: np.ndarray | None = None
    rotation_first: int = 0
    #: ``H_QP`` between filled and empty bands, where the states come from either kind alone.
    rotation_between: np.ndarray | None = None
    exciton_weights: np.ndarray | None = None

    @property
    def stop(self) -> int:
        return self.first + self.density_matrix.shape[1]


def read_psi_slope_slab(
    path: str,
    mesh,
    *,
    partition_spec=P(None, None, None, ("x", "y")),
    shape=None,
    offset=None,
    valid_shape=None,
):
    """Collectively read distributed ``psi_slope`` ``(n_k, n_b, nspinor, n_mu)`` via ``SlabIO``."""
    from file_io.slab_io import SlabIO

    with SlabIO(path, mode="r", mesh=mesh) as io:
        return io.read_slab(
            "psi_slope",
            shape=shape,
            dtype=np.complex128,
            offset=offset,
            valid_shape=valid_shape,
            mesh=mesh,
            partition_spec=partition_spec,
        )


def read_exciton_gradient(
    path: str, *, k_crys=None, mesh=None, load_slope: bool = True,
) -> ExcitonGradient | None:
    """Read ``exciton_gradient.h5`` (or return None if ``path`` holds weights only).

    Supports both distributed ``SlabIO`` dataset storage and legacy attr storage for
    ``psi_slope`` without ever broadcasting ``psi_slope`` over the KV coordination store.
    Pass ``load_slope=False`` to defer ``psi_slope`` for distributed ``SlabIO`` reads.
    If ``k_crys`` is given, reorders the k axis of ``kpts``, ``density_matrix``,
    ``psi_slope``, and ``virial`` to match ``k_crys`` modulo reciprocal lattice vectors.
    """
    from common.collectives import gather_to_host
    from common.kpoint_utils import match_kpoints_periodic
    from file_io.commit_state import open_h5_settled, rank0_read_payload

    def _read():
        with open_h5_settled(path, "r") as f:
            if "pair_distribution" not in f:
                return None
            of = f["pair_distribution"].attrs
            numbers = {k: float(of[k]) for k in ("omega", "bands", "exchange", "direct")}
            first_b = int(of["first_band"])
            kgrid_t = tuple(int(n) for n in of["kgrid"])
            kpts_h, dm_h, vir_h = (np.asarray(f[k][()]) for k in ("kpts", "density_matrix", "virial"))
            if "psi_slope" in f:
                slope_ds = f["psi_slope"]
                slope_shape = tuple(int(s) for s in slope_ds.shape)
                slope_is_dataset = True
                # Only read dataset inline on single-process / mesh=None; distributed runs use SlabIO.
                slope_h = np.asarray(slope_ds[()]) if (load_slope and mesh is None) else None
            elif "psi_slope" in f.attrs or "psi_slope" in of:
                raw_attr = np.asarray(f.attrs["psi_slope"] if "psi_slope" in f.attrs else of["psi_slope"])
                slope_shape = tuple(int(s) for s in raw_attr.shape)
                slope_is_dataset = False
                slope_h = raw_attr
            else:
                raise KeyError(f"exciton_gradient.h5 at {path!r} is missing 'psi_slope'")
            turned = (np.asarray(f["rotation"][()]), np.asarray(f["rotation_energy"][()]),
                      int(of["rotation_first"]), np.asarray(f["rotation_between"][()]) if "rotation_between" in f else None
                      ) if "rotation" in f else None
            ew_h = (
                np.asarray(f["exciton_weights"][()], dtype=np.float64)
                if "exciton_weights" in f
                else (
                    np.asarray(f.attrs["exciton_weights"], dtype=np.float64)
                    if "exciton_weights" in f.attrs
                    else None
                )
            )
            return numbers, first_b, kgrid_t, kpts_h, dm_h, vir_h, slope_h, slope_shape, slope_is_dataset, turned, ew_h

    found = (_read() if mesh is None
             else rank0_read_payload(path, stage="bse.exciton_gradient.read", read=_read, mesh=mesh))
    if found is None:
        return None
    numbers, first, kgrid, k, p, virial, slope, slope_shape, slope_is_dataset, turned, ew_h = found
    k_order = None
    if k_crys is not None:
        try:
            at, _ = match_kpoints_periodic(k_crys, k, sign=-1, tol=1.0e-6, require_bijection=True)
        except ValueError as exc:
            raise ValueError(
                f"GATE exciton_gradient_kpts: {exc} for {path}; want exact bijection (< 1e-6); "
                "fix: match WFN k-grid to the BSE run that produced exciton_gradient.h5."
            ) from exc
        k_order = at
        k, p, virial = k[at], p[at], virial[at]
        if turned is not None:
            turned = turned[0][at], turned[1][at], turned[2], None if turned[3] is None else turned[3][at]
        if slope is not None:
            slope = slope[at]
    if load_slope and slope is None and slope_is_dataset:
        if mesh is not None:
            from common.host_spill import safe_delete
            n_mu = int(slope_shape[3])
            slab = read_psi_slope_slab(path, mesh, partition_spec=P(None, None, None, ("x", "y")))
            try:
                slope = np.asarray(gather_to_host(slab))[..., :n_mu]
            finally:
                safe_delete(slab)
        else:
            with open_h5_settled(path, "r") as f:
                slope = np.asarray(f["psi_slope"][()])
        if k_order is not None:
            slope = slope[k_order]
    return ExcitonGradient(
        path=path, first=first, **numbers, kgrid=kgrid,
        kpts=k, density_matrix=p, psi_slope=slope, virial=virial,
        k_order=k_order, psi_slope_shape=slope_shape, psi_slope_is_dataset=slope_is_dataset,
        exciton_weights=ew_h,
        **({} if turned is None else dict(zip(("rotation", "rotation_energy", "rotation_first", "rotation_between"), turned))),
    )


def read_pair_distribution(path: str, kgrid: tuple[int, int, int], basis, mesh, *, partition_spec):
    """Read distributed ``pair_distribution`` ``(N_R, n_can, n_can)`` from ``exciton_gradient.h5``."""
    from file_io.slab_io import SlabIO

    n_r, n = int(prod(kgrid)), int(basis.n_canonical)
    with SlabIO(path, mode="r", mesh=mesh) as io:
        return io.read_slab(
            "pair_distribution", shape=(n_r, n, n), dtype=np.float64,
            mesh=mesh, partition_spec=partition_spec,
            offset=(0, 0, 0), valid_shape=(n_r, int(basis.n_logical), int(basis.n_logical)),
        )
