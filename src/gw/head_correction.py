"""The q=0, G=G'=0 (Gamma-cell) head of the Coulomb / photon interaction; see docs/theory/bispinor-gw.md#head."""

from __future__ import annotations

import functools
from dataclasses import dataclass, field, replace
import enum
import os

import numpy as np
import jax
from lxkit import ordered_psum
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.collectives import device_put_process_local, gather_to_host
from common.log import get_logger

log = get_logger(__name__)

from jax import shard_map
from common.units import RYD_TO_EV


def _analytic_q0_sphere(params) -> bool:
    """One compatibility-preserving resolver for the q=0 v estimator."""
    return bool(params.get("head_minibz_average", False))


class HeadResponseKind(str, enum.Enum):
    """Reduction state of the response that produced a scalar head; see docs/theory/bispinor-gw.md#head."""

    DIRECT_IRREDUCIBLE = "direct_irreducible"
    FULL_LOCAL_FIELDS = "full_local_fields"
    MICRO_REDUCIBLE = "micro_reducible"
    OVERRIDE = "override"
    OFF = "off"


@dataclass(frozen=True)
class HeadSample:
    """Resolved q=0 Coulomb head sample at one frequency."""

    vc0: complex
    wcoul0: complex
    source: str
    omega: complex
    #: The Cartesian q²-coefficient tensor ``S(ω)`` that PRODUCED ``wcoul0``,
    #: when there was one — ``(3, 3)`` complex, the convention of
    #: ``docs/theory/s-tensor-convention.md``.  ``None`` on the ``epshead``
    #: branch, which has no tensor (it fits an isotropic γ instead).
    #:
    #: Carried because ``wcoul0`` alone is the cell average on ONE grid, and
    #: the coarse→fine W densifier (``gw.head_densify``) needs the INTEGRAND
    #: to re-attach the head per fine q.  Persisted to the restart by
    #: ``file_io.write_head_scalars_to_h5`` so the BSE need not rebuild it.
    S_cart: np.ndarray | None = None
    response_kind: HeadResponseKind = HeadResponseKind.DIRECT_IRREDUCIBLE
    sys_dim: int | None = field(default=None, compare=False)
    #: Optional generalized-Drude ``wcoul0`` on imaginary-axis moment-rule nodes
    #: when ``metal_head_model = "lindhard"`` so :func:`gw.qsgw_head.head_moment_m1`
    #: integrates the finite Drude moment rather than the log-divergent Landau
    #: equator cusp (``docs/theory/metal-q0-head.md`` §3–4).
    moment_wcoul0: complex | None = field(default=None, compare=False)


@dataclass(frozen=True)
class HeadGNParams:
    """Fitted GN/HL parameters for the scalar Coulomb head."""

    omega_h_sq: float
    omega_h: float
    B_h: float
    R_h: float
    wc_head_0: float
    wc_head_iwp: float
    vc0: float
    omega_p: float
    #: Optional multi-pole spectrum ``(poles_ry, residues_ry)`` (real positive
    #: poles in Ry and real positive residues in Ry·bohr³) produced by the exact
    #: 2D slab HL-PPM Wigner–Seitz mini-BZ integral so the 2D √q plasmon
    #: dispersion across the mini-BZ is integrated accurately (BGW 2D NNS parity).
    #: ``None`` on 3D HL-PPM, GN-PPM, and fixed-omega overrides (uses single pole
    #: ``(omega_h, R_h)``).
    poles_ry: tuple[float, ...] | None = None
    residues_ry: tuple[float, ...] | None = None


@dataclass(frozen=True)
class StaticHeadTerms:
    """Exact static q=0 head terms for bare X / SX / COHSEX; see docs/theory/four-current-head-corrections.md#static-head."""

    sigma_x_diag: jnp.ndarray
    sigma_sx_diag: jnp.ndarray
    sigma_sx_minus_x_diag: jnp.ndarray
    sigma_coh_diag: jnp.ndarray
    vc0: complex
    wcoul0: complex
    wc_head_0: complex
    source: str


_STATIC_GAUGE_WARD_RESIDUAL_MAX = 1.0e-8
_STATIC_GAUGE_HERMITICITY_RESIDUAL_MAX = 1.0e-10


def static_hall_linear_response(sigma_H) -> jax.Array:
    """Return the unique static Hall-only linear CT/TC tensor; see docs/theory/bispinor-gw.md#hall."""
    sigma_raw = np.asarray(sigma_H)
    if sigma_raw.shape != (3,):
        raise ValueError(
            f"sigma_H must be a three-component Hall pseudovector; got "
            f"{sigma_raw.shape}")
    if not np.all(np.isfinite(sigma_raw)):
        raise ValueError("sigma_H contains non-finite values")
    if np.any(np.imag(sigma_raw) != 0.0):
        raise ValueError(
            "static sigma_H must be explicitly real; refusing to discard an "
            "imaginary component")
    sigma = np.asarray(np.real(sigma_raw), dtype=np.float64)
    axes = np.eye(3, dtype=np.float64)[:2]
    # epsilon[b,a,i] sigma[b] = (sigma x e_a)[i].  The minus is fixed by the
    # live band orientation P=-Delta*D: the direct Adler--Wiser response
    # energy-orders the bra and conjugates the row, so its linear CT
    # imaginary part is the NEGATIVE of the persisted occupied-bra Berry
    # tensor that sigma_H stores (register row "Hall CT/TC block is inserted
    # with the wrong sign", taken from 7d7df280; the oracle is
    # tests/test_qsgw_parallel_transport_head.py::
    # test_raw_hall_matches_orbital_cB_owner_and_documented_sign).
    ct = -1j * np.stack([np.cross(sigma, axis) for axis in axes], axis=0)
    linear = np.zeros((2, 4, 4), dtype=np.complex128)
    linear[:, 0, 1:] = ct
    linear[:, 1:, 0] = np.conj(ct)
    return jnp.asarray(linear)


def canonicalize_static_gauge_q2_tensor(S_direct) -> jax.Array:
    """Return the unique coordinate-symmetric representative of ``q S q``; see docs/theory/bispinor-gw.md#head."""
    S = jnp.asarray(S_direct)
    if tuple(S.shape) != (2, 2, 4, 4):
        raise ValueError(f"S_direct must be (2,2,4,4); got {S.shape}")
    return 0.5 * (S + jnp.swapaxes(S, 0, 1))


def static_gauge_tensor_residuals(S_direct) -> tuple[float, float]:
    """Return algebraic in-plane Ward and Hermiticity residuals of ``S``; see docs/theory/bispinor-gw.md#head."""
    S = np.asarray(jax.device_get(S_direct), dtype=np.complex128)
    if S.shape != (2, 2, 4, 4):
        raise ValueError(f"S_direct must be (2,2,4,4); got {S.shape}")
    if not np.all(np.isfinite(S)):
        raise ValueError("S_direct contains non-finite values")
    scale = float(np.max(np.abs(S)))
    if scale == 0.0:
        return 0.0, 0.0

    coordinate_error = float(np.max(np.abs(S - np.swapaxes(S, 0, 1))))
    lorentz_error = float(np.max(np.abs(
        S - np.conj(np.swapaxes(S, 2, 3)))))

    # Coefficients of (qx^3, qx^2*qy, qx*qy^2, qy^3), retaining the open
    # opposite Lorentz leg.  Current x/y are Lorentz indices 1/2.
    left = np.stack((
        S[0, 0, 1, :],
        S[0, 1, 1, :] + S[1, 0, 1, :] + S[0, 0, 2, :],
        S[1, 1, 1, :] + S[0, 1, 2, :] + S[1, 0, 2, :],
        S[1, 1, 2, :],
    ), axis=0)
    right = np.stack((
        S[0, 0, :, 1],
        S[0, 1, :, 1] + S[1, 0, :, 1] + S[0, 0, :, 2],
        S[1, 1, :, 1] + S[0, 1, :, 2] + S[1, 0, :, 2],
        S[1, 1, :, 2],
    ), axis=0)
    ward_error = float(max(np.max(np.abs(left)), np.max(np.abs(right))))
    return ward_error / scale, max(coordinate_error, lorentz_error) / scale


def _representative_entry(diag: jnp.ndarray) -> complex:
    """Return a representative diagonal value for diagnostics."""

    arr = np.asarray(diag).reshape(-1)
    if arr.size == 0:
        return 0.0 + 0.0j
    nz = np.flatnonzero(np.abs(arr) > 0.0)
    idx = int(nz[0]) if nz.size else 0
    return complex(arr[idx])


def resolve_head_override(params, omega) -> HeadSample | None:
    """Return explicit head overrides when both v and W are provided."""

    omega_val = complex(omega)
    vhead_override = params.get("vhead")
    w_key = "whead_0freq" if abs(omega_val) <= 1.0e-14 else "whead_imfreq"
    whead_override = params.get(w_key)
    if vhead_override is None or whead_override is None:
        return None
    source = "override" if abs(omega_val) <= 1.0e-14 else f"override(omega={omega_val} Ry)"
    return HeadSample(
        vc0=complex(vhead_override),
        wcoul0=complex(whead_override),
        source=source,
        omega=omega_val,
        response_kind=HeadResponseKind.OVERRIDE,
    )


def _check_dipole_coverage(
    dipole_path, *, nb_file, nk_file, nk_run, nb_run, nelec, print_fn,
):
    """Loud coverage check on ``dipole.h5`` at the point of use; see docs/theory/bispinor-gw.md#head."""
    from common import sanity

    if not sanity.sanity_enabled():
        return
    attrs_nb, attrs_nk = None, None
    try:
        from file_io.restart_bundle import read_dipole_metadata
        attrs = read_dipole_metadata(dipole_path)
        attrs_nb = int(attrs["nbands"]) if "nbands" in attrs else None
        attrs_nk = int(attrs["nk"]) if "nk" in attrs else None
    except (OSError, KeyError, ValueError) as exc:
        log.info(f"  [dipole guard] could not read attrs from {dipole_path} "
                 f"({type(exc).__name__}: {exc})")
    if attrs_nk is not None and attrs_nk != int(nk_run):
        sanity.warn(
            f"{dipole_path} was generated on nk={attrs_nk} but this run has "
            f"nk_tot={int(nk_run)}.  The head S(ω) would be assembled from a "
            f"different k-sampling than Σ — refusing to trust it is the only "
            f"safe reading of this file.",
            print_fn=print_fn)
    n_cond_file = max(0, int(nb_file) - int(nelec))
    log.info(
        f"  dipole.h5 coverage: {int(nb_file)} bands on disk "
        f"({int(nelec)} occ + {n_cond_file} cond)"
        + (f", run Σ window = {int(nb_run)} bands" if nb_run else ""))
    if nb_run and int(nb_file) < int(nb_run):
        sanity.warn(
            f"{dipole_path} carries only {int(nb_file)} bands but this run's "
            f"Σ window spans {int(nb_run)}.  The q→0 head S(ω) sums "
            f"conduction states arange({int(nelec)}, {int(nb_file)}) — "
            f"{n_cond_file} of them — so wcoul0, and every Σ_SX/Σ_COH head "
            f"correction built from it, is converged to a SMALLER transition "
            f"space than Σ itself.  This does not crash and does not change "
            f"the exit code; it makes the head systematically wrong.  "
            f"Regenerate dipole.h5 with nbands >= {int(nb_run)} "
            f"(psp.get_dipole_mtxels) to close it.",
            print_fn=print_fn)


def _dipole_window_from_params(params, wfn) -> tuple[int, int, int]:
    """``(nval, ncond, nband)`` — the RUN's resolved band window, or a refusal; see docs/theory/bispinor-gw.md#head."""
    missing = [k for k in ("nval", "ncond", "nband")
               if params.get(k) is None]
    if missing:
        raise ValueError(
            f"dipole provenance: the run's band window is missing "
            f"{', '.join(missing)} — the checker was handed a params dict "
            f"that carries no band window (got keys "
            f"{sorted(str(k) for k in params)}).  These three numbers are "
            f"the reference the file's prov_nval/prov_ncond/prov_nband "
            f"stamps are compared against; defaulting them to 5/5/"
            f"max(wfn.nbands={int(getattr(wfn, 'nbands', 0) or 0)}, ...) "
            f"made the comparison invent its own reference and accuse every "
            f"correctly-stamped file whose deck is not 5/5.  Pass the "
            f"resolved config window (gw.head_correction.HeadResolver does "
            f"this from config.nval/config.ncond/config.nband).")
    return (int(params["nval"]), int(params["ncond"]), int(params["nband"]))


def _check_dipole_provenance(dipole_path, *, params, wfn, print_fn, mesh=None) -> None:
    """Authenticate ``dipole.h5`` unconditionally against THIS DFT WFN, band window, and velocity operator.

    Closes P0-10: routes through :func:`file_io.dipole.authenticate_dipole_h5`
    regardless of ``LORRAX_SANITY``, refusing any WFN fingerprint, k-grid,
    band-window, or velocity-operator (``V_NL`` / ``V_U`` / ``bispinor``)
    mismatch.
    """
    import os
    from common import sanity
    from file_io.dipole import authenticate_dipole_h5
    from file_io.restart_bundle import (
        check_dipole_provenance,
        dipole_operator_mismatches,
    )
    from psp.hubbard_ops import hubbard_provenance_for

    nval, ncond, nband = _dipole_window_from_params(params, wfn)
    operator = dict(skip_vnl=False, vnl_mode="analytic")
    hubbard = hubbard_provenance_for(
        params.get("hubbard_input", ""), params.get("hubbard_occupations", ""),
        wfn=wfn, base_dir=os.path.dirname(os.path.abspath(dipole_path)),
        caller="gw.head_correction dipole")
    bad = dipole_operator_mismatches(
        dipole_path, hubbard=hubbard,
        bispinor=params.get("_charge_bispinor"),
        bispinor_run=bool(params.get("_bispinor_run", False)),
        mesh=mesh, **operator)
    if bad:
        detail = "; ".join(f"{k}: file={got!r} run={want!r}"
                           for k, got, want in bad)
        raise ValueError(
            "GATE static_head_dipole_operator: the q->0 head received a "
            "dipole built with a different velocity operator.\n"
            f"  got:  dipole_file = {str(dipole_path)!r}; {detail}\n"
            "  want: i[H, r] = p + i[V_NL, r] (+ i[V_U, r] on a DFT+U deck), "
            "analytic arm (regenerate with python -m "
            "psp.get_dipole_mtxels -i <deck>)\n"
            "  why:  S(omega) would lack a nonlocal commutator "
            "while the file keeps its shape")
    authenticate_dipole_h5(
        dipole_path,
        wfn=wfn,
        nb_needed=nband,
        expected_skip_vnl=False,
        expected_vnl_mode="analytic",
        expected_hubbard=hubbard,
        expected_bispinor=params.get("_charge_bispinor"),
        expected_nspinor=int(getattr(wfn, "nspinor", 0) or 0) or None,
        require_vnl=True,
        mesh=mesh,
        where="gw.head_correction dipole",
    )
    if sanity.sanity_enabled():
        check_dipole_provenance(
            dipole_path, wfn=wfn, nval=nval, ncond=ncond, nband=nband,
            bispinor=params.get("_charge_bispinor"), print_fn=print_fn,
            mesh=mesh, **operator)


def resolve_head_sample(params, input_dir, wfn, sym, meta, print_fn, omega) -> HeadSample:
    """Resolve a q=0 head sample using overrides and configured source order."""

    override = resolve_head_override(params, omega)
    if override is not None:
        return override

    # MIXED-HEAD ANNOUNCEMENT.  ``resolve_head_override`` keys on ONE deck
    # scalar per frequency: ``whead_0freq`` at ω=0 and ``whead_imfreq`` at
    # the PPM probe (the only non-zero ω the driver ever asks for).  A deck
    # that sets ``vhead``/``whead_0freq`` and omits ``whead_imfreq``
    # therefore overrides one end of the plasmon-pole fit and computes the
    # other, which is a legitimate thing to want — it pins the static head
    # to a reference code and lets the dispersion come from here — but it
    # is not what "head override" reads like, and the per-sample
    # diagnostics say "Head source: override" at ω=0 without ever naming
    # the other end.  Printed once per run: the resolver memoizes per
    # frequency.
    if (abs(complex(omega)) > 1.0e-14
            and params.get("vhead") is not None
            and params.get("whead_0freq") is not None
            and params.get("whead_imfreq") is None):
        from common.log import message as _log_msg
        _src = str(params.get("wcoul0_source", "s_tensor")).strip().lower()
        log.warning(
            "mixed q->0 head: static override combined with computed probe head",
            extra=_log_msg(
                "mixed_head_override",
                found=("vhead / whead_0freq", "overridden at omega = 0; whead_imfreq unset"),
                lines=(f"PPM probe head at omega = {complex(omega)} Ry computed from wcoul0_source = {_src}",),
                fix="set whead_imfreq to override both frequencies, or clear vhead/whead_0freq",
            ),
        )

    want_source = str(params.get("wcoul0_source", "s_tensor")).strip().lower()
    if want_source not in ("epshead", "s_tensor"):
        raise ValueError(
            f"wcoul0_source={want_source!r} is invalid; expected 'epshead' "
            "or 's_tensor'. The head source never falls back silently.")

    from file_io.onebody import resolve_onebody_path
    omega_val = complex(omega)
    eta = float(params.get("wcoul0_eta", 0.0) or 0.0)
    eps0_path = os.path.join(input_dir, "eps0mat.h5")
    explicit_dip = (
        str(params.get("dipole_file") or "").strip()
        or str(params.get("onebody_file") or "").strip()
        or None
    )
    dipole_path, _ = resolve_onebody_path(
        input_dir, explicit_dip, component="dipole", legacy_name="dipole.h5",
        mesh=params.get("_mesh"),
    )

    def from_epshead() -> HeadSample:
        if not os.path.exists(eps0_path):
            raise FileNotFoundError(
                f"wcoul0_source=epshead requested {eps0_path}, but it does "
                "not exist; refusing to substitute s_tensor.")
        if abs(omega_val) > 1.0e-14:
            log.info(
                f"wcoul0_source=epshead is static-only; using epshead(0) for omega={omega_val} Ry"
            )
        from file_io.epsreader import EPSReader

        # ``with``: EPSReader's matrix attributes are h5py dataset HANDLES
        # since 2026-08-22 (it used to slurp the whole ``mats/matrix`` into
        # host memory on every rank, for the six numbers this branch wants),
        # so the file's lifetime is now the caller's to state.  ``epshead``
        # is read in the constructor, so nothing here outlives the block.
        with EPSReader(eps0_path) as eps0:
            head = jnp.asarray(eps0.epshead, dtype=jnp.complex128)
        vc0_mean, wcoul0 = compute_q0_averages(
            wfn,
            head,
            meta,
            S_cart=None,
            analytic_sphere=_analytic_q0_sphere(params),
            certificate_fn=params.get("_q0_certificate_fn"),
        )
        source = "epshead(0)" if abs(omega_val) > 1.0e-14 else "epshead"
        return HeadSample(
            vc0=complex(vc0_mean),
            wcoul0=complex(wcoul0),
            source=source,
            omega=omega_val,
            sys_dim=int(getattr(meta, "sys_dim", 3)),
        )

    def from_s_tensor() -> HeadSample:
        if not os.path.exists(dipole_path):
            raise FileNotFoundError(
                f"wcoul0_source=s_tensor requested {dipole_path}, but it "
                "does not exist; refusing to substitute epshead.")
        from common import timing as _tmg
        S_cart_omega = build_S_cart_omega(
            wfn, sym, meta, params, dipole_path, omega_val, eta=eta,
            print_fn=print_fn)
        with _tmg.section("head.q0_avg"):
            vc0_mean, wcoul0 = compute_q0_averages(
                wfn,
                jnp.asarray(0.0, dtype=jnp.float64),
                meta,
                S_cart=S_cart_omega,
                analytic_sphere=_analytic_q0_sphere(params),
                certificate_fn=params.get("_q0_certificate_fn"),
            )
        source = "s_tensor" if abs(omega_val) <= 1.0e-14 else f"s_tensor(omega={omega_val} Ry)"
        return HeadSample(
            vc0=complex(vc0_mean),
            wcoul0=complex(wcoul0),
            source=source,
            omega=omega_val,
            S_cart=np.asarray(S_cart_omega, dtype=np.complex128),
            sys_dim=int(getattr(meta, "sys_dim", 3)),
        )

    return from_epshead() if want_source == "epshead" else from_s_tensor()


def compute_q0_averages(
    wfn,
    epshead,
    meta,
    S_cart=None,
    static_kappa2=None,
    nsamples: int = 2**18,
    method: str = "auto",
    qmc_reps: int = 10,
    analytic_sphere: bool = False,
    certificate_fn=None,
    extra_chi=None,
):
    """Compute q=0 Coulomb averages ``(vc0_mean, wcoul0)`` via :mod:`vcoul`."""
    from vcoul import CoulombGeometry, get_kernel

    sys_dim = int(getattr(meta, "sys_dim", 3) if getattr(meta, "sys_dim", None) is not None else 3)
    kwargs = {}
    if sys_dim == 2:
        kwargs["certificate_fn"] = certificate_fn
    if extra_chi is not None:
        if sys_dim != 3:
            raise NotImplementedError(
                "extra_chi (the metallic finite-q intraband response) is "
                "defined for the 3D bulk head only"
            )
        kwargs["extra_chi"] = extra_chi
    return get_kernel(sys_dim).q0_average(
        CoulombGeometry.from_wfn(wfn),
        (meta.nkx, meta.nky, meta.nkz),
        S_cart=S_cart,
        epshead=epshead,
        static_kappa2=static_kappa2,
        nsamples=nsamples,
        method=method,
        qmc_reps=qmc_reps,
        analytic_sphere=analytic_sphere,
        **kwargs,
    )


def compute_q0_averages_screened(
    wfn,
    meta,
    S_carts,
    *,
    extra_chi_rows=None,
    nsamples: int = 2**18,
    method: str = "auto",
    qmc_reps: int = 10,
    analytic_sphere: bool = False,
):
    """Evaluate ``compute_q0_averages(S_cart=S_i, extra_chi=chi_i)`` on one draw."""
    from vcoul import CoulombGeometry, get_kernel

    S_carts = list(S_carts)
    sys_dim = int(getattr(meta, "sys_dim", 3) if getattr(meta, "sys_dim", None) is not None else 3)
    if sys_dim == 3:
        return get_kernel(3).q0_average_screened(
            CoulombGeometry.from_wfn(wfn),
            (meta.nkx, meta.nky, meta.nkz),
            S_carts=S_carts,
            extra_chi_rows=extra_chi_rows,
            nsamples=nsamples,
            method=method,
            qmc_reps=qmc_reps,
            analytic_sphere=analytic_sphere,
        )
    if extra_chi_rows is not None:
        raise NotImplementedError(
            "extra_chi (the metallic finite-q intraband response) is "
            "defined for the 3D bulk head only"
        )
    if sys_dim == 2:
        if not S_carts:
            return None, []
        return get_kernel(2).q0_average_screened(
            CoulombGeometry.from_wfn(wfn),
            (meta.nkx, meta.nky, meta.nkz),
            S_carts=S_carts,
            nsamples=nsamples,
            method=method,
            qmc_reps=qmc_reps,
            analytic_sphere=analytic_sphere,
        )
    rows = [
        compute_q0_averages(
            wfn, jnp.asarray(0.0, dtype=jnp.float64), meta, S_cart=S,
            nsamples=nsamples, method=method, qmc_reps=qmc_reps,
            analytic_sphere=analytic_sphere,
        )
        for S in S_carts
    ]
    return (rows[0][0] if rows else None), [w for _, w in rows]


def build_S_cart_omega(wfn, sym, meta, params, dipole_path, omega,
                       *, eta: float = 0.0, print_fn=print) -> np.ndarray:
    """``S(ω)``, the Cartesian q²-coefficient tensor, from ``dipole.h5``; see docs/theory/bispinor-gw.md#head."""
    occ_int = getattr(wfn, "occupations_are_exact_integer", None)
    is_metal = (occ_int is False)
    if not is_metal and occ_int is None:
        occs = getattr(wfn, "occs", None)
        if occs is not None:
            from gw.gw_config import infer_material_class
            is_metal = (
                infer_material_class(occs, ifmax=getattr(wfn, "ifmax", None)) == "metal"
            )
    if is_metal:
        raise ValueError(
            "GATE head_s_tensor_metal_unsupported: build_S_cart_omega uses an "
            "integer ifmax v/c step and is invalid on metallic WFNs; use the "
            "weighted metallic/PT head path."
        )
    from common.chi_from_dipole import compute_S_omega_cv
    from common import timing as _tmg
    from file_io.restart_bundle import read_dipole_cv_block, read_dipole_metadata

    mesh = (params or {}).get("_mesh")
    if mesh is None:
        raise ValueError(
            "build_S_cart_omega reads dipole.h5 through SlabIO and needs the "
            "run's mesh as params['_mesh'] (HeadResolver and the BSE head "
            "channel pass it).")
    nk_tot = int(sym.nk_tot)
    nelec = int(wfn.nelec)
    # Invariant: gated to exact-integer insulating WFNs above because dipole.h5
    # only stores interband (c, v) blocks and omits metallic intraband Drude
    # and fractional-occupation terms (metallic GW/QSGW routes through gw.qsgw_head).
    with _tmg.section("head.read_dipole"):
        v_cvk, dE_cv = read_dipole_cv_block(
            dipole_path, nelec=nelec, mesh=mesh, wfn_path=wfn.path)
    nk_file = int(v_cvk.shape[1])
    nb = int(read_dipole_metadata(dipole_path, mesh=mesh)["stored_bands"])
    with _tmg.section("head.checks"):
        _check_dipole_coverage(
            dipole_path, nb_file=nb, nk_file=nk_file,
            nk_run=nk_tot, nb_run=int(getattr(meta, "nb_sigma", 0) or 0),
            nelec=nelec, print_fn=print_fn)
        _check_dipole_provenance(dipole_path, params=params or {}, wfn=wfn,
                                 print_fn=print_fn, mesh=mesh)
    omega_grid = jnp.asarray([complex(omega)], dtype=jnp.complex128)
    with _tmg.section("head.S_omega"):
        S_cart_omega = compute_S_omega_cv(
            v_cvk, dE_cv, float(wfn.cell_volume), nk_tot,
            int(wfn.nspin), int(wfn.nspinor), omega_grid, eta=float(eta),
        )[0]
    return np.asarray(S_cart_omega, dtype=np.complex128)


@functools.partial(jax.jit, static_argnames=("mesh_xy",))
def fold_small_head_wings_sharded(
    R_direct: jax.Array,
    Y_x: jax.Array,
    W_body_xy: jax.Array,
    Z_y: jax.Array,
    Vcell: float,
    *,
    mesh_xy: Mesh,
) -> jax.Array:
    """Fold a bounded small-field response through the screened body; see docs/theory/bispinor-gw.md#head."""
    n_lead = W_body_xy.ndim - 2
    arrays = (R_direct, Y_x, W_body_xy, Z_y)
    if n_lead < 0 or any(a.ndim != n_lead + 2 for a in arrays):
        raise ValueError(
            "R_direct, Y, W_body, and Z must have two non-leading axes")
    leading = tuple(W_body_xy.shape[:-2])
    if any(tuple(a.shape[:-2]) != leading for a in arrays):
        raise ValueError(
            "R_direct, Y, W_body, and Z must share their leading axes")
    if (
        int(R_direct.shape[-2]) != int(Y_x.shape[-2])
        or int(Y_x.shape[-1]) != int(W_body_xy.shape[-2])
        or int(W_body_xy.shape[-1]) != int(Z_y.shape[-2])
        or int(Z_y.shape[-1]) != int(R_direct.shape[-1])
    ):
        raise ValueError(
            "small-field/body extents do not compose: "
            f"R={R_direct.shape}, Y={Y_x.shape}, "
            f"W={W_body_xy.shape}, Z={Z_y.shape}")
    lead = [None] * n_lead

    def _local_fold(s_direct, y_local, w_local, z_local, volume):
        # Each rank owns exactly one (mu_X, nu_Y) body tile.  Contract that
        # tile before communicating, then reduce only the small-field result.
        # Leaving this as a global einsum lets XLA select a full-matrix
        # temporary at large body extent even though the public field axes
        # are bounded.
        local = jnp.einsum(
            "...am,...mn,...nb->...ab",
            y_local, w_local, z_local, optimize=True)
        correction = ordered_psum(local, ("x", "y"))
        return s_direct + correction / volume

    folded = shard_map(
        _local_fold,
        mesh=mesh_xy,
        in_specs=(
            P(*lead, None, None),
            P(*lead, None, "x"),
            P(*lead, "x", "y"),
            P(*lead, "y", None),
            P(),
        ),
        out_specs=P(*lead, None, None),
    )(
        R_direct,
        Y_x,
        W_body_xy,
        Z_y,
        jnp.asarray(Vcell),
    )
    return folded


def head_fold_scale(S_sum, S_cell) -> jax.Array:
    """``M(z) = S_d,sum(z) S_d,cell(z)^-1``, ``(..., 3, 3)``: the scaled fold's ratio.

    ``S_sum`` is the direct head of the dense sum set and ``S_cell`` that of
    the GW mesh, at the same response nodes (leading axes), both replicated
    3x3 Cartesian tensors in the S convention
    (docs/theory/s-tensor-convention.md#sum-set-and-cell-set).
    """
    S_sum = jnp.asarray(S_sum, dtype=jnp.complex128)
    S_cell = jnp.asarray(S_cell, dtype=jnp.complex128)
    # M S_cell = S_sum  <=>  S_cell^T M^T = S_sum^T
    return jnp.swapaxes(jnp.linalg.solve(
        jnp.swapaxes(S_cell, -1, -2), jnp.swapaxes(S_sum, -1, -2)), -1, -2)


def scaled_head_fold(S_direct, fold, fold_scale) -> jax.Array:
    """``S_eff = S_d,sum + (M F + F M^T)/2``: the GW mesh's fold scaled to the sum set.

    ``F = Y W(Gamma) Z / Omega`` is the local-field fold of the GW mesh
    (``S_eff,cell - S_d,cell``), ``M = head_fold_scale(S_d,sum, S_d,cell)``
    and ``S_direct = S_d,sum``; all ``(..., 3, 3)``.  The model holds the
    local-field fraction ``S_d^-1 F`` fixed while the direct head converges in
    k: exact when ``S_d,sum = r S_d,cell`` (then ``r F``), covariant under the
    point group, linear in ``F``.  The symmetrized product is what
    ``q.S_eff.q`` sees.  It is an approximation (+1.2 % in eps_M on Si 4^3
    against native 8^3, docs/theory/s-tensor-convention.md#scaled-fold) and
    undefined for a metal, whose fold carries the Fermi-surface wing
    (``GATE head_dense_metal``).
    """
    M = jnp.asarray(fold_scale, dtype=jnp.complex128)
    return S_direct + 0.5 * (M @ fold + fold @ jnp.swapaxes(M, -1, -2))


@functools.lru_cache(maxsize=8)
def _fold_cartesian_head_wings_scaled_program(mesh_xy: Mesh):
    """Cached fused zero-seeded fold + ``scaled_head_fold`` (avoids eager ``zeros_like`` micro-JITs)."""
    def _fold_scaled(S_direct, Y_x, W_body_xy, Z_y, cell_volume, fold_scale):
        fold = fold_small_head_wings_sharded(
            jnp.zeros_like(S_direct), Y_x, W_body_xy, Z_y, cell_volume,
            mesh_xy=mesh_xy)
        return scaled_head_fold(S_direct, fold, fold_scale)

    return jax.jit(_fold_scaled)


def fold_cartesian_head_wings_sharded(
    S_direct: jax.Array,
    Y_x: jax.Array,
    W_body_xy: jax.Array,
    Z_y: jax.Array,
    cell_volume: float,
    *,
    mesh_xy: Mesh,
    fold_scale=None,
) -> jax.Array:
    """Charge-head adapter to :func:`fold_small_head_wings_sharded`; see docs/theory/bispinor-gw.md#head.

    ``fold_scale`` (``IterationHeadResponse.fold_scale``) is ``None`` for the
    GW mesh's own head (today's fold, bit for bit) or ``M`` of a dense sum
    set, which folds by :func:`scaled_head_fold`.
    """
    if fold_scale is None:
        return fold_small_head_wings_sharded(
            S_direct, Y_x, W_body_xy, Z_y, cell_volume, mesh_xy=mesh_xy)
    return _fold_cartesian_head_wings_scaled_program(mesh_xy)(
        S_direct, Y_x, W_body_xy, Z_y, cell_volume, fold_scale)


@functools.partial(jax.jit, static_argnames=("mesh_xy",))
def _small_head_wing_halves_sharded(Y_x, W_body_xy, Z_y, *, mesh_xy):
    """Compiled body of :func:`small_head_wing_halves_sharded`."""
    def _local(y_local, w_local, z_local):
        yw = ordered_psum(
            jnp.einsum("aAi,ij->aAj", y_local, w_local, optimize=True),
            "x")
        wz = ordered_psum(
            jnp.einsum("ij,bjB->biB", w_local, z_local, optimize=True),
            "y")
        return yw, wz

    return shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(P(None, None, "x"), P("x", "y"),
                  P(None, "y", None)),
        out_specs=(P(None, None, "y"), P(None, "x", None)),
        check_vma=False,
    )(Y_x, W_body_xy, Z_y)


def small_head_wing_halves_sharded(
    Y_x: jax.Array,
    W_body_xy: jax.Array,
    Z_y: jax.Array,
    *,
    mesh_xy: Mesh,
) -> tuple[jax.Array, jax.Array]:
    """Contract each small photon wing through one resident body ``W``; see docs/theory/bispinor-gw.md#head."""
    if Y_x.ndim != 3 or W_body_xy.ndim != 2 or Z_y.ndim != 3:
        raise ValueError(
            "small photon-head halves require Y=(2,4,N), W=(N,N), "
            f"Z=(2,N,4); got {Y_x.shape}, {W_body_xy.shape}, {Z_y.shape}")
    n_body = int(W_body_xy.shape[0])
    expected = ((2, 4, n_body), (n_body, n_body), (2, n_body, 4))
    if (tuple(Y_x.shape), tuple(W_body_xy.shape), tuple(Z_y.shape)) != expected:
        raise ValueError(
            "small photon-head half-contraction extents do not compose: "
            f"Y={Y_x.shape}, W={W_body_xy.shape}, Z={Z_y.shape}")

    required = (
        (Y_x, "Y_x", P(None, None, "x")),
        (W_body_xy, "W_body_xy", P("x", "y")),
        (Z_y, "Z_y", P(None, "y", None)),
    )
    for array, name, spec in required:
        wanted = NamedSharding(mesh_xy, spec)
        sharding = getattr(array, "sharding", None)
        if (sharding is None
                or not sharding.is_equivalent_to(wanted, array.ndim)):
            raise ValueError(
                f"{name} must already have sharding {spec}; got {sharding}. "
                "Refusing an implicit photon-body reshard.")
    return _small_head_wing_halves_sharded(
        Y_x, W_body_xy, Z_y, mesh_xy=mesh_xy)


def _solve_photon_head(D, R):
    lhs = jnp.eye(4, dtype=jnp.complex128)[None] - jnp.einsum(
        "sik,skj->sij", D, R, optimize=True)
    return jnp.linalg.solve(lhs, D), lhs


@jax.jit
def _static_slab_photon_head_moment_chunk(
    q_cart: jax.Array,
    D_raw: jax.Array,
    H_hall: jax.Array,
    S_quadratic: jax.Array,
    valid_count: jax.Array,
    sample_weight: jax.Array,
):
    """Accumulate one fixed-size chunk of the coupled small-head solve; see docs/architecture/four_current_wiring.md (Stage 3b)."""
    q = jnp.asarray(q_cart, dtype=jnp.float64)
    D = jnp.asarray(D_raw, dtype=jnp.complex128)
    H = jnp.asarray(H_hall, dtype=jnp.complex128)
    S = jnp.asarray(S_quadratic, dtype=jnp.complex128)
    qxy = q[:, :2]
    R = (
        jnp.einsum("sa,aij->sij", qxy, H, optimize=True)
        + jnp.einsum("sa,sb,abij->sij", qxy, qxy, S, optimize=True)
    )
    W_head, lhs = _solve_photon_head(D, R)

    valid = jnp.arange(q.shape[0], dtype=jnp.int32) < valid_count
    weight = jnp.where(
        valid, jnp.asarray(sample_weight, dtype=jnp.float64), 0.0)
    basis = jnp.concatenate(
        (jnp.ones((q.shape[0], 1), dtype=jnp.float64), qxy), axis=1)
    moments = jnp.einsum(
        "s,su,sij,sv->uvij", weight, basis, W_head, basis,
        optimize=True)
    D_sum = jnp.einsum("s,sij->ij", weight, D, optimize=True)

    residual = jnp.einsum(
        "sik,skj->sij", lhs, W_head, optimize=True) - D
    residual_norm = jnp.linalg.norm(residual, axis=(-2, -1))
    lhs_norm = jnp.linalg.norm(lhs, axis=(-2, -1))
    W_norm = jnp.linalg.norm(W_head, axis=(-2, -1))
    D_norm = jnp.linalg.norm(D, axis=(-2, -1))
    backward = residual_norm / jnp.maximum(
        lhs_norm * W_norm + D_norm,
        jnp.asarray(1.0e-300, dtype=jnp.float64))
    singular_values = jnp.linalg.svd(lhs, compute_uv=False)
    sigma_min = singular_values[:, -1]
    # Frobenius throughout: the backward error above and this kappa use the
    # same submultiplicative norm.  Their product theta is the conditioned
    # backward error entering the rigorous 2*theta/(1-theta) forward bound;
    # theta itself is not that bound.
    inverse_lhs_norm = jnp.linalg.norm(
        1.0 / jnp.maximum(
            singular_values, jnp.asarray(1.0e-300, dtype=jnp.float64)),
        axis=-1)
    condition = lhs_norm * inverse_lhs_norm
    conditioned_backward = condition * jnp.maximum(
        backward, jnp.asarray(np.finfo(np.float64).eps, dtype=jnp.float64))
    max_backward = jnp.max(jnp.where(valid, backward, 0.0))
    min_sigma = jnp.min(jnp.where(valid, sigma_min, jnp.inf))
    max_condition = jnp.max(jnp.where(valid, condition, 0.0))
    max_conditioned_backward = jnp.max(
        jnp.where(valid, conditioned_backward, 0.0))
    return (moments, D_sum, valid_count, max_backward, min_sigma,
            max_condition, max_conditioned_backward)


def static_slab_photon_head_moment_chunk(
    q_cart,
    D_raw,
    sigma_H,
    S_quadratic,
    valid_count,
    sample_weight,
):
    """Validated entry to the fixed-size static slab photon-head graph; see docs/architecture/four_current_wiring.md (Stage 3b)."""
    q_shape = tuple(np.shape(q_cart))
    d_shape = tuple(np.shape(D_raw))
    sigma_shape = tuple(np.shape(sigma_H))
    S_shape = tuple(np.shape(S_quadratic))
    if len(q_shape) != 2 or q_shape[1] != 3:
        raise ValueError(f"q_cart must be (chunk,3), got {q_shape}")
    expected_D = (q_shape[0], 4, 4)
    if d_shape != expected_D:
        raise ValueError(f"D_raw must be {expected_D}, got {d_shape}")
    if sigma_shape != (3,) or S_shape != (2, 2, 4, 4):
        raise ValueError(
            "static slab response requires sigma_H=(3,) and "
            f"S_quadratic=(2,2,4,4); got {sigma_shape}/{S_shape}")
    n_valid = int(valid_count)
    if not 0 <= n_valid <= q_shape[0]:
        raise ValueError(
            f"valid_count must lie in [0,{q_shape[0]}], got {n_valid}")
    weight = np.asarray(sample_weight, dtype=np.float64)
    if weight.shape != (q_shape[0],):
        raise ValueError(
            f"sample_weight must be {(q_shape[0],)}, got {weight.shape}")
    if (not np.all(np.isfinite(weight)) or np.any(weight[:n_valid] < 0.0)
            or np.any(weight[n_valid:] != 0.0)):
        raise ValueError(
            "sample_weight must be finite and nonnegative on valid rows, "
            "with exact zeros on padded rows")
    H_hall = static_hall_linear_response(sigma_H)
    S_sharding = getattr(S_quadratic, "sharding", None)
    if isinstance(S_sharding, NamedSharding):
        H_hall = device_put_process_local(
            H_hall, NamedSharding(S_sharding.mesh, P()))
    result = _static_slab_photon_head_moment_chunk(
        q_cart, D_raw, H_hall, S_quadratic,
        jnp.asarray(n_valid, dtype=jnp.int32), jnp.asarray(weight))
    return result


@dataclass(frozen=True)
class StaticPhotonQ0FactorCarrier:
    """Bounded factors for the exact q=0 updates inserted into V and W; see docs/architecture/four_current_wiring.md (Stage 3b)."""

    bare_pair: tuple[jax.Array, jax.Array]
    screened_pairs: tuple[tuple[jax.Array, jax.Array], ...]
    family_plans: tuple = ()

    def __post_init__(self) -> None:
        if len(self.bare_pair) != 2:
            raise ValueError("static photon bare q=0 carrier needs one pair")
        if len(self.screened_pairs) != 9:
            raise ValueError(
                "static photon screened q=0 carrier needs the complete "
                f"3x3 moment grid (9 pairs); got {len(self.screened_pairs)}")


@dataclass(frozen=True)
class StaticSlabPhotonHeadCompletion:
    """Evidence and bounded runtime carrier for one slab q=0 completion."""

    bare_D_mean: np.ndarray
    screened_moments: np.ndarray
    cubature_receipt: object
    observed_physical_counts: tuple[int, int, int]
    observed_padded_solve_counts: tuple[int, int, int]
    max_backward_residual: float
    min_dyson_singular_value: float
    max_dyson_condition_number: float
    max_dyson_forward_error_bound: float
    mixed_scale_qstar: float
    mixed_convergence_error_ratios: tuple[float, float]
    ward_residual: float
    hermiticity_residual: float
    #: The Hall pseudovector that entered ``R(q)`` (bohr^-1) and where it
    #: came from (the authenticated artifact producer, or the announced
    #: ``sigma_H = 0`` default when no ``static_gauge_hall_file`` exists).
    sigma_H: np.ndarray
    hall_source: str
    q0_factors: StaticPhotonQ0FactorCarrier


_STATIC_PHOTON_DYSON_NUMERICAL_BUDGET = 1.0e-9
_STATIC_PHOTON_POLYGON_CONVERGENCE_RTOL = 1.0e-8
_STATIC_PHOTON_POLYGON_CONVERGENCE_ATOL = 1.0e-12


def _finite_static_photon_values(values, *, gate: str, label: str):
    """Return one finite nonempty float64 vector before any host reduction."""
    array = np.asarray(values, dtype=np.float64)
    if (array.ndim != 1 or array.size == 0
            or not np.all(np.isfinite(array))):
        raise ValueError(
            f"GATE {gate}: a photon-head certificate vector is invalid.\n"
            f"  got:  {label}: shape = {array.shape}, size = {array.size}, "
            f"all_finite = {bool(np.all(np.isfinite(array)))}\n"
            f"  want: {label} to be a nonempty finite 1-D vector\n"
            "  why:  reducing an empty or nonfinite diagnostic would let "
            "an unmeasured cubature/Dyson result pass its certificate")
    return array


def _static_photon_mixed_error_ratio(previous_blocks, current_blocks) -> float:
    """Return one finite mixed-error maximum without Python NaN swallowing."""
    if len(previous_blocks) != len(current_blocks) or not previous_blocks:
        raise ValueError(
            "GATE static_photon_polygon_nonfinite: cubature block lists "
            "cannot be compared.\n"
            f"  got:  previous_blocks = {len(previous_blocks)}, "
            f"current_blocks = {len(current_blocks)}\n"
            "  want: equal nonzero block counts at adjacent orders\n"
            "  why:  convergence is a pairwise norm ratio; unequal or "
            "empty lists do not define that ratio")
    ratios = []
    for block_index, (previous, current) in enumerate(
            zip(previous_blocks, current_blocks)):
        delta = float(np.linalg.norm(current - previous))
        norms = _finite_static_photon_values(
            (delta, float(np.linalg.norm(previous)),
             float(np.linalg.norm(current))),
            gate="static_photon_polygon_nonfinite",
            label=f"cubature block {block_index} norms")
        scale = float(np.max(norms[1:]))
        limit = (
            _STATIC_PHOTON_POLYGON_CONVERGENCE_ATOL
            + _STATIC_PHOTON_POLYGON_CONVERGENCE_RTOL * scale)
        ratio = delta / limit
        ratios.append(ratio)
    ratio_array = _finite_static_photon_values(
        ratios, gate="static_photon_polygon_nonfinite",
        label="cubature mixed-error ratios")
    return float(np.max(ratio_array))


def _reduce_static_photon_order_diagnostics(
    residuals,
    min_sigmas,
    max_conditions,
    conditioned_backward_errors,
) -> tuple[float, float, float, float]:
    """Check every order diagnostic finite, then reduce with NumPy."""
    vectors = tuple(
        _finite_static_photon_values(
            values, gate="static_photon_dyson_nonfinite", label=label)
        for values, label in (
            (residuals, "per-order backward errors"),
            (min_sigmas, "per-order minimum singular values"),
            (max_conditions, "per-order condition numbers"),
            (conditioned_backward_errors,
             "per-order conditioned backward errors"),
        )
    )
    if any(vector.shape != vectors[0].shape for vector in vectors[1:]):
        raise ValueError(
            "GATE static_photon_dyson_nonfinite: per-order Dyson "
            "diagnostics have inconsistent shapes.\n"
            f"  got:  diagnostic shapes = {[v.shape for v in vectors]}\n"
            "  want: one equal-length vector per diagnostic\n"
            "  why:  maxima/minima from different cubature orders cannot "
            "form one numerical certificate")
    return (
        float(np.max(vectors[0])),
        float(np.min(vectors[1])),
        float(np.max(vectors[2])),
        float(np.max(vectors[3])),
    )


def _static_photon_dyson_forward_error_bound(
    max_conditioned_backward: float,
) -> float:
    r"""Return ``2 theta/(1-theta)`` for finite ``0 <= theta < 1``."""
    theta = float(max_conditioned_backward)
    if not np.isfinite(theta) or theta < 0.0:
        raise ValueError(
            "GATE static_photon_dyson_nonfinite: conditioned backward "
            "error is invalid.\n"
            f"  got:  theta = {theta!r}\n"
            "  want: finite theta >= 0\n"
            "  why:  a negative or nonfinite error cannot bound the "
            "forward error of the Dyson solve")
    if theta >= 1.0:
        raise ValueError(
            "GATE static_photon_dyson_forward_bound_denominator: the rigorous "
            "forward-error inequality requires theta < 1, where "
            "theta=kappa_F*max(backward_error,eps); "
            f"got theta={theta:.6e}")
    bound = float(2.0 * theta / (1.0 - theta))
    if not np.isfinite(bound):
        raise ValueError(
            "GATE static_photon_dyson_nonfinite: transformed forward-error "
            "bound is nonfinite.\n"
            f"  got:  forward_error_bound = {bound!r}, theta = {theta!r}\n"
            "  want: a finite forward-error bound\n"
            "  why:  a nonfinite bound cannot certify the inserted head")
    return bound


def _require_static_photon_numerical_certificate(
    D_mean,
    moments_mean,
    *,
    max_backward: float,
    min_sigma: float,
    max_condition: float,
    max_conditioned_backward: float,
    mixed_error_ratios,
) -> float:
    """Refuse an unconditioned solve or non-finite cubature convergence."""
    diagnostics = (
        max_backward, min_sigma, max_condition, max_conditioned_backward)
    if (not np.all(np.isfinite(D_mean))
            or not np.all(np.isfinite(moments_mean))
            or not np.all(np.isfinite(diagnostics))
            or min_sigma <= 0.0):
        raise ValueError(
            "GATE static_photon_dyson_nonfinite: coupled photon mini-BZ "
            "data fail the numerical certificate.\n"
            f"  got:  D_finite = {bool(np.all(np.isfinite(D_mean)))}, "
            f"moments_finite = {bool(np.all(np.isfinite(moments_mean)))}, "
            f"diagnostics = {diagnostics}, min_sigma = {min_sigma!r}\n"
            "  want: finite averages/diagnostics and min_sigma > 0\n"
            "  why:  a singular or nonfinite 4x4 Dyson solve has no "
            "trustworthy Gamma-cell limit")
    max_forward_error_bound = _static_photon_dyson_forward_error_bound(
        max_conditioned_backward)
    if max_forward_error_bound > _STATIC_PHOTON_DYSON_NUMERICAL_BUDGET:
        raise ValueError(
            "GATE static_photon_dyson_conditioning: the 4x4 Dyson solve "
            "missed its forward-error budget.\n"
            f"  got:  forward_error_bound = 2*theta/(1-theta) = "
            f"{max_forward_error_bound:.3e}, "
            f"theta = {max_conditioned_backward:.3e}, backward_error = "
            f"{max_backward:.3e}, min_sigma = {min_sigma:.3e}, "
            f"kappa = {max_condition:.3e}\n"
            f"  want: forward_error_bound <= "
            f"{_STATIC_PHOTON_DYSON_NUMERICAL_BUDGET:.1e}\n"
            "  why:  inserting a head whose rigorous error exceeds the "
            "budget would publish uncertified q=0 matrix elements")
    convergence = np.asarray(mixed_error_ratios, dtype=np.float64)
    if (convergence.shape != (2,) or not np.all(np.isfinite(convergence))):
        raise ValueError(
            "GATE static_photon_polygon_nonfinite: the fixed cubature "
            "ladder produced invalid convergence diagnostics.\n"
            f"  got:  convergence shape = {convergence.shape}, values = "
            f"{convergence.tolist()}\n"
            "  want: two finite adjacent-order ratios for the provider ladder\n"
            "  why:  without both adjacent-order ratios the fixed ladder "
            "cannot certify convergence")
    if convergence[-1] > 1.0:
        raise ValueError(
            "GATE static_photon_polygon_not_converged: the final polygon "
            "Duffy--Gauss order pair did not converge every dimensionless "
            "bare/screened moment under the mixed absolute+relative budget: "
            f"error_ratio={convergence[-1]:.3e} > 1.  The provider ladder "
            "is fixed; refusing insertion rather than accepting a caller "
            "dial.")
    return max_forward_error_bound


@functools.partial(jax.jit, static_argnames=('layout', 'plans', 'mesh_xy'))
def _photon_q0_factor_orbit(left, right, *, layout, plans, mesh_xy):
    """Transport both rank-four Γ factors through every typed little-group row before averaging their products."""
    from jax import shard_map
    from symmetry_maps import apply_band_matrix_symmetry
    from .photon_layout import _q0_local_factor_piece
    if not plans:
        return (jax.lax.with_sharding_constraint(left[None], NamedSharding(mesh_xy, P(None, None, 'x'))),
                jax.lax.with_sharding_constraint(right[None], NamedSharding(mesh_xy, P(None, None, 'y'))))
    sym = plans[0].sym
    rows = np.asarray(sym.active_symmetry_rows, dtype=np.int32)
    anti = sym.operation_rows(rows)[2]
    action = np.asarray(sym.lorentz_action(rows))

    def transform(factor, axis):
        spec = P(None, axis)
        @functools.partial(shard_map, mesh=mesh_xy, in_specs=spec,
                 out_specs=P(None, None, axis), check_vma=False)
        def local(value):
            pieces = []
            for family, channels in enumerate(((0,), (1, 2, 3))):
                plan = plans[family]
                extent = layout.carrier_extent(channels[0]) // layout.mesh_side
                table = jnp.asarray(plan.centroid_local_perm[rows])
                perm = jax.lax.dynamic_slice_in_dim(
                    table, jax.lax.axis_index(axis) * extent, extent, axis=1)
                data = jnp.stack([_q0_local_factor_piece(value,
                    axis_name=axis, local_extent=extent,
                    local_offset=layout.local_offset(channel),
                    logical_extent=layout.logical_extent(channel))
                    for channel in channels])
                gathered = jnp.take_along_axis(data[None],
                    perm[:, None, None, :], axis=-1)
                mixed = apply_band_matrix_symmetry(gathered,
                    antiunitary=jnp.asarray(anti),
                    component_mix=jnp.asarray(action[:, channels, :][:, :, channels]),
                    component_axis=1)
                pieces.extend(mixed[:, i] for i in range(len(channels)))
            return jnp.concatenate(pieces, axis=-1)
        return local(factor)
    return transform(left, 'x'), transform(right, 'y') / len(rows)


@functools.partial(jax.jit, static_argnames=("mesh_xy",))
def _fold_photon_q0_from_yw(S_direct, YW_y, Z_y, volume, *, mesh_xy):
    """Fold ``S_direct + (Y W) Z / Omega`` in O(N_body) using already-computed ``YW_y``."""
    def _local(s_direct, yw_local, z_local, vol):
        local = jnp.einsum("aAj,bjB->abAB", yw_local, z_local, optimize=True)
        return s_direct + ordered_psum(local, "y") / vol

    S_effective = shard_map(
        _local,
        mesh=mesh_xy,
        in_specs=(P(None, None, None, None), P(None, None, "y"),
                  P(None, "y", None), P()),
        out_specs=P(None, None, None, None),
        check_vma=False,
    )(S_direct, YW_y, Z_y, jnp.asarray(volume))
    return canonicalize_static_gauge_q2_tensor(S_effective)


@functools.partial(jax.jit, static_argnames=("mesh_xy",))
def _scale_photon_right_rows(mat, basis_y, inv_volume, *, mesh_xy):
    """Compute ``(mat @ basis_y) / volume`` on the resident ``P(None, 'y')`` shard."""
    return jax.lax.with_sharding_constraint(
        jnp.einsum("AB,Bj->Aj", mat, basis_y, optimize=True) * inv_volume,
        NamedSharding(mesh_xy, P(None, "y")))


def complete_static_slab_photon_q0(
    V_packed: jax.Array,
    W_packed: jax.Array,
    response,
    g0_X: jax.Array,
    g0_Y: jax.Array,
    cubature_receipt,
    *,
    mesh_xy: Mesh,
    family_plans: tuple = (),
) -> tuple[jax.Array, jax.Array, StaticSlabPhotonHeadCompletion]:
    """Complete bare and screened packed photon operators in the Γ cell; see docs/architecture/four_current_wiring.md (Stage 3b)."""
    from .photon_layout import (
        MAX_Q0_UPDATE_RANK, add_photon_q0_low_rank)
    from .static_gauge_response import require_static_photon_head_response

    response = require_static_photon_head_response(response, mesh_xy)
    layout = response.layout
    packed_shape = (int(V_packed.shape[0]), layout.packed_extent,
                    layout.packed_extent)
    if (tuple(V_packed.shape) != packed_shape
            or tuple(W_packed.shape) != packed_shape):
        raise ValueError(
            "coupled photon head requires equal packed V/W bodies; got "
            f"V={V_packed.shape}, W={W_packed.shape}, expected={packed_shape}")
    factor_shape = (MAX_Q0_UPDATE_RANK, layout.packed_extent)
    if tuple(g0_X.shape) != factor_shape or tuple(g0_Y.shape) != factor_shape:
        raise ValueError(
            f"packed Γ vectors must both be {factor_shape}; got "
            f"{g0_X.shape}/{g0_Y.shape}")
    from vcoul import validate_slab_minibz_photon_receipt
    cubature_receipt = validate_slab_minibz_photon_receipt(
        cubature_receipt)
    cell_volume = float(cubature_receipt.cell_volume)

    W_gamma = W_packed[0]
    # Compute the wing halves once, then fold S_effective from YW_y @ Z_y in
    # O(N_body) instead of four separate O(N_body^2 / P) passes over W_gamma.
    YW_y, WZ_x = small_head_wing_halves_sharded(
        response.Y_x, W_gamma, response.Z_y, mesh_xy=mesh_xy)
    S_effective = _fold_photon_q0_from_yw(
        response.S_direct, YW_y, response.Z_y, float(cell_volume),
        mesh_xy=mesh_xy)
    effective_ward, effective_hermiticity = static_gauge_tensor_residuals(
        S_effective)
    if effective_ward > _STATIC_GAUGE_WARD_RESIDUAL_MAX:
        raise ValueError(
            "GATE static_gauge_head_fold_ward: the folded response violates "
            "the Ward identity.\n"
            f"  got:  ward_residual = {effective_ward:.6e}\n"
            f"  want: ward_residual <= "
            f"{_STATIC_GAUGE_WARD_RESIDUAL_MAX:.1e}\n"
            "  why:  a nonconserving folded response cannot define the "
            "charge q->0 head")
    if effective_hermiticity > _STATIC_GAUGE_HERMITICITY_RESIDUAL_MAX:
        raise ValueError(
            "GATE static_gauge_head_fold_hermiticity: the folded response "
            "violates Hermiticity.\n"
            f"  got:  hermiticity_residual = {effective_hermiticity:.6e}\n"
            f"  want: hermiticity_residual <= "
            f"{_STATIC_GAUGE_HERMITICITY_RESIDUAL_MAX:.1e}\n"
            "  why:  a non-Hermitian static response would insert a "
            "nonphysical q->0 screened interaction")

    # Exactly three provider-issued rules are solved sequentially.  All three
    # have the same padded carrier, so the JAX graph compiles once; the
    # physical and executed row counts remain separate evidence.
    per_order_moments = []
    per_order_D = []
    residuals = []
    min_sigmas = []
    max_conditions = []
    conditioned_backward_errors = []
    observed_physical = []
    observed_padded = []
    for chunk in cubature_receipt.chunks:
        q_host = np.asarray(chunk.q_cart, dtype=np.float64)
        weight = np.asarray(chunk.sample_weight, dtype=np.float64)
        n_valid = int(chunk.physical_count)
        (moments, bare_sum, returned_count, backward, chunk_sigma_min,
         chunk_condition_max,
         chunk_conditioned_backward) = static_slab_photon_head_moment_chunk(
            q_host, chunk.D_raw, response.sigma_H, S_effective,
            n_valid, weight)
        (moment_host, D_host, count_host, residual_host, sigma_host,
         condition_host, conditioned_backward_host) = jax.device_get((
             moments, bare_sum, returned_count, backward,
             chunk_sigma_min, chunk_condition_max,
             chunk_conditioned_backward))
        returned = int(np.asarray(count_host))
        if returned != n_valid:
            raise RuntimeError(
                "static photon head moment kernel changed physical_count")
        measure = float(np.sum(weight[:n_valid]))
        if not np.isfinite(measure) or measure <= 0.0:
            raise ValueError(
                "provider-issued photon cubature has nonpositive measure")
        per_order_moments.append(
            np.asarray(moment_host, dtype=np.complex128) / measure)
        per_order_D.append(
            np.asarray(D_host, dtype=np.complex128) / measure)
        residuals.append(float(np.asarray(residual_host)))
        min_sigmas.append(float(np.asarray(sigma_host)))
        max_conditions.append(float(np.asarray(condition_host)))
        conditioned_backward_errors.append(
            float(np.asarray(conditioned_backward_host)))
        observed_physical.append(returned)
        observed_padded.append(int(q_host.shape[0]))

    if (tuple(observed_physical) != cubature_receipt.physical_counts
            or tuple(observed_padded) != cubature_receipt.padded_counts):
        raise RuntimeError(
            "executed photon solve counts differ from the vcoul receipt: "
            f"physical={tuple(observed_physical)}/"
            f"{cubature_receipt.physical_counts}, padded="
            f"{tuple(observed_padded)}/{cubature_receipt.padded_counts}")
    D_mean = per_order_D[-1]
    moments_mean = per_order_moments[-1]
    qstar = np.sqrt(float(cubature_receipt.polygon_area))

    def _dimensionless_moments(moment):
        scaled = np.empty_like(moment)
        degrees = (0, 1, 1)
        for u in range(3):
            for v in range(3):
                scaled[u, v] = moment[u, v] / (
                    qstar ** (degrees[u] + degrees[v]))
        return scaled

    def _mixed_error_ratio(index):
        previous_blocks = [per_order_D[index - 1]]
        current_blocks = [per_order_D[index]]
        previous_scaled = _dimensionless_moments(
            per_order_moments[index - 1])
        current_scaled = _dimensionless_moments(per_order_moments[index])
        for u in range(3):
            for v in range(3):
                previous_blocks.append(previous_scaled[u, v])
                current_blocks.append(current_scaled[u, v])
        return _static_photon_mixed_error_ratio(
            previous_blocks, current_blocks)

    mixed_error_ratios = tuple(
        _mixed_error_ratio(index)
        for index in range(1, len(per_order_D)))
    (max_residual, min_sigma, max_condition,
     max_conditioned_backward) = _reduce_static_photon_order_diagnostics(
         residuals, min_sigmas, max_conditions,
         conditioned_backward_errors)
    max_forward_error_bound = _require_static_photon_numerical_certificate(
        D_mean, moments_mean,
        max_backward=max_residual,
        min_sigma=min_sigma,
        max_condition=max_condition,
        max_conditioned_backward=max_conditioned_backward,
        mixed_error_ratios=mixed_error_ratios)

    dtype = V_packed.dtype
    np_dtype = np.dtype(dtype)
    sh_x = NamedSharding(mesh_xy, P(None, "x"))
    rep = NamedSharding(mesh_xy, P())
    inv_volume = device_put_process_local(
        np.asarray(1.0 / float(cell_volume), dtype=np_dtype), rep)
    left_bare = jax.lax.with_sharding_constraint(
        jnp.conj(g0_X).astype(dtype), sh_x)
    right_bare = _scale_photon_right_rows(
        device_put_process_local(np.asarray(D_mean, dtype=np_dtype), rep),
        g0_Y, inv_volume, mesh_xy=mesh_xy)
    images = _photon_q0_factor_orbit(
        left_bare, right_bare, layout=layout, plans=family_plans, mesh_xy=mesh_xy)
    V_packed = add_photon_q0_low_rank(
        V_packed, layout, mesh_xy,
        left_rows_X=images[0], right_rows_Y=images[1])

    left_basis = (
        left_bare,
        jax.lax.with_sharding_constraint(jnp.swapaxes(WZ_x[0], 0, 1), sh_x),
        jax.lax.with_sharding_constraint(jnp.swapaxes(WZ_x[1], 0, 1), sh_x),
    )
    right_basis = (g0_Y, YW_y[0], YW_y[1])
    screened_pairs = []
    # Factor sum_{u,v} O(L_u, R_{u,v}) = sum_u O(L_u, sum_v R_{u,v}) using
    # additivity of the orbit transform (including conjugation) and outer
    # product: 3 W_packed low-rank updates & orbit transforms instead of 9,
    # while still recording all 9 individual pairs in StaticPhotonQ0FactorCarrier.
    for u in range(3):
        row_u = [
            _scale_photon_right_rows(
                device_put_process_local(
                    np.asarray(moments_mean[u, v], dtype=np_dtype), rep),
                right_basis[v], inv_volume, mesh_xy=mesh_xy)
            for v in range(3)
        ]
        for right_rows in row_u:
            screened_pairs.append((left_basis[u], right_rows))
        right_sum = row_u[0] + row_u[1] + row_u[2]
        images = _photon_q0_factor_orbit(
            left_basis[u], right_sum,
            layout=layout, plans=family_plans, mesh_xy=mesh_xy)
        W_packed = add_photon_q0_low_rank(
            W_packed, layout, mesh_xy,
            left_rows_X=images[0], right_rows_Y=images[1])

    evidence = StaticSlabPhotonHeadCompletion(
        bare_D_mean=D_mean,
        screened_moments=moments_mean,
        cubature_receipt=cubature_receipt,
        observed_physical_counts=tuple(observed_physical),
        observed_padded_solve_counts=tuple(observed_padded),
        max_backward_residual=max_residual,
        min_dyson_singular_value=min_sigma,
        max_dyson_condition_number=max_condition,
        max_dyson_forward_error_bound=max_forward_error_bound,
        mixed_scale_qstar=qstar,
        mixed_convergence_error_ratios=mixed_error_ratios,
        ward_residual=max(float(response.ward_residual), effective_ward),
        hermiticity_residual=max(
            float(response.hermiticity_residual), effective_hermiticity),
        sigma_H=np.asarray(
            jax.device_get(response.sigma_H), dtype=np.float64),
        hall_source=str(response.hall_source),
        q0_factors=StaticPhotonQ0FactorCarrier(
            bare_pair=(left_bare, right_bare),
            screened_pairs=tuple(screened_pairs), family_plans=family_plans),
    )
    return V_packed, W_packed, evidence


def resolve_head_S_cart(restart_file=None, *, input_file=None, wfn=None,
                        sym=None, meta=None, params=None, print_fn=print):
    """The ``S`` tensor behind the restart's ``whead`` — read it, or rebuild it; see docs/theory/bispinor-gw.md#head."""
    if restart_file is not None:
        try:
            from file_io.restart_bundle import read_metadata
            stored = read_metadata(restart_file)["head_cartesian"]
            if stored is not None:
                S = np.asarray(stored, dtype=np.complex128)
                if S.shape == (3, 3):
                    return S, f"restart head tensor ({os.path.basename(restart_file)})"
                log.info(f"BSE head: restart head tensor has shape {S.shape}, expected (3,3); ignoring it")
        except Exception as exc:                    # never crash a load on this
            log.info(f"BSE head: could not read S_cart_head ({exc})")

    if wfn is None or sym is None or meta is None or input_file is None:
        return None, ("no S_cart: the restart carries none and the caller "
                      "passed no wfn/sym/meta to rebuild one from dipole.h5")
    from file_io.onebody import resolve_onebody_path
    _p = params or {}
    explicit_dip = (
        str(_p.get("dipole_file") or "").strip()
        or str(_p.get("onebody_file") or "").strip()
        or None
    )
    dipole_path, _ = resolve_onebody_path(
        os.path.dirname(os.path.abspath(input_file)),
        explicit_dip,
        component="dipole",
        legacy_name="dipole.h5",
        mesh=_p.get("_mesh"),
    )
    if not os.path.exists(dipole_path):
        return None, f"no S_cart: restart carries none and {dipole_path} is absent"
    try:
        S = build_S_cart_omega(wfn, sym, meta, params or {}, dipole_path, 0.0,
                               eta=float((params or {}).get("wcoul0_eta", 0.0) or 0.0),
                               print_fn=print_fn)
    except Exception as exc:
        return None, f"no S_cart: rebuild from dipole.h5 failed ({exc})"
    return S, "rebuilt from dipole.h5 (S(ω=0), the GW run's own route)"


class HeadResolver:
    """Memoized q=0 head-sample resolver for a single GW run; see docs/theory/bispinor-gw.md#head."""

    __slots__ = ("_params", "_input_dir", "_wfn", "_sym", "_meta",
                 "_print_fn", "_cache", "_direct_cache", "_policy",
                 "_folded")

    def __init__(self, config, input_dir, wfn, sym, meta, print_fn,
                 q0_certificate_fn=None, mesh=None):
        head = config.head
        from common.four_current_model import (
            resolve_four_current_representation)
        representation = resolve_four_current_representation(
            bool(config.bispinor), config.bispinor_gw)
        self._params = {
            # These are GW-run controls, not head sub-config fields.  The
            # dipole provenance reader must compare against the consumer's
            # requested window rather than reconstructing the writer defaults.
            "nval": config.nval,
            "ncond": config.ncond,
            "nband": config.nband,
            "hubbard_input": getattr(config, "hubbard_input", ""),
            "hubbard_occupations": getattr(config, "hubbard_occupations", ""),
            "dipole_file": str(getattr(getattr(config, "paths", None), "dipole_file", "") or "").strip(),
            "onebody_file": str(getattr(getattr(config, "paths", None), "onebody_file", "") or "").strip(),
            "_charge_bispinor": representation.scalar_head_bispinor,
            "_bispinor_run": bool(config.bispinor),
            "wcoul0_source": head.wcoul0_source,
            "wcoul0_eta": head.wcoul0_eta,
            "vhead": head.vhead,
            "whead_0freq": head.whead_0freq,
            "whead_imfreq": head.whead_imfreq,
            "head_minibz_average": head.head_minibz_average,
            "_q0_certificate_fn": q0_certificate_fn,
            "_mesh": mesh,
        }
        from gw.gw_config import coerce_head_correction, uses_full_bispinor_tangential
        self._policy = coerce_head_correction(
            getattr(head, "correction", "full"))
        # ``at`` serves the once-folded head on a screened run; the
        # four-current sector bank's head is its direct sector head, so
        # there the scalar slot (the bare exchange) reads the direct sample.
        self._folded = (bool(getattr(config, "do_screened", True))
                        and not uses_full_bispinor_tangential(config))
        self._input_dir = input_dir
        self._wfn = wfn
        self._sym = sym
        self._meta = meta
        self._print_fn = print_fn
        self._cache: dict[tuple[float, float], HeadSample] = {}
        self._direct_cache: dict[tuple[float, float], HeadSample] = {}

    def _cache_key(self, omega) -> tuple[float, float]:
        z = complex(omega)
        return (round(z.real, 12), round(z.imag, 12))

    @property
    def wfn(self):
        """The WFN whose transition manifold this provider validates."""
        return self._wfn

    def bare_vc0(self) -> HeadSample:
        """Return bare ``v_c(q->0)`` without re-reading ``dipole.h5`` or solving ``S(0)``."""
        from gw.gw_config import HeadCorrection

        if self._policy is HeadCorrection.OFF:
            return HeadSample(
                vc0=0.0j, wcoul0=0.0j, source="head_correction=off",
                omega=0.0j, S_cart=None, response_kind=HeadResponseKind.OFF)
        key0 = self._cache_key(0.0)
        if key0 in self._cache and self._cache[key0].response_kind is not HeadResponseKind.OFF:
            return self._cache[key0]
        if key0 in self._direct_cache:
            return self._direct_cache[key0]
        override = resolve_head_override(self._params, 0.0 + 0.0j)
        if override is not None:
            return override
        for store in (self._cache, self._direct_cache):
            for sample in store.values():
                if sample.response_kind not in (HeadResponseKind.OFF, HeadResponseKind.OVERRIDE):
                    vc0 = complex(sample.vc0)
                    return HeadSample(vc0=vc0, wcoul0=vc0, source=f"bare_vc0({sample.source})", omega=0.0j)
        vc0 = complex(compute_q0_averages(
            self._wfn, jnp.asarray(1.0, dtype=jnp.complex128), self._meta,
            S_cart=None, analytic_sphere=_analytic_q0_sphere(self._params),
            certificate_fn=self._params.get("_q0_certificate_fn"))[0])
        return HeadSample(vc0=vc0, wcoul0=vc0, source="bare_vc0", omega=0.0j)

    def direct_at(self, omega) -> HeadSample:
        """Return the direct (unfolded) head sample at ``omega``."""
        key = self._cache_key(omega)
        cached = self._direct_cache.get(key)
        if cached is not None:
            return cached
        sample = resolve_head_sample(
            self._params, self._input_dir, self._wfn, self._sym,
            self._meta, self._print_fn, omega=omega,
        )
        self._direct_cache[key] = sample
        return sample

    def install_samples(self, samples) -> None:
        """Install finalized samples, rejecting incomplete or double folds."""
        from gw.gw_config import HeadCorrection

        for sample in tuple(samples):
            if not isinstance(sample, HeadSample):
                raise TypeError("head provider accepts HeadSample objects only")
            if self._policy is HeadCorrection.OFF:
                raise ValueError(
                    "head_correction=off cannot install a screened head")
            if (self._policy is HeadCorrection.FULL
                    and sample.response_kind
                    not in (HeadResponseKind.FULL_LOCAL_FIELDS,
                            HeadResponseKind.MICRO_REDUCIBLE,
                            HeadResponseKind.OVERRIDE)):
                raise ValueError(
                    "head_correction=full requires a once-folded "
                    "full_local_fields response or an already "
                    "micro_reducible response; got "
                    f"{sample.response_kind.value}. Refusing the unfolded "
                    "epsilon head.")
            self._cache[self._cache_key(sample.omega)] = sample

    def install_epsinv_heads(self, heads, *, source) -> list:
        """Install heads from given eps^-1_00(q0, omega) values; returns the samples.

        ``heads`` maps omega (Ry, the run's own frequency) to a complex
        eps^-1_00 that already carries the local fields (BerkeleyGW's
        eps0mat head, read by ``screening_source = bgw_epsmat``).  Each
        becomes W(q->0) by the same cell average as ``wcoul0_source =
        epshead`` (:func:`gw.vcoul.compute_q0_averages`).  Under
        ``head_correction = off`` nothing is installed.
        """
        from gw.gw_config import HeadCorrection
        if self._policy is HeadCorrection.OFF:
            return []
        samples = []
        for omega, head in heads.items():
            vc0, wcoul0 = compute_q0_averages(
                self._wfn, jnp.asarray(complex(head), dtype=jnp.complex128), self._meta,
                S_cart=None, analytic_sphere=_analytic_q0_sphere(self._params),
                certificate_fn=self._params.get("_q0_certificate_fn"))
            samples.append(HeadSample(
                vc0=complex(vc0), wcoul0=complex(wcoul0), source=str(source),
                omega=complex(omega), response_kind=HeadResponseKind.FULL_LOCAL_FIELDS,
                sys_dim=int(getattr(self._meta, "sys_dim", 3))))
        self.install_samples(samples)
        return samples

    def at(self, omega) -> HeadSample:
        """Resolve the policy-selected finalized head at ``omega`` in Ry."""
        from gw.gw_config import HeadCorrection

        key = self._cache_key(omega)
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if self._policy is HeadCorrection.OFF:
            sample = HeadSample(
                vc0=0.0j, wcoul0=0.0j, source="head_correction=off",
                omega=complex(omega), S_cart=None,
                response_kind=HeadResponseKind.OFF)
            self._cache[key] = sample
            return sample
        direct = self.direct_at(omega)
        if direct.response_kind is HeadResponseKind.OVERRIDE:
            self._cache[key] = direct
            return direct
        if not self._folded:
            self._cache[key] = direct
            return direct
        raise RuntimeError(
            "head_correction=full was requested, but no finalized head was "
            f"installed at omega={complex(omega)} Ry. Build compatible "
            "wings/body (direct RPA) or a micro-reducible BSE resolvent; "
            "the direct epsilon head is not a silent fallback.")


def format_head_sample_diagnostics(head: HeadSample, *, include_screened: bool = True) -> str:
    """Return a crisp <= 92-col diagnostic summary for one resolved head sample."""
    src = str(head.source)
    if not include_screened:
        line = f"[head_sample] {src}: v0={head.vc0.real:.3f} a.u. (bare)"
        return line if len(line) <= 92 else f"[head_sample] v0={head.vc0.real:.3f} a.u. (bare)"
    dw = head.wcoul0.real - head.vc0.real
    w_tag = f" w={head.omega:.3g}Ry" if abs(head.omega) > 1.0e-14 else ""
    line = (f"[head_sample] {src}{w_tag}: "
            f"v0={head.vc0.real:.3f} | W0={head.wcoul0.real:.3f} | dW={dw:.3f} a.u.")
    if len(line) > 92:
        line = (f"[head_sample]{w_tag}: "
                f"v0={head.vc0.real:.3f} | W0={head.wcoul0.real:.3f} | dW={dw:.3f} a.u.")
    return line[:92]


# ---------------------------------------------------------------------------
# Dynamic GN-PPM scalar head
# ---------------------------------------------------------------------------

def fit_head_ppm(
    vc0: float,
    wcoul0_static: float,
    wcoul0_probe: float,
    probe_omega: complex,
) -> HeadGNParams:
    """Fit a scalar PPM pole from two W^c head samples; see docs/theory/four-current-head-corrections.md#ppm-head."""

    z = complex(probe_omega)
    omega_2_sq = float((z * z).real)
    # Real-axis log-magnitude for diagnostics ("ω_p" was historically the
    # imaginary-axis magnitude; for HL it's the real frequency itself).
    probe_mag = float(abs(z))

    w1 = wcoul0_static - vc0
    w2 = wcoul0_probe - vc0

    denom = w1 - w2
    if abs(denom) < 1.0e-30:
        return HeadGNParams(
            omega_h_sq=1.0,
            omega_h=1.0,
            B_h=0.0,
            R_h=0.0,
            wc_head_0=w1,
            wc_head_iwp=w2,
            vc0=vc0,
            omega_p=probe_mag,
        )

    omega_h_sq = -w2 * omega_2_sq / denom
    B_h = -w1 * omega_h_sq

    if omega_h_sq <= 0.0:
        omega_h = abs(omega_h_sq) ** 0.5 if omega_h_sq != 0.0 else 1.0
        # Bug fix (2026-07-04): B_h at L318 used the SIGNED (negative) omega_h_sq
        # while omega_h = abs(...)^0.5 is positive, so R_h = B_h/(2 omega_h) came
        # out sign-flipped vs the positive branch — the whole q->0 head Sigma_c
        # (hundreds of meV) had the wrong sign whenever the GN head fit went
        # imaginary.  Use the magnitude so |R_h| is continuous across Omega^2=0.
        B_h = -w1 * abs(omega_h_sq)
        R_h = B_h / (2.0 * omega_h) if omega_h > 1.0e-30 else 0.0
        return HeadGNParams(
            omega_h_sq=omega_h_sq,
            omega_h=omega_h,
            B_h=B_h,
            R_h=R_h,
            wc_head_0=w1,
            wc_head_iwp=w2,
            vc0=vc0,
            omega_p=probe_mag,
        )

    omega_h = omega_h_sq ** 0.5
    R_h = B_h / (2.0 * omega_h)
    return HeadGNParams(
        omega_h_sq=omega_h_sq,
        omega_h=omega_h,
        B_h=B_h,
        R_h=R_h,
        wc_head_0=w1,
        wc_head_iwp=w2,
        vc0=vc0,
        omega_p=probe_mag,
    )


def fit_head_ppm_from_samples(
    head_static: HeadSample,
    head_probe: HeadSample,
    *,
    probe_omega: complex,
) -> HeadGNParams:
    """Fit the scalar PPM head from resolved static and probe-frequency samples; see docs/theory/four-current-head-corrections.md#ppm-head."""
    return fit_head_ppm(
        vc0=float(head_static.vc0.real),
        wcoul0_static=float(head_static.wcoul0.real),
        wcoul0_probe=float(head_probe.wcoul0.real),
        probe_omega=probe_omega,
    )


#: Default shared real pole count used to compress the exact 2D slab HL-PPM
#: Wigner-Seitz mini-BZ plasmon dispersion (< 0.03 meV error vs full cubature).
HL_HEAD_2D_N_POLES = 24


def _compress_hl_head_poles_2d(
    wt: np.ndarray,
    wc0: np.ndarray,
    weights: np.ndarray,
    *,
    n_poles: int = HL_HEAD_2D_N_POLES,
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compress 2D mini-BZ HL-PPM head poles ``(wt_i, wc0_i, w_i)`` onto shared positive real poles.

    Uses the same non-negative 2-node rational interpolation weights as
    :func:`gw.hl_ppm._hl_tile_weights_core` (exact at ``z = 0`` and ``z = i*wt_i``),
    preserving the exact static head ``sum_p (-2 R_p / Omega_p) == sum_i w_i * wc0_i``
    to machine precision and reproducing off-shell ``Sigma_head(omega)`` and
    ``dSigma_head/domega`` to < 0.03 meV.
    """
    wt_arr = np.asarray(wt, dtype=np.float64).reshape(-1)
    wc0_arr = np.asarray(wc0, dtype=np.float64).reshape(-1)
    w_arr = np.asarray(weights, dtype=np.float64).reshape(-1)
    if wt_arr.size == 0:
        return (), ()
    w_min = float(np.min(wt_arr))
    w_max = float(np.max(wt_arr))
    if w_max <= w_min * (1.0 + 1.0e-10) or int(n_poles) < 2:
        r_single = float(-0.5 * float(np.sum(w_arr * wc0_arr)) * w_min)
        if r_single <= 0.0:
            return (), ()
        return (w_min,), (r_single,)

    k = int(n_poles)
    w_nodes = np.geomspace(w_min, w_max, k, dtype=np.float64)
    idx = np.clip(np.searchsorted(w_nodes, wt_arr, side="right") - 1, 0, k - 2)
    w_a = w_nodes[idx]
    w_b = w_nodes[idx + 1]
    wt2 = wt_arr * wt_arr
    a_lo = (w_a * w_a) / (w_a * w_a + wt2)
    a_hi = (w_b * w_b) / (w_b * w_b + wt2)
    t = np.clip((0.5 - a_lo) / np.maximum(a_hi - a_lo, 1.0e-30), 0.0, 1.0)
    residues = np.zeros(k, dtype=np.float64)
    np.add.at(residues, idx, w_arr * (-0.5 * wc0_arr * w_a) * (1.0 - t))
    np.add.at(residues, idx + 1, w_arr * (-0.5 * wc0_arr * w_b) * t)
    live = residues > 1.0e-30
    return (
        tuple(float(x) for x in w_nodes[live]),
        tuple(float(x) for x in residues[live]),
    )


def fit_head_hl_slab_2d(
    head_static: HeadSample,
    *,
    geometry,
    kgrid: tuple[int, int, int],
    omega_p_sq_ry: float,
    n_poles: int = HL_HEAD_2D_N_POLES,
) -> HeadGNParams:
    """Exact 2D slab (``sys_dim = 2``) HL-PPM q->0 head via Wigner-Seitz mini-BZ cubature.

    Evaluates the truncated 2D f-sum rule at every node ``q_i`` of the exact
    :func:`vcoul.minibz.slab_minibz_photon_cubature` ladder (matching BerkeleyGW 2D NNS):

        Omega^2_{00}(q_i) = omega_p^2 * [v_2D(q_i) * |q_i|^2 / (8*pi)]
                          = (16*pi*N_e / V_cell) * (1 - exp(-z_c * |q_i|))
        eps(q_i, 0)       = 1 - v_2D(q_i) * (q_i^T S_cart q_i)
        wtilde^2(q_i)     = Omega^2_{00}(q_i) / (1 - eps(q_i, 0)^{-1})
                          = (omega_p^2 / 8*pi) * (|q_i|^2 / (-q_i^T S_cart q_i)) * eps(q_i, 0)

    Notice ``(omega_p^2 / 8*pi) / (-q_hat^T S_cart q_hat) = 2 n_2D / alpha_2D(q_hat)``
    is strictly finite and vacuum-height (L_z) independent as ``q -> 0``, avoiding the
    naive 3D bulk-plasmon collapse (``omega_p^2 ~ 1/L_z``).  When ``head_static.S_cart``
    is present (all standard LORRAX runs), compresses the exact 2D mini-BZ plasmon
    dispersion onto ``n_poles`` shared positive real poles; when ``S_cart`` is absent
    (e.g. ``epshead`` / override), returns the exact moment-matched effective pole
    ``Omega_h^2 = <v_2D(q) Omega^2_{00}(q)>_mBZ / (-W^c_head(0))``.
    """
    from vcoul import Slab2D, slab_minibz_photon_cubature

    if not np.isfinite(omega_p_sq_ry) or float(omega_p_sq_ry) <= 0.0:
        raise ValueError(
            "GATE hl_head_omega_p_invalid: omega_p_sq_ry must be finite and "
            f"positive, got {omega_p_sq_ry!r}."
        )
    vc0 = float(head_static.vc0.real)
    wcoul0_static = float(head_static.wcoul0.real)
    w1 = wcoul0_static - vc0
    if abs(w1) < 1.0e-30 or abs(vc0) < 1.0e-30:
        return HeadGNParams(
            omega_h_sq=1.0, omega_h=1.0, B_h=0.0, R_h=0.0,
            wc_head_0=w1, wc_head_iwp=0.0, vc0=vc0,
            omega_p=float(omega_p_sq_ry) ** 0.5,
        )
    if not np.isfinite(w1) or w1 >= 0.0:
        raise ValueError(
            "GATE hl_head_antiscreened: 2D slab HL-PPM head requires W^c(0) < 0; "
            f"got W^c(0)={w1!r} (vc0={vc0!r}, wcoul0_static={wcoul0_static!r}).  "
            "Fix: check static head screening or use gn_ppm / real-axis GW."
        )

    receipt = slab_minibz_photon_cubature(
        Slab2D(), geometry, tuple(int(s) for s in kgrid),
    )
    chunk = receipt.chunks[-1]
    n_valid = int(chunk.physical_count)
    weight = np.asarray(chunk.sample_weight[:n_valid], dtype=np.float64)
    measure = float(np.sum(weight))
    if not np.isfinite(measure) or measure <= 0.0:
        raise ValueError(
            f"GATE slab_q0_polygon_measure: non-positive cubature measure {measure!r}."
        )
    w_norm = weight / measure
    q_cart = np.asarray(chunk.q_cart[:n_valid], dtype=np.float64)
    q2 = np.sum(q_cart * q_cart, axis=1)
    v = np.asarray(chunk.D_raw[:n_valid, 0, 0], dtype=np.float64)
    wp2 = float(omega_p_sq_ry)

    # Exact mini-BZ first moment M_1 = <v_2D(q) * Omega^2_{00}(q)>_mBZ (Ry^2 * a.u.).
    Omega2 = wp2 * (v * q2) / (8.0 * np.pi)
    M1 = float(np.sum(w_norm * v * Omega2))
    if not np.isfinite(M1) or M1 <= 0.0:
        raise ValueError(
            f"GATE hl_head_omega_p_invalid: 2D HL-PPM first moment M1={M1!r} is non-positive."
        )

    if head_static.S_cart is not None:
        S2 = np.asarray(head_static.S_cart, dtype=np.complex128)
        qSq = np.real(np.einsum("qi,ij,qj->q", q_cart, S2, q_cart, optimize=True))
        neg_qSq = -qSq
        eps = 1.0 + v * neg_qSq
        if np.any(eps <= 0.0) or not np.any(neg_qSq > 1.0e-30):
            raise ValueError(
                "GATE hl_head_antiscreened: 2D slab HL-PPM head requires static "
                "insulator screening (-q^T S q > 0, eps > 1) on the mini-BZ; "
                f"got min(eps)={float(np.min(eps)):.6g}, max(-q^T S q)={float(np.max(neg_qSq)):.6g}."
            )
        live = (neg_qSq > 1.0e-30) & (v > 0.0) & (q2 > 1.0e-30)
        wc0_q = np.where(live, v / eps - v, 0.0)
        wc0_mean = float(np.sum(w_norm * wc0_q))
        if not np.isfinite(wc0_mean) or wc0_mean >= 0.0:
            raise ValueError(
                f"GATE hl_head_antiscreened: 2D slab HL-PPM WS static W^c={wc0_mean!r} >= 0."
            )
        # Cancellation-free per-node 2D plasmon pole:
        # wtilde^2(q) = (wp^2 / (8*pi)) * (q^2 / (-q^T S q)) * (1 - v * q^T S q).
        wt2_q = np.where(
            live,
            (wp2 / (8.0 * np.pi)) * (q2 / np.where(live, neg_qSq, 1.0)) * eps,
            0.0,
        )
        wt_q = np.sqrt(np.maximum(wt2_q, 0.0))
        poles_ry, residues_ry = _compress_hl_head_poles_2d(
            wt_q[live], wc0_q[live], w_norm[live], n_poles=int(n_poles),
        )
        omega_h_sq = M1 / (-wc0_mean)
        omega_h = omega_h_sq ** 0.5
        B_h = M1
        R_h = B_h / (2.0 * omega_h)
        return HeadGNParams(
            omega_h_sq=omega_h_sq,
            omega_h=omega_h,
            B_h=B_h,
            R_h=R_h,
            wc_head_0=wc0_mean,
            wc_head_iwp=0.0,
            vc0=vc0,
            omega_p=wp2 ** 0.5,
            poles_ry=poles_ry,
            residues_ry=residues_ry,
        )

    # S_cart-free fallback (epshead / BGW eps0mat import / head override):
    # exact moment-matched effective 2D head pole Omega_h^2 = M_1 / (-W^c(0)).
    omega_h_sq = M1 / (-w1)
    omega_h = omega_h_sq ** 0.5
    B_h = M1
    R_h = B_h / (2.0 * omega_h)
    return HeadGNParams(
        omega_h_sq=omega_h_sq,
        omega_h=omega_h,
        B_h=B_h,
        R_h=R_h,
        wc_head_0=w1,
        wc_head_iwp=0.0,
        vc0=vc0,
        omega_p=wp2 ** 0.5,
    )


def fit_head_hl_analytic(
    vc0: float,
    wcoul0_static: float,
    omega_p_sq_ry: float,
    *,
    sys_dim: int | None = None,
) -> HeadGNParams:
    """Set the 3D HL-PPM head pole analytically from the bulk plasmon, BGW-style; see docs/theory/four-current-head-corrections.md#ppm-head."""
    if sys_dim is not None and int(sys_dim) != 3:
        if int(sys_dim) == 2:
            raise ValueError(
                "GATE hl_head_2d_needs_geometry: 2D slab (sys_dim=2) HL-PPM head "
                "uses the truncated 2D f-sum rule over the Wigner-Seitz mini-BZ "
                "(fit_head_hl_slab_2d / fit_head_hl_analytic_from_sample with "
                "geometry and kgrid); the scalar 3D bulk formula omega_p^2/(1-eps^-1) "
                "is vacuum-height dependent in 2D.  Fix: pass geometry and kgrid to "
                "fit_head_hl_analytic_from_sample, or set ppm_head_omega_h_ry explicitly."
            )
        raise ValueError(
            "GATE hl_head_dim_unsupported: analytic Hybertsen-Louie plasmon-pole head "
            f"requires sys_dim in (2, 3), got sys_dim={int(sys_dim)}.  "
            "Fix: use compute_mode = gn_ppm, set ppm_head_omega_h_ry explicitly, "
            "or use real-axis GW."
        )
    if not np.isfinite(omega_p_sq_ry) or float(omega_p_sq_ry) <= 0.0:
        raise ValueError(
            "GATE hl_head_omega_p_invalid: omega_p_sq_ry must be finite and "
            f"positive, got {omega_p_sq_ry!r}."
        )
    w1 = float(wcoul0_static) - float(vc0)  # W^c(0) head, in a.u.
    if abs(w1) < 1.0e-30 or abs(vc0) < 1.0e-30:
        return HeadGNParams(
            omega_h_sq=1.0, omega_h=1.0, B_h=0.0, R_h=0.0,
            wc_head_0=w1, wc_head_iwp=0.0, vc0=float(vc0),
            omega_p=float(omega_p_sq_ry) ** 0.5,
        )

    # I_ε_head = 1 − ε⁻¹(0,0) = 1 − W(0)/v(0) = (v − W)/v = −W^c/v.
    I_eps_head = -w1 / float(vc0)
    if not np.isfinite(I_eps_head) or I_eps_head <= 0.0:
        raise ValueError(
            "GATE hl_head_antiscreened: HL-PPM analytic head requires "
            f"0 < 1 - W(0)/v(0); got I_eps_head={I_eps_head!r} "
            f"(vc0={vc0!r}, wcoul0_static={wcoul0_static!r}).  Fix: check "
            "static head screening or use gn_ppm / real-axis GW."
        )

    omega_h_sq = float(omega_p_sq_ry) / I_eps_head
    omega_h = omega_h_sq ** 0.5
    B_h = -w1 * omega_h_sq
    R_h = B_h / (2.0 * omega_h)
    return HeadGNParams(
        omega_h_sq=omega_h_sq,
        omega_h=omega_h,
        B_h=B_h,
        R_h=R_h,
        wc_head_0=w1,
        wc_head_iwp=0.0,  # not used in this analytic path
        vc0=float(vc0),
        omega_p=float(omega_p_sq_ry) ** 0.5,
    )


def fit_head_hl_analytic_from_sample(
    head_static: HeadSample,
    *,
    omega_p_sq_ry: float,
    sys_dim: int | None = None,
    geometry=None,
    kgrid: tuple[int, int, int] | None = None,
) -> HeadGNParams:
    """Resolve the analytic HL-PPM head for 3D bulk (``sys_dim=3``) or 2D slab (``sys_dim=2``)."""
    dim = head_static.sys_dim if sys_dim is None else sys_dim
    if dim is not None and int(dim) == 2:
        vc0 = float(head_static.vc0.real)
        w1 = float(head_static.wcoul0.real) - vc0
        if abs(w1) < 1.0e-30 or abs(vc0) < 1.0e-30:
            return HeadGNParams(
                omega_h_sq=1.0, omega_h=1.0, B_h=0.0, R_h=0.0,
                wc_head_0=w1, wc_head_iwp=0.0, vc0=vc0,
                omega_p=(float(omega_p_sq_ry) ** 0.5 if float(omega_p_sq_ry) > 0.0 else 1.0),
            )
        if geometry is not None and kgrid is not None:
            return fit_head_hl_slab_2d(
                head_static,
                geometry=geometry,
                kgrid=kgrid,
                omega_p_sq_ry=omega_p_sq_ry,
            )
    return fit_head_hl_analytic(
        vc0=float(head_static.vc0.real),
        wcoul0_static=float(head_static.wcoul0.real),
        omega_p_sq_ry=omega_p_sq_ry,
        sys_dim=dim,
    )


def fit_head_with_fixed_omega(
    vc0: float,
    wcoul0_static: float,
    omega_h_ry: float,
) -> HeadGNParams:
    """Build head params with a user-supplied pole frequency Ω_h; see docs/theory/four-current-head-corrections.md#ppm-head."""
    w1 = wcoul0_static - vc0
    omega_h = float(omega_h_ry)
    omega_h_sq = omega_h ** 2
    B_h = -w1 * omega_h_sq
    R_h = B_h / (2.0 * omega_h) if abs(omega_h) > 1.0e-30 else 0.0
    return HeadGNParams(
        omega_h_sq=omega_h_sq,
        omega_h=omega_h,
        B_h=B_h,
        R_h=R_h,
        wc_head_0=w1,
        wc_head_iwp=0.0,
        vc0=vc0,
        omega_p=omega_h,
    )


def fit_head_with_fixed_omega_from_sample(
    head_static: HeadSample,
    *,
    omega_h_ry: float,
) -> HeadGNParams:
    """Wrapper for :func:`fit_head_with_fixed_omega` using a HeadSample."""
    return fit_head_with_fixed_omega(
        vc0=float(head_static.vc0.real),
        wcoul0_static=float(head_static.wcoul0.real),
        omega_h_ry=omega_h_ry,
    )


# ---------------------------------------------------------------------------
# Exact static COHSEX head
# ---------------------------------------------------------------------------

@functools.lru_cache(maxsize=1)
def _static_head_terms_program():
    """Cached fused exact static COHSEX head diagonals (single XLA executable)."""
    def _static_head_terms_kernel(occ, v_h, w_h, pref):
        occ_arr = jnp.asarray(occ, dtype=jnp.complex128)
        ones = jnp.ones_like(occ_arr, dtype=jnp.complex128)
        wc_h = w_h - v_h
        sigma_x_diag = -(v_h * pref) * occ_arr
        sigma_sx_diag = -(w_h * pref) * occ_arr
        sigma_sx_minus_x_diag = -(wc_h * pref) * occ_arr
        sigma_coh_diag = 0.5 * (wc_h * pref) * ones
        return sigma_x_diag, sigma_sx_diag, sigma_sx_minus_x_diag, sigma_coh_diag

    return jax.jit(_static_head_terms_kernel)


def compute_static_head_terms(
    *,
    vc0: complex,
    wcoul0_static: complex,
    occ: np.ndarray | jnp.ndarray,
    cell_volume: float,
    nk_tot: int,
    source: str = "unknown",
) -> StaticHeadTerms:
    """Build exact static COHSEX head terms (Σ^X, Σ^SX, Σ^{SX-X}, Σ^COH) in band space; see docs/theory/four-current-head-corrections.md#static-head."""
    occ_in = occ if isinstance(occ, jax.Array) else np.asarray(occ, dtype=np.complex128)
    pref = np.complex128(1.0 / (float(cell_volume) * float(nk_tot)))
    v_h = np.complex128(vc0)
    w_h = np.complex128(wcoul0_static)
    sigma_x_diag, sigma_sx_diag, sigma_sx_minus_x_diag, sigma_coh_diag = (
        _static_head_terms_program()(occ_in, v_h, w_h, pref)
    )

    return StaticHeadTerms(
        sigma_x_diag=sigma_x_diag,
        sigma_sx_diag=sigma_sx_diag,
        sigma_sx_minus_x_diag=sigma_sx_minus_x_diag,
        sigma_coh_diag=sigma_coh_diag,
        vc0=complex(vc0),
        wcoul0=complex(wcoul0_static),
        wc_head_0=complex(wcoul0_static) - complex(vc0),
        source=source,
    )


def compute_static_head_terms_from_sample(head: HeadSample, *,
                                          occ, cell_volume: float,
                                          nk_tot: int) -> StaticHeadTerms:
    """Build exact static COHSEX head terms from a resolved head sample."""
    return compute_static_head_terms(vc0=head.vc0, wcoul0_static=head.wcoul0,
                                     occ=occ, cell_volume=cell_volume,
                                     nk_tot=nk_tot, source=head.source)


#: Two ladder energies closer than this (Ry) are one exactly degenerate multiplet.
HEAD_MULTIPLET_DEGENERACY_RY = 1.0e-9
#: Largest occupation difference admitted inside such a multiplet.  Fermi-Dirac
#: gives at most |dE|/(4 kT) = 2.5e-8 at the degeneracy tolerance and kT = 0.01 Ry;
#: a step occupation cut through the multiplet gives 1.
HEAD_MULTIPLET_OCCUPATION_TOL = 1.0e-6


def refuse_split_multiplet_head_occupations(energies_ry, occupations, *, where: str):
    """Refuse head occupations that differ inside an exactly degenerate multiplet.

    The q->0 head enters Sigma as a band-diagonal term ``d_n(k) = h(f_n)`` in
    the basis whose energies are ``energies_ry`` (``(nk, nb)``, Ry).  Such a
    term commutes with the little group of k and with inversion times time
    reversal only when it is constant on every exactly degenerate multiplet of
    that ladder.  A step occupation by band index on a metal is not: it gives
    f = 1 and f = 0 to two states of one multiplet whenever the index cut runs
    through it.  The resulting Sigma splits the multiplet, the next map's G
    loses G_-k = G_k^T, and the tangential bank loses reciprocity (lane
    SCMETAL 2026-09-17: Na bcc Fermi-Dirac, 1.3207 eV splits at three k, bank
    reciprocity 1e-13 -> 1e-4 in one map, ``tangential_gram_valid`` refused).
    """
    energies = np.asarray(energies_ry, dtype=np.float64)
    occ = np.asarray(occupations, dtype=np.float64)
    if energies.ndim != 2 or occ.shape != energies.shape:
        raise ValueError(
            "GATE head_occupations_split_multiplet: got energy table "
            f"{energies.shape} and occupation table {occ.shape} ({where}); want "
            "matching (nk, nb) tables on the Sigma band basis; why: the head "
            "occupations must be read on the ladder the head is diagonal in.")
    order = np.argsort(energies, axis=1, kind="stable")
    e_sorted = np.take_along_axis(energies, order, axis=1)
    f_sorted = np.take_along_axis(occ, order, axis=1)
    split = ((np.diff(e_sorted, axis=1) <= HEAD_MULTIPLET_DEGENERACY_RY)
             & (np.abs(np.diff(f_sorted, axis=1)) > HEAD_MULTIPLET_OCCUPATION_TOL))
    if not split.any():
        return
    k, j = (int(v) for v in np.argwhere(split)[0])
    a, b = int(order[k, j]), int(order[k, j + 1])
    raise ValueError(
        "GATE head_occupations_split_multiplet: got: "
        f"{int(split.sum())} split pair(s) ({where}); first at k={k}, bands "
        f"{a + 1} and {b + 1} degenerate within "
        f"{abs(energies[k, b] - energies[k, a]):.1e} Ry carry occupations "
        f"{occ[k, a]:.6g} and {occ[k, b]:.6g}; want: one occupation per exactly "
        f"degenerate multiplet (|dE| <= {HEAD_MULTIPLET_DEGENERACY_RY:g} Ry, "
        f"|df| <= {HEAD_MULTIPLET_OCCUPATION_TOL:g}); why: a band-diagonal head "
        "term that differs inside a multiplet breaks the little group and "
        "inversion times time reversal, so the next map's screening loses "
        "reciprocity; fix: take the head occupations from the map's occupation "
        "state, not a step by band index.")


def format_static_head_diagnostics(head: StaticHeadTerms) -> str:
    """Return a crisp <= 92-col summary of the exact static COHSEX head terms."""
    x_occ = _representative_entry(head.sigma_x_diag)
    sx_occ = _representative_entry(head.sigma_sx_diag)
    coh_all = _representative_entry(head.sigma_coh_diag)
    line = (
        f"[head_static] v0={head.vc0.real:.3f} W0={head.wcoul0.real:.3f} "
        f"Wc={head.wc_head_0.real:.3f} a.u. | "
        f"X={x_occ.real:.2e} SX={sx_occ.real:.2e} COH={coh_all.real:.2e} Ry"
    )
    return line[:92]


def compute_ppm_head_sigma_diag(
    head: HeadGNParams,
    *,
    omega_grid_ry: np.ndarray,
    enk_ry: np.ndarray,
    efermi_ry: float,
    n_occ: int,
    occupations: np.ndarray | None = None,
    cell_volume: float,
    nk_tot: int,
    eta: float = 1.0e-6,
) -> np.ndarray:
    """Band diagonal ``(nω, nk, nb)`` of the q→0, G=G'=0 head contribution to PPM ``Σ^c(ω)``; see docs/theory/four-current-head-corrections.md#ppm-head."""
    omega = np.asarray(omega_grid_ry, dtype=np.float64).reshape(-1)
    enk = np.asarray(enk_ry, dtype=np.float64)
    if enk.ndim != 2:
        raise ValueError("enk_ry must be 2D (nk, nb)")
    n_omega = int(omega.size)
    nk, nb = enk.shape
    _poles_ry = getattr(head, "poles_ry", None)
    _residues_ry = getattr(head, "residues_ry", None)
    if _poles_ry is not None and _residues_ry is not None:
        if len(_poles_ry) == 0:
            return np.zeros((n_omega, nk, nb), dtype=np.complex128)
        poles_arr = np.asarray(_poles_ry, dtype=np.complex128) - 1j * eta
        residues_arr = np.asarray(_residues_ry, dtype=np.float64)
    else:
        if abs(head.R_h) < 1.0e-30 or abs(head.omega_h) < 1.0e-30:
            return np.zeros((n_omega, nk, nb), dtype=np.complex128)
        poles_arr = np.asarray([head.omega_h - 1j * eta], dtype=np.complex128)
        residues_arr = np.asarray([head.R_h], dtype=np.float64)

    if occupations is None:
        f = np.zeros((nb,), dtype=np.float64)
        f[: max(0, min(int(n_occ), nb))] = 1.0
    else:
        f = np.asarray(occupations, dtype=np.float64)
    return compute_complex_pole_head_sigma_diag(
        omega_grid_ry=omega,
        enk_ry=enk,
        efermi_ry=efermi_ry,
        occupations=f,
        poles_ry=poles_arr,
        residues_ry=residues_arr,
        cell_volume=cell_volume,
        nk_tot=nk_tot,
    )


def on_shell_occupied_head_sigma_ry(
    head: HeadGNParams,
    *,
    cell_volume: float,
    nk_tot: int,
    eta: float = 1.0e-6,
) -> float:
    """Re(Σ^head) for an OCCUPIED band evaluated ON SHELL (ω = ε_nk − E_F); see docs/theory/four-current-head-corrections.md#ppm-head."""
    val = compute_ppm_head_sigma_diag(
        head,
        omega_grid_ry=np.zeros(1, dtype=np.float64),
        enk_ry=np.zeros((1, 1), dtype=np.float64),
        efermi_ry=0.0,
        n_occ=1,
        cell_volume=cell_volume,
        nk_tot=nk_tot,
        eta=eta,
    )
    return float(np.real(val[0, 0, 0]))


def on_shell_unoccupied_head_sigma_ry(
    head: HeadGNParams,
    *,
    cell_volume: float,
    nk_tot: int,
    eta: float = 1.0e-6,
) -> float:
    """Re(Σ^head) for an UNOCCUPIED band evaluated ON SHELL (ω = ε_nk − E_F)."""
    val = compute_ppm_head_sigma_diag(
        head,
        omega_grid_ry=np.zeros(1, dtype=np.float64),
        enk_ry=np.zeros((1, 1), dtype=np.float64),
        efermi_ry=0.0,
        n_occ=0,
        cell_volume=cell_volume,
        nk_tot=nk_tot,
        eta=eta,
    )
    return float(np.real(val[0, 0, 0]))


def compute_complex_pole_head_sigma_diag(
    *,
    omega_grid_ry: np.ndarray,
    enk_ry: np.ndarray,
    efermi_ry: float,
    occupations: np.ndarray,
    poles_ry: np.ndarray,
    residues_ry: np.ndarray,
    cell_volume: float,
    nk_tot: int,
) -> np.ndarray:
    """Band-diagonal head self-energy for generic retarded complex poles; see docs/theory/bispinor-gw.md#head."""
    omega = np.asarray(omega_grid_ry, dtype=np.float64).reshape(-1)
    enk = np.asarray(enk_ry, dtype=np.float64)
    if enk.ndim != 2:
        raise ValueError("enk_ry must be 2D (nk, nb)")
    nk, nb = enk.shape
    occ = np.asarray(occupations, dtype=np.float64)
    if occ.shape == (nb,):
        occ = np.broadcast_to(occ[None, :], (nk, nb))
    elif occ.shape != (nk, nb):
        raise ValueError(
            f"occupations must have shape {(nb,)} or {(nk, nb)}, got "
            f"{occ.shape}")
    poles = np.asarray(poles_ry, dtype=np.complex128).reshape(-1)
    # Preserve a real residue dtype.  Besides avoiding a needless complex
    # multiply for real fits, this keeps the one-real-pole PPM wrapper
    # bit-identical to its historical arithmetic.
    residues = np.asarray(residues_ry).reshape(-1)
    if residues.shape != poles.shape:
        raise ValueError("poles_ry and residues_ry must have the same length")
    if poles.size == 0 or omega.size == 0 or nk == 0 or nb == 0:
        return np.zeros((omega.size, nk, nb), dtype=np.complex128)

    # The host API returns only the diagonal, O(nω*nk*nb). Never form its
    # pole-expanded counterpart: on Fe20³ each of those temporaries was
    # 29.87GB per process (four processes share one host). Tile independent
    # (omega,k,band) cells, keeping ALL poles and their original np.sum order
    # in every tile. Work remains O(npole*nω*nk*nb), extra space <=64MiB
    # across both backends and any processor count; no production dial.
    eps_rel = (enk - float(efermi_ry)).reshape(-1)
    occupation = occ.reshape(-1)
    pref = residues / (float(cell_volume) * float(nk_tot))
    pole = poles[:, None, None]
    cell_limit = _head_cell_limit(poles.size)
    state_step = min(nk * nb, cell_limit)
    omega_step = max(1, min(omega.size, cell_limit // state_step))
    sigma_diag = np.empty((omega.size, nk * nb), dtype=np.complex128)
    for iw in range(0, omega.size, omega_step):
        w = omega[iw:iw + omega_step]
        for ib in range(0, nk * nb, state_step):
            states = slice(ib, ib + state_step)
            delta = w[:, None] - eps_rel[None, states]
            sigma_diag[iw:iw + omega_step, states] = _head_pole_sum(
                delta, occupation[states], pole, pref)
    return sigma_diag.reshape(omega.size, nk, nb)


def _head_cell_limit(n_pole: int) -> int:
    """(omega, state) cells per tile of the head pole sum: 64 MiB of scratch."""
    # Conservative live price: six complex pole arrays plus three real
    # cell arrays and one complex reduction. The output is priced separately.
    bytes_per_cell = 6 * int(n_pole) * np.dtype(np.complex128).itemsize + 40
    return max(1, (64 << 20) // bytes_per_cell)


def _head_pole_sum(delta, f, pole, pref):
    """``sum_p pref_p [f/(delta + z_p) + (1 - f)/(delta - z_p)]`` on one tile.

    ``delta`` (a, b) is omega - (E - E_F), ``f`` (b,) the occupation, ``pole``
    (n_pole, 1, 1).  The one arithmetic of the head: every reader's value of a
    cell is these operations in this order.
    """
    f = f[None, None, :]
    occ_term = f / (delta[None, :, :] + pole)
    emp_term = (1.0 - f) / (delta[None, :, :] - pole)
    return np.sum(pref[:, None, None] * (occ_term + emp_term), axis=0)


@dataclass(frozen=True)
class HeadSigmaDiag:
    """The dynamic q->0 head diagonal Sigma^head_nk(omega), kept as its closed form.

    Sigma^head_nk(omega) = sum_p pref_p [ f_nk / (omega - e_nk + z_p)
                                        + (1 - f_nk) / (omega - e_nk - z_p) ]
    depends on E_nk and f_nk only, so it is evaluated where it is read:
    :meth:`on_shell` at per-state energies (the on-shell Sigma's tables and
    their derivative), ``band_rows`` on ``omega_grid_ry`` (the sampled range,
    for the head-shift log line, and a rank's rows of its own Sigma tile for
    the grid finalize add), ``at_slots`` the omega slots a grid reader
    interpolates between (``sigma_omega_grid_debug``).  Every value is
    ``_head_pole_sum`` of its cell, so the readers agree to the bit.
    ``np.asarray`` evaluates the whole array (one-shot output tables).
    """

    omega_grid_ry: np.ndarray
    enk_ry: np.ndarray            # (nk, nb)
    occupations: np.ndarray       # (nk, nb)
    efermi_ry: float
    poles_ry: np.ndarray
    residues_ry: np.ndarray
    cell_volume: float
    nk_tot: int

    @classmethod
    def build(cls, *, omega_grid_ry, enk_ry, efermi_ry, occupations, poles_ry,
              residues_ry, cell_volume, nk_tot) -> "HeadSigmaDiag":
        omega_grid = np.asarray(omega_grid_ry, dtype=np.float64).reshape(-1)
        enk = np.asarray(enk_ry, dtype=np.float64)
        if enk.ndim != 2:
            raise ValueError("enk_ry must be 2D (nk, nb)")
        occ = np.asarray(occupations, dtype=np.float64)
        if occ.shape == (enk.shape[1],):
            occ = np.broadcast_to(occ[None, :], enk.shape)
        elif occ.shape != enk.shape:
            raise ValueError(
                f"occupations must have shape {(enk.shape[1],)} or "
                f"{enk.shape}, got {occ.shape}")
        poles = np.asarray(poles_ry, dtype=np.complex128).reshape(-1)
        residues = np.asarray(residues_ry).reshape(-1)
        if residues.shape != poles.shape:
            raise ValueError("poles_ry and residues_ry must have the same length")
        return cls(
            omega_grid_ry=omega_grid,
            enk_ry=enk, occupations=occ, efermi_ry=float(efermi_ry),
            poles_ry=poles, residues_ry=residues,
            cell_volume=float(cell_volume), nk_tot=int(nk_tot))

    @property
    def shape(self) -> tuple[int, int, int]:
        return (int(self.omega_grid_ry.size),) + tuple(self.enk_ry.shape)

    ndim = 3
    dtype = np.dtype(np.complex128)

    def band_rows(self, start: int, stop: int) -> np.ndarray:
        """Host (n_omega, nk, stop - start): bands [start, stop)."""
        return compute_complex_pole_head_sigma_diag(
            omega_grid_ry=self.omega_grid_ry,
            enk_ry=self.enk_ry[:, start:stop], efermi_ry=self.efermi_ry,
            occupations=self.occupations[:, start:stop],
            poles_ry=self.poles_ry, residues_ry=self.residues_ry,
            cell_volume=self.cell_volume, nk_tot=self.nk_tot)

    def at_slots(self, slots_s_kn) -> np.ndarray:
        """Host (n_slot, nk, nb): the head at omega index ``slots[s, k, n]``."""
        slots = np.asarray(slots_s_kn)
        if slots.shape[1:] != self.enk_ry.shape:
            raise ValueError(
                f"omega slots must be (n_slot,) + {self.enk_ry.shape}, got "
                f"{slots.shape}")
        out = np.zeros(slots.size, dtype=np.complex128)
        if self.poles_ry.size == 0 or slots.size == 0:
            return out.reshape(slots.shape)
        eps_rel = self.enk_ry - self.efermi_ry
        delta = (self.omega_grid_ry[slots] - eps_rel[None, :, :]).reshape(1, -1)
        f = np.broadcast_to(self.occupations[None, :, :], slots.shape).reshape(-1)
        pref = self.residues_ry / (self.cell_volume * float(self.nk_tot))
        pole = self.poles_ry[:, None, None]
        step = _head_cell_limit(self.poles_ry.size)
        for i in range(0, slots.size, step):
            cells = slice(i, i + step)
            out[cells] = _head_pole_sum(delta[:, cells], f[cells], pole, pref)[0]
        return out.reshape(slots.shape)

    def on_shell(self, omega_kn_ry) -> tuple[np.ndarray, np.ndarray]:
        """``(value, dvalue/domega)`` host (nk, nb) at per-state ``omega_kn_ry``.

        The on-shell reader (``ppm_sigma.OnShellSigma.with_head``): the value
        is :func:`_head_pole_sum` of each cell, the arithmetic of every other
        reader; the derivative is its exact omega derivative,
        ``-sum_p pref_p [f/(delta + z_p)^2 + (1 - f)/(delta - z_p)^2]``.
        """
        omega = np.asarray(omega_kn_ry, dtype=np.float64)
        if omega.shape != self.enk_ry.shape:
            raise ValueError(f"on-shell energies must be {self.enk_ry.shape}, got {omega.shape}")
        value = np.zeros(omega.size, dtype=np.complex128)
        deriv = np.zeros(omega.size, dtype=np.complex128)
        if self.poles_ry.size:
            delta = (omega - (self.enk_ry - self.efermi_ry)).reshape(1, -1)
            f = self.occupations.reshape(-1)
            pref = self.residues_ry / (self.cell_volume * float(self.nk_tot))
            pole = self.poles_ry[:, None, None]
            step = _head_cell_limit(self.poles_ry.size)
            for i in range(0, omega.size, step):
                cells = slice(i, i + step)
                d, fc = delta[:, cells], f[cells][None, None, :]
                denom_p = d[None, :, :] + pole
                denom_m = d[None, :, :] - pole
                occ_term = fc / denom_p
                emp_term = (1.0 - fc) / denom_m
                value[cells] = np.sum(pref[:, None, None] * (occ_term + emp_term), axis=0)[0]
                deriv[cells] = -np.sum(pref[:, None, None] * (
                    occ_term / denom_p + emp_term / denom_m), axis=0)[0]
        return value.reshape(omega.shape), deriv.reshape(omega.shape)

    def select_k(self, select_rows) -> "HeadSigmaDiag":
        """The head on the k rows ``select_rows`` keeps (a leading-axis selector)."""
        return replace(
            self, enk_ry=np.asarray(select_rows(self.enk_ry)),
            occupations=np.asarray(select_rows(np.ascontiguousarray(self.occupations))))

    def __array__(self, dtype=None, copy=None):
        full = self.band_rows(0, int(self.enk_ry.shape[1]))
        return full if dtype is None else full.astype(dtype, copy=False)


def format_head_diagnostics(head: HeadGNParams, cell_volume: float) -> str:
    """Return a short multiline diagnostic summary for the scalar head fit."""

    lines = [
        "",
        "-" * 72,
        "  HEAD CORRECTION (scalar GN, separate from ISDF body)",
        "-" * 72,
        f"  v(q→0)             = {head.vc0:12.3f} a.u.",
        f"  W^c(q→0, ω=0)      = {head.wc_head_0:12.3f} a.u.",
        f"  W^c(q→0, ω=iωp)    = {head.wc_head_iwp:12.3f} a.u.  [ωp={head.omega_p:.4f} Ry]",
        f"  Ω_h²               = {head.omega_h_sq:12.6f} Ry²",
        f"  Ω_h                = {head.omega_h:12.6f} Ry  ({head.omega_h * RYD_TO_EV:.6f} eV)",
        f"  B_h                = {head.B_h:12.6f} Ry² · a.u.",
        f"  R_h                = {head.R_h:12.6f} Ry · a.u.",
    ]
    _poles_ry = getattr(head, "poles_ry", None)
    if _poles_ry is not None and len(_poles_ry) > 0:
        p_lo = min(_poles_ry)
        p_hi = max(_poles_ry)
        lines.append(
            f"  2D WS poles        = {len(_poles_ry)} poles "
            f"[{p_lo:.4f}..{p_hi:.4f}] Ry ({p_lo * RYD_TO_EV:.2f}..{p_hi * RYD_TO_EV:.2f} eV)"
        )
    if abs(head.omega_h) > 1.0e-30:
        lines.append(
            f"  R_h / (Ω_h · vol)  = {head.R_h / (head.omega_h * cell_volume):12.6e} (Ry)"
        )
    else:
        lines.append("  R_h / (Ω_h · vol)  = 0.0 (degenerate)")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
#  Rank-1 head injection in the (μ, ν) ISDF basis at q=0
# ---------------------------------------------------------------------------
#
# ``compute_vcoul`` zeroes the ``G=G'=0`` element of ``v(q+G)`` at q=0 to
# avoid the divergence; the BGW-equivalent mini-BZ-averaged value is the
# scalar ``vhead = v_h``.  In the centroid basis the missing piece factors as
#
#     ΔV_{q=0,μν} = (v_h / V_cell) · ζ̄(0, μ, G=0) · ζ(0, ν, G=0)
#                 = (v_h / V_cell) · conj(G0[μ]) · G0[ν]            (rank 1)
#
# The ``1/V_cell`` factor matches the LORRAX storage convention for
# ``V_qmunu`` / ``W_qmunu``.  Conjugation lands on ``μ`` because
# ``V_{qμν} = Σ_GG' ζ*(q,μ,G) v(G,G') ζ(q,ν,G')``.


def _head_rank1_scalars(vhead, whead, cell_volume, omega_index, dtype):
    """Resolve (v_scalar, w_scalar) = (head / V_cell) as host scalars for a rank-1 update."""
    inv_V = 1.0 / float(cell_volume)
    np_dtype = np.dtype(dtype)
    if vhead is None:
        v_scalar = None
    else:
        v_val = gather_to_host(vhead) if isinstance(vhead, jax.Array) else vhead
        v_scalar = np.asarray(complex(np.asarray(v_val).reshape(-1)[0]) * inv_V, dtype=np_dtype)
    if whead is None:
        return v_scalar, None
    w_raw = gather_to_host(whead) if isinstance(whead, jax.Array) else whead
    whead_arr = np.asarray(w_raw, dtype=np.complex128)
    w_val = whead_arr if whead_arr.ndim == 0 else whead_arr[omega_index]
    return v_scalar, np.asarray(complex(w_val) * inv_V, dtype=np_dtype)


def _add_rank1_sharded_impl(arr, g0_X, g0_Y, scalar):
    upd = scalar * (jnp.conj(g0_X)[:, None] * g0_Y[None, :])
    return arr + upd if arr.ndim == 2 else arr.at[:, :, 0, 0, 0].add(upd)


def _add_rank1_both_impl(V_q0, W_q, g0_X, g0_Y, v_scalar, w_scalar):
    g0g0 = jnp.conj(g0_X)[:, None] * g0_Y[None, :]
    return V_q0 + v_scalar * g0g0, W_q.at[:, :, 0, 0, 0].add(w_scalar * g0g0)


@functools.lru_cache(maxsize=2)
def _get_add_rank1_sharded(donate: bool):
    if donate:
        return jax.jit(_add_rank1_sharded_impl, donate_argnums=(0,))
    return jax.jit(_add_rank1_sharded_impl)


@functools.lru_cache(maxsize=2)
def _get_add_rank1_both(donate: bool):
    if donate:
        return jax.jit(_add_rank1_both_impl, donate_argnums=(0, 1))
    return jax.jit(_add_rank1_both_impl)


def apply_q0_head_rank1_sharded(
    V_q0: jnp.ndarray,
    W_q: jnp.ndarray | None,
    g0_X: jnp.ndarray,
    g0_Y: jnp.ndarray,
    vhead: complex | float | None,
    whead: jnp.ndarray | complex | float | None,
    cell_volume: float,
    *,
    omega_index: int = 0,
    donate: bool = False,
):
    """Sharded q=0 head injection — local on every proc; see docs/theory/bispinor-gw.md#head."""
    v_scalar, w_scalar = _head_rank1_scalars(
        vhead, whead, cell_volume, omega_index,
        dtype=(W_q.dtype if W_q is not None else V_q0.dtype))

    has_v = v_scalar is not None
    has_w = W_q is not None and w_scalar is not None
    if has_v and has_w:
        fn = _get_add_rank1_both(bool(donate))
        return fn(V_q0, W_q, g0_X, g0_Y, v_scalar, w_scalar)
    fn = _get_add_rank1_sharded(bool(donate))
    if has_v:
        V_q0 = fn(V_q0, g0_X, g0_Y, v_scalar)
    if has_w:
        # W_q layout: (n_μ, n_ν, nkx, nky, nkz). Add to the q=0 slice only.
        W_q = fn(W_q, g0_X, g0_Y, w_scalar)
    return V_q0, W_q
