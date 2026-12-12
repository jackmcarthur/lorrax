"""Mode-resolved Godby-Needs plasmon-pole model: one shared real pole set per q.

The elementwise GN fit (:func:`gw.minimax_screening.fit_gn_ppm_from_wc_pair`)
fits one pole per ISDF element ``(q, mu, nu)``.  That model depends on the
basis: the same span with rotated centroid functions gives a different
Sigma_c (campaign oracle, ``SIGMA_HIGH_RESULTS.md`` §5c; ~45 meV on the Si
1072-band gap).  This module fits the SAME two samples in the eigenbasis of
the pencil they define, which is covariant under any change of basis
``Z -> Z T`` inside span(Z) (campaign ``THEORY_ADDENDUM.md`` §6).

Model (TRS, per wedge q; Ry).  With ``A = -W_c(0)`` and ``B = -W_c(i w_p)``
(Hermitian; exact RPA gives the Loewner chain ``A >= B >= 0``), solve on the
numerical range of ``A``

    B x_j = lambda_j A x_j,   x_j^dag A x_k = delta_jk,                    (M1)
    Omega_j^2 = w_p^2 lambda_j / (1 - lambda_j),   u_j = A x_j,            (M2)
    W_c(z) ~= sum_j u_j u_j^dag Omega_j^2 / (z^2 - Omega_j^2)
            = sum_j b_j b_j^dag / (z^2 - Omega_j^2),   b_j = Omega_j u_j.  (M3)

(M3) is the scalar tangential store form (docs/theory/tangential-w-model.md
Eq. W 14), so Sigma_c is evaluated by the existing tangential executor
(``gw.mpa.sigma.compute_sigma_c_mpa_omega_grid``, ``sigma_w_model =
"tangential"``) on a device-resident store: no new Sigma kernel.  (M3)
reproduces both samples on the retained range: ``W_c(0) = -sum u u^dag =
-A`` and ``W_c(i w_p) = -sum lambda u u^dag = -B``.  Under ``Z -> Z T``:
``A -> T^dag A T``, ``B -> T^dag B T``, so ``lambda`` is invariant,
``x -> T^-1 x``, ``u -> T^dag u`` and every contraction ``u^dag c`` with a
pair-density coefficient ``c -> T^-1 c`` is invariant.

Numerical policy (documented constants below; each class is counted in the
census, never silently):

* range (covariant, the default when the bare V is given): on the range of V
  (eigenvalues of V above ``MODE_V_RCOND`` times the largest: the structural
  null space of the Coulomb Gram, e.g. centroids beyond the n_G of the Coulomb
  sphere), solve ``A w = sigma V w``; ``sigma`` are the eigenvalues of
  ``1 - eps^-1`` in the Coulomb-orthonormal frame, dimensionless and basis
  independent, and directions with ``sigma <= MODE_SIGMA_THR`` are cut (weight
  reported).  This is the campaign oracle's covariant regularisation
  (``SIGMA_HIGH_RESULTS.md`` §9.1: 3e-9 basis dependence in a PW sphere, against
  1e-5 for a threshold on the eigenvalues of A itself).  Without V the fallback
  cuts the equilibrated spectrum of A (``D A D``, ``D = diag(A)^-1/2``) at
  ``MODE_RCOND`` of its largest: not covariant for directions near the cut.
* ``lambda > 1 - MODE_STATIC_DELTA`` (including Loewner violations
  ``lambda > 1``) is static-like: ``lambda := 1 - MODE_STATIC_DELTA``, i.e.
  the pole is capped at ``Omega_cap = w_p sqrt((1 - delta)/delta)``; the
  static value ``-u u^dag`` is kept exactly.
* ``Omega < MODE_SOFT_OMEGA_RY`` (including violations ``lambda < 0``) is a
  soft mode with residue ``Omega/2 u u^dag`` below the floor: dropped from the poles.
* the cut is data driven: ``MODE_NOISE_FACTOR`` (100) times the samples' measured
  error in the Coulomb frame (spectral norm of their non-invariant part ``(I - P) S``,
  their Loewner violation, the eigensolver resolution ``n eps max sigma``).
* Everything of ``A`` the poles do not carry (the cut subspace, dropped modes) is the
  static remainder, served in the static limit like an invalid elementwise pole
  (``ppm_invalid_mode = static_limit``):

    W_c(z) ~= sum_j b_j b_j^dag / (z^2 - Omega_j^2) + W_c^cut(0),
    W_c^cut(0) = W_c(0) + sum_j u_j u_j^dag,                                 (M4)

  so the model reproduces W_c(0) exactly on the whole block and W_c(i w_p) on the
  resolved subspace.
"""
from __future__ import annotations

import dataclasses
import hashlib

import jax
import jax.numpy as jnp
import numpy as np

from common.log import get_logger
from common.units import RYD_TO_EV

log = get_logger(__name__)

#: Relative cut on the eigenvalues of the equilibrated static sample
#: ``D (-W_c(0)) D``: the numerical null space of span(Z) under the static
#: response.  ~3 decades above the eigensolver's ``n eps`` at N_mu ~ 2000.
MODE_RCOND = 1.0e-10
#: Relative cut on the spectrum of the bare V (its structural null space).
MODE_V_RCOND = 1.0e-12
#: Absolute cut on sigma = eig(1 - eps^-1) in the Coulomb frame (oracle METRIC_THR).
MODE_SIGMA_THR = 1.0e-12
#: The cut is raised to MODE_NOISE_FACTOR x the samples' measured noise floor: the
#: largest Loewner-chain violation in the Coulomb frame, max(0, -eig_min(S_A - S_B),
#: -eig_min(S_B)) with S_X = V^-1/2 X V^-1/2 (exact RPA has 0 <= S_B <= S_A).  A direction
#: with sigma at that floor has a lambda set by noise (delta lambda ~ eps / sigma); keeping
#: sigma > 100 eps bounds it by 1e-2 (oracle §9.4: a PW-like span needs this, ζ spans do not).
MODE_NOISE_FACTOR = 100.0
#: Physical floor of the cut (relative to the largest sigma): weakly screened directions
#: below it are not fitted (their two-sample poles are noise-set, at low Omega inside the
#: QP window); they are served by ``MODE_WEAK`` (config ``ppm_mode_sigma_phys``).
MODE_SIGMA_PHYS = 1.0e-5   # sweep 2026-12-11: smallest value stable vs the next (Si2 1072: 0.00 meV)
#: Treatment of the unfitted subspace: "static" (static limit, the elementwise route's
#: ppm_invalid_mode = static_limit) or "pole" (one non-fitted pole per q at the
#: V^-1-weighted mean Omega of the resolved modes; config ``ppm_mode_weak``).
MODE_WEAK = "static"
#: ``1 - lambda`` below which a mode is static-like and its pole is capped.
MODE_STATIC_DELTA = 1.0e-4
#: Pole frequency (Ry) below which a mode is soft and dropped.
MODE_SOFT_OMEGA_RY = 1.0e-3
#: Eigenvalue given to cut directions so they separate from every retained one.
_CUT_SENTINEL = -1.0e6
PPM_FIT_VALUES = ("elementwise", "modes")


@dataclasses.dataclass(frozen=True)
class GNModeFit:
    """The mode-resolved GN model on the q rows it was fitted on (host arrays).

    ``omega`` (nq, Kmax) float64 Ry, ascending in each row's active prefix,
    0 past ``K``; ``u`` (nq, n_mu_pad, Kmax) complex128, rows in the packed
    centroid order of the inputs, units of W (Ry x basis normalization), 0 on
    pad rows and past ``K``: ``W_c(q, z) = sum_j u_j u_j^dag Omega_j^2 /
    (z^2 - Omega_j^2)``; ``K`` (nq,) int64; ``lam`` (nq, n_mu_pad) the raw
    pencil eigenvalues of each retained direction (NaN on cut / pad slots);
    ``full_rows`` (nq,) the full-zone q of each row; ``census`` the per-class
    counts and weights (:func:`fit_gn_modes`).
    """
    omega: np.ndarray
    u: np.ndarray
    K: np.ndarray
    lam: np.ndarray
    full_rows: np.ndarray
    omega_p: float
    census: dict
    #: (nq, n_mu_pad, n_mu_pad) Ry: the static remainder W_c^cut(0) = W_c(0) - (modes at z = 0),
    #: Eq. (M4), served in the static limit (ppm_invalid_mode = static_limit machinery).
    wc0_cut: np.ndarray | None = None
    #: The wedge (QirrOperator tables, no values) the rows live on; None = full zone.
    q_wedge: object = None
    # PPMOutputs reads these two off the pole model of a GN run.
    probe_hermiticity_residual: float | None = None
    odd_even_residue_ratio: float | None = None

    @property
    def b(self) -> np.ndarray:
        """``b_j = Omega_j u_j`` (nq, n_mu_pad, Kmax), Ry^(3/2): Eq. (M3)."""
        return self.u * self.omega[:, None, :]


def _pencil_modes_fn(n):
    """One jitted (M1)-(M2) kernel per active extent ``n``."""
    from distrib_la import eigh_local

    def run(A, B, rcond):
        A = 0.5 * (A + jnp.conj(A.T))
        B = 0.5 * (B + jnp.conj(B.T))
        d = jnp.real(jnp.diagonal(A))
        dpos = d > 0.0
        s = jnp.where(dpos, 1.0 / jnp.sqrt(jnp.where(dpos, d, 1.0)), 0.0)    # D
        sinv = jnp.where(dpos, jnp.sqrt(jnp.where(dpos, d, 1.0)), 0.0)        # D^-1
        At = s[:, None] * A * s[None, :]
        gam, V = eigh_local(At)
        keep = gam > rcond * jnp.max(gam)
        g_isqrt = jnp.where(keep, 1.0 / jnp.sqrt(jnp.where(keep, gam, 1.0)), 0.0)
        g_sqrt = jnp.where(keep, jnp.sqrt(jnp.where(keep, gam, 0.0)), 0.0)
        Y = (s[:, None] * V) * g_isqrt[None, :]                               # D V g^-1/2
        C = jnp.conj(Y.T) @ B @ Y
        C = 0.5 * (C + jnp.conj(C.T))
        C = C + jnp.diag(jnp.where(keep, 0.0, _CUT_SENTINEL))
        lam, U = eigh_local(C)
        u = (sinv[:, None] * V) @ (g_sqrt[:, None] * U)                       # D^-1 V g^1/2 U
        retained = lam > 0.5 * _CUT_SENTINEL
        trace_a = jnp.sum(jnp.where(dpos, d, 0.0))
        herm = (jnp.linalg.norm(A - jnp.conj(A.T)), jnp.linalg.norm(B - jnp.conj(B.T)))
        return lam, u, retained, trace_a, jnp.sum(~keep), herm
    del n
    return jax.jit(run)


def _pencil_metric_fn(n):
    """The covariant (M1)-(M2) kernel: the range of ``A`` cut on ``A w = sigma V w``."""
    from distrib_la import eigh_local

    def run(A, B, V, DA, DB, v_rcond, s_thr, noise_factor, sigma_phys):
        A = 0.5 * (A + jnp.conj(A.T))
        B = 0.5 * (B + jnp.conj(B.T))
        V = 0.5 * (V + jnp.conj(V.T))

        def spec(X):                                     # spectral norm of a Hermitian X
            ev = eigh_local(0.5 * (X + jnp.conj(X.T)))[0]
            return jnp.maximum(jnp.abs(ev[0]), jnp.abs(ev[-1]))
        nu, P = eigh_local(V)
        kv = nu > v_rcond * jnp.max(nu)
        Vm = P * jnp.where(kv, 1.0 / jnp.sqrt(jnp.where(kv, nu, 1.0)), 0.0)[None, :]
        S_raw = jnp.conj(Vm.T) @ A @ Vm                                       # V-frame A
        S_raw = 0.5 * (S_raw + jnp.conj(S_raw.T))
        S_b = jnp.conj(Vm.T) @ B @ Vm                                         # V-frame B
        S_b = 0.5 * (S_b + jnp.conj(S_b.T))
        # The samples' measured error in the Coulomb frame (V-null rows are 0 here):
        # their Loewner-chain violation and their non-invariant part (I - P) S.
        loewner = jnp.maximum(0.0, -jnp.minimum(eigh_local(S_raw - S_b)[0][0],
                                                eigh_local(S_b)[0][0]))
        asym = jnp.maximum(spec(jnp.conj(Vm.T) @ DA @ Vm), spec(jnp.conj(Vm.T) @ DB @ Vm))
        S = S_raw + jnp.diag(jnp.where(kv, 0.0, _CUT_SENTINEL))
        sig, Q = eigh_local(S)
        eig_floor = n_dim * jnp.finfo(jnp.float64).eps * jnp.max(sig)   # eigensolver resolution
        noise = jnp.maximum(jnp.maximum(loewner, asym), eig_floor)
        thr = jnp.maximum(jnp.maximum(s_thr, noise_factor * noise), sigma_phys * jnp.max(sig))
        keep = sig > thr
        Y = (Vm @ Q) * jnp.where(keep, 1.0 / jnp.sqrt(jnp.where(keep, sig, 1.0)), 0.0)[None, :]
        C = jnp.conj(Y.T) @ B @ Y                                             # Y^dag A Y = 1
        C = 0.5 * (C + jnp.conj(C.T)) + jnp.diag(jnp.where(keep, 0.0, _CUT_SENTINEL))
        lam, U = eigh_local(C)
        u = A @ (Y @ U)                                                       # u = A x, x = Y U
        retained = lam > 0.5 * _CUT_SENTINEL
        trace_a = jnp.sum(jnp.maximum(jnp.real(jnp.diagonal(A)), 0.0))
        wv = jnp.sum(jnp.abs(jnp.conj(Vm.T) @ u) ** 2, axis=0)              # u^dag V^-1 u (covariant)
        return lam, u, retained, trace_a, jnp.sum(~keep), (loewner, asym, eig_floor, thr, wv)
    n_dim = float(n)
    return jax.jit(run)


_PENCIL_FNS: dict = {}
_METRIC_FNS: dict = {}


def pencil_modes(A, B, *, V=None, rcond: float = MODE_RCOND,
                 v_rcond: float = MODE_V_RCOND, sigma_thr: float | None = None,
                 noise_factor: float | None = None, sigma_phys: float | None = None,
                 DA=None, DB=None, extra=None):
    """Eqs. (M1)-(M2) on one q's active block.

    Parameters
    ----------
    A, B : (n, n) complex, Ry — ``-W_c(0)`` and ``-W_c(i w_p)`` on the logical
        centroids (Hermitian up to rounding; Hermitized here).
    V : (n, n) complex, Ry, optional — the bare Coulomb matrix on the same block:
        selects the covariant range cut (``sigma > sigma_thr`` on ``A w = sigma V w``,
        on the range of V above ``v_rcond``).  None: the equilibrated cut ``rcond``.
    noise_factor : with V, the sigma cut is ``max(sigma_thr, noise_factor * noise)``
        (:data:`MODE_NOISE_FACTOR`), ``noise`` the largest of the samples' measured errors in
        the Coulomb frame: their Loewner violation, the spectral norm of their
        non-invariant parts ``DA``, ``DB`` (``(I - P) A``, ``(I - P) B``; zero if not given)
        and the eigensolver resolution ``n eps max(sigma)``.
    sigma_phys : with V, the physical floor of the cut, ``sigma_phys * max(sigma)``
        (:data:`MODE_SIGMA_PHYS`): weakly screened directions below it are not fitted.
    DA, DB : (n, n), optional — the samples' non-invariant parts on the same block.
    extra : optional dict, receives ``loewner``, ``asym``, ``eig_floor`` and the applied
        ``sigma_cut`` (metric path).

    Returns
    -------
    lam : (n,) float64 — pencil eigenvalues, ascending; cut directions carry
        ``_CUT_SENTINEL`` (filter with ``retained``).
    u : (n, n) complex128 — columns ``u_j = A x_j`` (zero on cut directions),
        ``sum_j u_j u_j^dag = A`` on the retained range.
    retained : (n,) bool.
    trace_a : float — ``tr A`` (the census's weight unit).
    n_cut : int.
    """
    n = int(np.shape(A)[0])
    noise_factor = MODE_NOISE_FACTOR if noise_factor is None else noise_factor
    sigma_thr = MODE_SIGMA_THR if sigma_thr is None else sigma_thr
    sigma_phys = MODE_SIGMA_PHYS if sigma_phys is None else sigma_phys
    if V is None:
        fn = _PENCIL_FNS.get(n)
        if fn is None:
            fn = _PENCIL_FNS[n] = _pencil_modes_fn(n)
        out = fn(jnp.asarray(A, jnp.complex128), jnp.asarray(B, jnp.complex128),
                 jnp.asarray(float(rcond), jnp.float64))
    else:
        fn = _METRIC_FNS.get(n)
        if fn is None:
            fn = _METRIC_FNS[n] = _pencil_metric_fn(n)
        out = fn(jnp.asarray(A, jnp.complex128), jnp.asarray(B, jnp.complex128),
                 jnp.asarray(V, jnp.complex128),
                 jnp.asarray(0.0 if DA is None else DA, jnp.complex128) * jnp.ones((n, n)),
                 jnp.asarray(0.0 if DB is None else DB, jnp.complex128) * jnp.ones((n, n)),
                 jnp.asarray(float(v_rcond), jnp.float64),
                 jnp.asarray(float(sigma_thr), jnp.float64),
                 jnp.asarray(float(noise_factor), jnp.float64),
                 jnp.asarray(float(sigma_phys), jnp.float64))
    lam, u, retained, trace_a, n_cut, info = jax.device_get(out)
    if extra is not None and V is not None:
        extra.update(loewner=float(info[0]), asym=float(info[1]), eig_floor=float(info[2]),
                     sigma_cut=float(info[3]), weight_v=np.asarray(info[4], np.float64))
    return (np.asarray(lam, np.float64), np.asarray(u, np.complex128),
            np.asarray(retained, bool), float(trace_a), int(n_cut))


def mode_poles(lam, omega_p: float, *, static_delta: float = MODE_STATIC_DELTA,
               soft_omega_ry: float = MODE_SOFT_OMEGA_RY):
    """Eq. (M2) with the static-like cap and the soft drop: ``(omega, keep, cls)``.

    ``lam`` (n,) retained pencil eigenvalues; ``omega`` (n,) Ry (0 where
    dropped); ``keep`` (n,) bool; ``cls`` dict of boolean masks ``neg``
    (lambda < 0, Loewner violation), ``soft`` (0 <= Omega < floor), ``over``
    (lambda > 1, Loewner violation), ``static`` (lambda >= 1 - delta, capped,
    includes ``over``), ``ok`` (the rest).
    """
    lam = np.asarray(lam, np.float64)
    wp2 = float(omega_p) ** 2
    lam_soft = soft_omega_ry ** 2 / (wp2 + soft_omega_ry ** 2)
    lam_cap = 1.0 - float(static_delta)
    neg = lam < 0.0
    soft = (~neg) & (lam < lam_soft)
    over = lam > 1.0
    static = lam >= lam_cap
    ok = ~(neg | soft | static)
    keep = ok | static
    lc = np.clip(lam, lam_soft, lam_cap)
    omega = np.where(keep, np.sqrt(wp2 * lc / (1.0 - lc)), 0.0)
    return omega, keep, dict(neg=neg, soft=soft, over=over, static=static, ok=ok)


def _remainder_eigh(R):
    """Eigenpairs of the Hermitian static remainder through the eigensolver owner."""
    from distrib_la import eigh_local
    ev, Q = jax.device_get(eigh_local(jnp.asarray(R, jnp.complex128)))
    return np.asarray(ev, np.float64), np.asarray(Q, np.complex128)


def _host_row(x, iq):
    """Row ``iq`` of a (nq, n, n) operand on every process's host."""
    if isinstance(x, np.ndarray):
        return x[iq]
    from common.collectives import gather_to_host
    return gather_to_host(x[iq])


def _agree_across_processes(arr):
    """Process 0's copy on every process: the eigensolver's output is placed as one
    global array, so every process must hold bit-identical host values."""
    from common.collectives import process_count
    if process_count() <= 1:
        return arr
    from jax.experimental import multihost_utils
    return np.asarray(multihost_utils.broadcast_one_to_all(arr), dtype=arr.dtype)


def little_group_projector(meta, sym, mesh_xy, full_rows):
    """The tangential Sigma consumer's parent projection, one q row at a time.

    ``gw.mpa.sigma._tangential_panel_realizer`` (little-group Reynolds average over every
    authorized stabilizer of each parent q, fused with the fixed-q TRS average
    ``(W + W^T)/2`` on self-negative q), built from the same tables and header fields the
    mode store gets (:func:`resident_mode_model`).  The average is per parent q, so it is
    row separable: returns ``project(iq, F_row) -> P F_row`` for one (n_packed, n_packed)
    host row of wedge row ``iq`` in the packed order (one realizer per row, cached), or
    ``None`` when ``full_rows`` are not the run's raw parents (the store refuses those).
    """
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local, gather_to_host
    from file_io.tangential_store import _IDENTITY_KEYS, _metadata
    from .mpa.sigma import _tangential_panel_realizer
    from .tangential_screening import _tangential_tables

    basis = meta.mu_basis
    if mesh_xy != basis.mesh_xy:
        raise ValueError("GATE gn_modes_mesh: the Sigma mesh must be meta.mu_basis.mesh_xy")
    tables = _tangential_tables(meta, sym, basis.canonical_indices, basis.lattice)
    rows = np.asarray(full_rows, np.int64)
    if not np.array_equal(np.asarray(tables["q_irr_full_idx"], np.int64), rows):
        return None
    header = _metadata(meta, tables, dict(operator_realization="little-group-reynolds-v1"),
                       {key: "gn-modes-projector" for key in _IDENTITY_KEYS}, ordered=False)
    sharding = NamedSharding(basis.mesh_xy, P(None, "x", "y"))
    realizers = {}

    def project(iq, field_row):
        iq = int(iq)
        if iq not in realizers:
            realizers[iq] = _tangential_panel_realizer(meta, header, (iq, iq + 1),
                                                       mesh_xy=basis.mesh_xy)
        f = device_put_process_local(np.ascontiguousarray(np.asarray(field_row)[None]), sharding)
        out = realizers[iq](f, jnp.swapaxes(f, -1, -2))[0]
        return gather_to_host(out)[0]
    return project


def _rel_change(pf, f):
    """``|P F - F|_F / |F|_F`` of one host row."""
    return float(np.linalg.norm(pf - f) / max(np.linalg.norm(f), 1e-300))


def fit_gn_modes(Wc0_q, Wci_q, omega_p: float, *, V_q=None, metric_q=None, active_mask=None,
                 n_mu_logical=None, project=None, q_wedge=None, sigma_phys=None, weak=None,
                 full_rows=None, q_star=None, rcond: float = MODE_RCOND,
                 static_delta: float = MODE_STATIC_DELTA,
                 soft_omega_ry: float = MODE_SOFT_OMEGA_RY, print_fn=None) -> GNModeFit:
    """Mode-resolved GN fit (Eqs. M1-M3) of every q row.

    Parameters
    ----------
    Wc0_q, Wci_q : (nq, n_mu_pad, n_mu_pad) complex, Ry — ``W^c(0) = W(0) - V`` and
        ``W^c(i omega_p)`` on the same q rows and packed centroid order (global
        jax arrays at ``P(None, 'x', 'y')`` or host arrays).  Time reversal is
        required (Hermitian samples); the caller refuses broken TR.
    V_q : optional, same shape: the bare V; when given, ``Wc0_q``/``Wci_q`` are the
        full W(0), W(i omega_p) and W^c = W - V is formed one q row at a time on
        the host (no extra device field), and V is the metric of the covariant range
        cut (:func:`pencil_modes`).
    metric_q : optional, same shape: the Coulomb metric when ``Wc0_q``/``Wci_q`` are
        already W^c (no subtraction); None with ``V_q`` None selects the
        equilibrated, non-covariant cut.
    omega_p : the probe's imaginary frequency, Ry.
    active_mask : (n_mu_pad,) bool, the logical centroid slots of the packed
        carrier (default: the prefix ``n_mu_logical``).
    project : optional ``project(iq, F_row) -> P F_row`` on one (n_pad, n_pad) host row, the
        Sigma consumer's own parent projection (:func:`little_group_projector`; a per-q
        little-group Reynolds average, so row separable).  Given, the fit runs on the
        projected samples ``P(W^c(0))``, ``P(W^c(i omega_p))`` with metric ``P(V)``, so the
        fitted model is little-group / fixed-q invariant and the consumer's projection of
        it is the identity; the samples' asymmetry ``|P F - F|_F / |F|_F`` (max over q)
        is recorded in ``census['input_asymmetry']`` and their non-invariant parts set the
        error-based cut (:func:`pencil_modes`).
        To first order in that asymmetry this is the model the consumer evaluates anyway
        (the fit is covariant, so ``f(P A, P B) = P f(A, B) + O(asym^2)``).
    full_rows : (nq,) the full-zone q index of each row (carried to the store).
    q_star : (nq,) star sizes, the census's full-zone weights (default 1).

    Returns
    -------
    :class:`GNModeFit`; ``census`` holds full-zone (star-weighted) counts of the
    classes of :func:`mode_poles` plus ``cut``, their static weights as fractions
    of ``sum_q tr A_q`` (Euclidean; a diagnostic, not a basis invariant), the
    extreme raw lambdas and the kept Omega range.
    """
    nq, n_pad = int(Wc0_q.shape[0]), int(Wc0_q.shape[1])
    acc = GNModeFitAccumulator(
        nq, n_pad, omega_p, active_mask=active_mask, n_mu_logical=n_mu_logical,
        full_rows=full_rows, q_star=q_star, rcond=rcond, static_delta=static_delta,
        soft_omega_ry=soft_omega_ry, project=project, q_wedge=q_wedge,
        sigma_phys=sigma_phys, weak=weak,
        range_cut=("metric" if (V_q is not None or metric_q is not None) else "equilibrated"))
    for iq in range(nq):
        acc.add_row(iq, _host_row(Wc0_q, iq), _host_row(Wci_q, iq),
                    V_row=None if V_q is None else _host_row(V_q, iq),
                    metric_row=None if metric_q is None else _host_row(metric_q, iq))
    return acc.finish(print_fn=print_fn)


class GNModeFitAccumulator:
    """:func:`fit_gn_modes` one q row at a time (the host-staged fused fit's form).

    Rows may arrive in any order, each exactly once; :meth:`finish` assembles
    the same :class:`GNModeFit` (bit for bit) as :func:`fit_gn_modes` on the
    stacked rows.  ``range_cut``: ``"metric"`` when the rows carry V (or a
    metric), ``"equilibrated"`` otherwise (census label only).  ``project``,
    ``q_wedge``, ``sigma_phys``, ``weak``: as :func:`fit_gn_modes`; every per-row
    step (projection, error-based and physical cut, weak treatment, static
    remainder Eq. M4) happens in :meth:`add_row`, the census in :meth:`finish`.
    """

    def __init__(self, nq: int, n_pad: int, omega_p: float, *, active_mask=None,
                 n_mu_logical=None, full_rows=None, q_star=None,
                 rcond: float = MODE_RCOND, static_delta: float = MODE_STATIC_DELTA,
                 soft_omega_ry: float = MODE_SOFT_OMEGA_RY, range_cut: str = "metric",
                 project=None, q_wedge=None, sigma_phys=None, weak=None):
        self.nq, self.n_pad, self.omega_p = int(nq), int(n_pad), float(omega_p)
        if active_mask is None:
            n_log = n_pad if n_mu_logical is None else int(n_mu_logical)
            active_mask = np.arange(n_pad) < n_log
        self.act = np.flatnonzero(np.asarray(active_mask, bool))
        self.stars = np.ones(nq) if q_star is None else np.asarray(q_star, np.float64)
        self.rows = np.arange(nq) if full_rows is None else np.asarray(full_rows, np.int64)
        self.rcond, self.static_delta, self.soft_omega_ry = rcond, static_delta, soft_omega_ry
        self.range_cut = range_cut
        self.project, self.q_wedge = project, q_wedge
        self.sigma_phys = float(MODE_SIGMA_PHYS if sigma_phys is None else sigma_phys)
        self.weak = MODE_WEAK if weak is None else str(weak)
        if self.weak not in ("static", "pole"):
            raise ValueError(f"ppm_mode_weak: got {self.weak!r}; want static | pole")
        self._row = [None] * self.nq

    def add_row(self, iq: int, Wc0_row, Wci_row, *, V_row=None, metric_row=None):
        """Fit q row ``iq`` from its (n_pad, n_pad) samples (host or device arrays).

        With ``V_row`` the samples are full W and ``W^c = W - V`` is formed here."""
        act, iq = self.act, int(iq)
        v_full = None if V_row is None else np.asarray(V_row)
        wc0 = np.asarray(Wc0_row) - (0.0 if v_full is None else v_full)
        wcp = np.asarray(Wci_row) - (0.0 if v_full is None else v_full)
        m_full = v_full if metric_row is None else np.asarray(metric_row)
        asym = DA = DB = None
        if self.project is not None:
            pw0, pwp = self.project(iq, wc0), self.project(iq, wcp)
            pm = None if m_full is None else self.project(iq, m_full)
            asym = dict(wc0=_rel_change(pw0, wc0), wcp=_rel_change(pwp, wcp),
                        v=np.nan if pm is None else _rel_change(pm, m_full))
            DA = (pw0 - wc0)[np.ix_(act, act)]          # the samples' non-invariant parts
            DB = (pwp - wcp)[np.ix_(act, act)]
            wc0, wcp, m_full = pw0, pwp, pm
        A = -wc0[np.ix_(act, act)]
        B = -wcp[np.ix_(act, act)]
        metric = None if m_full is None else m_full[np.ix_(act, act)]
        info = {}
        lam, u, retained, trace_a, n_cut = pencil_modes(
            A, B, V=metric, rcond=self.rcond, sigma_phys=self.sigma_phys, DA=DA, DB=DB,
            extra=info)
        del DA, DB
        lam, u = _agree_across_processes(lam), _agree_across_processes(u)
        lam_r, u_r = lam[retained], u[:, retained]
        omega, keep, cls = mode_poles(lam_r, self.omega_p, static_delta=self.static_delta,
                                      soft_omega_ry=self.soft_omega_ry)
        om_k, u_k = omega[keep], u_r[:, keep]
        n_weak, om_w = 0, np.nan
        # Eq. (M4): the static remainder.  Everything of A the dynamic modes do not carry
        # (the cut subspace, dropped soft / lambda<0 modes) enters Sigma in the static limit,
        # so the model reproduces W_c(0) exactly on the whole block.
        R = A - u_k @ u_k.conj().T
        R = 0.5 * (R + R.conj().T)
        if self.weak == "pole" and om_k.size:
            # (b): one non-fitted pole for the unfitted subspace at the V^-1-weighted mean
            # Omega of the resolved modes (the elementwise fit's fallback_omega analogue);
            # its residues are the remainder's positive spectrum, the rest stays static.
            wv = info.get("weight_v")
            wv = (np.ones(len(lam)) if wv is None else wv)[retained][keep]
            om_w = float(np.sum(wv * om_k) / max(np.sum(wv), 1e-300))
            ev, Q = _remainder_eigh(R)
            pos = ev > 1e-12 * max(float(np.abs(A).max()), 1e-300)     # above roundoff of A
            r = Q[:, pos] * np.sqrt(ev[pos])[None, :]
            n_weak = int(pos.sum())
            om_k = np.concatenate([om_k, np.full(n_weak, om_w)])
            u_k = np.concatenate([u_k, r], axis=1)
            R = R - r @ r.conj().T
            R = 0.5 * (R + R.conj().T)
        self._row[iq] = dict(lam_r=lam_r, u_r=u_r, cls=cls, trace_a=trace_a, n_cut=n_cut,
                             om_k=om_k, u_k=u_k, R=R, n_weak=n_weak, om_w=om_w, info=info,
                             asym=asym)

    def finish(self, print_fn=None) -> GNModeFit:
        missing = [i for i, r in enumerate(self._row) if r is None]
        if missing:
            raise ValueError(f"GNModeFitAccumulator: q rows {missing} were never fitted")
        nq, n_pad, act, stars, rows = self.nq, self.n_pad, self.act, self.stars, self.rows
        omegas, us, lams, wcuts = [], [], [], []
        tallies = {k: 0.0 for k in ("modes", "cut", "neg", "soft", "over", "static", "ok")}
        weights = {k: 0.0 for k in ("cut", "neg", "soft", "over", "static", "ok")}
        trace_total, lam_min, lam_max, per_q = 0.0, np.inf, -np.inf, []
        asyms = []
        for iq in range(nq):
            r = self._row[iq]
            lam_r, u_r, cls, trace_a, n_cut = r["lam_r"], r["u_r"], r["cls"], r["trace_a"], r["n_cut"]
            info = r["info"]
            w = np.sum(np.abs(u_r) ** 2, axis=0)
            s = stars[iq]
            trace_total += s * trace_a
            tallies["modes"] += s * len(act)
            tallies["cut"] += s * n_cut
            weights["cut"] += s * max(trace_a - float(np.sum(w)), 0.0)
            for name, m in cls.items():
                tallies[name] += s * int(np.count_nonzero(m))
                weights[name] += s * float(np.sum(w[m]))
            if lam_r.size:
                lam_min, lam_max = min(lam_min, float(lam_r.min())), max(lam_max, float(lam_r.max()))
            order = np.argsort(r["om_k"], kind="stable")
            omegas.append(r["om_k"][order])
            us.append(r["u_k"][:, order])
            wcut = np.zeros((n_pad, n_pad), np.complex128)
            wcut[np.ix_(act, act)] = -r["R"]
            wcuts.append(wcut)
            weights["remainder"] = weights.get("remainder", 0.0) + s * float(np.real(np.trace(r["R"])))
            if r["asym"] is not None:
                asyms.append(r["asym"])
            lam_row = np.full(n_pad, np.nan)
            lam_row[act[:lam_r.size]] = lam_r          # slot order is spectral, not centroid
            lams.append(lam_row)
            per_q.append(dict(q=int(rows[iq]), K=int(cls["ok"].sum() + cls["static"].sum()),
                              n_cut=n_cut,
                              loewner=info.get("loewner", np.nan), asym=info.get("asym", np.nan),
                              eig_floor=info.get("eig_floor", np.nan),
                              sigma_cut=info.get("sigma_cut", np.nan), n_weak_pole=r["n_weak"],
                              omega_weak=r["om_w"],
                              neg=int(cls["neg"].sum()), over=int(cls["over"].sum()),
                              static=int(cls["static"].sum()), soft=int(cls["soft"].sum()),
                              lam_min=float(lam_r.min()) if lam_r.size else np.nan,
                              lam_max=float(lam_r.max()) if lam_r.size else np.nan))
        K = np.asarray([len(o) for o in omegas], np.int64)
        kmax = int(K.max(initial=0))
        omega_out = np.zeros((nq, kmax))
        u_out = np.zeros((nq, n_pad, kmax), np.complex128)
        for iq in range(nq):
            omega_out[iq, :K[iq]] = omegas[iq]
            u_out[iq][np.ix_(act, np.arange(K[iq]))] = us[iq]
        kept_omega = np.concatenate([o for o in omegas if o.size]) if kmax else np.zeros(0)
        input_asymmetry = (None if not asyms else
                           {k: float(np.nanmax([a[k] for a in asyms])) for k in ("wc0", "wcp", "v")})
        census = dict(
            counts=tallies, weight_fraction={k: v / max(trace_total, 1e-300) for k, v in weights.items()},
            lam_min=lam_min, lam_max=lam_max,
            omega_min_ry=float(kept_omega.min()) if kept_omega.size else np.nan,
            omega_max_ry=float(kept_omega.max()) if kept_omega.size else np.nan,
            range_cut=self.range_cut,
            input_asymmetry=input_asymmetry, weak=self.weak, sigma_phys=self.sigma_phys,
            noise_max=float(np.nanmax([max(p["loewner"], p["asym"], p["eig_floor"])
                                       for p in per_q])) if per_q else np.nan,
            sigma_cut_max=float(np.nanmax([p["sigma_cut"] for p in per_q])) if per_q else np.nan,
            rcond=float(self.rcond), v_rcond=MODE_V_RCOND, sigma_thr=float(MODE_SIGMA_THR),
            static_delta=float(self.static_delta), soft_omega_ry=float(self.soft_omega_ry),
            per_q=per_q)
        fit = GNModeFit(omega=omega_out, u=u_out, K=K, lam=np.asarray(lams), full_rows=rows,
                        omega_p=float(self.omega_p), census=census, wc0_cut=np.stack(wcuts),
                        q_wedge=self.q_wedge)
        if print_fn is not None:
            c, wf = census["counts"], census["weight_fraction"]
            log.info(
                f"  GN-PPM mode fit (ppm_fit = modes): {int(c['modes'])} full-zone directions; "
                f"kept {int(c['ok'] + c['static'])} (static-capped {int(c['static'])}, "
                f"of which lambda>1 {int(c['over'])}); dropped soft {int(c['soft'])}, "
                f"lambda<0 {int(c['neg'])}, cut {int(c['cut'])}; static weight fractions "
                f"cut {wf['cut']:.2e} neg {wf['neg']:.2e} soft {wf['soft']:.2e} "
                f"static {wf['static']:.2e} over {wf['over']:.2e}; lambda in "
                f"[{lam_min:.6e}, {lam_max:.6e}]; Omega in [{census['omega_min_ry']:.4e}, "
                f"{census['omega_max_ry']:.4e}] Ry; sample error (Coulomb frame) max_q "
                f"{census['noise_max']:.2e} -> sigma cut {census['sigma_cut_max']:.2e}; static "
                f"remainder weight {census['weight_fraction'].get('remainder', 0.0):.2e}; "
                f"unfitted subspace (sigma < {census['sigma_phys']:.0e} sigma_max or the error cut) "
                f"-> {self.weak}"
                + ("" if self.weak != "pole" else
                   f" ({sum(p['n_weak_pole'] for p in per_q)} residues at Omega_w in "
                   f"[{np.nanmin([p['omega_weak'] for p in per_q]):.4f}, "
                   f"{np.nanmax([p['omega_weak'] for p in per_q]):.4f}] Ry)"))
            if input_asymmetry is not None:
                a = input_asymmetry
                log.info(f"  GN-PPM mode fit on little-group/fixed-q projected samples: max_q "
                         f"|P F - F|_F/|F|_F = {a['wc0']:.3e} (W_c(0)), {a['wcp']:.3e} (W_c(i w_p)), "
                         f"{a['v']:.3e} (V)")
        return fit


# ---------------------------------------------------------------------------
#  Carrier: the fit as a device-resident scalar tangential store
# ---------------------------------------------------------------------------

def _identity(fit: GNModeFit) -> dict:
    """The store identity (``file_io.tangential_store._IDENTITY_KEYS``): one digest of
    the fitted model for every key — the model is consumed in the map that made it."""
    h = hashlib.sha256()
    for arr in (fit.omega, fit.K, fit.full_rows):
        h.update(np.ascontiguousarray(arr).tobytes())
    tag = "gn-modes:" + h.hexdigest()[:24]
    from file_io.tangential_store import _IDENTITY_KEYS
    return {key: tag for key in _IDENTITY_KEYS}


def resident_mode_model(fit: GNModeFit, meta, sym, mesh_xy, *, eta_ev: float,
                        label: str = "gn_modes"):
    """Write ``fit`` (Eq. M3) as a finalized device-resident scalar tangential model.

    Returns ``(handle, meta_t)``: ``handle = dict(path, identity, digest, K)`` as
    ``gw.tangential_screening.screen_tangential_poles`` returns it, and
    ``meta_t`` a copy of ``meta`` with the Sigma stage's tangential recipe and a
    fresh capacity ledger (``gw.ppm_sigma.fresh_tangential_capacity``).
    """
    from jax.sharding import NamedSharding, PartitionSpec as P
    from file_io.tangential_store import ResidentSectorModel, write_tangential_model
    from common.collectives import device_put_process_local
    from .ppm_sigma import fresh_tangential_capacity
    from .tangential_screening import _tangential_tables

    basis = meta.mu_basis
    if mesh_xy != basis.mesh_xy:
        raise ValueError("GATE gn_modes_mesh: the Sigma mesh must be meta.mu_basis.mesh_xy")
    mesh_xy = basis.mesh_xy        # the store binds its reader to this very object
    tables = _tangential_tables(meta, sym, basis.canonical_indices, basis.lattice)
    qids = np.asarray(tables["q_irr_full_idx"], np.int64)
    if not np.array_equal(qids, np.asarray(fit.full_rows, np.int64)):
        raise ValueError(
            "GATE gn_modes_rows: the fitted q rows are not the raw parents of the "
            f"tangential tables (fit {fit.full_rows.tolist()} vs {qids.tolist()}); "
            "fix: fit on the run's q wedge")
    n_pad = int(fit.u.shape[1])
    if n_pad != int(basis.n_packed):
        raise ValueError(f"GATE gn_modes_rows: fit rows {n_pad} != packed basis {basis.n_packed}")
    py = int(mesh_xy.shape["y"])
    kmax = int(fit.K.max(initial=0))
    kp = max(py, -(-kmax // py) * py)
    nq = int(fit.omega.shape[0])
    b = np.zeros((nq, n_pad, 1, kp), np.complex128)
    b[:, :, 0, :kmax] = fit.b
    poles2 = np.ones((nq, kp), np.float64)
    for iq in range(nq):
        poles2[iq, :fit.K[iq]] = fit.omega[iq, :fit.K[iq]] ** 2
    meta_t = fresh_tangential_capacity(meta, mesh_xy)
    recipe = dict(operator_realization="little-group-reynolds-v1", eta_ev=float(eta_ev),
                  pole_model="gn-ppm-modes-v1", omega_p_ry=float(fit.omega_p),
                  range_cut=fit.census["range_cut"], rcond=fit.census["rcond"],
                  sigma_thr=fit.census["sigma_thr"], static_delta=fit.census["static_delta"],
                  soft_omega_ry=fit.census["soft_omega_ry"])
    meta_t.tangential_recipe = recipe
    identity = _identity(fit)
    target = ResidentSectorModel(mesh_xy, label=label)
    b_dev = device_put_process_local(b, NamedSharding(mesh_xy, P(None, "x", None, "y")))
    header = write_tangential_model(target, b_dev, poles2, np.asarray(fit.K, np.int64),
                                    q_span=(0, nq), meta=meta_t, tables=tables,
                                    recipe=recipe, receipts={"identity": identity})
    del b_dev
    if not header.get("finalized"):
        raise ValueError("GATE gn_modes_store: the resident model did not finalize")
    handle = dict(path=target, identity=identity, digest=header["digest"], K=header["K"])
    return handle, meta_t


#: Largest relative Frobenius difference allowed between the store's own W_c(0)
#: (read back through the tangential readers) and -sum_j u_j u_j^dag of the fit.  A
#: structural error (transposed/conjugated factor, permuted rows, wrong normalization)
#: is O(1e-2..1); the measured residual on Si SOC 4^3 (632 bands) is 4.4e-8, the
#: consumer's little-group / fixed-q projection of a model fitted from samples that are
#: symmetric only to that level (inferred, not separately measured).
READBACK_TOL = 1.0e-5


def model_readback(fit: GNModeFit, handle, meta_t, mesh_xy, *, print_fn=None) -> float:
    """The carrier check: W_c(q, 0) of the written store, read back on the fitted rows by
    the tangential consumer's own synthesis (``gw.mpa.sigma.tangential_static_wc``: factor
    read, canonical->packed order, little-group and fixed-q projections), against
    ``-sum_j u_j u_j^dag`` of the fit (Eq. M3 at z = 0).  A transposed or conjugated
    factor, a q-row or centroid-order mismatch, a wrong ``b`` normalization or a model
    the projections change all fail it.  Returns the max relative Frobenius error and
    stores it in ``fit.census['readback_rel']``; refuses above :data:`READBACK_TOL`.
    """
    from common.collectives import gather_to_host
    from .mpa.sigma import tangential_static_wc
    got = gather_to_host(tangential_static_wc(handle, meta_t, mesh_xy=mesh_xy,
                                              rows=fit.full_rows))
    worst = 0.0
    for iq in range(int(fit.omega.shape[0])):
        u = fit.u[iq, :, :int(fit.K[iq])]
        ref = -(u @ u.conj().T)
        worst = max(worst, float(np.linalg.norm(got[iq] - ref) / max(np.linalg.norm(ref), 1e-300)))
    fit.census["readback_rel"] = worst
    if print_fn is not None:
        log.info(f"  GN-PPM mode store read-back: max_q |W_c,store(0) - W_c,fit(0)|_F / |.|_F = "
                 f"{worst:.3e} (gate {READBACK_TOL:.0e})")
    if not worst <= READBACK_TOL:
        raise ValueError(
            f"GATE gn_modes_readback: the tangential store reads back W_c(0) {worst:.3e} away "
            "from the fit; want the carrier to hold the fitted model")
    return worst


def _static_remainder_sigma(wfns, fit, meta, mesh_xy, plan):
    """Sigma of the static remainder W_c^cut(0) (Eq. M4) in the static limit: the
    ``ppm_invalid_mode = static_limit`` term of the elementwise route
    (:func:`gw.ppm_sigma._compute_invalid_static_sigma`: SX over the occupied bands plus
    the Coulomb hole over the Sigma band sum, i.e. the Omega -> infinity limit of a pole
    with that W_c(0)), on the fit's wedge.  Returns ``(sigma_static, coh_at_counts)``
    as the elementwise route does (``coh_at_counts`` only with band brackets)."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local
    from .ppm_sigma import (_compute_invalid_static_sigma, _diag_to_compat_cube,
                            _invalid_static_coh_by_bracket)
    W = device_put_process_local(np.ascontiguousarray(fit.wc0_cut),
                                 NamedSharding(mesh_xy, P(None, "x", "y")))
    kw = dict(q_wedge=fit.q_wedge, already_masked=True)
    cache, coh_at_counts = {}, None
    try:
        if plan.n_brackets > 1:
            sx = _compute_invalid_static_sigma(wfns, W, None, meta, mesh_xy, coulomb_hole=False,
                                               green_cache=cache, **kw)
            coh = _invalid_static_coh_by_bracket(wfns, W, None, meta, mesh_xy, plan.bounds,
                                                 return_total=True, green_cache=cache, **kw)
            if isinstance(coh, tuple):
                coh_diags, coh_total = coh
                return sx + coh_total, _diag_to_compat_cube(np.cumsum(coh_diags, axis=0))
            return sx, np.cumsum(coh, axis=0)
        return _compute_invalid_static_sigma(wfns, W, None, meta, mesh_xy, coulomb_hole=True,
                                             green_cache=cache, **kw), coh_at_counts
    finally:
        cache.clear()
        W.delete()


def compute_sigma_c_modes_omega_grid(wfns, fit: GNModeFit, meta, sym, mesh_xy, *, config,
                                     plan=None, fixed_quadrature_session=None,
                                     request_for=None, omega_grid_ry=None, print_fn=print):
    """Sigma_c of the mode-resolved GN model through the tangential executor.

    The GN route's frame, branches and band plan
    (:func:`gw.ppm_sigma.compute_sigma_c_ppm_omega_grid`: midgap omega origin,
    ``branches_for_omega_grid``, the band-bracket plan) with the pole source
    replaced by :func:`resident_mode_model`.  The model has no invalid modes
    (static-like ones are capped poles), so there is no static COHSEX term.
    Returns a :class:`gw.ppm_sigma.SigmaOmegaResult`.
    """
    from .mpa.sigma import compute_sigma_c_mpa_omega_grid
    from .ppm_sigma import (SigmaOmegaResult, _mpa_sweep_kwargs, _prepare_energy_only_state,
                            _resolve_ppm_band_plan, assert_gapped_occupations_for_ppm)
    from .ppm_windows import branches_for_omega_grid, resolve_sigma_regularization

    if (request_for is None) == (omega_grid_ry is None):
        raise ValueError("compute_sigma_c_modes_omega_grid: pass request_for or omega_grid_ry")
    s = wfns.slices
    plan = _resolve_ppm_band_plan(wfns, meta, plan, where="ppm_modes band partition")
    enk_full, occ_full = wfns.enk[:, s.full], wfns.occ[:, s.full]
    assert_gapped_occupations_for_ppm(occ_full, print_fn=print_fn)
    reg = resolve_sigma_regularization(
        requested_ry=float(config.sigma.regularization_ev) / RYD_TO_EV,
        ansatz=str(getattr(config.compute_mode, "value", config.compute_mode))).resolved_ry
    handle, meta_t = resident_mode_model(fit, meta, sym, mesh_xy, eta_ev=reg * RYD_TO_EV)
    mesh_xy = meta.mu_basis.mesh_xy
    model_readback(fit, handle, meta_t, mesh_xy, print_fn=print_fn)
    efermi_dev, E_cond, H_val, cond_mask, val_mask = _prepare_energy_only_state(enk_full, occ_full)
    efermi_ry = float(jax.device_get(efermi_dev))
    request = None if request_for is None else request_for(efermi_ry)
    omega_req = omega_grid_ry if request is None else request.frequencies_ry
    branches = branches_for_omega_grid(omega_req, E_cond=E_cond, H_val=H_val,
                                       cond_mask=cond_mask, val_mask=val_mask)
    result = compute_sigma_c_mpa_omega_grid(
        wfns, handle["path"], meta_t, mesh_xy, sigma_w_model="tangential",
        fit_identity=handle["identity"], fit_digest=handle["digest"],
        **_mpa_sweep_kwargs(config.sigma, config.mpa, config.screening.diagrams,
                            efermi_ry=efermi_ry, request=request,
                            omega_grid_ry=None if request is not None else omega_grid_ry,
                            branches=branches, fixed_quadrature_session=fixed_quadrature_session,
                            keep_branches=False, print_fn=print_fn, regularization_width_ry=reg),
        band_brackets=plan.bounds, band_counts=plan.counts, odd_reference=False)
    sigma_c_kij, static_coh_at_counts = result.sigma_c_kij, None
    if fit.wc0_cut is not None and np.any(fit.wc0_cut):
        from .ppm_sigma import _add_static_ppm_term
        sigma_static, static_coh_at_counts = _static_remainder_sigma(
            wfns, fit, meta, mesh_xy, plan)
        sigma_c_kij = _add_static_ppm_term(sigma_c_kij, sigma_static, mesh_xy, result.band_axis)
    return SigmaOmegaResult(
        sigma_c_kij=sigma_c_kij, band_axis=result.band_axis,
        sigma_c_odd_kij=result.sigma_c_odd_kij, band_counts=result.band_counts,
        static_coh_at_counts=static_coh_at_counts, odd_even_residue_ratio=None, efermi_ry=efermi_ry,
        omega_ry=result.omega_ry, omega_ev=result.omega_ev, branches=result.branches)
