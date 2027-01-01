"""Minimax-window helpers for static chi0/W and GN-PPM extraction.

This module is intentionally scoped to the static path first:
- Build a single non-crossing minimax window pair compatible with ``w_isdf.compute_chi0``.
- Reuse existing sharded kernels (no duplicate FFT kernels here).
- Provide Godby-Needs PPM parameter extraction from precomputed chi matrices.

WHAT THIS MODULE IS AFTER THE 2026-08-08 EXTRACTION.  It is the RUNTIME
layer over the ``minimax`` service, and the boundary is the one
``docs/architecture/layers.md`` recorded years ago: the solvers are
``services/minimax/`` now (no catalog and no disk cache remain); what
stays here is everything that knows about physics.  Concretely:

* the three ``solve_*`` wrappers rescale the service's SCALED tables
  (``[1, R]`` for the Laplace families, ``[0, A]`` for the crossing one)
  into Rydberg and name *windows*.  For a Laplace family both the achieved
  error and the requested physical error scale with ``1/x_min``; keeping
  that units conversion here makes this the single physical-window owner;
* ``MinimaxNodes`` and the complex128 / ``time_axis`` convention stay,
  because they are a jax pytree in this package's sign convention and
  keeping them out of the service is what keeps the service jax-free;
* the χ₀/Σ quadrature builders, ``resolve_minimax_energy_reference`` and the
  GN-PPM fit all stay.

Every quadrature the service serves now carries a ``provenance`` string
saying which artifact answered, and the driver prints below say it.
"""

from __future__ import annotations

import concurrent.futures
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache, partial
import math
import os
import sys
import threading
import time

import jax
import jax.numpy as jnp
from jax.experimental import multihost_utils as _mh
import numpy as np

# Path bootstrap; dies with the owner's workspace fix -- see _services.py.
from ffi import _services      # noqa: F401
from common import timing
from common.log import get_logger

log = get_logger(__name__)

from common.collectives import transpose_xy, xy_tile_mesh

_services.ensure_on_path()
import lxkit

import minimax as _mm                                        # noqa: E402
from .minimax_config import MinimaxConfig                     # noqa: E402

#: The ``complex_laplace`` family's selection rule, off the PUBLIC API rather
#: than by `from minimax import beta_selector` -- which is a submodule
#: reach and which `test_layering` refuses, correctly.  The service
#: publishes this module as part of its public surface for exactly this
#: consumer; binding it here keeps the call sites short without spending
#: the public-API rule to do it.


_TINY = 1.0e-12

#: User-ruled GN-PPM variant: coarsen at most the lowest and highest 0.2%
#: of successfully fitted logical matrix elements.  This is a fixed physics
#: policy, not an environment/runtime choice, so its one owner is beside the
#: GN fit.  It is deliberately not strict BGW finite-positive-pole parity;
#: exact scalar panes still plan the reduced support downstream.  The integer
#: form makes both tail budgets exact: ``floor(n_valid / 500)``.
GN_PPM_EXTREME_TAIL_DIVISOR = 500

def _serve_rank0(*, family: str, target: str, range_value: float,
                 error_bound: float, n_max: int, **family_kw):
    """Solve on rank 0 via ``minimax.serve`` and broadcast exact bytes on P > 1.

    Zero cross-run disk caching (owner ruling in ``minimax.serving``): every run
    solves live, but only rank 0 runs the CPU solver and broadcasts the ~2N
    float64 numbers to peers so all ranks share bit-identical quadrature nodes.
    """
    if jax.process_count() <= 1:
        return _mm.serve(
            family=family, target=target, range_value=range_value,
            error_bound=error_bound, n_max=n_max, **family_kw)
    import base64
    from common.collectives import rank0_read
    Provenance = _mm.Provenance
    Quadrature = _mm.Quadrature

    def _solve_on_rank0():
        q = _mm.serve(
            family=family, target=target, range_value=range_value,
            error_bound=error_bound, n_max=n_max, **family_kw)
        nodes = np.ascontiguousarray(q.nodes, dtype=np.float64)
        weights = np.ascontiguousarray(q.weights)
        p = q.provenance
        return {
            "nodes_b64": base64.b64encode(nodes.tobytes()).decode("ascii"),
            "weights_b64": base64.b64encode(weights.tobytes()).decode("ascii"),
            "weights_dtype": str(weights.dtype),
            "family": q.family,
            "target": q.target,
            "range_param": q.range_param,
            "range_value": float(q.range_value),
            "error_bound": float(q.error_bound),
            "max_error": float(q.max_error),
            "kappa0": None if q.kappa0 is None else float(q.kappa0),
            "kappa1": None if q.kappa1 is None else float(q.kappa1),
            "prov": {
                "source": p.source,
                "table_hash": p.table_hash,
                "generator_commit": p.generator_commit,
                "generation_backend": p.generation_backend,
                "certified": bool(p.certified),
            },
        }

    msg = rank0_read(
        f"minimax:{family}:{target}",
        stage=f"minimax.serve/{family}/{target}",
        read=_solve_on_rank0,
    )
    nodes = np.frombuffer(
        base64.b64decode(msg["nodes_b64"]), dtype=np.float64).copy()
    weights = np.frombuffer(
        base64.b64decode(msg["weights_b64"]),
        dtype=np.dtype(msg["weights_dtype"])).copy()
    p = msg["prov"]
    return Quadrature(
        nodes=nodes, weights=weights,
        family=msg["family"], target=msg["target"],
        range_param=msg["range_param"], range_value=float(msg["range_value"]),
        error_bound=float(msg["error_bound"]), max_error=float(msg["max_error"]),
        kappa0=msg["kappa0"], kappa1=msg["kappa1"],
        provenance=Provenance(
            source=p["source"], table_hash=p["table_hash"],
            generator_commit=p["generator_commit"],
            generation_backend=p["generation_backend"],
            certified=bool(p["certified"]),
        ),
    )


def _augment_odd_laplace_rank0(tau, x_min: float, x_max: float, omega_p: float, *, tolerance: float):
    """Run ``minimax.augment_odd_laplace`` on rank 0 and broadcast exact bytes on P > 1 (P1-2)."""
    if jax.process_count() <= 1:
        return _mm.augment_odd_laplace(tau, x_min, x_max, omega_p, tolerance=tolerance)
    import base64
    from common.collectives import rank0_read

    def _solve_on_rank0():
        tau_full, beta, n_extra, err_odd = _mm.augment_odd_laplace(
            tau, x_min, x_max, omega_p, tolerance=tolerance,
        )
        t_arr = np.ascontiguousarray(tau_full, dtype=np.float64)
        b_arr = np.ascontiguousarray(beta, dtype=np.float64)
        e_arr = np.ascontiguousarray(np.asarray([err_odd], dtype=np.float64))
        return {
            "tau_b64": base64.b64encode(t_arr.tobytes()).decode("ascii"),
            "beta_b64": base64.b64encode(b_arr.tobytes()).decode("ascii"),
            "n_extra": int(n_extra),
            "err_odd_b64": base64.b64encode(e_arr.tobytes()).decode("ascii"),
        }

    msg = rank0_read(
        "minimax:augment_odd_laplace",
        stage="minimax.augment_odd_laplace",
        read=_solve_on_rank0,
    )
    tau_full = np.frombuffer(base64.b64decode(msg["tau_b64"]), dtype=np.float64).copy()
    beta = np.frombuffer(base64.b64decode(msg["beta_b64"]), dtype=np.float64).copy()
    err_odd = float(np.frombuffer(base64.b64decode(msg["err_odd_b64"]), dtype=np.float64)[0])
    return tau_full, beta, int(msg["n_extra"]), err_odd


def _response_laplace_rule_rank0(x_min: float, x_max: float, omega_p: float, *,
                                 rel_tol: float, ordered: bool) -> dict:
    """Run ``minimax.response_laplace_rule`` on rank 0 and broadcast exact bytes on P > 1 (P1-2)."""
    if jax.process_count() <= 1:
        return _mm.response_laplace_rule(
            x_min, x_max, np.asarray([1j * omega_p]), rel_tol=rel_tol,
            ordered=bool(ordered), reference_ry=x_min,
        )
    import base64
    from common.collectives import rank0_read

    def _solve_on_rank0():
        rule = _mm.response_laplace_rule(
            x_min, x_max, np.asarray([1j * omega_p]), rel_tol=rel_tol,
            ordered=bool(ordered), reference_ry=x_min,
        )
        t_arr = np.ascontiguousarray(rule["t"], dtype=np.float64)
        pv_arr = np.ascontiguousarray(rule["projection_value"], dtype=np.complex128)
        payload = {
            "t_b64": base64.b64encode(t_arr.tobytes()).decode("ascii"),
            "pv_b64": base64.b64encode(pv_arr.tobytes()).decode("ascii"),
            "pv_shape": [int(s) for s in pv_arr.shape],
            "cert_status": str(rule["certificate"]["status"]),
            "cert_bound": float(rule["certificate"]["maximum_bound"]),
            "node_digest": str(rule["node_digest"]),
        }
        if ordered:
            opv_arr = np.ascontiguousarray(rule["odd_projection_value"], dtype=np.complex128)
            payload["opv_b64"] = base64.b64encode(opv_arr.tobytes()).decode("ascii")
            payload["opv_shape"] = [int(s) for s in opv_arr.shape]
        return payload

    msg = rank0_read(
        "minimax:response_laplace_rule",
        stage="minimax.response_laplace_rule",
        read=_solve_on_rank0,
    )
    out = {
        "t": np.frombuffer(base64.b64decode(msg["t_b64"]), dtype=np.float64).copy(),
        "projection_value": np.frombuffer(
            base64.b64decode(msg["pv_b64"]), dtype=np.complex128,
        ).reshape(tuple(int(s) for s in msg["pv_shape"])).copy(),
        "certificate": {
            "status": msg["cert_status"],
            "maximum_bound": float(msg["cert_bound"]),
        },
        "node_digest": msg["node_digest"],
    }
    if ordered:
        out["odd_projection_value"] = np.frombuffer(
            base64.b64decode(msg["opv_b64"]), dtype=np.complex128,
        ).reshape(tuple(int(s) for s in msg["opv_shape"])).copy()
    return out


def _scaled_laplace_error_bound(x_min: float, target_error: float) -> float:
    """Convert a physical Laplace-kernel tolerance to the ``[1, R]`` units.

    With ``y = x / x_min``, both supported targets have the form

    ``K(x) = f(y) / x_min``.

    Therefore a scaled rule with error ``eps_hat`` has physical error
    ``eps_hat / x_min``.  To honor a caller's physical absolute tolerance
    ``eps_phys``, the minimax service must be asked for
    ``eps_hat <= eps_phys * x_min``.  The reverse conversion is already used
    when the achieved error is stamped on ``LaplaceMinimaxQuadrature``.

    Reject invalid tolerances rather than clipping them: a floor here would
    silently loosen the physical contract for small gaps.
    """

    x_min = float(x_min)
    target_error = float(target_error)
    if not np.isfinite(x_min) or x_min <= 0.0:
        raise ValueError(
            f"x_min must be finite and positive before minimax rescaling; "
            f"got {x_min!r}.")
    if not np.isfinite(target_error) or target_error <= 0.0:
        raise ValueError(
            f"target_error must be a finite positive physical absolute "
            f"tolerance; got {target_error!r}.")
    scaled = target_error * x_min
    if not np.isfinite(scaled) or scaled <= 0.0:
        raise ValueError(
            f"Scaled minimax tolerance is not representable: "
            f"{target_error!r} * {x_min!r} = {scaled!r}.")
    return scaled


def _scalar_to_host_float(a) -> float:
    """Fetch a scalar JAX value in a multihost-safe way."""

    if jax.process_count() > 1:
        arr = jnp.asarray(a)
        # ``process_allgather`` rejects ``tiled=False`` for globally-sharded
        # (non-fully-addressable) inputs:
        #   ValueError: Gathering global non-fully-addressable arrays only
        #               supports tiled=True
        # which aborted every multi-host GN-PPM run in fit_gn_ppm_from_wc_pair.
        # Dispatch is CONDITION-TESTED (same explicit ``is_fully_addressable``
        # branch as ``ppm_windows._to_host_np``), not exception-swallowed: a
        # try/except around the collective converted ANY allgather failure
        # (Gloo/NCCL error, partial-rank abort) into a silent device_get
        # fallback that could return on some ranks while others raised —
        # a rank-desync hazard masking real collective failures (audit
        # fix/zq 2026-07-28).
        # Tiled gathering needs >= 1-D, so promote the scalar first.
        # ``reshape((-1,))[:1]`` rather than ``reshape((1,))``: the latter
        # would raise for any input with size > 1, whereas the historical
        # tiled=False path flattened after gathering and took element 0.
        # Keep that tolerance so this stays a strict bug-fix.
        if not getattr(arr, "is_fully_addressable", True):
            gathered = _mh.process_allgather(arr.reshape((-1,))[:1], tiled=True)
        else:
            gathered = jax.device_get(arr)
        return float(np.asarray(gathered, dtype=np.float64).reshape(-1)[0])
    return float(np.asarray(jax.device_get(a), dtype=np.float64))


# ---------------------------------------------------------------------------
#  THE SOLVERS LEFT THIS MODULE (2026-08-08); THE CATALOG AND THE DISK CACHE
#  ARE DELETED (no quadrature rule is stored across runs, 2026-09-28).
#
#  They are `services/minimax/` now, reached through the public API as `_mm`.  What
#  used to sit here was ~190 lines carrying six `except Exception:` handlers
#  that turned every lookup failure -- a missing catalog, an unreadable
#  table, a malformed entry, a failed cache write -- into the same silent
#  `None`, which the code below then read as "no table, solve it yourself"
#  and spent minutes doing, uncertified, with nothing in the log to say so.
#  The service replaces each of those with a value the caller can see, and
#  every rule it serves now announces where it came from.
#
#  WHAT STAYED HERE, and why: the RESCALE.  The public API serves tables in the
#  scaled units the catalog tabulates (`[1, R]` for the Laplace families,
#  `[0, A]` for the crossing one); the three wrappers below divide by
#  `x_min` and name windows in Rydberg.  Keeping that split is what makes
#  the extraction bit-identical by construction rather than by tolerance --
#  the bytes are `np.load`'s, and the arithmetic that follows them is the
#  same arithmetic in the same module.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class MinimaxNodes:
    """τ nodes + weights in complex form, passable to jit as a pytree.

    Both chi0's Laplace quad (real τ → Im(t)=0) and sigma's crossing /
    non-crossing quads (``-1j·τ`` or ``τ/ξ``) live in the same complex128
    storage so one sibling function shape (``minimax_tau_integrate_*``)
    handles both pipelines.
    """

    t: jax.Array       # complex128, shape (n,)
    alpha: jax.Array   # complex128, shape (n,)


jax.tree_util.register_dataclass(
    MinimaxNodes, data_fields=['t', 'alpha'], meta_fields=[])


def _laplace_to_minimax_nodes(
    tau: np.ndarray, alpha: np.ndarray, *, time_axis: str,
) -> MinimaxNodes:
    """Convert a (real τ, real α) Laplace quadrature into complex ``MinimaxNodes``.

    ``time_axis``:
      * ``'real'``      — chi0 Laplace: ``t = τ + 0j``, α cast to complex.
                          exp(-t·ΔE) stays real-valued for real ΔE.
      * ``'imag'``      — sigma Laplace windows (single/a_stripe/b_slab):
                          ``t = -1j·τ``, α cast to complex.
    """
    tau_j = jnp.asarray(np.asarray(tau, dtype=np.float64), dtype=jnp.float64)
    alpha_j = jnp.asarray(np.asarray(alpha, dtype=np.float64), dtype=jnp.float64)
    if time_axis == 'real':
        t = tau_j.astype(jnp.complex128)
    elif time_axis == 'imag':
        t = (-1j) * tau_j.astype(jnp.complex128)
    else:
        raise ValueError(
            f"Unknown time_axis={time_axis!r}; expected 'real' or 'imag'.")
    return MinimaxNodes(t=t, alpha=alpha_j.astype(jnp.complex128))


@dataclass(frozen=True)
class LaplaceMinimaxQuadrature:
    """Quadrature summary for ``1/x`` on ``[x_min, x_max]``."""

    x_min: float
    x_max: float
    tau: np.ndarray
    alpha: np.ndarray
    max_error: float
    #: WHERE THIS RULE CAME FROM, as ``minimax.Provenance.one_line()``
    #: rendered it: the shipped payload path and its hash, or the cache
    #: entry, or "runtime solve, no artifact".  Trailing and defaulted so
    #: every existing construction site is untouched; ``None`` means the
    #: object was built by hand (a test fixture) rather than served.
    provenance: str | None = None
    #: THE ODD KERNEL (ordered particle-hole orientations, magnets only).
    #: ``alpha_odd`` fits ``omega_p/(x^2+omega_p^2)`` on the SAME ``tau``
    #: nodes -- the imaginary part of ``-1/(x+i*omega_p)`` whose real part
    #: ``alpha`` fits.  Present only when the rule was built with
    #: ``with_odd_kernel=True``; the last ``n_odd_extra`` nodes of ``tau``
    #: then carry ``alpha == 0`` (they exist for the odd part alone, so the
    #: even accumulation is numerically the served even rule).  See
    #: ``docs/theory/gn-ppm-nonhermitian.md`` section 2.
    alpha_odd: np.ndarray | None = None
    max_error_odd: float = float("nan")
    n_odd_extra: int = 0
    kappa0: float | None = None

    @property
    def node_count(self) -> int:
        return int(self.tau.shape[0])

    def to_minimax_nodes(self, *, time_axis: str) -> MinimaxNodes:
        """Return ``MinimaxNodes`` in the caller's sign convention.

        See ``_laplace_to_minimax_nodes`` for the set of accepted
        ``time_axis`` values.  The returned pytree is safe to close over
        in a jit or pass as an argument.
        """
        return _laplace_to_minimax_nodes(
            self.tau, self.alpha, time_axis=time_axis)


@dataclass(frozen=True)
class GNPPMFitResult:
    """Fitted pole tensors and their scalar conditioning/cost census."""

    omega_qmunu: jax.Array
    B_qmunu: jax.Array
    valid_qmunu: jax.Array
    unfulfilled_fraction: float
    n_valid: int
    omega_min_raw: float
    omega_max_raw: float
    pair_relative_separation_min: float
    n_tail_low: int = 0
    n_tail_high: int = 0
    omega_min_after: float = float("nan")
    omega_max_after: float = float("nan")
    tail_anchor_omega: float = float("nan")
    #: The ODD residue ``D = (R_+ - R_-)/2`` of the ordered-orientation fit
    #: (``docs/theory/gn-ppm-nonhermitian.md`` section 3),
    #: Hermitian elementwise, zero on dead modes.  ``None`` is the incumbent
    #: single-residue model (``R_+ = R_- = B_qmunu``), the only model a
    #: time-reversal-symmetric deck ever sees.
    B_odd_qmunu: jax.Array | None = None


@timing.timed("gn_ppm.fit")
def fit_gn_ppm_from_wc_pair(
    Wc0_qmunu: jax.Array,
    Wc_probe_qmunu: jax.Array,
    probe_omega: complex,
    *,
    fallback_omega: float,
    n_mu_logical: int,
    q_neg_index: np.ndarray | None = None,
    coarsen_extreme_tails: bool = False,
    ordered_orientations: bool = False,
    print_fn=print,
    mu_active_mask=None,
    q_star=None,
    q_partner=None,
    consume_probe: bool = False,
) -> GNPPMFitResult:
    """Fit GN-PPM pole data elementwise on an already-sharded ``(q,mu,nu)`` tensor pair.

    Parameters
    ----------
    Wc0_qmunu
        ``W^c(0)`` in shape ``(nq,n_rmu,n_rmu)``.
    Wc_probe_qmunu
        ``W^c(z_probe)`` in the same shape/sharding as ``Wc0_qmunu``.
    probe_omega
        Complex probe frequency ``z_probe`` in Ry. For the standard GN fit this is
        purely imaginary, e.g. ``2j``.
    ordered_orientations
        THE MAGNET MODEL.  ``False`` (default) is the incumbent single-residue
        fit, bit-for-bit: ``W^c(z_probe)`` is consumed as given and both pole
        branches share ``B``.  ``True`` splits ``W^c(i*omega_p)`` elementwise
        into its Hermitian half ``h`` (which fixes ``Omega`` and ``B`` through
        the incumbent algebra) and its anti-Hermitian half ``a``, and returns
        the odd residue ``D = i*a*(omega_p^2 + Omega^2)/(2*omega_p)`` in
        ``B_odd_qmunu`` so that the conduction branch of Sigma consumes
        ``R_+ = B + D`` and the valence branch ``R_- = B - D``
        (``docs/theory/gn-ppm-nonhermitian.md`` sections 3-4).
        Requires a purely imaginary probe: at a real probe ``W^c`` is Hermitian
        for any system and the odd residue is unobservable.  On a Hermitian
        input ``D`` is exactly zero and ``Omega``/``B`` agree with the incumbent
        to roundoff (a different XLA program: not bit-identical, which is why
        the caller routes only measured-broken-TR decks here).
    fallback_omega
        Positive real fallback pole in Ry for entries that do not produce a valid
        positive-real ``Omega^2`` estimate.
    n_mu_logical
        Logical centroid count (``meta.n_rmu``).  REQUIRED — the trailing
        (μ, ν) axes may carry the padded extent, and pad modes must be born
        DEAD here: ``Ω = 0``, ``B = 0``, ``valid = False``.  Handing them the
        live-looking fallback Ω instead used to inflate the mode census and
        the masked-Ω window statistics by a pad-extent- (= device-count-)
        dependent amount (docs/architecture/padding.md#pad-extent-invariance).
        Zeroing Ω at birth
        makes every present and future ``Omega_q``/``B_q`` consumer
        structurally pad-safe: the ``Ω > 1e-14`` mode mask excludes pads with
        no mask argument anywhere downstream.  Pass the padded extent
        (all-true mask) when the inputs are unpadded.
    q_neg_index
        Canonical full-grid ``q -> -q`` row permutation from the public
        ``symmetry_maps.q_negation_index`` service, for a full-zone fit.
        Required (or ``q_partner``) only when ``coarsen_extreme_tails`` is
        true; the GN policy uses it together with ``mu <-> nu`` to keep the
        physical four-lane partner orbit atomic and never reconstructs the q
        convention locally.
    q_star, q_partner
        The fit on the q WEDGE (owner, 2026-09-25): ``q_star`` ``(nq,)`` is
        each wedge row's star size (how many full-zone q it unfolds to), so
        every count, quantile and budget equals the full-zone field's that
        Sigma consumes; ``q_partner(mask) -> mask`` returns a lane mask at
        -q (the wedge row and centroid permutation of -q, from the unfold
        tables).  ``None``: a full-zone fit, unit stars and ``q_neg_index``.
    coarsen_extreme_tails
        Apply the user-ruled GN policy to successfully fitted logical modes:
        replace at most the lowest and highest 0.2% of pole frequencies by
        ``fallback_omega`` and recompute ``B = -Wc(0) Omega / 2``.  The
        initial order-statistic boundary is exact-key-group atomic; physical
        partner-orbit closure can further undershoot the budget and can
        distinguish unrelated equal-key lanes.  The fitted-valid mask is
        unchanged.
        This changes the affected finite poles and their ``1/z^2`` moments,
        so it is not strict BGW pole parity.  False is required for HL and
        for low-level parity gates.

    Returns
    -------
    GNPPMFitResult
        Elementwise GN-PPM parameters in the same ``(nq,n_rmu,n_rmu)``
        layout; ``unfulfilled_fraction`` and the census count LOGICAL modes
        only.  The extrema are over valid logical modes; the relative
        separation is ``|Wc(0)-Wc(z)| / max(|Wc(0)|, |Wc(z)|)``.  The fit is
        pure local algebra: no tensor host gathers and no communication
        beyond scalar reductions on the inputs' existing sharding.  When
        tail coarsening is enabled, its exact distributed order statistics
        likewise use scalar reductions only.
    """

    n_mu = int(jnp.asarray(Wc0_qmunu).shape[-1])
    n_log = int(n_mu_logical)
    if not (0 < n_log <= n_mu):
        raise ValueError(
            f"fit_gn_ppm_from_wc_pair: n_mu_logical={n_log} outside "
            f"(0, {n_mu}] for input extent {n_mu}.")

    fallback_host = float(fallback_omega)
    if not np.isfinite(fallback_host) or fallback_host <= 0.0:
        raise ValueError(
            "fit_gn_ppm_from_wc_pair: fallback_omega must be finite and "
            f"positive; got {fallback_omega!r}.")
    _z = jnp.asarray(probe_omega, dtype=jnp.complex128)
    _fb = jnp.asarray(fallback_host, dtype=jnp.float64)
    # The real centroid slots as a traced operand: the run's packed order
    # interleaves its pad slots per shard, so a prefix cannot name them.
    _mask = (None if mu_active_mask is None
             else np.asarray(mu_active_mask, dtype=bool))
    _W0 = jnp.asarray(Wc0_qmunu)
    ordered = bool(ordered_orientations)
    if ordered:
        _zh = complex(probe_omega)
        if (not np.isfinite(_zh.real) or not np.isfinite(_zh.imag)
                or abs(_zh.real) > 0.0 or abs(_zh.imag) == 0.0):
            raise ValueError(
                "GATE gn_ppm_ordered_probe_axis: the ordered probe is not "
                "on the nonzero imaginary axis.\n"
                f"  got:  probe_omega = {probe_omega!r}\n"
                "  want: Re(probe_omega) = 0 and Im(probe_omega) != 0\n"
                "  why:  the odd residue is read from the anti-Hermitian "
                "part of Wc(i*omega_p), which a real or zero probe cannot "
                "carry\n"
                "  doc:  docs/theory/gn-ppm-nonhermitian.md")

    # --- q-CHUNKED EVALUATION (movement-only; see the note above the kernel).
    # Leading axis is the q family; the trailing two are (mu, nu).  One q-slice
    # of the LOCAL (already-sharded) tile is what sizes the arena.
    _nq = int(_W0.shape[0])
    _qneg = None
    _star = (np.ones(_nq, np.int64) if q_star is None
             else np.asarray(q_star, dtype=np.int64).reshape(-1))
    if _star.shape != (_nq,) or np.any(_star < 1):
        raise ValueError(
            f"fit_gn_ppm_from_wc_pair: q_star must be ({_nq},) positive star sizes")
    _qneg = None
    if coarsen_extreme_tails and q_partner is None:
        if q_neg_index is None:
            raise ValueError(
                "fit_gn_ppm_from_wc_pair: q_neg_index (or q_partner) is required "
                "when coarsen_extreme_tails=True.")
        _qneg_raw = np.asarray(q_neg_index)
        if (_qneg_raw.shape != (_nq,)
                or not np.all(np.isfinite(_qneg_raw))
                or not np.array_equal(_qneg_raw, np.rint(_qneg_raw))):
            raise ValueError(
                "fit_gn_ppm_from_wc_pair: q_neg_index must be one finite "
                f"integer row per q; got shape={_qneg_raw.shape} for nq={_nq}.")
        _qneg = _qneg_raw.astype(np.int32)
        if (np.any(_qneg < 0) or np.any(_qneg >= _nq)
                or not np.array_equal(_qneg[_qneg], np.arange(_nq))):
            raise ValueError(
                "fit_gn_ppm_from_wc_pair: q_neg_index must be an involution "
                f"over [0,{_nq}).")
    # The q block from the fixed tile: one q's compiled footprint on the
    # LOCAL (already-sharded) tile against the tile, the same on every
    # process.  The chunking is movement-only (see the sizer), so the fitted
    # values are bit-identical at any q_block; one block when it all fits.
    # The (mu, nu) adjoints move tiles X<->Y by one permute (transpose_xy).
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory
    from runtime.aot_memory import agreed_chunk, cached_compile, compiled_new_bytes
    xy_mesh = xy_tile_mesh(Wc_probe_qmunu)
    _donate_probe = (
        bool(consume_probe)
        and Wc_probe_qmunu is not Wc0_qmunu
        and isinstance(Wc_probe_qmunu, jax.Array)
        and not Wc_probe_qmunu.is_deleted()
        and tuple(Wc_probe_qmunu.shape) == tuple(_W0.shape)
        and Wc_probe_qmunu.dtype == jnp.complex128
        and (
            not isinstance(Wc0_qmunu, jax.Array)
            or Wc_probe_qmunu.sharding.is_equivalent_to(Wc0_qmunu.sharding, Wc0_qmunu.ndim)
        )
    )
    if _donate_probe or _nq == 1:
        _qb = 1
    else:
        kernel = _gn_ppm_fit_kernel_ordered if ordered else _gn_ppm_fit_kernel
        _kargs = (_z, _fb, n_log, _mask) + ((xy_mesh,) if ordered else ())
        _fit_bytes = _gn_ppm_fit_bytes_per_q(kernel, Wc0_qmunu, Wc_probe_qmunu, *_kargs)
        _free = _gn_ppm_fit_free_bytes(_nq, *_fit_bytes)
        _qb = _gn_ppm_fit_q_block(_nq, *_fit_bytes, _free)
    # Price and execute this exact output-carry program, beside the resident
    # supports. The point-kernel estimate above only proposes its fixed block.
    args = (Wc0_qmunu, Wc_probe_qmunu, _z, _fb, _mask,
            jnp.asarray(_star, dtype=jnp.int64))
    fit_fn = _gn_ppm_fit_blocks_donate if _donate_probe else _gn_ppm_fit_blocks
    program = cached_compile(
        fit_fn, *args, q_block=_qb, n_log=n_log,
        ordered=ordered, xy_mesh=xy_mesh)
    device_budget_bytes()
    # memory.room() already agrees the minimum across ranks; agree only the
    # rank-local compiled_new_bytes figure.
    room = int(memory.room())
    need = -agreed_chunk(-compiled_new_bytes(program))
    ranks = int(jax.device_count())
    memory.admit("GN-PPM fit q windows", memory.priced(
        0, f"GN-PPM compiled output carry, q block {_qb}/{_nq}",
        spread=need * ranks, ranks=ranks), room)
    (omega_vals, B_vals, good, a_odd, n_good, n_modes,
     omega_min, omega_max, pair_rel_min) = program(*args)
    if consume_probe:
        ready = tuple(
            x for x in (
                omega_vals, B_vals, good, a_odd, n_good, n_modes,
                omega_min, omega_max, pair_rel_min,
            )
            if x is not None
        )
        jax.block_until_ready(ready)
        del args
        if (Wc_probe_qmunu is not Wc0_qmunu
                and isinstance(Wc_probe_qmunu, jax.Array)
                and not Wc_probe_qmunu.is_deleted()):
            Wc_probe_qmunu.delete()
        Wc_probe_qmunu = None

    fulfilled = n_good / jnp.maximum(n_modes, 1.0)
    # Every host transfer in the fit is a scalar and deliberately outside
    # the kernel: ``_scalar_to_host_float`` gathers, which cannot happen
    # under ``jit``.  The fitted tensors never leave their input sharding.
    n_valid = int(_scalar_to_host_float(n_good))
    unfulfilled = 1.0 - _scalar_to_host_float(fulfilled)
    if n_valid:
        omega_min_host = _scalar_to_host_float(omega_min)
        omega_max_host = _scalar_to_host_float(omega_max)
        pair_rel_min_host = _scalar_to_host_float(pair_rel_min)
    else:
        omega_min_host = omega_max_host = pair_rel_min_host = float("nan")

    n_tail_low = n_tail_high = 0
    omega_min_after = omega_min_host
    omega_max_after = omega_max_host
    tail_anchor = float("nan")
    if coarsen_extreme_tails:
        (omega_vals, B_vals, n_low_j, n_high_j,
         omega_min_after_j, omega_max_after_j,
         tail_anchor_j) = _coarsen_gn_ppm_extreme_tails(
             omega_vals, B_vals, good, Wc0_qmunu, _qneg, _fb,
             tail_divisor=GN_PPM_EXTREME_TAIL_DIVISOR, xy_mesh=xy_mesh,
             q_star=None if q_star is None else tuple(int(v) for v in _star),
             q_partner=q_partner)
        n_tail_low = int(_scalar_to_host_float(n_low_j))
        n_tail_high = int(_scalar_to_host_float(n_high_j))
        if n_valid:
            omega_min_after = _scalar_to_host_float(omega_min_after_j)
            omega_max_after = _scalar_to_host_float(omega_max_after_j)
        tail_anchor = _scalar_to_host_float(tail_anchor_j)
        budget = n_valid // GN_PPM_EXTREME_TAIL_DIVISOR
        if n_tail_low > budget or n_tail_high > budget:
            raise RuntimeError(
                "GATE gn_ppm_extreme_tail_budget: "
                f"gn_ppm_extreme_tail_counts got: low={n_tail_low}, "
                f"high={n_tail_high}; want: each count <= budget={budget} "
                f"({1.0 / GN_PPM_EXTREME_TAIL_DIVISOR:.3%} of valid modes); "
                "why: tail coarsening may alter only its bounded extreme-mode "
                "allocation.")
        if n_valid and (
                omega_min_after < omega_min_host
                or omega_max_after > omega_max_host):
            raise RuntimeError(
                "GATE gn_ppm_extreme_tail_range: omega_support got: "
                f"before=[{omega_min_host}, {omega_max_host}], "
                f"after=[{omega_min_after}, {omega_max_after}]; want: "
                "after support contained in before support; why: tail "
                "coarsening may contract but must never enlarge fitted pole "
                "support.")

    # THE ODD RESIDUE, from the FINAL pole.  ``D = i a (omega_p^2 +
    # Omega^2) / (2 omega_p)`` is a statement about the pole the Sigma
    # kernel will actually evolve, so it is formed after the optional tail
    # policy has re-anchored Omega -- the same order in which ``B`` was
    # recomputed from the anchored pole.  Dead modes (Omega = 0) carry
    # D = 0 exactly, which keeps every downstream ``Omega > 1e-14`` mask
    # sufficient for the odd residue too.
    B_odd_vals = None
    if ordered:
        B_odd_vals = _gn_ppm_odd_residue(a_odd, omega_vals, _z)
        del a_odd

    return GNPPMFitResult(
        omega_qmunu=omega_vals,
        B_qmunu=B_vals,
        valid_qmunu=good,
        unfulfilled_fraction=unfulfilled,
        n_valid=n_valid,
        omega_min_raw=omega_min_host,
        omega_max_raw=omega_max_host,
        pair_relative_separation_min=pair_rel_min_host,
        n_tail_low=n_tail_low,
        n_tail_high=n_tail_high,
        omega_min_after=omega_min_after,
        omega_max_after=omega_max_after,
        tail_anchor_omega=tail_anchor,
        B_odd_qmunu=B_odd_vals,
    )


# ---------------------------------------------------------------------------
# GN-PPM fit q-chunking (size campaign 2026-07-29, ladder notes R32/R33)
#
# MEASURED DEFECT.  At MoS2 4x4 / mu_pad = 24,960 / P = 64 the rank-0 HLO of
# the run that OOMed (job 7879469, module_0914.jit__gn_ppm_fit_kernel) reports
#     allocation 35: size 74.27GiB, preallocated-temp
# against parameters/outputs of only 8.27 GiB total, all correctly sharded
# c128[16,3120,3120] tiles (3120 = mu_pad/p_x).
#
# > CLAIM-DECAY (R37, 2026-07-29).  The original reading of that line -- "32
# > live temporaries because XLA fused only 6 of ~111 full-tile instructions"
# > -- is WRONG, and so is the conclusion that the guard chain does not fuse.
# > XLA:CPU fuses the chain completely: at the reference shape the entry
# > computation contains SEVEN full-tile instructions (2 parameters + 5 kLoop
# > fusions) and ZERO unfused full-tile elementwise ops; the "111" counted
# > instructions INSIDE %fused_computation bodies, which never materialise.
# > The 74.27 GiB was ONE buffer -- the replicated global mode-count mask, see
# > the n_modes note in the kernel -- and it is now gone.  The "32.0x one tile"
# > multiple was the mesh identity p_x^2/2, not a temporary count.
#
# THE FIX IS MOVEMENT-ONLY.  Every operation in the kernel is elementwise in
# the leading (q) axis and the two reductions are exact integer counts, so
# evaluating q in blocks changes evaluation ORDER and PLACEMENT only.  The
# arena falls as 1/n_blocks while the (already-sharded) inputs and outputs stay
# resident.  Nothing about the arithmetic, the guards, or the fitted values
# changes -- and the guards are deliberately NOT touched (see R33 note: a
# finiteness/branch guard that costs scratch is an owner question, not
# something to quietly restructure).
#
# THE BLOCK IS SIZED FROM THE DEVICE POOL (2026-09-24).  A constant multiple
# of the local tile read LOW on the ordered kernel: its X<->Y adjoint costs
# ~194 local tiles per q (CrI3 16x16, mu 3998, P64: q_block 66 of an 8 GiB
# arena compiled to 50.9 GiB and the map ran out of memory).  The footprint of
# one q is now XLA's own memory analysis of the kernel compiled at q = 1, so
# whatever layout the kernel lowers to is priced.
_GN_PPM_FIT_BYTES_PER_Q: dict = {}


def _gn_ppm_fit_bytes_per_q(kernel, Wc0, Wprobe, *args) -> tuple[int, int]:
    """Per-device ``(block_bytes, output_bytes)`` of ONE q through ``kernel``.

    ``block_bytes`` is what a q block holds while it runs (its sliced inputs,
    its temp arena and its outputs), from the kernel compiled at q = 1 on the
    inputs' own sharding; ``output_bytes`` the (q, mu, nu) output carry, on the inputs' LOCAL tile (the outputs keep the
    input layout).  Once per (kernel, tile, layout).
    """
    def one_q(x):
        return jax.ShapeDtypeStruct((1,) + tuple(x.shape[1:]), x.dtype,
                                    sharding=getattr(x, "sharding", None))
    key = (kernel.__name__, tuple(Wc0.shape[1:]), str(getattr(Wc0, "sharding", None)),
           str(getattr(Wprobe, "sharding", None)), args[2], args[3] is None, args[4:])
    if key not in _GN_PPM_FIT_BYTES_PER_Q:
        from runtime.aot_memory import cached_compile
        ma = cached_compile(kernel, one_q(Wc0), one_q(Wprobe), *args).memory_analysis()
        sh = getattr(Wc0, "sharding", None)
        local = int(np.prod((sh.shard_shape(tuple(Wc0.shape)) if sh is not None
                             else tuple(Wc0.shape))[1:]))
        outs = jax.eval_shape(kernel, one_q(Wc0), one_q(Wprobe), *args)
        out = local * sum(int(o.dtype.itemsize) for o in jax.tree_util.tree_leaves(outs)
                          if len(o.shape) == 3)
        _GN_PPM_FIT_BYTES_PER_Q[key] = (
            int(ma.argument_size_in_bytes) + int(ma.temp_size_in_bytes)
            + int(ma.output_size_in_bytes), out)
    return _GN_PPM_FIT_BYTES_PER_Q[key]


def _gn_ppm_fit_free_bytes(nq: int, block_bytes_per_q: int, out_bytes_per_q: int) -> int:
    """The room the fit's q blocks may claim: the fixed tile (``runtime.tiles``),
    or one q when one q is larger, beside the ``nq`` output carry,
    from the shapes alone.

    ``LORRAX_PPM_FIT_ARENA_GIB`` caps it further (a resource cap).
    """
    from runtime.tiles import TILE_BYTES
    free = max(TILE_BYTES, int(block_bytes_per_q)) + int(nq) * int(out_bytes_per_q)
    env = os.environ.get("LORRAX_PPM_FIT_ARENA_GIB", "").strip()
    if env:
        from common.collectives import all_gather_processes
        cap = int(float(env) * 1024 ** 3)
        free = min(free, int(np.min(all_gather_processes(np.asarray(cap, dtype=np.int64)))))
    return int(free)


def _gn_ppm_fit_q_block(nq: int, block_bytes_per_q: int, out_bytes_per_q: int,
                        free_bytes: int) -> int:
    """Largest q block that fits ``free_bytes``, cap ``nq``; one q (with a warning) below that.

    One full output carry is retained; only one block's sliced inputs,
    outputs and temporaries are new beside it.
    """
    room = int(free_bytes) - int(nq) * int(out_bytes_per_q)
    qb = room // max(1, int(block_bytes_per_q))
    if qb < 1:
        from lxkit import memory
        memory.admit("GN-PPM fit q block",
                     memory.priced(int(block_bytes_per_q) + int(nq) * int(out_bytes_per_q),
                                   "closed form"), free_bytes)
    return max(1, min(int(nq), int(qb)))


@jax.jit
def _star_weighted_count(mask, w):
    """``sum(mask)`` with each q row counted ``w[q]`` times (its star size)."""
    # An integer count, summed as one (exact in any order, so the cross-rank part has no
    # topology-dependent rounding; the same float64 value as the float sum of 0/1 x w).
    return jnp.sum(mask.astype(jnp.int64) * w.astype(jnp.int64)[:, None, None]).astype(jnp.float64)


def _coarsen_gn_ppm_tail_mask_impl(
    omega_qmunu,
    valid_qmunu,
    q_neg_index,
    fallback_omega,
    *,
    tail_divisor: int,
    xy_mesh=None,
    q_star=None,
    q_partner=None,
    compute_omega_out: bool = True,
):
    """Single source of truth for GN-PPM extreme-tail order-statistic boundaries & orbit closure.

    Operates purely on ``Omega`` (float64) and ``valid`` (bool) with zero
    dependence on ``Wc0`` or ``B``.  Shared by both resident
    :func:`_coarsen_gn_ppm_extreme_tails` and host-staged
    :func:`_coarsen_gn_ppm_tail_mask`.
    """
    if not isinstance(tail_divisor, jax.core.Tracer):
        if int(tail_divisor) < 2:
            raise ValueError("tail_divisor must be an integer >= 2")

    omega = jnp.asarray(omega_qmunu, dtype=jnp.float64)
    valid = jnp.asarray(valid_qmunu, dtype=bool)
    fallback = jnp.asarray(fallback_omega, dtype=jnp.float64)
    if omega.ndim != 3 or omega.shape[-2] != omega.shape[-1]:
        raise ValueError(
            "GN tail policy requires flat-q square matrix tiles; got "
            f"shape={omega.shape}.")
    if q_partner is None:
        q_neg = jnp.asarray(q_neg_index, dtype=jnp.int32)
        if q_neg.shape != (omega.shape[0],):
            raise ValueError(
                "GN tail policy q_neg_index extent must equal flat q extent; "
                f"got {q_neg.shape} for shape={omega.shape}.")
        q_partner = lambda mask: jnp.take(mask, q_neg, axis=0)
    # ``q_star`` is passed as a traced int64 weight vector on the JIT wrappers
    # (one compile across varying star sizes and ``tail_divisor`` values).
    if q_star is None:
        w3 = None
    elif isinstance(q_star, (jax.Array, jax.core.Tracer)):
        w3 = jnp.asarray(q_star, dtype=jnp.int64)[:, None, None]
    else:
        star = np.asarray(q_star, np.int64)
        w3 = None if bool(np.all(star == 1)) else jnp.asarray(star, jnp.int64)[:, None, None]

    def count(mask):
        return (jnp.sum(mask, dtype=jnp.int64) if w3 is None
                else jnp.sum(jnp.where(mask, w3, 0), dtype=jnp.int64))

    # The valid-fit predicate already proves these are finite and positive.
    # Re-state it here so this owner remains fail-closed if called directly.
    eligible = valid & jnp.isfinite(omega) & (omega > 0.0)
    keys = jax.lax.bitcast_convert_type(omega, jnp.int64)
    n_valid = count(eligible)
    budget = n_valid // jnp.asarray(tail_divisor, dtype=jnp.int64)

    min_key = jnp.min(jnp.where(eligible, keys, jnp.iinfo(jnp.int64).max))
    max_key = jnp.max(jnp.where(eligible, keys, jnp.asarray(0, jnp.int64)))
    min_key = jnp.where(n_valid > 0, min_key, jnp.asarray(0, jnp.int64))
    max_key = jnp.where(n_valid > 0, max_key, jnp.asarray(0, jnp.int64))

    # 1-indexed ascending ranks.  Clamp the zero-budget/empty cases to rank 1;
    # ``budget > 0`` below keeps their masks empty.
    targets = jnp.stack((
        jnp.maximum(budget, jnp.asarray(1, jnp.int64)),
        jnp.maximum(n_valid - budget + 1, jnp.asarray(1, jnp.int64)),
    ))
    lo0 = jnp.full((2,), min_key, dtype=jnp.int64)
    hi0 = jnp.full((2,), max_key, dtype=jnp.int64)

    def _bisect(_iteration, bounds):
        lo, hi = bounds
        mid = lo + (hi - lo) // 2
        count0 = count(eligible & (keys <= mid[0]))
        count1 = count(eligible & (keys <= mid[1]))
        counts = jnp.stack((count0, count1))
        go_left = counts >= targets
        return (
            jnp.where(go_left, lo, mid + 1),
            jnp.where(go_left, mid, hi),
        )

    boundaries, _ = jax.lax.fori_loop(0, 63, _bisect, (lo0, hi0))
    lower_key, upper_key = boundaries[0], boundaries[1]

    n_lower_le = count(eligible & (keys <= lower_key))
    n_upper_ge = count(eligible & (keys >= upper_key))
    lower = eligible & jnp.where(
        n_lower_le <= budget, keys <= lower_key, keys < lower_key)
    upper = eligible & jnp.where(
        n_upper_ge <= budget, keys >= upper_key, keys > upper_key)

    # Imaginary-axis W is Hermitian at fixed q and independently obeys
    # W[q] = conj(W[-q]).  Keep a candidate only when its entire four-lane
    # orbit is already present.  This is an interior, never an expansion:
    # counts cannot grow and no new per-orbit ordering/weight policy appears.
    def _orbit_interior(mask):
        mask_mq = q_partner(mask)
        return (
            mask & transpose_xy(mask, xy_mesh) & mask_mq
            & transpose_xy(mask_mq, xy_mesh)
        )

    lower = _orbit_interior(lower)
    upper = _orbit_interior(upper)
    has_budget = budget > 0
    lower &= has_budget
    upper &= has_budget
    tail = lower | upper

    retained = eligible & (~tail)
    retained_min = jnp.min(jnp.where(retained, omega, jnp.inf))
    retained_max = jnp.max(jnp.where(retained, omega, -jnp.inf))
    anchor_raw = jnp.where(
        jnp.any(retained),
        jnp.clip(fallback, retained_min, retained_max),
        fallback,
    )
    any_tail = jnp.any(tail)
    omega_min_after = jnp.where(
        any_tail, jnp.minimum(retained_min, anchor_raw), retained_min)
    omega_max_after = jnp.where(
        any_tail, jnp.maximum(retained_max, anchor_raw), retained_max)
    nan = jnp.asarray(jnp.nan, dtype=jnp.float64)
    anchor_reported = jnp.where(has_budget & (n_valid > 0), anchor_raw, nan)
    omega_out = jnp.where(tail, anchor_raw, omega) if compute_omega_out else None
    return (
        tail, anchor_raw, anchor_reported,
        count(lower), count(upper),
        omega_min_after, omega_max_after,
        omega_out,
    )


def _prepare_tail_traced_args(omega_qmunu, tail_divisor, q_star, xy_mesh):
    """Validate and place traced ``(tail_divisor, q_star)`` int64 operands for tail coarsening."""
    td_i = int(tail_divisor)
    if td_i < 2:
        raise ValueError("tail_divisor must be an integer >= 2")
    nq = int(omega_qmunu.shape[0])
    if xy_mesh is not None:
        from jax.sharding import NamedSharding, PartitionSpec as P
        from common.collectives import device_put_process_local_cached
        rep0 = NamedSharding(xy_mesh, P())
        td_arr = device_put_process_local_cached(np.int64(td_i), rep0)
        if isinstance(q_star, jax.Array):
            star_arr = jnp.asarray(q_star, dtype=jnp.int64)
        else:
            star_np = (np.ones((nq,), dtype=np.int64) if q_star is None
                       else np.asarray(q_star, dtype=np.int64))
            if star_np.shape != (nq,):
                raise ValueError(
                    f"GN tail policy q_star shape {star_np.shape} != ({nq},)."
                )
            star_arr = device_put_process_local_cached(star_np, rep0)
        return td_arr, star_arr
    td_arr = jnp.asarray(td_i, dtype=jnp.int64)
    if q_star is None:
        star_arr = jnp.ones((nq,), dtype=jnp.int64)
    else:
        star_arr = jnp.asarray(q_star, dtype=jnp.int64)
        if star_arr.shape != (nq,):
            raise ValueError(
                f"GN tail policy q_star shape {star_arr.shape} != ({nq},)."
            )
    return td_arr, star_arr


@partial(
    jax.jit,
    static_argnames=("xy_mesh", "q_partner"),
    donate_argnums=(0, 1),
)
def _coarsen_gn_ppm_extreme_tails_jit(
    omega_qmunu,
    B_qmunu,
    valid_qmunu,
    Wc0_qmunu,
    q_neg_index,
    fallback_omega,
    tail_divisor,
    q_star,
    *,
    xy_mesh=None,
    q_partner=None,
):
    B = jnp.asarray(B_qmunu, dtype=jnp.complex128)
    Wc0 = jnp.asarray(Wc0_qmunu, dtype=jnp.complex128)
    (tail, anchor_raw, anchor_reported,
     n_low, n_high, omega_min_after, omega_max_after, omega_out) = (
        _coarsen_gn_ppm_tail_mask_impl(
            omega_qmunu, valid_qmunu, q_neg_index, fallback_omega,
            tail_divisor=tail_divisor, xy_mesh=xy_mesh,
            q_star=q_star, q_partner=q_partner,
        )
    )
    B_out = jnp.where(
        tail,
        -0.5 * Wc0 * anchor_raw.astype(jnp.complex128),
        B,
    )
    return (
        omega_out, B_out,
        n_low, n_high,
        omega_min_after, omega_max_after,
        anchor_reported,
    )


def _coarsen_gn_ppm_extreme_tails(
    omega_qmunu,
    B_qmunu,
    valid_qmunu,
    Wc0_qmunu,
    q_neg_index,
    fallback_omega,
    *,
    tail_divisor: int,
    xy_mesh=None,
    q_star=None,
    q_partner=None,
):
    """Apply the lossy user-ruled GN tail policy without a tensor gather.

    Positive IEEE-754 float64 values have monotonically ordered signed-int64
    bit patterns.  Two simultaneous 63-step lower-bound searches therefore
    recover the exact lower/upper order-statistic boundaries using only
    scalar reductions on the input sharding.  No pole-sized host value or
    index array is made.  Each exact per-lane candidate mask is then reduced
    to its group-closure interior over the physical orbit
    ``(q,mu,nu)``, ``(q,nu,mu)``, ``(-q,mu,nu)``, ``(-q,nu,mu)`` (with the
    natural collapses on diagonals and self-negative q; the (mu, nu) swap is
    one X<->Y tile permute, :func:`common.collectives.transpose_xy`, on
    ``xy_mesh``).  On the q wedge every count weights a row by its star
    size (``q_star``) and the -q lanes come from ``q_partner`` (the wedge
    row and centroid permutation of -q), so the budget, the boundaries and
    the orbit interior are the full-zone field's.  An orbit is changed
    only if every member was already inside the same tail candidate; a
    one-ulp boundary split therefore retains the whole orbit.  This can only
    undershoot the per-tail budget, never exceed it, and all selected lanes
    share the one replacement anchor below.

    The replacement frequency is the configured fallback clipped into the
    retained central support.  Thus the operation can never enlarge the
    fitted Ω range.  Its residue is recomputed from the GN static identity

        Wc(0) = -2 B / Ω,  hence  B' = -Wc(0) Ω' / 2.

    It cannot also preserve the leading high-frequency moment ``2 B Ω``:
    imposing both identities gives ``Ω'^2 = Ω^2`` for nonzero Wc(0), so any
    nontrivial real-positive coarsening must choose one.  Static W is the
    fitted observable and is preserved exactly to the arithmetic precision
    of the existing fit; the high-frequency moment and strict BGW finite-pole
    parity are not.  The box planner remains downstream and partitions this
    reduced support; this policy does not replace it.

    Passes ``tail_divisor`` and ``q_star`` as traced ``int64`` operands (1 compile).
    """
    td_arr, star_arr = _prepare_tail_traced_args(omega_qmunu, tail_divisor, q_star, xy_mesh)
    return _coarsen_gn_ppm_extreme_tails_jit(
        omega_qmunu, B_qmunu, valid_qmunu, Wc0_qmunu, q_neg_index, fallback_omega,
        td_arr, star_arr, xy_mesh=xy_mesh, q_partner=q_partner,
    )

@partial(jax.jit, static_argnums=(4,))
def _gn_ppm_fit_kernel(Wc0_qmunu, Wc_probe_qmunu, z_probe, fallback, n_log,
                       mu_active_mask=None):
    """The GN-PPM fit as ONE XLA module.  Elementwise; layout-preserving.

    Why jitted (scorecard J.3 / AD).  Run eagerly this chain materialises
    ~15 concurrent ``(nq, μ, μ)`` complex128 temporaries — ``denom``,
    ``safe``, ``ratio``, ``omega_sq``, its real part, four boolean masks,
    two ``where`` results, ``B_vals`` and the two reduction operands —
    each a separate device allocation with **zero buffer reuse**, on top
    of a resident ``V_q`` and the W pair that feed it.  At MoS₂ 12×12,
    μ_pad = 2048 that is 15 × 4.8 GB of arena the ISDF memory model does
    not know about (it stops at Stage E).  Under one jit XLA fuses the
    whole chain into a handful of loops and reuses buffers; J estimated
    ~3 live slots.

    Bit-exactness: every operation here is elementwise, so fusion cannot
    reassociate anything.  The two reductions count booleans, i.e. exact
    integers in float64.  The fitted ``Ω``/``B`` are deterministic and
    are gated bit-identical before/after.

    ``n_log`` is STATIC (the mask is a shape-dependent constant, and the
    logical extent is a host-side property of the run), so this compiles
    once per (shape, logical extent) — the same key the eager path would
    have retraced on anyway.  Module-level, so no in-body-jit recompile
    hazard (scorecard Z.1 class (a)).

    Returns the fitted arrays, exact logical counts, and the valid-mode
    pole/two-point-conditioning extrema; the caller turns the counts and
    scalar reductions into one host census.
    """
    Wc0 = jnp.asarray(Wc0_qmunu, dtype=jnp.complex128)
    Wc_probe = jnp.asarray(Wc_probe_qmunu, dtype=jnp.complex128)
    n_mu = int(Wc0.shape[-1])

    # The real centroid slots: a boolean selector when the run's packed order
    # interleaves its pad slots per shard, the logical prefix otherwise.
    mu_log = (mu_active_mask if mu_active_mask is not None
              else jnp.arange(n_mu) < n_log)
    mode_mask = mu_log[:, None] & mu_log[None, :]   # (μ, ν) logical selector

    denom = Wc0 - Wc_probe
    safe = jnp.abs(denom) > 1.0e-14
    # INTERMEDIATE REDUCTION 1 (2026-07-29, owner directive; ladder notes R34).
    # The old form was ``ratio = where(safe, Wc_probe/denom, 0)`` — a full-tile
    # c128 SELECT (2.32 GiB at mu_pad=24960/P=64) purely as defensive masking.
    # It is REDUNDANT, provably: ``safe`` remains ANDed into ``good`` below, and
    # the ONLY consumer of ``ratio`` is omega_sq -> omega_sq_re -> sqrt, whose
    # value is discarded by ``where(good, ...)`` on exactly the lanes where
    # ``safe`` is false.  Case check on a lane with safe == False:
    #   old: ratio=0 -> omega_sq_re=0 -> isfinite(0)=T, (0>0)=F -> good=F
    #   new: ratio=inf/nan -> omega_sq_re=inf/nan -> isfinite=F     -> good=F
    # both give good=False, and omega_vals/B_vals then take the SAME branch.
    # Guard SEMANTICS are unchanged: ``safe`` still gates ``good``.  Only the
    # materialisation of a masked copy is removed.
    ratio = Wc_probe / denom
    omega_sq = -(z_probe * z_probe) * ratio
    omega_sq_re = jnp.real(omega_sq)
    good = (
        safe
        & jnp.isfinite(omega_sq_re)
        & (omega_sq_re > 0.0)
        & mode_mask
    )

    # Pad modes born DEAD: Ω = 0 (hence B = -Wc0·Ω/2 = 0) outside the
    # logical block — see ``n_mu_logical`` in the wrapper.
    #
    # INTERMEDIATE REDUCTION 2: the old form was a NESTED pair of full-tile
    # selects, ``where(mode_mask, where(good, sqrt, fallback), 0.0)``.  Because
    # ``good`` already contains ``& mode_mask``, the outer select can be folded
    # into the inner one's FALSE operand, and that operand then depends only on
    # ``mode_mask`` — a (mu, nu) 2-D array with NO q axis.  Equivalence, all
    # three reachable cases:
    #   good=T (=> mode_mask=T): old sqrt        ; new sqrt                 ✓
    #   good=F, mode_mask=T    : old fallback    ; new where(T,fallback,0)  ✓
    #   good=F, mode_mask=F    : old 0.0         ; new where(F,fallback,0)  ✓
    # Saves one full-tile f64 select (1.16 GiB) and one full-tile broadcast;
    # the surviving fallback operand is nq times smaller.
    _fallback_or_dead = jnp.where(mode_mask, fallback, 0.0)   # (mu, nu), 2-D
    omega_vals = jnp.where(good, jnp.sqrt(omega_sq_re), _fallback_or_dead)
    B_vals = -0.5 * Wc0 * omega_vals.astype(jnp.complex128)
    # ---------------------------------------------------------------------
    # THE ARENA (size campaign 2026-07-29, ladder notes R37).  ``n_modes`` used
    # to be computed as
    #     n_modes = jnp.sum(jnp.broadcast_to(mode_mask, good.shape)
    #                       .astype(jnp.float64))
    # and THAT SINGLE LINE was the whole 74.27 GiB allocation that killed
    # mu = 24,933 at P = 64.  ``mode_mask`` is built from ``jnp.arange(n_mu)``,
    # which carries NO sharding, so GSPMD kept this branch REPLICATED: every
    # rank materialised the FULL GLOBAL ``f64[nq, mu_pad, mu_pad]`` mask just to
    # add up its ones.  Read straight out of the failing run's own HLO:
    #     %fused_computation () -> f64[2,2496,2496]      <- global, not sharded
    #     allocation 33: size 95.06MiB, preallocated-temp
    #         95.06MiB; 3 values; f64[2,2496,2496], f64[2,312,312], f64[]
    # 2*2496*2496*8 = 99,680,256 B = 95.06 MiB  == the entire "arena", and at
    # production 16*24960*24960*8 = 79,744,204,800 B == the exact OOM byte
    # count.  The famous "32.0x one tile" multiple was never 32 temporaries: it
    # is the identity (mu_pad/mu_local)^2 * (8/16) = p_x^2/2 = 64/2, i.e. a
    # property of the 8x8 MESH, which is why it read exactly 32.0 at two very
    # different problem sizes (both were P=64).
    #
    # The value is a CONSTANT.  ``mode_mask`` has exactly ``n_log**2`` true
    # entries by construction (an outer AND of ``arange(n_mu) < n_log`` with
    # itself), broadcast over the leading axes, so the sum is exactly
    # ``prod(lead) * n_log**2`` -- a non-negative integer.  Summing 0.0/1.0 in
    # float64 is EXACT while every partial sum stays below 2**53 (production is
    # ~1e10), and the answer is that same integer, so emitting the integer
    # directly is BIT-IDENTICAL, not merely mathematically equal.  Guards are
    # untouched: ``mode_mask`` still gates ``good`` and still zeroes pad modes.
    _n_lead = 1
    for _d in good.shape[:-2]:
        _n_lead *= int(_d)
    _n_modes_exact = _n_lead * n_log * n_log
    if _n_modes_exact < (1 << 53):
        n_modes = jnp.asarray(float(_n_modes_exact), dtype=jnp.float64)
    else:
        # Unreachable on any hardware this runs on (needs mu ~ 2.4e7); kept so
        # the float64 exactness argument above is never silently violated.
        n_modes = jnp.sum(
            jnp.broadcast_to(mode_mask, good.shape).astype(jnp.float64))
    n_good = jnp.sum(good, dtype=jnp.int64).astype(jnp.float64)   # an exact integer count
    omega_min = jnp.min(jnp.where(good, omega_vals, jnp.inf))
    omega_max = jnp.max(jnp.where(good, omega_vals, -jnp.inf))
    pair_scale = jnp.maximum(
        jnp.maximum(jnp.abs(Wc0), jnp.abs(Wc_probe)),
        jnp.finfo(jnp.float64).tiny,
    )
    pair_rel = jnp.abs(denom) / pair_scale
    pair_rel_min = jnp.min(jnp.where(good, pair_rel, jnp.inf))
    # RAW COUNTS, not the ratio (q-chunking 2026-07-29).  Both are sums of
    # booleans, i.e. EXACT integers in float64 (max here ~1e10 << 2^53), so
    # summing them across q-blocks is associativity-safe and the wrapper's
    # single division reproduces the one-shot value BIT-EXACTLY.
    return (
        omega_vals, B_vals, good, n_good, n_modes,
        omega_min, omega_max, pair_rel_min,
    )


@partial(jax.jit, static_argnums=(4, 6))
def _gn_ppm_fit_kernel_ordered(Wc0_qmunu, Wc_probe_qmunu, z_probe, fallback,
                               n_log, mu_active_mask=None, xy_mesh=None):
    """The ordered-orientation twin of :func:`_gn_ppm_fit_kernel`.

    Same module, same eight outputs, plus the anti-Hermitian half of the
    probe.  The elementwise fit is handed the HERMITIAN half of
    ``W^c(i*omega_p)`` -- ``(W + W^H)/2`` over the trailing ``(mu, nu)`` pair
    -- so ``Omega`` stays real symmetric and ``B`` Hermitian whatever the
    deck (``docs/theory/gn-ppm-nonhermitian.md`` section 3).
    On the ``P(None, 'x', 'y')`` layout the adjoint is an X<->Y tile permute
    (:func:`common.collectives.transpose_xy` on ``xy_mesh``): one tile per
    rank, where a GSPMD ``swapaxes`` all-gathered ~3 global (q, mu, nu)
    slices per q (CrI3 16x16 P64, module 0465).  This is a separate XLA
    program from the incumbent kernel by design: the incumbent stays
    bit-identical.
    """
    Wc_probe = jnp.asarray(Wc_probe_qmunu, dtype=jnp.complex128)
    n_mu = int(Wc_probe.shape[-1])
    mu_log = (mu_active_mask if mu_active_mask is not None
              else jnp.arange(n_mu) < n_log)
    mode_mask = mu_log[:, None] & mu_log[None, :]
    Wc_probe_adj = jnp.conj(transpose_xy(Wc_probe, xy_mesh))
    herm = 0.5 * (Wc_probe + Wc_probe_adj)
    anti = jnp.where(
        mode_mask,
        0.5 * (Wc_probe - Wc_probe_adj),
        jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128),
    )
    (omega_vals, B_vals, good, n_good, n_modes,
     omega_min, omega_max, pair_rel_min) = _gn_ppm_fit_kernel(
        Wc0_qmunu, herm, z_probe, fallback, n_log, mu_active_mask)
    return (
        omega_vals, B_vals, good, n_good, n_modes,
        omega_min, omega_max, pair_rel_min, anti,
    )


def _gn_ppm_fit_blocks_impl(Wc0, Wprobe, z, fallback, mu_active_mask, stars,
                            *, q_block, n_log, ordered, xy_mesh, inplace_probe):
    """Fit fixed-size q windows into one sharded output carry, with no concat.

    When ``inplace_probe=True``, ``Wprobe`` is donated as the ``B`` carry
    buffer and scanned strictly 1 ``q`` row at a time (``q_block=1``): each
    iteration reads row ``i`` from ``carry[1]`` and overwrites row ``i`` with
    ``B[i]`` in place so ``Wprobe`` has no live outer reference across the
    scan and XLA aliases ``Wprobe -> B_vals`` without copying.
    """
    nq, qb = int(Wc0.shape[0]), int(q_block)
    if inplace_probe and qb != 1:
        raise ValueError(
            f"_gn_ppm_fit_blocks_donate requires q_block=1 (got {qb}) so no "
            "trailing window overlaps an already-overwritten row."
        )
    fields = (jnp.zeros_like(Wc0, dtype=jnp.float64),
              Wprobe if inplace_probe else jnp.zeros_like(Wc0, dtype=jnp.complex128),
              jnp.zeros_like(Wc0, dtype=bool),
              jnp.zeros_like(Wc0, dtype=jnp.complex128) if ordered else None)
    scalars = (jnp.float64(0), jnp.float64(0), jnp.float64(jnp.inf),
               jnp.float64(-jnp.inf), jnp.float64(jnp.inf))
    kernel = _gn_ppm_fit_kernel_ordered if ordered else _gn_ppm_fit_kernel
    args = (z, fallback, n_log, mu_active_mask) + ((xy_mesh,) if ordered else ())

    def step(carry, i):
        if inplace_probe:
            start = jax.lax.optimization_barrier(i)
            w0_slice = jax.lax.dynamic_slice_in_dim(Wc0, start, 1, axis=0)
            # Materialize the single 1-q slice behind a barrier so XLA does not
            # fuse dynamic_slice(carry[1]) into downstream ops alongside the
            # in-place dynamic_update_slice on carry[1] (which forces CopyInsertion
            # to copy the entire Wprobe carry buffer).
            wp_slice = jax.lax.optimization_barrier(
                jax.lax.dynamic_slice_in_dim(carry[1], start, 1, axis=0)
            )
            o, b, g, _, nm, omin, omax, rmin, *a = kernel(w0_slice, wp_slice, *args)
            out = (o, b, g, a[0] if ordered else None)
            updated = tuple(None if x is None else jax.lax.dynamic_update_slice_in_dim(
                old, x, start, axis=0) for old, x in zip(carry[:4], out))
            weight = jax.lax.dynamic_slice_in_dim(stars, start, 1, axis=0)
            ng = _star_weighted_count(g, weight)
            modes = nm * jnp.sum(weight, dtype=jnp.int64).astype(jnp.float64)
        else:
            start = jax.lax.optimization_barrier(jnp.minimum(i * qb, nq - qb))
            new = i * qb - start
            take = lambda x: jax.lax.dynamic_slice_in_dim(x, start, qb, axis=0)
            o, b, g, _, nm, omin, omax, rmin, *a = kernel(take(Wc0), take(Wprobe), *args)
            out = (o, b, g, a[0] if ordered else None)
            updated = tuple(None if x is None else jax.lax.dynamic_update_slice_in_dim(
                old, x, start, axis=0) for old, x in zip(carry[:4], out))
            weight = jnp.where(jnp.arange(qb) >= new, take(stars), 0)
            ng = _star_weighted_count(g, weight)
            modes = (nm / qb) * jnp.sum(weight, dtype=jnp.int64).astype(jnp.float64)
        prev = carry[4:]
        return (*updated, prev[0] + ng, prev[1] + modes,
                jnp.minimum(prev[2], omin), jnp.maximum(prev[3], omax),
                jnp.minimum(prev[4], rmin)), None

    result, _ = jax.lax.scan(
        step,
        (*fields, *scalars),
        jax.lax.optimization_barrier(jnp.arange(-(-nq // qb), dtype=jnp.int32)),
        unroll=1,
    )
    return result


@partial(jax.jit, static_argnames=("q_block", "n_log", "ordered", "xy_mesh"))
def _gn_ppm_fit_blocks(Wc0, Wprobe, z, fallback, mu_active_mask, stars,
                       *, q_block, n_log, ordered, xy_mesh):
    """Fit fixed-size q windows into one sharded output carry, with no concat."""
    return _gn_ppm_fit_blocks_impl(
        Wc0, Wprobe, z, fallback, mu_active_mask, stars,
        q_block=q_block, n_log=n_log, ordered=ordered, xy_mesh=xy_mesh,
        inplace_probe=False)


@partial(jax.jit, donate_argnums=(1,),
         static_argnames=("q_block", "n_log", "ordered", "xy_mesh"))
def _gn_ppm_fit_blocks_donate(Wc0, Wprobe, z, fallback, mu_active_mask, stars,
                              *, q_block, n_log, ordered, xy_mesh):
    """1-``q`` in-place GN-PPM fit donating ``Wprobe`` as the ``B`` carry buffer."""
    return _gn_ppm_fit_blocks_impl(
        Wc0, Wprobe, z, fallback, mu_active_mask, stars,
        q_block=q_block, n_log=n_log, ordered=ordered, xy_mesh=xy_mesh,
        inplace_probe=True)


@partial(jax.jit, donate_argnums=(0,))
def _gn_ppm_odd_residue(anti_qmunu, omega_qmunu, z_probe):
    """``D = i a (omega_p^2 + Omega^2) / (2 omega_p)`` on live modes, else 0.

    ``a`` is the anti-Hermitian half of ``W^c(i*omega_p)`` and ``Omega`` the
    FINAL fitted pole (after any tail policy).  ``omega_p = |Im z|``.  ``D`` is
    Hermitian because ``i*a`` is and the multiplier is real symmetric.
    """
    anti = jnp.asarray(anti_qmunu, dtype=jnp.complex128)
    omega = jnp.asarray(omega_qmunu, dtype=jnp.float64)
    omega_p = jnp.abs(jnp.imag(jnp.asarray(z_probe, dtype=jnp.complex128)))
    scale = (omega_p * omega_p + omega * omega) / (2.0 * omega_p)
    D = (1j * anti) * scale.astype(jnp.complex128)
    return jnp.where(omega > 0.0, D,
                     jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128))


#: Largest positive finite IEEE-754 float64 bit pattern (``DBL_MAX``).
#: For any IEEE-754 float64 viewed as signed ``int64`` ``k``,
#: ``(1 <= k <= _F64_MAX_FINITE_I64)`` is bit-exact equivalent to
#: ``np.isfinite(x) & (x > 0.0)`` (excludes ``+0.0``, ``-0.0``, negatives, ``+/-inf``, ``NaN``).
_F64_MAX_FINITE_I64 = 0x7FEFFFFFFFFFFFFF


def _omega_top16_hist_local(o_loc, g_loc):
    """Per-device 16-bit IEEE-754 order-preserving histogram of positive finite Omega (65,536 bins).

    Positive finite float64 values have sign bit 0 and exponent in ``[0, 0x7FE]``,
    so ``bitcast(o, uint64) >> 48`` lies strictly in ``[0, 32751] < 65536`` and
    preserves exact ``float64`` ordering.  Ineligible entries map to out-of-bounds
    index ``65536`` with ``mode='drop'`` so GPU threads skip ``atomicAdd`` entirely
    rather than contending on bin 0.
    """
    elig = g_loc & jnp.isfinite(o_loc) & (o_loc > 0.0)
    bits = jax.lax.bitcast_convert_type(o_loc, jnp.uint64)
    top16 = jnp.where(elig, (bits >> jnp.uint64(48)).astype(jnp.int32), jnp.int32(65536))
    h_dtype = jnp.uint32 if int(o_loc.size) <= 0xFFFFFFFF else jnp.uint64
    return jnp.zeros((65536,), dtype=h_dtype).at[top16.reshape(-1)].add(
        jnp.asarray(1, dtype=h_dtype), mode="drop"
    )


@partial(jax.jit, static_argnames=("xy_mesh",))
def _omega_top16_hist_1q(o_q, g_q, *, xy_mesh=None):
    """Compute per-device 16-bit top-prefix histogram ``(P, 65536)`` with zero collectives."""
    if xy_mesh is not None:
        from jax import shard_map
        from jax.sharding import PartitionSpec as _P

        return shard_map(
            lambda o_l, g_l: _omega_top16_hist_local(o_l, g_l)[None, :],
            mesh=xy_mesh,
            in_specs=(_P(None, "x", "y"), _P(None, "x", "y")),
            out_specs=_P(("x", "y"), None),
            check_vma=False,
        )(o_q, g_q)
    return _omega_top16_hist_local(o_q, g_q)[None, :]


@jax.jit
def _scale_hist16_int64(hist_q, weight_q):
    """Scale a per-device ``(P, 65536)`` uint32/uint64 histogram by 1-element int64 star weight."""
    return hist_q.astype(jnp.int64) * weight_q[0]


@partial(jax.jit, donate_argnums=(0,))
def _accumulate_hist16_int64(acc, hist_q, weight_q):
    """In-place accumulate star-weighted ``(P, 65536)`` int64 histogram on device (512 KiB/rank)."""
    return acc + hist_q.astype(jnp.int64) * weight_q[0]


def _extract_local_hist16_host(hist_dev) -> np.ndarray:
    """Pull ONLY this process's local shards of ``(P, 65536)`` and sum to ``(65536,) int64``."""
    out = np.zeros(65536, dtype=np.int64)
    for sh in hist_dev.addressable_shards:
        out += np.asarray(sh.data, dtype=np.int64).reshape(-1)
    return out


@partial(
    jax.jit,
    donate_argnums=(0, 1),
    static_argnames=("n_log", "ordered", "xy_mesh", "return_hist16"),
)
def _gn_ppm_fit_1q_from_w(
    W0_q,
    Wprobe_q,
    V_q,
    z_probe,
    fallback,
    mu_active_mask,
    star_q,
    *,
    n_log: int,
    ordered: bool,
    xy_mesh=None,
    return_hist16: bool = False,
):
    """Fused 1-q subtraction ``Wc = W - V`` + raw GN/HL-PPM fit donating ``(W0_q, Wprobe_q)``.

    Shares :func:`_gn_ppm_fit_kernel` / :func:`_gn_ppm_fit_kernel_ordered` as its
    single source of truth.  ``star_q`` is a 1-element int64 array carrying this
    wedge row's star weight (``[1]`` on the full zone).  When ``return_hist16=True``,
    appends a zero-collective per-device 16-bit top-prefix ``Omega`` histogram
    ``(P, 65536)`` so downstream host/disk tail selection skips Pass 0/1 completely.
    """
    Wc0_q = jnp.asarray(W0_q, dtype=jnp.complex128) - jnp.asarray(V_q, dtype=jnp.complex128)
    Wci_q = jnp.asarray(Wprobe_q, dtype=jnp.complex128) - jnp.asarray(V_q, dtype=jnp.complex128)
    if ordered:
        o, b, g, _, nm, omin, omax, rmin, anti = _gn_ppm_fit_kernel_ordered(
            Wc0_q, Wci_q, z_probe, fallback, n_log, mu_active_mask, xy_mesh
        )
    else:
        o, b, g, _, nm, omin, omax, rmin = _gn_ppm_fit_kernel(
            Wc0_q, Wci_q, z_probe, fallback, n_log, mu_active_mask
        )
        anti = None
    weight = jnp.asarray(star_q, dtype=jnp.int64).reshape((1,))
    ng = _star_weighted_count(g, weight)
    modes = nm * jnp.sum(weight, dtype=jnp.int64).astype(jnp.float64)
    if return_hist16:
        if xy_mesh is not None:
            from jax import shard_map
            from jax.sharding import PartitionSpec as _P

            hist16 = shard_map(
                lambda o_l, g_l: _omega_top16_hist_local(o_l, g_l)[None, :],
                mesh=xy_mesh,
                in_specs=(_P(None, "x", "y"), _P(None, "x", "y")),
                out_specs=_P(("x", "y"), None),
                check_vma=False,
            )(o, g)
        else:
            hist16 = _omega_top16_hist_local(o, g)[None, :]
        return o, b, g, anti, ng, modes, omin, omax, rmin, hist16
    return o, b, g, anti, ng, modes, omin, omax, rmin


@jax.jit
def _slice_1q_axis0(arr, q_i32):
    """Extract a 1-q leading slice ``arr[q:q + 1]`` with 1 compiled program."""
    return jax.lax.dynamic_slice_in_dim(arr, q_i32, 1, axis=0)


_HOST_POOL_LOCK = threading.Lock()
_HOST_POOL: ThreadPoolExecutor | None = None
_HOST_POOL_WORKERS: int = 0
_HOST_CHUNK_BYTES = 16 * 1024 * 1024
_HOST_RADIX_EXTRACT_LIMIT = 4_000_000


def _shutdown_host_cpu_pool() -> None:
    """Cleanly shut down the reusable GN-PPM host chunk worker pool on exit."""
    global _HOST_POOL, _HOST_POOL_WORKERS
    with _HOST_POOL_LOCK:
        pool = _HOST_POOL
        _HOST_POOL = None
        _HOST_POOL_WORKERS = 0
    if pool is not None:
        pool.shutdown(wait=True)


import atexit as _atexit
_atexit.register(_shutdown_host_cpu_pool)


def _host_cpu_workers() -> int:
    """Thread count for chunked GIL-free NumPy host work, respecting CPU affinity."""
    try:
        n_aff = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n_aff = os.cpu_count() or 1
    try:
        n_loc = max(1, int(jax.local_device_count()))
    except Exception:  # noqa: BLE001
        n_loc = 1
    return min(8, max(1, n_aff // n_loc))


def _get_host_cpu_pool(workers: int) -> ThreadPoolExecutor:
    """Return a reusable host worker pool with at least ``workers`` threads."""
    global _HOST_POOL, _HOST_POOL_WORKERS
    with _HOST_POOL_LOCK:
        if _HOST_POOL is None or _HOST_POOL_WORKERS < workers:
            old = _HOST_POOL
            _HOST_POOL = ThreadPoolExecutor(
                max_workers=workers, thread_name_prefix="lorrax_ppm_host",
            )
            _HOST_POOL_WORKERS = workers
            if old is not None:
                old.shutdown(wait=False)
        return _HOST_POOL


def _row_chunk_ranges(m_loc: int, n_loc: int, elem_bytes: int, chunk_bytes: int) -> list[tuple[int, int]]:
    """Split ``m_loc`` rows into contiguous strips of at most ``chunk_bytes``."""
    if m_loc <= 0:
        return []
    row_bytes = max(1, int(n_loc) * max(1, int(elem_bytes)))
    step = max(1, int(chunk_bytes) // row_bytes)
    return [(r0, min(m_loc, r0 + step)) for r0 in range(0, m_loc, step)]


def _map_host_chunks(fn, tasks: list, *, workers: int, parallel: bool) -> list:
    """Run ``fn(*task)`` across chunks in parallel when worthwhile, else inline."""
    if not tasks:
        return []
    if not parallel or workers <= 1 or len(tasks) <= 1:
        return [fn(*t) for t in tasks]
    pool = _get_host_cpu_pool(min(workers, len(tasks)))
    futs = [pool.submit(fn, *t) for t in tasks]
    try:
        return [f.result() for f in futs]
    except BaseException:
        concurrent.futures.wait(futs)
        raise


@lru_cache(maxsize=8)
def _orbit_interior_1q_self_program(mesh):
    """Cached 1-q uint8 orbit interior ``f & f^T`` for self-negative ``q``."""
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import to_transpose_partner

    p = int(mesh.shape["x"])
    if int(mesh.shape["y"]) != p:
        raise ValueError(f"_orbit_interior_1q_self_program: mesh {dict(mesh.shape)} is not square")
    spec = P(None, "x", "y")
    sh = NamedSharding(mesh, spec)

    def _local(fq):
        fq_t = to_transpose_partner(jnp.swapaxes(fq, -1, -2), p)
        return fq & fq_t

    return jax.jit(
        shard_map(_local, mesh=mesh, in_specs=(spec,), out_specs=spec, check_vma=False),
        out_shardings=sh,
    )


@lru_cache(maxsize=8)
def _orbit_interior_1q_pair_program(mesh):
    """Cached 1-q uint8 orbit interior ``fq & fq^T & fmq & fmq^T`` without centroid perm."""
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import to_transpose_partner

    p = int(mesh.shape["x"])
    if int(mesh.shape["y"]) != p:
        raise ValueError(f"_orbit_interior_1q_pair_program: mesh {dict(mesh.shape)} is not square")
    spec = P(None, "x", "y")
    sh = NamedSharding(mesh, spec)

    def _local(fq, fmq):
        fq_t = to_transpose_partner(jnp.swapaxes(fq, -1, -2), p)
        fmq_t = to_transpose_partner(jnp.swapaxes(fmq, -1, -2), p)
        return fq & fq_t & fmq & fmq_t

    return jax.jit(
        shard_map(_local, mesh=mesh, in_specs=(spec, spec), out_specs=spec, check_vma=False),
        out_shardings=sh,
    )


@lru_cache(maxsize=8)
def _orbit_interior_1q_perm_program(mesh):
    """Cached 1-q uint8 orbit interior with non-local wedge centroid permutation."""
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import to_transpose_partner

    p = int(mesh.shape["x"])
    if int(mesh.shape["y"]) != p:
        raise ValueError(f"_orbit_interior_1q_perm_program: mesh {dict(mesh.shape)} is not square")
    spec = P(None, "x", "y")
    sh = NamedSharding(mesh, spec)

    def _local(fq, fmq, gp):
        ml, nl = int(fmq.shape[1]), int(fmq.shape[2])
        if p > 1 and nl % p == 0:
            full_x = lxkit.all_to_all(
                fmq, "x", split_axis=2, concat_axis=1, tiled=True)
            gathered_x = jnp.take_along_axis(
                full_x, gp[None, :, None], axis=1, mode="promise_in_bounds")
            permuted_x = lxkit.all_to_all(
                gathered_x, "x", split_axis=1, concat_axis=2, tiled=True)
        elif p > 1:
            full_x = jax.lax.all_gather(fmq, "x", axis=1, tiled=True)
            x0 = jax.lax.axis_index("x") * ml
            gx = jax.lax.dynamic_slice_in_dim(gp, x0, ml, axis=0)
            permuted_x = jnp.take_along_axis(
                full_x, gx[None, :, None], axis=1, mode="promise_in_bounds")
        else:
            permuted_x = jnp.take_along_axis(
                fmq, gp[None, :, None], axis=1, mode="promise_in_bounds")

        if p > 1 and ml % p == 0:
            full_y = lxkit.all_to_all(
                permuted_x, "y", split_axis=1, concat_axis=2, tiled=True)
            gathered_y = jnp.take_along_axis(
                full_y, gp[None, None, :], axis=2, mode="promise_in_bounds")
            partner = lxkit.all_to_all(
                gathered_y, "y", split_axis=2, concat_axis=1, tiled=True)
        elif p > 1:
            full_y = jax.lax.all_gather(permuted_x, "y", axis=2, tiled=True)
            y0 = jax.lax.axis_index("y") * nl
            gy = jax.lax.dynamic_slice_in_dim(gp, y0, nl, axis=0)
            partner = jnp.take_along_axis(
                full_y, gy[None, None, :], axis=2, mode="promise_in_bounds")
        else:
            partner = jnp.take_along_axis(
                permuted_x, gp[None, None, :], axis=2, mode="promise_in_bounds")

        fq_t = to_transpose_partner(jnp.swapaxes(fq, -1, -2), p)
        partner_t = to_transpose_partner(jnp.swapaxes(partner, -1, -2), p)
        return fq & fq_t & partner & partner_t

    return jax.jit(
        shard_map(
            _local, mesh=mesh, in_specs=(spec, spec, P()), out_specs=spec, check_vma=False,
        ),
        out_shardings=sh,
    )


@partial(jax.jit, static_argnames=("xy_mesh", "q_partner"))
def _orbit_interior_bool_full(mask, *, xy_mesh, q_partner):
    """Fallback bool-only orbit interior for custom opaque ``q_partner`` callables."""
    mask_mq = q_partner(mask)
    return (
        mask & transpose_xy(mask, xy_mesh) & mask_mq
        & transpose_xy(mask_mq, xy_mesh)
    )


def _valid_q_indices(store) -> list[int]:
    """Return sorted valid leading-q indices across any :class:`common.q_store.QStore` tier."""
    from common import q_store

    if store.is_deleted():
        return []
    nq = int(store.n_q)
    if isinstance(store, q_store.QStoreRowView):
        fn = getattr(store.backing.raw, "slot_valid", None)
        if callable(fn):
            return [q for q, raw_q in enumerate(store.rows) if fn(raw_q)]
        return list(range(nq))
    fn = getattr(store.raw, "slot_valid", None)
    if callable(fn):
        return [q for q in range(nq) if fn(q)]
    return list(range(nq))


def _unwrap_store_like(orig, store):
    """Return ``store`` if caller passed a ``QStore``, updated array for ``jax.Array``, else ``orig``."""
    from common import q_store

    if q_store.is_q_store(orig):
        return store
    if isinstance(orig, jax.Array):
        return store.raw
    return orig


def _as_c_contiguous_f64(buf) -> np.ndarray:
    """Zero-copy C-contiguous float64 view, falling back to threaded copy if strided."""
    from common import collectives

    arr = np.asarray(buf, dtype=np.float64)
    if arr.flags.c_contiguous:
        return arr
    out = np.empty(arr.shape, dtype=np.float64, order="C")
    collectives._parallel_copy_2d(out, arr)
    return out


def _ensure_writable_c(buf) -> np.ndarray:
    """Return ``buf`` unchanged if writable & C-contiguous, else threaded C-contiguous copy."""
    from common import collectives

    if isinstance(buf, np.ndarray) and buf.flags.writeable and buf.flags.c_contiguous:
        return buf
    arr = np.asarray(buf)
    out = np.empty(arr.shape, dtype=arr.dtype, order="C")
    collectives._parallel_copy_2d(out, arr)
    return out


def _host_radix_tail_boundaries(
    Omega_host,
    valid_host,
    star: np.ndarray,
    *,
    tail_divisor: int,
    workers: int,
    chunk_bytes: int = _HOST_CHUNK_BYTES,
    hist16_loc: np.ndarray | None = None,
    min_key_global: int | None = None,
    max_key_global: int | None = None,
):
    """Exact global order-statistic tail keys over any ``QStore`` / spill tier (0 B GPU HBM).

    Uses 16-bit top-prefix radix selection on IEEE-754 positive-float64 ``int64``
    bit patterns, recovering the bit-exact same ``(lower_key, upper_key)`` and
    tie counts ``(n_lower_le, n_upper_ge)`` as the 63-step bisection in
    :func:`_coarsen_gn_ppm_tail_mask_impl`.  When ``hist16_loc`` (precomputed
    on GPU inside ``_gn_ppm_fit_1q_from_w``) is supplied, Pass 0 is skipped
    completely and only ONE zero-copy extraction scan of ``Omega_host`` is
    needed; when ``hist16_loc is None``, falls back cleanly to a 16-bit host
    Pass 0 (2 scans total instead of 3, with zero ``om_c[elig]`` 8-byte copies).
    RAM-tier stores index all local slots once with zero copies; disk/device
    stores stream 1 ``q`` at a time via :func:`common.q_store.iter_q_store_slots`
    with 1-slot async prefetch so peak host RAM stays bounded to 1 ``q``.
    """
    from common import collectives, q_store

    if tail_divisor < 2:
        raise ValueError("tail_divisor must be an integer >= 2")

    om_store = q_store.wrap_q_store(Omega_host)
    val_store = q_store.wrap_q_store(valid_host)
    i64_max = int(np.iinfo(np.int64).max)

    val_valid = set(_valid_q_indices(val_store))
    valid_qs = [q for q in _valid_q_indices(om_store) if q in val_valid]
    both_host = (om_store.tier == "host" and val_store.tier == "host")

    def _append_slot_tasks(tasks: list, w_q: int, om_slot: dict, val_slot: dict) -> int:
        nbytes = 0
        for dev, om_buf in om_slot.items():
            om_2d = _as_c_contiguous_f64(om_buf)[0]
            val_2d = np.asarray(val_slot[dev], dtype=bool)[0]
            m_loc, n_loc = int(om_2d.shape[0]), int(om_2d.shape[1])
            nbytes += m_loc * n_loc * 8
            for r0, r1 in _row_chunk_ranges(m_loc, n_loc, 8, chunk_bytes):
                tasks.append((w_q, om_2d, val_2d, r0, r1))
        return nbytes

    chunk_tasks: list[tuple[int, np.ndarray, np.ndarray, int, int]] = []
    use_par = False
    if both_host:
        total_local_bytes = 0
        for q, (om_slot, val_slot) in q_store.iter_q_store_slots(
            om_store, val_store, q_indices=valid_qs, flush_in=True, agree=True,
        ):
            if om_slot:
                total_local_bytes += _append_slot_tasks(chunk_tasks, int(star[q]), om_slot, val_slot)
        use_par = (workers > 1) and (total_local_bytes >= 2 * 1024 * 1024 or len(chunk_tasks) >= 4)

    def _run_chunk_pass(chunk_fn) -> list:
        if both_host:
            return _map_host_chunks(chunk_fn, chunk_tasks, workers=workers, parallel=use_par)
        results: list = []
        for q, (om_slot, val_slot) in q_store.iter_q_store_slots(
            om_store, val_store, q_indices=valid_qs, flush_in=True, agree=True,
        ):
            if not om_slot:
                continue
            q_tasks: list[tuple[int, np.ndarray, np.ndarray, int, int]] = []
            q_bytes = _append_slot_tasks(q_tasks, int(star[q]), om_slot, val_slot)
            if q_tasks:
                q_par = (workers > 1) and (q_bytes >= 2 * 1024 * 1024 or len(q_tasks) >= 4)
                results.extend(_map_host_chunks(chunk_fn, q_tasks, workers=workers, parallel=q_par))
        return results

    def _scan_min_max_keys() -> tuple[int, int]:
        def _mm_chunk(_w_q: int, om_2d: np.ndarray, val_2d: np.ndarray, r0: int, r1: int):
            k_view = om_2d[r0:r1].view(np.int64)
            elig = val_2d[r0:r1] & (k_view >= 1) & (k_view <= _F64_MAX_FINITE_I64)
            if not np.any(elig):
                return i64_max, 0
            return (
                int(k_view.min(initial=i64_max, where=elig)),
                int(k_view.max(initial=0, where=elig)),
            )

        mm_res = _run_chunk_pass(_mm_chunk)
        mn_l = i64_max
        mx_l = 0
        for mn, mx in mm_res:
            if mn < mn_l:
                mn_l = mn
            if mx > mx_l:
                mx_l = mx
        g_mm = collectives.all_gather_processes(np.asarray([mn_l, mx_l], dtype=np.int64))
        return int(np.min(g_mm[:, 0])), int(np.max(g_mm[:, 1]))

    if hist16_loc is not None:
        h16_loc = np.asarray(hist16_loc, dtype=np.int64).reshape(65536)
        all_h16 = collectives.all_gather_processes(h16_loc)
        hist16_glob = np.sum(all_h16, axis=0, dtype=np.int64)
        n_valid_global = int(np.sum(hist16_glob, dtype=np.int64))
        budget = n_valid_global // int(tail_divisor)
        if n_valid_global <= 0 or budget <= 0:
            if n_valid_global > 0:
                if min_key_global is None or max_key_global is None:
                    min_key, max_key = _scan_min_max_keys()
                else:
                    min_key, max_key = int(min_key_global), int(max_key_global)
            else:
                min_key = max_key = 0
            return dict(
                n_valid_global=n_valid_global,
                budget=budget,
                lower_key=0,
                upper_key=0,
                use_le=False,
                use_ge=False,
                min_key=min_key,
                max_key=max_key,
            )
        min_key = int(min_key_global) if min_key_global is not None else 0
        max_key = int(max_key_global) if max_key_global is not None else 0
    else:
        # Fallback Pass 0: top 16 bits (bits 48..63), n_valid, min_key, max_key in ONE zero-copy scan.
        is_le_host = sys.byteorder == "little"

        def _pass0_chunk(w_q: int, om_2d: np.ndarray, val_2d: np.ndarray, r0: int, r1: int):
            om_c = om_2d[r0:r1]
            val_c = val_2d[r0:r1]
            k_view = om_c.view(np.int64)
            elig = val_c & (k_view >= 1) & (k_view <= _F64_MAX_FINITE_I64)
            cnt_raw = int(np.count_nonzero(elig))
            if cnt_raw == 0:
                return 0, i64_max, 0, None
            mn = int(k_view.min(initial=i64_max, where=elig))
            mx = int(k_view.max(initial=0, where=elig))
            if is_le_host and om_c.flags.c_contiguous and om_c.dtype.byteorder in ("=", "<", "|"):
                top16_el = om_c.view(np.uint16)[:, 3::4][elig]
            else:
                top16_el = k_view[elig] >> 48
            h = np.bincount(top16_el, minlength=65536).astype(np.int64, copy=False) * w_q
            return cnt_raw * w_q, mn, mx, h

        res0 = _run_chunk_pass(_pass0_chunk)
        n_valid_loc = 0
        min_key_loc = i64_max
        max_key_loc = 0
        h16_loc = np.zeros(65536, dtype=np.int64)
        for cnt, mn, mx, h in res0:
            if cnt:
                n_valid_loc += cnt
                if mn < min_key_loc:
                    min_key_loc = mn
                if mx > max_key_loc:
                    max_key_loc = mx
                h16_loc += h

        g_meta = collectives.all_gather_processes(
            np.asarray([n_valid_loc, min_key_loc, max_key_loc], dtype=np.int64)
        )
        n_valid_global = int(np.sum(g_meta[:, 0]))
        min_key = int(np.min(g_meta[:, 1])) if n_valid_global > 0 else 0
        max_key = int(np.max(g_meta[:, 2])) if n_valid_global > 0 else 0
        budget = n_valid_global // int(tail_divisor)

        if n_valid_global <= 0 or budget <= 0:
            return dict(
                n_valid_global=n_valid_global,
                budget=budget,
                lower_key=0,
                upper_key=0,
                use_le=False,
                use_ge=False,
                min_key=min_key,
                max_key=max_key,
            )

        all_h16 = collectives.all_gather_processes(h16_loc)
        hist16_glob = np.sum(all_h16, axis=0, dtype=np.int64)

    csum16 = np.cumsum(hist16_glob)

    target0 = budget
    target1 = n_valid_global - budget + 1

    b0 = int(np.searchsorted(csum16, target0, side="left"))
    lt0 = int(csum16[b0 - 1]) if b0 > 0 else 0
    rem0 = target0 - lt0
    pref0 = b0
    loc_cnt0 = int(np.max(all_h16[:, b0]))

    b1 = int(np.searchsorted(csum16, target1, side="left"))
    lt1 = int(csum16[b1 - 1]) if b1 > 0 else 0
    rem1 = target1 - lt1
    pref1 = b1
    loc_cnt1 = int(np.max(all_h16[:, b1]))

    # Extracted per-target local buckets: list[(keys_1d_int64, w_q)] once small enough.
    ext0: list[tuple[np.ndarray, int]] | None = None
    ext1: list[tuple[np.ndarray, int]] | None = None
    last_h0_b0 = int(hist16_glob[b0])

    for shift in (40, 32, 24, 16, 8, 0):
        parent_shift = shift + 8
        do_ext0 = (ext0 is None) and (loc_cnt0 <= _HOST_RADIX_EXTRACT_LIMIT) and (shift > 0)
        do_ext1 = (ext1 is None) and (loc_cnt1 <= _HOST_RADIX_EXTRACT_LIMIT) and (shift > 0)

        h0_loc = np.zeros(256, dtype=np.int64)
        h1_loc = np.zeros(256, dtype=np.int64)
        cand_ext0: list[tuple[np.ndarray, int]] = []
        cand_ext1: list[tuple[np.ndarray, int]] = []

        need_scan0 = ext0 is None
        need_scan1 = ext1 is None
        if need_scan0 or need_scan1:
            same_pref = need_scan0 and need_scan1 and (pref0 == pref1)
            lo0 = max(1, pref0 << parent_shift)
            hi0 = min(_F64_MAX_FINITE_I64, ((pref0 + 1) << parent_shift) - 1)
            lo1 = max(1, pref1 << parent_shift)
            hi1 = min(_F64_MAX_FINITE_I64, ((pref1 + 1) << parent_shift) - 1)

            def _scan_pass_chunk(
                w_q: int, om_2d: np.ndarray, val_2d: np.ndarray, r0: int, r1: int,
            ):
                k_view = om_2d[r0:r1].view(np.int64)
                val_c = val_2d[r0:r1]
                lh0 = lh1 = ex0 = ex1 = None
                if need_scan0:
                    m0 = (k_view >= lo0) & (k_view <= hi0)
                    if np.any(m0):
                        m0 &= val_c
                        if np.any(m0):
                            km0 = k_view[m0]
                            lh0 = (
                                np.bincount((km0 >> shift) & 0xFF, minlength=256)
                                .astype(np.int64, copy=False) * w_q
                            )
                            if do_ext0:
                                ex0 = (km0, w_q)
                            if same_pref:
                                lh1 = lh0
                                if do_ext1:
                                    ex1 = (km0, w_q)
                if need_scan1 and not same_pref:
                    m1 = (k_view >= lo1) & (k_view <= hi1)
                    if np.any(m1):
                        m1 &= val_c
                        if np.any(m1):
                            km1 = k_view[m1]
                            lh1 = (
                                np.bincount((km1 >> shift) & 0xFF, minlength=256)
                                .astype(np.int64, copy=False) * w_q
                            )
                            if do_ext1:
                                ex1 = (km1, w_q)
                return lh0, lh1, ex0, ex1

            res_p = _run_chunk_pass(_scan_pass_chunk)
            for lh0, lh1, ex0, ex1 in res_p:
                if lh0 is not None:
                    h0_loc += lh0
                if lh1 is not None:
                    h1_loc += lh1
                if ex0 is not None:
                    cand_ext0.append(ex0)
                if ex1 is not None:
                    cand_ext1.append(ex1)

        if not need_scan0:
            for km0, w_q in ext0:
                if km0.size:
                    h0_loc += np.bincount((km0 >> shift) & 0xFF, minlength=256).astype(np.int64, copy=False) * w_q
        if not need_scan1:
            for km1, w_q in ext1:
                if km1.size:
                    h1_loc += np.bincount((km1 >> shift) & 0xFF, minlength=256).astype(np.int64, copy=False) * w_q

        g_both = collectives.all_gather_processes(np.concatenate((h0_loc, h1_loc)))
        h0 = np.sum(g_both[:, :256], axis=0, dtype=np.int64)
        h1 = np.sum(g_both[:, 256:], axis=0, dtype=np.int64)

        cs0 = np.cumsum(h0)
        b0 = int(np.searchsorted(cs0, rem0, side="left"))
        add_lt0 = int(cs0[b0 - 1]) if b0 > 0 else 0
        lt0 += add_lt0
        rem0 -= add_lt0
        pref0 = (pref0 << 8) | b0
        loc_cnt0 = int(np.max(g_both[:, b0]))
        last_h0_b0 = int(h0[b0])

        cs1 = np.cumsum(h1)
        b1 = int(np.searchsorted(cs1, rem1, side="left"))
        add_lt1 = int(cs1[b1 - 1]) if b1 > 0 else 0
        lt1 += add_lt1
        rem1 -= add_lt1
        pref1 = (pref1 << 8) | b1
        loc_cnt1 = int(np.max(g_both[:, 256 + b1]))

        if not need_scan0:
            next_ext0 = []
            for km0, w_q in ext0:
                filt = km0[((km0 >> shift) & 0xFF) == b0]
                if filt.size:
                    next_ext0.append((filt, w_q))
            ext0 = next_ext0
        elif do_ext0:
            next_ext0 = []
            for km0, w_q in cand_ext0:
                filt = km0[((km0 >> shift) & 0xFF) == b0]
                if filt.size:
                    next_ext0.append((filt, w_q))
            ext0 = next_ext0

        if not need_scan1:
            next_ext1 = []
            for km1, w_q in ext1:
                filt = km1[((km1 >> shift) & 0xFF) == b1]
                if filt.size:
                    next_ext1.append((filt, w_q))
            ext1 = next_ext1
        elif do_ext1:
            next_ext1 = []
            for km1, w_q in cand_ext1:
                filt = km1[((km1 >> shift) & 0xFF) == b1]
                if filt.size:
                    next_ext1.append((filt, w_q))
            ext1 = next_ext1

    n_lower_le = lt0 + last_h0_b0
    n_upper_ge = n_valid_global - lt1
    return dict(
        n_valid_global=n_valid_global,
        budget=budget,
        lower_key=int(pref0),
        upper_key=int(pref1),
        use_le=(n_lower_le <= budget),
        use_ge=(n_upper_ge <= budget),
        min_key=min_key,
        max_key=max_key,
    )


def _permute_1q_emulated_host(
    flags_mq: dict,
    perm: np.ndarray,
    xy_mesh,
    n_mu: int,
) -> dict:
    """Apply ``partner[mu, nu] = flags_mq[perm[mu], perm[nu]]`` on an emulated multi-device mesh (0 B GPU)."""
    px, py = int(xy_mesh.shape["x"]), int(xy_mesh.shape["y"])
    m_loc, n_loc = n_mu // px, n_mu // py
    devs = xy_mesh.devices
    out: dict = {}
    for ix in range(px):
        gr = perm[ix * m_loc:(ix + 1) * m_loc]
        src_ix = gr // m_loc
        src_lr = gr % m_loc
        uniq_sx = np.unique(src_ix)
        for iy in range(py):
            gc = perm[iy * n_loc:(iy + 1) * n_loc]
            src_iy = gc // n_loc
            src_lc = gc % n_loc
            uniq_sy = np.unique(src_iy)
            dst = np.empty((1, m_loc, n_loc), dtype=np.uint8, order="C")
            dst2 = dst[0]
            for sx in uniq_sx:
                rx = np.flatnonzero(src_ix == sx)
                slr = src_lr[rx]
                for sy in uniq_sy:
                    cy = np.flatnonzero(src_iy == sy)
                    slc = src_lc[cy]
                    src2 = flags_mq[devs[int(sx), int(sy)]][0]
                    dst2[np.ix_(rx, cy)] = src2[np.ix_(slr, slc)]
            out[devs[ix, iy]] = dst
    return out


def _orbit_interior_1q_host_or_stream(
    flags_q: dict,
    flags_mq: dict,
    *,
    is_self: bool,
    perm: np.ndarray | None,
    xy_mesh,
    sharding_3d,
    n_mu: int,
) -> dict:
    """Compute 1-q orbit interior ``fq & fq^T & partner & partner^T`` (0 B GPU on P=1/emulated, <=0.25*M on P>1)."""
    from common import collectives

    if xy_mesh is None or int(xy_mesh.size) <= 1:
        out = {}
        for dev, fq in flags_q.items():
            fq2 = fq[0]
            fmq2 = flags_mq[dev][0]
            if perm is not None:
                part2 = fmq2[perm, :][:, perm]
                inter2 = fq2 & fq2.T & part2 & part2.T
            elif is_self:
                inter2 = fq2 & fq2.T
            else:
                inter2 = fq2 & fq2.T & fmq2 & fmq2.T
            out[dev] = np.ascontiguousarray(inter2[None, :, :], dtype=np.uint8)
        return out

    px, py = int(xy_mesh.shape["x"]), int(xy_mesh.shape["y"])
    if px != py:
        raise ValueError(f"GN tail orbit interior requires square mesh, got {dict(xy_mesh.shape)}")

    # Single-process emulated multi-device mesh: all shards reside in this process (0 B GPU).
    if collectives.process_count() <= 1 and len(flags_q) == int(xy_mesh.size):
        devs = xy_mesh.devices
        partner_map = (
            _permute_1q_emulated_host(flags_mq, perm, xy_mesh, n_mu)
            if perm is not None else flags_mq
        )
        out = {}
        for ix in range(px):
            for iy in range(py):
                d = devs[ix, iy]
                dt = devs[iy, ix]
                fq2 = flags_q[d][0]
                fqt2 = flags_q[dt][0].T
                if is_self and perm is None:
                    inter2 = fq2 & fqt2
                else:
                    pm2 = partner_map[d][0]
                    pmt2 = partner_map[dt][0].T
                    inter2 = fq2 & fqt2 & pm2 & pmt2
                out[d] = np.ascontiguousarray(inter2[None, :, :], dtype=np.uint8)
        return out

    # Multi-process distributed run: 1-q uint8 collective (<= 0.25 * M GPU, <= 512 MiB pinned).
    from jax.sharding import NamedSharding, PartitionSpec as P

    shape_1q = (1, n_mu, n_mu)
    m_loc = n_mu // px
    n_loc = n_mu // py
    local_perm_ok = False
    partner_local = flags_mq
    if perm is not None:
        idx_all = np.arange(n_mu, dtype=np.int32)
        local_perm_ok = bool(
            np.all((perm // m_loc) == (idx_all // m_loc))
            and np.all((perm // n_loc) == (idx_all // n_loc))
        )
        if local_perm_ok:
            # Pure shard-local permutation on CPU before 1-q ppermute.
            devs_arr = xy_mesh.devices
            partner_local = {}
            for dev, fmq in flags_mq.items():
                coords = np.argwhere(devs_arr == dev)[0]
                ix, iy = int(coords[0]), int(coords[1])
                x0, y0 = ix * m_loc, iy * n_loc
                lx = perm[x0:x0 + m_loc] - x0
                ly = perm[y0:y0 + n_loc] - y0
                partner_local[dev] = np.ascontiguousarray(
                    fmq[:, lx, :][:, :, ly], dtype=np.uint8,
                )

    ordered_devs = collectives._ordered_local_devices(sharding_3d, list(flags_q.keys()))

    def _put_1q(slot: dict):
        # P1-3: Order shards strictly in sharding_3d's addressable device assignment
        # order; restore_from_host automatically strip-streams large shards <= 512 MiB.
        sp = collectives.HostSpill(
            shape=shape_1q, sharding=sharding_3d,
            shards=[(d, np.ascontiguousarray(slot[d], dtype=np.uint8)) for d in ordered_devs],
        )
        return collectives.restore_from_host(sp, consume=True)

    fq_dev = fmq_dev = gp_dev = res_dev = None
    try:
        fq_dev = _put_1q(flags_q)
        if is_self and perm is None:
            res_dev = _orbit_interior_1q_self_program(xy_mesh)(fq_dev)
        elif perm is None or local_perm_ok:
            fmq_dev = _put_1q(partner_local)
            res_dev = _orbit_interior_1q_pair_program(xy_mesh)(fq_dev, fmq_dev)
        else:
            fmq_dev = _put_1q(flags_mq)
            gp_dev = collectives.device_put_process_local(
                np.ascontiguousarray(perm, dtype=np.int32), NamedSharding(xy_mesh, P()),
            )
            res_dev = _orbit_interior_1q_perm_program(xy_mesh)(fq_dev, fmq_dev, gp_dev)
        sp_out = collectives.spill_to_host(res_dev, delete=True)
        res_dev = None
        return {d: np.asarray(buf, dtype=np.uint8) for d, buf in sp_out.shards}
    finally:
        for _a in (res_dev, gp_dev, fmq_dev, fq_dev):
            if isinstance(_a, jax.Array) and not _a.is_deleted():
                _a.delete()


def _inplace_b_odd_cpu_host(
    a_odd_host,
    Omega_host,
    B_host,
    *,
    z_probe: complex,
    workers: int | None = None,
    chunk_bytes: int = _HOST_CHUNK_BYTES,
):
    """Compute ``B_odd = where(Omega > 0, (1j * a_odd) * (wp^2 + Omega^2)/(2*wp), 0)`` in place.

    Tier-agnostic via :mod:`common.q_store` (``HostQStore`` / ``DiskQStore`` /
    ``DeviceQStore``). Mutates writable C-contiguous ``a_odd`` host buffers
    directly in ``<= 16 MiB`` row chunks across ``ThreadPoolExecutor`` workers
    (0 B extra full-tile RAM; read-only buffers stream directly into a fresh
    output buffer with zero single-threaded pre-copy) and computes
    ``max|B|`` / ``max|D|`` from squared magnitudes.
    """
    from common import collectives, q_store

    a_was_qstore = q_store.is_q_store(a_odd_host)
    a_store = q_store.wrap_q_store(a_odd_host)
    om_store = q_store.wrap_q_store(Omega_host)
    b_store = q_store.wrap_q_store(B_host)

    omega_p = float(abs(complex(z_probe).imag))
    wp2 = omega_p * omega_p
    two_wp = 2.0 * omega_p
    n_workers = _host_cpu_workers() if workers is None else max(1, int(workers))

    b_odd_store = q_store.allocate_q_store(
        a_store.shape,
        np.complex128,
        a_store.sharding,
        tier=a_store.tier,
        scratch_dir=a_store.scratch_dir,
        tag="gn_ppm_b_odd",
    )
    b_max_loc = 0.0
    d_max_loc = 0.0

    valid_qs = _valid_q_indices(a_store)
    try:
        for q, (a_slot, om_slot, b_slot) in q_store.iter_q_store_slots(
            a_store, om_store, b_store, q_indices=valid_qs, flush_in=True, agree=True,
        ):
            d_slot = {}
            if a_slot:
                for dev, a_buf in a_slot.items():
                    if (isinstance(a_buf, np.ndarray)
                            and a_buf.dtype == np.complex128
                            and a_buf.flags.writeable
                            and a_buf.flags.c_contiguous):
                        d_buf = a_buf
                        a_src = a_buf
                    else:
                        a_src = np.asarray(a_buf, dtype=np.complex128)
                        d_buf = np.empty(a_src.shape, dtype=np.complex128, order="C")
                    b_buf = b_slot[dev]
                    om_buf = om_slot[dev]

                    if d_buf.size == 0:
                        d_slot[dev] = d_buf
                        continue

                    n_cols = int(d_buf.shape[-1])
                    _to_2d = lambda x: x[0] if (x.ndim == 3 and int(x.shape[0]) == 1) else x.reshape(-1, n_cols)
                    a_2d, d_2d = _to_2d(a_src), _to_2d(d_buf)
                    om_2d = _to_2d(np.asarray(om_buf, dtype=np.float64))
                    b_2d = _to_2d(np.asarray(b_buf, dtype=np.complex128))
                    m_rows = int(d_2d.shape[0])

                    # Keep per-chunk working set (d + temps) <= chunk_bytes (<= 16 MiB).
                    eff_chunk = max(16, int(chunk_bytes) // 2)
                    ranges = _row_chunk_ranges(m_rows, n_cols, 16, eff_chunk)
                    use_par = (n_workers > 1) and (len(ranges) > 1) and (d_buf.nbytes >= 2 * 1024 * 1024 or len(ranges) >= 4)

                    def _chunk_b_odd(
                        r0: int,
                        r1: int,
                        _a2=a_2d,
                        _d2=d_2d,
                        _om2=om_2d,
                        _b2=b_2d,
                    ):
                        b_c = _b2[r0:r1]
                        b_re = b_c.real
                        b_im = b_c.imag
                        b_sq = np.square(b_re)
                        b_sq += np.square(b_im)
                        idx_b = int(np.argmax(b_sq))
                        b_sq_m = float(b_sq.reshape(-1)[idx_b])
                        if (not math.isfinite(b_sq_m)) or (b_sq_m == 0.0 and np.any(b_c != 0)):
                            b_max_c = float(np.max(np.abs(b_c)))
                        else:
                            b_max_c = float(np.abs(b_c.reshape(-1)[idx_b]))
                        del b_sq

                        om_c = _om2[r0:r1]
                        a_c = _a2[r0:r1]
                        d_c = _d2[r0:r1]
                        pos = om_c > 0.0
                        scale = np.square(om_c)
                        scale += wp2
                        scale /= two_wp

                        a_re = a_c.real
                        a_im = a_c.imag
                        d_re = d_c.real
                        d_im = d_c.imag
                        # 1j * (re + 1j * im) * scale = (-im * scale) + 1j * (re * scale)
                        new_im = np.multiply(a_re, scale)
                        new_im[~pos] = 0.0
                        np.multiply(a_im, scale, out=d_re)
                        np.negative(d_re, out=d_re)
                        d_re[~pos] = 0.0
                        d_im[:] = new_im
                        del new_im, scale, pos

                        d_sq = np.square(d_re)
                        d_sq += np.square(d_im)
                        idx_d = int(np.argmax(d_sq))
                        d_sq_m = float(d_sq.reshape(-1)[idx_d])
                        if (not math.isfinite(d_sq_m)) or (d_sq_m == 0.0 and np.any(d_c != 0)):
                            d_max_c = float(np.max(np.abs(d_c)))
                        else:
                            d_max_c = float(np.abs(d_c.reshape(-1)[idx_d]))
                        return b_max_c, d_max_c

                    chunk_res = _map_host_chunks(
                        _chunk_b_odd, ranges, workers=n_workers, parallel=use_par,
                    )
                    for b_max_c, d_max_c in chunk_res:
                        if b_max_c > b_max_loc:
                            b_max_loc = b_max_c
                        if d_max_c > d_max_loc:
                            d_max_loc = d_max_c
                    d_slot[dev] = d_buf
            b_odd_store.put_host(q, d_slot)
            a_store.release_slot(q, q + 1)
        b_odd_store.flush(agree=True)
    except BaseException:
        b_odd_store.release()
        raise

    gathered = collectives.all_gather_processes(
        np.asarray([b_max_loc, d_max_loc], dtype=np.float64)
    )
    b_max = float(np.max(gathered[:, 0]))
    d_max = float(np.max(gathered[:, 1]))
    odd_even_residue_ratio = d_max / b_max if b_max > 0.0 else d_max
    b_odd_out = b_odd_store if a_was_qstore else b_odd_store.raw
    return b_odd_out, odd_even_residue_ratio


def finalize_host_staged_gn_ppm_fit(
    Omega_host,
    B_host,
    valid_host,
    *,
    a_odd_host=None,
    z_probe: complex,
    fallback_omega: float,
    n_valid: int,
    omega_min_raw: float,
    omega_max_raw: float,
    coarsen_extreme_tails: bool,
    ordered: bool,
    q_neg_index=None,
    q_star=None,
    q_partner=None,
    q_partner_table=None,
    xy_mesh=None,
    hist16_loc: np.ndarray | None = None,
    _chunk_bytes: int = _HOST_CHUNK_BYTES,
):
    """Run exact global tail coarsening + in-place CPU odd residue on staged ``QStore`` / spill poles.

    Tier-agnostic across ``HostQStore``/``QHostSpill``, ``DiskQStore``/``QDiskSpill``,
    and ``DeviceQStore``/``jax.Array`` via :mod:`common.q_store`.
    Quantile order-statistic boundaries run directly in threaded ``<= 16 MiB`` row
    chunks (0 B GPU HBM; zero monolithic restore). Orbit-interior pairing runs
    1-``q`` at a time (0 B GPU on single-process/emulated meshes, ``<= 0.25 * M``
    GPU on multi-process runs), tail lanes update in place on CPU (with writeback
    for disk/device tiers), and ``B_odd_host`` (when ``ordered=True``) mutates
    ``a_odd_host`` in place in ``<= 16 MiB`` threaded row chunks (0 B extra
    full-tile host RAM).

    Returns ``(Omega_host, B_host, B_odd_host, stats_dict)`` where ``stats_dict``
    carries ``n_tail_low``, ``n_tail_high``, ``omega_min_after``, ``omega_max_after``,
    ``tail_anchor_omega``, and ``odd_even_residue_ratio`` (when ``ordered``).
    """
    from common import collectives, q_store, timing

    om_store = q_store.wrap_q_store(Omega_host, mesh_xy=xy_mesh)
    b_store = q_store.wrap_q_store(B_host, mesh_xy=xy_mesh)
    val_store = q_store.wrap_q_store(valid_host, mesh_xy=xy_mesh)

    nq = int(om_store.shape[0])
    n_mu = int(om_store.shape[1])
    if len(om_store.shape) != 3 or int(om_store.shape[2]) != n_mu:
        raise ValueError(
            "GN tail policy requires flat-q square matrix tiles; got "
            f"shape={om_store.shape}."
        )
    om_store.flush(agree=True)
    b_store.flush(agree=True)
    val_store.flush(agree=True)
    star_np = (
        np.ones(nq, dtype=np.int64) if q_star is None
        else np.asarray(q_star, dtype=np.int64).reshape(-1)
    )
    workers = _host_cpu_workers()

    n_tail_low = 0
    n_tail_high = 0
    omega_min_after = float(omega_min_raw)
    omega_max_after = float(omega_max_raw)
    tail_anchor = float("nan")
    odd_even_residue_ratio = None
    B_odd_host = None

    if coarsen_extreme_tails:
        if q_partner_table is not None:
            p_rows = np.asarray(q_partner_table[0], dtype=np.int32).reshape(-1)
            p_perm = (
                None if q_partner_table[1] is None
                else np.ascontiguousarray(q_partner_table[1], dtype=np.int32)
            )
            if p_rows.shape != (nq,):
                raise ValueError(
                    "finalize_host_staged_gn_ppm_fit: q_partner_table rows length "
                    f"{p_rows.shape} != ({nq},)."
                )
        elif q_partner is None:
            if q_neg_index is None:
                raise ValueError(
                    "finalize_host_staged_gn_ppm_fit: coarsen_extreme_tails=True requires "
                    "q_neg_index (full BZ) or q_partner (q wedge)."
                )
            p_rows = np.asarray(q_neg_index, dtype=np.int32).reshape(-1)
            if p_rows.shape != (nq,):
                raise ValueError(
                    "GN tail policy q_neg_index extent must equal flat q extent; "
                    f"got {p_rows.shape} for shape={om_store.shape}."
                )
            p_perm = None
        else:
            p_rows = None
            p_perm = None

        tail_records: list[dict] = [{} for _ in range(nq)]
        with timing.section("gn_ppm.fit.tail_mask"):
            binfo = _host_radix_tail_boundaries(
                om_store, val_store, star_np,
                tail_divisor=GN_PPM_EXTREME_TAIL_DIVISOR,
                workers=workers,
                chunk_bytes=_chunk_bytes,
                hist16_loc=hist16_loc,
            )
            n_valid_global = int(binfo["n_valid_global"])
            budget_global = int(binfo["budget"])
            lower_key = int(binfo["lower_key"])
            upper_key = int(binfo["upper_key"])
            use_le = bool(binfo["use_le"])
            use_ge = bool(binfo["use_ge"])
            fb_f64 = float(fallback_omega)

            if n_valid_global <= 0 or budget_global <= 0:
                n_tail_low = 0
                n_tail_high = 0
                tail_anchor = float("nan")
                if n_valid and n_valid_global > 0:
                    omega_min_after = float(np.array([binfo["min_key"]], dtype=np.int64).view(np.float64)[0])
                    omega_max_after = float(np.array([binfo["max_key"]], dtype=np.int64).view(np.float64)[0])
            else:
                i64_max = int(np.iinfo(np.int64).max)
                lo_hi = lower_key if use_le else (lower_key - 1)
                hi_lo = upper_key if use_ge else (upper_key + 1)
                empty_i64 = np.empty(0, dtype=np.int64)
                empty_f64 = np.empty(0, dtype=np.float64)

                def _build_flags_1q(q_idx: int) -> tuple[dict, dict]:
                    """Build candidate tail flags AND capture central min/max + sparse candidates in ONE scan."""
                    om_slot = om_store.get_host(q_idx, agree=True)
                    val_slot = val_store.get_host(q_idx, agree=True)
                    out_f: dict = {}
                    out_info: dict = {}
                    for dev, om_buf in om_slot.items():
                        om_2d = _as_c_contiguous_f64(om_buf)[0]
                        val_2d = np.asarray(val_slot[dev], dtype=bool)[0]
                        m_loc, n_loc = int(om_2d.shape[0]), int(om_2d.shape[1])
                        flags_3d = np.zeros((1, m_loc, n_loc), dtype=np.uint8, order="C")
                        flags_2d = flags_3d[0]
                        ranges = _row_chunk_ranges(m_loc, n_loc, 8, _chunk_bytes)
                        par = (workers > 1) and (m_loc * n_loc * 8 >= 2 * 1024 * 1024 or len(ranges) >= 4)

                        def _fill(r0: int, r1: int):
                            om_c = om_2d[r0:r1]
                            val_c = val_2d[r0:r1]
                            k_view = om_c.view(np.int64)
                            elig = val_c & (k_view >= 1) & (k_view <= _F64_MAX_FINITE_I64)
                            if not np.any(elig):
                                return False, i64_max, 0, None, None
                            lo_m = (elig & (k_view <= lo_hi)) if lo_hi >= 1 else None
                            hi_m = (elig & (k_view >= hi_lo)) if hi_lo <= _F64_MAX_FINITE_I64 else None
                            has_lo = (lo_m is not None) and bool(np.any(lo_m))
                            has_hi = (hi_m is not None) and bool(np.any(hi_m))
                            fl_c = flags_2d[r0:r1]
                            if has_lo:
                                fl_c[lo_m] = 1
                            if has_hi:
                                fl_c[hi_m] |= 2
                            if has_lo and has_hi:
                                cand_m = lo_m | hi_m
                            elif has_lo:
                                cand_m = lo_m
                            elif has_hi:
                                cand_m = hi_m
                            else:
                                cand_m = None
                            if cand_m is not None:
                                cent_m = elig & (~cand_m)
                                c_idx = np.flatnonzero(cand_m).astype(np.int64, copy=False) + np.int64(r0 * n_loc)
                                c_om = om_c[cand_m]
                            else:
                                cent_m = elig
                                c_idx = None
                                c_om = None
                            if np.any(cent_m):
                                c_mn = int(k_view.min(initial=i64_max, where=cent_m))
                                c_mx = int(k_view.max(initial=0, where=cent_m))
                                c_any = True
                            else:
                                c_mn = i64_max
                                c_mx = 0
                                c_any = False
                            return c_any, c_mn, c_mx, c_idx, c_om

                        c_res = _map_host_chunks(_fill, ranges, workers=workers, parallel=par)
                        cent_any = False
                        cent_mn = i64_max
                        cent_mx = 0
                        idx_parts: list[np.ndarray] = []
                        om_parts: list[np.ndarray] = []
                        for c_any, c_mn, c_mx, c_idx, c_om in c_res:
                            if c_any:
                                cent_any = True
                                if c_mn < cent_mn:
                                    cent_mn = c_mn
                                if c_mx > cent_mx:
                                    cent_mx = c_mx
                            if c_idx is not None:
                                idx_parts.append(c_idx)
                                om_parts.append(c_om)
                        cand_idx = (
                            np.concatenate(idx_parts) if len(idx_parts) > 1
                            else (idx_parts[0] if idx_parts else empty_i64)
                        )
                        cand_om = (
                            np.concatenate(om_parts) if len(om_parts) > 1
                            else (om_parts[0] if om_parts else empty_f64)
                        )
                        out_f[dev] = flags_3d
                        out_info[dev] = (cent_any, cent_mn, cent_mx, cand_idx, cand_om)
                    return out_f, out_info

                n_low_loc = 0
                n_high_loc = 0
                any_retained_loc = False
                any_tail_loc = False
                retained_min_loc = float("inf")
                retained_max_loc = float("-inf")

                def _absorb_q(q_idx: int, inter_slot: dict, q_info: dict) -> None:
                    """Fold orbit-closed tail counts & retained min/max with ZERO Omega_host re-scan."""
                    nonlocal n_low_loc, n_high_loc, any_retained_loc, any_tail_loc
                    nonlocal retained_min_loc, retained_max_loc
                    w_q = int(star_np[q_idx])
                    for dev, inter_3d in inter_slot.items():
                        c_any, c_mn_k, c_mx_k, cand_idx, cand_om = q_info[dev]
                        if c_any:
                            any_retained_loc = True
                            r_mn = float(np.array([c_mn_k], dtype=np.int64).view(np.float64)[0])
                            r_mx = float(np.array([c_mx_k], dtype=np.int64).view(np.float64)[0])
                            if r_mn < retained_min_loc:
                                retained_min_loc = r_mn
                            if r_mx > retained_max_loc:
                                retained_max_loc = r_mx
                        if cand_idx.size:
                            iv = inter_3d.reshape(-1)[cand_idx]
                            n_low_loc += w_q * int(np.count_nonzero(iv & 1))
                            n_high_loc += w_q * int(np.count_nonzero(iv & 2))
                            tail_sel = iv != 0
                            if np.any(tail_sel):
                                any_tail_loc = True
                                nz = cand_idx[tail_sel]
                                # Keep sparse flat indices when smaller than dense 1-byte mask.
                                if nz.size * 8 <= inter_3d.nbytes:
                                    tail_records[q_idx][dev] = nz
                                else:
                                    m_loc_i, n_loc_i = int(inter_3d.shape[1]), int(inter_3d.shape[2])
                                    dst_b = np.empty((1, m_loc_i, n_loc_i), dtype=bool, order="C")
                                    rngs_i = _row_chunk_ranges(m_loc_i, n_loc_i, 1, _chunk_bytes)
                                    par_i = (workers > 1) and (m_loc_i * n_loc_i >= 2 * 1024 * 1024 or len(rngs_i) >= 4)

                                    def _fill_nz_b(r0: int, r1: int, _src=inter_3d[0], _dst=dst_b[0]):
                                        np.not_equal(_src[r0:r1], 0, out=_dst[r0:r1])

                                    _map_host_chunks(_fill_nz_b, rngs_i, workers=workers, parallel=par_i)
                                    tail_records[q_idx][dev] = dst_b
                            rescued = ~tail_sel
                            if np.any(rescued):
                                any_retained_loc = True
                                om_res = cand_om[rescued]
                                r_mn = float(om_res.min())
                                r_mx = float(om_res.max())
                                if r_mn < retained_min_loc:
                                    retained_min_loc = r_mn
                                if r_mx > retained_max_loc:
                                    retained_max_loc = r_mx

                if p_rows is not None:
                    is_involution = (
                        p_perm is None
                        and bool(np.array_equal(p_rows[p_rows], np.arange(nq, dtype=np.int32)))
                    )
                    q_order = [q for q in range(nq) if (not is_involution) or int(p_rows[q]) >= q]
                    if q_order:
                        om_store.prefetch(q_order[0])
                        val_store.prefetch(q_order[0])
                    for idx_q, q in enumerate(q_order):
                        mq = int(p_rows[q])
                        perm_q = None if p_perm is None else p_perm[q]
                        fq, info_q = _build_flags_1q(q)
                        fmq, info_mq = (fq, info_q) if mq == q else _build_flags_1q(mq)
                        if idx_q + 1 < len(q_order):
                            om_store.prefetch(q_order[idx_q + 1])
                            val_store.prefetch(q_order[idx_q + 1])
                        inter = _orbit_interior_1q_host_or_stream(
                            fq, fmq, is_self=(mq == q), perm=perm_q,
                            xy_mesh=xy_mesh, sharding_3d=om_store.sharding, n_mu=n_mu,
                        )
                        _absorb_q(q, inter, info_q)
                        if is_involution and mq != q:
                            _absorb_q(mq, inter, info_mq)
                        del fq, fmq, info_q, info_mq, inter
                else:
                    # Opaque custom q_partner callable fallback: zero Omega/valid GPU restore,
                    # evaluates bool-only lower and upper masks sequentially (0.0625 * QM each).
                    # Under disk tier, stream per-q masks directly to DiskQStore (0 B cand RAM);
                    # under host tier, bitpack candidate bitplanes via np.packbits (4x smaller).
                    sh_3d = om_store.sharding
                    mask_tier = "disk" if om_store.tier == "disk" else "host"
                    if nq > 0:
                        om_store.prefetch(0)
                        val_store.prefetch(0)
                    info_all: list[dict | None] = []
                    sp_lo_in = sp_hi_in = None
                    cand_lo_packed: list[dict[object, tuple[np.ndarray, int, int]]] | None = None
                    cand_hi_packed: list[dict[object, tuple[np.ndarray, int, int]]] | None = None

                    def _extract_bit_slot(flags_slot: dict, bit_val: int) -> dict:
                        slot_b = {}
                        for d, a in flags_slot.items():
                            m_loc_i, n_loc_i = int(a.shape[1]), int(a.shape[2])
                            dst_b = np.empty((1, m_loc_i, n_loc_i), dtype=bool, order="C")
                            rngs_i = _row_chunk_ranges(m_loc_i, n_loc_i, 1, _chunk_bytes)
                            par_i = (workers > 1) and (m_loc_i * n_loc_i >= 2 * 1024 * 1024 or len(rngs_i) >= 4)

                            def _extract_bit(r0: int, r1: int, _src=a[0], _dst=dst_b[0], _bv=bit_val):
                                np.not_equal(_src[r0:r1] & _bv, 0, out=_dst[r0:r1])

                            _map_host_chunks(_extract_bit, rngs_i, workers=workers, parallel=par_i)
                            slot_b[d] = dst_b
                        return slot_b

                    def _pack_bit_slot(flags_slot: dict, bit_val: int) -> dict[object, tuple[np.ndarray, int, int]]:
                        packed_slot: dict[object, tuple[np.ndarray, int, int]] = {}
                        for d, a in flags_slot.items():
                            m_loc_i, n_loc_i = int(a.shape[1]), int(a.shape[2])
                            bits = np.not_equal(a[0] & bit_val, 0)
                            packed_slot[d] = (np.packbits(bits.reshape(-1)), m_loc_i, n_loc_i)
                        return packed_slot

                    def _unpack_bit_slot(packed_slot: dict[object, tuple[np.ndarray, int, int]]) -> dict:
                        slot_b = {}
                        for d, (pbuf, m_loc_i, n_loc_i) in packed_slot.items():
                            slot_b[d] = np.unpackbits(
                                pbuf, count=m_loc_i * n_loc_i,
                            ).astype(bool, copy=False).reshape(1, m_loc_i, n_loc_i)
                        return slot_b

                    def _run_bit_mask_from_store(sp_b_store, bit_val: int):
                        inter_dev = None
                        out_store = None
                        m_dev = None
                        try:
                            m_dev = sp_b_store.materialize_device(consume=True)
                        except BaseException:
                            sp_b_store.release()
                            raise
                        try:
                            inter_dev = _orbit_interior_bool_full(
                                m_dev, xy_mesh=xy_mesh, q_partner=q_partner,
                            )
                            out_store = q_store.allocate_q_store(
                                om_store.shape, bool, sh_3d,
                                tier=mask_tier,
                                scratch_dir=om_store.scratch_dir,
                                tag=f"gn_ppm_tail_inter{bit_val}",
                            )
                            out_store.put_device(0, inter_dev, delete=True)
                            inter_dev = None
                            out_store.flush(agree=True)
                            return out_store
                        except BaseException:
                            if out_store is not None:
                                out_store.release()
                            raise
                        finally:
                            for _a in (inter_dev, m_dev):
                                if isinstance(_a, jax.Array) and not _a.is_deleted():
                                    _a.delete()

                    lo_store = hi_store = None
                    try:
                        if mask_tier == "disk":
                            sp_lo_in = q_store.allocate_q_store(
                                om_store.shape, bool, sh_3d,
                                tier="disk",
                                scratch_dir=om_store.scratch_dir,
                                tag="gn_ppm_tail_bit1",
                            )
                            sp_hi_in = q_store.allocate_q_store(
                                om_store.shape, bool, sh_3d,
                                tier="disk",
                                scratch_dir=om_store.scratch_dir,
                                tag="gn_ppm_tail_bit2",
                            )
                            for q in range(nq):
                                fq, info_q = _build_flags_1q(q)
                                if q + 1 < nq:
                                    om_store.prefetch(q + 1)
                                    val_store.prefetch(q + 1)
                                sp_lo_in.put_host(q, _extract_bit_slot(fq, 1))
                                sp_hi_in.put_host(q, _extract_bit_slot(fq, 2))
                                del fq
                                info_all.append(info_q)
                            sp_lo_in.flush(agree=True)
                            sp_hi_in.flush(agree=True)
                            lo_in, sp_lo_in = sp_lo_in, None
                            lo_store = _run_bit_mask_from_store(lo_in, 1)
                            hi_in, sp_hi_in = sp_hi_in, None
                            hi_store = _run_bit_mask_from_store(hi_in, 2)
                        else:
                            cand_lo_packed = []
                            cand_hi_packed = []
                            for q in range(nq):
                                fq, info_q = _build_flags_1q(q)
                                if q + 1 < nq:
                                    om_store.prefetch(q + 1)
                                    val_store.prefetch(q + 1)
                                cand_lo_packed.append(_pack_bit_slot(fq, 1))
                                cand_hi_packed.append(_pack_bit_slot(fq, 2))
                                del fq
                                info_all.append(info_q)

                            def _run_packed_bit_mask(packed_list, bit_val: int):
                                sp_b_store = q_store.allocate_q_store(
                                    om_store.shape, bool, sh_3d,
                                    tier="host",
                                    scratch_dir=om_store.scratch_dir,
                                    tag=f"gn_ppm_tail_bit{bit_val}",
                                )
                                try:
                                    for q in range(nq):
                                        sp_b_store.put_host(q, _unpack_bit_slot(packed_list[q]))
                                        packed_list[q] = {}
                                    sp_b_store.flush(agree=True)
                                except BaseException:
                                    sp_b_store.release()
                                    raise
                                return _run_bit_mask_from_store(sp_b_store, bit_val)

                            lo_store = _run_packed_bit_mask(cand_lo_packed, 1)
                            cand_lo_packed = None
                            hi_store = _run_packed_bit_mask(cand_hi_packed, 2)
                            cand_hi_packed = None
                        for q, (lo_slot, hi_slot) in q_store.iter_q_store_slots(
                            lo_store, hi_store, flush_in=True, agree=True,
                        ):
                            inter_q = {}
                            for d, lo_a in lo_slot.items():
                                hi_a = hi_slot[d]
                                m_loc_i, n_loc_i = int(lo_a.shape[1]), int(lo_a.shape[2])
                                comb = np.empty((1, m_loc_i, n_loc_i), dtype=np.uint8, order="C")
                                rngs_i = _row_chunk_ranges(m_loc_i, n_loc_i, 1, _chunk_bytes)
                                par_i = (workers > 1) and (m_loc_i * n_loc_i >= 2 * 1024 * 1024 or len(rngs_i) >= 4)

                                def _comb_bits(r0: int, r1: int, _lo=lo_a[0], _hi=hi_a[0], _dst=comb[0]):
                                    _dst[r0:r1] = _lo[r0:r1].astype(np.uint8) | (_hi[r0:r1].astype(np.uint8) << 1)

                                _map_host_chunks(_comb_bits, rngs_i, workers=workers, parallel=par_i)
                                inter_q[d] = comb
                            _absorb_q(q, inter_q, info_all[q])
                            info_all[q] = None
                            lo_store.release_slot(q, q + 1)
                            hi_store.release_slot(q, q + 1)
                    finally:
                        if sp_lo_in is not None:
                            sp_lo_in.release()
                        if sp_hi_in is not None:
                            sp_hi_in.release()
                        if lo_store is not None:
                            lo_store.release()
                        if hi_store is not None:
                            hi_store.release()

                g_i = collectives.all_gather_processes(
                    np.asarray(
                        [n_low_loc, n_high_loc, int(any_retained_loc), int(any_tail_loc)],
                        dtype=np.int64,
                    )
                )
                g_f = collectives.all_gather_processes(
                    np.asarray([retained_min_loc, retained_max_loc], dtype=np.float64)
                )
                n_tail_low = int(np.sum(g_i[:, 0]))
                n_tail_high = int(np.sum(g_i[:, 1]))
                any_retained = bool(np.any(g_i[:, 2] != 0))
                any_tail = bool(np.any(g_i[:, 3] != 0))
                retained_min = float(np.min(g_f[:, 0]))
                retained_max = float(np.max(g_f[:, 1]))

                anchor_raw = (
                    float(np.clip(fb_f64, retained_min, retained_max))
                    if any_retained else fb_f64
                )
                if n_valid:
                    omega_min_after = (
                        min(retained_min, anchor_raw) if any_tail else retained_min
                    )
                    omega_max_after = (
                        max(retained_max, anchor_raw) if any_tail else retained_max
                    )
                tail_anchor = anchor_raw

            budget = int(n_valid) // GN_PPM_EXTREME_TAIL_DIVISOR
            if n_tail_low > budget or n_tail_high > budget:
                raise RuntimeError(
                    "GATE gn_ppm_extreme_tail_budget: "
                    f"gn_ppm_extreme_tail_counts got: low={n_tail_low}, "
                    f"high={n_tail_high}; want: each count <= budget={budget} "
                    f"({1.0 / GN_PPM_EXTREME_TAIL_DIVISOR:.3%} of valid modes); "
                    "why: tail coarsening may alter only its bounded extreme-mode "
                    "allocation.")
            if n_valid and (
                    omega_min_after < float(omega_min_raw)
                    or omega_max_after > float(omega_max_raw)):
                raise RuntimeError(
                    "GATE gn_ppm_extreme_tail_range: omega_support got: "
                    f"before=[{omega_min_raw}, {omega_max_raw}], "
                    f"after=[{omega_min_after}, {omega_max_after}]; want: "
                    "after support contained in before support; why: tail "
                    "coarsening may contract but must never enlarge fitted pole "
                    "support.")

        if n_tail_low > 0 or n_tail_high > 0:
            with timing.section("gn_ppm.fit.tail_cpu_apply"):
                anchor_f64 = np.float64(tail_anchor)
                dirty_local = np.asarray(
                    [bool(tail_records[q]) for q in range(nq)], dtype=np.uint8,
                )
                dirty_global = np.any(
                    collectives.all_gather_processes(dirty_local), axis=0,
                )
                dirty_qs = [q for q in range(nq) if bool(dirty_global[q])]
                need_all_ranks_put = (om_store.tier == "device" or b_store.tier == "device")
                for q, (om_slot, b_slot) in q_store.iter_q_store_slots(
                    om_store, b_store, q_indices=dirty_qs, flush_in=True, agree=True,
                ):
                    rec = tail_records[q]
                    if not rec and not need_all_ranks_put:
                        continue
                    om_out_slot = dict(om_slot)
                    b_out_slot = dict(b_slot)
                    for dev, sel in rec.items():
                        om_buf = _ensure_writable_c(om_out_slot[dev])
                        b_buf = _ensure_writable_c(b_out_slot[dev])
                        om_out_slot[dev] = om_buf
                        b_out_slot[dev] = b_buf
                        if sel.dtype == bool:
                            m_loc_i, n_loc_i = int(om_buf.shape[1]), int(om_buf.shape[2])
                            rngs_i = _row_chunk_ranges(m_loc_i, n_loc_i, 24, _chunk_bytes)
                            par_i = (workers > 1) and (m_loc_i * n_loc_i * 24 >= 2 * 1024 * 1024 or len(rngs_i) >= 4)

                            def _apply_bool_chunk(r0: int, r1: int, _om=om_buf[0], _b=b_buf[0], _s=sel[0]):
                                s_c = _s[r0:r1]
                                if not np.any(s_c):
                                    return
                                om_c = _om[r0:r1]
                                b_c = _b[r0:r1]
                                scale_c = anchor_f64 / np.asarray(om_c[s_c], dtype=np.float64)
                                b_c[s_c] *= scale_c
                                om_c[s_c] = anchor_f64

                            _map_host_chunks(_apply_bool_chunk, rngs_i, workers=workers, parallel=par_i)
                        else:
                            nz = sel
                            om_flat = om_buf.reshape(-1)
                            b_flat = b_buf.reshape(-1)
                            scale = anchor_f64 / np.asarray(om_flat[nz], dtype=np.float64)
                            b_flat[nz] *= scale
                            om_flat[nz] = anchor_f64
                    om_store.put_host(q, om_out_slot)
                    b_store.put_host(q, b_out_slot)
                om_store.flush(agree=True)
                b_store.flush(agree=True)

    if ordered and a_odd_host is not None:
        with timing.section("gn_ppm.fit.b_odd_cpu"):
            B_odd_host, odd_even_residue_ratio = _inplace_b_odd_cpu_host(
                a_odd_host, om_store, b_store,
                z_probe=z_probe, workers=workers, chunk_bytes=_chunk_bytes,
            )

    stats = dict(
        n_tail_low=n_tail_low,
        n_tail_high=n_tail_high,
        omega_min_after=omega_min_after,
        omega_max_after=omega_max_after,
        tail_anchor_omega=tail_anchor,
        odd_even_residue_ratio=odd_even_residue_ratio,
    )
    return (
        _unwrap_store_like(Omega_host, om_store),
        _unwrap_store_like(B_host, b_store),
        B_odd_host,
        stats,
    )


def solve_laplace_minimax_interval(
    x_min: float,
    x_max: float,
    *,
    target_error: float = 1.0e-6,
    max_nodes: int = 64,
) -> LaplaceMinimaxQuadrature:
    """Fit ``1/x ≈ sum alpha_l exp(-tau_l x)`` on ``[x_min, x_max]``.

    ``target_error`` is the requested physical L-infinity absolute error on
    ``[x_min, x_max]``.  The service works on ``[1, R]``; its request is
    therefore ``target_error * x_min``, while its achieved error is divided by
    ``x_min`` on return.  This is not a relative-at-endpoint tolerance.
    """

    x_min = max(float(x_min), _TINY)
    x_max = max(float(x_max), x_min * (1.0 + 1.0e-9))
    scaled_target_error = _scaled_laplace_error_bound(x_min, target_error)
    max_nodes = max(4, int(max_nodes))

    R = x_max / x_min

    served = _serve_rank0(
        family="noncrossing", target="inverse",
        range_value=R, error_bound=scaled_target_error, n_max=max_nodes,
    )
    tau_hat, w_hat, err_hat = served.nodes, served.weights, served.max_error
    # The levelled solver returns its n_max rule when n_max cannot reach the
    # target, and leaves the comparison to the caller (minimax.levelled).
    if served.node_count >= max_nodes and float(err_hat) > float(scaled_target_error):
        raise ValueError(
            f"GATE minimax_node_cap: got a {served.node_count}-node rule for 1/x on "
            f"[{x_min:.6g}, {x_max:.6g}] Ry with error {err_hat / x_min:.3g}; want "
            f"error <= minimax_target_error = {float(target_error):.3g} within "
            f"minimax_max_nodes = {max_nodes}; fix: raise minimax_max_nodes or relax "
            f"minimax_target_error; doc: docs/input_reference.md, minimax_max_nodes.")

    tau = tau_hat / x_min
    alpha = w_hat / x_min
    err_abs = err_hat / x_min

    return LaplaceMinimaxQuadrature(
        x_min=x_min,
        x_max=x_max,
        tau=np.asarray(tau, dtype=np.float64),
        alpha=np.asarray(alpha, dtype=np.float64),
        max_error=float(err_abs),
        provenance=served.provenance.one_line(),
        kappa0=None if served.kappa0 is None else float(served.kappa0),
    )


#: The ``complex_laplace`` selector and its refusal record are gone with the
#: shipped-table path (2026-09-16): there is nothing to fall through FROM, so
#: there is no refusal to read.  Every imaginary-axis rule is solved here.


def solve_laplace_minimax_imag_interval(
    x_min: float,
    x_max: float,
    omega_p: float,
    *,
    target_error: float = 1.0e-6,
    max_nodes: int = 64,
    print_fn=None,
    with_odd_kernel: bool = False,
) -> LaplaceMinimaxQuadrature:
    """Fit ``x/(x^2+omega_p^2) ≈ sum alpha_l exp(-tau_l x)`` on ``[x_min, x_max]``.

    Used for chi0(i*omega_p) where the resonant+antiresonant sum gives
    2*x/(x^2+omega_p^2) with x = E_c - E_v.

    ``with_odd_kernel=True`` (ordered orientations, magnets) additionally
    fits ``omega_p/(x^2+omega_p^2)`` -- the imaginary part of
    ``-1/(x+i*omega_p)`` whose real part this rule has always fitted -- and
    returns it in ``alpha_odd`` on the same nodes: the certified complex
    table's ``Im alpha`` when one answers, otherwise the even nodes plus a
    few greedily added ones (by ``minimax.augment_odd_laplace``), with the
    even weights zero on the extras so the even accumulation is unchanged.

    ``target_error`` is the requested physical L-infinity absolute error.
    As for :func:`solve_laplace_minimax_interval`, the scaled service request
    is ``target_error * x_min`` and the achieved scaled error is divided by
    ``x_min`` on return.

    THE BETA AXIS.  On the scaled interval this is ``u/(u^2 + beta^2)``
    with ``beta = omega_p / x_min``, which is the real part of the
    ``complex_laplace`` catalog's ``1/(u - i beta)`` -- one payload, two
    consumers, so ``alpha.real`` off a certified complex table is exactly
    what this function has always solved for.  ``beta_clause`` defaults to
    ``height`` because ``omega_p`` is a sampling line height over a band
    gap and not a pole width; see ``minimax.beta_selector`` for why
    that word has to be said rather than inferred.

    When no certified table covers the request the selector refuses in
    prose and this function does exactly what it did before: the same
    uncertified runtime solve, through the same cache, with the same key.
    """

    x_min = max(float(x_min), _TINY)
    x_max = max(float(x_max), x_min * (1.0 + 1.0e-9))
    omega_p = float(omega_p)
    scaled_target_error = _scaled_laplace_error_bound(x_min, target_error)
    max_nodes = max(4, int(max_nodes))

    R = x_max / x_min
    omega_hat = omega_p / x_min

    # THE STRUCTURAL HOLE, AND THE HALF OF IT THIS BATCH CLOSES.
    # `catalog.json` ships 31 entries in two families, {'crossing': 5,
    # 'noncrossing': 26}; there is no `noncrossing_imag` family in it at
    # all, so this call never consulted a table and never could.  The
    # `complex_laplace` bundle is the campaign that answers it -- its
    # target's real part IS this function -- and the beta axis is what
    # makes those entries selectable.  So the path is two-branch now: ask
    # the axis for a certified table, and fall through to the public API's
    # announced escape hatch when it refuses.  A refusal costs an
    # explanation and nothing else; under R1 stage 2 it becomes the error.
    served = _serve_rank0(
        family="noncrossing_imag", target="inverse_imag",
        range_value=R, error_bound=scaled_target_error, n_max=max_nodes,
        omega_hat=omega_hat,
    )
    tau_hat, w_hat, err_hat = (served.nodes, served.weights,
                               served.max_error)
    provenance = served.provenance.one_line()

    tau = tau_hat / x_min
    alpha = w_hat / x_min
    err_abs = err_hat / x_min

    alpha_odd = None
    err_odd = float("nan")
    n_extra = 0
    if with_odd_kernel:
        tau = np.asarray(tau, dtype=np.float64)
        alpha = np.asarray(alpha, dtype=np.float64)
        tau_full, beta, n_extra, err_odd = _augment_odd_laplace_rank0(
            tau, x_min, x_max, omega_p,
            tolerance=max(float(target_error), float(err_abs)))
        alpha = np.concatenate([alpha, np.zeros(n_extra)])
        tau = tau_full
        alpha_odd = beta

    return LaplaceMinimaxQuadrature(
        x_min=x_min,
        x_max=x_max,
        tau=np.asarray(tau, dtype=np.float64),
        alpha=np.asarray(alpha, dtype=np.float64),
        max_error=float(err_abs),
        provenance=provenance,
        alpha_odd=alpha_odd,
        max_error_odd=err_odd,
        n_odd_extra=int(n_extra),
        kappa0=None if served.kappa0 is None else float(served.kappa0),
    )


# ---------------------------------------------------------------------------
#  Quadrature builders — the χ₀/Σ frequency axes, solved on G's spectrum
#  (moved from gw/w_isdf.py 2026-07-09: B1 frequency code belongs with the
#  minimax engine, not one of its consumers).
# ---------------------------------------------------------------------------

def resolve_minimax_energy_reference(enk_v: jax.Array, enk_c: jax.Array) -> float:
    """The midgap ``0.5*(max E_v + min E_c)`` the band energies are shifted by.

    This shift is algebraically neutral for χ0/W (only E_c-E_v enters); one
    fixed reference keeps the exponentials and the Sigma paths in step.
    """
    vbm = float(np.max(np.asarray(jax.device_get(enk_v), dtype=np.float64)))
    cbm = float(np.min(np.asarray(jax.device_get(enk_c), dtype=np.float64)))
    return 0.5 * (vbm + cbm)


# ---------------------------------------------------------------------------
#  Top-level screening helpers (used directly by gw_jax.main)
# ---------------------------------------------------------------------------

def build_static_quadrature(wfns, minimax_config, *,
                            occupation_width_ry=None, print_fn=None):
    """Build static minimax quadrature and energy reference from wavefunction bundle.

    Returns (quad, e_ref) where quad is a LaplaceMinimaxQuadrature for 1/x
    on the band-energy interval, and e_ref is the global energy zero.
    """
    s = wfns.slices
    # NOTE(metal-screening): the transition window is still cut at the
    # ifmax-based b2 index rather than enumerated over pairs with nonzero
    # f_nk - f_mk.  What that cut used to do on a METAL is now handled by the
    # occupation-width floor on x_min below; see there.
    enk_v = wfns.enk[:, s.val]
    # ``cond_all_logical``, not ``cond``: this quadrature is built once and reused by
    # BOTH χ0 and Σ, so its interval must cover the union of the two band
    # sums.  ``cond`` is the χ0 leg only and would under-cover a deck whose
    # ``number_bands_sigma`` is the larger of the two.  Identical to ``cond``
    # on every unsplit deck (see BandSlices.cond_all_logical).
    # ``cond_all`` is the padded loaded carrier.  Its tail contains zero psi
    # but finite sentinel/reader energies, so using it here makes x_max (and
    # therefore every MPA sample frequency) depend on process count.  Spectral
    # extrema are physics and end at the logical union carried alongside it.
    enk_c = wfns.enk[:, s.cond_all_logical]
    e_ref = resolve_minimax_energy_reference(enk_v, enk_c)

    # Interval derivation for 1/x on the band-energy span [x_min, x_max].
    # (Inlined from the former minimax_screening.build_static_minimax_window_pair;
    #  the window-pair object it returned was discarded here — only ``quad`` is used.)
    enk_v_host = np.asarray(jax.device_get(enk_v), dtype=np.float64)
    enk_c_host = np.asarray(jax.device_get(enk_c), dtype=np.float64)
    if enk_v_host.size == 0 or enk_c_host.size == 0:
        raise ValueError(
            "Cannot build minimax window with empty valence/conduction energies.")
    vmin = float(np.min(enk_v_host))
    vmax = float(np.max(enk_v_host))
    cmin = float(np.min(enk_c_host))
    cmax = float(np.max(enk_c_host))
    # ``cmin - vmax`` is the fundamental gap, which is the right x_min for an
    # insulator and MEANINGLESS on a metal: the bands cross E_F, the gap goes
    # <= 0, and x_min collapsed to _TINY = 1e-12.  That handed the solver the
    # degenerate interval [1e-12, ~7] Ry -- measured R = 6.9e12 with a scaled
    # tolerance of 1e-18, which no rule of any order meets, so the solver ran
    # its whole node ladder and surrendered the N_max rule after ~18 minutes.
    #
    # The floor is the occupation smearing width, and it is physics rather
    # than a guard.  chi0 needs (f_v - f_c)/x, not 1/x: for two states inside
    # the smearing window the occupation difference vanishes LINEARLY with x
    # (f_v - f_c ~ x/width), so the integrand is bounded as x -> 0 and 1/x
    # accuracy below the smearing width is accuracy nothing asks for.  A deck
    # with no smearing (an insulator) passes None and keeps the exact
    # incumbent interval.
    gap_ry = cmin - vmax
    floor_ry = _TINY
    if occupation_width_ry is not None:
        floor_ry = max(float(occupation_width_ry), _TINY)
    x_min = max(gap_ry, floor_ry)
    x_max = max(cmax - vmin, x_min * (1.0 + 1.0e-9))
    quad = solve_laplace_minimax_interval(
        x_min,
        x_max,
        target_error=float(minimax_config.target_error),
        max_nodes=int(minimax_config.max_nodes),
    )
    if print_fn is not None:
        R = quad.x_max / quad.x_min
        # R2: this line used to say `nodes=` and `fit_err~` and never say
        # whether that came from a shipped table or four minutes of scipy.
        # It says now.
        log.debug(
            "  Minimax static window: "
            f"x=[{quad.x_min:.6e}, {quad.x_max:.6e}] Ry, "
            f"R={R:.2f}, nodes={quad.node_count}, fit_err~{quad.max_error:.3e}"
            f"  [{quad.provenance or 'provenance unrecorded'}]"
        )
    return quad, e_ref


def build_imag_probe_response_rule(quad, omega_p, minimax_config, *,
                                   print_fn=None, with_odd_kernel=False):
    """GN-PPM χ₀(iω_p) quadrature from the analytic response rule.

    The same ``minimax.response_laplace_rule`` the tangential bank samples
    χ₀ with (elliptic decay rates, Ritz times, continuum residual
    certificate; ``docs/theory/response-laplace.md``) places the times here,
    on the static window ``[quad.x_min, quad.x_max]`` at the single sample
    ``z = iω_p``.  Its even target ``d/(d²-z²) = x/(x²+ω_p²)`` is the kernel
    :func:`build_imag_quadrature` fits by runtime minimax; its ordered target
    ``z/(d²-z²) = iω_p/(x²+ω_p²)`` is ``i`` times that function's odd kernel,
    on the SAME times, so no greedy augmentation is needed.  The rule's
    coefficients multiply ``exp(-(x - x_min) t)`` (reference = ``x_min``), so
    ``alpha = c * exp(x_min t)`` restores this module's ``exp(-tau x)`` form.
    ``minimax_target_error`` is used as the rule's relative tolerance; the
    returned ``max_error`` / ``max_error_odd`` are absolute, measured on a
    dense log grid of the window, for the incumbent log line and gates.
    """
    t0 = time.perf_counter()
    out = _imag_probe_response_rule(
        float(quad.x_min), float(quad.x_max), float(omega_p),
        float(minimax_config.target_error), bool(with_odd_kernel))
    elapsed_s = time.perf_counter() - t0
    if print_fn is not None:
        from .production_report import emit_minimax_summary
        log.debug(
            f"  PPM imag-freq quadrature (ωp={float(omega_p):.4f} Ry): "
            f"R={out.x_max / out.x_min:.1f}, "
            f"nodes={out.node_count}, err~{out.max_error:.1e}  [{out.provenance}]")
        if out.alpha_odd is not None:
            log.debug(
                "  PPM imag-freq ODD kernel ωp/(x²+ωp²) (ordered orientations, TR-odd "
                f"channel): same {out.node_count} times, err~{out.max_error_odd:.1e}")
        emit_minimax_summary(
            {
                "kind": "imag",
                "omega_ry": float(omega_p),
                "x_min": float(out.x_min),
                "x_max": float(out.x_max),
                "nodes": int(out.node_count),
                "error": float(out.max_error),
                "target": float(minimax_config.target_error),
                "source": "analytic",
                "kappa0": out.kappa0,
                "odd_error": (None if out.alpha_odd is None else float(out.max_error_odd)),
            },
            elapsed_s=elapsed_s,
        )
    return out


@lru_cache(maxsize=8)
def _imag_probe_response_rule(x_min, x_max, omega_p, tol, with_odd_kernel):
    """The probe rule for one window; SC maps with a retained window reuse it.

    Its arrays are read-only, because every caller shares the one instance.
    """
    rule = _response_laplace_rule_rank0(
        x_min, x_max, omega_p, rel_tol=tol, ordered=bool(with_odd_kernel),
    )
    tau = np.array(rule["t"], dtype=np.float64)
    shift = np.exp(x_min * tau)
    even = np.asarray(rule["projection_value"])[0]
    if np.max(np.abs(even.imag)) > 1e-10 * max(np.max(np.abs(even.real)), 1e-300):
        raise ValueError("GATE gn_ppm_analytic_probe_real: even coefficients of "
                         f"x/(x^2+w^2) are not real (max |Im| {np.max(np.abs(even.imag)):.3e})")
    alpha = even.real * shift
    x = np.geomspace(x_min, x_max, 4001)
    basis = np.exp(-np.outer(x, tau))
    err = float(np.max(np.abs(basis @ alpha - x / (x * x + omega_p * omega_p))))
    alpha_odd, err_odd = None, float("nan")
    if with_odd_kernel:
        odd = np.asarray(rule["odd_projection_value"])[0] / 1j
        if np.max(np.abs(odd.imag)) > 1e-10 * max(np.max(np.abs(odd.real)), 1e-300):
            raise ValueError("GATE gn_ppm_analytic_probe_real: odd coefficients of "
                             f"w/(x^2+w^2) are not real (max |Im| {np.max(np.abs(odd.imag)):.3e})")
        alpha_odd = odd.real * shift
        err_odd = float(np.max(np.abs(basis @ alpha_odd - omega_p / (x * x + omega_p * omega_p))))
    cert = rule["certificate"]
    provenance = (f"analytic response_laplace_rule, certificate {cert['status']} "
                  f"bound {float(cert['maximum_bound']):.2e} (rel_tol {tol:.1e}), "
                  f"digest {str(rule['node_digest'])[:12]}")
    for array in (tau, alpha, alpha_odd):
        if array is not None:
            array.setflags(write=False)
    return LaplaceMinimaxQuadrature(
        x_min=x_min, x_max=x_max, tau=tau, alpha=alpha, max_error=err,
        provenance=provenance, alpha_odd=alpha_odd, max_error_odd=err_odd,
        n_odd_extra=0)


def build_real_quadrature(quad, Omega, minimax_config, *, print_fn=None):
    """Build real-frequency (HL-PPM) χ₀(Ω) quadrature without a new minimax kernel.

    Decomposes the real-axis target into two ``1/y`` pieces and reuses
    the existing static (noncrossing) Laplace minimax twice::

        x / (x² - Ω²) = (1/2) · [ 1/(x - Ω)  +  1/(x + Ω) ]
                      = -(1/2)/(Ω - x)  +  (1/2)/(Ω + x)

    For ``Ω > x_max`` both ``Ω-x`` and ``Ω+x`` are strictly positive on
    ``x ∈ [x_min, x_max]``, so each can be approximated by a standard
    ``1/y`` minimax on the shifted interval (no new solver needed).

    Combining via the substitutions ``y = Ω-x`` and ``y = Ω+x`` and
    folding the constant ``e^{-τ·Ω}`` shift into the weights gives the
    same ``Σ_l α_l e^{-τ_l x}`` representation that ``compute_chi0``
    already consumes — with mixed-sign ``τ_l``: positive on the
    ``(Ω+x)`` branch, negative on the ``(Ω-x)`` branch.

    The numerical-stability prefold inside ``compute_chi0`` works
    transparently because in the realistic HL regime (``Ω`` ≈ 200 Ry,
    ``x_max`` ≈ 5 Ry → ``R'`` of either shifted interval ≈ 1.03)
    each ``1/y`` minimax needs only 1-3 nodes and ``|τ_l|`` ≈ ``1/Ω``,
    so any residual exponent ``|τ_l|·x_range`` ≈ 0.025 is harmless.

    Requires ``Omega > quad.x_max``.
    """
    Omega = float(Omega)
    if Omega <= float(quad.x_max):
        raise ValueError(
            f"GATE hl_ppm_probe_in_spectrum: got ppm_omega_p = {Omega:.6g} Ry "
            f"at or below the largest chi0 transition x_max = "
            f"{float(quad.x_max):.6g} Ry; want ppm_omega_p > x_max (the HL "
            f"probe is a real frequency, and below x_max it sits in the "
            f"spectrum); fix: set ppm_omega_p above {float(quad.x_max):.6g} Ry "
            f"(the fit tends to the first-moment limit as it grows; 2.0 Ry is "
            f"the GN default); doc: docs/theory/hl-gpp-derivation.md §3."
        )
    target_error = float(minimax_config.target_error)
    max_nodes = int(minimax_config.max_nodes)

    # (Ω + x) branch: y ∈ [Ω + x_min, Ω + x_max] (strictly positive).
    quad_plus = solve_laplace_minimax_interval(
        Omega + quad.x_min, Omega + quad.x_max,
        target_error=target_error, max_nodes=max_nodes,
    )
    tau_plus = np.asarray(quad_plus.tau, dtype=np.float64)
    alpha_plus = (
        +0.5 * np.asarray(quad_plus.alpha, dtype=np.float64)
        * np.exp(-tau_plus * Omega)
    )

    # (Ω - x) branch: y ∈ [Ω - x_max, Ω - x_min] (strictly positive for Ω > x_max).
    quad_minus = solve_laplace_minimax_interval(
        Omega - quad.x_max, Omega - quad.x_min,
        target_error=target_error, max_nodes=max_nodes,
    )
    tau_minus_raw = np.asarray(quad_minus.tau, dtype=np.float64)
    # 1/(Ω - x) ≈ Σ α e^{-τ(Ω-x)} = Σ [α e^{-τ·Ω}] e^{+τ·x}
    # Cast into the kernel's e^{-τ'·x} form by τ' = -τ.  Decomposition sign is -1/2.
    tau_minus = -tau_minus_raw
    alpha_minus = (
        -0.5 * np.asarray(quad_minus.alpha, dtype=np.float64)
        * np.exp(-tau_minus_raw * Omega)
    )

    tau = np.concatenate([tau_plus, tau_minus])
    alpha = np.concatenate([alpha_plus, alpha_minus])
    err_combined = float(0.5 * (quad_plus.max_error + quad_minus.max_error))

    # Two branches, two artifacts.  A fused rule whose halves came from
    # different sources (one shipped, one solved) is a real possibility on a
    # wide Ω, so both provenances ride rather than one standing in for the
    # pair.
    fused = LaplaceMinimaxQuadrature(
        x_min=float(quad.x_min),
        x_max=float(quad.x_max),
        tau=tau,
        alpha=alpha,
        max_error=err_combined,
        provenance=(f"+branch: {quad_plus.provenance or 'unrecorded'} ; "
                    f"-branch: {quad_minus.provenance or 'unrecorded'}"),
    )

    if print_fn is not None:
        log.info(
            f"  PPM real-freq quadrature (Ω={Omega:.4f} Ry, "
            f"decomposed via 1/y minimax): "
            f"+branch nodes={quad_plus.node_count} (R'={Omega/quad.x_min + quad.x_max/quad.x_min:.3f}), "
            f"-branch nodes={quad_minus.node_count} "
            f"(R'={(Omega-quad.x_min)/(Omega-quad.x_max):.3f}), "
            f"err~{err_combined:.1e}  [{fused.provenance}]")
    return fused
