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

from dataclasses import dataclass
from functools import lru_cache, partial
import os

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


def _crossing_to_minimax_nodes(
    tau: np.ndarray, alpha: np.ndarray, *, time_axis: str,
) -> MinimaxNodes:
    """Convert a crossing quadrature into complex ``MinimaxNodes``.

    ``time_axis='crossing_hgl'`` keeps τ real (cast to complex) — the
    crossing window integrates ``Im[...]`` on the real-τ axis directly.
    Callers that need to rescale by 1/ξ apply that externally.
    """
    if time_axis != 'crossing_hgl':
        raise ValueError(
            f"Unknown time_axis={time_axis!r} for crossing quadrature; "
            f"expected 'crossing_hgl'.")
    tau_j = jnp.asarray(np.asarray(tau, dtype=np.float64), dtype=jnp.float64)
    alpha_j = jnp.asarray(np.asarray(alpha, dtype=np.float64), dtype=jnp.float64)
    return MinimaxNodes(
        t=tau_j.astype(jnp.complex128),
        alpha=alpha_j.astype(jnp.complex128),
    )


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
class CrossingMinimaxQuadrature:
    """Quadrature summary for crossing regularization target on ``[0, A_dim]``."""

    A_dim: float
    tau: np.ndarray
    alpha: np.ndarray
    max_error: float
    target_kind: str
    #: See :class:`LaplaceMinimaxQuadrature.provenance`.
    provenance: str | None = None

    @property
    def node_count(self) -> int:
        return int(self.tau.shape[0])

    def to_minimax_nodes(self, *, time_axis: str = 'crossing_hgl') -> MinimaxNodes:
        """Return ``MinimaxNodes`` for the crossing-window τ axis."""
        return _crossing_to_minimax_nodes(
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
):
    """Single source of truth for GN-PPM extreme-tail order-statistic boundaries & orbit closure.

    Operates purely on ``Omega`` (float64) and ``valid`` (bool) with zero
    dependence on ``Wc0`` or ``B``.  Shared by both resident
    :func:`_coarsen_gn_ppm_extreme_tails` and host-staged
    :func:`_coarsen_gn_ppm_tail_mask`.
    """
    if tail_divisor < 2:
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
    # ``q_star`` is static (a tuple of star sizes) and ``q_partner`` a
    # static callable, cached per wedge so a later SC map reuses the program.
    star = (np.ones(omega.shape[0], np.int64) if q_star is None
            else np.asarray(q_star, np.int64))
    unit = bool(np.all(star == 1))
    w3 = jnp.asarray(star, jnp.int64)[:, None, None]

    def count(mask):
        return (jnp.sum(mask, dtype=jnp.int64) if unit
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
    omega_out = jnp.where(tail, anchor_raw, omega)
    omega_min_after = jnp.min(jnp.where(eligible, omega_out, jnp.inf))
    omega_max_after = jnp.max(jnp.where(eligible, omega_out, -jnp.inf))
    nan = jnp.asarray(jnp.nan, dtype=jnp.float64)
    anchor_reported = jnp.where(has_budget & (n_valid > 0), anchor_raw, nan)
    return (
        tail, anchor_raw, anchor_reported,
        count(lower), count(upper),
        omega_min_after, omega_max_after,
        omega_out,
    )


@partial(
    jax.jit,
    static_argnames=("tail_divisor", "xy_mesh", "q_star", "q_partner"),
)
def _coarsen_gn_ppm_tail_mask(
    omega_qmunu,
    valid_qmunu,
    q_neg_index,
    fallback_omega,
    *,
    tail_divisor: int = GN_PPM_EXTREME_TAIL_DIVISOR,
    xy_mesh=None,
    q_star=None,
    q_partner=None,
):
    """Compute the orbit-closed extreme-tail mask and anchor without ``Wc0`` or ``B``.

    Returns ``(tail_mask, anchor, n_low, n_high, omega_min_after, omega_max_after)``.
    Peak GPU residency is ``0.75 * QM`` (``Omega`` + ``valid`` + bool masks).
    """
    (tail, _anchor_raw, anchor_reported,
     n_low, n_high, omega_min_after, omega_max_after, _omega_out) = (
        _coarsen_gn_ppm_tail_mask_impl(
            omega_qmunu, valid_qmunu, q_neg_index, fallback_omega,
            tail_divisor=tail_divisor, xy_mesh=xy_mesh,
            q_star=q_star, q_partner=q_partner,
        )
    )
    return (
        tail, anchor_reported,
        n_low, n_high,
        omega_min_after, omega_max_after,
    )


@partial(
    jax.jit,
    static_argnames=("tail_divisor", "xy_mesh", "q_star", "q_partner"),
    donate_argnums=(0, 1),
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
    """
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
    Wc_probe_adj = jnp.conj(transpose_xy(Wc_probe, xy_mesh))
    herm = 0.5 * (Wc_probe + Wc_probe_adj)
    anti = 0.5 * (Wc_probe - Wc_probe_adj)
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

    result, _ = jax.lax.scan(step, (*fields, *scalars),
                             jnp.arange(-(-nq // qb), dtype=jnp.int32), unroll=1)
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


@partial(jax.jit, donate_argnums=(0, 1), static_argnames=("n_log", "ordered", "xy_mesh"))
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
):
    """Fused 1-q subtraction ``Wc = W - V`` + raw GN/HL-PPM fit donating ``(W0_q, Wprobe_q)``.

    Shares :func:`_gn_ppm_fit_kernel` / :func:`_gn_ppm_fit_kernel_ordered` as its
    single source of truth.  ``star_q`` is a 1-element int64 array carrying this
    wedge row's star weight (``[1]`` on the full zone).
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
    return o, b, g, anti, ng, modes, omin, omax, rmin


@partial(jax.jit, donate_argnums=(0,))
def _gn_ppm_rescale_tail_b_slice(B_q, omega_q, tail_q, anchor):
    """1-q tail-lane residue update ``B' = B * (anchor / Omega)`` without ``Wc0``.

    On every tail lane ``eligible == True`` so ``B = -0.5 * Wc0 * Omega`` already
    holds with ``Omega > 0``.  Dividing by ``where(tail, Omega, 1.0)`` keeps dead
    ``Omega == 0`` lanes free of 0/0 NaNs while matching ``-0.5 * Wc0 * anchor``
    to ``< 4e-16``.
    """
    B_c = jnp.asarray(B_q, dtype=jnp.complex128)
    om = jnp.asarray(omega_q, dtype=jnp.float64)
    t = jnp.asarray(tail_q, dtype=bool)
    safe_om = jnp.where(t, om, jnp.asarray(1.0, dtype=jnp.float64))
    scale = (jnp.asarray(anchor, dtype=jnp.float64) / safe_om).astype(jnp.complex128)
    return jnp.where(t, B_c * scale, B_c)


@partial(jax.jit, donate_argnums=(0,))
def _gn_ppm_apply_tail_omega_inplace(omega_all, tail_mask, anchor):
    """In-place ``Omega = where(tail, anchor, Omega)``."""
    return jnp.where(
        jnp.asarray(tail_mask, dtype=bool),
        jnp.asarray(anchor, dtype=jnp.float64),
        jnp.asarray(omega_all, dtype=jnp.float64),
    )


@jax.jit
def _slice_1q_axis0(arr, q_i32):
    """Extract a 1-q leading slice ``arr[q:q + 1]`` with 1 compiled program."""
    return jax.lax.dynamic_slice_in_dim(arr, q_i32, 1, axis=0)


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
    xy_mesh=None,
):
    """Run exact global tail coarsening + CPU odd residue on host-staged ``QHostSpill`` poles.

    Peak GPU during tail coarsening is ``0.75 * QM`` (``Omega`` + ``valid`` + bool
    masks) via zero-concat streaming restore; ``Omega_host`` stays intact on host
    so ``Omega_dev`` is never spilled back, tail lanes are updated sparsely in-place
    on CPU in NumPy from 1-q slices of ``tail_mask``, and ``B_odd_host`` (when
    ``ordered=True``) is assembled on CPU per ``q`` while releasing ``a_odd_host``.

    Returns ``(Omega_host, B_host, B_odd_host, stats_dict)`` where ``stats_dict``
    carries ``n_tail_low``, ``n_tail_high``, ``omega_min_after``, ``omega_max_after``,
    ``tail_anchor_omega``, and ``odd_even_residue_ratio`` (when ``ordered``).
    """
    from common import collectives, timing

    nq = int(Omega_host.shape[0])
    fb = jnp.asarray(float(fallback_omega), dtype=jnp.float64)
    q_star_tuple = None if q_star is None else tuple(int(v) for v in np.asarray(q_star, dtype=np.int64).reshape(-1))

    n_tail_low = 0
    n_tail_high = 0
    omega_min_after = float(omega_min_raw)
    omega_max_after = float(omega_max_raw)
    tail_anchor = float("nan")
    odd_even_residue_ratio = None
    B_odd_host = None

    if coarsen_extreme_tails:
        if q_partner is None:
            if q_neg_index is None:
                raise ValueError(
                    "finalize_host_staged_gn_ppm_fit: coarsen_extreme_tails=True requires "
                    "q_neg_index (full BZ) or q_partner (q wedge)."
                )
            _qneg = np.asarray(q_neg_index, dtype=np.int32)
        else:
            _qneg = np.arange(nq, dtype=np.int32)

        tail_mask = None
        try:
            with timing.section("gn_ppm.fit.tail_mask"):
                Omega_dev = collectives.restore_q_host_spill_streaming(Omega_host, consume=False)
                valid_dev = collectives.restore_q_host_spill_streaming(valid_host, consume=False)
                try:
                    (tail_mask, anchor_j, n_low_j, n_high_j,
                     omega_min_after_j, omega_max_after_j) = _coarsen_gn_ppm_tail_mask(
                        Omega_dev, valid_dev, _qneg, fb,
                        tail_divisor=GN_PPM_EXTREME_TAIL_DIVISOR,
                        xy_mesh=xy_mesh, q_star=q_star_tuple, q_partner=q_partner,
                    )
                finally:
                    if isinstance(Omega_dev, jax.Array) and not Omega_dev.is_deleted():
                        Omega_dev.delete()
                    if isinstance(valid_dev, jax.Array) and not valid_dev.is_deleted():
                        valid_dev.delete()
                    del Omega_dev, valid_dev

                _tail_scalars = (
                    n_low_j, n_high_j, omega_min_after_j, omega_max_after_j, anchor_j,
                )
                if all(
                    getattr(x, "is_fully_addressable", True)
                    or getattr(x, "is_fully_replicated", False)
                    for x in _tail_scalars
                ):
                    _vals = [
                        float(np.asarray(v, dtype=np.float64).reshape(-1)[0])
                        for v in jax.device_get(_tail_scalars)
                    ]
                else:
                    _vals = [_scalar_to_host_float(x) for x in _tail_scalars]
                n_tail_low = int(_vals[0])
                n_tail_high = int(_vals[1])
                if n_valid:
                    omega_min_after = _vals[2]
                    omega_max_after = _vals[3]
                tail_anchor = _vals[4]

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
                    shards = tail_mask.addressable_shards
                    is_cpu_tail = all(
                        getattr(s.device, "platform", "") == "cpu" for s in shards
                    )
                    rep0 = None
                    if not is_cpu_tail:
                        from jax.sharding import NamedSharding, PartitionSpec as P
                        tail_mesh = getattr(getattr(tail_mask, "sharding", None), "mesh", None)
                        if tail_mesh is not None:
                            rep0 = NamedSharding(tail_mesh, P())
                        elif xy_mesh is not None:
                            rep0 = NamedSharding(xy_mesh, P())
                        else:
                            rep0 = jax.sharding.SingleDeviceSharding(shards[0].device)
                    for q in range(nq):
                        om_slot = Omega_host.q_shards[q]
                        b_slot = B_host.q_shards[q]
                        if is_cpu_tail:
                            shard_pairs = [
                                (shard.device, np.asarray(shard.data)[q:q + 1].astype(bool, copy=False))
                                for shard in shards
                            ]
                        else:
                            q_dev = collectives.device_put_process_local_cached(np.int32(q), rep0)
                            t_slice = _slice_1q_axis0(tail_mask, q_dev)
                            try:
                                slice_shards = t_slice.addressable_shards
                                for s in slice_shards:
                                    if hasattr(s.data, "copy_to_host_async"):
                                        s.data.copy_to_host_async()
                                shard_pairs = [
                                    (s.device, np.asarray(jax.device_get(s.data), dtype=bool))
                                    for s in slice_shards
                                ]
                            finally:
                                if isinstance(t_slice, jax.Array) and not t_slice.is_deleted():
                                    t_slice.delete()
                                del t_slice
                        for dev, t_np in shard_pairs:
                            if np.any(t_np):
                                om_buf = om_slot[dev]
                                b_buf = b_slot[dev]
                                if not om_buf.flags.writeable:
                                    om_buf = np.array(om_buf, copy=True)
                                    om_slot[dev] = om_buf
                                if not b_buf.flags.writeable:
                                    b_buf = np.array(b_buf, copy=True)
                                    b_slot[dev] = b_buf
                                scale = anchor_f64 / np.asarray(om_buf[t_np], dtype=np.float64)
                                b_buf[t_np] *= scale
                                om_buf[t_np] = anchor_f64
        finally:
            if isinstance(tail_mask, jax.Array) and not tail_mask.is_deleted():
                tail_mask.delete()
            del tail_mask

    if ordered and a_odd_host is not None:
        with timing.section("gn_ppm.fit.b_odd_cpu"):
            omega_p = float(abs(complex(z_probe).imag))
            wp2 = omega_p * omega_p
            two_wp = 2.0 * omega_p
            B_odd_host = collectives.allocate_q_host_spill(
                a_odd_host.shape, np.complex128, a_odd_host.sharding
            )
            b_max_loc = 0.0
            d_max_loc = 0.0
            for q in range(nq):
                b_slot = B_host.q_shards[q]
                om_slot = Omega_host.q_shards[q]
                a_slot = a_odd_host.q_shards[q]
                d_slot = {}
                for dev, a_buf in a_slot.items():
                    b_buf = b_slot[dev]
                    if b_buf.size:
                        b_max_loc = max(b_max_loc, float(np.max(np.abs(b_buf))))
                    om_buf = np.asarray(om_slot[dev], dtype=np.float64)
                    a_arr = np.asarray(a_buf, dtype=np.complex128)
                    scale = (wp2 + om_buf * om_buf) / two_wp
                    d_arr = np.where(om_buf > 0.0, (1j * a_arr) * scale, 0.0 + 0.0j)
                    if d_arr.size:
                        d_max_loc = max(d_max_loc, float(np.max(np.abs(d_arr))))
                    d_slot[dev] = np.ascontiguousarray(d_arr, dtype=np.complex128)
                B_odd_host.q_shards[q] = d_slot
                collectives.release_q_slice(a_odd_host, q, q + 1)
            gathered = collectives.all_gather_processes(
                np.asarray([b_max_loc, d_max_loc], dtype=np.float64)
            )
            b_max = float(np.max(gathered[:, 0]))
            d_max = float(np.max(gathered[:, 1]))
            odd_even_residue_ratio = d_max / b_max if b_max > 0.0 else d_max

    stats = dict(
        n_tail_low=n_tail_low,
        n_tail_high=n_tail_high,
        omega_min_after=omega_min_after,
        omega_max_after=omega_max_after,
        tail_anchor_omega=tail_anchor,
        odd_even_residue_ratio=odd_even_residue_ratio,
    )
    return Omega_host, B_host, B_odd_host, stats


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
        tau_full, beta, n_extra, err_odd = _mm.augment_odd_laplace(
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


def build_imag_quadrature(quad, omega_p, minimax_config, *, print_fn=None,
                          with_odd_kernel: bool = False):
    """Build imaginary-frequency minimax quadrature for x/(x²+ωp²).

    Uses the same energy interval as the static quadrature.
    ``with_odd_kernel`` adds the odd kernel ``ωp/(x²+ωp²)`` for the
    ordered-orientation χ₀ route (magnets) — see
    :func:`solve_laplace_minimax_imag_interval`.
    """
    quad_imag = solve_laplace_minimax_imag_interval(
        quad.x_min, quad.x_max, float(omega_p),
        target_error=float(minimax_config.target_error),
        max_nodes=int(minimax_config.max_nodes),
        print_fn=print_fn,
        with_odd_kernel=bool(with_odd_kernel),
    )
    if print_fn is not None:
        R = quad_imag.x_max / quad_imag.x_min
        n_even = quad_imag.node_count - int(quad_imag.n_odd_extra)
        log.info(
            f"  PPM imag-freq quadrature (ωp={float(omega_p):.4f} Ry): "
            f"R={R:.1f}, nodes={n_even}, err~{quad_imag.max_error:.1e}"
            f"  [{quad_imag.provenance or 'provenance unrecorded'}]")
        if quad_imag.alpha_odd is not None:
            log.info(
                "  PPM imag-freq ODD kernel ωp/(x²+ωp²) (ordered "
                f"orientations, TR-odd channel): +{quad_imag.n_odd_extra} "
                f"nodes -> {quad_imag.node_count} total, "
                f"err~{quad_imag.max_error_odd:.1e} (gate "
                f"{max(float(minimax_config.target_error), float(quad_imag.max_error)):.1e})")
    return quad_imag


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
    out = _imag_probe_response_rule(
        float(quad.x_min), float(quad.x_max), float(omega_p),
        float(minimax_config.target_error), bool(with_odd_kernel))
    if print_fn is not None:
        log.info(
            f"  PPM imag-freq quadrature (ωp={float(omega_p):.4f} Ry): "
            f"R={out.x_max / out.x_min:.1f}, "
            f"nodes={out.node_count}, err~{out.max_error:.1e}  [{out.provenance}]")
        if out.alpha_odd is not None:
            log.info(
                "  PPM imag-freq ODD kernel ωp/(x²+ωp²) (ordered orientations, TR-odd "
                f"channel): same {out.node_count} times, err~{out.max_error_odd:.1e}")
    return out


@lru_cache(maxsize=8)
def _imag_probe_response_rule(x_min, x_max, omega_p, tol, with_odd_kernel):
    """The probe rule for one window; SC maps with a retained window reuse it.

    Its arrays are read-only, because every caller shares the one instance.
    """
    rule = _mm.response_laplace_rule(
        x_min, x_max, np.asarray([1j * omega_p]), rel_tol=tol,
        ordered=bool(with_odd_kernel), reference_ry=x_min)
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
