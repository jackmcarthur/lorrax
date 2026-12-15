"""Two-point GN/HL-PPM fit and its adapter to shared dynamic Sigma.

The PPM-specific work ends after fitting one ``(Omega, B)`` pair for every
``(q, mu, nu)``.  :func:`compute_sigma_c_ppm_omega_grid` resolves invalid-pole
policy, writes those fields as a finalized one-pole MPA store, and delegates
all dynamic windows, box rules, cache use, tau execution and accumulation to
``gw.mpa.sigma``.  Only the static-COHSEX completion for invalid PPM poles
remains outside that store because it is frequency independent.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
from dataclasses import dataclass, replace
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Callable, NamedTuple
import weakref

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np

from common import timing
from common.log import get_logger

log = get_logger(__name__)

from common.units import RYD_TO_EV
from .gw_config import DynamicSigmaConfig, PPMConfig
from .minimax_screening import (
    GN_PPM_EXTREME_TAIL_DIVISOR,
    fit_gn_ppm_from_wc_pair,
)
from .ppm_windows import (
    branches_for_omega_grid,
    resolve_sigma_regularization,
)
from runtime.padding import PaddedAxis

if TYPE_CHECKING:
    from .band_extrapolation import BandBracketPlan


@dataclass(frozen=True)
class PPMBuildResult:
    omega_p: float
    Wc0_q: jax.Array | None   # (nq, μ, μ) static W^c(0) = W(0) − V; None when
                              # host-staged (invalid static reconstructed from
                              # B_q via (-2 / fallback_omega) * B_q).
                              # Identity: Wc0 = −2·B_q/Ω_q elementwise.
    B_q: object               # (nq, μ, μ) jax.Array or QHostSpill: (R_+ + R_-)/2
    Omega_q: object           # (nq, μ, μ) jax.Array or QHostSpill: pole frequency
    valid_mask_q: object      # (nq, μ, μ) jax.Array or QHostSpill or None
    unfulfilled_fraction: float
    n_nodes_static: int
    #: The odd residue D = (R_+ - R_-)/2 of the ordered-orientation fit on a
    #: measured-broken-TR deck.  Conduction branches consume R_+ = B + D;
    #: valence branches consume R_- = B - D.  ``None`` is the incumbent
    #: single-residue model.
    B_odd_q: object | None = None
    probe_hermiticity_residual: float | None = None
    odd_even_residue_ratio: float | None = None
    #: The q wedge the fields live on (a ``symmetry_maps.QirrOperator``
    #: carrying the tables, no values), or ``None``: the full zone (HL, an
    #: unreduced grid).  Every Sigma consumer unfolds them on load.
    q_wedge: object = None
    #: Configured fallback pole frequency (Ry) used on invalid modes so
    #: ``Wc0 = (-2 / fallback_omega) * B`` can reconstruct static COHSEX
    #: without retaining a separate ``Wc0_q`` tensor.
    fallback_omega: float = 2.0
    #: Whether ``B_q``, ``Omega_q``, ``valid_mask_q``, and optional ``B_odd_q``
    #: live on host as :class:`common.collectives.QHostSpill` (or on scratch disk
    #: in ``disk_pole_store``).
    host_staged: bool = False
    #: Optional scratch :class:`gw.mpa.poles.DiskPoleStore` holding ``Omega``,
    #: ``B``, optional ``B_odd``, and bit-packed ``valid_mask_bits`` on disk
    #: (0 B pole Host RAM).
    disk_pole_store: object | None = None


@lru_cache(maxsize=1)
def _residue_program():
    def _branch_residue(b, d, sign):
        return b + sign.astype(jnp.finfo(d.dtype).dtype) * d
    return jax.jit(_branch_residue)


def _residue_for_space(space: str, B_q, B_odd_q=None, *, mesh_xy):
    """The pole residue one Σ branch evolves: ``R_+`` (cond) or ``R_-`` (val).

    ``Σ_c(E) = Σ_occ ψψ†⊙R_-/(E−ε+Ω) + Σ_emp ψψ†⊙R_+/(E−ε−Ω)`` — the
    conduction (empty) A-space carries the +Ω residue, the valence
    (occupied) A-space the −Ω one (derivation §4, verified against the
    imaginary-axis contour in ``tests/test_gnppm_ordered_orientations.py``).
    With ``B_odd_q=None`` both branches get ``B_q`` and nothing about the
    incumbent path changes, not even the object identity.  A zero-valued
    ``B_odd_q`` (the explicit broken-TR debug A/B arm) likewise gives
    ``R_+ = R_- = B_q`` while retaining the odd-channel observability seam.
    """
    if space not in ("cond", "val"):
        raise ValueError(
            f"_residue_for_space: space must be 'cond' or 'val'; got {space!r}")
    if B_odd_q is None:
        return B_q
    from common.collectives import device_put_process_local_cached
    from .ppm_accumulators import _run_priced
    sign_val = np.float64(1.0 if space == "cond" else -1.0)
    sign_arg = (
        device_put_process_local_cached(sign_val, NamedSharding(mesh_xy, P()))
        if mesh_xy is not None else jnp.asarray(sign_val)
    )
    return _run_priced(_residue_program(), B_q, B_odd_q, sign_arg, mesh=mesh_xy,
                       label="Sigma branch residue")


@lru_cache(maxsize=16)
def band_diagonal_slots(mesh_xy, ndim: int):
    """Band diagonal of a ``P(..., 'x', 'y')`` band-tiled array, kept in place.

    ``(..., nb, nb) -> (..., nb, p_y)`` at the same spec: the tile that owns
    element ``(n, n)`` writes it into its one slot, every other slot is an
    exact zero, so the sum over the last axis is the diagonal bit for bit and
    nothing moves between ranks.  Needs a square processor mesh.
    """
    from jax import shard_map
    if int(mesh_xy.shape["x"]) != int(mesh_xy.shape["y"]):
        raise ValueError("band-diagonal slots need a square processor mesh")
    spec = P(*((None,) * (ndim - 2)), "x", "y")

    def slots(tile):
        own = jax.lax.axis_index("x") == jax.lax.axis_index("y")
        diag = jnp.diagonal(tile, axis1=-2, axis2=-1)
        return jnp.where(own, diag, jnp.zeros((), tile.dtype))[..., None]

    return shard_map(slots, mesh=mesh_xy, in_specs=spec, out_specs=spec,
                     check_vma=False)


@lru_cache(maxsize=8)
def _diagonal_of_cube_fn(mesh_xy):
    return jax.jit(band_diagonal_slots(mesh_xy, 4))


@lru_cache(maxsize=8)
def _diagonal_sum_fn(mesh_xy):
    def _sum_diag_slots(values):
        return jnp.sum(values, axis=-1)
    return jax.jit(_sum_diag_slots, out_shardings=NamedSharding(mesh_xy, P()))


@lru_cache(maxsize=8)
def _diagonal_slots_read_fn(mesh_xy):
    def _read_diag_slots(values, s, k, n):
        return jnp.sum(values, axis=-1)[s, k, n]
    return jax.jit(_read_diag_slots, out_shardings=NamedSharding(mesh_xy, P()))


@dataclass(frozen=True)
class BandDiagonalSlots:
    """The band diagonal of a Sigma(omega) cube without the cube.

    ``values`` is ``(n_omega, nk, nb, p_y)`` at ``P(None, None, 'x', 'y')``
    (:func:`band_diagonal_slots`).  The readers return what the same reads of
    the cube return.
    """
    values: jax.Array
    mesh_xy: Mesh

    def logical(self, band_axis=None, *, host=True):
        """``(n_omega, nk, nb_logical)`` on the host (None with ``host=False``)."""
        diagonal = _diagonal_sum_fn(self.mesh_xy)(self.values)
        if not host:
            return None
        diagonal = np.asarray(diagonal)
        if band_axis is not None:
            from runtime.padding import strip_axis
            diagonal = np.asarray(strip_axis(diagonal, band_axis, axis=-1))
        return diagonal

    def at_omega_slots(self, slots_s_kn):
        """``d[slots[s, k, n], k, n]`` on the host, (n_slot, nk, nb_logical)."""
        slots = np.asarray(slots_s_kn)
        k_idx = np.arange(slots.shape[1])[None, :, None]
        n_idx = np.arange(slots.shape[-1])[None, None, :]
        return np.asarray(_diagonal_slots_read_fn(self.mesh_xy)(
            self.values, slots, k_idx, n_idx))

    def block_until_ready(self):
        self.values.block_until_ready()
        return self


#: The on-shell evaluation tables, in slot order (:func:`on_shell_request`).
#: ``pair``: E_eval as the QSGW build reads it (``sigma_out_of_grid``);
#: ``eval0``/``dft0``: E_eval and E_DFT under the eqp readers' rule (an
#: uncovered state reads Sigma(omega = 0)); ``zero``/``edge`` (the SC
#: grid-edge census, ``sigma_out_of_grid = static`` only): omega = 0 and the
#: sampled range's edge nearer each state.  A table equal to an earlier one
#: is not repeated; :meth:`OnShellRequest.slot` resolves the name.
ON_SHELL_TABLES = ("pair", "eval0", "dft0", "zero", "edge")


@dataclass(frozen=True)
class OnShellRequest:
    """Where an on-shell Sigma_c is evaluated: one energy per state and table.

    ``tables_ry`` ``(n_table, nk, nb_logical)`` float64, Ry, measured from the
    Sigma body's omega reference, full BZ, logical Sigma bands; table 0 is
    ``pair``.  ``parent_ry`` is the same tables on the parent k rows the sweep
    evaluates (``centroid_k_unfold.parent_rows``), ``frequencies_ry`` their
    sorted distinct union, the planner's frequency list, and ``parent_index``
    each parent entry's position in it.  ``covered_kn`` marks the states whose
    E_eval lies inside the sampled range ``omega_range_ev``; the derivative
    slot is read only there (Z = 1 elsewhere, as the grid's clamped probes
    gave).
    """
    tables_ry: np.ndarray
    names: tuple
    aliases: dict
    parent_ry: np.ndarray
    frequencies_ry: np.ndarray
    parent_index: np.ndarray
    covered_kn: np.ndarray
    omega_range_ev: tuple

    @property
    def n_table(self) -> int:
        return int(self.tables_ry.shape[0])

    @property
    def n_slot(self) -> int:
        """One value slot per table, then dSigma/domega on ``pair``."""
        return self.n_table + 1

    def slot(self, name: str) -> int:
        """The diagonal slot of table ``name`` (``"derivative"``: the last)."""
        if name == "derivative":
            return self.n_table
        return int(self.aliases[name])

    def table_ev(self, name: str) -> np.ndarray:
        return self.tables_ry[self.slot(name)] * RYD_TO_EV

    def select_k(self, select_rows) -> "OnShellRequest":
        """The request on the k rows ``select_rows`` keeps (a leading-axis selector).

        The parent-row fields are the sweep's and stay as they are."""
        tables = np.moveaxis(np.asarray(select_rows(np.moveaxis(self.tables_ry, 1, 0))), 0, 1)
        return replace(self, tables_ry=tables,
                       covered_kn=np.asarray(select_rows(np.asarray(self.covered_kn))))


def on_shell_request(*, e_eval_rel_ev, e_dft_rel_ev, omega_range_ev, out_of_grid,
                     irr_idx, n_parent, edge_window_ev=None):
    """The on-shell tables for one Sigma call (:class:`OnShellRequest`).

    ``e_eval_rel_ev`` / ``e_dft_rel_ev`` ``(nk, nb)``: the energies the QSGW
    ansatz evaluates Sigma at and the DFT energies, both measured from the
    Sigma body's omega reference.  ``omega_range_ev`` is the sampled range
    (``config.omega_grid_ev``: only its extent is read).  The read rules are
    :func:`gw.qsgw_utils.sigma_eval_omega` for ``pair`` (what H reads) and
    the eqp readers' Sigma(omega = 0) rule for ``eval0``/``dft0``.
    ``irr_idx``/``n_parent``: the full-k -> parent map of the sweep's k plan.
    ``edge_window_ev`` (the SC growth window, ``sigma_out_of_grid = static``):
    add the ``zero`` and ``edge`` tables of the grid-edge census
    (``qsgw_utils.sigma_grid_edge_ambiguity``).

    ``GATE on_shell_star_invariant``: the energies must be the same at every
    k of a star (within 1e-9 Ry), since the wedge Sigma is evaluated at its
    parent's energies and transported to the star.
    """
    from .centroid_k_unfold import parent_rows
    from .qsgw_utils import omega_coverage, sigma_eval_omega
    grid = np.asarray(omega_range_ev, dtype=np.float64)
    e_eval = np.asarray(e_eval_rel_ev, dtype=np.float64)
    e_dft = np.asarray(e_dft_rel_ev, dtype=np.float64)
    if e_eval.shape != e_dft.shape or e_eval.ndim != 2:
        raise ValueError(f"on_shell_request: E_eval {e_eval.shape} and E_DFT "
                         f"{e_dft.shape} must be one (nk, nb) shape")
    lo, hi = float(grid[0]), float(grid[-1])
    if not lo <= 0.0 <= hi:
        raise ValueError("on_shell_request: omega = 0 must lie in the sampled range "
                         f"[{lo:.3f}, {hi:.3f}] eV")
    pair = sigma_eval_omega(grid, e_eval, out_of_grid)[0]
    covered = omega_coverage(grid, e_eval)[0]
    candidates = [("pair", pair), ("eval0", np.where(covered, e_eval, 0.0)),
                  ("dft0", np.where(omega_coverage(grid, e_dft)[0], e_dft, 0.0))]
    if edge_window_ev is not None:
        top = (np.abs(e_eval - max(hi, float(edge_window_ev[1])))
               <= np.abs(e_eval - min(lo, float(edge_window_ev[0]))))
        candidates += [("zero", np.zeros_like(e_eval)), ("edge", np.where(top, hi, lo))]
    tables, names, aliases = [], [], {}
    for name, table in candidates:
        for i, kept in enumerate(tables):
            if np.array_equal(kept, table):
                aliases[name] = i
                break
        else:
            aliases[name] = len(tables)
            tables.append(table)
            names.append(name)
    tables_ry = np.stack(tables) / RYD_TO_EV
    parent = np.asarray(parent_rows(irr_idx, int(n_parent), tables_ry, axis=1))
    drift = float(np.max(np.abs(parent[:, np.asarray(irr_idx)] - tables_ry), initial=0.0))
    if drift > 1.0e-9:
        raise ValueError(
            f"GATE on_shell_star_invariant: the on-shell energies differ by {drift:.3e} Ry "
            "between k points of one star")
    frequencies, index = np.unique(parent, return_inverse=True)
    return OnShellRequest(
        tables_ry=tables_ry, names=tuple(names), aliases=aliases, parent_ry=parent,
        frequencies_ry=frequencies,
        parent_index=np.asarray(index, dtype=np.int32).reshape(parent.shape),
        covered_kn=np.asarray(covered, dtype=bool), omega_range_ev=(lo, hi))


def slots_from_diagonal(diag, n_slot_cols):
    """``(..., nb)`` -> the :func:`band_diagonal_slots` layout ``(..., nb, p_y)``.

    Band ``n`` lives on the tile row block ``n // (nb / p_y)``, whose diagonal
    tile writes it into column ``n // (nb / p_y)``; every other column is an
    exact zero.  An elementwise select, so it fuses into its consumer.
    """
    nb = int(diag.shape[-1])
    block = nb // int(n_slot_cols)
    owner = (jnp.arange(nb)[:, None] // block) == jnp.arange(int(n_slot_cols))[None, :]
    return jnp.where(owner, diag[..., :, None], jnp.zeros((), diag.dtype))


def _diag_matrix(diag):
    """``(..., nb)`` -> ``(..., nb, nb)`` with ``diag`` on the band diagonal (fused select)."""
    nb = int(diag.shape[-1])
    eye = jnp.arange(nb)[:, None] == jnp.arange(nb)[None, :]
    return jnp.where(eye, diag[..., :, None], jnp.zeros((), diag.dtype))


@lru_cache(maxsize=8)
def _on_shell_head_fn(mesh_xy):
    """Add a band-diagonal head to an on-shell Sigma: the pair's diagonal and
    every value slot get the head's value at their table, the derivative slot
    its derivative.  ``head`` is ``(n_slot, nk, nb_carrier)`` replicated;
    ``pair_head`` its pair-table row twice."""
    spec = NamedSharding(mesh_xy, P(None, None, "x", "y"))

    def add(pair, slots, head, pair_head):
        slots = slots + slots_from_diagonal(head, slots.shape[-1])
        return (None if pair is None else pair + _diag_matrix(pair_head)), slots
    return jax.jit(add, out_shardings=(spec, spec))


@dataclass(frozen=True)
class OnShellSigma:
    """Sigma_c on shell: the QSGW pair and the eqp readers' diagonals, no omega axis.

    ``pair`` ``(2, nk, nb, nb)`` at ``P(None, None, 'x', 'y')``:
    ``pair[0, k, m, n] = Sigma_mn(k, omega_km)`` and ``pair[1, k, m, n] =
    Sigma_mn(k, omega_kn)`` on ``request``'s ``pair`` table; ``None`` for a
    diagonal-only twin.  ``slots`` ``(n_slot, nk, nb, p_y)`` at the same spec
    (:func:`band_diagonal_slots` layout): the band diagonal on each table, then
    dSigma_nn/domega on ``pair``.  Every array is Ry (the derivative is
    dimensionless) on the full BZ and the padded band carrier.
    """
    pair: "jax.Array | None"
    slots: jax.Array
    request: OnShellRequest
    mesh_xy: Mesh
    #: The ``(n_slot, nk, nb_carrier)`` host diagonals, read once (:meth:`diagonal`).
    _diagonals: "np.ndarray | None" = dataclasses.field(
        default=None, init=False, repr=False, compare=False)

    @property
    def shape(self):
        """The pair's shape (its slot axis leads)."""
        return tuple(self.pair.shape) if self.pair is not None else tuple(self.slots.shape)

    @property
    def dtype(self):
        return self.slots.dtype

    def diagonal(self, name: str, band_axis=None):
        """``(nk, nb_logical)`` on the host: table ``name``'s diagonal, or ``"derivative"``.

        Every slot's diagonal is read in one collective the first time any is
        asked for (every rank enters it) and served from the host after."""
        if self._diagonals is None:
            object.__setattr__(self, "_diagonals",
                               np.asarray(_diagonal_sum_fn(self.mesh_xy)(self.slots)))
        value = self._diagonals[self.request.slot(name)]
        if band_axis is not None:
            from runtime.padding import strip_axis
            value = np.asarray(strip_axis(value, band_axis, axis=-1))
        return value

    def with_head(self, head, band_axis=None):
        """Add the band-diagonal q->0 head (``head_correction.HeadSigmaDiag``)."""
        if head is None:
            return self
        from common.collectives import device_put_process_local
        values, deriv = [], None
        for name in self.request.names:
            v, d = head.on_shell(self.request.tables_ry[self.request.slot(name)])
            values.append(v)
            if name == "pair":
                deriv = d
        rows = np.stack(values + [deriv])
        carrier = int(self.slots.shape[2])
        if rows.shape[-1] != carrier:
            rows = np.pad(rows, ((0, 0), (0, 0), (0, carrier - rows.shape[-1])))
        rep = NamedSharding(self.mesh_xy, P())
        head_rows = device_put_process_local(np.asarray(rows, np.complex128), rep)
        pair_head = device_put_process_local(
            np.ascontiguousarray(np.broadcast_to(rows[:1], (2,) + rows.shape[1:])), rep)
        pair, slots = _on_shell_head_fn(self.mesh_xy)(
            self.pair, self.slots, head_rows, pair_head)
        return replace(self, pair=pair, slots=slots)

    def select_k(self, select_rows) -> "OnShellSigma":
        """On the k rows ``select_rows`` keeps (a leading-axis selector)."""
        def rows(a):
            return None if a is None else jnp.moveaxis(
                select_rows(jnp.moveaxis(a, 1, 0)), 0, 1)
        return replace(self, pair=rows(self.pair), slots=rows(self.slots),
                       request=self.request.select_k(select_rows))

    def __add__(self, other: "OnShellSigma") -> "OnShellSigma":
        """The sum of two evaluations of one request (the four-current classes)."""
        return add_on_shell_term(self, other)

    def __sub__(self, other: "OnShellSigma") -> "OnShellSigma":
        """The difference of two evaluations of one request (the ordered-residue twin)."""
        if other.request is not self.request:
            raise ValueError("OnShellSigma: a difference needs one request")
        sub = _on_shell_binop_fn(self.mesh_xy)
        sign = _on_shell_sign(self.mesh_xy, sub=True)
        return replace(self, slots=sub(self.slots, other.slots, sign),
                       pair=None if self.pair is None else sub(self.pair, other.pair, sign))

    def block_until_ready(self):
        jax.block_until_ready((self.pair, self.slots))
        return self


def _on_shell_sign(mesh_xy, *, sub: bool):
    from common.collectives import device_put_process_local_cached
    return device_put_process_local_cached(
        np.float64(-1.0 if sub else 1.0), NamedSharding(mesh_xy, P()))


@lru_cache(maxsize=16)
def _on_shell_binop_fn(mesh_xy):
    def _binop(a, b, sign):
        if a is None:
            return None
        return a + sign.astype(jnp.finfo(b.dtype).dtype) * b
    return jax.jit(_binop, out_shardings=NamedSharding(mesh_xy, P(None, None, "x", "y")))


def is_on_shell(sigma) -> bool:
    """Whether ``sigma`` is the on-shell evaluation; else the omega-grid cube
    (``sigma_omega_grid_debug``)."""
    return isinstance(sigma, OnShellSigma)


@dataclass(frozen=True)
class BandCountCube:
    """The cumulative band-count points of the on-shell Sigma_c, served one at a time.

    The sweep keeps, on the FILE wedge, the pair of the first and of the last
    count (``matrices``, each ``(2, n_wedge_k, nb, nb)``) and the diagonal
    slots of EVERY count (``slot_diagonals``, each ``(n_slot, n_wedge_k, nb,
    p_y)``).  That is what the band extrapolation reads: the fit takes each
    count's diagonals (:meth:`diagonal`), and its matrix combines N1 and N3
    only, N2 carrying weight zero (``SpectralShellFit.weights``); the
    derivative and the eqp tables of the extrapolated Sigma combine every
    count's slots.  :meth:`point` returns a matrix count on the full BZ as an
    :class:`OnShellSigma`.

    On the omega grid (``request`` None, ``sigma_omega_grid_debug``) the
    matrices are ``(n_omega, n_wedge_k, nb, nb)``, ``diagonals`` holds the
    band diagonal of every count between the first and the last, and
    :meth:`point` returns ``(n_omega, nk, nb, nb)`` at ``P(None, None, 'x',
    'y')``.  The ``(n_count, n_omega, nk, nb, nb)`` cube is never made (Na
    8^3 at 1001 omega: 42.4 GiB per rank in one allocation at P4).

    ``fresh``: ``unfold`` returns a new buffer.  Where the wedge is the full
    BZ it is false and a matrix point IS the stored array.
    """
    matrices: list
    slot_diagonals: list
    #: wedge pair -> full BZ; wedge diagonal slots -> full BZ.
    unfold: Callable
    unfold_rows: Callable
    nk: int
    fresh: bool
    mesh_xy: Mesh
    #: The on-shell evaluation, or None (the omega grid).
    request: "OnShellRequest | None"
    #: Added to every point: ``(nk, nb, nb)``, the PPM static-limit term (the
    #: same at every energy), or an :class:`OnShellSigma` of the four-current
    #: classes and constant that are not extrapolated
    #: (``gw.mpa.sector_sigma.compute_sector_sigma``); on the grid that is
    #: ``(n_omega, nk, nb, nb)`` on the full BZ.
    term: "jax.Array | OnShellSigma | None" = None
    #: Grid only: the band diagonal of each count between the first and last.
    diagonals: list = dataclasses.field(default_factory=list)
    #: The counts whose matrix ``matrices`` holds, ascending
    #: (``band_extrapolation_checkpoints``: the main plan's N1 and N3 among
    #: the union's counts); ``()`` is the first and the last.
    matrix_index: tuple = ()

    @property
    def shape(self):
        if self.request is None:
            n_omega, _, nb_i, nb_j = self.matrices[0].shape
            return (len(self.matrices) + len(self.diagonals), n_omega, int(self.nk), nb_i, nb_j)
        _, nk, nb_i, nb_j = self.matrices[0].shape
        return (len(self.slot_diagonals), 2, int(self.nk), nb_i, nb_j)

    def diagonal_only(self, i: int) -> bool:
        if self.matrix_index:
            return int(i) not in self.matrix_index
        return 0 < int(i) < self.shape[0] - 1

    def _matrix(self, i: int):
        if self.matrix_index:
            return self.matrices[self.matrix_index.index(int(i))]
        return self.matrices[0 if int(i) == 0 else -1]

    def restrict(self, indices) -> "BandCountCube":
        """The counts ``indices`` (ascending) as a cube of their own.

        The first and the last of them must carry their matrix; the counts
        between are served by their diagonal.  On shell only (the union sweep
        of ``band_extrapolation_checkpoints`` keeps the matrices of its main
        plan's N1 and N3).  The members are shared, not copied.
        """
        idx = tuple(int(i) for i in indices)
        if self.request is None:
            raise ValueError("BandCountCube.restrict: on-shell cubes only")
        if list(idx) != sorted(set(idx)) or not idx:
            raise ValueError(f"BandCountCube.restrict: indices {idx} must ascend")
        if self.diagonal_only(idx[0]) or self.diagonal_only(idx[-1]):
            raise ValueError(
                f"BandCountCube.restrict: counts {idx[0]} and {idx[-1]} must keep "
                f"their matrix; kept {self.matrix_index or (0, self.shape[0] - 1)}")
        ends = (idx[0],) if len(idx) == 1 else (idx[0], idx[-1])
        return dataclasses.replace(
            self, matrices=[self._matrix(i) for i in ends], diagonals=[],
            slot_diagonals=[self.slot_diagonals[i] for i in idx], matrix_index=())

    def point(self, i: int) -> OnShellSigma:
        if self.diagonal_only(i):
            raise ValueError(
                f"BandCountCube: count {i} is kept on its band diagonal "
                f"only; read it with diagonal({i})")
        value = self.unfold(self._matrix(i))
        if self.request is None:
            if self.term is None:
                return value
            return _add_static_term_fn(value.sharding, self.fresh)(value, self.term)
        return self._point(i, value)

    def diagonal(self, i: int) -> OnShellSigma:
        """Count ``i``'s diagonal slots on the full BZ (a diagonal-only point).

        On the grid: the count's band diagonal, without its cube."""
        if self.request is None:
            return self._grid_diagonal(i)
        return self._point(i, None)

    def _point(self, i: int, pair) -> OnShellSigma:
        point = OnShellSigma(pair=pair, slots=self.unfold_rows(self.slot_diagonals[int(i)]),
                             request=self.request, mesh_xy=self.mesh_xy)
        return point if self.term is None else add_on_shell_term(point, self.term)

    def _grid_diagonal(self, i: int) -> "BandDiagonalSlots":
        slots = (self.diagonals[int(i) - 1] if self.diagonal_only(i) else
                 _diagonal_of_cube_fn(self.mesh_xy)(self._matrix(i)))
        slots = self.unfold_rows(slots)
        if self.term is not None:
            slots = _add_term_slots_fn(self.mesh_xy, self.term.ndim)(slots, self.term)
        return BandDiagonalSlots(slots, self.mesh_xy)

    def block_until_ready(self):
        jax.block_until_ready((self.matrices, self.diagonals, self.slot_diagonals))
        return self

    def release(self):
        """Drop the stored counts once the extrapolation has consumed them
        (without symmetry they are the points themselves)."""
        self.matrices.clear()
        self.diagonals.clear()
        self.slot_diagonals.clear()

    def _combine(self, other, *, sub: bool):
        label = "difference" if sub else "sum"
        if self.term is not None or other.term is not None:
            raise ValueError(f"BandCountCube: a {label} is taken before the static term")
        if not sub and other.request is not self.request:
            raise ValueError("BandCountCube: a sum needs one on-shell request (or none)")
        op = (lambda a, b: a - b) if sub else (lambda a, b: a + b)
        return replace(
            self,
            matrices=[op(a, b) for a, b in zip(self.matrices, other.matrices)],
            diagonals=[op(a, b) for a, b in zip(self.diagonals, other.diagonals)],
            slot_diagonals=[op(a, b) for a, b in zip(self.slot_diagonals, other.slot_diagonals)])

    def __sub__(self, other):
        return self._combine(other, sub=True)

    def __add__(self, other):
        """The sum of two sweeps' counts on one plan (the causal branches of one sweep)."""
        return self._combine(other, sub=False)


@lru_cache(maxsize=8)
def _on_shell_static_term_fn(mesh_xy, n_table):
    """An omega-independent ``(nk, nb, nb)`` term on an on-shell Sigma: both pair
    slots and every value slot take it, the derivative slot nothing."""
    term_slots = band_diagonal_slots(mesh_xy, 3)
    spec = NamedSharding(mesh_xy, P(None, None, "x", "y"))

    def add(pair, slots, term):
        d = term_slots(term)[None]
        slots = slots + jnp.concatenate(
            [jnp.broadcast_to(d, (n_table,) + d.shape[1:]),
             jnp.zeros_like(d)], axis=0)
        return (None if pair is None else pair + term[None]), slots
    return jax.jit(add, out_shardings=(spec, spec))


def add_on_shell_term(point: OnShellSigma, term) -> OnShellSigma:
    """``point + term``: a static ``(nk, nb, nb)`` term or an on-shell one."""
    if isinstance(term, OnShellSigma):
        if term.request is not point.request:
            raise ValueError("on-shell term: evaluated on a different request")
        add = _on_shell_binop_fn(point.mesh_xy)
        sign = _on_shell_sign(point.mesh_xy, sub=False)
        return replace(point, slots=add(point.slots, term.slots, sign),
                       pair=(None if point.pair is None else add(point.pair, term.pair, sign)))
    if term.ndim != 3:
        raise ValueError(f"on-shell term: a static (nk, nb, nb) term, got {term.shape}")
    pair, slots = _on_shell_static_term_fn(point.mesh_xy, point.request.n_table)(
        point.pair, point.slots, term)
    return replace(point, pair=pair, slots=slots)


@lru_cache(maxsize=8)
def _add_term_slots_fn(mesh_xy, ndim=3):
    """Diagonal slots of ``sigma + term`` from those of ``sigma``: the owning
    slot adds the term's diagonal, the zero slots add zero.  ``ndim``: the
    term's, 3 (one ω-independent term) or 4 (one per ω)."""
    term_slots = band_diagonal_slots(mesh_xy, ndim)
    lead = (None,) * (4 - ndim)

    def _add_slots(slots, term):
        return slots + term_slots(term)[lead]

    return jax.jit(_add_slots,
                   out_shardings=NamedSharding(mesh_xy, P(None, None, "x", "y")))


@dataclass(frozen=True)
class SigmaOmegaResult:
    # A bracketed sum (every PPM run; MPA under band extrapolation) carries a
    # :class:`BandCountCube`: point ``i`` is Σ_c summed over bands
    # ``[0, band_counts[i])``, so the last point is the ordinary full-band
    # Σ_c.  One point in the ordinary case (``band_counts == (nband,)``), 3
    # under ``use_band_extrapolation``.  An unbracketed MPA sum carries the
    # :class:`OnShellSigma` itself, its arrays at P(None, None, 'x', 'y'); a
    # grid one (``sigma_omega_grid_debug``) the ``(n_omega, nk, nb, nb)``
    # array, band-tiled the same way (qsgw_utils.is_band_sharded_sigma_omega).
    sigma_c_kij: 'OnShellSigma | BandCountCube | jax.Array'
    #: Logical Sigma band window and its square mesh carrier.  Consumers keep
    #: the carrier while either band axis is sharded and derive every mask or
    #: slice from this receipt.
    band_axis: PaddedAxis | None = None
    #: Optional exact ordered-residue contribution on the SAME request:
    #: ``Sigma_c[B,D] - Sigma_c[B,D=0]``.  GN-PPM carries this beside the
    #: result in ``PPMOutputs`` because of its band-bracket pipeline; MPA has
    #: no bracket tail and carries it here.  ``None`` is the TRS/incumbent
    #: route and preserves its object graph.
    sigma_c_odd_kij: 'OnShellSigma | jax.Array | None' = None
    #: The LOGICAL band count each leading-axis element sums to.  Aligned
    #: with ``sigma_c_kij``'s axis 0; the extrapolation reads both together
    #: and nothing else needs either.
    band_counts: tuple[int, ...] = ()
    #: ``(n_bracket, nk, nb, nb)`` Ry, or ``None``.  The CUMULATIVE Coulomb-hole
    #: half of the ``ppm_invalid_mode="static_limit"`` term at each of
    #: ``band_counts`` — the part of Σ_c that is a static Coulomb hole and is
    #: therefore folded in as a CONSTANT rather than extrapolated.  Present
    #: only when the extrapolation is running (``len(band_counts) > 1``) and
    #: the run has invalid poles to treat.  It is NOT a component to be added
    #: to ``sigma_c_kij`` — that fold already happened; it is the evidence for
    #: how much of ``S_inf`` was never extrapolated
    #: (``band_extrapolation.static_limit_tail_ruling``).
    static_coh_at_counts: np.ndarray | None = None
    #: Measured fit-level ``max|D|/max|B|`` for an ordered MPA store.  Kept
    #: here so the shared driver report does not re-read or re-fit poles.
    odd_even_residue_ratio: float | None = None
    #: The energy (Ry) the omega axis of THIS body is measured from: the
    #: current bundle's midgap (``_prepare_sigma_state``).  The
    #: finalizer must read Sigma back in this frame; without it the lookup
    #: fell back to ``wfn.efermi`` (the DFT midgap), off by 0.5-1.1 eV on
    #: CrI3 16x16 SC (audit 2026-09-23 item 2).  None on non-PPM results.
    efermi_ry: float | None = None
    #: The omega grid of a grid result (``sigma_omega_grid_debug``): the
    #: cube's leading axis, Ry and eV.  None on shell.
    omega_ry: np.ndarray | None = None
    omega_ev: np.ndarray | None = None
    #: ``keep_branches`` sweeps only: ``{"cond": Sigma_p, "val": Sigma_h}``, the
    #: dynamic body of each causal branch (``gw.mpa.sigma.BRANCH_SPACES``), each
    #: of ``sigma_c_kij``'s type before any static term: Sigma_c = Sigma_p +
    #: Sigma_h (+ the PPM invalid-pole static term, + the caller's head).
    #: ``None`` is the incumbent result (docs/theory/td_agw_dynamical.md §1.5).
    branches: dict | None = None




# ---------------------------------------------------------------------------
#  Physics-state prep — single jit that collapses the scattered trace-time
#  jnp operations the driver used to emit (Fermi level, band masks, PPM
#  pole masks, invalid-count tallies).
# ---------------------------------------------------------------------------

class _SigmaPhysicsState(NamedTuple):
    efermi: jax.Array          # scalar
    E_cond: jax.Array          # (nk, nb_full)  max(enk - efermi, 0)
    H_val: jax.Array           # (nk, nb_full)  max(efermi - enk, 0)
    cond_mask: jax.Array       # (nk, nb_full)  bool
    val_mask: jax.Array        # (nk, nb_full)  bool
    B_corr: jax.Array          # (nq, μ, μ)     c128, ready-to-contract B_q
    Omega_abs: jax.Array       # (nq, μ, μ)     f64,  max(Re Ω_q, 0)
    B_mask: jax.Array          # (nq, μ, μ)     bool, B_mask_raw & valid
    invalid_mask: jax.Array    # (nq, μ, μ)     bool, logical modes with Ω²<0
    n_total_modes: jax.Array   # scalar int64
    n_invalid: jax.Array       # scalar int64


def assert_gapped_occupations_for_ppm(occ_full, *, print_fn=print) -> int:
    """Refuse a GN/HL-PPM Σ whose occupation table has a Fermi-crossing band.

    Returns the number of crossing bands (always 0 on the accepted path), so
    a caller or a test reads a NUMBER rather than the absence of an
    exception.

    WHAT IS MEASURED, AND WHY THE MATERIAL CHECK DOES NOT ANSWER IT.
    ``gw_config.validate_material_inputs`` already refuses GN-PPM on a WFN
    whose occupations are fractional (``GATE gn_ppm_refuses_metals``, owner
    ruling 2026-09-17: GN-PPM is never allowed for metals).  A WFN written
    with integer occupations can still carry a band that crosses the Fermi
    level of the step table, and that is a property of the spectrum.  So the
    measurement here is on the occupation table:

        band n crosses E_F  <=>  occ[:, n] > 0.5 is not constant over k.

    ``wavefunction_bundle._build_occ`` fills ``occ`` as ``(enk <= efermi)``,
    exactly 0.0/1.0, so on a gapped system every band is uniformly occupied
    or uniformly empty and this is exactly zero.  A crossing band is the one
    thing that makes it nonzero, and it needs no tolerance: the predicate is
    over an integer table.

    WHAT GOES WRONG IF IT RUNS ANYWAY, which is why this refuses rather than
    warns.  ``_prepare_sigma_state`` builds ``vbm = max(enk | occupied)`` and
    ``cbm = min(enk | empty)``; with a crossing band ``vbm > cbm``, so the
    midgap ``0.5*(vbm+cbm)`` is not in any gap and the Sigma frame built
    on it is meaningless.  It then clips
    ``E_cond = max(enk - efermi, 0)`` and ``H_val = max(efermi - enk, 0)``, so
    a band on the wrong side of that pseudo-Fermi level cannot even be
    REPRESENTED — its dynamic denominator collapses to the ω = 0 edge.  Every
    array keeps its shape and the run completes.  Measured on Na bcc SOC 48b
    (`reports/occupation_threshold_all_paths_2026-08-16/evidence/probe_na.log`,
    JID 57138992): MP1 gives f in [-0.002194, +1.031587] with 150
    negative-lobe and 12 over-one (k,n) entries, and the step split assigns
    every one of them fully to one branch with weight 1.

    This is the SCOPE LIMIT the module has documented in prose since the
    ``TODO(metal-greens)`` at ``_prepare_sigma_state`` was written, enforced.
    The port itself — feeding the iteration's ``OccupationState`` into
    ``branches_for_omega_grid`` as ``cond_weight = 1-f`` / ``val_weight = f``
    — remains open work; a documented limitation that nothing enforces is a
    limitation only the reader has.
    """
    occ = np.asarray(jax.device_get(occ_full))
    if occ.ndim != 2:
        raise ValueError(
            f"assert_gapped_occupations_for_ppm: expected (nk, nb) "
            f"occupations, got shape {occ.shape}")
    filled = occ > 0.5
    crossing = np.flatnonzero(filled.any(axis=0) & ~filled.all(axis=0))
    if crossing.size == 0:
        return 0
    # No override: GN-PPM is not allowed for metals (owner ruling
    # 2026-09-17), and the former crossing-bands environment debugging
    # hatch was the one way to run it on a Fermi-crossing spectrum.
    raise ValueError(
        f"GATE ppm_sigma_gapped_occupations: this spectrum has "
        f"{crossing.size} Fermi-crossing band(s) — occupied at some k and "
        f"empty at others — at band index/indices "
        f"{crossing.tolist()[:12]}"
        + (" (first 12 shown)" if crossing.size > 12 else "") + ".\n"
        f"  got:  a metallic occupation table on the GN/HL plasmon-pole "
        f"Sigma driver, whose band split is a hard occ > 0.5 step\n"
        f"  want: a gapped spectrum, i.e. every band uniformly occupied or "
        f"uniformly empty over k\n"
        f"  fix:  GN/HL-PPM is not allowed for metals (owner ruling "
        f"2026-09-17): run this system with compute_mode = mpa and "
        f"sigma_w_model = tangential on a WFN with its fractional "
        f"occupations and occ_smearing_width_ry; or narrow the band window "
        f"so no band crosses E_F\n"
        f"  why:  with a crossing band, vbm > cbm, so the 'midgap' Fermi "
        f"reference this driver derives is not in any gap, and E_cond/H_val "
        f"are clipped at zero so a wrong-side band cannot be represented.  "
        f"Nothing about that changes an array shape or the exit code.\n"
        f"  doc:  docs/theory/metallic-mpa-screening.md")


def ppm_fermi_frame(enk_full, occ_full):
    """The origin of the PPM Sigma(omega) grid: the current spectrum's
    ``0.5*(VBM + CBM)``, or its VBM when no state is empty.

    The one owner of that rule: ``_prepare_sigma_state`` builds the Sigma
    frame with it, and ``efermi.sigma_frame_mu_ev`` (shared by the one-shot
    and the SC loop) calls it on the same energies to judge grid coverage in
    that frame.
    """
    occ_mask = occ_full > 0.5
    vbm = jnp.max(jnp.where(occ_mask, enk_full, -1.0e30))
    cbm = jnp.min(jnp.where(~occ_mask, enk_full, 1.0e30))
    return jnp.where(jnp.any(~occ_mask), 0.5 * (vbm + cbm), vbm)


def _prepare_sigma_state(
    enk_full: jax.Array,
    occ_full: jax.Array,
    B_q: jax.Array,
    Omega_q: jax.Array,
    valid_mask_q: jax.Array,
    keep_invalid: jax.Array,
) -> _SigmaPhysicsState:
    """Derive Fermi level + derived energy/PPM arrays in one fused trace.

    Replaces ~9 eager jnp ops previously emitted at trace time by the sigma
    driver.  ``valid_mask_q`` is always
    a real bool array (the caller substitutes ``jnp.ones_like(...)`` when
    no mask is available), so the helper doesn't branch on None.

    ``keep_invalid`` is a traced bool implementing ``ppm_invalid_mode`` (BGW
    ``invalid_gpp_mode``) for poles with fitted ``Omega^2 < 0``: False = drop
    them from the τ-pole sum (``B_mask &= valid``; BGW mode 0 / "zero", and
    also the pole-sum half of "static_limit" / BGW mode 3 — the caller adds
    the analytic static-COHSEX term for the modes flagged by
    ``invalid_mask``); True = keep the fit's fallback pole at
    ``fallback_omega`` (default 2 Ry; BGW mode 2 / "2ry").

    μ-pad safety is structural, not per-consumer: pad modes are born DEAD
    at the fit (``fit_gn_ppm_from_wc_pair(n_mu_logical=...)`` zeroes their
    Ω, hence B = 0 and valid = False), so ``B_mask_raw = Ω > 1e-14``
    excludes them here — and in every other Ω/B consumer — with no mask
    argument (docs/architecture/padding.md#pad-extent-invariance).
    """
    # TODO(metal-greens): the finite-occupation Green's-function/Sigma
    # decomposition needs particle/hole weights f and 1-f, not f > 0.5.
    occ_mask = occ_full > 0.5
    unocc_mask = ~occ_mask
    efermi = ppm_fermi_frame(enk_full, occ_full)

    E_cond = jnp.maximum(enk_full - efermi, 0.0)
    H_val = jnp.maximum(efermi - enk_full, 0.0)

    Omega_abs = jnp.maximum(jnp.real(Omega_q), 0.0).astype(jnp.float64)
    B_corr = jnp.asarray(B_q, dtype=jnp.complex128)
    B_mask_raw = Omega_abs > 1.0e-14
    valid = jnp.asarray(valid_mask_q, dtype=bool)
    # ppm_invalid_mode: keep_invalid=False drops Omega^2<0 poles (BGW mode 0);
    # keep_invalid=True keeps the fit's fallback pole (BGW mode 2).
    B_mask = B_mask_raw & (valid | keep_invalid)
    invalid_mask = B_mask_raw & (~valid)

    return _SigmaPhysicsState(
        efermi=efermi,
        E_cond=E_cond, H_val=H_val,
        cond_mask=unocc_mask, val_mask=occ_mask,
        B_corr=B_corr, Omega_abs=Omega_abs, B_mask=B_mask,
        invalid_mask=invalid_mask,
        n_total_modes=jnp.sum(B_mask_raw, dtype=jnp.int64),
        n_invalid=jnp.sum(invalid_mask, dtype=jnp.int64),
    )


@lru_cache(maxsize=2)
def _sigma_state_program(consume):
    # The same state equations; a fresh owner's B/Omega/valid buffers become
    # the derived B_corr/Omega_abs/mask fields instead of surviving beside them.
    return jax.jit(_prepare_sigma_state, donate_argnums=(2, 3, 4) if consume else ())


@lru_cache(maxsize=2)
def _support_correlation_program(consume):
    """Wc = W - V, transferring an owned screened support when requested."""
    def _subtract_bare(w, v):
        return w - v
    return jax.jit(_subtract_bare, donate_argnums=(0,) if consume else ())


def _require_owned_ppm_supports(W0, Wprobe, V, *, consume_w0=True, consume_wp=True):
    """Refuse aliased owned supports before they can invalidate borrowed V (or W0)."""
    from common.collectives import all_gather_processes

    def spans(a):
        return [(s.device, int(s.data.unsafe_buffer_pointer()),
                 int(s.data.on_device_size_in_bytes())) for s in a.addressable_shards]

    fields = tuple(spans(a) for a in (W0, Wprobe, V))
    pairs = tuple(
        (i, j) for i, j in ((0, 1), (0, 2), (1, 2))
        if (consume_w0 and i == 0) or (consume_wp and (i == 1 or j == 1))
    )
    overlap = any(d == e and x < y + m and y < x + n
                  for i, j in pairs
                  for d, x, n in fields[i] for e, y, m in fields[j])
    if np.any(all_gather_processes(np.asarray(overlap, dtype=np.int32))):
        raise ValueError("GATE ppm_support_ownership: consumed W0/Wprobe overlap each "
                         "other or borrowed V; want independently owned screened "
                         "supports; fix: keep consume_supports=False for borrowed inputs")


# ---------------------------------------------------------------------------
#  PPM construction
# ---------------------------------------------------------------------------

@jax.jit
def _probe_antihermitian_residual(W_q):
    """``max_q |(W_q - W_q^H) z|_inf / max_q |W_q z|_inf`` for one fixed probe.

    ``z`` has unit-modulus, golden-ratio phases. ``W^H z`` is
    ``conj(conj(z)^T W)``, so each q costs two mat-vecs and a row reduction,
    and W is never transposed.  The exact entrywise ``max|W_q - W_q^H|``
    transposed every sharded q block and took ~5 s per SC map on CrI3 16x16
    at P64 (P2-J, 2026-09-24).  An anti-Hermitian part of W is seen at the
    same relative size: the ratio is 0 for a Hermitian W.
    """
    n = W_q.shape[-1]
    phase = jnp.mod(jnp.arange(n, dtype=jnp.float64) * 0.6180339887498949, 1.0)
    z = jnp.exp(2j * jnp.pi * phase).astype(W_q.dtype)
    w_z = jnp.einsum("qij,j->qi", W_q, z)
    wh_z = jnp.conj(jnp.einsum("j,qji->qi", jnp.conj(z), W_q))
    scale = jnp.max(jnp.abs(w_z))
    return jnp.where(scale > 0.0, jnp.max(jnp.abs(w_z - wh_z)) / scale, 0.0)


def fit_ppm(
    W0_q: jax.Array,
    Wprobe_q: jax.Array,
    V_q: jax.Array,
    probe_omega: complex,
    mesh_xy: Mesh,
    *,
    fallback_omega: float = 2.0,
    n_nodes_static: int = 0,
    print_fn=None,
    model_label: str = "PPM",
    n_mu_logical: int,
    mu_active_mask=None,
    q_neg_index: np.ndarray | None = None,
    coarsen_extreme_tails: bool = False,
    ordered_orientations: bool = False,
    q_star=None,
    q_partner=None,
    q_wedge=None,
    consume_supports: bool = False,
    on_v_consumed=None,
) -> PPMBuildResult:
    """Fit two-point PPM pole parameters from precomputed W(0) and W(probe).

    Model-agnostic over the pole-fit ansatz: the same algebra serves
    both Godby-Needs (purely imaginary ``probe_omega = i·ωp``) and
    Hybertsen-Louie (real ``probe_omega = Ω`` above all transitions).

    ``ordered_orientations=True`` (GN on a measured-broken-TR deck) splits
    the probe into Hermitian and anti-Hermitian halves and returns the odd
    residue ``D`` in ``B_odd_q``.

    All input arrays are flat-q (nq, μ, μ).  Returns PPMBuildResult with
    B_q, Omega_q, valid_mask_q sharded as P(None, 'x', 'y').
    ``consume_supports=True`` transfers disjoint W0/Wprobe buffers into Wc;
    they must not be read afterward. V remains borrowed.

    ``n_mu_logical`` (REQUIRED, = ``meta.n_rmu``): logical centroid
    count.  The fitted tensors keep the padded extent, but pad modes are
    born DEAD (Ω = B = 0, valid = False) and the ``unfulfilled``
    fraction counts logical modes only — see ``fit_gn_ppm_from_wc_pair``.
    ``q_neg_index`` is the public symmetry service's canonical full-grid
    involution, passed from the driver rather than rebuilt at this layer.  It
    is required only when ``coarsen_extreme_tails`` is true.

    ``coarsen_extreme_tails=True`` is the fixed user-ruled GN-only policy.  It
    preserves affected ``Wc(0)`` elements but changes their finite poles and
    ``1/z^2`` moments, so it is not strict BGW pole parity.  It is explicit
    here because the same algebra also fits HL poles, whose real-axis
    two-point model must not silently inherit this GN policy.
    """
    import time as _t
    z = complex(probe_omega)
    t0 = _t.perf_counter()

    # The diagnostic reads the original probe before an owned fit transfers it.
    probe_hermiticity_residual = (float(jax.device_get(
        _probe_antihermitian_residual(Wprobe_q))) if ordered_orientations else None)
    if consume_supports not in (False, True, "probe"):
        raise ValueError(
            f"fit_ppm: consume_supports must be False, True, or 'probe'; got {consume_supports!r}")
    consume_w0 = consume_supports is True
    consume_wp = consume_supports in (True, "probe")
    if consume_w0 or consume_wp:
        _require_owned_ppm_supports(
            W0_q, Wprobe_q, V_q, consume_w0=consume_w0, consume_wp=consume_wp)
    Wc0_q = _support_correlation_program(consume_w0)(W0_q, V_q)
    Wci_q = _support_correlation_program(consume_wp)(Wprobe_q, V_q)
    for flag, field in ((consume_w0, W0_q), (consume_wp, Wprobe_q)):
        if flag and not field.is_deleted():
            field.delete()
    if on_v_consumed is not None:
        jax.block_until_ready((Wc0_q, Wci_q))
        on_v_consumed()
    fit = fit_gn_ppm_from_wc_pair(
         Wc0_q, Wci_q, z, fallback_omega=float(fallback_omega),
         n_mu_logical=int(n_mu_logical),
         mu_active_mask=mu_active_mask,
         q_neg_index=q_neg_index,
         q_star=q_star, q_partner=q_partner,
         coarsen_extreme_tails=bool(coarsen_extreme_tails),
         ordered_orientations=bool(ordered_orientations),
         consume_probe=bool(consume_wp),
         print_fn=print_fn if print_fn is not None else print)
    Wci_q = None

    q_shard = NamedSharding(mesh_xy, P(None, 'x', 'y'))
    # The fit keeps the input face. Preserve matching concrete fields rather
    # than making a second full pole set at this eager boundary.
    from distrib_la import ensure_sharding
    Omega = ensure_sharding(
        jnp.asarray(fit.omega_qmunu), q_shard)
    B = ensure_sharding(jnp.asarray(fit.B_qmunu), q_shard)
    B_odd = (None if fit.B_odd_qmunu is None else
             ensure_sharding(
                 jnp.asarray(fit.B_odd_qmunu), q_shard))
    valid_mask = ensure_sharding(
        jnp.asarray(fit.valid_qmunu), q_shard)
    Wc0_q = ensure_sharding(Wc0_q, q_shard)
    t1 = _t.perf_counter()

    odd_even_residue_ratio = None
    if B_odd is not None:
        d_max = float(jax.device_get(jnp.max(jnp.abs(B_odd))))
        b_max = float(jax.device_get(jnp.max(jnp.abs(B))))
        odd_even_residue_ratio = d_max / b_max if b_max > 0.0 else d_max
        if print_fn is not None:
            log.info(
                f"  {model_label} ORDERED residues (measured-broken-TR deck): "
                f"R± = B ± D; max|D|/max|B| = "
                f"{odd_even_residue_ratio:.3e}; W(iω_p) probe Hermiticity "
                f"residual = {probe_hermiticity_residual:.3e}.")

    # Deck-level ε_H measurement (env-gated observability; channel-
    # hermiticity memo §1.3/§3.5): the Laplace-family symmetry diagnostics
    # (σ_R symmetric / σ_I antisymmetric, check L1) hold only to the PPM
    # ω_p in PPMBuildResult historically meant the imaginary-axis magnitude;
    # carry the probe magnitude there for diagnostics.  Downstream Σ kernels
    # consume only B_q, Omega_q (the *fitted* pole frequency), so the probe
    # magnitude is for logging / restart provenance only.
    probe_mag = float(abs(z))

    if print_fn is not None:
        from common.production_report import emit_milestone
        kind = "i omega_p" if abs(z.real) < 1.0e-12 else "Omega"
        log.debug(
            f"  {model_label} fit: {t1-t0:.2f}s, {kind}={probe_mag:.4f} Ry, "
            f"unfulfilled={100.0 * fit.unfulfilled_fraction:.2f}%")
        _ppm_details: list[tuple[str, str]] = [
            ("probe", f"{kind} = {probe_mag * RYD_TO_EV:.3f} eV ({probe_mag:.4f} Ry)"),
            ("modes", f"valid {int(fit.n_valid)}, unfulfilled {100.0 * fit.unfulfilled_fraction:.2f}%"),
        ]
        if odd_even_residue_ratio is not None:
            _ppm_details.append((
                "broken-TR",
                f"max|D|/max|B| = {odd_even_residue_ratio:.2e}, "
                f"probe Herm = {probe_hermiticity_residual:.2e}",
            ))
        emit_milestone(
            f"Fitted {model_label} plasmon-pole model",
            elapsed_s=t1 - t0,
            details=_ppm_details,
        )
        log.debug(
            f"  {model_label} pole census: valid={fit.n_valid}, "
            f"Omega=[{fit.omega_min_raw:.8e}, {fit.omega_max_raw:.8e}] Ry, "
            f"min |Wc(0)-Wc(probe)|/max(|Wc(0)|,|Wc(probe)|)="
            f"{fit.pair_relative_separation_min:.8e}")
        if coarsen_extreme_tails:
            budget = fit.n_valid // GN_PPM_EXTREME_TAIL_DIVISOR
            log.debug(
                "  GN user-ruled fitted-pole tail policy: "
                f"low={fit.n_tail_low}/{budget}, "
                f"high={fit.n_tail_high}/{budget}; "
                f"[{fit.omega_min_raw:.8e}, {fit.omega_max_raw:.8e}] -> "
                f"[{fit.omega_min_after:.8e}, {fit.omega_max_after:.8e}] Ry; "
                f"anchor={fit.tail_anchor_omega:.8e} Ry; boundary key groups "
                "are atomic before orbit closure; physical partner orbits "
                "remain unsplit and closure may further undershoot"
            )
            log.debug(
                "  GN tail semantics: affected Wc(0) is preserved by "
                "B'=-Wc(0)*Omega'/2; the 1/z^2 moment changes; this is not "
                "BGW finite-pole parity; exact panes remain downstream."
            )

    return PPMBuildResult(
        omega_p=probe_mag,
        Wc0_q=Wc0_q,
        B_q=B,
        Omega_q=Omega,
        valid_mask_q=valid_mask,
        unfulfilled_fraction=fit.unfulfilled_fraction,
        n_nodes_static=n_nodes_static,
        B_odd_q=B_odd,
        probe_hermiticity_residual=probe_hermiticity_residual,
        odd_even_residue_ratio=odd_even_residue_ratio,
        q_wedge=q_wedge,
        fallback_omega=float(fallback_omega),
        host_staged=False,
    )


# ---------------------------------------------------------------------------
#  The held pole-fit plan and the screening update.  The GW driver
#  (``ppm_pipeline.compute_ppm_sigma_pipeline``) and the TD-aGW refresh
#  (docs/theory/td_agw_dynamical.md Eq. 6) run ONE fit: :func:`fit_pole_model`.
# ---------------------------------------------------------------------------

def pole_fit_plan(V_q, probe_omega, mesh_xy, *, n_mu_logical: int, fallback_omega: float,
                  ordered: bool, coarsen_extreme_tails: bool, q_neg_index=None,
                  mu_active_mask=None, wedge=None, n_nodes_static: int = 0,
                  model_label: str = "GN-PPM", solve_extent: int | None = None) -> dict:
    """Everything the two-point fit reads except its two W samples, held for a run.

    Parameters
    ----------
    V_q : (nq, mu, mu) at ``P(None, 'x', 'y')``, Ry — the bare V on the fit's q
        set (the wedge rows for a wedge fit; the full zone otherwise).
    probe_omega : the second support, ``1j * omega_p`` (GN) or ``omega_p`` (HL), Ry.
    n_mu_logical, fallback_omega, ordered, coarsen_extreme_tails, q_neg_index,
    mu_active_mask, n_nodes_static, model_label : :func:`fit_ppm`'s options
        (``ordered`` = ``ordered_orientations``: a measured-broken-TR deck).
    wedge : ``dict(q_star=, q_partner=, q_wedge=)`` of a wedge fit, None for the
        full zone (a general TD drive breaks the point group: full zone).
    solve_extent : the centroid extent the Dyson solves of
        :func:`screening_update` run at, ``meta.mu_solve_extent`` (the whole
        packed carrier when the run's pads interleave per shard); default
        ``n_mu_logical`` (a canonical, suffix-padded carrier).

    Returns a plain dict: ``V_q``, ``probe_omega``, ``mesh_xy``, the centroid
    carrier ``axis`` of the Dyson solves (:func:`screening_update`) and the
    fit's keyword arguments ``fit``.
    """
    from runtime.padding import padded_mu_axis
    return dict(
        V_q=V_q, probe_omega=complex(probe_omega), mesh_xy=mesh_xy,
        axis=padded_mu_axis(int(n_mu_logical if solve_extent is None else solve_extent),
                            mesh_xy),
        fit=dict(fallback_omega=float(fallback_omega), n_nodes_static=int(n_nodes_static),
                 model_label=str(model_label), n_mu_logical=int(n_mu_logical),
                 mu_active_mask=mu_active_mask, q_neg_index=q_neg_index,
                 coarsen_extreme_tails=bool(coarsen_extreme_tails),
                 ordered_orientations=bool(ordered), **dict(wedge or {})))


def fit_pole_model(W_static_q, W_probe_q, plan: dict, *, print_fn=None,
                   consume_supports=False, on_v_consumed=None) -> PPMBuildResult:
    """The pole model of W sampled at the plan's two supports, 0 and ``probe_omega``.

    :func:`fit_ppm` on ``(W_static_q, W_probe_q, plan['V_q'])``: per element
    ``(q, mu, nu)`` the pole Omega, the even residue B = (R_+ + R_-)/2 and, on an
    ordered plan, the odd residue D = (R_+ - R_-)/2
    (docs/theory/gn-ppm-nonhermitian.md §3).  Shapes and sharding are the
    inputs': (nq, mu, mu) at ``P(None, 'x', 'y')``, Ry.
    """
    return fit_ppm(W_static_q, W_probe_q, plan["V_q"], plan["probe_omega"], plan["mesh_xy"],
                   print_fn=print_fn, consume_supports=consume_supports,
                   on_v_consumed=on_v_consumed, **plan["fit"])


def screening_update(W0_at_supports, dchi_at_supports, plan: dict, *, print_fn=None):
    """W(z_s, t) = [1 - W0(z_s) dchi0(z_s, t)]^-1 W0(z_s) at both supports, then the pole fit.

    docs/theory/td_agw_dynamical.md Eq. (6): ``gw.w_isdf.solve_w``'s Dyson
    solve with the run's W0 in the place of v (``meta=None``, ``pref = 1``:
    dchi0 is physical, Ry^-1), followed by :func:`fit_pole_model`, the fit the
    GW driver runs.  No file is read or written; nothing is re-planned.

    Parameters
    ----------
    W0_at_supports : (W0(0), W0(probe)) — the held screened interactions, each
        (nq, mu, mu) at ``P(None, 'x', 'y')``, Ry, on the plan's q set.
    dchi_at_supports : (dchi0(0), dchi0(probe)), same layout, Ry^-1.  DONATED
        to the solves.  With V in W0's place and the full chi0 in dchi0's, this
        is the GW run's own screening at the two supports.
    plan : :func:`pole_fit_plan`.

    Returns
    -------
    (poles, W) : the :class:`PPMBuildResult` (Omega_q, B_q, B_odd_q, valid_mask_q,
        Wc0_q) and the tuple (W(0, t), W(probe, t)).
    """
    from .w_isdf import solve_w
    W0s, dchis = tuple(W0_at_supports), tuple(dchi_at_supports)
    if len(W0s) != 2 or len(dchis) != 2:
        raise ValueError("GATE screening_update_supports: got "
                         f"{len(W0s)} W0 and {len(dchis)} dchi0 samples; want the two "
                         "supports 0 and probe_omega; fix: pass one of each, in that order")
    W = tuple(solve_w(w0, dchi, None, plan["mesh_xy"], pref=1.0, axis=plan["axis"])
              for w0, dchi in zip(W0s, dchis))
    return fit_pole_model(W[0], W[1], plan, print_fn=print_fn), W


# ---------------------------------------------------------------------------
#  Sigma convolution — the device-side τ loop.  Its host-side counterpart
#  (window construction) lives in ppm_windows; the two halves share no state
#  beyond the window list itself.
# ---------------------------------------------------------------------------





# ---------------------------------------------------------------------------
# Sigma band-window mesh padding
# ---------------------------------------------------------------------------

def sigma_band_axis(nb_proj: int, mesh_xy, *, ansatz: str):
    """Return the square mesh carrier receipt for a Sigma band window.

    Both matrix axes share one tag so Hermitisation remains square even on a
    rectangular mesh.  The runtime owner derives the least common compatible
    divisor from the two actual specs.
    """
    from runtime.padding import padded_axis

    return padded_axis(
        int(nb_proj), mesh_xy, name=f"{ansatz} Sigma band window",
        specs=(
            (P(None, "x"), 1),
            (P(None, None, None, "y"), 3),
        ))


@lru_cache(maxsize=2)
def _mask_invalid_wc0_program(consume: bool):
    """Mask ``Wc0_q`` onto invalid PPM poles, donating ``Wc0_q`` in place when owned."""
    def _mask(wc0, invalid):
        return jnp.where(
            jnp.asarray(invalid, dtype=bool),
            jnp.asarray(wc0, dtype=jnp.complex128),
            jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128),
        )
    return jax.jit(_mask, donate_argnums=(0,) if consume else ())


@jax.jit
def _reconstruct_invalid_wc0_from_b(B_q, invalid_mask, fallback_omega):
    """Reconstruct ``Wc0 = (-2 / fallback) * B`` on invalid modes (0 ULP at fallback=2.0)."""
    scale = jnp.asarray(-2.0, dtype=jnp.float64) / jnp.asarray(fallback_omega, dtype=jnp.float64)
    return jnp.where(
        jnp.asarray(invalid_mask, dtype=bool),
        scale.astype(jnp.complex128) * jnp.asarray(B_q, dtype=jnp.complex128),
        jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128),
    )


@jax.jit
def _prepare_energy_only_state(enk_full, occ_full):
    """Fermi frame and band branch masks without touching pole tensors."""
    occ_mask = occ_full > 0.5
    unocc_mask = ~occ_mask
    efermi = ppm_fermi_frame(enk_full, occ_full)
    E_cond = jnp.maximum(enk_full - efermi, 0.0)
    H_val = jnp.maximum(efermi - enk_full, 0.0)
    return efermi, E_cond, H_val, unocc_mask, occ_mask


@jax.jit
def _ppm_1q_invalid_counts(om_q, val_q):
    """1-q census ``(n_total_q, n_invalid_q)`` keeping ``B``/``B_odd`` on host."""
    om_abs = jnp.maximum(jnp.real(om_q), 0.0).astype(jnp.float64)
    raw = om_abs > 1.0e-14
    inv = raw & (~jnp.asarray(val_q, dtype=bool))
    return jnp.sum(raw, dtype=jnp.int64), jnp.sum(inv, dtype=jnp.int64)


@partial(jax.jit, donate_argnums=(1,))
def _ppm_1q_reconstruct_invalid_static(om_q, b_q, val_q, fallback_omega):
    """1-q ``where(invalid, (-2 / fallback) * B_q, 0)`` donating ``b_q`` (``om_q`` is f64, not aliased to c128)."""
    om_abs = jnp.maximum(jnp.real(om_q), 0.0).astype(jnp.float64)
    inv = (om_abs > 1.0e-14) & (~jnp.asarray(val_q, dtype=bool))
    scale = jnp.asarray(-2.0, dtype=jnp.float64) / jnp.asarray(fallback_omega, dtype=jnp.float64)
    return jnp.where(
        inv,
        scale.astype(jnp.complex128) * jnp.asarray(b_q, dtype=jnp.complex128),
        jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128),
    )


@partial(jax.jit, donate_argnums=(0, 1))
def _ppm_1q_mask_live_fields(om_q, b_q, val_q, keep_invalid):
    """1-q live-pole masking for ``Omega`` and ``B`` (donating inputs)."""
    om_abs = jnp.maximum(jnp.real(om_q), 0.0).astype(jnp.float64)
    live = (om_abs > 1.0e-14) & (jnp.asarray(val_q, dtype=bool) | jnp.asarray(keep_invalid, dtype=bool))
    om_out = jnp.where(live, om_abs, jnp.asarray(0.0, dtype=jnp.float64))
    b_out = jnp.where(live, jnp.asarray(b_q, dtype=jnp.complex128), jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128))
    return om_out, b_out, live


@partial(jax.jit, donate_argnums=(0,))
def _ppm_1q_mask_odd_field(d_q, live_q):
    """1-q live-pole masking for ``B_odd`` (donating ``d_q``)."""
    return jnp.where(
        jnp.asarray(live_q, dtype=bool),
        jnp.asarray(d_q, dtype=jnp.complex128),
        jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128),
    )


@lru_cache(maxsize=16)
def _sharded_zeros_program(shape: tuple[int, ...], sharding):
    """Sharded zero array allocator safe on multi-process GPU (never allocates P*QM)."""
    return jax.jit(lambda: jnp.zeros(shape, dtype=jnp.complex128), out_shardings=sharding)


@lru_cache(maxsize=16)
def _update_q_2d_strip_program(sharding):
    """In-place 2D local-strip dynamic update into a 3D ``(nq, px*S_mu, py*S_nu)`` sub-tile."""
    mesh = sharding.mesh
    spec = sharding.spec

    @partial(jax.jit, donate_argnums=(0,), out_shardings=sharding)
    def _upd(dest, strip, q0, r0, c0):
        def _local(d, s, q, r, c):
            return jax.lax.dynamic_update_slice(d, s, (q, r, c))
        return jax.shard_map(
            _local, mesh=mesh,
            in_specs=(spec, spec, P(), P(), P()),
            out_specs=spec,
            check_vma=False,
        )(dest, strip, q0, r0, c0)

    return _upd


_INVALID_STATIC_THREAD_COPY_MIN_BYTES = 16 * 1024 * 1024
_INVALID_STATIC_STRIP_CAP_BYTES = 256 * 1024 * 1024


class _InvalidStaticSubtileSource:
    """Zero-extra-host-RAM 2D sub-tile / 1-q reader reconstructing ``W_static`` from host poles.

    Streams strips strictly ``<= 256 MiB`` per strip with 2-strip double-buffered H2D
    (<= 512 MiB total in flight) and reusable ping-pong host staging buffers (threaded
    ``np.copyto`` for ``>= 16 MiB`` strips) from ``ppm.Omega_q``, ``ppm.B_q``, and
    ``ppm.valid_mask_q`` directly into one ``(nq, px*S_mu, py*S_nu)`` sub-tile via
    ``_ppm_1q_reconstruct_invalid_static``, skipping ``q`` slots with
    ``n_invalid_q[q] == 0``.  Never allocates full ``(Q, mu, mu)`` on GPU or host.
    """

    def __init__(self, omega_q, b_q, valid_mask_q, *, n_invalid_q, fallback_omega: float,
                 mesh_xy: Mesh, disk_pole_store=None):
        self.omega_q = omega_q
        self.b_q = b_q
        self.valid_mask_q = valid_mask_q
        self.disk_pole_store = disk_pole_store
        self._disk_io = None
        self.n_invalid_q = np.asarray(n_invalid_q, dtype=np.int64).reshape(-1)
        self.fallback_omega = float(fallback_omega)
        self.mesh_xy = mesh_xy
        self.shape = (
            tuple(int(s) for s in disk_pole_store.shape)
            if disk_pole_store is not None
            else tuple(int(s) for s in b_q.shape)
        )
        self.dtype = np.dtype(np.complex128)
        self.active_q_indices = tuple(
            q for q in range(self.shape[0]) if int(self.n_invalid_q[q]) > 0
        )
        # Two ping-pong reusable host staging slots (slot 0 / slot 1) keyed by
        # (slot_idx, device) -> (om_buf, b_buf, val_buf), eliminating per-strip
        # mmap/munmap page-fault churn across q and sub-tiles.
        self._stage_bufs: dict[tuple[int, object], tuple[np.ndarray, np.ndarray, np.ndarray | None]] = {}

    def release_staging(self) -> None:
        """Release reusable host staging buffers and any open disk read handle."""
        self._stage_bufs.clear()
        if self._disk_io is not None and self.disk_pole_store is not None:
            self._disk_io = None
            self.disk_pole_store.close_io()

    def _get_stage_slot(
        self,
        slot_idx: int,
        dev,
        n_elems: int,
        *,
        need_val: bool,
        om_dtype,
        b_dtype,
        val_dtype,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        key = (int(slot_idx), dev)
        om_dt = np.dtype(om_dtype)
        b_dt = np.dtype(b_dtype)
        val_dt = np.dtype(val_dtype)
        entry = self._stage_bufs.get(key)
        if entry is not None:
            om_buf, b_buf, val_buf = entry
            if (om_buf.size >= n_elems and b_buf.size >= n_elems
                    and om_buf.dtype == om_dt and b_buf.dtype == b_dt
                    and (not need_val or (val_buf is not None and val_buf.size >= n_elems
                                          and val_buf.dtype == val_dt))):
                return om_buf, b_buf, val_buf
        om_buf = np.empty((int(n_elems),), dtype=om_dt, order="C")
        b_buf = np.empty((int(n_elems),), dtype=b_dt, order="C")
        val_buf = np.empty((int(n_elems),), dtype=val_dt, order="C") if need_val else None
        self._stage_bufs[key] = (om_buf, b_buf, val_buf)
        return om_buf, b_buf, val_buf

    def _stage_strip_shards(
        self,
        om_slot,
        b_slot,
        val_slot,
        local_devices,
        r0: int,
        r1: int,
        c0: int,
        c1: int,
        slot_idx: int,
        strip_elems_cap: int,
        *,
        executor=None,
        n_workers: int = 1,
    ):
        h = r1 - r0
        w = c1 - c0
        n_elem = h * w
        need_val = val_slot is not None
        om_pairs = []
        b_pairs = []
        val_pairs = [] if need_val else None
        copy_jobs: list[tuple[np.ndarray, np.ndarray]] = []
        for d in local_devices:
            om_src = om_slot[d][:, r0:r1, c0:c1]
            b_src = b_slot[d][:, r0:r1, c0:c1]
            val_src = val_slot[d][:, r0:r1, c0:c1] if need_val else None
            need_any_copy = (
                (not om_src.flags.c_contiguous)
                or (not b_src.flags.c_contiguous)
                or (need_val and not val_src.flags.c_contiguous)
            )
            om_buf = b_buf = val_buf = None
            if need_any_copy:
                om_buf, b_buf, val_buf = self._get_stage_slot(
                    slot_idx, d, strip_elems_cap, need_val=need_val,
                    om_dtype=om_src.dtype, b_dtype=b_src.dtype,
                    val_dtype=(val_src.dtype if need_val else np.dtype(bool)),
                )
            if om_src.flags.c_contiguous:
                om_pairs.append((d, om_src))
            else:
                om_dst = om_buf[:n_elem].reshape(1, h, w)
                copy_jobs.append((om_src, om_dst))
                om_pairs.append((d, om_dst))
            if b_src.flags.c_contiguous:
                b_pairs.append((d, b_src))
            else:
                b_dst = b_buf[:n_elem].reshape(1, h, w)
                copy_jobs.append((b_src, b_dst))
                b_pairs.append((d, b_dst))
            if need_val:
                if val_src.flags.c_contiguous:
                    val_pairs.append((d, val_src))
                else:
                    val_dst = val_buf[:n_elem].reshape(1, h, w)
                    copy_jobs.append((val_src, val_dst))
                    val_pairs.append((d, val_dst))
        if copy_jobs:
            total_copy_bytes = sum(int(dst.nbytes) for _, dst in copy_jobs)
            if (executor is not None and n_workers > 1
                    and total_copy_bytes >= _INVALID_STATIC_THREAD_COPY_MIN_BYTES):
                futs = []
                for src_a, dst_a in copy_jobs:
                    hh = int(dst_a.shape[1])
                    if hh <= 1 or int(dst_a.nbytes) < (1 << 20):
                        futs.append(executor.submit(np.copyto, dst_a, src_a))
                    else:
                        n_ch = min(int(n_workers), hh)
                        step = (hh + n_ch - 1) // n_ch
                        for rr0 in range(0, hh, step):
                            rr1 = min(hh, rr0 + step)
                            futs.append(executor.submit(
                                np.copyto,
                                dst_a[:, rr0:rr1, :],
                                src_a[:, rr0:rr1, :],
                            ))
                try:
                    for fut in futs:
                        fut.result()
                except BaseException:
                    concurrent.futures.wait(futs)
                    raise
            else:
                for src_a, dst_a in copy_jobs:
                    np.copyto(dst_a, src_a)
        return om_pairs, b_pairs, val_pairs

    def _reconstruct_strip_into(self, dest, q_dst: int, q_src: int,
                                rs: int, sm: int, cs: int, sn: int, sharding_3d,
                                *, executor=None, n_workers: int = 1):
        from common import collectives as _coll

        mesh = self.mesh_xy
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        rep0 = NamedSharding(mesh, P())
        fb_dev = _coll.device_put_process_local_cached(np.float64(self.fallback_omega), rep0)
        upd_fn = _update_q_2d_strip_program(sharding_3d)
        q_dev = _coll.device_put_process_local_cached(np.int32(q_dst), rep0)
        if self.disk_pole_store is not None:
            store = self.disk_pole_store
            if self._disk_io is None:
                self._disk_io = store.open_io("r")
            strip_cap = max(
                1, min(int(store.read_strip_cap_bytes), int(_INVALID_STATIC_STRIP_CAP_BYTES)),
            )
            elem_bytes = 25
            row_bytes = max(1, int(sn) * elem_bytes)
            if row_bytes <= strip_cap:
                strip_rows = max(1, min(int(sm), strip_cap // row_bytes))
                strip_cols = int(sn)
            else:
                strip_rows = 1
                strip_cols = max(1, min(int(sn), strip_cap // elem_bytes))
            for r_rel in range(0, int(sm), strip_rows):
                h = min(strip_rows, int(sm) - r_rel)
                for c_rel in range(0, int(sn), strip_cols):
                    w = min(strip_cols, int(sn) - c_rel)
                    om_s = b_s = val_s = w_st = None
                    try:
                        om_s, b_s, val_s = store.read_strip_3d_for_invalid_static(
                            self._disk_io, int(q_src), int(rs) + r_rel, h, int(cs) + c_rel, w,
                        )
                        w_st = _ppm_1q_reconstruct_invalid_static(om_s, b_s, val_s, fb_dev)
                        for _tmp in (om_s, b_s, val_s):
                            if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                                _tmp.delete()
                        om_s = b_s = val_s = None
                        r_dev = _coll.device_put_process_local_cached(np.int32(r_rel), rep0)
                        c_dev = _coll.device_put_process_local_cached(np.int32(c_rel), rep0)
                        dest = upd_fn(dest, w_st, q_dev, r_dev, c_dev)
                        if isinstance(w_st, jax.Array) and not w_st.is_deleted():
                            w_st.delete()
                        w_st = None
                        jax.block_until_ready(dest)
                    finally:
                        for _tmp in (om_s, b_s, val_s, w_st):
                            if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                                _tmp.delete()
            return dest

        def _qhost_slot(sp, q_i: int):
            slot = sp.q_shards[q_i]
            if slot is None:
                raise RuntimeError(
                    f"_InvalidStaticSubtileSource: q={q_i} slot was already released"
                )
            return slot

        is_ram_qhost = (
            isinstance(self.omega_q, _coll.QHostSpill)
            and isinstance(self.b_q, _coll.QHostSpill)
            and (self.valid_mask_q is None or isinstance(self.valid_mask_q, _coll.QHostSpill))
        )
        if is_ram_qhost:
            om_slot = _qhost_slot(self.omega_q, q_src)
            b_slot = _qhost_slot(self.b_q, q_src)
            val_slot = None if self.valid_mask_q is None else _qhost_slot(self.valid_mask_q, q_src)
            local_devices = _coll._ordered_local_devices(sharding_3d, list(b_slot.keys()))
            # 2-strip double-buffered H2D: cap each strip via _double_buf_strip_cap()
            # (respecting both _H2D_CHUNK_BYTES and PINNED_BURST_FLUSH_BYTES) and
            # _INVALID_STATIC_STRIP_CAP_BYTES so <= 2 strips fit inside PJRT pinned memory.
            strip_cap = max(
                1, min(_coll._double_buf_strip_cap(), int(_INVALID_STATIC_STRIP_CAP_BYTES)),
            )
            # 25 B/elem covers Omega (f64) + B (c128) + valid_mask (bool) simultaneously.
            elem_bytes = 25
            row_bytes = max(1, int(sn) * elem_bytes)
            if row_bytes <= strip_cap:
                strip_rows = max(1, min(int(sm), strip_cap // row_bytes))
                strip_cols = int(sn)
            else:
                strip_rows = 1
                strip_cols = max(1, min(int(sn), strip_cap // elem_bytes))
            strip_elems_cap = int(strip_rows) * int(strip_cols)
            strips = [
                (
                    r_rel,
                    min(strip_rows, int(sm) - r_rel),
                    c_rel,
                    min(strip_cols, int(sn) - c_rel),
                )
                for r_rel in range(0, int(sm), strip_rows)
                for c_rel in range(0, int(sn), strip_cols)
            ]
            if not strips:
                return dest

            def _launch_strip(strip_idx: int):
                r_rel, h, c_rel, w = strips[strip_idx]
                r0, r1 = int(rs) + r_rel, int(rs) + r_rel + h
                c0, c1 = int(cs) + c_rel, int(cs) + c_rel + w
                om_p, b_p, val_p = self._stage_strip_shards(
                    om_slot, b_slot, val_slot, local_devices,
                    r0, r1, c0, c1, strip_idx & 1, strip_elems_cap,
                    executor=executor, n_workers=n_workers,
                )
                strip_shape = (1, px * h, py * w)
                r_dev = _coll.device_put_process_local_cached(np.int32(r_rel), rep0)
                c_dev = _coll.device_put_process_local_cached(np.int32(c_rel), rep0)
                om_s = b_s = val_s = None
                try:
                    om_s = _coll.put_local_device_shards(strip_shape, sharding_3d, om_p)
                    b_s = _coll.put_local_device_shards(strip_shape, sharding_3d, b_p)
                    if val_p is not None:
                        val_s = _coll.put_local_device_shards(strip_shape, sharding_3d, val_p)
                    else:
                        val_s = jnp.ones_like(om_s, dtype=bool)
                    return (om_s, b_s, val_s, r_dev, c_dev)
                except BaseException:
                    for _tmp in (om_s, b_s, val_s):
                        if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                            _tmp.delete()
                    raise

            cur = None
            nxt = None
            w_st = None
            try:
                cur = _launch_strip(0)
                for idx in range(len(strips)):
                    om_s, b_s, val_s, r_dev, c_dev = cur
                    cur = None
                    try:
                        w_st = _ppm_1q_reconstruct_invalid_static(om_s, b_s, val_s, fb_dev)
                    finally:
                        for _tmp in (om_s, b_s, val_s):
                            if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                                _tmp.delete()
                        del om_s, b_s, val_s
                    dest = upd_fn(dest, w_st, q_dev, r_dev, c_dev)
                    if isinstance(w_st, jax.Array) and not w_st.is_deleted():
                        w_st.delete()
                    w_st = None
                    # Prefetch next strip into the alternate ping-pong buffer & async H2D
                    # while GPU finishes strip `idx`, then drain `dest` for strip `idx`
                    # (making slot `idx & 1` safe for `idx + 2`, and draining final strip at end of q).
                    if idx + 1 < len(strips):
                        nxt = _launch_strip(idx + 1)
                    jax.block_until_ready(dest)
                    cur = nxt
                    nxt = None
            finally:
                for bundle in (cur, nxt):
                    if bundle is not None:
                        for _tmp in bundle[:3]:
                            if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                                _tmp.delete()
                if isinstance(w_st, jax.Array) and not w_st.is_deleted():
                    w_st.delete()
                del cur, nxt, w_st
            return dest

        is_disk_qspill = (
            _coll.is_q_spill(self.omega_q)
            and _coll.is_q_spill(self.b_q)
            and (self.valid_mask_q is None or _coll.is_q_spill(self.valid_mask_q))
            and (
                _coll.is_disk_spill(self.omega_q)
                or _coll.is_disk_spill(self.b_q)
                or (self.valid_mask_q is not None and _coll.is_disk_spill(self.valid_mask_q))
            )
        )
        if is_disk_qspill:
            disk_spills = [
                sp for sp in (self.omega_q, self.b_q, self.valid_mask_q)
                if sp is not None and _coll.is_disk_spill(sp)
            ]
            ref_disk = disk_spills[0]
            local_devices = _coll._ordered_local_devices(sharding_3d, list(ref_disk.local_devices))
            local_cols_tot = int(ref_disk.local_shape[2])
            max_stage = min(int(sp.max_stage_bytes) for sp in disk_spills)
            strip_cap = max(
                1, min(_coll._double_buf_strip_cap(max_stage), int(_INVALID_STATIC_STRIP_CAP_BYTES)),
            )
            elem_bytes = 25
            row_bytes_full = max(1, local_cols_tot * elem_bytes)
            strip_rows = max(1, min(int(sm), strip_cap // row_bytes_full))
            row_bytes_sub = max(1, int(sn) * elem_bytes)
            strip_cols = (
                int(sn) if row_bytes_sub <= strip_cap
                else max(1, min(int(sn), strip_cap // elem_bytes))
            )
            for sp in disk_spills:
                sp.flush(agree=True)
            om_item = int(np.dtype(self.omega_q.dtype).itemsize)
            b_item = int(np.dtype(self.b_q.dtype).itemsize)
            val_item = (
                int(np.dtype(self.valid_mask_q.dtype).itemsize)
                if self.valid_mask_q is not None else 1
            )

            def _read_qspill_row_strip(sp, item_b: int, r_abs: int, h_rows: int):
                if _coll.is_disk_spill(sp):
                    tok = sp.submit_read_strip(
                        q_src, int(r_abs) * local_cols_tot * item_b, (1, h_rows, local_cols_tot),
                    )
                    return sp.finish_read_strip(tok, agree=False, raise_err=False)
                # Mixed RAM QHostSpill alongside QDiskSpill: slice bounded 1-q host shard map.
                slot = _qhost_slot(sp, q_src)
                return {d: slot[d][:, r_abs : r_abs + h_rows, :] for d in local_devices}

            for r_rel in range(0, int(sm), strip_rows):
                h = min(strip_rows, int(sm) - r_rel)
                r_abs = int(rs) + r_rel
                om_map = _read_qspill_row_strip(self.omega_q, om_item, r_abs, h)
                b_map = _read_qspill_row_strip(self.b_q, b_item, r_abs, h)
                val_map = (
                    None if self.valid_mask_q is None
                    else _read_qspill_row_strip(self.valid_mask_q, val_item, r_abs, h)
                )
                for sp in disk_spills:
                    sp.check_errors(agree=True, stage="invalid_static.q_disk_strip")
                for c_rel in range(0, int(sn), strip_cols):
                    w = min(strip_cols, int(sn) - c_rel)
                    c0, c1 = int(cs) + c_rel, int(cs) + c_rel + w
                    strip_shape = (1, px * h, py * w)
                    om_p = [(d, np.ascontiguousarray(om_map[d][:, :, c0:c1])) for d in local_devices]
                    b_p = [(d, np.ascontiguousarray(b_map[d][:, :, c0:c1])) for d in local_devices]
                    val_p = (
                        None if val_map is None
                        else [(d, np.ascontiguousarray(val_map[d][:, :, c0:c1])) for d in local_devices]
                    )
                    om_s = b_s = val_s = w_st = None
                    try:
                        om_s = _coll.put_local_device_shards(strip_shape, sharding_3d, om_p)
                        b_s = _coll.put_local_device_shards(strip_shape, sharding_3d, b_p)
                        if val_p is not None:
                            val_s = _coll.put_local_device_shards(strip_shape, sharding_3d, val_p)
                        else:
                            val_s = jnp.ones_like(om_s, dtype=bool)
                        w_st = _ppm_1q_reconstruct_invalid_static(om_s, b_s, val_s, fb_dev)
                        for _tmp in (om_s, b_s, val_s):
                            if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                                _tmp.delete()
                        om_s = b_s = val_s = None
                        r_dev = _coll.device_put_process_local_cached(np.int32(r_rel), rep0)
                        c_dev = _coll.device_put_process_local_cached(np.int32(c_rel), rep0)
                        dest = upd_fn(dest, w_st, q_dev, r_dev, c_dev)
                        if isinstance(w_st, jax.Array) and not w_st.is_deleted():
                            w_st.delete()
                        w_st = None
                        jax.block_until_ready(dest)
                    finally:
                        for _tmp in (om_s, b_s, val_s, w_st):
                            if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                                _tmp.delete()
            return dest

        # Legacy HostSpill fallback: slice 1-q then crop to [rs:rs+sm, cs:cs+sn].
        from .cohsex_sigma import _slice_3d_subtile_program
        slicer = _slice_3d_subtile_program(mesh, int(sm), int(sn))
        rs_d = _coll.device_put_process_local_cached(np.int32(rs), rep0)
        cs_d = _coll.device_put_process_local_cached(np.int32(cs), rep0)
        z0 = _coll.device_put_process_local_cached(np.int32(0), rep0)
        om_q = b_q = val_q = om_s = b_s = val_s = w_st = None
        try:
            om_q = _coll.slice_host_spill(self.omega_q, q_src, q_src + 1)
            b_q = _coll.slice_host_spill(self.b_q, q_src, q_src + 1)
            val_q = (
                _coll.slice_host_spill(self.valid_mask_q, q_src, q_src + 1)
                if self.valid_mask_q is not None else jnp.ones_like(om_q, dtype=bool)
            )
            om_s = slicer(om_q, rs_d, cs_d)
            b_s = slicer(b_q, rs_d, cs_d)
            val_s = slicer(val_q, rs_d, cs_d)
            for _tmp in (om_q, b_q, val_q):
                if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                    _tmp.delete()
            om_q = b_q = val_q = None
            w_st = _ppm_1q_reconstruct_invalid_static(om_s, b_s, val_s, fb_dev)
            for _tmp in (om_s, b_s, val_s):
                if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                    _tmp.delete()
            om_s = b_s = val_s = None
            dest = upd_fn(dest, w_st, q_dev, z0, z0)
            jax.block_until_ready(dest)
            return dest
        finally:
            for _tmp in (om_q, b_q, val_q, om_s, b_s, val_s, w_st):
                if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                    _tmp.delete()

    @staticmethod
    def _copy_pool_cm(sm: int, sn: int):
        import contextlib
        from concurrent.futures import ThreadPoolExecutor
        from common import collectives as _coll

        n_workers = _coll._host_copy_workers()
        if n_workers > 1 and int(sm) * int(sn) * 25 >= _INVALID_STATIC_THREAD_COPY_MIN_BYTES:
            return ThreadPoolExecutor(max_workers=n_workers), n_workers
        return contextlib.nullcontext(None), 1

    def read_subtile_3d(self, rs: int, S_mu: int, cs: int, S_nu: int, sharding_3d) -> jax.Array:
        px, py = int(self.mesh_xy.shape["x"]), int(self.mesh_xy.shape["y"])
        W_bc = _sharded_zeros_program((self.shape[0], px * int(S_mu), py * int(S_nu)), sharding_3d)()
        pool_cm, n_workers = self._copy_pool_cm(int(S_mu), int(S_nu))
        try:
            with pool_cm as executor:
                for q in self.active_q_indices:
                    W_bc = self._reconstruct_strip_into(
                        W_bc, q, q, int(rs), int(S_mu), int(cs), int(S_nu), sharding_3d,
                        executor=executor, n_workers=n_workers,
                    )
            return W_bc
        except BaseException:
            if isinstance(W_bc, jax.Array) and not W_bc.is_deleted():
                W_bc.delete()
            raise

    def read_1q_3d(self, q: int, sharding_3d) -> jax.Array:
        px, py = int(self.mesh_xy.shape["x"]), int(self.mesh_xy.shape["y"])
        n_mu = self.shape[1]
        W_1q = _sharded_zeros_program((1, n_mu, n_mu), sharding_3d)()
        if int(self.n_invalid_q[int(q)]) == 0:
            return W_1q
        sm, sn = n_mu // px, n_mu // py
        pool_cm, n_workers = self._copy_pool_cm(sm, sn)
        try:
            with pool_cm as executor:
                return self._reconstruct_strip_into(
                    W_1q, 0, int(q), 0, sm, 0, sn, sharding_3d,
                    executor=executor, n_workers=n_workers,
                )
        except BaseException:
            if isinstance(W_1q, jax.Array) and not W_1q.is_deleted():
                W_1q.delete()
            raise


class _MaskedHostStaticSource:
    """Lazy sub-tile masker for ``(Wc0_spill, invalid_mask)`` when ``already_masked=False``."""

    def __init__(self, wc0_src, invalid_mask, mesh_xy: Mesh):
        from .cohsex_sigma import _as_static_subtile_source
        self.wc0_src = _as_static_subtile_source(wc0_src, mesh_xy)
        self.mask_src = _as_static_subtile_source(invalid_mask, mesh_xy)
        self.mesh_xy = mesh_xy
        self.shape = tuple(int(s) for s in self.wc0_src.shape)
        self.dtype = np.dtype(np.complex128)
        self.active_q_indices = None

    def read_subtile_3d(self, rs: int, S_mu: int, cs: int, S_nu: int, sharding_3d) -> jax.Array:
        w_t = m_t = None
        try:
            w_t = self.wc0_src.read_subtile_3d(rs, S_mu, cs, S_nu, sharding_3d)
            m_t = self.mask_src.read_subtile_3d(rs, S_mu, cs, S_nu, sharding_3d)
            return _mask_invalid_wc0_program(True)(w_t, m_t)
        finally:
            if isinstance(m_t, jax.Array) and not m_t.is_deleted():
                m_t.delete()

    def read_1q_3d(self, q: int, sharding_3d) -> jax.Array:
        w_t = m_t = None
        try:
            w_t = self.wc0_src.read_1q_3d(q, sharding_3d)
            m_t = self.mask_src.read_1q_3d(q, sharding_3d)
            return _mask_invalid_wc0_program(True)(w_t, m_t)
        finally:
            if isinstance(m_t, jax.Array) and not m_t.is_deleted():
                m_t.delete()


def _compute_invalid_static_sigma(
    wfns,
    Wc0_q: jax.Array,
    invalid_mask: jax.Array,
    meta,
    mesh_xy: Mesh,
    occupation_state=None,
    q_wedge=None,
    coulomb_hole: bool = True,
    *,
    already_masked: bool = False,
    green_cache=None,
    sum_layout: str | None = "face",
    _force_subtile_2d: tuple[int, int] | None = None,
    receipt_label: str | None = "invalid_static",
) -> np.ndarray:
    """Static-COHSEX Σ for the invalid PPM poles (BGW ``invalid_gpp_mode=3``).

    BGW's default treatment of a pole with fitted ``Ω² < 0`` sets
    ``ω̃ → 1/TOL_ZERO`` (mtxel_cor.f90:788/838), which is the Ω→∞ limit of
    the full dynamical pole: for that mode's ``W_static = W^c(0)·mask``,

        occupied   l:  ssx → −I_ε,  sch → −½·I_ε   ⇒  −W_static + ½·W_static
        unoccupied l:                sch → −½·I_ε   ⇒            + ½·W_static

    i.e. the mode is treated within static COHSEX: a screened-exchange
    term over occupied states plus the Coulomb-hole over the full RI
    window.  (Ω→∞ can NOT be pushed through the τ-integral — ``B ∝ Ω``
    makes ``B·e^{−iΩτ}`` non-integrable — hence this analytic,
    ω-independent term instead.)  Equivalently, per intermediate state:
    occ → −½·W^c(0) (= B/Ω), unocc → +½·W^c(0) — the exact Ω→∞ limit of
    the two-branch pole sum ``B/(ω−E_l∓Ω)``.

    The static Σ kernels (``gw.cohsex_sigma``: the Σ τ node at τ = 0) with the
    masked static ``W^c(0)`` as the interaction:

        Σ_static = sigma_sx(G_occ, W_static) + sigma_coh(W_static − 0)
                 = −⟨G_occ·W_static⟩ + ½·⟨G_RI·W_static⟩

    μ-pad safety is inherited from ``invalid_mask`` (pad modes are born
    dead at the fit, so they are never flagged invalid and ``W_static`` is
    exactly zero there).

    Returns the replicated host tensor (nk, nb_sigma, nb_sigma) in Ry,
    to be added to Σ_c at EVERY ω (the term is ω-independent).

    ``occupation_state`` is the iteration's
    :class:`gw.efermi.OccupationState` (``None`` ⇒ the integer projector,
    bit-exact insulating behaviour).  It matters here for the same reason
    it matters in ``cohsex_sigma``: the screened-exchange half of this
    term runs over the OCCUPIED manifold, so on a metal the Fermi-shell
    bands must enter with their fractional weights.

    ``coulomb_hole = False`` returns the screened-exchange half alone (the
    population-dependent part of a split band sum, :class:`InternalBands`).
    """
    from .cohsex_sigma import _build_occ_kn, _is_host_interaction
    Gij = _build_occ_kn(meta, mesh_xy, occupation_state)
    sigma_sx, sigma_coh, W_static = _invalid_static_kernels(
        wfns, Wc0_q, invalid_mask, meta, mesh_xy, q_wedge,
        already_masked=already_masked)
    local_cache = {} if green_cache is None else green_cache
    try:
        if _is_host_interaction(W_static) and coulomb_hole and hasattr(sigma_sx, "_host_batch"):
            sx_raw, coh_raw = sigma_sx._host_batch(
                wfns, Gij, W_static, include_sx=True, coh_brackets=(None,),
                sum_layout=sum_layout, _force_subtile_2d=_force_subtile_2d,
                receipt_label=receipt_label,
            )
            return (_mask_band_sigma_sharded(sx_raw, wfns, mesh_xy)
                    + _mask_band_sigma_sharded(coh_raw, wfns, mesh_xy))
        sx = _mask_band_sigma_sharded(
            sigma_sx(wfns, Gij, W_static, green_cache=local_cache, sum_layout=sum_layout,
                     _force_subtile_2d=_force_subtile_2d, receipt_label=receipt_label),
            wfns, mesh_xy)
        if not coulomb_hole:
            return sx
        coh = _mask_band_sigma_sharded(
            sigma_coh(wfns, W_static, None, green_cache=local_cache, sum_layout=sum_layout,
                      _force_subtile_2d=_force_subtile_2d, receipt_label=""),
            wfns, mesh_xy)
        return sx + coh
    finally:
        if green_cache is None:
            local_cache.clear()


def _invalid_static_kernels(wfns, Wc0_q, invalid_mask, meta, mesh_xy, q_wedge, *,
                            already_masked: bool = False):
    """The static Σ kernels (``cohsex_sigma``'s SX and COH) and the masked ``W^c(0)``
    as a Hermitian interaction on the fit's q wedge (conj rule), or the full zone.

    Accepts ``Wc0_q`` as either a resident ``jax.Array`` or a host-staged ``QHostSpill`` /
    virtual sub-tile reader without materializing full ``(Q, mu, mu)`` on GPU.
    """
    import dataclasses as _dc
    from .cohsex_sigma import _face_kwargs, _is_host_interaction, _make_cohsex_kernels
    sigma_sx, sigma_coh = _make_cohsex_kernels(
        mesh_xy, meta.kgrid, int(meta.nk_tot), **_face_kwargs(wfns))
    if _is_host_interaction(Wc0_q):
        W_static = (
            Wc0_q if (already_masked or invalid_mask is None)
            else _MaskedHostStaticSource(Wc0_q, invalid_mask, mesh_xy)
        )
    else:
        W_static = (Wc0_q if already_masked
                    else _mask_invalid_wc0_program(False)(Wc0_q, invalid_mask))
    if q_wedge is not None:
        W_static = _dc.replace(q_wedge, values=W_static, trs_rule="conj")
    return sigma_sx, sigma_coh, W_static


@lru_cache(maxsize=8)
def _mask_band_sigma_program(mesh_xy: Mesh, nb_sigma: int):
    """Zero carrier pad rows/columns past ``nb_sigma`` while keeping ``P(None,'x','y')``."""
    from functools import partial
    @partial(jax.jit, out_shardings=NamedSharding(mesh_xy, P(None, "x", "y")))
    def _mask(sigma_kij):
        n = int(sigma_kij.shape[-1])
        keep = jnp.arange(n) < int(nb_sigma)
        return jnp.where(
            keep[None, :, None] & keep[None, None, :],
            sigma_kij.astype(jnp.complex128),
            jnp.zeros((), jnp.complex128),
        )
    return _mask


def _mask_band_sigma_sharded(sigma_kij, wfns, mesh_xy: Mesh):
    """Keep static invalid-pole Σ 2-D sharded on device, zeroed past ``nb_sigma``."""
    nb = int(wfns.slices.nb_sigma)
    return _mask_band_sigma_program(mesh_xy, nb)(sigma_kij)


@lru_cache(maxsize=16)
def _band_diag_extract_program(mesh_xy: Mesh, nb_sigma: int):
    """Extract only the ``(nk, nb_sigma)`` band diagonal on device (zero O(nk*nb^2) gather)."""
    from jax import shard_map
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    nb = int(nb_sigma)
    if px == py:
        diag_slots = band_diagonal_slots(mesh_xy, 3)

        def _extract(op):
            return jnp.sum(diag_slots(op), axis=-1)[:, :nb]
    else:
        def _extract_local(tile):
            ix = jax.lax.axis_index("x")
            iy = jax.lax.axis_index("y")
            lm, ln = tile.shape[1], tile.shape[2]
            r = ix * lm + jnp.arange(lm)
            c = iy * ln + jnp.arange(ln)
            diag_piece = jnp.sum(
                jnp.where((r[:, None] == c[None, :])[None, :, :], tile,
                          jnp.zeros((), tile.dtype)),
                axis=-1)
            return jax.lax.psum(diag_piece, "y")  # exact-reduce: one y owner per diagonal element
        _sm = shard_map(_extract_local, mesh=mesh_xy,
                        in_specs=P(None, "x", "y"), out_specs=P(None, "x"),
                        check_vma=False)

        def _extract(op):
            return _sm(op)[:, :nb]
    return jax.jit(_extract, out_shardings=NamedSharding(mesh_xy, P()))


def _band_sigma_diag_host(op, wfns, mesh_xy: Mesh) -> np.ndarray:
    """Transfer only the ``(nk, nb_sigma)`` band diagonal of a 2-D sharded static Σ to host."""
    nb = int(wfns.slices.nb_sigma)
    return np.asarray(jax.device_get(_band_diag_extract_program(mesh_xy, nb)(op)),
                      dtype=np.complex128)


def _diag_to_compat_cube(diags: np.ndarray) -> np.ndarray:
    """Zero-copy ``(n_br, nk, nb, nb)`` view whose diagonal ``bkii->bki`` is ``diags``."""
    return np.broadcast_to(diags[..., None], (*diags.shape, diags.shape[-1]))


def _invalid_static_coh_by_bracket(
    wfns,
    Wc0_q: jax.Array,
    invalid_mask: jax.Array,
    meta,
    mesh_xy: Mesh,
    brackets,
    q_wedge=None,
    *,
    return_total: bool = False,
    already_masked: bool = False,
    green_cache=None,
    sum_layout: str | None = "face",
    _force_subtile_2d: tuple[int, int] | None = None,
    receipt_label: str | None = "",
):
    """The static-limit term's OWN band-count series, one point per bracket.

    WHY THIS EXISTS — THE ONE PLACE THE PPM-ONLY GUARD CANNOT REACH.
    ``gw.sigma_dispatch``'s guard keeps the band extrapolation away from a
    static Coulomb hole because the ``1/N → 0`` limit is wrong for one (it
    ANTI-converges: 94.9 → 288.2 meV MAE as nband goes 60 → 124, overshooting
    BerkeleyGW's exact closure by ~340 meV — ``gw.band_extrapolation``'s module
    docstring owns that measurement).  That guard is per-``compute_mode``, and
    ``ppm_invalid_mode = "static_limit"`` — the SHIPPING DEFAULT — puts a
    static Coulomb hole inside a Σ whose ``compute_mode`` genuinely IS
    ``gn_ppm``.  The guard cannot see it because it is per-MODE, one logical
    ISDF mode at a time, underneath the seam the guard checks.

    WHAT IS AND IS NOT BAND-COUNT DEPENDENT.  The static-limit term is
    ``Σ_static = −⟨G_occ·W_static⟩ + ½⟨G_RI·W_static⟩``.  The first half runs
    over OCCUPIED states through ``Gij`` and is band-count independent for any
    ``nband ≥ nelec``.  The second — the Coulomb hole — runs over ``s.full``
    with no occupation projector, so it carries exactly the slowly convergent
    unoccupied tail this module exists to worry about.  Only the second half is
    measured here, and that is not a simplification: the extrapolation is an
    AFFINE estimator with ``sum(c) == 1``, so any band-count-INDEPENDENT part
    passes through it unchanged and cancels identically out of
    ``S_inf − S(N₃)``.  The occupied half therefore cannot contribute to the
    diagnostic even in principle.

    IT IS FREE, WHICH IS WHY IT CAN BE ON BY DEFAULT.  ``G_RI`` is a plain band
    sum, so the brackets PARTITION it the same way they partition Σ_c, and
    ``n_brk`` contractions over disjoint sub-ranges sum on device to the full
    COH matrix (zero redundant full-COH pass!) while transferring only the
    ``(n_brk, nk, nb_sigma)`` band diagonals to host (zero full-cube gather).

    With ``return_total=True``, returns ``(diags_host, coh_total_sharded)`` where
    ``diags_host`` has shape ``(n_brk, nk, nb_sigma)`` in Ry and ``coh_total_sharded``
    is the 2-D sharded sum of all disjoint brackets on device.  Otherwise returns
    a zero-copy ``(n_brk, nk, nb_sigma, nb_sigma)`` diagonal-compatible view in Ry.
    """
    from .cohsex_sigma import _is_host_interaction
    sigma_sx, sigma_coh, W_static = _invalid_static_kernels(
        wfns, Wc0_q, invalid_mask, meta, mesh_xy, q_wedge,
        already_masked=already_masked)
    diags = []
    coh_total = None
    local_cache = {} if green_cache is None else green_cache
    try:
        if _is_host_interaction(W_static) and hasattr(sigma_sx, "_host_batch"):
            br_list = [(int(lo), int(hi)) for lo, hi in brackets]
            raw_list = sigma_sx._host_batch(
                wfns, None, W_static, include_sx=False, coh_brackets=br_list,
                sum_layout=sum_layout, _force_subtile_2d=_force_subtile_2d,
                receipt_label=receipt_label,
            )
            for raw_b in raw_list:
                coh_b = _mask_band_sigma_sharded(raw_b, wfns, mesh_xy)
                diags.append(_band_sigma_diag_host(coh_b, wfns, mesh_xy))
                if return_total:
                    coh_total = coh_b if coh_total is None else (coh_total + coh_b)
        else:
            for bi, (lo, hi) in enumerate(brackets):
                coh_b = _mask_band_sigma_sharded(
                    sigma_coh(wfns, W_static, None, ri_bands=(int(lo), int(hi)),
                              green_cache=local_cache, sum_layout=sum_layout,
                              _force_subtile_2d=_force_subtile_2d,
                              receipt_label=(receipt_label if bi == 0 else "")),
                    wfns, mesh_xy)
                diags.append(_band_sigma_diag_host(coh_b, wfns, mesh_xy))
                if return_total:
                    coh_total = coh_b if coh_total is None else (coh_total + coh_b)
    finally:
        if green_cache is None:
            local_cache.clear()
    diags_arr = np.stack(diags, axis=0)
    if return_total:
        return diags_arr, coh_total
    return _diag_to_compat_cube(diags_arr)


_ORIG_COMPUTE_INVALID_STATIC_SIGMA = _compute_invalid_static_sigma
_ORIG_INVALID_STATIC_COH_BY_BRACKET = _invalid_static_coh_by_bracket


# ---------------------------------------------------------------------------
#  Top-level sigma driver
# ---------------------------------------------------------------------------

def _resolve_ppm_band_plan(wfns, meta, plan, *, where):
    """One band-bracket validation seam for both transition executors."""
    from .band_extrapolation import (
        assert_brackets_match_ols_abscissae, trivial_plan)

    s = wfns.slices
    if plan is None:
        plan = trivial_plan(
            int(s.nb_sigma_sum), int(s.b2 - s.b0),
            int(meta.b_id_4_sigma_user or s.b4) - int(s.b0))
    assert_brackets_match_ols_abscissae(
        plan, s, meta=meta, where=where)
    return plan




def _ppm_as_one_pole_store_fields(Omega_abs, B_corr, B_mask, B_odd_q):
    """Policy-resolved ``(q,mu,nu)`` fields, before canonical one-pole packing.

    Both ansatzes use

    ``Wc(z) = 2*Omega*B/(z**2 - Omega**2)`` and therefore
    ``Wc(0) = -2*B/Omega``.  No residue rescaling or sign flip is needed.
    ``B_mask`` has already applied ``ppm_invalid_mode``; absent modes
    are encoded by the MPA store's ordinary zero-residue convention and their
    frequency is zeroed as well.  An ordered GN fit's ``B_odd_q=D`` is masked
    by the same policy and stored beside ``B`` so the shared executor consumes
    ``R_+=B+D`` on conduction rows and ``R_-=B-D`` on valence rows.  GN/HL
    poles retained here are positive real frequencies, i.e. causal MPA poles
    with zero fitted width.
    """
    live = jnp.asarray(B_mask, dtype=bool)
    if B_odd_q is not None and tuple(B_odd_q.shape) != tuple(B_corr.shape):
        raise ValueError(
            "ordered PPM B_odd_q must match B_q; got "
            f"{tuple(B_odd_q.shape)} and {tuple(B_corr.shape)}")
    Omega = jnp.where(live, Omega_abs, 0.0).astype(jnp.float64)
    B = jnp.where(live, B_corr, 0.0 + 0.0j).astype(jnp.complex128)
    D = (None if B_odd_q is None else
         jnp.where(live, jnp.asarray(B_odd_q), 0.0 + 0.0j)
         .astype(jnp.complex128))
    return Omega, B, D


@lru_cache(maxsize=2)
def _ppm_store_fields_program(consume):
    return jax.jit(_ppm_as_one_pole_store_fields,
                   donate_argnums=(0, 1, 3) if consume else ())


@lru_cache(maxsize=1)
def _ppm_single_pole_program():
    """Transfer a fresh q-major field into its singleton pole-axis carrier.

    Eager newaxis/reshape creates another whole field. This donated bitcast
    reuses the input buffer; the caller rebinds each field before the next.
    """
    def _expand_pole_axis(a):
        return a[None]
    return jax.jit(_expand_pole_axis, donate_argnums=(0,))


def _add_static_ppm_term(
        sigma_c_kij, sigma_static, mesh_xy, band_axis: PaddedAxis):
    """Add one static invalid-pole term to every cumulative band count."""
    from common.collectives import device_put_process_local
    from runtime.padding import pad_square

    static_sharding = NamedSharding(mesh_xy, P(None, "x", "y"))
    if isinstance(sigma_static, jax.Array):
        if int(sigma_static.shape[-1]) == int(band_axis.carrier):
            static = jax.lax.with_sharding_constraint(
                sigma_static.astype(jnp.complex128), static_sharding)
        else:
            nb = int(band_axis.logical)
            padded = pad_square(
                sigma_static[:, :nb, :nb].astype(jnp.complex128), band_axis)
            static = jax.lax.with_sharding_constraint(padded, static_sharding)
    else:
        sigma_static_padded = pad_square(
            jnp.asarray(sigma_static, dtype=jnp.complex128), band_axis)
        static = device_put_process_local(
            np.asarray(sigma_static_padded, dtype=jnp.complex128), static_sharding)
    return replace(sigma_c_kij, term=static)


@lru_cache(maxsize=8)
def _add_static_term_fn(sharding, donate):
    """``sigma + term``, an ω-independent term broadcast over omega; ``donate``: in the
    point's buffer."""
    def _add_static_term(sigma, term):
        return sigma + (term if term.ndim == sigma.ndim else term[None, ...])
    return jax.jit(_add_static_term,
                   out_shardings=sharding,
                   donate_argnums=(0,) if donate else ())


def _mpa_sweep_kwargs(sigma_cfg, mpa_cfg, screening_diagrams, *,
                      efermi_ry, request, omega_grid_ry, branches,
                      fixed_quadrature_session, keep_branches, print_fn,
                      regularization_width_ry=None,
                      omega_eta_ry=None, omega_group=None, group_fixed=None):
    """Shared kwargs for ``compute_sigma_c_mpa_omega_grid`` across PPM and tangential window sweeps."""
    return dict(
        request=request, omega_grid_ry=omega_grid_ry, efermi_ry=efermi_ry,
        regularization_width_ry=(float(sigma_cfg.regularization_ev) / RYD_TO_EV
                                 if regularization_width_ry is None else regularization_width_ry),
        edge_factor=float(sigma_cfg.window_edge_factor),
        quadrature_eps=float(sigma_cfg.quadrature_eps),
        omega_grid_step_ry=float(sigma_cfg.omega_step_ev) / RYD_TO_EV,
        pole_batch_size=int(mpa_cfg.pole_batch_size),
        expected_screening_diagrams=screening_diagrams,
        sigma_branches=branches,
        fixed_quadrature_session=fixed_quadrature_session,
        omega_eta_ry=omega_eta_ry,
        omega_group=omega_group,
        group_fixed=group_fixed,
        keep_branches=keep_branches, print_fn=print_fn,
    )


_PPM_CPU_CHUNK_BYTES = 16 * 1024 * 1024
_PPM_CPU_BATCH_BYTES = 128 * 1024 * 1024


def _ppm_row_slices(
    arr: np.ndarray,
    chunk_bytes: int = _PPM_CPU_CHUNK_BYTES,
) -> list[tuple]:
    """Disjoint row-chunk index tuples bounding host temporaries to ``chunk_bytes``."""
    if arr.size == 0 or arr.ndim != 3 or int(arr.shape[0]) != 1:
        return [()]
    local_rows = int(arr.shape[1])
    local_cols = int(arr.shape[2])
    chunk_rows = max(1, int(chunk_bytes) // max(1, local_cols * 16))
    return [
        (slice(None), slice(r0, min(local_rows, r0 + chunk_rows)), slice(None))
        for r0 in range(0, local_rows, chunk_rows)
    ]


def _count_invalid_qhost_chunk(
    om_c: np.ndarray,
    val_c: np.ndarray | None,
) -> tuple[int, int]:
    """Count ``(n_total, n_invalid)`` for one bounded host chunk of ``Omega_q``."""
    om_real = om_c.real if np.iscomplexobj(om_c) else om_c
    om_f64 = om_real if om_real.dtype == np.float64 else np.asarray(om_real, dtype=np.float64)
    raw = om_f64 > 1.0e-14
    nt = int(np.count_nonzero(raw))
    if val_c is None or nt == 0:
        return nt, 0
    val_b = val_c if val_c.dtype == np.bool_ else np.asarray(val_c, dtype=bool)
    if bool(val_b.all()):
        return nt, 0
    return nt, int(np.count_nonzero(raw & (~val_b)))


def _count_invalid_qhost_spills(
    omega_q,
    valid_mask_q,
    *,
    chunk_bytes: int = _PPM_CPU_CHUNK_BYTES,
    max_workers: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Threaded, bounded-chunk local ``(n_total_q, n_invalid_q)`` count on ``QHostSpill``s."""
    from concurrent.futures import ThreadPoolExecutor
    from .mpa.sigma import _cpu_pool_workers

    nq_h = int(omega_q.shape[0])
    n_total_q = np.zeros(nq_h, dtype=np.int64)
    n_invalid_q = np.zeros(nq_h, dtype=np.int64)
    has_valid_mask = valid_mask_q is not None
    tasks: list[tuple[int, np.ndarray, np.ndarray | None]] = []
    total_bytes = 0
    for q in range(nq_h):
        om_slot = omega_q.q_shards[q]
        if om_slot is None:
            raise RuntimeError(
                f"ppm_sigma: Omega_q QHostSpill slot q={q} is unallocated or was already released"
            )
        val_slot = valid_mask_q.q_shards[q] if has_valid_mask else None
        if has_valid_mask and val_slot is None:
            raise RuntimeError(
                f"ppm_sigma: valid_mask_q QHostSpill slot q={q} is unallocated or was already released"
            )
        for dev, om_buf in om_slot.items():
            om_arr = np.asarray(om_buf)
            val_arr = np.asarray(val_slot[dev]) if val_slot is not None else None
            total_bytes += int(om_arr.nbytes) + (0 if val_arr is None else int(val_arr.nbytes))
            for sl in _ppm_row_slices(om_arr, chunk_bytes=chunk_bytes):
                om_c = om_arr[sl] if sl else om_arr
                val_c = (val_arr[sl] if sl else val_arr) if val_arr is not None else None
                tasks.append((q, om_c, val_c))
    n_workers = (
        max(1, min(int(max_workers), len(tasks)))
        if (max_workers is not None and len(tasks) > 0)
        else _cpu_pool_workers(len(tasks), total_bytes)
    )
    if n_workers > 1:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            results = list(pool.map(lambda t: _count_invalid_qhost_chunk(t[1], t[2]), tasks))
    else:
        results = [_count_invalid_qhost_chunk(t[1], t[2]) for t in tasks]
    for (q, _, _), (nt_c, ni_c) in zip(tasks, results):
        n_total_q[q] += nt_c
        n_invalid_q[q] += ni_c
    return n_total_q, n_invalid_q


def _count_invalid_qdisk_spills(
    omega_q,
    valid_mask_q,
    *,
    chunk_bytes: int = _PPM_CPU_CHUNK_BYTES,
) -> tuple[np.ndarray, np.ndarray]:
    """Streaming single-pass CPU invalid-mode count over ``QDiskSpill`` with 1-slot ``prefetch``."""
    nq_h = int(omega_q.shape[0])
    n_total_q = np.zeros(nq_h, dtype=np.int64)
    n_invalid_q = np.zeros(nq_h, dtype=np.int64)
    has_valid_mask = valid_mask_q is not None
    if nq_h <= 0:
        return n_total_q, n_invalid_q
    omega_q.prefetch(0)
    if has_valid_mask:
        valid_mask_q.prefetch(0)
    for q in range(nq_h):
        if q + 1 < nq_h:
            omega_q.prefetch(q + 1)
            if has_valid_mask:
                valid_mask_q.prefetch(q + 1)
        om_slot = omega_q.get_slot_host(q, agree=True)
        val_slot = valid_mask_q.get_slot_host(q, agree=True) if has_valid_mask else None
        nt_q = 0
        ni_q = 0
        for dev, om_buf in om_slot.items():
            om_arr = np.asarray(om_buf)
            val_arr = np.asarray(val_slot[dev]) if val_slot is not None else None
            for sl in _ppm_row_slices(om_arr, chunk_bytes=chunk_bytes):
                om_c = om_arr[sl] if sl else om_arr
                val_c = (val_arr[sl] if sl else val_arr) if val_arr is not None else None
                nt_c, ni_c = _count_invalid_qhost_chunk(om_c, val_c)
                nt_q += nt_c
                ni_q += ni_c
        n_total_q[q] = nt_q
        n_invalid_q[q] = ni_q
        del om_slot, val_slot
    return n_total_q, n_invalid_q


def _mask_live_poles_qdisk_spills(
    omega_q,
    b_q,
    b_odd_q,
    valid_mask_q,
    om_out_disk,
    b_out_disk,
    d_out_disk,
    *,
    keep_invalid: bool,
    consume_ppm: bool,
    chunk_bytes: int = _PPM_CPU_CHUNK_BYTES,
) -> None:
    """Streaming single-pass CPU live-pole masking over ``QDiskSpill`` with 1-slot ``prefetch``."""
    from common import collectives as _coll

    nq_h = int(omega_q.shape[0])
    has_valid_mask = valid_mask_q is not None
    has_odd = b_odd_q is not None
    keep_inv = bool(keep_invalid)
    need_val = has_valid_mask and (not keep_inv)
    if nq_h <= 0:
        return
    omega_q.prefetch(0)
    b_q.prefetch(0)
    if need_val:
        valid_mask_q.prefetch(0)
    if has_odd:
        b_odd_q.prefetch(0)
    for q in range(nq_h):
        om_slot = omega_q.get_slot_host(q, agree=True)
        b_slot = b_q.get_slot_host(q, agree=True)
        val_slot = valid_mask_q.get_slot_host(q, agree=True) if need_val else None
        d_slot = b_odd_q.get_slot_host(q, agree=True) if has_odd else None
        if q + 1 < nq_h:
            omega_q.prefetch(q + 1)
            b_q.prefetch(q + 1)
            if need_val:
                valid_mask_q.prefetch(q + 1)
            if has_odd:
                b_odd_q.prefetch(q + 1)
        om_out_map: dict = {}
        b_out_map: dict = {}
        d_out_map: dict = {}
        for dev, om_buf in om_slot.items():
            om_arr = np.asarray(om_buf)
            b_arr = np.asarray(b_slot[dev])
            val_arr = np.asarray(val_slot[dev]) if val_slot is not None else None
            d_arr = np.asarray(d_slot[dev]) if d_slot is not None else None
            om_inp = (not np.iscomplexobj(om_arr)) and om_arr.dtype == np.float64 and bool(om_arr.flags.writeable)
            b_inp = b_arr.dtype == np.complex128 and bool(b_arr.flags.writeable)
            d_inp = d_arr is not None and d_arr.dtype == np.complex128 and bool(d_arr.flags.writeable)
            om_dst = om_arr if om_inp else np.empty(om_arr.shape, dtype=np.float64)
            b_dst = b_arr if b_inp else np.empty(b_arr.shape, dtype=np.complex128)
            d_dst = (
                None if d_arr is None
                else (d_arr if d_inp else np.empty(d_arr.shape, dtype=np.complex128))
            )
            for sl in _ppm_row_slices(om_arr, chunk_bytes=chunk_bytes):
                om_c = om_arr[sl] if sl else om_arr
                b_c = b_arr[sl] if sl else b_arr
                val_c = (val_arr[sl] if sl else val_arr) if val_arr is not None else None
                d_c = (d_arr[sl] if sl else d_arr) if d_arr is not None else None
                if om_inp and b_inp and (d_arr is None or d_inp):
                    _mask_live_chunk_inplace_or_probe(
                        om_c, b_c, d_c, val_c,
                        keep_invalid=keep_inv,
                        om_inplace=True, b_inplace=True, d_inplace=(d_arr is not None),
                    )
                else:
                    _mask_live_chunk_write_out(
                        om_c, b_c, d_c, val_c,
                        om_dst[sl] if sl else om_dst,
                        b_dst[sl] if sl else b_dst,
                        (d_dst[sl] if sl else d_dst) if d_dst is not None else None,
                        keep_invalid=keep_inv,
                    )
            om_out_map[dev] = om_dst
            b_out_map[dev] = b_dst
            if d_dst is not None:
                d_out_map[dev] = d_dst
        om_out_disk.put_async(q, om_out_map)
        b_out_disk.put_async(q, b_out_map)
        if has_odd and d_out_disk is not None:
            d_out_disk.put_async(q, d_out_map)
        if consume_ppm and has_valid_mask and _coll.is_q_spill(valid_mask_q):
            _coll.release_q_slice(valid_mask_q, q, q + 1)
        del om_slot, b_slot, val_slot, d_slot, om_out_map, b_out_map, d_out_map
    for _dst in (om_out_disk, b_out_disk, d_out_disk):
        if _dst is not None and _coll.is_disk_spill(_dst):
            _dst.flush(agree=True)


def _mask_live_chunk_inplace_or_probe(
    om_c: np.ndarray,
    b_c: np.ndarray,
    d_c: np.ndarray | None,
    val_c: np.ndarray | None,
    *,
    keep_invalid: bool,
    om_inplace: bool,
    b_inplace: bool,
    d_inplace: bool,
) -> tuple[bool, bool, bool]:
    """Mask writeable buffers in-place and return ``(om_dirty, b_dirty, d_dirty)`` for non-inplace ones."""
    om_real = om_c.real if np.iscomplexobj(om_c) else om_c
    om_f64 = om_real if om_real.dtype == np.float64 else np.asarray(om_real, dtype=np.float64)
    if val_c is not None and not keep_invalid:
        val_b = val_c if val_c.dtype == np.bool_ else np.asarray(val_c, dtype=bool)
        live = (om_f64 > 1.0e-14) & val_b
    else:
        live = om_f64 > 1.0e-14
    if bool(live.all()):
        return False, False, False
    not_live = ~live
    om_dirty = False
    b_dirty = False
    d_dirty = False
    if om_inplace:
        om_c[not_live] = 0.0
    else:
        om_dirty = bool(np.any(om_c[not_live] != 0.0))
    if b_inplace:
        b_c[not_live] = 0.0 + 0.0j
    else:
        b_dirty = bool(np.any(b_c[not_live] != 0))
    if d_c is not None:
        if d_inplace:
            d_c[not_live] = 0.0 + 0.0j
        else:
            d_dirty = bool(np.any(d_c[not_live] != 0))
    return om_dirty, b_dirty, d_dirty


def _mask_live_chunk_write_out(
    om_c: np.ndarray,
    b_c: np.ndarray,
    d_c: np.ndarray | None,
    val_c: np.ndarray | None,
    om_dst_c: np.ndarray | None,
    b_dst_c: np.ndarray | None,
    d_dst_c: np.ndarray | None,
    *,
    keep_invalid: bool,
) -> None:
    """Write masked ``float64``/``complex128`` values into preallocated chunk slices."""
    om_real = om_c.real if np.iscomplexobj(om_c) else om_c
    om_f64 = om_real if om_real.dtype == np.float64 else np.asarray(om_real, dtype=np.float64)
    if val_c is not None and not keep_invalid:
        val_b = val_c if val_c.dtype == np.bool_ else np.asarray(val_c, dtype=bool)
        live = (om_f64 > 1.0e-14) & val_b
    else:
        live = om_f64 > 1.0e-14
    if bool(live.all()):
        if om_dst_c is not None:
            om_dst_c[...] = om_f64
        if b_dst_c is not None:
            b_dst_c[...] = (
                b_c if b_c.dtype == np.complex128 else np.asarray(b_c, dtype=np.complex128)
            )
        if d_dst_c is not None and d_c is not None:
            d_dst_c[...] = (
                d_c if d_c.dtype == np.complex128 else np.asarray(d_c, dtype=np.complex128)
            )
        return
    if om_dst_c is not None:
        om_dst_c[...] = np.where(live, om_f64, 0.0)
    if b_dst_c is not None:
        b_c128 = b_c if b_c.dtype == np.complex128 else np.asarray(b_c, dtype=np.complex128)
        b_dst_c[...] = np.where(live, b_c128, 0.0 + 0.0j)
    if d_dst_c is not None and d_c is not None:
        d_c128 = d_c if d_c.dtype == np.complex128 else np.asarray(d_c, dtype=np.complex128)
        d_dst_c[...] = np.where(live, d_c128, 0.0 + 0.0j)


def _mask_live_poles_qhost_spills(
    omega_q,
    b_q,
    b_odd_q,
    valid_mask_q,
    om_out_host,
    b_out_host,
    d_out_host,
    *,
    keep_invalid: bool,
    consume_ppm: bool,
    chunk_bytes: int = _PPM_CPU_CHUNK_BYTES,
    batch_bytes: int = _PPM_CPU_BATCH_BYTES,
    max_workers: int | None = None,
) -> None:
    """Threaded, bounded-chunk live-pole masking on host ``QHostSpill`` containers.

    When ``consume_ppm=True``:
      * writeable ``float64``/``complex128`` shards are masked in-place in disjoint
        row chunks across threads (zero full-shard copy);
      * read-only PJRT host buffers take a zero-copy fast path whenever no
        invalid/dead nonzero entries exist in a shard, and copy-mask in bounded
        parallel chunks only for buffers that actually need mutation or dtype cast;
      * ``valid_mask_q`` slices are released progressively per ``q`` batch.
    """
    import contextlib
    from concurrent.futures import ThreadPoolExecutor
    from common import collectives as _coll
    from .mpa.sigma import _cpu_pool_workers

    nq_h = int(omega_q.shape[0])
    has_valid_mask = valid_mask_q is not None
    has_odd = b_odd_q is not None
    keep_inv = bool(keep_invalid)

    # Validate all q slots up front and plan bounded-RAM q batches.
    q_bytes: list[int] = []
    total_chunks = 0
    total_bytes = 0
    for q in range(nq_h):
        om_slot = omega_q.q_shards[q]
        b_slot = b_q.q_shards[q]
        val_slot = valid_mask_q.q_shards[q] if has_valid_mask else None
        d_slot = b_odd_q.q_shards[q] if has_odd else None
        if om_slot is None:
            raise RuntimeError(
                f"ppm_sigma: Omega_q QHostSpill slot q={q} is unallocated or was already released"
            )
        if b_slot is None:
            raise RuntimeError(
                f"ppm_sigma: B_q QHostSpill slot q={q} is unallocated or was already released"
            )
        if has_valid_mask and val_slot is None:
            raise RuntimeError(
                f"ppm_sigma: valid_mask_q QHostSpill slot q={q} is unallocated or was already released"
            )
        if has_odd and d_slot is None:
            raise RuntimeError(
                f"ppm_sigma: B_odd_q QHostSpill slot q={q} is unallocated or was already released"
            )
        qb = 0
        for dev, om_buf in om_slot.items():
            om_arr = np.asarray(om_buf)
            b_arr = np.asarray(b_slot[dev])
            qb += int(om_arr.nbytes) + int(b_arr.nbytes)
            if d_slot is not None:
                qb += int(np.asarray(d_slot[dev]).nbytes)
            if val_slot is not None and not keep_inv:
                qb += int(np.asarray(val_slot[dev]).nbytes)
            total_chunks += len(_ppm_row_slices(om_arr, chunk_bytes=chunk_bytes))
        q_bytes.append(qb)
        total_bytes += qb

    batches: list[list[int]] = []
    cur_batch: list[int] = []
    cur_bytes = 0
    for q in range(nq_h):
        if cur_batch and cur_bytes + q_bytes[q] > int(batch_bytes):
            batches.append(cur_batch)
            cur_batch = [q]
            cur_bytes = q_bytes[q]
        else:
            cur_batch.append(q)
            cur_bytes += q_bytes[q]
    if cur_batch:
        batches.append(cur_batch)

    n_workers = (
        max(1, min(int(max_workers), total_chunks))
        if (max_workers is not None and total_chunks > 0)
        else _cpu_pool_workers(total_chunks, total_bytes)
    )

    with contextlib.ExitStack() as stack:
        pool = (
            stack.enter_context(ThreadPoolExecutor(max_workers=n_workers))
            if n_workers > 1 else None
        )

        def _run_map(fn, items):
            if not items:
                return []
            if pool is not None and len(items) > 1:
                return list(pool.map(fn, items))
            return [fn(it) for it in items]

        for q_batch in batches:
            if consume_ppm:
                shard_records = []
                probe_tasks = []
                for q in q_batch:
                    om_slot = omega_q.q_shards[q]
                    b_slot = b_q.q_shards[q]
                    val_slot = valid_mask_q.q_shards[q] if has_valid_mask else None
                    d_slot = b_odd_q.q_shards[q] if has_odd else None
                    for dev, om_buf in list(om_slot.items()):
                        om_arr = np.asarray(om_buf)
                        b_arr = np.asarray(b_slot[dev])
                        d_arr = np.asarray(d_slot[dev]) if d_slot is not None else None
                        val_arr = (
                            np.asarray(val_slot[dev])
                            if (val_slot is not None and not keep_inv) else None
                        )
                        om_wrong = bool(np.iscomplexobj(om_arr) or om_arr.dtype != np.float64)
                        b_wrong = bool(b_arr.dtype != np.complex128)
                        d_wrong = bool(d_arr is not None and d_arr.dtype != np.complex128)
                        om_inp = (not om_wrong) and bool(om_arr.flags.writeable)
                        b_inp = (not b_wrong) and bool(b_arr.flags.writeable)
                        d_inp = (
                            d_arr is not None and (not d_wrong) and bool(d_arr.flags.writeable)
                        )
                        slices = _ppm_row_slices(om_arr, chunk_bytes=chunk_bytes)
                        rec_idx = len(shard_records)
                        shard_records.append((
                            q, dev, om_slot, b_slot, d_slot,
                            om_arr, b_arr, d_arr, val_arr,
                            om_wrong, b_wrong, d_wrong,
                            om_inp, b_inp, d_inp, slices,
                        ))
                        for sl in slices:
                            om_c = om_arr[sl] if sl else om_arr
                            b_c = b_arr[sl] if sl else b_arr
                            d_c = (d_arr[sl] if sl else d_arr) if d_arr is not None else None
                            val_c = (
                                (val_arr[sl] if sl else val_arr) if val_arr is not None else None
                            )
                            probe_tasks.append((
                                rec_idx, om_c, b_c, d_c, val_c, om_inp, b_inp, d_inp,
                            ))

                probe_res = _run_map(
                    lambda t: _mask_live_chunk_inplace_or_probe(
                        t[1], t[2], t[3], t[4],
                        keep_invalid=keep_inv,
                        om_inplace=t[5], b_inplace=t[6], d_inplace=t[7],
                    ),
                    probe_tasks,
                )
                dirty_flags = [[False, False, False] for _ in shard_records]
                for (rec_idx, *_), (od, bd, dd) in zip(probe_tasks, probe_res):
                    fl = dirty_flags[rec_idx]
                    if od:
                        fl[0] = True
                    if bd:
                        fl[1] = True
                    if dd:
                        fl[2] = True

                copy_tasks = []
                replacements = []
                for rec_idx, rec in enumerate(shard_records):
                    (
                        _q, dev, om_slot, b_slot, d_slot,
                        om_arr, b_arr, d_arr, val_arr,
                        om_wrong, b_wrong, d_wrong,
                        om_inp, b_inp, d_inp, slices,
                    ) = rec
                    od, bd, dd = dirty_flags[rec_idx]
                    need_om = (not om_inp) and (om_wrong or od)
                    need_b = (not b_inp) and (b_wrong or bd)
                    need_d = (d_arr is not None) and (not d_inp) and (d_wrong or dd)
                    if not (need_om or need_b or need_d):
                        continue
                    om_new = (
                        np.empty(om_arr.shape, dtype=np.float64, order="C") if need_om else None
                    )
                    b_new = (
                        np.empty(b_arr.shape, dtype=np.complex128, order="C") if need_b else None
                    )
                    d_new = (
                        np.empty(d_arr.shape, dtype=np.complex128, order="C") if need_d else None
                    )
                    replacements.append((dev, om_slot, b_slot, d_slot, om_new, b_new, d_new))
                    for sl in slices:
                        copy_tasks.append((
                            om_arr[sl] if sl else om_arr,
                            b_arr[sl] if sl else b_arr,
                            (d_arr[sl] if sl else d_arr) if d_arr is not None else None,
                            (val_arr[sl] if sl else val_arr) if val_arr is not None else None,
                            (om_new[sl] if sl else om_new) if om_new is not None else None,
                            (b_new[sl] if sl else b_new) if b_new is not None else None,
                            (d_new[sl] if sl else d_new) if d_new is not None else None,
                        ))
                if copy_tasks:
                    _run_map(
                        lambda t: _mask_live_chunk_write_out(
                            t[0], t[1], t[2], t[3], t[4], t[5], t[6],
                            keep_invalid=keep_inv,
                        ),
                        copy_tasks,
                    )
                for dev, om_slot, b_slot, d_slot, om_new, b_new, d_new in replacements:
                    if om_new is not None:
                        om_slot[dev] = om_new
                    if b_new is not None:
                        b_slot[dev] = b_new
                    if d_new is not None and d_slot is not None:
                        d_slot[dev] = d_new
                if has_valid_mask:
                    for q in q_batch:
                        _coll.release_q_slice(valid_mask_q, q, q + 1)
            else:
                copy_tasks = []
                for q in q_batch:
                    om_slot = omega_q.q_shards[q]
                    b_slot = b_q.q_shards[q]
                    val_slot = valid_mask_q.q_shards[q] if has_valid_mask else None
                    d_slot = b_odd_q.q_shards[q] if has_odd else None
                    om_new_slot = {}
                    b_new_slot = {}
                    d_new_slot = {} if has_odd else None
                    for dev, om_buf in om_slot.items():
                        om_arr = np.asarray(om_buf)
                        b_arr = np.asarray(b_slot[dev])
                        d_arr = np.asarray(d_slot[dev]) if d_slot is not None else None
                        val_arr = (
                            np.asarray(val_slot[dev])
                            if (val_slot is not None and not keep_inv) else None
                        )
                        om_new = np.empty(om_arr.shape, dtype=np.float64, order="C")
                        b_new = np.empty(b_arr.shape, dtype=np.complex128, order="C")
                        d_new = (
                            np.empty(d_arr.shape, dtype=np.complex128, order="C")
                            if d_arr is not None else None
                        )
                        om_new_slot[dev] = om_new
                        b_new_slot[dev] = b_new
                        if has_odd and d_new_slot is not None:
                            d_new_slot[dev] = d_new
                        for sl in _ppm_row_slices(om_arr, chunk_bytes=chunk_bytes):
                            copy_tasks.append((
                                om_arr[sl] if sl else om_arr,
                                b_arr[sl] if sl else b_arr,
                                (d_arr[sl] if sl else d_arr) if d_arr is not None else None,
                                (val_arr[sl] if sl else val_arr) if val_arr is not None else None,
                                om_new[sl] if sl else om_new,
                                b_new[sl] if sl else b_new,
                                (d_new[sl] if sl else d_new) if d_new is not None else None,
                            ))
                    om_out_host.q_shards[q] = om_new_slot
                    b_out_host.q_shards[q] = b_new_slot
                    if has_odd and d_out_host is not None:
                        d_out_host.q_shards[q] = d_new_slot
                if copy_tasks:
                    _run_map(
                        lambda t: _mask_live_chunk_write_out(
                            t[0], t[1], t[2], t[3], t[4], t[5], t[6],
                            keep_invalid=keep_inv,
                        ),
                        copy_tasks,
                    )

    if consume_ppm:
        om_out_host.dtype = np.dtype(np.float64)
        b_out_host.dtype = np.dtype(np.complex128)
        if has_odd and d_out_host is not None:
            d_out_host.dtype = np.dtype(np.complex128)


def compute_sigma_c_ppm_omega_grid(
    wfns,
    ppm,
    meta,
    mesh_xy: Mesh,
    *,
    ppm_cfg: PPMConfig,
    sigma_cfg: DynamicSigmaConfig,
    mpa_cfg,
    ansatz: str,
    screening_diagrams,
    occupation_state=None,
    plan: 'BandBracketPlan | None' = None,
    fixed_quadrature_session=None,
    request_for=None,
    omega_grid_ry: np.ndarray | None = None,
    populations=None,
    internal: 'InternalBands | None' = None,
    keep_branches=False,
    print_fn=print,
    particle_weights=None,
    consume_ppm=False,
    coarse_windows_ev=None,
    e_eval_ev=None,
    _force_pole_slabs: int | None = None,
) -> SigmaOmegaResult:
    """Compute GN/HL-PPM Sigma_c through the shared MPA dynamic route.

    ``populations`` ``(nk, nb_full)`` real, on ``wfns``' bands (``slices.full``):
    the band populations of a non-equilibrium state of the gapped system
    (TD-aGW's instantaneous window, docs/theory/td_agw_dynamical.md Eq. 3; the
    frozen bands carry their step occupations).  The causal branches then
    carry the weights f (valence) and 1 - f (conduction) on unclipped
    energies, as ``gw.mpa.sigma._branches`` does with an occupation state, and
    the invalid-pole static term's occupied projector is diag(f).  ``None`` is
    the incumbent 0/1 step split, bit-for-bit.  The step table ``wfns.occ``
    still fixes the gap check and the omega frame.

    ``internal`` (:class:`InternalBands`, with ``populations`` only) restricts
    the intermediate-state band sum: both causal branches and the invalid-pole
    term's occupied projector run over its bands, and the windows are planned
    on their energies.  ``None`` is the whole sum.

    ``particle_weights`` (``(nk, nb_full)`` real, with ``populations`` only): the
    conduction branch's weights where they are not 1 - f (a non-diagonal
    internal line's, :func:`_window_lines`); ``populations`` stays the
    valence weight and the occupied projector's.  None is 1 - f.

    The PPM fit remains the two-point algebra in :func:`fit_ppm`.  This stage
    applies the established invalid-pole policy, hands that result to the
    executor in memory as a one-pole source, and then delegates window construction,
    denominator-box rules, cache lookup, pole batching, the tau executor and
    omega accumulation to :func:`gw.mpa.sigma.compute_sigma_c_mpa_omega_grid`.

    ``plan`` retains the PPM band-convergence contract: disjoint brackets are
    evaluated by the shared spatial kernel and returned as cumulative band
    counts.  The optional static-COHSEX invalid-pole term remains separate
    from the dynamic store and is added exactly once to each cumulative count.

    ``request_for(efermi_ry)`` returns the on-shell request at this body's
    omega reference (``dynamic_sigma.sigma_on_shell_request``); the reference
    is the bundle's midgap resolved here.  ``omega_grid_ry`` in its place
    evaluates Sigma_c on that grid (``sigma_omega_grid_debug``).

    ``keep_branches``: the result also carries each causal branch's dynamic
    body from the same sweep (``SigmaOmegaResult.branches``; the invalid-pole
    static term is not in either, so Sigma_c = cond + val + static term).
    False is the incumbent call, bit for bit.

    ``consume_ppm=True`` transfers a fresh model's array buffers into the
    shared source. Its frozen diagnostic metadata stays readable; its array
    fields must not be read afterward. Borrowed/TD calls keep False.
    """
    if (request_for is None) == (omega_grid_ry is None):
        raise ValueError("compute_sigma_c_ppm_omega_grid: pass request_for (on shell) "
                         "or omega_grid_ry (the grid), not both")
    from .mpa.sigma import MemoryPoleSource, compute_sigma_c_mpa_omega_grid

    s = wfns.slices
    plan = _resolve_ppm_band_plan(
        wfns, meta, plan, where="ppm_sigma shared MPA bracket partition")

    enk_full = wfns.enk[:, s.full]
    occ_full = wfns.occ[:, s.full]
    b4_sig_i = int(getattr(s, "b4_sigma", 0) or s.b4)
    b4_log_i = int(getattr(s, "b4_logical", 0) or 0)
    nb_sig_log = (
        max(0, min(b4_sig_i, b4_log_i) - int(s.b0))
        if (b4_log_i > 0 and b4_log_i < b4_sig_i)
        else None
    )
    if nb_sig_log is not None and 0 < nb_sig_log < int(enk_full.shape[1]):
        _e_hi_log = jnp.max(enk_full[:, :nb_sig_log])
        enk_for_state = enk_full.at[:, nb_sig_log:].set(_e_hi_log)
    else:
        enk_for_state = enk_full
    if omega_grid_ry is not None:
        omega_grid_ry = np.asarray(omega_grid_ry, dtype=np.float64)
        if omega_grid_ry.ndim != 1 or not omega_grid_ry.size:
            raise ValueError("omega_grid_ry must be a nonempty vector")
    if int(meta.nk_tot) != int(enk_full.shape[0]):
        raise ValueError(
            "enk_full shape mismatch: expected first dim "
            f"{int(meta.nk_tot)}, got {enk_full.shape[0]}")

    invalid_mode = str(ppm_cfg.invalid_mode).strip().lower()
    if invalid_mode == "imaginary":
        raise NotImplementedError(
            "ppm_invalid_mode='imaginary' (BGW mode 1) needs a "
            "complex-Omega path.")
    if invalid_mode not in (
            "zero", "skip", "2ry", "static_limit", "infinity"):
        raise ValueError(
            "ppm_invalid_mode must be zero/skip/2ry/static_limit/infinity; "
            f"got {invalid_mode!r}")
    keep_invalid = invalid_mode == "2ry"
    invalid_static = invalid_mode in ("static_limit", "infinity")

    assert_gapped_occupations_for_ppm(occ_full, print_fn=print_fn)
    from common import collectives as _coll
    _disk_pole_store = getattr(ppm, "disk_pole_store", None)
    _is_host_staged_ppm = (
        _disk_pole_store is not None
        or bool(getattr(ppm, "host_staged", False))
        or _coll.is_host_spill(ppm.Omega_q)
    )
    fallback_val = float(getattr(ppm, "fallback_omega", None) or ppm_cfg.fallback_omega)

    regularization_width_ry = (
        float(sigma_cfg.regularization_ev) / RYD_TO_EV)
    ansatz_name = str(getattr(ansatz, "value", ansatz)).strip().lower()
    resolved_xi = resolve_sigma_regularization(
        requested_ry=regularization_width_ry, ansatz=ansatz_name)
    log.debug(resolved_xi.describe())
    regularization_width_ry = resolved_xi.resolved_ry

    stars = None if ppm.q_wedge is None else ppm.q_wedge.star_sizes()
    sigma_static_host = None
    static_coh_at_counts = None
    if internal is not None and populations is None:
        raise ValueError(
            "GATE ppm_sigma_internal: got an internal-band restriction without band "
            "populations; want populations (the split is of a population sum); fix: "
            "pass populations with internal")
    if particle_weights is not None and populations is None:
        raise ValueError(
            "GATE ppm_sigma_particle_weights: got particle weights without band "
            "populations; want both branch weights; fix: pass populations with them")
    if populations is not None:
        if occupation_state is not None:
            raise ValueError(
                "GATE ppm_sigma_populations: got both an occupation state and band "
                "populations; want one occupation source; fix: pass populations only "
                "(a GN/HL-PPM deck carries no metallic occupation state)")
        occupation_state = _population_state(
            populations if internal is None else internal.weights(populations),
            meta, enk_full.shape)

    mu_basis = getattr(meta, 'mu_basis', None)
    already_packed = mu_basis is not None
    diagram_value = str(getattr(screening_diagrams, "value", screening_diagrams))
    provenance_dict = {
        "fit_protocol": "two_point_ppm",
        "pole_model": ansatz_name,
        "ppm_invalid_mode": invalid_mode,
        "screening_diagrams": diagram_value,
        "probe_frequency_ry": float(ppm.omega_p),
        "unfulfilled_fraction": float(ppm.unfulfilled_fraction),
    }

    if _is_host_staged_ppm:
        # Host-staged or disk-backed path: Omega, B, valid, [B_odd] live in QHostSpill
        # or on scratch disk (DiskPoleStore, 0 B host RAM).
        with timing.section("sigma.state"):
            efermi_dev, E_cond_dev, H_val_dev, cond_mask_dev, val_mask_dev = (
                _prepare_energy_only_state(enk_for_state, occ_full)
            )
            if _disk_pole_store is not None:
                nq_h = int(_disk_pole_store.n_q)
                has_valid_mask = bool(_disk_pole_store.has_valid)
                n_total_q, n_invalid_q = _disk_pole_store.count_invalid()
            else:
                nq_h = int(ppm.Omega_q.shape[0])
                n_total_q = np.zeros(nq_h, dtype=np.int64)
                n_invalid_q = np.zeros(nq_h, dtype=np.int64)
                has_valid_mask = ppm.valid_mask_q is not None
                _om_sh = getattr(ppm.Omega_q, "sharding", None)
                _om_spec = getattr(_om_sh, "spec", None)
                _om_mesh = getattr(_om_sh, "mesh", None)
                _cpu_count_disjoint = (
                    isinstance(ppm.Omega_q, _coll.QHostSpill)
                    and (
                        not has_valid_mask
                        or (isinstance(ppm.valid_mask_q, _coll.QHostSpill)
                            and getattr(ppm.valid_mask_q, "sharding", None) == _om_sh)
                    )
                    and _om_mesh is not None
                    and _om_spec is not None
                    and len(_om_spec) >= 3
                    and {a for a in _om_spec if isinstance(a, str)} == set(_om_mesh.axis_names)
                    and ((int(_om_mesh.devices.size) == int(jax.device_count())
                          and int(mesh_xy.devices.size) == int(jax.device_count()))
                         or _coll.process_count() <= 1)
                )
                _cpu_count_qdisk = (
                    (not _cpu_count_disjoint)
                    and _coll.is_disk_spill(ppm.Omega_q)
                    and (
                        not has_valid_mask
                        or (_coll.is_disk_spill(ppm.valid_mask_q)
                            and getattr(ppm.valid_mask_q, "sharding", None) == _om_sh)
                    )
                    and _om_mesh is not None
                    and _om_spec is not None
                    and len(_om_spec) >= 3
                    and {a for a in _om_spec if isinstance(a, str)} == set(_om_mesh.axis_names)
                    and ((int(_om_mesh.devices.size) == int(jax.device_count())
                          and int(mesh_xy.devices.size) == int(jax.device_count()))
                         or _coll.process_count() <= 1)
                )
                if _cpu_count_disjoint:
                    n_total_q, n_invalid_q = _count_invalid_qhost_spills(
                        ppm.Omega_q, ppm.valid_mask_q if has_valid_mask else None
                    )
                    counts_all = _coll.all_gather_processes(
                        np.stack([n_total_q, n_invalid_q], axis=0)
                    )
                    counts_sum = np.sum(counts_all, axis=0, dtype=np.int64)
                    n_total_q = counts_sum[0]
                    n_invalid_q = counts_sum[1]
                elif _cpu_count_qdisk:
                    n_total_q, n_invalid_q = _count_invalid_qdisk_spills(
                        ppm.Omega_q, ppm.valid_mask_q if has_valid_mask else None
                    )
                    counts_all = _coll.all_gather_processes(
                        np.stack([n_total_q, n_invalid_q], axis=0)
                    )
                    counts_sum = np.sum(counts_all, axis=0, dtype=np.int64)
                    n_total_q = counts_sum[0]
                    n_invalid_q = counts_sum[1]
                else:
                    for q in range(nq_h):
                        om_q = _coll.slice_host_spill(ppm.Omega_q, q, q + 1)
                        val_q = (
                            _coll.slice_host_spill(ppm.valid_mask_q, q, q + 1)
                            if has_valid_mask else jnp.ones_like(om_q, dtype=bool)
                        )
                        nt_q, ni_q = jax.device_get(_ppm_1q_invalid_counts(om_q, val_q))
                        n_total_q[q] = int(nt_q)
                        n_invalid_q[q] = int(ni_q)
                        if isinstance(om_q, jax.Array) and not om_q.is_deleted():
                            om_q.delete()
                        if isinstance(val_q, jax.Array) and not val_q.is_deleted():
                            val_q.delete()
            if stars is not None:
                n_invalid = int(np.dot(n_invalid_q, stars))
                n_total_modes = int(np.dot(n_total_q, stars))
            else:
                n_invalid = int(np.sum(n_invalid_q))
                n_total_modes = int(np.sum(n_total_q))
        if n_invalid:
            log.info(
                f"  PPM invalid modes: {n_invalid}/{n_total_modes} "
                f"({100.0 * n_invalid / max(n_total_modes, 1):.2f}%)")
            log.debug(
                f"  PPM invalid modes per {'q' if stars is None else 'wedge q'}: "
                f"min={int(n_invalid_q.min())} max={int(n_invalid_q.max())} "
                f"counts={np.array2string(n_invalid_q, max_line_width=100, threshold=64)}")

        if invalid_static and n_invalid:
            with timing.section("sigma.invalid_static"):
                want_coh = internal is None or internal.coulomb_hole
                # Stream W_static directly from host-staged Omega_q/B_q/valid_mask_q per 2D
                # sub-tile (<= 256 MiB strips, 2-strip double-buffered H2D, reusable staging
                # buffers, zero full (Q, mu, mu) GPU allocation).
                w_static_src = _InvalidStaticSubtileSource(
                    ppm.Omega_q,
                    ppm.B_q,
                    ppm.valid_mask_q if has_valid_mask else None,
                    n_invalid_q=n_invalid_q,
                    fallback_omega=fallback_val,
                    mesh_xy=mesh_xy,
                    disk_pole_store=_disk_pole_store,
                )
                try:
                    _unpatched_static = (
                        _compute_invalid_static_sigma is _ORIG_COMPUTE_INVALID_STATIC_SIGMA
                        and _invalid_static_coh_by_bracket is _ORIG_INVALID_STATIC_COH_BY_BRACKET
                    )
                    if not _unpatched_static:
                        from .production_report import log_stage_row
                        log_stage_row(
                            "layout",
                            f"invalid_static: host-stream ({n_invalid}/{n_total_modes} modes)",
                        )
                    sigma_sx_k, _, W_static_op = _invalid_static_kernels(
                        wfns, w_static_src, None, meta, mesh_xy, ppm.q_wedge, already_masked=True,
                    )
                    if _unpatched_static and hasattr(sigma_sx_k, "_host_batch") and plan.n_brackets > 1:
                        from .cohsex_sigma import _build_occ_kn
                        Gij_st = _build_occ_kn(meta, mesh_xy, occupation_state)
                        br_list = [(int(lo), int(hi)) for lo, hi in plan.bounds]
                        # Single 2D sub-tile sweep computes SX + every COH bracket on each W_bc once.
                        batch_out = sigma_sx_k._host_batch(
                            wfns, Gij_st, W_static_op,
                            include_sx=True, coh_brackets=br_list, sum_layout=None,
                            receipt_label="invalid_static",
                        )
                        sx = _mask_band_sigma_sharded(batch_out[0], wfns, mesh_xy)
                        coh_diags_l = []
                        coh_total = None
                        for raw_b in batch_out[1:]:
                            coh_b = _mask_band_sigma_sharded(raw_b, wfns, mesh_xy)
                            coh_diags_l.append(_band_sigma_diag_host(coh_b, wfns, mesh_xy))
                            if want_coh:
                                coh_total = coh_b if coh_total is None else (coh_total + coh_b)
                        coh_diags = np.stack(coh_diags_l, axis=0)
                        sigma_static_host = (sx + coh_total) if (want_coh and coh_total is not None) else sx
                        static_coh_at_counts = _diag_to_compat_cube(np.cumsum(coh_diags, axis=0))
                    elif plan.n_brackets > 1 and want_coh:
                        sx = _compute_invalid_static_sigma(
                            wfns, w_static_src, None, meta, mesh_xy,
                            occupation_state=occupation_state, q_wedge=ppm.q_wedge,
                            coulomb_hole=False, already_masked=True, sum_layout=None)
                        coh_out = _invalid_static_coh_by_bracket(
                            wfns, w_static_src, None, meta, mesh_xy,
                            plan.bounds, q_wedge=ppm.q_wedge, return_total=True,
                            already_masked=True, sum_layout=None)
                        if isinstance(coh_out, tuple):
                            coh_diags, coh_total = coh_out
                            sigma_static_host = sx + coh_total
                            static_coh_at_counts = _diag_to_compat_cube(np.cumsum(coh_diags, axis=0))
                        else:
                            sigma_static_host = sx
                            static_coh_at_counts = np.cumsum(coh_out, axis=0)
                    else:
                        sigma_static_host = _compute_invalid_static_sigma(
                            wfns, w_static_src, None, meta, mesh_xy,
                            occupation_state=occupation_state, q_wedge=ppm.q_wedge,
                            coulomb_hole=want_coh, already_masked=True, sum_layout=None)
                        if plan.n_brackets > 1:
                            static_coh_at_counts = np.cumsum(
                                _invalid_static_coh_by_bracket(
                                    wfns, w_static_src, None, meta, mesh_xy,
                                    plan.bounds, q_wedge=ppm.q_wedge,
                                    already_masked=True, sum_layout=None),
                                axis=0)
                    max_static_ry = float(jax.device_get(jnp.max(jnp.abs(sigma_static_host))))
                    log.debug(
                        "  PPM invalid modes -> static COHSEX (host-streamed 2D sub-tile): "
                        f"max|Sigma_static| = {max_static_ry * RYD_TO_EV:.4f} eV")
                finally:
                    w_static_src.release_staging()

        if _disk_pole_store is not None:
            import os as _os
            from .mpa.poles import DiskPoleSource

            with timing.section("sigma.mask_live_poles"):
                poles = DiskPoleSource.from_ppm_disk_store(
                    _disk_pole_store,
                    keep_invalid=bool(keep_invalid),
                    consume=bool(consume_ppm),
                    n_mu_logical=int(meta.n_rmu),
                    mesh_xy=mesh_xy,
                    q_wedge=ppm.q_wedge,
                    already_packed=already_packed,
                    active_mask=(mu_basis.active_mask if already_packed else None),
                    provenance=provenance_dict,
                )
            log.debug(
                f"  {ansatz_name} fit -> disk-backed one-pole source ({_os.path.basename(poles.path)}); "
                f"invalid policy={invalid_mode}"
            )
        else:
            # Mask live poles directly on CPU when all host-staged fields are QHostSpill
            # with matching shardings (zero GPU round-trip / zero PCIe); fall back to 1-q
            # GPU masking for HostSpill or mismatched shardings.
            has_odd = ppm.B_odd_q is not None
            _out_sharding = getattr(ppm.Omega_q, "sharding", None)
            if _out_sharding is None:
                _out_sharding = NamedSharding(mesh_xy, P(None, "x", "y"))
            _cpu_mask_qhost = (
                isinstance(ppm.Omega_q, _coll.QHostSpill)
                and isinstance(ppm.B_q, _coll.QHostSpill)
                and getattr(ppm.B_q, "sharding", None) == _out_sharding
                and (
                    not has_valid_mask
                    or (isinstance(ppm.valid_mask_q, _coll.QHostSpill)
                        and getattr(ppm.valid_mask_q, "sharding", None) == _out_sharding)
                )
                and (
                    not has_odd
                    or (isinstance(ppm.B_odd_q, _coll.QHostSpill)
                        and getattr(ppm.B_odd_q, "sharding", None) == _out_sharding)
                )
            )
            _cpu_mask_qdisk = (
                (not _cpu_mask_qhost)
                and _coll.is_disk_spill(ppm.Omega_q)
                and _coll.is_disk_spill(ppm.B_q)
                and getattr(ppm.B_q, "sharding", None) == _out_sharding
                and (
                    not has_valid_mask
                    or (_coll.is_disk_spill(ppm.valid_mask_q)
                        and getattr(ppm.valid_mask_q, "sharding", None) == _out_sharding)
                )
                and (
                    not has_odd
                    or (_coll.is_disk_spill(ppm.B_odd_q)
                        and getattr(ppm.B_odd_q, "sharding", None) == _out_sharding)
                )
            )
            _owned_live_spills: list = []

            def _resolve_live_pole_dst(src, dt, tag: str):
                can_reuse = (
                    consume_ppm
                    and _coll.is_q_spill(src)
                    and not isinstance(src, _coll.QDiskSpillRowView)
                    and getattr(src, "sharding", None) == _out_sharding
                )
                if can_reuse:
                    return src
                if _coll.is_disk_spill(src):
                    _sd = (
                        getattr(src, "_scratch_dir", None)
                        or getattr(src, "scratch_dir", None)
                        or getattr(meta, "tmp_dir", None)
                    )
                    dst = _coll.allocate_q_disk_spill(
                        src.shape, dt, _out_sharding, scratch_dir=_sd, tag=tag,
                    )
                else:
                    dst = _coll.allocate_q_host_spill(src.shape, dt, _out_sharding)
                _owned_live_spills.append(dst)
                return dst

            om_out_host = b_out_host = d_out_host = None
            try:
                om_out_host = _resolve_live_pole_dst(ppm.Omega_q, np.float64, "ppm_om_live")
                b_out_host = _resolve_live_pole_dst(ppm.B_q, np.complex128, "ppm_b_live")
                d_out_host = (
                    None if not has_odd
                    else _resolve_live_pole_dst(ppm.B_odd_q, np.complex128, "ppm_bodd_live")
                )
                with timing.section("sigma.mask_live_poles"):
                    if _cpu_mask_qhost:
                        _mask_live_poles_qhost_spills(
                            ppm.Omega_q,
                            ppm.B_q,
                            ppm.B_odd_q if has_odd else None,
                            ppm.valid_mask_q if has_valid_mask else None,
                            om_out_host,
                            b_out_host,
                            d_out_host,
                            keep_invalid=bool(keep_invalid),
                            consume_ppm=bool(consume_ppm),
                        )
                    elif _cpu_mask_qdisk and _coll.is_disk_spill(om_out_host) and _coll.is_disk_spill(b_out_host):
                        _mask_live_poles_qdisk_spills(
                            ppm.Omega_q,
                            ppm.B_q,
                            ppm.B_odd_q if has_odd else None,
                            ppm.valid_mask_q if has_valid_mask else None,
                            om_out_host,
                            b_out_host,
                            d_out_host,
                            keep_invalid=bool(keep_invalid),
                            consume_ppm=bool(consume_ppm),
                        )
                    else:
                        rep0 = NamedSharding(mesh_xy, P())
                        keep_inv_dev = _coll.device_put_process_local(np.bool_(keep_invalid), rep0)
                        for q in range(nq_h):
                            om_q = b_q = val_q = om_m = b_m = live_q = d_q = d_m = None
                            try:
                                om_q = _coll.slice_host_spill(ppm.Omega_q, q, q + 1)
                                b_q = _coll.slice_host_spill(ppm.B_q, q, q + 1)
                                val_q = (
                                    _coll.slice_host_spill(ppm.valid_mask_q, q, q + 1)
                                    if has_valid_mask else jnp.ones_like(om_q, dtype=bool)
                                )
                                if b_q.sharding != _out_sharding:
                                    b_q = _coll.device_put_process_local(b_q, _out_sharding)
                                if val_q.sharding != _out_sharding:
                                    val_q = _coll.device_put_process_local(val_q, _out_sharding)
                                if consume_ppm and has_valid_mask and _coll.is_q_spill(ppm.valid_mask_q):
                                    _coll.release_q_slice(ppm.valid_mask_q, q, q + 1)
                                om_m, b_m, live_q = _ppm_1q_mask_live_fields(om_q, b_q, val_q, keep_inv_dev)
                                if isinstance(val_q, jax.Array) and not val_q.is_deleted():
                                    val_q.delete()
                                val_q = None
                                _coll.write_q_host_slice(om_out_host, q, om_m, delete=True)
                                om_m = None
                                _coll.write_q_host_slice(b_out_host, q, b_m, delete=True)
                                b_m = None
                                if has_odd:
                                    d_q = _coll.slice_host_spill(ppm.B_odd_q, q, q + 1)
                                    if d_q.sharding != _out_sharding:
                                        d_q = _coll.device_put_process_local(d_q, _out_sharding)
                                    d_m = _ppm_1q_mask_odd_field(d_q, live_q)
                                    _coll.write_q_host_slice(d_out_host, q, d_m, delete=True)
                                    d_m = None
                                if isinstance(live_q, jax.Array) and not live_q.is_deleted():
                                    live_q.delete()
                                live_q = None
                            finally:
                                for _tmp in (om_q, b_q, val_q, om_m, b_m, live_q, d_q, d_m):
                                    if isinstance(_tmp, jax.Array) and not _tmp.is_deleted():
                                        _tmp.delete()
                        for _dst in (om_out_host, b_out_host, d_out_host):
                            if _dst is not None and _coll.is_disk_spill(_dst):
                                _dst.flush(agree=True)

                _owns_all_out = (
                    om_out_host is not ppm.Omega_q
                    and b_out_host is not ppm.B_q
                    and (d_out_host is None or d_out_host is not ppm.B_odd_q)
                )
                _owns_any_disk = any(_coll.is_disk_spill(sp) for sp in _owned_live_spills)
                poles = MemoryPoleSource(
                    om_out_host, b_out_host, d_out_host,
                    consume=bool(consume_ppm or _owns_all_out),
                    n_mu_logical=int(meta.n_rmu), mesh_xy=mesh_xy,
                    q_wedge=ppm.q_wedge, already_packed=already_packed,
                    active_mask=(mu_basis.active_mask if already_packed else None),
                    provenance=provenance_dict, host_staged=True,
                    owns_disk_spills=_owns_any_disk,
                )
            except BaseException:
                for _sp in _owned_live_spills:
                    _coll.release_host_spill(_sp)
                raise
            log.debug(
                f"  {ansatz_name} fit -> host-staged one-pole source (no store); "
                f"invalid policy={invalid_mode}")
        efermi_ry = float(jax.device_get(efermi_dev))
        E_cond_for_br, H_val_for_br = E_cond_dev, H_val_dev
        cond_mask_for_br, val_mask_for_br = cond_mask_dev, val_mask_dev
        efermi_for_pop = efermi_dev
        state = None
        valid_mask = None
    else:
        valid_mask = ppm.valid_mask_q
        if valid_mask is None:
            valid_mask = jnp.ones(ppm.Omega_q.shape, dtype=bool)
        from .ppm_accumulators import _run_priced
        with timing.section("sigma.state"):
            state = _run_priced(_sigma_state_program(bool(consume_ppm)),
                enk_for_state, occ_full, ppm.B_q, ppm.Omega_q, valid_mask,
                jnp.asarray(keep_invalid, dtype=bool), mesh=mesh_xy, label="Sigma state")

        n_total_modes, n_invalid = map(
            int, jax.device_get((state.n_total_modes, state.n_invalid)))
        if n_invalid:
            n_invalid_q = np.asarray(jax.device_get(
                jnp.sum(state.invalid_mask, axis=(1, 2), dtype=jnp.int64)))
            if stars is not None:
                # The census of the full-zone field: each wedge row counts once
                # per q of its star.
                n_total_q = np.asarray(jax.device_get(
                    jnp.sum(state.B_mask | state.invalid_mask, axis=(1, 2),
                            dtype=jnp.int64)))
                n_invalid = int(np.dot(n_invalid_q, stars))
                n_total_modes = int(np.dot(n_total_q, stars))
            log.info(
                f"  PPM invalid modes: {n_invalid}/{n_total_modes} "
                f"({100.0 * n_invalid / max(n_total_modes, 1):.2f}%)")
            log.debug(
                f"  PPM invalid modes per {'q' if stars is None else 'wedge q'}: "
                f"min={int(n_invalid_q.min())} max={int(n_invalid_q.max())} "
                f"counts={np.array2string(n_invalid_q, max_line_width=100, threshold=64)}")

        if invalid_static and n_invalid:
            want_coh = internal is None or internal.coulomb_hole
            if _compute_invalid_static_sigma is not _ORIG_COMPUTE_INVALID_STATIC_SIGMA:
                from .production_report import log_stage_row
                log_stage_row(
                    "layout",
                    f"invalid_static: resident ({n_invalid}/{n_total_modes} modes)",
                )
            if ppm.Wc0_q is not None:
                W_static_arr = _mask_invalid_wc0_program(bool(consume_ppm))(
                    ppm.Wc0_q, state.invalid_mask)
            else:
                W_static_arr = _reconstruct_invalid_wc0_from_b(
                    state.B_corr, state.invalid_mask, jnp.asarray(fallback_val, dtype=jnp.float64))
            green_cache = {}
            try:
                if plan.n_brackets > 1 and want_coh:
                    # Compute SX once and the disjoint bracket COHs once: sum brackets on
                    # device for sigma_static = sx + sum_b coh_b (1x COH instead of 4x!) and
                    # transfer only the (n_br, nk, nb_sig) band diagonals to host.
                    sx = _compute_invalid_static_sigma(
                        wfns, W_static_arr, state.invalid_mask, meta, mesh_xy,
                        occupation_state=occupation_state, q_wedge=ppm.q_wedge,
                        coulomb_hole=False, already_masked=True, green_cache=green_cache)
                    coh_out = _invalid_static_coh_by_bracket(
                        wfns, W_static_arr, state.invalid_mask, meta, mesh_xy,
                        plan.bounds, q_wedge=ppm.q_wedge, return_total=True,
                        already_masked=True, green_cache=green_cache)
                    if isinstance(coh_out, tuple):
                        coh_diags, coh_total = coh_out
                        sigma_static_host = sx + coh_total
                        static_coh_at_counts = _diag_to_compat_cube(np.cumsum(coh_diags, axis=0))
                    else:
                        sigma_static_host = sx
                        static_coh_at_counts = np.cumsum(coh_out, axis=0)
                else:
                    sigma_static_host = _compute_invalid_static_sigma(
                        wfns, W_static_arr, state.invalid_mask, meta, mesh_xy,
                        occupation_state=occupation_state, q_wedge=ppm.q_wedge,
                        coulomb_hole=want_coh, already_masked=True, green_cache=green_cache)
                    if plan.n_brackets > 1:
                        static_coh_at_counts = np.cumsum(
                            _invalid_static_coh_by_bracket(
                                wfns, W_static_arr, state.invalid_mask, meta, mesh_xy,
                                plan.bounds, q_wedge=ppm.q_wedge,
                                already_masked=True, green_cache=green_cache),
                            axis=0)
                max_static_ry = float(jax.device_get(jnp.max(jnp.abs(sigma_static_host))))
                log.debug(
                    "  PPM invalid modes -> static COHSEX: max|Sigma_static| = "
                    f"{max_static_ry * RYD_TO_EV:.4f} eV")
            finally:
                green_cache.clear()
                if isinstance(W_static_arr, jax.Array) and not W_static_arr.is_deleted():
                    W_static_arr.delete()
                del W_static_arr

        if consume_ppm:
            # All invalid-static/bracket readers have completed before Wc0 dies.
            for field in (ppm.Wc0_q, ppm.B_q, ppm.Omega_q, ppm.valid_mask_q):
                if field is not None and isinstance(field, jax.Array) and not field.is_deleted():
                    field.delete()
        Omega_p, B_p, B_odd_p = _run_priced(_ppm_store_fields_program(bool(consume_ppm)),
            state.Omega_abs, state.B_corr, state.B_mask, ppm.B_odd_q,
            mesh=mesh_xy, label="Sigma pole fields")
        if consume_ppm:
            for field in (ppm.B_q, ppm.B_odd_q, state.B_corr, state.Omega_abs,
                          state.B_mask, state.invalid_mask):
                if field is not None and isinstance(field, jax.Array) and not field.is_deleted():
                    field.delete()
        _map_opt = lambda fn, xs: tuple(None if a is None else fn(a) for a in xs)
        fields = (Omega_p, B_p, B_odd_p)
        # In memory, no store (owner 2026-09-23): transfer into singleton pole-axis carrier
        # without unpacking to canonical order (executor consumes packed order directly).
        pole_axis = _ppm_single_pole_program() if consume_ppm else (lambda a: a[None])
        Omega_p, B_p, B_odd_p = _map_opt(pole_axis, fields)
        del fields
        poles = MemoryPoleSource(
            Omega_p, B_p, B_odd_p,
            consume=consume_ppm, n_mu_logical=int(meta.n_rmu), mesh_xy=mesh_xy, q_wedge=ppm.q_wedge,
            already_packed=already_packed,
            active_mask=(mu_basis.active_mask if already_packed else None),
            provenance=provenance_dict)
        del Omega_p, B_p, B_odd_p
        log.debug(
            f"  {ansatz_name} fit -> in-memory one-pole source (no store); "
            f"invalid policy={invalid_mode}")
        efermi_ry = float(jax.device_get(state.efermi))
        E_cond_for_br, H_val_for_br = state.E_cond, state.H_val
        cond_mask_for_br, val_mask_for_br = state.cond_mask, state.val_mask
        efermi_for_pop = state.efermi

    # The windows are planned on the states' own energies (on the grid, on it).
    request = None if request_for is None else request_for(efermi_ry)
    omega_req = omega_grid_ry if request is None else request.frequencies_ry
    omega_eta_ry = omega_group = group_fixed = None
    if coarse_windows_ev:
        from .qp_support import stencil_eta_uniform, window_labels
        base_eta_ev = float(regularization_width_ry) * RYD_TO_EV
        omega_req_ev = np.asarray(omega_req, dtype=np.float64) * RYD_TO_EV
        eta_ev, omega_group = window_labels(omega_req_ev, coarse_windows_ev, base_eta_ev)
        if request is None and e_eval_ev is not None:
            e_rel_ev = np.asarray(e_eval_ev, dtype=np.float64) - efermi_ry * RYD_TO_EV
            covered = (e_rel_ev >= float(omega_req_ev[0])) & (e_rel_ev <= float(omega_req_ev[-1]))
            mixed = covered & ~stencil_eta_uniform(
                omega_req_ev, e_rel_ev, coarse_windows_ev, base_eta_ev)
            if mixed.any():
                from common.log import message as _log_msg
                log.warning(
                    f"  WARNING Sigma omega-grid Z stencil straddles a coarse/near eta jump "
                    f"for {int(np.count_nonzero(mixed))} state(s)",
                    extra=_log_msg(
                        "sigma_z_stencil_eta_jump",
                        found=("mixed-eta states", f"{int(np.count_nonzero(mixed))} state(s)"),
                    ),
                )
        omega_eta_ry = eta_ev / RYD_TO_EV
        group_fixed = tuple(bool(w[3]) for w in coarse_windows_ev)
    if populations is None:
        if nb_sig_log is not None and nb_sig_log < int(cond_mask_for_br.shape[1]):
            cond_mask_for_br = cond_mask_for_br.at[:, nb_sig_log:].set(False)
            val_mask_for_br = val_mask_for_br.at[:, nb_sig_log:].set(False)
        branches = branches_for_omega_grid(
            omega_req,
            E_cond=E_cond_for_br,
            H_val=H_val_for_br,
            cond_mask=cond_mask_for_br,
            val_mask=val_mask_for_br)
    else:
        int_mask = None if internal is None else internal.mask
        if nb_sig_log is not None and nb_sig_log < int(enk_full.shape[1]):
            log_keep = np.zeros(enk_full.shape, dtype=bool)
            log_keep[:, :nb_sig_log] = True
            int_mask = log_keep if int_mask is None else (np.asarray(int_mask, dtype=bool) & log_keep)
        branches = _population_branches(omega_req, enk_full, efermi_for_pop, populations,
                                        internal=int_mask,
                                        particle_weights=particle_weights)
    del state, valid_mask
    try:
        result = compute_sigma_c_mpa_omega_grid(
            wfns, poles, meta, mesh_xy,
            **_mpa_sweep_kwargs(
                sigma_cfg, mpa_cfg, screening_diagrams,
                efermi_ry=efermi_ry, request=request, omega_grid_ry=omega_grid_ry,
                branches=branches, fixed_quadrature_session=fixed_quadrature_session,
                keep_branches=keep_branches, print_fn=print_fn,
                regularization_width_ry=regularization_width_ry,
                omega_eta_ry=omega_eta_ry, omega_group=omega_group,
                group_fixed=group_fixed),
            band_brackets=plan.bounds, band_counts=plan.counts,
            analytic_line=False, odd_reference=False, consume_source=consume_ppm,
            _force_pole_slabs=_force_pole_slabs)
    finally:
        if (
            consume_ppm
            or getattr(poles, "disk_backed", False)
            or getattr(poles, "owns_disk_spills", False)
        ):
            # When consume_ppm=False on DiskPoleSource or MemoryPoleSource with owned
            # QDiskSpill buffers, release unlinks the owned scratch files here!
            poles.release()
    sigma_c_kij = result.sigma_c_kij
    if sigma_static_host is not None:
        sigma_c_kij = _add_static_ppm_term(
            sigma_c_kij, sigma_static_host, mesh_xy, result.band_axis)
    return SigmaOmegaResult(
        sigma_c_kij=sigma_c_kij,
        band_axis=result.band_axis,
        sigma_c_odd_kij=result.sigma_c_odd_kij,
        band_counts=result.band_counts,
        static_coh_at_counts=static_coh_at_counts,
        odd_even_residue_ratio=ppm.odd_even_residue_ratio,
        efermi_ry=efermi_ry,
        omega_ry=result.omega_ry,
        omega_ev=result.omega_ev,
        branches=result.branches)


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
    from .cohsex_sigma import build_Gij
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


def tangential_window_source(model: dict, meta, *, efermi_ry: float, linalg) -> dict:
    """The ``poles`` argument of :func:`window_sigma_c` for a scalar tangential model.

    ``model`` is the screening handle (``path``, ``identity``, ``digest``, ``K``) of
    ``gw.tangential_screening.screen_tangential_poles``; ``meta`` the bundle whose
    ``tangential_recipe`` and ``tangential_capacity`` built it (the Σ stage's
    eta gate and model validation read them); ``efermi_ry`` the omega frame of the
    run's tangential Σ stage (``efermi.resolve_sigma_efermi_ry``); ``linalg`` the
    deck's resolved dense layout (``gw_config.linalg_resolution(...).layout``),
    which places the W(τ) synthesis.
    """
    return dict(member="tangential", model=dict(model), meta=meta, efermi_ry=float(efermi_ry),
                linalg=linalg)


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
            keep_branches=keep_branches, print_fn=print_fn),
        linalg=source.get("linalg"))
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
        from .subtile_stream import nmu_to_mun_face
        psi_mun = nmu_to_mun_face(psi_nmu, mesh_xy, input_layout=wfns.layout)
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
            req = on_shell_request(e_eval_rel_ev=e_rel, e_dft_rel_ev=e_rel,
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
            res = compute_sigma_c_ppm_omega_grid(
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
            static_kernels=lambda wfns_t, meta_t: _invalid_static_kernels(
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
        sigma_sx, _, W_all = _invalid_static_kernels(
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
