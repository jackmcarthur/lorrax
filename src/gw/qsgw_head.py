"""Build charge and current head responses with typed wavefunction transport."""

from __future__ import annotations

from collections import OrderedDict
import dataclasses
from dataclasses import dataclass
from functools import lru_cache, partial
import hashlib
import itertools
import math
import threading
from typing import Callable
import weakref

import jax
from lxkit import ordered_psum
import jax.numpy as jnp
import os
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common import timing
from common.collectives import (device_put_process_local,
                                device_put_process_local_cached)
from distrib_la import mesh_key
from common.log import get_logger

log = get_logger(__name__)

from jax import shard_map
from gw.degen_average import TOL_DEGENERACY_RY


__all__ = [
    "DftVelocityHeadData",
    "HEAD_DENSE_MIN_CONDUCTION",
    "HeadSource",
    "InterbandCommutatorHeadData",
    "IterationHeadResponse",
    "IterationHeadSamples",
    "ParallelTransportHeadData",
    "QPVelocity",
    "StaticGaugeHallTransaction",
    "assemble_delta_head_manifold",
    "build_iteration_head_response",
    "build_dft_head_response",
    "compute_hybrid_head_velocity",
    "head_source",
    "hybrid_exchange_velocity",
    "read_head_sum_set",
    "covariant_link_derivative",
    "head_s_tensor_sharded",
    "head_wings_sharded",
    "raw_hall_pseudovector_sharded",
    "static_gauge_hall_transaction",
    "head_samples_from_s",
    "head_moment_m1",
    "head_quadrature_omegas",
    "head_quadrature_rule",
    "drude_memory_damping",
    "metal_head_summary",
    "interband_commutator_velocity",
    "finalize_iteration_head_rows",
    "finalize_iteration_head_samples",
    "iteration_head_sample_terms",
    "load_dft_velocity_head",
    "load_dft_dipole_head",
    "load_interband_commutator_head",
    "load_parallel_transport_head",
    "qp_velocity",
    "reduced_covector_to_cartesian",
    "rotate_velocity_active_to_qp",
    "rotate_velocity_to_qp",
    "report_trs_velocity_parity",
    "trs_velocity_parity_residual",
]

# The band-trace parity residual above which the assembled velocity is
# taken to have an INVERTED time-reversal parity rather than a gauge or
# window artefact.  Calibrated from the failure's own magnitude, not from
# a value that wants to pass: a flipped sign makes
# ``|v(−k) + conj(v(k))| = 2|v|``, i.e. residual 2.0 (the register
# measured exactly ``rel 2.000`` for the same class of error on
# ``dipole_cart``), while a straddled degenerate multiplet at the window
# edge perturbs a trace by the multiplet's own share of it.  1.0 —
# "strictly more than the entire signal" — is the only bar between the two
# that no gauge or truncation artefact can reach.  Anything above the
# ROUNDOFF floor and below this is warned, not refused, because no deck
# has yet measured that floor.
_TRS_VELOCITY_PARITY_BREAK = 1.0
_TRS_VELOCITY_PARITY_FLOOR = 1.0e-6


#: Bounded LRU cache for ``vcoul.minibz_coulomb_moment`` (avoids recomputing
#: 8,192 Fibonacci directions x 124 lattice shifts on every metallic head build).
_MINIBZ_MOMENT_CACHE_MAX = 64
_MINIBZ_MOMENT_CACHE: OrderedDict[tuple, np.ndarray] = OrderedDict()
_MINIBZ_MOMENT_LOCK = threading.Lock()
_MINIBZ_MOMENT_STATS = {"hits": 0, "misses": 0}


def minibz_moment_cache_info() -> dict[str, int]:
    """Return hit/miss/size counters for the cached mini-BZ Coulomb moment."""
    with _MINIBZ_MOMENT_LOCK:
        return {
            "hits": int(_MINIBZ_MOMENT_STATS["hits"]),
            "misses": int(_MINIBZ_MOMENT_STATS["misses"]),
            "currsize": len(_MINIBZ_MOMENT_CACHE),
            "maxsize": _MINIBZ_MOMENT_CACHE_MAX,
        }


def clear_minibz_moment_cache() -> None:
    """Clear the cached mini-BZ Coulomb moments and reset counters."""
    with _MINIBZ_MOMENT_LOCK:
        _MINIBZ_MOMENT_CACHE.clear()
        _MINIBZ_MOMENT_STATS["hits"] = 0
        _MINIBZ_MOMENT_STATS["misses"] = 0


def _cached_minibz_coulomb_moment(
    bvec_cart, kgrid, *, is_2d: bool = False, ndirections: int = 8192,
) -> np.ndarray:
    """Cached wrapper around :func:`vcoul.minibz_coulomb_moment`."""
    bvec = np.ascontiguousarray(np.asarray(bvec_cart, dtype=np.float64))
    grid = tuple(int(n) for n in np.ravel(kgrid))
    key = (grid, bvec.shape, bvec.tobytes(), bool(is_2d), int(ndirections))
    with _MINIBZ_MOMENT_LOCK:
        hit = _MINIBZ_MOMENT_CACHE.get(key)
        if hit is not None:
            _MINIBZ_MOMENT_CACHE.move_to_end(key)
            _MINIBZ_MOMENT_STATS["hits"] += 1
            return hit.copy()

    from ffi import _services
    _services.ensure_on_path()
    from vcoul import minibz_coulomb_moment

    moment = np.ascontiguousarray(
        minibz_coulomb_moment(
            bvec, grid, is_2d=bool(is_2d), ndirections=int(ndirections)),
        dtype=np.float64,
    )
    moment.setflags(write=False)
    with _MINIBZ_MOMENT_LOCK:
        _MINIBZ_MOMENT_CACHE[key] = moment
        _MINIBZ_MOMENT_CACHE.move_to_end(key)
        while len(_MINIBZ_MOMENT_CACHE) > _MINIBZ_MOMENT_CACHE_MAX:
            _MINIBZ_MOMENT_CACHE.popitem(last=False)
        _MINIBZ_MOMENT_STATS["misses"] += 1
    return moment.copy()


_SWAP_OBJ_TOKEN_SEQ = itertools.count(1)


class _WeakIdentity:
    """Identity-only weakref comparator (no recycled ``id()``, no array ``__eq__``, no pin)."""

    __slots__ = ("_ref",)

    def __init__(self, obj) -> None:
        self._ref = weakref.ref(obj)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, _WeakIdentity):
            return False
        a = self._ref()
        b = other._ref()
        if a is None or a is not b:
            return False
        if isinstance(a, jax.Array) and a.is_deleted():
            return False
        return True


def _live_identity_token(obj):
    """Return an ABA-safe identity token for ``obj`` without pinning GPU memory."""
    if obj is None:
        return None
    if isinstance(obj, jax.Array) and obj.is_deleted():
        return ("deleted", next(_SWAP_OBJ_TOKEN_SEQ))
    try:
        return _WeakIdentity(obj)
    except TypeError:
        return ("untracked", next(_SWAP_OBJ_TOKEN_SEQ))


def _static_swap_cache_key(
    wfns, fd_weight_kn, nb_logical: int, nspin: int, nspinor: int,
) -> tuple:
    """Authenticate a precomputed ``chi_FS - chi_FS^FD`` block against operands."""
    if (wfns.psi_mun is None and wfns.psi_nmu is None
            and getattr(wfns, "green_parent", None) is not None):
        face = wfns.green_parent
        plan_tok = _live_identity_token(getattr(face, "plan", None))
    else:
        face = wfns
        plan_tok = None
    fd_c = np.ascontiguousarray(np.asarray(fd_weight_kn, dtype=np.float64))
    return (
        _live_identity_token(face.psi_mun),
        _live_identity_token(face.psi_nmu),
        plan_tok,
        hashlib.sha256(fd_c.tobytes()).digest(),
        fd_c.shape,
        int(nb_logical),
        int(nspin),
        int(nspinor),
    )


# Factory results are keyed by the mesh identity and static shape facts.  The
# SC loop calls these functions from Python, so constructing an uncached jit
# in the iteration body would pay a compile for every iteration.
_KERNEL_CACHE: dict[tuple, Callable] = {}


# Bound the only frequency-by-band-pair temporary in the direct wing kernel.
# The full Y/Z outputs are much smaller (three Cartesian rows/columns), and a
# ring step visits every frequency block before circulating its band tile.
# 8 -> 2 (2026-09-21, TaAs 8x8x8 head OOM): the block's (block, nk, nb, nb)
# complex128 weight temporaries are the largest live values of the wing
# kernel once the contraction is bounded (14.4 GB each at block 8, nb 468,
# nk 512; a compiled temp region of 43.9 GiB at the TaAs tile).  Each
# frequency is independent, so the block is a pure memory/throughput dial
# with no effect on values.
_HEAD_WING_FREQUENCY_BLOCK = 2

# The face-layout wing kernel's per-step psi gather: each step gathers one
# block of every rank's mu tile with the rank's own band tile, a
# (nk, ns, block*sqrt(P), nb_full/sqrt(P)) buffer per endpoint, independent of
# how many centroids a rank owns (``head_wing_mu_block`` sizes it from the fixed
# tile; ``_head_wing_kernel_face``'s docstring has the residency algebra).
#: Narrowest block: below it the per-step gathers and GEMMs are latency-bound.
_HEAD_WING_MU_MIN = 16


def head_wing_mu_block(*, mu_local, nk, ns, nb_full, n_ends, room_bytes=None):
    """Centroids per face head-wing step, capped by ``TILE_BYTES`` and tight room.

    One step holds ``n_ends`` gathered endpoint blocks of
    ``16·nk·ns·block·nb_full`` bytes per rank alongside contraction temporaries
    (``~3–4×`` the gathered endpoints).  On normal budgets (``room >= 5 GiB``),
    this equals the fixed ``TILE_BYTES`` bound; under tight budgets (e.g.
    ``<= 3.2 GB``), it tightens to ``min(TILE_BYTES, max(1, int(0.20 * room)))``
    using process-agreed ``lxkit.memory.room(bucketed=False)`` so ``gw.head_dft``
    never blows past ``memory_per_device_gb``.
    """
    from lxkit import memory as _lx_mem
    from runtime.tiles import TILE_BYTES, tile_units

    n_units = int(mu_local)
    per_mu = 16.0 * int(nk) * int(ns) * int(nb_full) * int(n_ends)
    block = tile_units(per_mu, n_units, floor=_HEAD_WING_MU_MIN)
    agreed_room = _lx_mem.room_or_none(room_bytes, bucketed=False)
    if agreed_room is not None:
        if agreed_room <= 0:
            cap = 1
        else:
            cap = _lx_mem.room_cap_bytes(
                0.20, floor=1, ceil=int(TILE_BYTES), room_bytes=agreed_room,
            )
        if cap < int(TILE_BYTES):
            fit = int(cap // max(per_mu, 1.0))
            block = min(block, max(min(_HEAD_WING_MU_MIN, n_units), min(n_units, fit)))
    return block


def head_wing_k_block(
    *,
    nk: int,
    nbx: int,
    nby: int,
    freq_block: int = _HEAD_WING_FREQUENCY_BLOCK,
    n_vertex: int = 3,
    tile_bytes: int | None = None,
) -> int:
    """Outer k-point block size for :func:`_head_wing_kernel_face`.

    Bounds the simultaneous ``(tc, tb, tc2, tb2)`` weight-times-velocity
    temporaries (``4 * freq_block * n_vertex * 16 * k_block * nbx * nby`` bytes)
    within ``TILE_BYTES`` so high-nk (``Fe 20^3``) and high-nb (``MoS2 8x8``)
    runs never materialize multi-tens-of-GB intermediates.
    """
    from runtime.tiles import TILE_BYTES

    cap = int(TILE_BYTES) if tile_bytes is None else max(1, int(tile_bytes))
    per_k = max(
        1,
        4 * max(1, int(freq_block)) * max(1, int(n_vertex)) * 16 * max(1, int(nbx)) * max(1, int(nby)),
    )
    return max(1, min(max(1, int(nk)), cap // per_k))


def head_wing_block_plan(
    *,
    nk: int,
    nbx: int,
    nby: int,
    freq_block: int = _HEAD_WING_FREQUENCY_BLOCK,
    n_vertex: int = 3,
    tile_bytes: int | None = None,
) -> tuple[int, int, int, int]:
    """Return ``(freq_block_eff, k_block, bx_tile, by_tile)`` bounded by ``TILE_BYTES``.

    1. Dynamically steps ``freq_block`` down to ``1`` when even a single k-point
       at ``freq_block`` exceeds ``cap``.
    2. Sizes ``k_block = head_wing_k_block(..., freq_block=fb_eff)``.
    3. When even ``(freq_block=1, k_block=1)`` exceeds ``cap`` (giant ``N_b = 60k``),
       tiles ``(nbx, nby)`` into balanced ``(bx_tile, by_tile)`` blocks so the
       simultaneous ``(tc, tb, tc2, tb2)`` contraction temporaries stay inside ``cap``.
    """
    from runtime.tiles import TILE_BYTES

    cap = int(TILE_BYTES) if tile_bytes is None else max(1, int(tile_bytes))
    nbx_i, nby_i = max(1, int(nbx)), max(1, int(nby))
    nv_i = max(1, int(n_vertex))
    fb_req = max(1, int(freq_block))
    per_k_req = 4 * fb_req * nv_i * 16 * nbx_i * nby_i
    fb_eff = 1 if (fb_req > 1 and per_k_req > cap) else fb_req
    k_block = head_wing_k_block(
        nk=nk, nbx=nbx_i, nby=nby_i, freq_block=fb_eff, n_vertex=nv_i, tile_bytes=cap,
    )
    per_elem = 4 * fb_eff * nv_i * 16 * k_block
    max_cells = max(1, cap // max(1, per_elem))
    if nbx_i * nby_i <= max_cells:
        return fb_eff, k_block, nbx_i, nby_i
    if nbx_i <= nby_i:
        bx_t = min(nbx_i, max(1, math.isqrt(max_cells)))
        by_t = min(nby_i, max(1, max_cells // bx_t))
        bx_t = min(nbx_i, max(1, max_cells // by_t))
    else:
        by_t = min(nby_i, max(1, math.isqrt(max_cells)))
        bx_t = min(nbx_i, max(1, max_cells // by_t))
        by_t = min(nby_i, max(1, max_cells // bx_t))
    return fb_eff, k_block, bx_t, by_t
# Width three is the incumbent Rydberg velocity.  Width eight has the same
# energy-denominator contract: for a literal long-wave transition derivative
# D^(I,a) = d_q_a M^I|_0 it consumes P^(I,a) = -DeltaE * D^(I,a), flattened
# as (a,I)=(2,4).  It never consumes D itself.  Keeping that distinction at
# this shared boundary prevents a future producer from adding two spurious
# inverse powers of DeltaE.  The width-eight contraction is only the
# first-derivative/first-derivative piece of a generalized CT/TT response;
# second jets, response-weight derivatives and contact terms are assembled by
# the producer, not inferred here.
_HEAD_VERTEX_WIDTHS = (3, 8)


_STATIC_GAUGE_HALL_PRODUCER_ID = (
    "lorrax.static_gauge_hall/full_bz_uniform_gauge_v1")
_STATIC_GAUGE_HALL_TOKEN = object()


@dataclass(frozen=True)
class StaticGaugeHallTransaction:
    """Sealed Hall result from one complete uniform-gauge transaction.

    ``sigma_H`` is the three-component real Hall pseudovector consumed by
    the static response producer.  The fingerprint is copied from the same
    uniform-gauge sweep that supplied ``Gamma_raw``.  A current-only sweep
    authenticates the Hall operator without claiming contact or transfer-jet
    closure; those terms remain an explicit capability decision downstream.

    The large ``Gamma_raw`` band matrix remains sharded over both processor
    axes and is not retained here.  The only replicated product is the
    three-component Hall vector.
    """

    sigma_H: jax.Array
    hamiltonian_config_operator_fingerprint: str
    wfn_fingerprint: str
    band_start: int
    band_stop: int
    nk_tot: int
    producer_id: str
    _producer_token: object
    #: The velocity-operator stamps the artifact loader authenticated
    #: (:func:`file_io.static_gauge_head.hall_operator_stamps`, sorted
    #: items); empty on the producer's in-memory result, which no consumer
    #: accepts.
    operator_stamps: tuple = ()

    def __post_init__(self) -> None:
        if self._producer_token is not _STATIC_GAUGE_HALL_TOKEN:
            raise TypeError(
                "StaticGaugeHallTransaction is issued only by "
                "static_gauge_hall_transaction")
        fingerprint = str(
            self.hamiltonian_config_operator_fingerprint).strip()
        if (not fingerprint.startswith("sha256:") or len(fingerprint) != 71
                or any(c not in "0123456789abcdef" for c in fingerprint[7:])):
            raise ValueError(
                "StaticGaugeHallTransaction has an invalid operator hash")
        wfn_sha = str(self.wfn_fingerprint).strip()
        if (len(wfn_sha) != 64
                or any(c not in "0123456789abcdef" for c in wfn_sha)):
            raise ValueError("StaticGaugeHallTransaction has an invalid WFN hash")
        if (int(self.band_start) != 0 or int(self.band_stop) <= 0
                or int(self.nk_tot) <= 0):
            raise ValueError(
                "StaticGaugeHallTransaction requires bands [0,stop) and "
                "nk_tot>0")
        if self.producer_id != _STATIC_GAUGE_HALL_PRODUCER_ID:
            raise ValueError(
                "StaticGaugeHallTransaction has an unknown producer")
        if (tuple(self.sigma_H.shape) != (3,)
                or np.dtype(self.sigma_H.dtype) != np.dtype(np.float64)):
            raise ValueError(
                "StaticGaugeHallTransaction sigma_H must be float64[3]")


@lru_cache(maxsize=32)
def _pad_head_v_program(pad_r: int, pad_c: int, out_sh=None):
    """Cached 4D velocity-manifold zero-pad (eliminates eager ``jnp.pad`` micro-JITs)."""
    pr, pc = int(pad_r), int(pad_c)

    def _pad_head_v(arr):
        return jnp.pad(arr, ((0, 0), (0, 0), (0, pr), (0, pc)))

    return jax.jit(_pad_head_v) if out_sh is None else jax.jit(_pad_head_v, out_shardings=out_sh)


@lru_cache(maxsize=32)
def _pad_head_table_program(pad_c: int, out_sh=None):
    """Cached 2D band-table zero-pad (eliminates eager ``jnp.pad`` micro-JITs)."""
    pc = int(pad_c)

    def _pad_head_table(arr):
        return jnp.pad(arr, ((0, 0), (0, pc)))

    return jax.jit(_pad_head_table) if out_sh is None else jax.jit(_pad_head_table, out_shardings=out_sh)


@lru_cache(maxsize=1)
def _zeros_like_head_table_program():
    """Cached zero table matching input array (avoids eager ``jit_broadcast_in_dim``)."""
    def _zeros_like_head_table(arr):
        return jnp.zeros_like(arr)

    return jax.jit(_zeros_like_head_table)


def _pad_head_band_manifold(v, e, f, surface, *, mesh: Mesh, width: int | None = None,
                            place_tables: bool = False,
                            pad_v_to_width: bool = True):
    """Zero-pad a logical head manifold to ``width`` (or mesh-divisible carrier) and place ``v``.

    Supports both square ``(n_v, nk, nb, nb)`` and rectangular ``(n_v, nk, nr, nb)``
    with ``nr < nb``: rectangular inputs pad axis 2 only to a ``px``-divisible row
    carrier (never expanding rows to ``width``) while columns and 1-D band tables
    pad to ``width`` (or, when ``pad_v_to_width=False``, ``v`` stays at its own
    minimal ``(px, py)``-aligned carrier and only ``e, f, surface`` pad to ``width``).
    """
    nr, nc = int(v.shape[-2]), int(v.shape[-1])
    if nr > nc:
        raise ValueError(
            f"_pad_head_band_manifold: velocity rows {nr} exceed columns {nc}")
    from runtime.padding import padded_axis
    if width is None:
        width = padded_axis(
            nc, mesh, name="QSGW head band carrier",
            specs=((P(None, None, "x", None), 2),
                   (P(None, None, None, "y"), 3))).carrier
    elif int(width) < nc:
        raise ValueError(f"_pad_head_band_manifold: width={width} < v extent {nc}")
    if pad_v_to_width:
        pad_c = int(width) - nc
        if nr == nc:
            pad_r = pad_c
        else:
            ax_x, _ = _mesh_xy(mesh)
            px = int(mesh.shape[ax_x])
            nr_carrier = padded_axis(nr, px, name="QSGW head row carrier").carrier
            pad_r = int(nr_carrier) - nr
    else:
        ax_x, ax_y = _mesh_xy(mesh)
        px, py = int(mesh.shape[ax_x]), int(mesh.shape[ax_y])
        nr_carrier = padded_axis(nr, px, name="QSGW head row carrier").carrier
        nc_carrier = padded_axis(nc, py, name="QSGW head col carrier").carrier
        pad_r = int(nr_carrier) - nr
        pad_c = int(nc_carrier) - nc
    v_sh = NamedSharding(mesh, P(None, None, "x", "y"))
    if pad_r or pad_c:
        if isinstance(v, np.ndarray):
            v = np.pad(v, ((0, 0), (0, 0), (0, pad_r), (0, pad_c)))
            v = device_put_process_local(v, v_sh)
        elif getattr(getattr(v, "sharding", None), "mesh", None) == mesh:
            v = _pad_head_v_program(pad_r, pad_c, v_sh)(v)
        else:
            v = device_put_process_local(_pad_head_v_program(pad_r, pad_c)(v), v_sh)
    else:
        v = device_put_process_local(v, v_sh)
    rep = NamedSharding(mesh, P(None, None))
    padded_tables = []
    for a in (e, f, surface):
        pad_t = int(width) - int(a.shape[-1])
        if pad_t > 0:
            if isinstance(a, np.ndarray):
                a = np.pad(a, ((0, 0), (0, pad_t)))
            elif place_tables and getattr(getattr(a, "sharding", None), "mesh", None) == mesh:
                a = _pad_head_table_program(pad_t, rep)(a)
            else:
                a = _pad_head_table_program(pad_t)(a)
        if place_tables:
            a = device_put_process_local(a, rep)
        padded_tables.append(a)
    e, f, surface = padded_tables
    return v, e, f, surface


def _host_or_device(a):
    """``np`` for a host table, else ``jnp``: a host (k, band) table stays on the host.

    A kernel places a host operand without a program, while a single-device
    copy beside a sharded operand costs a reshard program per shape.  Only a
    host-born array qualifies: a mesh-sharded one stays on the devices.
    """
    return np if isinstance(a, np.ndarray) else jnp


@dataclass(frozen=True)
class ParallelTransportHeadData:
    """Validated, device-resident inputs held across the SC loop."""

    forward_links: jax.Array
    forward_neighbors: np.ndarray
    velocity_dft_cart: jax.Array
    nb_logical: int
    reciprocal_lattice_cart: np.ndarray
    validation: dict[str, float]
    #: ``(n_source, 3, nb_logical)`` link-overlap singular values, descending
    #: along the last axis, host-resident (small: O(nk*nb) real numbers).
    #: Read but NOT consulted by this loader itself -- the D3(a) preflight
    #: in ``sc_iteration.load_head_velocity_source`` reads it from here to
    #: refuse a window edge that cuts a hybridized manifold.  See
    #: ``file_io.parallel_transport.load_link_singular_values``.
    singular_values: np.ndarray
    #: ``(3, nk, nb_storage, nb_storage)`` position operator of the collapsed
    #: (one-point, vacuum) k axes, zero on stencil axes; ``None`` when the k
    #: grid has no collapsed axis.  The connection along a collapsed axis
    #: (``common.parallel_transport.link_stencil_orders``).
    collapsed_position: object = None
    #: Outer band set of ``forward_links`` (and of ``singular_values`` and
    #: ``collapsed_position``), at least ``nb_logical``.  The covariant
    #: derivative of DeltaH runs there and is restricted to the head's
    #: ``nb_logical`` bands; ``velocity_dft_cart`` is the head block.
    #: 0 means the head's own set.
    nb_links: int = 0
    #: ``p`` alone (head block, DFT basis) when the artifact carries it:
    #: the p / V_NL split of the per-map head block (velocity_term_shares).
    velocity_kinetic_cart: object = None
    #: Why the links cannot serve ``D_k DeltaH`` on any map (stencil or
    #: window-hybridization gate); the links are then dropped and every map
    #: runs ``U^dagger v_DFT U`` (:func:`qp_velocity`).  None: served.
    link_unserved: str | None = None


@dataclass(frozen=True)
class DftVelocityHeadData:
    """The same head inputs minus the finite links.

    ``sc_head_update = dft_velocity`` runs the metallic head chain on the
    exact DFT p-matrix velocity written by
    ``get_dipole_mtxels --parallel-transport`` and NOTHING else from that
    artifact: no links, so no covariant ``DΔH`` correction to the
    velocity, so no dependence on the link/rotation stage.  The velocity is
    still rotated into the current QP basis every iteration by the same
    ``U`` the head carry threads — the approximation is confined to the
    ΔH-induced *change* of the velocity operator, which this mode drops.

    ``forward_links`` is a field, pinned at ``None``, so that every
    consumer can ask one object the same question and branch on the answer
    instead of on the mode string.

    This is the configuration every accepted sodium head number was
    produced in (claims 0180/0181/0189).  The covariant upgrade is parked
    on claim 0183.
    """

    velocity_dft_cart: jax.Array
    nb_logical: int
    reciprocal_lattice_cart: np.ndarray
    forward_links: None = None
    forward_neighbors: None = None
    validation: None = None
    #: Set when ``sc_head_update = parallel_transport`` runs on this velocity
    #: because the artifact's links are incomplete: the reason its Sigma
    #: term is zero on every map (:func:`qp_velocity`).
    link_unserved: str | None = None


def head_storage_extent(mesh: Mesh, nb_head: int) -> int:
    """The head's band carrier: ``nb_head`` padded for ``P(..., 'x', 'y')``.

    The SC map's band ladder (energies, occupations, U) has this carrier,
    so every head operator is stored at it.  The link artifact's carrier
    (``common.parallel_transport.band_storage_extent``, the whole mesh
    product) can be wider: 13 bands are 16 there and 14 here at P4.
    """
    from runtime.padding import padded_axis
    return padded_axis(
        int(nb_head), mesh, name="head band carrier",
        specs=((P(None, None, "x", None), 2),
               (P(None, None, None, "y"), 3))).carrier


def head_band_block(operator, nb_head: int, *, mesh: Mesh, nb_outer: int):
    """The head block ``[..., :nb_head, :nb_head]`` of an outer-set band matrix.

    ``operator`` is ``(..., S_o, S_o)`` at ``P(..., 'x', 'y')`` on the outer
    band set; the result is ``(..., S_h, S_h)`` at the same spec, with
    ``S_h = head_storage_extent(mesh, nb_head)`` and the rows and columns
    past ``nb_head`` exactly zero (the head's padding).  Identity when the
    two sets and their carriers agree.
    """
    storage = head_storage_extent(mesh, int(nb_head))
    if int(nb_outer) == int(nb_head) and int(operator.shape[-1]) == storage:
        return operator
    lead = (None,) * (operator.ndim - 2)
    key = ("head_band_block", mesh_key(mesh), int(nb_head), tuple(operator.shape))
    kernel = _KERNEL_CACHE.get(key)
    if kernel is None:
        nb_h = int(nb_head)

        def block(x):
            keep = jnp.arange(storage) < nb_h
            return jnp.where(keep[:, None] & keep[None, :],
                             x[..., :storage, :storage],
                             jnp.zeros((), x.dtype))
        kernel = jax.jit(block, out_shardings=NamedSharding(
            mesh, P(*lead, "x", "y")))
        _KERNEL_CACHE[key] = kernel
    return kernel(operator)


def _ascii_stamp(io, path: str, name: str) -> str:
    """Read the byte-valued int32 provenance stamp through SlabIO."""
    raw = np.asarray(io.read_small(name, dtype=np.int32), dtype=np.int32)
    if raw.ndim != 1 or np.any(raw < 0) or np.any(raw > 255):
        raise ValueError(
            f"{path}: {name} is not a 1-D byte-valued stamp dataset; "
            "regenerate with get_dipole_mtxels")
    try:
        return bytes(raw.astype(np.uint8).tolist()).decode("ascii")
    except (UnicodeDecodeError, ValueError) as exc:
        raise ValueError(
            f"{path}: {name} is not an ASCII SHA-256 stamp; regenerate with "
            "get_dipole_mtxels"
        ) from exc


def parallel_transport_link_state(path: str, *, mesh: Mesh):
    """``(links_complete, singular_values)`` of a link artifact, read cheaply.

    Complete means ``connection_complete`` and ``velocity_validation_complete``
    are both 1 (a velocity-only or interrupted artifact is not).
    ``singular_values`` is ``load_link_singular_values`` on the artifact's
    outer band set, or None when the links are incomplete.  Nothing
    O(nk*nb^2) is read.
    """
    from file_io.onebody import detect_slab_group
    from file_io.parallel_transport import load_link_singular_values
    from file_io.slab_io import SlabIO

    pt_group = detect_slab_group(path, "parallel_transport", mesh=mesh)
    with SlabIO(path, mode="r", mesh=mesh, group=pt_group) as io:
        flags = [int(io.read_small(name, dtype=np.int64)) for name in (
            "connection_complete", "velocity_validation_complete")]
        if flags != [1, 1]:
            return False, None
        nb_outer = int(io.read_small("band_stop", dtype=np.int64))
        return True, load_link_singular_values(io, nb_logical=nb_outer)


def _validate_head_artifact_provenance(
    io,
    path: str,
    *,
    wfn,
    meta,
    config=None,
    caller: str,
    require_links: bool = False,
    strict_vnl_gate: bool = False,
) -> tuple[dict[str, int], np.ndarray, np.ndarray]:
    """Validate common provenance stamps inside an already-open ``SlabIO`` handle.

    Unifies schema version, band manifold, head representation
    (``effective_nspinor``, ``bispinor``), ``kgrid``, ``reciprocal_lattice_cart``,
    ``wfn_fingerprint_utf8``, ``vnl_included``, and DFT+U
    ``HUBBARD_PROVENANCE_ATTR`` validation across all three head loaders so they
    cannot drift and no loader opens the HDF5 file twice.
    """
    from common.four_current_model import resolve_four_current_representation
    from common.parallel_transport import wfn_fingerprint_collective
    from file_io.parallel_transport import (
        HUBBARD_PROVENANCE_ATTR,
        SCHEMA_VERSION,
    )

    int_names = [
        "schema_version",
        "band_start",
        "band_stop",
        "effective_nspinor",
        "bispinor",
    ]
    if require_links:
        int_names.extend((
            "connection_complete",
            "velocity_validation_complete",
            "velocity_validation_passed",
        ))
    ints = {name: int(io.read_small(name, dtype=np.int64)) for name in int_names}
    kgrid = np.asarray(io.read_small("kgrid", dtype=np.int32), dtype=np.int32)
    reciprocal = np.asarray(
        io.read_small("reciprocal_lattice_cart", dtype=np.float64),
        dtype=np.float64,
    )
    fingerprint = _ascii_stamp(io, path, "wfn_fingerprint_utf8")
    vnl_detail = ""
    try:
        vnl_included = int(io.read_small("vnl_included", dtype=np.int32))
    except (KeyError, RuntimeError, OSError, ValueError) as exc:
        vnl_included = None
        vnl_detail = f"{type(exc).__name__}: {exc}"
    if strict_vnl_gate and vnl_included != 1:
        got = (
            "no vnl_included stamp (" + vnl_detail + ")"
            if vnl_included is None
            else f"vnl_included = {vnl_included}"
        )
        raise ValueError(
            "GATE sc_head_interband_commutator_velocity_operator: "
            f"{path}: {got}.\n"
            "  want: the full DFT velocity v = p + i[V_NL, r] (+ SOC), "
            "stamped vnl_included = 1\n"
            "  fix:  regenerate with get_dipole_mtxels "
            "--parallel-transport-out <file> --parallel-transport-velocity-only "
            "(without --skip-vnl)\n"
            "  why:  r_ml = -i v_ml/(E_m - E_l) holds only for the velocity of "
            "the Hamiltonian whose energies divide it; p alone is off by the "
            "nonlocal commutator\n"
            "  doc:  docs/self_consistency.md, 'Interband-commutator head'"
        )
    hubbard_got = hubbard_want = None
    if config is not None:
        hubbard_want = expected_hubbard_stamp(
            config,
            wfn=wfn,
            fallback_dir=os.path.dirname(os.path.abspath(path)),
            caller=caller,
        )
        try:
            hubbard_got = _ascii_stamp(io, path, HUBBARD_PROVENANCE_ATTR)
        except Exception:  # absent: pre-V_U artifact
            hubbard_got = "none"

    expected_nb = int(meta.b_id_4_user)
    expected_kgrid = np.asarray(wfn.kgrid, dtype=np.int32)
    expected_reciprocal = np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat)
    refusals = []
    if ints["schema_version"] != int(SCHEMA_VERSION):
        refusals.append(
            f"schema_version={ints['schema_version']}, "
            f"expected {int(SCHEMA_VERSION)} (schema 5 stores the one "
            "velocity i[H, r] and links on the point-group-closed shell "
            "of common.parallel_transport.link_stencil; fix: rerun the "
            "dipole step, get_dipole_mtxels, to regenerate the artifact)"
        )
    if require_links:
        if ints["connection_complete"] != 1:
            refusals.append("connection_complete is not 1")
        if ints["velocity_validation_complete"] != 1:
            refusals.append(
                "mandatory finite-link DFT head validation is not complete"
            )
    if ints["band_start"] != 0 or ints["band_stop"] < expected_nb:
        refusals.append(
            f"band manifold [{ints['band_start']},{ints['band_stop']}) "
            f"does not contain the head manifold [0,{expected_nb})"
        )
    elif require_links:
        try:
            judged = int(io.read_small("velocity_validation_band_stop", dtype=np.int64))
        except (KeyError, RuntimeError, OSError, ValueError):
            judged = ints["band_stop"]
        if judged < expected_nb:
            refusals.append(
                f"the velocity gate judged bands [0,{judged}) only; the head "
                f"needs [0,{expected_nb}) (regenerate with this deck)"
            )
    head_bispinor = resolve_four_current_representation(
        int(meta.nspinor) == 4, None
    ).scalar_head_bispinor
    head_nspinor = 4 if head_bispinor else int(meta.nspinor_wfnfile)
    if ints["effective_nspinor"] != head_nspinor:
        refusals.append(
            f"effective_nspinor={ints['effective_nspinor']} != current "
            f"head {head_nspinor}"
        )
    if bool(ints["bispinor"]) != bool(head_bispinor):
        refusals.append(
            "bispinor convention differs from current run (a bispinor "
            "run's head takes the two-spinor links since 2026-11-11)"
        )
    if vnl_included != 1:
        got_vnl = (
            f"missing ({vnl_detail})" if vnl_included is None else f"{vnl_included}"
        )
        refusals.append(
            f"vnl_included={got_vnl} != 1 (full DFT velocity v = p + i[V_NL, r] "
            "is required; regenerate without --skip-vnl)"
        )
    if not np.array_equal(kgrid, expected_kgrid):
        refusals.append(f"kgrid={tuple(kgrid)} != current {tuple(expected_kgrid)}")
    if not np.allclose(reciprocal, expected_reciprocal, rtol=0.0, atol=1.0e-13):
        refusals.append("Cartesian reciprocal lattice differs from the current WFN")
    if fingerprint != wfn_fingerprint_collective(wfn, mesh=getattr(io, "mesh", None)):
        refusals.append(
            "WFN fingerprint differs (parallel-transport data are stale "
            "or were generated from another DFT solution)"
        )
    if hubbard_want is not None and hubbard_got != hubbard_want:
        refusals.append(
            "DFT+U stamp differs (i[r,V_U] present/absent or different "
            f"U/J/B/occupations): artifact={hubbard_got!r} deck={hubbard_want!r}"
        )
    if refusals:
        kind = "QSGW parallel-transport head" if require_links else "DFT velocity stage"
        raise ValueError(f"{path}: refusing {kind}:\n  - " + "\n  - ".join(refusals))
    return ints, kgrid, reciprocal


def _check_trs_velocity_parity(
    velocity,
    *,
    path: str,
    sym,
    expected_nb: int,
    expected_kgrid,
    require_sym: bool,
) -> None:
    """Measure and enforce time-reversal odd parity on loaded ``v^DFT``."""
    if sym is None:
        if require_sym:
            raise ValueError(
                "GATE qsgw_head_needs_measured_trs: load_parallel_transport_"
                "head requires SymMaps.trs_allowed; no symmetry object supplied."
            )
        return
    if not hasattr(sym, "trs_allowed"):
        raise ValueError(
            "GATE qsgw_head_needs_measured_trs: head velocity loader "
            "requires SymMaps.trs_allowed; the supplied symmetry "
            "object has no verdict."
        )
    trs_measured = bool(sym.trs_allowed)
    if trs_measured:
        report_trs_velocity_parity(
            f"{path}: v^DFT",
            trs_velocity_parity_residual(
                velocity[..., :expected_nb, :expected_nb],
                kgrid=tuple(int(n) for n in expected_kgrid),
                trs_measured=trs_measured,
            ),
            trs_measured=trs_measured,
        )
    else:
        log.info(
            f"  sanity[{path}: v^DFT]: the measured spin density says TIME "
            f"REVERSAL IS BROKEN, so v(-k) = -conj(v(k)) is not an identity "
            f"here; the parity diagnostic is not computed."
        )


def load_parallel_transport_head(
    path: str,
    *,
    mesh: Mesh,
    sym,
    wfn,
    meta,
    config=None,
) -> ParallelTransportHeadData:
    """Load and validate the preprocessing artifact without mixed ownership.

    Every cheap provenance/refusal is checked before either O(nk*nb^2)
    dataset is read.  The stored links are manifold-dependent, so a
    strict subset or superset is rejected rather than sliced.

    One handle, one library, one open.
    """
    from file_io.parallel_transport import (
        COLLAPSED_POSITION_DATASET,
        VELOCITY_DFT_DATASET,
        VELOCITY_KINETIC_DATASET,
        load_full_bz_links,
        load_link_singular_values,
        load_parallel_transport_tensor,
        stored_link_steps,
    )
    from file_io.slab_io import SlabIO
    from common.parallel_transport import (
        band_storage_extent, collapsed_axes, link_stencil,
        link_stencil_orders)

    validation_names = (
        "atol",
        "rtol",
        "max_abs",
        "max_rel",
        "max_abs_diagonal",
        "max_abs_offdiagonal",
        "transition_relative_l2",
        "transition_overlap_real",
        "transition_overlap_imag",
        "head_response_relative_frobenius",
        "head_response_trace_ratio",
    )
    expected_nb = int(meta.b_id_4_user)
    expected_kgrid = np.asarray(wfn.kgrid, dtype=np.int32)
    expected_reciprocal = np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat)
    from file_io.onebody import detect_slab_group
    pt_group = detect_slab_group(path, "parallel_transport", mesh=mesh)
    with SlabIO(path, mode="r", mesh=mesh, group=pt_group) as io:
        ints, _kgrid, reciprocal = _validate_head_artifact_provenance(
            io,
            path,
            wfn=wfn,
            meta=meta,
            config=config,
            caller="sc_head_update = parallel_transport",
            require_links=True,
        )
        validation = {
            key: float(io.read_small(f"velocity_validation_{key}",
                                     dtype=np.float64))
            for key in validation_names
        }
        try:
            validation["link_relative_error"] = float(io.read_small(
                "velocity_validation_head_set_relative_l2", dtype=np.float64))
        except (KeyError, RuntimeError, OSError, ValueError):
            validation["link_relative_error"] = validation[
                "transition_relative_l2"]

        nb_outer = int(ints["band_stop"])
        nb_storage = head_storage_extent(mesh, expected_nb)
        outer_storage = band_storage_extent(mesh, nb_outer)
        stored_steps = stored_link_steps(io)
        want_steps = link_stencil(
            tuple(int(n) for n in expected_kgrid), expected_reciprocal).steps
        if not np.array_equal(stored_steps, want_steps):
            raise ValueError(
                f"GATE pt_link_stencil: {path}: stored link steps "
                f"{stored_steps.tolist()} != link_stencil "
                f"{want_steps.tolist()}; regenerate the artifact with "
                "get_dipole_mtxels")
        forward_neighbors = np.asarray(io.read_slab(
            "full_forward_neighbors",
            shape=(int(meta.nk_tot), int(want_steps.shape[0])),
            partition_spec=P(None, None), as_numpy=True), dtype=np.int64)
        links = load_full_bz_links(
            io, mesh=mesh, nk=int(meta.nk_tot), nb_storage=outer_storage,
            nb_logical=nb_outer,
        )
        velocity = head_band_block(load_parallel_transport_tensor(
            io, VELOCITY_DFT_DATASET, mesh=mesh, nk=int(meta.nk_tot),
            nb_storage=outer_storage,
        ), expected_nb, mesh=mesh, nb_outer=nb_outer)
        try:
            velocity_kinetic = head_band_block(load_parallel_transport_tensor(
                io, VELOCITY_KINETIC_DATASET, mesh=mesh, nk=int(meta.nk_tot),
                nb_storage=outer_storage,
            ), expected_nb, mesh=mesh, nb_outer=nb_outer)
        except (KeyError, RuntimeError, OSError, ValueError):
            velocity_kinetic = None       # an artifact that predates it
        singular_values = load_link_singular_values(io, nb_logical=nb_outer)
        collapsed_position = None
        if collapsed_axes(expected_kgrid):
            try:
                stored_orders = np.asarray(io.read_small(
                    "link_stencil_orders", dtype=np.int32)).reshape(3)
            except (KeyError, RuntimeError, OSError, ValueError) as exc:
                raise ValueError(
                    f"GATE pt_collapsed_axis_artifact: {path}: the k grid "
                    f"{tuple(int(n) for n in expected_kgrid)} has a collapsed "
                    "axis but link_stencil_orders could not be read "
                    f"({type(exc).__name__}: {exc}).  An artifact that "
                    "predates the collapsed-axis position operator has no "
                    "such stamp; regenerate it with get_dipole_mtxels "
                    "--parallel-transport-out") from exc
            want_orders = link_stencil_orders(expected_kgrid)
            if tuple(int(o) for o in stored_orders) != tuple(want_orders):
                raise ValueError(
                    f"GATE pt_collapsed_axis_artifact: {path}: stored "
                    f"link_stencil_orders "
                    f"{tuple(int(o) for o in stored_orders)} != "
                    f"{want_orders} for kgrid "
                    f"{tuple(int(n) for n in expected_kgrid)}")
            collapsed_position = load_parallel_transport_tensor(
                io, COLLAPSED_POSITION_DATASET, mesh=mesh,
                nk=int(meta.nk_tot), nb_storage=outer_storage)

    expected_prefix = (3, int(meta.nk_tot))
    nd = int(forward_neighbors.shape[1])
    if (
        tuple(links.shape[:2]) != (nd, int(meta.nk_tot))
        or tuple(velocity.shape) != expected_prefix + (nb_storage, nb_storage)
        or links.shape[-2] != links.shape[-1]
        or int(links.shape[-1]) < nb_outer
    ):
        raise ValueError(
            f"{path}: large PT dataset shapes are inconsistent: "
            f"links={links.shape}, v={velocity.shape}, neighbors="
            f"{forward_neighbors.shape}, expected prefix "
            f"{expected_prefix} and at least {expected_nb} bands."
        )
    _check_trs_velocity_parity(
        velocity,
        path=path,
        sym=sym,
        expected_nb=expected_nb,
        expected_kgrid=expected_kgrid,
        require_sym=True,
    )
    return ParallelTransportHeadData(
        forward_links=links,
        forward_neighbors=forward_neighbors,
        velocity_dft_cart=velocity,
        nb_logical=expected_nb,
        reciprocal_lattice_cart=reciprocal,
        validation=validation,
        singular_values=singular_values,
        collapsed_position=collapsed_position,
        nb_links=nb_outer,
        velocity_kinetic_cart=velocity_kinetic,
    )


def load_dft_velocity_head(
    path: str,
    *,
    mesh: Mesh,
    wfn,
    meta,
    config=None,
    sym=None,
) -> DftVelocityHeadData:
    """Load the completed exact-DFT velocity stage, and only that stage.

    ``sc_head_update = dft_velocity`` takes this route; it shares the unified
    provenance validator (:func:`_validate_head_artifact_provenance`) and
    TRS parity check (:func:`_check_trs_velocity_parity`) with the PT loader.
    """
    from common.parallel_transport import band_storage_extent
    from file_io.parallel_transport import (
        VELOCITY_DFT_DATASET,
        load_parallel_transport_tensor,
    )
    from file_io.onebody import detect_slab_group
    from file_io.slab_io import SlabIO

    nb = int(meta.b_id_4_user)
    pt_group = detect_slab_group(path, "parallel_transport", mesh=mesh)
    with SlabIO(path, mode="r", mesh=mesh, group=pt_group) as io:
        ints, _kgrid, reciprocal = _validate_head_artifact_provenance(
            io,
            path,
            wfn=wfn,
            meta=meta,
            config=config,
            caller="sc_head_update = dft_velocity",
            require_links=False,
        )
        band_stop = int(ints["band_stop"])
        outer_storage = band_storage_extent(mesh, band_stop)
        velocity = head_band_block(load_parallel_transport_tensor(
            io, VELOCITY_DFT_DATASET, mesh=mesh, nk=int(meta.nk_tot),
            nb_storage=outer_storage,
        ), nb, mesh=mesh, nb_outer=band_stop)
    eff_sym = sym if sym is not None else (wfn.symmetry() if hasattr(wfn, "symmetry") else None)
    _check_trs_velocity_parity(
        velocity,
        path=path,
        sym=eff_sym,
        expected_nb=nb,
        expected_kgrid=np.asarray(wfn.kgrid, dtype=np.int32),
        require_sym=False,
    )
    return DftVelocityHeadData(
        velocity_dft_cart=velocity,
        nb_logical=nb,
        reciprocal_lattice_cart=reciprocal,
    )


def _explicit_dipole_or_onebody_path(config) -> str | None:
    """Return explicit ``dipole_file`` (if set) or ``onebody_file`` from ``config.paths``."""
    paths = getattr(config, "paths", None)
    for attr in ("dipole_file", "onebody_file"):
        raw = str(getattr(paths, attr, "") or "").strip()
        if raw:
            return raw
    return None


def load_dft_dipole_head(input_dir, *, mesh: Mesh, wfn, meta, config):
    """Use the authenticated charge dipole for a direct-only metallic head."""
    from file_io.onebody import resolve_onebody_path

    if int(meta.b_id_0) != 0:
        raise ValueError("metal direct head requires a band manifold starting at 0")
    nb = int(meta.b_id_4_chi_user)
    dipole_path, _ = resolve_onebody_path(
        input_dir, _explicit_dipole_or_onebody_path(config),
        component="dipole", legacy_name="dipole.h5", mesh=mesh,
    )
    return DftVelocityHeadData(
        velocity_dft_cart=read_authenticated_dipole_velocity(
            dipole_path, wfn=wfn, meta=meta,
            config=config, mesh=mesh, require_square=True),
        nb_logical=nb,
        reciprocal_lattice_cart=np.asarray(wfn.bvec) * float(wfn.blat),
    )


def _mesh_xy(mesh: Mesh) -> tuple[str, str]:
    names = tuple(str(a) for a in mesh.axis_names)
    if names != ("x", "y"):
        raise ValueError(
            "QSGW parallel-transport head requires the production ('x','y') "
            f"band mesh, got axes {names!r}."
        )
    return names[0], names[1]


def reduced_covector_to_cartesian(covector_reduced, bvec_cart):
    """Convert a reduced-k covector using LORRAX's row-vector B convention.

    ``k_cart = kappa @ B`` because WFN reciprocal vectors are rows.  Thus
    ``D_cart[j] = sum_i (B^-1)[j,i] D_kappa[i]``.  This is the row-basis
    spelling of the conventional ``B_column^-T`` rule.
    """
    B = np.asarray(bvec_cart, dtype=np.float64)
    if B.shape != (3, 3) or abs(float(np.linalg.det(B))) < 1.0e-14:
        raise ValueError(
            f"bvec_cart must be a nonsingular (3,3) matrix, got {B.shape}."
        )
    A = jnp.asarray(covector_reduced)
    if A.ndim < 1 or int(A.shape[0]) != 3:
        raise ValueError(
            "reduced covector must have a leading Cartesian-component "
            f"axis of extent 3, got {A.shape}."
        )
    return jnp.einsum("ij,j...->i...", np.linalg.inv(B), A, optimize=True)


@jax.jit
def _link_correction_ratio_kernel(correction, velocity_dft, occupations_slice):
    """Fused link-error norm ratio on the head velocity set (1 compile total)."""
    from file_io.parallel_transport import head_velocity_set
    head_set = head_velocity_set(occupations_slice)[None]
    num = jnp.sum(jnp.where(head_set, jnp.abs(correction) ** 2, 0.0))
    den = jnp.maximum(jnp.sum(jnp.where(head_set, jnp.abs(velocity_dft) ** 2, 0.0)), 1.0e-60)
    return jnp.sqrt(num / den)


def link_correction_bound(correction, velocity_dft, occupations_kn, *,
                          link_error: float) -> tuple[float, float, float]:
    r"""Measure the link error on what the head uses: ``D_k DeltaH``.

    The head's velocity is ``v_DFT + D_k DeltaH``; ``v_DFT`` is exact and
    only the correction goes through the finite links.  The artifact's
    reconstruction of ``v_DFT`` from ``D_k H_DFT`` measures the links'
    relative error ``link_error`` on the elements the head reads
    (``file_io.parallel_transport.head_velocity_set``: transitions and the
    Fermi-surface diagonal), so the head's error is bounded by

        ``bound = link_error * |D_k DeltaH| / |v_DFT|``

    with both norms on that set (this map's occupations).  Returns
    ``(link_error, ratio, bound)``: every map logs it in its head block as
    information.  It is a k-convergence measure and gates nothing (owner
    2026-09-30: a large link error means the k grid is underconverged).  A
    DFT-start map 0 has ``DeltaH = 0`` and a zero bound.
    """
    nb = int(velocity_dft.shape[-1])
    occ_np = np.ascontiguousarray(
        np.asarray(jax.device_get(occupations_kn)
                   if isinstance(occupations_kn, jax.Array) else occupations_kn,
                   dtype=np.float64)[:, :nb])
    sh = getattr(velocity_dft, "sharding", None)
    if isinstance(sh, NamedSharding):
        occ_dev = device_put_process_local(occ_np, NamedSharding(sh.mesh, P()))
    else:
        occ_dev = occ_np
    ratio = float(jax.device_get(
        _link_correction_ratio_kernel(correction, velocity_dft, occ_dev)))
    bound = float(link_error) * ratio
    return float(link_error), ratio, bound


@lru_cache(maxsize=4)
def _velocity_share_proj_kernel(is_metal: bool):
    """Single fused projection kernel shared by total + every velocity term."""
    if is_metal:
        @jax.jit
        def _proj(v_qp, x, w):
            v = jnp.diagonal(v_qp, axis1=-2, axis2=-1)
            xd = jnp.diagonal(x, axis1=-2, axis2=-1)
            return jnp.sum(w[None] * jnp.real(jnp.conj(v) * xd), axis=(1, 2))
        return _proj

    @jax.jit
    def _proj(v_qp, x, w):
        return jnp.sum(w[None] * jnp.real(jnp.conj(v_qp) * x), axis=(1, 2, 3))
    return _proj


def velocity_term_shares(v_qp, pieces, *, nb_logical, surface_weight_kn=None,
                         energies_kn=None, occupations_kn=None):
    r"""Each velocity term's share of the head, per Cartesian axis.

    ``v_qp = sum_X X`` (QP basis); the share of term ``X`` is
    ``sum w Re(conj(v) X) / sum w |v|^2``, so the shares add to 1.  Metals
    (``surface_weight_kn``): the Fermi-surface weights on the diagonal, i.e.
    the share of the Drude weight ``omega_p^2``.  Insulators: interband
    pairs with ``w = |f_m - f_n| / |E_m - E_n|^3``, the share of the static
    q->0 head ``S_aa(0)``.  Returns ``(names, shares[n_terms, 3])``.
    """
    nb = int(v_qp.shape[-1])
    keep = np.arange(nb) < int(nb_logical)
    is_metal = surface_weight_kn is not None
    if is_metal:
        s_np = np.asarray(
            jax.device_get(surface_weight_kn)
            if isinstance(surface_weight_kn, jax.Array) else surface_weight_kn,
            dtype=np.float64)[:, :nb]
        w_np = np.ascontiguousarray(s_np * keep[None, :], dtype=np.float64)
    else:
        e_np = np.asarray(
            jax.device_get(energies_kn)
            if isinstance(energies_kn, jax.Array) else energies_kn,
            dtype=np.float64)[:, :nb]
        f_np = np.asarray(
            jax.device_get(occupations_kn)
            if isinstance(occupations_kn, jax.Array) else occupations_kn,
            dtype=np.float64)[:, :nb]
        dE = np.abs(e_np[:, :, None] - e_np[:, None, :])
        df = np.abs(f_np[:, :, None] - f_np[:, None, :])
        live = (dE > 1.0e-6) & (df > 1.0e-10) & keep[:, None] & keep[None, :]
        w_np = np.ascontiguousarray(
            np.where(live, df / np.where(live, dE, 1.0) ** 3, 0.0),
            dtype=np.float64)
    sh = getattr(v_qp, "sharding", None)
    w_dev = (device_put_process_local(w_np, NamedSharding(sh.mesh, P()))
             if isinstance(sh, NamedSharding) else w_np)
    proj = _velocity_share_proj_kernel(is_metal)
    total = np.asarray(jax.device_get(proj(v_qp, v_qp, w_dev)), dtype=np.float64)
    parts = [np.asarray(jax.device_get(proj(v_qp, x, w_dev)), dtype=np.float64)
             for _, x in pieces]
    shares = np.stack(parts) / np.maximum(total, 1.0e-300)[None]
    return tuple(name for name, _ in pieces), np.asarray(shares, dtype=np.float64)


def covariant_link_derivative(
    delta_h_dft,
    forward_links,
    forward_neighbors,
    *,
    mesh: Mesh,
    kgrid,
    bvec_cart,
    collapsed_position=None,
):
    """Return the direct finite-link covariant derivative of ``Delta H``.

    Neighbouring operators are transported into the central DFT basis before
    the stencil is applied on the point-group-closed link shell
    (``common.parallel_transport.link_stencil`` owns the steps, weights and
    orders); a collapsed axis takes ``-i[Z_a, Delta H]`` with the stored
    position operator ``collapsed_position``.  This is one gauge-covariant
    discrete object; no separately differentiated Hamiltonian and
    connection commutator have to cancel on a finite grid.
    """
    from common.parallel_transport import (
        link_covariant_derivative,
        link_stencil,
        make_distributed_band_matmul,
    )

    delta = jnp.asarray(delta_h_dft, dtype=jnp.complex128)
    links = jnp.asarray(forward_links, dtype=jnp.complex128)
    grid = tuple(int(n) for n in kgrid)
    reduced = link_covariant_derivative(
        delta,
        links,
        np.asarray(forward_neighbors, dtype=np.int64),
        link_stencil(grid, bvec_cart),
        band_matmul=make_distributed_band_matmul(mesh, n_batch_axes=1),
        collapsed_position=collapsed_position,
    )
    return reduced_covector_to_cartesian(reduced, bvec_cart)


def _active_rotation_kernel(mesh: Mesh, nb_active: int) -> Callable:
    key = ("active_velocity_rotation", mesh_key(mesh), int(nb_active))
    hit = _KERNEL_CACHE.get(key)
    if hit is not None:
        return hit
    from common.parallel_transport import make_distributed_band_matmul

    multiply = make_distributed_band_matmul(mesh, n_batch_axes=2)
    na = int(nb_active)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    sharded_change = (px == py and px > 1 and na % px == 0)
    change_sharding = NamedSharding(mesh, P(None, None, "x", "y"))

    @jax.jit
    def _kernel(v, U):
        change = U - jnp.eye(na, dtype=U.dtype)[None]
        change = jnp.broadcast_to(change[None], (3,) + change.shape)
        if sharded_change:
            change = jax.lax.with_sharding_constraint(change, change_sharding)
        right = multiply(v[:, :, :, :na], change)
        tmp = v.at[:, :, :, :na].add(right)
        if sharded_change:
            from common.collectives import transpose_xy
            change_h = jax.lax.with_sharding_constraint(
                jnp.conj(transpose_xy(change, mesh)), change_sharding)
        else:
            change_h = jnp.swapaxes(jnp.conj(change), -1, -2)
        left = multiply(change_h, tmp[:, :, :na, :])
        return tmp.at[:, :, :na, :].add(left)

    _KERNEL_CACHE[key] = _kernel
    return _kernel


def _rotation_kernel(mesh: Mesh) -> Callable:
    key = ("velocity_rotation", mesh_key(mesh))
    hit = _KERNEL_CACHE.get(key)
    if hit is not None:
        return hit
    ax_x, ax_y = _mesh_xy(mesh)
    p_side = int(mesh.shape[ax_x])
    if p_side != int(mesh.shape[ax_y]):
        raise ValueError(
            "_rotation_kernel requires a square mesh, got "
            f"{p_side}x{int(mesh.shape[ax_y])}")
    from common.collectives import to_transpose_partner

    skew_a = [(x * p_side + y, x * p_side + ((y - x) % p_side))
              for x in range(p_side) for y in range(p_side)]
    skew_b = [(x * p_side + y, ((x - y) % p_side) * p_side + y)
              for x in range(p_side) for y in range(p_side)]
    shift_m1 = [(i, (i - 1) % p_side) for i in range(p_side)]

    def _cannon_matmul(a_loc, b_loc):
        if p_side == 1:
            return jnp.matmul(a_loc, b_loc)
        a0 = jax.lax.ppermute(a_loc, (ax_x, ax_y), skew_a)
        b0 = jax.lax.ppermute(b_loc, (ax_x, ax_y), skew_b)
        acc0 = jnp.zeros(
            a_loc.shape[:-1] + (b_loc.shape[-1],),
            dtype=jnp.result_type(a_loc, b_loc),
        )

        def _step(carry, _):
            acc, a_cur, b_cur = carry
            acc = acc + jnp.matmul(a_cur, b_cur)
            a_next = jax.lax.ppermute(a_cur, ax_y, shift_m1)
            b_next = jax.lax.ppermute(b_cur, ax_x, shift_m1)
            return (acc, a_next, b_next), None

        (acc, _, _), _ = jax.lax.scan(_step, (acc0, a0, b0), None, length=p_side)
        return acc

    def _local(velocity_cart, U):
        # 2-D Cannon ring contraction: zero all_gather, O(nb^2 / P) memory per rank.
        u_h = jnp.swapaxes(jnp.conj(to_transpose_partner(U, p_side)), -1, -2)

        def _one_comp(_carry, v_comp):
            tmp = _cannon_matmul(v_comp, U)
            return None, _cannon_matmul(u_h, tmp)

        _, rotated = jax.lax.scan(_one_comp, None, velocity_cart)
        return rotated

    _kernel = jax.jit(
        shard_map(
            _local,
            mesh=mesh,
            in_specs=(P(None, None, "x", "y"), P(None, "x", "y")),
            out_specs=P(None, None, "x", "y"),
            check_vma=False,
        )
    )
    _KERNEL_CACHE[key] = _kernel
    return _kernel


def _moveaxis_01_kernel(mesh: Mesh) -> Callable:
    key = ("moveaxis_01", mesh_key(mesh))
    hit = _KERNEL_CACHE.get(key)
    if hit is not None:
        return hit

    @partial(jax.jit, out_shardings=NamedSharding(mesh, P(None, None, "x", "y")))
    def _kernel(v):
        return jnp.moveaxis(v, 0, 1)

    _KERNEL_CACHE[key] = _kernel
    return _kernel


def _slice_head_row_kernel(mesh: Mesh) -> Callable:
    key = ("slice_head_row", mesh_key(mesh))
    hit = _KERNEL_CACHE.get(key)
    if hit is not None:
        return hit
    rep = NamedSharding(mesh, P())

    @partial(jax.jit, out_shardings=(rep, rep, rep))
    def _kernel(y, z, s, idx):
        return (
            jax.lax.dynamic_index_in_dim(y, idx, axis=0, keepdims=False),
            jax.lax.dynamic_index_in_dim(z, idx, axis=0, keepdims=False),
            jax.lax.dynamic_index_in_dim(s, idx, axis=0, keepdims=False),
        )

    _KERNEL_CACHE[key] = _kernel
    return _kernel


def rotate_velocity_to_qp(velocity_cart, U_dft_to_qp, *, mesh: Mesh):
    """Return ``U^dagger v_i U`` for all Cartesian components in one jit."""
    return _rotation_kernel(mesh)(velocity_cart, U_dft_to_qp)


def rotate_velocity_active_to_qp(velocity_cart, U_active, *, mesh: Mesh):
    """Apply blockdiag(U_active,I)^H v blockdiag(U_active,I).

    Work scales as O(nb_head * nb_active^2), and no dense full-manifold
    unitary is constructed.
    """
    na = int(U_active.shape[-1])
    if U_active.shape[-2] != na:
        raise ValueError("U_active must be square on its band axes")
    return _active_rotation_kernel(mesh, na)(velocity_cart, U_active)


# ---------------------------------------------------------------------------
# sc_head_update = interband_commutator: the QSGW head velocity without links
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class InterbandCommutatorHeadData:
    r"""Head inputs of ``sc_head_update = interband_commutator``.

    The exact DFT velocity stage of the ``get_dipole_mtxels
    --parallel-transport-out`` artifact (the same read as
    :class:`DftVelocityHeadData`), authenticated to carry the nonlocal
    commutator.  Each map adds :func:`interband_commutator_velocity` to it.
    No links are read, so no k axis needs a stencil.  ``forward_links`` is
    pinned at ``None`` so the shared head builder takes its no-link path.
    """

    velocity_dft_cart: jax.Array
    nb_logical: int
    reciprocal_lattice_cart: np.ndarray
    #: ``(3, nk, nb_s, nb_s)`` reduced position operator ``Z_a = <m|b_a.r|n>``
    #: of the collapsed (one-point) k axes, zero elsewhere; ``None`` on a
    #: grid with no collapsed axis.  Along such an axis the head uses it
    #: exactly (``-i[Z_a, DeltaH]``) instead of the cross-gap commutator.
    collapsed_position: object = None
    collapsed_axes: tuple = ()
    forward_links: None = None
    forward_neighbors: None = None
    validation: None = None


def load_interband_commutator_head(
    path: str, *, mesh: Mesh, wfn, meta, config, sym=None,
) -> InterbandCommutatorHeadData:
    """Load the DFT velocity stage in one ``SlabIO`` open and refuse a velocity without V_NL.

    ``W = v/(E_m - E_l)`` is the interband position operator only when
    ``v = i[H, r]`` for the SAME ``H`` whose energies divide it, so the
    velocity must carry ``i[V_NL, r]`` (``vnl_included = 1``).  Shares the
    unified provenance validator and TRS parity check with the other loaders.
    """
    from common.parallel_transport import band_storage_extent, collapsed_axes
    from file_io.parallel_transport import (
        COLLAPSED_POSITION_DATASET,
        VELOCITY_DFT_DATASET,
        load_parallel_transport_tensor,
    )
    from file_io.onebody import detect_slab_group
    from file_io.slab_io import SlabIO

    axes = tuple(int(a) for a in collapsed_axes(wfn.kgrid)) if wfn is not None else ()
    nb_head = int(meta.b_id_4_user)
    position = None
    pt_group = detect_slab_group(path, "parallel_transport", mesh=mesh)
    with SlabIO(path, mode="r", mesh=mesh, group=pt_group) as io:
        ints, _kgrid, reciprocal = _validate_head_artifact_provenance(
            io,
            path,
            wfn=wfn,
            meta=meta,
            config=config,
            caller="sc_head_update = interband_commutator",
            require_links=False,
            strict_vnl_gate=True,
        )
        nb_outer = max(nb_head, int(ints["band_stop"]))
        outer_storage = band_storage_extent(mesh, nb_outer)
        if axes:
            try:
                position = head_band_block(load_parallel_transport_tensor(
                    io, COLLAPSED_POSITION_DATASET, mesh=mesh,
                    nk=int(meta.nk_tot), nb_storage=outer_storage),
                    nb_head, mesh=mesh, nb_outer=nb_outer)
            except (KeyError, RuntimeError, OSError, ValueError) as exc:
                raise ValueError(
                    f"GATE pt_collapsed_axis_artifact: {path}: the k grid "
                    f"{tuple(int(n) for n in wfn.kgrid)} has a collapsed axis "
                    f"but {COLLAPSED_POSITION_DATASET} could not be read "
                    f"({type(exc).__name__}: {exc}); regenerate with "
                    "get_dipole_mtxels --parallel-transport-out "
                    "--parallel-transport-velocity-only") from exc
        velocity = head_band_block(load_parallel_transport_tensor(
            io, VELOCITY_DFT_DATASET, mesh=mesh, nk=int(meta.nk_tot),
            nb_storage=outer_storage,
        ), nb_head, mesh=mesh, nb_outer=nb_outer)
    eff_sym = sym if sym is not None else (wfn.symmetry() if hasattr(wfn, "symmetry") else None)
    _check_trs_velocity_parity(
        velocity,
        path=path,
        sym=eff_sym,
        expected_nb=nb_head,
        expected_kgrid=np.asarray(wfn.kgrid, dtype=np.int32),
        require_sym=False,
    )
    return InterbandCommutatorHeadData(
        velocity_dft_cart=velocity,
        nb_logical=nb_head,
        reciprocal_lattice_cart=reciprocal,
        collapsed_position=position,
        collapsed_axes=axes,
    )


def load_interband_commutator_dipole_head(
    input_dir, *, mesh: Mesh, wfn, meta, config, sym=None,
) -> InterbandCommutatorHeadData:
    """Load square V_NL-authenticated DFT velocity from ``onebody.h5:/dipole`` / ``dipole.h5``
    for ``sc_head_update = interband_commutator`` when no parallel-transport artifact exists.

    Only valid on 3D k-grids with no collapsed (single-point) axes (collapsed axes require
    ``collapsed_position`` from ``onebody.h5:/parallel_transport``).
    """
    from common.parallel_transport import collapsed_axes
    from file_io.commit_state import agreed_path_exists
    from file_io.onebody import resolve_onebody_path

    axes = tuple(int(a) for a in collapsed_axes(wfn.kgrid)) if wfn is not None else ()
    if axes:
        raise ValueError(
            "GATE pt_collapsed_axis_artifact: sc_head_update = interband_commutator on a "
            f"k-grid {tuple(int(n) for n in wfn.kgrid)} with collapsed axis {axes} requires "
            "onebody.h5:/parallel_transport (for collapsed_position).\n"
            "  fix: run with `restart = \"do_preprocessing\"` (or `lorrax onebody -i lorrax.in`)"
        )
    if int(meta.b_id_0) != 0:
        raise ValueError(
            "sc_head_update = interband_commutator requires a band manifold starting at 0"
        )
    dipole_path, _ = resolve_onebody_path(
        input_dir, _explicit_dipole_or_onebody_path(config),
        component="dipole", legacy_name="dipole.h5", mesh=mesh,
    )
    if not agreed_path_exists(dipole_path, is_file=True, mesh=mesh):
        raise ValueError(
            "GATE interband_commutator_artifact_missing: sc_head_update = interband_commutator "
            "found neither parallel_transport nor a square dipole velocity artifact.\n"
            f"  got:  no parallel_transport.h5 / onebody.h5:/parallel_transport and no {dipole_path!r}\n"
            "  want: square V_NL velocity in onebody.h5 (or parallel_transport.h5 / square dipole.h5)\n"
            "  fix:  run with `restart = \"do_preprocessing\"` (or `lorrax onebody -i lorrax.in`)"
        )
    dip_meta: dict = {}
    try:
        velocity = read_authenticated_dipole_velocity(
            dipole_path, wfn=wfn, meta=meta, config=config, mesh=mesh,
            require_square=True, meta_out=dip_meta,
        )
    except ValueError as exc:
        raise ValueError(
            "GATE interband_commutator_artifact_missing: sc_head_update = interband_commutator "
            f"needs a square V_NL velocity (onebody.h5:/parallel_transport or square dipole), "
            f"but {dipole_path!r} could not supply one ({exc}).\n"
            "  fix: run with `restart = \"do_preprocessing\"` (or regenerate onebody.h5 for QSGW)"
        ) from exc
    if int(dip_meta.get("vnl_included", 0) or 0) != 1:
        raise ValueError(
            "GATE interband_commutator_requires_vnl: sc_head_update = interband_commutator "
            f"requires vnl_included = 1 in {dipole_path!r} (got {dip_meta.get('vnl_included')!r}).\n"
            "  fix: regenerate onebody.h5 with UPF pseudopotentials (`restart = \"do_preprocessing\"`)"
        )
    nb_head = int(meta.b_id_4_user)
    nb_chi = int(meta.b_id_4_chi_user)
    if nb_head < nb_chi:
        velocity = head_band_block(velocity, nb_head, mesh=mesh, nb_outer=nb_chi)
    eff_sym = sym if sym is not None else (wfn.symmetry() if hasattr(wfn, "symmetry") else None)
    _check_trs_velocity_parity(
        velocity,
        path=dipole_path,
        sym=eff_sym,
        expected_nb=nb_head,
        expected_kgrid=np.asarray(wfn.kgrid, dtype=np.int32),
        require_sym=False,
    )
    return InterbandCommutatorHeadData(
        velocity_dft_cart=velocity,
        nb_logical=nb_head,
        reciprocal_lattice_cart=np.asarray(wfn.bvec) * float(wfn.blat),
        collapsed_position=None,
        collapsed_axes=(),
    )


def _interband_commutator_kernel(
    mesh: Mesh, *, nb_logical: int, nb_active: int, n_occ: int,
) -> Callable:
    from common.parallel_transport import make_distributed_band_matmul
    from gw.degen_average import TOL_DEGENERACY_RY

    key = ("interband_commutator", mesh_key(mesh), int(nb_logical),
           int(nb_active), int(n_occ))
    hit = _KERNEL_CACHE.get(key)
    if hit is not None:
        return hit
    _mesh_xy(mesh)
    multiply = make_distributed_band_matmul(mesh, n_batch_axes=2)
    out_sharding = NamedSharding(mesh, P(None, None, "x", "y"))
    tile_sharding = NamedSharding(mesh, P(None, "x", "y"))
    na, nbl, nv = int(nb_active), int(nb_logical), int(n_occ)
    tol = float(TOL_DEGENERACY_RY)

    @jax.jit
    def _kernel(v, delta_active, tail_diagonal, e_dft, mix_w, mix_z, z_pos):
        nbs = int(v.shape[-1])
        band = jnp.arange(nbs)
        live = band < nbl
        de = jax.lax.with_sharding_constraint(
            e_dft[:, :, None] - e_dft[:, None, :], tile_sharding)
        # Cross-gap pairs only: valence-conduction and conduction-valence.
        occupied = band < nv
        pair = (live[:, None] & live[None, :]
                & (occupied[:, None] != occupied[None, :]))
        keep = pair[None] & (jnp.abs(de) > tol)
        W = jnp.where(keep[None], v / jnp.where(keep, de, 1.0)[None],
                      jnp.zeros((), dtype=v.dtype))
        # Collapsed reduced axes take the exact position operator:
        # W_red = B W_cart, W_red[a] = i Z_a there, W_cart = B^-1 W_red.
        W = (jnp.einsum("ij,j...->i...", mix_w, W)
             + jnp.einsum("ij,j...->i...", mix_z, 1j * z_pos))
        W = jax.lax.with_sharding_constraint(W, out_sharding)
        # [DeltaH, W] with DeltaH = active block (+) diagonal tail.
        t = jnp.where(band[None, :] >= na, tail_diagonal, 0.0)
        C = (t[None, :, :, None] - t[None, :, None, :]) * W
        A = jnp.broadcast_to(delta_active[None], (3,) + delta_active.shape)
        C = C.at[:, :, :na, :].add(multiply(A, W[:, :, :na, :]))
        C = C.at[:, :, :, :na].add(-multiply(W[:, :, :, :na], A))
        C = jax.lax.with_sharding_constraint(C, out_sharding)
        vc = (band[:, None] < nv) & (band[None, :] >= nv) & live[None, :]
        vc = vc[None, None]
        num = jnp.sum(jnp.where(vc, jnp.abs(C) ** 2, 0.0), axis=(1, 2, 3))
        den = jnp.sum(jnp.where(vc, jnp.abs(v) ** 2, 0.0), axis=(1, 2, 3))
        excluded = jnp.sum(pair[None] & ~keep)
        min_kept = jnp.min(jnp.where(keep, jnp.abs(de), jnp.inf))
        return (jax.lax.with_sharding_constraint(v + C, out_sharding),
                (num, den, excluded, min_kept))

    _KERNEL_CACHE[key] = _kernel
    return _kernel


def interband_commutator_velocity(
    velocity_dft_cart,
    delta_h_active,
    tail_diagonal,
    energies_dft_kn_ry,
    *,
    nb_logical: int,
    n_occ: int,
    mesh: Mesh,
    collapsed_position=None,
    collapsed_axes=(),
    reciprocal_lattice_cart=None,
):
    r"""QSGW head velocity ``v + [DeltaH, W]`` in the DFT basis, no links.

    ``W_vc = v_vc/(E_v - E_c)`` is ``i r_vc``, the cross-gap position
    operator of the DFT Hamiltonian (valence ``v < n_occ <= c``), so
    ``[H_DFT, W] = v`` on the valence-conduction blocks and
    ``-i[r^VC, DeltaH] = [DeltaH, W]``.  Split the covariant derivative by
    occupation class, ``D DeltaH = -i[A^VC, DeltaH] + D^class DeltaH``.  The
    valence-conduction block of ``D^class DeltaH`` holds only the cross-gap
    block ``DeltaH_VC``, so the head is exact for any ``DeltaH`` that does
    not mix valence and conduction (a band-diagonal ``DeltaH`` gives
    ``v_vc (E^QP_v - E^QP_c)/(E_v - E_c)``), and its error is first order in
    the cross-gap mixing.  No sum over states is truncated: ``DeltaH`` is
    the active block plus a diagonal tail, so every ``W`` element it meets
    is inside the head manifold.

    Degenerate and near-degenerate manifolds: every same-class pair is
    EXCLUDED, not only exact multiplets.  Inside a class the interband
    ``W`` has no gap below it: near-degenerate pairs make it arbitrarily
    large, and the k derivative of ``DeltaH`` that would cancel it has no
    stencil-free form.  Excluding pairs within ``TOL_DEGENERACY_RY`` alone
    left Si 6x6x6 SOC with a head 8.8x the link head (pairs at 0.19 meV);
    the class rule has no tolerance and every denominator is at least the
    direct gap.  A cross-gap pair within ``TOL_DEGENERACY_RY``
    (``gw.degen_average``) is a closed gap; it is excluded and counted, and
    the SC caller refuses it.

    Collapsed axes (a slab normal, a wire's transverse axes): there the
    cell is not periodic and the connection is the stored position operator
    ``Z_a`` (``common.parallel_transport.link_stencil_orders``), so the
    reduced component ``a`` of ``W`` is ``i Z_a``, full and exact, and the
    cross-gap rule is used only along the periodic axes:
    ``W_cart = B^-1 [B W^VC with rows a replaced by i Z_a]``.

    Shapes: ``velocity_dft_cart`` (3, nk, nb_s, nb_s) ``P(None, None, x, y)``;
    ``delta_h_active`` (nk, na, na); ``tail_diagonal`` and
    ``energies_dft_kn_ry`` (nk, nb_s), Ry.  Work O(3 nk na^2 nb_s); peak
    transients three velocity-sized arrays (v, W, the correction), each
    ``3 nk nb_s^2 16 B / P`` per rank.

    Returns ``(velocity, stats)``; ``stats`` holds, per Cartesian axis, the
    valence-conduction sums ``|[DeltaH, W]_vc|^2`` and ``|v_vc|^2``, the count
    of cross-gap pairs within ``TOL_DEGENERACY_RY``, and the smallest kept
    ``|E_c - E_v|`` (the direct DFT gap of the manifold).
    """
    v = jnp.asarray(velocity_dft_cart, dtype=jnp.complex128)
    delta = jnp.asarray(delta_h_active, dtype=jnp.complex128)
    tail = jnp.asarray(tail_diagonal, dtype=jnp.float64)
    e = jnp.asarray(energies_dft_kn_ry, dtype=jnp.float64)
    if v.ndim != 4 or int(v.shape[0]) != 3 or v.shape[-1] != v.shape[-2]:
        raise ValueError(f"velocity must be (3,nk,nb,nb); got {v.shape}")
    nk, nbs = int(v.shape[1]), int(v.shape[-1])
    if delta.ndim != 3 or delta.shape[0] != nk or delta.shape[1] != delta.shape[2]:
        raise ValueError(f"delta_h_active must be (nk,na,na); got {delta.shape}")
    na = int(delta.shape[-1])
    if tail.shape != (nk, nbs) or e.shape != (nk, nbs):
        raise ValueError(
            f"tail/energies must be ({nk},{nbs}); got {tail.shape}/{e.shape}")
    if not (0 < int(n_occ) < int(nb_logical) <= nbs and na <= nbs):
        raise ValueError(
            "interband commutator head needs 0 < n_occ < nb_logical <= "
            f"nb_storage and na <= nb_storage; got n_occ={n_occ}, "
            f"nb_logical={nb_logical}, nb_storage={nbs}, na={na}")
    axes = tuple(int(a) for a in collapsed_axes)
    if axes:
        if collapsed_position is None or reciprocal_lattice_cart is None:
            raise ValueError(
                "collapsed axes need the stored position operator and the "
                "reciprocal lattice")
        B = np.asarray(reciprocal_lattice_cart, dtype=np.float64)
        Binv = np.linalg.inv(B)
        sel = np.zeros((3, 3))
        sel[axes, axes] = 1.0
        mix_w = Binv @ (np.eye(3) - sel) @ B
        mix_z = Binv @ sel
        z_pos = jnp.asarray(collapsed_position, dtype=jnp.complex128)
        if z_pos.shape != v.shape:
            raise ValueError(
                f"collapsed position {z_pos.shape} != velocity {v.shape}")
    else:
        mix_w, mix_z = np.eye(3), np.zeros((3, 3))
        z_pos = jnp.zeros((3, 1, 1, 1), dtype=jnp.complex128)
    return _interband_commutator_kernel(
        mesh, nb_logical=int(nb_logical), nb_active=na, n_occ=int(n_occ),
    )(v, delta, tail, e, jnp.asarray(mix_w, dtype=jnp.complex128),
      jnp.asarray(mix_z, dtype=jnp.complex128), z_pos)


#: The QSGW velocity file the SC driver writes beside ``dipole.h5``.
QSGW_DIPOLE_FILE = "dipole_qsgw.h5"


def write_qsgw_dipole(path, velocity: QPVelocity, U_active, energies_qp_kn_ry,
                      *, nb_logical: int, mesh: Mesh, print_fn=print) -> None:
    r"""Write one SC map's velocity as a ``dipole.h5`` in its QP basis.

    ``velocity`` is the map's :func:`qp_velocity` (the one the head read),
    ``U_active`` the map's rotation to its input QP states and
    ``energies_qp_kn_ry`` their energies: the same three operands the map's
    head consumed (:func:`build_iteration_head_response`).  The file holds
    ``U^dagger v U`` with ``band_energies = E_QP`` in ``file_io.dipole``'s
    layout, so ``load_dipole_h5`` and every absorption consumer read it
    unchanged; their ``d = v_cv/(E_c - E_v)`` is then the position operator
    between QP states.  ``velocity.label`` names the Sigma term and is
    stamped as the ``velocity`` attribute (docs/self_consistency.md,
    'QSGW dipoles').  COLLECTIVE.
    """
    from common.collectives import gather_to_host
    from file_io.dipole import write_dipole

    v_qp = rotate_velocity_active_to_qp(velocity.dft_cart, U_active, mesh=mesh)
    nb = int(nb_logical)
    energies = energies_qp_kn_ry
    energies = np.asarray(gather_to_host(energies) if isinstance(
        energies, jax.Array) else energies, dtype=np.float64)[:, :nb]
    kmajor = _moveaxis_01_kernel(mesh)(v_qp)
    del v_qp
    write_dipole(path, kmajor, energies, mesh=mesh, attrs={
        "nbands": nb, "nk": int(energies.shape[0]), "skip_vnl": 0,
        "basis": "qp", "velocity": velocity.label,
        "note": ("QSGW velocity U^H v U between the SC final map's input QP "
                 "states (gw.qsgw_head.qp_velocity); band_energies are "
                 "their QP energies")})
    log.info(f"  QSGW dipoles: {os.path.basename(str(path))} "
             f"({int(energies.shape[0])} k x {nb} bands, QP basis, "
             f"{velocity.label})")


def stamp_qsgw_dipole_provenance(path, *, wfn_qp_path, config, wfn, meta,
                                  print_fn=print) -> None:
    r"""Bind ``dipole_qsgw.h5`` to ``WFN_qp.h5`` with ``dipole.h5``'s stamps.

    The file is ``U^\dagger v U`` between the states ``WFN_qp.h5`` stores,
    so it is that WFN's velocity: the WFN identity stamped is WFN_qp's
    fingerprint, and the window, V_NL mode and sign, representation and
    DFT+U stamps are this deck's (:func:`head_dipole_operator_stamps`, the
    set the SC head was authenticated against).  A GW run on WFN_qp with
    the same deck then reads it as its ``dipole.h5`` through
    :func:`read_authenticated_dipole_velocity`; any other WFN refuses it by
    fingerprint.  The Sigma term stays named by the ``velocity`` stamp.
    Rank-0 write; call once ``WFN_qp.h5`` is published.  COLLECTIVE.
    """
    from common.collectives import rank0_transaction
    from psp.get_dipole_mtxels import dipole_provenance

    if int(meta.b_id_0) != 0:
        log.info(f"  QSGW dipoles: {os.path.basename(str(path))} not bound "
                 f"to WFN_qp (head bands start at {int(meta.b_id_0)}, the "
                 "dipole reader indexes bands from 0)")
        return
    stamps = head_dipole_operator_stamps(
        config, wfn=wfn, meta=meta,
        fallback_dir=os.path.dirname(os.path.abspath(str(path))))

    def _stamp():
        from file_io.commit_state import open_h5_settled
        from wfn_loader import WfnLoader
        with open_h5_settled(str(path), "r+") as h5:
            nb_written = int(h5.attrs["nbands"])
            with WfnLoader(str(wfn_qp_path)) as wfn_qp:
                for key, value in dipole_provenance(
                        wfn=wfn_qp, wfn_path=str(wfn_qp_path),
                        nb_written=nb_written, nspinor=int(wfn_qp.nspinor),
                        **stamps).items():
                    h5.attrs[key] = value

    rank0_transaction(path, stage="qsgw_dipole_provenance", write=_stamp)
    log.info(f"  QSGW dipoles: {os.path.basename(str(path))} bound to "
             f"{os.path.basename(str(wfn_qp_path))} (dipole.h5 provenance "
             "stamps; a GW run on WFN_qp reads it as its dipole.h5)")


def _assemble_delta_kernel(mesh: Mesh, nb_storage: int) -> Callable:
    key = ("assemble_delta_head", mesh_key(mesh), int(nb_storage))
    hit = _KERNEL_CACHE.get(key)
    if hit is not None:
        return hit
    out_sharding = NamedSharding(mesh, P(None, "x", "y"))

    @jax.jit
    def _kernel(delta_active, tail_diagonal):
        nk, na, _ = delta_active.shape
        delta = jnp.zeros((nk, nb_storage, nb_storage), dtype=jnp.complex128)
        delta = delta.at[:, :na, :na].set(delta_active)
        idx = jnp.arange(na, nb_storage)
        delta = delta.at[:, idx, idx].set(tail_diagonal[:, na:nb_storage])
        return jax.lax.with_sharding_constraint(delta, out_sharding)

    _KERNEL_CACHE[key] = _kernel
    return _kernel


def assemble_delta_head_manifold(
    delta_h_active,
    tail_diagonal,
    *,
    nb_storage: int,
    mesh: Mesh,
    nb_logical: int | None = None,
    nb_links: int | None = None,
):
    """Embed active DeltaH and the current diagonal sum-band tail.

    ``nb_links > nb_logical``: the links run on an outer band set
    (``ParallelTransportHeadData.nb_links``), so DeltaH is embedded there.
    Past the head's ``nb_logical`` bands it continues the diagonal scissor
    tail: each k takes its highest head band's shift (the rigid tail law's
    Delta_c when that band is in the tail).
    """
    delta = jnp.asarray(delta_h_active)
    tail = jnp.asarray(tail_diagonal)
    if nb_links is not None and nb_logical is not None:
        # The links' carrier (band_storage_extent, the whole mesh product)
        # can exceed the head's (head_storage_extent) with no outer set.
        from common.parallel_transport import band_storage_extent
        top = int(nb_logical)
        outer_storage = band_storage_extent(mesh, int(nb_links))
        if int(nb_links) > top or outer_storage > int(nb_storage):
            tail = jnp.concatenate([
                tail[:, :top],
                jnp.broadcast_to(tail[:, top - 1:top],
                                 (tail.shape[0], outer_storage - top))], axis=1)
            nb_storage = outer_storage
    if delta.ndim != 3 or delta.shape[-2] != delta.shape[-1]:
        raise ValueError("delta_h_active must be (nk,na,na)")
    if tail.ndim != 2 or tail.shape[0] != delta.shape[0]:
        raise ValueError("tail_diagonal must be (nk,nb_storage)")
    if int(tail.shape[1]) < int(nb_storage):
        raise ValueError(f"tail diagonal extent {tail.shape[1]} < storage {nb_storage}")
    if int(delta.shape[-1]) > int(nb_storage):
        raise ValueError("active DeltaH exceeds the head manifold")
    return _assemble_delta_kernel(mesh, int(nb_storage))(delta, tail)


def _interband_weight(dE, f_diff, z, prefactor, *, metal_split=False):
    r"""Adler-Wiser interband weight ``prefactor f_diff / (dE (z^2 - dE^2))``.

    Every pair reaching this weight is split by more than
    :data:`gw.degen_average.TOL_DEGENERACY_RY`: an exactly degenerate pair
    carries no interband transition.  Its ``dE -> 0`` limit is Fermi-surface
    (intraband) content, ``(-f') |v_nm|^2 / z^2``, which the metallic head
    takes in the multiplet Drude tensor of :func:`head_drude_tensor_sharded`
    with the same weights as the diagonal, so the tensor is invariant under
    rotations inside the multiplet.  Here a 0/1 table that cuts a multiplet
    would give ``1 / (dE z^2)`` at roundoff ``dE``; the mask removes that.
    The clip guards the ``z ~ dE`` resonance of a split pair at real ``z``.
    With ``metal_split`` the caller multiplies by ``1 - phi ~ dE^2/eps^2``,
    which keeps the weight bounded as ``dE -> 0``
    (docs/theory/metal-q0-head.md section 2), so only the resonance factor
    is clipped: clipping ``dE (z^2 - dE^2)`` dropped, at ``z = 0``, every
    pair split by less than ``1e-16^(1/3) = 4.6e-6`` Ry.
    """
    denom = dE * (z * z - dE * dE)
    clip = jnp.abs(z * z - dE * dE) if metal_split else jnp.abs(denom)
    return jnp.where(clip > 1.0e-16, prefactor * f_diff / denom,
                     jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128))


def _head_wing_interband_weight(
    dE, f_diff, z, prefactor, transition,
):
    r"""Lehmann mixed head/body weight of one ORDERED pair in the ``P=-dE*D`` basis.

    The wing is the Lehmann sum over every ordered pair ``x != y``,
    ``(f_y - f_x) conj(D_xy) rho_xy / (z - dE)``; with ``D = -P/dE`` one
    pair weighs ``-(c/2) f_diff / (dE (z - dE)) = -(c/2) f_diff [1 + z/dE]
    / (z^2 - dE^2)``.  A pair and its reverse (``A = conj(P) rho`` and
    ``-conj(A)``) sum to ``-(c/2) [f (A + conj A) + (f z/dE)(A - conj A)] /
    (z^2 - dE^2)``; time reversal cancels ``A - conj A`` over the zone,
    leaving the even form ``-c f A / (z^2 - dE^2)`` of one energy-ordered
    pair, and a magnet keeps the odd-in-z term.  That term is taken only on
    pairs split by :data:`gw.degen_average.TOL_DEGENERACY_RY`, so a
    roundoff-split multiplet cannot amplify by ``1/dE`` what time reversal
    cancels (the even part needs no such cut).  On a metal the kernel keeps
    ``1 - phi`` of this weight and moves the Fermi-surface share ``phi`` to
    the intraband wing, which is this weight's own ``dE -> 0`` limit
    (:func:`_head_wing_kernel_face`).
    """
    denom = z * z - dE * dE
    split = jnp.abs(dE) >= TOL_DEGENERACY_RY
    odd = jnp.where(split, z / jnp.where(split, dE, 1.0), 0.0)
    return jnp.where(
        transition & (jnp.abs(denom) > 1.0e-16),
        -0.5 * prefactor * f_diff * (1.0 + odd) / denom,
        jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128),
    )


def _active_occupation_windows(f_kn, nb_logical: int, surface_kn=None) -> tuple[int, int]:
    """Return exact ``(n_occ_hi, n_unocc_lo)`` enclosing all nonzero ``f_y - f_x`` and surface pairs.

    Bands ``>= n_occ_hi`` have ``f == 0`` and ``s == 0`` for all ``k``; bands ``< n_unocc_lo``
    have ``f[:, n] == f[:, 0]`` and ``s == 0`` for all ``k``.  Thus every pair in
    ``[0, n_unocc_lo)^2`` or ``[n_occ_hi, nb_logical)^2`` contributes identically zero, while
    partially occupied metallic/MP1 bands ``[n_unocc_lo, n_occ_hi)`` stay fully active.
    """
    nb_l = int(nb_logical)
    f = np.asarray(jax.device_get(f_kn), dtype=np.float64)[:, :nb_l]
    if surface_kn is not None:
        s = np.asarray(jax.device_get(surface_kn), dtype=np.float64)[:, :nb_l]
        s_nz = np.any(s != 0.0, axis=0)
    else:
        s_nz = np.zeros(nb_l, dtype=bool)
    has_occ = np.any(f != 0.0, axis=0) | s_nz
    n_occ_hi = int(np.flatnonzero(has_occ)[-1]) + 1 if np.any(has_occ) else 0
    not_core = np.any(f != f[:, :1], axis=0) | s_nz
    n_unocc_lo = int(np.flatnonzero(not_core)[0]) if np.any(not_core) else nb_l
    return n_occ_hi, n_unocc_lo


@lru_cache(maxsize=128)
def _make_v_pair_slicer(
    mesh: Mesh, x0: int, x_len: int, x_pad: int,
    y0: int, y_len: int, y_pad: int, *, hermitian: bool, has_krows: bool,
):
    """Unified 2-D velocity slice+pad (+ optional k-row gather) at ``P(None, None, 'x', 'y')``."""
    out_sh = NamedSharding(mesh, P(None, None, "x", "y"))
    need_pad = x_pad > x_len or y_pad > y_len
    pad_spec = ((0, 0), (0, 0), (0, x_pad - x_len), (0, y_pad - y_len))

    def _pad(sl):
        return jnp.pad(sl, pad_spec) if need_pad else sl

    def _slice_xy(v, a0, a_len, b0, b_len, r=None):
        sl = jax.lax.slice_in_dim(
            jax.lax.slice_in_dim(v, a0, a0 + a_len, axis=2), b0, b0 + b_len, axis=3
        )
        return jnp.take(sl, r, axis=1) if r is not None else sl

    if has_krows:
        @partial(jax.jit, out_shardings=(out_sh, out_sh))
        def _slice_kr(v, r):
            v_ou = _pad(_slice_xy(v, x0, x_len, y0, y_len, r))
            if hermitian:
                return v_ou, jnp.conj(v_ou)
            v_uo_t = _pad(jnp.swapaxes(_slice_xy(v, y0, y_len, x0, x_len, r), 2, 3))
            return v_ou, v_uo_t

        return _slice_kr

    @partial(jax.jit, out_shardings=(out_sh, out_sh))
    def _slice(v):
        v_ou = _pad(_slice_xy(v, x0, x_len, y0, y_len))
        if hermitian:
            return v_ou, jnp.conj(v_ou)
        v_uo_t = _pad(jnp.swapaxes(_slice_xy(v, y0, y_len, x0, x_len), 2, 3))
        return v_ou, v_uo_t

    return _slice


def _v_window_pair_slicer(mesh: Mesh, x0: int, x_len: int, x_pad: int,
                          y0: int, y_len: int, y_pad: int):
    """Cached 2-D slice+pad of ``(v[x, y], swapaxes(v[y, x], 2, 3))`` at ``P(None, None, 'x', 'y')``."""
    return _make_v_pair_slicer(
        mesh, x0, x_len, x_pad, y0, y_len, y_pad, hermitian=False, has_krows=False)


@lru_cache(maxsize=64)
def _psi_ou_slicer(mesh: Mesh, layout: str, o_len: int, o_pad: int,
                   u0: int, u_len: int, u_pad: int, *, single_face: bool = False):
    """Cached fused slice+pad of ``(psi_nmu[:, :o_len], psi_mun[..., u0:u0+u_len])``."""
    from common.wfn_layout import psi_specs
    nmu_spec, mun_spec = psi_specs(layout)
    sh_o, sh_u = NamedSharding(mesh, nmu_spec), NamedSharding(mesh, mun_spec)

    if single_face:
        @partial(jax.jit, out_shardings=(sh_o, sh_o))
        def _slice(psi_nmu, _psi_mun_unused):
            bn_o = jax.lax.slice_in_dim(psi_nmu, 0, o_len, axis=1)
            if o_pad > o_len:
                bn_o = jnp.pad(bn_o, ((0, 0), (0, o_pad - o_len), (0, 0), (0, 0)))
            bn_u = jax.lax.slice_in_dim(psi_nmu, u0, u0 + u_len, axis=1)
            if u_pad > u_len:
                bn_u = jnp.pad(bn_u, ((0, 0), (0, u_pad - u_len), (0, 0), (0, 0)))
            return bn_o, bn_u

        return _slice

    @partial(jax.jit, out_shardings=(sh_o, sh_u))
    def _slice(psi_nmu, psi_mun):
        bn_o = jax.lax.slice_in_dim(psi_nmu, 0, o_len, axis=1)
        if o_pad > o_len:
            bn_o = jnp.pad(bn_o, ((0, 0), (0, o_pad - o_len), (0, 0), (0, 0)))
        bm_u = jax.lax.slice_in_dim(psi_mun, u0, u0 + u_len, axis=3)
        if u_pad > u_len:
            bm_u = jnp.pad(bm_u, ((0, 0), (0, 0), (0, 0), (0, u_pad - u_len)))
        return bn_o, bm_u

    return _slice


def _v_window_pair_slicer_krows(mesh: Mesh, x0: int, x_len: int, x_pad: int,
                                y0: int, y_len: int, y_pad: int):
    """Fused k-row gather + 2-D slice+pad of ``(v[:, r, x, y], swapaxes(v[:, r, y, x], 2, 3))``."""
    return _make_v_pair_slicer(
        mesh, x0, x_len, x_pad, y0, y_len, y_pad, hermitian=False, has_krows=True)


def _v_window_hermitian_pair_slicer(mesh: Mesh, x0: int, x_len: int, x_pad: int,
                                    y0: int, y_len: int, y_pad: int):
    """Cached 2-D slice+pad of ``(v[x, y], conj(v[x, y]))`` for rectangular Hermitian ``v``."""
    return _make_v_pair_slicer(
        mesh, x0, x_len, x_pad, y0, y_len, y_pad, hermitian=True, has_krows=False)


def _v_window_hermitian_pair_slicer_krows(mesh: Mesh, x0: int, x_len: int, x_pad: int,
                                          y0: int, y_len: int, y_pad: int):
    """Fused k-row gather + 2-D slice+pad of ``(v[:, r, x, y], conj(v[:, r, x, y]))``."""
    return _make_v_pair_slicer(
        mesh, x0, x_len, x_pad, y0, y_len, y_pad, hermitian=True, has_krows=True)


#: Canonical frequency carrier covering n_omega = 1, 16, 24, 40, 41, 48 in ONE compile.
_HEAD_OMEGA_CARRIER = 48


def _head_omega_carrier(n_omega: int) -> int:
    n = int(n_omega)
    if n <= _HEAD_OMEGA_CARRIER:
        return _HEAD_OMEGA_CARRIER
    from runtime.padding import padded_axis
    return int(padded_axis(n, 16, name="head frequency carrier").carrier)


@lru_cache(maxsize=32)
def _trim_wings_omega(mesh: Mesh, n_omega: int, has_classes: bool):
    """Trim padded canonical frequency axis on ``(Y_x, Z_y)`` back to ``n_omega``."""
    y_spec = P(None, None, None, "x") if has_classes else P(None, None, "x")
    z_spec = P(None, None, "y", None) if has_classes else P(None, "y", None)
    out_sh = (NamedSharding(mesh, y_spec), NamedSharding(mesh, z_spec))
    nw = int(n_omega)

    @partial(jax.jit, out_shardings=out_sh)
    def _trim(y, z):
        return y[:nw], z[:nw]

    return _trim


@lru_cache(maxsize=128)
def _make_qv_window_slicer(mesh: Mesh, x0: int, x_len: int, x_pad: int,
                           y0: int, y_len: int, y_pad: int, *, has_krows: bool):
    """Unified 2-D slice+pad (+ optional k-row gather) of symmetric ``q_v`` at ``P(None, 'x', 'y')``."""
    out_sh = NamedSharding(mesh, P(None, "x", "y"))
    need_pad = x_pad > x_len or y_pad > y_len
    pad_spec = ((0, 0), (0, x_pad - x_len), (0, y_pad - y_len))

    if has_krows:
        @partial(jax.jit, out_shardings=out_sh)
        def _slice_kr(qv, r):
            sl = jnp.take(jax.lax.slice_in_dim(
                jax.lax.slice_in_dim(qv, x0, x0 + x_len, axis=1), y0, y0 + y_len, axis=2), r, axis=0)
            return jnp.pad(sl, pad_spec) if need_pad else sl

        return _slice_kr

    @partial(jax.jit, out_shardings=out_sh)
    def _slice(qv):
        sl = jax.lax.slice_in_dim(
            jax.lax.slice_in_dim(qv, x0, x0 + x_len, axis=1), y0, y0 + y_len, axis=2)
        return jnp.pad(sl, pad_spec) if need_pad else sl

    return _slice


def _qv_window_slicer(mesh: Mesh, x0: int, x_len: int, x_pad: int,
                      y0: int, y_len: int, y_pad: int):
    """Cached 2-D slice+pad of symmetric ``q_v[:, x, y]`` at ``P(None, 'x', 'y')``."""
    return _make_qv_window_slicer(mesh, x0, x_len, x_pad, y0, y_len, y_pad, has_krows=False)


def _qv_window_slicer_krows(mesh: Mesh, x0: int, x_len: int, x_pad: int,
                            y0: int, y_len: int, y_pad: int):
    """Fused k-row gather + 2-D slice+pad of symmetric ``q_v[r, x, y]``."""
    return _make_qv_window_slicer(mesh, x0, x_len, x_pad, y0, y_len, y_pad, has_krows=True)


@lru_cache(maxsize=16)
def _take_qv_krows(mesh: Mesh):
    """Cached k-row gather for ``q_v`` at ``P(None, 'x', 'y')``."""
    return jax.jit(
        lambda qv, r: jnp.take(qv, r, axis=0),
        out_shardings=NamedSharding(mesh, P(None, "x", "y")),
    )


@lru_cache(maxsize=16)
def _fit_qv_width(mesh: Mesh, nb_target: int):
    """Cached zero-pad or trim of ``q_v (nk, nb, nb)`` to ``(nk, nb_target, nb_target)``."""
    out_sh = NamedSharding(mesh, P(None, "x", "y"))
    nt = int(nb_target)

    @partial(jax.jit, out_shardings=out_sh)
    def _fit(qv):
        cur = int(qv.shape[1])
        if cur == nt:
            return qv
        if cur < nt:
            pad = nt - cur
            return jnp.pad(qv, ((0, 0), (0, pad), (0, pad)))
        return qv[:, :nt, :nt]

    return _fit


@lru_cache(maxsize=16)
def _raw_qv_kernel(mesh: Mesh):
    """Cached local ``Re(v^H Q v)`` for width-3 velocity tiles at ``P(None, 'x', 'y')``."""
    def _local(v_local, moment):
        Q = moment.astype(v_local.dtype)
        return jnp.real(jnp.einsum("ab,akxy,bkxy->kxy", Q, jnp.conj(v_local), v_local))

    return jax.jit(shard_map(
        _local, mesh=mesh,
        in_specs=(P(None, None, "x", "y"), P()),
        out_specs=P(None, "x", "y"), check_vma=False))


@lru_cache(maxsize=16)
def _take_v_krows(mesh: Mesh):
    """Cached k-row gather for ``v`` at ``P(None, None, 'x', 'y')``."""
    return jax.jit(
        lambda v, r: jnp.take(v, r, axis=1),
        out_shardings=NamedSharding(mesh, P(None, None, "x", "y")),
    )


def _s_tensor_kernel(mesh: Mesh, *, nb_logical: int,
                     metal_split: bool = False,
                     x_window: tuple[int, int] | None = None,
                     y_window: tuple[int, int] | None = None,
                     exclude_box: tuple[int, int, int, int] | None = None,
                     dual_rect: bool = False,
                     padded_omega: bool = False,
                     per_k: bool = False) -> Callable:
    x_win = (0, int(nb_logical)) if x_window is None else (int(x_window[0]), int(x_window[1]))
    y_win = (0, int(nb_logical)) if y_window is None else (int(y_window[0]), int(y_window[1]))
    ex_box = None if exclude_box is None else tuple(int(v) for v in exclude_box)
    dual = bool(dual_rect)
    pad_om = bool(padded_omega)
    keep_k = bool(per_k)
    key = ("head_s", mesh_key(mesh), bool(metal_split), x_win, y_win, ex_box, dual, pad_om, keep_k)
    hit = _KERNEL_CACHE.get(key)
    if hit is not None:
        return hit
    ax_x, ax_y = _mesh_xy(mesh)
    x_start, x_stop = x_win
    y_start, y_stop = y_win

    def _local(v_local, e_bra, e_ket, f_bra, f_ket, omegas, prefactor, eta,
               *extra):
        pos = 0
        v_rev = extra[pos] if dual else None
        pos += int(dual)
        n_live_blocks = extra[pos] if pad_om else None
        pos += int(pad_om)
        split = extra[pos:]
        nv, nk, nx, ny = (int(d) for d in v_local.shape)
        ix = x_start + jax.lax.axis_index(ax_x) * nx + jnp.arange(nx)
        iy = y_start + jax.lax.axis_index(ax_y) * ny + jnp.arange(ny)
        logical_base = (ix[:, None] < x_stop) & (iy[None, :] < y_stop)
        if ex_box is not None and not dual:
            ex0, ex1, ey0, ey1 = ex_box
            logical2d = logical_base & ~((ix[:, None] >= ex0) & (ix[:, None] < ex1)
                                         & (iy[None, :] >= ey0) & (iy[None, :] < ey1))
        else:
            logical2d = logical_base
        if dual:
            if ex_box is not None:
                ex0, ex1, ey0, ey1 = ex_box
                logical2 = logical_base & ~((iy[None, :] >= ex0) & (iy[None, :] < ex1)
                                            & (ix[:, None] >= ey0) & (ix[:, None] < ey1))
            else:
                logical2 = logical_base
        dE = e_bra[:, :, None] - e_ket[:, None, :]
        f_diff = f_ket[:, None, :] - f_bra[:, :, None]
        transition = logical2d[None, :, :] & (dE >= TOL_DEGENERACY_RY)
        transition2 = (logical2[None, :, :] & (-dE >= TOL_DEGENERACY_RY)) if dual else None
        keep = keep2 = None
        if metal_split:
            from gw.fermi_surface import intraband_pair_fraction
            d_x, d_y, var_x, var_y, qv_tile, w_x, w_y, moment = split
            keep = 1.0 - intraband_pair_fraction(
                v_local, dE, d_x, d_y, w_x, w_y, moment, TOL_DEGENERACY_RY,
                f_diff=f_diff, var_bra=var_x, var_ket=var_y, q_v_override=qv_tile)
            if dual:
                keep2 = 1.0 - intraband_pair_fraction(
                    v_rev, -dE, d_x, d_y, w_x, w_y, moment, TOL_DEGENERACY_RY,
                    f_diff=-f_diff, var_bra=var_x, var_ket=var_y, q_v_override=qv_tile)

        n_omega = int(omegas.shape[0])
        block = 16 if pad_om else min(16, max(1, n_omega))
        from runtime.padding import padded_axis
        n_padded = padded_axis(
            n_omega, block, name="head-wing frequency block carrier").carrier
        pad = n_padded - n_omega
        z_blocks = (jnp.pad(
            omegas, (0, pad), constant_values=jnp.asarray(1.0j, dtype=omegas.dtype)
        ) + 1j * eta).reshape(-1, block)
        n_fb = int(z_blocks.shape[0])
        v_k_major = jnp.swapaxes(v_local, 0, 1)  # (nk, nv, nx, ny)
        v_rev_k = jnp.swapaxes(v_rev, 0, 1) if dual else jnp.zeros((nk, 1, 1, 1), dtype=v_local.dtype)

        # Contract conj(v) * v ONCE per k outside the frequency loop, then BLAS-3 GEMM
        # across each live frequency block; reduce across the 2-D mesh in ONE ordered_psum.
        def _k_step(acc, items):
            v_k, vr_k, dE_k, fd_k, tr_k, tr2_k, kp_k, kp2_k = items
            tr_f = tr_k.reshape(-1)
            dE_f = dE_k.reshape(-1)
            fd_f = fd_k.reshape(-1)
            v_f = v_k.reshape(nv, -1)
            vv = (jnp.conj(v_f)[:, None, :] * v_f[None, :, :]).reshape(nv * nv, -1)
            if metal_split:
                vv = vv * jnp.where(tr_f, kp_k.reshape(-1), 0.0)[None, :]
            else:
                vv = jnp.where(tr_f[None, :], vv, 0.0)
            if dual:
                tr2_f = tr2_k.reshape(-1)
                vr_f = vr_k.reshape(nv, -1)
                vv2 = (jnp.conj(vr_f)[:, None, :] * vr_f[None, :, :]).reshape(nv * nv, -1)
                if metal_split:
                    vv2 = vv2 * jnp.where(tr2_f, kp2_k.reshape(-1), 0.0)[None, :]
                else:
                    vv2 = jnp.where(tr2_f[None, :], vv2, 0.0)

            def _eval_blk(z_blk):
                w = jnp.where(
                    tr_f[:, None],
                    _interband_weight(dE_f[:, None], fd_f[:, None], z_blk[None, :],
                                      prefactor, metal_split=metal_split),
                    jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128))
                out = jnp.matmul(vv, w)  # (nv*nv, block)
                if dual:
                    w2 = jnp.where(
                        tr2_f[:, None],
                        _interband_weight(-dE_f[:, None], -fd_f[:, None], z_blk[None, :],
                                          prefactor, metal_split=metal_split),
                        jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128))
                    out = out + jnp.matmul(vv2, w2)
                return out

            if keep_k:
                if pad_om:
                    def _f_idx_k(bi, b_acc):
                        return b_acc.at[bi].add(_eval_blk(z_blocks[bi]))
                    k_out = jax.lax.fori_loop(
                        0, n_live_blocks, _f_idx_k,
                        jnp.zeros((n_fb, nv * nv, block), dtype=jnp.complex128))
                    return None, k_out
                _, blk_out = jax.lax.scan(lambda _, zb: (None, _eval_blk(zb)), None, z_blocks, unroll=1)
                return None, blk_out

            if pad_om:
                def _f_idx(bi, b_acc):
                    return b_acc.at[bi].add(_eval_blk(z_blocks[bi]))
                return jax.lax.fori_loop(0, n_live_blocks, _f_idx, acc), None

            _, blk_out = jax.lax.scan(lambda _, zb: (None, _eval_blk(zb)), None, z_blocks, unroll=1)
            return acc + blk_out, None

        tr2_in = transition2 if dual else jnp.zeros((nk, 1, 1), dtype=bool)
        kp_in = keep if metal_split else jnp.zeros((nk, 1, 1), dtype=jnp.float64)
        kp2_in = keep2 if (metal_split and dual) else jnp.zeros((nk, 1, 1), dtype=jnp.float64)
        if keep_k:
            _, per_k_out = jax.lax.scan(
                _k_step, None, (v_k_major, v_rev_k, dE, f_diff, transition, tr2_in, kp_in, kp2_in), unroll=1)
            per_k_out = ordered_psum(per_k_out, (ax_x, ax_y))
            return jnp.swapaxes(per_k_out, 2, 3).reshape(nk, n_padded, nv, nv)[:, :n_omega]
        init = jnp.zeros((n_fb, nv * nv, block), dtype=jnp.complex128)
        total, _ = jax.lax.scan(
            _k_step, init, (v_k_major, v_rev_k, dE, f_diff, transition, tr2_in, kp_in, kp2_in), unroll=1)
        total = ordered_psum(total, (ax_x, ax_y))
        return jnp.swapaxes(total, 1, 2).reshape(n_padded, nv, nv)[:n_omega]

    split_specs = ((P(None, None, "x"), P(None, None, "y"), P(None, "x"),
                    P(None, "y"), P(None, "x", "y"), P(None, "x"),
                    P(None, "y"), P(None, None)) if metal_split else ())
    sm = shard_map(
        _local,
        mesh=mesh,
        in_specs=(
            P(None, None, "x", "y"),
            P(None, "x"),
            P(None, "y"),
            P(None, "x"),
            P(None, "y"),
            P(None),
            P(),
            P(),
        ) + ((P(None, None, "x", "y"),) if dual else ())
          + ((P(),) if pad_om else ())
          + split_specs,
        out_specs=P(None, None, None, None) if keep_k else P(None, None, None),
        check_vma=False,
    )
    kernel = jax.jit(sm)
    _KERNEL_CACHE[key] = kernel
    return kernel


def _head_wing_kernel_face(
    mesh: Mesh,
    *,
    nb_logical: int,
    include_surface: bool,
    mu_block: int,
    layout="face",
    classes: int = 0,
    anti: bool = False,
    x_window: tuple[int, int] | None = None,
    y_window: tuple[int, int] | None = None,
    exclude_box: tuple[int, int, int, int] | None = None,
    share_yz_ring: bool = False,
    same_endpoints: bool = False,
    dual_rect: bool = False,
    padded_omega: bool = False,
    transport: bool = False,
    mun_is_nmu: bool = False,
    unsliced_psi: bool = False,
) -> Callable:
    """Contract velocity and density vertices on the vertex's own pair tiles.

    Loop order keeps ``(mu_block, 2-D ppermute ring)`` OUTER and ``freq_block`` INNER
    (cutting 2-D ring traffic 8-16x over multi-frequency grids), fuses
    ``(freq_block * n_vertex)`` into one batched GEMM contracting the wider band axis
    first, supports rectangular active ``(x_window, y_window)`` tiles, and shares one
    Y/Z 2-D ring when ``share_yz_ring=True`` (plus shared bra/ket endpoints when
    ``same_endpoints=True``, fused ``(occ,unocc)+(unocc,occ)`` when ``dual_rect=True``,
    optional fused class transport when ``transport=True``, and canonical frequency
    carrier loop bound ``n_live_blocks`` when ``padded_omega=True``).
    """
    if layout not in ("face", "axis"):
        raise ValueError(f"_head_wing_kernel_face requires face or axis layout, got {layout!r}")
    x_win = (0, int(nb_logical)) if x_window is None else (int(x_window[0]), int(x_window[1]))
    y_win = (0, int(nb_logical)) if y_window is None else (int(y_window[0]), int(y_window[1]))
    ex_box = None if exclude_box is None else tuple(int(v) for v in exclude_box)
    share_yz = bool(share_yz_ring)
    same_end = bool(same_endpoints)
    dual = bool(dual_rect)
    pad_om = bool(padded_omega)
    do_transport = bool(transport) and bool(classes)
    mun_is_nmu = bool(mun_is_nmu)
    slice_psi_local = bool(unsliced_psi) and (layout == "axis")
    if dual and not share_yz:
        raise ValueError("_head_wing_kernel_face: dual_rect requires share_yz_ring=True")
    # Keep ``dual`` as the final key element (contract checked by test_w17_xla_compile_head_sigma).
    key = ("head_wings_face", mesh_key(mesh), bool(include_surface), int(mu_block),
           layout, int(classes), bool(anti), x_win, y_win, ex_box, share_yz,
           same_end, pad_om, do_transport, mun_is_nmu, slice_psi_local, dual)
    hit = _KERNEL_CACHE.get(key)
    if hit is not None:
        return hit
    ax_x, ax_y = _mesh_xy(mesh)
    if int(mesh.shape[ax_x]) != int(mesh.shape[ax_y]):
        raise ValueError(
            "head wing kernel: the pair-tile contraction needs one mu "
            f"partition on X and Y, i.e. a square mesh; got "
            f"{int(mesh.shape[ax_x])}x{int(mesh.shape[ax_y])} (repo "
            "docs/architecture/decisions.md 2026-08-01: square meshes only).")
    from jax.experimental.layout import Layout, with_layout_constraint
    from common.wfn_layout import psi_specs
    nmu_spec, mun_spec = psi_specs(layout)
    use_anti = bool(anti) and bool(classes)
    need_extra_ends = (use_anti or dual) and not same_end
    x_start, x_stop = x_win
    y_start, y_stop = y_win

    def _local(
        v_local,
        bra_mun_local,
        ket_mun_local,
        bra_nmu_local,
        ket_nmu_local,
        energies,
        occupations,
        surface_weight,
        omegas,
        pref_inter,
        pref_surface,
        eta,
        *extra,
    ):
        pos = 0
        v_rev = extra[pos] if dual else None
        pos += int(dual)
        diag, var, moment, qv_tile = (
            extra[pos:pos + 4] if include_surface else (None, None, None, None))
        pos += 4 * int(include_surface)
        class_u, class_a = extra[pos:pos + 2] if classes else (None, None)
        pos += 2 * int(bool(classes))
        t_perm, t_mix = extra[pos:pos + 2] if do_transport else (None, None)
        pos += 2 * int(do_transport)
        n_live_blocks = extra[pos] if pad_om else None
        n_vertex, nk, nbx, nby = (int(n) for n in v_local.shape)
        n_class = max(int(classes), 1)
        rx = jax.lax.axis_index(ax_x)
        ry = jax.lax.axis_index(ax_y)
        x0 = rx * nbx
        y0 = ry * nby
        if layout == "axis":
            if slice_psi_local:
                nb_psi = int(bra_nmu_local.shape[1])
                idx_o = x_start + x0 + jnp.arange(nbx)
                mask_o = (idx_o < x_stop)[None, :, None, None]
                idx_o_c = jnp.clip(idx_o, 0, nb_psi - 1)
                bra_nmu_local = jnp.where(mask_o, jnp.take(bra_nmu_local, idx_o_c, axis=1), 0.0)
                ket_nmu_local = (
                    bra_nmu_local if same_end
                    else jnp.where(mask_o, jnp.take(ket_nmu_local, idx_o_c, axis=1), 0.0)
                )
                if mun_is_nmu:
                    idx_u = y_start + rx * nby + jnp.arange(nby)
                    mask_u = (idx_u < y_stop)[None, :, None, None]
                    idx_u_c = jnp.clip(idx_u, 0, nb_psi - 1)
                    bra_mun_local = jnp.where(mask_u, jnp.take(bra_mun_local, idx_u_c, axis=1), 0.0)
                    ket_mun_local = (
                        bra_mun_local if same_end
                        else jnp.where(mask_u, jnp.take(ket_mun_local, idx_u_c, axis=1), 0.0)
                    )
                else:
                    nb_mun = int(bra_mun_local.shape[3])
                    idx_u = y_start + y0 + jnp.arange(nby)
                    mask_u = (idx_u < y_stop)[None, None, None, :]
                    idx_u_c = jnp.clip(idx_u, 0, nb_mun - 1)
                    bra_mun_local = jnp.where(mask_u, jnp.take(bra_mun_local, idx_u_c, axis=3), 0.0)
                    ket_mun_local = (
                        bra_mun_local if same_end
                        else jnp.where(mask_u, jnp.take(ket_mun_local, idx_u_c, axis=3), 0.0)
                    )
            else:
                bra_nmu_local = jax.lax.dynamic_slice_in_dim(bra_nmu_local, x0, nbx, axis=1)
                ket_nmu_local = jax.lax.dynamic_slice_in_dim(ket_nmu_local, x0, nbx, axis=1)
                if mun_is_nmu:
                    bx_y0 = rx * nby
                    bra_mun_local = jax.lax.dynamic_slice_in_dim(bra_mun_local, bx_y0, nby, axis=1)
                    ket_mun_local = jax.lax.dynamic_slice_in_dim(ket_mun_local, bx_y0, nby, axis=1)
                else:
                    bra_mun_local = jax.lax.dynamic_slice_in_dim(bra_mun_local, y0, nby, axis=3)
                    ket_mun_local = jax.lax.dynamic_slice_in_dim(ket_mun_local, y0, nby, axis=3)

        ix = x_start + x0 + jnp.arange(nbx)
        iy = y_start + y0 + jnp.arange(nby)
        nb_e = int(energies.shape[1])
        ix_c = jnp.clip(ix, 0, nb_e - 1)
        iy_c = jnp.clip(iy, 0, nb_e - 1)
        e_x = jnp.take(energies, ix_c, axis=1)
        e_y = jnp.take(energies, iy_c, axis=1)
        f_x = jnp.take(occupations, ix_c, axis=1)
        f_y = jnp.take(occupations, iy_c, axis=1)
        logical_base = ((ix[:, None] < x_stop) & (iy[None, :] < y_stop))[None, :, :]
        if ex_box is not None and not dual:
            ex0, ex1, ey0, ey1 = ex_box
            logical2d = logical_base & ~((ix[:, None] >= ex0) & (ix[:, None] < ex1)
                                         & (iy[None, :] >= ey0) & (iy[None, :] < ey1))[None, :, :]
        else:
            logical2d = logical_base
        if dual:
            if ex_box is not None:
                ex0, ex1, ey0, ey1 = ex_box
                logical2 = logical_base & ~((iy[None, :] >= ex0) & (iy[None, :] < ex1)
                                            & (ix[:, None] >= ey0) & (ix[:, None] < ey1))[None, :, :]
            else:
                logical2 = logical_base
        if include_surface:
            s_x = jnp.take(surface_weight, ix_c, axis=1)
            s_y = jnp.take(surface_weight, iy_c, axis=1)
            d_x = jnp.take(diag, ix_c, axis=2)
            d_y = jnp.take(diag, iy_c, axis=2)
            v_x = jnp.take(var, ix_c, axis=1)
            v_y = jnp.take(var, iy_c, axis=1)
        else:
            s_x = s_y = d_x = d_y = v_x = v_y = None

        def _pair_block_tables(
            e_xk, e_yk, f_xk, f_yk, v_k, vr_k,
            s_xk=None, s_yk=None, d_xk=None, d_yk=None,
            v_xk=None, v_yk=None, qv_k=None,
            log2d=None, log2=None,
        ):
            log2d_eff = logical2d if log2d is None else log2d
            log2_eff = (logical2 if log2 is None else log2) if dual else None
            dE_p = e_xk[:, :, None] - e_yk[:, None, :]
            fd_p = f_yk[:, None, :] - f_xk[:, :, None]
            nz_p = dE_p != 0.0
            tr_p = log2d_eff & nz_p
            tr2_p = (log2_eff & nz_p) if dual else None
            if include_surface:
                from gw.fermi_surface import intraband_pair_fraction
                s_avg_p = 0.5 * (s_xk[:, :, None] + s_yk[:, None, :])
                share_p = jnp.where(log2d_eff, intraband_pair_fraction(
                    v_k, dE_p, d_xk, d_yk, s_xk, s_yk, moment, TOL_DEGENERACY_RY,
                    f_diff=fd_p, var_bra=v_xk, var_ket=v_yk, q_v_override=qv_k), 0.0)
                kp_p = 1.0 - share_p
                sp_p = share_p * s_avg_p
                if dual:
                    share2_p = jnp.where(log2_eff, intraband_pair_fraction(
                        vr_k, -dE_p, d_xk, d_yk, s_xk, s_yk, moment, TOL_DEGENERACY_RY,
                        f_diff=-fd_p, var_bra=v_xk, var_ket=v_yk, q_v_override=qv_k), 0.0)
                    kp2_p = 1.0 - share2_p
                    sp2_p = share2_p * s_avg_p
                else:
                    kp2_p = sp2_p = None
            else:
                kp_p = kp2_p = None
                sp_p = sp2_p = None
            return dE_p, fd_p, tr_p, tr2_p, kp_p, sp_p, kp2_p, sp2_p

        n_omega = int(omegas.shape[0])
        z = omegas + 1j * eta
        inv_z = jnp.where(
            jnp.abs(omegas) > 1.0e-15, 1.0 / z,
            jnp.asarray(0.0 + 0.0j, dtype=jnp.complex128))
        base_freq_block = _HEAD_WING_FREQUENCY_BLOCK if pad_om else min(_HEAD_WING_FREQUENCY_BLOCK, n_omega)
        freq_block, k_block, bx_tile, by_tile = head_wing_block_plan(
            nk=nk, nbx=nbx, nby=nby, freq_block=base_freq_block, n_vertex=n_vertex,
        )
        from runtime.padding import padded_axis
        n_omega_padded = padded_axis(
            n_omega, freq_block,
            name="face head response frequency carrier").carrier
        freq_pad = n_omega_padded - n_omega
        z_blocks = jnp.pad(
            z, (0, freq_pad),
            constant_values=jnp.asarray(1.0j, dtype=jnp.complex128),
        ).reshape(-1, freq_block)
        inv_z_blocks = jnp.pad(inv_z, (0, freq_pad)).reshape(-1, freq_block)
        n_fb = int(z_blocks.shape[0])
        if pad_om:
            n_live_blocks = jnp.minimum(
                jnp.int32(n_fb),
                n_live_blocks * jnp.int32(max(1, base_freq_block // freq_block)),
            )

        mu_local = int(bra_mun_local.shape[-1]) if mun_is_nmu else int(bra_mun_local.shape[2])
        if int(bra_nmu_local.shape[-1]) != mu_local:
            raise ValueError(
                "head wing kernel: psi_mun/psi_nmu local mu tiles differ "
                f"({mu_local} vs {int(bra_nmu_local.shape[-1])}); the pair-tile "
                "contraction needs one mu partition on X and Y.")
        mu_block_ = min(int(mu_block), mu_local)
        n_blocks = -(-mu_local // mu_block_)
        p_side = int(mesh.shape[ax_x])

        align_x = [(r * p_side + y, ((r - y) % p_side) * p_side + y)
                   for r in range(p_side) for y in range(p_side)]
        align_y = [(x * p_side + r, x * p_side + ((r - x) % p_side))
                   for x in range(p_side) for r in range(p_side)]
        align_mun_x = [(r * p_side + x, x * p_side + ((r - x) % p_side))
                       for r in range(p_side) for x in range(p_side)]
        align_nmu_y = [(y * p_side + r, ((r - y) % p_side) * p_side + y)
                       for y in range(p_side) for r in range(p_side)]
        unalign_x = [(x * p_side + y, ((x + y) % p_side) * p_side + y)
                     for x in range(p_side) for y in range(p_side)]
        unalign_y = [(x * p_side + y, x * p_side + ((x + y) % p_side))
                     for x in range(p_side) for y in range(p_side)]
        swap_xy = [(x * p_side + y, y * p_side + x)
                   for x in range(p_side) for y in range(p_side)]
        shift_p1 = [(i, (i + 1) % p_side) for i in range(p_side)]

        def _block(a, start, axis, transpose_nmu=False):
            t = jax.lax.dynamic_slice_in_dim(a, start, mu_block_, axis=axis)
            t = with_layout_constraint(t, Layout(major_to_minor=tuple(range(t.ndim))))
            return jnp.transpose(t, (0, 2, 3, 1)) if transpose_nmu else t

        def _align(t, perm):
            return t if p_side == 1 else jax.lax.ppermute(t, (ax_x, ax_y), perm)

        ns = int(bra_mun_local.shape[2]) if mun_is_nmu else int(bra_mun_local.shape[1])
        fv = freq_block * n_vertex
        use_band_tiles = (bx_tile < nbx) or (by_tile < nby)
        use_direct = (k_block >= nk) and (not use_band_tiles)
        # Only materialize full-(nk, nbx, nby) pair tables and v_conj when all k and bands fit;
        # otherwise build O(k_block * bx_tile * by_tile) slices inside _k_step (prevents 172 GB/rank OOM).
        if use_direct:
            (dE, f_diff, transition, transition2,
             keep, surface_pair, keep2, surface_pair2) = _pair_block_tables(
                e_x, e_y, f_x, f_y, v_local, v_rev,
                s_x, s_y, d_x, d_y, v_x, v_y, qv_tile,
            )
            v_conj = jnp.conj(v_local)
            v_rev_conj = jnp.conj(v_rev) if dual else None
        else:
            dE = f_diff = transition = transition2 = None
            keep = surface_pair = keep2 = surface_pair2 = None
            v_conj = v_rev_conj = None

        def _contract_fv(bra_a, ket_a, t_f):
            """Fused ``(freq_block * n_vertex)`` batched GEMM, contracting the wider band axis first."""
            nk_loc = int(bra_a.shape[0])
            bi, bj = int(bra_a.shape[-1]), int(ket_a.shape[-1])
            if bi <= bj:
                t_mat = jnp.transpose(t_f, (2, 0, 1, 3, 4)).reshape(nk_loc, fv * bi, bj)
                k_mat = jnp.transpose(ket_a, (0, 3, 1, 2)).reshape(nk_loc, bj, ns * mu_block_)
                u = jnp.matmul(t_mat, k_mat).reshape(nk_loc, fv, bi, ns, mu_block_)
                km = jnp.einsum("ksmi,kfism->fkm", bra_a, u)
            else:
                b_mat = bra_a.reshape(nk_loc, ns * mu_block_, bi)
                t_mat = jnp.transpose(t_f, (2, 3, 0, 1, 4)).reshape(nk_loc, bi, fv * bj)
                u = jnp.matmul(b_mat, t_mat).reshape(nk_loc, ns, mu_block_, fv, bj)
                km = jnp.einsum("ksmfj,ksmj->fkm", u, ket_a)
            return km  # (fv, nk_loc, mu_block_)

        def _reduce_k(km, km_anti=None, cu=None, ca=None):
            if not classes:
                return jnp.sum(km, axis=1)[:, None, :]  # (fv, 1, mu_block_)
            cu_eff = class_u if cu is None else cu
            out = jnp.einsum("ck,fkm->fcm", cu_eff, km)
            if km_anti is not None:
                ca_eff = class_a if ca is None else ca
                out = out + jnp.einsum("ck,fkm->fcm", ca_eff, km_anti)
            return out

        def _freq_weights_for(z_block, inv_z_block, dE_p, fd_p, tr_p, kp_p, sp_p):
            weight = _head_wing_interband_weight(
                dE_p[None], fd_p[None], z_block[:, None, None, None],
                pref_inter, tr_p[None])
            if include_surface:
                weight = weight * kp_p[None] - (
                    pref_surface * inv_z_block[:, None, None, None] * sp_p[None])
            return weight

        def _eval_freq_stack(bx, ky, by, kx, *, mode: str):
            """Inner loop over live frequency blocks for fixed ring endpoints."""
            need_y = mode in ("y", "yz")
            need_z = mode in ("z", "yz")
            bx_c = jnp.conj(bx) if (need_y or dual or (use_anti and same_end and need_z)) else None
            ky_c = jnp.conj(ky) if (need_z or dual or (use_anti and same_end and need_y)) else None
            by_c = (ky_c if same_end else jnp.conj(by)) if ((use_anti or dual) and need_y) else None
            kx_c = (bx_c if same_end else jnp.conj(kx)) if ((use_anti or dual) and need_z) else None

            def _eval_node(z_blk, inv_z_blk):
                if use_direct:
                    w = _freq_weights_for(z_blk, inv_z_blk, dE, f_diff, transition, keep, surface_pair)
                    tc = v_conj[None] * w[:, None] if (need_y or use_anti) else None
                    tb = v_local[None] * w[:, None] if (need_z or use_anti) else None
                    if dual:
                        w2 = _freq_weights_for(z_blk, inv_z_blk, -dE, -f_diff, transition2, keep2, surface_pair2)
                        tc2 = v_rev_conj[None] * w2[:, None]
                        tb2 = v_rev[None] * w2[:, None]
                    if need_y:
                        km_y = _contract_fv(bx_c, ky, tc)
                        if dual:
                            km_y = km_y + _contract_fv(kx, by_c, tc2)
                    if need_z:
                        km_z = _contract_fv(bx, ky_c, tb)
                        if dual:
                            km_z = km_z + _contract_fv(kx_c, by, tb2)
                    if need_y:
                        if use_anti:
                            if same_end and need_z:
                                km_ya = km_z
                            else:
                                km_ya = _contract_fv(by_c, kx, jnp.swapaxes(tb, -1, -2))
                                if dual:
                                    km_ya = km_ya + _contract_fv(bx_c, ky, tb2)
                        else:
                            km_ya = None
                        y_fb = _reduce_k(km_y, km_ya).reshape(freq_block, n_vertex, n_class, mu_block_)
                    if need_z:
                        if use_anti:
                            if same_end and need_y:
                                km_za = km_y
                            else:
                                km_za = _contract_fv(by, kx_c, jnp.swapaxes(tc, -1, -2))
                                if dual:
                                    km_za = km_za + _contract_fv(bx, ky_c, tc2)
                        else:
                            km_za = None
                        z_fb = jnp.moveaxis(
                            _reduce_k(km_z, km_za).reshape(freq_block, n_vertex, n_class, mu_block_),
                            1, -1)  # (freq_block, n_class, mu_block_, n_vertex)
                    if mode == "yz":
                        return y_fb, z_fb
                    return y_fb if need_y else z_fb

                # Chunked k_block (and optional bx_tile x by_tile) scan so (tc, tb, tc2, tb2) never exceed TILE_BYTES.
                n_kb = -(-nk // k_block)
                need_k_mask = (nk % k_block) != 0
                kb_i32 = jnp.int32(k_block)
                max_k0 = jnp.int32(nk - k_block)
                k_offs = jnp.arange(k_block, dtype=jnp.int32)
                red_sh = (fv, n_class, mu_block_)
                zero_red = jnp.zeros(red_sh, dtype=jnp.complex128)
                k_init = (zero_red, zero_red) if mode == "yz" else zero_red

                def _eval_band_tile(
                    v_t, vr_t, e_xt, e_yt, f_xt, f_yt,
                    s_xt, s_yt, d_xt, d_yt, v_xt, v_yt, qv_t,
                    log2d_t, log2_t,
                    bx_t, ky_t, bx_c_t, ky_c_t, by_t, kx_t, by_c_t, kx_c_t,
                    cu_k, ca_k, valid_m, tile_valid_2d,
                ):
                    (dE_t, fd_t, tr_t, tr2_t,
                     kp_t, sp_t, kp2_t, sp2_t) = _pair_block_tables(
                        e_xt, e_yt, f_xt, f_yt, v_t, vr_t,
                        s_xt, s_yt, d_xt, d_yt, v_xt, v_yt, qv_t,
                        log2d=log2d_t, log2=log2_t,
                    )
                    w_t = _freq_weights_for(z_blk, inv_z_blk, dE_t, fd_t, tr_t, kp_t, sp_t)
                    if tile_valid_2d is not None:
                        w_t = jnp.where(tile_valid_2d[None], w_t, 0.0)
                    tc_t = jnp.conj(v_t)[None] * w_t[:, None] if (need_y or use_anti) else None
                    tb_t = v_t[None] * w_t[:, None] if (need_z or use_anti) else None
                    if dual:
                        w2_t = _freq_weights_for(z_blk, inv_z_blk, -dE_t, -fd_t, tr2_t, kp2_t, sp2_t)
                        if tile_valid_2d is not None:
                            w2_t = jnp.where(tile_valid_2d[None], w2_t, 0.0)
                        tc2_t = jnp.conj(vr_t)[None] * w2_t[:, None]
                        tb2_t = vr_t[None] * w2_t[:, None]
                    if need_y:
                        km_y = _contract_fv(bx_c_t, ky_t, tc_t)
                        if dual:
                            km_y = km_y + _contract_fv(kx_t, by_c_t, tc2_t)
                        if valid_m is not None:
                            km_y = jnp.where(valid_m, km_y, 0.0)
                    if need_z:
                        km_z = _contract_fv(bx_t, ky_c_t, tb_t)
                        if dual:
                            km_z = km_z + _contract_fv(kx_c_t, by_t, tb2_t)
                        if valid_m is not None:
                            km_z = jnp.where(valid_m, km_z, 0.0)
                    y_part = z_part = None
                    if need_y:
                        if use_anti:
                            if same_end and need_z:
                                km_ya = km_z
                            else:
                                km_ya = _contract_fv(by_c_t, kx_t, jnp.swapaxes(tb_t, -1, -2))
                                if dual:
                                    km_ya = km_ya + _contract_fv(bx_c_t, ky_t, tb2_t)
                                if valid_m is not None:
                                    km_ya = jnp.where(valid_m, km_ya, 0.0)
                        else:
                            km_ya = None
                        y_part = _reduce_k(km_y, km_ya, cu=cu_k, ca=ca_k)
                    if need_z:
                        if use_anti:
                            if same_end and need_y:
                                km_za = km_y
                            else:
                                km_za = _contract_fv(by_t, kx_c_t, jnp.swapaxes(tc_t, -1, -2))
                                if dual:
                                    km_za = km_za + _contract_fv(bx_t, ky_c_t, tc2_t)
                                if valid_m is not None:
                                    km_za = jnp.where(valid_m, km_za, 0.0)
                        else:
                            km_za = None
                        z_part = _reduce_k(km_z, km_za, cu=cu_k, ca=ca_k)
                    return y_part, z_part

                if use_band_tiles:
                    n_bx = -(-nbx // bx_tile)
                    n_by = -(-nby // by_tile)
                    need_bx_mask = (nbx % bx_tile) != 0
                    need_by_mask = (nby % by_tile) != 0
                    bx_offs = jnp.arange(bx_tile, dtype=jnp.int32)
                    by_offs = jnp.arange(by_tile, dtype=jnp.int32)
                    max_x0 = jnp.int32(nbx - bx_tile)
                    max_y0 = jnp.int32(nby - by_tile)

                def _k_step(acc, kb_idx):
                    k0 = kb_idx * kb_i32
                    ks = jnp.minimum(k0, max_k0)
                    valid_m = ((ks + k_offs) >= k0)[None, :, None] if need_k_mask else None
                    sl0 = lambda a: jax.lax.dynamic_slice_in_dim(a, ks, k_block, axis=0)
                    sl1 = lambda a: jax.lax.dynamic_slice_in_dim(a, ks, k_block, axis=1)
                    v_k = sl1(v_local)
                    vr_k = sl1(v_rev) if dual else None
                    e_xk, e_yk = sl0(e_x), sl0(e_y)
                    f_xk, f_yk = sl0(f_x), sl0(f_y)
                    s_xk = sl0(s_x) if include_surface else None
                    s_yk = sl0(s_y) if include_surface else None
                    d_xk = sl1(d_x) if include_surface else None
                    d_yk = sl1(d_y) if include_surface else None
                    v_xk = sl0(v_x) if include_surface else None
                    v_yk = sl0(v_y) if include_surface else None
                    qv_k = sl0(qv_tile) if include_surface else None
                    bx_k = sl0(bx) if (need_z or dual or use_anti) else None
                    ky_k = sl0(ky) if (need_y or dual or use_anti) else None
                    bx_c_k = sl0(bx_c) if bx_c is not None else None
                    ky_c_k = sl0(ky_c) if ky_c is not None else None
                    by_k = (ky_k if same_end else sl0(by)) if (use_anti or dual) else None
                    kx_k = (bx_k if same_end else sl0(kx)) if (use_anti or dual) else None
                    by_c_k = (ky_c_k if same_end else sl0(by_c)) if by_c is not None else None
                    kx_c_k = (bx_c_k if same_end else sl0(kx_c)) if kx_c is not None else None
                    cu_k = sl1(class_u) if classes else None
                    ca_k = sl1(class_a) if classes else None
                    if not use_band_tiles:
                        y_part, z_part = _eval_band_tile(
                            v_k, vr_k, e_xk, e_yk, f_xk, f_yk,
                            s_xk, s_yk, d_xk, d_yk, v_xk, v_yk, qv_k,
                            None, None,
                            bx_k, ky_k, bx_c_k, ky_c_k, by_k, kx_k, by_c_k, kx_c_k,
                            cu_k, ca_k, valid_m, None,
                        )
                        if mode == "yz":
                            return (acc[0] + y_part, acc[1] + z_part), None
                        return acc + (y_part if need_y else z_part), None

                    def _bt_step(bt_acc, tile_idx):
                        ix_b = tile_idx // jnp.int32(n_by)
                        iy_b = tile_idx % jnp.int32(n_by)
                        b0x = ix_b * jnp.int32(bx_tile)
                        b0y = iy_b * jnp.int32(by_tile)
                        xs = jnp.minimum(b0x, max_x0)
                        ys = jnp.minimum(b0y, max_y0)
                        vx_m = ((xs + bx_offs) >= b0x)[:, None] if need_bx_mask else None
                        vy_m = ((ys + by_offs) >= b0y)[None, :] if need_by_mask else None
                        if vx_m is not None and vy_m is not None:
                            tv_2d = (vx_m & vy_m)[None, :, :]
                        elif vx_m is not None:
                            tv_2d = jnp.broadcast_to(vx_m, (bx_tile, by_tile))[None, :, :]
                        elif vy_m is not None:
                            tv_2d = jnp.broadcast_to(vy_m, (bx_tile, by_tile))[None, :, :]
                        else:
                            tv_2d = None
                        sl_v = lambda a: jax.lax.dynamic_slice_in_dim(
                            jax.lax.dynamic_slice_in_dim(a, xs, bx_tile, axis=2), ys, by_tile, axis=3)
                        sl_2d = lambda a: jax.lax.dynamic_slice_in_dim(
                            jax.lax.dynamic_slice_in_dim(a, xs, bx_tile, axis=1), ys, by_tile, axis=2)
                        sl_x1 = lambda a: jax.lax.dynamic_slice_in_dim(a, xs, bx_tile, axis=1)
                        sl_y1 = lambda a: jax.lax.dynamic_slice_in_dim(a, ys, by_tile, axis=1)
                        sl_x2 = lambda a: jax.lax.dynamic_slice_in_dim(a, xs, bx_tile, axis=2)
                        sl_y2 = lambda a: jax.lax.dynamic_slice_in_dim(a, ys, by_tile, axis=2)
                        sl_x3 = lambda a: jax.lax.dynamic_slice_in_dim(a, xs, bx_tile, axis=3)
                        sl_y3 = lambda a: jax.lax.dynamic_slice_in_dim(a, ys, by_tile, axis=3)
                        y_p, z_p = _eval_band_tile(
                            sl_v(v_k),
                            sl_v(vr_k) if vr_k is not None else None,
                            sl_x1(e_xk), sl_y1(e_yk),
                            sl_x1(f_xk), sl_y1(f_yk),
                            sl_x1(s_xk) if s_xk is not None else None,
                            sl_y1(s_yk) if s_yk is not None else None,
                            sl_x2(d_xk) if d_xk is not None else None,
                            sl_y2(d_yk) if d_yk is not None else None,
                            sl_x1(v_xk) if v_xk is not None else None,
                            sl_y1(v_yk) if v_yk is not None else None,
                            sl_2d(qv_k) if qv_k is not None else None,
                            sl_2d(logical2d),
                            sl_2d(logical2) if dual else None,
                            sl_x3(bx_k) if bx_k is not None else None,
                            sl_y3(ky_k) if ky_k is not None else None,
                            sl_x3(bx_c_k) if bx_c_k is not None else None,
                            sl_y3(ky_c_k) if ky_c_k is not None else None,
                            sl_y3(by_k) if by_k is not None else None,
                            sl_x3(kx_k) if kx_k is not None else None,
                            sl_y3(by_c_k) if by_c_k is not None else None,
                            sl_x3(kx_c_k) if kx_c_k is not None else None,
                            cu_k, ca_k, valid_m, tv_2d,
                        )
                        if mode == "yz":
                            return (bt_acc[0] + y_p, bt_acc[1] + z_p), None
                        return bt_acc + (y_p if need_y else z_p), None

                    acc_out, _ = jax.lax.scan(
                        _bt_step, acc, jnp.arange(n_bx * n_by, dtype=jnp.int32), unroll=1,
                    )
                    return acc_out, None

                k_out, _ = jax.lax.scan(
                    _k_step, k_init, jnp.arange(n_kb, dtype=jnp.int32), unroll=1,
                )
                if mode == "yz":
                    y_fb = k_out[0].reshape(freq_block, n_vertex, n_class, mu_block_)
                    z_fb = jnp.moveaxis(
                        k_out[1].reshape(freq_block, n_vertex, n_class, mu_block_),
                        1, -1)
                    return y_fb, z_fb
                if need_y:
                    return k_out.reshape(freq_block, n_vertex, n_class, mu_block_)
                return jnp.moveaxis(
                    k_out.reshape(freq_block, n_vertex, n_class, mu_block_),
                    1, -1)

            if pad_om:
                y_sh_fb = (n_fb, freq_block, n_vertex, n_class, mu_block_)
                z_sh_fb = (n_fb, freq_block, n_class, mu_block_, n_vertex)
                if mode == "yz":
                    f_init = (jnp.zeros(y_sh_fb, jnp.complex128), jnp.zeros(z_sh_fb, jnp.complex128))
                    def _fi(bi, f_acc):
                        yf, zf = _eval_node(z_blocks[bi], inv_z_blocks[bi])
                        return f_acc[0].at[bi].set(yf), f_acc[1].at[bi].set(zf)
                    out = jax.lax.fori_loop(0, n_live_blocks, _fi, f_init)
                    return (out[0].reshape(n_omega_padded, n_vertex, n_class, mu_block_),
                            out[1].reshape(n_omega_padded, n_class, mu_block_, n_vertex))
                f_init = jnp.zeros(y_sh_fb if need_y else z_sh_fb, jnp.complex128)
                def _fi1(bi, f_acc):
                    return f_acc.at[bi].set(_eval_node(z_blocks[bi], inv_z_blocks[bi]))
                out = jax.lax.fori_loop(0, n_live_blocks, _fi1, f_init)
                if need_y:
                    return out.reshape(n_omega_padded, n_vertex, n_class, mu_block_)
                return out.reshape(n_omega_padded, n_class, mu_block_, n_vertex)

            _, out = jax.lax.scan(lambda _, node: (None, _eval_node(*node)), None, (z_blocks, inv_z_blocks), unroll=1)
            if mode == "yz":
                return (out[0].reshape(n_omega_padded, n_vertex, n_class, mu_block_),
                        out[1].reshape(n_omega_padded, n_class, mu_block_, n_vertex))
            if need_y:
                return out.reshape(n_omega_padded, n_vertex, n_class, mu_block_)
            return out.reshape(n_omega_padded, n_class, mu_block_, n_vertex)

        def _ring_pass(load_ends, *, mode: str, scatter_axis, sum_axis, unalign_perm):
            """Outer ``(mu_block, 2-D ring)`` pass with frequency loop inside."""
            both_yz = (mode == "yz")
            y_sh = (n_omega_padded, n_vertex, n_class, mu_local)
            z_sh = (n_omega_padded, n_class, mu_local, n_vertex)
            y_bsh = (n_omega_padded, n_vertex, n_class, mu_block_)
            z_bsh = (n_omega_padded, n_class, mu_block_, n_vertex)
            if both_yz:
                init_out = (jnp.zeros(y_sh, jnp.complex128), jnp.zeros(z_sh, jnp.complex128))
            else:
                init_out = jnp.zeros(y_sh if mode == "y" else z_sh, jnp.complex128)

            def _blk_step(acc, blk):
                start = jnp.minimum(blk * mu_block_, mu_local - mu_block_)
                bx0, ky0, by0, kx0 = load_ends(start)
                if p_side == 1:
                    blk_out = _eval_freq_stack(bx0, ky0, by0, kx0, mode=mode)
                else:
                    def _rstep(carry, _):
                        r_acc, bx, ky, by, kx = carry
                        part = _eval_freq_stack(
                            bx, ky, (ky if same_end else by), (bx if same_end else kx), mode=mode)
                        if both_yz:
                            r_acc = (jax.lax.ppermute(r_acc[0] + part[0], scatter_axis, shift_p1),
                                     jax.lax.ppermute(r_acc[1] + part[1], scatter_axis, shift_p1))
                        else:
                            r_acc = jax.lax.ppermute(r_acc + part, scatter_axis, shift_p1)
                        bx = jax.lax.ppermute(bx, ax_y, shift_p1)
                        ky = jax.lax.ppermute(ky, ax_x, shift_p1)
                        if need_extra_ends:
                            by = jax.lax.ppermute(by, ax_x, shift_p1)
                            kx = jax.lax.ppermute(kx, ax_y, shift_p1)
                        return (r_acc, bx, ky, by, kx), None

                    r_init = ((jnp.zeros(y_bsh, jnp.complex128), jnp.zeros(z_bsh, jnp.complex128))
                              if both_yz else jnp.zeros(y_bsh if mode == "y" else z_bsh, jnp.complex128))
                    by_init = by0 if need_extra_ends else None
                    kx_init = kx0 if need_extra_ends else None
                    (r_fin, _, _, _, _), _ = jax.lax.scan(
                        _rstep, (r_init, bx0, ky0, by_init, kx_init), None, length=p_side, unroll=1)
                    finish = lambda r: ordered_psum(
                        jax.lax.ppermute(r, (ax_x, ax_y), unalign_perm), sum_axis)
                    blk_out = (finish(r_fin[0]), finish(r_fin[1])) if both_yz else finish(r_fin)
                if both_yz:
                    return (jax.lax.dynamic_update_slice_in_dim(acc[0], blk_out[0], start, axis=3),
                            jax.lax.dynamic_update_slice_in_dim(acc[1], blk_out[1], start, axis=2)), None
                dim = 3 if mode == "y" else 2
                return jax.lax.dynamic_update_slice_in_dim(acc, blk_out, start, axis=dim), None

            out, _ = jax.lax.scan(_blk_step, init_out, jnp.arange(n_blocks, dtype=jnp.int32), unroll=1)
            return out

        if share_yz:
            def _load_shared(start):
                bx0 = _align(_block(bra_nmu_local, start, 3, True), align_y)
                if mun_is_nmu:
                    ky0 = _align(_block(ket_mun_local, start, 3, True), align_nmu_y)
                else:
                    ky0 = _align(_block(ket_mun_local, start, 2, False), align_x)
                if not need_extra_ends:
                    return bx0, ky0, ky0, bx0
                if mun_is_nmu:
                    by0 = _align(_block(bra_mun_local, start, 3, True), align_nmu_y)
                else:
                    by0 = _align(_block(bra_mun_local, start, 2, False), align_x)
                kx0 = _align(_block(ket_nmu_local, start, 3, True), align_y)
                return bx0, ky0, by0, kx0

            Y_x, Z_x = _ring_pass(
                _load_shared, mode="yz", scatter_axis=ax_x, sum_axis=ax_y, unalign_perm=unalign_x)
            Z_y = Z_x if p_side == 1 else jax.lax.ppermute(Z_x, (ax_x, ax_y), swap_xy)
        else:
            def _load_y(start):
                if mun_is_nmu:
                    bra_b = _block(bra_mun_local, start, 3, True)
                    ket_b = bra_b if same_end else _block(ket_mun_local, start, 3, True)
                    bx0 = _align(bra_b, align_y)
                    ky0 = _align(ket_b, align_nmu_y)
                    if not need_extra_ends:
                        return bx0, ky0, ky0, bx0
                    return bx0, ky0, _align(bra_b, align_nmu_y), _align(ket_b, align_y)
                bra_b = _block(bra_mun_local, start, 2, False)
                ket_b = bra_b if same_end else _block(ket_mun_local, start, 2, False)
                bx0 = _align(bra_b, align_mun_x)
                ky0 = _align(ket_b, align_x)
                if not need_extra_ends:
                    return bx0, ky0, ky0, bx0
                return bx0, ky0, _align(bra_b, align_x), _align(ket_b, align_mun_x)

            def _load_z(start):
                bra_b = _block(bra_nmu_local, start, 3, True)
                ket_b = bra_b if same_end else _block(ket_nmu_local, start, 3, True)
                bx0 = _align(bra_b, align_y)
                ky0 = _align(ket_b, align_nmu_y)
                if not need_extra_ends:
                    return bx0, ky0, ky0, bx0
                return bx0, ky0, _align(bra_b, align_nmu_y), _align(ket_b, align_y)

            Y_x = _ring_pass(
                _load_y, mode="y", scatter_axis=ax_x, sum_axis=ax_y, unalign_perm=unalign_x)
            Z_y = _ring_pass(
                _load_z, mode="z", scatter_axis=ax_y, sum_axis=ax_x, unalign_perm=unalign_y)

        Y_x = Y_x[:n_omega]
        Z_y = Z_y[:n_omega]
        if do_transport:
            from gw.centroid_k_unfold import CentroidKUnfoldPlan
            move = CentroidKUnfoldPlan.transport_classes
            return (move(Y_x, t_perm, class_axis=2, mu_axis=3, mesh_axis="x",
                         mix=t_mix, mix_axis=1),
                    move(Z_y, t_perm, class_axis=1, mu_axis=2, mesh_axis="y",
                         mix=t_mix, mix_axis=3))
        if not classes:
            return Y_x[:, :, 0], Z_y[:, 0]
        return Y_x, Z_y

    eff_mun_spec = nmu_spec if mun_is_nmu else mun_spec
    sm = shard_map(
        _local,
        mesh=mesh,
        in_specs=(
            P(None, None, "x", "y"),   # v_local
            eff_mun_spec,              # bra_mun_local
            eff_mun_spec,              # ket_mun_local
            nmu_spec,                  # bra_nmu_local
            nmu_spec,                  # ket_nmu_local
            P(None, None),             # energies (nk, nb_full), replicated
            P(None, None),             # occupations
            P(None, None),             # surface_weight
            P(None),                   # omegas
            P(),
            P(),
            P(),
        ) + ((P(None, None, "x", "y"),) if dual else ())
          + ((P(), P(), P(), P(None, "x", "y")) if include_surface else ())
          + ((P(None, None), P(None, None)) if classes else ())
          + ((P(None, None), P()) if do_transport else ())
          + ((P(),) if pad_om else ()),
        out_specs=((P(None, None, "x"), P(None, "y", None)) if (not classes or do_transport)
                   else (P(None, None, None, "x"), P(None, None, "y", None))),
        check_vma=False,
    )
    kernel = jax.jit(sm)
    _KERNEL_CACHE[key] = kernel
    return kernel


def static_head_wings_host(response, mesh: Mesh):
    """The ω = 0 direct head tensor and its two ISDF wings on the host, or None.

    ``response`` is an :class:`IterationHeadResponse` built with wings.  Returns
    ``{"S_direct": (3, 3), "L": (3, μ_carrier), "R": (μ_carrier, 3)}``, the
    ω = 0 rows of ``S_direct``, ``Y_x`` and ``Z_y`` (in the run's μ basis), or
    ``None`` without wings or without an ω = 0 sample.  These are the q → 0
    quantities of ``docs/theory/bgw_epsmat_export.md`` §5 (E9): the left wing
    is the q-linear G = 0 row of the ISDF polarizability,
    ``χ₀(0, G) = −Σ_μ (q·L)_μ conj(ζ̃_μ(G))``.  Replication is bounded by the
    small dimension: 3 · μ · 16 B per wing (86 kB at μ = 1800), one read.
    """
    if response is None or response.Y_x is None or response.Z_y is None:
        return None
    omegas = np.asarray(response.omegas, dtype=np.complex128).reshape(-1)
    hit = np.flatnonzero(np.abs(omegas) <= 1.0e-14)
    if hit.size == 0:
        return None
    i = int(hit[0])
    rep = NamedSharding(mesh, P())
    S_all = response.S_direct
    if not isinstance(S_all, jax.Array):
        S_all = device_put_process_local(np.asarray(S_all, dtype=np.complex128), rep)
    rows = _slice_head_row_kernel(mesh)(
        response.Y_x, response.Z_y, S_all,
        device_put_process_local(np.int32(i), rep))
    from common.host_read import host_tree
    L, R, S = host_tree(rows)
    return {"S_direct": np.asarray(S, dtype=np.complex128),
            "L": np.asarray(L, dtype=np.complex128),
            "R": np.asarray(R, dtype=np.complex128)}


def head_wings_sharded(
    velocity_cart,
    wfns,
    energies_kn_ry,
    occupations_kn,
    omegas_ry,
    *,
    mesh: Mesh,
    nb_logical: int,
    nk_tot: int,
    nspin: int,
    nspinor: int,
    eta_ry: float = 0.0,
    surface_weight_kn=None,
    body_bra_wfns=None,
    body_ket_wfns=None,
    pair_split: "MetalPairSplit | None" = None,
    nb_rows_logical: int | None = None,
    v_is_parent_indexed: bool = False,
    pre_sliced_v: tuple | None = None,
):
    """Contract energy-scaled velocity jets with centroid vertices on canonical faces or parents.

    A metal (``surface_weight_kn``) passes the :class:`MetalPairSplit` its
    S and D kernels use; the wings split its pairs the same way
    (:func:`_head_wing_kernel_face`).  Rectangular Hermitian ``velocity_cart``
    of shape ``(3, nk, row_carrier, col_carrier)`` is supported whenever every
    occupied / partially-occupied state lies strictly inside ``[0, nb_rows_logical)``.
    When ``v_is_parent_indexed=True`` on a parents-only bundle, ``velocity_cart``
    already holds only the parent rows in ``classes.parent_rows`` order (zero
    full-BZ unfold or k-row re-gather).
    """
    if getattr(wfns, "layout", None) not in ("face", "axis"):
        raise ValueError("head_wings_sharded requires a canonical face or axis layout")
    if (surface_weight_kn is None) != (pair_split is None):
        raise ValueError(
            "head_wings_sharded: a metallic wing takes both the Fermi-surface "
            "table and the metal pair split of its S and D kernels "
            "(metal_intraband_model), an insulating wing neither")
    if pair_split is None:
        split = None
    else:
        var_h = getattr(pair_split, "var_host", None)
        qv_dev = getattr(pair_split, "q_v", None)
        split = (
            np.asarray(pair_split.diag_host, dtype=np.float64),
            np.asarray(pair_split.moment, dtype=np.float64),
            None if var_h is None else np.asarray(var_h, dtype=np.float64),
            qv_dev,
        )
    return _head_wings_sharded_face(
        velocity_cart, wfns, energies_kn_ry, occupations_kn, omegas_ry,
        mesh=mesh, nb_logical=nb_logical, nk_tot=nk_tot, nspin=nspin,
        nspinor=nspinor, eta_ry=eta_ry, surface_weight_kn=surface_weight_kn,
        body_bra_wfns=body_bra_wfns, body_ket_wfns=body_ket_wfns,
        metal_split=split, nb_rows_logical=nb_rows_logical,
        v_is_parent_indexed=bool(v_is_parent_indexed),
        pre_sliced_v=pre_sliced_v)


def _head_wings_sharded_face(
    velocity_cart,
    wfns,
    energies_kn_ry,
    occupations_kn,
    omegas_ry,
    *,
    mesh: Mesh,
    nb_logical: int,
    nk_tot: int,
    nspin: int,
    nspinor: int,
    eta_ry: float = 0.0,
    surface_weight_kn=None,
    body_bra_wfns=None,
    body_ket_wfns=None,
    metal_split=None,
    nb_rows_logical: int | None = None,
    _classes=None,
    _transport=None,
    _v_k_rows=None,
    v_is_parent_indexed: bool = False,
    pre_sliced_v: tuple | None = None,
):
    """Contract the face wings, or on parents-only storage the parents' own.

    Parents-only storage (``wfns.green_parent``, no full-k faces): no child
    face is formed.  A child's density vertex is its parent's at the source
    centroid (conjugated, i.e. ``rho_ji``, on an antiunitary row: the spin
    action and the Bloch phase cancel in ``psi^dagger psi``) and its velocity
    is the polar time-odd image of its parent's (``symmetry_maps.
    unfold_file_wedge_polar_matrix``, conjugated on an antiunitary row), so
    ``Y_child = F Y_parent[perm(mu)]`` with the antiunitary rows' parent
    contraction reading the transposed pair weight.  Each parent is
    contracted once per operation class it feeds and the classes are
    transported once (:meth:`CentroidKUnfoldPlan.operation_classes`).
    """
    if (getattr(wfns, "layout", None) in ("face", "axis")
            and wfns.psi_mun is None and wfns.psi_nmu is None
            and getattr(wfns, "green_parent", None) is not None):
        if body_bra_wfns is not None or body_ket_wfns is not None:
            raise ValueError(
                "head_wings_sharded(layout='face'): separately supplied "
                "endpoint bundles are not combined with parents-only storage.")
        carrier = wfns.green_parent
        classes = carrier.plan.operation_classes()
        v_all = (velocity_cart if isinstance(velocity_cart, jax.Array) and velocity_cart.dtype == jnp.complex128
                 else jnp.asarray(velocity_cart, dtype=jnp.complex128))
        if int(v_all.shape[0]) != 3:
            raise ValueError(
                "GATE parent_head_wing_vertex: got a width-"
                f"{int(v_all.shape[0])} vertex on parents-only storage; want "
                "the width-3 Cartesian velocity; why: the parent transport "
                "rotates a polar time-odd vector, and a width-8 (a,I) jet has "
                "no typed action here.")
        parent_rows = np.asarray(classes.parent_rows, dtype=np.int32)
        if v_is_parent_indexed and int(v_all.shape[1]) != int(parent_rows.size):
            raise ValueError(
                f"head_wings_sharded(v_is_parent_indexed=True): velocity has "
                f"{int(v_all.shape[1])} k-rows, expected {int(parent_rows.size)} parents.")
        parents = _parent_face(carrier, wfns.slices)
        def take_host(a):
            if a is None:
                return None
            arr = np.asarray(jax.device_get(a) if isinstance(a, jax.Array) else a, dtype=np.float64)
            if v_is_parent_indexed and int(arr.shape[0]) == int(parent_rows.size):
                return arr
            return arr[parent_rows]
        mix = np.asarray(carrier.plan.sym.cartesian_action(
            classes.ops, axial=False, time_odd=True), dtype=np.float64)
        parent_metal_split = None
        if metal_split is not None:
            ms_diag = (
                metal_split[0]
                if (v_is_parent_indexed and int(metal_split[0].shape[1]) == int(parent_rows.size))
                else metal_split[0][:, parent_rows]
            )
            ms_var = (
                None if len(metal_split) < 3 or metal_split[2] is None else (
                    metal_split[2]
                    if (v_is_parent_indexed and int(metal_split[2].shape[0]) == int(parent_rows.size))
                    else metal_split[2][parent_rows]
                )
            )
            ms_qv = None if len(metal_split) < 4 else metal_split[3]
            parent_metal_split = (ms_diag, metal_split[1], ms_var, ms_qv)
        return _head_wings_sharded_face(
            v_all, parents, take_host(energies_kn_ry),
            take_host(occupations_kn), omegas_ry, mesh=mesh, nb_logical=nb_logical,
            nk_tot=nk_tot, nspin=nspin, nspinor=nspinor, eta_ry=eta_ry,
            surface_weight_kn=take_host(surface_weight_kn),
            nb_rows_logical=nb_rows_logical, _classes=classes,
            _transport=(np.asarray(classes.local_perm, dtype=np.int32), mix),
            _v_k_rows=None if v_is_parent_indexed else parent_rows,
            pre_sliced_v=pre_sliced_v,
            metal_split=parent_metal_split)

    bra_wfns = wfns if body_bra_wfns is None else body_bra_wfns
    ket_wfns = wfns if body_ket_wfns is None else body_ket_wfns

    face_shapes = None
    for endpoint_name, endpoint in (
            ("wfns", wfns), ("body_bra_wfns", bra_wfns),
            ("body_ket_wfns", ket_wfns)):
        if getattr(endpoint, "layout", None) != wfns.layout:
            raise ValueError(
                f"head_wings_sharded(layout='face'): {endpoint_name}.layout "
                f"must be 'face', got {getattr(endpoint, 'layout', None)!r}")
        if endpoint.psi_nmu is None:
            raise ValueError(
                f"head_wings_sharded(layout='face') requires "
                f"{endpoint_name}.psi_nmu (got None)")
        nk_nmu, n_nmu, s_nmu, mu_y = endpoint.psi_nmu.shape
        if endpoint.psi_mun is not None:
            nk_mun, s_mun, mu_x, n_mun = endpoint.psi_mun.shape
            if nk_mun != nk_nmu or s_mun != s_nmu or n_mun != n_nmu:
                raise ValueError(
                    f"head_wings_sharded(layout='face'): {endpoint_name} face "
                    f"axes disagree: psi_mun={endpoint.psi_mun.shape}, "
                    f"psi_nmu={endpoint.psi_nmu.shape}")
        else:
            nk_mun, s_mun, mu_x, n_mun = nk_nmu, s_nmu, mu_y, n_nmu
        shapes = (int(nk_mun), int(s_mun), int(mu_x), int(n_mun),
                  int(nk_nmu), int(n_nmu), int(s_nmu), int(mu_y))
        if (tuple(endpoint.enk.shape) != (nk_mun, n_mun)
                or tuple(endpoint.occ.shape) != (nk_mun, n_mun)):
            raise ValueError(
                f"head_wings_sharded(layout='face'): {endpoint_name} "
                f"energy/occupation shapes {endpoint.enk.shape}/"
                f"{endpoint.occ.shape} do not match its face k/band axes "
                f"{(nk_mun, n_mun)}")
        if endpoint.slices != wfns.slices:
            raise ValueError(
                f"head_wings_sharded(layout='face'): {endpoint_name}.slices "
                "does not match wfns.slices")
        if face_shapes is None:
            face_shapes = shapes
        elif shapes != face_shapes:
            raise ValueError(
                f"head_wings_sharded(layout='face'): {endpoint_name} face "
                f"shapes {shapes} do not match wfns face shapes "
                f"{face_shapes}")
    mun_is_nmu = (bra_wfns.psi_mun is None) or (ket_wfns.psi_mun is None)

    v = (velocity_cart if isinstance(velocity_cart, jax.Array) and velocity_cart.dtype == jnp.complex128
         else jnp.asarray(velocity_cart, dtype=jnp.complex128))
    e = np.asarray(jax.device_get(energies_kn_ry) if isinstance(energies_kn_ry, jax.Array) else energies_kn_ry, dtype=np.float64)
    f = np.asarray(jax.device_get(occupations_kn) if isinstance(occupations_kn, jax.Array) else occupations_kn, dtype=np.float64)
    omega_np = np.atleast_1d(np.asarray(
        jax.device_get(omegas_ry) if isinstance(omegas_ry, jax.Array) else omegas_ry,
        dtype=np.complex128))
    nk_v_eff = int(_v_k_rows.size) if _v_k_rows is not None else int(v.shape[1])
    if (v.ndim != 4 or int(v.shape[0]) not in _HEAD_VERTEX_WIDTHS
            or not (0 < int(v.shape[2]) <= int(v.shape[3]))):
        raise ValueError(
            "velocity_cart must be (n_vertex,nk,nb_rows,nb) with canonical "
            f"n_vertex in {_HEAD_VERTEX_WIDTHS} and 0 < nb_rows <= nb; got {v.shape}.")
    if e.shape != f.shape or tuple(e.shape) != (nk_v_eff, int(v.shape[3])):
        raise ValueError(
            f"energy/occupation shapes {e.shape}/{f.shape} do not match "
            f"velocity (nk,nb)={(nk_v_eff, int(v.shape[3]))}.")
    is_rect = (int(v.shape[2]) < int(v.shape[3])
               or (nb_rows_logical is not None and int(nb_rows_logical) < int(nb_logical)))
    nb_rows_eff = (min(int(nb_logical), int(v.shape[2]))
                   if nb_rows_logical is None else int(nb_rows_logical))
    if is_rect:
        if int(v.shape[0]) != 3:
            raise ValueError(
                "rectangular velocity_cart is admitted only for Hermitian "
                f"width-3 Cartesian velocity; got width {int(v.shape[0])}.")
        if not (0 < nb_rows_eff <= int(v.shape[2])):
            raise ValueError(
                f"need 0 < nb_rows_logical <= stored rows, got "
                f"{nb_rows_eff}, {int(v.shape[2])}.")
    nk_nmu, n_nmu, s_nmu, _mu_y = wfns.psi_nmu.shape
    if wfns.psi_mun is not None:
        nk_mun, s_mun, _mu_x, n_mun = wfns.psi_mun.shape
        if nk_mun != nk_v_eff or nk_nmu != nk_v_eff:
            raise ValueError(
                "centroid wavefunction k axis does not match the velocity")
        if s_mun != s_nmu:
            raise ValueError(
                f"psi_mun/psi_nmu spinor axes disagree: {s_mun} vs {s_nmu}")
        if n_mun != n_nmu:
            raise ValueError(
                f"psi_mun/psi_nmu band extents disagree: {n_mun} vs {n_nmu}")
    elif nk_nmu != nk_v_eff:
        raise ValueError(
            "centroid wavefunction k axis does not match the velocity")
    nb_full = int(n_nmu)
    if nb_full < int(v.shape[-1]):
        raise ValueError("centroid wavefunctions do not cover the head manifold")
    include_surface = surface_weight_kn is not None
    if is_rect and include_surface:
        raise ValueError(
            "rectangular velocity_cart is not supported with metallic "
            "surface_weight_kn/pair_split; build square dipole.h5 for metals.")
    surface = (
        np.asarray(jax.device_get(surface_weight_kn) if isinstance(surface_weight_kn, jax.Array) else surface_weight_kn, dtype=np.float64)
        if include_surface else np.zeros(e.shape, np.float64))
    if surface.shape != e.shape:
        raise ValueError(
            f"surface_weight_kn shape {surface.shape} does not match {e.shape}.")
    v, e, f, surface = _pad_head_band_manifold(
        v, e, f, surface, mesh=mesh, width=nb_full, place_tables=True,
        pad_v_to_width=(not is_rect))
    replicated = NamedSharding(mesh, P())
    split_base = ()
    qv_source = None
    mom_dev = None
    if include_surface:
        if int(v.shape[0]) != 3:
            raise ValueError(
                "the metallic wing splits pairs on the width-3 Cartesian "
                f"velocity; got a width-{int(v.shape[0])} vertex")
        diag = np.zeros((3, nk_v_eff, nb_full), dtype=np.float64)
        width = min(nb_full, int(metal_split[0].shape[-1]))
        diag[:, :, :width] = metal_split[0][:, :, :width]
        var_arr = np.zeros((nk_v_eff, nb_full), dtype=np.float64)
        if len(metal_split) >= 3 and metal_split[2] is not None:
            w_v = min(nb_full, int(metal_split[2].shape[-1]))
            var_arr[:, :w_v] = metal_split[2][:, :w_v]
        mom_dev = device_put_process_local_cached(
            np.asarray(metal_split[1], dtype=np.float64), replicated)
        split_base = (
            device_put_process_local(diag, replicated),
            device_put_process_local(var_arr, replicated),
            mom_dev,
        )
        qv_source = metal_split[3] if len(metal_split) >= 4 else None
    spin_denominator = (
        float(max(int(nspin), 1)) * float(max(int(nspinor), 1)))
    pref_inter = 4.0 / (float(nk_tot) * spin_denominator)
    pref_surface = 2.0 / (float(nk_tot) * spin_denominator)
    class_args = ()
    if _classes is not None:
        anti = np.asarray(_classes.antiunitary, dtype=bool)[:, None]
        rep2 = NamedSharding(mesh, P(None, None))
        class_args = tuple(device_put_process_local_cached(
            np.where(mask, _classes.counts, 0.0).astype(np.complex128), rep2)
            for mask in (~anti, anti))
    do_transport = _transport is not None and _classes is not None
    transport_args = ()
    if do_transport:
        t_perm_np, t_mix_np = _transport
        transport_args = (
            device_put_process_local_cached(t_perm_np, NamedSharding(mesh, P(None, None))),
            device_put_process_local_cached(t_mix_np, replicated),
        )
    with_anti = _classes is not None and bool(np.any(_classes.antiunitary))
    same_end = bra_wfns is ket_wfns
    n_occ_hi, n_unocc_lo = _active_occupation_windows(
        f, int(nb_logical), surface if include_surface else None)
    if is_rect and n_occ_hi > nb_rows_eff:
        raise ValueError(
            f"rectangular velocity_cart covers rows [0,{nb_rows_eff}) but "
            f"occupied/partially-occupied states reach band {n_occ_hi}; "
            f"regenerate dipole.h5 with --dipole-band-rows >= {n_occ_hi}.")
    ax_x, ax_y = _mesh_xy(mesh)
    p_side = int(mesh.shape[ax_x])
    n_classes = 0 if _classes is None else int(_classes.ops.size)
    out_has_classes = bool(n_classes) and not do_transport
    mu_tot = int(bra_wfns.psi_nmu.shape[3]) if mun_is_nmu else int(bra_wfns.psi_mun.shape[2])
    n_omega_i = int(omega_np.shape[0])
    n_vert_i = int(v.shape[0])
    if n_occ_hi == 0 or n_unocc_lo >= int(nb_logical):
        y_sh = ((n_omega_i, n_vert_i, mu_tot) if not out_has_classes
                else (n_omega_i, n_vert_i, n_classes, mu_tot))
        z_sh = ((n_omega_i, mu_tot, n_vert_i) if not out_has_classes
                else (n_omega_i, n_classes, mu_tot, n_vert_i))
        y_spec = P(None, None, "x") if not out_has_classes else P(None, None, None, "x")
        z_spec = P(None, "y", None) if not out_has_classes else P(None, None, "y", None)
        return (device_put_process_local(np.zeros(y_sh, np.complex128), NamedSharding(mesh, y_spec)),
                device_put_process_local(np.zeros(z_sh, np.complex128), NamedSharding(mesh, z_spec)))
    from runtime.padding import padded_axis
    n_occ_pad = padded_axis(n_occ_hi, p_side, name="head occ bands").carrier
    n_unocc_len = int(nb_logical) - n_unocc_lo
    n_unocc_pad = padded_axis(n_unocc_len, p_side, name="head unocc bands").carrier
    w_cap = _head_omega_carrier(n_omega_i)
    omega_pad_np = (omega_np if n_omega_i == w_cap
                    else np.pad(omega_np, (0, w_cap - n_omega_i), constant_values=1.0j))
    omega_dev = device_put_process_local(omega_pad_np, NamedSharding(mesh, P(None)))
    n_live_blocks_dev = device_put_process_local_cached(
        np.int32((n_omega_i + _HEAD_WING_FREQUENCY_BLOCK - 1) // _HEAD_WING_FREQUENCY_BLOCK),
        replicated)
    pref_inter_a = device_put_process_local_cached(np.complex128(pref_inter), replicated)
    pref_surface_a = device_put_process_local_cached(np.complex128(pref_surface), replicated)
    eta_a = device_put_process_local_cached(np.float64(eta_ry), replicated)
    mu_loc = -(-mu_tot // p_side)
    if is_rect or (2 * n_occ_pad * n_unocc_pad < nb_full * nb_full):
        # Fuse (occ, unocc) and its partner (unocc, occ) into ONE 2-D ring scan:
        # 1 giant XLA compile instead of 2 and half the ring traffic; mask the
        # Fermi-surface overlap box once on the partner rectangle.
        # For rectangular Hermitian velocity_cart, v_uo^T = conj(v_ou) directly.
        if (pre_sliced_v is not None and _v_k_rows is None
                and pre_sliced_v[2:] == (0, n_occ_hi, n_occ_pad, n_unocc_lo, n_unocc_len, n_unocc_pad)
                and int(pre_sliced_v[0].shape[1]) == nk_v_eff):
            v_ou, v_uo_t = pre_sliced_v[0], pre_sliced_v[1]
        elif _v_k_rows is not None:
            r_dev = device_put_process_local_cached(_v_k_rows, NamedSharding(mesh, P(None)))
            slicer_k = (_v_window_hermitian_pair_slicer_krows if is_rect
                        else _v_window_pair_slicer_krows)
            v_ou, v_uo_t = slicer_k(
                mesh, 0, n_occ_hi, n_occ_pad, n_unocc_lo, n_unocc_len, n_unocc_pad)(v, r_dev)
        else:
            slicer = (_v_window_hermitian_pair_slicer if is_rect
                      else _v_window_pair_slicer)
            v_ou, v_uo_t = slicer(
                mesh, 0, n_occ_hi, n_occ_pad, n_unocc_lo, n_unocc_len, n_unocc_pad)(v)
        if include_surface:
            if qv_source is not None:
                qv_fit = _fit_qv_width(mesh, nb_full)(qv_source)
                if _v_k_rows is not None:
                    qv_tile = _qv_window_slicer_krows(
                        mesh, 0, n_occ_hi, n_occ_pad, n_unocc_lo, n_unocc_len, n_unocc_pad)(qv_fit, r_dev)
                else:
                    qv_tile = _qv_window_slicer(
                        mesh, 0, n_occ_hi, n_occ_pad, n_unocc_lo, n_unocc_len, n_unocc_pad)(qv_fit)
            else:
                qv_tile = _raw_qv_kernel(mesh)(v_ou, mom_dev)
            split_args = (*split_base, qv_tile)
        else:
            split_args = ()
        use_unsliced_psi = (wfns.layout == "axis")
        if use_unsliced_psi:
            bn_o = bra_wfns.psi_nmu
            bm_u = bra_wfns.psi_nmu if mun_is_nmu else bra_wfns.psi_mun
            kn_o = bn_o if same_end else ket_wfns.psi_nmu
            km_u = bm_u if same_end else (ket_wfns.psi_nmu if mun_is_nmu else ket_wfns.psi_mun)
        else:
            sl_psi = _psi_ou_slicer(
                mesh, wfns.layout, n_occ_hi, n_occ_pad, n_unocc_lo, n_unocc_len, n_unocc_pad,
                single_face=mun_is_nmu)
            bn_o, bm_u = sl_psi(
                bra_wfns.psi_nmu, bra_wfns.psi_nmu if mun_is_nmu else bra_wfns.psi_mun)
            kn_o, km_u = (
                (bn_o, bm_u) if same_end
                else sl_psi(ket_wfns.psi_nmu, ket_wfns.psi_nmu if mun_is_nmu else ket_wfns.psi_mun)
            )
        n_ends_ring = 2 if same_end else 4
        mu_block = head_wing_mu_block(
            mu_local=mu_loc, nk=int(bra_wfns.psi_nmu.shape[0]),
            ns=int(bra_wfns.psi_nmu.shape[2]),
            nb_full=max(n_occ_pad, n_unocc_pad), n_ends=n_ends_ring)
        ex_box = ((n_unocc_lo, n_occ_hi, n_unocc_lo, n_occ_hi)
                  if n_unocc_lo < n_occ_hi else None)
        Y_out, Z_out = _head_wing_kernel_face(
            mesh, nb_logical=int(nb_logical), include_surface=bool(include_surface),
            mu_block=mu_block, layout=wfns.layout, classes=n_classes, anti=with_anti,
            x_window=(0, n_occ_hi), y_window=(n_unocc_lo, int(nb_logical)),
            exclude_box=ex_box, share_yz_ring=True, same_endpoints=same_end,
            dual_rect=True, padded_omega=True, transport=do_transport,
            mun_is_nmu=mun_is_nmu, unsliced_psi=use_unsliced_psi)(
                v_ou, bm_u, km_u, bn_o, kn_o, e, f, surface, omega_dev,
                pref_inter_a, pref_surface_a, eta_a, v_uo_t,
                *split_args, *class_args, *transport_args, n_live_blocks_dev)
    else:
        if _v_k_rows is not None:
            r_dev = device_put_process_local_cached(_v_k_rows, NamedSharding(mesh, P(None)))
            v = _take_v_krows(mesh)(v, r_dev)
        if include_surface:
            if qv_source is not None:
                qv_fit = _fit_qv_width(mesh, nb_full)(qv_source)
                qv_tile = _take_qv_krows(mesh)(qv_fit, r_dev) if _v_k_rows is not None else qv_fit
            else:
                qv_tile = _raw_qv_kernel(mesh)(v, mom_dev)
            split_args = (*split_base, qv_tile)
        else:
            split_args = ()
        n_ends_ring = 2 if (not with_anti or same_end) else 4
        mu_block = head_wing_mu_block(
            mu_local=mu_loc, nk=int(bra_wfns.psi_nmu.shape[0]),
            ns=int(bra_wfns.psi_nmu.shape[2]), nb_full=nb_full, n_ends=n_ends_ring)
        bra_mun_arg = bra_wfns.psi_nmu if mun_is_nmu else bra_wfns.psi_mun
        ket_mun_arg = ket_wfns.psi_nmu if mun_is_nmu else ket_wfns.psi_mun
        Y_out, Z_out = _head_wing_kernel_face(
            mesh, nb_logical=int(nb_logical),
            include_surface=bool(include_surface), mu_block=mu_block, layout=wfns.layout,
            classes=n_classes, anti=with_anti,
            share_yz_ring=True, same_endpoints=same_end,
            padded_omega=True, transport=do_transport,
            mun_is_nmu=mun_is_nmu)(
                v, bra_mun_arg, ket_mun_arg,
                bra_wfns.psi_nmu, ket_wfns.psi_nmu,
                e, f, surface, omega_dev,
                pref_inter_a, pref_surface_a, eta_a,
                *split_args, *class_args, *transport_args, n_live_blocks_dev)
    if n_omega_i < w_cap:
        return _trim_wings_omega(mesh, n_omega_i, out_has_classes)(Y_out, Z_out)
    return Y_out, Z_out


def _parent_face(carrier, slices):
    """The raw-parent carrier as a face bundle whose k axis is the parents."""
    from types import SimpleNamespace
    return SimpleNamespace(
        layout=carrier.layout, psi_mun=carrier.psi_mun, psi_nmu=carrier.psi_nmu,
        enk=carrier.enk, occ=carrier.occ, slices=slices)


def _static_surface_operands(wfns, surface_weight_kn, *, nb_logical: int):
    """``(face, weight, plan, classes)`` of the static row (pure host NumPy, 0 compiles)."""
    surface = np.asarray(
        jax.device_get(surface_weight_kn)
        if isinstance(surface_weight_kn, jax.Array) else surface_weight_kn,
        dtype=np.float64)
    if surface.ndim != 2:
        raise ValueError(
            f"static head surface weights must be (nk,nb), got {surface.shape}")
    classes = plan = None
    if (wfns.psi_mun is None and wfns.psi_nmu is None
            and getattr(wfns, "green_parent", None) is not None):
        plan = wfns.green_parent.plan
        classes = plan.operation_classes()
        wfns = _parent_face(wfns.green_parent, wfns.slices)
    if wfns.psi_nmu is None:
        raise ValueError(
            "static_head_wings_sharded(layout='face') requires "
            "wfns.psi_nmu (got None).")
    nk_nmu, n_nmu, _s_nmu, _mu_y = wfns.psi_nmu.shape
    if wfns.psi_mun is not None:
        nk_mun, _s_mun, _mu_x, n_mun = wfns.psi_mun.shape
        if n_mun != n_nmu:
            raise ValueError(
                f"psi_mun/psi_nmu band extents disagree: {n_mun} vs {n_nmu}")
    else:
        nk_mun = nk_nmu
    nb_full = int(n_nmu)
    if not (0 < int(nb_logical) <= nb_full):
        raise ValueError(f"need 0 < nb_logical <= {nb_full}, got {nb_logical}")
    if int(surface.shape[0]) != (nk_mun if plan is None else plan.n_full):
        raise ValueError("centroid wavefunctions do not cover static weights")
    width = int(surface.shape[1])
    if width > nb_full:
        raise ValueError(
            "static head surface weights are wider than the face bundle's "
            f"stored band extent: {width} > {nb_full}")
    weight = np.zeros((int(surface.shape[0]), nb_full), dtype=np.float64)
    n_copy = min(width, int(nb_logical))
    weight[:, :n_copy] = surface[:, :n_copy]
    if plan is not None:
        # E[c, p, n]: the summed weights of parent p's class-c rows (sparse scatter, O(N_k * N_b), 0 GB temp).
        out = np.zeros((int(classes.ops.size), int(plan.n_parent), nb_full), dtype=np.float64)
        if n_copy > 0:
            c_idx = np.asarray(classes.class_of_row, dtype=np.intp)
            p_idx = np.asarray(plan.irr_idx, dtype=np.intp)
            w_act = weight[:, :n_copy]
            nz_rows = np.any(w_act != 0.0, axis=1)
            if np.any(nz_rows):
                np.add.at(out[:, :, :n_copy], (c_idx[nz_rows], p_idx[nz_rows]), w_act[nz_rows])
        weight = out
    return wfns, np.ascontiguousarray(weight, dtype=np.float64), plan, classes


def static_intraband_body_sharded(
    wfns,
    surface_weight_kn,
    *,
    mesh: Mesh,
    nb_logical: int,
    nk_tot: int,
    nspin: int,
    nspinor: int,
):
    """``chi_FS = -(2/(Nk nspin nspinor)) sum_kn w_kn u_kn u_kn^T``, ``u = sum_s |psi|^2``.

    The static (z -> 0 at fixed q -> 0) diagonal-pair block a q = 0 pair sum
    lacks, on the operands of :func:`static_head_wings_sharded`; physical
    normalization (Dyson at unit prefactor).  ``(1, n_mu, n_mu)`` complex128,
    ``P(None, 'x', 'y')``; docs/theory/metal-q0-head.md section 3.
    """
    kernel, operands = static_intraband_body_program(
        wfns, surface_weight_kn, mesh=mesh, nb_logical=nb_logical,
        nk_tot=nk_tot, nspin=nspin, nspinor=nspinor)
    return kernel(*operands)


def static_intraband_body_program(wfns, surface_weight_kn, *, mesh: Mesh, nb_logical: int,
                                  nk_tot: int, nspin: int, nspinor: int):
    """``(kernel, operands)`` of :func:`static_intraband_body_sharded`, so a caller can
    price the compiled program before running it."""
    if getattr(wfns, "layout", None) not in ("face", "axis"):
        raise ValueError(
            "static_intraband_body_sharded requires a canonical face or axis layout")
    face, weight, plan, classes = _static_surface_operands(
        wfns, surface_weight_kn, nb_logical=nb_logical)
    host = np.asarray(weight)
    support = np.flatnonzero(np.any(host.reshape(-1, host.shape[-1]) != 0.0, axis=0))
    window = ((int(support[0]), int(support[-1]) + 1) if support.size else (0, 0))
    if plan is None:
        rows, perm = weight[:, None, :], np.zeros((1, 1), dtype=np.int32)
    else:
        rows = np.ascontiguousarray(np.moveaxis(weight, 1, 0))
        perm = np.asarray(classes.local_perm, dtype=np.int32)
    prefactor = -2.0 / (
        float(nk_tot)
        * float(max(int(nspin), 1))
        * float(max(int(nspinor), 1))
    )
    replicated = NamedSharding(mesh, P())
    mun_is_nmu = face.psi_mun is None
    operands = (face.psi_nmu if mun_is_nmu else face.psi_mun, face.psi_nmu,
                device_put_process_local(rows, replicated),
                device_put_process_local_cached(perm, replicated),
                device_put_process_local_cached(np.float64(prefactor), replicated))
    return _static_intraband_body_kernel(
        mesh, face.layout, plan is not None, window, mun_is_nmu=mun_is_nmu), operands


def _static_density_panel_kernel(
    mesh: Mesh, layout: str, classes: bool,
    window: tuple[int, int], *, want_wings: bool, with_swap: bool,
    mun_is_nmu: bool = False,
) -> Callable:
    """Unified single-pass static density-panel kernel over ``u = sum_s |psi|^2``.

    Scans the active Fermi-surface band window ``[lo, hi)`` in byte-bounded
    panels ONCE (peak ``O(n_mu^2/P + n_mu * panel_n / sqrt(P))``).
    - ``want_wings=False, with_swap=False``: returns ``chi_FS`` only.
    - ``want_wings=True, with_swap=False``: returns ``(Y_x, Z_y, chi_FS)``.
    - ``want_wings=True, with_swap=True``: returns ``(Y_x, Z_y, chi_FS, chi_FS - chi_FS^FD)``.
    """
    mun_is_nmu = bool(mun_is_nmu)
    want_wings = bool(want_wings)
    with_swap = bool(with_swap)
    key = ("static_density_panel", mesh_key(mesh), layout, bool(classes),
           tuple(int(v) for v in window), want_wings, with_swap, mun_is_nmu)
    hit = _KERNEL_CACHE.get(key)
    if hit is not None:
        return hit
    ax_x, ax_y = _mesh_xy(mesh)
    p_x, p_y = int(mesh.shape[ax_x]), int(mesh.shape[ax_y])
    if mun_is_nmu and p_x != p_y:
        raise ValueError(
            f"_static_density_panel_kernel: mun_is_nmu=True requires square mesh, got {p_x}x{p_y}"
        )
    swap_xy = [(x * p_x + y, y * p_x + x) for x in range(p_x) for y in range(p_x)] if mun_is_nmu else []
    from common.wfn_layout import psi_specs
    from runtime.tiles import TILE_BYTES
    nmu_spec, mun_spec = psi_specs(layout)
    distributed_bands = layout == "face"
    lo, hi = (int(v) for v in window)

    def _local(psi_mun_local, psi_nmu_local, weight_rows, perm, prefactor, *opt_swap):
        nu_y = int(psi_nmu_local.shape[3])
        mu_x = nu_y if mun_is_nmu else int(psi_mun_local.shape[2])
        win_n = hi - lo
        if win_n <= 0:
            b0_out = jnp.zeros((1, mu_x, nu_y), dtype=jnp.complex128)
            if not want_wings:
                return b0_out
            y0_out = jnp.zeros((mu_x,), dtype=jnp.float64)
            z0_out = jnp.zeros((nu_y,), dtype=jnp.float64)
            if with_swap:
                return y0_out, z0_out, b0_out, b0_out
            return y0_out, z0_out, b0_out

        nb_loc_x = int(psi_nmu_local.shape[1])
        nb_loc_y = nb_loc_x if mun_is_nmu else int(psi_mun_local.shape[3])
        if classes:
            perm_x = jax.lax.dynamic_slice_in_dim(
                perm, jax.lax.axis_index(ax_x) * mu_x, mu_x, axis=1)
            perm_y = jax.lax.dynamic_slice_in_dim(
                perm, jax.lax.axis_index(ax_y) * nu_y, nu_y, axis=1)

        per_band = max(1, 8 * (mu_x + nu_y))
        panel_n = min(win_n, max(1, min(2048, int(TILE_BYTES) // per_band)))
        n_panels = -(-win_n // panel_n)
        pad_n = n_panels * panel_n - win_n
        y0 = jax.lax.axis_index(ax_y) * nb_loc_y
        x0 = jax.lax.axis_index(ax_x) * nb_loc_x
        p_offsets = jnp.arange(panel_n, dtype=jnp.int32)

        def _panel_weights(w):
            w_win = w[:, lo:hi]
            if pad_n:
                w_win = jnp.pad(w_win, ((0, 0), (0, pad_n)))
            return jnp.swapaxes(
                w_win.reshape(w_win.shape[0], n_panels, panel_n), 0, 1)

        def _contract_panel(carry_p, left_p, right_p, w_p, ws_p):
            if not classes:
                w0 = w_p[0]
                if not want_wings:
                    return carry_p + (left_p * w0[None, :]) @ right_p
                if with_swap:
                    y_acc, z_acc, b_acc, s_acc = carry_p
                    return (
                        y_acc + left_p @ w0,
                        z_acc + w0 @ right_p,
                        b_acc + (left_p * w0[None, :]) @ right_p,
                        s_acc + (left_p * ws_p[0][None, :]) @ right_p,
                    )
                y_acc, z_acc, b_acc = carry_p
                return (
                    y_acc + left_p @ w0,
                    z_acc + w0 @ right_p,
                    b_acc + (left_p * w0[None, :]) @ right_p,
                )

            if not want_wings:
                def _class_body(b_c, c_xs):
                    px_c, py_c, w_c = c_xs
                    return b_c + (left_p[px_c] * w_c[None, :]) @ right_p[:, py_c], None

                carry_p, _ = jax.lax.scan(_class_body, carry_p, (perm_x, perm_y, w_p))
                return carry_p

            if with_swap:
                def _class_step(c_acc, c_xs):
                    y_c, z_c, b_c, s_c = c_acc
                    px_c, py_c, w_c, ws_c = c_xs
                    lp_c = left_p[px_c]
                    rp_c = right_p[:, py_c]
                    return (
                        y_c + lp_c @ w_c,
                        z_c + w_c @ rp_c,
                        b_c + (lp_c * w_c[None, :]) @ rp_c,
                        s_c + (lp_c * ws_c[None, :]) @ rp_c,
                    ), None

                carry_p, _ = jax.lax.scan(
                    _class_step, carry_p, (perm_x, perm_y, w_p, ws_p))
                return carry_p

            def _class_step(c_acc, c_xs):
                y_c, z_c, b_c = c_acc
                px_c, py_c, w_c = c_xs
                lp_c = left_p[px_c]
                rp_c = right_p[:, py_c]
                return (
                    y_c + lp_c @ w_c,
                    z_c + w_c @ rp_c,
                    b_c + (lp_c * w_c[None, :]) @ rp_c,
                ), None

            carry_p, _ = jax.lax.scan(
                _class_step, carry_p, (perm_x, perm_y, w_p))
            return carry_p

        def row(acc, xs):
            if with_swap:
                mun, nmu, w, ws = xs
                ws_panels = _panel_weights(ws)
            else:
                mun, nmu, w = xs
                ws_panels = None
            w_panels = _panel_weights(w)

            def _panel_step(carry_p, p_xs):
                if with_swap:
                    p_idx, w_p, ws_p = p_xs
                else:
                    p_idx, w_p = p_xs
                    ws_p = None
                g = lo + p_idx * panel_n + p_offsets
                in_win = g < hi
                if distributed_bands:
                    loc_x = g - x0
                    own_x = in_win & (loc_x >= 0) & (loc_x < nb_loc_x)
                    nmu_p = jnp.take(nmu, jnp.clip(loc_x, 0, nb_loc_x - 1), axis=0)
                    right_p = jnp.where(
                        own_x[:, None],
                        jnp.sum(jnp.square(jnp.abs(nmu_p)), axis=1),
                        0.0,
                    )
                    right_p = jax.lax.psum(right_p, ax_x)  # exact-reduce: one owner per band row, zeros elsewhere

                    if mun_is_nmu:
                        left_p = jnp.swapaxes(
                            right_p if p_x == 1 else jax.lax.ppermute(right_p, (ax_x, ax_y), swap_xy),
                            0, 1,
                        )
                    else:
                        loc_y = g - y0
                        own_y = in_win & (loc_y >= 0) & (loc_y < nb_loc_y)
                        mun_p = jnp.take(mun, jnp.clip(loc_y, 0, nb_loc_y - 1), axis=2)
                        left_p = jnp.where(
                            own_y[None, :],
                            jnp.sum(jnp.square(jnp.abs(mun_p)), axis=0),
                            0.0,
                        )
                        left_p = jax.lax.psum(left_p, ax_y)  # exact-reduce: one owner per band column, zeros elsewhere
                else:
                    idx = jnp.clip(g, 0, nb_loc_x - 1)
                    right_p = jnp.where(
                        in_win[:, None],
                        jnp.sum(jnp.square(jnp.abs(jnp.take(nmu, idx, axis=0))), axis=1),
                        0.0,
                    )
                    if mun_is_nmu:
                        left_p = jnp.swapaxes(
                            right_p if p_x == 1 else jax.lax.ppermute(right_p, (ax_x, ax_y), swap_xy),
                            0, 1,
                        )
                    else:
                        left_p = jnp.where(
                            in_win[None, :],
                            jnp.sum(jnp.square(jnp.abs(jnp.take(mun, idx, axis=2))), axis=0),
                            0.0,
                        )
                return _contract_panel(carry_p, left_p, right_p, w_p, ws_p), None

            p_seq = ((jnp.arange(n_panels, dtype=jnp.int32), w_panels, ws_panels)
                     if with_swap else
                     (jnp.arange(n_panels, dtype=jnp.int32), w_panels))
            acc, _ = jax.lax.scan(_panel_step, acc, p_seq)
            return acc, None

        if not want_wings:
            acc, _ = jax.lax.scan(
                row, jnp.zeros((mu_x, nu_y), dtype=jnp.float64),
                (psi_mun_local, psi_nmu_local, weight_rows))
            return (prefactor * acc).astype(jnp.complex128)[None]

        init = (
            jnp.zeros((mu_x,), dtype=jnp.float64),
            jnp.zeros((nu_y,), dtype=jnp.float64),
            jnp.zeros((mu_x, nu_y), dtype=jnp.float64),
        )
        if with_swap:
            init = init + (jnp.zeros((mu_x, nu_y), dtype=jnp.float64),)
            row_xs = (psi_mun_local, psi_nmu_local, weight_rows, opt_swap[0])
        else:
            row_xs = (psi_mun_local, psi_nmu_local, weight_rows)

        acc, _ = jax.lax.scan(row, init, row_xs)
        y_out = prefactor * acc[0]
        z_out = prefactor * acc[1]
        b_out = (prefactor * acc[2]).astype(jnp.complex128)[None]
        if with_swap:
            s_out = (prefactor * acc[3]).astype(jnp.complex128)[None]
            return y_out, z_out, b_out, s_out
        return y_out, z_out, b_out

    in_specs = (nmu_spec if mun_is_nmu else mun_spec, nmu_spec, P(), P(), P()) + ((P(),) if with_swap else ())
    if not want_wings:
        out_specs = P(None, "x", "y")
    else:
        out_specs = (P("x"), P("y"), P(None, "x", "y")) + (
            (P(None, "x", "y"),) if with_swap else ())
    kernel = jax.jit(shard_map(
        _local, mesh=mesh,
        in_specs=in_specs,
        out_specs=out_specs, check_vma=False))
    _KERNEL_CACHE[key] = kernel
    return kernel


def _static_intraband_body_kernel(mesh: Mesh, layout: str, classes: bool,
                                  window: tuple[int, int],
                                  mun_is_nmu: bool = False) -> Callable:
    """Each rank's ``(mu_X, nu_Y)`` tile, scanned over k rows and bounded Fermi-surface band panels."""
    return _static_density_panel_kernel(
        mesh, layout, classes, window,
        want_wings=False, with_swap=False, mun_is_nmu=mun_is_nmu)


def _static_metal_head_kernel(
    mesh: Mesh, layout: str, classes: bool,
    window: tuple[int, int], with_swap: bool,
    mun_is_nmu: bool = False,
) -> Callable:
    """Single-pass fused static metal head kernel over ``u = sum_s |psi|^2``."""
    return _static_density_panel_kernel(
        mesh, layout, classes, window,
        want_wings=True, with_swap=with_swap, mun_is_nmu=mun_is_nmu)


def static_metal_head_blocks_sharded(
    wfns,
    surface_weight_kn,
    *,
    mesh: Mesh,
    nb_logical: int,
    nk_tot: int,
    nspin: int,
    nspinor: int,
    fd_weight_kn=None,
):
    """Fused single-pass static metal head wings, ``chi_FS``, and optional swap.

    Computes ``(Y_x, Z_y, chi_FS)`` — or ``(Y_x, Z_y, chi_FS, chi_FS - chi_FS^FD)``
    when ``fd_weight_kn`` is supplied — from a SINGLE pass of ``u = sum_s |psi|^2``
    over the active band window.
    """
    if getattr(wfns, "layout", None) not in ("face", "axis"):
        raise ValueError(
            "static_metal_head_blocks_sharded requires a canonical face or axis layout")
    face, weight, plan, classes = _static_surface_operands(
        wfns, surface_weight_kn, nb_logical=nb_logical)
    host = np.asarray(weight)
    active = np.any(host.reshape(-1, host.shape[-1]) != 0.0, axis=0)
    with_swap = fd_weight_kn is not None
    if with_swap:
        swap_raw = (np.asarray(surface_weight_kn, dtype=np.float64)[:, :int(nb_logical)]
                    - np.asarray(fd_weight_kn, dtype=np.float64)[:, :int(nb_logical)])
        _, swap_weight, _, _ = _static_surface_operands(
            wfns, swap_raw, nb_logical=nb_logical)
        host_swap = np.asarray(swap_weight)
        active = active | np.any(host_swap.reshape(-1, host_swap.shape[-1]) != 0.0, axis=0)
    support = np.flatnonzero(active)
    window = ((int(support[0]), int(support[-1]) + 1) if support.size else (0, 0))
    if plan is None:
        rows, perm = weight[:, None, :], np.zeros((1, 1), dtype=np.int32)
        swap_rows = (swap_weight[:, None, :] if with_swap else None)
    else:
        rows = np.ascontiguousarray(np.moveaxis(weight, 1, 0))
        perm = np.asarray(classes.local_perm, dtype=np.int32)
        swap_rows = (np.ascontiguousarray(np.moveaxis(swap_weight, 1, 0)) if with_swap else None)
    prefactor = -2.0 / (
        float(nk_tot)
        * float(max(int(nspin), 1))
        * float(max(int(nspinor), 1))
    )
    replicated = NamedSharding(mesh, P())
    mun_is_nmu = face.psi_mun is None
    operands = (
        face.psi_nmu if mun_is_nmu else face.psi_mun,
        face.psi_nmu,
        device_put_process_local(rows, replicated),
        device_put_process_local_cached(perm, replicated),
        device_put_process_local_cached(np.float64(prefactor), replicated),
    )
    if with_swap:
        operands = operands + (device_put_process_local(swap_rows, replicated),)
    return _static_metal_head_kernel(
        mesh, face.layout, plan is not None, window, with_swap,
        mun_is_nmu=mun_is_nmu)(*operands)


def _drude_tensor_kernel(mesh: Mesh, *, nb_logical: int,
                         metal_split: bool = False,
                         include_physical: bool = False,
                         per_k: bool = False) -> Callable:
    """Compile the Fermi-surface velocity contraction once per band shape.

    With ``metal_split`` each pair enters with its Fermi-surface share
    ``phi`` of ``fermi_surface.intraband_pair_fraction`` (the S kernel keeps
    ``1 - phi``), and the kernel also returns each state's intraband
    velocity spread ``sum_{m != n} phi_nm Re(v_nm^* v_nm^T)``,
    ``(nk, nb, 3, 3)`` sharded over x (``FermiSurfaceIntraband`` splits its
    atoms with it).  When ``include_physical=True`` (requires ``metal_split``),
    the exact-multiplet physical Drude tensor (``phi -> 0`` limit) is
    accumulated in the SAME single pass over ``v_local`` and stacked as
    ``(2, 3, 3)`` = ``[D_cell, D_phys]`` (or ``(2, nk, 3, 3)`` when
    ``per_k=True``), eliminating the second pass.
    """
    keep_k = bool(per_k)
    key = ("head_drude", mesh_key(mesh), int(nb_logical),
           bool(metal_split), bool(include_physical), keep_k)
    hit = _KERNEL_CACHE.get(key)
    if hit is not None:
        return hit
    ax_x, ax_y = _mesh_xy(mesh)

    def _local(v_local, e_x, e_y, s_x, s_y, prefactor, *split):
        nx, ny = v_local.shape[-2:]
        ix = jax.lax.axis_index(ax_x) * nx + jnp.arange(nx)
        iy = jax.lax.axis_index(ax_y) * ny + jnp.arange(ny)
        logical = ((ix[:, None] < nb_logical)
                   & (iy[None, :] < nb_logical))[None, :, :]
        dE = e_x[:, :, None] - e_y[:, None, :]
        exact_share = (logical & (jnp.abs(dE) < TOL_DEGENERACY_RY)).astype(jnp.float64)
        if metal_split:
            from gw.fermi_surface import intraband_pair_fraction
            d_x, d_y, var_x, var_y, qv_tile, moment = split
            share = jnp.where(logical, intraband_pair_fraction(
                v_local, dE, d_x, d_y,
                s_x, s_y, moment, TOL_DEGENERACY_RY,
                var_bra=var_x, var_ket=var_y, q_v_override=qv_tile), 0.0)
        else:
            share = exact_share
        wbar = 0.5 * (s_x[:, :, None] + s_y[:, None, :])
        sub_out = "kab" if keep_k else "ab"
        local = prefactor * jnp.einsum(
            f"akij,kij,bkij->{sub_out}",
            jnp.conj(v_local), share * wbar, v_local, optimize=True,
        )
        if include_physical:
            local_phys = prefactor * jnp.einsum(
                f"akij,kij,bkij->{sub_out}",
                jnp.conj(v_local), exact_share * wbar, v_local, optimize=True,
            )
            tensor = ordered_psum(
                jnp.stack((local, local_phys), axis=0), (ax_x, ax_y))
            tensor = 0.5 * (tensor + jnp.conj(jnp.swapaxes(tensor, -1, -2)))
        else:
            tensor = ordered_psum(local, (ax_x, ax_y))
            tensor = 0.5 * (tensor + jnp.conj(jnp.swapaxes(tensor, -1, -2)))
        if not metal_split:
            return tensor
        partner = jnp.where((ix[:, None] != iy[None, :])[None], share, 0.0)
        spread = jnp.real(jnp.einsum(
            "akij,kij,bkij->kiab", jnp.conj(v_local),
            partner.astype(v_local.dtype), v_local, optimize=True))
        return tensor, ordered_psum(spread, ax_y)

    split_specs = ((P(None, None, "x"), P(None, None, "y"), P(None, "x"),
                    P(None, "y"), P(None, "x", "y"), P(None, None))
                   if metal_split else ())
    if keep_k and include_physical:
        tensor_spec = P(None, None, None, None)
    elif keep_k or include_physical:
        tensor_spec = P(None, None, None)
    else:
        tensor_spec = P(None, None)
    sm = shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, None, "x", "y"), P(None, "x"), P(None, "y"),
                  P(None, "x"), P(None, "y"), P()) + split_specs,
        out_specs=((tensor_spec, P(None, "x", None, None)) if metal_split
                   else tensor_spec),
        check_vma=False,
    )
    kernel = jax.jit(sm)
    _KERNEL_CACHE[key] = kernel
    return kernel


def head_drude_tensor_sharded(
    velocity_cart,
    surface_weight_kn,
    energies_kn_ry,
    *,
    mesh: Mesh,
    nb_logical: int,
    cell_volume: float,
    nk_tot: int,
    nspin: int,
    nspinor: int,
    pair_split: "MetalPairSplit | None" = None,
    with_spread: bool = False,
    with_physical: bool = False,
    star_sym=None,
):
    r"""Return the ab-initio Drude tensor ``D_ab`` in Rydberg units.

    .. math::
        D_{ab} = \frac{C}{\Omega N_k} \sum_k \sum_{nm:\,|E_n-E_m|<\delta}
        \bar w_{k,nm}\, v^{a*}_{k,nm} v^b_{k,nm},
        \qquad C = \frac{2}{n_{\rm spin} n_{\rm spinor}},

    the q -> 0, |z| >> v q limit of the intraband density response,
    ``chi = q.D.q / z^2``, so ``omega_p(qhat)^2 = 8 pi qhat.D.qhat`` (Ry^2)
    and free electrons give ``D = 2n``.  ``w`` is the Fermi-surface table
    (``Nk`` times the normalized-zone ``integral delta(E-mu)``) and
    ``wbar = (w_n + w_m)/2``.  The sum runs over each degenerate multiplet
    (``delta = TOL_DEGENERACY_RY``, BGW's TOL_Degeneracy), not only the
    diagonal: the trace ``sum_nm v_nm v_mn`` over a multiplet is invariant
    under rotations inside it, the diagonal alone is not, and those pairs are
    excluded from the interband ``S``.  The velocities include the nonlocal
    pseudopotential; in QSGW they are rotated into the current basis.  No
    fitted or experimental plasma frequency enters.

    ``pair_split`` (every metallic production head) weights every pair by
    its Fermi-surface share ``phi`` (``fermi_surface.intraband_pair_fraction``;
    an exact multiplet has ``phi = 1``);
    ``with_spread`` also returns each state's intraband velocity spread
    ``(nk, nb_storage, 3, 3)`` on the host; ``with_physical`` also returns
    the exact-multiplet (``phi -> 0``) physical Drude tensor from the SAME
    single sharded pass over ``velocity_cart``.
    """
    if (with_spread or with_physical) and pair_split is None:
        raise ValueError(
            "the intraband velocity spread / fused physical Drude tensor "
            "needs a metal pair split")
    v = jnp.asarray(velocity_cart, dtype=jnp.complex128)
    surface = np.asarray(surface_weight_kn, dtype=np.float64)
    energies = np.asarray(energies_kn_ry, dtype=np.float64)
    if v.ndim != 4 or v.shape[0] != 3 or v.shape[2] != v.shape[3]:
        raise ValueError(
            f"velocity_cart must be (3,nk,nb,nb), got {v.shape}.")
    if tuple(surface.shape) != tuple(v.shape[1:3]) or (
            energies.shape != surface.shape):
        raise ValueError(
            f"surface_weight_kn {surface.shape} and energies "
            f"{energies.shape} must match velocity (nk,nb)={v.shape[1:3]}.")
    if not (0 < int(nb_logical) <= int(v.shape[2])):
        raise ValueError(
            f"need 0 < nb_logical <= stored nb, got "
            f"{nb_logical}, {v.shape[2]}.")
    v, energies, _f, surface = _pad_head_band_manifold(
        v, energies, surface, surface, mesh=mesh)
    pref = 2.0 / (
        float(cell_volume)
        * float(nk_tot)
        * float(max(int(nspin), 1))
        * float(max(int(nspinor), 1))
    )
    split = () if pair_split is None else pair_split.operands(v)
    rep = NamedSharding(mesh, P())
    use_star_sym = star_sym is not None
    result = _drude_tensor_kernel(
        mesh, nb_logical=int(nb_logical),
        metal_split=pair_split is not None,
        include_physical=bool(with_physical),
        per_k=use_star_sym)(
        v, energies, energies, surface, surface,
        device_put_process_local_cached(np.complex128(pref), rep), *split)
    if with_physical:
        tensors_h = np.asarray(jax.device_get(result[0]), dtype=np.complex128)
        if use_star_sym:
            d0 = _star_rotate_parent_s_tensor(tensors_h[0][:, None, :, :], star_sym)[0]
            d1 = _star_rotate_parent_s_tensor(tensors_h[1][:, None, :, :], star_sym)[0]
            d0 = 0.5 * (d0 + np.conj(d0.T))
            d1 = 0.5 * (d1 + np.conj(d1.T))
        else:
            d0, d1 = tensors_h[0], tensors_h[1]
        tensor = device_put_process_local(np.ascontiguousarray(d0), rep)
        physical = device_put_process_local(np.ascontiguousarray(d1), rep)
        if not with_spread:
            return tensor, physical
        from common.collectives import gather_to_host
        return tensor, np.asarray(gather_to_host(result[1])), physical
    tensor = result if pair_split is None else result[0]
    if use_star_sym:
        t_p = np.asarray(jax.device_get(tensor), dtype=np.complex128)
        d0 = _star_rotate_parent_s_tensor(t_p[:, None, :, :], star_sym)[0]
        d0 = 0.5 * (d0 + np.conj(d0.T))
        tensor = device_put_process_local(np.ascontiguousarray(d0), rep)
    if not with_spread:
        return tensor
    from common.collectives import gather_to_host
    return tensor, np.asarray(gather_to_host(result[1]))


@dataclass(frozen=True)
class MetalPairSplit:
    """Inputs of the metallic head's Taylor-radius pair split.

    ``diag`` is the multiplet-averaged real diagonal velocity
    ``(3, nk, nb_storage)`` on the padded head band carrier, replicated
    (``O(nk nb)`` bytes); ``var`` is the intra-multiplet velocity variance
    ``sigma_M^2 = (1/d_M) Tr_M((V_M - vbar_M I)^H Q (V_M - vbar_M I))``
    ``(nk, nb_storage)`` (zero for non-degenerate states); ``q_v`` is the
    multiplet-block-averaged ``Re(v^H Q v)`` ``(nk, nb_storage, nb_storage)``
    sharded ``P(None, 'x', 'y')``; ``moment`` is the q = 0 cell's
    Coulomb-weighted second moment ``(3, 3)`` in bohr^-2
    (``vcoul.minibz_coulomb_moment``).  Making all three depend solely on
    multiplet projectors guarantees ``phi(m, n)`` is unitary-gauge invariant
    inside every degenerate subspace (identical between IBZ and nosym runs)
    while reducing bit-for-bit to ``(v_n - v_m)^T Q (v_n - v_m) + 4 v^H Q v``
    on non-degenerate pairs.
    """

    diag: jax.Array
    moment: np.ndarray
    diag_host: np.ndarray
    var: jax.Array | None = None
    var_host: np.ndarray | None = None
    q_v: jax.Array | None = None
    diag_raw_host: np.ndarray | None = None

    def operands(self, v_padded):
        if int(self.diag.shape[-1]) != int(v_padded.shape[-1]):
            raise ValueError(
                "metal pair split was built on a different band carrier: "
                f"{self.diag.shape} vs velocity {v_padded.shape}")
        sh = getattr(v_padded, "sharding", None)
        mom_np = np.asarray(self.moment, dtype=np.float64)
        mom_dev = (device_put_process_local_cached(mom_np, NamedSharding(sh.mesh, P()))
                   if isinstance(sh, NamedSharding) else mom_np)
        var_dev = self.var
        if var_dev is None:
            zeros = np.zeros(self.diag.shape[1:], dtype=np.float64)
            var_dev = (device_put_process_local(zeros, NamedSharding(sh.mesh, P()))
                       if isinstance(sh, NamedSharding) else jnp.asarray(zeros))
        qv_dev = self.q_v
        if qv_dev is None:
            if isinstance(sh, NamedSharding):
                qv_dev = _raw_qv_kernel(sh.mesh)(v_padded, mom_dev)
            else:
                qv_dev = jnp.real(jnp.einsum(
                    "ab,akxy,bkxy->kxy", jnp.asarray(mom_np, dtype=v_padded.dtype),
                    jnp.conj(v_padded), v_padded))
        return (self.diag, self.diag, var_dev, var_dev, qv_dev, mom_dev)

    def host_diag(self, nb_logical):
        return self.diag_host[:, :, :int(nb_logical)]


def _degenerate_multiplet_groups(
    energies_kn, nb_storage: int, tol_ry: float, *, include_singletons: bool = False,
):
    """Exact transitive multiplet IDs ``gid (nk, nb_storage)``, ``inv_cnt``, ``groups``, ``max_span``.

    Vectorized NumPy ``O(N_k * N_b log N_b)`` (or ``O(N_k * N_b)`` when bands
    are already non-decreasing): exact bit-for-bit identical connected components,
    canonical first-occurrence group IDs, ``inv_cnt``, and ``max_span``.
    """
    e = np.asarray(energies_kn, dtype=np.float64)
    nk, nb_l = int(e.shape[0]), int(e.shape[1])
    nb_s = int(nb_storage)
    gid = np.empty((nk, nb_s), dtype=np.int32)
    inv_cnt = np.ones((nk, nb_s), dtype=np.float64)
    if nk == 0 or nb_l == 0:
        if nb_s > 0:
            gid[:, :] = np.arange(nb_s, dtype=np.int32)[None, :]
        return gid, inv_cnt, [[] for _ in range(nk)], 0

    tol = float(tol_ry)
    is_sorted = (nb_l <= 1) or bool(np.all(e[:, 1:] >= e[:, :-1]))
    if is_sorted:
        e_sorted = e
        order = None
    else:
        order = np.argsort(e, axis=1, kind="stable")
        e_sorted = np.take_along_axis(e, order, axis=1)

    splits = np.empty((nk, nb_l), dtype=np.bool_)
    splits[:, 0] = True
    if nb_l > 1:
        # Exact negation of ``abs(e_s[t+1] - e_s[t]) < tol`` (also handles NaN & tol <= 0).
        splits[:, 1:] = ~((e_sorted[:, 1:] - e_sorted[:, :-1]) < tol)

    sorted_gid = np.cumsum(splits, axis=1, dtype=np.int32) - np.int32(1)
    n_groups_k = sorted_gid[:, -1] + np.int32(1)

    flat_splits = splits.ravel()
    starts = np.flatnonzero(flat_splits)
    run_ends = np.empty(starts.size, dtype=np.int64)
    run_ends[:-1] = starts[1:]
    run_ends[-1] = nk * nb_l
    run_lengths = run_ends - starts
    inv_sorted = np.repeat(1.0 / run_lengths.astype(np.float64), run_lengths).reshape(nk, nb_l)

    if is_sorted:
        gid_l = sorted_gid
        inv_cnt[:, :nb_l] = inv_sorted
        max_span = int(np.max(run_lengths) - 1) if run_lengths.size else 0
    else:
        row_idx = np.arange(nk, dtype=np.intp)[:, None]
        gid_l = np.empty((nk, nb_l), dtype=np.int32)
        gid_l[row_idx, order] = sorted_gid
        inv_cnt[row_idx, order] = inv_sorted
        # Preserve exact canonical first-occurrence group-ID numbering on unsorted rows.
        unsorted_rows = np.flatnonzero(np.any(e[:, 1:] < e[:, :-1], axis=1))
        for k in unsorted_rows:
            g_row = gid_l[k]
            _, first_pos = np.unique(g_row, return_index=True)
            ord_g = np.argsort(first_pos, kind="stable")
            remap = np.empty(first_pos.size, dtype=np.int32)
            remap[ord_g] = np.arange(first_pos.size, dtype=np.int32)
            gid_l[k] = remap[g_row]
        max_span = 0
        multi_idx = np.flatnonzero(run_lengths > 1)
        if multi_idx.size:
            ord_flat = order.ravel()
            for r in multi_idx:
                s0 = int(starts[r])
                s1 = int(run_ends[r])
                seg = ord_flat[s0:s1]
                span = int(seg.max()) - int(seg.min())
                if span > max_span:
                    max_span = span

    gid[:, :nb_l] = gid_l
    if nb_s > nb_l:
        gid[:, nb_l:nb_s] = n_groups_k[:, None] + np.arange(nb_s - nb_l, dtype=np.int32)[None, :]

    all_groups: list[list[list[int]]] = [[] for _ in range(nk)]
    if include_singletons:
        if is_sorted:
            for r in range(starts.size):
                s0 = int(starts[r])
                s1 = int(run_ends[r])
                k = s0 // nb_l
                b0 = s0 - k * nb_l
                all_groups[k].append(list(range(b0, b0 + (s1 - s0))))
        else:
            ord_flat = order.ravel()
            for r in range(starts.size):
                s0 = int(starts[r])
                s1 = int(run_ends[r])
                k = s0 // nb_l
                grp = sorted(int(v) for v in ord_flat[s0:s1])
                all_groups[k].append(grp)
            for k in range(nk):
                all_groups[k].sort(key=lambda g: g[0])
    else:
        multi_idx = np.flatnonzero(run_lengths > 1)
        if multi_idx.size:
            if is_sorted:
                for r in multi_idx:
                    s0 = int(starts[r])
                    s1 = int(run_ends[r])
                    k = s0 // nb_l
                    b0 = s0 - k * nb_l
                    all_groups[k].append(list(range(b0, b0 + (s1 - s0))))
            else:
                ord_flat = order.ravel()
                touched: set[int] = set()
                for r in multi_idx:
                    s0 = int(starts[r])
                    s1 = int(run_ends[r])
                    k = s0 // nb_l
                    all_groups[k].append(sorted(int(v) for v in ord_flat[s0:s1]))
                    touched.add(k)
                for k in touched:
                    all_groups[k].sort(key=lambda g: g[0])
    return gid, inv_cnt, all_groups, max_span


def _velocity_diagonal_kernel(mesh: Mesh) -> Callable:
    key = ("head_velocity_diag", mesh_key(mesh))
    hit = _KERNEL_CACHE.get(key)
    if hit is not None:
        return hit
    ax_x, ax_y = _mesh_xy(mesh)

    def _local(v_local):
        nx, ny = v_local.shape[-2:]
        ix = jax.lax.axis_index(ax_x) * nx + jnp.arange(nx)
        iy = jax.lax.axis_index(ax_y) * ny + jnp.arange(ny)
        eq = (ix[:, None] == iy[None, :])[None, None]
        return jax.lax.psum(  # exact-reduce: the diagonal element has one owner on y
            jnp.real(jnp.sum(jnp.where(eq, v_local, 0.0), axis=-1)), ax_y)

    kernel = jax.jit(shard_map(
        _local, mesh=mesh, in_specs=(P(None, None, "x", "y"),),
        out_specs=P(None, None, "x"), check_vma=False))
    _KERNEL_CACHE[key] = kernel
    return kernel


def _velocity_split_stats_kernel(mesh: Mesh) -> Callable:
    """Single pass over ``v_local`` returning ``(diag_raw, q_mm_row, q_v_raw)``."""
    key = ("head_velocity_split_stats", mesh_key(mesh))
    hit = _KERNEL_CACHE.get(key)
    if hit is not None:
        return hit
    ax_x, ax_y = _mesh_xy(mesh)

    def _local(v_local, moment, gid):
        nx, ny = v_local.shape[-2:]
        rx = jax.lax.axis_index(ax_x)
        ry = jax.lax.axis_index(ax_y)
        ix = rx * nx + jnp.arange(nx)
        iy = ry * ny + jnp.arange(ny)
        eq = (ix[:, None] == iy[None, :])[None, None]
        diag_raw = jax.lax.psum(  # exact-reduce: the diagonal element has one owner on y
            jnp.real(jnp.sum(jnp.where(eq, v_local, 0.0), axis=-1)), ax_y)
        Q = moment.astype(v_local.dtype)
        q_v_raw = jnp.real(jnp.einsum("ab,akxy,bkxy->kxy", Q, jnp.conj(v_local), v_local))
        gx = jax.lax.dynamic_slice_in_dim(gid, rx * nx, nx, axis=1)
        gy = jax.lax.dynamic_slice_in_dim(gid, ry * ny, ny, axis=1)
        same_g = gx[:, :, None] == gy[:, None, :]
        q_mm_row = ordered_psum(jnp.sum(jnp.where(same_g, q_v_raw, 0.0), axis=-1), ax_y)
        return diag_raw, q_mm_row, q_v_raw

    kernel = jax.jit(shard_map(
        _local, mesh=mesh,
        in_specs=(P(None, None, "x", "y"), P(), P()),
        out_specs=(P(None, None, "x"), P(None, "x"), P(None, "x", "y")),
        check_vma=False))
    _KERNEL_CACHE[key] = kernel
    return kernel


def _multiplet_average_qv_kernel(mesh: Mesh, halo_x: int, halo_y: int) -> Callable:
    """Average sharded ``q_v (nk, nb, nb)`` over degenerate multiplet blocks on X and Y.

    ``halo_x >= 0`` uses bounded neighbor ``ppermute`` halos of width ``halo_x``
    (zero O(nb^2) replication); ``halo_x == -1`` falls back to 1-D ``all_gather``
    for unusually wide or unsorted multiplets.
    """
    key = ("head_qv_multiplet_avg", mesh_key(mesh), int(halo_x), int(halo_y))
    hit = _KERNEL_CACHE.get(key)
    if hit is not None:
        return hit
    ax_x, ax_y = _mesh_xy(mesh)
    px, py = int(mesh.shape[ax_x]), int(mesh.shape[ax_y])

    def _avg_one_axis(arr, gid, inv_cnt, *, axis: int, ax_name: str, p_size: int, halo: int):
        loc = int(arr.shape[axis])
        nb_s = int(gid.shape[1])
        r = jax.lax.axis_index(ax_name)
        g_loc = jax.lax.dynamic_slice_in_dim(gid, r * loc, loc, axis=1)
        inv_loc = jax.lax.dynamic_slice_in_dim(inv_cnt, r * loc, loc, axis=1)
        if p_size == 1:
            W = (g_loc[:, :, None] == gid[:, None, :]).astype(jnp.float64) * inv_loc[:, :, None]
            return (jnp.einsum("kij,kjy->kiy", W, arr) if axis == 1
                    else jnp.einsum("kxj,kij->kxi", arr, W))
        if halo > 0:
            H = int(halo)
            down = [(i, (i + 1) % p_size) for i in range(p_size)]
            up = [(i, (i - 1) % p_size) for i in range(p_size)]
            if axis == 1:
                left = jax.lax.ppermute(arr[:, loc - H:, :], ax_name, down)
                right = jax.lax.ppermute(arr[:, :H, :], ax_name, up)
                buf = jnp.concatenate((left, arr, right), axis=1)
            else:
                left = jax.lax.ppermute(arr[:, :, loc - H:], ax_name, down)
                right = jax.lax.ppermute(arr[:, :, :H], ax_name, up)
                buf = jnp.concatenate((left, arr, right), axis=2)
            idx_buf = r * loc + jnp.arange(-H, loc + H, dtype=jnp.int32)
            valid = (idx_buf >= 0) & (idx_buf < nb_s)
            g_buf = jnp.where(
                valid[None, :],
                jnp.take(gid, jnp.clip(idx_buf, 0, nb_s - 1), axis=1),
                jnp.int32(-1),
            )
            W = (g_loc[:, :, None] == g_buf[:, None, :]).astype(jnp.float64) * inv_loc[:, :, None]
            return (jnp.einsum("kij,kjy->kiy", W, buf) if axis == 1
                    else jnp.einsum("kxj,kij->kxi", buf, W))
        full = jax.lax.all_gather(arr, ax_name, axis=axis, tiled=True)
        W = (g_loc[:, :, None] == gid[:, None, :]).astype(jnp.float64) * inv_loc[:, :, None]
        return (jnp.einsum("kij,kjy->kiy", W, full) if axis == 1
                else jnp.einsum("kxj,kij->kxi", full, W))

    def _local(qv, gid, inv_cnt):
        out = _avg_one_axis(qv, gid, inv_cnt, axis=1, ax_name=ax_x, p_size=px, halo=halo_x)
        out = _avg_one_axis(out, gid, inv_cnt, axis=2, ax_name=ax_y, p_size=py, halo=halo_y)
        return out

    kernel = jax.jit(shard_map(
        _local, mesh=mesh,
        in_specs=(P(None, "x", "y"), P(), P()),
        out_specs=P(None, "x", "y"), check_vma=False))
    _KERNEL_CACHE[key] = kernel
    return kernel


def metal_pair_split(velocity_cart, *, mesh: Mesh, bvec_cart, kgrid,
                     is_2d: bool = False, energies_kn_ry=None,
                     nb_logical: int | None = None):
    """Build the :class:`MetalPairSplit` of one velocity operator.

    When ``energies_kn_ry`` is supplied (every metallic production head via
    :func:`metal_intraband_model`), the diagonal velocity, intra-multiplet
    velocity variance, and off-diagonal ``Re(v^H Q v)`` are averaged over
    each degenerate multiplet (``TOL_DEGENERACY_RY``) so the Taylor-radius
    pair fraction ``phi`` is strictly unitary-gauge invariant across IBZ and
    no-symmetry runs.  ``is_2d`` reads the pair scale on the slab's in-plane
    polygon cell (cached via :func:`_cached_minibz_coulomb_moment`)."""
    from common.collectives import gather_to_host

    v = jnp.asarray(velocity_cart, dtype=jnp.complex128)
    e_zero = np.zeros(v.shape[1:3])
    v, _e, _f, _s = _pad_head_band_manifold(v, e_zero, e_zero, e_zero, mesh=mesh)
    moment = _cached_minibz_coulomb_moment(bvec_cart, kgrid, is_2d=is_2d)
    rep = NamedSharding(mesh, P())
    mom_dev = device_put_process_local_cached(np.asarray(moment, dtype=np.float64), rep)
    nb_storage = int(v.shape[-1])
    nk = int(v.shape[1])

    if energies_kn_ry is None:
        diag = np.asarray(gather_to_host(_velocity_diagonal_kernel(mesh)(v)))
        var_host = np.zeros((nk, nb_storage), dtype=np.float64)
        qv_dev = _raw_qv_kernel(mesh)(v, mom_dev)
        return MetalPairSplit(
            diag=device_put_process_local(diag, rep),
            moment=moment,
            diag_host=diag,
            var=device_put_process_local(var_host, rep),
            var_host=var_host,
            q_v=qv_dev,
            diag_raw_host=diag,
        )

    e_host = np.asarray(
        jax.device_get(energies_kn_ry) if isinstance(energies_kn_ry, jax.Array) else energies_kn_ry,
        dtype=np.float64)
    nb_l = int(e_host.shape[1] if nb_logical is None else nb_logical)
    gid_np, inv_cnt_np, all_groups, max_span = _degenerate_multiplet_groups(
        e_host[:, :nb_l], nb_storage, TOL_DEGENERACY_RY)
    gid_dev = device_put_process_local(gid_np, rep)
    diag_raw_d, q_mm_d, q_v_raw = _velocity_split_stats_kernel(mesh)(v, mom_dev, gid_dev)
    diag_raw = np.asarray(gather_to_host(diag_raw_d), dtype=np.float64)
    q_mm_row = np.asarray(gather_to_host(q_mm_d), dtype=np.float64)

    vbar = diag_raw.copy()
    var_host = np.zeros((nk, nb_storage), dtype=np.float64)
    if max_span > 0:
        Q_np = np.asarray(moment, dtype=np.float64)
        multi = inv_cnt_np[:, :nb_l] < 1.0
        if np.any(multi):
            kk, bb = np.nonzero(multi)
            g_flat = kk.astype(np.int64) * np.int64(nb_l) + gid_np[kk, bb].astype(np.int64)
            _, inv_idx, counts = np.unique(g_flat, return_inverse=True, return_counts=True)
            cnt_f = counts.astype(np.float64)
            vb_g = np.empty((3, counts.size), dtype=np.float64)
            for comp in range(3):
                vb_g[comp] = np.bincount(inv_idx, weights=diag_raw[comp, kk, bb], minlength=counts.size) / cnt_f
            q_vm_g = np.bincount(inv_idx, weights=q_mm_row[kk, bb], minlength=counts.size) / cnt_f
            quad_g = np.einsum("ag,ab,bg->g", vb_g, Q_np, vb_g)
            sig2_g = np.maximum(0.0, q_vm_g - quad_g)
            vbar[:, kk, bb] = vb_g[:, inv_idx]
            var_host[kk, bb] = sig2_g[inv_idx]
        ax_x, ax_y = _mesh_xy(mesh)
        px, py = int(mesh.shape[ax_x]), int(mesh.shape[ax_y])
        nx, ny = nb_storage // px, nb_storage // py
        hx = 0 if px == 1 else (min(nx, 8) if max_span <= min(nx, 8) else -1)
        hy = 0 if py == 1 else (min(ny, 8) if max_span <= min(ny, 8) else -1)
        inv_cnt_dev = device_put_process_local(inv_cnt_np, rep)
        qv_dev = _multiplet_average_qv_kernel(mesh, hx, hy)(q_v_raw, gid_dev, inv_cnt_dev)
    else:
        qv_dev = q_v_raw

    return MetalPairSplit(
        diag=device_put_process_local(vbar, rep),
        moment=moment,
        diag_host=vbar,
        var=device_put_process_local(var_host, rep),
        var_host=var_host,
        q_v=qv_dev,
        diag_raw_host=diag_raw,
    )


def _star_rotate_parent_s_tensor(S_parents: np.ndarray, sym) -> np.ndarray:
    """Fold parent-only ``S_p(omega)`` ``(n_parent, n_omega, 3, 3)`` into full-BZ ``S(omega)``.

    Under a symmetry operation ``k`` mapping parent ``p = irr[k]`` via real polar
    time-odd Cartesian matrix ``R_k = sym.cartesian_action(s_k, axial=False, time_odd=True)``:

        v^(k)_a = sum_c R_{k,ac} (conj(v^(p)_c) if anti[k] else v^(p)_c),

    so the Adler-Wiser bilinear ``S^(k)_{ab}(omega) = sum_{mn} v^(k)*_{a,mn} v^(k)_{b,mn} w_{p,mn}(omega)``
    transforms strictly as:

        S^(k)(omega) = R_k @ S^(p)(omega)   @ R_k^T   (unitary)
        S^(k)(omega) = R_k @ S^(p)(omega)^T @ R_k^T   (antiunitary; transpose keeps complex w(omega) unconjugated).

    Summing over all full-BZ k-points gives ``S_full[w, a, b] = sum_{p,c,d} T[p, a, b, c, d] S_p[p, w, c, d]``.
    """
    from symmetry_maps import star_tables_of

    S_p = np.asarray(S_parents, dtype=np.complex128)
    n_parent = int(S_p.shape[0])
    irr, sidx, nss = star_tables_of(sym)
    irr_np = np.asarray(irr, dtype=np.int64)
    sidx_np = np.asarray(sidx, dtype=np.int64)
    anti_np = sidx_np >= int(nss)
    R_k = np.asarray(sym.cartesian_action(sidx_np, axial=False, time_odd=True), dtype=np.float64)
    if irr_np.size and (int(irr_np.min()) < 0 or int(irr_np.max()) >= n_parent):
        raise ValueError(
            f"_star_rotate_parent_s_tensor: irr indices out of [0, {n_parent})")
    T = np.zeros((n_parent, 3, 3, 3, 3), dtype=np.float64)
    u_mask = ~anti_np
    if np.any(u_mask):
        R_u = R_k[u_mask]
        np.add.at(T, irr_np[u_mask], np.einsum("kac,kbd->kabcd", R_u, R_u))
    if np.any(anti_np):
        R_a = R_k[anti_np]
        np.add.at(T, irr_np[anti_np], np.einsum("kad,kbc->kabcd", R_a, R_a))
    return np.ascontiguousarray(np.einsum("pabcd,pwcd->wab", T, S_p), dtype=np.complex128)


def head_s_tensor_sharded(
    velocity_cart,
    energies_kn_ry,
    occupations_kn,
    omegas_ry,
    *,
    mesh: Mesh,
    nb_logical: int,
    cell_volume: float,
    nk_tot: int,
    nspin: int,
    nspinor: int,
    eta_ry: float = 0.0,
    surface_weight_kn=None,
    pair_split: "MetalPairSplit | None" = None,
    drude_tensor=None,
    nb_rows_logical: int | None = None,
    star_sym=None,
    return_sliced_v: bool = False,
):
    """Build interband plus optional Drude ``S(omega)`` from current velocity.

    The initial call uses the saved DFT operator.  Later self-consistent calls
    use its covariantly updated and rotated counterpart.

    The contraction runs over every pair in ``[0, nb_logical)`` and uses
    the signed factor ``f_nk - f_mk``.  There is deliberately no integer
    occupied-band boundary in this API.  Rectangular Hermitian ``velocity_cart``
    of shape ``(3, nk, row_carrier, col_carrier)`` is supported whenever every
    occupied / partially-occupied state lies strictly in ``[0, nb_rows_logical)``,
    using exact Hermiticity ``v_{n,m} = conj(v_{m,n})``.  If ``surface_weight_kn``
    is supplied, the diagonal-velocity Fermi-surface tensor is added as
    ``D/(omega+i*eta)^2``.  This is the dynamic q->0 intraband limit; the
    strictly static metallic limit has a different order of limits.

    Energies and occupations are passed twice with complementary one-axis
    shardings.  Each rank forms only its local conduction-by-valence tile;
    a two-axis psum reduces the final operator-axis tensor.  The ordinary
    path passes three Cartesian velocities.  A static-gauge producer instead
    flattens its canonical energy-scaled jet
    ``P^(I,a)=-DeltaE*d_q_a M^I|_0`` over ``(a,I)=(2,4)``.  Passing the
    literal transition derivative would be wrong by two powers of the
    interband energy in this kernel's bilinear.  This width-eight contraction
    owns only the first-derivative/first-derivative term; the producer must add
    the independently derived response-weight, second-jet, and contact terms
    before calling a result complete.  No other width is admitted, so this
    shared kernel has exactly the incumbent width-three and packed width-eight
    executable shapes.
    """
    v = (velocity_cart if isinstance(velocity_cart, jax.Array) and velocity_cart.dtype == jnp.complex128
         else jnp.asarray(velocity_cart, dtype=jnp.complex128))
    e = np.asarray(jax.device_get(energies_kn_ry) if isinstance(energies_kn_ry, jax.Array) else energies_kn_ry, dtype=np.float64)
    f = np.asarray(jax.device_get(occupations_kn) if isinstance(occupations_kn, jax.Array) else occupations_kn, dtype=np.float64)
    omega_np = np.atleast_1d(np.asarray(
        jax.device_get(omegas_ry) if isinstance(omegas_ry, jax.Array) else omegas_ry,
        dtype=np.complex128))
    n_omega_i = int(omega_np.shape[0])
    if v.ndim != 4 or int(v.shape[0]) not in _HEAD_VERTEX_WIDTHS:
        raise ValueError(
            "velocity_cart must be (n_vertex,nk,nb_rows,nb) with canonical "
            f"n_vertex in {_HEAD_VERTEX_WIDTHS}; got {v.shape}.")
    if not (0 < int(v.shape[2]) <= int(v.shape[3])):
        raise ValueError(
            f"velocity band matrices must satisfy 0 < nb_rows <= nb, got {v.shape}.")
    if e.shape != f.shape or tuple(e.shape) != (int(v.shape[1]), int(v.shape[3])):
        raise ValueError(
            f"energy/occupation shapes {e.shape}/{f.shape} do not match "
            f"velocity (nk,nb)={(int(v.shape[1]), int(v.shape[3]))}."
        )
    if not (0 < int(nb_logical) <= int(v.shape[3])):
        raise ValueError(
            f"need 0 < nb_logical <= stored nb, got "
            f"{nb_logical}, {v.shape[3]}."
        )
    is_rect = (int(v.shape[2]) < int(v.shape[3])
               or (nb_rows_logical is not None and int(nb_rows_logical) < int(nb_logical)))
    nb_rows_eff = (min(int(nb_logical), int(v.shape[2]))
                   if nb_rows_logical is None else int(nb_rows_logical))
    if is_rect:
        if int(v.shape[0]) != 3:
            raise ValueError(
                "rectangular velocity_cart is admitted only for Hermitian "
                f"width-3 Cartesian velocity; got width {int(v.shape[0])}.")
        if not (0 < nb_rows_eff <= int(v.shape[2])):
            raise ValueError(
                f"need 0 < nb_rows_logical <= stored rows, got "
                f"{nb_rows_eff}, {int(v.shape[2])}.")
    include_surface = surface_weight_kn is not None
    use_star_sym = star_sym is not None
    if use_star_sym and int(v.shape[0]) != 3:
        raise ValueError(
            "head_s_tensor_sharded(star_sym=...): requires width-3 Cartesian "
            f"velocity; got width {int(v.shape[0])}.")
    if is_rect and include_surface:
        raise ValueError(
            "rectangular velocity_cart is not supported with metallic "
            "surface_weight_kn/Drude terms; build square dipole.h5 for metals.")
    surface = (
        np.asarray(jax.device_get(surface_weight_kn) if isinstance(surface_weight_kn, jax.Array) else surface_weight_kn, dtype=np.float64)
        if include_surface else np.zeros_like(e))
    if surface.shape != e.shape:
        raise ValueError(
            f"surface_weight_kn shape {surface.shape} does not match {e.shape}.")
    v, e, f, surface = _pad_head_band_manifold(
        v, e, f, surface, mesh=mesh)
    pref = 4.0 / (
        float(cell_volume)
        * float(nk_tot)
        * float(max(int(nspin), 1))
        * float(max(int(nspinor), 1))
    )
    metal_split = include_surface and pair_split is not None
    replicated = NamedSharding(mesh, P())
    n_occ_hi, n_unocc_lo = _active_occupation_windows(
        f, int(nb_logical), surface if include_surface else None)
    if is_rect and n_occ_hi > nb_rows_eff:
        raise ValueError(
            f"rectangular velocity_cart covers rows [0,{nb_rows_eff}) but "
            f"occupied/partially-occupied states reach band {n_occ_hi}; "
            f"regenerate dipole.h5 with --dipole-band-rows >= {n_occ_hi}.")
    ax_x, ax_y = _mesh_xy(mesh)
    px, py = int(mesh.shape[ax_x]), int(mesh.shape[ax_y])
    nb_full_s = int(v.shape[3])
    w_cap = _head_omega_carrier(n_omega_i)
    omega_pad_np = (omega_np if n_omega_i == w_cap
                    else np.pad(omega_np, (0, w_cap - n_omega_i), constant_values=1.0j))
    omega_dev = device_put_process_local(omega_pad_np, NamedSharding(mesh, P(None)))
    n_live_blocks_dev = device_put_process_local_cached(
        np.int32((n_omega_i + 15) // 16), replicated)
    pref_a = device_put_process_local_cached(np.complex128(pref), replicated)
    eta_a = device_put_process_local_cached(np.float64(eta_ry), replicated)
    sliced_v_out = None
    if n_occ_hi == 0 or n_unocc_lo >= int(nb_logical):
        interband_host = np.zeros((n_omega_i, int(v.shape[0]), int(v.shape[0])), dtype=np.complex128)
    else:
        from runtime.padding import padded_axis
        n_occ_pad_x = padded_axis(n_occ_hi, px, name="head S occ x").carrier
        n_unocc_len = int(nb_logical) - n_unocc_lo
        n_unocc_pad_y = padded_axis(n_unocc_len, py, name="head S unocc y").carrier
        if is_rect or (2 * n_occ_pad_x * n_unocc_pad_y < nb_full_s * nb_full_s):
            def _slice_pad_host(arr, axis, st, ln, pd, spec):
                sl = np.take(arr, np.arange(st, st + ln), axis=axis)
                if pd > ln:
                    pads = [(0, 0)] * sl.ndim
                    pads[axis] = (0, pd - ln)
                    sl = np.pad(sl, pads)
                return device_put_process_local(np.ascontiguousarray(sl), NamedSharding(mesh, spec))

            slicer = (_v_window_hermitian_pair_slicer if is_rect
                      else _v_window_pair_slicer)
            v_ou, v_uo_t = slicer(
                mesh, 0, n_occ_hi, n_occ_pad_x, n_unocc_lo, n_unocc_len, n_unocc_pad_y)(v)
            if return_sliced_v:
                sliced_v_out = (
                    v_ou, v_uo_t, 0, n_occ_hi, n_occ_pad_x, n_unocc_lo, n_unocc_len, n_unocc_pad_y,
                )
            e_x = _slice_pad_host(e, 1, 0, n_occ_hi, n_occ_pad_x, P(None, "x"))
            e_y = _slice_pad_host(e, 1, n_unocc_lo, n_unocc_len, n_unocc_pad_y, P(None, "y"))
            f_x = _slice_pad_host(f, 1, 0, n_occ_hi, n_occ_pad_x, P(None, "x"))
            f_y = _slice_pad_host(f, 1, n_unocc_lo, n_unocc_len, n_unocc_pad_y, P(None, "y"))
            sp_r = ()
            if metal_split:
                diag_np = (np.asarray(pair_split.diag_host, dtype=np.float64)
                           if hasattr(pair_split, "diag_host")
                           else np.asarray(jax.device_get(pair_split.operands(v)[0]), dtype=np.float64))
                var_h = getattr(pair_split, "var_host", None)
                var_np = (np.zeros(diag_np.shape[1:], dtype=np.float64)
                          if var_h is None else np.asarray(var_h, dtype=np.float64))
                mom_dev = device_put_process_local_cached(
                    np.asarray(pair_split.moment, dtype=np.float64), replicated)
                qv_src = getattr(pair_split, "q_v", None)
                if qv_src is not None:
                    qv_tile = _qv_window_slicer(
                        mesh, 0, n_occ_hi, n_occ_pad_x, n_unocc_lo, n_unocc_len, n_unocc_pad_y)(qv_src)
                else:
                    qv_tile = _raw_qv_kernel(mesh)(v_ou, mom_dev)
                sp_r = (
                    _slice_pad_host(diag_np, 2, 0, n_occ_hi, n_occ_pad_x, P(None, None, "x")),
                    _slice_pad_host(diag_np, 2, n_unocc_lo, n_unocc_len, n_unocc_pad_y, P(None, None, "y")),
                    _slice_pad_host(var_np, 1, 0, n_occ_hi, n_occ_pad_x, P(None, "x")),
                    _slice_pad_host(var_np, 1, n_unocc_lo, n_unocc_len, n_unocc_pad_y, P(None, "y")),
                    qv_tile,
                    _slice_pad_host(surface, 1, 0, n_occ_hi, n_occ_pad_x, P(None, "x")),
                    _slice_pad_host(surface, 1, n_unocc_lo, n_unocc_len, n_unocc_pad_y, P(None, "y")),
                    mom_dev,
                )
            ex_box = ((n_unocc_lo, n_occ_hi, n_unocc_lo, n_occ_hi)
                      if n_unocc_lo < n_occ_hi else None)
            interband = _s_tensor_kernel(
                mesh, nb_logical=int(nb_logical), metal_split=metal_split,
                x_window=(0, n_occ_hi), y_window=(n_unocc_lo, int(nb_logical)),
                exclude_box=ex_box, dual_rect=True, padded_omega=True,
                per_k=use_star_sym)(
                    v_ou, e_x, e_y, f_x, f_y, omega_dev, pref_a, eta_a,
                    v_uo_t, n_live_blocks_dev, *sp_r)
        else:
            split = ()
            if metal_split:
                d_x, d_y, var_x, var_y, qv_tile, moment = pair_split.operands(v)
                split = (d_x, d_y, var_x, var_y, qv_tile,
                         device_put_process_local(surface, NamedSharding(mesh, P(None, "x"))),
                         device_put_process_local(surface, NamedSharding(mesh, P(None, "y"))),
                         moment)
            interband = _s_tensor_kernel(
                mesh, nb_logical=int(nb_logical), metal_split=metal_split,
                padded_omega=True, per_k=use_star_sym)(
                    v,
                    device_put_process_local(e, NamedSharding(mesh, P(None, "x"))),
                    device_put_process_local(e, NamedSharding(mesh, P(None, "y"))),
                    device_put_process_local(f, NamedSharding(mesh, P(None, "x"))),
                    device_put_process_local(f, NamedSharding(mesh, P(None, "y"))),
                    omega_dev, pref_a, eta_a, n_live_blocks_dev, *split)
        if use_star_sym:
            interband_p = np.asarray(jax.device_get(interband), dtype=np.complex128)[:, :n_omega_i]
            interband_host = _star_rotate_parent_s_tensor(interband_p, star_sym)
        else:
            interband_host = np.asarray(jax.device_get(interband), dtype=np.complex128)[:n_omega_i]
    rep3 = NamedSharding(mesh, P(None, None, None))
    if not include_surface:
        out_s = device_put_process_local(np.ascontiguousarray(interband_host), rep3)
        return (out_s, sliced_v_out) if return_sliced_v else out_s
    if int(v.shape[0]) != 3:
        raise ValueError(
            "packed energy-scaled transition jets do not yet have a derived "
            "metallic Drude completion; surface_weight_kn is admitted only "
            "for the incumbent three-Cartesian-velocity path")
    if drude_tensor is not None:
        drude_host = np.asarray(
            jax.device_get(drude_tensor) if isinstance(drude_tensor, jax.Array) else drude_tensor,
            dtype=np.complex128)
        if drude_host.shape != (3, 3):
            raise ValueError(
                "head_s_tensor_sharded: drude_tensor must be (3, 3), got "
                f"{drude_host.shape}.")
    else:
        drude_dev = head_drude_tensor_sharded(
            v,
            surface,
            e,
            mesh=mesh,
            nb_logical=int(nb_logical),
            cell_volume=float(cell_volume),
            nk_tot=int(nk_tot),
            nspin=int(nspin),
            nspinor=int(nspinor),
            pair_split=pair_split,
            star_sym=star_sym,
        )
        drude_host = np.asarray(jax.device_get(drude_dev), dtype=np.complex128)
    z_host = omega_np + 1j * float(eta_ry)
    # The exact static metallic limit is Thomas-Fermi, not the omega->0
    # value of the dynamic Drude expression.  Leave an exact zero-frequency
    # slot untouched here; ``head_samples_from_s`` replaces that slot with
    # the separately averaged TF model when surface weights are present.
    with np.errstate(divide="ignore", invalid="ignore"):
        inv_z2 = np.where(np.abs(z_host) > 1.0e-15, 1.0 / (z_host * z_host), 0.0 + 0.0j)
    total_host = interband_host + drude_host[None, :, :] * inv_z2[:, None, None]
    out_s = device_put_process_local(np.ascontiguousarray(total_host), rep3)
    return (out_s, sliced_v_out) if return_sliced_v else out_s


def _raw_hall_kernel(mesh: Mesh, *, nb_logical: int) -> Callable:
    """Distributed occupied-state Berry-overlap contraction.

    This is the band-tiled form of ``orbital_magnetization.cB``.  It returns
    the axial cross product before physical prefactors; no band matrix is
    gathered and only the three-component reduction is replicated.
    """
    key = ("static_gauge_raw_hall", mesh_key(mesh), int(nb_logical))
    hit = _KERNEL_CACHE.get(key)
    if hit is not None:
        return hit
    ax_x, ax_y = _mesh_xy(mesh)

    def _local(gamma_local, e_bra, e_ket, f_bra, f_ket, deps_tol):
        nx, ny = gamma_local.shape[-2:]
        ix = jax.lax.axis_index(ax_x) * nx + jnp.arange(nx)
        iy = jax.lax.axis_index(ax_y) * ny + jnp.arange(ny)
        logical = (
            (ix[:, None] < nb_logical)
            & (iy[None, :] < nb_logical)
        )[None, :, :]
        dE = e_bra[:, :, None] - e_ket[:, None, :]
        separated = jnp.abs(dE) > deps_tol
        inv_dE2 = jnp.where(
            logical & separated,
            1.0 / jnp.square(jnp.where(separated, dE, 1.0)),
            0.0,
        )
        weight = f_bra[:, :, None] * inv_dE2

        gx, gy, gz = gamma_local
        # Hermiticity gives Gamma_b[m,n] = conj(Gamma_b[n,m]), avoiding a
        # transpose/all-to-all of the band tile.  This is exactly the axial
        # product used by psp.orbital_response.orbital_pieces_at_k.
        cross = jnp.stack((
            gy * jnp.conj(gz) - gz * jnp.conj(gy),
            gz * jnp.conj(gx) - gx * jnp.conj(gz),
            gx * jnp.conj(gy) - gy * jnp.conj(gx),
        ))
        cB_raw = jnp.einsum("akij,kij->a", cross, weight, optimize=True)

        # A degeneracy joining differently occupied states invalidates the
        # ordinary insulating SOS expression; report one small flag rather
        # than silently clipping it into a Hall number.
        unsafe = jnp.any(
            logical
            & (~separated)
            & (jnp.abs(f_bra[:, :, None] - f_ket[:, None, :]) > 1.0e-12))
        return (
            ordered_psum(cB_raw, (ax_x, ax_y)),
            jax.lax.psum(unsafe.astype(jnp.int32), (ax_x, ax_y)),  # exact-reduce: int32 counts
        )

    sm = shard_map(
        _local,
        mesh=mesh,
        in_specs=(
            P(None, None, "x", "y"),
            P(None, "x"),
            P(None, "y"),
            P(None, "x"),
            P(None, "y"),
            P(),
        ),
        out_specs=(P(None), P()),
        check_vma=False,
    )
    kernel = jax.jit(sm)
    _KERNEL_CACHE[key] = kernel
    return kernel


def raw_hall_pseudovector_sharded(
    gamma_raw,
    energies_kn_ry,
    occupations_kn,
    *,
    mesh: Mesh,
    nb_logical: int,
    cell_volume: float,
    nk_tot: int,
    nspin: int,
    nspinor_wfn: int,
    degeneracy_tolerance_ry: float = 1.0e-10,
):
    r"""Derive the schema's real raw Hall pseudovector from ``Gamma_raw``.

    The accepted raw Breit vertex and physical Pauli velocity are

    ``Gamma_raw = (alpha_FS/2) v_Ry`` and
    ``j = c Gamma_raw = v_Ry/2``.

    Let ``cB`` be the incumbent orbital-magnetization Berry overlap built
    from ``v_Ry``.  With state capacity
    ``C=2/(nspin*nspinor_wfn)``, the immutable-schema convention is

    ``sigma_H_raw = -(alpha_FS*C/(2*Omega_cell)) Im(cB)``.

    This implementation contracts the same transaction's ``Gamma_raw``
    directly, so ``cB_raw=(alpha_FS/2)^2 cB`` and the applied prefactor is
    equivalently ``-C/(Omega_cell*Nk*(alpha_FS/2))``.  The minus sign is the
    documented occupied-Berry/Hall sign; ``static_hall_linear_response``
    later inserts ``CT[a,i] = -i epsilon[b,a,i] sigma_H[b]`` -- the MINUS
    is not independent of this one.  The live Adler--Wiser response
    energy-orders the bra and conjugates the row (``P = -Delta*D``), so its
    linear CT imaginary part is the negative of the occupied-bra Berry
    tensor stored here (``cacc4e07``; oracles
    ``tests/test_qsgw_parallel_transport_head.py::
    test_raw_hall_matches_orbital_cB_owner_and_documented_sign`` and
    ``tests/test_photon_head_sign_oracle.py::
    test_part_a_definitions_share_one_convention``).
    """
    from common.bispinor_init import HALFALPHA

    gamma = jnp.asarray(gamma_raw, dtype=jnp.complex128)
    e = jnp.asarray(energies_kn_ry, dtype=jnp.float64)
    f = jnp.asarray(occupations_kn, dtype=jnp.float64)
    if gamma.ndim != 4 or gamma.shape[1] != 3:
        raise ValueError(
            "gamma_raw must be (nk,3,nb,nb) from "
            f"sweep_uniform_current_matrix_elements; got {gamma.shape}")
    if gamma.shape[2] != gamma.shape[3]:
        raise ValueError("gamma_raw band matrices must be square")
    if e.shape != f.shape or tuple(e.shape) not in (
            (int(gamma.shape[0]), int(nb_logical)),
            (int(gamma.shape[0]), int(gamma.shape[2]))):
        raise ValueError(
            f"energy/occupation shapes {e.shape}/{f.shape} do not match "
            "the logical or stored band extent of gamma_raw "
            f"{gamma.shape} (nb_logical={int(nb_logical)})")
    if not (0 < int(nb_logical) <= int(gamma.shape[2])):
        raise ValueError(
            f"need 0 < nb_logical <= stored nb={gamma.shape[2]}; "
            f"got {nb_logical}")
    if not np.isfinite(float(cell_volume)) or float(cell_volume) <= 0.0:
        raise ValueError("cell_volume must be positive")
    if int(nk_tot) <= 0 or int(nspin) <= 0 or int(nspinor_wfn) <= 0:
        raise ValueError("nk_tot, nspin, and nspinor_wfn must be positive")
    if int(gamma.shape[0]) != int(nk_tot):
        raise ValueError(
            "raw Hall requires one Gamma_raw row per full-BZ k point: "
            f"gamma_raw nk={int(gamma.shape[0])}, nk_tot={int(nk_tot)}. "
            "IBZ/subset rows must be unfolded through the symmetry service "
            "before the 1/Nk normalization is applied")
    if float(degeneracy_tolerance_ry) <= 0.0:
        raise ValueError("degeneracy_tolerance_ry must be positive")

    # ``sweep_uniform_current_matrix_elements`` stores both band axes at the
    # mesh-divisible carrier extent, while WFN energies/occupations are the
    # logical file manifold.  Use the repository padding owner rather than
    # forcing a producer to manufacture padded electronic states.  The
    # kernel's explicit ``nb_logical`` mask makes these storage rows inert.
    if int(e.shape[1]) != int(gamma.shape[2]):
        from runtime.padding import pad_axis
        e = pad_axis(e, int(gamma.shape[2]), axis=1).array
        f = pad_axis(f, int(gamma.shape[2]), axis=1).array

    # Reuse the incumbent head manifold's one padding/sharding owner.  The
    # transpose is a view putting the replicated component axis first.
    vertex = jnp.transpose(gamma, (1, 0, 2, 3))
    e_zero = np.zeros_like(e) if isinstance(e, np.ndarray) else _zeros_like_head_table_program()(e)
    vertex, e, f, _ = _pad_head_band_manifold(
        vertex, e, f, e_zero, mesh=mesh)
    cB_raw, unsafe = _raw_hall_kernel(
        mesh, nb_logical=int(nb_logical))(
            vertex,
            e,
            e,
            f,
            f,
            jnp.asarray(float(degeneracy_tolerance_ry), dtype=jnp.float64),
        )
    if int(np.asarray(unsafe)):
        raise ValueError(
            "GATE static_gauge_raw_hall_degenerate: differently occupied "
            "states are degenerate within degeneracy_tolerance_ry; the "
            "insulating occupied-state Berry SOS formula is undefined")
    capacity = 2.0 / (float(nspin) * float(nspinor_wfn))
    prefactor = -capacity / (
        float(cell_volume) * float(nk_tot) * float(HALFALPHA))
    return jnp.asarray(
        prefactor * jnp.imag(cB_raw), dtype=jnp.float64)


def static_gauge_hall_transaction(
    uniform_gauge,
    *,
    wfn,
    sym,
    band_start: int,
    band_stop: int,
    mesh: Mesh,
    degeneracy_tolerance_ry: float = 1.0e-10,
) -> StaticGaugeHallTransaction:
    r"""Produce the artifact-ready Hall term from one canonical transaction.

    ``uniform_gauge`` must be the result of
    :func:`common.mtxel_sweep.sweep_uniform_current_matrix_elements`.  Hall
    production consumes its current block.  (The complete sweep,
    ``sweep_uniform_gauge_matrix_elements``, was deleted on 2026-09-02 with
    the rest of the stranded FULL-seam producers; the ``complete`` branch
    below is therefore unreachable; it was not removed inside a dead-code
    commit that must not touch a live producer's contract.)  Exact contact and optional
    transfer-q1/q2 fields are validated when present, but they are not
    materialized merely to reduce Hall: on a realistic band manifold that
    would make a three-number reduction retain many unrelated band matrices.
    A complete response producer must separately require those fields under
    its own capability gate; the charge+Hall model records them as omitted.

    Energies and occupations are read from the same ``WfnLoader`` and unfolded
    from its file wedge through :func:`symmetry_maps.unfold_file_wedge_to_full_bz`.
    Consequently ``Gamma_raw``, energies and occupations all have one row per
    physical full-BZ k before the sole ``1/Nk`` normalization is applied.  No
    driver-local star reconstruction, wavefunction reopen, band-matrix gather,
    FFT, current operator, or second Hall contraction is introduced here.
    """
    from common.mtxel_sweep import UniformGaugeCurrentMatrixElements
    from common.parallel_transport import wfn_fingerprint
    from symmetry_maps import unfold_file_wedge_to_full_bz

    if not isinstance(uniform_gauge, UniformGaugeCurrentMatrixElements):
        raise TypeError(
            "static gauge Hall production requires the canonical "
            "uniform-gauge current transaction")

    start, stop = int(band_start), int(band_stop)
    logical = stop - start
    if start != 0 or logical <= 0 or stop > int(wfn.nbands):
        raise ValueError(
            "static gauge Hall band interval must start at band zero and "
            f"satisfy 0 < stop <= WFN.nbands; got [{start},{stop})")
    if int(wfn.nspin) != 1:
        raise ValueError(
            "static gauge Hall transaction currently requires nspin=1: "
            "Gamma_raw has no explicit spin-channel axis")

    gamma = uniform_gauge.gamma_raw
    nk_tot = int(sym.nk_tot)
    if (gamma.ndim != 4 or int(gamma.shape[0]) != nk_tot
            or int(gamma.shape[1]) != 3
            or int(gamma.shape[2]) != int(gamma.shape[3])
            or int(gamma.shape[2]) < logical):
        raise ValueError(
            "canonical static gauge Hall transaction requires full-BZ "
            "Gamma_raw[nk,3,nb,nb] with both band carriers covering the "
            f"logical interval: got {gamma.shape}, nk_tot={nk_tot}, "
            f"logical bands={logical}")

    fingerprint = str(
        uniform_gauge.hamiltonian_config_operator_fingerprint).strip()
    if (not fingerprint.startswith("sha256:")
            or len(fingerprint) != len("sha256:") + 64
            or any(c not in "0123456789abcdef" for c in fingerprint[7:])):
        raise ValueError(
            "uniform-gauge Hall transaction lacks the canonical "
            "Hamiltonian/config/operator SHA-256 fingerprint")

    energies_file = np.asarray(
        wfn.energies[0, :, start:stop], dtype=np.float64)
    occupations_file = np.asarray(
        wfn.occs[0, :, start:stop], dtype=np.float64)
    if (energies_file.shape != (int(sym.nk_red), logical)
            or occupations_file.shape != energies_file.shape):
        raise ValueError(
            "WFN energy/occupation file-wedge tables do not match the "
            f"requested Hall manifold: {energies_file.shape}/"
            f"{occupations_file.shape}, expected "
            f"{(int(sym.nk_red), logical)}")
    if np.any((occupations_file != 0.0) & (occupations_file != 1.0)):
        raise ValueError(
            "static gauge Hall artifact production is insulating-only and "
            "requires exact 0/1 occupations")
    occupations_above = np.asarray(
        wfn.occs[0, :, stop:], dtype=np.float64)
    if np.any(occupations_above != 0.0):
        raise ValueError(
            "static gauge Hall band interval omits occupied WFN states; "
            "increase band_stop")

    energies_full = unfold_file_wedge_to_full_bz(sym, energies_file)
    occupations_full = unfold_file_wedge_to_full_bz(sym, occupations_file)
    sigma_H = raw_hall_pseudovector_sharded(
        gamma,
        energies_full,
        occupations_full,
        mesh=mesh,
        nb_logical=logical,
        cell_volume=float(wfn.cell_volume),
        nk_tot=nk_tot,
        nspin=int(wfn.nspin),
        nspinor_wfn=int(wfn.nspinor),
        degeneracy_tolerance_ry=float(degeneracy_tolerance_ry),
    )
    return StaticGaugeHallTransaction(
        sigma_H=sigma_H,
        hamiltonian_config_operator_fingerprint=fingerprint,
        wfn_fingerprint=wfn_fingerprint(wfn),
        band_start=start,
        band_stop=stop,
        nk_tot=nk_tot,
        producer_id=_STATIC_GAUGE_HALL_PRODUCER_ID,
        _producer_token=_STATIC_GAUGE_HALL_TOKEN,
    )


def _static_gauge_hall_transaction_from_artifact(
    *, sigma_H, hamiltonian_config_operator_fingerprint: str,
    wfn_fingerprint: str, band_start: int, band_stop: int, nk_tot: int,
    operator_stamps: dict, mesh: Mesh,
) -> StaticGaugeHallTransaction:
    """Place a loader-validated Hall vector on the run mesh."""
    sigma = device_put_process_local(
        np.asarray(sigma_H, dtype=np.float64),
        NamedSharding(mesh, P()))
    return StaticGaugeHallTransaction(
        sigma_H=sigma,
        hamiltonian_config_operator_fingerprint=(
            hamiltonian_config_operator_fingerprint),
        wfn_fingerprint=wfn_fingerprint,
        band_start=int(band_start),
        band_stop=int(band_stop),
        nk_tot=int(nk_tot),
        producer_id=_STATIC_GAUGE_HALL_PRODUCER_ID,
        _producer_token=_STATIC_GAUGE_HALL_TOKEN,
        operator_stamps=tuple(sorted(dict(operator_stamps).items())),
    )


@dataclass(frozen=True)
class IterationHeadResponse:
    """Direct head and centroid-sharded wings before the body Schur fold."""

    omegas: tuple[complex, ...]
    S_direct: jax.Array
    Y_x: jax.Array | None
    Z_y: jax.Array | None
    static_kappa2_bohr2: float | None
    static_Y_x: jax.Array | None
    static_Z_y: jax.Array | None
    sigma_energies_ry: np.ndarray
    sigma_occupations: np.ndarray
    efermi_ry: float
    #: Metals only: the Fermi-surface (Drude) tensor ``D_ab`` in the S
    #: convention, ``omega_p(qhat)^2 = 8 pi qhat.D.qhat`` (Ry^2).  Reported
    #: by the drivers so every metallic log carries its plasma frequency.
    drude_tensor: np.ndarray | None = None
    #: Metals only: the velocity atoms of the intraband response
    #: (``fermi_surface.FermiSurfaceIntraband``), whose moments are ``N0``
    #: and ``drude_tensor``; the q = 0 cell evaluates it at every sample.
    fermi_surface: object | None = None
    #: ``(names, shares[n_terms, 3], link_bound, sigma_zeroed)`` from
    #: :func:`velocity_term_shares`, :func:`link_correction_bound` and
    #: :func:`qp_velocity` (why the Sigma term is zero, or None), for the
    #: per-map head block (``sc_iteration._record_head_block``).
    velocity_terms: tuple | None = None
    #: Dense sum set only (``head_dense_file``): ``M(z) = S_d,sum S_d,cell^-1``
    #: ``(n_omega, 3, 3)``, with ``S_direct`` the sum set's and ``Y_x``/``Z_y``
    #: the GW mesh's; the fold is ``head_correction.scaled_head_fold``.
    #: ``None``: the GW mesh is the sum set and the fold is today's.
    fold_scale: jax.Array | None = None
    #: Metals with a static row: the static intraband body block
    #: ``chi_FS = -C sum_kn w_kn u_kn u_kn^T`` (1, n_mu, n_mu), ``P(None, 'x', 'y')``,
    #: built by :func:`_metal_static_head` from the operands of ``static_Y_x``
    #: and ``static_kappa2_bohr2``; every static row's Gamma body is dressed by it
    #: (:func:`metal_static_gamma_body`).
    static_chi_fs: jax.Array | None = None
    #: ``(nb_logical, nspin, nspinor)`` of ``static_chi_fs`` (its band window
    #: and capacity), read by :func:`static_fermi_surface_swap`.
    static_fs_shape: tuple | None = None
    #: Metals with a static row and FD smearing: ``chi_FS - chi_FS^FD`` fused
    #: in the same single ``u = sum_s |psi|^2`` pass as ``static_Y_x`` and
    #: ``static_chi_fs``, plus its content/carrier authentication key.
    static_chi_fs_swap: jax.Array | None = None
    static_chi_fs_swap_key: tuple | None = None
    #: Optional metallic deck overrides active when building this response.
    drude_omega_p_override_ev: float | None = None
    static_kappa_override_bohr: float | None = None


@dataclass(frozen=True)
class IterationHeadSamples:
    """Per-iteration q=0 samples plus the matching active QP spectrum."""

    omegas: tuple[complex, ...]
    samples: tuple[object, ...]
    sigma_energies_ry: np.ndarray
    sigma_occupations: np.ndarray
    efermi_ry: float
    #: A separately certified scalar resolvent model; legacy/RPA callers leave None.
    scalar_model: dict | None = None

    def at(self, omega):
        z = complex(omega)
        for known, sample in zip(self.omegas, self.samples):
            if abs(z - known) <= 1.0e-12:
                return sample
        raise KeyError(
            f"QSGW iteration head has no sample at omega={z} Ry; "
            f"available={self.omegas}."
        )


def _metal_override_values(config) -> tuple[float | None, float | None, str]:
    """Return ``(omega_p_override_ev, kappa_override_bohr, metal_head_model)``."""
    head = getattr(config, "head", None)
    wp_raw = getattr(head, "metal_drude_omega_p_ev", None)
    kp_raw = getattr(head, "metal_kappa_tf_bohr", None)
    wp_ov = None if wp_raw is None else float(wp_raw)
    kp_ov = None if kp_raw is None else float(kp_raw)
    model = str(getattr(head, "metal_head_model", "drude") or "drude").strip().lower()
    if model not in ("drude", "lindhard"):
        raise ValueError(
            f"GATE metal_head_model: unknown metal_head_model={model!r}; "
            "want 'drude' or 'lindhard'")
    return wp_ov, kp_ov, model


def _apply_metal_drude_override(drude_tensor, fermi_surface, omega_p_override_ev: float | None):
    """Apply isotropic ``metal_drude_omega_p_ev`` override to ``(drude_tensor, fermi_surface)``."""
    if omega_p_override_ev is None:
        return drude_tensor, fermi_surface
    from gw.fermi_surface import FermiSurfaceIntraband, isotropic_drude_tensor

    d_override = isotropic_drude_tensor(omega_p_override_ev)
    fs_override = (
        None if fermi_surface is None
        else FermiSurfaceIntraband.with_drude_override(fermi_surface, d_override)
    )
    return d_override, fs_override


def _metal_intraband(response):
    """The metallic head's intraband atoms, ``None`` on an insulator."""
    if response.drude_tensor is None:
        return None
    if response.fermi_surface is None:
        raise ValueError(
            "metallic head response carries a Drude tensor but no Fermi-surface "
            "intraband model (gw.qsgw_head.metal_intraband_model)")
    return response.fermi_surface


def metal_intraband_model(velocity_cart, surface_weight_kn, energies_kn_ry, *,
                          mesh: Mesh, nb_logical: int, cell_volume: float,
                          nk_tot: int, nspin: int, nspinor: int, bvec_cart,
                          kgrid, is_2d: bool = False, star_sym=None,
                          full_surface_weight_kn=None):
    """``(D, atoms, split)`` of a metal: one pair split, one surface table.

    The split (:func:`metal_pair_split`) is built once from this velocity and
    handed to every kernel that cuts pairs; ``D``, each state's intraband
    velocity spread, and the exact-multiplet ``physical_drude`` (``phi -> 0``)
    all come from ONE single sharded pass over ``velocity_cart``, and the atoms
    (``fermi_surface.FermiSurfaceIntraband``) reproduce ``Re D`` and ``N0``.
    When ``star_sym`` is supplied, ``velocity_cart`` / ``surface_weight_kn`` /
    ``energies_kn_ry`` are parent-indexed and the Drude tensor + Fermi-surface
    velocity atoms are rotated onto the full BZ via star symmetry.
    """
    from gw.fermi_surface import FermiSurfaceIntraband

    split = metal_pair_split(velocity_cart, mesh=mesh, bvec_cart=bvec_cart,
                             kgrid=kgrid, is_2d=is_2d,
                             energies_kn_ry=energies_kn_ry,
                             nb_logical=int(nb_logical))
    surface = jnp.asarray(surface_weight_kn, dtype=jnp.float64)
    drude, spread, physical_drude = head_drude_tensor_sharded(
        velocity_cart, surface, energies_kn_ry, mesh=mesh,
        nb_logical=int(nb_logical), cell_volume=float(cell_volume),
        nk_tot=int(nk_tot), nspin=int(nspin), nspinor=int(nspinor),
        pair_split=split, with_spread=True, with_physical=True,
        star_sym=star_sym)
    drude = np.asarray(drude)
    nb_l = int(nb_logical)
    e_host = np.asarray(
        jax.device_get(energies_kn_ry) if isinstance(energies_kn_ry, jax.Array) else energies_kn_ry,
        dtype=np.float64)[:, :nb_l]
    diag_raw = (split.diag_host if split.diag_raw_host is None
                else split.diag_raw_host)[:, :, :nb_l]
    vbar = split.diag_host[:, :, :nb_l]
    # Gauge-invariant multiplet spread: m2_raw = diag_raw diag_raw^T + spread
    # sums over each degenerate multiplet M to the exact Drude tensor block
    # sum_N phi_{MN} Re Tr(P_M v^H P_N v). Averaging m2_raw over M and
    # subtracting vbar_M vbar_M^T keeps sum W u u^T == D to machine precision
    # while making every Fermi-surface velocity atom unitary-gauge invariant.
    m2_raw = np.einsum("akn,bkn->abkn", diag_raw, diag_raw) + np.moveaxis(spread[:, :nb_l], (2, 3), (0, 1))
    from gw.degen_average import average_within_degenerate_sets
    m2_avg = average_within_degenerate_sets(m2_raw, e_host)
    spread_inv = np.moveaxis(m2_avg, (0, 1), (2, 3)) - np.einsum("akn,bkn->knab", vbar, vbar)
    capacity = 2.0 / (float(max(int(nspin), 1)) * float(max(int(nspinor), 1)))
    if star_sym is not None:
        from symmetry_maps import star_tables_of

        irr, sidx, _nss = star_tables_of(star_sym)
        irr_np = np.asarray(irr, dtype=np.intp)
        R_k = np.asarray(
            star_sym.cartesian_action(np.asarray(sidx, dtype=np.int64), axial=False, time_odd=True),
            dtype=np.float64,
        )
        if full_surface_weight_kn is not None:
            full_surf = np.asarray(full_surface_weight_kn, dtype=np.float64)[:, :nb_l]
        else:
            full_surf = np.asarray(surface_weight_kn, dtype=np.float64)[irr_np, :nb_l]
        fs_bands = np.flatnonzero(np.any(full_surf > 0.0, axis=0))
        b_fs_hi = int(fs_bands[-1]) + 1 if fs_bands.size else 0
        if b_fs_hi > 0:
            vbar_full = np.einsum("kab,bkn->akn", R_k, vbar[:, irr_np, :b_fs_hi])
            spread_full = np.einsum("kai,knij,kbj->knab", R_k, spread_inv[irr_np, :b_fs_hi], R_k)
        else:
            vbar_full = np.zeros((3, int(irr_np.size), 0), dtype=np.float64)
            spread_full = np.zeros((int(irr_np.size), 0, 3, 3), dtype=np.float64)
        atoms = FermiSurfaceIntraband(
            full_surf[:, :b_fs_hi], vbar_full, spread_full, drude,
            capacity=capacity, cell_volume=float(cell_volume), nk_tot=int(nk_tot))
    else:
        spread_out = np.array(spread, copy=True)
        spread_out[:, :nb_l] = spread_inv
        atoms = FermiSurfaceIntraband(
            np.asarray(surface_weight_kn, dtype=np.float64)[:, :nb_l],
            split.diag_host, spread_out, drude, capacity=capacity,
            cell_volume=float(cell_volume), nk_tot=int(nk_tot))
    atoms.physical_drude = np.asarray(physical_drude)
    return drude, atoms, split


def plasma_frequencies_ev(drude_tensor):
    """Principal ``omega_p = sqrt(8 pi eig(Re D))`` in eV of a Drude tensor."""
    from common import RYD_TO_EV
    D = np.real(np.asarray(drude_tensor))
    return np.sqrt(np.maximum(8.0 * np.pi * np.linalg.eigvalsh(0.5 * (D + D.T)),
                              0.0)) * RYD_TO_EV


def drude_offdiagonal(drude_tensor) -> float:
    """``max |Re D_ab| (a != b) / max |Re D_aa|``: zero on a cubic or
    tetragonal (m || z) crystal, whose point group forbids every
    off-diagonal; a link stencil not closed under that group shows here."""
    D = np.real(np.asarray(drude_tensor))
    off = np.abs(D - np.diag(np.diag(D)))
    return float(np.max(off) / max(float(np.max(np.abs(np.diag(D)))), 1.0e-300))


def drude_report(atoms) -> str:
    """Physical and cell-effective plasma frequencies of one metal head.

    Each prints the principal values (ascending eigenvalues) of the Drude
    tensor, not its x/y/z components; the head block prints the diagonal.
    ``offdiag`` is :func:`drude_offdiagonal` of the physical tensor.
    """
    return ("omega_p physical principal (exact multiplets, phi -> 0) = "
            + "/".join(f"{x:.6f}" for x in plasma_frequencies_ev(atoms.physical_drude))
            + f" eV (offdiag {drude_offdiagonal(atoms.physical_drude):.2e})"
            + "; q=0-cell effective principal (Fermi-surface share phi of near pairs) = "
            + "/".join(f"{x:.4f}" for x in plasma_frequencies_ev(atoms.drude_tensor))
            + " eV")


def _fold_static_kappa2(response, W_body_gamma, cell_volume, mesh):
    """Return kappa_eff^2 after the scalar static wing/body/wing fold."""
    if response.static_kappa2_bohr2 is None:
        return None
    if W_body_gamma is None:
        return response.static_kappa2_bohr2
    if response.static_Y_x is None or response.static_Z_y is None:
        raise ValueError(
            "static body-screened head requested without static density wings")
    from gw.head_correction import fold_cartesian_head_wings_sharded
    direct = jnp.asarray(
        [[-float(response.static_kappa2_bohr2) / (8.0 * np.pi)]],
        dtype=jnp.complex128,
    )
    effective = fold_cartesian_head_wings_sharded(
        direct,
        response.static_Y_x[None, :],
        W_body_gamma,
        response.static_Z_y[:, None],
        float(cell_volume),
        mesh_xy=mesh,
    )[0, 0]
    value = complex(np.asarray(effective))
    scale = max(abs(value.real), 1.0)
    if abs(value.imag) > 1.0e-8 * scale:
        raise ValueError(
            "static Schur effective head is not real: "
            f"f00_eff={value!r}")
    kappa2 = -8.0 * np.pi * value.real
    if jax.process_index() == 0:
        log.info(f"  static fold: kappa_TF^2={float(response.static_kappa2_bohr2):.8g} "
                 f"kappa_eff^2={kappa2:.8g} bohr^-2")
    if not np.isfinite(kappa2) or kappa2 <= 0.0:
        raise ValueError(
            "static Schur fold produced nonphysical screening: "
            f"kappa_eff^2={kappa2!r}")
    return float(kappa2)


def finalize_iteration_head_rows(response, terms, *, wfn, meta, config):
    """Mini-BZ-average several :func:`iteration_head_sample_terms` rows in one call.

    Row ``i`` equals ``finalize_iteration_head_sample`` of its frequency bit
    for bit; the rows share one mini-BZ draw (``head_samples_from_s``).  The
    rows of one call share their fold policy; only the static row
    (:func:`metal_static_rows`) reads its static kappa^2.
    """
    if not terms:
        return ()
    if len({(t["response_kind"], t["source_prefix"]) for t in terms}) != 1:
        raise ValueError("head rows of one call must share their fold policy")
    static = [t["static_kappa2"] for t in terms if t["static_row"]]
    s_items = [t["S_effective"] for t in terms]
    if any(isinstance(x, jax.Array) for x in s_items):
        # Single batched D2H transfer for all frequency rows (avoids 32-40 per-row stalls).
        s_all = np.asarray(
            jax.device_get(jnp.stack([jnp.asarray(x, dtype=jnp.complex128) for x in s_items])),
            dtype=np.complex128)
    else:
        s_all = np.stack([np.asarray(x, dtype=np.complex128) for x in s_items])
    return head_samples_from_s(
        s_all,
        tuple(t["omega"] for t in terms),
        wfn=wfn,
        meta=meta,
        config=config,
        static_kappa2_bohr2=(
            static[0] if static else getattr(response, "static_kappa2_bohr2", None)
        ),
        intraband=_metal_intraband(response),
        response_kind=terms[0]["response_kind"],
        source_prefix=terms[0]["source_prefix"],
    )


def _meta_sys_dim(meta) -> int:
    """Resolve ``meta.sys_dim`` as an integer (defaulting to 3 only when unset)."""
    dim = getattr(meta, "sys_dim", 3)
    return 3 if dim is None else int(dim)


def iteration_head_sample_terms(
    response: IterationHeadResponse,
    omega_index: int,
    W_body_gamma=None,
    *,
    meta,
    config,
    mesh: Mesh,
):
    """One frequency's replicated 3x3 head tensor, folded while ``W_body_gamma`` is resident.

    Returns the ``head_correction = off`` sample itself, or a dict of the
    operands :func:`finalize_iteration_head_rows` averages.  Only the 3x3
    result outlives the call.  ``W_body_gamma`` is the route's own Gamma body
    (tangential model, MPA sample); on a metal's static row it is dressed here
    by the map's static intraband block (:func:`metal_static_gamma_body`), on
    every route, before both the 3x3 interband fold and the Thomas-Fermi fold.
    """
    from gw.gw_config import HeadCorrection, coerce_head_correction

    policy = coerce_head_correction(
        getattr(config.head, "correction", HeadCorrection.FULL))
    index = int(omega_index)
    if not 0 <= index < len(response.omegas):
        raise IndexError(
            f"head frequency index {index} outside [0,{len(response.omegas)})")
    if policy is HeadCorrection.OFF:
        from gw.head_correction import HeadResponseKind, HeadSample
        return HeadSample(
            vc0=0.0j, wcoul0=0.0j, source="head_correction=off",
            omega=response.omegas[index], S_cart=None,
            response_kind=HeadResponseKind.OFF,
            sys_dim=_meta_sys_dim(meta))
    S_effective = response.S_direct[index]
    use_fold = (
        policy is HeadCorrection.FULL and W_body_gamma is not None)
    intraband = _metal_intraband(response)
    static_kappa2 = response.static_kappa2_bohr2
    static_row = bool(_static_rows(
        (response.omegas[index],), config, metal=intraband is not None)[0])
    W = None
    if use_fold:
        if response.Y_x is None or response.Z_y is None:
            raise ValueError(
                "body-screened QSGW head requested without head/body wings")
        W = jnp.asarray(W_body_gamma)
        if (
            int(W.shape[-2]) != int(response.Y_x.shape[-1])
            or int(W.shape[-1]) != int(response.Z_y.shape[-2])
        ):
            raise ValueError(
                "QSGW head-wing centroid extents do not match W(Gamma): "
                f"Y={response.Y_x.shape}, W={W.shape}, Z={response.Z_y.shape}")
        if static_row and intraband is not None:
            # A metal's static row: the z -> 0 limit at fixed q of the body.
            W = metal_static_gamma_body(W[None], response, meta=meta,
                                        config=config, mesh=mesh)[0]
        from gw.head_correction import fold_cartesian_head_wings_sharded
        S_effective = fold_cartesian_head_wings_sharded(
            response.S_direct[index],
            response.Y_x[index],
            W,
            response.Z_y[index],
            float(meta.cell_volume),
            mesh_xy=mesh,
            fold_scale=(None if response.fold_scale is None
                        else response.fold_scale[index]),
        )
    _, kappa_ov, _ = _metal_override_values(config)
    if static_row and intraband is not None and kappa_ov is not None:
        static_kappa2 = float(kappa_ov) ** 2
    elif use_fold and static_row:
        static_kappa2 = _fold_static_kappa2(
            response, W, float(meta.cell_volume), mesh)
    return dict(
        omega=complex(response.omegas[index]),
        static_row=static_row,
        # Keep on device so callers looping over 32-40 frequencies batch one D2H transfer
        # in finalize_iteration_head_rows instead of stalling host/device per row.
        S_effective=S_effective,
        static_kappa2=static_kappa2,
        response_kind=("full_local_fields" if use_fold
                       else "direct_irreducible"),
        source_prefix=("head_schur" if use_fold else "head_direct"),
    )


def can_eagerly_fold_screening_head(response, config) -> bool:
    """True when ``response`` carries centroid wings ready for eager q=0 fold during screening."""
    if response is None:
        return False
    from gw.gw_config import HeadCorrection, coerce_head_correction
    policy = coerce_head_correction(
        getattr(getattr(config, "head", None), "correction", HeadCorrection.FULL))
    if policy is not HeadCorrection.FULL:
        return False
    return (
        getattr(response, "Y_x", None) is not None
        and getattr(response, "Z_y", None) is not None
        and bool(getattr(response, "omegas", ()))
    )


def fold_screening_head_role(
    response: IterationHeadResponse,
    omega_ry: complex,
    W_gamma_2d: jax.Array,
    *,
    meta,
    config,
    mesh: Mesh,
) -> dict | None:
    """Eagerly fold one live ``(mu_X, mu_Y)`` screening ``W(q=0)`` row into its 3x3 head tensor.

    Runs on GPU while ``W(q=0)`` is already resident inside 1-q host-staged
    screening so callers never retain ``W0_gamma`` / ``W_probe_gamma`` (``2*M``)
    in host RAM or reload/stack ``4*M`` on GPU in :func:`finalize_iteration_head_samples`.
    Unlike :func:`iteration_head_sample_terms` (MPA/tangential), screening's
    static ``W(q=0)`` already carries ``static_fermi_surface_swap`` on a metal
    and is folded verbatim to match :func:`finalize_iteration_head_samples`.
    """
    if not can_eagerly_fold_screening_head(response, config):
        return None
    z = complex(omega_ry)
    match = [i for i, om in enumerate(response.omegas) if abs(z - complex(om)) <= 1.0e-12]
    if not match:
        return None
    idx = int(match[0])
    W = jnp.asarray(W_gamma_2d)
    if (
        int(W.shape[-2]) != int(response.Y_x.shape[-1])
        or int(W.shape[-1]) != int(response.Z_y.shape[-2])
    ):
        raise ValueError(
            "QSGW head-wing centroid extents do not match W(Gamma): "
            f"Y={response.Y_x.shape}, W={W.shape}, Z={response.Z_y.shape}")
    from gw.head_correction import fold_cartesian_head_wings_sharded
    S_eff_dev = fold_cartesian_head_wings_sharded(
        response.S_direct[idx],
        response.Y_x[idx],
        W,
        response.Z_y[idx],
        float(meta.cell_volume),
        mesh_xy=mesh,
        fold_scale=(None if response.fold_scale is None else response.fold_scale[idx]),
    )
    timing.stage_wait(S_eff_dev)
    S_eff_host = np.asarray(jax.device_get(S_eff_dev), dtype=np.complex128)
    if isinstance(S_eff_dev, jax.Array) and not S_eff_dev.is_deleted():
        S_eff_dev.delete()
    intraband = _metal_intraband(response)
    static_kappa2 = response.static_kappa2_bohr2
    static_indices = np.flatnonzero(_static_rows(
        response.omegas, config, metal=intraband is not None))
    folded_kappa2 = None
    _, kappa_ov, _ = _metal_override_values(config)
    if static_kappa2 is not None and static_indices.size:
        if static_indices.size != 1:
            raise ValueError(
                "static metallic head requires exactly one static response row")
        if idx == int(static_indices[0]):
            if kappa_ov is not None:
                folded_kappa2 = float(kappa_ov) ** 2
            else:
                folded_kappa2 = _fold_static_kappa2(
                    response, W, float(meta.cell_volume), mesh)
    return dict(
        omega_index=idx,
        omega=complex(response.omegas[idx]),
        S_effective=S_eff_host,
        static_kappa2=folded_kappa2,
    )


def finalize_iteration_head_samples(
    response: IterationHeadResponse,
    *,
    wfn,
    meta,
    config,
    mesh: Mesh,
    requests=None,
    W_by_role=None,
    folded_head_terms: dict | None = None,
) -> IterationHeadSamples:
    """Apply the optional body Schur fold and mini-BZ-average the head.

    ``W_by_role`` is the already-screened finite-G/centroid body returned by
    :func:`gw.screening.compute_screening`.  Flat q index zero is Gamma in
    the production C-order convention, and its singular head channel is
    absent, so ``W_by_role[role][0]`` is precisely the body operand required
    by the bordered-Dyson reduction.

    ``folded_head_terms`` (optional, produced eagerly on GPU during 1-q
    host-staged screening via :func:`fold_screening_head_role`) supplies the
    already-folded replicated 3x3 ``S_effective`` (144 B/role) so no
    ``W(Gamma)`` rows are retained on host or reloaded/stacked on GPU.

    Passing neither ``W_by_role`` nor ``folded_head_terms`` intentionally
    produces the direct-head result.  This keeps the one-shot diagnostic API
    and X-only path unchanged.
    """
    from gw.gw_config import HeadCorrection, coerce_head_correction

    policy = coerce_head_correction(
        getattr(config.head, "correction", HeadCorrection.FULL))
    if policy is HeadCorrection.OFF:
        from gw.head_correction import HeadResponseKind, HeadSample
        sys_dim = _meta_sys_dim(meta)
        samples = tuple(
            HeadSample(
                vc0=0.0j, wcoul0=0.0j, source="head_correction=off",
                omega=z, S_cart=None,
                response_kind=HeadResponseKind.OFF,
                sys_dim=sys_dim)
            for z in response.omegas)
        return IterationHeadSamples(
            omegas=response.omegas, samples=samples,
            sigma_energies_ry=response.sigma_energies_ry,
            sigma_occupations=response.sigma_occupations,
            efermi_ry=response.efermi_ry)
    S_effective = response.S_direct
    intraband = _metal_intraband(response)
    static_kappa2 = response.static_kappa2_bohr2
    static_indices = np.flatnonzero(_static_rows(
        response.omegas, config, metal=intraband is not None))

    use_prefolded = (
        policy is HeadCorrection.FULL
        and bool(folded_head_terms)
        and requests is not None
        and all(
            req.role in folded_head_terms and folded_head_terms[req.role] is not None
            for req in requests
        )
    )
    if use_prefolded:
        reqs = tuple(requests)
        if len(reqs) != len(response.omegas):
            raise ValueError(
                f"head has {len(response.omegas)} frequencies but screening "
                f"has {len(reqs)} requests")
        s_rows = []
        for idx, (omega, req) in enumerate(zip(response.omegas, reqs)):
            if abs(complex(req.omega_ry) - omega) > 1.0e-12:
                raise ValueError(
                    f"head/screening frequency mismatch: {omega} vs "
                    f"{req.omega_ry} ({req.role})")
            term = folded_head_terms[req.role]
            if int(term["omega_index"]) != idx:
                raise ValueError(
                    f"prefolded head index mismatch for role {req.role!r}: "
                    f"got {term['omega_index']}, expected {idx}")
            s_rows.append(np.asarray(term["S_effective"], dtype=np.complex128))
        S_effective = np.stack(s_rows, axis=0)
        _, kappa_ov, _ = _metal_override_values(config)
        if static_kappa2 is not None and static_indices.size:
            if static_indices.size != 1:
                raise ValueError(
                    "static metallic head requires exactly one static response row")
            if kappa_ov is not None:
                static_kappa2 = float(kappa_ov) ** 2
            else:
                s_term = folded_head_terms[reqs[int(static_indices[0])].role]
                if s_term.get("static_kappa2") is not None:
                    static_kappa2 = float(s_term["static_kappa2"])
        samples = head_samples_from_s(
            S_effective,
            response.omegas,
            wfn=wfn,
            meta=meta,
            config=config,
            static_kappa2_bohr2=static_kappa2,
            intraband=intraband,
            response_kind="full_local_fields",
            source_prefix="head_schur",
        )
        return IterationHeadSamples(
            omegas=response.omegas,
            samples=samples,
            sigma_energies_ry=response.sigma_energies_ry,
            sigma_occupations=response.sigma_occupations,
            efermi_ry=response.efermi_ry,
        )

    use_fold = policy is HeadCorrection.FULL and bool(W_by_role)
    if use_fold:
        if response.Y_x is None or response.Z_y is None:
            raise ValueError(
                "body-screened QSGW head requested without head/body wings")
        if requests is None:
            raise ValueError("screening requests are required to match W roles")
        reqs = tuple(requests)
        if len(reqs) != len(response.omegas):
            raise ValueError(
                f"head has {len(response.omegas)} frequencies but screening "
                f"has {len(reqs)} requests")
        W_gamma = []
        for omega, req in zip(response.omegas, reqs):
            if abs(complex(req.omega_ry) - omega) > 1.0e-12:
                raise ValueError(
                    f"head/screening frequency mismatch: {omega} vs "
                    f"{req.omega_ry} ({req.role})")
            try:
                W_role = W_by_role[req.role]
            except KeyError as exc:
                raise KeyError(
                    f"screening did not return required head role {req.role!r}") \
                    from exc
            # q = 0 is its own orbit: the wedge row is the full-zone row.
            from .cohsex_sigma import interaction_operator
            W_gamma.append(interaction_operator(W_role).representative_row(0))
        W_gamma = jnp.stack(W_gamma, axis=0)
        # Hard lifetime boundary (the bounded full-head fold needs a
        # fresh-fit lifetime boundary): force this
        # tiny (n_omega, mu_X, mu_Y) Gamma extraction eagerly, INSTEAD of
        # letting it stay queued behind whatever the caller does next.  Every
        # other stage this array's inputs pass through (screening.py's
        # chi/Dyson solves) already ends on an explicit
        # ``block_until_ready()``; ``qsgw_head.py`` had none, so this whole
        # module's only synchronization used to be the FIRST host readback
        # in ``head_samples_from_s``, which is why an OOM anywhere upstream
        # of it always surfaced there instead of at its own site.  This does
        # not change the value or its sharding -- only when the allocator is
        # asked to account for it -- so it is a pure scheduling change with
        # no bit-exactness impact.
        timing.stage_wait(W_gamma)
        if (
            int(W_gamma.shape[-2]) != int(response.Y_x.shape[-1])
            or int(W_gamma.shape[-1]) != int(response.Z_y.shape[-2])
        ):
            raise ValueError(
                "QSGW head-wing centroid extents do not match W(Gamma): "
                f"Y={response.Y_x.shape}, W={W_gamma.shape}, "
                f"Z={response.Z_y.shape}")
    if use_fold:
        # These roles' Gamma rows are screening.compute_static_w's.  On a metal
        # that row is already the static Gamma body of every route: the role
        # swaps its Matsubara row's Fermi-Dirac diagonal block for the head's
        # chi_FS (static_fermi_surface_swap), so it is metal_static_gamma_body
        # of its interband body and is folded here as it is.
        from gw.head_correction import fold_cartesian_head_wings_sharded
        S_effective = fold_cartesian_head_wings_sharded(
            response.S_direct,
            response.Y_x,
            W_gamma,
            response.Z_y,
            float(meta.cell_volume),
            mesh_xy=mesh,
            fold_scale=response.fold_scale,
        )
        timing.stage_wait(S_effective)
    _, kappa_ov, _ = _metal_override_values(config)
    if static_kappa2 is not None and static_indices.size and kappa_ov is not None:
        if static_indices.size != 1:
            raise ValueError(
                "static metallic head requires exactly one static response row")
        static_kappa2 = float(kappa_ov) ** 2
    elif use_fold and static_kappa2 is not None and static_indices.size:
        if static_indices.size != 1:
            raise ValueError(
                "static metallic head requires exactly one static response row")
        static_kappa2 = _fold_static_kappa2(
            response, W_gamma[static_indices[0]], float(meta.cell_volume), mesh)
    samples = head_samples_from_s(
        S_effective,
        response.omegas,
        wfn=wfn,
        meta=meta,
        config=config,
        static_kappa2_bohr2=static_kappa2,
        intraband=intraband,
        response_kind=("full_local_fields" if use_fold
                       else "direct_irreducible"),
        source_prefix=("head_schur" if use_fold else "head_direct"),
    )
    return IterationHeadSamples(
        omegas=response.omegas,
        samples=samples,
        sigma_energies_ry=response.sigma_energies_ry,
        sigma_occupations=response.sigma_occupations,
        efermi_ry=response.efermi_ry,
    )


def _extra_chi_rows(extras, *, lindhard_blocks=None):
    """Every screened row's ``chi_extra`` [Z, n] on one mini-BZ batch ``q`` [n, 3], or None.

    ``extras[i]`` is:
    * ``None`` (no extra q-dependent intraband term beyond ``q.S.q``),
    * ``("constant", c)`` (static metallic Thomas-Fermi ``-kappa_eff^2 / (8 pi)``), or
    * ``("lindhard", z_eff2)`` (dynamic anisotropic Lindhard polarizability at
      ``z_eff^2 = z (z + i M(z))`` on the rescaled Fermi-surface velocity atoms
      in ``lindhard_blocks = (w_blocks, u_blocks)``).
    """
    if all(e is None for e in extras):
        return None
    has_lindhard = any(e is not None and e[0] == "lindhard" for e in extras)
    if not has_lindhard:
        constant = np.asarray([0.0 if e is None else e[1] for e in extras],
                              dtype=np.complex128)

        def rows(q):
            return jnp.broadcast_to(jnp.asarray(constant)[:, None], (len(extras), q.shape[0]))
        return rows

    if lindhard_blocks is None:
        raise ValueError("_extra_chi_rows: lindhard rows require lindhard_blocks=(w_blocks, u_blocks)")
    lind_indices = [i for i, e in enumerate(extras) if e is not None and e[0] == "lindhard"]
    z_eff2_lind = np.asarray([extras[i][1] for i in lind_indices], dtype=np.complex128)
    const_vals = np.asarray(
        [e[1] if (e is not None and e[0] == "constant") else 0.0 for e in extras],
        dtype=np.complex128,
    )
    w_blocks_j = jnp.asarray(lindhard_blocks[0], dtype=jnp.float64)
    u_blocks_j = jnp.asarray(lindhard_blocks[1], dtype=jnp.float64)
    lind_idx_j = jnp.asarray(lind_indices, dtype=jnp.int32)
    z_eff2_j = jnp.asarray(z_eff2_lind, dtype=jnp.complex128)
    const_j = jnp.asarray(const_vals, dtype=jnp.complex128)
    n_rows = len(extras)

    def rows(q):
        from gw.fermi_surface import scalar_lindhard_chi_rows
        nq = int(np.shape(q)[0])
        out = jnp.broadcast_to(const_j[:, None], (n_rows, nq))
        lind = scalar_lindhard_chi_rows(q, z_eff2_j, w_blocks_j, u_blocks_j)
        return out.at[lind_idx_j].set(lind)

    return rows


def head_samples_from_s(
    S_cart_omega,
    omegas_ry,
    *,
    wfn,
    meta,
    config,
    static_kappa2_bohr2: float | None = None,
    response_kind="direct_irreducible",
    source_prefix: str = "qsgw_parallel_transport",
    intraband=None,
) -> tuple[object, ...]:
    """Convert replicated 3x3 S tensors to mini-BZ averaged head samples.

    ``intraband`` (``fermi_surface.FermiSurfaceIntraband``) marks a metal
    whose ``S`` carries the q-first Drude term ``D / z^2``.  Under
    ``metal_head_model = "drude"`` (the default), every dynamic row keeps the
    generalized Drude term ``D r(z) / z^2`` with the Fermi-liquid memory
    function of :func:`drude_memory_damping` (``r = 1`` at ``gamma_0 = 0``;
    ``docs/theory/metal-q0-head.md`` §3–4).  Under
    ``metal_head_model = "lindhard"``, ``D / z^2`` is subtracted from dynamic
    rows (zero double-counting) and replaced by the local-field-rescaled
    anisotropic Lindhard function of the velocity atoms, bridging static
    Thomas-Fermi (``-kappa_eff^2/(8 pi)``) continuously across the Landau
    particle-hole cone ``|z| ~ q v_F`` into generalized Drude
    ``q.D r(z).q / z^2``; when the 24-pt imaginary-axis moment rule is present,
    companion generalized-Drude averages are evaluated on the same mini-BZ draw
    and attached as ``HeadSample.moment_wcoul0`` so :func:`head_moment_m1`
    remains finite and quadrature-converged.

    Optional deck overrides ``metal_drude_omega_p_ev`` (isotropic Drude plasma
    frequency) and ``metal_kappa_tf_bohr`` (effective static
    Thomas-Fermi screening wavevector) are honored idempotently here as well as
    during head response assembly.
    """
    from gw.head_correction import (
        HeadResponseKind, HeadSample, compute_q0_averages,
        compute_q0_averages_screened, resolve_head_override)

    # This is the first host readback of ``S_cart_omega`` for callers that
    # do not already sync it (``finalize_iteration_head_samples`` now does,
    # at its own site -- see the lifetime-boundary comment there).  Report
    # what is live HERE too so a caller that skips that boundary (the
    # per-sample ``finalize_iteration_head_sample`` diagnostic entry point,
    # or a future one) still gets an attributable snapshot instead of a bare
    # RESOURCE_EXHAUSTED at this line.
    S_host = np.asarray(S_cart_omega, dtype=np.complex128)
    intraband_drude = None if intraband is None else np.asarray(intraband.drude_tensor, dtype=np.complex128)
    omega_p_ov, kappa_ov, metal_model = _metal_override_values(config)
    target_drude = intraband_drude
    if intraband is not None and omega_p_ov is not None:
        from gw.fermi_surface import isotropic_drude_tensor
        target_drude = isotropic_drude_tensor(omega_p_ov)
    eff_kappa2 = (
        float(kappa_ov) ** 2
        if (intraband is not None and kappa_ov is not None)
        else static_kappa2_bohr2
    )
    omegas = tuple(complex(z) for z in np.asarray(omegas_ry).reshape(-1))
    if S_host.shape != (len(omegas), 3, 3):
        raise ValueError(
            f"S_cart_omega must be ({len(omegas)},3,3), got {S_host.shape}."
        )
    params = {
        "vhead": config.head.vhead,
        "whead_0freq": config.head.whead_0freq,
        "whead_imfreq": config.head.whead_imfreq,
    }
    kind = HeadResponseKind(response_kind)
    analytic_sphere = bool(getattr(
        config.head, "analytic_q0_sphere", config.head.head_minibz_average))
    wcoul0_eta = float(getattr(config.head, "wcoul0_eta", 0.0) or 0.0)
    use_lindhard = (intraband is not None and metal_model == "lindhard")
    lindhard_blocks = None
    if use_lindhard:
        from gw.fermi_surface import _intraband_blocks, rescale_intraband_atoms
        lind_kappa2 = (
            float(eff_kappa2)
            if eff_kappa2 is not None
            else (8.0 * np.pi * float(intraband.dos) if float(intraband.dos) > 0.0 else None)
        )
        w_eff, u_eff = rescale_intraband_atoms(
            intraband,
            target_kappa2_bohr2=lind_kappa2,
            target_drude_tensor=target_drude,
        )
        lindhard_blocks = _intraband_blocks(w_eff, u_eff)

    # Pass 1: each row's cell-average operands.  Every row but a Thomas-Fermi
    # kappa^2 row averages v/(1 - v(q.S.q + chi_extra)) on the one mini-BZ
    # draw, so those rows share it in ONE call below (one device copy of the
    # draw, one <v>) instead of one call per frequency.
    rows = []
    drude_companion_s: dict[int, np.ndarray] = {}
    for row_idx, (z, S) in enumerate(zip(omegas, S_host)):
        override = resolve_head_override(params, z)
        if override is not None:
            rows.append(("override", z, override, None, False, False))
            continue
        static_row = bool(_static_rows((z,), config, metal=intraband is not None)[0])
        is_static_metal = eff_kappa2 is not None and static_row
        extra_chi = None
        is_lindhard_row = False
        if intraband is not None and static_row and not is_static_metal:
            raise ValueError(
                "metallic head: the static row needs its Thomas-Fermi kappa^2 "
                "(IterationHeadResponse.static_kappa2_bohr2)")
        if intraband is not None and not static_row:
            damping = drude_memory_damping(z, config)
            r_z = (1.0 + 0.0j) if damping is None else (1.0 - damping)
            z_s = z + 1j * wcoul0_eta
            z_s2 = z_s * z_s
            if use_lindhard:
                # Subtract embedded D_in_S / z_s^2 so the Drude limit is never
                # double-counted alongside the anisotropic Lindhard atoms.
                S_inter = S - intraband_drude / z_s2
                S_drude_row = S_inter + target_drude * (r_z / z_s2)
                drude_companion_s[row_idx] = S_drude_row
                S = S_inter
                extra_chi = ("lindhard", z_s2 / r_z)
                is_lindhard_row = True
            else:
                if omega_p_ov is not None and not np.array_equal(target_drude, intraband_drude):
                    S = S + (target_drude * r_z - intraband_drude) / z_s2
                elif damping is not None:
                    # D/z^2 -> D r(z)/z^2, r = 1 - damping.
                    S = S - target_drude * (damping / z_s2)
        elif is_static_metal and intraband is not None:
            # The folded static slot is the z -> 0+ limit of the same cell
            # function: interband q.S(0).q (epsilon_inf) plus Thomas-Fermi,
            # <8 pi / (q.eps_inf.q + kappa^2)>, never <8 pi/(q^2+kappa^2)>.
            extra_chi = ("constant", -float(eff_kappa2) / (8.0 * np.pi))
        static_from_s = is_static_metal and intraband is not None
        rows.append(("screened" if (static_from_s or not is_static_metal)
                     else "kappa2", z, S, extra_chi, is_static_metal, is_lindhard_row))
    screened = [i for i, r in enumerate(rows) if r[0] == "screened"]
    companion_orig_indices: list[int] = []
    if use_lindhard and drude_companion_s:
        xi_rule, _ = head_quadrature_rule()
        z_arr = np.asarray(omegas, dtype=np.complex128)
        rule_hits = [np.flatnonzero(np.abs(z_arr - 1j * x) <= 1.0e-14) for x in xi_rule]
        if all(h.size == 1 for h in rule_hits):
            for h in rule_hits:
                oi = int(h[0])
                if oi in drude_companion_s:
                    companion_orig_indices.append(oi)
    averages = {}
    moment_averages: dict[int, complex] = {}
    if screened:
        s_stack = [rows[i][2] for i in screened] + [
            drude_companion_s[oi] for oi in companion_orig_indices
        ]
        e_stack = [rows[i][3] for i in screened] + [None] * len(companion_orig_indices)
        vc0, wcoul0 = compute_q0_averages_screened(
            wfn, meta, s_stack,
            extra_chi_rows=_extra_chi_rows(e_stack, lindhard_blocks=lindhard_blocks),
            analytic_sphere=analytic_sphere)
        vc0 = complex(vc0)
        n_main = len(screened)
        averages.update(zip(screened, ((vc0, w) for w in wcoul0[:n_main])))
        for oi, w_m in zip(companion_orig_indices, wcoul0[n_main:]):
            moment_averages[oi] = complex(w_m)
    for i, row in enumerate(rows):
        if row[0] == "kappa2":
            averages[i] = compute_q0_averages(
                wfn, jnp.asarray(0.0, dtype=jnp.float64), meta,
                S_cart=None,
                static_kappa2=jnp.asarray(eff_kappa2, dtype=jnp.float64),
                analytic_sphere=analytic_sphere, extra_chi=None)
    # Pass 2: read back once per row, in the caller's order.
    sys_dim = _meta_sys_dim(meta)
    out = []
    for i, (label, z, S, _, is_static_metal, is_lindhard_row) in enumerate(rows):
        if label == "override":
            out.append(S)
            continue
        vc0, wc0 = averages[i]
        dyn_prefix = f"{source_prefix}_lindhard" if is_lindhard_row else source_prefix
        out.append(
            HeadSample(
                vc0=complex(vc0),
                wcoul0=complex(wc0),
                source=(
                    (f"{source_prefix}_tf"
                     if is_static_metal else source_prefix)
                    if abs(z) <= 1.0e-14
                    else f"{dyn_prefix}(omega={z} Ry)"
                ),
                omega=z,
                S_cart=(S if label == "screened" else None),
                response_kind=kind,
                sys_dim=sys_dim,
                moment_wcoul0=moment_averages.get(i),
            )
        )
    return tuple(out)


def metal_static_rows(omegas, config) -> np.ndarray:
    """Which plan nodes are a metallic head's static row, ``(n_omega,)`` bool.

    The exact origin, and the metal plan's shifted origin ``z = i*shift``
    (``gw.mpa.sampling.metal_origin_shift``, deck ``mpa_metal_origin_shift_ry``).
    There ``|z| ~ 2e-5 Ry << q_cell u_F``: every Lindhard atom of the q = 0
    cell is static to ``|z|/(q_cell u_F) ~ 4e-4``, so the row is the
    ``z -> 0`` limit at fixed q (docs/theory/metal-q0-head.md section 3).  The
    builders evaluate it at ``z = 0`` (:func:`metal_response_nodes`): the
    interband ``S(0)`` and wings, no ``D/z^2``, no dynamic intraband wing; the
    sample owners read it as Thomas-Fermi with the static fold.
    """
    from gw.head_fit import metal_origin_shift
    z = np.asarray(omegas, dtype=np.complex128).reshape(-1)
    origin = 1j * metal_origin_shift(config.mpa.metal_origin_shift_ry, "Ry")
    return (np.abs(z) <= 1.0e-14) | (np.abs(z - origin) <= 1.0e-14)


def _static_rows(omegas, config, *, metal) -> np.ndarray:
    """A head plan's static rows: ``z = 0``, and on a metal :func:`metal_static_rows`."""
    if metal:
        return metal_static_rows(omegas, config)
    return np.abs(np.asarray(omegas, dtype=np.complex128).reshape(-1)) <= 1.0e-14


def metal_response_nodes(omegas, config, *, metal):
    """The z at which the head operands are evaluated for each plan node.

    An insulator's nodes unchanged; a metal's static rows at ``z = 0``: the
    head kernels here and the tangential Gamma body
    (``tangential_head.build_tangential_head``), so the static fold is
    real on an ordered store too.
    """
    if not metal:
        return omegas
    z = np.asarray(omegas, dtype=np.complex128).reshape(-1)
    return np.where(metal_static_rows(z, config), 0.0 + 0.0j, z)



#: Order and scale ``xi_0`` (Ry) of the head's imaginary-axis moment rule
#: (:func:`head_quadrature_rule`).  Worst relative M_1 error of ONE
#: undamped pole (the hardest integrand; a continuum is smoother), N = 24:
#: 1.5e-9 for Omega in [0.1, 5] Ry, 3.4e-7 in [0.03, 10] Ry, 2.4e-4 in
#: [0.01, 30] Ry.
HEAD_QUADRATURE_ORDER = 24
HEAD_QUADRATURE_SCALE_RY = 0.5


def head_quadrature_rule(order=HEAD_QUADRATURE_ORDER, scale_ry=HEAD_QUADRATURE_SCALE_RY):
    r"""Nodes ``xi_j`` (Ry) and weights ``w_j``: ``int_0^inf dxi g(xi) ~ sum_j w_j g(xi_j)``.

    Gauss-Legendre in ``t in (0, 1)`` with ``xi = xi_0 t/(1 - t)``,
    ``dxi = xi_0 dt/(1 - t)^2``.  For one pole of the head's moment
    integrand, ``[W^c(i xi) - W^c(0)]/xi^2 = 2B/(Omega (xi^2 + Omega^2))``,
    the mapped integrand is smooth on the closed interval: finite at
    ``t = 0`` and ``-W^c(0)/(xi_0 t^2)`` at ``t = 1``.
    """
    t, w = np.polynomial.legendre.leggauss(int(order))
    t, w = 0.5 * (t + 1.0), 0.5 * w
    xi = float(scale_ry) * t / (1.0 - t)
    return xi, w * float(scale_ry) / (1.0 - t) ** 2


def head_quadrature_omegas(config) -> tuple[complex, ...]:
    """The moment rule's nodes ``i xi_j`` (Ry) that a head plan appends after its fit nodes.

    Every builder evaluates the head there exactly as at a fit node (direct
    ``S``, wings, the fold through ``W_body(Gamma, i xi)``); the fit then pins
    ``M_1`` (:func:`head_moment_m1`, ``gw.mpa.model._pin_static_head_sample``).
    None when the head is off; none for the BGW finite-q0 head, whose
    samples are finite-q epsilon rows of the body's own chi samples; and none
    for the four-current sector head (``bispinor_gw = full_tangential``,
    ``gw_config.uses_direct_bispinor_tangential_head``), which has no scalar
    pole fit to pin (its rows were built and never read).
    """
    from gw.gw_config import (HeadCorrection, coerce_head_correction,
                              uses_direct_bispinor_tangential_head)
    head = config.head
    if (coerce_head_correction(getattr(head, "correction", HeadCorrection.FULL))
            is HeadCorrection.OFF
            or uses_direct_bispinor_tangential_head(config)):
        return ()
    xi, _ = head_quadrature_rule()
    return tuple(1j * float(x) for x in xi)


def head_moment_m1(samples, omegas, *, metal, order=HEAD_QUADRATURE_ORDER,
                   scale_ry=HEAD_QUADRATURE_SCALE_RY):
    r"""``M_1 = sum_p B_p/Omega_p^2 = (1/pi) int_0^inf dxi [W^c_h(i xi) - W^c_h(0^+)]/xi^2``.

    The moment the on-shell head derivative reads,
    ``d Sigma_h/d omega (delta = 0) = -M_1/(Omega N_k)``
    (``head_correction.compute_complex_pole_head_sigma_diag``), on the head's
    own rows: ``samples[i]`` at ``omegas[i]``, which must contain every node
    of :func:`head_quadrature_rule`.  ``W^c_h(0^+)`` is the ``xi -> 0`` limit
    of the SAME dynamic model the rule samples: an insulator's ``z = 0`` row;
    a metal's generalized Drude model, whose ``epsilon_M(i xi) -> infinity``
    gives ``W^c_h(0^+) = -<v>``.  A metal's static row (Thomas-Fermi,
    ``-<v> + t``) is a different limit; subtracting it would add ``-t/xi^2``.
    Returns ``None`` when the rows carry no rule (an ``off``, BGW finite-q0
    or ladder head).
    """
    z = np.asarray([complex(x) for x in omegas], dtype=np.complex128)
    xi, weight = head_quadrature_rule(order, scale_ry)
    rows = [np.flatnonzero(np.abs(z - 1j * x) <= 1.0e-14) for x in xi]
    if all(r.size == 0 for r in rows):
        return None
    if any(r.size != 1 for r in rows):
        raise ValueError(
            "head moment rule: the head rows carry part of the imaginary-axis "
            f"rule ({sum(r.size == 1 for r in rows)} of {xi.size} nodes)")
    quad = [samples[int(r[0])] for r in rows]
    wc = np.asarray([
        complex(s.moment_wcoul0 if getattr(s, "moment_wcoul0", None) is not None else s.wcoul0)
        - complex(s.vc0)
        for s in quad
    ])
    if metal:
        limit = -np.asarray([complex(s.vc0) for s in quad])
    else:
        static = np.flatnonzero(np.abs(z) <= 1.0e-14)
        if static.size != 1:
            raise ValueError("head moment rule: an insulating head needs its z = 0 row")
        s0 = samples[int(static[0])]
        limit = complex(s0.wcoul0) - complex(s0.vc0)
    return complex(np.sum(weight * (wc - limit) / xi ** 2) / np.pi)


def drude_memory_damping(z, config):
    r"""``1 - r(z)`` of the Fermi-liquid generalized Drude head, or ``None`` at ``gamma_0 = 0``.

    ``epsilon_intra(z) = -omega_p^2 / (z (z + i M(z)))``, ``r = z/(z + i M)``,
    with the one-pole memory function ``M(z) = gamma_0 (-i z)/(Gamma - i z)``:
    analytic in the upper half plane (pole at ``z = -i Gamma``); on the real
    axis ``Re M(omega) = gamma_0 omega^2/(omega^2 + Gamma^2) >= 0``, the
    Fermi-liquid rate ``(gamma_0/Gamma^2) omega^2`` below ``Gamma`` and
    ``gamma_0`` above; on the imaginary axis ``M(i xi) = gamma_0 xi/(xi + Gamma)``
    is real.  ``z + i M = z (Gamma + gamma_0 - i z)/(Gamma - i z)``, so
    ``1 - r = gamma_0/(Gamma + gamma_0 - i z)``, and
    ``epsilon_M(i xi) ~ omega_p^2 Gamma/((Gamma + gamma_0) xi^2)`` as
    ``xi -> 0``: ``W^c_h(i xi) + <v> = O(xi^2)`` and ``M_1`` is finite.  (A
    constant rate, ``Gamma -> 0``, gives ``epsilon ~ omega_p^2/(gamma_0 xi)``
    and a log-divergent ``M_1``.)  Deck ``head_drude_gamma0_ev`` (``gamma_0``,
    default 0) and ``head_drude_gamma_width_ev`` (``Gamma``).
    """
    from common import RYD_TO_EV
    gamma0 = float(getattr(config.head, "drude_gamma0_ev", 0.0)) / RYD_TO_EV
    if gamma0 == 0.0:
        return None
    width = float(config.head.drude_gamma_width_ev) / RYD_TO_EV
    return gamma0 / (width + gamma0 - 1j * complex(z))


def _metal_static_head(wfns, surface, omegas, *, mesh,
                       meta, config, nb_logical, nspin, nspinor,
                       fd_weight_kn=None):
    """The static Fermi-surface block of a metal's head: the one owner.

    The ``z -> 0`` limit at fixed ``q`` of the intraband (diagonal-pair) response
    in the ``q = 0`` cell, from ONE Fermi-surface measure ``w_kn`` (the
    tetrahedron table of the Drude term, ``surface``), as three blocks of one
    negative-semidefinite static chi0 (docs/theory/metal-q0-head.md section 3):

    * head ``kappa_TF^2 = 8 pi N(E_F) / Omega``, ``N(E_F) = C sum w / N_k``;
    * wings ``Y = -C sum w u`` (``u = sum_s |psi|^2`` at the centroids);
    * body ``chi_FS = -C sum w u u^T``, which every static row's Gamma body
      takes (:func:`metal_static_gamma_body`): a ``q = 0`` pair sum, the
      tangential model and every MPA sample at ``z != 0`` have no diagonal
      pairs, so they continue to the interband body only.

    Wings, ``chi_FS``, and (when ``fd_weight_kn`` is supplied) the static
    screening swap ``chi_FS - chi_FS^FD`` are fused into ONE single pass of
    ``u = sum_s |psi|^2`` (:func:`static_metal_head_blocks_sharded`).
    Returns ``(kappa2, static_Y_x, static_Z_y, static_chi_fs)`` when
    ``fd_weight_kn is None``, or adds ``static_chi_fs_swap`` as a 5th element
    when ``fd_weight_kn`` is supplied.
    """
    capacity = 2.0 / (float(max(int(nspin), 1)) * float(max(int(nspinor), 1)))
    kappa2 = (8.0 * np.pi * capacity
              * float(np.sum(np.asarray(surface, dtype=np.float64)))
              / float(meta.nk_tot) / float(meta.cell_volume))
    static_Y_x = static_Z_y = static_chi_fs = static_chi_fs_swap = None
    if wfns is not None and metal_static_rows(omegas, config).any():
        blocks = static_metal_head_blocks_sharded(
            wfns, surface, mesh=mesh, nb_logical=int(nb_logical),
            nk_tot=int(meta.nk_tot), nspin=int(nspin), nspinor=int(nspinor),
            fd_weight_kn=fd_weight_kn)
        if fd_weight_kn is None:
            static_Y_x, static_Z_y, static_chi_fs = blocks
        else:
            static_Y_x, static_Z_y, static_chi_fs, static_chi_fs_swap = blocks
    if fd_weight_kn is None:
        return kappa2, static_Y_x, static_Z_y, static_chi_fs
    return kappa2, static_Y_x, static_Z_y, static_chi_fs, static_chi_fs_swap


def metal_static_gamma_body(W_gamma, response, *, meta, config, mesh: Mesh):
    """A metal static row's Gamma body ``W_st = (I - W_gamma chi_FS)^-1 W_gamma``.

    ``W_gamma`` (1, n_mu, n_mu) is the route's own Gamma body at the static
    row: the tangential model at ``z = 0``, or the MPA origin sample.  Both come
    from ``q = 0`` pair sums and screen with the interband chi0 only.  Dressed by
    the map's ``chi_FS`` (:func:`_metal_static_head`, the operands of the row's
    wings and ``kappa_TF^2``), the static fold is a Schur complement and
    ``0 < kappa_eff^2 <= kappa_TF^2`` on every route
    (docs/theory/metal-q0-head.md section 3).  The one producer of a metal's
    static Gamma body; :func:`iteration_head_sample_terms` and
    :func:`finalize_iteration_head_samples` are its consumers.
    """
    if response.static_chi_fs is None:
        raise ValueError("GATE metal_static_body: a metal static row needs its "
                         "static intraband block (IterationHeadResponse.static_chi_fs)")
    from gw.w_isdf import solve_w
    # solve_w donates its chi operand; the response keeps its own block.
    return solve_w(W_gamma, jnp.array(response.static_chi_fs, copy=True), meta, mesh,
                   pref=1.0)


def static_fermi_surface_swap(response, wfns, occupation_state, *, meta, mesh: Mesh):
    """``chi_FS - chi_FS^FD`` (1, n_mu, n_mu), physical normalization, or ``None``.

    The static screening role of a metal (``screening.compute_static_w``) takes
    the ``nu = 0`` Matsubara response, whose ``q = 0`` row carries the
    diagonal pairs at the Fermi-Dirac weight ``beta f (1 - f) = -df/dE``.
    Adding this to that row replaces its Fermi-surface block by the head's
    (``static_chi_fs``, the tetrahedron measure of ``kappa_TF^2`` and the
    wings); by the Woodbury identity the role's Gamma W is then
    :func:`metal_static_gamma_body` of its interband body, the static Gamma
    body of every other route.  ``None`` without a static block (no static row,
    head off) or without a Fermi-Dirac state.

    When :func:`_metal_static_head` already fused this swap block into its
    single ``u = sum_s |psi|^2`` pass on the same ``(wfns, f_kn, kT)`` state,
    reuses ``response.static_chi_fs_swap`` directly with zero extra pass.
    """
    if (response is None or response.static_chi_fs is None
            or occupation_state is None or occupation_state.smearing_family != "fd"):
        return None
    nb_logical, nspin, nspinor = response.static_fs_shape
    f = np.asarray(occupation_state.f_kn, dtype=np.float64)[:, :int(nb_logical)]
    fd_weight = f * (1.0 - f) / float(occupation_state.smearing_width_ry)
    fused_swap = getattr(response, "static_chi_fs_swap", None)
    if fused_swap is not None:
        want_key = _static_swap_cache_key(
            wfns, fd_weight, int(nb_logical), int(nspin), int(nspinor))
        if getattr(response, "static_chi_fs_swap_key", None) == want_key:
            return fused_swap
    fd = static_intraband_body_sharded(
        wfns, fd_weight, mesh=mesh,
        nb_logical=int(nb_logical), nk_tot=int(meta.nk_tot), nspin=int(nspin),
        nspinor=int(nspinor))
    return response.static_chi_fs - fd


@dataclass(frozen=True)
class QPVelocity:
    r"""One SC map's velocity in the DFT band basis; consumers read U^H v U.

    ``dft_cart`` is ``v_DFT`` plus this map's Sigma term: ``D_k DeltaH``
    from the links (``parallel_transport``), ``[DeltaH, W]``
    (``interband_commutator``), or none (``dft_velocity``, or a map whose
    links cannot serve it).  The head (S, Drude, wings) and
    ``dipole_qsgw.h5`` both take this array and the map's ``U``, so the SC
    screening and the BSE dipoles see one velocity.  ``base`` is ``v_DFT``;
    ``correction`` the Sigma term added (None when absent or zeroed);
    ``bound`` the link bound (information); ``zeroed`` why the links
    cannot serve the term on any map of this run (None: served);
    ``label`` the terms in words (the dipole file's ``velocity`` stamp).
    """

    dft_cart: jax.Array
    base: jax.Array
    correction: jax.Array | None
    bound: tuple | None
    zeroed: str | None
    label: str


def qp_velocity(
    velocity_dft_cart,
    occupations_qp_kn,
    *,
    mesh: Mesh,
    nb_logical: int,
    delta_h_dft=None,
    forward_links=None,
    forward_neighbors=None,
    kgrid: tuple[int, int, int] | None = None,
    bvec_cart=None,
    collapsed_position=None,
    nb_links: int | None = None,
    link_error: float | None = None,
    velocity_base_cart=None,
    link_unserved: str | None = None,
) -> QPVelocity:
    """The owner of the SC velocity: ``v_DFT`` plus this map's Sigma term.

    ``forward_links=None`` with no ``velocity_base_cart`` is
    ``sc_head_update = dft_velocity``: ``delta_h_dft`` is unused.  With
    ``velocity_base_cart`` (``interband_commutator``) ``velocity_dft_cart``
    already holds ``v + [DeltaH, W]``.  ``parallel_transport`` adds
    ``D_k DeltaH`` whenever the source carries links.  A source whose links
    are incomplete or fail the stencil or window-hybridization gate carries
    none and names the reason in ``link_unserved``: the term is then zero
    on every map of the run, ``U^dagger v_DFT U``, with no refusal and no
    other velocity mode (owner 2026-09-30).  The link error gates nothing;
    ``link_error`` (the artifact's measured relative error) only feeds the
    logged :func:`link_correction_bound`.
    """
    v_dft_basis = jnp.asarray(velocity_dft_cart, dtype=jnp.complex128)
    base, correction, bound = v_dft_basis, None, None
    if velocity_base_cart is not None:
        # interband_commutator hands v + [DeltaH, W]: its Sigma term is the
        # difference from the DFT velocity p + i[r, V_NL].
        base = jnp.asarray(velocity_base_cart, dtype=jnp.complex128)
        correction = v_dft_basis - base
    zeroed = str(link_unserved) if link_unserved else None
    if forward_links is not None:
        if forward_neighbors is None:
            raise ValueError(
                "forward_neighbors are required when forward_links are present"
            )
        # On an outer link set the derivative is taken there and restricted
        # to the head's bands (identity when the two sets agree).
        correction = head_band_block(covariant_link_derivative(
            delta_h_dft,
            forward_links,
            forward_neighbors,
            mesh=mesh,
            kgrid=kgrid,
            bvec_cart=bvec_cart,
            collapsed_position=collapsed_position,
        ), int(nb_logical), mesh=mesh,
            nb_outer=int(nb_links or nb_logical))
        if link_error is not None:
            bound = link_correction_bound(
                correction, v_dft_basis, occupations_qp_kn,
                link_error=link_error)
        v_dft_basis = v_dft_basis + correction
    if velocity_base_cart is not None:
        label = ("v_DFT + [DeltaH, W] (interband_commutator; intraband "
                 "connection omitted)")
    elif forward_links is not None:
        label = "v_DFT + D_k DeltaH (parallel_transport links)"
    elif zeroed is not None:
        label = f"v_DFT (D_k DeltaH zeroed: {zeroed})"
    else:
        label = "v_DFT (dft_velocity: no Sigma term)"
    return QPVelocity(dft_cart=v_dft_basis, base=base, correction=correction,
                      bound=bound, zeroed=zeroed, label=label)


def _hermitianize_band_operator(op, *, mesh: Mesh):
    """Return ``0.5 * (op + op^H)`` on ``(nk, nb, nb)``, preserving 2-D ``('x','y')`` sharding."""
    arr = jnp.asarray(op, dtype=jnp.complex128)
    ax_x, ax_y = _mesh_xy(mesh)
    px, py = int(mesh.shape[ax_x]), int(mesh.shape[ax_y])
    sh = getattr(arr, "sharding", None)
    spec = getattr(sh, "spec", None)
    is_xy_sharded = (
        px == py
        and px > 1
        and spec is not None
        and len(spec) >= 3
        and spec[-2] == ax_x
        and spec[-1] == ax_y
    )
    if is_xy_sharded:
        from common.collectives import transpose_xy
        adj = jax.lax.with_sharding_constraint(
            jnp.conj(transpose_xy(arr, mesh)),
            NamedSharding(mesh, P(None, ax_x, ax_y)),
        )
        return 0.5 * (arr + adj)
    return 0.5 * (arr + jnp.swapaxes(jnp.conj(arr), -1, -2))


def hybrid_exchange_velocity(
    velocity_dft_cart,
    sigma_x_hyb_kij_ry,
    *,
    exx_fraction: float,
    forward_links,
    forward_neighbors,
    mesh: Mesh,
    kgrid,
    bvec_cart,
    nb_logical: int,
    nb_links: int | None = None,
    collapsed_position=None,
) -> tuple[jax.Array, jax.Array | None]:
    """Upgrade ``v^DFT = p + i[V_NL, r]`` to the exact hybrid velocity ``v^hyb``.

    For a hybrid Kohn-Sham starting point (HSE06, PBE0, HF),

        H^hyb = T + V^ion + V^H + V^{xc,loc} + alpha * Sigma^x_hyb,

    where ``Sigma^x_hyb`` (Ry, **negative** on occupied states — matching
    :func:`gw.cohsex_sigma.compute_sigma_x`) is evaluated with the short-range
    erfc-screened Coulomb kernel ``v^SR(q; mu) = (8 pi / q^2)(1 - exp(-q^2 / (4 mu^2)))``
    for HSE06 (``mu > 0``) or the bare Coulomb kernel for global hybrids
    (``mu = 0``), INCLUDING the ``q = 0, G = 0`` band-diagonal head
    ``-(v0 / (N_k * Omega)) * f_{nk}`` whose commutator ``-i[A_k, Sigma^{x,head}]``
    is nonzero across the gap.

    The exact velocity matrix elements of ``H^hyb`` in the starting-point Bloch
    basis (Ry * bohr) are therefore

        v^hyb = v^DFT + D_k (alpha * Sigma^x_hyb)
              = v^DFT + d_k (alpha * Sigma^x_hyb) - i [A_k, alpha * Sigma^x_hyb],

    computed gauge-covariantly through :func:`covariant_link_derivative` using
    the stored ``/parallel_transport`` Berry links.

    When ``exx_fraction == 0.0`` (semilocal PBE/LDA), this is an exact no-op
    returning ``(v_dft, None)``.

    Parameters
    ----------
    velocity_dft_cart : ``(3, nk, S_h, S_h)`` complex128
        Stored ``v^DFT = p + i[V_NL, r]`` on the head carrier ``S_h`` (Ry * bohr).
    sigma_x_hyb_kij_ry : ``(nk, na, na)`` complex128
        Exact-exchange matrix ``Sigma^x_hyb`` (Ry, negative on occupied states,
        including the ``q = 0, G = 0`` head) on ``na <= nb_links`` bands.
    exx_fraction : float
        Hybrid exact-exchange mixing ``alpha >= 0`` (e.g. ``0.25`` for HSE06/PBE0).
    forward_links : ``(n_steps, nk, S_o, S_o)`` complex128
        Unitary parallel-transport Berry links on the outer storage extent ``S_o``.
    forward_neighbors : ``(nk, n_steps)`` int64
        Full-BZ neighbour index table for ``forward_links``.
    mesh : Mesh
        2-D JAX device mesh ``('x', 'y')``.
    kgrid : tuple of 3 int
        Monkhorst-Pack k-grid dimensions.
    bvec_cart : ``(3, 3)`` float64
        Cartesian reciprocal lattice vectors (bohr^-1, rows are ``b_0, b_1, b_2``).
    nb_logical : int
        Logical band count of the output head velocity.
    nb_links : int or None, optional
        Logical band count of ``forward_links`` (defaults to ``nb_logical``).
    collapsed_position : ``(3, nk, S_o, S_o)`` complex128 or None, optional
        Stored position operator ``Z_a`` for any collapsed k-grid axis (``n_a == 1``).

    Returns
    -------
    v_hyb : ``(3, nk, S_h, S_h)`` complex128
        Upgraded hybrid velocity ``v^DFT + D_k (alpha * Sigma^x_hyb)`` in Ry * bohr.
    dv_hyb : ``(3, nk, S_h, S_h)`` complex128 or None
        The exact-exchange commutator correction ``D_k (alpha * Sigma^x_hyb)``,
        or ``None`` when ``exx_fraction == 0``.
    """
    alpha = float(exx_fraction)
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError(
            f"hybrid_exchange_velocity: exx_fraction must be finite and >= 0; got {exx_fraction!r}"
        )
    v_dft = jnp.asarray(velocity_dft_cart, dtype=jnp.complex128)
    if alpha == 0.0:
        return v_dft, None

    nb_head = int(nb_logical)
    nb_outer = int(nb_links) if nb_links is not None else nb_head
    links = jnp.asarray(forward_links, dtype=jnp.complex128)
    outer_storage = int(links.shape[-1])
    if outer_storage < nb_outer:
        raise ValueError(
            f"hybrid_exchange_velocity: forward_links extent {outer_storage} < nb_links {nb_outer}"
        )

    h_exx_active = alpha * _hermitianize_band_operator(sigma_x_hyb_kij_ry, mesh=mesh)
    if h_exx_active.ndim != 3 or h_exx_active.shape[-2] != h_exx_active.shape[-1]:
        raise ValueError(
            "hybrid_exchange_velocity: sigma_x_hyb_kij_ry must have shape (nk, na, na); "
            f"got {tuple(h_exx_active.shape)}"
        )
    nk = int(h_exx_active.shape[0])
    na = int(h_exx_active.shape[-1])
    if na > outer_storage:
        h_exx_active = h_exx_active[:, :outer_storage, :outer_storage]
        na = outer_storage

    out_sh = NamedSharding(mesh, P(None, *_mesh_xy(mesh)))
    if na == outer_storage:
        h_exx_outer = jax.lax.with_sharding_constraint(h_exx_active, out_sh)
    else:
        # Continue any uncomputed outer conduction tail smoothly at the top
        # evaluated band's diagonal while keeping mesh padding slots at 0.
        top_diag = jnp.real(h_exx_active[:, na - 1, na - 1])
        tail_diag = jnp.zeros((nk, outer_storage), dtype=jnp.float64)
        if nb_outer > na:
            tail_diag = tail_diag.at[:, na:nb_outer].set(top_diag[:, None])
        h_exx_outer = _assemble_delta_kernel(mesh, outer_storage)(h_exx_active, tail_diag)

    dv_outer = covariant_link_derivative(
        h_exx_outer,
        links,
        forward_neighbors,
        mesh=mesh,
        kgrid=kgrid,
        bvec_cart=bvec_cart,
        collapsed_position=collapsed_position,
    )
    dv = head_band_block(dv_outer, nb_head, mesh=mesh, nb_outer=nb_outer)
    return v_dft + dv, dv


def compute_hybrid_head_velocity(
    *,
    wfns,
    V_q_bare,
    V_q_hyb_sr,
    wfn,
    sym,
    meta,
    mesh: Mesh,
    config,
    input_dir: str,
    occupation_state=None,
    pt_source: ParallelTransportHeadData | None = None,
    head_resolver=None,
    nb_target: int | None = None,
    print_fn=None,
):
    """Evaluate ``v^hyb = v^DFT + D_k (alpha * Sigma^x_hyb)`` for a hybrid starting point.

    Returns ``(v_hyb_cart, dv_hyb_cart, hyb_meta)``.  For semilocal DFT
    (``exx_fraction == 0``), returns ``(None, None, hyb_meta)`` with zero work.
    When ``exx_fraction > 0`` but ``/parallel_transport`` links or ``V_q_hyb_sr``
    are unavailable, emits an explicit actionable warning and returns
    ``(None, None, hyb_meta)`` so the caller falls back cleanly to ``v^DFT``.
    """
    from file_io.hybrid_metadata import resolve_wfn_hybrid_metadata

    hyb = resolve_wfn_hybrid_metadata(wfn, mesh=mesh, warn=False)
    if not hyb.is_hybrid:
        return None, None, hyb

    if int(meta.b_id_0) != 0:
        log.warning(
            "  hybrid head velocity commutator skipped: band window starts at b0=%d != 0; "
            "falling back to v_DFT.",
            int(meta.b_id_0),
        )
        return None, None, hyb

    # 1. Resolve or load /parallel_transport Berry links.
    pt = pt_source
    if pt is None:
        from file_io.commit_state import agreed_path_exists
        from file_io.onebody import resolve_onebody_path
        from common.parallel_transport import link_stencil

        raw_pt = str(getattr(getattr(config, "paths", None), "parallel_transport_file", "") or "").strip()
        explicit_ob = str(getattr(getattr(config, "paths", None), "onebody_file", "") or "").strip()
        pt_path, _ = resolve_onebody_path(
            input_dir, (raw_pt if raw_pt else None) or (explicit_ob if explicit_ob else None),
            component="parallel_transport", legacy_name="parallel_transport.h5", mesh=mesh,
        )
        if not agreed_path_exists(pt_path, mesh=mesh):
            log.warning(
                "  hybrid head velocity commutator (%s): missing /parallel_transport Berry links "
                "at %s; falling back to v_DFT (missing i[alpha * Sigma^x_hyb, r]). "
                "Run get_onebody_mtxels.py (with parallel_transport) or enable do_preprocessing = true.",
                hyb.summary_line(), pt_path,
            )
            return None, None, hyb
        kgrid_t = tuple(int(n) for n in np.asarray(wfn.kgrid).reshape(-1)[:3])
        try:
            link_stencil(kgrid_t, _head_bvec(wfn))
        except ValueError as exc:
            log.warning(
                "  hybrid head velocity commutator (%s): k-grid %s unsupported by Berry link stencil "
                "(%s); falling back to v_DFT.",
                hyb.summary_line(), kgrid_t, str(exc).strip().splitlines()[0],
            )
            return None, None, hyb
        try:
            links_ok, _ = parallel_transport_link_state(pt_path, mesh=mesh)
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "  hybrid head velocity commutator (%s): could not inspect /parallel_transport "
                "at %s (%s); falling back to v_DFT.",
                hyb.summary_line(), pt_path, exc,
            )
            return None, None, hyb
        if not links_ok:
            log.warning(
                "  hybrid head velocity commutator (%s): /parallel_transport links at %s are "
                "incomplete; falling back to v_DFT.",
                hyb.summary_line(), pt_path,
            )
            return None, None, hyb
        try:
            pt = load_parallel_transport_head(
                pt_path, mesh=mesh, sym=sym, wfn=wfn, meta=meta, config=config,
            )
        except Exception as exc:  # noqa: BLE001
            log.warning(
                "  hybrid head velocity commutator (%s): refusing /parallel_transport at %s (%s); "
                "falling back to v_DFT.",
                hyb.summary_line(), pt_path, exc,
            )
            return None, None, hyb

    if pt.forward_links is None or pt.forward_neighbors is None:
        log.warning(
            "  hybrid head velocity commutator (%s): loaded parallel-transport source carries no "
            "Berry links; falling back to v_DFT.",
            hyb.summary_line(),
        )
        return None, None, hyb

    # 2. Select hybrid Coulomb operator V_hyb and analytical q=0, G=0 scalar v0 (Ry * bohr^3).
    from ffi import _services
    _services.ensure_on_path()
    if hyb.is_range_separated:
        if V_q_hyb_sr is None:
            log.warning(
                "  hybrid head velocity commutator (%s): short-range HSE Coulomb V_q_hyb_sr is "
                "unavailable (for example, restart = true without tmp/zeta_q.h5); falling back "
                "to v_DFT. Rerun with restart = false or write_zeta_file = true to include "
                "D_k(alpha * Sigma^x_hyb).",
                hyb.summary_line(),
            )
            return None, None, hyb
        from vcoul import hse_sr_q0_value_ry
        V_hyb = V_q_hyb_sr
        v0_hyb_ry = hse_sr_q0_value_ry(hyb.screening_parameter)
    else:
        V_hyb = V_q_bare
        if head_resolver is not None:
            v0_hyb_ry = float(np.real(head_resolver.bare_vc0().vc0))
        else:
            from vcoul import CoulombGeometry, get_kernel
            vc0_mean, _ = get_kernel(int(meta.sys_dim)).q0_average(
                CoulombGeometry.from_wfn(wfn), wfn.kgrid,
            )
            v0_hyb_ry = float(np.real(vc0_mean))

    # 3. Evaluate ISDF Sigma^x_hyb (Ry, negative on occupied states) over the link/head window.
    from .cohsex_sigma import compute_sigma_x

    nb_loaded = int(getattr(wfns.slices, "b4_logical", wfns.slices.b4)) - int(wfns.slices.b0)
    if getattr(wfns, "green_parent", None) is not None and getattr(wfns.green_parent, "psi_nmu", None) is not None:
        nb_loaded = min(nb_loaded, int(wfns.green_parent.psi_nmu.shape[1]))
    nb_eval = min(int(pt.nb_links), nb_loaded)
    if nb_eval <= 0:
        return None, None, hyb

    if occupation_state is not None:
        occ_eval = np.asarray(occupation_state.f_kn[:, :nb_eval], dtype=np.float64)
    else:
        occ_src = (
            jax.device_get(wfns.occ[:, :nb_eval])
            if isinstance(wfns.occ, jax.Array) else wfns.occ[:, :nb_eval]
        )
        occ_eval = np.asarray(occ_src, dtype=np.float64)

    pref_v0 = float(v0_hyb_ry) / (float(meta.cell_volume) * float(meta.nk_tot))
    head_diag_ry = (-pref_v0) * occ_eval

    sigma_x_hyb = compute_sigma_x(
        wfns,
        V_hyb,
        meta,
        mesh,
        occupation_state=occupation_state,
        nb_out=nb_eval,
        head_diag=head_diag_ry,
        receipt_label="Sigma_x_hyb",
    )

    nb_head_out = int(pt.nb_logical) if nb_target is None else int(nb_target)
    v_base = head_band_block(
        pt.velocity_dft_cart, nb_head_out, mesh=mesh, nb_outer=int(pt.nb_logical),
    )

    try:
        v_hyb, dv_hyb = hybrid_exchange_velocity(
            v_base,
            sigma_x_hyb,
            exx_fraction=hyb.exx_fraction,
            forward_links=pt.forward_links,
            forward_neighbors=pt.forward_neighbors,
            mesh=mesh,
            kgrid=wfn.kgrid,
            bvec_cart=_head_bvec(wfn),
            nb_logical=nb_head_out,
            nb_links=int(pt.nb_links),
            collapsed_position=pt.collapsed_position,
        )
    finally:
        if isinstance(sigma_x_hyb, jax.Array) and not sigma_x_hyb.is_deleted():
            sigma_x_hyb.delete()
        del sigma_x_hyb

    # 4. Log concise physical diagnostic (relative norm + TRS parity check).
    dv_norm, v_norm = jax.device_get((
        jnp.linalg.norm(dv_hyb),
        jnp.linalg.norm(v_base),
    ))
    rel_dv = float(dv_norm) / max(float(v_norm), 1.0e-30)
    kernel_desc = (
        f"HSE SR (mu={hyb.screening_parameter:.6g} bohr^-1, v0={v0_hyb_ry:.4g} Ry*bohr^3)"
        if hyb.is_range_separated
        else f"bare Coulomb (mu=0, v0={v0_hyb_ry:.4g} Ry*bohr^3)"
    )
    log.info(
        "  hybrid head velocity: upgraded v_DFT -> v_hyb = v_DFT + D_k(%.6g * Sigma^x_hyb) "
        "[%s, nb=%d, |dv|/|v_DFT|=%.3e]",
        hyb.exx_fraction, kernel_desc, nb_head_out, rel_dv,
    )
    if sym is not None and bool(getattr(sym, "trs_allowed", False)):
        report_trs_velocity_parity(
            "hybrid v_hyb",
            trs_velocity_parity_residual(
                v_hyb[..., :nb_head_out, :nb_head_out],
                kgrid=tuple(int(n) for n in wfn.kgrid),
                trs_measured=True,
            ),
            trs_measured=True,
        )
    if print_fn is not None:
        del print_fn
    return v_hyb, dv_hyb, hyb


@dataclass(frozen=True)
class HeadVelocityTerms:
    """One map's QP velocity, its p / V_NL / Sigma shares and Drude tensor.

    ``velocity_terms = (names, shares, bound, zeroed)`` feeds the per-map
    head block; ``drude_tensor`` (metals) is the q=0-cell Drude weight;
    ``sigma_occupations`` the occupations the block's gap reads.
    """

    v_qp: jax.Array
    velocity_terms: tuple
    drude_tensor: object
    fermi_surface: object
    pair_split: object
    sigma_occupations: np.ndarray


def head_velocity_terms(
    velocity: QPVelocity,
    U_dft_to_qp,
    energies_qp_kn_ry,
    occupations_qp_kn,
    *,
    surface_weight_qp_kn=None,
    mesh: Mesh,
    kgrid: tuple[int, int, int],
    bvec_cart,
    nb_logical: int,
    wfn,
    meta,
    velocity_kinetic_cart=None,
) -> HeadVelocityTerms:
    """The head block's operands, one owner for the scalar and four-current heads.

    Rotates ``velocity`` into the QP basis, splits it into its p, V_NL and
    Sigma shares (``velocity_term_shares``) and, on a metal, forms the
    Fermi-surface Drude tensor (``metal_intraband_model``).
    """
    v_dft_basis, base = velocity.dft_cart, velocity.base
    correction, bound, zeroed = (velocity.correction, velocity.bound,
                                 velocity.zeroed)
    v_qp = rotate_velocity_active_to_qp(v_dft_basis, U_dft_to_qp, mesh=mesh)
    # The per-map head block: p, V_NL and Sigma shares of this velocity.
    pieces = ([("p", velocity_kinetic_cart),
               ("V_NL", base - velocity_kinetic_cart)]
              if velocity_kinetic_cart is not None else [("p + V_NL", base)])
    if correction is not None:
        pieces.append(("Sigma", correction))
    names, shares = velocity_term_shares(
        v_qp, [(name, (v_qp if x is v_dft_basis else rotate_velocity_active_to_qp(
            x if isinstance(x, jax.Array) and x.dtype == jnp.complex128
            else jnp.asarray(x, dtype=jnp.complex128), U_dft_to_qp, mesh=mesh)))
            for name, x in pieces],
        nb_logical=nb_logical, surface_weight_kn=surface_weight_qp_kn,
        energies_kn=energies_qp_kn_ry, occupations_kn=occupations_qp_kn)
    if zeroed is not None:
        names, shares = names + ("Sigma",), np.vstack([shares, np.zeros((1, 3))])
    # Physical state multiplicity belongs to the source WFN.  A
    # kinetic-balance lift changes only the stored spinor representation.
    drude_tensor = fermi_surface = pair_split = None
    if surface_weight_qp_kn is not None:
        drude_tensor, fermi_surface, pair_split = metal_intraband_model(
            v_qp, surface_weight_qp_kn, energies_qp_kn_ry, mesh=mesh,
            nb_logical=nb_logical, cell_volume=float(meta.cell_volume),
            nk_tot=int(meta.nk_tot), nspin=int(wfn.nspin),
            nspinor=int(meta.nspinor_wfnfile), bvec_cart=bvec_cart,
            kgrid=kgrid, is_2d=(_meta_sys_dim(meta) == 2))
    return HeadVelocityTerms(
        v_qp=v_qp, velocity_terms=(names, shares, bound, zeroed),
        drude_tensor=drude_tensor, fermi_surface=fermi_surface,
        pair_split=pair_split,
        sigma_occupations=np.asarray(occupations_qp_kn, dtype=np.float64))


def build_iteration_head_response(
    velocity: QPVelocity,
    U_dft_to_qp,
    energies_qp_kn_ry,
    occupations_qp_kn,
    omegas_ry,
    *,
    surface_weight_qp_kn=None,
    mesh: Mesh,
    kgrid: tuple[int, int, int],
    bvec_cart,
    nb_logical: int,
    sigma_energies_ry,
    efermi_ry: float,
    wfn,
    meta,
    config,
    wfns_qp=None,
    eta_ry: float | None = None,
    velocity_kinetic_cart=None,
) -> IterationHeadResponse:
    """Build current-basis direct head and, when requested, its wings.

    ``velocity`` is this map's :func:`qp_velocity`.  Everything downstream
    of it -- the per-iteration rotation into the QP basis, S(z), the Drude
    term, the ISDF wings, the static kappa^2 -- is the SAME code on every
    head route.

    ``occupations_qp_kn`` is the ``f_kn`` of the map's solved state.  On a metal
    the static row's Fermi-surface block (``kappa_TF^2``, wings, ``chi_FS``) is
    :func:`_metal_static_head` on ``surface_weight_qp_kn``.
    """
    terms = head_velocity_terms(
        velocity, U_dft_to_qp, energies_qp_kn_ry, occupations_qp_kn,
        surface_weight_qp_kn=surface_weight_qp_kn, mesh=mesh, kgrid=kgrid,
        bvec_cart=bvec_cart, nb_logical=nb_logical, wfn=wfn, meta=meta,
        velocity_kinetic_cart=velocity_kinetic_cart)
    v_qp, velocity_terms = terms.v_qp, terms.velocity_terms
    drude_tensor, fermi_surface, pair_split = (
        terms.drude_tensor, terms.fermi_surface, terms.pair_split)
    omega_p_ov, kappa_ov, _ = _metal_override_values(config)
    if surface_weight_qp_kn is not None and omega_p_ov is not None:
        drude_tensor, fermi_surface = _apply_metal_drude_override(
            drude_tensor, fermi_surface, omega_p_ov)
    resolved_eta_ry = (
        float(config.head.wcoul0_eta)
        if eta_ry is None else float(eta_ry)
    )
    normalization_nspinor = int(meta.nspinor_wfnfile)
    nodes = metal_response_nodes(
        omegas_ry, config, metal=surface_weight_qp_kn is not None)
    if wfns_qp is not None:
        S, sliced_v = head_s_tensor_sharded(
            v_qp,
            energies_qp_kn_ry,
            occupations_qp_kn,
            nodes,
            mesh=mesh,
            nb_logical=nb_logical,
            cell_volume=float(meta.cell_volume),
            nk_tot=int(meta.nk_tot),
            nspin=int(wfn.nspin),
            nspinor=normalization_nspinor,
            eta_ry=resolved_eta_ry,
            surface_weight_kn=surface_weight_qp_kn,
            pair_split=pair_split,
            drude_tensor=drude_tensor,
            return_sliced_v=True,
        )
        Y_x, Z_y = head_wings_sharded(
            v_qp,
            wfns_qp,
            energies_qp_kn_ry,
            occupations_qp_kn,
            nodes,
            mesh=mesh,
            nb_logical=nb_logical,
            nk_tot=int(meta.nk_tot),
            nspin=int(wfn.nspin),
            nspinor=normalization_nspinor,
            eta_ry=resolved_eta_ry,
            surface_weight_kn=surface_weight_qp_kn,
            pair_split=pair_split,
            pre_sliced_v=sliced_v,
        )
        del sliced_v
    else:
        S = head_s_tensor_sharded(
            v_qp,
            energies_qp_kn_ry,
            occupations_qp_kn,
            nodes,
            mesh=mesh,
            nb_logical=nb_logical,
            cell_volume=float(meta.cell_volume),
            nk_tot=int(meta.nk_tot),
            nspin=int(wfn.nspin),
            nspinor=normalization_nspinor,
            eta_ry=resolved_eta_ry,
            surface_weight_kn=surface_weight_qp_kn,
            pair_split=pair_split,
            drude_tensor=drude_tensor,
        )
        Y_x = Z_y = None
    timing.stage_wait((S, Y_x, Z_y))
    omegas = tuple(complex(z) for z in np.asarray(omegas_ry).reshape(-1))
    static_Y_x = static_Z_y = static_chi_fs = None
    static_chi_fs_swap = static_chi_fs_swap_key = None
    static_kappa2 = None
    if surface_weight_qp_kn is not None:
        fd_weight = None
        if (wfns_qp is not None
                and getattr(config, "occ_smearing_family", None) == "fd"):
            width_ry = getattr(config, "occ_broadening_ry", None)
            if width_ry is not None and float(width_ry) > 0.0:
                f_log = np.asarray(occupations_qp_kn, dtype=np.float64)[:, :int(nb_logical)]
                fd_weight = f_log * (1.0 - f_log) / float(width_ry)
        if fd_weight is not None:
            (static_kappa2, static_Y_x, static_Z_y,
             static_chi_fs, static_chi_fs_swap) = _metal_static_head(
                wfns_qp, surface_weight_qp_kn, omegas,
                mesh=mesh, meta=meta, config=config, nb_logical=nb_logical,
                nspin=int(wfn.nspin), nspinor=normalization_nspinor,
                fd_weight_kn=fd_weight)
            if static_chi_fs_swap is not None:
                static_chi_fs_swap_key = _static_swap_cache_key(
                    wfns_qp, fd_weight, int(nb_logical),
                    int(wfn.nspin), normalization_nspinor)
        else:
            static_kappa2, static_Y_x, static_Z_y, static_chi_fs = _metal_static_head(
                wfns_qp, surface_weight_qp_kn, omegas,
                mesh=mesh, meta=meta, config=config, nb_logical=nb_logical,
                nspin=int(wfn.nspin), nspinor=normalization_nspinor)
        if kappa_ov is not None:
            static_kappa2 = float(kappa_ov) ** 2
    return IterationHeadResponse(
        omegas=omegas,
        S_direct=S,
        Y_x=Y_x,
        Z_y=Z_y,
        static_kappa2_bohr2=static_kappa2,
        static_Y_x=static_Y_x,
        static_Z_y=static_Z_y,
        sigma_energies_ry=np.asarray(sigma_energies_ry, dtype=np.float64),
        sigma_occupations=np.asarray(occupations_qp_kn, dtype=np.float64)[
            :, : np.shape(sigma_energies_ry)[1]
        ],
        efermi_ry=float(efermi_ry),
        drude_tensor=drude_tensor,
        fermi_surface=fermi_surface,
        velocity_terms=velocity_terms,
        static_chi_fs=static_chi_fs,
        static_fs_shape=(None if static_chi_fs is None else
                         (int(nb_logical), int(wfn.nspin), normalization_nspinor)),
        static_chi_fs_swap=static_chi_fs_swap,
        static_chi_fs_swap_key=static_chi_fs_swap_key,
        drude_omega_p_override_ev=(omega_p_ov if surface_weight_qp_kn is not None else None),
        static_kappa_override_bohr=(kappa_ov if surface_weight_qp_kn is not None else None),
    )


def expected_hubbard_stamp(config, *, wfn, fallback_dir, caller) -> str:
    """The DFT+U stamp a velocity artifact must carry for THIS deck.

    One resolver (``psp.hubbard_ops.resolve_hubbard_input``) for producer and
    consumers: it refuses when the WFN's QE schema declares DFT+U and the deck
    names no Hubbard input, so an old p + i[r,V_NL] file cannot silently feed a
    DFT+U head.  Deck-relative paths resolve against ``config.input_dir``.
    """
    from psp.hubbard_ops import hubbard_provenance_for
    return hubbard_provenance_for(
        getattr(config, "hubbard_input", ""),
        getattr(config, "hubbard_occupations", ""),
        wfn=wfn, base_dir=(getattr(config, "input_dir", "") or fallback_dir),
        caller=caller)


def _head_velocity_operator(config, meta):
    """This deck's head velocity operator: its representation and V_NL arm.

    The one resolver behind :func:`head_dipole_operator_stamps` (the charge
    carrier ``dipole.h5``) and :func:`head_hall_operator_stamps` (the Hall
    artifact), so the two cannot name different operators.
    """
    from common.four_current_model import resolve_four_current_representation
    representation = resolve_four_current_representation(
        bool(getattr(config, "bispinor", int(meta.nspinor) == 4)),
        getattr(config, "bispinor_gw", "bare_transverse"))
    return representation, dict(skip_vnl=False, vnl_mode="analytic")


def head_hall_operator_stamps(config, *, meta) -> dict:
    """The Hall-artifact stamps of this deck's live charge/current carrier.

    The V_NL skip/mode of the charge head's ``dipole.h5``
    (:func:`_head_velocity_operator`) plus the current's kinetic-balance
    lift, in :func:`file_io.static_gauge_head.hall_operator_stamps` form.
    """
    from common.four_current_model import resolve_four_current_representation
    from file_io.static_gauge_head import hall_operator_stamps
    _, velocity = _head_velocity_operator(config, meta)
    # The Hall artifact is a current-vertex product: it is always on the
    # current carrier, also when a two-spinor deck reads it.
    return hall_operator_stamps(
        **velocity,
        kinetic_balance_lift=resolve_four_current_representation(
            True, getattr(config, "bispinor_gw", None)).current_lift)


def head_dipole_operator_stamps(config, *, wfn, meta, fallback_dir) -> dict:
    """The dipole stamps this deck's head needs, in ``check_dipole_provenance``'s keywords.

    One resolver for the head reader and for the SC's ``dipole_qsgw.h5``
    stamp (:func:`stamp_qsgw_dipole_provenance`): the window, the full
    analytic ``i[H, r] = p + i[V_NL, r]`` operator, the head representation
    and the DFT+U stamp.
    """
    representation, velocity = _head_velocity_operator(config, meta)
    return dict(
        nval=int(config.nval), ncond=int(config.ncond),
        nband=int(config.nband),
        bispinor=representation.scalar_head_bispinor,
        **velocity,
        hubbard=expected_hubbard_stamp(
            config, wfn=wfn, fallback_dir=fallback_dir,
            caller="dft head dipole velocity"))


@lru_cache(maxsize=16)
def _unfold_dipole_parent_tiles_kernel(mesh: Mesh):
    """Unfold 2D-sharded parent velocity ``(3, n_parent, r, c) -> (3, nk, r, c)`` on device.

    Runs one k-point per ``lax.fori_loop`` step into a preallocated output tile
    so neither host RAM nor PJRT pinned staging allocates a multi-GB full-BZ copy.
    """
    def _local(p_loc, irr_loc, anti_loc, rot_loc):
        r_loc, c_loc = int(p_loc.shape[2]), int(p_loc.shape[3])
        nk_loc = int(irr_loc.shape[0])
        init = jnp.zeros((3, nk_loc, r_loc, c_loc), dtype=p_loc.dtype)

        def _step(k, acc):
            pk = p_loc[:, irr_loc[k]]
            pk = jnp.where(anti_loc[k], jnp.conj(pk), pk)
            vk = jnp.einsum("ab,bmc->amc", rot_loc[k].astype(pk.real.dtype), pk)
            return jax.lax.dynamic_update_slice_in_dim(acc, vk[:, None], k, axis=1)

        return jax.lax.fori_loop(0, nk_loc, _step, init)

    return jax.jit(shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, None, "x", "y"), P(), P(), P()),
        out_specs=P(None, None, "x", "y"),
        check_vma=False,
    ))


def read_authenticated_dipole_velocity(
    dipole_path, *, wfn, meta, config, mesh: Mesh, wfn_fingerprint_binding=None,
    require_square: bool = False, parents_only: bool = False,
    meta_out: dict | None = None,
):
    """Read file-wedge velocities and restore their polar time-odd full-k action.

    Returns ``(3, nk, row_carrier, S)`` at ``P(None, None, 'x', 'y')`` on the head
    carrier ``S = head_storage_extent(mesh, nb)``, zero past valid band extents
    (``row_carrier == S`` for square ``dipole.h5``; minimal ``px``-aligned carrier
    for rectangular ``dipole.h5``).  When ``parents_only=True``, returns the raw
    file-wedge parents ``(3, n_parent, row_carrier, S)`` directly without unfolding
    to full ``nk`` (eliminating ``_unfold_dipole_parent_tiles_kernel`` compile and
    cutting velocity HBM by ``nk / n_parent``).

    COLLECTIVE over ``mesh``: provenance metadata is read once on rank 0 and parent
    rows are read through SlabIO, each rank its band tile
    (``file_io.restart_bundle.read_dipole_parent_window``).
    """
    from symmetry_maps import star_tables_of

    # Fail before the host read and every sharded head allocation.  Shape does
    # not identify a velocity artifact: in particular, a two-spinor dipole and
    # a kinetic-balance four-spinor dipole have the same (3,nk,nb,nb) shape.
    # The producer owns the stamp grammar; consume that owner directly
    # rather than mirroring its convention here.
    from file_io.restart_bundle import (
        check_dipole_provenance,
        read_dipole_parent_window,
    )
    dip_meta: dict = {}
    if not check_dipole_provenance(
            dipole_path,
            wfn=wfn,
            wfn_fingerprint_binding=wfn_fingerprint_binding,
            mesh=mesh,
            meta_out=dip_meta,
            **head_dipole_operator_stamps(
                config, wfn=wfn, meta=meta,
                fallback_dir=os.path.dirname(os.path.abspath(dipole_path)))):
        raise ValueError(
            "GATE dft_head_dipole_provenance: the full head received an "
            "unauthenticated dipole artifact.\n"
            f"  got:  dipole_file = {dipole_path!r}; at least one WFN, "
            "q->0 coverage, VNL, DFT+U, or representation stamp mismatched\n"
            "  want: dipole.h5 regenerated from this run's exact deck\n"
            "  why:  S_direct and the wings must use the same WFN and "
            "velocity operator as the finite-q charge response")
    if meta_out is not None and dip_meta:
        meta_out.update(dip_meta)
    sym = wfn.symmetry()
    b0, b4 = int(meta.b_id_0), int(meta.b_id_4_chi_user)
    nb = b4 - b0
    nk = int(sym.nk_tot)
    carrier = head_storage_extent(mesh, nb)
    parents = read_dipole_parent_window(
        dipole_path, sym.kirr_fullids, b0, b4, nk_full=nk, mesh=mesh,
        carrier=carrier, require_square=require_square,
        _dipole_shape=dip_meta.get("dipole_shape"))
    if parents_only:
        return parents
    irr, sidx, nss = star_tables_of(sym)
    irr_np = np.asarray(irr, dtype=np.int32)
    sidx_np = np.asarray(sidx, dtype=np.int32)
    anti_np = np.asarray(sidx_np >= int(nss), dtype=bool)
    rot_np = np.asarray(
        sym.cartesian_action(sidx_np, axial=False, time_odd=True),
        dtype=np.float64)
    if (int(parents.shape[1]) == nk
            and np.array_equal(irr_np, np.arange(nk, dtype=np.int32))
            and not np.any(anti_np)
            and np.allclose(rot_np, np.eye(3, dtype=np.float64)[None], rtol=0.0, atol=1.0e-15)):
        return parents
    rep = NamedSharding(mesh, P())
    out = _unfold_dipole_parent_tiles_kernel(mesh)(
        parents,
        device_put_process_local(irr_np, rep),
        device_put_process_local(anti_np, rep),
        device_put_process_local(rot_np, rep),
    )
    del parents
    return out


#: Conduction bands a dense head sum set must hold above the occupied ones
#: (or the whole chi window, if smaller).  Si SOC: 28 conduction spinor bands
#: put S_d within 0.06 % (4^3) / 0.02 % (8^3) of 92 (head design note §3);
#: counted in the WFN's own bands, so a scalar deck is held to twice that.
HEAD_DENSE_MIN_CONDUCTION = 28

#: Lattice and atom-position agreement a dense set must meet (bohr).
_HEAD_DENSE_LATTICE_TOL_BOHR = 1.0e-8


@dataclass(frozen=True)
class HeadSource:
    """The k set the direct head sums over: the SUM set (one per run).

    ``dense=False`` is the GW mesh itself, read as today from
    ``velocity_path`` through :func:`read_authenticated_dipole_velocity`;
    with ``dense=True`` that reader still serves the cell set from the GW
    mesh's ``<input_dir>/dipole.h5``.
    ``dense=True`` is a ``head_dense_file``: its full-BZ velocity and band
    energies, read whole from the file (the producer stored them unfolded),
    on ``nk_sum`` k of ``kgrid_sum``.  Its ``wfn`` (the file's
    ``prov_wfn_file``) only authenticates it (:func:`head_source`).  The CELL
    set -- the mini-BZ cell, its Sobol draws, ``W(Gamma)`` and the wings --
    stays the GW mesh's ``meta`` and bundle, never this object
    (docs/theory/s-tensor-convention.md#sum-set-and-cell-set).
    """

    velocity_path: str
    wfn: object
    nk_sum: int
    kgrid_sum: tuple[int, int, int]
    band_window: tuple[int, int]
    dense: bool = False


def head_source(config, *, wfn, meta, input_dir, mesh=None) -> HeadSource:
    """Resolve and authenticate the head's sum set (``head_dense_file``).

    Unset is the GW mesh's ``<input_dir>/dipole.h5``, bit for bit today's
    head.  A named file is refused unless it carries this deck's velocity
    operator (``GATE head_dense_operator``: V_NL included, analytic, the
    deck's DFT+U stamp, representation, spin, cutoff), its WFN is this
    crystal (``GATE head_dense_lattice``), its band window holds every
    occupied band plus :data:`HEAD_DENSE_MIN_CONDUCTION` conduction bands of
    the chi window at the same filling (``GATE head_dense_window``), and its
    ``prov_wfn_sha256`` is the fingerprint of its ``prov_wfn_file``
    (``GATE dft_head_dipole_provenance``).  A file of the GW mesh's own WFN
    is the GW mesh.
    """
    from file_io.onebody import resolve_onebody_path
    b0, b4 = int(meta.b_id_0), int(meta.b_id_4_chi_user)
    _mesh_dip_path, _ = resolve_onebody_path(
        input_dir, _explicit_dipole_or_onebody_path(config),
        component="dipole", legacy_name="dipole.h5", mesh=mesh,
    )
    mesh_source = HeadSource(
        velocity_path=_mesh_dip_path, wfn=wfn,
        nk_sum=int(meta.nk_tot), kgrid_sum=tuple(int(n) for n in wfn.kgrid),
        band_window=(b0, b4))
    name = str(getattr(config.head, "dense_file", "") or "")
    if not name:
        return mesh_source
    path = name if os.path.isabs(name) else os.path.join(
        getattr(config, "input_dir", "") or input_dir, name)
    from common.parallel_transport import wfn_fingerprint_collective
    from file_io.restart_bundle import (
        check_dipole_provenance, dipole_operator_mismatches,
        read_dipole_metadata)
    from wfn_loader import WfnLoader
    attrs = read_dipole_metadata(path, mesh=mesh)
    text = lambda v: v.decode() if isinstance(v, bytes) else str(v)
    with WfnLoader(text(attrs["prov_wfn_file"]), mesh=mesh) as dense_wfn:
        representation, velocity = _head_velocity_operator(config, meta)
        hubbard = expected_hubbard_stamp(
            config, wfn=dense_wfn, fallback_dir=os.path.dirname(os.path.abspath(path)),
            caller="head_dense_file")
        bad = [f"{k}: file={g!r} deck={w!r}" for k, g, w in dipole_operator_mismatches(
            path, hubbard=hubbard, mesh=mesh, **velocity)]
        for label, got, want in (
                ("prov_bispinor", attrs.get("prov_bispinor"),
                 representation.scalar_head_bispinor),
                ("nspinor", int(dense_wfn.nspinor), int(wfn.nspinor)),
                ("nspin", int(dense_wfn.nspin), int(wfn.nspin)),
                ("ecutwfc", float(dense_wfn.ecutwfc), float(wfn.ecutwfc))):
            if got is None or (type(want)(got) != want):
                bad.append(f"{label}: file={got!r} deck={want!r}")
        if bad:
            raise ValueError(
                "GATE head_dense_operator: the dense head set was built with "
                "another velocity operator or Hamiltonian.\n"
                f"  got:  head_dense_file = {path!r}; " + "; ".join(bad) + "\n"
                "  want: the deck's operator i[H, r] (V_NL included, analytic, the "
                "deck's DFT+U stamp) on the same representation, spin and cutoff\n"
                "  fix:  rerun the dense NSCF and python -m psp.get_dipole_mtxels "
                "with the GW deck's pseudopotentials, cutoff and Hubbard keys")
        a_deck = np.asarray(wfn.avec, float) * float(wfn.alat)
        a_file = np.asarray(dense_wfn.avec, float) * float(dense_wfn.alat)
        x_deck = np.asarray(wfn.atom_positions, float) * float(wfn.alat)
        x_file = np.asarray(dense_wfn.atom_positions, float) * float(dense_wfn.alat)
        if (a_deck.shape != a_file.shape or x_deck.shape != x_file.shape
                or not np.array_equal(np.asarray(wfn.atom_types),
                                      np.asarray(dense_wfn.atom_types))
                or np.abs(a_deck - a_file).max() > _HEAD_DENSE_LATTICE_TOL_BOHR
                or np.abs(x_deck - x_file).max() > _HEAD_DENSE_LATTICE_TOL_BOHR):
            raise ValueError(
                "GATE head_dense_lattice: the dense head set is another crystal.\n"
                f"  got:  {text(attrs['prov_wfn_file'])!r} lattice/atoms differ "
                f"from the GW WFN beyond {_HEAD_DENSE_LATTICE_TOL_BOHR} bohr\n"
                "  want: the GW deck's cell, species and positions\n"
                "  fix:  run the dense NSCF from the GW deck's structure")
        if not check_dipole_provenance(
                path, wfn=dense_wfn, nval=int(attrs["prov_nval"]),
                ncond=int(attrs["prov_ncond"]), nband=int(attrs["prov_nband"]),
                bispinor=representation.scalar_head_bispinor, hubbard=hubbard,
                mesh=mesh, **velocity):
            raise ValueError(
                "GATE dft_head_dipole_provenance: head_dense_file is not "
                "authenticated by its own WFN.\n"
                f"  got:  {path!r} (prov_wfn_file "
                f"{text(attrs['prov_wfn_file'])!r})\n"
                "  want: dipole.h5 regenerated from that WFN\n"
                "  why:  the dense head must sum the transitions of one DFT solution")
        if (wfn_fingerprint_collective(dense_wfn, mesh=mesh)
                == wfn_fingerprint_collective(wfn, mesh=mesh)):
            return dataclasses.replace(mesh_source, velocity_path=path)
        from file_io.dipole import require_dipole_bands
        nb_file = int(attrs["prov_nb_written"])
        n_occ = int(meta.nelec)
        b4_sum = min(b4, nb_file)
        need = min(b4 - n_occ, HEAD_DENSE_MIN_CONDUCTION)
        require_dipole_bands(attrs, nb_file, 0, n_occ + max(need, 1),
                             dipole_path=path, where="head_dense_file sum window")
        if (b0 != 0 or int(dense_wfn.nelec) != n_occ
                or not dense_wfn.occupations_are_exact_integer
                or b4_sum - n_occ < need):
            raise ValueError(
                "GATE head_dense_window: the dense head set does not cover the "
                "head's transitions.\n"
                f"  got:  bands [0,{nb_file}) at {int(dense_wfn.nelec)} occupied "
                f"(integer occupations: {bool(dense_wfn.occupations_are_exact_integer)}); "
                f"chi window [{b0},{b4}) at {n_occ} occupied\n"
                f"  want: a chi window from band 0, the same {n_occ} occupied bands, "
                f"and >= {need} conduction bands (HEAD_DENSE_MIN_CONDUCTION = "
                f"{HEAD_DENSE_MIN_CONDUCTION}, or the chi window)\n"
                "  fix:  raise nbnd in the dense NSCF")
        kgrid_sum = tuple(int(n) for n in dense_wfn.kgrid)
    return HeadSource(
        velocity_path=path, wfn=dense_wfn, nk_sum=int(attrs["nk"]),
        kgrid_sum=kgrid_sum,
        band_window=(b0, b4_sum), dense=True)


def read_head_sum_set(source: HeadSource, *, mesh: Mesh):
    """A dense sum set's ``(velocity_cart, energies_kn)`` for the S kernel.

    ``velocity_cart`` is ``(3, nk_sum, S, S)`` at ``P(None, None, 'x', 'y')``
    on the head carrier of its window (zero past it); ``energies_kn`` the
    host ``(nk_sum, nb)`` band energies (Ry).  Both are the file's full-BZ
    tables, so no second unfold runs.  COLLECTIVE over ``mesh``: one SlabIO
    read of every row, each rank its band rows, then ``48 nk_sum nb^2`` B of
    host window per process (255 MB for Si 16^3 at 36 bands), transient.
    """
    from file_io.dipole import read_band_energies
    from file_io.restart_bundle import read_dipole_parent_window
    b0, b4 = source.band_window
    nk = int(source.nk_sum)
    velocity = read_dipole_parent_window(
        source.velocity_path, np.arange(nk), b0, b4, nk_full=nk, mesh=mesh,
        carrier=head_storage_extent(mesh, b4 - b0))
    energies = read_band_energies(source.velocity_path)[:, b0:b4]
    if energies.shape != (nk, b4 - b0):
        raise ValueError(
            f"{source.velocity_path}: band_energies {energies.shape} do not "
            f"match the velocity window ({nk}, {b4 - b0})")
    return velocity, np.ascontiguousarray(energies)


def _can_use_parent_only_dft_head(
    wfns, *, wfn, occupation_state, energies: np.ndarray, occupations: np.ndarray,
    surface: np.ndarray | None = None, coulomb_moment: np.ndarray | None = None,
):
    """Return ``(sym, parent_rows)`` when a parents-only bundle (insulator or metal) can stay on parents."""
    if not (getattr(wfns, "layout", None) in ("face", "axis")
            and getattr(wfns, "psi_mun", None) is None
            and getattr(wfns, "psi_nmu", None) is None
            and getattr(wfns, "green_parent", None) is not None):
        return None
    carrier = wfns.green_parent
    plan = getattr(carrier, "plan", None)
    if plan is None:
        return None
    sym = wfn.symmetry()
    kirr = getattr(sym, "kirr_fullids", None)
    if kirr is None:
        return None
    from symmetry_maps import star_tables_of
    irr, sidx, _nss = star_tables_of(sym)
    irr_np = np.asarray(irr, dtype=np.int64)
    sidx_np = np.asarray(sidx, dtype=np.int64)
    kirr_np = np.asarray(kirr, dtype=np.int64)
    try:
        classes = plan.operation_classes()
    except ValueError:
        return None
    parent_rows = np.asarray(classes.parent_rows, dtype=np.int64)
    if not (np.array_equal(parent_rows, kirr_np)
            and np.array_equal(np.asarray(plan.irr_idx, dtype=np.int64), irr_np)
            and np.array_equal(np.asarray(plan.sym_idx, dtype=np.int64), sidx_np)):
        return None
    # Explicit star-invariance guard on energies, occupations, and (for metals) surface & Q (zero unchecked shortcuts).
    star_idx = parent_rows[irr_np]
    if not (np.allclose(energies, energies[star_idx], rtol=0.0, atol=1.0e-13)
            and np.allclose(occupations, occupations[star_idx], rtol=0.0, atol=1.0e-13)):
        return None
    if surface is not None:
        if not np.allclose(surface, surface[star_idx], rtol=0.0, atol=1.0e-13):
            return None
    if occupation_state is not None and coulomb_moment is not None:
        Q = np.asarray(coulomb_moment, dtype=np.float64)
        uniq_ops = np.unique(sidx_np)
        R_ops = np.asarray(sym.cartesian_action(uniq_ops, axial=False, time_odd=True), dtype=np.float64)
        Q_rot = np.einsum("oia,ij,ojb->oab", R_ops, Q, R_ops)
        # Allow O(1e-4) Fibonacci-sphere angular quadrature noise from minibz_coulomb_moment(ndirections=8192)
        # while still rejecting genuinely symmetry-breaking anisotropic mini-BZ moments.
        q_scale = max(float(np.max(np.abs(Q))), 1.0e-30)
        if float(np.max(np.abs(Q_rot - Q[None, :, :]))) > 2.0e-3 * q_scale:
            return None
    return sym, parent_rows


def build_dft_head_response(
    wfns,
    omegas_ry,
    *,
    input_dir: str,
    mesh: Mesh,
    wfn,
    meta,
    config,
    wfn_fingerprint_binding=None,
    occupation_state=None,
    frozen_parts: dict | None = None,
    source: HeadSource | None = None,
    velocity_override=None,
) -> IterationHeadResponse:
    """Build the one-shot DFT head on exactly the chi0 band manifold.

    This is the non-self-consistent entry to the same sharded direct-head and
    wing kernels used by QSGW.  In particular, both ``S_direct`` and ``Y/Z``
    use ``[b0,b4_chi)``; constructing the scalar from every band in a larger
    dipole file while the body uses ``number_bands_chi`` is refused by shape
    and slicing here rather than silently mixing transition manifolds.

    ``S_direct`` needs no time-reversal assumption (``gw.tangential_head``
    docstring), so this is also the head an ordered store folds.

    ``occupation_state`` is the metal's fixed-N Fermi-Dirac state on this
    spectrum (the one-shot state, or the DFT state of a map whose head stays
    frozen).  It replaces the bundle's 0/1 table, a step by band index that
    splits degenerate multiplets at the cut, and it adds the intraband
    Fermi-surface response exactly as the QSGW builder does
    (:func:`build_iteration_head_response`): the table of
    :func:`gw.fermi_surface.metal_head_surface_weights` enters ``S(z)`` as
    the Drude term and the wings as their intraband term, and the exact
    ``z = 0`` row takes Thomas-Fermi with its static fold
    (:func:`_metal_static_head`).  ``None`` is the insulating head.

    ``frozen_parts`` is a caller-owned dict that holds the frequency-free
    part of this response between calls on the same ``wfns``: the
    authenticated velocity and, on a metal, the Fermi-surface table, the
    Drude atoms, the pair split and the static head.  Its key is whether
    the plan has an exact static row and the state's ``(mu, occ_hash)``.  A frozen SC head (``sc_head_update = off``) keeps that key
    while its frequency plan follows the QP energy span, so each map then
    builds only S(z) and the wings.

    ``source`` is the head's sum set (:func:`head_source`, resolved from
    ``config.head.dense_file`` when ``None``).  The GW mesh's own set is
    today's head.  A dense set (insulators only, ``GATE head_dense_metal``)
    replaces ``S_direct`` by its own Adler-Wiser sum at every node and
    returns ``fold_scale = S_d,sum S_d,cell^-1``; the wings, ``W(Gamma)`` and
    the mini-BZ cell stay the GW mesh's (``head_correction.scaled_head_fold``).
    """
    z = np.asarray(omegas_ry, dtype=np.complex128).reshape(-1)
    if source is None:
        source = head_source(config, wfn=wfn, meta=meta, input_dir=input_dir, mesh=mesh)
    if source.dense and occupation_state is not None:
        raise ValueError(
            "GATE head_dense_metal: head_dense_file is an insulator-only head.\n"
            f"  got:  head_dense_file = {source.velocity_path!r} on a metal "
            f"(fixed-N state, mu = {float(occupation_state.mu_ry):.6f} Ry)\n"
            "  want: an insulator, or no head_dense_file\n"
            "  why:  the scaled fold holds S_d^-1 F fixed, but a metal's fold "
            "carries the Fermi-surface wing and its D/z^2 head has no k-fixed "
            "local-field fraction")
    metal = occupation_state is not None
    nodes = metal_response_nodes(z, config, metal=metal)
    # The cell set's velocity (S_d,cell, the wings) is always the GW mesh's.
    if source.dense:
        from file_io.onebody import resolve_onebody_path
        dipole_path, _ = resolve_onebody_path(
            input_dir, _explicit_dipole_or_onebody_path(config),
            component="dipole", legacy_name="dipole.h5", mesh=mesh,
        )
    else:
        dipole_path = source.velocity_path
    b0 = int(meta.b_id_0)
    b4 = int(meta.b_id_4_chi_user)
    nb_logical = b4 - b0
    energies = np.asarray(
        jax.device_get(wfns.enk[:, :nb_logical])
        if isinstance(wfns.enk, jax.Array) else wfns.enk[:, :nb_logical],
        dtype=np.float64)
    occupations = np.asarray(
        jax.device_get(wfns.occ[:, :nb_logical])
        if isinstance(wfns.occ, jax.Array) else wfns.occ[:, :nb_logical],
        dtype=np.float64)
    has_static_row = bool(_static_rows(z, config, metal=metal).any())
    occ_key = (
        None if occupation_state is None
        else (float(occupation_state.mu_ry), occupation_state.occ_hash)
    )
    omega_p_ov, kappa_ov, _ = _metal_override_values(config)
    f_state = None
    surface = None
    coulomb_moment = None
    if occupation_state is not None:
        if b0 != 0:
            raise ValueError(
                "metal head requires a band manifold starting at 0, got "
                f"b_id_0={b0}")
        f_state = np.asarray(occupation_state.f_kn, dtype=np.float64)
        if f_state.shape[0] != int(meta.nk_tot) or f_state.shape[1] < nb_logical:
            raise ValueError(
                "metal head occupation state does not cover the chi head "
                f"manifold: f_kn {f_state.shape}, want "
                f"({int(meta.nk_tot)}, >={nb_logical})")
        occupations = np.ascontiguousarray(f_state[:, :nb_logical], dtype=np.float64)
        coulomb_moment = _cached_minibz_coulomb_moment(
            _head_bvec(wfn), wfn.kgrid, is_2d=(_meta_sys_dim(meta) == 2))
        _ov_flag = velocity_override is not None
        cached_metal_part = (
            None if frozen_parts is None
            else (frozen_parts.get((has_static_row, occ_key, True, _ov_flag, omega_p_ov, kappa_ov))
                  or frozen_parts.get((has_static_row, occ_key, False, _ov_flag, omega_p_ov, kappa_ov)))
        )
        if cached_metal_part is not None and cached_metal_part.get("metal") is not None:
            surface = cached_metal_part["metal"][0]
        else:
            from .fermi_surface import metal_head_surface_weights
            surface = np.asarray(metal_head_surface_weights(
                energies,
                float(occupation_state.mu_ry), sym=wfn.symmetry(),
                kgrid=wfn.kgrid, bvec_cart=_head_bvec(wfn)), dtype=np.float64)
    parent_only_ctx = (
        None if velocity_override is not None
        else _can_use_parent_only_dft_head(
            wfns, wfn=wfn, occupation_state=occupation_state,
            energies=energies, occupations=occupations,
            surface=surface, coulomb_moment=coulomb_moment)
    )
    parts_key = (
        has_static_row,
        occ_key,
        bool(parent_only_ctx is not None),
        velocity_override is not None,
        omega_p_ov if metal else None,
        kappa_ov if metal else None,
    )
    parts = None if frozen_parts is None else frozen_parts.get(parts_key)
    if parts is None:
        if velocity_override is not None:
            parent_only = False
            velocity_cart = jnp.asarray(velocity_override, dtype=jnp.complex128)
            nb_rows_logical = nb_logical
        else:
            from file_io.commit_state import agreed_path_exists
            if not agreed_path_exists(dipole_path, mesh=mesh):
                raise FileNotFoundError(
                    "head_correction=full requires dipole.h5 to build the direct "
                    f"head and wings; missing {dipole_path}.")
            parent_only = parent_only_ctx is not None
            dip_meta: dict = {}
            # The one velocity owner at DeltaH = 0 and U = I: v_DFT, no Sigma
            # term (the SC dft_velocity head on the DFT states).  Held on the
            # devices, band-sharded on the head carrier, as the frozen part it is.
            raw_vel = read_authenticated_dipole_velocity(
                dipole_path, wfn=wfn, meta=meta, config=config, mesh=mesh,
                wfn_fingerprint_binding=wfn_fingerprint_binding,
                parents_only=parent_only, meta_out=dip_meta)
            if "stored_band_rows" not in dip_meta and "stored_bands" not in dip_meta:
                from file_io.restart_bundle import read_dipole_metadata
                dip_meta = read_dipole_metadata(dipole_path, mesh=mesh)
            stored_rows = int(dip_meta.get("stored_band_rows", dip_meta["stored_bands"]))
            nb_rows_logical = min(nb_logical, max(0, stored_rows - b0))
            occ_for_vel = occupations[parent_only_ctx[1]] if parent_only else occupations
            velocity_cart = qp_velocity(
                raw_vel, occ_for_vel, mesh=mesh, nb_logical=nb_logical).dft_cart
    else:
        velocity_cart = parts["velocity_cart"]
        nb_rows_logical = int(parts.get("nb_rows_logical", min(nb_logical, int(velocity_cart.shape[2]))))
        parent_only = bool(parts.get("parent_only", False)) and (parent_only_ctx is not None)
    carrier = head_storage_extent(mesh, nb_logical)
    if nb_rows_logical < nb_logical:
        from runtime.padding import padded_axis
        expected_row_carrier = int(padded_axis(
            nb_rows_logical, int(mesh.shape[_mesh_xy(mesh)[0]]),
            name="dipole parent band rows").carrier)
    else:
        expected_row_carrier = carrier
    expected_nk = int(parent_only_ctx[1].size) if parent_only else int(meta.nk_tot)
    if velocity_cart.shape[1:] != (expected_nk, expected_row_carrier, carrier):
        raise ValueError(
            "dipole/chi head manifold mismatch: sliced velocity has "
            f"{velocity_cart.shape}, expected "
            f"(3,{expected_nk},{expected_row_carrier},{carrier}) for global "
            f"bands [{b0},{b4}) on the head carrier.")

    def on_carrier(a):
        """A logical (nk, nb) table on the velocity's carrier (pure host NumPy, 0 compiles)."""
        arr = np.asarray(jax.device_get(a) if isinstance(a, jax.Array) else a, dtype=np.float64)
        pad = carrier - int(arr.shape[-1])
        return np.pad(arr, ((0, 0), (0, pad))) if pad else arr

    # ``meta.nspinor`` is four for the bispinor representation, whereas
    # response normalization counts the source-WFN states.
    normalization_nspinor = int(meta.nspinor_wfnfile)
    static_kappa2 = None
    static_Y_x = static_Z_y = static_chi_fs = None
    static_chi_fs_swap = static_chi_fs_swap_key = None
    drude_tensor = fermi_surface = pair_split = None
    if occupation_state is not None:
        if nb_rows_logical < nb_logical:
            raise ValueError(
                "metal head requires square dipole velocity covering all "
                f"{nb_logical} bands (got rectangular {nb_rows_logical}x{nb_logical}); "
                "regenerate dipole.h5 without --dipole-band-rows.")
        if parts is None:
            if parent_only:
                sym_m, p_rows_m = parent_only_ctx
                drude_tensor, fermi_surface, pair_split = metal_intraband_model(
                    velocity_cart, on_carrier(surface[p_rows_m]),
                    on_carrier(energies[p_rows_m]), mesh=mesh,
                    nb_logical=nb_logical, cell_volume=float(meta.cell_volume),
                    nk_tot=int(meta.nk_tot), nspin=int(wfn.nspin),
                    nspinor=normalization_nspinor, bvec_cart=_head_bvec(wfn),
                    kgrid=wfn.kgrid, is_2d=(_meta_sys_dim(meta) == 2),
                    star_sym=sym_m, full_surface_weight_kn=surface)
            else:
                drude_tensor, fermi_surface, pair_split = metal_intraband_model(
                    velocity_cart, on_carrier(surface), on_carrier(energies), mesh=mesh,
                    nb_logical=nb_logical, cell_volume=float(meta.cell_volume),
                    nk_tot=int(meta.nk_tot), nspin=int(wfn.nspin),
                    nspinor=normalization_nspinor, bvec_cart=_head_bvec(wfn),
                    kgrid=wfn.kgrid, is_2d=(_meta_sys_dim(meta) == 2))
            if omega_p_ov is not None:
                drude_tensor, fermi_surface = _apply_metal_drude_override(
                    drude_tensor, fermi_surface, omega_p_ov)
            fd_weight = None
            if (wfns is not None
                    and occupation_state.smearing_family == "fd"
                    and float(occupation_state.smearing_width_ry) > 0.0):
                f_log = f_state[:, :nb_logical]
                fd_weight = (f_log * (1.0 - f_log)
                             / float(occupation_state.smearing_width_ry))
            if fd_weight is not None:
                (static_kappa2, static_Y_x, static_Z_y,
                 static_chi_fs, static_chi_fs_swap) = _metal_static_head(
                    wfns, surface, z,
                    mesh=mesh, meta=meta, config=config, nb_logical=nb_logical,
                    nspin=int(wfn.nspin), nspinor=normalization_nspinor,
                    fd_weight_kn=fd_weight)
                if static_chi_fs_swap is not None:
                    static_chi_fs_swap_key = _static_swap_cache_key(
                        wfns, fd_weight, int(nb_logical),
                        int(wfn.nspin), normalization_nspinor)
            else:
                static_kappa2, static_Y_x, static_Z_y, static_chi_fs = _metal_static_head(
                    wfns, surface, z,
                    mesh=mesh, meta=meta, config=config, nb_logical=nb_logical,
                    nspin=int(wfn.nspin), nspinor=normalization_nspinor)
            if kappa_ov is not None:
                static_kappa2 = float(kappa_ov) ** 2
        else:
            (surface, drude_tensor, fermi_surface, pair_split, static_kappa2,
             static_Y_x, static_Z_y, static_chi_fs,
             static_chi_fs_swap, static_chi_fs_swap_key) = parts["metal"]
    sum_set = None
    if source.dense:
        sum_set = (read_head_sum_set(source, mesh=mesh) if parts is None
                   else parts["sum_set"])
    if parts is None and frozen_parts is not None:
        frozen_parts.clear()
        frozen_parts[parts_key] = dict(
            velocity_cart=velocity_cart,
            nb_rows_logical=int(nb_rows_logical),
            parent_only=bool(parent_only),
            metal=(surface, drude_tensor, fermi_surface, pair_split,
                   static_kappa2, static_Y_x, static_Z_y, static_chi_fs,
                   static_chi_fs_swap, static_chi_fs_swap_key),
            sum_set=sum_set)
    surface_c = None if surface is None else on_carrier(surface)
    if parent_only:
        sym_p, p_rows = parent_only_ctx
        e_s = on_carrier(energies[p_rows])
        f_s = on_carrier(occupations[p_rows])
        surface_s = None if surface_c is None else surface_c[p_rows]
        S, sliced_v = head_s_tensor_sharded(
            velocity_cart, e_s, f_s, nodes,
            mesh=mesh, nb_logical=nb_logical,
            cell_volume=float(meta.cell_volume), nk_tot=int(meta.nk_tot),
            nspin=int(wfn.nspin), nspinor=normalization_nspinor,
            eta_ry=float(config.head.wcoul0_eta),
            surface_weight_kn=surface_s,
            pair_split=pair_split, drude_tensor=drude_tensor,
            nb_rows_logical=nb_rows_logical,
            star_sym=sym_p, return_sliced_v=True)
        Y_x, Z_y = head_wings_sharded(
            velocity_cart, wfns, e_s, f_s, nodes,
            mesh=mesh, nb_logical=nb_logical, nk_tot=int(meta.nk_tot),
            nspin=int(wfn.nspin), nspinor=normalization_nspinor,
            eta_ry=float(config.head.wcoul0_eta),
            surface_weight_kn=surface_s,
            pair_split=pair_split,
            nb_rows_logical=nb_rows_logical,
            v_is_parent_indexed=True, pre_sliced_v=sliced_v)
        del sliced_v
    else:
        e_c = on_carrier(energies)
        f_c = on_carrier(occupations)
        S, sliced_v = head_s_tensor_sharded(
            velocity_cart, e_c, f_c, nodes,
            mesh=mesh, nb_logical=nb_logical,
            cell_volume=float(meta.cell_volume), nk_tot=int(meta.nk_tot),
            nspin=int(wfn.nspin), nspinor=normalization_nspinor,
            eta_ry=float(config.head.wcoul0_eta), surface_weight_kn=surface_c,
            pair_split=pair_split, drude_tensor=drude_tensor,
            nb_rows_logical=nb_rows_logical, return_sliced_v=True)
        Y_x, Z_y = head_wings_sharded(
            velocity_cart, wfns, e_c, f_c, nodes,
            mesh=mesh, nb_logical=nb_logical, nk_tot=int(meta.nk_tot),
            nspin=int(wfn.nspin), nspinor=normalization_nspinor,
            eta_ry=float(config.head.wcoul0_eta), surface_weight_kn=surface_c,
            pair_split=pair_split, nb_rows_logical=nb_rows_logical,
            pre_sliced_v=sliced_v)
        del sliced_v
    fold_scale = None
    if sum_set is not None:
        # The sum set's direct head on the same kernel and nodes, normalized
        # by its own N_k; the GW mesh's S stays only as the fold's ratio.
        from file_io.restart_bundle import read_dipole_metadata
        from gw.head_correction import head_fold_scale
        v_sum, e_sum = sum_set
        nb_sum = int(e_sum.shape[1])
        sum_meta = read_dipole_metadata(source.velocity_path, mesh=mesh)
        sum_rows = min(nb_sum, max(0, int(sum_meta.get("stored_band_rows", sum_meta["stored_bands"])) - b0))
        f_sum = np.zeros_like(e_sum)
        f_sum[:, :max(0, int(meta.nelec) - b0)] = 1.0
        pad = head_storage_extent(mesh, nb_sum) - nb_sum
        S_cell = S
        S = head_s_tensor_sharded(
            v_sum, np.pad(np.asarray(e_sum, dtype=np.float64), ((0, 0), (0, pad))),
            np.pad(np.asarray(f_sum, dtype=np.float64), ((0, 0), (0, pad))), nodes,
            mesh=mesh, nb_logical=nb_sum,
            cell_volume=float(meta.cell_volume), nk_tot=int(source.nk_sum),
            nspin=int(wfn.nspin), nspinor=normalization_nspinor,
            eta_ry=float(config.head.wcoul0_eta),
            nb_rows_logical=sum_rows)
        fold_scale = head_fold_scale(S, S_cell)
    # Hard lifetime boundary: this module previously had zero
    # ``block_until_ready`` calls (unlike ``screening.py``'s per-stage
    # discipline), so the direct head/wings built here stayed queued,
    # unattributed, until whatever LATER stage first forced a host
    # readback -- see the matching boundary + comment in
    # ``finalize_iteration_head_samples``.  Pure scheduling change.
    timing.stage_wait((S, Y_x, Z_y, fold_scale))
    e_host = np.asarray(energies)
    n_occ_local = max(0, min(int(meta.nelec) - b0, nb_logical))
    if occupation_state is not None:
        efermi = float(occupation_state.mu_ry)
    elif 0 < n_occ_local < nb_logical:
        efermi = 0.5 * (
            float(np.max(e_host[:, n_occ_local - 1]))
            + float(np.min(e_host[:, n_occ_local])))
    else:
        efermi = 0.0
    return IterationHeadResponse(
        omegas=tuple(complex(value) for value in z),
        S_direct=S, Y_x=Y_x, Z_y=Z_y,
        static_kappa2_bohr2=static_kappa2,
        static_Y_x=static_Y_x, static_Z_y=static_Z_y,
        sigma_energies_ry=e_host[:, :int(meta.nb_sigma)],
        sigma_occupations=np.asarray(occupations)[:, :int(meta.nb_sigma)],
        efermi_ry=efermi, drude_tensor=drude_tensor,
        fermi_surface=fermi_surface, fold_scale=fold_scale,
        static_chi_fs=static_chi_fs,
        static_fs_shape=(None if static_chi_fs is None else
                         (int(nb_logical), int(wfn.nspin), normalization_nspinor)),
        static_chi_fs_swap=static_chi_fs_swap,
        static_chi_fs_swap_key=static_chi_fs_swap_key,
        drude_omega_p_override_ev=(omega_p_ov if metal else None),
        static_kappa_override_bohr=(kappa_ov if metal else None))


def _head_bvec(wfn):
    """Cartesian reciprocal basis (rows b_i, bohr^-1) of the Coulomb service."""
    from ffi import _services
    _services.ensure_on_path()
    from vcoul import CoulombGeometry
    return np.asarray(CoulombGeometry.from_wfn(wfn).bvec, dtype=np.float64)


def metal_head_summary(response: IterationHeadResponse, occupation_state) -> str:
    """One log line naming a metallic head's occupations and plasma frequencies."""
    from common import RYD_TO_EV
    kappa = response.static_kappa2_bohr2
    wp_ov = getattr(response, "drude_omega_p_override_ev", None)
    k_ov = getattr(response, "static_kappa_override_bohr", None)
    if wp_ov is not None:
        wp = f"omega_p = {float(wp_ov):.4f} eV (isotropic deck override)"
    elif response.fermi_surface is None:
        wp = ("omega_p principal = " + "/".join(
            f"{x:.4f}" for x in plasma_frequencies_ev(response.drude_tensor)) + " eV")
    else:
        wp = drude_report(response.fermi_surface)
    if kappa is None:
        kappa_str = ""
    elif k_ov is not None:
        kappa_str = (
            f"; kappa_TF^2 = {kappa:.6f} bohr^-2 "
            f"(kappa_TF = {float(k_ov):.4f} bohr^-1, deck override)"
        )
    else:
        kappa_str = f"; kappa_TF^2 = {kappa:.6f} bohr^-2"
    return (
        "metal head: fixed-N "
        f"{occupation_state.smearing_family} occupations (mu="
        f"{float(occupation_state.mu_ry) * RYD_TO_EV:.6f} eV, occ_hash="
        f"{occupation_state.occ_hash}) plus the tetrahedron Fermi-surface "
        "intraband term; " + wp
        + kappa_str
        + ("" if response.fermi_surface is None
           else "; intraband cell: " + response.fermi_surface.describe()))


@jax.jit
def _trs_velocity_parity_stats(a, neg):
    mirror = jnp.take(a, neg, axis=1)
    # Band trace: gauge-invariant under any unitary inside the window.
    tr = jnp.trace(a, axis1=-2, axis2=-1)
    tr_mirror = jnp.trace(mirror, axis1=-2, axis2=-1)
    tr_dev = jnp.max(jnp.abs(tr_mirror + jnp.conj(tr)))
    tr_scale = jnp.max(jnp.abs(tr))
    el_dev = jnp.max(jnp.abs(mirror + jnp.conj(a)))
    el_scale = jnp.max(jnp.abs(a))
    return jnp.stack([
        tr_dev.astype(jnp.float64), tr_scale.astype(jnp.float64),
        el_dev.astype(jnp.float64), el_scale.astype(jnp.float64),
    ])


def trs_velocity_parity_residual(
    velocity_cart,
    *,
    kgrid: tuple[int, int, int],
    trs_measured: bool | None,
) -> dict[str, float]:
    """Measure ``v_i(−k) = −conj(v_i(k))`` — the module docstring's eq. (2).

    APPLIES EQUALLY to ``v^DFT`` and to the assembled ``v^Q`` — the whole
    content of the derivation above is that the QSGW corrections do not
    change the parity, so this one statistic gates both and a sign error
    in ``d_k Sigma`` or in the ``−i[A, Sigma]`` commutator cannot hide in
    the sum.

    ``trs_measured`` is REQUIRED and has no default.  Pass
    ``SymMaps.trs_allowed`` (the canonical consumer-facing result of the
    spin-density measurement).  ``None`` means the verdict is unavailable,
    and the statistic is then returned with ``verdict = nan`` rather than
    being read as a pass — an unmeasured system is not a TRS system.

    THE VERDICT STATISTIC IS THE BAND TRACE, and the reason is in the
    module docstring's SCOPE paragraph: ``tr v_i(k)`` is invariant under
    any unitary mixing inside the retained band window, so it survives
    both a little-group gauge difference between ``k`` and ``−k`` and the
    Kramers-partner ambiguity of a spinor deck.  Its SENSITIVITY, stated
    because a null on it must not be quoted as coverage it does not have:
    a trace is blind to any parity error whose band matrix is traceless,
    which includes a sign flip confined to the strictly off-diagonal
    transition sector.  ``elementwise_rel`` is returned beside it as a
    STRICTLY STRONGER diagnostic that is only meaningful when the full-BZ
    gauge is known to be pair-coherent, and it is never the verdict.

    Returns
    -------
    dict
        ``trace_rel`` (the verdict statistic), ``trace_abs``,
        ``trace_scale``, ``elementwise_rel`` (diagnostic),
        ``verdict`` — ``1.0`` pass, ``0.0`` fail, ``nan`` not applicable
        (TRS broken or unmeasured, where eq. (2) is not an identity).
    """
    from common.sanity import neg_q_index

    v = jnp.asarray(velocity_cart, dtype=jnp.complex128)
    grid = tuple(int(n) for n in kgrid)
    nk = int(np.prod(grid))
    if v.ndim != 4 or int(v.shape[0]) != 3 or int(v.shape[1]) != nk:
        raise ValueError(
            "trs_velocity_parity_residual expects (3, nk, nb, nb) with "
            f"nk={nk} for kgrid={grid}; got {tuple(v.shape)}.")
    neg = jnp.asarray(neg_q_index(grid))
    tr_dev, tr_scale, el_dev, el_scale = (
        float(x) for x in np.asarray(jax.device_get(_trs_velocity_parity_stats(v, neg))))
    trace_rel = (tr_dev / tr_scale) if tr_scale > 0.0 else tr_dev
    el_rel = (el_dev / el_scale) if el_scale > 0.0 else el_dev
    verdict = float("nan")
    if trs_measured is not None and bool(trs_measured):
        verdict = 1.0 if trace_rel <= _TRS_VELOCITY_PARITY_BREAK else 0.0
    return {
        "trace_rel": trace_rel,
        "trace_abs": tr_dev,
        "trace_scale": tr_scale,
        "elementwise_rel": el_rel,
        "verdict": verdict,
    }


def report_trs_velocity_parity(
    name: str,
    metrics: dict[str, float],
    *,
    trs_measured: bool | None,
    print_fn=print,
) -> bool:
    """Print the parity verdict; refuse only on an INVERTED parity.

    Three outcomes, and they are deliberately different lines:

    * ``trs_measured`` false or ``None`` — eq. (2) is not an identity for
      this mean field (or nobody measured whether it is), so the number is
      printed as a DIAGNOSTIC with no verdict.  A ferromagnet is expected
      to violate it; that asymmetry is anomalous-velocity physics.
    * measured TRS, residual above ``_TRS_VELOCITY_PARITY_BREAK`` — the
      parity is INVERTED, which is the failure a wrong sign in ``d_k
      Sigma`` or in ``−i[A, Sigma]`` produces, and it refuses through the
      standard :class:`common.sanity.SanityError` route unless the named
      override is set.
    * measured TRS, residual between the roundoff floor and that bar — a
      loud WARNING, not a refusal, because no deck has yet measured this
      statistic's floor and a ceiling derived from nothing is the trap
      ``TASTE.md`` calls calibrating from the value that wants to pass.
    """
    from common import sanity

    # The documented global escape hatch applies here as to every other
    # stage-boundary gate: ``LORRAX_SANITY=0`` skips it entirely.  The
    # NAMED override below is the narrower knob, for an operator who wants
    # this one refusal lifted and every other gate kept.
    if not sanity.sanity_enabled():
        return True
    rel = float(metrics["trace_rel"])
    el = float(metrics["elementwise_rel"])
    detail = (f"tr-parity max|tr v(-k) + conj(tr v(k))|/max|tr v| = "
              f"{rel:.3e} (elementwise diagnostic {el:.3e})")
    if trs_measured is None:
        log.debug(f"  sanity[{name}]: {detail} — time reversal was NOT "
                 f"MEASURED for this WFN, so no verdict is taken (an "
                 f"unmeasured system is not a TRS system).")
        return True
    if not bool(trs_measured):
        log.info(f"  sanity[{name}]: {detail} — the measured spin density "
                 f"says TIME REVERSAL IS BROKEN, so v(-k) = -conj(v(k)) is "
                 f"NOT an identity here and this number is a diagnostic "
                 f"only.")
        return True
    if rel > _TRS_VELOCITY_PARITY_BREAK:
        sanity.warn(
            f"{name} has an INVERTED time-reversal parity: {detail}, above "
            f"{_TRS_VELOCITY_PARITY_BREAK:.1f} — strictly more than the "
            f"whole signal, which no gauge or band-window artefact can "
            f"reach.  The velocity operator is ODD under time reversal and "
            f"every term of v^Q = v^DFT + d_k Sigma - i[A, Sigma] carries "
            f"that same parity (gw/qsgw_head.py module docstring, eq. 2), "
            f"so this is a sign, not a convention.",
            print_fn=print_fn)
        raise sanity.SanityError(
            f"{name}: time-reversal parity is inverted ({rel:.3e}); "
            f"see gw/qsgw_head.py eq. (2).")
    if rel > _TRS_VELOCITY_PARITY_FLOOR:
        sanity.warn(
            f"{name} time-reversal parity residual is above the roundoff "
            f"floor: {detail} > {_TRS_VELOCITY_PARITY_FLOOR:.1e}.  This "
            f"statistic has NO CALIBRATED CEILING yet — no deck has "
            f"measured its floor — so it warns rather than refuses.  A "
            f"degenerate multiplet straddling the band-window edge is the "
            f"benign explanation; check the window before the physics.",
            print_fn=print_fn)
        return False
    log.debug(f"  sanity[{name}]: {detail} — parity holds.")
    return True
