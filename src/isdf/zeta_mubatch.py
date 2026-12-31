"""μ-batch ζ fit, route G: Z_q(G) by centroid batches; see docs/architecture/zeta_fit_mubatch.md.

Per μ batch ``B``, with conj ψ(G) of the full zone sharded over G slots:

    per chunk of raw parents, into the owner's D̃:
    X_B = ψ_{nks}(r_μ)                        one psum of the ranks' partial DFTs
    D̃^X_k(a, μ, b, G) = Σ_n w^X_n X_{nka}(r_μ) conj c_{nkb}(G)   (G-space GEMM, local)
    one all-to-all: G split → μ owner (rank p owns batch slots p·c + [0, c))
    on the owner, per plane group: cylinder → planes → D(k, μ, r_plane);
        Z_q(μ, r) = ffi.fft.make_fused_conv_kplane(D, Bloch phase), the pair
        convolution on the identity plan read from the plane FFT output;
        LR+RL completion; e^{-iq·r}, 2D FFT, ζ-sphere columns, axis phase
        accumulate Z_q(μ, G)

``Z_q(G)`` is written once into :class:`ZStore` (pageable host tiles or a
slab_io file); no accumulator over r and no distributed FFT exist.  ``C_q⁺``
acts on μ only, so it is applied afterwards on the sphere, G tile by G tile:
``ζ_q(G) = C_q⁺ Z_q(G)`` (:class:`ZetaG`, through :mod:`isdf.cplus`).

Architecture (strictly acyclic DAG):
    ``isdf.zeta_mubatch`` -> ``isdf.route_g`` -> ``isdf.zstore``
    ``isdf.zeta_mubatch`` -> ``isdf.zstore``
This module owns :class:`ZetaG`, face/q-owned ``V_q`` contraction kernels,
and re-exports all public and tested symbols from :mod:`isdf.zstore` and
:mod:`isdf.route_g`.
"""
from __future__ import annotations
import lxkit

import contextlib
import math
import os
import time
from functools import lru_cache, partial

import numpy as np
import jax
from lxkit import ordered_psum, ordered_psum_scatter
import jax.numpy as jnp
from jax import shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from common import timing
from common.log import get_logger, record
from runtime.padding import pad_to_axis, padded_axis

from isdf.zstore import (
    _BoundPhase,
    _DEFAULT_ZSTORE_ASYNC_STAGE_BYTES,
    _IDENTITY_PHASE,
    _IdentityPhase,
    _LocalZeros,
    _MAX_ZSTORE_ASYNC_STAGE_BYTES,
    _XY,
    _ZERO_TILE_BYTES,
    TileSink,
    ZStore,
    _admit_finalize,
    _compile_phase,
    _concat_q_mush,
    _face_slots_to_packed,
    _host_tile_to_device,
    _is_x_local_pfs,
    _kernel_cache,
    _local_bytes,
    _mesh_id,
    _mesh_size,
    _new_bytes,
    _phase_futures,
    _read_programs,
    _reorder_rank_major,
    _rows_to_face_slots,
    _rows_to_q_local,
    _safe_delete_array,
    _shape,
    _slots_to_packed,
    _tile_rows,
    _tile_rows_qmajor,
    _tile_rows_qmajor_split_gt,
    _tile_rows_qmajor_split_q,
    _tile_rows_split_gt,
    _tile_rows_split_q,
    _zero_program,
    _zstore_slice_4d_fn,
    read_rows,
    zeta_file_runs,
)
from isdf.route_g import (
    _BEST_ORBIT_BATCHES_CACHE,
    _STAGE0_FFT_BOX_TILE_BYTES,
    OwnerOrbitBatches,
    RouteGHostPipeline,
    _build_route_g_planes_local,
    _eval_xb_via_sphere_fft,
    _gather_xb_chunk_from_face,
    _gather_xb_p_from_face,
    _pack_x_local_shape,
    _prepare_route_g_planes_spec,
    _route_g_stage0_face_xb_kernel,
    _route_g_stage0_scale_kernel,
    _route_g_stage0_scatter_kernel,
    _route_g_stage0_step_kernel,
    _slice_xb_band_chunk_from_face,
    _spin_sandwich,
    _x_local_orbit_layout,
    best_owner_orbit_batches,
    make_route_g_kernel,
    make_route_g_planes_kernel,
    owner_orbit_batches,
    route_g_band_chunk_widths,
    route_g_host_stage0_peak_bytes,
    typed_child_G_tables,
    zeta_plane_tables,
)

log = get_logger(__name__)

def _should_use_1q_host_v(
    consume_fit_factor: bool,
    qm_bytes: int,
    m_bytes: int,
    tile_bytes: int,
    room_bytes: int,
    *,
    Q: int = 2,
    b_is_host_spill: bool = False,
    with_v: bool = True,
    is_accel: bool = True,
    force_1q_host_v: bool = False,
    solved: bool = False,
) -> bool:
    """Single source of truth for 1-q ``QHostSpill`` V_q routing (precompile + execute)."""
    if int(Q) <= 1:
        return False
    if b_is_host_spill:
        return True
    if with_v:
        if force_1q_host_v:
            return True
        if solved:
            # Solved store holds ζ directly (no GPU B factor), but monolithic V_q + G-tile
            # still overflows tight device room.
            resident_need = int(qm_bytes) + int(tile_bytes)
            return bool(is_accel and resident_need > int(room_bytes))
        resident_need = int(qm_bytes) + int(m_bytes) + int(tile_bytes)
        return bool(is_accel and consume_fit_factor and resident_need > int(room_bytes))
    return bool(is_accel and int(tile_bytes) > int(room_bytes))



def _tail_program(zeta, value, *, shell=False, q_owned=True, ahead: bool = False):
    """The actual terminal exchange/unpack, including its output allocation."""
    mesh, Q, basis = zeta.mesh, zeta.store.Q, zeta.mu_basis
    if not q_owned and (basis is None or basis.is_identity):
        return None if ahead else (None, value)
    if not q_owned:
        # Share the exact compiled executable with PackedCentroidBasis so
        # downstream unpack_operator / unpack_axis calls reuse it directly.
        from common.centroid_basis import _compiled_basis_store
        if shell:
            prog, extra = basis._axis_program(1, P(None, _XY, None), True)
        else:
            prog, extra = basis._operator_program(
                len(value.shape), P(None, 'x', 'y'), True, consume=True)
        if ahead:
            return _compile_phase(prog, value, *extra, ahead=True)
        ex, out_shape = _compile_phase(prog, value, *extra, ahead=False)
        _compiled_basis_store(prog, value, ex)
        return _BoundPhase(ex, extra), out_shape
    key = ('finalize_tail', _mesh_id(mesh), Q, id(basis), bool(shell), bool(q_owned))
    def finish(x):
        if q_owned:
            x = (_finish_shell if shell else _finish_v)(mesh, Q)(x)
        if basis is not None:
            x = (basis.unpack_axis(x, 1, spec=P(None, _XY, None)) if shell
                 else basis.unpack_operator(x, spec=P(None, 'x', 'y')))
        return x
    if key not in _kernel_cache:
        _kernel_cache[key] = jax.jit(finish)
    return _compile_phase(_kernel_cache[key], value, ahead=ahead)


def _tail_plan(zetas, V, S, *, q_owned):
    """Price retained converted outputs beside the original group carries."""
    programs, peak, held = [], 0, 0
    for z, value, shell in ([(zetas[0], v, False) for v in V]
                            + [(z, s, True) for z, s in zip(zetas, S)]):
        ex, output = _tail_program(z, value, shell=shell, q_owned=q_owned)
        if ex is not None:
            peak = max(peak, held + _new_bytes(ex))
            held += _local_bytes(output)
        programs.append(ex)
    return programs, peak


def _write_program(zeta, value, *, q_owned, zeta_io=None):
    """ζ tile → the centroid order ``zeta_io`` takes: the file's, or the packed one as it is."""
    mesh, Q, basis = zeta.mesh, zeta.store.Q, zeta.mu_basis
    if not q_owned and (basis is None or basis.is_identity
                        or getattr(zeta_io, 'packed_rows', False)):
        return _IDENTITY_PHASE, value
    if not q_owned:
        from common.centroid_basis import _compiled_basis_store
        prog, extra = basis._axis_program(1, P(None, _XY, None), True)
        ex, out_shape = _compile_phase(prog, value, *extra)
        _compiled_basis_store(prog, value, ex)
        return _BoundPhase(ex, extra), out_shape
    key = ('finalize_write', _mesh_id(mesh), Q, id(basis), bool(q_owned))
    def place(x):
        if q_owned:
            x = _to_mu_owner(mesh, Q, 'mu')(x)
        return basis.unpack_axis(x, 1, spec=P(None, _XY, None)) if basis is not None else x
    if key not in _kernel_cache:
        _kernel_cache[key] = jax.jit(place)
    return _compile_phase(_kernel_cache[key], value)


def _debug_program(zeta, *args):
    mesh, Q, basis = zeta.mesh, zeta.store.Q, zeta.mu_basis
    solver, n_log = zeta.solver_kind, zeta.n_rmu_solve
    key = ('finalize_debug', _mesh_id(mesh), Q, id(basis), solver, n_log)
    def compare(F, dense, result):
        other = _finish_v(mesh, Q)(_v_from_m(mesh, solver, n_log)(F, dense))
        if basis is not None:
            other = basis.unpack_operator(other, spec=P(None, 'x', 'y'))
        return jnp.linalg.norm(other - result) / jnp.linalg.norm(result)
    if key not in _kernel_cache:
        _kernel_cache[key] = jax.jit(compare)
    return _compile_phase(_kernel_cache[key], *args)[0]


def _single_pass_peak(tile, read_peak, step_peak, tail_peak, writer, zeta_io):
    """Read, compute, write, terminal phases with one read-ahead and writer hold."""
    write_new = written = write_call = producer = 0
    if writer is not None:
        write_new, producer = _new_bytes(writer[0]), _local_bytes(writer[1])
        written = zeta_io.retained_previous_write_inputs * producer
        write_call = zeta_io.write_device_scratch('zeta_q_G', writer[1])
    return write_call + max(read_peak + tile + written,
               tile + step_peak + tile + written,
               3 * tile + written + write_new if writer is not None else 0,
               3 * tile + written + producer if writer is not None else 0,
               tail_peak + written)



# ---------------------------------------------------------------------------
# ζ held as (Z store, C⁺): formed tile by tile, never materialized whole
# ---------------------------------------------------------------------------


def shell_positions(shell_slots, sel):
    """Positions in the kept columns ``shell_slots (Q, n)`` of the sphere
    slots ``sel (Q, j)``; a slot the pass did not keep is a refusal."""
    kept = np.asarray(shell_slots, dtype=np.int32)
    sel = np.asarray(sel, dtype=np.int32)
    pos = np.zeros_like(sel)
    for q in range(sel.shape[0]):
        for j in range(sel.shape[1]):
            hit = np.flatnonzero(kept[q] == sel[q, j])
            if hit.size == 0:
                raise ValueError(
                    "GATE zeta-mubatch-shell: got head slot "
                    f"{int(sel[q, j])} at stored q {q}, want a slot the V_q "
                    f"pass kept ({kept[q].tolist()}); why: that pass keeps "
                    "only the columns its head consumers named, so this "
                    "consumer would read a ζ column that was never formed.")
            pos[q, j] = hit[0]
    return pos


def _allow_2gemm_1q_headroom(
    one_q_m: int | float, eff_room_1q: int | float | None,
) -> bool:
    """True when 1-q 2-GEMM finalize (``~3.5*M`` live HBM) fits within ``0.85 * eff_room_1q``.

    Shared between :meth:`ZetaG.precompile_contract_v_ahead` and
    :meth:`ZetaG._contract_v_face` so ahead compilation and runtime execution
    agree 100% on 2-GEMM vs 3-GEMM selection (zero wasted XLA compiles).
    ``None`` means unbudgeted (allow); ``<= 0.0`` means HBM exhausted and fails
    closed (``False``, forcing safe 3-GEMM).
    """
    if eff_room_1q is None:
        return True
    eff = float(eff_room_1q)
    if eff <= 0.0:
        return False
    return 3.5 * float(one_q_m) <= 0.85 * eff


def _allow_2gemm_for_branch(
    *,
    Q: int,
    one_q_m: int | float,
    qm_bytes: int | float,
    agreed_room: int | float | None,
    use_1q_host_v: bool,
    b_is_host_spill: bool,
    consume_fit_factor: bool,
) -> bool:
    """Enforce ``_allow_2gemm_1q_headroom`` across ALL branches (1-q host, Q==1, resident Q>1)."""
    if agreed_room is None:
        return True
    if float(agreed_room) <= 0.0:
        return False
    if use_1q_host_v:
        eff_room = float(agreed_room) + (
            float(qm_bytes) if (not b_is_host_spill and bool(consume_fit_factor)) else 0.0
        )
    elif int(Q) == 1:
        eff_room = float(agreed_room) - (float(one_q_m) if b_is_host_spill else 0.0)
    else:
        eff_room = float(agreed_room) - float(qm_bytes)
    if eff_room <= 0.0:
        return False
    # 2-GEMM finalize holds B_q + M_q + T_q + V_q + SUMMA panels (~4.5*M live HBM
    # peak).  Require 4.5 * one_q_m <= eff_room alongside _allow_2gemm_1q_headroom.
    return (4.5 * float(one_q_m) <= float(eff_room)) and _allow_2gemm_1q_headroom(one_q_m, eff_room)


class ZetaG:
    """ζ_q(G) = C_q⁺ Z_q(G) held as its :class:`ZStore` and the C⁺ factor.

    Presents the metadata a G-flat ζ reader presents (``n_rmu``,
    ``zeta_layout``, ``gvec_components``) so the V_q and head-channel
    consumers take it in place of a ``ZetaLoader``; their data comes through
    :meth:`contract_v`, which streams G tiles once: C⁺ applied on each tile,
    ``V_q += conj(ζ) diag(v_q) ζᵀ`` accumulated, ζ kept at the columns the
    caller names (the head consumers' slots), and each ζ tile written only
    when a file is wanted.  Every rank owns whole q's (the factor's R4 batch
    layout; with ``Q < P`` some ranks own only pad rows) and the pass moves
    no data but the store read; the only resident accumulator is V
    (``⌈Q/P⌉·μ²``).
    """

    zeta_layout = 'G_flat'
    #: Leave ζ in the host store after V, for the stages that read it later (the caller's choice;
    #: a file that is wanted asks for it as well).
    keep_zeta = False
    #: The file at ``path`` holds this ζ (once :meth:`finish_file` returns).
    in_file = False
    L_q = None                          # no factor: solved, or retired
    _file = None                        # the file's rows on their way (SlabRowStream)

    def __init__(self, store, *, mesh, L_q, lu_piv, solver_kind,
                 batched_route, n_rmu_solve, n_rmu, mu_basis,
                 ngk_per_q, gvec_components, path, print_fn=None):
        # ``print_fn`` is accepted for callers that still pass it; receipts go to ``log``.
        self.store = store
        self.mesh = mesh
        self.L_q, self.lu_piv = L_q, lu_piv
        # The hoisted transverse LU travels as (LU, pivots): the 'lu' seam.
        self.solver_kind = 'lu' if lu_piv is not None else str(solver_kind)
        if _is_real_array(self.L_q) and store.placement != 'host':
            self.L_q = _complex_factor(self.L_q)        # real arithmetic: host stores only
        if self.solver_kind in _FACE_KINDS and (store.g_tile % int(mesh.shape['y']) == 0):
            # Read tiles directly into P(None, 'x', 'y') in O(1/P) memory per rank:
            # prevents the Q < P (e.g. Gamma-only Q=1, P=64) rank-0 O(P) funnel.
            store._read_layout = 'face'
        self.batched_route = str(batched_route)
        self.n_rmu_solve = int(n_rmu_solve)
        self.n_rmu = int(n_rmu)
        self.n_rmu_disk = int(n_rmu)
        self.mu_basis = mu_basis
        self.ngk_per_q = np.asarray(ngk_per_q, dtype=np.int32)
        self.gvec_components = np.asarray(gvec_components, dtype=np.int32)
        self.ngkmax = int(self.gvec_components.shape[-1])
        self.path = str(path)
        self.shell_slots = self.shell = None
        self.receipt = ""
        # A charge file is completed by the V pass, with exactly its ζ tiles.
        # The fit owner supplies completeness/provenance after its final batch.
        self.pending_file = None
        self._precompiled_face_step_room = None
        self._last_used_2gemm: bool = False

    def _use_2gemm_face(self, *, with_v: bool, need_zt: bool,
                        override: bool | None = None) -> bool:
        """Use exact algebraic 2-GEMM ``V_q = conj(B M B^H)`` when ``write_zeta_file=False`` and FLOP+comm favorable.

        Analytic & empirical crossover: 2-GEMM replaces ``N_G``-width skinny
        ``B^H Z`` + ``W v W^H`` (``4 * mu_pad^2 * N_G``) with ``M = Z v Z^H``
        (``2 * mu_pad^2 * N_G``) plus TWO full ``mu_pad x mu_pad`` 2D SUMMA
        matmuls (``B M`` and ``T B^H``, ``4 * mu_pad^3``) and a ``B^H``
        ``ppermute``.  Live 4xA100 watchdog (Job 63138490) measured that at
        ``N_G / mu_pad = 3.69`` (MoS2 4x4, 30 Ry), 2-GEMM regressed
        ``v_q.1q_gemm`` by +25.5% and spiked HBM by ``+M``; at ``80 Ry 8x8``
        (``N_G / mu_pad = 8.3..12.1``), 2-GEMM wins heavily.  Gate on
        ``N_G > 4.0 * mu_pad`` (plus HBM headroom in ``_contract_v_face``).
        """
        if not with_v or need_zt or self.solver_kind != 'rank_truncate':
            return False
        if int(self.mesh.shape['x']) != int(self.mesh.shape['y']):
            return False
        if _is_real_array(self.L_q):
            return False          # ζ first costs 10 μ²N_G flops with a real B, this route 16
        if override is not None:
            return bool(override)
        mu_pad = int(self.store.mu_pad)
        n_g = int(self.store.g_axis.logical)
        p_size = max(1, int(_mesh_size(self.mesh)))
        # P-aware crossover: 2D SUMMA communication grows as O(sqrt(P)), so require
        # N_G > (4.0 + 0.25 * isqrt(P)) * mu_pad (P=1: 4.25, P=16: 5.0, P=576: 10.0).
        ratio_min = 4.0 + 0.25 * float(math.isqrt(p_size))
        if float(n_g) <= ratio_min * float(mu_pad):
            return False
        if int(self.store.Q) == 1 and mu_pad < 8192 and int(self.store.n_Gt) <= 1:
            return False
        return True

    @property
    def _minus_g(self):
        """``slot of G → slot of -G`` where the one q's G list is closed under inversion, else None."""
        if not hasattr(self, '_minus_g_slots'):
            slots = None
            if int(self.store.Q) == 1 and int(self.ngk_per_q[0]) == self.ngkmax:
                g = np.asarray(self.gvec_components[0], dtype=np.int64)      # (3, n_G)
                span = 2 * int(np.max(np.abs(g), initial=0)) + 1
                key = lambda v: (v[0] * span + v[1]) * span + v[2]
                order = np.argsort(key(g), kind='stable')
                at = np.searchsorted(key(g), key(-g), sorter=order)
                slots = order[np.minimum(at, self.ngkmax - 1)]
                if not np.array_equal(g[:, slots], -g):
                    slots = None
            self._minus_g_slots = slots
        return self._minus_g_slots

    def _sums_real(self, v_np) -> bool:
        """Whether ``V = Σ_G h_μ v h_ν`` with the real ``h = Re ζ + Im ζ``, a quarter of the flops (agreed).

        So it is for functions real in r at q = 0, ``ζ(-G) = conj ζ(G)``, with v real and even: the
        cross terms Re·Im are odd in G and sum to zero.  ζ = C⁺Z inherits it from Z and a real C⁺.
        Each process holds whole rows and tests one random combination of its own in the norm of
        V, which bounds the relative error of V.  Rounding alone is near 1e-15 in Z and, amplified
        by C⁺, 1e-10 to 1e-9 in ζ (1/zeta_rcond = 1e8).  Other functions take the complex sum.
        """
        slots = self._minus_g
        if slots is None or self.store.placement != 'host' or not (
                self.holds_zeta or _is_real_array(self.L_q)):
            return False
        v = np.asarray(v_np)[0, :self.ngkmax]
        if np.any(v.imag) or np.any(np.abs(v[slots] - v) > 1e-12 * np.abs(v)):
            return False
        if not hasattr(self, '_real_in_r'):
            from common.collectives import reduce_scalar_processes
            with timing.section("v_q.real_in_r"):
                row, weight = self.store.random_row(0)[:self.ngkmax], np.abs(v.real)
            size = np.sum(weight * np.abs(row) ** 2)
            off = np.sqrt(np.sum(weight * np.abs(row[slots] - row.conj()) ** 2) / size) if size else 0.0
            off, tol = reduce_scalar_processes(float(off)), 1e-8 if self.holds_zeta else 1e-13
            self._real_in_r = off <= tol
            log.debug(f"  {'zeta' if self.holds_zeta else 'Z'}(-G) = conj(G) to {off:.1e} "
                      f"(limit {tol:.0e}): {'real' if self._real_in_r else 'complex'} sums for V")
        return self._real_in_r

    @property
    def holds_zeta(self) -> bool:
        """The store holds ζ itself, solved: reading it needs no fit factor."""
        return self.solver_kind == 'solved'

    @property
    def can_hold_zeta(self) -> bool:
        """Whether the V pass can leave ζ in the store: a host store and a face factor."""
        return self.solver_kind in _FACE_KINDS and self.store.placement == 'host'

    @property
    def factor(self):
        """The factor operand of :func:`_logical_solve`: B, C⁺ or (LU, pivots); None once solved."""
        if self.holds_zeta:
            return None
        if self.L_q is None:
            raise ValueError("ZetaG: fit factor was retired after its consuming V pass")
        return self.L_q if self.lu_piv is None else (self.L_q, self.lu_piv)

    def write_file(self, zeta_io, *, print_fn=None):
        """Stream every G tile once and write ζ = C⁻¹Z into ``zeta_q_G`` (no V)."""
        Q = self.store.Q
        self.contract_v(None,
                        keep=np.zeros((Q, 1), np.int32), zeta_io=zeta_io,
                        print_fn=print_fn, with_v=False)


    # -- the one pass ---------------------------------------------------
    def contract_v(self, v_table, *, keep, zeta_io=None, print_fn=None, with_v=True,
                   consume_fit_factor: bool = False,
                   _force_1q_host_v: bool = False,
                   return_host_spill: bool = False,
                   keep_packed_v: bool = False,
                   _use_2gemm: bool | None = None,
                   room_bytes: int | None = None,
                   stage_plan=None):
        """Stream every G tile once; return V (Q, μ_pad, μ_pad) at ``P(None,'x','y')`` or a ``QHostSpill``.

        ``v_table`` is ``(Q, ngkmax)`` v(q+G) on the stored sphere.  ``keep``
        ``(Q, n)`` names the sphere slots the head consumers read (slot 0
        first); ζ at them comes back as ``self.shell (Q, μ_pad, n)``.  V and
        the shell are in the canonical (file) centroid order unless
        ``keep_packed_v=True`` (which retains V in ``self.mu_basis`` packed order
        while keeping ``self.shell`` canonical).  With ``zeta_io`` the masked ζ
        tiles are also written to ``zeta_q_G``; ``with_v=False`` (:meth:`write_file`)
        forms and writes ζ only; ``v_table`` is unused and may be ``None``.
        ``consume_fit_factor=True`` transfers ownership of ``self.L_q`` to this
        call and actively frees/deletes the fit factor (device array or
        ``QHostSpill``/``QDiskSpill``) as soon as it is no longer needed across
        all branches (``Q == 1`` 2-GEMM, 3-GEMM / ``Q > 1`` resident, and 1-q
        host streaming).  Pass ``consume_fit_factor=False`` if an external
        caller retains an aliased reference to ``L_q``.  ``return_host_spill=True``
        keeps ``V`` in host RAM as a :class:`QHostSpill` without restoring a
        monolithic ``(Q, μ, μ)`` tensor onto device.

        With a file pending, or ``keep_zeta`` set on the pass that consumes the factor, a host
        store ends up holding ζ in place of Z (:attr:`holds_zeta`), and the file is written
        from there while the caller goes on (:meth:`finish_file`).
        """
        if with_v and zeta_io is None and not self.holds_zeta and (
                self.pending_file is not None or (self.keep_zeta and consume_fit_factor)):
            route = (self._contract_v_and_hold if self.can_hold_zeta
                     else self._contract_v_and_write if self.pending_file is not None else None)
            if route is not None:
                return route(
                    v_table, keep=keep, print_fn=print_fn,
                    consume_fit_factor=consume_fit_factor,
                    _force_1q_host_v=_force_1q_host_v,
                    return_host_spill=return_host_spill,
                    keep_packed_v=keep_packed_v,
                    _use_2gemm=_use_2gemm,
                    room_bytes=room_bytes,
                    stage_plan=stage_plan)
        if self.solver_kind in _FACE_KINDS:
            return self._contract_v_face(
                v_table, keep=keep, zeta_io=zeta_io, with_v=with_v,
                consume_fit_factor=consume_fit_factor,
                _force_1q_host_v=_force_1q_host_v,
                return_host_spill=return_host_spill,
                keep_packed_v=keep_packed_v,
                _use_2gemm=_use_2gemm,
                room_bytes=room_bytes,
                stage_plan=stage_plan)
        keep = np.asarray(keep, dtype=np.int32)
        if keep.ndim != 2 or keep.shape[0] != self.store.Q:
            raise ValueError(
                f"ZetaG.contract_v: keep must be (Q={self.store.Q}, n) slots; got {keep.shape}.")
        t0 = time.perf_counter()
        if with_v and zeta_io is None:
            V = _contract_v_group_face([self], ((0, 0),), [v_table], keep, t0, room_bytes=room_bytes, stage_plan=stage_plan)[0]
            return self._maybe_spill_v_host(V, return_host_spill)
        # Write-only (or with_v + zeta_io) path for q-local LU factors.
        st, mesh = self.store, self.mesh
        from common.collectives import device_put_process_local, device_put_process_local_cached
        ngk_h = np.asarray(self.ngk_per_q, dtype=np.int32)
        pad_q = int(st.q_axis.carrier) - int(ngk_h.shape[0])
        if pad_q > 0:
            ngk_h = np.pad(ngk_h, (0, pad_q))
        qngk = device_put_process_local(np.ascontiguousarray(ngk_h), NamedSharding(mesh, P(_XY)))
        rep0 = NamedSharding(mesh, P())
        t0_dev = device_put_process_local_cached(np.int32(0), rep0)
        _, _, tile_shape, read_peak = _read_programs(st)
        solve, zt_shape = _compile_phase(
            _q_lu_former(mesh, self.n_rmu_solve, st.g_tile, st.Q_pad),
            self.factor, tile_shape, qngk, t0_dev)
        writer = _write_program(self, zt_shape, q_owned=True) if zeta_io is not None else None
        peak = _single_pass_peak(_local_bytes(tile_shape), read_peak, _new_bytes(solve), 0, writer, zeta_io)
        _admit_finalize(mesh, (), peak, f"zeta q-owner write G tile {st.g_tile}")
        from common.progress import LoopProgress
        _zprog = LoopProgress(
            st.n_Gt, title="zeta G-tile write", item_name="G-tile",
            max_updates=min(st.n_Gt, 10), quiet_single=True).start()
        with st.read_prefetch_session(single_q=False):
            if st.n_Gt > 0:
                st.prefetch_tile(0)
            nxt = st.read_tile(0)
            if st.n_Gt > 1:
                st.prefetch_tile(1)
            for t in range(st.n_Gt):
                Zt = nxt
                t_dev = t0_dev if t == 0 else device_put_process_local_cached(np.int32(t), rep0)
                zt = solve(self.factor, Zt, qngk, t_dev)
                del Zt
                if zeta_io is not None:
                    self._write_tile(zeta_io, zt, t * st.g_tile, program=writer[0])
                    if st.placement == 'disk' and not getattr(st, '_is_rank_local_disk', False):
                        zeta_io.sync_writes()
                del zt
                _zprog.step()
                if t + 1 < st.n_Gt:
                    nxt = st.read_tile(t + 1)
                    if t + 2 < st.n_Gt:
                        st.prefetch_tile(t + 2)
                else:
                    nxt = None
        _zprog.finish()
        if not with_v:
            self.receipt = (f"  μ-batch ζ pass: {st.n_Gt} G tiles, q-local, "
                            f"{time.perf_counter() - t0:.2f}s (store read {st.t_read:.2f}s); zeta file written")
            return None
        V = _contract_v_group_face([self], ((0, 0),), [v_table], keep, t0, room_bytes=room_bytes, stage_plan=stage_plan)[0]
        return self._maybe_spill_v_host(V, return_host_spill)

    def _maybe_spill_v_host(self, V, return_host_spill: bool):
        if not return_host_spill:
            return V
        from common.collectives import spill_to_q_host
        stats_q6 = np.asarray(jax.device_get(_vq_per_q_gpu_stats_kernel(self.mesh)(V)), dtype=np.float64)
        V = spill_to_q_host(V, delete=True)
        _attach_vq_gpu_stats(V, stats_q6)
        return V

    # -- ζ in the host store, and its file ------------------------------
    def _contract_v_and_hold(self, v_table, *, consume_fit_factor: bool = False, **kw):
        """V from the ζ tiles as they are solved, each tile then put over the Z tile it came from.

        The pass waits for the device only.  A file that is wanted leaves from the store
        afterwards, whole rows at a time, behind whatever the caller does next.
        """
        sink = TileSink(self.store)
        V = self.contract_v(v_table, zeta_io=sink, consume_fit_factor=consume_fit_factor, **kw)
        sink.sync_writes()
        self.release_fit_factor(delete=bool(consume_fit_factor))
        self._mark_solved()
        if self.pending_file is not None:
            self.in_file = True
            self._start_file()
        return V

    def write_file_direct(self, *, print_fn=None):
        """Solve ζ into the host store (when possible) and write ``zeta_q_G`` via direct POSIX rows.

        Falls back to collective ``SlabIO(mode='a')`` + :meth:`write_file` when ``not self.can_hold_zeta``
        (disk store or q-local LU factor) or when :meth:`SlabIO.open_row_stream` returns ``None``.
        """
        from file_io.slab_io import SlabIO
        Q = self.store.Q
        shape = (Q, self.n_rmu, self.ngkmax)
        if self.can_hold_zeta:
            if not self.holds_zeta:
                sink = TileSink(self.store)
                self.contract_v(
                    None, keep=np.zeros((Q, 1), np.int32), zeta_io=sink,
                    print_fn=print_fn, with_v=False, consume_fit_factor=True,
                )
                sink.sync_writes()
                self.release_fit_factor(delete=True)
                self._mark_solved()
            stream = SlabIO.open_row_stream(self.path, 'zeta_q_G', mesh=self.mesh, shape=shape)
            if stream is not None:
                with stream:
                    stream.wait(stream.submit(self._file_runs(), self.store.rows_copy(into_store=False)))
                self.in_file = True
                return
        with SlabIO(self.path, mode='a', mesh=self.mesh) as io:
            io.create_dataset('zeta_q_G', shape=shape, dtype=np.complex128)
            self.write_file(io, print_fn=print_fn)
        self.in_file = True

    def _mark_solved(self):
        """The store's rows are ζ from here on, each device's own packed centroids."""
        from common.gpu_utils import record_host_hold
        self.store.hold_packed_rows()
        self.solver_kind = 'solved'
        record_host_hold("zeta", self.store.host_bytes())

    def _start_file(self):
        """Send the store's rows to the ζ file in the background (collective start)."""
        from file_io.slab_io import SlabIO
        shape = (self.store.Q, self.n_rmu, self.ngkmax)
        self._file = SlabIO.open_row_stream(self.path, 'zeta_q_G', mesh=self.mesh, shape=shape)
        if self._file is not None:
            self._file.submit(self._file_runs(), self.store.rows_copy(into_store=False))
            return
        # Hundreds of ranks on one file, or no plain dataset: MPI-IO, waited for.
        t0 = time.perf_counter()
        with SlabIO(self.path, mode='a', mesh=self.mesh) as io:
            io.create_dataset('zeta_q_G', shape=shape, dtype=np.complex128)
            self.write_file(io)
        self._file_done(time.perf_counter() - t0)

    def _file_runs(self) -> list:
        return zeta_file_runs(self.mesh, self.mu_basis, self.store.mu_pad, self.n_rmu,
                              range(self.store.Q))

    def finish_file(self, *, error: BaseException | None = None):
        """Wait for the rows still on their way, then authenticate the file (collective; nothing
        to do without one).  With ``error`` the file stays incomplete, and the next run refits."""
        stream, self._file = self._file, None
        if stream is None:
            return
        if error is not None:                     # the other ranks may never get here: agree nothing
            stream.close(context_error=error, agree=False)
            return
        with timing.section("zeta_file.wait"):
            stream.close()
        self._file_done(stream.seconds)

    def _file_done(self, seconds: float):
        """Every rank's rows are in the committed file: provenance and the done flag, by rank 0."""
        from file_io.isdf_header import mark_zeta_done, stamp_fit_provenance
        from common.collectives import rank0_transaction
        from common.production_report import emit_file_written
        pending = self.pending_file

        def complete():
            if pending["provenance"] is not None:
                stamp_fit_provenance(self.path, pending["provenance"])
            mark_zeta_done(self.path)
        if pending["complete"]:
            rank0_transaction(self.path, stage="zeta_v_provenance", write=complete)
        emit_file_written(
            os.path.basename(self.path), os.path.abspath(self.path), elapsed_s=seconds,
            dims=f"n_q = {self.store.Q}, n_mu = {self.n_rmu}, n_gvec = {self.ngkmax}")
        self.pending_file = None

    @property
    def writing(self) -> bool:
        """Rows are still on their way to the file: :meth:`finish_file` or :meth:`close` is due."""
        return self._file is not None

    @classmethod
    def from_file(cls, path, *, mesh, mu_basis, mu_pad: int, n_rmu: int, ngk_per_q,
                  gvec_components, g_tile: int):
        """The ζ of a finished file in host memory, ready for V and the later readers.

        Every process reads its own rows with a few threads; the mesh may differ from the
        writer's.  None (on every rank) where the dataset is not one plain block.
        """
        from file_io.slab_io import SlabIO
        stream = SlabIO.open_row_stream(path, 'zeta_q_G', mesh=mesh)
        if stream is None:
            return None
        gvec = np.asarray(gvec_components, dtype=np.int32)
        store = ZStore(
            mesh=mesh, mu_pad=int(mu_pad), b=int(mu_pad), n_batch=1, placement='host',
            q_axis=padded_axis(int(gvec.shape[0]), _mesh_size(mesh), name="stored q rows"),
            g_axis=padded_axis(int(gvec.shape[-1]), int(g_tile), name="ζ-sphere G tiles"))
        zeta = cls(store, mesh=mesh, L_q=None, lu_piv=None, solver_kind='rank_truncate',
                   batched_route='auto', n_rmu_solve=int(n_rmu), n_rmu=int(n_rmu),
                   mu_basis=mu_basis, ngk_per_q=ngk_per_q, gvec_components=gvec, path=path)
        zeta._mark_solved()
        with stream:
            stream.wait(stream.submit(zeta._file_runs(), store.rows_copy(into_store=True)))
        zeta.in_file, zeta.read_seconds = True, stream.seconds
        return zeta

    def _contract_v_and_write(self, v_table, *, keep, print_fn=None,
                              consume_fit_factor: bool = False,
                              _force_1q_host_v: bool = False,
                              return_host_spill: bool = False,
                              keep_packed_v: bool = False,
                              _use_2gemm: bool | None = None,
                              room_bytes: int | None = None,
                              stage_plan=None):
        """Persist the same ζ tiles used in V, then authenticate the closed file: the route of a
        store on scratch disk, which has no host copy to write from (V waits for the file).

        The header/dataset already exist with ``zeta_is_done=False``. A failed
        or truncated pass cannot advertise a reusable file. The existing tile
        writer drains before the rank-zero metadata update; no ζ stack is kept.
        """
        from file_io.slab_io import SlabIO
        from file_io.isdf_header import mark_zeta_done, stamp_fit_provenance
        from common.collectives import barrier, rank0_transaction
        from common.production_report import emit_file_written
        pending = self.pending_file
        t_write = time.perf_counter()
        with SlabIO(self.path, mode='a', mesh=self.mesh) as io:
            # Register this fresh handle's logical disk geometry; carrier
            # padding is clipped by SlabIO rather than enlarging the file.
            io.create_dataset('zeta_q_G', shape=(self.store.Q, self.n_rmu, self.ngkmax),
                              dtype=np.complex128)
            V = self.contract_v(
                v_table, keep=keep, zeta_io=io, print_fn=print_fn,
                consume_fit_factor=consume_fit_factor,
                _force_1q_host_v=_force_1q_host_v,
                return_host_spill=return_host_spill,
                keep_packed_v=keep_packed_v,
                _use_2gemm=_use_2gemm,
                room_bytes=room_bytes,
                stage_plan=stage_plan)
        barrier("zeta_v_writes_complete")
        def complete():
            if pending["provenance"] is not None:
                stamp_fit_provenance(self.path, pending["provenance"])
            mark_zeta_done(self.path)
        if pending["complete"]:
            rank0_transaction(self.path, stage="zeta_v_provenance", write=complete)
        emit_file_written(
            os.path.basename(self.path),
            os.path.abspath(self.path),
            elapsed_s=time.perf_counter() - t_write,
            dims=f"n_q = {self.store.Q}, n_mu = {self.n_rmu}, n_gvec = {self.ngkmax}",
        )
        self.pending_file = None
        return V

    def precompile_contract_v_ahead(self, keep_cols: int, *, with_v: bool = True,
                                    with_zeta_io: bool = False,
                                    room_hint: int | None = None,
                                    consume_fit_factor: bool = False,
                                    return_host_spill: bool = False,
                                    room_bytes: int | None = None,
                                    stage_plan=None):
        """Overlap face-finalize XLA compiles with ``zeta_fit.mubatch.loop`` GPU work."""
        if self.solver_kind not in _FACE_KINDS:
            return []
        st, mesh, Q = self.store, self.mesh, self.store.Q
        mu = int(st.mu_pad)
        n_keep = int(keep_cols)
        rep = NamedSharding(mesh, P())
        S = jax.ShapeDtypeStruct
        direct_face = getattr(st, '_read_layout', 'q') == 'face'
        need_zt = bool(with_zeta_io)
        use_2gemm = self._use_2gemm_face(with_v=bool(with_v), need_zt=need_zt)
        from common.q_store import try_wrap_q_store
        from common.stage_plan import resolve_room
        l_store = try_wrap_q_store(self.L_q, mesh_xy=mesh)
        b_is_host_spill = bool(l_store is not None and not l_store.is_resident)
        s_spec = P(None, 'y', None) if use_2gemm else P(None, _XY, None)
        # Z is not there yet: a real factor and a closed G list let expect the real sums.
        v_real = _is_real_array(self.L_q) and self._minus_g is not None
        carry = (_v_carry(mesh, Q, mu, real=v_real) if with_v else None,
                 _shape(mesh, s_spec, (Q, mu, n_keep)))
        s_out_abs = _shape(mesh, P(None, _XY, None), (Q, mu, n_keep))
        v_out_abs = _shape(mesh, P(None, 'x', 'y'), (Q, mu, mu))
        tile_shape = _shape(
            mesh,
            P(None, 'x', 'y') if direct_face else P(_XY, None, None),
            (Q if direct_face else int(st.Q_pad), mu, int(st.g_tile)),
        )
        raw_room, _ = resolve_room(
            "isdf zeta face apply", mesh_xy=mesh, stage_plan=stage_plan, room_bytes=room_bytes, shared=True,
        )
        if room_hint is not None:
            from runtime.aot_memory import agreed_chunk
            agreed_raw_room = int(agreed_chunk(min(raw_room, int(room_hint))))
        else:
            agreed_raw_room = raw_room
        if agreed_raw_room <= 0:
            return []
        is_accel = any(getattr(d, 'platform', 'cpu') != 'cpu' for d in mesh.local_devices)
        one_q_m = (mu * mu * 16) // _mesh_size(mesh)
        qm_bytes = Q * one_q_m
        tile_bytes = _local_bytes(tile_shape)
        predict_1q_host = _should_use_1q_host_v(
            bool(consume_fit_factor), qm_bytes, one_q_m, tile_bytes, agreed_raw_room,
            Q=Q, b_is_host_spill=b_is_host_spill, with_v=bool(with_v), is_accel=is_accel,
            force_1q_host_v=bool(return_host_spill), solved=self.holds_zeta,
        )
        if (
            use_2gemm
            and not _allow_2gemm_for_branch(
                Q=Q, one_q_m=one_q_m, qm_bytes=qm_bytes,
                agreed_room=agreed_raw_room,
                use_1q_host_v=predict_1q_host,
                b_is_host_spill=b_is_host_spill,
                consume_fit_factor=bool(consume_fit_factor),
            )
        ):
            use_2gemm = False
            s_spec = P(None, _XY, None)
            carry = (_shape(mesh, P(None, 'x', 'y'), (Q, mu, mu)) if with_v else None,
                     _shape(mesh, s_spec, (Q, mu, n_keep)))
        t_abs = S((), jnp.int32, sharding=rep)
        if predict_1q_host:
            room_q_1q = _face_room(
                agreed_raw_room if (self.holds_zeta or b_is_host_spill or not with_v)
                else agreed_raw_room + qm_bytes
            )
            self._precompiled_face_step_1q_room = room_q_1q
            _, _, tile_shape_1q, _ = _read_programs(st, single_q=True)
            step_fn_1q = (
                _face_step_2gemm_kernel(mesh, 1, st.g_tile, direct_face=direct_face)
                if use_2gemm else _face_step_kernel(
                    mesh, 1, st.g_tile, bool(with_v),
                    inverse=(self.solver_kind == 'inverse'),
                    solved=self.holds_zeta,
                    direct_face=direct_face, need_zt=need_zt, room_hint=room_q_1q)
            )
            B_1q_abs = None if self.holds_zeta else _shape(mesh, P(None, 'x', 'y'), (1, mu, mu))
            v_1q_abs = S((1, int(st.g_axis.carrier)), jnp.complex128, sharding=rep) if with_v else None
            ngk_1q_abs = S((1,), jnp.int32, sharding=rep)
            sl_1q_abs = S((1, n_keep), jnp.int32, sharding=rep)
            carry_1q = (_shape(mesh, P(None, 'x', 'y'), (1, mu, mu)) if with_v else None,
                        _shape(mesh, s_spec, (1, mu, n_keep)))
            futs = [
                _compile_phase(step_fn_1q, B_1q_abs, tile_shape_1q, v_1q_abs, ngk_1q_abs,
                               sl_1q_abs, t_abs, *carry_1q, ahead=True),
                _zero_program(carry_1q, ahead=True),
            ]
            if use_2gemm:
                futs.extend([
                    _compile_phase(_face_2gemm_finish_shell_kernel(mesh), B_1q_abs, carry_1q[1], ahead=True),
                    _compile_phase(_face_2gemm_step1_bm_kernel(mesh), B_1q_abs, carry_1q[0], ahead=True),
                    _compile_phase(_face_2gemm_conj_transpose_kernel(mesh), B_1q_abs, ahead=True),
                    _compile_phase(_face_2gemm_step2_t_bh_conj_kernel(mesh), B_1q_abs, B_1q_abs, ahead=True),
                ])
            if with_v:
                futs.append(_compile_phase(_vq_per_q_gpu_stats_kernel(mesh), carry_1q[0], ahead=True))
                futs.append(_tail_program(self, carry_1q[0], shell=False, q_owned=False, ahead=True))
                futs.append(_tail_program(self, s_out_abs, shell=True, q_owned=False, ahead=True))
            return [f for f in futs if f is not None]
        room_q = _face_room(agreed_raw_room)
        self._precompiled_face_step_room = room_q
        step_fn = (
            _face_step_2gemm_kernel(mesh, Q, st.g_tile, direct_face=direct_face)
            if use_2gemm else _face_step_kernel(
                mesh, Q, st.g_tile, bool(with_v),
                inverse=(self.solver_kind == 'inverse'),
                solved=self.holds_zeta,
                direct_face=direct_face, need_zt=need_zt, room_hint=room_q)
        )
        v_abs = S((Q, int(st.g_axis.carrier)), jnp.complex128, sharding=rep) if with_v else None
        ngk_abs = S((Q,), jnp.int32, sharding=rep)
        sl_abs = S((Q, n_keep), jnp.int32, sharding=rep)
        factor_abs = _shape(mesh, P(None, 'x', 'y'), (Q, mu, mu)) if b_is_host_spill else self.factor
        futs = [
            _compile_phase(step_fn, factor_abs, tile_shape, v_abs, ngk_abs, sl_abs, t_abs, *carry, ahead=True),
            _zero_program(carry, ahead=True),
        ]
        if use_2gemm:
            futs.append(_compile_phase(_face_2gemm_finish_shell_kernel(mesh), factor_abs, carry[1], ahead=True))
            if Q == 1:
                futs.extend([
                    _compile_phase(_face_2gemm_step1_bm_kernel(mesh), factor_abs, carry[0], ahead=True),
                    _compile_phase(_face_2gemm_conj_transpose_kernel(mesh), factor_abs, ahead=True),
                    _compile_phase(_face_2gemm_step2_t_bh_conj_kernel(mesh), factor_abs, factor_abs, ahead=True),
                ])
            else:
                futs.append(_compile_phase(_face_2gemm_finish_v_multiq_kernel(mesh, Q), factor_abs, carry[0], ahead=True))
        if with_v:
            futs.append(_tail_program(self, v_out_abs, shell=False, q_owned=False, ahead=True))
            futs.append(_tail_program(self, s_out_abs, shell=True, q_owned=False, ahead=True))
        return [f for f in futs if f is not None]

    def _contract_v_face(self, v_table, *, keep, zeta_io, with_v, print_fn=None,
                         consume_fit_factor: bool = False,
                         _force_1q_host_v: bool = False,
                         return_host_spill: bool = False,
                         keep_packed_v: bool = False,
                         _use_2gemm: bool | None = None,
                         room_bytes: int | None = None,
                         stage_plan=None):
        """:meth:`contract_v` for the charge channel's face factor (:mod:`isdf.cplus`): each Z
        tile moves to the face, ζ = B(BᴴZ) is formed there (or bypassed via the exact
        2-GEMM algebraic identity ``V_q = conj(B_q M_q B_q^H)`` when ``zeta_io is None``),
        and V and the shell accumulate in their final layouts (V at ``P(None,'x','y')``),
        so no rank holds a whole (μ, μ) tile.

        On accelerators when holding both ``B`` and ``V`` on device would exceed live
        room (``2*QM + F + M > budget``), or whenever ``self.L_q`` is already a staged
        :class:`QStore` / spill, automatically runs the 1-q streaming path so
        device HBM holds only ``1*M`` of ``B_q`` and ``1*M`` of ``V_q`` while host RAM
        stays bounded at ``1*QM`` via progressive slot release.
        """
        from common.collectives import (
            device_put_process_local, device_put_process_local_cached,
        )
        t0 = time.perf_counter()
        st, mesh, Q = self.store, self.mesh, self.store.Q
        keep = np.asarray(keep, dtype=np.int32)
        if keep.ndim != 2 or keep.shape[0] != Q:
            raise ValueError(f"ZetaG.contract_v: keep must be (Q={Q}, n) slots; got {keep.shape}.")
        rep = NamedSharding(mesh, P())
        v_np = None
        if with_v:
            v_np = np.asarray(v_table, dtype=np.complex128)
            pad_g = int(st.g_axis.carrier) - int(v_np.shape[1])
            if pad_g > 0:
                v_np = np.pad(v_np, ((0, 0), (0, pad_g)))
        t0_dev = device_put_process_local_cached(np.int32(0), rep)
        mu = int(st.mu_pad)
        n_keep = int(keep.shape[1])
        direct_face = getattr(st, '_read_layout', 'q') == 'face'
        need_zt = zeta_io is not None
        use_2gemm = self._use_2gemm_face(with_v=bool(with_v), need_zt=need_zt, override=_use_2gemm)
        self._last_used_2gemm = bool(use_2gemm)
        skip_unpack_v = bool(
            keep_packed_v
            and with_v
            and self.mu_basis is not None
            and not self.mu_basis.is_identity
        )
        s_spec = P(None, 'y', None) if use_2gemm else P(None, _XY, None)
        sums_real = bool(with_v and self._sums_real(v_np))
        self._last_sums_real = sums_real
        carry = (_v_carry(mesh, Q, mu, real=sums_real) if with_v else None,
                 _shape(mesh, s_spec, (Q, mu, n_keep)))
        s_out_abs = _shape(mesh, P(None, _XY, None), (Q, mu, n_keep))
        v_out_abs = _shape(mesh, P(None, 'x', 'y'), (Q, mu, mu))
        from common.q_store import try_wrap_q_store
        from common.stage_plan import resolve_room
        live_room, _ = resolve_room(
            "isdf zeta face apply", mesh_xy=mesh, stage_plan=stage_plan, room_bytes=room_bytes, shared=True,
        )
        _, _, tile_shape, read_peak = _read_programs(st)
        is_accel = any(getattr(d, 'platform', 'cpu') != 'cpu' for d in mesh.local_devices)
        one_q_m = (mu * mu * 16) // _mesh_size(mesh)
        qm_bytes = Q * one_q_m
        agreed_live_room = live_room
        tile_bytes = _local_bytes(tile_shape)
        resident_need = qm_bytes + one_q_m + tile_bytes
        l_store = try_wrap_q_store(self.L_q, mesh_xy=mesh)
        b_is_host_spill = bool(l_store is not None and not l_store.is_resident)
        use_1q_host_v = _should_use_1q_host_v(
            bool(consume_fit_factor), qm_bytes, one_q_m, tile_bytes, agreed_live_room,
            Q=Q, b_is_host_spill=b_is_host_spill, with_v=bool(with_v),
            is_accel=is_accel, force_1q_host_v=bool(_force_1q_host_v or return_host_spill),
            solved=self.holds_zeta,
        )
        # 2-GEMM finalize holds B_q + M_q + T_q + SUMMA panel temps (~3.5*M) on
        # device at once (vs ~2*M + tile for 3-GEMM).  Enforce the headroom gate
        # across ALL branches (1-q host, Q == 1 resident, and Q > 1 resident) so
        # V(q) never spikes HBM past the budget ceiling (matching precompile).
        if (
            use_2gemm
            and _use_2gemm is None
            and not _allow_2gemm_for_branch(
                Q=Q, one_q_m=one_q_m, qm_bytes=qm_bytes,
                agreed_room=agreed_live_room,
                use_1q_host_v=use_1q_host_v,
                b_is_host_spill=b_is_host_spill,
                consume_fit_factor=bool(consume_fit_factor),
            )
        ):
            use_2gemm = False
            self._last_used_2gemm = False
            s_spec = P(None, _XY, None)
            carry = (_shape(mesh, P(None, 'x', 'y'), (Q, mu, mu)) if with_v else None,
                     _shape(mesh, s_spec, (Q, mu, n_keep)))
        if use_1q_host_v:
            return self._contract_v_face_1q_host(
                v_np=v_np, keep=keep, zeta_io=zeta_io, with_v=bool(with_v),
                consume_fit_factor=consume_fit_factor,
                carry=carry, s_out_abs=s_out_abs, direct_face=direct_face,
                need_zt=need_zt, use_2gemm=use_2gemm,
                skip_unpack_v=skip_unpack_v, t0=t0,
                qm_bytes=qm_bytes,
                resident_need=(resident_need if with_v else _local_bytes(tile_shape)),
                agreed_live_room=agreed_live_room,
                return_host_spill=bool(return_host_spill))

        temp_restored_factor = None
        if b_is_host_spill:
            # Q == 1 with staged B: restore once and run the resident Q == 1 path.
            factor_op = l_store.materialize_device(consume=bool(consume_fit_factor))
            if consume_fit_factor:
                self.L_q = factor_op
            else:
                temp_restored_factor = factor_op
        else:
            factor_op = self.factor

        T_q = None
        B_h = None
        try:
            v = device_put_process_local(np.ascontiguousarray(v_np), rep) if with_v else None
            ngk = device_put_process_local_cached(np.ascontiguousarray(self.ngk_per_q, dtype=np.int32), rep)
            sl = device_put_process_local_cached(np.ascontiguousarray(keep, dtype=np.int32), rep)
            pre_room = getattr(self, '_precompiled_face_step_room', None)
            step_room = pre_room if (pre_room is not None and live_room >= pre_room) else live_room
            step_fn = (
                _face_step_2gemm_kernel(mesh, Q, st.g_tile, direct_face=direct_face)
                if use_2gemm else _face_step_kernel(
                    mesh, Q, st.g_tile, bool(with_v),
                    inverse=(self.solver_kind == 'inverse'), solved=self.holds_zeta,
                    direct_face=direct_face, need_zt=need_zt, room_hint=step_room)
            )
            # Launch fused step and tail compiles concurrently on helper threads while
            # compiling zeros synchronously on the main thread.
            _compile_phase(step_fn, factor_op, tile_shape, v, ngk, sl, t0_dev, *carry, ahead=True)
            if with_v:
                if not skip_unpack_v:
                    _tail_program(self, v_out_abs, shell=False, q_owned=False, ahead=True)
                _tail_program(self, s_out_abs, shell=True, q_owned=False, ahead=True)
            zeros = _zero_program(carry)
            e_step, outputs = _compile_phase(step_fn, factor_op, tile_shape, v, ngk, sl, t0_dev, *carry)
            step = _new_bytes(e_step)
            fin_peak = 0
            e_fin_shell = e_bm = e_conj_t = e_t_bh = e_fin_v_multiq = None
            if use_2gemm:
                e_fin_shell, _ = _compile_phase(
                    _face_2gemm_finish_shell_kernel(mesh), factor_op, carry[1])
                fin_peak = max(fin_peak, _new_bytes(e_fin_shell))
                if Q == 1:
                    e_bm, _ = _compile_phase(
                        _face_2gemm_step1_bm_kernel(mesh), factor_op, carry[0])
                    e_conj_t, _ = _compile_phase(
                        _face_2gemm_conj_transpose_kernel(mesh), factor_op)
                    e_t_bh, _ = _compile_phase(
                        _face_2gemm_step2_t_bh_conj_kernel(mesh), factor_op, factor_op)
                    fin_peak = max(fin_peak, _new_bytes(e_bm), _new_bytes(e_conj_t), _new_bytes(e_t_bh))
                else:
                    e_fin_v_multiq, _ = _compile_phase(
                        _face_2gemm_finish_v_multiq_kernel(mesh, Q), factor_op, carry[0])
                    fin_peak = max(fin_peak, _new_bytes(e_fin_v_multiq))
            if sums_real:
                fin_peak = max(fin_peak, _local_bytes(v_out_abs))
            tail_v_in = [] if (not with_v or skip_unpack_v) else [v_out_abs]
            tail_s_in = [s_out_abs] if with_v else []
            tail, tail_peak = _tail_plan([self], tail_v_in, tail_s_in, q_owned=False)
            writer = (_write_program(self, outputs[2], q_owned=False, zeta_io=zeta_io)
                      if need_zt else None)
            peak = max(
                _single_pass_peak(_local_bytes(tile_shape), read_peak, step, tail_peak, writer, zeta_io),
                fin_peak,
            )
            _admit_finalize(mesh, carry, max(peak, _new_bytes(zeros) - _local_bytes(carry)),
                            f"zeta face finalize G tile {st.g_tile}")
            active_tiles = _active_g_tiles(
                v_np if with_v else None, keep, int(st.g_tile), int(st.n_Gt), need_zt=need_zt,
            )
            from common.progress import LoopProgress
            _v_title = ("Coulomb matrix elements <zeta|V_q|zeta>" if with_v else "zeta G-tile write")
            _vprog = LoopProgress(
                max(len(active_tiles), 1), title=_v_title, item_name="G-tile",
                max_updates=min(max(len(active_tiles), 1), 10)).start()
            V, S = zeros()
            _pf_ctx = (
                st.read_prefetch_session(single_q=False)
                if hasattr(st, "read_prefetch_session")
                else contextlib.nullcontext()
            )
            _has_pf = hasattr(st, "prefetch_tile")
            with _pf_ctx:
                if active_tiles:
                    if _has_pf:
                        st.prefetch_tile(active_tiles[0])
                    nxt = st.read_tile(active_tiles[0])
                    if _has_pf and len(active_tiles) > 1:
                        st.prefetch_tile(active_tiles[1])
                    for idx, t in enumerate(active_tiles):
                        Zt = nxt
                        t_dev = t0_dev if t == 0 else device_put_process_local_cached(np.int32(t), rep)
                        res = e_step(factor_op, Zt, v, ngk, sl, t_dev, V, S)
                        del Zt
                        if need_zt:
                            V, S, zt = res
                            self._write_tile(zeta_io, zt, t * st.g_tile, program=writer[0])
                            if st.placement == 'disk' and not getattr(st, '_is_rank_local_disk', False):
                                zeta_io.sync_writes()
                            del zt
                        else:
                            V, S = res
                        del res
                        _vprog.step()
                        # Dispatch e_step(t) + async write_slab(t) before staging next active tile
                        # so tile t's D2H/H5Dwrite enters the collective lane ahead of next tile's
                        # H2D transfer and overlaps with host->device staging.
                        if idx + 1 < len(active_tiles):
                            nxt = st.read_tile(active_tiles[idx + 1])
                            if _has_pf and idx + 2 < len(active_tiles):
                                st.prefetch_tile(active_tiles[idx + 2])
                        else:
                            nxt = None
            _vprog.finish()
            if use_2gemm:
                W_shell = S
                S = e_fin_shell(factor_op, W_shell)
                _safe_delete_array(W_shell)
                del W_shell
                if Q == 1:
                    M_arr = V
                    T_q = e_bm(factor_op, M_arr)
                    jax.block_until_ready(T_q)
                    _safe_delete_array(M_arr)
                    del M_arr
                    B_h = e_conj_t(factor_op)
                    jax.block_until_ready(B_h)
                    if consume_fit_factor or temp_restored_factor is not None:
                        jax.block_until_ready(S)
                        if consume_fit_factor:
                            self.release_fit_factor(delete=True)
                        if temp_restored_factor is not None:
                            _safe_delete_array(temp_restored_factor)
                            temp_restored_factor = None
                        factor_op = None
                    V = e_t_bh(T_q, B_h)
                    jax.block_until_ready(V)
                    _safe_delete_array(T_q)
                    _safe_delete_array(B_h)
                    T_q = B_h = None
                else:
                    V = e_fin_v_multiq(factor_op, V)
            if sums_real:
                V = _as_complex_program(mesh)(V)
            where = (f"{st.n_Gt} G tiles, on the face"
                     f"{' (2-GEMM)' if use_2gemm else ''}{' (real sums)' if sums_real else ''}, "
                     f"{time.perf_counter() - t0:.2f}s (store read {st.t_read:.2f}s)")
            if consume_fit_factor or temp_restored_factor is not None:
                # Retire and free B before tail[0](V) unpacks V so B and unpacked V never coexist.
                jax.block_until_ready((V, S) if with_v else S)
                if consume_fit_factor:
                    self.release_fit_factor(delete=True)
                if temp_restored_factor is not None:
                    _safe_delete_array(temp_restored_factor)
                    temp_restored_factor = None
            del factor_op
        except BaseException:
            _safe_delete_array(T_q)
            _safe_delete_array(B_h)
            if temp_restored_factor is not None:
                _safe_delete_array(temp_restored_factor)
            raise
        if not with_v:
            self.receipt = f"  μ-batch ζ pass: {where}; zeta file written"
            return None
        if not skip_unpack_v:
            V = tail[0](V) if tail[0] is not None else V
            tail_s = tail[1]
        else:
            tail_s = tail[0]
        S = tail_s(S) if tail_s is not None else S
        self.shell, self.shell_slots = S, keep
        face = NamedSharding(mesh, P(None, 'x', 'y'))
        if V.sharding != face:
            # One device: JAX names an output after any input laid out alike.  Another name makes
            # later programs compile again, and such a one does not open its solver context.
            from common.collectives import put_local_device_shards
            V = put_local_device_shards(V.shape, face, [(s.device, s.data) for s in V.addressable_shards])
        if return_host_spill:
            from common.collectives import spill_to_q_host
            stats_q6 = np.asarray(
                jax.device_get(_vq_per_q_gpu_stats_kernel(mesh)(V)),
                dtype=np.float64,
            )
            V = spill_to_q_host(V, delete=True)
            _attach_vq_gpu_stats(V, stats_q6)
            if skip_unpack_v:
                V._vq_packed_basis = self.mu_basis
        peak = (jax.local_devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)
        self.receipt = (f"  μ-batch V_q: {where}; zeta file {'written' if zeta_io is not None else 'not written'}; "
                        f"device peak so far {peak / 1e9:.2f} GB")
        log.debug(self.receipt, extra=record("isdf.mubatch_v", text=self.receipt.strip()))
        return V

    def _contract_v_face_1q_host(
        self, *, v_np, keep, zeta_io, with_v: bool = True,
        consume_fit_factor: bool,
        carry, s_out_abs, direct_face: bool, need_zt: bool,
        use_2gemm: bool, skip_unpack_v: bool, t0: float,
        qm_bytes: int, resident_need: int, agreed_live_room: int,
        return_host_spill: bool = False,
    ):
        """1-q staged face finalize via :class:`QStore`: keeps ``B`` and ``V`` from coexisting on GPU."""
        from common.collectives import (
            device_put_process_local,
            device_put_process_local_cached,
            spill_to_q_host,
        )
        from common.progress import LoopProgress
        from common.q_store import try_wrap_q_store, wrap_q_store
        from common.q_sweep import allocate_q_spill_output, staged_q_sweep

        st, mesh, Q = self.store, self.mesh, self.store.Q
        mu = int(st.mu_pad)
        n_keep = int(keep.shape[1])
        rep = NamedSharding(mesh, P())
        face_sh = NamedSharding(mesh, P(None, 'x', 'y'))
        t0_dev = device_put_process_local_cached(np.int32(0), rep)
        solved = self.holds_zeta
        l_store = None if solved else try_wrap_q_store(self.L_q, mesh_xy=mesh)
        b_is_host_spill = bool(l_store is not None and not l_store.is_resident)
        B_store = None
        V_store = None
        T_q = None
        B_h = None
        owns_b_host = False
        if solved:
            log.info(
                f"  [ISDF 1-q V_q] streaming solved ζ directly into 1-q V "
                f"({qm_bytes / 1e9:.2f} GB/rank across Q={Q} 1-q passes, with_v={bool(with_v)})"
            )
        elif b_is_host_spill:
            B_store = l_store
            owns_b_host = bool(consume_fit_factor)
            _b_spill_kind = "QDiskSpill" if B_store.tier == "disk" else "QHostSpill"
            log.info(
                f"  [ISDF 1-q V_q] reusing pre-staged B_host ({qm_bytes / 1e9:.2f} GB/rank) "
                f"from {_b_spill_kind} across Q={Q} 1-q passes (zero re-spill, with_v={bool(with_v)}, "
                f"2gemm={bool(use_2gemm)})"
            )
            if consume_fit_factor:
                # Detach ownership from self.L_q; slots are freed progressively per q below.
                self.L_q = self.lu_piv = None
        else:
            log.info(
                f"  [ISDF 1-q V_q] spilling fit factor ({qm_bytes / 1e9:.2f} GB/rank) to "
                f"QHostSpill for Q={Q} 1-q passes (resident need {resident_need / 1e9:.2f} GB "
                f"> room {agreed_live_room / 1e9:.2f} GB, 2gemm={bool(use_2gemm)})"
            )
            with timing.section("v_q.1q_b_stage"):
                B_store = wrap_q_store(
                    spill_to_q_host(self.factor, delete=bool(consume_fit_factor)),
                    mesh_xy=mesh,
                )
            owns_b_host = True
            if consume_fit_factor:
                self.release_fit_factor(delete=False)

        S_rows = []
        stats_devs = []
        try:
            # Derive post-spill 1-q room analytically from the stage-entry snapshot
            # (matching precompile_contract_v_ahead) without mid-stage live room probing.
            live_room_1q = int(agreed_live_room) + (
                int(qm_bytes) if (not solved and not b_is_host_spill and consume_fit_factor) else 0
            )
            pre_room_1q = getattr(self, '_precompiled_face_step_1q_room', None)
            step_room_1q = (pre_room_1q if (pre_room_1q is not None and live_room_1q >= pre_room_1q)
                            else live_room_1q)
            step_fn_1q = (
                _face_step_2gemm_kernel(mesh, 1, st.g_tile, direct_face=direct_face)
                if use_2gemm else _face_step_kernel(
                    mesh, 1, st.g_tile, bool(with_v),
                    inverse=(self.solver_kind == 'inverse'),
                    solved=solved,
                    direct_face=direct_face, need_zt=need_zt, room_hint=step_room_1q)
            )
            _, _, tile_shape_1q, read_peak_1q = _read_programs(st, single_q=True)
            S_sds = jax.ShapeDtypeStruct
            B_1q_abs = None if solved else _shape(mesh, P(None, 'x', 'y'), (1, mu, mu))
            v_1q_abs = S_sds((1, int(st.g_axis.carrier)), jnp.complex128, sharding=rep) if with_v else None
            ngk_1q_abs = S_sds((1,), jnp.int32, sharding=rep)
            sl_1q_abs = S_sds((1, n_keep), jnp.int32, sharding=rep)
            s_spec_1q = P(None, 'y', None) if use_2gemm else P(None, _XY, None)
            carry_1q = (_shape(mesh, P(None, 'x', 'y'), (1, mu, mu)) if with_v else None,
                        _shape(mesh, s_spec_1q, (1, mu, n_keep)))
            zeros_1q = _zero_program(carry_1q)
            e_step_1q, outputs_1q = _compile_phase(
                step_fn_1q, B_1q_abs, tile_shape_1q, v_1q_abs, ngk_1q_abs, sl_1q_abs,
                t0_dev, *carry_1q)
            fin_1q_peak = 0
            e_fin_shell_1q = e_bm_1q = e_conj_t_1q = e_t_bh_1q = None
            if use_2gemm:
                e_fin_shell_1q, _ = _compile_phase(
                    _face_2gemm_finish_shell_kernel(mesh), B_1q_abs, carry_1q[1])
                e_bm_1q, _ = _compile_phase(
                    _face_2gemm_step1_bm_kernel(mesh), B_1q_abs, carry_1q[0])
                e_conj_t_1q, _ = _compile_phase(
                    _face_2gemm_conj_transpose_kernel(mesh), B_1q_abs)
                e_t_bh_1q, _ = _compile_phase(
                    _face_2gemm_step2_t_bh_conj_kernel(mesh), B_1q_abs, B_1q_abs)
                fin_1q_peak = max(
                    _new_bytes(e_fin_shell_1q),
                    _new_bytes(e_bm_1q),
                    _new_bytes(e_conj_t_1q),
                    _new_bytes(e_t_bh_1q),
                )
            # Unpack non-identity PackedCentroidBasis per-q inside the loop (1*M temp)
            # unless keep_packed_v=True keeps V directly in packed order (0 unpack + 0 wedge repack).
            e_vq_stats = None
            b_is_disk = bool(B_store is not None and B_store.tier == "disk")
            if with_v:
                if skip_unpack_v:
                    tail_1q_v = None
                    v_1q_out = carry_1q[0]
                    tail_1q_peak = 0
                else:
                    tail_1q_v, v_1q_out = _tail_program(self, carry_1q[0], shell=False, q_owned=False)
                    tail_1q_peak = _new_bytes(tail_1q_v) if tail_1q_v is not None else 0
                v_canon_shape = (Q, int(v_1q_out.shape[1]), int(v_1q_out.shape[2]))
                V_store = allocate_q_spill_output(
                    v_canon_shape, jnp.complex128, face_sh,
                    qm_bytes=(
                        float(Q)
                        * float(int(v_1q_out.shape[1]) * int(v_1q_out.shape[2]) * 16)
                        / float(max(1, int(mesh.size)))
                    ),
                    live_host_bytes=(0.0 if (owns_b_host or B_store is None) else float(B_store.host_resident_bytes())),
                    host_fraction=0.75,
                    force_disk=(True if b_is_disk else None),
                    source_hint=(
                        *((B_store,) if B_store is not None else ()),
                        st,
                        self if (self.path and self.path != "unused") else None,
                    ),
                    tag="vq",
                    as_q_store=True,
                )
                if return_host_spill:
                    e_vq_stats, _ = _compile_phase(_vq_per_q_gpu_stats_kernel(mesh), v_1q_out)
            else:
                tail_1q_v = None
                tail_1q_peak = 0
                V_store = None
            writer_1q = (_write_program(self, outputs_1q[2], q_owned=False, zeta_io=zeta_io)
                         if need_zt else None)
            peak_1q = max(
                _single_pass_peak(
                    _local_bytes(tile_shape_1q), read_peak_1q, _new_bytes(e_step_1q),
                    tail_1q_peak, writer_1q, zeta_io),
                fin_1q_peak,
            )
            admit_1q_objs = carry_1q if B_1q_abs is None else (B_1q_abs, *carry_1q)
            admitted_peak_1q = _admit_finalize(
                mesh, admit_1q_objs,
                max(peak_1q, _new_bytes(zeros_1q) - _local_bytes(carry_1q)),
                f"zeta face 1-q host finalize G tile {st.g_tile}")
            if admitted_peak_1q is None:
                admitted_peak_1q = int(_local_bytes(admit_1q_objs) + peak_1q)
            overlap = bool(with_v and (live_room_1q >= int(admitted_peak_1q)))

            active_by_q = [
                _active_g_tiles(
                    v_np[q:q + 1] if with_v else None,
                    keep[q:q + 1],
                    int(st.g_tile),
                    int(st.n_Gt),
                    need_zt=need_zt,
                )
                for q in range(Q)
            ]
            active_qt = [(q, t) for q in range(Q) for t in active_by_q[q]]
            _v_title = (
                f"Coulomb <zeta|V_q|zeta> (1-q host-staged{', 2-GEMM' if use_2gemm else ''})"
                if with_v else "zeta G-tile write (1-q host-staged)"
            )
            _vprog = LoopProgress(
                max(len(active_qt), 1), title=_v_title,
                item_name="q-G-tile", max_updates=min(max(len(active_qt), 1), 10)).start()
            qt_pos = 0

            def _v_q_step(chunk_in, q_chunk, _pos_chunk, _reload):
                nonlocal T_q, B_h, qt_pos
                q = q_chunk[0]
                B_q = None if solved else chunk_in[0]
                v_q = (device_put_process_local(np.ascontiguousarray(v_np[q:q + 1]), rep)
                       if with_v else None)
                ngk_q = device_put_process_local_cached(
                    np.ascontiguousarray(self.ngk_per_q[q:q + 1], dtype=np.int32), rep)
                sl_q = device_put_process_local_cached(
                    np.ascontiguousarray(keep[q:q + 1], dtype=np.int32), rep)
                q_tiles = active_by_q[q]
                if q_tiles:
                    with timing.section("v_q.1q_zstore_read"):
                        nxt = st.read_tile(q_tiles[0], q_idx=q)
                    if qt_pos + 1 < len(active_qt):
                        _nq, _nt = active_qt[qt_pos + 1]
                        st.prefetch_tile(_nt, q_idx=_nq)
                else:
                    nxt = None
                V_q, S_q = zeros_1q()
                for idx, t in enumerate(q_tiles):
                    Zt_q = nxt
                    t_dev = t0_dev if t == 0 else device_put_process_local_cached(np.int32(t), rep)
                    with timing.section("v_q.1q_gemm") as _sec_gemm:
                        res = e_step_1q(B_q, Zt_q, v_q, ngk_q, sl_q, t_dev, V_q, S_q)
                        _sec_gemm.watch(res)
                    del Zt_q
                    if need_zt:
                        V_q, S_q, zt_q = res
                        with timing.section("v_q.1q_zeta_write"):
                            self._write_tile(
                                zeta_io, zt_q, t * st.g_tile,
                                program=writer_1q[0], q_offset=q)
                            if st.placement == 'disk' and not getattr(st, '_is_rank_local_disk', False):
                                zeta_io.sync_writes()
                        del zt_q
                    else:
                        V_q, S_q = res
                    del res
                    qt_pos += 1
                    _vprog.step(note=f"q {q + 1}/{Q}, G-tile {t + 1}/{st.n_Gt}")
                    if idx + 1 < len(q_tiles):
                        with timing.section("v_q.1q_zstore_read"):
                            nxt = st.read_tile(q_tiles[idx + 1], q_idx=q)
                        if qt_pos + 1 < len(active_qt):
                            _nq, _nt = active_qt[qt_pos + 1]
                            st.prefetch_tile(_nt, q_idx=_nq)
                    else:
                        nxt = None
                if use_2gemm:
                    with timing.section("v_q.1q_gemm"):
                        W_shell_q = S_q
                        S_q = e_fin_shell_1q(B_q, W_shell_q)
                        jax.block_until_ready(S_q)
                        _safe_delete_array(W_shell_q)
                        M_q = V_q
                        T_q = e_bm_1q(B_q, M_q)
                        jax.block_until_ready(T_q)
                        _safe_delete_array(M_q)
                        B_h = e_conj_t_1q(B_q)
                        jax.block_until_ready(B_h)
                        _safe_delete_array(B_q)
                        V_q = e_t_bh_1q(T_q, B_h)
                        jax.block_until_ready(V_q)
                        _safe_delete_array(T_q)
                        _safe_delete_array(B_h)
                        T_q = B_h = None
                else:
                    with timing.section("v_q.1q_gemm"):
                        jax.block_until_ready((V_q, S_q) if with_v else S_q)
                    if B_q is not None:
                        _safe_delete_array(B_q)
                del v_q
                S_rows.append(S_q)
                if not with_v:
                    return None
                if tail_1q_v is not None:
                    with timing.section("v_q.1q_gemm"):
                        V_q = tail_1q_v(V_q)
                        if not overlap:
                            jax.block_until_ready(V_q)
                if e_vq_stats is not None:
                    st_q = e_vq_stats(V_q)
                    if not overlap:
                        jax.block_until_ready(st_q)
                    stats_devs.append(st_q)
                return V_q

            with st.read_prefetch_session(single_q=True) as _posix_pf_active:
                if active_qt:
                    st.prefetch_tile(active_qt[0][1], q_idx=active_qt[0][0])
                staged_q_sweep(
                    range(Q),
                    mesh_xy=mesh,
                    batch_q=1,
                    inputs=(() if B_store is None else (B_store,)),
                    consume_inputs=(frozenset({0}) if (owns_b_host and B_store is not None) else frozenset()),
                    outputs=((V_store,) if with_v else ()),
                    step_fn=_v_q_step,
                    overlap_d2h=overlap,
                    timing_prefix="v_q.1q",
                )
            _vprog.finish(details=((
                "route",
                f"1-q {'QDiskSpill' if (b_is_disk or (V_store is not None and V_store.tier == 'disk')) else 'QHostSpill'} "
                f"({'solved ζ' if solved else ('B reused' if b_is_host_spill else 'B spilled')}, "
                f"2gemm={use_2gemm}, posix_prefetch={_posix_pf_active}, "
                f"async_d2h={overlap}, kept_on_host={bool(return_host_spill)}, "
                f"packed_v={skip_unpack_v})",
            ),))
            if owns_b_host and b_is_disk and B_store is not None:
                B_store.release()
            if not with_v:
                S_rows.clear()
                where = (f"{st.n_Gt} G tiles x {Q} 1-q host-staged passes, on the face, "
                         f"{time.perf_counter() - t0:.2f}s (store read {st.t_read:.2f}s)")
                self.receipt = f"  μ-batch ζ pass: {where}; zeta file written"
                return None
            S = _concat_q_mush(mesh, Q)(tuple(S_rows))
            S_rows.clear()
            tail_s, _ = _tail_program(self, s_out_abs, shell=True, q_owned=False)
            S = tail_s(S) if tail_s is not None else S
            self.shell, self.shell_slots = S, keep
            if return_host_spill:
                V_host = V_store.raw
                if stats_devs:
                    stats_q6 = np.concatenate(
                        [np.asarray(x, dtype=np.float64) for x in jax.device_get(stats_devs)],
                        axis=0,
                    )
                    _attach_vq_gpu_stats(V_host, stats_q6)
                if skip_unpack_v:
                    V_host._vq_packed_basis = self.mu_basis
                log.info(
                    f"  [ISDF 1-q V_q] keeping V_q in "
                    f"{'QDiskSpill' if V_store.tier == 'disk' else 'QHostSpill'} "
                    f"({qm_bytes / 1e9:.2f} GB/rank, "
                    f"0 B full-V_q GPU restore, packed={skip_unpack_v})"
                )
                V = V_host
            else:
                with timing.section("v_q.1q_v_restore"):
                    V = V_store.materialize_device(consume=True)
        except BaseException:
            for _arr in (T_q, B_h):
                _safe_delete_array(_arr)
            if owns_b_host and B_store is not None:
                B_store.release()
            if V_store is not None:
                V_store.release()
            raise

        where = (f"{st.n_Gt} G tiles x {Q} 1-q host-staged passes, on the face"
                 f"{' (2-GEMM)' if use_2gemm else ''}, "
                 f"{time.perf_counter() - t0:.2f}s (store read {st.t_read:.2f}s)")
        peak = (jax.local_devices()[0].memory_stats() or {}).get("peak_bytes_in_use", 0)
        self.receipt = (f"  μ-batch V_q: {where}; zeta file {'written' if zeta_io is not None else 'not written'}; "
                        f"device peak so far {peak / 1e9:.2f} GB")
        log.debug(self.receipt, extra=record("isdf.mubatch_v", text=self.receipt.strip()))
        return V

    def _write_tile(self, zeta_io, zt, g0, *, program=None, q_offset: int = 0):
        """One masked ζ tile into ``zeta_q_G`` (canonical μ order, clipped)."""
        if program is not None:
            zt = program(zt)
        else:
            zt = _to_mu_owner(self.mesh, self.store.Q, 'mu')(zt)
            if self.mu_basis is not None:
                zt = self.mu_basis.unpack_axis(zt, 1)
        zeta_io.write_slab('zeta_q_G', zt, offset=(int(q_offset), 0, int(g0)))

    def head_columns(self, sel):
        """Positions in :attr:`shell` of the stored-sphere slots ``sel (Q, j)``."""
        return shell_positions(self.shell_slots, sel)

    def materialize_1q_zeta(
        self,
        q_idx: int,
        *,
        to_host: bool = False,
        room_bytes: int | None = None,
        stage_plan=None,
    ):
        """Materialize one q row ``ζ_q(μ, G)`` at ``P(None, ('x','y'), None)`` in packed μ order.

        Streams ``ZStore`` one G-tile at a time for a single ``q_idx`` so GPU HBM
        holds only one ``(1, μ_pad, μ_pad)`` fit factor plus one G-tile, and returns:
          - ``to_host=False`` (default): ``(1, μ_pad, max_ngk)`` complex128 ``jax.Array``
            filled in-place into one preallocated constant-width buffer (zero-padded
            for ``G >= ngk_q`` so all q-points share one compiled XLA shape with zero
            2x concat peak).
          - ``to_host=True``: a host-sharded dict ``{dev: ndarray(mu_loc, ngk_q)}`` so
            peak GPU HBM stays strictly ``O(N_G^0)`` (1 fit factor + 1 G-tile).
        Works without requiring ``write_zeta_file = true``.  A solved store
        (:attr:`holds_zeta`) is copied, not solved again.
        """
        from common.collectives import device_put_process_local_cached

        st, mesh = self.store, self.mesh
        q_i = int(q_idx)
        if not (0 <= q_i < int(st.Q)):
            raise IndexError(f"ZetaG.materialize_1q_zeta: q_idx={q_i} out of range [0, {st.Q})")
        if self.holds_zeta:
            if not to_host:
                return self.read_1q(q_i)
            n_loc = int(st.mu_pad) // _mesh_size(mesh)
            bufs = {dev.id: np.empty((n_loc, int(self.ngk_per_q[q_i])), np.complex128)
                    for dev in mesh.local_devices}
            st.rows_fetch(q_i)(0, n_loc, bufs)()
            return {dev: bufs[dev.id] for dev in mesh.local_devices}
        if self.L_q is None:
            raise ValueError("ZetaG.materialize_1q_zeta: fit factor was already retired")
        self.L_q = _complex_factor(self.L_q)
        if self.solver_kind not in _FACE_KINDS:
            raise NotImplementedError(
                f"ZetaG.materialize_1q_zeta requires a face fit factor; got {self.solver_kind!r}"
            )

        ngk_q = int(self.ngk_per_q[q_i])
        max_ngk = int(np.max(self.ngk_per_q)) if len(self.ngk_per_q) else ngk_q
        mu_pad = int(st.mu_pad)
        g_tile = int(st.g_tile)
        n_tiles = max(1, (ngk_q + g_tile - 1) // g_tile)
        direct_face = getattr(st, '_read_layout', 'q') == 'face'
        inverse = self.solver_kind == 'inverse'
        face_sh = NamedSharding(mesh, P(None, 'x', 'y'))
        mush_sh = NamedSharding(mesh, P(None, _XY, None))
        rep_sh = NamedSharding(mesh, P())
        to_face = None if direct_face else _to_mu_owner(mesh, 1, 'xy')
        square = int(mesh.shape['x']) == int(mesh.shape['y'])
        room_hint = int(stage_plan.entry_room_bytes) if stage_plan is not None else room_bytes

        # Cached jitted 1-q tile apply -> P(None, ('x', 'y'), None).
        t_key = ('hl_1q_zeta_tile', _mesh_id(mesh), g_tile, bool(inverse), bool(direct_face))
        tile_fn = _kernel_cache.get(t_key)
        if tile_fn is None:
            from jax import shard_map
            from distrib_la import matmul

            gemm = partial(matmul, mesh=mesh, batched_route="auto", budget_bytes=_face_room(room_hint))

            def _to_mush_local(z_loc):
                return lxkit.all_to_all(z_loc, 'y', split_axis=1, concat_axis=2, tiled=True)

            to_mush_sm = shard_map(
                _to_mush_local, mesh=mesh,
                in_specs=P(None, 'x', 'y'), out_specs=P(None, _XY, None),
                check_vma=False,
            )

            def _apply_tile(F_1q, Z_in, g0_val, ngk_val):
                Z_f = Z_in if to_face is None else to_face(Z_in)
                if inverse:
                    z_f = _f_apply(mesh, F_1q, Z_f) if square else gemm(F_1q, Z_f)
                else:
                    z_f = _b_bh(mesh, F_1q, Z_f)
                z_f = jax.lax.with_sharding_constraint(z_f, face_sh)
                z_m = jax.lax.with_sharding_constraint(to_mush_sm(z_f), mush_sh)
                g_idx = g0_val + jnp.arange(g_tile, dtype=jnp.int32)
                return jnp.where((g_idx < ngk_val)[None, None, :], z_m, jnp.zeros((), dtype=z_m.dtype))

            tile_fn = jax.jit(_apply_tile, out_shardings=mush_sh)
            _kernel_cache[t_key] = tile_fn

        from common.q_store import try_wrap_q_store
        l_store = try_wrap_q_store(self.L_q, mesh_xy=mesh)
        if l_store is not None:
            F_1q = l_store.get_device(q_i, q_i + 1, mesh_xy=mesh)
            owns_f = (not l_store.is_resident) or (F_1q is not l_store.raw)
        else:
            F_1q = self.L_q[q_i : q_i + 1]
            owns_f = False
        ngk_dev = device_put_process_local_cached(np.int32(ngk_q), rep_sh)
        out = None
        try:
            if to_host:
                ranks = max(1, int(_mesh_size(mesh)))
                mu_loc = mu_pad // ranks
                host_shards = {
                    dev: np.zeros((mu_loc, ngk_q), dtype=np.complex128)
                    for dev in mesh.local_devices
                }
                for t in range(n_tiles):
                    g0 = t * g_tile
                    g1 = min(ngk_q, g0 + g_tile)
                    width = g1 - g0
                    if width <= 0:
                        break
                    Zt = st.read_tile(t, q_idx=q_i)
                    g0_dev = device_put_process_local_cached(np.int32(g0), rep_sh)
                    part = None
                    try:
                        part = tile_fn(F_1q, Zt, g0_dev, ngk_dev)
                        _safe_delete_array(Zt)
                        del Zt
                        Zt = None
                        local_data = jax.device_get(
                            tuple(sh.data for sh in part.addressable_shards)
                        )
                        for sh, arr_h in zip(part.addressable_shards, local_data):
                            host_shards[sh.device][:, g0:g1] = np.asarray(arr_h)[0, :, :width]
                    finally:
                        if Zt is not None:
                            _safe_delete_array(Zt)
                        if part is not None:
                            _safe_delete_array(part)
                return host_shards

            # Single-buffer donated fill at constant max_ngk width across all q-points
            # (1x out + 1x tile, zero 2x concat peak, O(1) XLA compiles regardless of N_q).
            buf_ng = max_ngk
            if buf_ng == g_tile:
                Zt = st.read_tile(0, q_idx=q_i)
                g0_dev = device_put_process_local_cached(np.int32(0), rep_sh)
                try:
                    return tile_fn(F_1q, Zt, g0_dev, ngk_dev)
                finally:
                    _safe_delete_array(Zt)
                    del Zt

            if 0 < buf_ng < g_tile:
                s_key = ('hl_1q_zeta_slice', _mesh_id(mesh), buf_ng)
                slice_fn = _kernel_cache.get(s_key)
                if slice_fn is None:
                    b_i = int(buf_ng)
                    slice_fn = jax.jit(
                        lambda x: jax.lax.slice_in_dim(x, 0, b_i, axis=2),
                        in_shardings=mush_sh,
                        out_shardings=mush_sh,
                    )
                    _kernel_cache[s_key] = slice_fn
                Zt = st.read_tile(0, q_idx=q_i)
                g0_dev = device_put_process_local_cached(np.int32(0), rep_sh)
                part = None
                try:
                    part = tile_fn(F_1q, Zt, g0_dev, ngk_dev)
                    _safe_delete_array(Zt)
                    del Zt
                    Zt = None
                    return slice_fn(part)
                finally:
                    if Zt is not None:
                        _safe_delete_array(Zt)
                    if part is not None:
                        _safe_delete_array(part)

            z_key = ('hl_1q_zeta_zero', _mesh_id(mesh), mu_pad, buf_ng)
            zero_fn = _kernel_cache.get(z_key)
            if zero_fn is None:
                b_i = int(buf_ng)
                zero_fn = jax.jit(
                    lambda: jnp.zeros((1, mu_pad, b_i), dtype=jnp.complex128),
                    out_shardings=mush_sh,
                )
                _kernel_cache[z_key] = zero_fn

            out = zero_fn()
            if buf_ng == 0:
                res = out
                out = None
                return res

            # Single compiled donated update kernel for all full and tail tiles at
            # constant (buf_ng, g_tile), clamping start = min(g0, buf_ng - g_tile)
            # and preserving dst[..., start:g0] on the final partial tile.
            u_key = ('hl_1q_zeta_upd', _mesh_id(mesh), buf_ng, g_tile)
            upd_fn = _kernel_cache.get(u_key)
            if upd_fn is None:
                max_start = int(buf_ng - g_tile)
                gt_i = int(g_tile)

                def _upd_local(dst, src, g0_i):
                    start = jnp.minimum(g0_i, max_start)
                    shift = g0_i - start
                    cur = jax.lax.dynamic_slice_in_dim(dst, start, gt_i, axis=2)
                    j = jnp.arange(gt_i, dtype=jnp.int32)
                    src_idx = jnp.maximum(j - shift, 0)
                    src_shifted = jnp.take(src, src_idx, axis=2)
                    blended = jnp.where((j >= shift)[None, None, :], src_shifted, cur)
                    return jax.lax.dynamic_update_slice_in_dim(dst, blended, start, axis=2)

                sm = jax.shard_map(
                    _upd_local, mesh=mesh,
                    in_specs=(P(None, _XY, None), P(None, _XY, None), P()),
                    out_specs=P(None, _XY, None),
                    check_vma=False,
                )
                upd_fn = jax.jit(
                    sm,
                    in_shardings=(mush_sh, mush_sh, rep_sh),
                    out_shardings=mush_sh,
                    donate_argnums=(0,),
                )
                _kernel_cache[u_key] = upd_fn

            for t in range(n_tiles):
                g0 = t * g_tile
                if g0 >= ngk_q:
                    break
                Zt = st.read_tile(t, q_idx=q_i)
                g0_dev = device_put_process_local_cached(np.int32(g0), rep_sh)
                part = None
                try:
                    part = tile_fn(F_1q, Zt, g0_dev, ngk_dev)
                    _safe_delete_array(Zt)
                    del Zt
                    Zt = None
                    out = upd_fn(out, part, g0_dev)
                finally:
                    if Zt is not None:
                        _safe_delete_array(Zt)
                    if part is not None:
                        _safe_delete_array(part)
            res = out
            out = None
            return res
        except BaseException:
            if out is not None:
                _safe_delete_array(out)
            raise
        finally:
            if owns_f:
                _safe_delete_array(F_1q)
            del F_1q

    def read_1q(self, q_idx: int, take=None, *, rows: int | None = None, **solve_kw):
        """One q of ζ, whole on the device or in parts of rows to ``take`` (:func:`isdf.zstore.read_rows`).

        A store that still holds Z solves it G tile by G tile, so there the only part is the whole.
        """
        if self.holds_zeta:
            return read_rows(self.mesh, self.store.mu_pad, int(np.max(self.ngk_per_q)),
                             self.store.rows_fetch(int(q_idx)), take, rows=rows)
        zeta = self.materialize_1q_zeta(int(q_idx), **solve_kw)
        return zeta if take is None else take(zeta, 0)

    def release_fit_factor(self, *, delete: bool = False):
        """Retire this owner's factor after its last contraction, retaining head columns.

        The consuming driver calls this only after all G tiles and requested
        writes have completed.  With default ``delete=False``, device arrays
        are NOT deleted so other owners' external references remain valid;
        pass ``delete=True`` only when ownership was explicitly transferred
        (e.g. ``contract_v(..., consume_fit_factor=True)``).  ``QHostSpill`` /
        ``QDiskSpill`` handles owned by ``ZetaG`` are always released.
        """
        from common.q_store import release_non_resident
        lq, piv = self.L_q, self.lu_piv
        self.L_q = self.lu_piv = None
        if not release_non_resident(lq, mesh_xy=getattr(self, "mesh", None)) and delete:
            _safe_delete_array(lq)
        if delete and piv is not None:
            _safe_delete_array(piv)

    def close(self, *, error: BaseException | None = None):
        """Complete the file that is on its way (not with ``error``) and release everything."""
        try:
            self.finish_file(error=error)
        finally:
            if self.holds_zeta and self.store.host_bytes():
                from common.gpu_utils import record_host_hold
                record_host_hold("zeta", 0.0)
            self.store.close(**({} if error is None else dict(collective=False, suppress_error=True)))
            self.release_fit_factor()
            self.shell = None


def _logical_solve(solver_kind: str, n_log: int):
    """ζ_q = C_q⁻¹ Z_q at the logical μ extent for q-owner LU channels."""
    from isdf.core import _lu_apply_logical_solver
    if solver_kind != 'lu':
        raise ValueError(f"the q-owner ζ kernels run the current channels' LU; the charge "
                         f"channel's {solver_kind!r} runs on the face (ZetaG._contract_v_face)")
    lu_apply = _lu_apply_logical_solver(int(n_log))
    return lambda F, Z: lu_apply(F[0], F[1], Z)


def _factor_specs(solver_kind: str):
    """In-specs of the factor operand: whole q tiles on their owners."""
    tile = P(_XY, None, None)
    return (tile, P(_XY, None)) if solver_kind == 'lu' else tile


#: Accumulator layout: q-local blocks on their owners.
_ACC_SPEC = P(_XY, None, None)

#: Factor kinds whose ζ is formed on the face: the charge channel's B (ζ = B(BᴴZ)) and a
#: current channel's mesh inverse (ζ = C⁻¹Z, isdf.core.transverse_factor_layout); 'solved': the
#: store holds ζ, there is no factor left (ZetaG.holds_zeta).
_FACE_KINDS = ('rank_truncate', 'inverse', 'solved')


def _face_coulomb_gram(mesh, left, weights, right, acc=None, *, budget_bytes=None):
    """``acc + conj(left) diag(weights) right.T`` through the bounded face GEMM owner.

    With ``acc`` (the V accumulator, donated by the caller's program) the GEMM adds
    into it (``C = acc, beta = 1``), so no (Q, mu, mu) product is formed beside V.
    Forming the product and adding it afterwards held a second face-sized block per
    G tile: on the 192-atom MoS2 cell (39,680 centroids, 5 q, 16 A100) that step's
    temporary was 16.7 GB per card and the V(q) accumulation ran out of memory.
    """
    from distrib_la import matmul
    a = jnp.conj(left) * weights[:, None, :]
    if acc is None:
        return matmul(a, right, transb="T", mesh=mesh, batched_route="auto",
                      budget_bytes=budget_bytes)
    # Keep face-resident V stationary on square meshes (never batch_reshard whole V).
    eff_budget = None if int(mesh.shape['x']) == int(mesh.shape['y']) else budget_bytes
    return matmul(a, right, acc, beta=1.0, transb="T", mesh=mesh, batched_route="auto",
                  budget_bytes=eff_budget)


def _is_real_array(a) -> bool:
    return isinstance(a, jax.Array) and not jnp.iscomplexobj(a)


def _complex_factor(L_q):
    """A real factor in complex128, for the routes without real arithmetic; any other as it is."""
    return _as_complex_program(None)(L_q) if _is_real_array(L_q) else L_q


@lru_cache(maxsize=8)
def _as_complex_program(mesh):
    out = {} if mesh is None else dict(out_shardings=NamedSharding(mesh, P(None, 'x', 'y')))
    return jax.jit(lambda a: a.astype(jnp.complex128), **out)


def _v_carry(mesh, Q, mu, *, real: bool):
    """The V accumulator on the face, float64 for real sums (:meth:`ZetaG._sums_real`)."""
    return jax.ShapeDtypeStruct((Q, mu, mu), jnp.float64 if real else jnp.complex128,
                                sharding=NamedSharding(mesh, P(None, 'x', 'y')))


def _face_room(room_hint: int | None = None) -> int:
    """Quantize multi-GiB room budgets in 1/8-octave steps (>=87.5% HBM retained)."""
    from common.gpu_utils import shared_device_room
    from lxkit import memory
    raw = int(shared_device_room("isdf zeta face apply") if room_hint is None else room_hint)
    if raw < (256 << 20):
        return raw
    return memory.room_cap_bytes(
        1.0, floor=256 << 20, ceil=1 << 50, room_bytes=raw, sub_octave=8,
    )


def _active_g_tiles(v_np, keep, g_tile: int, n_Gt: int, *, need_zt: bool) -> list[int]:
    """Return G-tile indices that contribute to ``V``, ``S`` (``keep``), or ``zeta_q_G``."""
    n_t = int(n_Gt)
    if need_zt or v_np is None:
        return list(range(n_t))
    gt = int(g_tile)
    v_arr = np.asarray(v_np)
    k_arr = np.asarray(keep, dtype=np.int32)
    active: list[int] = []
    for t in range(n_t):
        g0 = t * gt
        g1 = g0 + gt
        v_sl = v_arr[:, g0:min(g1, v_arr.shape[1])]
        has_v = bool(v_sl.size and np.any(v_sl))
        has_k = bool(k_arr.size and np.any((k_arr >= g0) & (k_arr < g1)))
        if has_v or has_k:
            active.append(t)
    return active


def _gather_shell_from_face(mesh, zeta, sl, g0, g_t: int):
    """Zero-allocation O(mu/p * n_keep) masked gather from face-sharded ``zeta`` ``(Q, mu, g_t)``.

    Bit-for-bit equivalent to ``einsum('qmg,qgs->qms', zeta, sl[:, None, :] == g_idx[None, :, None])``
    without materializing the dense ``(Q, g_t, n_keep)`` indicator tensor.
    """
    mush = NamedSharding(mesh, P(None, _XY, None))
    n_keep = int(sl.shape[1])
    if n_keep == 0:
        return jax.lax.with_sharding_constraint(
            jnp.zeros((zeta.shape[0], zeta.shape[1], 0), dtype=zeta.dtype), mush
        )
    py = int(mesh.shape['y'])
    if int(g_t) % py == 0:
        key = ('_gather_shell_from_face', id(mesh), py)
        entry = _kernel_cache.get(key)
        if entry is None:
            def _local_gather(z_loc, sl_loc, g0_loc):
                g_loc = z_loc.shape[-1]
                y_id = jax.lax.axis_index('y')
                g_start = g0_loc + y_id * g_loc
                in_loc = (sl_loc >= g_start) & (sl_loc < g_start + g_loc)       # (Q, n_keep)
                loc = jnp.clip(sl_loc - g_start, 0, g_loc - 1)                  # (Q, n_keep)
                gathered = jnp.take_along_axis(z_loc, loc[:, None, :], axis=2)  # (Q, mu/px, n_keep)
                gathered = jnp.where(in_loc[:, None, :], gathered, jnp.zeros((), z_loc.dtype))
                if py == 1:
                    return gathered
                return ordered_psum_scatter(gathered, 'y', scatter_dimension=1, tiled=True)

            sm = shard_map(
                _local_gather,
                mesh=mesh,
                in_specs=(P(None, 'x', 'y'), P(), P()),
                out_specs=P(None, _XY, None),
                check_vma=False,
            )
            fn = jax.jit(sm, out_shardings=mush)
            entry = (sm, fn)
            _kernel_cache[key] = entry
        sm, fn = entry
        if isinstance(zeta, jax.core.Tracer):
            return sm(zeta, sl, g0)
        return fn(zeta, sl, g0)
    in_tile = (sl >= g0) & (sl < g0 + g_t)
    loc = jnp.clip(sl - g0, 0, g_t - 1)
    gathered = jnp.take_along_axis(zeta, loc[:, None, :], axis=2)
    gathered = jnp.where(in_tile[:, None, :], gathered, jnp.zeros((), zeta.dtype))
    return jax.lax.with_sharding_constraint(gathered, mush)


def _face_acc_body(mesh, g_tile, with_v, zeta, v, ngk, sl, t, V, S, *,
                   need_zt: bool = True, room: int | None = None):
    """Mask ζ by ngk, accumulate V = conj(ζ) v ζᵀ on the face and shell on μ owners."""
    face = NamedSharding(mesh, P(None, 'x', 'y'))
    mush = NamedSharding(mesh, P(None, _XY, None))
    g_t = int(zeta.shape[-1])
    g0 = t * g_tile
    g_idx = g0 + jnp.arange(g_t, dtype=jnp.int32)
    mask = g_idx[None, :] < ngk[:, None]
    zeta = jnp.where(mask[:, None, :], zeta, 0)
    if with_v:
        vt = jnp.where(mask, jnp.take(v, jnp.clip(g_idx, 0, v.shape[-1] - 1), axis=1), 0)
        real = not jnp.iscomplexobj(V)                       # ZetaG._sums_real
        left, vt = (zeta.real + zeta.imag, vt.real) if real else (zeta, vt)
        V = jax.lax.with_sharding_constraint(
            _face_coulomb_gram(mesh, left, vt, left, acc=V, budget_bytes=room), face)
    S = jax.lax.with_sharding_constraint(
        S + _gather_shell_from_face(mesh, zeta, sl, g0, g_t), mush)
    return (V, S, jax.lax.with_sharding_constraint(zeta, mush)) if need_zt else (V, S)


def _b_bh(mesh, B, Z):
    """``B (B^H Z)`` on the face with ``B`` stationary: only the thin (mu, g) operands move.

    ``B`` and ``Z`` at ``P(None, 'x', 'y')``; rank (x, y) holds ``B[m in x, n in y]`` and
    ``Z[k in x, g in y]``.  With ``Y = Z^H B`` (so ``B^H Z = Y^H``):

    1. all-gather Z over 'y' (every g of the rank's k block);
    2. ``Y[:, n in y] = sum over x of conj(Z[k in x, :])^T B[k in x, n in y]`` (local GEMM, psum 'x');
    3. ``zeta[m in x, :] = sum over y of B[m in x, n in y] conj(Y[:, n in y])^T`` (local GEMM),
       reduce-scattered over 'y' onto the g face.

    The panel GEMMs this replaces sliced B inside their K loop, so XLA re-laid B's whole
    (Q, mu/p, mu/p) block once per GEMM in every G-tile step (and moved it across the grid
    diagonal for B^H): on the 192-atom MoS2 cell (39,680 centroids, 5 q, 4x4 A100) those
    copies set the step's 16.7 GB temporary.  Here the largest buffer per rank is
    (Q, mu/p, g); flops are unchanged; the moved bytes are two thin collectives per tile.

    A real ``B`` (:func:`isdf.core._real_c_q`) multiplies the parts of Z as real columns: half
    the flops of the complex products.
    """
    key = ('b_bh_jit', _mesh_id(mesh))
    fn = _kernel_cache.get(key)
    if fn is None:
        from distrib_la import cuda_lhs_jit
        from jax import shard_map

        def local(b, z):
            zx = jax.lax.all_gather(jnp.moveaxis(z, 2, 0), 'y', axis=0, tiled=True)  # (g, Q, mu/p)
            if not jnp.iscomplexobj(b):
                g = int(zx.shape[0])
                parts = jnp.concatenate([zx.real, zx.imag], axis=0)                  # (2g, Q, mu/p)
                y = ordered_psum(jnp.einsum('gqk,qkn->qgn', parts, b), 'x')          # (Q, 2g, mu/p)
                parts = jnp.einsum('qmn,qgn->qmg', b, y)                             # (Q, mu/p, 2g)
                out = jax.lax.complex(parts[:, :, :g], parts[:, :, g:])
                return ordered_psum_scatter(out, 'y', scatter_dimension=2, tiled=True)
            y = jnp.einsum('gqk,qkn->qgn', jnp.conj(zx), b)                          # (Q, g, mu/p)
            y = ordered_psum(y, 'x')
            out = jnp.einsum('qmn,qgn->qmg', b, jnp.conj(y))                         # (Q, mu/p, g)
            return ordered_psum_scatter(out, 'y', scatter_dimension=2, tiled=True)

        face = P(None, 'x', 'y')
        sm = shard_map(local, mesh=mesh, in_specs=(face, face), out_specs=face,
                       check_vma=False)
        fn = cuda_lhs_jit(mesh, sm, out_shardings=NamedSharding(mesh, face))
        _kernel_cache[key] = fn
    return fn(B, Z)


def _f_apply(mesh, F, Z):
    """``F Z`` on the face with ``F`` stationary: only the thin (mu, g) operand moves."""
    key = ('f_apply_jit', _mesh_id(mesh))
    entry = _kernel_cache.get(key)
    if entry is None:
        from common.collectives import to_transpose_partner
        from distrib_la import cuda_lhs_jit
        p = int(mesh.shape['x'])

        def local(f, z):
            zx = jax.lax.all_gather(jnp.moveaxis(z, 2, 0), 'y', axis=0, tiled=True)  # (g, Q, mu/p)
            zy = to_transpose_partner(zx, p)                                         # (g, Q, mu/p), k in y
            out = jnp.einsum('qmk,gqk->qmg', f, zy)                                  # (Q, mu/p, g)
            return ordered_psum_scatter(out, 'y', scatter_dimension=2, tiled=True)

        face = P(None, 'x', 'y')
        sm = shard_map(local, mesh=mesh, in_specs=(face, face), out_specs=face,
                       check_vma=False)
        fn = cuda_lhs_jit(mesh, sm, out_shardings=NamedSharding(mesh, face))
        entry = (sm, fn)
        _kernel_cache[key] = entry
    sm, fn = entry
    if isinstance(F, jax.core.Tracer) or isinstance(Z, jax.core.Tracer):
        return sm(F, Z)
    return fn(F, Z)


def _face_kernels(mesh, Q, g_tile, with_v, inverse=False, *, room_hint: int | None = None):
    """Face-channel per-tile ``(to_face, apply, acc)`` programs."""
    room = _face_room(room_hint)
    key = ('face', _mesh_id(mesh), int(Q), int(g_tile), bool(with_v), room, bool(inverse))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    face = NamedSharding(mesh, P(None, 'x', 'y'))
    to_face = _to_mu_owner(mesh, Q, 'xy')
    from distrib_la import cuda_lhs_jit, matmul
    square = int(mesh.shape['x']) == int(mesh.shape['y'])
    gemm = partial(matmul, mesh=mesh, batched_route="auto", budget_bytes=room)
    inv_apply = (lambda F, Z: _f_apply(mesh, F, Z)) if square else (lambda F, Z: gemm(F, Z))
    apply = cuda_lhs_jit(mesh, inv_apply if inverse else
                         (lambda B, Z: _b_bh(mesh, B, Z)), out_shardings=face)
    acc = cuda_lhs_jit(
        mesh, lambda zeta, v, ngk, sl, t, V, S: _face_acc_body(
            mesh, g_tile, with_v, zeta, v, ngk, sl, t, V, S, need_zt=True, room=room),
        donate_argnums=(5, 6))
    fn = (to_face, apply, acc)
    _kernel_cache[key] = fn
    return fn


def _face_step_kernel(mesh, Q, g_tile, with_v, *, inverse=False, solved=False,
                      direct_face=False, need_zt=False, room_hint: int | None = None):
    """Fused single-program face finalize step: optional ``to_face`` + ``apply`` + ``acc``.

    ``solved``: the tile is ζ already and the factor operand is None.
    """
    from distrib_la import cuda_lhs_jit, matmul
    room = _face_room(room_hint)
    key = ('face_step', _mesh_id(mesh), int(Q), int(g_tile), bool(with_v),
           room, bool(inverse), bool(direct_face), bool(need_zt), bool(solved))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    face = NamedSharding(mesh, P(None, 'x', 'y'))
    mush = NamedSharding(mesh, P(None, _XY, None))
    to_face = None if direct_face else _to_mu_owner(mesh, Q, 'xy')
    square = int(mesh.shape['x']) == int(mesh.shape['y'])
    gemm = partial(matmul, mesh=mesh, batched_route="auto", budget_bytes=room)
    n_q = int(Q)

    def _one_q(F_q, Z_q, v_q, ngk_q, sl_q, t, V_q, S_q):
        if solved:
            zeta_q = Z_q
        elif inverse:
            zeta_q = _f_apply(mesh, F_q, Z_q) if square else gemm(F_q, Z_q)
        else:
            zeta_q = _b_bh(mesh, F_q, Z_q)
        zeta_q = jax.lax.with_sharding_constraint(zeta_q, face)
        return _face_acc_body(
            mesh, g_tile, with_v, zeta_q, v_q, ngk_q, sl_q, t, V_q, S_q,
            need_zt=need_zt, room=room)

    def step(F, Z_in, v, ngk, sl, t, V, S):
        Z_face = Z_in if to_face is None else to_face(Z_in)
        if n_q <= 1:
            return _one_q(F, Z_face, v, ngk, sl, t, V, S)

        def scan_body(carry, q):
            V_c, S_c = carry
            F_q = None if solved else jax.lax.dynamic_slice_in_dim(F, q, 1, axis=0)
            Z_q = jax.lax.dynamic_slice_in_dim(Z_face, q, 1, axis=0)
            v_q = jax.lax.dynamic_slice_in_dim(v, q, 1, axis=0) if with_v else None
            ngk_q = jax.lax.dynamic_slice_in_dim(ngk, q, 1, axis=0)
            sl_q = jax.lax.dynamic_slice_in_dim(sl, q, 1, axis=0)
            V_q = jax.lax.dynamic_slice_in_dim(V_c, q, 1, axis=0) if with_v else None
            S_q = jax.lax.dynamic_slice_in_dim(S_c, q, 1, axis=0)
            res_q = _one_q(F_q, Z_q, v_q, ngk_q, sl_q, t, V_q, S_q)
            if need_zt:
                V_q_new, S_q_new, zt_q = res_q
                zt_out = zt_q[0]
            else:
                V_q_new, S_q_new = res_q
                zt_out = None
            if with_v:
                V_c = jax.lax.with_sharding_constraint(
                    jax.lax.dynamic_update_slice_in_dim(V_c, V_q_new, q, axis=0), face)
            S_c = jax.lax.with_sharding_constraint(
                jax.lax.dynamic_update_slice_in_dim(S_c, S_q_new, q, axis=0), mush)
            return (V_c, S_c), zt_out

        (V_out, S_out), zt_stack = jax.lax.scan(
            scan_body, (V, S), jnp.arange(n_q, dtype=jnp.int32), unroll=1)
        if need_zt:
            return V_out, S_out, jax.lax.with_sharding_constraint(zt_stack, mush)
        return V_out, S_out

    fn = cuda_lhs_jit(mesh, step, donate_argnums=(6, 7))
    _kernel_cache[key] = fn
    return fn


def _face_step_2gemm_kernel(mesh, Q, g_tile, *, direct_face=False):
    """Exact algebraic 2-GEMM face step for ``write_zeta_file=False`` (square mesh).

    For ``ζ = B (B^H Z)`` with ``Y = Z^H B`` (so ``W = B^H Z = conj(Y)^T``):

    1. ``y = ordered_psum(conj(all_gather(z, 'y'))^T @ b, 'x')`` (GEMM 1, local)
    2. Mask ``y`` to ``g < ngk``, accumulate shell columns ``W_shell += conj(y) @ hit``
    3. ``y_x = to_transpose_partner(y, p)`` (thin ``ppermute``)
    4. ``M += conj(y_x * v_t) @ y`` (GEMM 2, 100% local, zero collectives!)

    After all tiles finish, ONE final ``V = conj(B @ M @ B^H)`` and
    ``S = B @ W_shell`` recovers ``V = Σ_G conj(ζ) v_G ζ^T`` and ``S`` to
    machine precision (< 1e-13) for arbitrary complex non-Hermitian ``B``, ``Z``, ``v``.
    """
    from common.collectives import to_transpose_partner
    from distrib_la import cuda_lhs_jit

    key = ('face_step_2gemm', _mesh_id(mesh), int(Q), int(g_tile), bool(direct_face))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    p = int(mesh.shape['x'])
    if p != int(mesh.shape['y']):
        raise ValueError("_face_step_2gemm_kernel requires a square mesh")
    face = NamedSharding(mesh, P(None, 'x', 'y'))
    ws_sh = NamedSharding(mesh, P(None, 'y', None))
    to_face = None if direct_face else _to_mu_owner(mesh, Q, 'xy')
    n_q = int(Q)
    g_t = int(g_tile)

    def _one_q_local(b, z, v_q, ngk_q, sl_q, t, m_acc, ws_acc):
        zx = jax.lax.all_gather(jnp.moveaxis(z, 2, 0), 'y', axis=0, tiled=True)  # (g_t, 1, mu/p)
        y = jnp.einsum('gqk,qkn->qgn', jnp.conj(zx), b)                          # (1, g_t, mu/p)
        y = ordered_psum(y, 'x')                                            # (1, g_t, mu/p), n in 'y'
        g0 = t * g_t
        g_idx = g0 + jnp.arange(g_t, dtype=jnp.int32)                       # (g_t,)
        mask = g_idx[None, :] < ngk_q[:, None]                              # (1, g_t)
        y = jnp.where(mask[:, :, None], y, jnp.zeros((), y.dtype))
        vt = jnp.where(
            mask,
            jnp.take(v_q, jnp.clip(g_idx, 0, v_q.shape[-1] - 1), axis=1),
            jnp.zeros((), v_q.dtype),
        )                                                                   # (1, g_t)
        in_tile = (sl_q >= g0) & (sl_q < g0 + g_t)                          # (1, n_keep)
        loc = jnp.clip(sl_q - g0, 0, g_t - 1)                               # (1, n_keep)
        gathered = jnp.take_along_axis(jnp.conj(y), loc[:, :, None], axis=1)  # (1, n_keep, mu/p)
        gathered = jnp.where(in_tile[:, :, None], gathered, jnp.zeros((), y.dtype))
        ws_new = ws_acc + jnp.swapaxes(gathered, 1, 2)                      # (1, mu/p, n_keep)
        y_x = to_transpose_partner(y, p)                                    # (1, g_t, mu/p), n in 'x'
        lhs = jnp.conj(y_x * vt[:, :, None])                                # (1, g_t, mu/p)
        m_new = m_acc + jnp.einsum('qgn,qgm->qnm', lhs, y)                  # (1, mu/p, mu/p)
        return m_new, ws_new

    _one_q_sm = shard_map(
        _one_q_local,
        mesh=mesh,
        in_specs=(P(None, 'x', 'y'), P(None, 'x', 'y'), P(), P(), P(), P(),
                  P(None, 'x', 'y'), P(None, 'y', None)),
        out_specs=(P(None, 'x', 'y'), P(None, 'y', None)),
        check_vma=False,
    )

    def step(B, Z_in, v, ngk, sl, t, M, W_shell):
        Z_face = Z_in if to_face is None else to_face(Z_in)
        if n_q <= 1:
            return _one_q_sm(B, Z_face, v, ngk, sl, t, M, W_shell)

        def scan_body(carry, q):
            M_c, W_c = carry
            B_q = jax.lax.dynamic_slice_in_dim(B, q, 1, axis=0)
            Z_q = jax.lax.dynamic_slice_in_dim(Z_face, q, 1, axis=0)
            v_q = jax.lax.dynamic_slice_in_dim(v, q, 1, axis=0)
            ngk_q = jax.lax.dynamic_slice_in_dim(ngk, q, 1, axis=0)
            sl_q = jax.lax.dynamic_slice_in_dim(sl, q, 1, axis=0)
            M_q = jax.lax.dynamic_slice_in_dim(M_c, q, 1, axis=0)
            W_q = jax.lax.dynamic_slice_in_dim(W_c, q, 1, axis=0)
            M_q_new, W_q_new = _one_q_sm(B_q, Z_q, v_q, ngk_q, sl_q, t, M_q, W_q)
            M_c = jax.lax.with_sharding_constraint(
                jax.lax.dynamic_update_slice_in_dim(M_c, M_q_new, q, axis=0), face)
            W_c = jax.lax.with_sharding_constraint(
                jax.lax.dynamic_update_slice_in_dim(W_c, W_q_new, q, axis=0), ws_sh)
            return (M_c, W_c), None

        (M_out, W_out), _ = jax.lax.scan(
            scan_body, (M, W_shell), jnp.arange(n_q, dtype=jnp.int32), unroll=1)
        return M_out, W_out

    fn = cuda_lhs_jit(mesh, step, donate_argnums=(6, 7))
    _kernel_cache[key] = fn
    return fn


def _face_2gemm_finish_shell_kernel(mesh):
    """Form ``S = B @ W_shell`` at ``P(None, ('x', 'y'), None)`` from ``W_shell`` at ``P(None, 'y', None)``."""
    key = ('face_2gemm_finish_shell', _mesh_id(mesh))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    py = int(mesh.shape['y'])

    def _local(b, ws):
        s_loc = jnp.einsum('qmn,qns->qms', b, ws)                           # (Q, mu/px, n_keep)
        if py == 1:
            return s_loc
        return ordered_psum_scatter(s_loc, 'y', scatter_dimension=1, tiled=True)

    sm = shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, 'x', 'y'), P(None, 'y', None)),
        out_specs=P(None, _XY, None),
        check_vma=False,
    )
    fn = jax.jit(sm, out_shardings=NamedSharding(mesh, P(None, _XY, None)))
    _kernel_cache[key] = fn
    return fn


def _face_2gemm_conj_transpose_kernel(mesh):
    """Exact square-mesh ``B^H`` on ``P(None, 'x', 'y')`` via diagonal ``to_transpose_partner``."""
    from common.collectives import to_transpose_partner

    key = ('face_2gemm_conj_transpose', _mesh_id(mesh))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    px = int(mesh.shape['x'])

    def _local(b):
        return to_transpose_partner(jnp.conj(jnp.swapaxes(b, 1, 2)), px)

    sm = shard_map(
        _local,
        mesh=mesh,
        in_specs=(P(None, 'x', 'y'),),
        out_specs=P(None, 'x', 'y'),
        check_vma=False,
    )
    fn = jax.jit(sm, out_shardings=NamedSharding(mesh, P(None, 'x', 'y')))
    _kernel_cache[key] = fn
    return fn


def _face_2gemm_step1_bm_kernel(mesh):
    """Step 1 of 2-GEMM finalize: ``T = B @ M`` at ``P(None, 'x', 'y')`` (strictly ``<= 3*M + panels``)."""
    from distrib_la import cuda_lhs_jit, matmul

    key = ('face_2gemm_step1_bm', _mesh_id(mesh))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    face = NamedSharding(mesh, P(None, 'x', 'y'))

    def _fn(B, M):
        return matmul(B, M, mesh=mesh, transa='N', transb='N',
                      batched_route='auto', budget_bytes=None)

    fn = cuda_lhs_jit(mesh, _fn, out_shardings=face)
    _kernel_cache[key] = fn
    return fn


def _face_2gemm_step2_t_bh_conj_kernel(mesh):
    """Step 2 of 2-GEMM finalize: ``V = conj(T @ B_h)`` at ``P(None, 'x', 'y')`` (strictly ``<= 3*M + panels``)."""
    from distrib_la import cuda_lhs_jit, matmul

    key = ('face_2gemm_step2_t_bh_conj', _mesh_id(mesh))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    face = NamedSharding(mesh, P(None, 'x', 'y'))

    def _fn(T, B_h):
        return jnp.conj(matmul(T, B_h, mesh=mesh, transa='N', transb='N',
                               batched_route='auto', budget_bytes=None))

    fn = cuda_lhs_jit(mesh, _fn, out_shardings=face)
    _kernel_cache[key] = fn
    return fn


def _face_2gemm_finish_v_multiq_kernel(mesh, Q):
    """In-place per-q ``lax.scan`` finalizing ``V[q] = conj(B[q] @ M[q] @ B[q]^H)`` (O(1*M) temp)."""
    from common.collectives import to_transpose_partner
    from distrib_la import cuda_lhs_jit, matmul

    key = ('face_2gemm_finish_v_multiq', _mesh_id(mesh), int(Q))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit
    px = int(mesh.shape['x'])
    face = NamedSharding(mesh, P(None, 'x', 'y'))
    n_q = int(Q)
    conj_t_sm = shard_map(
        lambda b: to_transpose_partner(jnp.conj(jnp.swapaxes(b, 1, 2)), px),
        mesh=mesh,
        in_specs=(P(None, 'x', 'y'),),
        out_specs=P(None, 'x', 'y'),
        check_vma=False,
    )

    def _finish(B, M):
        def scan_body(M_carry, q):
            B_q = jax.lax.dynamic_slice_in_dim(B, q, 1, axis=0)
            M_q = jax.lax.dynamic_slice_in_dim(M_carry, q, 1, axis=0)
            T_q = matmul(B_q, M_q, mesh=mesh, transa='N', transb='N',
                         batched_route='auto', budget_bytes=None)
            B_h = conj_t_sm(B_q)
            V_q = jnp.conj(matmul(T_q, B_h, mesh=mesh, transa='N', transb='N',
                                  batched_route='auto', budget_bytes=None))
            M_carry = jax.lax.with_sharding_constraint(
                jax.lax.dynamic_update_slice_in_dim(M_carry, V_q, q, axis=0), face)
            return M_carry, None

        V_out, _ = jax.lax.scan(
            scan_body, M, jnp.arange(n_q, dtype=jnp.int32), unroll=1)
        return V_out

    fn = cuda_lhs_jit(mesh, _finish, donate_argnums=(1,), out_shardings=face)
    _kernel_cache[key] = fn
    return fn


def _vq_per_q_gpu_stats_kernel(mesh):
    """Exact per-q ``(Q, 6)`` = ``[n_bad, n_nan, max_abs_fin, max_abs_raw, max_2abs_imag, max_abs_real_fin]``."""
    key = ('vq_per_q_gpu_stats', _mesh_id(mesh))
    hit = _kernel_cache.get(key)
    if hit is not None:
        return hit

    def _local(v):
        if jnp.iscomplexobj(v):
            re, im = jnp.real(v), jnp.imag(v)
            fin = jnp.isfinite(re) & jnp.isfinite(im)
            nan = jnp.isnan(re) | jnp.isnan(im)
            fin_re = jnp.isfinite(re)
            abs_v = jnp.abs(v)
            mag_fin = jnp.where(fin, abs_v, 0.0)
            mag_re_fin = jnp.where(fin_re, jnp.abs(re), 0.0)
            anti = jnp.max(2.0 * jnp.abs(im), axis=(1, 2)).astype(jnp.float64)
        else:
            fin = jnp.isfinite(v)
            nan = jnp.isnan(v)
            abs_v = jnp.abs(v)
            mag_fin = jnp.where(fin, abs_v, 0.0)
            mag_re_fin = mag_fin
            anti = jnp.zeros((v.shape[0],), dtype=jnp.float64)
        counts = jax.lax.psum(  # exact-reduce: exact integer finite/NaN counts per q
            jnp.stack((
                jnp.sum(~fin, axis=(1, 2)).astype(jnp.int64),
                jnp.sum(nan, axis=(1, 2)).astype(jnp.int64),
            ), axis=1),
            _XY,
        ).astype(jnp.float64)
        maxima = jax.lax.pmax(
            jnp.stack((
                jnp.max(mag_fin, axis=(1, 2)).astype(jnp.float64),
                jnp.max(abs_v, axis=(1, 2)).astype(jnp.float64),
                anti,
                jnp.max(mag_re_fin, axis=(1, 2)).astype(jnp.float64),
            ), axis=1),
            _XY,
        )
        return jnp.concatenate((counts, maxima), axis=1)

    fn = jax.jit(shard_map(
        _local,
        mesh=mesh,
        in_specs=P(None, 'x', 'y'),
        out_specs=P(),
        check_vma=False,
    ))
    _kernel_cache[key] = fn
    return fn


def _attach_vq_gpu_stats(v_host, stats_q6: np.ndarray) -> None:
    """Attach precomputed per-q GPU norm/finite/imag stats onto a ``QHostSpill``."""
    arr = np.asarray(stats_q6, dtype=np.float64)
    if arr.ndim != 2 or arr.shape != (int(v_host.shape[0]), 6):
        return
    v_host._vq_gpu_stats = {
        "shape": tuple(int(s) for s in v_host.shape),
        "n_bad": np.ascontiguousarray(arr[:, 0], dtype=np.float64),
        "n_nan": np.ascontiguousarray(arr[:, 1], dtype=np.float64),
        "max_abs_fin": np.ascontiguousarray(arr[:, 2], dtype=np.float64),
        "max_abs_raw": np.ascontiguousarray(arr[:, 3], dtype=np.float64),
        "max_2abs_imag": np.ascontiguousarray(arr[:, 4], dtype=np.float64),
        "max_abs_real_fin": np.ascontiguousarray(arr[:, 5], dtype=np.float64),
    }


def contract_v_group(zetas, pairs, v_tables, *, keep, print_fn=None,
                     room_bytes: int | None = None, stage_plan=None):
    """Several V tiles over several ζ's in ONE pass over the G tiles."""
    t0 = time.perf_counter()
    z0 = zetas[0]
    st0 = z0.store
    for z in zetas[1:]:
        st = z.store
        if (st.Q, st.mu_pad, st.g_tile, st.n_Gt) != (st0.Q, st0.mu_pad, st0.g_tile, st0.n_Gt) \
                or z.mu_basis is not z0.mu_basis:
            raise ValueError(
                "contract_v_group: every ζ must share one store geometry "
                "and centroid basis (one fit's channels).")
    keep = np.asarray(keep, dtype=np.int32)
    if keep.ndim != 2 or keep.shape[0] != st0.Q:
        raise ValueError(
            f"contract_v_group: keep must be (Q={st0.Q}, n) slots; got {keep.shape}.")
    return _contract_v_group_face(
        zetas, pairs, v_tables, keep, t0,
        room_bytes=room_bytes, stage_plan=stage_plan,
    )


def _q_lu_former(mesh, n_log, g_tile, Q_pad):
    """q-owner LU back-solve returning the ngk-masked rectangular ζ tile."""
    key = ('q_lu_form', _mesh_id(mesh), int(n_log), int(g_tile), int(Q_pad))
    if key not in _kernel_cache:
        one = _logical_solve('lu', n_log)
        z_spec = P(_XY, None, None)

        @partial(shard_map, mesh=mesh,
                 in_specs=(_factor_specs('lu'), z_spec, P(_XY), P()),
                 out_specs=z_spec, check_vma=False)
        def form(F, Z, ngk, t):
            g_idx = t * g_tile + jnp.arange(Z.shape[-1], dtype=jnp.int32)
            mask = g_idx[None, :] < ngk[:, None]
            return jnp.where(mask[:, None, :], jax.vmap(one)(F, Z), 0)

        _kernel_cache[key] = jax.jit(form)
    return _kernel_cache[key]


def _contract_v_group_face(zetas, pairs, v_tables, keep, t0, *,
                           room_bytes: int | None = None, stage_plan=None):
    """Every grouped V and shell stays on faces, independently of factor layout.

    LU retains its original q-owner solve and exchanges only the rectangular ζ
    tile. Face factors keep their face solve. This also admits mixed families
    selected independently while earlier factors remain resident.
    """
    z0, st0 = zetas[0], zetas[0].store
    mesh, Q, mu = z0.mesh, st0.Q, int(st0.mu_pad)
    pairs = tuple((int(a), int(b)) for a, b in pairs)
    from common.collectives import device_put_process_local, device_put_process_local_cached
    from common.stage_plan import resolve_room
    group_room, _ = resolve_room(
        "isdf zeta face apply", mesh_xy=mesh, stage_plan=stage_plan, room_bytes=room_bytes, shared=True,
    )
    room_q = _face_room(group_room)
    rep = NamedSharding(mesh, P())
    v_padded = []
    for tbl in v_tables:
        arr = np.asarray(tbl, dtype=np.complex128)
        pad_g = int(st0.g_axis.carrier) - int(arr.shape[1])
        if pad_g > 0:
            arr = np.pad(arr, ((0, 0), (0, pad_g)))
        v_padded.append(arr)
    v = device_put_process_local(np.ascontiguousarray(np.stack(v_padded)), rep)
    ngk = device_put_process_local_cached(np.ascontiguousarray(z0.ngk_per_q, dtype=np.int32), rep)
    sl = device_put_process_local_cached(np.ascontiguousarray(keep, dtype=np.int32), rep)
    t0_dev = device_put_process_local_cached(np.int32(0), rep)
    step = _face_pair_kernel(mesh, int(st0.g_tile), pairs, len(zetas), room_hint=room_q)
    V_shape = tuple(_shape(mesh, P(None, 'x', 'y'), (Q, mu, mu)) for _ in pairs)
    S_shape = tuple(_shape(mesh, P(None, _XY, None), (Q, mu, int(sl.shape[1]))) for _ in zetas)
    carries = V_shape, S_shape
    zeros = _zero_program(carries)
    ngk_q = np.asarray(z0.ngk_per_q, dtype=np.int32)
    pad_q = int(st0.q_axis.carrier) - int(ngk_q.shape[0])
    if pad_q > 0:
        ngk_q = np.pad(ngk_q, (0, pad_q))
    qngk = device_put_process_local(np.ascontiguousarray(ngk_q), NamedSharding(mesh, P(_XY)))
    programs, formed, peak, held = [], [], 0, 0
    for z in zetas:
        _, _, tile, read_peak = _read_programs(z.store)
        if z.solver_kind == 'lu':
            solve, value = _compile_phase(_q_lu_former(
                mesh, z.n_rmu_solve, st0.g_tile, st0.Q_pad), z.factor, tile, qngk, t0_dev)
            move, applied = _compile_phase(_to_mu_owner(mesh, Q, 'xy'), value)
            chain = max(_new_bytes(solve), _local_bytes(value) + _new_bytes(move))
        elif z.solver_kind in _FACE_KINDS:
            to_face, apply = _face_kernels(
                mesh, Q, st0.g_tile, False, inverse=z.solver_kind == 'inverse',
                room_hint=room_q,
            )[:2]
            if getattr(z.store, '_read_layout', 'q') == 'face':
                move = None
                solve, applied = _compile_phase(apply, z.factor, tile)
                chain = _new_bytes(solve)
            else:
                move, value = _compile_phase(to_face, tile)
                solve, applied = _compile_phase(apply, z.factor, value)
                chain = max(_new_bytes(move), _local_bytes(value) + _new_bytes(solve))
        else:
            raise ValueError(f"unknown grouped zeta factor {z.solver_kind!r}")
        peak = max(peak, held + read_peak, held + _local_bytes(tile) + chain)
        programs.append((move, solve))
        formed.append(applied)
        held += _local_bytes(applied)
    step, _ = _compile_phase(step, tuple(formed), v, ngk, sl, t0_dev, *carries)
    tails, tail_peak = _tail_plan(zetas, V_shape, S_shape, q_owned=False)
    peak = max(peak, held + _new_bytes(step), tail_peak, _new_bytes(zeros) - _local_bytes(carries))
    _admit_finalize(mesh, carries, peak,
                    f"zeta grouped face finalize ({len(zetas)} channels, {len(pairs)} V tiles)")
    from common.progress import LoopProgress
    _gprog = LoopProgress(
        st0.n_Gt, title="Coulomb matrix elements <zeta|V_q|zeta>", item_name="G-tile",
        max_updates=min(st0.n_Gt, 10)).start()
    V, S = zeros()
    _pf_avail = None
    if len(zetas) > 1 and any(z.store.placement == 'disk' for z in zetas):
        from common.gpu_utils import host_bytes_per_process
        _pf_avail = float(host_bytes_per_process(0.9)) / float(len(zetas))
    with contextlib.ExitStack() as _pf_stack:
        for z in zetas:
            _pf_stack.enter_context(
                z.store.read_prefetch_session(single_q=False, host_avail_bytes=_pf_avail)
            )
        if st0.n_Gt > 0:
            for z in zetas:
                z.store.prefetch_tile(0)
        for t in range(st0.n_Gt):
            t_dev = t0_dev if t == 0 else device_put_process_local_cached(np.int32(t), rep)
            zt = []
            for z, (move, solve) in zip(zetas, programs):
                Z = z.store.read_tile(t)
                if t + 1 < st0.n_Gt:
                    z.store.prefetch_tile(t + 1)
                zt.append(move(solve(z.factor, Z, qngk, t_dev)) if z.solver_kind == 'lu'
                          else solve(z.factor, Z if move is None else move(Z)))
                del Z
            zt = tuple(zt)
            V, S = step(zt, v, ngk, sl, t_dev, V, S)
            del zt
            _gprog.step()
    _gprog.finish()
    out = [ex(Vp) if ex is not None else Vp for ex, Vp in zip(tails, V)]
    for z, ex, Sa in zip(zetas, tails[len(V):], S):
        z.shell = ex(Sa) if ex is not None else Sa
        z.shell_slots = keep
    receipt = (f"  μ-batch V_q group: {len(zetas)} ζ, {len(pairs)} tiles, {st0.n_Gt} G tiles, "
               f"on the face, {time.perf_counter() - t0:.2f}s; no ζ file")
    log.debug(receipt, extra=record("isdf.mubatch_v_group", text=receipt.strip()))
    return out


def _face_pair_kernel(mesh, g_tile, pairs, n_z, *, room_hint: int | None = None):
    """One G tile of several face ζ's: ``V^{ab} += conj(ζ^a) v^{ab} ζ^bᵀ`` per pair at
    ``P(None,'x','y')`` and each ζ's shell at ``P(None,('x','y'),None)``,
    the same equations as :func:`_face_kernels`' accumulation."""
    room = _face_room(room_hint)
    key = ('face_pair', _mesh_id(mesh), int(g_tile), pairs, int(n_z), room)
    fn = _kernel_cache.get(key)
    if fn is not None:
        return fn
    face, mush = NamedSharding(mesh, P(None, 'x', 'y')), NamedSharding(mesh, P(None, _XY, None))

    def acc(Z, v, ngk, sl, t, V, S):
        g_t = int(Z[0].shape[-1])
        g0 = t * g_tile
        g_idx = g0 + jnp.arange(g_t, dtype=jnp.int32)
        mask = g_idx[None, :] < ngk[:, None]                                   # (q, g)
        Z = tuple(jnp.where(mask[:, None, :], z, 0) for z in Z)
        cols = jnp.clip(g_idx, 0, v.shape[-1] - 1)
        V = tuple(jax.lax.with_sharding_constraint(_face_coulomb_gram(
            mesh, Z[a], jnp.where(mask, jnp.take(v[i], cols, axis=1), 0), Z[b],
            acc=V[i], budget_bytes=room),
            face) for i, (a, b) in enumerate(pairs))
        S = tuple(jax.lax.with_sharding_constraint(
            S[a] + _gather_shell_from_face(mesh, Z[a], sl, g0, g_t), mush)
                  for a in range(n_z))
        return V, S
    from distrib_la import cuda_lhs_jit
    fn = cuda_lhs_jit(mesh, acc, donate_argnums=(5, 6))
    _kernel_cache[key] = fn
    return fn


def _to_mu_owner(mesh, Q, split):
    """q-local ``(Q_pad, a, b)`` → ``(Q, a, b)`` with μ split, in ONE
    all-to-all over ('x','y').

    ``split='xy'``: a over 'x' and b over 'y' (``P(None,'x','y')``, V);
    ``split='mu'``: a over ('x','y') (``P(None,('x','y'),None)``, shell, ζ tile).
    """
    key = ('to_mu_owner', _mesh_id(mesh), int(Q), split)
    fn = _kernel_cache.get(key)
    if fn is not None:
        return fn
    px, py = int(mesh.shape['x']), int(mesh.shape['y'])
    P_ = px * py
    out = P(None, 'x', 'y') if split == 'xy' else P(None, _XY, None)

    def blocks(x):
        """(n, a, b) → (P, n, a', b'): the block rank p = x·py + y owns, first."""
        n, a, b = x.shape
        if split == 'xy':
            return x.reshape(n, px, a // px, py, b // py).transpose(
                1, 3, 0, 2, 4).reshape(P_, n, a // px, b // py)
        return x.reshape(n, P_, a // P_, b).transpose(1, 0, 2, 3)

    @partial(shard_map, mesh=mesh, in_specs=(_ACC_SPEC,),
             out_specs=out, check_vma=False)
    def f(x):                        # (Q_pad/P, a, b): the q block this rank owns
        x = lxkit.all_to_all(blocks(x), _XY, 0, 0, tiled=True)
        x = x.reshape((-1,) + x.shape[2:])             # q blocks in rank order
        return x[:Q]
    fn = jax.jit(f)
    _kernel_cache[key] = fn
    return fn


def _finish_v(mesh, Q):
    """Accumulator → ``(Q, μ, μ)`` at ``P(None, 'x', 'y')``."""
    return _to_mu_owner(mesh, Q, 'xy')


def _finish_shell(mesh, Q):
    """Shell accumulator → ``(Q, μ, n_shell)`` at ``P(None, ('x','y'), None)``."""
    return _to_mu_owner(mesh, Q, 'mu')


def _v_from_m(mesh, solver_kind, n_log):
    """Debug check: V = conj(C⁺) M conj(C⁺) by the same per-q solver (two applications)."""
    key = ('v_from_m', _mesh_id(mesh), solver_kind, int(n_log))
    fn = _kernel_cache.get(key)
    if fn is None:
        one = _logical_solve(solver_kind, n_log)
        acc = _ACC_SPEC
        f_spec = _factor_specs(solver_kind)

        @partial(shard_map, mesh=mesh, in_specs=(f_spec, acc), out_specs=acc,
                 check_vma=False)
        def k(F, M):
            X = jax.vmap(one)(F, jnp.conj(M))                 # C⁻¹ M*
            return jnp.conj(jax.vmap(one)(F, jnp.conj(jnp.swapaxes(X, -1, -2))))
        fn = jax.jit(k)
        _kernel_cache[key] = fn
    return fn



__all__ = [
    # Re-exported from isdf.zstore
    "_XY",
    "_kernel_cache",
    "_mesh_size",
    "_mesh_id",
    "_is_x_local_pfs",
    "_reorder_rank_major",
    "_local_bytes",
    "_phase_futures",
    "_compile_phase",
    "_ZERO_TILE_BYTES",
    "_LocalZeros",
    "_BoundPhase",
    "_IdentityPhase",
    "_IDENTITY_PHASE",
    "_new_bytes",
    "_admit_finalize",
    "_zero_program",
    "_shape",
    "_read_programs",
    "_DEFAULT_ZSTORE_ASYNC_STAGE_BYTES",
    "_MAX_ZSTORE_ASYNC_STAGE_BYTES",
    "_safe_delete_array",
    "ZStore",
    "_zstore_slice_4d_fn",
    "_tile_rows_split_gt",
    "_tile_rows_split_q",
    "_tile_rows_qmajor",
    "_tile_rows_qmajor_split_q",
    "_tile_rows_qmajor_split_gt",
    "_tile_rows",
    "_concat_q_mush",
    "_rows_to_q_local",
    "_rows_to_face_slots",
    "_face_slots_to_packed",
    "_host_tile_to_device",
    "_slots_to_packed",
    # Re-exported from isdf.route_g
    "route_g_band_chunk_widths",
    "OwnerOrbitBatches",
    "_x_local_orbit_layout",
    "_pack_x_local_shape",
    "owner_orbit_batches",
    "_BEST_ORBIT_BATCHES_CACHE",
    "best_owner_orbit_batches",
    "typed_child_G_tables",
    "zeta_plane_tables",
    "_spin_sandwich",
    "_prepare_route_g_planes_spec",
    "_build_route_g_planes_local",
    "make_route_g_planes_kernel",
    "route_g_host_stage0_peak_bytes",
    "_STAGE0_FFT_BOX_TILE_BYTES",
    "_eval_xb_via_sphere_fft",
    "_gather_xb_p_from_face",
    "_slice_xb_band_chunk_from_face",
    "_gather_xb_chunk_from_face",
    "_route_g_stage0_face_xb_kernel",
    "_route_g_stage0_step_kernel",
    "_route_g_stage0_scatter_kernel",
    "_route_g_stage0_scale_kernel",
    "RouteGHostPipeline",
    "make_route_g_kernel",
    # Owned by isdf.zeta_mubatch
    "_should_use_1q_host_v",
    "_tail_program",
    "_tail_plan",
    "_write_program",
    "_debug_program",
    "_single_pass_peak",
    "shell_positions",
    "_allow_2gemm_1q_headroom",
    "_allow_2gemm_for_branch",
    "ZetaG",
    "_logical_solve",
    "_factor_specs",
    "_ACC_SPEC",
    "_FACE_KINDS",
    "_face_coulomb_gram",
    "_face_room",
    "_face_acc_body",
    "_b_bh",
    "_f_apply",
    "_face_kernels",
    "_face_step_kernel",
    "_face_step_2gemm_kernel",
    "_face_2gemm_finish_shell_kernel",
    "_face_2gemm_conj_transpose_kernel",
    "_face_2gemm_step1_bm_kernel",
    "_face_2gemm_step2_t_bh_conj_kernel",
    "_face_2gemm_finish_v_multiq_kernel",
    "_vq_per_q_gpu_stats_kernel",
    "_attach_vq_gpu_stats",
    "contract_v_group",
    "_q_lu_former",
    "_contract_v_group_face",
    "_face_pair_kernel",
    "_to_mu_owner",
    "_finish_v",
    "_finish_shell",
    "_v_from_m",
    "pad_to_axis",
    "padded_axis",
]
