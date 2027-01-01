"""Physical response-bank algebra (DESIGN §3.1, DBANK D5–D6).

Charge operators have packed centroid-major endpoints ``mu * nspinor + spin``.
Photon operators use ``PhotonBasisLayout`` for charge and current endpoints.
Disk conversion belongs to the scratch writer. Dense products and solves
enter through ``distrib_la``.

Submodule ownership (strangler decomposition; every public and tested internal
symbol is re-exported here):
- :mod:`gw._bank_coulomb`: Coulomb authentication, root algebra, staged roots,
  caches, photon bare operator, and :class:`_CoulombRootHolder`.
- :mod:`gw._bank_quadrature`: weights, sample plans, shared-node/block quadrature,
  stream binding, SubTile2D selection, group sizing/residence, and integration.
- :mod:`gw._bank_moments`: 8-unique-G moment kernels, bare moments, diagnostics,
  streamed moment totals, and :func:`compute_moment_bank`.
"""
import lxkit
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass, field
from functools import lru_cache, partial
import hashlib
import os
from pathlib import Path
import sys
import time

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from common import q_store, stage_plan as _stage_plan_mod, timing
from common.log import get_logger, message, record
from common.progress import LoopProgress
from common.units import RYD_TO_EV
from lxkit import ordered_norm, ordered_sum

from .efermi import OCCUPATION_WEIGHT_FLOOR, band_in_occupation_window
from .subtile_stream import _COMPILED, _STREAM_KERNELS, _STREAM_PROGRAMS

from ._bank_coulomb import (
    DIGEST_CHUNK_BYTES,
    _BoundQ0KeepMask,
    _COULOMB_OPERATORS,
    _COULOMB_ROOTS,
    _CoulombRootHolder,
    _HASH_BY_GENERATION,
    _LocalCoulombProgram,
    _OPERATOR_DIGESTS,
    _PHOTON_V_HOST,
    _WHOLE_PARENT_MATRICES,
    _WeakDigestEntry,
    _bucket_coulomb_eigh_room,
    _build_local_coulomb_cached,
    _cache_operator_digest,
    _chunk_digests,
    _coulomb_algebra,
    _coulomb_algebra_cached,
    _coulomb_batch,
    _coulomb_canonical_pack,
    _coulomb_keep_mask_kernel,
    _coulomb_keep_mask_program,
    _coulomb_pack,
    _coulomb_recon_1q_program,
    _coulomb_roots,
    _coulomb_roots_staged_1q,
    _operator_digest_program,
    _operator_token,
    _packed_v,
    _predict_roots_staged,
    _quantize_room,
    _read_photon_bare_operator,
    _select_coulomb_program,
    _should_stage_coulomb_roots,
    _spill_coulomb_cache_gpu,
    authenticate_coulomb,
    compile_coulomb_roots_ahead,
    photon_bare_operator,
    release_coulomb_cache,
    resource_digest,
)
from ._bank_moments import (
    EVEN_MOMENT_TERMS,
    ODD_MOMENT_TERMS,
    _DirectMomentCarrier,
    _MOMENT_PASS_PLANS,
    _anti_hermitian_ratios,
    _bank_strict_diagnostics,
    _batch_totals,
    _build_charge_moment_kernel,
    _charge_moment_kernel,
    _charge_moment_passes,
    _check_bare_hermitian,
    _effective_moment_band_ranges,
    _moment_band_ranges,
    _moment_batch_major,
    _moment_batch_split,
    _moment_phase,
    _odd_moment_ratios,
    _record_odd_moments,
    _run_priced,
    compute_moment_bank,
    exact_bare_moments,
    ordered_moments,
    streamed_moment_totals,
)
from ._bank_quadrature import (
    RESPONSE_BLOCKS,
    RESPONSE_HOLD_PAD_EV,
    _FLOP_PER_STORED_BYTE,
    _GROUP_ZERO_TILE_BYTES,
    _IDLE_SPECULATION_SPAN,
    _PREWARM_LOCK,
    _PREWARM_THREAD,
    _REFUSED,
    _RESPONSE_WEIGHTS_CACHE,
    _attempt_cost,
    _block_pass_arguments,
    _block_quadrature,
    _choose_tangential_subtile_2d,
    _tangential_subtile_room_bytes,
    _direct_passes,
    _direct_placed,
    _gather_group_rules,
    _group_carry,
    _group_stream_arguments,
    _group_zeros,
    _group_zeros_program,
    _integrate_block_passes,
    _parent_layer,
    _passes_ahead,
    _photon_canonical,
    _photon_plans,
    _prewarm_response_imports,
    _replicated_to_host,
    _resolve_stream_program,
    _response_fit_refusal,
    _response_stream_kernel,
    _rule_round,
    _sample_members,
    _should_defer_line_route,
    _stream_executable,
    _stream_scratch,
    _stream_variant,
    _stream_workspace,
    _unit_node_poly,
    _wait_response_imports,
    authenticate_sample_plan,
    bank_points,
    integrate_response_group,
    parent_span,
    passes_beat_store,
    response_bank_residence,
    response_blocks,
    response_group_size,
    response_groups,
    response_occupation_envelope,
    response_quadrature,
    response_sample_weights,
    response_stream,
    response_support,
    response_weights,
    sample_pass_costs,
    sample_q_width,
    stream_segments,
    stream_weights,
)

log = get_logger(__name__)

__all__ = (
    # Core algebra, execution, sample bank, photon bank
    "MIRROR_TILE_STACKS",
    "PhotonEndpoints",
    "compute_photon_bank",
    "dense_layout",
    "operator_digest",
    "photon_static_contact",
    "prepare_photon_carriers",
    "produce_sample_bank",
    "response_algebra",
    "response_dense_workspace",
    # Re-exported stdlib/infra bindings used by callers/tests
    "OCCUPATION_WEIGHT_FLOOR",
    "Path",
    "RYD_TO_EV",
    "band_in_occupation_window",
    "contextmanager",
    "ordered_norm",
    "q_store",
    "_COMPILED",
    "_STREAM_KERNELS",
    "_STREAM_PROGRAMS",
    # _bank_coulomb
    "DIGEST_CHUNK_BYTES",
    "_BoundQ0KeepMask",
    "_COULOMB_OPERATORS",
    "_COULOMB_ROOTS",
    "_CoulombRootHolder",
    "_HASH_BY_GENERATION",
    "_LocalCoulombProgram",
    "_OPERATOR_DIGESTS",
    "_PHOTON_V_HOST",
    "_WHOLE_PARENT_MATRICES",
    "_WeakDigestEntry",
    "_bucket_coulomb_eigh_room",
    "_build_local_coulomb_cached",
    "_cache_operator_digest",
    "_chunk_digests",
    "_coulomb_algebra",
    "_coulomb_algebra_cached",
    "_coulomb_batch",
    "_coulomb_canonical_pack",
    "_coulomb_keep_mask_kernel",
    "_coulomb_keep_mask_program",
    "_coulomb_pack",
    "_coulomb_recon_1q_program",
    "_coulomb_roots",
    "_coulomb_roots_staged_1q",
    "_operator_digest_program",
    "_operator_token",
    "_packed_v",
    "_predict_roots_staged",
    "_quantize_room",
    "_read_photon_bare_operator",
    "_select_coulomb_program",
    "_should_stage_coulomb_roots",
    "_spill_coulomb_cache_gpu",
    "authenticate_coulomb",
    "compile_coulomb_roots_ahead",
    "photon_bare_operator",
    "release_coulomb_cache",
    "resource_digest",
    # _bank_moments
    "EVEN_MOMENT_TERMS",
    "ODD_MOMENT_TERMS",
    "_DirectMomentCarrier",
    "_MOMENT_PASS_PLANS",
    "_anti_hermitian_ratios",
    "_bank_strict_diagnostics",
    "_batch_totals",
    "_build_charge_moment_kernel",
    "_charge_moment_kernel",
    "_charge_moment_passes",
    "_check_bare_hermitian",
    "_effective_moment_band_ranges",
    "_moment_band_ranges",
    "_moment_batch_major",
    "_moment_batch_split",
    "_moment_phase",
    "_odd_moment_ratios",
    "_record_odd_moments",
    "_run_priced",
    "compute_moment_bank",
    "exact_bare_moments",
    "ordered_moments",
    "streamed_moment_totals",
    # _bank_quadrature
    "RESPONSE_BLOCKS",
    "RESPONSE_HOLD_PAD_EV",
    "_GROUP_ZERO_TILE_BYTES",
    "_IDLE_SPECULATION_SPAN",
    "_PREWARM_LOCK",
    "_PREWARM_THREAD",
    "_REFUSED",
    "_RESPONSE_WEIGHTS_CACHE",
    "_attempt_cost",
    "_block_pass_arguments",
    "_block_quadrature",
    "_choose_tangential_subtile_2d",
    "_direct_passes",
    "_direct_placed",
    "_gather_group_rules",
    "_group_carry",
    "_group_stream_arguments",
    "_group_zeros",
    "_group_zeros_program",
    "_integrate_block_passes",
    "_parent_layer",
    "_passes_ahead",
    "_photon_canonical",
    "_photon_plans",
    "_prewarm_response_imports",
    "_replicated_to_host",
    "_resolve_stream_program",
    "_response_fit_refusal",
    "_response_stream_kernel",
    "_rule_round",
    "_sample_members",
    "_should_defer_line_route",
    "_stream_executable",
    "_stream_scratch",
    "_stream_variant",
    "_stream_workspace",
    "_unit_node_poly",
    "_wait_response_imports",
    "authenticate_sample_plan",
    "bank_points",
    "integrate_response_group",
    "parent_span",
    "response_bank_residence",
    "response_blocks",
    "response_group_size",
    "response_groups",
    "response_occupation_envelope",
    "response_quadrature",
    "response_sample_weights",
    "response_stream",
    "response_support",
    "response_weights",
    "sample_q_width",
    "stream_segments",
    "stream_weights",
)


def response_algebra(meta, config, *, mesh_xy, n, parents=None, ordered=False, photon=False, real_root=False,
                     even=False):
    """Plan physical Dyson samples and exact high-frequency moments.

    ``real_root``: V and its root are real (one q, ``_bank_coulomb.coulomb_is_real``), stored complex.
    ``even``: the response of a charge under time reversal, whose Dyson matrix needs no pivots
    (``w_dyson.dyson_sym_wc``).
    """
    from .w_isdf import _w_solve_pref_scalar

    execution = dense_layout(meta, config, mesh_xy, n, parents)
    route = "batch_reshard" if execution == "local" else "auto"
    backend = "off" if execution == "local" else "distributed"
    pref = _w_solve_pref_scalar(meta)
    built = _response_programs(mesh_xy, n, backend, route, pref, ordered,
                               float(meta.cell_volume) if photon else None, bool(real_root) and not photon,
                               bool(even) and not photon)
    ledger = getattr(meta, "tangential_capacity", None)
    dyson, moments, lu = built.bind(ledger)
    slope = built.bind_slope(ledger)
    algebra = {
        "execution": execution,
        "solve": (lu.describe() if lu is not None else "solve_lu: 'distributed'")
                 + "; capacity resolved at each actual operand batch",
        "batched_route": route,
        "prefactor": pref,
        "prefactor_q_count": int(meta.nk_tot),
        "moment_convention": "S_m = 2 M_(2m+1) in physical coordinates",
        "units": {"Wc": "Ry", "dWc_ds": "Ry^-1", "M1": "Ry^3", "M3": "Ry^5"},
    }
    if ordered:
        algebra["moment_convention"] += "; odd M0 (1/z) and M2 (1/z^3), M_k = C_(k+1)/2"
        algebra["units"].update(M0="Ry^2", M2="Ry^4")
    if photon:
        algebra["representation"] = "signed packed photon"
        algebra["constant"] = "W_infinity-V, retained separately from M0..M3"
        algebra["moment_convention"] = "M_k=C_(k+1)/2 about W_infinity"
        algebra["units"].update(M0="Ry^2", M2="Ry^4", constant="Ry")
    return dyson, slope, moments, algebra


def _dyson_room(ledger, mesh_xy, args):
    """Room beside this actual solve signature, without charging live operands twice."""
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory
    room = None
    if ledger is not None and int(mesh_xy.size) > 1:
        try:
            live = ledger.live_stages
        except ValueError:
            pass
        else:
            ledger.at_phase()
            room = ledger.room_bytes_per_rank(concurrent_with=live)
    if room is None:
        device_budget_bytes()
        room = memory.bucket(memory.room(bucketed=True))
    future = 0
    for a in args:
        if isinstance(a, jax.Array):
            continue
        sharding = getattr(a, "sharding", None)
        shape = (sharding.shard_shape(a.shape) if sharding is not None
                 else NamedSharding(mesh_xy, P(None, "x", "y")).shard_shape(a.shape))
        future += int(np.prod(shape)) * np.dtype(a.dtype).itemsize
    return max(0, int(room) - future)


#: The solve-bearing programs per (builder, program, call signature, LU decision): never the room.
_VARIANTS: dict = {}


class _LocalDysonVariant:
    """Fused rank-local Dyson / slope / moment variant (1 all_to_all in, 1 out; ZERO SUMMA)."""

    def __init__(self, prog, *, lu=None):
        self._prog = prog
        self.lu = lu
        self.dense_layout = "local"
        self.lower = prog.lower

    def __call__(self, *args):
        return self._prog(*args)

    def finish(self, _args, result):
        return result


def _local_batch_dyson_ws(mesh_xy, n: int, nb: int, dtype) -> int:
    """Analytic per-rank bytes for one 1-round rank-local Dyson / slope / moment batch."""
    del mesh_xy, nb
    return int(_WHOLE_PARENT_MATRICES * int(np.dtype(dtype).itemsize) * int(n) * int(n))


class _RoutedProgramMixin:
    """Shared call / lower / finish forwarding for room-routed bank programs."""

    def __call__(self, *args):
        return self.resolve(*args)(*args)

    def lower(self, *args):
        return self.resolve(*args).lower(*args)

    def finish(self, args, result):
        signature = tuple((tuple(a.shape), str(a.dtype)) for a in args)
        return self.resolved[signature].finish(args, result)


@dataclass(frozen=True)
class _LocalOrFaceProgram(_RoutedProgramMixin):
    """Non-LU bank algebra (slope, charge moments): local-batch or face, by ``distrib_la.decide_route``."""
    builder: tuple
    name: str
    stage: str
    ledger: object = field(compare=False, repr=False)
    resolved: dict = field(default_factory=dict, compare=False, repr=False)

    def resolve(self, *args):
        from distrib_la import Plan, decide_route, mesh_platform
        mesh, n = self.builder[0], int(self.builder[1])
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        x = args[0]
        nb = max(int(a.shape[0]) for a in args if getattr(a, "ndim", 0) == 3)
        ws_local = _local_batch_dyson_ws(mesh, n, nb, x.dtype)
        room = _dyson_room(self.ledger, mesh, args)
        divisible = (n % px == 0 and n % py == 0)
        dec = decide_route(
            "matmul", nb=nb, n=n, dtype=x.dtype, mesh=mesh, room=room,
            workspace_bytes=ws_local, whole_mesh_available=(px == py and divisible),
        )
        use_local = bool(divisible and dec.local_batch)
        reason = "n not divisible by mesh" if (dec.local_batch and not divisible) else dec.reason
        Plan.record_routing_decision(
            stage=self.stage, op=self.name, shape=f"({nb}, {n}, {n}) {x.dtype}",
            workspace_bytes=ws_local, room_bytes=room,
            route="local-batch" if use_local else "distributed-face",
            reason=reason, platform=mesh_platform(mesh),
        )
        signature = tuple((tuple(a.shape), str(a.dtype)) for a in args)
        key = (self.builder, "nosolve:" + self.name, signature, use_local)
        if key not in _VARIANTS:
            _VARIANTS[key] = _response_programs(*self.builder).nosolve_for(self.name, use_local)
        program = _VARIANTS[key]
        self.resolved[signature] = program
        return program


@dataclass(frozen=True)
class _Decided(_RoutedProgramMixin):
    """A solve-bearing response program keyed on the Dyson LU plan's decision."""
    builder: tuple
    name: str
    ledger: object = field(compare=False, repr=False)
    resolved: dict = field(default_factory=dict, compare=False, repr=False)

    def resolve(self, *args):
        """The variant program for this call signature."""
        from distrib_la import Plan, complement_solve, mesh_platform
        if any(isinstance(a, jax.core.Tracer) for a in args):
            raise TypeError("response Dyson admission is eager: resolve concrete or abstract operands "
                            "before tracing the resolved checked program")
        x, n = args[1], self.builder[1]
        if x.ndim != 3 or tuple(x.shape[-2:]) != (n, n) or int(x.shape[0]) <= 0:
            raise ValueError(f"response Dyson expects a nonempty (batch,{n},{n}) operand; got {x.shape}")
        if tuple(args[0].shape) != tuple(x.shape):
            raise ValueError(f"response Dyson root/value batch {args[0].shape} differs from response {x.shape}")
        mesh, _, backend, route = self.builder[:4]
        room = _dyson_room(self.ledger, mesh, args)
        nb = int(x.shape[0])
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        even = bool(self.builder[8]) if len(self.builder) > 8 else False
        use_complement = even and px == py and (int(n) % px == 0)
        lu = _dyson_plan(mesh, n, backend, route, room, nb=nb, runs=not use_complement)
        face = jax.ShapeDtypeStruct((nb, n, n), x.dtype)
        dec = lu.decision(face, face)
        ws_local = _local_batch_dyson_ws(mesh, n, nb, x.dtype)
        use_local_batch = False
        reason = f"lu={dec[0]} rounds={dec[2]}"
        if backend == "distributed" and (int(n) % px == 0 and int(n) % py == 0) and lu.backend == "one_device":
            use_local_batch, reason = lu.admits_local_batch(
                ws_local, nb=min(nb, px * py), n=n, dtype=x.dtype, room=room)
        q_chunk = nb
        if not use_local_batch and nb > 1:
            from .w_isdf import dyson_q_chunk
            q_chunk = dyson_q_chunk(n, nb, px * py, allocator_room=room)
            if q_chunk < nb:
                reason = f"{reason} q_chunk={q_chunk}/{nb}"
        Plan.record_routing_decision(
            stage="bank.dispatch.sample_dyson", op=self.name, shape=f"({nb}, {n}, {n}) {x.dtype}",
            workspace_bytes=ws_local, room_bytes=room,
            route="local-batch" if use_local_batch else "distributed-face",
            reason=reason, platform=mesh_platform(mesh),
        )
        signature = tuple((tuple(a.shape), str(a.dtype)) for a in args)
        if use_local_batch:
            route_key = ("local_batch", dec)
        elif q_chunk < nb:
            route_key = ("q_chunk", q_chunk, dec)
        else:
            route_key = dec
        key = (self.builder, self.name, signature, route_key)
        if key not in _VARIANTS:
            builder = _response_programs(*self.builder)
            if use_local_batch:
                program = _LocalDysonVariant(builder.program_for_local(self.name), lu=lu)
            else:
                program = builder.program_for(
                    self.name, complement_solve(lu.batched, mesh=mesh) if use_complement else lu.batched,
                    q_chunk=q_chunk if q_chunk < nb else None)
                program.lu = None if use_complement else lu       # the LU's own workspace, booked beside the program
            _VARIANTS[key] = program
        program = _VARIANTS[key]
        self.resolved[signature] = program
        return program


def _dyson_plan(mesh_xy, n, backend, route, room, *, nb: int | None = None, runs: bool = True):
    """The single actual-room LU route and its existing native-workspace guard (``runs``: where the LU solves)."""
    from distrib_la import plan
    lu = plan("solve_lu", mesh_xy, backend=backend, n=n, nb=nb,
              batched_route=route, budget_bytes=room)
    if runs and room is not None and lu.backend != "one_device":
        face = 16 * int(n) * int(n) // int(mesh_xy.size)
        need = face + (lu.external_lu_workspace(n, np.complex128, room=room)
                       if lu.supports_chunk_room else min(2_000_000_000, face))
        if need > room:
            raise RuntimeError(f"GATE response_dyson_capacity: the Dyson LU n={n} on the {lu.backend} "
                               f"mesh needs {need / 1e9:.2f} GB/rank beside its operands (factor face "
                               f"{face / 1e9:.2f} + workspace), over the room {room / 1e9:.2f} GB/rank.")
    return lu


@lru_cache(maxsize=None)
def _response_programs(mesh_xy, n, backend, route, pref, ordered, volume, real_root=False, even=False):
    """Reuse compiled algebra across SC maps without retaining state arrays."""
    from types import SimpleNamespace
    from distrib_la import (batch_layout, checked_program, cuda_lhs_compiler_options,
                            local_batch, matmul, plan, solve_local)

    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    key = (mesh_xy, n, backend, route, pref, ordered, volume, real_root, even)
    ranks = int(mesh_xy.size)
    root = (lambda h: h.real) if real_root else (lambda h: h)     # half the flops of every product with the root

    def _local_staged(fn, *, resident=(), layout="face"):
        if resident:
            def _per_row(*local_ops):
                local_b = max(int(a.shape[0]) for a in local_ops)
                if local_b <= 1:
                    return fn(*local_ops)

                def _step(_, i):
                    row_ops = tuple(a if int(a.shape[0]) == 1
                                    else jax.lax.dynamic_slice_in_dim(a, i, 1, axis=0)
                                    for a in local_ops)
                    return None, fn(*row_ops)

                _, stacked = jax.lax.scan(_step, None, jnp.arange(local_b, dtype=jnp.int32), unroll=1)
                return jax.tree.map(lambda a: a.reshape((local_b,) + a.shape[2:]), stacked)

            return local_batch(_per_row, mesh_xy, resident=resident, out_layout=layout)

        one_round = local_batch(fn, mesh_xy, out_layout=layout)
        if layout != "face":
            return one_round

        @jax.jit
        def _staged(*operands):
            nb = max(int(a.shape[0]) for a in operands)
            if nb <= ranks:
                return one_round(*operands)
            n_rounds = (nb + ranks - 1) // ranks
            sample = tuple(a if int(a.shape[0]) == 1 else a[:ranks] for a in operands)
            out_shapes = jax.eval_shape(one_round, *sample)
            accs = jax.tree.map(
                lambda s: jax.lax.with_sharding_constraint(
                    jnp.zeros((nb,) + s.shape[1:], s.dtype), face),
                out_shapes)

            def _round(r, cur):
                s = jnp.minimum(r * ranks, nb - ranks)
                sl = tuple(a if int(a.shape[0]) == 1
                           else jax.lax.dynamic_slice_in_dim(a, s, ranks, axis=0)
                           for a in operands)
                part = one_round(*sl)
                return jax.tree.map(
                    lambda dst, src: jax.lax.dynamic_update_slice_in_dim(dst, src, s, axis=0),
                    cur, part)

            return jax.lax.fori_loop(0, n_rounds, _round, accs)

        return _staged

    def _chunked_face_body(fn, q_chunk: int, outputs: int, donate: tuple):
        qc = int(q_chunk)

        def _wrapped(*args):
            nb = max(int(a.shape[0]) for a in args)
            if nb <= qc:
                return fn(*args)
            if outputs == 1 and donate == (1,) and int(args[1].shape[0]) == nb:
                n_full, rem = divmod(nb, qc)
                acc = args[1]

                def _full_round(r, cur):
                    s = r * qc
                    cur, *others = jax.lax.optimization_barrier((cur, args[0], *args[2:]))
                    a0, rest = others[0], others[1:]
                    sl = (
                        a0 if int(a0.shape[0]) == 1 else jax.lax.dynamic_slice_in_dim(a0, s, qc, axis=0),
                        jax.lax.dynamic_slice_in_dim(cur, s, qc, axis=0),
                        *(a if int(a.shape[0]) == 1 else jax.lax.dynamic_slice_in_dim(a, s, qc, axis=0) for a in rest),
                    )
                    return jax.lax.dynamic_update_slice_in_dim(cur, fn(*sl), s, axis=0)

                acc = jax.lax.fori_loop(0, n_full, _full_round, acc)
                if rem > 0:
                    tail_s = n_full * qc
                    acc, *others = jax.lax.optimization_barrier((acc, args[0], *args[2:]))
                    a0, rest = others[0], others[1:]
                    sl = (
                        a0 if int(a0.shape[0]) == 1 else a0[tail_s:nb],
                        acc[tail_s:nb],
                        *(a if int(a.shape[0]) == 1 else a[tail_s:nb] for a in rest),
                    )
                    acc = jax.lax.dynamic_update_slice_in_dim(acc, fn(*sl), tail_s, axis=0)
                return acc

            n_rounds = (nb + qc - 1) // qc
            zeros = lambda: jax.lax.with_sharding_constraint(
                jnp.zeros((nb, n, n), args[0].dtype), face)
            accs = zeros() if outputs == 1 else tuple(zeros() for _ in range(outputs))

            def _round(r, cur):
                s = jnp.minimum(r * qc, nb - qc)
                cur, *cur_args = jax.lax.optimization_barrier((cur, *args))
                sl = tuple(
                    a if int(a.shape[0]) == 1 else jax.lax.dynamic_slice_in_dim(a, s, qc, axis=0)
                    for a in cur_args
                )
                part = fn(*sl)
                return jax.tree.map(
                    lambda dst, src: jax.lax.dynamic_update_slice_in_dim(dst, src, s, axis=0),
                    cur, part)

            return jax.lax.fori_loop(0, n_rounds, _round, accs)
        return _wrapped

    def program(inputs, outputs=1, resident=(), layout="face", donate=()):
        def wrap(fn):
            if backend == "off":
                return _local_staged(fn, resident=resident, layout=layout)
            return checked_program(fn, mesh_xy, face if outputs == 1 else (face,) * outputs,
                                   in_shardings=(face,) * inputs,
                                   compiler_options=cuda_lhs_compiler_options(mesh_xy),
                                   donate_argnums=donate)
        return wrap

    def mm_local(a, b):
        return a @ b

    def mm(a, b):
        if backend == "off":
            return a @ b
        return matmul(a, b, mesh=mesh_xy, backend=backend, batched_route=route)

    def congruence(h, a, _mm=mm):
        return _mm(_mm(h, a), h)

    def derivative(w, dchi_raw, _mm=mm):
        return _mm(_mm(w, pref * dchi_raw), w)

    def bodies(solve, _mm=mm):
        from .w_isdf import dyson_sym_pair, dyson_sym_wc

        def wc(h, chi_raw):
            return dyson_sym_wc(root(h), chi_raw, n=n, pref=pref, mm=_mm, solve=solve)

        def pair(h, chi_raw, dchi_raw):
            return dyson_sym_pair(root(h), chi_raw, dchi_raw, n=n, pref=pref, mm=_mm, solve=solve)

        def pair_v(h, v, chi_raw, dchi_raw):
            return dyson_sym_pair(root(h), chi_raw, dchi_raw, n=n, pref=pref, mm=_mm, solve=solve, v=v)

        if volume is None:
            resident = (0,) if backend == "off" else ()
            resident_v = (0, 1) if backend == "off" else ()
            out = {"value": (wc, 2, 1, (), "face", (1,))}
            for layout in (("face", "batch") if backend == "off" else ()):
                out["pair:" + layout] = (pair, 3, 2, resident, layout, (1, 2))
                out["pair_v:" + layout] = (pair_v, 4, 2, resident_v, layout, (2, 3))
            return out

        def infinity(v, contact):
            identity = jnp.broadcast_to(jnp.eye(n, dtype=v.dtype), v.shape)
            return solve(identity + _mm(v, jnp.broadcast_to(volume * contact, v.shape)), v.copy())

        def w_minus_v(v, chi_raw, contact):
            chi = pref * chi_raw - volume * contact
            identity = jnp.broadcast_to(jnp.eye(n, dtype=v.dtype), chi.shape)
            return solve(identity - _mm(v, chi), v.copy()) - v

        def photon_pair(v, chi_raw, dchi_raw, contact, constant):
            value = w_minus_v(v, chi_raw, contact) - constant
            return value, derivative((value + constant) + v, dchi_raw, _mm=_mm)

        def photon_moments(v, a0, a1, o0, o1, contact):
            winf = infinity(v, contact)
            coefficients = (o0, a0, o1, a1)
            result = []
            for k, coefficient in enumerate(coefficients):
                rhs = _mm(coefficient, winf)
                for i in range(k):
                    rhs = rhs + _mm(coefficients[i], result[k - i - 1])
                result.append(_mm(winf, rhs))
            return (winf - v, *(0.5 * c for c in result))

        return {"value": (w_minus_v, 3, 1, (), "face", ()),
                "pair:face": (photon_pair, 5, 2, (), "face", ()),
                "moments": (photon_moments, 6, 5, (), "face", ())}

    def program_for(name, solve, q_chunk=None):
        body, inputs, outputs, resident, layout, donate = bodies(solve)[name]
        if q_chunk is not None and backend != "off":
            body = _chunked_face_body(body, int(q_chunk), outputs, donate)
        return program(inputs, outputs, resident, layout, donate)(body)

    def program_for_local(name):
        body, _inputs, _outputs, _resident, layout, _donate = bodies(solve_local, _mm=mm_local)[name]
        return _local_staged(body, resident=(), layout=layout)

    local = ({name: program_for(name, solve_local) for name in bodies(solve_local)}
             if backend == "off" else None)
    names = tuple(bodies(None))

    if volume is None:
        def _moments_body(_mm):
            def _fn(h, a0, a1):
                h = root(h)
                b0 = congruence(h, a0, _mm=_mm)
                b1 = congruence(h, a1, _mm=_mm)
                return (0.5 * congruence(h, b0, _mm=_mm),
                        0.5 * congruence(h, b1 + _mm(b0, b0), _mm=_mm))
            return _fn

        def _ordered_recurrence(h, x0, x1, x2, x3, _mm):
            c0 = x0
            c1 = x1 + _mm(x0, c0)
            c2 = x2 + _mm(x0, c1) + _mm(x1, c0)
            c3 = x3 + _mm(x0, c2) + _mm(x1, c1) + _mm(x2, c0)
            return (0.5 * congruence(h, c0, _mm=_mm),
                    0.5 * congruence(h, c1, _mm=_mm),
                    0.5 * congruence(h, c2, _mm=_mm),
                    0.5 * congruence(h, c3, _mm=_mm))

        def _ordered_moments_body(_mm):
            def _fn(h, a0, a1, o0, o1):
                h = root(h)
                return _ordered_recurrence(
                    h, congruence(h, o0, _mm=_mm), congruence(h, a0, _mm=_mm),
                    congruence(h, o1, _mm=_mm), congruence(h, a1, _mm=_mm), _mm)
            return _fn

        def _ordered_moments_tail_body(_mm):
            def _fn(h, x0, x1, o1, a1):
                h = root(h)
                return _ordered_recurrence(
                    h, x0, x1, congruence(h, o1, _mm=_mm), congruence(h, a1, _mm=_mm), _mm)
            return _fn

        _nosolve_specs = {
            "slope": (lambda _mm: lambda h, wc, dchi_raw: derivative(wc + _mm(root(h), root(h)), dchi_raw, _mm=_mm), 3, 1, (2,)),
            "slope_v": (lambda _mm: lambda v, wc, dchi_raw: derivative(wc + v, dchi_raw, _mm=_mm), 3, 1, (2,)),
            "moments": (_moments_body, 3, 2, (1, 2)),
            "ordered_moments": (_ordered_moments_body, 5, 4, (1, 2, 3, 4)),
            "term": (lambda _mm: lambda h, chi: congruence(root(h), chi, _mm=_mm), 2, 1, (1,)),
            "ordered_moments_tail": (_ordered_moments_tail_body, 5, 4, (1, 2, 3, 4)),
        }
    else:
        _nosolve_specs = {
            "slope": (lambda _mm: lambda v, wc, dchi_raw: derivative(wc + v, dchi_raw, _mm=_mm), 3, 1, ()),
        }

    _nosolve_face = {}

    def _face_nosolve(name):
        if name not in _nosolve_face:
            fn_factory, nin, nout, donate = _nosolve_specs[name]
            _nosolve_face[name] = program(nin, nout, donate=donate)(fn_factory(mm))
        return _nosolve_face[name]

    slope = _face_nosolve("slope")
    if volume is not None:
        moments = None
    elif ordered:
        moments = SimpleNamespace(
            fused=_face_nosolve("ordered_moments"),
            term=_face_nosolve("term"),
            tail=_face_nosolve("ordered_moments_tail"),
        )
    else:
        moments = _face_nosolve("moments")

    def nosolve_for(name, use_local: bool):
        if use_local:
            return _LocalDysonVariant(_local_staged(_nosolve_specs[name][0](mm_local), layout="face"))
        return _face_nosolve(name)

    def bind(ledger):
        lu = (plan("solve_lu", mesh_xy, backend=backend, n=n, batched_route=route)
              if backend == "off" else None)
        progs = local or {name: _Decided(key, name, ledger) for name in names}
        pairs = {k.split(":", 1)[1]: v for k, v in progs.items() if k.startswith("pair:")}
        pairs_v = {k.split(":", 1)[1]: v for k, v in progs.items() if k.startswith("pair_v:")}
        resident = backend == "off" and volume is None
        slope_v = (
            None if volume is not None
            else (
                _LocalOrFaceProgram(key, "slope_v", "bank.dispatch.sample_slope", ledger)
                if backend == "distributed"
                else _face_nosolve("slope_v")
            )
        )
        dyson = SimpleNamespace(value=progs["value"], pair=pairs.get, pair_v=pairs_v.get,
                                slope_v=slope_v,
                                place=(lambda h: batch_layout(h, mesh_xy)) if resident else (lambda h: h))
        if "moments" in progs:
            bound_moments = progs["moments"]
        elif backend == "distributed" and volume is None:
            if ordered:
                bound_moments = SimpleNamespace(
                    fused=_LocalOrFaceProgram(key, "ordered_moments", "bank.dispatch.moment_dyson", ledger),
                    term=_LocalOrFaceProgram(key, "term", "bank.dispatch.moment_dyson", ledger),
                    tail=_LocalOrFaceProgram(key, "ordered_moments_tail", "bank.dispatch.moment_dyson", ledger),
                )
            else:
                bound_moments = _LocalOrFaceProgram(key, "moments", "bank.dispatch.moment_dyson", ledger)
        else:
            bound_moments = moments
        return dyson, bound_moments, lu

    def bind_slope(ledger):
        if backend == "distributed":
            return _LocalOrFaceProgram(key, "slope", "bank.dispatch.sample_slope", ledger)
        return slope

    return SimpleNamespace(
        program_for=program_for,
        program_for_local=program_for_local,
        nosolve_for=nosolve_for,
        bind=bind,
        bind_slope=bind_slope,
        slope=slope,
        moments=moments,
    )


@dataclass(frozen=True, eq=False)
class PhotonEndpoints:
    """The four-current stream's endpoints: two families' raw-parent faces."""
    families: object
    mun: tuple
    nmu: tuple
    enk: jax.Array

    @property
    def n(self) -> int:
        return int(self.families.layout.packed_extent)

    @property
    def fixed(self) -> tuple:
        return (self.mun, self.nmu, self.enk)


def prepare_photon_carriers(wfns, wfns_transverse, mu_bases, *, mesh_xy, layout):
    """Bind the charge and current families' raw-parent faces for the one response stream."""
    from .photon_layout import PhotonBasisLayout, PhotonFamilies
    from .w_isdf import _require_current_chi_endpoints

    left, right = _require_current_chi_endpoints(wfns, wfns_transverse)
    for name in ("irr_idx", "sym_idx", "k_parent_frac", "spin_action_full"):
        if not np.array_equal(getattr(left.plan, name), getattr(right.plan, name)):
            raise ValueError("GATE response_vertex: endpoint parent actions disagree")
    if not np.array_equal(np.asarray(wfns.enk), np.asarray(wfns_transverse.enk)):
        raise ValueError("GATE response_vertex: endpoint energies disagree")
    if not np.array_equal(np.asarray(wfns.occ), np.asarray(wfns_transverse.occ)):
        raise ValueError("GATE response_vertex: endpoint occupations disagree")
    for carrier, basis in zip((left, right), mu_bases):
        if int(carrier.plan.n_centroid_packed) != int(basis.n_packed):
            raise ValueError(
                "GATE response_vertex: a family's parent plan and centroid basis "
                f"disagree on the packed extent ({carrier.plan.n_centroid_packed} vs {basis.n_packed})")
    packed = PhotonBasisLayout.from_centroid_extents(
        mu_bases[0].n_packed, mu_bases[1].n_packed, mesh_xy, packed=True)
    same_order = (all(basis.is_identity for basis in mu_bases)
                  and packed.carrier_extents == layout.carrier_extents)
    families = PhotonFamilies(
        plans=(left.plan, right.plan),
        packed_layout=layout if same_order else packed, layout=layout,
        bases=None if same_order else tuple(mu_bases))
    return PhotonEndpoints(families, (left.psi_mun, right.psi_mun),
                           (left.psi_nmu, right.psi_nmu), left.enk)


@lru_cache(maxsize=8)
def _tt_only(mesh_xy, width):
    """Zero the charge rows/columns [:width] of each rank's face tile."""
    from jax import shard_map

    def zero_charge(x):
        return x.at[:, :width, :].set(0).at[:, :, :width].set(0)

    return jax.jit(shard_map(zero_charge, mesh=mesh_xy, in_specs=P(None, "x", "y"),
                             out_specs=P(None, "x", "y"), check_vma=False))


def photon_static_contact(wfns, meta, *, mesh_xy, layout, vertex,
                          occupation_state, sample_plan, execute, receipt):
    r"""Build the TT Ward contact ``Pi_FD(0,0)``, with ``Pi_grid`` and centroid D, once per bank."""
    from .static_gauge_response import (fermi_dirac_current_drude,
                                         photon_diagonal_current_faces)
    from .w_isdf import _w_solve_pref_scalar, matsubara_rule

    energy, f, u, _, census = response_weights(wfns, meta)
    live = np.broadcast_to(
        np.arange(energy.shape[1])[None, :] < census["band_stop"] - census["band_start"],
        energy.shape,
    )
    if occupation_state is not None:
        if not np.array_equal(np.asarray(occupation_state.f_kn), np.asarray(wfns.occ)):
            raise ValueError("GATE photon_contact_state: bank and FD occupations differ")
        beta, mu, _, rule = matsubara_rule(wfns, occupation_state, (0,),
            rel_tol=sample_plan["bank_rule_tolerance"])
        kernel, fixed = response_stream(wfns, meta, mesh_xy=mesh_xy,
            q_ids=(0,), n_outputs=1, pair_mode="kms_static", vertex=vertex)
        live_rows = stream_weights(wfns, live, mesh_xy)
        raw = execute(kernel, (jnp.asarray(rule["t"]), jnp.asarray(rule["weights"]),
            *fixed, live_rows, live_rows, jnp.asarray([beta, mu])), "static_reference",
            runtime_bytes=_stream_scratch(wfns, meta, mesh_xy, vertex))
        currents = photon_diagonal_current_faces(vertex, mesh_xy=mesh_xy,
            layout=layout, wfn_layout=wfns.layout)
        currents = (currents[0] * jnp.asarray(live)[:, None, :],
                    currents[1] * jnp.asarray(live)[:, :, None])
        census_state = sample_plan["census"]
        drude = fermi_dirac_current_drude(currents, occupation_state,
            state_capacity=census_state["state_capacity"], cell_volume=meta.cell_volume,
            kweights=census_state["k_weights"], mesh_xy=mesh_xy)[None]
        receipt["static_rule"] = rule["certificate"]
        count = len(rule["t"])
    else:
        if np.any((f != 0) & (f != 1)):
            raise ValueError("GATE photon_contact_state: fractional bank needs its FD state")
        from .minimax_screening import solve_laplace_minimax_interval
        lo, hi = float(energy[f != 0].max()), float(energy[u != 0].min())
        gap = hi - lo
        if gap <= 0:
            raise ValueError("GATE photon_contact_state: gapless state needs FD occupations")
        quad = solve_laplace_minimax_interval(gap,
            float(energy[u != 0].max() - energy[f != 0].min()),
            target_error=sample_plan["bank_rule_tolerance"])
        kernel, fixed = response_stream(wfns, meta, mesh_xy=mesh_xy,
            q_ids=(0,), n_outputs=1, pair_mode="laplace_ordered", vertex=vertex)
        projections = np.stack((-quad.alpha * np.exp(-gap * quad.tau), np.zeros_like(quad.tau)))
        raw = execute(kernel, (jnp.asarray(quad.tau), jnp.asarray(projections, dtype=jnp.complex128), *fixed,
            stream_weights(wfns, np.stack((f, np.zeros_like(f))), mesh_xy),
            stream_weights(wfns, np.stack((u, np.zeros_like(u))), mesh_xy),
            jnp.asarray([lo, hi])), "static_reference",
            runtime_bytes=_stream_scratch(wfns, meta, mesh_xy, vertex))
        drude = jnp.zeros((1, layout.packed_extent, layout.packed_extent), complex,
                          device=NamedSharding(mesh_xy, P(None, "x", "y")))
        receipt["static_rule"] = dict(provenance=quad.provenance, max_error=quad.max_error)
        count = len(quad.tau)
    width = layout.carrier_extent(0) // layout.mesh_side
    pi_fd = _tt_only(mesh_xy, width)(raw[:, 0] * (_w_solve_pref_scalar(meta) / float(meta.cell_volume)))
    pi_grid = pi_fd + drude
    contact = pi_fd
    receipt["correlation_count"] += count
    receipt["contact"] = dict(equation="Pi_FD(0,0)=Pi_grid(0,0)-D", diagonal_reference="Pi_grid=Pi_FD+D",
        units="physical response density, 1/Omega", scope="built once for this bank state")
    return pi_grid, drude, contact


def _bank_context(wfns, meta, sym, bank_io, mesh_xy, *, census=None):
    """Authenticate A/B's existing scratch transaction and physical state."""
    from file_io.tangential_store import (charge_representation,
                                           validate_tangential_bank)

    if not charge_representation(meta) and "photon_v" not in bank_io:
        raise ValueError("GATE response_representation: want an authenticated "
                         "scalar, two-component, or four-component charge carrier")
    header = validate_tangential_bank(bank_io["path"],
        expected_identity=bank_io["identity"], mesh_xy=mesh_xy)
    qids = np.asarray(sym.q_irr_full_idx, dtype=np.int64)
    if not np.array_equal(qids, header["q_irr_full_idx"]):
        raise ValueError("GATE response_q_identity: scratch parent order differs")
    authenticate_coulomb(bank_io, qids)
    if census is None:
        _, _, _, _, census = response_weights(wfns, meta)
    for name, census_key in (("energies", "energy_sha256"),
                             ("occupations", "occupation_sha256")):
        if bank_io["identity"][name] != census[census_key]:
            raise ValueError(f"GATE response_state_identity: stale {name}")
    return header, qids, census


def operator_digest(values, mesh_xy, *, cache=True):
    """A device digest of an operator ``[nq, n, m]``, the same at every P.

    Face-divisible operators use their distributed faces. A logical ragged
    SC carry must already be replicated; disjoint all-P flat tiles hash it
    without gathering or forming a padded matrix. Supports resident
    ``jax.Array`` as well as non-resident :class:`gw.v_source.VSource`
    (``QHostSpill``, ``QDiskSpill``, ``DiskVStaticSource``) via bit-identical
    1-q streaming. Cached entries hold ONLY weak references so temporary or
    released GPU ``jax.Array``s are never pinned in module-global state.
    """
    hit = _OPERATOR_DIGESTS.get(id(values)) if cache else None
    if hit is not None and hit[0] is values:
        return hit[1]
    from gw._bank_coulomb import _cache_operator_digest as _put_weak_digest
    temp_sliced = None
    if not isinstance(values, (np.ndarray, jax.Array)):
        from gw.v_source import VSource
        try:
            v_src = VSource.of(values, mesh_xy=mesh_xy)
        except (TypeError, ValueError):
            v_src = None
        if v_src is not None:
            if not v_src.is_resident:
                eff_mesh = mesh_xy if mesh_xy is not None else v_src.mesh_xy
                if eff_mesh is None:
                    raise ValueError("operator_digest: mesh_xy is required for a non-resident VSource")
                digest = v_src.digest(eff_mesh)
                if cache:
                    _put_weak_digest(_OPERATOR_DIGESTS, values, digest)
                return digest
            if v_src._row_indices is not None:
                eff_mesh = v_src.source.sharding.mesh if mesh_xy is None else mesh_xy
                idx_np = np.asarray(v_src._row_indices, dtype=np.int32)
                ragged_src = bool(
                    (int(v_src.source.shape[1]) % int(eff_mesh.shape["x"]))
                    or (int(v_src.source.shape[2]) % int(eff_mesh.shape["y"]))
                )
                if idx_np.size == 0 or (ragged_src and v_src.source.sharding.is_fully_replicated):
                    values_arr = v_src.source[idx_np]
                else:
                    values_arr = v_src.read_q_span(0, int(idx_np.size), eff_mesh)
                if values_arr is not v_src.source:
                    temp_sliced = values_arr
            else:
                values_arr = v_src.source
        else:
            values_arr = values
    else:
        values_arr = values
    try:
        mesh = values_arr.sharding.mesh if mesh_xy is None else mesh_xy
        if ((values_arr.shape[1] % int(mesh.shape["x"]) or values_arr.shape[2] % int(mesh.shape["y"]))
                and not values_arr.sharding.is_fully_replicated):
            raise ValueError("operator_digest: a ragged matrix must already be replicated; no gather is allowed")
        words = np.asarray(_operator_digest_program(mesh, tuple(values_arr.shape))(values_arr))
        witness = "".join(f"{int(word):016x}" for word in words)
        digest = hashlib.sha256(f"operator-mix128-v1:{tuple(values_arr.shape)}:{witness}".encode()).hexdigest()
    finally:
        if temp_sliced is not None and isinstance(temp_sliced, jax.Array) and not temp_sliced.is_deleted():
            temp_sliced.delete()
    if cache:
        _put_weak_digest(_OPERATOR_DIGESTS, values, digest)
    return digest


#: Matrices the dense programs take on the mesh beside their operands, which the ledger holds already: 6 for a
#: sample and 7.5 for the moments (compiled with 20,000 centroids on 4 A100 and with 50,000 on 16).
_FACE_WORK_MATRICES = 8


def dense_layout(meta, config, mesh_xy, n, parents=None):
    """The bank's dense algebra layout for ``parents`` matrices (None: at least one per rank): 'local', whole
    parents per rank, or 'distributed', the faster one that fits the shared ledger."""
    del config
    from distrib_la import mesh_is_faster
    from .tangential_execution import whole_parent_execution
    whole = 16 * int(n) * int(n)
    execution, _, _ = whole_parent_execution(
        lambda e: (0, _WHOLE_PARENT_MATRICES * whole if e == "local" else
                   -(-_FACE_WORK_MATRICES * whole // int(mesh_xy.size))),
        ledger=meta.tangential_capacity, whole=int(n),
        mesh_first=parents is not None and mesh_is_faster("solve_lu", parents, n, mesh_xy))
    return "local" if execution == "local" else "distributed"


def _reserve(meta, stage, resident, workspace=0, runs_in=None, book=True):
    """Reserve an actual-batch footprint in the shared ledger."""
    ledger = meta.tangential_capacity
    if (not book and stage not in ledger.live_stages
            and hasattr(ledger, "reserve_ephemeral")):
        row = ledger.reserve_ephemeral(
            stage,
            resident_bytes_per_rank=int(resident),
            workspace_bytes_per_rank=int(workspace),
            concurrent_with=ledger.live_stages,
            runs_in=runs_in,
        )
        return stage, row
    name = f"{stage}:{len(ledger.entries)}"
    row = ledger.reserve(name, resident_bytes_per_rank=int(resident),
                         workspace_bytes_per_rank=int(workspace),
                         concurrent_with=ledger.live_stages, runs_in=runs_in, book=book)
    return name, row


def _reserve_line_choice(meta, resident, workspace):
    """Admit the choice of directions of one line sample; returns the stage the solves before it lie beside:
    its panels alone, because its working space comes after them."""
    _reserve(meta, "line_selection", resident, workspace, book=False)
    return _reserve(meta, "line_panels", resident, book=False)[0]


@lru_cache(maxsize=32)
def response_dense_workspace(mesh_xy, n, batch, layout, *, with_eigh, eigh_plan=None):
    """Query the providers of the actual bank programs, before allocation."""
    from distrib_la import plan, workspace_bytes_per_rank
    is_local = (layout == "local")
    route = "batch_reshard" if is_local else "auto"
    policy = plan("eigh", mesh_xy, n=n,
        backend="off" if is_local else "distributed",
        batched_route=route)
    gemm = workspace_bytes_per_rank(policy, "gemm", ((batch, n, n), (batch, n, n)), np.complex128)
    if with_eigh:
        eig_policy = (eigh_plan if eigh_plan is not None else
                      plan("eigh", mesh_xy, n=n, backend="distributed", batched_route="auto")
                      if is_local else policy)
        eig = workspace_bytes_per_rank(eig_policy, "eigh", ((batch, n, n),), np.complex128, checked=True)
    else:
        eig = 0
    return dict(gemm=gemm, eigh=eig, total=gemm + eig,
                scope="actual-shape ISERV query; GEMM persistent plus concurrent eigh scratch")


def _compiled(
    kernel,
    args,
    *,
    ahead=False,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
):
    """``kernel.lower(*args).compile()`` once per kernel and argument signature, per process."""
    state = _STREAM_PROGRAMS.get(kernel)
    if state is not None:
        if ahead:
            return _resolve_stream_program(
                state, args, ahead=True, stage_plan=stage_plan, room_bytes=room_bytes,
            )
        kernel = _resolve_stream_program(
            state, args, stage_plan=stage_plan, room_bytes=room_bytes,
        )
    if isinstance(kernel, (_Decided, _LocalOrFaceProgram)):
        kernel = kernel.resolve(*args)
    return _program_compiled(kernel, args, ahead=ahead)


_COMPILED_TRACED_CONTEXTS: dict = {}


def _program_compiled(kernel, args, *, ahead=False):
    """The one executable cache, after any program placement decision."""
    from common.jax_compile_cache import compile_ahead
    import distrib_la
    key = (kernel, jax.tree.structure(args), tuple(
        (tuple(x.shape), str(x.dtype), getattr(x, "sharding", None))
        if hasattr(x, "shape") else x for x in jax.tree.leaves(args)))
    future = _COMPILED.get(key)
    if future is None:
        with distrib_la.record_traced_contexts() as traced_ctxs:
            future = compile_ahead(kernel, *args)
        _COMPILED[key] = future
        if traced_ctxs:
            _COMPILED_TRACED_CONTEXTS[key] = tuple(traced_ctxs)
        else:
            _COMPILED_TRACED_CONTEXTS.pop(key, None)
        from .w_isdf import _release_evicted_programs
        _release_evicted_programs()
    if ahead:
        return future
    ex = future.result()
    ctxs = _COMPILED_TRACED_CONTEXTS.get(key)
    if ctxs and not hasattr(ex, "_contexts"):
        from runtime.aot_memory import _LazyTracedContextExecutable
        ex = _LazyTracedContextExecutable(ex, ctxs)
    return ex


def _bank_execution(
    meta, mesh_xy, receipt, config, *, photon=False,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
):
    """Compile and admit new dense work; stream outputs are reserved by batch."""
    def execute(kernel, args, stage, runtime_bytes=0):
        meta.tangential_capacity.at_phase()
        if isinstance(kernel, (_Decided, _LocalOrFaceProgram)):
            kernel = kernel.resolve(*args)
        with timing.section('bank.compile.' + stage, announce=True):
            started = time.monotonic()
            executable = _compiled(kernel, args, stage_plan=stage_plan)
            receipt["seconds"]["compilation"] = (receipt["seconds"].get("compilation", 0.)
                + time.monotonic() - started)
        with timing.section('bank.admission.' + stage, announce=True):
            from lxkit import memory as allocator
            from runtime.aot_memory import compiled_new_bytes
            memory = executable.memory_analysis()
            if memory is None:
                raise ValueError("GATE response_capacity: compiled memory unavailable")
            stream = stage in ("real_time", "laplace", "windowed", "direct", "moment_correlation", "static_reference")
            new = compiled_new_bytes(executable) + int(runtime_bytes)
            lu = None
            if stream:
                _, row = _reserve(meta, stage + "_temporaries", 0,
                                  memory.temp_size_in_bytes + int(runtime_bytes),
                                  runs_in="bank.dispatch." + stage, book=False)
            else:
                layout = getattr(kernel, "dense_layout", None) or dense_layout(
                    meta, config, mesh_xy, args[0].shape[-1], args[0].shape[0])
                native = response_dense_workspace(mesh_xy, args[0].shape[-1], args[0].shape[0], layout,
                    with_eigh=(stage == "coulomb_sqrt" and not isinstance(kernel, _LocalCoulombProgram)),
                    eigh_plan=getattr(kernel, "eigh_plan", None))
                if stage == "coulomb_sqrt" and isinstance(kernel, _LocalCoulombProgram):
                    from distrib_la import local_eigh_workspace as _local_eigh_ws
                    _loc_b = -(-int(args[0].shape[0]) // max(1, int(mesh_xy.size)))
                    _loc_eigh = int(_local_eigh_ws(
                        mesh_xy, _loc_b, int(args[0].shape[-1]), args[0].dtype, batched=True,
                    ))
                    native = dict(
                        native,
                        eigh=int(native.get("eigh", 0)) + _loc_eigh,
                        total=int(native["total"]) + _loc_eigh,
                    )
                receipt.setdefault("native_queries", []).append(dict(stage=stage, **native))
                new += native["total"]
                lu = getattr(kernel, "lu", None)
                lu = lu if lu is not None and getattr(lu, "supports_chunk_room", False) else None
                if lu is not None:
                    from distrib_la import lu_workspace_query
                    ledger, n_lu = meta.tangential_capacity, int(args[0].shape[-1])
                    room = max(0, ledger.room_bytes_per_rank(ledger.live_stages) - new)
                    try:
                        lu.chunk_room(n_lu, n_lu, 0)
                        cap = allocator.bucket(room - lu_workspace_query(mesh_xy, n_lu, n_lu, np.complex128, 0, lu.budget_bytes))
                        lu.chunk_room(n_lu, n_lu, cap)
                        new += lu_workspace_query(mesh_xy, n_lu, n_lu, np.complex128, cap, lu.budget_bytes)
                    except BaseException:
                        lu.chunk_room(n_lu, n_lu, None)
                        raise
            try:
                if not stream:
                    _, row = _reserve(meta, stage, 0, new,
                                      runs_in="bank.dispatch." + stage, book=False)
                receipt["memory"].append(row)
                allocator.book(allocator.priced(new, f"bank {stage} program (temporaries + outputs - aliases, "
                    "run-time, dense and LU workspace)", increment=True), stage="bank.dispatch." + stage)
                receipt["compiled"].append(dict(stage=stage,
                    arguments=memory.argument_size_in_bytes, outputs=memory.output_size_in_bytes,
                    temporaries=memory.temp_size_in_bytes,
                    aliases=memory.alias_size_in_bytes,
                    runtime=int(runtime_bytes),
                    inherited_stream=False,
                    stream_temporaries_admitted=stream))
            except BaseException:
                if lu is not None:
                    lu.chunk_room(n_lu, n_lu, None)
                raise
        with timing.section('bank.dispatch.' + stage, announce=stream,
                            label=f"tangential bank {stage} dispatch"):
            started = time.monotonic()
            try:
                result = executable(*args)
                if hasattr(kernel, "finish"):
                    result = kernel.finish(args, result)
            finally:
                if lu is not None:
                    lu.chunk_room(n_lu, n_lu, None)
            receipt["seconds"][stage + "_dispatch"] = receipt["seconds"].get(stage + "_dispatch", 0.) + time.monotonic() - started
        return result
    execute._receipt = receipt
    return execute


def _receipt(stage, census, bank_io):
    """Start an incomplete, state-bound A/B execution receipt."""
    return dict(schema="lorrax.response-bank.v1", stage=stage,
        identity=dict(bank_io["identity"]), census=census,
        job=os.getenv("SLURM_JOB_ID"), step=os.getenv("SLURM_STEP_ID"),
        coulomb_identity=dict(bank_io["coulomb"]), seconds={}, memory=[],
        completion=False, correlation_count=0, batches=[], compiled=[],
        native_accumulator_workspace_bytes=0,
        native_workspace_status="NOT_MEASURED",
        native_workspace_reason="other external native allocations excluded from compiler/JAX allocator counts",
        peak_bytes=None, peak_reason="execution has not completed",
        moment_convention="S_m = 2 M_(2m+1) in physical coordinates",
        units={"Wc": "Ry", "dWc_ds": "Ry^-1", "M1": "Ry^3", "M3": "Ry^5"})


def _finish_receipt(receipt, meta, header, started):
    _resolve_reciprocity(receipt)
    roots = receipt.pop("_trim_roots", {})
    if roots:
        values = np.asarray(jnp.stack(list(roots.values())))
        receipt["trim_coulomb_root_gauge"] = {str(q): float(v) for q, v in zip(roots, values)}
    pending = receipt.pop("_trim_fields", [])
    if pending:
        defects = np.asarray(jnp.stack([fields for _, _, _, fields in pending]))
        receipt["trim_input_gauge"] = [
            dict(q_parent=q, q_full=full, sample=sample, Wc=float(w), dWc_ds=float(dw))
            for (q, full, sample, _), (w, dw) in zip(pending, defects)]
    receipt["seconds"]["total"] = time.monotonic() - started
    receipt["bank_complete"] = bool(header["complete"])
    receipt["capacity"] = meta.tangential_capacity.receipt()
    stats = [d.memory_stats() for d in jax.local_devices()]
    local_peak = max((v.get("peak_bytes_in_use", 0) for v in stats if v), default=0)
    from common.collectives import all_gather_processes
    peak = int(np.max(all_gather_processes(np.asarray(local_peak, dtype=np.int64))))
    receipt["peak_bytes"] = peak or None
    receipt["peak_reason"] = "maximum JAX allocator high-water bytes across ranks; inherited arrays included, external native allocations excluded"
    receipt["plan_hash"] = header["bank_plan_digest"]
    return receipt


def _self_negative(q_full, meta):
    """True where q = -q on the canonical C-ordered full grid (a TRIM parent)."""
    grid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    return all((2 * int(i)) % n == 0 for i, n in zip(np.unravel_index(q_full, grid), grid))


@jax.jit
def _census_scalars(chi, w, w_even):
    def mx(a):
        return jnp.max(jnp.abs(a))
    sym = 0.5 * (chi + chi.T)
    odd = 0.5 * (chi - chi.T)
    return jnp.stack([mx(odd) / mx(sym),
                      jnp.linalg.norm(odd) / jnp.linalg.norm(sym),
                      mx(chi - chi.conj().T) / mx(chi),
                      mx(w - w.conj().T) / mx(w),
                      mx(w_even - w_even.conj().T) / mx(w_even),
                      mx(w - w.T) / mx(w)])


@lru_cache(maxsize=None)
def _reciprocity_rows_kernel(mesh):
    from common.collectives import transpose_xy

    @jax.jit
    def kernel(value, rows):
        sub = jnp.take(value, rows, axis=0)
        defect = jnp.max(jnp.abs(sub - transpose_xy(sub, mesh)), axis=(-2, -1))
        scale = jnp.max(jnp.abs(sub), axis=(-2, -1))
        return defect / jnp.where(scale > 0, scale, 1)
    return kernel


def _reciprocity_census_batch(receipt, value, trim_parents, qids, q0, u_ry, mesh_xy):
    """Record reciprocity defects for all TRIM parents of one real support in one call."""
    from common.collectives import device_put_process_local_cached
    rel = np.asarray([iq - q0 for iq in trim_parents], dtype=np.int32)
    idx = device_put_process_local_cached(rel, NamedSharding(mesh_xy, P()))
    scalars = _reciprocity_rows_kernel(mesh_xy)(value, idx)
    entries = [(dict(q_parent=int(iq), q_full=int(qids[iq]), u_ry=float(u_ry)), i)
               for i, iq in enumerate(trim_parents)]
    receipt.setdefault("_reciprocity_pending", []).append((scalars, entries))


@lru_cache(maxsize=None)
def _trim_field_program(mesh):
    from common.collectives import transpose_xy

    @jax.jit
    def measure(w, dw):
        def defect(a):
            return (jnp.linalg.norm(a - transpose_xy(a, mesh)) /
                    jnp.maximum(jnp.linalg.norm(a), jnp.finfo(jnp.float64).tiny))
        return jnp.stack((defect(w), defect(dw)))
    return measure


def _reciprocity_census(receipt, value, z_batch, q_full, parent, meta):
    """Record ``max|W_q(z) - W_q(z)^T| / max|W_q(z)|`` at real supports of a TRIM parent."""
    if not _self_negative(int(q_full), meta):
        return
    points = np.asarray(z_batch)
    rows = [i for i, z in enumerate(points) if z.real == 0.0]
    if not rows:
        return
    from common.collectives import device_put_process_local_cached, xy_tile_mesh
    mesh = xy_tile_mesh(value)
    idx = device_put_process_local_cached(np.asarray(rows, dtype=np.int32), NamedSharding(mesh, P()))
    receipt.setdefault("_reciprocity_pending", []).append(
        (_reciprocity_rows_kernel(mesh)(value, idx),
         [(dict(q_parent=int(parent), q_full=int(q_full), u_ry=float(points[i].imag)), k)
          for k, i in enumerate(rows)]))


def _resolve_reciprocity(receipt):
    """The pending reciprocity defects as receipt rows, read back in one transfer."""
    pending = receipt.pop("_reciprocity_pending", None)
    if not pending:
        return
    arrays = jax.device_get([values for values, _ in pending])
    rows = receipt.setdefault("reciprocity_real_supports", [])
    for values, (_, entries) in zip(arrays, pending):
        flat = np.asarray(values).ravel()
        for entry, i in entries:
            rows.append(dict(entry, defect=float(flat[i])))


@lru_cache(maxsize=8)
def _symmetric_part(mesh, sharding):
    """(c + c^T)/2 of an all-mesh tile, once per mesh and output placement."""
    from common.collectives import transpose_xy

    def symmetrize(c):
        return 0.5 * (c + transpose_xy(c, mesh))
    return jax.jit(symmetrize, out_shardings=sharding)


@lru_cache(maxsize=8)
def _symmetrize_trim_face_program(mesh, tol: float = 1.0e-7):
    """Project out numerical LU transpose noise ``0.5 * (W + W^T)`` on verified complex-symmetric TRIM ``FACE`` tiles.

    Per q-row, replaces ``W`` with ``0.5 * (W + W^T)`` strictly when
    ``max|W - W^T| <= tol * max|W|`` (eliminating ``~1e-12..1e-10`` LU solve
    asymmetry that otherwise floors Takagi rSVD certification below ``1e-13``)
    while leaving genuinely non-symmetric / non-TRS operators untouched.
    """
    from jax.sharding import NamedSharding, PartitionSpec as P
    from lxkit import to_transpose_partner

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    face = P(None, "x", "y")
    face_sh = NamedSharding(mesh, face)

    def _local(w_loc):
        if px != py:
            return w_loc
        w_t = jnp.swapaxes(w_loc if px == 1 else to_transpose_partner(w_loc, px), -1, -2)
        fin = jax.lax.pmin(
            jnp.all(jnp.isfinite(w_loc), axis=(-2, -1)).astype(jnp.int32), ("x", "y"),
        ).astype(jnp.bool_)
        scale = jax.lax.pmax(jnp.max(jnp.abs(w_loc), axis=(-2, -1)), ("x", "y"))
        diff = jax.lax.pmax(jnp.max(jnp.abs(w_loc - w_t), axis=(-2, -1)), ("x", "y"))
        ok = fin & jnp.isfinite(scale) & jnp.isfinite(diff) & (diff <= float(tol) * jnp.maximum(scale, 1.0e-30))
        return jnp.where(ok[:, None, None], 0.5 * (w_loc + w_t), w_loc)

    return jax.jit(
        jax.shard_map(_local, mesh=mesh, in_specs=(face,), out_specs=face, check_vma=False),
        out_shardings=face_sh,
        donate_argnums=(0,),
    )


@lru_cache(maxsize=8)
def _symmetrize_trim_batch_program(mesh, tol: float = 1.0e-7):
    """Project out numerical LU transpose noise ``0.5 * (W + W^T)`` on verified complex-symmetric TRIM ``BATCH`` tiles.

    Mirrors :func:`_symmetrize_trim_face_program` for ``P(('x', 'y'), None, None)``
    stacks where each rank holds complete ``(n, n)`` matrices per q-row.
    """
    from jax.sharding import NamedSharding, PartitionSpec as P

    batch = P(("x", "y"), None, None)
    batch_sh = NamedSharding(mesh, batch)

    def _local(w_loc):
        w_t = jnp.swapaxes(w_loc, -1, -2)
        fin = jnp.all(jnp.isfinite(w_loc), axis=(-2, -1))
        scale = jnp.max(jnp.abs(w_loc), axis=(-2, -1))
        diff = jnp.max(jnp.abs(w_loc - w_t), axis=(-2, -1))
        ok = fin & jnp.isfinite(scale) & jnp.isfinite(diff) & (diff <= float(tol) * jnp.maximum(scale, 1.0e-30))
        return jnp.where(ok[:, None, None], 0.5 * (w_loc + w_t), w_loc)

    return jax.jit(
        jax.shard_map(_local, mesh=mesh, in_specs=(batch,), out_specs=batch, check_vma=False),
        out_shardings=batch_sh,
        donate_argnums=(0,),
    )


def _agree_bool_mask(mask, *, site: str = "response_bank.conj_q_mask") -> np.ndarray:
    """Elementwise logical-AND (``pmin``) of a 1-D boolean mask across all processes."""
    from common import collectives as _coll

    m = np.asarray(mask, dtype=np.uint8).reshape(-1)
    if _coll.process_count() <= 1:
        return m.astype(bool)
    gathered = np.asarray(_coll.all_gather_processes(m, site=site))
    return np.all(gathered != 0, axis=0)


def _as_bool_q_mask(val, nq: int, *, field: str) -> np.ndarray:
    if isinstance(val, (list, tuple, np.ndarray)):
        arr = np.asarray(val)
        if arr.ndim == 1 and arr.shape == (nq,) and (nq == 0 or arr.dtype == np.bool_):
            return arr.astype(bool, copy=False)
    raise ValueError(
        f"GATE response_line_panel: got: malformed {field} in resumed bank header; "
        f"want: bool[{nq}]; why: corrupt line-panel metadata corrupts the tangential "
        "Loewner pencil; fix: rebuild the bank"
    )


def _parse_line_panel_mask(lp_hdr: dict, nq: int) -> np.ndarray:
    """Validate persisted ``line_panels`` conjugate-direction metadata and return the sticky ``bool[nq]`` mask."""
    cdir = lp_hdr.get("conjugate_direction", "output")
    if cdir not in ("output", "conj_q"):
        raise ValueError(
            f"GATE response_line_panel: got: malformed conjugate_direction={cdir!r} in resumed "
            "bank header; want: 'output' or 'conj_q'; why: corrupt line-panel metadata corrupts "
            "the tangential Loewner pencil; fix: rebuild the bank"
        )
    by_sample = lp_hdr.get("conj_q_mask_by_sample")
    if by_sample is not None:
        if not isinstance(by_sample, dict):
            raise ValueError(
                "GATE response_line_panel: got: malformed conj_q_mask_by_sample in resumed bank "
                f"header; want: dict[str, bool[{nq}]]; why: corrupt line-panel metadata corrupts "
                "the tangential Loewner pencil; fix: rebuild the bank"
            )
        for sid_k, mask_v in by_sample.items():
            _as_bool_q_mask(mask_v, nq, field=f"conj_q_mask_by_sample[{sid_k!r}]")
    raw = lp_hdr.get("conj_q_mask")
    if raw is not None:
        return _as_bool_q_mask(raw, nq, field="conj_q_mask")
    return np.full(nq, cdir == "conj_q", dtype=bool)


def _reconcile_line_panel_mask(
    header: dict,
    sample: int,
    actual_mask,
    prev_line_mask: np.ndarray | None,
    *,
    p0: int,
    p1: int,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Agree ``actual_mask`` across ranks and reconcile against sticky ``prev_line_mask``.

    Valid ``True -> False`` downgrades record ``conj_q_mask_by_sample`` (backfilling
    committed prior line samples) and downgrade the sticky mask instead of refusing.
    Impossible ``False -> True`` promotions raise ``GATE response_line_panel``.
    Returns ``(agreed_actual_mask, next_sticky_mask, write_sticky_header)``.
    """
    agreed = _agree_bool_mask(actual_mask)
    if prev_line_mask is None:
        return agreed, agreed, True
    promoted = agreed & ~prev_line_mask
    if bool(promoted.any()):
        raise ValueError(
            f"GATE response_line_panel: got: sample {sample} promoted "
            f"conj_q_mask={agreed.tolist()} over prior sticky mask "
            f"{prev_line_mask.tolist()} at q={np.flatnonzero(promoted).tolist()}; "
            "want: monotone non-increasing conj_q_mask across line samples; "
            "why: unexpected False->True promotion violates sticky downgrade "
            "invariance; fix: rebuild the bank"
        )
    lp_hdr = header["line_panels"]
    downgraded = ~agreed & prev_line_mask
    if bool(downgraded.any()):
        by_sample = lp_hdr.setdefault("conj_q_mask_by_sample", {})
        lw_arr = np.asarray(header["line_written"], bool)
        for off in range(p1 - p0):
            prior_sid = str(p0 + off)
            if lw_arr[:, off].any() and prior_sid not in by_sample:
                by_sample[prior_sid] = [bool(v) for v in prev_line_mask]
        by_sample[str(int(sample))] = [bool(v) for v in agreed]
        sticky = prev_line_mask & agreed
        log.warning(
            "response_bank: line sample %d downgraded conj_q_mask to 'output' "
            "at q=%s (sticky for subsequent line samples)",
            int(sample), np.flatnonzero(downgraded).tolist(),
        )
        return agreed, sticky, True
    if "conj_q_mask_by_sample" in lp_hdr:
        lp_hdr["conj_q_mask_by_sample"][str(int(sample))] = [bool(v) for v in agreed]
    return agreed, prev_line_mask, False


def _tr_odd_census(receipt, solve_value, h, chi, value, z, q_full):
    """Measure the time-reversal-odd channel of an ordered bank at q = -q."""
    imaginary = np.flatnonzero(np.real(np.asarray(z)) == 0.0)
    if not imaginary.size:
        return
    v = (h @ h)[0]
    names = ("chi_odd_max_rel", "chi_odd_fro_rel", "chi_hermiticity_rel",
             "w_hermiticity_rel", "w_even_route_hermiticity_rel", "w_transpose_rel")
    from common.collectives import xy_tile_mesh
    symmetric = _symmetric_part(xy_tile_mesh(chi), h.sharding)
    for s in imaginary.tolist():
        sym = symmetric(chi[s:s + 1])
        w_even = v + solve_value(h, sym)[0]
        values = np.asarray(_census_scalars(chi[s], v + value[s], w_even), dtype=np.float64)
        row = dict(q_full=q_full, z_ry=[float(z[s].real), float(z[s].imag)],
                   **{k: float(x) for k, x in zip(names, values)})
        receipt.setdefault("tr_odd_census", []).append(row)
        log.debug("TRBANK tr_odd_census " + " ".join(f"{k}={row[k]}" for k in row))


def _unitary_inversion(plan):
    """The plan's spatial row equal to -1 with a complete centroid map, or ``None``."""
    ops, perm = np.asarray(plan.spatial_ops), np.asarray(plan.sym_perm)
    permitted = set() if plan.sym is None else set(np.asarray(plan.sym.active_symmetry_rows).tolist())
    rows = [r for r in range(int(plan.n_sym_spatial)) if r in permitted
            and np.array_equal(ops[r], -np.eye(3, dtype=ops.dtype)) and np.all(perm[r] >= 0)]
    return rows[0] if rows else None


def _unitary_identity(plan):
    """The plan's spatial identity row (+I, identity centroid map, zero wrap), or ``None``."""
    ops = np.asarray(plan.spatial_ops)
    perm = np.asarray(plan.sym_perm)
    wraps = np.asarray(plan.L_table)
    permitted = set() if plan.sym is None else set(np.asarray(plan.sym.active_symmetry_rows).tolist())
    eye = np.eye(3, dtype=ops.dtype)
    ident_perm = np.arange(perm.shape[1], dtype=perm.dtype)
    for r in range(int(plan.n_sym_spatial)):
        if (r in permitted
                and np.array_equal(ops[r], eye)
                and np.array_equal(perm[r], ident_perm)
                and not np.any(wraps[r])):
            return r
    return None


@lru_cache(maxsize=8)
def _photon_rows_order(families, mesh_xy, to_packed):
    """Cross ``[q, N, N]`` rows between canonical and packed photon orders."""
    from .photon_layout import photon_carry_order
    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    if to_packed:
        def pack_rows(*fields):
            return photon_carry_order(jnp.concatenate(fields)[None], families, mesh_xy, to_packed=True)[0]
        return jax.jit(pack_rows, out_shardings=face)

    def unpack_rows(rows, n_fields):
        return tuple(jnp.split(photon_carry_order(rows[None], families, mesh_xy, to_packed=False)[0], n_fields))
    return jax.jit(unpack_rows, static_argnums=1, out_shardings=face)


@lru_cache(maxsize=16)
def _photon_mirror_zeros(mesh_xy, shape: tuple[int, int, int], dtype):
    """Cached zero-array producer for a single photon Lorentz block."""
    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    shape_t = tuple(int(s) for s in shape)
    return jax.jit(lambda: jnp.zeros(shape_t, dtype=dtype), out_shardings=face)


@lru_cache(maxsize=16)
def _photon_mirror_mix(mesh_xy, n_keys: int):
    """Accumulate one unfolded source block's Lorentz mix into ``n_keys`` class outputs."""
    m = int(n_keys)
    face = NamedSharding(mesh_xy, P(None, "x", "y"))

    def mix(source, weights, is_add, *total):
        w = weights.astype(source.dtype)
        return tuple(
            jnp.where(is_add, t + w[k] * source, w[k] * source)
            for k, t in enumerate(total)
        )

    return jax.jit(
        mix,
        donate_argnums=tuple(range(3, 3 + m)),
        out_shardings=(face,) * m,
    )


def _minus_q_mirror_photon(families, meta, mesh_xy):
    """The four-current ``chi_{-q}`` rows from ``chi_q`` rows by a unitary inversion, or ``None``."""
    from common.collectives import device_put_process_local_cached
    from symmetry_maps import bgw_integer_q_to_fractional, unfold_isdf_operator
    from .photon_layout import _empty, _insert, photon_block_view
    plans, layout = tuple(families.plans), families.packed_layout
    rows = {_unitary_inversion(plan) for plan in plans}
    if len(rows) != 1 or None in rows:
        return None
    inversion = rows.pop()
    sym = plans[0].sym
    action = np.asarray(
        sym.lorentz_action(np.asarray([inversion], dtype=np.int32)), dtype=np.float64,
    )[0]
    if action.shape != (4, 4):
        raise ValueError(f"_minus_q_mirror_photon: expected (4, 4) Lorentz action, got {action.shape}")
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    q_frac = np.asarray(bgw_integer_q_to_fractional(sym.q_irr_kgrid_int, kgrid))
    classes = tuple(tuple((C, D) for C in ((1, 2, 3) if a else (0,))
                          for D in ((1, 2, 3) if b else (0,))) for a in (0, 1) for b in (0, 1))
    rep0 = NamedSharding(mesh_xy, P())
    rep1 = NamedSharding(mesh_xy, P(None))

    def mirror(fields, q0, q1):
        n = (int(q1) - int(q0)) * len(fields)
        irr, ops = np.arange(n, dtype=np.int32), np.full(n, inversion, dtype=np.int32)
        frac = np.tile(q_frac[q0:q1], (len(fields), 1))
        rows = _photon_rows_order(families, mesh_xy, True)(*fields)
        out = _empty(n, layout, mesh_xy, rows.dtype)
        for keys in classes:
            left, right = plans[int(keys[0][0] != 0)], plans[int(keys[0][1] != 0)]
            mix_fn = _photon_mirror_mix(mesh_xy, len(keys))
            total = None
            for idx_k, (C, D) in enumerate(keys):
                source = unfold_isdf_operator(
                    photon_block_view(rows, layout, C, D, mesh_xy), irr_idx=irr, sym_idx=ops,
                    sym_perm=left.sym_perm, L_table=left.L_table,
                    right_sym_perm=right.sym_perm, right_L_table=right.L_table,
                    q_irr_frac=frac, mesh_xy=mesh_xy,
                    n_sym_spatial=int(left.n_sym_spatial),
                    axis_local_sym_perm=left.centroid_local_perm,
                    right_axis_local_sym_perm=right.centroid_local_perm)
                if total is None:
                    zfn = _photon_mirror_zeros(mesh_xy, tuple(int(s) for s in source.shape), source.dtype)
                    total = tuple(zfn() for _ in range(len(keys)))
                w_np = np.asarray([action[a, C] * action[b, D] for a, b in keys], dtype=np.float64)
                w_dev = device_put_process_local_cached(w_np, rep1)
                add_dev = device_put_process_local_cached(np.bool_(idx_k > 0), rep0)
                total = mix_fn(source, w_dev, add_dev, *total)
                del source
            for (C, D), block in zip(keys, total):
                out = _insert(out, block, layout, C, D, mesh_xy)
            del total
        del rows
        return _photon_rows_order(families, mesh_xy, False)(out, len(fields))
    return mirror


def _minus_q_mirror(plan, sym, meta, mesh_xy):
    """``chi_{-q}`` rows from ``chi_q`` rows by a unitary inversion, or ``None``.

    Self-negative parents (``q ≡ -q mod G``, including ``q = 0`` and TRIM points)
    already satisfy ``chi_{-q} ≡ chi_q`` identically and take the unitary identity
    row instead of spatial inversion ``U_{-I}``, matching the unmirrored path
    bit-for-bit without injecting finite-ISDF inversion residuals.
    """
    from symmetry_maps import bgw_integer_q_to_fractional, unfold_isdf_operator
    n_spatial = int(plan.n_sym_spatial)
    inversion = _unitary_inversion(plan)
    if inversion is None:
        return None
    identity = _unitary_identity(plan)
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    q_int = np.asarray(sym.q_irr_kgrid_int, dtype=np.int64)
    q_frac = np.asarray(bgw_integer_q_to_fractional(q_int, kgrid))
    kgrid_arr = np.asarray(kgrid, dtype=np.int64)
    self_neg = np.all((2 * q_int) % kgrid_arr == 0, axis=1)

    def mirror(fields, q0, q1):
        n = int(q1) - int(q0)
        if identity is not None:
            sym_idx = np.where(self_neg[q0:q1], identity, inversion).astype(np.int32)
        else:
            sym_idx = np.full(n, inversion, dtype=np.int32)
        return tuple(unfold_isdf_operator(
            rows, irr_idx=np.arange(n, dtype=np.int32),
            sym_idx=sym_idx,
            sym_perm=plan.sym_perm, L_table=plan.L_table, q_irr_frac=q_frac[q0:q1],
            mesh_xy=mesh_xy, n_sym_spatial=n_spatial,
            axis_local_sym_perm=plan.centroid_local_perm) for rows in fields)
    return mirror


def _spill_line_panels(panels, *, scratch_dir: str | None = None, live_host_bytes: float = 0.0):
    """Spill one line span's GPU panel arrays to host/disk tier so VRAM and Host RAM stay bounded."""
    from common import collectives, q_store
    from common.q_sweep import allocate_q_spill_output
    out = dict(panels)
    try:
        for key in ("panels", "cross"):
            if key in panels and panels[key]:
                spilled_map = {}
                out[key] = spilled_map
                for f, arr in panels[key].items():
                    spec = getattr(getattr(arr, "sharding", None), "spec", None)
                    if (isinstance(arr, jax.Array) and arr.ndim >= 2
                            and (spec is None or len(spec) == 0 or spec[0] is None)):
                        # Each completed put_device commits its pages into Linux RAM before
                        # the next allocate_q_spill_output reads MemAvailable (no Class-4 double-sub).
                        st = allocate_q_spill_output(
                            arr.shape, arr.dtype, arr.sharding,
                            live_host_bytes=float(live_host_bytes),
                            scratch_dir=scratch_dir,
                            tag=f"line_panel_{key}_{f}",
                            as_q_store=True,
                        )
                        try:
                            st.put_device(0, arr, delete=True)
                            if st.tier == "disk":
                                st.flush(agree=True)
                        except BaseException:
                            st.release()
                            raise
                        spilled_map[f] = st
                    else:
                        spilled_map[f] = collectives.spill_to_host(arr, delete=True)
    except BaseException:
        seen_ids: set[int] = set()
        for container in (out, panels):
            for key in ("panels", "cross"):
                for obj in (container.get(key) or {}).values():
                    oid = id(obj)
                    if oid in seen_ids:
                        continue
                    seen_ids.add(oid)
                    if q_store.is_q_store(obj):
                        obj.release()
                    else:
                        collectives.release_host_spill(obj)
        raise
    return out


def _release_line_panels(held):
    """Release any live GPU, host-spilled, or QStore panel arrays inside ``span_panels``."""
    from common import collectives, q_store
    for _, panels in held:
        for key in ("panels", "cross"):
            for arr in (panels.get(key) or {}).values():
                if q_store.is_q_store(arr):
                    arr.release()
                else:
                    collectives.release_host_spill(arr)


def _widest(mesh, held):
    """``[(span, panels)]`` of one line sample with every family's panels zero-padded to widest span."""
    from common import collectives, q_store
    widths = {(key, f): max(p[key][f].shape[-1] for _, p in held)
              for key in ("panels", "cross") for f in held[0][1].get(key, {})}
    for span, panels in held:
        out = dict(panels, **{key: dict(panels[key]) for key in ("panels", "cross") if key in panels})
        restored: list = []
        try:
            for (key, f), width in widths.items():
                arr = out[key][f]
                if q_store.is_q_store(arr):
                    store_ref = arr
                    agree = (store_ref.tier == "disk")
                    try:
                        arr = store_ref.get_device(0, store_ref.n_q, mesh_xy=mesh, consume=True, agree=agree)
                    finally:
                        store_ref.release()
                    restored.append(arr)
                elif collectives.is_host_spill(arr):
                    arr = collectives.restore_from_host(arr, consume=True)
                    restored.append(arr)
                if arr.shape[-1] < width:
                    padded = _pad_columns(mesh, arr.ndim, width)(arr)
                    if arr in restored:
                        collectives.release_host_spill(arr)
                        restored.remove(arr)
                    arr = padded
                    restored.append(arr)
                out[key][f] = arr
            yield span, out
        finally:
            for arr in restored:
                collectives.release_host_spill(arr)


@lru_cache(maxsize=64)
def _pad_columns(mesh, ndim, width):
    spec = NamedSharding(mesh, P(*((None,) * (ndim - 2)), "x", "y"))

    def pad_cols(a):
        return jnp.pad(a, [(0, 0)] * (ndim - 1) + [(0, width - a.shape[-1])])
    return jax.jit(pad_cols, out_shardings=spec)


def _contiguous_runs(indices, max_width: int):
    """Partition sorted unique row indices into contiguous runs each ``<= max_width``."""
    uniq = sorted({int(r) for r in indices})
    if not uniq:
        return []
    cap = max(1, int(max_width))
    runs: list[tuple[int, int]] = []
    start = prev = uniq[0]
    for r in uniq[1:]:
        if r == prev + 1 and (r - start + 1) <= cap:
            prev = r
        else:
            runs.append((start, prev + 1))
            start = prev = r
    runs.append((start, prev + 1))
    return runs


@lru_cache(maxsize=16)
def _concat_axis1(mesh_xy, n_parts: int):
    """Cached axis-1 concatenation for ``[2, q_i, mu_X, nu_Y]`` streamed runs."""
    del n_parts
    spec = P(None, None, "x", "y")

    def _local(*parts):
        return jnp.concatenate(parts, axis=1)

    return jax.jit(
        jax.shard_map(_local, mesh=mesh_xy, in_specs=spec, out_specs=spec, check_vma=False),
        out_shardings=NamedSharding(mesh_xy, spec),
    )


class _MappedRowWindow:
    """``raw[i, rows]`` mapping global ``response_rows`` indices to a compact gathered buffer."""

    def __init__(self, value, index_map: dict[int, int]):
        self.value = value
        self.index_map = index_map

    def take(self, i, rows, *, conjugate=False):
        local_rows = np.asarray([self.index_map[int(r)] for r in rows], dtype=np.int64)
        return _MemberRows(self.value, 0).take(i, local_rows, conjugate=conjugate)

    def __getitem__(self, key):
        i, rows = key
        return self.take(i, rows)


class _RowWindow:
    """``raw[i, rows]`` of a q-span read: absolute response rows mapped to the span's own."""

    def __init__(self, value, first):
        self.value, self.first = value, int(first)

    def take(self, i, rows, *, conjugate=False):
        return _MemberRows(self.value, 0).take(i, np.asarray(rows) - self.first, conjugate=conjugate)

    def __getitem__(self, key):
        i, rows = key
        return self.take(i, rows)


class _MemberRows:
    """``raw[i, rows]`` of one group member, read from the group carry ``[2m, q, mu, nu]``."""

    def __init__(self, carry, first):
        self.carry, self.first = carry, int(first)

    def take(self, i, rows, *, conjugate=False):
        sharding = getattr(self.carry, "sharding", None)
        if not isinstance(sharding, NamedSharding):
            return _member_rows(self.carry, self.first + int(i), np.asarray(rows), np.bool_(bool(conjugate)))
        from common.collectives import device_put_process_local_cached
        rep = NamedSharding(sharding.mesh, P())
        return _member_rows(self.carry,
                            device_put_process_local_cached(np.int64(self.first + int(i)), rep),
                            device_put_process_local_cached(np.asarray(rows), rep),
                            device_put_process_local_cached(np.bool_(bool(conjugate)), rep))

    def __getitem__(self, key):
        i, rows = key
        return self.take(i, rows)


def _parent_row(value, i, mesh_xy):
    """``value[i:i+1]`` on device: the row index is a placed constant."""
    from common.collectives import device_put_process_local_cached
    return _parent_row_program(value, device_put_process_local_cached(
        np.int32(i), NamedSharding(mesh_xy, P())))


@jax.jit
def _parent_row_program(value, i):
    return jax.lax.dynamic_slice_in_dim(value, i, 1, axis=0)


@lru_cache(maxsize=32)
def _q_span_slice_program(width: int):
    """Dynamic axis-0 slice of fixed ``width`` (1 compile for all q0 offsets)."""
    def _slice(a, q0):
        return jax.lax.dynamic_slice_in_dim(a, q0, width, axis=0)
    return jax.jit(_slice)


def _q_span_slice(a, q0: int, q1: int, mesh_xy):
    from common.collectives import device_put_process_local_cached
    return _q_span_slice_program(int(q1 - q0))(
        a, device_put_process_local_cached(np.int32(q0), NamedSharding(mesh_xy, P())))


@jax.jit
def _conj_array(a):
    return jnp.conj(a)


@jax.jit
def _shift_by_constant_program(a, c, sign):
    return a + sign * c


def _shift_by_constant(a, c, sign: float, mesh_xy):
    from common.collectives import device_put_process_local_cached
    return _shift_by_constant_program(
        a, c, device_put_process_local_cached(np.float64(sign), NamedSharding(mesh_xy, P())))


@jax.jit
def _expand_sample_axis(a):
    return a[:, None]


@jax.jit
def _squeeze_sample_axis(a):
    return jnp.squeeze(a, axis=1)


@jax.jit
def _take_axis0(a, rows, do_conj):
    out = a[rows]
    return jnp.where(do_conj, jnp.conj(out), out)


@jax.jit
def _member_rows(carry, i, rows, do_conj):
    """One program per carry shape and row count, with optional fused conjugate."""
    out = carry[i, rows]
    return jnp.where(do_conj, jnp.conj(out), out)


class _MemberPair:
    """Extracted ``(value, slope)`` arrays for the last member so the group carry frees immediately."""

    def __init__(self, carry, first, q_rows):
        view = _MemberRows(carry, first)
        self._q_rows = np.asarray(q_rows)
        self._pair = (view[0, self._q_rows], view[1, self._q_rows])

    def take(self, i, rows, *, conjugate=False, copy=False):
        arr = self._pair[int(i)]
        rows_arr = np.asarray(rows)
        if np.array_equal(rows_arr, self._q_rows):
            if conjugate:
                return _conj_array(arr)
            if copy:
                from lxkit import device_copy
                return device_copy(arr) if isinstance(arr, jax.Array) else np.array(arr, copy=True)
            return arr
        sharding = getattr(arr, "sharding", None)
        if isinstance(sharding, NamedSharding):
            from common.collectives import device_put_process_local_cached
            rep = NamedSharding(sharding.mesh, P())
            return _take_axis0(arr,
                               device_put_process_local_cached(rows_arr, rep),
                               device_put_process_local_cached(np.bool_(bool(conjugate)), rep))
        return _take_axis0(arr, rows_arr, np.bool_(bool(conjugate)))

    def __getitem__(self, key):
        i, rows = key
        return self.take(i, rows)


def _member_block(carry, first, mesh_xy):
    """``carry[first:first+2]``, one member's value and slope rows out of the group carry."""
    from common.collectives import device_put_process_local_cached
    return _member_block_program(carry, device_put_process_local_cached(
        np.int32(first), NamedSharding(mesh_xy, P())))


@jax.jit
def _member_block_program(carry, first):
    return jax.lax.dynamic_slice_in_dim(carry, first, 2, axis=0)


MIRROR_TILE_STACKS = 5


@lru_cache(maxsize=16)
def _batch_to_face_stack(mesh_xy, nb: int):
    """Volume-preserving batch -> face reshard of one ``(Bp, n, n)`` stack, cropped to ``nb``."""
    from jax import shard_map
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    p = px * py

    def _body(a):
        if p == 1:
            return a if int(a.shape[0]) == nb else jax.lax.dynamic_slice_in_dim(a, 0, nb, axis=0)
        b, m, n = a.shape
        t = a.reshape(b, px, m // px, py, n // py).transpose(1, 3, 0, 2, 4).reshape(
            p * b, m // px, n // py)
        gathered = lxkit.all_to_all(
            t, ("x", "y"), split_axis=0, concat_axis=0, tiled=True)
        if p * b == nb:
            return gathered
        return jax.lax.dynamic_slice_in_dim(gathered, 0, nb, axis=0)

    return jax.jit(shard_map(
        _body, mesh=mesh_xy,
        in_specs=P(("x", "y"), None, None),
        out_specs=P(None, "x", "y"),
        check_vma=False))


@jax.jit
def _concat_axis0(parts):
    return jnp.concatenate(parts, axis=0)


@lru_cache(maxsize=16)
def _dyson_ordered_pair_kernel(mesh_xy, n: int, pref: float, nb: int, with_v: bool = False):
    """Fused rank-local ordered (+q, -q) Dyson pair kernel for ``1 <= nb <= P``."""
    from distrib_la import solve_local
    from jax import shard_map
    from .w_isdf import dyson_sym_pair, dyson_sym_wc

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    p = px * py
    m_loc, n_loc = int(n) // px, int(n) // py
    batch_spec = P(("x", "y"), None, None)
    face_spec = P(None, "x", "y")
    batch_sh = NamedSharding(mesh_xy, batch_spec)
    face_sh = NamedSharding(mesh_xy, face_spec)
    mm = lambda a, b: a @ b

    if 2 * nb <= p and p > 1:
        pad = p - 2 * nb
        perm_fwd = [(r, (r + nb) % p) for r in range(p)]
        perm_bwd = [(r, (r - nb) % p) for r in range(p)]

        def _body_impl(h_loc, v_loc, cp, dcp, cm, dcm):
            c_both = jnp.concatenate((cp, cm), axis=0)
            dc_both = jnp.concatenate((dcp, dcm), axis=0)
            packed = jnp.stack((c_both, dc_both), axis=1)
            if pad:
                packed = jnp.pad(packed, ((0, pad), (0, 0), (0, 0), (0, 0)))
            u = lxkit.all_to_all(
                packed, ("x", "y"), split_axis=0, concat_axis=0, tiled=False)
            loc = u.reshape(px, py, 2, m_loc, n_loc).transpose(
                2, 0, 3, 1, 4).reshape(2, 1, n, n)
            r = jax.lax.axis_index("x") * py + jax.lax.axis_index("y")
            h_shift = jax.lax.ppermute(h_loc, ("x", "y"), perm_fwd)
            h_r = jnp.where(r < nb, h_loc, h_shift)
            if v_loc is not None:
                v_shift = jax.lax.ppermute(v_loc, ("x", "y"), perm_fwd)
                v_r = jnp.where(r < nb, v_loc, v_shift)

                def _solve(ops):
                    hr, vr, cr, dcr = ops
                    return dyson_sym_pair(
                        hr, cr, dcr, n=n, pref=pref, mm=mm, solve=solve_local, v=vr)

                def _zeros(ops):
                    z = jnp.zeros_like(ops[0])
                    return z, z

                wc, dw = jax.lax.cond(r < 2 * nb, _solve, _zeros, (h_r, v_r, loc[0], loc[1]))
            else:
                def _solve(ops):
                    hr, cr, dcr = ops
                    return dyson_sym_pair(
                        hr, cr, dcr, n=n, pref=pref, mm=mm, solve=solve_local)

                def _zeros(ops):
                    z = jnp.zeros_like(ops[0])
                    return z, z

                wc, dw = jax.lax.cond(r < 2 * nb, _solve, _zeros, (h_r, loc[0], loc[1]))
            out_m = jax.lax.ppermute(jnp.stack((wc, dw), axis=0), ("x", "y"), perm_bwd)
            keep = r < nb
            zero = jnp.zeros_like(wc)
            return ((jnp.where(keep, wc, zero), jnp.where(keep, dw, zero)),
                    (jnp.where(keep, out_m[0], zero), jnp.where(keep, out_m[1], zero)))
    else:
        pad = p - nb

        def _body_impl(h_loc, v_loc, cp, dcp, cm, dcm):
            if p > 1:
                packed = jnp.stack((cp, dcp, cm, dcm), axis=1)
                if pad:
                    packed = jnp.pad(packed, ((0, pad), (0, 0), (0, 0), (0, 0)))
                u = lxkit.all_to_all(
                    packed, ("x", "y"), split_axis=0, concat_axis=0, tiled=False)
                loc = u.reshape(px, py, 4, m_loc, n_loc).transpose(
                    2, 0, 3, 1, 4).reshape(4, 1, n, n)
                cp_l, dcp_l, cm_l, dcm_l = loc[0], loc[1], loc[2], loc[3]
            else:
                cp_l, dcp_l, cm_l, dcm_l = cp, dcp, cm, dcm
            r = jax.lax.axis_index("x") * py + jax.lax.axis_index("y")

            if v_loc is not None:
                def _solve_both(ops):
                    hr, vr, c0, dc0, c1, dc1 = ops
                    eye = jnp.eye(n, dtype=hr.dtype)
                    wc0 = dyson_sym_wc(hr, c0, n=n, pref=pref, mm=mm, solve=solve_local, eye=eye)
                    w0 = wc0 + vr
                    dw0 = (w0 @ (pref * dc0)) @ w0
                    wc1 = dyson_sym_wc(hr, c1, n=n, pref=pref, mm=mm, solve=solve_local, eye=eye)
                    w1 = wc1 + vr
                    dw1 = (w1 @ (pref * dc1)) @ w1
                    return (wc0, dw0), (wc1, dw1)

                def _zeros_both(ops):
                    z = jnp.zeros_like(ops[0])
                    return (z, z), (z, z)

                return jax.lax.cond(
                    r < nb, _solve_both, _zeros_both, (h_loc, v_loc, cp_l, dcp_l, cm_l, dcm_l))

            def _solve_both(ops):
                hr, c0, dc0, c1, dc1 = ops
                v = hr @ hr
                eye = jnp.eye(n, dtype=hr.dtype)
                wc0 = dyson_sym_wc(hr, c0, n=n, pref=pref, mm=mm, solve=solve_local, eye=eye)
                w0 = wc0 + v
                dw0 = (w0 @ (pref * dc0)) @ w0
                wc1 = dyson_sym_wc(hr, c1, n=n, pref=pref, mm=mm, solve=solve_local, eye=eye)
                w1 = wc1 + v
                dw1 = (w1 @ (pref * dc1)) @ w1
                return (wc0, dw0), (wc1, dw1)

            def _zeros_both(ops):
                z = jnp.zeros_like(ops[0])
                return (z, z), (z, z)

            return jax.lax.cond(
                r < nb, _solve_both, _zeros_both, (h_loc, cp_l, dcp_l, cm_l, dcm_l))

    if with_v:
        _body = _body_impl
        in_specs = (batch_spec, batch_spec, face_spec, face_spec, face_spec, face_spec)
        in_shardings = (batch_sh, batch_sh, face_sh, face_sh, face_sh, face_sh)
    else:
        def _body(h_loc, cp, dcp, cm, dcm):
            return _body_impl(h_loc, None, cp, dcp, cm, dcm)

        in_specs = (batch_spec, face_spec, face_spec, face_spec, face_spec)
        in_shardings = (batch_sh, face_sh, face_sh, face_sh, face_sh)

    jit_fn = jax.jit(
        shard_map(
            _body, mesh=mesh_xy,
            in_specs=in_specs,
            out_specs=((batch_spec, batch_spec), (batch_spec, batch_spec)),
            check_vma=False,
        ),
        in_shardings=in_shardings,
        out_shardings=((batch_sh, batch_sh), (batch_sh, batch_sh)),
    )
    return _LocalDysonVariant(jit_fn)


def _wait_arrays(obj) -> None:
    """Block until every live ``jax.Array`` leaf in ``obj`` is ready."""
    for leaf in jax.tree.leaves(obj):
        if isinstance(leaf, jax.Array) and not leaf.is_deleted():
            leaf.block_until_ready()


#: Minimum matrix side ``N_mu`` where disk-backed ``V_+ = H @ H`` caching beats recomputing the SUMMA GEMM.
_V_PLUS_DISK_MIN_N = 8192


@lru_cache(maxsize=32)
def _dyson_v_plus_face_program(mesh_xy, n_ext: int, donate_h: bool = False):
    """Compute ``V_+ = H @ H`` on ``P(None, 'x', 'y')`` via 2-D SUMMA ``panel_matmul``."""
    from distrib_la import cuda_lhs_jit, panel_matmul

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tile_bytes = 16 * max(
        (int(n_ext) // px) * (int(n_ext) // py),
        int(n_ext) // px + int(n_ext) // py,
    )
    panel_cap = max(1, min(int(tile_bytes), 256 << 20))
    nat = NamedSharding(mesh_xy, P(None, "x", "y"))

    @cuda_lhs_jit(
        mesh_xy,
        donate_argnums=(0,) if donate_h else (),
        out_shardings=nat,
    )
    def _hh(h_face):
        return panel_matmul(h_face, h_face, mesh=mesh_xy, panel_bytes=panel_cap)

    return _hh


@lru_cache(maxsize=16)
def _dyson_v_plus_batch_program(mesh_xy):
    """Compute ``V_+ = H @ H`` rank-locally on batch-sharded ``P(('x', 'y'), None, None)``."""
    batch_spec = P(("x", "y"), None, None)
    batch_sh = NamedSharding(mesh_xy, batch_spec)

    @partial(jax.jit, out_shardings=batch_sh)
    def _hh_batch(h_batch):
        return jax.shard_map(
            lambda h_loc: h_loc @ h_loc,
            mesh=mesh_xy,
            in_specs=batch_spec,
            out_specs=batch_spec,
            check_vma=False,
        )(h_batch)

    return _hh_batch


class _DysonVPlusCache:
    """Per-sweep bit-exact cache of ``V_+ = H @ H`` across frequency samples (HBM-neutral).

    Computing ``V_+ = H @ H`` ONCE per parent ``q`` and reusing it across all
    ``N_samples`` frequency samples (and ``+q/-q`` ordered partners) eliminates
    ``(N_samples - 1)`` of every ``N_samples`` ``H @ H`` GEMMs while remaining
    bit-exact to ``H @ H`` even when ``V_q`` had clipped/near-zero eigenvalues
    (``support_rank < N_mu``) or masked padding.

    - Face/staged paths keep ``V_+`` off-GPU in ``QHostSpill`` (or ``QDiskSpill``
      only when ``N_mu >= 8192`` so disk I/O beats the SUMMA GEMM), preserving
      ``<= 3M`` peak GPU HBM during donated 1-q Dyson.
    - Resident local-batch paths cache per-span ``V_+`` in batch layout only
      when the span fits comfortably inside available room, spilling to host
      between multi-group ``chi0`` passes and releasing in ``close()``.
    """

    def __init__(
        self,
        *,
        mesh_xy,
        n_q: int,
        n: int,
        reuse_expected: bool,
        vertex=None,
        scratch_dir=None,
        stage_plan=None,
        live_host_bytes: int = 0,
        force=None,
    ) -> None:
        from common import collectives
        from distrib_la import mesh_platform

        self.mesh_xy = mesh_xy
        self.n_q = int(n_q)
        self.n = int(n)
        self.face_sharding = NamedSharding(mesh_xy, P(None, "x", "y"))
        self.scratch_dir = scratch_dir
        self._face_store = None
        self._face_tier = None
        self._populated: set[int] = set()
        self._batch_spans: dict[tuple[int, int, int], jax.Array] = {}
        self._batch_span_spills: dict[tuple[int, int, int], object] = {}
        self.computes: int = 0
        self.hits: int = 0

        if vertex is not None or self.n_q <= 0 or self.n <= 0 or force is False:
            self.face_enabled = False
            self.batch_enabled = False
            return
        if not reuse_expected and force is None:
            self.face_enabled = False
            self.batch_enabled = False
            return

        self.batch_enabled = True
        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        if self.n % px != 0 or self.n % py != 0:
            self.face_enabled = False
            return
        if force == "disk":
            self._face_tier = "disk"
            self.face_enabled = True
            return
        if force in (True, "host"):
            self._face_tier = "host"
            self.face_enabled = True
            return

        plat = str(mesh_platform(mesh_xy)).upper()
        is_cpu = plat == "CPU"
        face_bytes = 16 * self.n * self.n // max(1, px * py)
        qm_bytes = float(self.n_q * face_bytes)
        sp_host = (
            stage_plan
            if (stage_plan is not None and getattr(stage_plan, "host_budget_bytes", 0) > 0)
            else None
        )
        host_cap = None if is_cpu else float(
            _stage_plan_mod.resolve_host_budget(
                "response_bank.dyson_v_plus_host",
                stage_plan=sp_host,
                host_fraction=0.35,
            )
        )
        use_disk = bool(collectives.should_use_disk_q_spill(
            qm_bytes=qm_bytes,
            host_budget_bytes=host_cap,
            live_host_bytes=float(live_host_bytes),
            is_cpu=is_cpu,
            force=None,
        ))
        if collectives.process_count() > 1:
            gathered = np.asarray(
                collectives.all_gather_processes(np.asarray(int(use_disk), dtype=np.int8))
            )
            use_disk = bool(np.any(gathered))
        if not use_disk:
            self._face_tier = "host"
            self.face_enabled = True
        elif self.n >= _V_PLUS_DISK_MIN_N:
            self._face_tier = "disk"
            self.face_enabled = True
        else:
            self._face_tier = None
            self.face_enabled = False

    def _ensure_face_store(self):
        if self._face_store is None:
            self._face_store = q_store.allocate_q_store(
                (self.n_q, self.n, self.n),
                np.complex128,
                self.face_sharding,
                tier=self._face_tier,
                scratch_dir=self.scratch_dir,
                tag="dyson_v_plus",
                preallocate=False,
            )
        return self._face_store

    def has_q(self, q_idx: int) -> bool:
        return int(q_idx) in self._populated

    def has_span(self, q0: int, q1: int) -> bool:
        q0_i, q1_i = int(q0), int(q1)
        return q1_i > q0_i and all(q in self._populated for q in range(q0_i, q1_i))

    def prefetch_1q(self, q_idx: int) -> None:
        if self._face_store is not None and int(q_idx) in self._populated:
            pf = getattr(self._face_store, "prefetch", None)
            if callable(pf):
                pf(int(q_idx))

    def prefetch_span(self, q0: int, q1: int) -> None:
        if self._face_store is None:
            return
        qs = [q for q in range(int(q0), int(q1)) if q in self._populated]
        if not qs:
            return
        pf = getattr(self._face_store, "prefetch", None)
        if callable(pf):
            pf(qs)

    def flush(self, *, agree: bool = True) -> None:
        """Drain pending async writes on the face store with collective error agreement."""
        if self._face_store is not None and self._face_tier == "disk":
            self._face_store.flush(agree=agree)

    def read_1q(self, q_idx: int):
        q_i = int(q_idx)
        store = self._ensure_face_store()
        self.hits += 1
        agree = (self._face_tier == "disk")
        out = store.get_device(q_i, q_i + 1, mesh_xy=self.mesh_xy, agree=agree)
        if agree and (q_i + 1) in self._populated:
            self.prefetch_1q(q_i + 1)
        return out

    def read_span(self, q0: int, q1: int):
        q0_i, q1_i = int(q0), int(q1)
        store = self._ensure_face_store()
        self.hits += (q1_i - q0_i)
        agree = (self._face_tier == "disk")
        if agree and (q1_i - q0_i) > 1:
            self.prefetch_span(q0_i, q1_i)
        out = store.get_device(q0_i, q1_i, mesh_xy=self.mesh_xy, agree=agree)
        if agree:
            next_end = min(self.n_q, q1_i + (q1_i - q0_i))
            if next_end > q1_i and self.has_span(q1_i, next_end):
                self.prefetch_span(q1_i, next_end)
        return out

    def compute_and_store_1q(self, q_idx: int, h_1q, *, consume_h: bool = False, _flush: bool = True):
        """Compute ``V_+ = H @ H`` for one ``q`` (face), persist off-GPU, return live ``V_+``."""
        from common import collectives

        q_i = int(q_idx)
        v_1q = _dyson_v_plus_face_program(self.mesh_xy, self.n, donate_h=bool(consume_h))(h_1q)
        if consume_h and v_1q is not h_1q:
            collectives.release_host_spill(h_1q)
        try:
            store = self._ensure_face_store()
            store.put_device(q_i, v_1q, delete=False)
            if _flush and self._face_tier == "disk":
                store.flush(agree=True)
            if _flush or self._face_tier != "disk":
                self._populated.add(q_i)
                self.computes += 1
        except BaseException:
            collectives.release_host_spill(v_1q)
            raise
        return v_1q

    def compute_and_store_span(self, q0: int, q1: int, h_span, *, donate_h: bool = False):
        """Compute ``V_+ = H @ H`` for ``[q0, q1)`` (face stack), persist off-GPU, return live ``V_+``."""
        from common import collectives

        q0_i, q1_i = int(q0), int(q1)
        nb = q1_i - q0_i
        if nb <= 0:
            raise ValueError(f"_DysonVPlusCache.compute_and_store_span: empty span [{q0_i}, {q1_i})")
        if self.has_span(q0_i, q1_i):
            if donate_h:
                collectives.release_host_spill(h_span)
            return self.read_span(q0_i, q1_i)
        if any(q in self._populated for q in range(q0_i, q1_i)):
            pending_qs: list[int] = []
            try:
                for pos, q_i in enumerate(range(q0_i, q1_i)):
                    if q_i in self._populated:
                        continue
                    h_1q = h_span if nb == 1 else _q_span_slice(h_span, pos, pos + 1, self.mesh_xy)
                    v_1q = self.compute_and_store_1q(q_i, h_1q, consume_h=(nb > 1 or donate_h), _flush=False)
                    collectives.release_host_spill(v_1q)
                    pending_qs.append(q_i)
            finally:
                if donate_h:
                    collectives.release_host_spill(h_span)
            self.flush(agree=True)
            if self._face_tier == "disk":
                self._populated.update(pending_qs)
                self.computes += len(pending_qs)
            return self.read_span(q0_i, q1_i)
        v_span = _dyson_v_plus_face_program(self.mesh_xy, self.n, donate_h=bool(donate_h))(h_span)
        if donate_h and v_span is not h_span:
            collectives.release_host_spill(h_span)
        try:
            store = self._ensure_face_store()
            store.put_device(q0_i, v_span, delete=False)
            if self._face_tier == "disk":
                store.flush(agree=True)
            self._populated.update(range(q0_i, q1_i))
            self.computes += nb
        except BaseException:
            collectives.release_host_spill(v_span)
            raise
        return v_span

    def get_held_v_span(self, q0: int, q1: int, eff_w: int, held_sp, *, room_bytes: int | None = None):
        """Return cached batch-layout ``V_+ = H @ H`` for ``held_sp``, or ``None`` if cumulative room is tight."""
        if not self.batch_enabled or held_sp is None:
            return None
        from common import collectives
        from distrib_la import is_batch_layout

        if not is_batch_layout(held_sp, self.mesh_xy):
            return None
        nb = int(q1) - int(q0)
        key = (int(q0), int(q1), int(eff_w))
        cached = self._batch_spans.get(key)
        if isinstance(cached, jax.Array) and not cached.is_deleted():
            self.hits += nb
            return cached
        ranks = max(1, int(self.mesh_xy.size))
        span_bytes = 16 * int(held_sp.shape[0]) * self.n * self.n // ranks
        live_bytes = sum(
            16 * int(arr.shape[0]) * self.n * self.n // ranks
            for arr in self._batch_spans.values()
            if isinstance(arr, jax.Array) and not arr.is_deleted()
        )
        cap_bytes = None if room_bytes is None else max(32 << 20, int(0.15 * int(room_bytes)))
        if cap_bytes is not None and (live_bytes + span_bytes) > cap_bytes:
            return None
        spilled = self._batch_span_spills.get(key)
        if spilled is not None and collectives.is_host_spill(spilled) and not spilled.is_deleted():
            restored = collectives.restore_from_host(spilled, consume=False)
            self._batch_spans[key] = restored
            self.hits += nb
            return restored
        v_sp = _dyson_v_plus_batch_program(self.mesh_xy)(held_sp)
        self._batch_spans[key] = v_sp
        self.computes += nb
        return v_sp

    def vacate_gpu(self) -> None:
        """Spill (when host-budget allows) or drop live GPU batch ``V_+`` spans before subsequent ``chi0`` groups."""
        from common import collectives

        allow_host_spill = self._face_tier == "host"
        for k, v in list(self._batch_spans.items()):
            if not (isinstance(v, jax.Array) and not v.is_deleted()):
                self._batch_spans[k] = None
                continue
            sp = self._batch_span_spills.get(k)
            if sp is not None and collectives.is_host_spill(sp) and not sp.is_deleted():
                collectives.release_host_spill(v)
                self._batch_spans[k] = None
                continue
            if allow_host_spill:
                self._batch_span_spills[k] = collectives.spill_to_host(v, delete=True)
            else:
                collectives.release_host_spill(v)
            self._batch_spans[k] = None

    def close(self) -> None:
        """Deterministically release all GPU arrays, host spills, and backing face store."""
        from common import collectives

        for v in list(self._batch_spans.values()):
            if v is not None:
                collectives.release_host_spill(v)
        self._batch_spans.clear()
        for sp in list(self._batch_span_spills.values()):
            if sp is not None:
                collectives.release_host_spill(sp)
        self._batch_span_spills.clear()
        if self._face_store is not None:
            try:
                self._face_store.release()
            finally:
                self._face_store = None
        self._populated.clear()

    def stats(self) -> dict:
        return {
            "computes": int(self.computes),
            "hits": int(self.hits),
            "face_tier": self._face_tier,
        }


def _dyson_staged_1q_sweep_with_v(
    roots_cur,
    v_plus_cache: _DysonVPlusCache,
    *,
    q_indices,
    n: int,
    pref: float,
    mesh_xy,
    chi_1q_fn,
    dchi_1q_fn,
    output_layout: str = "face",
    backend: str = "auto",
    batched_route: str = "auto",
    room_bytes: int | None = None,
    donate_chi: bool = True,
    donate_dchi: bool = True,
    lu_plan=None,
):
    """Run 1-q donated symmetric Dyson sweep reusing cached ``V_+ = H @ H`` at ``<= 3M`` HBM.

    On a cache miss for ``q``, computes ``V_+ = H @ H`` lazily inside ``v_1q_fn``
    right after ``W_c`` finishes (donating ``h_1q``), persists it off-GPU into
    ``v_plus_cache``, and returns it live (zero extra H2D copy). On every
    subsequent frequency sample for ``q``, ``dyson_sym_1q_donated`` frees
    ``h_1q`` BEFORE calling ``v_1q_fn`` to load ``V_+``, keeping peak HBM
    strictly ``<= 3M`` while skipping ``panel_matmul(H, H)``.
    """
    from common import collectives
    from common.q_sweep import concat_face_q, staged_q_sweep
    from distrib_la import (
        ROUTE_BATCH_RESHARD,
        batch_layout as _to_batch_layout,
        plan as linalg_plan,
    )
    from lxkit import memory as _lx_mem
    from .v_source import VSource
    from .w_dyson import _post_cusolvermp_lu_chunk_room, dyson_sym_1q_donated

    n_ext = int(n)
    q_list = [int(q) for q in q_indices]
    v_h = VSource.of(roots_cur)
    room_key = None if room_bytes is None else _lx_mem.bucket(int(room_bytes), step=256 << 20)
    eff_route = ROUTE_BATCH_RESHARD if str(backend) == "off" else str(batched_route)
    p = (
        lu_plan if lu_plan is not None else
        linalg_plan(
            "solve_lu", mesh_xy, backend=str(backend), n=n_ext,
            batched_route=eff_route, budget_bytes=room_key,
        )
    )
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tile_bytes = 16 * max((n_ext // px) * (n_ext // py), n_ext // px + n_ext // py)
    wc_parts: list = []
    dwc_parts: list = []
    last_out = [None]
    posted = False

    def _step(chunk_in, q_chunk, pos_chunk, _reload):
        h_work = chunk_in[0]
        pos0, q0 = int(pos_chunk[0]), int(q_chunk[0])
        owns_h = (not v_h.is_resident) or (h_work is not v_h.source)
        chi_1q = None
        try:
            chi_1q = chi_1q_fn(pos0, q0)
            dchi_loader = lambda _p=pos0, _q=q0: dchi_1q_fn(_p, _q)
            if v_plus_cache.has_q(q0):
                v_plus_cache.prefetch_1q(q0)
                return dyson_sym_1q_donated(
                    h_work, chi_1q, n=n_ext, pref=pref, mesh_xy=mesh_xy,
                    dchi_1q_fn=dchi_loader,
                    v_1q_fn=lambda _q=q0: v_plus_cache.read_1q(_q),
                    donate_v=True,
                    lu_plan=p,
                    donate_chi=donate_chi,
                    donate_dchi=donate_dchi,
                    consume_h=owns_h,
                    post_chunk_room=False,
                )
            return dyson_sym_1q_donated(
                h_work, chi_1q, n=n_ext, pref=pref, mesh_xy=mesh_xy,
                dchi_1q_fn=dchi_loader,
                v_1q_fn=lambda _q=q0, _h=h_work, _own=owns_h: v_plus_cache.compute_and_store_1q(
                    _q, _h, consume_h=_own,
                ),
                donate_v=True,
                lu_plan=p,
                donate_chi=donate_chi,
                donate_dchi=donate_dchi,
                consume_h=False,
                post_chunk_room=False,
            )
        except BaseException:
            if donate_chi and chi_1q is not None:
                collectives.release_host_spill(chi_1q)
            raise

    def _on_done(res, _q_chunk, _pos_chunk):
        last_out[0] = res
        wc_b, dwc_b = res
        wc_parts.append(wc_b)
        dwc_parts.append(dwc_b)

    try:
        posted = _post_cusolvermp_lu_chunk_room(
            p, mesh_xy, n_ext, tile_bytes, eff_qc=1, keep_v=True,
            room_key=room_key, room_bytes=room_bytes,
        )
        try:
            staged_q_sweep(
                q_list, mesh_xy=mesh_xy, batch_q=1, pad_mode="zero",
                inputs=(v_h,), outputs=(), step_fn=_step, on_chunk_done=_on_done,
            )
        finally:
            if posted:
                _active_exc = sys.exc_info()[1]
                try:
                    for _leaf in jax.tree.leaves(last_out[0]):
                        if isinstance(_leaf, jax.Array) and not _leaf.is_deleted():
                            jax.block_until_ready(_leaf)
                    if wc_parts and isinstance(wc_parts[-1], jax.Array) and not wc_parts[-1].is_deleted():
                        jax.block_until_ready(wc_parts[-1])
                    if dwc_parts and isinstance(dwc_parts[-1], jax.Array) and not dwc_parts[-1].is_deleted():
                        jax.block_until_ready(dwc_parts[-1])
                except BaseException:
                    if _active_exc is None:
                        raise
                finally:
                    p.chunk_room(n_ext, n_ext, None)
    except BaseException:
        for _buf in wc_parts:
            collectives.release_host_spill(_buf)
        for _buf in dwc_parts:
            collectives.release_host_spill(_buf)
        wc_parts.clear()
        dwc_parts.clear()
        raise

    wc_all = concat_face_q(wc_parts, mesh_xy, release_parts=True)
    if output_layout == "batch":
        wc_b_out = _to_batch_layout(wc_all, mesh_xy)
        if wc_b_out is not wc_all:
            collectives.release_host_spill(wc_all)
        wc_all = wc_b_out
    dwc_all = concat_face_q(dwc_parts, mesh_xy, release_parts=True)
    if output_layout == "batch":
        dwc_b_out = _to_batch_layout(dwc_all, mesh_xy)
        if dwc_b_out is not dwc_all:
            collectives.release_host_spill(dwc_all)
        dwc_all = dwc_b_out
    return wc_all, dwc_all


def _dyson_phase(dyson, solve_slope, roots, held_roots, mesh_xy, layout, *, nq, n, extra=(),
                 mirrored=False, ahead=False, pair_layout="face", ordered_pair=False, pref=None,
                 has_dense=True,
                 stage_plan: _stage_plan_mod.StagePlan | None = None,
                 room_bytes: int | None = None):
    """(resident, workspace) bytes per rank of the sample Dyson phase beside a group's carry."""
    from runtime.aot_memory import compiled_new_bytes
    from .v_source import is_v_source
    if is_v_source(roots) and not roots.is_resident:
        if ahead:
            return None
        face_b = 16 * int(n) * int(n) // max(1, int(mesh_xy.size))
        return (0, 3 * face_b)
    sharding = getattr(roots, "sharding", None)
    if sharding is None or not hasattr(roots, "shape"):
        return None if ahead else (0, 0)
    face = jax.ShapeDtypeStruct((int(nq), int(n), int(n)), jnp.complex128, sharding=sharding)
    if int(roots.shape[0]) != int(nq):
        raise ValueError(f"Dyson phase roots have {roots.shape[0]} rows, expected {nq}")
    h = roots
    pair = dyson.pair(pair_layout) or dyson.pair("face")
    stages = (((pair, (held_roots,
                       face, face) + tuple(extra) + ((face,) if extra else ()), 0),)
              if pair is not None else
              ((dyson.value, (h, face) + tuple(extra), 1),
               (solve_slope, (h, face, face), 0)))
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    if (ordered_pair and pref is not None and not extra
            and pair_layout == "batch" and dyson.pair("batch") is not None
            and 1 <= int(nq) <= px * py and int(n) % px == 0 and int(n) % py == 0):
        pair_stage = ((_dyson_ordered_pair_kernel(mesh_xy, int(n), float(pref), int(nq)),
                       (held_roots, face, face, face, face), 0),)
        stages = (stages + pair_stage) if has_dense else pair_stage
    import distrib_la
    phase_plan = (
        _stage_plan_mod.ensure_stage_plan(
            "response_bank.dyson_phase", mesh_xy=mesh_xy, stage_plan=stage_plan, host_budget_override=0,
        )
        if (room_bytes is None and any(k in _STREAM_PROGRAMS for k, _, _ in stages))
        else stage_plan
    )
    if ahead:
        with distrib_la.pricing_only():
            for kernel, args, _ in stages:
                if isinstance(kernel, _Decided):
                    kernel = kernel.resolve(*args)
                _compiled(kernel, args, ahead=True, stage_plan=phase_plan, room_bytes=room_bytes)
        return None
    with distrib_la.pricing_only():
        native = response_dense_workspace(mesh_xy, int(n), int(nq), layout, with_eigh=False)["total"]
    held = 16 * int(nq) * int(n) * int(n) // int(mesh_xy.size)
    if mirrored:
        from runtime.tiles import TILE_BYTES
        extra_bytes = 2 * held + min(int(TILE_BYTES), 2 * MIRROR_TILE_STACKS * held)
    else:
        extra_bytes = 0
    phases = []
    with distrib_la.pricing_only():
        for kernel, args, has_held in stages:
            kept = (held if has_held else 0) + extra_bytes
            if isinstance(kernel, _Decided):
                kernel = kernel.resolve(*args)
            executable = _compiled(kernel, args, stage_plan=phase_plan, room_bytes=room_bytes)
            memory = executable.memory_analysis()
            if memory is None:
                raise ValueError("GATE response_capacity: compiled memory unavailable")
            lu = getattr(kernel, "lu", None)
            workspace = int(native)
            if lu is not None and getattr(lu, "supports_chunk_room", False):
                workspace += lu.external_lu_workspace(int(n), np.complex128)
            phases.append((int(memory.argument_size_in_bytes) + kept,
                           compiled_new_bytes(executable) + workspace))
    return tuple(max(p[i] for p in phases) for i in (0, 1))


def _dyson_phase_lower_bound(roots, held_roots, mesh_xy, *, nq, n, extra=(), mirrored=False) -> tuple[int, int]:
    """Zero-compile analytic lower bound ``(resident_lb, 0)`` on :func:`_dyson_phase`.

    Never compiles XLA executables and never queries ``response_dense_workspace(..., layout="local")``.
    """
    from .v_source import is_v_source
    if is_v_source(roots) and not roots.is_resident:
        face_b = 16 * int(n) * int(n) // max(1, int(mesh_xy.size))
        return (0, 3 * face_b)
    sharding = getattr(roots, "sharding", None)
    if sharding is None or not hasattr(roots, "shape"):
        return (0, 0)
    if int(roots.shape[0]) != int(nq):
        raise ValueError(f"Dyson phase roots have {roots.shape[0]} rows, expected {nq}")
    ranks = max(1, int(mesh_xy.size))
    held = 16 * int(nq) * int(n) * int(n) // ranks

    def _per_rank_bytes(arr, default_bytes: int) -> int:
        if arr is None:
            return default_bytes
        sh = getattr(arr, "sharding", None)
        shape = getattr(arr, "shape", None)
        dtype = getattr(arr, "dtype", None)
        if shape is None or dtype is None:
            return default_bytes
        item = int(np.dtype(dtype).itemsize)
        if sh is not None and hasattr(sh, "shard_shape"):
            return int(np.prod(sh.shard_shape(shape), dtype=np.int64)) * item
        return int(np.prod(shape, dtype=np.int64)) * item // ranks

    root_b = min(_per_rank_bytes(roots, held), _per_rank_bytes(held_roots, held))
    extra_args = sum(_per_rank_bytes(x, 0) for x in extra)
    if mirrored:
        from runtime.tiles import TILE_BYTES
        extra_bytes = 2 * held + min(int(TILE_BYTES), 2 * MIRROR_TILE_STACKS * held)
    else:
        extra_bytes = 0
    return (root_b + 2 * held + extra_args + extra_bytes, 0)


def _drop_held_from_groups(groups_in, skip_ids):
    """Return quadrature groups with omitted held sample IDs removed (non-mutating)."""
    if not skip_ids:
        return groups_in
    out = []
    for g in groups_in:
        keep = [i for i, m in enumerate(g["members"]) if int(m) not in skip_ids]
        if not keep:
            continue
        if len(keep) == len(g["members"]):
            out.append(g)
        else:
            idx = np.asarray(keep, dtype=np.int64)
            out.append(dict(
                g,
                members=[g["members"][i] for i in keep],
                value=g["value"][idx],
                derivative=g["derivative"][idx],
                sampled_error=g["sampled_error"][idx],
                coefficient_mass=g["coefficient_mass"][idx],
            ))
    return out


def _should_omit_held(
    config,
    *,
    vertex,
    held_dense_raw,
    certify_trim: bool,
    tail_policy,
    meta,
    header,
    held_already: bool,
) -> bool:
    """Return True when dense held-out bank samples may be skipped in production.

    Disabled whenever ``config.debug.write_w`` exports the full ``oneshot_w.h5``
    bank or strict bank diagnostics are active, so exported debug banks have no
    unpopulated held-out slots.
    """
    return bool(
        vertex is None
        and bool(held_dense_raw)
        and not certify_trim
        and tail_policy not in ("common_trace", "ordered_nested")
        and getattr(meta, "tangential_response_blocks", None) is None
        and not _bank_strict_diagnostics(config)
        and not bool(getattr(getattr(config, "debug", None), "write_w", False))
        and not bool(header.get("complete"))
        and not held_already
    )


def produce_sample_bank(wfns, meta, config, *, mesh_xy, sym, sample_plan, bank_io,
                        vertex=None, contact=None, direct_head=None, print_fn=print,
                        omit_held: bool | None = None):
    """Stage A: integrate value and derivative together, one frequency at a time."""
    _sb_holder = [None]
    try:
        return _produce_sample_bank_impl(
            wfns, meta, config, mesh_xy=mesh_xy, sym=sym, sample_plan=sample_plan,
            bank_io=bank_io, vertex=vertex, contact=contact,
            direct_head=direct_head, print_fn=print_fn, _sb_holder=_sb_holder,
            omit_held=omit_held,
        )
    finally:
        if _sb_holder[0] is not None:
            _sb_holder[0].release(suppress_error=True)


def _planned_host_bank_bytes(bank_io, meta, *, ordered: bool, nq: int, mesh_xy, vertex=None) -> int:
    """Per-rank host bytes reserved by a host-resident output bank (including lazy line panels)."""
    path = bank_io.get("path") if isinstance(bank_io, dict) else None
    if getattr(path, "memory_kind", None) != "host":
        return 0
    actual = int(path.payload_bytes_per_rank()) if hasattr(path, "payload_bytes_per_rank") else 0
    planned = bank_io.get("residence_bytes_per_rank")
    if planned is not None and int(planned) > 0:
        return max(actual, int(planned))
    recipe = getattr(meta, "tangential_recipe", None)
    if isinstance(recipe, dict):
        try:
            from file_io.tangential_store import tangential_bank_payload_bytes
            from .tangential_directions import line_width_bounds
            p_bases = bank_io.get("mu_bases") if vertex is not None else None
            p_layout = bank_io.get("photon_layout") if vertex is not None else None
            carrier = getattr(path, "carrier", None)
            full_bytes = int(tangential_bank_payload_bytes(
                meta,
                recipe=recipe,
                ordered=bool(ordered),
                nq=int(nq),
                mesh_xy=mesh_xy,
                line_widths=line_width_bounds(meta, mesh_xy=mesh_xy, photon_bases=p_bases),
                photon_extent=None if p_layout is None else int(p_layout.packed_extent),
                photon_bases=p_bases,
                carrier=None if p_layout is not None else carrier,
            ))
            return max(actual, full_bytes)
        except (KeyError, AttributeError, ValueError, TypeError):
            return actual
    return actual


def _live_v_plus_host_bytes(
    bank_io,
    *,
    nq: int,
    face_bytes: int,
    roots_staged: bool,
    stream_bank,
    bank_residence: dict | None,
    mesh_xy,
    vertex=None,
    roots_tier: str | None = None,
) -> int:
    """Per-rank live host bytes competing with ``_DysonVPlusCache`` (H + H_pinv + host V_q + host chi stream)."""
    from common import collectives as _coll

    # Charge staged roots only when they reside in host RAM (not when staged on disk).
    roots_in_host = bool(roots_staged) and (roots_tier is None or str(roots_tier) == "host")
    roots_host = 2 * int(nq) * int(face_bytes) if roots_in_host else 0
    v_q_host = 0
    if vertex is None and isinstance(bank_io, dict):
        coul_res = bank_io.get("coulomb")
        if isinstance(coul_res, dict) and coul_res.get("path") is None:
            v_op = _COULOMB_OPERATORS.get(coul_res.get("operator"))
            if v_op is not None:
                from .v_source import VSource as _VSource
                v_tier = getattr(v_op, "tier", None)
                if v_tier is None:
                    try:
                        v_tier = _VSource.of(v_op, mesh_xy=mesh_xy).tier
                    except (TypeError, ValueError):
                        v_tier = None
                if v_tier == "host" or _coll.is_host_spill(v_op):
                    raw_src = getattr(v_op, "source", getattr(v_op, "values", v_op))
                    raw_shape = getattr(raw_src, "shape", None)
                    raw_nq = int(raw_shape[0]) if raw_shape else int(nq)
                    v_q_host = max(int(nq), raw_nq) * int(face_bytes)
    stream_host = (
        int(bank_residence.get("bytes_per_rank", 0))
        if (stream_bank is not None and isinstance(bank_residence, dict)
            and bank_residence.get("residence") == "host")
        else 0
    )
    return roots_host + v_q_host + stream_host


def _produce_sample_bank_impl(wfns, meta, config, *, mesh_xy, sym, sample_plan, bank_io,
                              vertex=None, contact=None, direct_head=None, print_fn=print,
                              _sb_holder=None, omit_held: bool | None = None):
    _prewarm_response_imports()
    with timing.section('bank.setup', announce=True):
        header, qids, census = _bank_context(wfns, meta, sym, bank_io, mesh_xy)
        authenticate_sample_plan(sample_plan, header)
        z = bank_points(sample_plan)
        receipt = _receipt("samples", census, bank_io)
        ordered = vertex is not None or not bool(sym.trs_allowed)
        tr_odd_census = bool(config.debug.sigma_freq_debug_output)
        certify_trim = (not ordered and sample_plan.get("tail_compression", {}).get("trim_closure")
                        == "verified-real-charge-v1")
        _tail_policy = (sample_plan.get("tail_compression") or {}).get("policy")

        if ordered != bool(header.get("ordered")):
            raise ValueError("GATE response_representation: got: a bank whose ordered layout disagrees "
                             "with the measured time reversal; fix: rebuild the bank")
        p0, p1 = (int(v) for v in header["line_panels"]["sample_span"])
        from file_io.tangential_store import dense_sample_rows
        held_ids_plan = tuple(int(i) for i in sample_plan.get("held_ids", ()))
        held_dense_raw = {i for i in held_ids_plan if not (p0 <= i < p1)}
        if omit_held is None:
            _held_already = bool(
                held_dense_raw
                and np.asarray(header["sample_written"], bool)[
                    :, dense_sample_rows(header, sorted(held_dense_raw))
                ].any()
            )
            omit_held = _should_omit_held(
                config,
                vertex=vertex,
                held_dense_raw=held_dense_raw,
                certify_trim=certify_trim,
                tail_policy=_tail_policy,
                meta=meta,
                header=header,
                held_already=_held_already,
            )
        else:
            omit_held = bool(omit_held) and bool(held_dense_raw)
        held_skip = frozenset(held_dense_raw) if omit_held else frozenset()
        receipt["held_samples_omitted"] = bool(omit_held)
        partnered = ordered and p1 > p0
        if partnered:
            from symmetry_maps import q_negation_index
            negative = np.asarray(q_negation_index((int(meta.nkx), int(meta.nky), int(meta.nkz))), dtype=np.int64)
            partner_qids = negative[qids]
            partner_provenance = bank_io.get("minus_q_operator_provenance")
            if partner_provenance is None:
                partner_provenance = dict(
                    coulomb=bank_io["coulomb"],
                    state_identity=bank_io["identity"],
                    operator="same original parent V and moment operator as Wc and M0..M3")
            receipt["minus_q_partner"] = dict(
                sample_span=[p0, p1], value="W_q(-conj z) = conj(W_{-q}(z))",
                operator_provenance=partner_provenance,
                original_parent_count=len(qids),
                full_q_rows=len(set(qids.tolist() + partner_qids.tolist())),
                green_stream="union of exact q and minus-q output rows in the same response panel",
                dyson="original parent V/contact for both; consumed by the line selection, never stored")

        mirror = None
        if partnered and vertex is not None:
            mirror = _minus_q_mirror_photon(vertex.families, meta, mesh_xy)
        elif partnered and wfns.green_parent is not None:
            mirror = _minus_q_mirror(wfns.green_parent.plan, sym, meta, mesh_xy)
        if mirror is not None:
            receipt["minus_q_partner"]["green_stream"] = (
                "parent q rows only; -q rows by the unitary inversion's unfold of the parent rows")

        def panel_rows(first, last):
            rows = qids[first:last].tolist()
            if partnered and mirror is None:
                rows = list(dict.fromkeys(rows + partner_qids[first:last].tolist()))
            return tuple(rows)

        def committed(sample):
            if sample in held_skip:
                return True
            if p0 <= sample < p1:
                return bool(np.asarray(header["line_written"], bool)[:, sample - p0].all())
            row = dense_sample_rows(header, (sample,))[0]
            return bool(np.asarray(header["sample_written"], bool)[:, row].all())

        n = meta.mu_basis.n_packed if vertex is None else vertex.n
        if ordered:
            receipt["ordered"] = True
        started = time.monotonic()
        _sample_stage_plan = _stage_plan_mod.plan_stage_memory(
            "response_bank.sample_bank", mesh_xy=mesh_xy, host_budget_override=0,
        )
        execute = _bank_execution(
            meta, mesh_xy, receipt, config,
            photon=vertex is not None, stage_plan=_sample_stage_plan,
        )
        ledger = meta.tangential_capacity
        ambient = ledger.live_stages
    from file_io.tangential_store import (dense_sample_rows, read_tangential_bank,
                                           tangential_bank_writer)
    from .tangential_execution import is_face, line_selection_execution, line_selection_price, line_selection_room
    response_rows = panel_rows(0, len(qids))
    row_index = {q: i for i, q in enumerate(response_rows)}
    face_bytes = 16 * n * n // mesh_xy.size
    caller_live = ambient
    # With broken time reversal a rank-local solve does q and -q of a charge parent on two ranks at once.
    solves = len(qids) * (2 if partnered and vertex is None else 1)
    from ._bank_coulomb import coulomb_is_real
    dyson, solve_slope, _, receipt["algebra"] = response_algebra(
        meta, config, mesh_xy=mesh_xy, n=n, parents=solves, photon=vertex is not None,
        real_root=vertex is None and coulomb_is_real(bank_io.get("coulomb"), len(qids), mesh_xy),
        even=vertex is None and not ordered)
    from common import collectives as _coll_rb

    def _balance_span_width(nq_tot: int, width: int) -> int:
        w = min(int(nq_tot), max(1, int(width)))
        if w >= int(nq_tot):
            return int(nq_tot)
        n_sp = -(-int(nq_tot) // w)
        return int(-(-int(nq_tot) // n_sp))

    def _plan_room(stages) -> int:
        from lxkit import memory as _mem_p
        if hasattr(ledger, "planning_room_bytes_per_rank"):
            return int(ledger.planning_room_bytes_per_rank(stages))
        return int(_mem_p.bucket(ledger.room_bytes_per_rank(stages)))

    dyson_is_local = (vertex is None and receipt["algebra"]["execution"] == "local")
    root_holder = _CoulombRootHolder(
        meta=meta,
        config=config,
        bank_io=bank_io,
        mesh_xy=mesh_xy,
        n_q=len(qids),
        n=n,
        dyson=dyson,
        dyson_is_local=dyson_is_local,
        vertex=vertex,
        wfns=wfns,
        stage_plan=_sample_stage_plan,
        certify_trim=certify_trim,
        tr_odd_census=tr_odd_census,
        execute=execute,
        coulomb_batch_fn=_coulomb_batch,
        spill_cache_fn=_spill_coulomb_cache_gpu,
        predict_staged_fn=_predict_roots_staged,
        q_span_slice_fn=_q_span_slice,
    )
    _ensure_roots_for_dyson = root_holder.ensure_for_dyson
    _vacate_roots_for_chi0 = root_holder.vacate_for_chi0
    if vertex is None and not root_holder.roots_staged:
        root_stage, _ = _reserve(meta, "coulomb_roots", len(qids) * face_bytes, book=False)
        dyson_ambient = ambient + (root_stage,)
    else:
        dyson_ambient = ambient

    def _measure_trim_roots_once(face_h):
        if not certify_trim:
            return
        from common.collectives import xy_tile_mesh
        roots_measured = receipt.setdefault("_trim_roots", {})
        for iq in range(len(qids)):
            if _self_negative(int(qids[iq]), meta) and iq not in roots_measured:
                root = _parent_row(face_h, iq, mesh_xy)
                roots_measured[iq] = _trim_field_program(xy_tile_mesh(root))(root, root)[0]

    carry_per_sample = 2 * len(response_rows) * face_bytes
    selection = None
    face_eigh_backend = "auto"

    _line_rows = ([int(meta.mu_basis.n_packed)] if vertex is None else
                  [int(b.n_packed) * (3 if f else 1) for f, b in enumerate(bank_io["mu_bases"])])
    _line_cap = (
        meta.tangential_recipe.get("line_direction_cap")
        if vertex is None and isinstance(getattr(meta, "tangential_recipe", None), dict)
        else None
    )

    def _sweep_supports_batch_output() -> bool:
        if not root_holder.roots_staged or vertex is not None:
            return False
        import inspect
        from .w_isdf import dyson_sym_sweep_1q
        return "output_layout" in inspect.signature(dyson_sym_sweep_1q).parameters

    def _effective_line_layout(sel) -> str:
        if sel is None or sel.execution != "local":
            return "face"
        if root_holder.roots_staged:
            return "batch" if _sweep_supports_batch_output() else "face"
        return "batch" if dyson.pair("batch") is not None else "face"

    def line_selector(execution, width, room):
        if vertex is None:
            from .tangential_directions import charge_line_selection
            all_trim = all(_self_negative(int(q), meta) for q in qids)
            return charge_line_selection(
                meta, mesh_xy=mesh_xy, ordered=ordered,
                execution=execution, nq=width,
                eigh_backend=face_eigh_backend, room=room,
                symmetric_complex=(not ordered) and all_trim,
            )
        from .tangential_sectors import sector_line_selection
        return sector_line_selection(bank_io, meta, mesh_xy=mesh_xy, execution=execution, nq=width,
                                     eigh_backend=face_eigh_backend, room=room)

    def line_route(width, carry):
        ledger.live_stages = dyson_ambient
        execution, resident, workspace = line_selection_execution(
            _line_rows, mesh=mesh_xy, ledger=ledger, nq=width, carry=carry,
            eigh_backend=face_eigh_backend, line_direction_cap=_line_cap)
        room = line_selection_room(ledger, resident, carry=carry) if execution == "face" else None
        return line_selector(execution, width, room), resident, workspace

    def _admit_line_selection(width, carry, *, extra_q_width=None):
        sel, res, ws = line_route(width, carry)
        receipt.setdefault("line_selection", dict(samples=[p0, p1])).update(
            execution=sel.execution,
            resident_bytes_per_rank=res,
            workspace_bytes_per_rank=ws,
            **({"q_width": extra_q_width} if extra_q_width is not None else {}),
        )
        return sel, res, ws, _effective_line_layout(sel)

    selection, selection_resident, selection_workspace, line_layout = None, 0, 0, "face"
    _room_before_line = _plan_room(dyson_ambient)
    _streamable_line = bool(vertex is not None or getattr(wfns, "green_parent", None) is not None)
    _held_rule_pre = (getattr(meta, "tangential_response_rules", None) or {}).get("frequency")
    _est_plan_cap = (
        max(
            (sum(1 for m in g["members"] if int(m) not in held_skip)
             for g in _held_rule_pre["rule_groups"]),
            default=1,
        )
        if (_held_rule_pre is not None and _held_rule_pre.get("rule_groups"))
        else max(1, len(z) - len(held_skip))
    )
    _defer_line_route = _should_defer_line_route(
        p0=p0, p1=p1, carry_per_sample=carry_per_sample,
        room_bytes=_room_before_line, plan_cap=_est_plan_cap,
        streamable=_streamable_line,
    )
    if p1 > p0 and not _defer_line_route:
        selection, selection_resident, selection_workspace, line_layout = _admit_line_selection(
            len(qids), carry_per_sample)
    subtile_2d = None
    with timing.section('bank.window_geometry', announce=True,
                              label="tangential frequency rule construction"):
        support = response_support(wfns, meta, sample_plan, receipt, print_fn=print_fn)
        ledger.live_stages = ambient
        _force_2d = bank_io.get("_force_chi_subtile_2d") if isinstance(bank_io, dict) else None
        _ordered_pair_ok = bool(partnered and vertex is None and direct_head is None
                                and not certify_trim and not tr_odd_census)
        _has_dense_samples = any(
            not (p0 <= i < p1) and i not in held_skip for i in range(len(z))
        )
        tables_reserved = []

        def reserve_kconv_tables():
            nonlocal ambient, dyson_ambient
            if vertex is None and not tables_reserved:
                from .w_isdf import charge_kconv_table_bytes
                tables, _ = _reserve(meta, "kconv_tables", charge_kconv_table_bytes(), book=False)
                tables_reserved.append(tables)
                ambient += (tables,)
                dyson_ambient += (tables,)
                ledger.live_stages = ambient

        from runtime.aot_memory import agreed_chunk, agreed_chunks, check_chunk
        from common.gpu_utils import device_budget_bytes
        from lxkit import memory
        scratch = _stream_scratch(wfns, meta, mesh_xy, vertex)

        _room_amb = _plan_room(ambient)
        _room_dyson_amb = _plan_room(dyson_ambient)
        rules_pre = (None if "blocks" in support else
                     response_quadrature(meta, sample_plan, receipt, support,
                                         group_size=len(z), print_fn=print_fn))
        _base_rule_groups = None
        if rules_pre is not None and held_skip:
            _base_rule_groups = _drop_held_from_groups(rules_pre["plan"]["rule_groups"], held_skip)
            rules_pre = dict(rules_pre, groups=_drop_held_from_groups(rules_pre["groups"], held_skip))
            receipt["rule"]["groups"] = [
                dict(members=[int(m) for m in g["members"]], count=int(g["count"]),
                     sampled_error=g["sampled_error"].tolist(),
                     coefficient_mass=g["coefficient_mass"].tolist(),
                     **({"causal_orders": g["causal_orders"]} if "causal_orders" in g else {}))
                for g in rules_pre["groups"]
            ]
            receipt["nodes"] = int(sum(g["count"] for g in rules_pre["groups"]))
        plan_cap = (max(1, len(z) - len(held_skip)) if rules_pre is None else
                    max((len(g["members"]) for g in rules_pre["groups"]), default=1))
        if (p1 > p0 and selection is None
                and not _should_defer_line_route(
                    p0=p0, p1=p1, carry_per_sample=carry_per_sample,
                    room_bytes=_room_dyson_amb, plan_cap=plan_cap, streamable=_streamable_line,
                )):
            selection, selection_resident, selection_workspace, line_layout = _admit_line_selection(
                len(qids), carry_per_sample)

        def _choose_subtile_for(g_eff: int, *, out_host_spill: bool):
            if vertex is None and getattr(wfns, "green_parent", None) is not None and "blocks" not in support:
                return _choose_tangential_subtile_2d(
                    wfns, meta, mesh_xy,
                    n_out=2 * int(g_eff), n_q_out=len(response_rows),
                    out_host_spill=bool(out_host_spill),
                    _force_chi_subtile_2d=_force_2d,
                )
            return None

        from common.collectives import disk_q_spill_policy, tier_pin_policy
        _force_disk_stream = (disk_q_spill_policy() == "on")
        _force_host_stream = (not _force_disk_stream and tier_pin_policy() == "host")
        _subtile_is_host_spill = bool(
            _force_disk_stream
            or _force_host_stream
            or root_holder.roots_staged
            or plan_cap * carry_per_sample > _room_amb
        )
        subtile_2d = _choose_subtile_for(
            plan_cap,
            out_host_spill=_subtile_is_host_spill,
        )
        segments = stream_segments(wfns, meta, mesh_xy, len(response_rows), vertex, subtile_2d=subtile_2d)

        if (p1 > p0 and selection is not None
                and not (segments is not None and plan_cap * carry_per_sample > _room_dyson_amb)
                and hasattr(selection, "precompile_ahead")):
            selection.precompile_ahead()

        def device_groups(*, require_all: bool = False):
            nonlocal selection, selection_resident, selection_workspace, line_layout
            ledger.live_stages = dyson_ambient
            if root_holder.roots_staged:
                r_abs = h_abs = None
                coulomb_phase = (0, 0)
                d_lb = (0, 3 * face_bytes)
            else:
                r_abs, h_abs = root_holder.abstract_dyson_roots()
                if vertex is not None:
                    coulomb_phase = (0, 0)
                else:
                    from distrib_la import (
                        analytic_op_bytes as _analytic_op_bytes,
                        decide_route as _decide_route,
                        local_eigh_workspace as _local_eigh_ws,
                        mesh_platform as _mesh_platform,
                        plan as _dla_plan,
                    )
                    _coul_ranks = max(1, int(mesh_xy.size))
                    _coul_nb = len(qids)
                    _coul_mat = int(n) * int(n) * 16
                    _coul_local_b = -(-_coul_nb // _coul_ranks)
                    _coul_layout = dense_layout(meta, config, mesh_xy, int(n))
                    _dist_plan = None
                    if _coul_ranks > 1:
                        try:
                            _dist_plan = _dla_plan(
                                "eigh", mesh_xy, n=int(n), backend="distributed",
                                batched_route="auto", budget_bytes=0, price_only=True,
                            )
                        except (RuntimeError, ValueError):
                            _dist_plan = None
                    _dist_mesh_b = 0
                    if (
                        _dist_plan is not None
                        and _dist_plan.backend not in ("native", "native2d", "one_device")
                        and (_mesh_platform(mesh_xy) != "cpu" or int(n) >= 256)
                    ):
                        _dist_mesh_b = int(_dist_plan.mesh_bytes("eigh", _coul_nb, int(n), np.complex128) or 0)
                    _dist_dense_b = int(response_dense_workspace(
                        mesh_xy, int(n), _coul_nb, receipt["algebra"]["execution"],
                        with_eigh=True, eigh_plan=_dist_plan,
                    )["total"])
                    _dist_coul_ws = max(_dist_mesh_b, _dist_dense_b + 4 * face_bytes)
                    if _coul_layout == "distributed":
                        _coul_ws = _dist_coul_ws
                    else:
                        _room_coul = max(0, int(ledger.room_bytes_per_rank(dyson_ambient)))
                        _coul_dec = _decide_route(
                            "eigh", nb=_coul_nb, n=int(n), dtype=np.complex128, mesh=mesh_xy,
                            room=_room_coul,
                            whole_mesh_available=(_coul_ranks > 1 and _dist_plan is not None),
                            provider_bytes=_dist_coul_ws if _dist_coul_ws > 0 else None,
                            record=False,
                        )
                        if _coul_dec.local_batch:
                            _loc_eigh_b = int(_local_eigh_ws(
                                mesh_xy, _coul_local_b, int(n), np.complex128, batched=True,
                            ))
                            _coul_ws = max(
                                int(_coul_dec.workspace_bytes or 0),
                                int(_analytic_op_bytes("eigh", int(n), np.complex128)),
                                2 * _coul_local_b * _coul_mat + _loc_eigh_b,
                            )
                        else:
                            _coul_ws = max(int(_coul_dec.workspace_bytes or 0), _dist_coul_ws)
                    coulomb_phase = (_coul_nb * face_bytes, _coul_ws)
                d_lb = _dyson_phase_lower_bound(
                    r_abs, h_abs, mesh_xy,
                    nq=len(qids), n=n,
                    extra=() if vertex is None else (contact,),
                    mirrored=mirror is not None,
                )

            def _pre_over_room(sel_r: int, sel_w: int):
                chosen_lb = max(
                    (coulomb_phase, (sel_r + d_lb[0], d_lb[1]), (sel_r, sel_w)),
                    key=lambda rw: int(rw[0]) + int(rw[1]),
                )
                lb_fixed = max(int(scratch), int(chosen_lb[0]) + int(chosen_lb[1]))
                neg_lb, dev_room_pre = agreed_chunks(
                    -lb_fixed, int(ledger.room_bytes_per_rank(dyson_ambient)),
                )
                if plan_cap * carry_per_sample + (-neg_lb) > dev_room_pre:
                    return None, 0, int(device_budget_bytes()) - dev_room_pre, dev_room_pre
                return None

            if require_all:
                sel_res_pre, sel_ws_pre = (
                    (0, 0) if selection is None else (selection_resident, selection_workspace)
                )
                early = _pre_over_room(sel_res_pre, sel_ws_pre)
                if early is not None:
                    return early
            need_line_sel = bool(p1 > p0 and selection is None)
            if need_line_sel:
                selection, selection_resident, selection_workspace, line_layout = _admit_line_selection(
                    len(qids), carry_per_sample)
            sel_res, sel_ws = (0, 0) if selection is None else (selection_resident, selection_workspace)
            if require_all and need_line_sel:
                early = _pre_over_room(sel_res, sel_ws)
                if early is not None:
                    return early
            if root_holder.roots_staged:
                d_phase = (0, 3 * face_bytes)
            else:
                d_phase = _dyson_phase(
                    dyson, solve_slope, r_abs, h_abs, mesh_xy, receipt["algebra"]["execution"],
                    nq=len(qids), n=n, extra=() if vertex is None else (contact,),
                    mirrored=mirror is not None, pair_layout=line_layout,
                    ordered_pair=_ordered_pair_ok, pref=receipt["algebra"]["prefactor"],
                    has_dense=_has_dense_samples,
                )
            # Downstream phases beside a device-resident carry bank run sequentially:
            #   (1) coulomb_sqrt (before line panels exist): coulomb_phase
            #   (2) sample_dyson (beside retained line panels): (sel_res + d_phase[0], d_phase[1])
            #   (3) line_selection: (sel_res, sel_ws)
            # Price the peak single phase (never sum sequential workspaces, never omit coulomb_sqrt).
            chosen_d = max(
                (coulomb_phase, (sel_res + d_phase[0], d_phase[1]), (sel_res, sel_ws)),
                key=lambda rw: int(rw[0]) + int(rw[1]),
            )
            if require_all:
                neg_cr, neg_cw, dev_room_pre = agreed_chunks(
                    -int(chosen_d[0]), -int(chosen_d[1]),
                    int(ledger.room_bytes_per_rank(dyson_ambient)),
                )
                if plan_cap * carry_per_sample + (-neg_cr) + (-neg_cw) > dev_room_pre:
                    return None, 0, int(device_budget_bytes()) - dev_room_pre, dev_room_pre
            sizing = partial(response_group_size, meta, mesh_xy, carry_per_sample=carry_per_sample,
                             selection=chosen_d, **sweep_ceiling)
            # What fits beside the solve; the stream is compiled for that many samples only.
            most, _, room, live = sizing(n_samples=plan_cap, stream_workspace=0)
            if require_all and most < plan_cap:
                return None, most, live, room
            workspace, whole = _stream_workspace(wfns, meta, mesh_xy, support, q_ids=response_rows,
                n_outputs=2 * most, ordered=ordered, vertex=vertex)
            reserve_kconv_tables()
            ledger.live_stages = dyson_ambient
            with timing.section('bank.plan.direct'):
                size, fixed, room, live = sizing(n_samples=most, stream_workspace=workspace)
            if require_all and int(size) < int(plan_cap):
                # StreamedBank runs all plan_cap samples in 1 pass; never compile a throwaway size < plan_cap.
                return None, int(size), live, room
            with timing.section('bank.memcheck.direct'):
                check = check_chunk(
                    size, stage="response direct stream",
                    build=lambda g: _stream_executable(wfns, meta, mesh_xy, support,
                        q_ids=response_rows, n_outputs=2 * g, ordered=ordered, vertex=vertex),
                    compiled=whole if size == most else None,
                    fixed=fixed, per_unit=carry_per_sample, room=room,
                    extra=lambda g, _: g * carry_per_sample + scratch)
            return check, agreed_chunk(check.chunk), live, room

        host_reserved = _planned_host_bank_bytes(
            bank_io, meta, ordered=ordered, nq=len(qids), mesh_xy=mesh_xy, vertex=vertex,
        )
        residence_of = partial(
            response_bank_residence, meta, segments=segments, n_samples=plan_cap,
            carry_per_sample=carry_per_sample, host_reserved=host_reserved)
        # One more pass over the time nodes against the samples' own work and against storing them.
        pass_costs = None if rules_pre is None or vertex is not None or wfns.green_parent is None else (
            sample_pass_costs(n_samples=plan_cap, n_q=len(response_rows), n_mu=n,
                              n_parent=int(wfns.green_parent.plan.n_parent), n_band=int(wfns.slices.nb_full),
                              n_nodes=max(int(g["count"]) for g in rules_pre["groups"])))
        # As far as further passes cost no more than a tenth of the samples' work, the sweep stays below what
        # the pole fit will take: the run's memory is then that of the fit, whatever the budget allows.
        sweep_ceiling = {}
        further = 0 if pass_costs is None else int(0.1 * pass_costs[1] / pass_costs[0])
        if further > 0:
            from .tangential_screening import _tangential_stage4_peak_with_f
            sweep_ceiling = dict(
                least=-(-plan_cap // (1 + further)),
                ceiling=max(int(device_budget_bytes()) // 4,
                            int(_tangential_stage4_peak_with_f(wfns, meta, mesh_xy))))
        check, group_size = None, 0
        streamable = segments is not None
        if not (streamable and (_force_disk_stream or _force_host_stream)):
            if not streamable or (
                    plan_cap * carry_per_sample <= _plan_room(dyson_ambient)
                    and not bool(getattr(subtile_2d, "out_host_spill", False))):
                check, group_size, live, room = device_groups(require_all=streamable)
            if check is None and pass_costs is not None:
                check, group_size, live, room = device_groups()
                store_kind = residence_of(group_size=0)[0]
                if (group_size > 0
                        and store_kind in _FLOP_PER_STORED_BYTE
                        and passes_beat_store(-(-plan_cap // group_size), pass_costs, store_kind)):
                    streamable = False
                else:
                    check, group_size = None, 0
        residence, residence_receipt = residence_of(group_size=group_size)
        if segments is not None and not streamable:
            residence, residence_receipt = "device", dict(
                residence_receipt, reason=f"{-(-plan_cap // group_size)} groups of up to {group_size} samples on "
                "the devices: another pass over the time nodes costs less than storing the samples")
        stream_bank = None
        if residence != "device":
            from file_io.slab_io import StreamedBank
            # Always keep all plan_cap samples in 1 chi0(tau) pass via host RAM or O_DIRECT disk
            # (splitting into 2 host groups doubles chi0 Green-pair compute for ~5-8 s I/O),
            # EXCEPT when even the finest 2D sub-tile grid exceeds GPU room_q under a tight cap.
            disk_group = plan_cap
            _orig_dev_fit = int(residence_receipt.get("group_size", 0))
            if _force_disk_stream and residence != "file":
                residence = "file"
                residence_receipt = dict(
                    residence_receipt,
                    reason="streamed; LORRAX_DISK_Q_SPILL=1 forces per-rank disk tier",
                )
            elif _force_host_stream and residence != "host":
                residence = "host"
                residence_receipt = dict(
                    residence_receipt,
                    reason="streamed; LORRAX_TIER_PIN=host forces per-rank host tier",
                )
            # If subtile_2d was initially planned as device-resident (carrying full acc_full + acc_sub),
            # re-plan it for host-spill streaming BEFORE comparing peak_bytes against 0.90 * room_q so
            # we never needlessly halve disk_group (2x chi0(tau) compute) against an inflated peak.
            if not _subtile_is_host_spill:
                _subtile_is_host_spill = True
                subtile_2d = _choose_subtile_for(disk_group, out_host_spill=True)
                segments = stream_segments(
                    wfns, meta, mesh_xy, len(response_rows), vertex, subtile_2d=subtile_2d,
                )
            _subtile_room_q = (
                _tangential_subtile_room_bytes(wfns, meta, mesh_xy)[2]
                if (vertex is None and getattr(wfns, "green_parent", None) is not None)
                else None
            )

            def _refresh_stream_residence(g_cur: int) -> None:
                nonlocal residence, residence_receipt
                residence, residence_receipt = response_bank_residence(
                    meta, segments=segments, n_samples=g_cur,
                    carry_per_sample=carry_per_sample, group_size=0,
                    host_reserved=host_reserved,
                )
                residence_receipt = dict(residence_receipt, group_size=_orig_dev_fit)
                if _force_disk_stream and residence != "file" and segments is not None:
                    residence = "file"
                    residence_receipt = dict(
                        residence_receipt,
                        reason="streamed; LORRAX_DISK_Q_SPILL=1 forces per-rank disk tier",
                    )
                elif _force_host_stream and residence != "host" and segments is not None:
                    residence = "host"
                    residence_receipt = dict(
                        residence_receipt,
                        reason="streamed; LORRAX_TIER_PIN=host forces per-rank host tier",
                    )

            while True:
                if segments is None:
                    if check is None:
                        check, group_size, live, room = device_groups(require_all=False)
                    residence = "device"
                    residence_receipt = dict(
                        residence_receipt,
                        reason="no row-pass engine on this stream; sample groups on the devices",
                    )
                    break
                _st_peak = None if subtile_2d is None else getattr(subtile_2d, "peak_bytes", None)
                if (
                    _st_peak is not None
                    and _subtile_room_q is not None
                    and _subtile_room_q > 0.0
                    and float(_st_peak) > 0.90 * _subtile_room_q
                    and disk_group > 1
                ):
                    disk_group = -(-disk_group // 2)
                    subtile_2d = _choose_subtile_for(disk_group, out_host_spill=True)
                    segments = stream_segments(
                        wfns, meta, mesh_xy, len(response_rows), vertex, subtile_2d=subtile_2d,
                    )
                    _refresh_stream_residence(disk_group)
                    continue
                stream_bank = StreamedBank(mesh_xy, root=bank_io["root"], label="chi",
                    kind=residence, n_out=2 * disk_group, q=len(response_rows),
                    segments=segments[0], tile=segments[1])
                if stream_bank.fits:
                    if _sb_holder is not None:
                        _sb_holder[0] = stream_bank
                    break
                stream_bank = None
                if check is None:
                    check, group_size, live, room = device_groups(require_all=False)
                if -(-disk_group // 2) <= group_size:
                    residence = "device"
                    residence_receipt = dict(residence_receipt, reason="streamed bank refused by "
                        "the filesystem (capacity); sample groups on the devices")
                    break
                disk_group = -(-disk_group // 2)
                subtile_2d = _choose_subtile_for(disk_group, out_host_spill=True)
                segments = stream_segments(
                    wfns, meta, mesh_xy, len(response_rows), vertex, subtile_2d=subtile_2d,
                )
                _refresh_stream_residence(disk_group)
        if residence == "device":
            if subtile_2d is not None and bool(getattr(subtile_2d, "out_host_spill", False)):
                subtile_2d = (
                    _choose_tangential_subtile_2d(
                        wfns, meta, mesh_xy,
                        n_out=2 * int(group_size), n_q_out=len(response_rows),
                        out_host_spill=False,
                        _force_chi_subtile_2d=_force_2d,
                    )
                    if (vertex is None and getattr(wfns, "green_parent", None) is not None
                        and "blocks" not in support)
                    else None
                )
            elif subtile_2d is not None and int(group_size) < int(plan_cap):
                subtile_2d = _choose_subtile_for(int(group_size), out_host_spill=False)
            receipt["group_check"] = dict(chunk=check.chunk, agreed=group_size, analytic=check.analytic,
                compiled=check.compiled_bytes, price=check.price, live=live, room=room,
                recompiled=check.recompiled, seconds=check.seconds)
        else:
            group_size = disk_group
            if disk_group < plan_cap and "groups of" not in residence_receipt.get("reason", ""):
                residence_receipt = dict(residence_receipt, reason=residence_receipt["reason"]
                                         + f"; {residence} groups of {disk_group} samples")
        del check
        _dev_fit = int(residence_receipt.get("group_size", 0))
        receipt["bank_residence"] = dict(
            residence_receipt,
            residence=residence,
            group_size=int(group_size),
            **({"device_fit_group_size": _dev_fit} if _dev_fit != int(group_size) else {}),
        )
        if rules_pre is None:
            rules = response_quadrature(meta, sample_plan, receipt, support,
                                        group_size=group_size, print_fn=print_fn)
        else:
            rules = rules_pre
            if group_size < plan_cap:
                src_groups = _base_rule_groups if _base_rule_groups is not None else rules["plan"]["rule_groups"]
                rules["groups"] = [
                    dict(rule, **{key: rule[key][a:a + group_size] for key in
                                  ("members", "value", "derivative",
                                   "sampled_error", "coefficient_mass")})
                    for rule in src_groups
                    for a in range(0, len(rule["members"]), group_size)]
                receipt["rule"]["group_size"] = group_size
                receipt["rule"]["groups"] = [
                    dict(members=[int(m) for m in g["members"]], count=int(g["count"]),
                         sampled_error=g["sampled_error"].tolist(),
                         coefficient_mass=g["coefficient_mass"].tolist())
                    for g in rules["groups"]]
                receipt["nodes"] = int(sum(g["count"] for g in rules["groups"]))
            else:
                receipt["rule"]["group_size"] = group_size
        rules["slots"] = max(len(g["members"]) for g in rules["groups"])
        meta._last_direct_stream = dict(
            n_outputs=2 * rules["slots"], q_ids=tuple(response_rows),
            band_ranges=rules["band_ranges"], ordered=ordered, vertex=vertex,
            streamed=(stream_bank is not None))
        if (vertex is None and stream_bank is None and wfns.green_parent is not None
                and tuple(response_rows) == tuple(qids)):
            from file_io.tangential_store import charge_representation
            if charge_representation(meta) and _charge_moment_passes(wfns, meta, mesh_xy, ordered) is not None:
                n_mom_out = 4 if ordered else 2
                n_mom_nodes = sum(len(t) for t in EVEN_MOMENT_TERMS) + (
                    sum(len(t) for t in ODD_MOMENT_TERMS) if ordered else 0)
                e_mom, f_mom, u_mom, ref_mom, _ = response_weights(wfns, meta)
                eff_mom_ranges = _effective_moment_band_ranges(f_mom, u_mom, e_mom - ref_mom)
                mom_ranges = _moment_band_ranges(f_mom, u_mom)
                cbr = rules["band_ranges"]
                import minimax as _mm
                will_reuse_direct = (
                    2 * rules["slots"] >= n_mom_out
                    and n_mom_nodes <= _mm.RESPONSE_NODE_CAPACITY
                    and eff_mom_ranges is not None
                    and (cbr is None or all(a >= c and b <= d for (a, b), (c, d) in zip(eff_mom_ranges, cbr)))
                    and 2 * rules["slots"] * len(qids) * face_bytes <= ledger.room_bytes_per_rank(ambient)
                )
                mom_carry_bytes = n_mom_out * len(qids) * face_bytes
                if not will_reuse_direct and mom_carry_bytes <= ledger.room_bytes_per_rank(ambient):
                    mom_kernel, mom_fixed, _ = _charge_moment_kernel(
                        wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(qids), ordered=ordered,
                        band_ranges=mom_ranges, stream_pass=False)
                    S = jax.ShapeDtypeStruct
                    n_par = int(wfns.green_parent.plan.n_parent)
                    nb_full = int(wfns.slices.nb_full)
                    rep3 = NamedSharding(mesh_xy, P(None, None, None))
                    rep0 = NamedSharding(mesh_xy, P())
                    _compiled(mom_kernel, (
                        *mom_fixed,
                        S((4, n_par, nb_full), jnp.float64, sharding=rep3),
                        S((4, n_par, nb_full), jnp.float64, sharding=rep3),
                        S((), jnp.float64, sharding=rep0),
                    ), ahead=True)
        if stream_bank is not None:
            pass_carry = 2 * rules["slots"] * len(response_rows) * 16 * max(r * c for r, c, _ in segments[0])
            if subtile_2d is not None and vertex is None and getattr(wfns, "green_parent", None) is not None:
                from .w_isdf import _charge_window_kconv
                _charge_window_kconv(
                    mesh_xy, (int(meta.nkx), int(meta.nky), int(meta.nkz)),
                    wfns.green_parent.plan, subtile_2d.R, n_out=1, complete=False,
                    cols=subtile_2d.S_cols,
                )
            else:
                response_stream(wfns, meta, mesh_xy=mesh_xy, q_ids=response_rows,
                    n_outputs=2 * rules["slots"], pair_mode="direct", bank_carry=True, ordered=ordered,
                    vertex=vertex, band_ranges=rules["band_ranges"], stream_pass=0, node_poly=True)
            reserve_kconv_tables()
            finish = segments[2]
            receipt["bank_residence"].update(stream_bank.receipt(),
                device_bytes_per_rank=max(stream_bank.in_flight * pass_carry, 3 * carry_per_sample))
    n_live_samples = sum(1 for i in range(len(z)) if i not in held_skip)
    progress = LoopProgress(max(1, n_live_samples), title="polarizability chi0(z) and W(q, z) sweep",
                            item_name="frequency",
                            max_updates=min(max(1, n_live_samples), 10)).start()
    _v_plus_live_host = _live_v_plus_host_bytes(
        bank_io,
        nq=len(qids),
        face_bytes=face_bytes,
        roots_staged=root_holder.roots_staged,
        roots_tier=root_holder.tier,
        stream_bank=stream_bank,
        bank_residence=receipt.get("bank_residence"),
        mesh_xy=mesh_xy,
        vertex=vertex,
    )
    v_plus_cache = _DysonVPlusCache(
        mesh_xy=mesh_xy,
        n_q=len(qids),
        n=n,
        reuse_expected=bool(n_live_samples >= 2 or (ordered and p1 > p0)),
        vertex=vertex,
        scratch_dir=bank_io.get("root") if isinstance(bank_io, dict) else None,
        stage_plan=_sample_stage_plan,
        live_host_bytes=_v_plus_live_host,
        force=bank_io.get("_force_dyson_v_plus_cache") if isinstance(bank_io, dict) else None,
    )

    def read_constant(span, bank_handle):
        if vertex is None:
            return 0.
        io_started = time.monotonic()
        constant = read_tangential_bank(bank_handle, span, meta=meta, header=header,
                                         fields=("constant",))["constant"]
        receipt["seconds"]["io"] = receipt["seconds"].get("io", 0.) + time.monotonic() - io_started
        return constant

    def solve(raw, partner, q0, q1, bank_handle, sample, need_value=True, layout="face",
              constant=None, preserve_raw=False, pad_to=None):
        mirrored = partner and mirror is not None
        selected = (partner_qids if partner and not mirrored else qids)[q0:q1]
        rows = np.asarray([row_index[int(q)] for q in selected])
        roots_staged_now = root_holder.roots_staged
        copy_pair_for_donate = bool(preserve_raw and not (roots_staged_now and vertex is None))

        def chi_rows(fields, *, conjugate=False):
            view = (raw if isinstance(raw, (_MemberRows, _MemberPair, _RowWindow, _MappedRowWindow))
                    else _MemberRows(raw, 0))
            if not mirrored:
                if copy_pair_for_donate and isinstance(view, _MemberPair):
                    return tuple(view.take(i, rows, conjugate=conjugate, copy=True) for i in fields)
                return tuple(view.take(i, rows, conjugate=conjugate) for i in fields)
            from runtime.tiles import tile_units
            step = tile_units(MIRROR_TILE_STACKS * len(fields) * face_bytes, len(rows))
            parts = [mirror(tuple(view.take(i, rows[a:a + step]) for i in fields), q0 + a,
                            q0 + min(a + step, len(rows))) for a in range(0, len(rows), step)]
            out = parts[0] if len(parts) == 1 else tuple(
                _concat_axis0(tuple(column)) for column in zip(*parts))
            return tuple(_conj_array(x) for x in out) if conjugate else out

        span = (int(q0), int(q1))
        if constant is None:
            constant = read_constant(span, bank_handle)
        head_update = None
        if direct_head is not None and q0 == 0:
            from .photon_direct_head import add_direct_gamma_field
            head_update = direct_head["constant"] + (
                direct_head["Wc_minus_q"][sample] if partner else direct_head["Wc"][sample])

            def gamma_add(packed, coefficient):
                return add_direct_gamma_field(packed, coefficient,
                    gamma_vectors=direct_head["gamma_vectors"],
                    layout=bank_io["photon_layout"], mesh=mesh_xy)

        fields = 2 if need_value else 1
        live_rows = ledger.live_stages
        rows_stage, _ = _reserve(meta, "sample_rows", 0, (fields + bool(partner)) * len(rows) * face_bytes,
                                 book=False)
        ledger.live_stages = live_rows + (rows_stage,)
        chi, *chi_value = chi_rows((1, 0) if need_value else (1,), conjugate=bool(partner))
        if need_value:
            chi_value, = chi_value
        census_chi = chi_value + 0 if need_value and ordered and tr_odd_census and not partner else None
        h = None
        h_owned_local = False
        if roots_staged_now and vertex is None:
            import inspect
            from .w_isdf import dyson_sym_slope_1q, dyson_sym_sweep_1q
            from common import collectives as _coll_d
            dyson_backend = "off" if receipt["algebra"]["execution"] == "local" else "distributed"
            dyson_route = receipt["algebra"].get("batched_route", "auto")
            dyson_pref = float(receipt["algebra"]["prefactor"])
            nb_span = int(q1 - q0)
            _preserved_ids = (
                {id(raw._pair[0]), id(raw._pair[1])}
                if (preserve_raw and isinstance(raw, _MemberPair))
                else ()
            )
            _can_consume_dchi = (id(chi) not in _preserved_ids)
            roots_cur = root_holder.roots
            if need_value:
                _can_consume_chi = (id(chi_value) not in _preserved_ids)
                _sweep_params = inspect.signature(dyson_sym_sweep_1q).parameters
                _chi_box, _dchi_box = [chi_value], [chi]
                _donate_chi_eff = True if nb_span > 1 else _can_consume_chi
                _donate_dchi_eff = True if nb_span > 1 else _can_consume_dchi

                def _take_span(box, a: int, b: int, *, can_consume: bool, donate_eff: bool):
                    arr = box[0]
                    if a == 0 and b == nb_span:
                        if can_consume:
                            box[0] = None
                            return arr
                        if donate_eff:
                            from lxkit import device_copy
                            return device_copy(arr) if isinstance(arr, jax.Array) else np.array(arr, copy=True)
                        return arr
                    sl = _q_span_slice(arr, a, b, mesh_xy)
                    if can_consume and b >= nb_span:
                        box[0] = None
                        _coll_d.release_host_spill(arr)
                    return sl

                _chi_1q = lambda pos, _q: _take_span(_chi_box, int(pos), int(pos) + 1,
                                                     can_consume=_can_consume_chi, donate_eff=_donate_chi_eff)
                _dchi_1q = lambda pos, _q: _take_span(_dchi_box, int(pos), int(pos) + 1,
                                                      can_consume=_can_consume_dchi, donate_eff=_donate_dchi_eff)
                _chi_span = lambda a, b: _take_span(_chi_box, int(a), int(b),
                                                    can_consume=_can_consume_chi, donate_eff=_donate_chi_eff)
                _dchi_span = lambda a, b: _take_span(_dchi_box, int(a), int(b),
                                                     can_consume=_can_consume_dchi, donate_eff=_donate_dchi_eff)

                _sweep_kw = dict(
                    q_indices=range(q0, q1), n=n, pref=dyson_pref, mesh_xy=mesh_xy,
                    backend=dyson_backend, batched_route=dyson_route, wfns=None,
                    donate_chi=_donate_chi_eff, donate_dchi=_donate_dchi_eff,
                )
                if "chi_span_fn" in _sweep_params:
                    _sweep_kw["chi_span_fn"] = (
                        (lambda a, b: (_chi_span(a, b), _dchi_span(a, b)))
                        if "dchi_span_fn" not in _sweep_params else _chi_span
                    )
                if "dchi_span_fn" in _sweep_params:
                    _sweep_kw["dchi_span_fn"] = _dchi_span
                if "output_layout" in _sweep_params and layout == "batch":
                    _sweep_kw["output_layout"] = "batch"
                _eff_dyson_stage_plan = _sample_stage_plan
                if _eff_dyson_stage_plan is not None and stream_bank is None:
                    _led_cur_r = getattr(ledger, "room_bytes", None)
                    if _led_cur_r is not None:
                        _eff_dyson_stage_plan = _eff_dyson_stage_plan.with_updates(
                            entry_room_bytes=min(
                                int(_eff_dyson_stage_plan.entry_room_bytes),
                                max(0, int(_led_cur_r)),
                            ),
                        )
                if "stage_plan" in _sweep_params and _eff_dyson_stage_plan is not None:
                    _sweep_kw["stage_plan"] = _eff_dyson_stage_plan
                elif "room_bytes" in _sweep_params and _eff_dyson_stage_plan is not None:
                    _sweep_kw["room_bytes"] = int(_eff_dyson_stage_plan.entry_room_bytes)
                try:
                    from . import w_dyson as _wd_mod
                    _use_v_1q_sweep = False
                    _b_q_plan = None
                    _eff_room_b = None
                    if v_plus_cache.face_enabled and dyson_sym_sweep_1q is _wd_mod.dyson_sym_sweep_1q:
                        from common.gpu_utils import device_budget_bytes as _dev_bud_b
                        from common.q_sweep import choose_q_batch_width as _choose_bq
                        from distrib_la import Plan as _DlaPlan, ROUTE_BATCH_RESHARD as _RBR, plan as _dla_plan
                        from lxkit import memory as _lx_m_bq
                        _eff_room_b = (
                            int(_eff_dyson_stage_plan.entry_room_bytes)
                            if _eff_dyson_stage_plan is not None else None
                        )
                        _room_key_b = (
                            None if _eff_room_b is None
                            else _lx_m_bq.bucket(_eff_room_b, step=256 << 20)
                        )
                        _eff_route_b = _RBR if dyson_backend == "off" else str(dyson_route)
                        _b_q_plan = _dla_plan(
                            "solve_lu", mesh_xy, backend=dyson_backend, n=n,
                            batched_route=_eff_route_b, budget_bytes=_room_key_b,
                        )
                        try:
                            _avail_bq = (
                                float(_eff_room_b) if _eff_room_b is not None
                                else float(_dev_bud_b())
                            )
                        except Exception:
                            _avail_bq = 0.0
                        _b_q_val = _choose_bq(
                            nb_span, n, mesh_xy, _avail_bq,
                            matrices_per_q=6.0, max_mult=16,
                            allow_batch_reshard=bool(
                                isinstance(_b_q_plan, _DlaPlan) and _eff_route_b != "distributed"
                            ),
                        )
                        _use_v_1q_sweep = (_b_q_val == 1)
                    _dys_t0 = time.monotonic()
                    with timing.section("bank.dispatch.sample_dyson",
                                        label="tangential bank sample_dyson dispatch"):
                        if _use_v_1q_sweep:
                            value, slope = _dyson_staged_1q_sweep_with_v(
                                roots_cur, v_plus_cache,
                                q_indices=range(q0, q1), n=n, pref=dyson_pref, mesh_xy=mesh_xy,
                                chi_1q_fn=_chi_1q, dchi_1q_fn=_dchi_1q,
                                output_layout=("batch" if layout == "batch" else "face"),
                                backend=dyson_backend, batched_route=dyson_route,
                                room_bytes=_eff_room_b,
                                donate_chi=_donate_chi_eff, donate_dchi=_donate_dchi_eff,
                                lu_plan=_b_q_plan,
                            )
                        else:
                            value, slope = dyson_sym_sweep_1q(
                                roots_cur, chi_1q_fn=_chi_1q, dchi_1q_fn=_dchi_1q, **_sweep_kw,
                            )
                        _wait_arrays((value, slope))
                    receipt["seconds"]["sample_dyson_dispatch"] = (
                        receipt["seconds"].get("sample_dyson_dispatch", 0.0)
                        + time.monotonic() - _dys_t0
                    )
                finally:
                    if _can_consume_chi and _chi_box[0] is not None:
                        _coll_d.release_host_spill(_chi_box[0])
                        _chi_box[0] = None
                    if _can_consume_dchi and _dchi_box[0] is not None:
                        _coll_d.release_host_spill(_dchi_box[0])
                        _dchi_box[0] = None
            else:
                io_started = time.monotonic()
                saved = read_tangential_bank(bank_handle, span, meta=meta, header=header,
                    sample_span=(sample, sample + 1), fields=("Wc",))
                receipt["seconds"]["io"] = receipt["seconds"].get("io", 0.) + time.monotonic() - io_started
                value = _squeeze_sample_axis(saved["Wc"])
                del saved
                slope_parts = []
                _dchi_s_box = [chi]
                try:
                    _slope_t0 = time.monotonic()
                    with timing.section("bank.dispatch.sample_slope",
                                        label="tangential bank sample_slope dispatch"):
                        with roots_cur.open_session(range(q0, q1)):
                            if v_plus_cache.face_enabled and q1 > q0 and v_plus_cache.has_q(q0):
                                v_plus_cache.prefetch_1q(q0)
                            for pos, q_idx in enumerate(range(q0, q1)):
                                h_1q = wc_1q = dchi_1q = v_1q = None
                                try:
                                    wc_1q = value if nb_span == 1 else _q_span_slice(value, pos, pos + 1, mesh_xy)
                                    if nb_span == 1:
                                        dchi_1q = _dchi_s_box[0]
                                        if _can_consume_dchi:
                                            _dchi_s_box[0] = None
                                    else:
                                        dchi_1q = _q_span_slice(_dchi_s_box[0], pos, pos + 1, mesh_xy)
                                        if _can_consume_dchi and pos + 1 >= nb_span:
                                            _coll_d.release_host_spill(_dchi_s_box[0])
                                            _dchi_s_box[0] = None
                                    _don_dchi_s = True if nb_span > 1 else _can_consume_dchi
                                    if v_plus_cache.face_enabled:
                                        if v_plus_cache.has_q(q_idx):
                                            v_1q = v_plus_cache.read_1q(q_idx)
                                        else:
                                            h_1q = roots_cur.read_1q(q_idx, mesh_xy)
                                            v_1q = v_plus_cache.compute_and_store_1q(
                                                q_idx, h_1q, consume_h=True,
                                            )
                                            h_1q = None
                                        s_1q = dyson_sym_slope_1q(
                                            None, wc_1q, dchi_1q, n=n, pref=dyson_pref,
                                            mesh_xy=mesh_xy, donate_dchi=_don_dchi_s,
                                            v_1q=v_1q, donate_v=True,
                                        )
                                        v_1q = None
                                    else:
                                        h_1q = roots_cur.read_1q(q_idx, mesh_xy)
                                        s_1q = dyson_sym_slope_1q(
                                            h_1q, wc_1q, dchi_1q, n=n, pref=dyson_pref,
                                            mesh_xy=mesh_xy, donate_dchi=_don_dchi_s, consume_h=True,
                                        )
                                finally:
                                    if h_1q is not None:
                                        _coll_d.release_host_spill(h_1q)
                                    if v_1q is not None:
                                        _coll_d.release_host_spill(v_1q)
                                    if nb_span > 1 and wc_1q is not None:
                                        _coll_d.release_host_spill(wc_1q)
                                    if dchi_1q is not None and (nb_span > 1 or _can_consume_dchi):
                                        _coll_d.release_host_spill(dchi_1q)
                                slope_parts.append(s_1q)
                        if len(slope_parts) == 1:
                            slope = slope_parts[0]
                        else:
                            slope = _concat_axis0(tuple(slope_parts))
                            for _sp in slope_parts:
                                _coll_d.release_host_spill(_sp)
                            slope_parts.clear()
                        _wait_arrays(slope)
                    receipt["seconds"]["sample_slope_dispatch"] = (
                        receipt["seconds"].get("sample_slope_dispatch", 0.0)
                        + time.monotonic() - _slope_t0
                    )
                except BaseException:
                    for _sp in slope_parts:
                        _coll_d.release_host_spill(_sp)
                    slope_parts.clear()
                    raise
                finally:
                    if _can_consume_dchi and _dchi_s_box[0] is not None:
                        _coll_d.release_host_spill(_dchi_s_box[0])
                        _dchi_s_box[0] = None
            h = roots_cur
        else:
            nb_span = int(q1 - q0)
            _pad_rows = (
                int(pad_to) - nb_span
                if (pad_to is not None and int(pad_to) > nb_span
                    and need_value and vertex is None
                    and not certify_trim and not tr_odd_census)
                else 0
            )
            use_batch_for_face = (
                need_value and layout == "face" and line_layout == "batch"
                and dyson.pair("batch") is not None)
            if need_value and (use_batch_for_face or dyson.pair(layout) is not None):
                pair_kind = "batch" if use_batch_for_face else layout
                if _pad_rows > 0:
                    from .w_dyson import _pad_zero_q_program
                    _pfn = _pad_zero_q_program(mesh_xy, _pad_rows)
                    _cv_p, _c_p = _pfn(chi_value), _pfn(chi)
                    if _cv_p is not chi_value:
                        _coll_rb.release_host_spill(chi_value)
                    if _c_p is not chi:
                        _coll_rb.release_host_spill(chi)
                    chi_value, chi = _cv_p, _c_p
                eff_w = nb_span + _pad_rows if _pad_rows > 0 else nb_span
                held_sp = root_holder.get_held_span(q0, q1, eff_w if _pad_rows > 0 else None)
                pair_v_fn = (
                    dyson.pair_v(pair_kind)
                    if (vertex is None and hasattr(dyson, "pair_v")) else None
                )
                v_held_sp = (
                    v_plus_cache.get_held_v_span(
                        q0, q1, eff_w, held_sp, room_bytes=_plan_room(ledger.live_stages),
                    )
                    if (pair_v_fn is not None and v_plus_cache.batch_enabled) else None
                )
                if v_held_sp is not None:
                    value, slope = execute(
                        pair_v_fn,
                        (held_sp, v_held_sp, chi_value, chi),
                        "sample_dyson",
                    )
                else:
                    value, slope = execute(
                        dyson.pair(pair_kind),
                        (held_sp, chi_value, chi) + (() if vertex is None else (contact, constant)),
                        "sample_dyson",
                    )
                if use_batch_for_face:
                    to_face = _batch_to_face_stack(mesh_xy, nb_span)
                    value = to_face(value)
                    slope = to_face(slope)
            else:
                use_slope_v = bool(
                    vertex is None
                    and v_plus_cache.face_enabled
                    and getattr(dyson, "slope_v", None) is not None
                )
                skip_h_load = bool(use_slope_v and not need_value and v_plus_cache.has_span(q0, q1))
                h_face, h_owned = (None, False) if skip_h_load else root_holder.get_face_root_span(q0, q1)
                v_face = None
                slope = None
                try:
                    if need_value:
                        value = execute(dyson.value, (h_face, chi_value) + (() if vertex is None else (contact,)),
                                        "sample_dyson")
                        if vertex is not None:
                            value = _shift_by_constant(value, constant, -1.0, mesh_xy)
                    else:
                        io_started = time.monotonic()
                        saved = read_tangential_bank(bank_handle, span, meta=meta, header=header,
                            sample_span=(sample, sample + 1), fields=("Wc",))
                        receipt["seconds"]["io"] = receipt["seconds"].get("io", 0.) + time.monotonic() - io_started
                        value = _squeeze_sample_axis(saved["Wc"])
                        del saved
                        if head_update is not None:
                            value = gamma_add(value, -head_update)
                    w = value if vertex is None else _shift_by_constant(value, constant, 1.0, mesh_xy)
                    if use_slope_v:
                        can_drop_h = bool(h_owned and not (certify_trim or tr_odd_census))
                        if v_plus_cache.has_span(q0, q1):
                            if can_drop_h and h_face is not None:
                                _coll_rb.release_host_spill(h_face)
                                h_face, h_owned = None, False
                            v_face = v_plus_cache.read_span(q0, q1)
                        else:
                            v_face = v_plus_cache.compute_and_store_span(
                                q0, q1, h_face, donate_h=can_drop_h,
                            )
                            if can_drop_h:
                                h_face, h_owned = None, False
                        slope = execute(dyson.slope_v, (v_face, w, chi), "sample_slope")
                    else:
                        slope = execute(solve_slope, (h_face, w, chi), "sample_slope")
                    del w
                finally:
                    if v_face is not None and v_face is not slope:
                        _coll_rb.release_host_spill(v_face)
                    if h_face is not None:
                        if h_owned and not (certify_trim or tr_odd_census):
                            _coll_rb.release_host_spill(h_face)
                        else:
                            h = h_face
                            h_owned_local = h_owned
        del chi
        ledger.live_stages = live_rows
        try:
            if head_update is not None:
                coefficient = (direct_head["dWc_minus_q_ds"][sample]
                               if partner else direct_head["dWc_ds"][sample])
                slope = gamma_add(slope, coefficient)
                value = gamma_add(value, head_update)
            if certify_trim and not partner:
                from common.collectives import xy_tile_mesh, release_host_spill as _rel_trim
                roots_measured = receipt.setdefault("_trim_roots", {})
                trim_qs = [iq for iq in range(q0, q1) if _self_negative(int(qids[iq]), meta)]
                missing_trim_qs = [iq for iq in trim_qs if iq not in roots_measured]
                h_trim = h
                h_trim_owned = False
                if missing_trim_qs and not roots_staged_now and h_trim is None:
                    h_trim, h_trim_owned = root_holder.get_face_root_span(q0, q1)
                try:
                    for iq in trim_qs:
                        full = int(qids[iq])
                        if iq not in roots_measured:
                            root = h_trim.read_1q(iq, mesh_xy) if roots_staged_now else _parent_row(h_trim, iq - q0, mesh_xy)
                            try:
                                roots_measured[iq] = _trim_field_program(xy_tile_mesh(root))(root, root)[0]
                            finally:
                                if roots_staged_now:
                                    _rel_trim(root)
                        fields = tuple(_parent_row(a, iq - q0, mesh_xy) for a in (value, slope))
                        measured = _trim_field_program(xy_tile_mesh(fields[0]))(*fields)
                        receipt.setdefault("_trim_fields", []).append((iq, full, sample, measured))
                finally:
                    if h_trim_owned:
                        _rel_trim(h_trim)
            if need_value and not partner:
                if vertex is not None:
                    _photon_sample_norms(receipt, value, q0, sample, bank_io["photon_layout"], mesh_xy)
                elif z[sample].real == 0 and _bank_strict_diagnostics(config):
                    trim_parents = [iq for iq in range(q0, q1) if _self_negative(int(qids[iq]), meta)]
                    if trim_parents:
                        _reciprocity_census_batch(receipt, value, trim_parents, qids, q0,
                                                  z[sample].imag, mesh_xy)
                        if ordered and tr_odd_census:
                            from common.collectives import release_host_spill as _rel_odd
                            h_odd = h
                            h_odd_owned = False
                            if not roots_staged_now and h_odd is None:
                                h_odd, h_odd_owned = root_holder.get_face_root_span(q0, q1)
                            try:
                                for iq in trim_parents:
                                    part = slice(iq - q0, iq - q0 + 1)
                                    h_part = h_odd.read_1q(iq, mesh_xy) if roots_staged_now else h_odd[part]
                                    try:
                                        _tr_odd_census(receipt, dyson.value, h_part, census_chi[part], value[part],
                                                       z[sample:sample + 1], int(qids[iq]))
                                    finally:
                                        if roots_staged_now:
                                            _rel_odd(h_part)
                            finally:
                                if h_odd_owned:
                                    _rel_odd(h_odd)
        finally:
            if h_owned_local and h is not None:
                _coll_rb.release_host_spill(h)
        return value, slope

    def solve_ordered_pair(raw, q0, q1):
        span = (int(q0), int(q1))
        nb = span[1] - span[0]
        view = (raw if isinstance(raw, (_MemberRows, _MemberPair, _RowWindow, _MappedRowWindow))
                else _MemberRows(raw, 0))
        rows_p = np.asarray([row_index[int(q)] for q in qids[q0:q1]])
        dchi_p = view.take(1, rows_p, conjugate=False)
        chi_p = view.take(0, rows_p, conjugate=False)
        if mirror is None:
            rows_m = np.asarray([row_index[int(q)] for q in partner_qids[q0:q1]])
            dchi_m = view.take(1, rows_m, conjugate=True)
            chi_m = view.take(0, rows_m, conjugate=True)
        else:
            from runtime.tiles import tile_units
            step = tile_units(MIRROR_TILE_STACKS * 2 * face_bytes, len(rows_p))
            parts = [mirror((view.take(1, rows_p[a:a + step]), view.take(0, rows_p[a:a + step])),
                            q0 + a, q0 + min(a + step, len(rows_p)))
                     for a in range(0, len(rows_p), step)]
            out = parts[0] if len(parts) == 1 else tuple(
                _concat_axis0(tuple(column)) for column in zip(*parts))
            dchi_m, chi_m = _conj_array(out[0]), _conj_array(out[1])
        live_rows = ledger.live_stages
        rows_stage, _ = _reserve(meta, "sample_rows", 0, 5 * nb * face_bytes, book=False)
        ledger.live_stages = live_rows + (rows_stage,)
        try:
            held_span = root_holder.get_held_span(q0, q1)
            v_held_span = (
                v_plus_cache.get_held_v_span(
                    q0, q1, nb, held_span, room_bytes=_plan_room(ledger.live_stages),
                )
                if v_plus_cache.batch_enabled else None
            )
            if v_held_span is not None:
                kern = _dyson_ordered_pair_kernel(
                    mesh_xy, int(n), float(receipt["algebra"]["prefactor"]), int(nb), with_v=True)
                pair_p, pair_m = execute(
                    kern, (held_span, v_held_span, chi_p, dchi_p, chi_m, dchi_m), "sample_dyson")
            else:
                kern = _dyson_ordered_pair_kernel(
                    mesh_xy, int(n), float(receipt["algebra"]["prefactor"]), int(nb))
                pair_p, pair_m = execute(
                    kern, (held_span, chi_p, dchi_p, chi_m, dchi_m), "sample_dyson")
        finally:
            ledger.live_stages = live_rows
        return pair_p, pair_m

    def dense_spans(sample):
        marked = np.asarray(header["sample_written"], bool)[:, dense_sample_rows(header, (sample,))[0]]
        edges = np.r_[0, 1 + np.flatnonzero(np.any(marked[1:] != marked[:-1], axis=1)), len(qids)]
        return [(int(q0), int(q1), bool(~marked[q0][0]), bool(~marked[q0][1]))
                for q0, q1 in zip(edges[:-1], edges[1:]) if not marked[q0].all()]

    q_width = None
    if stream_bank is not None:
        _sample_nq = len(response_rows) if (partnered and mirror is None) else len(qids)
        q_width = sample_q_width(
            face_bytes, _sample_nq, _parent_layer(receipt, mesh_xy),
            room_bytes=_plan_room(dyson_ambient),
        )
        if q_width is not None:
            q_width = _balance_span_width(len(qids), min(int(q_width), len(qids)))
            if q_width >= len(qids):
                q_width = None
        receipt["bank_residence"]["q_width"] = q_width or len(qids)
    line_width, line_selections = None, {}

    def line_spans():
        width = line_width or len(qids)
        return [(a, min(len(qids), a + width)) for a in range(0, len(qids), width)]

    def _partner_runs(span):
        if not (partnered and mirror is None):
            return []
        rows_m = [row_index[int(q)] for q in partner_qids[span[0]:span[1]]]
        return _contiguous_runs(rows_m, line_width or len(qids))

    def _line_carry(w_val: int) -> int:
        if stream_bank is None:
            return rules["slots"] * carry_per_sample
        if int(w_val) < len(qids):
            return 3 * 2 * int(w_val) * face_bytes
        return carry_per_sample

    def _line_local_fits(w_cand: int) -> bool:
        res_l, ws_l = line_selection_price(
            _line_rows, mesh=mesh_xy, nq=int(w_cand), execution="local",
            eigh_backend=face_eigh_backend, line_direction_cap=_line_cap,
        )
        row_l = ledger.preview(
            resident_bytes_per_rank=int(res_l) + int(_line_carry(w_cand)),
            workspace_bytes_per_rank=int(ws_l),
            concurrent_with=dyson_ambient,
        )
        return row_l["device_budget_status"] == "PASS"

    def _choose_local_line_width(start_w: int) -> int:
        w_s = int(start_w)
        if w_s <= 1 or _line_local_fits(w_s):
            return _balance_span_width(len(qids), w_s) if w_s < len(qids) else w_s
        step = max(1, int(mesh_xy.size))
        if w_s <= step or not _line_local_fits(step):
            return w_s
        lo_k, hi_k = 1, (w_s - 1) // step
        best_k = 1
        while lo_k <= hi_k:
            mid_k = (lo_k + hi_k) // 2
            if _line_local_fits(mid_k * step):
                best_k = mid_k
                lo_k = mid_k + 1
            else:
                hi_k = mid_k - 1
        if step > 1:
            n_l_tot = -(-len(qids) // step)
            n_r = -(-n_l_tot // best_k)
            bal_k = -(-n_l_tot // n_r)
            if 1 <= bal_k <= best_k and _line_local_fits(bal_k * step):
                return int(bal_k * step)
        return int(best_k * step)

    if p1 > p0 and selection is not None and stream_bank is None and rules["slots"] > 1:
        # Every sample of the group is resident beside the selection: its eigenproblems get the room that leaves.
        selection, selection_resident, selection_workspace, line_layout = _admit_line_selection(
            len(qids), _line_carry(len(qids)))
    if p1 > p0 and (q_width is not None or selection is None or selection.execution == "face"):
        _start_lw = int(q_width) if q_width is not None else len(qids)
        _chosen_lw = _choose_local_line_width(_start_lw)
        if _chosen_lw < len(qids):
            line_width = _balance_span_width(len(qids), _chosen_lw)
        elif q_width is not None:
            line_width = _balance_span_width(len(qids), int(q_width))
        if line_width is not None and line_width >= len(qids):
            line_width = None
        _eff_lw = line_width or len(qids)
        if selection is None or line_width is not None or _eff_lw != len(qids):
            selection, selection_resident, selection_workspace, line_layout = _admit_line_selection(
                _eff_lw, _line_carry(_eff_lw), extra_q_width=line_width)
            if line_width is not None:
                line_selections = {line_width: selection}
    if stream_bank is not None and (q_width is not None or line_width is not None):
        _span_read_w = q_width if q_width is not None else (
            line_width if (p0 == 0 and p1 == len(z)) else len(qids)
        )
        receipt["bank_residence"]["device_bytes_per_rank"] = max(
            stream_bank.in_flight * pass_carry,
            3 * 2 * int(_span_read_w) * face_bytes,
        )

    if p1 > p0:
        _pre_sels = list(line_selections.values()) if line_selections else (
            [selection] if selection is not None else [])
        for _sel in _pre_sels:
            if hasattr(_sel, "precompile_ahead"):
                _sel.precompile_ahead()
    if (vertex is None and selection is not None and selection.execution == "local"
            and getattr(meta, "tangential_recipe", None) is not None):
        from .tangential_directions import precompile_constructor_entry_ahead
        _rec = meta.tangential_recipe
        _dense_fit_cnt = sum(1 for i in _rec["fit_ids"] if not p0 <= int(i) < p1)
        _chg_plan = selection.plans.get("charge")
        precompile_constructor_entry_ahead(
            mesh_xy, n=int(meta.n_rmu_padded), logical_n=int(meta.n_rmu),
            n_batch=int(mesh_xy.size), n_dense_fit=_dense_fit_cnt, recipe=_rec,
            native_eigh=None if _chg_plan is None else _chg_plan.native_fn)
    elif (vertex is None and selection is not None and selection.execution == "face"
            and getattr(meta, "tangential_recipe", None) is not None):
        from .tangential_constructor import _precompile_face_constructor_entry_ahead
        _rec = meta.tangential_recipe
        _dense_fit_cnt = sum(1 for i in _rec["fit_ids"] if not p0 <= int(i) < p1)
        _chg_plan = selection.plans.get("charge")
        _precompile_face_constructor_entry_ahead(
            mesh_xy, n=int(meta.n_rmu_padded), logical_n=int(meta.n_rmu),
            n_batch=min(max(1, len(qids)), int(mesh_xy.size)),
            n_dense_fit=_dense_fit_cnt, recipe=_rec,
            eigh_plan=_chg_plan,
            room_bytes=None if _chg_plan is None else getattr(_chg_plan, "budget_bytes", None))

    from runtime.aot_memory import compiled_new_bytes as _compiled_new_bytes
    _to_face_bytes_cache: dict = {}

    def _to_face_compiled_bytes(to_face_fn, fields):
        sig = (to_face_fn, tuple(
            (tuple(x.shape), str(x.dtype), getattr(x, "sharding", None))
            for x in fields))
        b = _to_face_bytes_cache.get(sig)
        if b is None:
            b = int(_compiled_new_bytes(_compiled(to_face_fn, fields)))
            _to_face_bytes_cache[sig] = b
        return b

    def _planned_root_spans():
        spans: list[tuple[int, int, int]] = []
        seen: set[tuple[int, int, int]] = set()
        if p1 > p0:
            _lw = line_width or len(qids)
            for _a, _b in line_spans():
                _pw = _lw if (line_width is not None and (_b - _a) < _lw and line_layout == "batch") else (_b - _a)
                _k = (int(_a), int(_b), int(_pw))
                if _k not in seen:
                    seen.add(_k)
                    spans.append(_k)
        if _has_dense_samples:
            _dw = q_width or len(qids)
            for _a in range(0, len(qids), _dw):
                _b = min(len(qids), _a + _dw)
                _pw = _dw if (q_width is not None and (_b - _a) < _dw and line_layout == "batch" and dyson.pair("batch") is not None) else (_b - _a)
                _k = (int(_a), int(_b), int(_pw))
                if _k not in seen:
                    seen.add(_k)
                    spans.append(_k)
        return spans or [(0, len(qids), len(qids))]

    def _pad_face_pair(pair_in, pad_n: int):
        from .w_dyson import _pad_zero_q_program
        _pad_fn = _pad_zero_q_program(mesh_xy, pad_n)
        out_p = []
        for _arr in pair_in:
            _p_arr = _pad_fn(_arr) if is_face(_arr) else _arr
            if _p_arr is not _arr:
                _coll_rb.release_host_spill(_arr)
            out_p.append(_p_arr)
        return out_p

    def _record_dyson_wait(arrays, *, key: str = "sample_dyson_dispatch") -> None:
        _wt0 = time.monotonic()
        _wait_arrays(arrays)
        receipt["seconds"][key] = receipt["seconds"].get(key, 0.0) + time.monotonic() - _wt0

    def _ledger_at_phase(*, refresh: bool = False) -> None:
        if refresh:
            try:
                ledger.at_phase(refresh=True)
                return
            except TypeError:
                pass
        ledger.at_phase()

    n_groups = len(rules["groups"])
    _active_reader_ctx = None
    try:
        for g_idx, group in enumerate(rules["groups"], start=1):
            members = [int(m) for m in group["members"]]
            if all(committed(m) for m in members):
                for _ in members:
                    progress.step()
                continue
            order, fresh = _sample_members(members, (p0, p1), committed)
            if g_idx > 1:
                if stream_bank is not None:
                    _vacate_roots_for_chi0()
                v_plus_cache.vacate_gpu()
            ledger.live_stages = ambient
            _ledger_at_phase(refresh=(g_idx > 1))
            name, _ = _reserve(meta, "bank_outputs", rules["slots"] * carry_per_sample if stream_bank is None
                               else receipt["bank_residence"]["device_bytes_per_rank"])
            ledger.live_stages = ambient + (name,)
            _grp_t0 = time.monotonic()
            if jax.process_index() == 0:
                log.debug(
                    f"  [chi0] group {g_idx}/{n_groups} ({len(members)} samples, "
                    f"{int(group['count'])} time nodes)"
                )
            if stream_bank is None:
                with timing.section("spole.chi0"):
                    raw_group = integrate_response_group(wfns, meta, mesh_xy, rules, group,
                        q_ids=response_rows, execute=execute, receipt=receipt,
                        ordered=ordered, vertex=vertex, subtile_2d=subtile_2d)
                    timing.stage_wait(raw_group)
                if jax.process_index() == 0:
                    log.debug(
                        f"  [chi0] group {g_idx}/{n_groups} complete "
                        f"({time.monotonic() - _grp_t0:.2f} s)"
                    )
                take = lambda row: _MemberRows(raw_group, 2 * row)
            else:
                stream_bank.reset_group()
                with timing.section("spole.chi0"):
                    integrate_response_group(wfns, meta, mesh_xy, rules, group, q_ids=response_rows,
                        execute=execute, receipt=receipt, ordered=ordered, vertex=vertex, bank=stream_bank,
                        outputs=[(2 * row + k, 2 * row + k) for row in sorted(row for row, _ in fresh) for k in (0, 1)],
                        subtile_2d=subtile_2d)
                with timing.section('bank.stream_commit'):
                    stream_bank.commit()
                if jax.process_index() == 0:
                    log.debug(
                        f"  [chi0] group {g_idx}/{n_groups} complete "
                        f"({time.monotonic() - _grp_t0:.2f} s)"
                    )
                _reader_schedule = []
                for row, sample in fresh:
                    if p0 <= sample < p1:
                        if line_width is None:
                            _reader_schedule.append((2 * row, 2 * row + 2, None))
                        else:
                            for _sp in line_spans():
                                _reader_schedule.append((2 * row, 2 * row + 2, _sp))
                                if partnered and mirror is None:
                                    for _run in _partner_runs(_sp):
                                        _reader_schedule.append((2 * row, 2 * row + 2, _run))
                    elif q_width is None:
                        _reader_schedule.append((2 * row, 2 * row + 2, None))
                    else:
                        for _q0, _q1, _, _ in dense_spans(sample):
                            for _a in range(_q0, _q1, q_width):
                                _reader_schedule.append((2 * row, 2 * row + 2, (_a, min(_q1, _a + q_width))))
                _active_reader_ctx = ExitStack()
                raw_group = _active_reader_ctx.enter_context(closing(stream_bank.reader(_reader_schedule)))
                take = ((lambda row: next(raw_group)) if finish is None
                        else (lambda row: finish(next(raw_group))))
            ledger.live_stages = dyson_ambient + (name,)
            _ledger_at_phase(refresh=True)
            _dyson_live_room = None
            _led_room_now = getattr(ledger, "room_bytes", None)
            if stream_bank is None:
                _raw_carry_b = int(rules["slots"] * carry_per_sample)
                _sub_room = (
                    max(0, int(_sample_stage_plan.entry_room_bytes) - _raw_carry_b)
                    if _sample_stage_plan is not None else None
                )
                if _led_room_now is not None and _sub_room is not None:
                    _dyson_live_room = min(max(0, int(_led_room_now)), _sub_room)
                elif _led_room_now is not None:
                    _dyson_live_room = max(0, int(_led_room_now))
                elif _sub_room is not None:
                    _dyson_live_room = _sub_room
            elif _led_room_now is not None:
                _dyson_live_room = max(0, int(_led_room_now))
            _ensure_roots_for_dyson(
                _planned_root_spans(),
                on_face_roots=_measure_trim_roots_once if certify_trim else None,
                room_bytes=_dyson_live_room,
            )
            io_started = time.monotonic()
            from .screening import psi_face_bytes_per_rank as _psi_f_b, vacate_psi_faces_for_class2 as _vacate_f
            from .w_isdf import dyson_contexts as _dyson_ctx
            from distrib_la import (
                lu_workspace_bytes as _lu_ws_b,
                mesh_platform as _mp_dyson,
                supports_donated_distributed_la as _sup_don_la,
            )
            _mp_name = str(_mp_dyson(mesh_xy))
            _dyson_vac_eligible = (vertex is None and (root_holder.roots_staged or stream_bank is not None))
            _f_dyson = _psi_f_b(wfns, mesh_xy) if _dyson_vac_eligible else 0.0
            _is_dist_dyson = (receipt["algebra"]["execution"] != "local")
            _lu_ws_dyson = (
                float(_lu_ws_b(mesh_xy, int(n), np.complex128))
                if (_dyson_vac_eligible and _is_dist_dyson and _sup_don_la(_mp_name, "solve_lu"))
                else 0.0
            )
            _ctx_dyson = float(_dyson_ctx(_mp_name).fixed) if (_dyson_vac_eligible and _is_dist_dyson) else 0.0
            _dyson_peak_body = 3.0 * float(face_bytes) + _lu_ws_dyson + _ctx_dyson
            _group_has_line = any(p0 <= int(s) < p1 for _, s in fresh)
            _line_peak_body = (
                float(selection_resident) + float(selection_workspace)
                + float(_line_carry(line_width or len(qids)))
                + (float(_dyson_ctx(_mp_name).fixed) if (selection is not None and selection.execution == "face") else 0.0)
                if (_dyson_vac_eligible and _group_has_line and selection is not None)
                else 0.0
            )
            _est_dyson_peak = _f_dyson + max(_dyson_peak_body, _line_peak_body)
            _line_conj_dir = None
            if _group_has_line and vertex is None:
                _sel_eff = (
                    line_selections.get(line_width, selection)
                    if line_width is not None else selection
                )
                _sel_sym = getattr(_sel_eff, "symmetric_complex", False) if _sel_eff is not None else False
                _use_conj_q = (
                    bool(all(_sel_sym))
                    if isinstance(_sel_sym, (tuple, list, np.ndarray))
                    else bool(_sel_sym)
                )
                _line_conj_dir = "conj_q" if _use_conj_q else "output"
                if np.asarray(header["line_written"], bool).any():
                    _lp_resume = header.get("line_panels") or {}
                    _prev_resume_mask = _parse_line_panel_mask(_lp_resume, len(qids))
                    _prev_conj_dir = str(_lp_resume.get("conjugate_direction", "output"))
                    if bool(_prev_resume_mask.any()) and _line_conj_dir == "output":
                        raise ValueError(
                            f"GATE response_line_panel: got: resumed bank has "
                            f"conjugate_direction={_prev_conj_dir!r} while current line selection "
                            f"uses {_line_conj_dir!r}; want: matching conjugate_direction across "
                            "all line samples in one bank; why: mixing output and conj_q line "
                            "panels corrupts the tangential Loewner pencil; fix: rebuild the bank"
                        )
                    # Preserve persisted line_panels header across resumed/subsequent groups so
                    # tangential_bank_writer does not clobber a fallback 'output' or mixed conj_q_mask;
                    # _prev_line_mask drives sel.select(..., symmetric_complex=...) below.
                    _line_conj_dir = None
            with _vacate_f(
                wfns if _dyson_vac_eligible else None,
                mesh_xy,
                estimated_peak_with_f=_est_dyson_peak,
                stage_label="tangential sample Dyson",
                _force=bank_io.get("_force_vacate_dyson") if isinstance(bank_io, dict) else None,
            ), timing.section("spole.dyson"), tangential_bank_writer(bank_io["path"], meta=meta,
                    expected_identity=bank_io["identity"], mesh_xy=mesh_xy,
                    omit_held=omit_held,
                    line_conjugate_direction=_line_conj_dir) as (bank_handle, header, write):
                receipt["seconds"]["io"] = receipt["seconds"].get("io", 0.) + time.monotonic() - io_started
                last = ([row for row, sample in order if not committed(sample)] or [None])[-1]
                for row, sample in order:
                    if committed(sample):
                        progress.step()
                        continue
                    _line_stream_chunked = (stream_bank is not None and p0 <= sample < p1 and line_width is not None)
                    _dense_stream_chunked = (stream_bank is not None and not (p0 <= sample < p1) and q_width is not None)
                    if stream_bank is None and row == last:
                        if not partnered or mirror is not None:
                            q_sel = np.asarray([row_index[int(q)] for q in qids], dtype=np.int64)
                            raw = _MemberPair(raw_group, 2 * row, q_sel)
                        else:
                            raw = _MemberRows(_member_block(raw_group, 2 * row, mesh_xy), 0)
                        raw_group = take = None
                    else:
                        raw = None if (_line_stream_chunked or _dense_stream_chunked) else take(row)
                        if raw is not None and stream_bank is not None and (not partnered or mirror is not None):
                            # A stored sample is read whole: its two halves, not a third copy beside them.
                            raw = _MemberPair(raw, 0, [row_index[int(q)] for q in qids])
                    if p0 <= sample < p1:
                        if np.asarray(header["line_written"], bool)[:, sample - p0].any():
                            raise ValueError(f"GATE response_line_panel: sample {sample} is partly committed; "
                                             "a line sample commits every parent at once; fix: rebuild the bank")
                        stage = _reserve_line_choice(meta, selection_resident, selection_workspace)
                        live = ledger.live_stages
                        ledger.live_stages = live + (stage,)
                        solved = lambda: sum(receipt["seconds"].get(k + "_dispatch", 0.)
                                             for k in ("sample_dyson", "sample_slope"))
                        started_selection = time.monotonic() - solved()
                        _l_spans = line_spans()
                        _multi_span = len(_l_spans) > 1
                        _span_prog = (
                            LoopProgress(
                                len(_l_spans), title=f"line selection sample {sample}",
                                item_name="q-span", max_updates=min(len(_l_spans), 10),
                            ).start()
                            if _multi_span else None
                        )
                        _had_prior_line = bool(np.asarray(header["line_written"], bool).any())
                        _prev_line_mask = None
                        if _had_prior_line and vertex is None:
                            _prev_line_mask = _parse_line_panel_mask(header.get("line_panels") or {}, len(qids))
                        span_panels = []
                        _line_panels_sdir = bank_io.get("root") if isinstance(bank_io, dict) else None
                        try:
                            for span in _l_spans:
                                nb_span = int(span[1] - span[0])
                                _pad_tail = (line_width is not None and nb_span < int(line_width))
                                sel = line_selections.get(line_width, selection) if line_width is not None else selection
                                _pre_pad_batch = bool(
                                    _pad_tail and line_layout == "batch" and not root_holder.roots_staged
                                    and vertex is None and not certify_trim and not tr_odd_census
                                    and dyson.pair("batch") is not None
                                )
                                _span_layout = line_layout if _pre_pad_batch else ("face" if _pad_tail else line_layout)
                                _solve_pad_to = int(line_width) if _pre_pad_batch else None
                                rows = _RowWindow(take(row), span[0]) if _line_stream_chunked else raw
                                constant = read_constant(span, bank_handle)
                                ranks_xy = int(mesh_xy.size)
                                px_xy, py_xy = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
                                _chunked_noncentro = bool(partnered and mirror is None and _line_stream_chunked)
                                batch_ordered_pair = False
                                if (_ordered_pair_ok and _span_layout == "batch"
                                        and not root_holder.roots_staged
                                        and not _pad_tail and not _chunked_noncentro
                                        and dyson.pair("batch") is not None
                                        and 1 <= nb_span <= ranks_xy
                                        and int(n) % px_xy == 0 and int(n) % py_xy == 0):
                                    ledger.at_phase()
                                    room_span = ledger.room_bytes_per_rank(ledger.live_stages)
                                    whole_mat = 16 * int(n) * int(n)
                                    extra_mats = 2 if (2 * nb_span <= ranks_xy and ranks_xy > 1) else 4
                                    need_dyson = (_WHOLE_PARENT_MATRICES + extra_mats) * whole_mat
                                    need_select = selection_resident + selection_workspace + 2 * whole_mat
                                    batch_ordered_pair = max(need_dyson, need_select) <= room_span
                                if batch_ordered_pair:
                                    pair_p, pair_m = solve_ordered_pair(rows, *span)
                                    if not _multi_span:
                                        rows = raw = None
                                    pair = list(pair_p)
                                    del pair_p
                                else:
                                    pair = list(solve(rows, 0, *span, bank_handle, sample, layout=_span_layout,
                                                      constant=constant,
                                                      preserve_raw=bool(ordered or (_multi_span and not _line_stream_chunked)),
                                                      pad_to=_solve_pad_to))
                                    pair_m = None
                                    if (not ordered or _chunked_noncentro) and not _multi_span:
                                        rows = raw = None
                                    elif _chunked_noncentro:
                                        _coll_rb.release_host_spill(rows.value)
                                        rows = None
                                if _pad_tail and not _pre_pad_batch:
                                    pair = _pad_face_pair(pair, int(line_width) - nb_span)
                                if (
                                    not ordered
                                    and bool(getattr(meta, "trs_allowed", True))
                                    and vertex is None
                                    and _span_layout in ("face", "batch")
                                    and bool(pair)
                                    and all(_self_negative(int(q), meta) for q in qids[span[0]:span[1]])
                                ):
                                    from .tangential_execution import is_face as _is_face_sh
                                    _use_face_sym = _is_face_sh(pair[0])
                                    if (not _use_face_sym) or int(mesh_xy.shape["x"]) == int(mesh_xy.shape["y"]):
                                        _sym_trim = (
                                            _symmetrize_trim_face_program(mesh_xy)
                                            if _use_face_sym
                                            else _symmetrize_trim_batch_program(mesh_xy)
                                        )
                                        _sym_pair = []
                                        for _idx_p in range(len(pair)):
                                            _m_old = pair[_idx_p]
                                            pair[_idx_p] = None
                                            _m_new = _sym_trim(_m_old)
                                            if _m_new is not _m_old and isinstance(_m_old, jax.Array) and not _m_old.is_deleted():
                                                _m_old.delete()
                                            _sym_pair.append(_m_new)
                                        pair = _sym_pair
                                        # Else the slope outlives its selection, into the next frequency's solve.
                                        del _m_old, _m_new
                                if timing.stage_sync():
                                    _record_dyson_wait(pair)
                                memory.book(memory.priced(selection_resident + sel.eigh_bytes(), "line selection: "
                                    "cut blocks (admitted) + the eigh stack's program", increment=True), stage='bank.line_select')
                                with timing.section('bank.line_select'):
                                    if _prev_line_mask is not None and not ordered:
                                        lines = sel.select(
                                            sample, pair,
                                            real_rows=nb_span if _pad_tail else None,
                                            symmetric_complex=_prev_line_mask[span[0]:span[1]],
                                            first_parent=span[0],
                                        )
                                    else:
                                        lines = sel.select(sample, pair, real_rows=nb_span if _pad_tail else None,
                                                           first_parent=span[0])
                                if ordered:
                                    if pair_m is not None:
                                        pair = list(pair_m)
                                        pair_m = None
                                    else:
                                        if _chunked_noncentro:
                                            _p_runs = _partner_runs(span)
                                            _p_parts = [take(row) for _ in _p_runs]
                                            _idx_map: dict[int, int] = {}
                                            _off = 0
                                            for _r0, _r1 in _p_runs:
                                                for _rr in range(_r0, _r1):
                                                    _idx_map[_rr] = _off
                                                    _off += 1
                                            if len(_p_parts) == 1:
                                                _m_buf = _p_parts[0]
                                            else:
                                                _m_buf = _concat_axis1(mesh_xy, len(_p_parts))(*_p_parts)
                                                for _pp in _p_parts:
                                                    _coll_rb.release_host_spill(_pp)
                                            rows = _MappedRowWindow(_m_buf, _idx_map)
                                            pair = list(solve(rows, 1, *span, bank_handle, sample,
                                                              layout=_span_layout, constant=constant,
                                                              pad_to=_solve_pad_to))
                                            _coll_rb.release_host_spill(_m_buf)
                                            rows = None
                                        else:
                                            pair = list(solve(rows, 1, *span, bank_handle, sample,
                                                              layout=_span_layout, constant=constant,
                                                              preserve_raw=bool(_multi_span and not _line_stream_chunked),
                                                              pad_to=_solve_pad_to))
                                            if not _multi_span:
                                                rows = raw = None
                                    if _pad_tail and not _pre_pad_batch:
                                        pair = _pad_face_pair(pair, int(line_width) - nb_span)
                                    if timing.stage_sync():
                                        _record_dyson_wait(pair)
                                    memory.book(memory.priced(selection_resident, "line mirror: the partner's cut "
                                        "blocks (admitted)", increment=True), stage='bank.line_mirror')
                                    with timing.section('bank.line_mirror'):
                                        sel.mirror(sample, lines, pair)
                                del pair, pair_m, constant
                                memory.book(memory.priced(sum(_to_face_compiled_bytes(sel.to_face, fields)
                                                              for _, _, fields in sel.panel_fields(lines)),
                                    "line panels: to_face compiled at its fields", increment=True), stage='bank.line_panels')
                                with timing.section('bank.line_panels'):
                                    _sp_panels = sel.panels(sample, lines, real_rows=nb_span if _pad_tail else None)
                                    if _multi_span:
                                        _sp_panels = _spill_line_panels(
                                            _sp_panels,
                                            scratch_dir=_line_panels_sdir,
                                        )
                                    span_panels.append((span, _sp_panels))
                                del lines, rows
                                if _span_prog is not None:
                                    _span_prog.step()
                            if _span_prog is not None:
                                _span_prog.finish()
                            raw = None
                            _wait_arrays([p for _, p in span_panels])
                            if vertex is None and span_panels and all("conj_q_mask" in p for _, p in span_panels):
                                _actual_mask = np.zeros(len(qids), dtype=bool)
                                for _sp_q, _sp_p in span_panels:
                                    _actual_mask[_sp_q[0]:_sp_q[1]] = np.asarray(_sp_p["conj_q_mask"], dtype=bool)
                                _actual_mask, _prev_line_mask, _write_sticky_hdr = _reconcile_line_panel_mask(
                                    header, int(sample), _actual_mask, _prev_line_mask, p0=p0, p1=p1,
                                )
                                if _write_sticky_hdr:
                                    _lp_hdr = header["line_panels"]
                                    if bool(_actual_mask.all()):
                                        _lp_hdr["conjugate_direction"] = "conj_q"
                                        _lp_hdr.pop("conj_q_mask", None)
                                    elif not bool(_actual_mask.any()):
                                        _lp_hdr["conjugate_direction"] = "output"
                                        _lp_hdr.pop("conj_q_mask", None)
                                    else:
                                        _lp_hdr["conjugate_direction"] = "output"
                                        _lp_hdr["conj_q_mask"] = [bool(v) for v in _actual_mask]
                            receipt["seconds"]["line_selection"] = (receipt["seconds"].get("line_selection", 0.)
                                + max(0.0, time.monotonic() - solved() - started_selection))
                            io_started = time.monotonic()
                            with timing.section('bank.line_write'):
                                for span, panels in _widest(mesh_xy, span_panels):
                                    write(q_span=span, line=panels)
                        except BaseException:
                            _release_line_panels(span_panels)
                            raise
                        del span_panels, panels
                        receipt["seconds"]["io"] = receipt["seconds"].get("io", 0.) + time.monotonic() - io_started
                        ledger.live_stages = live
                    else:
                        for q0, q1, need_value, need_slope in dense_spans(sample):
                            width = q_width or (q1 - q0)
                            for a in range(q0, q1, width):
                                span = (int(a), int(min(q1, a + width)))
                                rows = raw if q_width is None else _RowWindow(take(row), a)
                                _pad_d = (
                                    int(q_width)
                                    if (q_width is not None and (span[1] - span[0]) < int(q_width)
                                        and need_value and line_layout == "batch"
                                        and dyson.pair("batch") is not None and not root_holder.roots_staged
                                        and vertex is None and not certify_trim and not tr_odd_census)
                                    else None
                                )
                                value, slope = solve(rows, 0, *span, bank_handle, sample,
                                                     need_value=need_value, pad_to=_pad_d)
                                del rows
                                if timing.stage_sync():
                                    _record_dyson_wait(
                                        (value, slope),
                                        key="sample_dyson_dispatch" if need_value else "sample_slope_dispatch",
                                    )
                                io_started = time.monotonic()
                                if need_slope:
                                    write(q_span=span, sample_span=(sample, sample + 1),
                                          dWc_ds=_expand_sample_axis(slope))
                                if need_value:
                                    write(q_span=span, sample_span=(sample, sample + 1),
                                          Wc=_expand_sample_axis(value))
                                receipt["seconds"]["io"] = receipt["seconds"].get("io", 0.) + time.monotonic() - io_started
                                del value, slope
                    receipt["batches"].append(dict(sample=sample, group=members))
                    del raw
                    progress.step()
                io_started = time.monotonic()
            receipt["seconds"]["io"] += time.monotonic() - io_started
            if _active_reader_ctx is not None:
                _active_reader_ctx.close()
                _active_reader_ctx = None
            raw_group = take = None
        # Partial-resume deadlock guard: if every non-held sample was already committed
        # before this run (so all groups skipped) and omit_held=True has not yet been
        # stamped into the incomplete bank header, open the writer once to stamp it.
        if (
            omit_held
            and not bool(header.get("held_samples_omitted"))
            and not bool(header.get("complete"))
            and all(committed(sample) for sample in range(len(z)))
        ):
            io_started = time.monotonic()
            with tangential_bank_writer(
                bank_io["path"], meta=meta,
                expected_identity=bank_io["identity"], mesh_xy=mesh_xy,
                omit_held=True,
            ) as (_, header, _):
                pass
            receipt["seconds"]["io"] = receipt["seconds"].get("io", 0.) + time.monotonic() - io_started
    finally:
        if _active_reader_ctx is not None:
            _active_reader_ctx.close()
            _active_reader_ctx = None
        v_plus_cache.close()
        root_holder.release_held_spans()
    if v_plus_cache.computes > 0 or v_plus_cache.hits > 0:
        receipt["dyson_v_plus_reuse"] = v_plus_cache.stats()
    progress.finish()
    if stream_bank is not None:
        for key, value in stream_bank.seconds.items():
            receipt["seconds"]["bank_" + key] = value
        receipt["bank_residence"]["bounced_records"] = stream_bank.bounced
        receipt["bank_residence"]["rereads"] = stream_bank.rereads
        stream_bank.release()
        if _sb_holder is not None:
            _sb_holder[0] = None
        stream_bank = None
    if jax.process_index() == 0:
        passes = _direct_passes(wfns, meta, mesh_xy, len(response_rows)) if vertex is None else None
        layout_note = ("" if passes is None else
                       f", {len(passes.passes)} row pass(es) of <= {max(r for _, r in passes.passes)} "
                       f"local rows, {passes.chunk} node(s) per accumulate")
        log.debug(f"Response quadrature: chi build {receipt['seconds'].get('direct_dispatch', 0.):.2f} s "
                  f"({len(rules['groups'])} group(s), {receipt['correlation_count']} node evaluations"
                  f"{layout_note}); bank write {receipt['seconds'].get('io', 0.):.2f} s")
        res_info = receipt["bank_residence"]
        log.debug(f"Response quadrature: chi bank {res_info['residence']}, "
                  f"{res_info['bytes_per_rank'] / 2**30:.2f} GiB/rank; {res_info['reason']}"
                  + ("" if res_info["residence"] == "device" else
                     f"; q spans of {res_info.get('q_width')} parents"
                     f"; write {receipt['seconds']['bank_write']:.2f} s, read "
                     f"{receipt['seconds']['bank_read']:.2f} s, waited {receipt['seconds']['bank_wait']:.2f} s"
                     + (f"; {res_info['rereads']} span(s) re-read after a failed check"
                        if res_info.get("rereads") else "")))
        if res_info["residence"] != "device" and res_info.get("rereads"):
            log.warning(f"Response quadrature: {res_info['rereads']} chi bank span(s) "
                        "re-read after a failed check",
                        extra=message("response_bank_span_reread"))
        log.debug("Response quadrature: seconds " + " ".join(
            f"{key}={value:.3f}" for key, value in receipt["seconds"].items()),
                  extra=record("response.bank", samples=len(z),
                               node_evaluations=receipt["correlation_count"],
                               groups=len(rules["groups"]), seconds=dict(receipt["seconds"]),
                               residence=dict(res_info)))
    ledger.live_stages = caller_live
    _ledger_at_phase(refresh=True)              # without the samples: the room of the moments and the pole fit
    receipt["stream_passes"] = len(rules["groups"])
    receipt["batch_reason"] = ("one stream per sample group; each Green pair serves every member's value, "
                               "derivative and both orientations")
    receipt["io_scope"] = "I/O envelope includes device readiness, packing, and finite checks; not pure storage time"
    receipt["completion"] = all(committed(sample) for sample in range(len(z)))
    return _finish_receipt(receipt, meta, header, started)


_PHOTON_SECTOR_BLOCKS = (("CC", ((0, 0),)),
                         ("CT", tuple((0, b) for b in range(1, 4))),
                         ("TC", tuple((a, 0) for a in range(1, 4))),
                         ("TT", tuple((a, b) for a in range(1, 4) for b in range(1, 4))))


@lru_cache(maxsize=8)
def _photon_norm_program(layout, mesh_xy):
    """Frobenius norms of the CC/CT/TC/TT blocks of every parent in one program."""
    from .photon_layout import photon_block_view

    @jax.jit
    def norms(value):
        face = P(None, "x", "y")
        return jnp.stack([jnp.sqrt(sum(ordered_sum(jnp.abs(photon_block_view(value, layout, a, b, mesh_xy)) ** 2,
                                                   axis=(-2, -1), mesh=mesh_xy, spec=face) for a, b in pairs))
                          for _, pairs in _PHOTON_SECTOR_BLOCKS], axis=-1)
    return norms


def _photon_sample_norms(receipt, value, parent, first, layout, mesh_xy):
    """Record Frobenius norms of CC/CT/TC/TT without gathering operators."""
    values = np.asarray(_photon_norm_program(layout, mesh_xy)(value))
    receipt.setdefault("sector_sample_norms", []).extend(
        dict(parent=int(parent) + i, first_sample=int(first),
             **{name: [float(v)] for (name, _), v in zip(_PHOTON_SECTOR_BLOCKS, row)})
        for i, row in enumerate(values))


def compute_photon_bank(wfns, wfns_transverse, meta, config, *, mesh_xy, sym,
                        mu_bases, layout, occupation_state, sample_plan, bank_io,
                        wfn=None, photon_g0_vectors=None,
                        wfn_fingerprint_binding=None, photon_head_cache=None,
                        photon_head_state=None,
                        print_fn=print):
    """Build a full photon bank through the existing sample/moment stages."""
    from file_io.tangential_store import _basis_digest, validate_tangential_bank

    started = time.monotonic()
    with timing.section("bank.photon_setup"):
        header = validate_tangential_bank(bank_io["path"],
            expected_identity=bank_io["identity"], mesh_xy=mesh_xy)
        if header.get("photon_layout", {}).get("packed_extent") != layout.packed_extent:
            raise ValueError("GATE photon_bank_layout: scratch has a different packed photon layout")
        expected = [_basis_digest(b, meta.fft_grid) for b in mu_bases]
        if expected != header["photon_centroid_digests"]:
            raise ValueError("GATE photon_bank_centroids: scratch/current endpoint identity differs")
        bank = dict(bank_io, photon_layout=layout)
        with timing.section("bank.coulomb_digest"):
            from .v_q_bispinor import ResidentBispinorV
            source = bank["bispinor_v_q_path"]
            resident = isinstance(source, ResidentBispinorV)
            v_digest = source.digest() if resident else resource_digest(source)
        bank["coulomb"] = dict(path=str(bank["bispinor_v_q_path"]), basis="photon",
            **(dict(resident=True) if resident else {}),
            q_irr_full_idx=np.asarray(sym.q_irr_full_idx).tolist(), sha256=v_digest)
        census = response_weights(wfns, meta)[-1]
        receipt = _receipt("photon", census, bank)
        execute = _bank_execution(meta, mesh_xy, receipt, config, photon=True)
    ledger = meta.tangential_capacity
    ambient = ledger.live_stages
    nq, n = len(sym.q_irr_full_idx), layout.packed_extent
    vbytes = 16 * (nq + 4) * n * n // mesh_xy.size
    name, row = _reserve(meta, "photon_endpoints_and_V", vbytes)
    ledger.live_stages = ambient + (name,)
    receipt["memory"].append(row)
    receipt["endpoint_memory"] = dict(
        retained_bytes_per_rank=0, layout=wfns.layout,
        scope="the stream reads the resident raw-parent carriers of both families")
    before = time.monotonic()
    log.debug("photon bank: preparing shared vertex endpoints and bare V")
    with timing.section("bank.photon_endpoints"):
        vertex = prepare_photon_carriers(wfns, wfns_transverse, mu_bases,
                                         mesh_xy=mesh_xy, layout=layout)
        bank["photon_v"] = photon_bare_operator(wfns, wfns_transverse, meta,
            path=bank["bispinor_v_q_path"], mu_bases=mu_bases, layout=layout, mesh_xy=mesh_xy)
        from .gw_config import uses_direct_bispinor_tangential_head
        direct_gamma = None
        if uses_direct_bispinor_tangential_head(config):
            from .photon_direct_head import subtract_bare_tt_from_bank
            if photon_g0_vectors is None or len(photon_g0_vectors) != 4:
                raise ValueError("GATE photon_direct_gamma_vectors: expected four authenticated G=0 vectors")
            direct_gamma = tuple(
                basis.unpack_axis(vector, -1)
                for basis, vector in zip((mu_bases[0],) + (mu_bases[1],) * 3,
                                         photon_g0_vectors))
            from common import collectives as _coll
            _pv_in = (
                jnp.copy(bank["photon_v"])
                if _coll._is_cpu_array(bank["photon_v"])
                else bank["photon_v"]
            )
            bank["photon_v"] = subtract_bare_tt_from_bank(
                _pv_in, direct_gamma,
                layout=layout, mesh=mesh_xy, wfn=wfn, meta=meta)
    receipt["seconds"]["endpoints_and_V"] = time.monotonic() - before
    before = time.monotonic()
    log.debug("photon bank: centroid D and static grid reference")
    with timing.section("bank.static_contact"):
        from file_io.tangential_store import write_bank_contact
        grid, drude, contact = photon_static_contact(wfns, meta, mesh_xy=mesh_xy,
            layout=layout, vertex=vertex, occupation_state=occupation_state,
            sample_plan=sample_plan, execute=execute, receipt=receipt)
        bank["minus_q_operator_provenance"] = dict(coulomb=bank["coulomb"],
            static_contact="this map's Pi_FD(0,0)",
            state_identity=bank["identity"],
            moments="M0,M1,M2,M3 and constant computed with the identical photon_v and contact arrays")
        write_bank_contact(bank["path"], dict(Pi_grid=grid, Drude=drude, TT_contact=contact),
                           mesh_xy=mesh_xy)
    receipt["seconds"]["static_contact"] = time.monotonic() - before
    del grid, drude
    direct_head = None
    with timing.section("bank.direct_head"):
        if uses_direct_bispinor_tangential_head(config):
            from .qsgw_head import read_authenticated_dipole_velocity
            from .photon_direct_head import build_direct_photon_head, packed_gamma_vectors
            cache = photon_head_cache if photon_head_cache is not None else {}
            rotation, head_wfns, head_occupation, velocity = (
                photon_head_state or (None, None, None, None))
            if velocity is None:
                velocity = cache.get("direct_photon_velocity")
            if velocity is None:
                from file_io.onebody import resolve_onebody_path
                from .qsgw_head import _explicit_dipole_or_onebody_path
                _dip_path, _ = resolve_onebody_path(
                    config.input_dir, _explicit_dipole_or_onebody_path(config),
                    component="dipole", legacy_name="dipole.h5", mesh=mesh_xy,
                )
                velocity = read_authenticated_dipole_velocity(
                    _dip_path, wfn=wfn,
                    meta=meta, config=config, mesh=mesh_xy,
                    wfn_fingerprint_binding=wfn_fingerprint_binding,
                    require_square=True)
                cache["direct_photon_velocity"] = velocity
            if rotation is not None:
                from .qsgw_head import rotate_velocity_active_to_qp
                velocity = rotate_velocity_active_to_qp(
                    velocity, rotation, mesh=mesh_xy)
            direct_head = build_direct_photon_head(
                velocity, wfns if head_wfns is None else head_wfns,
                occupation_state if head_occupation is None else head_occupation,
                photon_g0_vectors=direct_gamma, layout=layout,
                mesh=mesh_xy, meta=meta, wfn=wfn,
                frequencies_ry=bank_points(sample_plan), print_fn=print_fn)
            direct_head["gamma_vectors"] = packed_gamma_vectors(
                direct_gamma, layout, mesh_xy,
                current_basis_rows=meta.current_basis_rows)
            receipt["direct_gamma"] = dict(
                approximation="first_order_dipole_current_fd",
                sectors="CC_CT_TC_TT", local_fields=False,
                samples=direct_head["rule"],
                rule_spread_ry=direct_head["rule_spread_ry"],
                dyson_residual=direct_head["dyson_residual"],
                static_limit="Thomas-Fermi at z=0; dynamic Drude for Im(z)>0")
    before = time.monotonic()
    log.debug("photon bank: exact moments and W_infinity")
    receipt["moments"] = compute_moment_bank(wfns, meta, config, mesh_xy=mesh_xy,
        sym=sym, bank_io=bank, vertex=vertex, contact=contact,
        direct_head=direct_head)
    receipt["seconds"]["moments"] = time.monotonic() - before
    before = time.monotonic()
    log.debug("photon bank: ordered samples and derivatives")
    receipt["samples"] = produce_sample_bank(wfns, meta, config, mesh_xy=mesh_xy,
        sym=sym, sample_plan=sample_plan, bank_io=bank, vertex=vertex,
        contact=contact, direct_head=direct_head, print_fn=print_fn)
    receipt["seconds"]["samples"] = time.monotonic() - before
    header = validate_tangential_bank(bank["path"], expected_identity=bank["identity"],
                                       mesh_xy=mesh_xy, require_complete=True)
    ledger.live_stages = ambient
    receipt["completion"] = True
    receipt["bank_header"] = header
    return _finish_receipt(receipt, meta, header, started)
