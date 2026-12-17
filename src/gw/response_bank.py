"""Physical response-bank algebra (DESIGN §3.1, DBANK D5–D6).

Charge operators have packed centroid-major endpoints ``mu * nspinor + spin``.
Photon operators use ``PhotonBasisLayout`` for charge and current endpoints.
Disk conversion belongs to the scratch writer. Dense products and solves
enter through ``distrib_la``.
"""
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import partial
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import sys
import threading
import time

import jax
from lxkit import ordered_norm, ordered_sum
from common import q_store, stage_plan as _stage_plan_mod, timing
from common.log import get_logger, message, record

log = get_logger(__name__)

from common.progress import LoopProgress
from common.units import RYD_TO_EV
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from .efermi import OCCUPATION_WEIGHT_FLOOR, band_in_occupation_window
from .subtile_stream import _COMPILED, _STREAM_KERNELS, _STREAM_PROGRAMS


def response_algebra(meta, config, *, mesh_xy, n, ordered=False, photon=False):
    """Plan physical Dyson samples and exact high-frequency moments.

    Parameters
    ----------
    meta, config
        Current physical-state metadata and resolved runtime configuration.
        The prefactor always uses the full physical q count in ``meta``.
    mesh_xy
        Named ``x,y`` mesh for all face operators.
    n : int
        Packed endpoint extent; padding is supplied by the centroid owner.

    Returns
    -------
    dyson, slope, moments, receipt
        Compiled-program callables (``__call__``, ``lower``, ``finish``) accepting
        complex128 ``[b,n,n]`` operators at ``P(None,'x','y')``, and the resolved
        backend/prefactor description.  The programs that hold the Dyson solve are
        keyed on its LU plan's decision, never on the room (:class:`_Decided`).
        ``dyson.value(H, chi_raw)`` returns Wc (Ry); ``slope(H, Wc, dchi_raw)``
        returns its s derivative (Ry^-1), restoring the bare operator internally (photon input is W-V). ``moments(H, A0, A1)`` takes already scaled
        bare-response expansion coefficients and returns M1/M3 (Ry^3/Ry^5).
        ``dyson.pair(layout)(dyson.place(H), chi_raw, dchi_raw)`` returns
        (Wc, dWc/ds) of one sample in one program, the same equations and bits
        as value then slope; ``place`` lays the charge roots out once for every
        sample, and ``layout='batch'`` (charge) leaves both outputs in the batch
        layout (local linalg) for a consumer of whole matrices per rank.  The
        photon pair takes ``(V, chi_raw, dchi_raw, contact, W_inf - V)`` on the
        face and returns (W - W_inf, its slope), the contact and the constant in
        the split routines' order; V is not held a second time (its batch copy
        would double the largest resident of the photon bank).
        Neither routine Hermitizes its inputs or outputs.
    """
    from .w_isdf import _w_solve_pref_scalar

    execution = dense_layout(meta, config, mesh_xy, n)
    route = "batch_reshard" if execution == "local" else "auto"
    backend = "off" if execution == "local" else "distributed"
    pref = _w_solve_pref_scalar(meta)
    built = _response_programs(mesh_xy, n, backend, route, pref, ordered,
                               float(meta.cell_volume) if photon else None)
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
        "units": {"Wc": "Ry", "dWc_ds": "Ry^-1",
                  "M1": "Ry^3", "M3": "Ry^5"},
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
    """Room beside this actual solve signature, without charging live operands twice.

    The agreed allocator room already includes materialized JAX arrays. Planning
    uses abstract future inputs; only those are charged here, at their own
    shapes and shardings. The physical full-q count belongs to the prefactor,
    never to the storage price of a parent or streamed q batch.
    """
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
        device_budget_bytes()  # Resolve the common run budget if not yet initialized.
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
    """Analytic per-rank bytes for one 1-round rank-local Dyson / slope / moment batch.

    Staged in rounds of at most ``P`` parents (1 whole matrix/rank/round), so
    working memory is independent of ``ceil(nb / P)`` when ``nb > P``.
    """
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
    """Non-LU bank algebra (slope, charge moments): local-batch when room fits, face otherwise.

    Deliberately NOT a ``_Decided`` subclass (contains no LU solve and never trips LU guards
    at room 0). Eliminates SUMMA ``AllGather_RING`` on ``linalg=distributed`` whenever a
    rank's whole-parent slice fits the analytic byte budget, falling back cleanly to
    face-sharded SUMMA on 10k-band overflow or tight room.
    """
    builder: tuple
    name: str
    stage: str
    ledger: object = field(compare=False, repr=False)
    resolved: dict = field(default_factory=dict, compare=False, repr=False)

    def resolve(self, *args):
        from distrib_la import Plan, mesh_platform
        mesh, n = self.builder[0], int(self.builder[1])
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        x = args[0]
        nb = max(int(a.shape[0]) for a in args if getattr(a, "ndim", 0) == 3)
        ws_local = _local_batch_dyson_ws(mesh, n, nb, x.dtype)
        room = _dyson_room(self.ledger, mesh, args)
        use_local = bool(n % px == 0 and n % py == 0 and room is not None and ws_local <= int(room))
        reason = (f"ws {ws_local / (1 << 20):.1f} MiB <= room {int(room) / (1 << 20):.1f} MiB"
                  if use_local else
                  f"ws {ws_local / (1 << 20):.1f} MiB > room {(0 if room is None else int(room)) / (1 << 20):.1f} MiB")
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
        from distrib_la import Plan, mesh_platform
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
        lu = _dyson_plan(mesh, n, backend, route, room)
        nb = int(x.shape[0])
        face = jax.ShapeDtypeStruct((nb, n, n), x.dtype)
        dec = lu.decision(face, face)
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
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
                    self.name, lu.batched, q_chunk=q_chunk if q_chunk < nb else None)
                program.lu = lu
            _VARIANTS[key] = program
        program = _VARIANTS[key]
        self.resolved[signature] = program
        return program


def _dyson_plan(mesh_xy, n, backend, route, room):
    """The single actual-room LU route and its existing native-workspace guard."""
    from distrib_la import plan, lu_workspace_bytes
    lu = plan("solve_lu", mesh_xy, backend=backend, n=n, batched_route=route, budget_bytes=room)
    if room is not None and lu.backend != "one_device":
        face = 16 * int(n) * int(n) // int(mesh_xy.size)
        need = face + (lu_workspace_bytes(mesh_xy, n, np.complex128, room) if lu.backend == "cusolvermp"
                       else min(2_000_000_000, face))
        if need > room:
            raise RuntimeError(f"GATE response_dyson_capacity: the Dyson LU n={n} on the {lu.backend} "
                               f"mesh needs {need / 1e9:.2f} GB/rank beside its operands (factor face "
                               f"{face / 1e9:.2f} + workspace), over the room {room / 1e9:.2f} GB/rank.")
    return lu


@lru_cache(maxsize=None)
def _response_programs(mesh_xy, n, backend, route, pref, ordered, volume):
    """Reuse compiled algebra across SC maps without retaining state arrays.

    Returns the builder: ``slope``, the charge ``moments`` (no solve), and
    ``bind(ledger) -> (dyson, moments, lu)`` with a local plan or no eager LU;
    each actual call resolves its room (:func:`_dyson_room`: distrib_la takes one_device only where one whole
    matrix fits it, else the distributed library).  On the distributed backend the
    programs that hold the solve are :class:`_Decided`, keyed on that plan's decision and
    never on the room that decides it; on ``off`` they solve locally and are built once.
    """
    from types import SimpleNamespace
    from distrib_la import (batch_layout, checked_program, cuda_lhs_compiler_options,
                            local_batch, matmul, plan)

    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    key = (mesh_xy, n, backend, route, pref, ordered, volume)

    ranks = int(mesh_xy.size)

    def _local_staged(fn, *, resident=(), layout="face"):
        """1-round local-batch staging: at most P parents (1 matrix/rank) live per round."""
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
                # Clamp the final round's start so ragged nb % ranks != 0 shares
                # one fixed-shape trace of one_round (halves compiled HLO).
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
        """Chunk a distributed-face solve body along axis 0 via ``lax.fori_loop`` so only ``q_chunk`` parents live at once."""
        qc = int(q_chunk)

        def _wrapped(*args):
            nb = max(int(a.shape[0]) for a in args)
            if nb <= qc:
                return fn(*args)
            if outputs == 1 and donate == (1,) and int(args[1].shape[0]) == nb:
                # In-place overwrite of donated args[1]: keep full chunks disjoint so
                # a ragged remainder never reads back an already-overwritten row.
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

            # Separate output accumulator: clamp final round start so ragged nb % qc != 0
            # still shares one fixed-shape trace of fn (matching _local_staged above).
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
        # ``donate``: operands the bank hands over (fresh χ rows and moment totals, read by no
        # one after the call), so their faces hold the temporaries and outputs. The bank runs
        # the whole-chain program (``_compiled``: ``call.lower``), the arguments' last reader.
        def wrap(fn):
            if backend == "off":
                return _local_staged(fn, resident=resident, layout=layout)
            # The checked LU solves return their status: no host callback.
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
        return matmul(a, b, mesh=mesh_xy, backend=backend,
                      batched_route=route)

    def congruence(h, a, _mm=mm):
        return _mm(_mm(h, a), h)

    def derivative(w, dchi_raw, _mm=mm):
        # Full W on BOTH sides; no adjoint at complex frequency.
        return _mm(_mm(w, pref * dchi_raw), w)

    def bodies(solve, _mm=mm):
        """The solve-bearing bodies over ``solve`` and ``_mm``: name -> (body, inputs, outputs,
        resident, layout, donate)."""
        from .w_isdf import dyson_sym_pair, dyson_sym_wc

        def wc(h, chi_raw):
            return dyson_sym_wc(h, chi_raw, n=n, pref=pref, mm=_mm, solve=solve)

        def pair(h, chi_raw, dchi_raw):
            return dyson_sym_pair(h, chi_raw, dchi_raw, n=n, pref=pref, mm=_mm, solve=solve)

        if volume is None:
            resident = (0,) if backend == "off" else ()
            out = {"value": (wc, 2, 1, (), "face", (1,))}
            for layout in (("face", "batch") if backend == "off" else ()):
                out["pair:" + layout] = (pair, 3, 2, resident, layout, (1, 2))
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
                    rhs = rhs + _mm(coefficients[i], result[k-i-1])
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
        body, _inputs, _outputs, _resident, layout, _donate = bodies(jnp.linalg.solve, _mm=mm_local)[name]
        return _local_staged(body, resident=(), layout=layout)

    local = ({name: program_for(name, jnp.linalg.solve) for name in bodies(jnp.linalg.solve)}
             if backend == "off" else None)
    names = tuple(bodies(None))

    if volume is None:
        def _moments_body(_mm):
            def _fn(h, a0, a1):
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
                return _ordered_recurrence(
                    h, congruence(h, o0, _mm=_mm), congruence(h, a0, _mm=_mm),
                    congruence(h, o1, _mm=_mm), congruence(h, a1, _mm=_mm), _mm)
            return _fn

        def _ordered_moments_tail_body(_mm):
            def _fn(h, x0, x1, o1, a1):
                return _ordered_recurrence(
                    h, x0, x1, congruence(h, o1, _mm=_mm), congruence(h, a1, _mm=_mm), _mm)
            return _fn

        _nosolve_specs = {
            "slope": (lambda _mm: lambda h, wc, dchi_raw: derivative(wc + _mm(h, h), dchi_raw, _mm=_mm), 3, 1, (2,)),
            "moments": (_moments_body, 3, 2, (1, 2)),
            "ordered_moments": (_ordered_moments_body, 5, 4, (1, 2, 3, 4)),
            "term": (lambda _mm: lambda h, chi: congruence(h, chi, _mm=_mm), 2, 1, (1,)),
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
        # Configuration only: the actual operand batch and live room own the
        # solve route. A charge moment has no LU and must not trip its guard.
        lu = (plan("solve_lu", mesh_xy, backend=backend, n=n, batched_route=route)
              if backend == "off" else None)
        progs = local or {name: _Decided(key, name, ledger) for name in names}
        pairs = {k.split(":", 1)[1]: v for k, v in progs.items() if k.startswith("pair:")}
        resident = backend == "off" and volume is None
        dyson = SimpleNamespace(value=progs["value"], pair=pairs.get,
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


_RESPONSE_WEIGHTS_CACHE: list = []


def _replicated_to_host(arr) -> np.ndarray:
    """Fast host read for replicated small JAX arrays (avoids general gather_to_host overhead)."""
    if isinstance(arr, np.ndarray):
        return np.asarray(arr, dtype=np.float64)
    sh = getattr(arr, "sharding", None)
    if getattr(sh, "is_fully_replicated", False):
        shards = getattr(arr, "addressable_shards", None)
        if shards:
            return np.asarray(shards[0].data, dtype=np.float64)
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr), dtype=np.float64)


def response_weights(wfns, meta):
    """Return exact current-state screening-band weights, with carrier bands masked.

    All returned tables are replicated ``[full_k, band]`` arrays. Energy
    powers use Ry and are evaluated about the mean physical-band energy;
    the binomial expansion is independent of that reference. No occupation
    activity floor enters the exact moments. Memoized by live ``(enk, occ)``
    array identity to avoid repeating device->host transfers and SHA-256 hashes
    across the 4 calls per SC map.
    """
    stop = min(int(meta.b_id_4_chi_user), int(wfns.slices.b4_logical))
    first = int(wfns.slices.b0)
    count = stop - first
    logical_count = int(wfns.slices.b4_logical) - first
    enk_obj, occ_obj = wfns.enk, wfns.occ
    for e_ref, o_ref, f_c, s_c, l_c, cached in _RESPONSE_WEIGHTS_CACHE:
        if e_ref is enk_obj and o_ref is occ_obj and (f_c, s_c, l_c) == (first, stop, logical_count):
            return cached

    energy = _replicated_to_host(enk_obj)
    occupied = _replicated_to_host(occ_obj)
    if (energy.shape != occupied.shape or count <= 0
            or count > energy.shape[1] or not np.isfinite(energy).all()
            or not np.isfinite(occupied).all()):
        raise ValueError("GATE response_occupations: got invalid band table; "
                         "want current finite screening bands; "
                         "why: exact response uses both occupation sectors")
    physical = np.arange(energy.shape[1])[None, :] < count
    f = np.where(physical, occupied, 0.0)
    u = np.where(physical, 1.0 - occupied, 0.0)
    reference = float(np.mean(energy[:, :count]))
    result = (energy, f, u, reference, {
        "band_start": first, "band_stop": stop,
        "band_carrier": energy.shape[1],
        "energy_sha256": hashlib.sha256(energy[:, :logical_count].tobytes()).hexdigest(),
        "occupation_sha256": hashlib.sha256(occupied[:, :logical_count].tobytes()).hexdigest(),
        "energy_min_ry": float(energy[:, :count].min()),
        "energy_max_ry": float(energy[:, :count].max()),
        "occupation_activity_floor": 0.0,
        "discarded_occupation_mass": 0.0,
    })
    if len(_RESPONSE_WEIGHTS_CACHE) >= 4:
        _RESPONSE_WEIGHTS_CACHE.pop(0)
    _RESPONSE_WEIGHTS_CACHE.append((enk_obj, occ_obj, first, stop, logical_count, result))
    return result


@dataclass(frozen=True, eq=False)
class PhotonEndpoints:
    """The four-current stream's endpoints: two families' raw-parent faces.

    ``families`` is the stream's static description (plans, layouts, order
    bases); ``mun``/``nmu`` the ``(charge, current)`` parent faces in each
    family's packed centroid order; ``enk`` the parents' energies.  No psi
    face is unfolded or vertex-applied: the stream contracts each family
    pair's Green on the parents and applies ``(1, alpha)`` on its spin
    indices (``w_isdf._get_chi_fractional_contour_kernel_face``).
    """
    families: object
    mun: tuple
    nmu: tuple
    enk: jax.Array

    @property
    def n(self) -> int:
        """The canonical photon extent of the stream's output rows."""
        return int(self.families.layout.packed_extent)

    @property
    def fixed(self) -> tuple:
        return (self.mun, self.nmu, self.enk)


def prepare_photon_carriers(wfns, wfns_transverse, mu_bases, *,
                            mesh_xy, layout):
    """Bind the charge and current families' raw-parent faces for the one response stream.

    Returns :class:`PhotonEndpoints`.  ``layout`` is the bank's canonical
    photon layout; the stream accumulates in the families' packed layout and
    converts its rows once per call (``photon_layout.PhotonFamilies``).
    Only the linear-size parent carriers are referenced; nothing is copied.
    """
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
                f"disagree on the packed extent ({carrier.plan.n_centroid_packed} "
                f"vs {basis.n_packed})")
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
    """Zero the charge rows/columns [:width] of each rank's face tile: one program per mesh and width."""
    from jax import shard_map

    def zero_charge(x):
        return x.at[:, :width, :].set(0).at[:, :, :width].set(0)

    return jax.jit(shard_map(zero_charge, mesh=mesh_xy, in_specs=P(None, "x", "y"),
                             out_specs=P(None, "x", "y"), check_vma=False))


def photon_static_contact(wfns, meta, *, mesh_xy, layout, vertex,
                          occupation_state, sample_plan, execute, receipt):
    r"""Build the TT Ward contact ``Pi_FD(0,0)``, with ``Pi_grid`` and centroid D, once per bank.

    The FD zero-Matsubara stream at q = 0 is the static limit
    ``lim_{q->0} Pi(q, 0)``: its diagonal transitions carry the Fermi-surface
    term ``-D`` (the same sign as the head's static ``-(alpha/2)^2 D``).
    The Ward contact is that limit, so a normal metal's static transverse
    response ``Pi(q, 0) - contact`` vanishes as q -> 0 and its dynamic limit
    ``Pi(0, z) - contact`` is ``+D``, the Drude weight.  ``Pi_grid = Pi_FD+D``
    (the interband part) and D are returned as diagnostics only.  Both are
    physical density responses (one factor ``1/Omega``). ``response_algebra``
    converts the contact to the convention of the stored ``V/ Omega`` at
    insertion.  For a step-occupation insulator the same stream uses its
    ordinary Laplace weights and D is exactly zero. It never assigns a gap to
    a metal.  All returned packed operators are ``[1,N,N]`` at
    ``P(None,'x','y')``.
    """
    from .static_gauge_response import (fermi_dirac_current_drude,
                                         photon_diagonal_current_faces)
    from .w_isdf import _w_solve_pref_scalar, matsubara_rule

    energy, f, u, _, census = response_weights(wfns, meta)
    live = (np.arange(energy.shape[1])[None, :]
            < census["band_stop"]-census["band_start"])
    live = np.broadcast_to(live, energy.shape)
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
        gap = hi-lo
        if gap <= 0:
            raise ValueError("GATE photon_contact_state: gapless state needs FD occupations")
        quad = solve_laplace_minimax_interval(gap,
            float(energy[u != 0].max()-energy[f != 0].min()),
            target_error=sample_plan["bank_rule_tolerance"])
        kernel, fixed = response_stream(wfns, meta, mesh_xy=mesh_xy,
            q_ids=(0,), n_outputs=1, pair_mode="laplace_ordered", vertex=vertex)
        projections = np.stack((-quad.alpha*np.exp(-gap*quad.tau), np.zeros_like(quad.tau)))
        raw = execute(kernel, (jnp.asarray(quad.tau), jnp.asarray(projections, dtype=jnp.complex128), *fixed,
            stream_weights(wfns, np.stack((f, np.zeros_like(f))), mesh_xy),
            stream_weights(wfns, np.stack((u, np.zeros_like(u))), mesh_xy),
            jnp.asarray([lo, hi])), "static_reference",
            runtime_bytes=_stream_scratch(wfns, meta, mesh_xy, vertex))
        drude = jnp.zeros((1, layout.packed_extent, layout.packed_extent), complex,
                          device=NamedSharding(mesh_xy, P(None, "x", "y")))
        receipt["static_rule"] = dict(provenance=quad.provenance, max_error=quad.max_error)
        count = len(quad.tau)
    # Remove charge rows/columns locally; only TT has a body contact.
    width = layout.carrier_extent(0)//layout.mesh_side
    pi_fd = _tt_only(mesh_xy, width)(raw[:, 0] * (_w_solve_pref_scalar(meta)/float(meta.cell_volume)))
    pi_grid = pi_fd + drude
    contact = pi_fd
    receipt["correlation_count"] += count
    receipt["contact"] = dict(equation="Pi_FD(0,0)=Pi_grid(0,0)-D", diagonal_reference="Pi_grid=Pi_FD+D",
        units="physical response density, 1/Omega", scope="built once for this bank state")
    return pi_grid, drude, contact


def _stream_variant(state, layout):
    variants = state["variants"]
    if layout not in variants:
        variants[layout] = state["build"](layout)
    return variants[layout]


def _resolve_stream_program(
    state,
    args,
    *,
    ahead=False,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
):
    """Choose 'axis' vs 'face' analytically from stage-entry quantized room BEFORE compiling, then admit ONCE."""
    from lxkit import memory
    force = state["force"]
    axis_min = int(state.get("axis_min_bytes", 0))
    native = int(state.get("native", 0))
    if stage_plan is not None:
        room = int(stage_plan.entry_room_bytes)
        plan_room = int(stage_plan.bucketed_room_bytes)
    elif room_bytes is not None:
        room = max(0, int(room_bytes))
        plan_room = int(memory.bucket(room))
    else:
        _sp = _stage_plan_mod.plan_stage_memory(
            "response_bank.stream_program",
            mesh_xy=state["mesh"],
            host_budget_override=0,
        )
        room = int(_sp.entry_room_bytes)
        plan_room = int(_sp.bucketed_room_bytes)
    chosen = force or (
        "face" if (axis_min and axis_min > plan_room) else "axis"
    )
    if ahead:
        return _program_compiled(_stream_variant(state, chosen), args, ahead=True)
    from common.gpu_utils import device_budget_bytes
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes
    device_budget_bytes()
    kernel = _stream_variant(state, chosen)
    executable = _program_compiled(kernel, args)
    need = -agreed_chunk(-compiled_new_bytes(executable, extra=native))
    if chosen == "axis" and need > room:
        if force:
            raise ValueError("GATE response_axis_room: forced axis stream exceeds compiled room")
        chosen = "face"
        kernel = _stream_variant(state, chosen)
        executable = _program_compiled(kernel, args)
        need = -agreed_chunk(-compiled_new_bytes(executable, extra=native))
    price = memory.priced(0, f"response {chosen} summed bands, compiled stream + native scratch",
                          spread=need * state["mesh"].size, ranks=state["mesh"].size)
    memory.admit("Response sum-band operands", [(chosen, price)], room)
    if state["last_layout"] != chosen:
        log.debug(f"Response summed bands: {chosen} layout")
        state["last_layout"] = chosen
    return kernel


def _response_stream_kernel(mesh_xy, kgrid, n_outputs, shape, *, _ffi_key,
                            _native_scratch=0, _force_sum_layout=None, **options):
    """Cache programs, never state arrays; window data remain dynamic inputs.

    A map's stream programs are one fixed set (the streamed χ bank's and the
    moment stream's segment programs, one per stream or four-current family
    pair, and the group programs) met again at every SC map, so every program
    is kept: a cache smaller than the set rebuilt every factory and re-lowered
    every program on every map.  A program binds its plan's placed kconv tables, which the kconv call
    caches (``w_isdf._CHARGE_KCONV``, ``_PHOTON_KCONV``) hold and the ledger
    reserves; when a cache evicts a plan, its programs and their executables are
    dropped with it (:func:`_release_evicted_programs`), so no table outlives
    its reservation.
    """
    from .w_isdf import (_get_chi_fractional_contour_kernel_face,
                         _release_evicted_programs)
    key = (mesh_xy, kgrid, n_outputs, shape, _ffi_key, int(_native_scratch),
           _force_sum_layout, tuple(sorted(options.items())))
    kernel = _STREAM_KERNELS.get(key)
    if kernel is None:
        def build(layout):
            return _get_chi_fractional_contour_kernel_face(
                mesh_xy, kgrid, n_outputs, shape, sum_layout=layout, **options)
        row_stream = (options.get("vertex") is not None and bool(options.get("vertex"))) or (
            options.get("pair_mode") == "direct" and options.get("k_unfold_plan") is not None)
        initial = _force_sum_layout or "axis"
        kernel = _STREAM_KERNELS[key] = build(initial if row_stream else "axis")
        if row_stream:
            px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
            nk_s, nb_s, n_mu_s, ns_s = (int(v) for v in shape)
            br = options.get("band_ranges")
            nb_axis = max((int(hi) - int(lo) for lo, hi in br), default=nb_s) if br else nb_s
            # Strict lower bound for band-complete ('axis') operands when py > 1:
            # left + right operands (each nk * nb_axis * (n_mu/px) * ns * 16 B) + native scratch.
            axis_min_bytes = (
                (2 * 16 * nk_s * nb_axis * n_mu_s * ns_s) // px + int(_native_scratch)
                if py > 1 else 0)
            _STREAM_PROGRAMS[kernel] = dict(mesh=mesh_xy, build=build, native=int(_native_scratch),
                axis_min_bytes=axis_min_bytes,
                force=_force_sum_layout, variants={initial: kernel}, last_layout=None)
        _release_evicted_programs()
    return kernel


def response_stream(wfns, meta, *, mesh_xy, q_ids, n_outputs,
                    pair_mode="retarded", bank_carry=False, ordered=False,
                    vertex=None, band_ranges=None, stream_pass=None, _force_sum_layout=None,
                    node_poly=False):
    """Bind the existing one-particle Green/FFT primitive to a q batch.

    Returns a jitted kernel and its fixed ψ/energy arguments. Caller supplies
    time, projections, final weights and energy reference. The output is
    ``[len(q_ids), n_outputs, mu_p, mu_p]`` with both endpoints sharded.
    ``ordered`` (time reversal measured broken) returns the physical
    orientation ``chi_q = FT_q[chi]`` that Sigma's contraction assumes.
    ``stream_pass`` runs one segment of the direct stream's row-pass engine
    into that segment's carry (the streamed bank, :func:`stream_segments`):
    the program serves every segment of its stream (the four-current stream:
    of segment ``stream_pass``'s family pair), the segment index its last
    argument.
    """
    from ffi import ffi_dial_key

    from file_io.tangential_store import charge_representation

    if vertex is not None:
        if pair_mode == "laplace":
            raise ValueError("GATE response_vertex: photon Laplace cells must retain odd rows")
        n_input = vertex.families.n_parent
        # The direct stream's row passes per family pair come from runtime.tiles
        # and the shapes (w_isdf._photon_pass_plans); its Greens read the active bands.
        if stream_pass is not None:
            from .w_isdf import photon_segments
            stream_pass = photon_segments(
                _photon_plans(wfns, meta, mesh_xy, vertex.families, len(q_ids)))[int(stream_pass)][0]
        kernel = _response_stream_kernel(
            mesh_xy, (meta.nkx, meta.nky, meta.nkz), n_outputs,
            (n_input, int(wfns.slices.nb_full), vertex.n, 4),
            _ffi_key=ffi_dial_key(), layout=wfns.layout, selected_q=tuple(q_ids), pair_mode=pair_mode,
            _native_scratch=_stream_scratch(wfns, meta, mesh_xy, vertex),
            _force_sum_layout=_force_sum_layout,
            bank_carry=bank_carry, ordered=True, vertex=vertex.families,
            band_ranges=band_ranges if pair_mode == "direct" else None,
            **({} if not node_poly else dict(node_poly=True)),
            **({} if stream_pass is None else dict(stream_pass=int(stream_pass))))
        return kernel, vertex.fixed
    if not charge_representation(meta):
        raise ValueError("GATE response_representation: want an authenticated "
                         "scalar, two-component, or four-component charge carrier")
    carrier = wfns.green_parent
    source = wfns if carrier is None else carrier
    parent = None if carrier is None else carrier.plan
    nk = int(meta.nk_tot) if parent is None else int(parent.n_parent)
    n = int(meta.mu_basis.n_packed)
    source_mun = source.psi_nmu if source.psi_mun is None else source.psi_mun
    kernel = _response_stream_kernel(
        mesh_xy, (meta.nkx, meta.nky, meta.nkz), n_outputs,
        (nk, int(wfns.slices.nb_full), n, int(meta.nspinor)),
        k_unfold_plan=parent, _ffi_key=ffi_dial_key(), layout=wfns.layout, selected_q=tuple(q_ids),
        _native_scratch=_stream_scratch(wfns, meta, mesh_xy, None),
        _force_sum_layout=_force_sum_layout,
        pair_mode=pair_mode, bank_carry=bank_carry, ordered=ordered, band_ranges=band_ranges,
        left_is_nmu=(source.psi_mun is None),
        **({} if not node_poly else dict(node_poly=True)),
        # One segment program for every pass; the segment index is a runtime argument.
        **({} if stream_pass is None else dict(stream_pass=0)))
    return kernel, (source_mun, source.psi_nmu, source.enk)


def stream_weights(wfns, weights, mesh_xy, *, dtype=None):
    """Restrict small host band weights to raw parents on CPU before device placement."""
    from common.collectives import device_put_process_local

    arr = np.asarray(weights) if dtype is None else np.asarray(weights, dtype=dtype)
    if wfns.green_parent is not None:
        arr = wfns.green_parent.plan.parent_rows(arr, axis=arr.ndim - 2)
    spec = P(*([None] * arr.ndim))
    return device_put_process_local(np.ascontiguousarray(arr), NamedSharding(mesh_xy, spec))


#: The exact moments' correlations ``(c, a, b)``: sum c * Corr(f E^a, u E^b) with
#: E = energy - reference, the binomial expansions of (E_u - E_f)^1 and ^3 (the
#: even totals A0, A1; imaginary particle weights) and of ^0 and ^2 (the odd
#: totals O0, O1 of an ordered bank; real particle weights).
EVEN_MOMENT_TERMS = (((-1., 1, 0), (1., 0, 1)),
                     ((-1., 3, 0), (3., 2, 1), (-3., 1, 2), (1., 0, 3)))
ODD_MOMENT_TERMS = (((1., 0, 0),), ((1., 2, 0), (-2., 1, 1), (1., 0, 2)))


_MOMENT_PASS_PLANS: dict = {}


def _charge_moment_passes(wfns, meta, mesh_xy, ordered: bool):
    """Row passes of the 8-unique-G charge moment engine (``gw.subtile_stream.plan_passes``).

    Every pass builds the 4 unique real-weighted occupied parent Greens ``Gf_0..3``
    once and streams ``Gu_0..3`` one at a time (8 parent GEMMs, zero antiunitary
    partners), accumulating the disjoint binomial pairs into float64 even-moment
    accumulators (``complete=True``) and complex128 odd-moment accumulators
    (``ordered=True``), with 2 (even) or 4 (even+odd) forward FFTs per pass.
    """
    parent = wfns.green_parent
    if parent is None:
        return None
    from .subtile_stream import plan_passes
    plan_obj = parent.plan
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    n_rmu = int(meta.mu_basis.n_packed)
    ns = int(meta.nspinor)
    n_band = int(wfns.slices.nb_full)
    key = (mesh_xy, kgrid, plan_obj, n_rmu, ns, n_band, bool(ordered))
    hit = _MOMENT_PASS_PLANS.get(key)
    if hit is not None:
        return hit
    py = int(mesh_xy.shape["y"])
    nk, n_parent = int(np.prod(kgrid)), int(plan_obj.n_parent)
    nu = n_rmu // py
    # 2 live parent Greens (1 Gu + 1 streamed Gf, real weights -> conj_partner,
    # zero partners) instead of stacking all 4 Gf simultaneously, R-space
    # accumulators + 1 FFT work (3 c128 planes for even, 5 for ordered), and pass psi rows.
    acc_planes = 5 if ordered else 3
    row_bytes = 16 * (2 * n_parent * ns * nu * ns + acc_planes * nk * nu
                      + n_parent * ns * n_band)
    plan = plan_passes(plan_obj.unfold_load_tables(), mesh_xy, ns=ns,
                       row_bytes=lambda _: row_bytes, chunk_bytes=1, n_nodes=1)
    while len(_MOMENT_PASS_PLANS) >= 4:
        _MOMENT_PASS_PLANS.pop(next(iter(_MOMENT_PASS_PLANS)))
    _MOMENT_PASS_PLANS[key] = plan
    return plan


def _effective_moment_band_ranges(f, u, erel, *, tol: float = 1e-17):
    """Half-open band ranges enclosing all moment weights above ``tol`` relative to peak.

    Matches ``_moment_band_ranges(f, u)`` exactly on gapped systems; on smeared
    metals, ignores exponentially tiny Fermi tails strictly below IEEE-754
    float64 rounding (``w * (1 + |erel|^3) <= tol * peak``) so the exact moment
    bank can reuse the already-compiled direct frequency stream.
    """
    from .greens_function_kernel import _phase_band_interval
    scale = 1.0 + np.abs(np.asarray(erel, dtype=np.float64)) ** 3
    eff = []
    for arr in (np.asarray(f, dtype=np.float64), np.asarray(u, dtype=np.float64)):
        mag = np.abs(arr) * scale
        peak = float(mag.max()) if mag.size else 0.0
        eff.append(np.where(mag > tol * peak, arr, 0.0) if peak > 0.0 else arr)
    lo_b, hi_b = _phase_band_interval(np.stack(eff))
    ranges = tuple((int(lo.min()), int(hi.max())) for lo, hi in zip(lo_b, hi_b))
    if any(lo >= hi for lo, hi in ranges):
        return None
    return ranges


def _moment_band_ranges(f, u):
    """Exact nonzero half-open band ranges for occupied ``f`` and unoccupied ``u``."""
    from .greens_function_kernel import _phase_band_interval
    lo_b, hi_b = _phase_band_interval(np.stack((np.asarray(f), np.asarray(u))))
    ranges = tuple((int(lo.min()), int(hi.max())) for lo, hi in zip(lo_b, hi_b))
    if any(lo >= hi for lo, hi in ranges):
        return None
    return ranges


def _build_charge_moment_kernel(
    mesh_xy, kgrid, face_shape, *, k_unfold_plan, layout, selected_q, ordered,
    band_ranges, stream_pass, sum_layout, plan, left_is_nmu: bool = False,
):
    """Build the 8-unique-G raw-parent charge moment jitted program.

    Evaluates all 6 (even) or 10 (even+odd) binomial moment pairs using ONLY the
    8 unique real-weighted t=0 Greens ``G^f_{0..3}`` and ``G^u_{0..3}`` (``real_weights=True``
    gives ``conj_partner=True`` so antiunitary partner GEMMs are eliminated too).
    Uses ``lax.scan`` over ``a`` for ``Gf`` (1 trace) and ``lax.scan`` over ``b`` +
    ``lax.fori_loop`` over active pairs for ``Gu`` + mode-11 ``kconv`` (1 trace),
    calling ``scan_passes`` directly rather than ``stream_passes(..., count=1)`` so
    the body is never double-traced through ``eval_shape`` + ``cond``.

    On CUDA (``kconv.q_store`` True), reuses the already-loaded ``m11q``
    (``complete=False, rows=unique_q``) executable directly, accumulating in q-space
    with zero new cubins and zero separate forward FFTs:
      even: ``FT_k[2*Re(v)](q) = V(q) + conj(V(-q))``
      odd:  ``conj(V(-q)) - V(q)``
    Elsewhere (CPU/ROCm/XLA), accumulates in R-space and runs one batched flat-k FFT
    across all ``n_out`` outputs.
    """
    from common.fft_helpers import make_flat_k_fftn
    from common.wfn_layout import psi_specs
    from distrib_la import gemm_plan
    from symmetry_maps import DeviceLoadTables
    from .greens_function_kernel import build_G_parents, green_right_operand
    from .subtile_stream import (
        _window_table, band_complete, scan_passes, window_load,
        window_mun_rows_from_nmu, window_rows,
    )
    from .w_isdf import _BoundTail, _charge_window_kconv

    grid = tuple(int(v) for v in kgrid)
    nk = int(np.prod(grid))
    nk_shape, nb_full, n_rmu, ns = (int(v) for v in face_shape)
    ordered = bool(ordered)
    n_out = 4 if ordered else 2
    px = int(mesh_xy.shape["x"])
    R = int(plan.rows)
    selected_q = tuple(int(q) for q in selected_q)
    nq = len(selected_q)

    def negate(rows):
        coords = np.unravel_index(np.asarray(rows), grid)
        return tuple(int(i) for i in np.ravel_multi_index(
            tuple((-c) % n for c, n in zip(coords, grid)), grid))

    gather_q = negate(selected_q) if ordered else selected_q
    reverse_q = selected_q if ordered else negate(selected_q)
    selected_q_arr = np.asarray(selected_q, np.int32)
    neg_selected_q_arr = np.asarray(negate(selected_q), np.int32)
    gather_q_arr = np.asarray(gather_q, np.int32)
    reverse_q_arr = np.asarray(reverse_q, np.int32)
    unique_q_arr, _inv = np.unique(
        np.concatenate([selected_q_arr, neg_selected_q_arr]), return_inverse=True)
    unique_q_arr = unique_q_arr.astype(np.int32)
    sel_q_idx_np = _inv[:nq].astype(np.int32)
    neg_q_idx_np = _inv[nq:].astype(np.int32)

    # Pair schedule grouped by b in 0..3 so each Gu_b is built ONCE and every
    # active (a, b) pair runs inside a rolled fori_loop (6 even or 10 ordered).
    by_b = [[] for _ in range(4)]
    for o, terms in enumerate(EVEN_MOMENT_TERMS):
        for c, a, b in terms:
            by_b[int(b)].append((int(a), int(o), float(c), False))
    if ordered:
        for o, terms in enumerate(ODD_MOMENT_TERMS):
            for c, a, b in terms:
                by_b[int(b)].append((int(a), 2 + int(o), float(c), True))
    max_pairs = max(len(entries) for entries in by_b)
    pair_count_np = np.asarray([len(entries) for entries in by_b], dtype=np.int32)
    pair_a_np = np.zeros((4, max_pairs), dtype=np.int32)
    pair_o_np = np.zeros((4, max_pairs), dtype=np.int32)
    pair_c_np = np.zeros((4, max_pairs), dtype=np.float64)
    pair_odd_np = np.zeros((4, max_pairs), dtype=bool)
    for b, entries in enumerate(by_b):
        for j, (a, o, c, is_odd) in enumerate(entries):
            pair_a_np[b, j] = a
            pair_o_np[b, j] = o
            pair_c_np[b, j] = c
            pair_odd_np[b, j] = is_odd

    kconv, arrays = _charge_window_kconv(
        mesh_xy, grid, k_unfold_plan, R, n_out=1, complete=False)
    use_q_store = bool(getattr(kconv, "q_store", False))
    chi_fftn_batch = (
        None if use_q_store else
        make_flat_k_fftn(mesh_xy, grid, P(None, None, None, None, "x", "y"), norm="ortho")
    )
    pass_gemm = gemm_plan(
        mesh_xy, m=px * R * ns, k=nb_full, n=n_rmu * ns, nq=nk_shape,
        dtype=jnp.complex128, layout=sum_layout,
        enable_active_range=band_ranges is not None, warmup=False)
    pass_active = (
        tuple(pass_gemm.prepare_active_range(*bounds) for bounds in band_ranges)
        if band_ranges is not None and sum_layout == "axis" else (None, None))

    PSI_NMU_SPEC, PSI_MUN_SPEC = psi_specs(layout)
    LEFT_SPEC = PSI_NMU_SPEC if left_is_nmu else PSI_MUN_SPEC
    selected_shard = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    rep3 = NamedSharding(mesh_xy, P(None, None, None))
    rep0 = NamedSharding(mesh_xy, P())
    tail_shard = tuple(NamedSharding(mesh_xy, a.sharding.spec) for a in arrays)

    in_shardings = (
        NamedSharding(mesh_xy, LEFT_SPEC),
        NamedSharding(mesh_xy, PSI_NMU_SPEC),
        rep3, rep3, rep0,
    ) + ((selected_shard, rep0) if stream_pass else ()) + (tail_shard,)

    from distrib_la import cuda_lhs_jit
    _mom_jit = (partial(cuda_lhs_jit, mesh_xy) if sum_layout == "face" else jax.jit)

    @partial(
        _mom_jit,
        in_shardings=in_shardings,
        donate_argnums=(5,) if stream_pass else (),
        out_shardings=selected_shard,
    )
    def integrate(psi_mun, psi_nmu, wf_stack, wu_stack, pref, *rest):
        if stream_pass:
            carry, pass_index, tables = rest
        else:
            tables = rest[0]
            pass_index = None
            carry = None

        rows_all, cols_all = (
            band_complete(psi_mun, psi_nmu, mesh_xy, input_layout=layout, left_is_nmu=left_is_nmu)
            if sum_layout == "axis" else (psi_mun, psi_nmu))
        right = green_right_operand(cols_all) if sum_layout == "axis" else None

        def prepare(window):
            if window is None:
                return rows_all, (sum_layout == "face" and left_is_nmu), DeviceLoadTables(*tables), {}
            s, lo, hi = window
            if sum_layout == "face" and left_is_nmu:
                psi_p = window_mun_rows_from_nmu(rows_all, mesh_xy, s, R, input_layout=layout)
                return (psi_p, False, window_load(DeviceLoadTables(*tables), mesh_xy, s, lo, hi, R, ns),
                        dict(live=jnp.stack([lo, hi]).astype(jnp.int32)))
            return (
                window_rows(rows_all, mesh_xy, s, R, axis=2,
                            spec=P(None, None, "x", None if sum_layout == "axis" else "y")),
                False,
                window_load(DeviceLoadTables(*tables), mesh_xy, s, lo, hi, R, ns),
                dict(live=jnp.stack([lo, hi]).astype(jnp.int32)),
            )

        def _add_slice(acc, idx, delta):
            def local(a, i, d):
                i32 = jnp.asarray(i, jnp.int32)
                prev = jax.lax.dynamic_index_in_dim(a, i32, axis=0, keepdims=False)
                return jax.lax.dynamic_update_index_in_dim(a, prev + d, i32, axis=0)
            return jax.shard_map(
                local, mesh=mesh_xy,
                in_specs=(P(None, None, "x", "y"), P(), P(None, "x", "y")),
                out_specs=P(None, None, "x", "y"), check_vma=False)(acc, idx, delta)

        def eval_window(window):
            psi_p, pass_left_nmu, load, live = prepare(window)

            def build_parent(weight, current):
                # Real t=0 weights -> conj_partner=True on antiunitary plans (zero partner GEMMs).
                return build_G_parents(
                    psi_p, cols_all if sum_layout == "face" else None,
                    phases=weight.astype(jnp.complex128),
                    layout=sum_layout, gemm=pass_gemm, k_unfold_plan=k_unfold_plan,
                    real_weights=True,
                    prepared_active_gemm=pass_active[int(current)],
                    band_range=(band_ranges[int(current)]
                                if sum_layout == "face" and band_ranges is not None else None),
                    right=right, left_is_nmu=pass_left_nmu)

            # Stream Gf_a sequentially per active (a, b) pair rather than stacking
            # all 4 (4, n_parent, ns, R, nu, ns) occupied parent Greens simultaneously
            # so at most 2 parent Greens (Gu_b + Gf_a) are live at any instant.
            # Opaque tiny schedule tables keep loops rolled and avoid HloEvaluator folding.
            p_cnt, p_a, p_o, p_c, p_odd = jax.lax.optimization_barrier((
                jnp.asarray(pair_count_np),
                jnp.asarray(pair_a_np),
                jnp.asarray(pair_o_np),
                jnp.asarray(pair_c_np),
                jnp.asarray(pair_odd_np),
            ))
            c128_one = jnp.ones((1,), dtype=jnp.complex128)

            if use_q_store:
                acc_init = jax.lax.with_sharding_constraint(
                    jnp.zeros((n_out, nq, px * R, n_rmu), dtype=jnp.complex128),
                    selected_shard)
                sel_q_idx = jnp.asarray(sel_q_idx_np)
                neg_q_idx = jnp.asarray(neg_q_idx_np)

                b_idx_tbl = jax.lax.optimization_barrier(jnp.arange(4, dtype=jnp.int32))

                def step_b(acc_q, b_in):
                    acc_q, (b_idx, wu_b) = jax.lax.optimization_barrier((acc_q, b_in))
                    Gu_b = build_parent(wu_b, True).G
                    n_p = p_cnt[b_idx]

                    def step_j(j, acc):
                        a_idx, o_idx, c_val, is_odd = jax.lax.optimization_barrier((
                            p_a[b_idx, j], p_o[b_idx, j], p_c[b_idx, j], p_odd[b_idx, j]))
                        w_f = jax.lax.optimization_barrier(
                            jax.lax.dynamic_index_in_dim(wf_stack, a_idx, axis=0, keepdims=False))
                        Gf_a = build_parent(w_f, False).G
                        sel = kconv(None, Gf_a, Gu_b, c128_one, load=load,
                                    rows=unique_q_arr, **live)[0]
                        v_q = jnp.take(sel, sel_q_idx, axis=0)
                        v_neg_q = jnp.take(sel, neg_q_idx, axis=0)
                        even_term = v_q + jnp.conj(v_neg_q)
                        if ordered:
                            odd_term = jnp.conj(v_neg_q) - v_q
                            term = jnp.where(is_odd, odd_term, even_term)
                        else:
                            term = even_term
                        delta = term * (c_val * pref).astype(jnp.complex128)
                        return _add_slice(acc, o_idx, delta)

                    acc_q = jax.lax.fori_loop(jnp.int32(0), n_p, step_j, acc_q)
                    return acc_q, None

                out, _ = jax.lax.scan(
                    step_b, acc_init, (b_idx_tbl, wu_stack), unroll=1)
                return jax.lax.with_sharding_constraint(out, selected_shard)

            # Fallback R-space accumulator path (CPU / ROCm / XLA): 1 kconv trace + 1 batched FFT.
            acc_init = jax.lax.with_sharding_constraint(
                jnp.zeros((n_out, nk, px * R, n_rmu), dtype=jnp.complex128),
                selected_shard)

            b_idx_tbl = jax.lax.optimization_barrier(jnp.arange(4, dtype=jnp.int32))

            def step_b(acc_r, b_in):
                acc_r, (b_idx, wu_b) = jax.lax.optimization_barrier((acc_r, b_in))
                Gu_b = build_parent(wu_b, True).G
                n_p = p_cnt[b_idx]

                def step_j(j, acc):
                    a_idx, o_idx, c_val = jax.lax.optimization_barrier((
                        p_a[b_idx, j], p_o[b_idx, j], p_c[b_idx, j]))
                    w_f = jax.lax.optimization_barrier(
                        jax.lax.dynamic_index_in_dim(wf_stack, a_idx, axis=0, keepdims=False))
                    Gf_a = build_parent(w_f, False).G
                    alpha = jnp.reshape((c_val * pref).astype(jnp.complex128), (1,))
                    contrib = kconv(None, Gf_a, Gu_b, alpha, load=load, **live)[0]
                    return _add_slice(acc, o_idx, contrib)

                acc_r = jax.lax.fori_loop(jnp.int32(0), n_p, step_j, acc_r)
                return acc_r, None

            acc_r, _ = jax.lax.scan(
                step_b, acc_init, (b_idx_tbl, wu_stack), unroll=1)
            even_r = (2.0 * jnp.real(acc_r[:2])).astype(jnp.complex128)
            combined_r = jnp.concatenate((even_r, acc_r[2:]), axis=0) if ordered else even_r
            combined_q = jnp.swapaxes(
                chi_fftn_batch(jnp.swapaxes(combined_r, 0, 1)), 0, 1)
            sel_q_d = jnp.asarray(selected_q_arr)
            even_q = jnp.take(combined_q[:2], sel_q_d, axis=1)
            if ordered:
                odd_v = combined_q[2:]
                odd_q = (jnp.conj(jnp.take(odd_v, jnp.asarray(gather_q_arr), axis=1))
                         - jnp.take(odd_v, jnp.asarray(reverse_q_arr), axis=1))
                out = jnp.concatenate((even_q, odd_q), axis=0)
            else:
                out = even_q
            return jax.lax.with_sharding_constraint(out, selected_shard)

        if stream_pass:
            if len(plan.windows) == 1:
                return carry + eval_window(None)
            w = jax.lax.optimization_barrier(
                jax.lax.dynamic_index_in_dim(_window_table(plan.windows), pass_index, keepdims=False))
            return carry + eval_window((w[0], w[1], w[2]))

        if len(plan.windows) == 1:
            return eval_window(None)

        carry = jax.lax.with_sharding_constraint(
            jnp.zeros((n_out, nq, n_rmu, n_rmu), dtype=jnp.complex128),
            selected_shard)

        def add_window(s, lo, hi, acc):
            out = eval_window((s, lo, hi))

            def local(a, o, s0):
                s0 = jnp.asarray(s0, jnp.int32)
                prev = jax.lax.dynamic_slice_in_dim(a, s0, R, axis=2)
                return jax.lax.dynamic_update_slice_in_dim(a, prev + o, s0, axis=2)

            return jax.shard_map(
                local, mesh=mesh_xy,
                in_specs=(P(None, None, "x", "y"), P(None, None, "x", "y"), P()),
                out_specs=P(None, None, "x", "y"), check_vma=False)(acc, out, s)

        return scan_passes(plan.windows, add_window, carry)

    return _BoundTail(integrate, (arrays,))


def _charge_moment_kernel(
    wfns, meta, *, mesh_xy, q_ids, ordered, band_ranges, stream_pass=False,
    _force_sum_layout=None,
):
    """Cached 8-unique-G charge moment program (raw-parent transport) with axis/face selection."""
    from ffi import ffi_dial_key
    from common.fft_helpers import kconv_backend
    from .w_isdf import _release_evicted_programs

    parent = wfns.green_parent.plan
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    face_shape = (int(parent.n_parent), int(wfns.slices.nb_full),
                  int(meta.mu_basis.n_packed), int(meta.nspinor))
    plan = _charge_moment_passes(wfns, meta, mesh_xy, ordered)
    selected_q = tuple(int(q) for q in q_ids)
    # Price mode-11 kconv scratch for the actual row-slab area R * nu, not full n_rmu^2 / P.
    native = _stream_scratch(wfns, meta, mesh_xy, None, rows=int(plan.rows))
    left_is_nmu = (wfns.green_parent.psi_mun is None)
    key = ("charge_moments_8g", mesh_xy, kgrid, face_shape, id(parent),
           wfns.layout, selected_q, bool(ordered), band_ranges, bool(stream_pass),
           ffi_dial_key(), kconv_backend(mesh_xy, kgrid), int(native), _force_sum_layout,
           left_is_nmu)
    kernel = _STREAM_KERNELS.get(key)
    if kernel is None:
        def build(sum_layout):
            return _build_charge_moment_kernel(
                mesh_xy, kgrid, face_shape, k_unfold_plan=parent,
                layout=wfns.layout, selected_q=selected_q, ordered=bool(ordered),
                band_ranges=band_ranges, stream_pass=bool(stream_pass),
                sum_layout=sum_layout, plan=plan, left_is_nmu=left_is_nmu)
        initial = _force_sum_layout or "axis"
        # Build before caching so any _CHARGE_KCONV eviction happens before insertion.
        kernel = build(initial)
        _STREAM_KERNELS[key] = kernel
        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        nk_s, nb_s, n_mu_s, ns_s = face_shape
        nb_axis = (max((int(hi) - int(lo) for lo, hi in band_ranges), default=nb_s)
                   if band_ranges else nb_s)
        axis_min_bytes = (
            (2 * 16 * nk_s * nb_axis * n_mu_s * ns_s) // px + int(native)
            if py > 1 else 0)
        _STREAM_PROGRAMS[kernel] = dict(
            mesh=mesh_xy, build=build, native=int(native),
            axis_min_bytes=axis_min_bytes, force=_force_sum_layout,
            variants={initial: kernel}, last_layout=None)
        _release_evicted_programs()
    gp_mun = wfns.green_parent.psi_nmu if left_is_nmu else wfns.green_parent.psi_mun
    return kernel, (gp_mun, wfns.green_parent.psi_nmu), plan


def exact_bare_moments(wfns, meta, *, mesh_xy, q_ids, execute, ordered=False,
                       vertex=None, first_pair_only=False):
    """Compute A0/A1 (and O0/O1 when ordered) of scaled chi=A0/s+A1/s^2.

    For parent-backed charge carriers (``vertex is None`` and ``wfns.green_parent is not None``),
    all 6 (or 10) moment correlations reuse ONLY the 8 unique real-weighted t=0 Greens.
    Other carriers (photon vertex, ``first_pair_only``, or full-k) route through
    :func:`response_stream`.  Returned moments are face-sharded ``[b,mu_p,mu_p]``.
    """
    from file_io.tangential_store import charge_representation
    from .w_isdf import _w_solve_pref_scalar

    energy, f, u, reference, census = response_weights(wfns, meta)
    ordered = ordered or vertex is not None
    if first_pair_only and not ordered:
        raise ValueError("the first signed moment pair requires an ordered response")
    erel = energy - reference
    pref = _w_solve_pref_scalar(meta)
    n_out = 4 if ordered else 2

    if (not first_pair_only and vertex is None
            and charge_representation(meta) and wfns.green_parent is not None):
        wf_stack = stream_weights(wfns, np.stack([f * erel**a for a in range(4)]),
                                  mesh_xy, dtype=np.float64)
        wu_stack = stream_weights(wfns, np.stack([u * erel**b for b in range(4)]),
                                  mesh_xy, dtype=np.float64)
        from common.collectives import device_put_process_local_cached
        pref_d = device_put_process_local_cached(
            np.asarray(pref, dtype=np.float64), NamedSharding(mesh_xy, P()))
        band_ranges = _moment_band_ranges(f, u)
        kernel, fixed, mom_plan = _charge_moment_kernel(
            wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(q_ids), ordered=ordered,
            band_ranges=band_ranges, stream_pass=False)
        raw = execute(kernel, (*fixed, wf_stack, wu_stack, pref_d),
                      "moment_correlation",
                      runtime_bytes=_stream_scratch(
                          wfns, meta, mesh_xy, None, rows=int(mom_plan.rows)))
        return (*(raw[o] for o in range(n_out)), census)

    kernel, fixed = response_stream(wfns, meta, mesh_xy=mesh_xy,
                                    q_ids=q_ids, n_outputs=1, ordered=ordered,
                                    vertex=vertex)
    totals = []
    if first_pair_only and not ordered:
        raise ValueError("the first signed moment pair requires an ordered response")
    for moment_terms in EVEN_MOMENT_TERMS[:1] if first_pair_only else EVEN_MOMENT_TERMS:
        total = None
        for coefficient, a, b in moment_terms:
            weight_f = stream_weights(wfns, f * erel**a, mesh_xy)
            weight_u = stream_weights(wfns, -1j * u * erel**b, mesh_xy)
            args = (jnp.asarray([0.]), jnp.asarray([[1. + 0j]]), *fixed,
                    weight_f.astype(jnp.complex128), weight_u,
                    jnp.asarray(reference))
            raw = execute(kernel, args, "moment_correlation",
                          runtime_bytes=_stream_scratch(wfns, meta, mesh_xy, vertex))[:, 0]
            term = (pref * coefficient) * raw
            total = term if total is None else total + term
        totals.append(total)
    if not ordered:
        return (*totals, census)
    # Odd coefficients of 1/z and 1/z^3: sum (P - conj P_{-q}) Delta^m, m=0,2.
    # Real particle weights keep the retarded difference -i(X - conj X), so
    # the chi coefficient is i*raw. Four more correlations, same kernel.
    for moment_terms in ODD_MOMENT_TERMS[:1] if first_pair_only else ODD_MOMENT_TERMS:
        total = None
        for coefficient, a, b in moment_terms:
            weight_f = stream_weights(wfns, f * erel**a, mesh_xy)
            weight_u = stream_weights(wfns, u * erel**b, mesh_xy)
            args = (jnp.asarray([0.]), jnp.asarray([[1. + 0j]]), *fixed,
                    weight_f.astype(jnp.complex128), weight_u.astype(jnp.complex128),
                    jnp.asarray(reference))
            raw = execute(kernel, args, "moment_correlation",
                          runtime_bytes=_stream_scratch(wfns, meta, mesh_xy, vertex))[:, 0]
            term = (1j * pref * coefficient) * raw
            total = term if total is None else total + term
        totals.append(total)
    return (*totals, census)


def _odd_moment_ratios(M0, M1, M2, M3):
    # Per parent of a [b, n, n] batch: ratios of the 1/z and 1/z^3 coefficients,
    # m0 = 2 M0 and m2 = 2 M2.  Norms in rank order on each stack's own layout
    # (lxkit.ordered_norm reads the concrete sharding).
    norm = lambda a: ordered_norm(a, axis=(-2, -1))
    return jnp.stack([2 * norm(M0) / norm(M1), 2 * norm(M2) / norm(M3)], axis=-1)


@lru_cache(maxsize=8)
def _anti_hermitian_ratios(mesh_xy):
    """Per-parent max|A - A^H| / max|A| of face-tiled [b, n, n] stacks, replicated.

    A^H through the transpose partner (``common.collectives.transpose_xy``):
    a swapaxes under this replicated output all-gathered every stack (2x2
    host mesh: 8 all-gathers, 18x one face stack of temp; 0 and 3.5x).
    """
    from common.collectives import transpose_xy

    def ratio(a):
        defect = jnp.max(jnp.abs(a - jnp.conj(transpose_xy(a, mesh_xy))), axis=(-2, -1))
        scale = jnp.max(jnp.abs(a), axis=(-2, -1))
        return jnp.where(scale > 0, defect / jnp.where(scale > 0, scale, 1), 0)
    def anti_hermitian_ratios(*stacks):
        return jnp.stack([ratio(a) for a in stacks])
    return jax.jit(anti_hermitian_ratios, out_shardings=NamedSharding(mesh_xy, P()))


def _bank_strict_diagnostics(config) -> bool:
    """True when extra per-batch GPU->host sync bank diagnostics are explicitly enabled."""
    from runtime import debug_print_enabled
    debug = getattr(config, "debug", None)
    return bool(
        debug_print_enabled()
        or getattr(debug, "sigma_freq_debug_output", False)
        or getattr(debug, "tangential_tr_odd_census", False)
        or getattr(debug, "bank_strict_diagnostics", False)
    )


def _check_bare_hermitian(mesh_xy, q0, receipt, **moments):
    """GATE response_moment_hermiticity on one q batch's even bare moments.

    The constructor selects its infinity directions from the Hermitian part of
    M1 (``tangential_directions.infinity_directions``), so the Hermiticity of
    what M1 is formed from is checked here, at the checked eigh's round-off
    tolerance ``distrib_la.roundoff_tol(n)``. GPU streams give <= 4e-16 (CrI3
    24x24, n = 3328); the replicated ratios make every rank refuse alike.
    """
    from distrib_la import roundoff_tol
    ratios = np.asarray(_run_priced(_anti_hermitian_ratios(mesh_xy), *moments.values(),
                                    label="bare moment Hermiticity check"), dtype=np.float64)
    receipt["bare_anti_hermitian_max"] = max(float(np.nanmax(ratios, initial=0.0)),
                                             receipt.get("bare_anti_hermitian_max", 0.0))
    tol = roundoff_tol(next(iter(moments.values())).shape[-1])
    bad = ~(ratios <= tol)
    if bad.any():
        f, i = (int(v) for v in np.argwhere(bad)[0])
        raise ValueError(
            f"GATE response_moment_hermiticity: got: bare moment {list(moments)[f]} of q parent "
            f"{q0 + i} has max|A-A^H|/max|A| = {ratios[f, i]:.3e} ({int(bad.sum())} of {bad.size} "
            f"(moment, parent) rows above {tol:.1e}); want: <= {tol:.1e}, distrib_la.roundoff_tol "
            "(GPU streams give <= 4e-16); why: the exact moments are Hermitian and the constructor "
            "reads M1's Hermitian part, so an anti-Hermitian input would be dropped unseen")


def _record_odd_moments(q0, M0, M1, M2, M3, receipt):
    """Record a q batch's band-truncation diagnostic ||m0||/||M1||, ||m2||/||M3||.

    One program and one host read per batch (it was one of each per parent:
    1062 synchronous reads per SC map at Ni 20^3).
    """
    ratios = np.asarray(_odd_moment_ratios(M0, M1, M2, M3), dtype=np.float64)
    rows = [dict(q_parent=int(q0 + i), m0_over_M1_fro=float(r[0]), m2_over_M3_fro=float(r[1]))
            for i, r in enumerate(ratios)]
    receipt.setdefault("odd_moments", []).extend(rows)


def _bank_context(wfns, meta, sym, bank_io, mesh_xy, *, census=None):
    """Authenticate A/B's existing scratch transaction and physical state."""
    from file_io.tangential_store import (charge_representation,
                                           validate_tangential_bank)

    # The measured time-reversal verdict selects the orientation (callers
    # read sym.trs_allowed); only the operator representation refuses here.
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


#: Bytes per digest chunk.  Each chunk is read and hashed by one process (round
#: robin), so a production resource (the Fe 20^3 V wedge, 54.6 GB) costs size / P
#: of reading per rank, not one rank reading all of it (~90 s at P64).
DIGEST_CHUNK_BYTES = 256 << 20


def _chunk_digests(path, size, rank, world):
    """This process's rows of the per-chunk SHA256 table (other rows zero)."""
    from file_io.commit_state import file_chunk_digests

    return file_chunk_digests(
        path, size, rank, world, chunk_bytes=DIGEST_CHUNK_BYTES,
    )


def resource_digest(path):
    """Content digest of one immutable resource, the same string on every rank.

    SHA256 of the file's per-chunk SHA256s (:data:`DIGEST_CHUNK_BYTES`, read
    round robin by the processes) and its size, so the value does not depend
    on the process count.  The producer stamps a resource with this and every
    consumer checks it with the same call, so the two cannot drift.  Rank 0
    decides whether this file generation was already hashed (a hard link of an
    SC map's re-staged V is not read again) and broadcasts the decision and
    the size, so every rank takes the same branch and leaves with the same
    string, which keeps a refusal from being rank-conditional (INVARIANTS 21).
    """
    from common.collectives import all_gather_processes, rank0_read

    path = Path(path)

    def _stat_head():
        stat = path.stat()
        generation = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)
        return [int(stat.st_size), _HASH_BY_GENERATION.get(generation)]

    size, cached_hex = rank0_read(
        path, stage="response_bank.resource_digest_stat", read=_stat_head,
    )
    if cached_hex is not None:
        return str(cached_hex)
    size = int(size)
    size_bytes = size.to_bytes(8, "little")
    rows = _chunk_digests(str(path), size, int(jax.process_index()), int(jax.process_count()))
    rows = np.asarray(all_gather_processes(rows), dtype=np.uint8).max(axis=0)
    hexdigest = hashlib.sha256(rows.tobytes() + size_bytes).hexdigest()
    if jax.process_index() == 0:
        stat = path.stat()
        _HASH_BY_GENERATION[(stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns)] = hexdigest
    return hexdigest


_HASH_BY_GENERATION: dict = {}


def authenticate_coulomb(bank_io, qids):
    """Authenticate the Coulomb resource against its fixed identity.

    A file resource (the photon V) by its content hash; the scalar on-device
    operator (``path`` None) by its live token and device digest.
    """
    resource = bank_io["coulomb"]
    if resource["basis"] not in ("canonical", "photon") or not np.array_equal(
            resource["q_irr_full_idx"], qids):
        raise ValueError("GATE response_coulomb_identity: wrong basis/q order")
    if resource.get("resident"):
        # The photon V a write_restart_tensors = false run holds in process.
        from .v_q_bispinor import bispinor_v_source
        held = bispinor_v_source(resource["path"])
        if isinstance(held, str) or held.digest() != resource["sha256"]:
            raise ValueError("GATE response_coulomb_identity: the resident photon V is not "
                             "held or its content differs")
    elif resource.get("path") is None:
        values = _COULOMB_OPERATORS.get(resource.get("operator"))
        if values is None or operator_digest(values, None) != resource["sha256"]:
            raise ValueError("GATE response_coulomb_identity: the bare V operator is not "
                             "held or its values differ")
    elif resource_digest(resource["path"]) != resource["sha256"]:
        raise ValueError("GATE response_coulomb_identity: content hash differs")


#: The one bare-V operator of this process, by token.  The strong reference
#: keeps the token (an object id) unique for the operator's lifetime, which is
#: the run's: every SC map screens with the same V_q.
_COULOMB_OPERATORS: dict = {}
_OPERATOR_DIGESTS: dict = {}


def _operator_token(values):
    """Process-local identity of the bare V operator, stable across SC maps.

    :func:`_coulomb_batch` keys its held Coulomb roots on it, so a map that
    names the same V again reuses the first map's roots.
    """
    token = f"V@{id(values):x}"
    if _COULOMB_OPERATORS.get(token) is not values:
        _COULOMB_OPERATORS.clear()
        _OPERATOR_DIGESTS.clear()
        _COULOMB_OPERATORS[token] = values
    return token


@lru_cache(maxsize=4)
def _operator_digest_program(mesh_xy, shape):
    """Two nonlinear uint64 word sums, indexed globally and reduced exactly."""
    from jax import shard_map
    from runtime.padding import padded_axis
    nq, n, m = shape
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    flat = None
    if n % px or m % py:
        # Logical SC carries may be odd-width and are already replicated.
        # Each rank reads a disjoint flat tile, with a local zero tail; no
        # replicated padded copy is formed and nothing is gathered here.
        flat = padded_axis(int(np.prod(shape)), mesh_xy, name="operator digest carrier",
                           spec=P(("x", "y")), axis=0)

    def mix(word):
        # SplitMix64's public-domain avalanche (S. Vigna, 2015):
        # https://prng.di.unimi.it/splitmix64.c
        word = (word ^ (word >> 30))*jnp.uint64(0xbf58476d1ce4e5b9)
        word = (word ^ (word >> 27))*jnp.uint64(0x94d049bb133111eb)
        return word ^ (word >> 31)

    def local(v):
        if flat is not None:
            width = flat.carrier//(px*py)
            rank = jax.lax.axis_index("x")*py + jax.lax.axis_index("y")
            index = rank*width + jnp.arange(width, dtype=jnp.int64)
            v = jnp.take(v.reshape(-1), index, mode="fill", fill_value=0)
            g = 2*index.astype(jnp.uint64)
        else:
            r0 = jax.lax.axis_index("x") * (n // px)
            c0 = jax.lax.axis_index("y") * (m // py)
            q = jnp.arange(v.shape[0], dtype=jnp.uint64)[:, None, None]
            r = (r0 + jnp.arange(v.shape[1])).astype(jnp.uint64)[None, :, None]
            c = (c0 + jnp.arange(v.shape[2])).astype(jnp.uint64)[None, None, :]
            g = 2 * ((q * jnp.uint64(n) + r) * jnp.uint64(m) + c)
        bits = jax.lax.bitcast_convert_type(jnp.stack([v.real, v.imag], -1), jnp.uint64)
        positions = g[..., None]+jnp.arange(2, dtype=jnp.uint64)
        words = bits ^ mix(positions+jnp.uint64(0x9e3779b97f4a7c15))
        valid = positions < 2*int(np.prod(shape))
        first = jnp.sum(jnp.where(valid, mix(words), 0), dtype=jnp.uint64)
        second = jnp.sum(jnp.where(valid, mix(words+jnp.uint64(0xd1b54a32d192ed03)), 0),
                         dtype=jnp.uint64)
        return jax.lax.psum(jnp.stack([first, second]), ("x", "y"))  # exact-reduce: uint64 modular sum
    return jax.jit(shard_map(local, mesh=mesh_xy,
        in_specs=P() if flat is not None else P(None, "x", "y"),
        out_specs=P(), check_vma=False))


def operator_digest(values, mesh_xy, *, cache=True):
    """A device digest of an operator ``[nq, n, m]``, the same at every P.

    Face-divisible operators use their distributed faces. A logical ragged
    SC carry must already be replicated; disjoint all-P flat tiles hash it
    without gathering or forming a padded matrix. Supports resident
    ``jax.Array`` as well as non-resident :class:`gw.v_source.VSource`
    (``QHostSpill``, ``QDiskSpill``, ``DiskVStaticSource``) via bit-identical
    1-q streaming. Kept per operator object (the bare V is one object for the
    run). Set ``cache=False`` for temporary operators whose storage must be
    released after hashing."""
    hit = _OPERATOR_DIGESTS.get(id(values)) if cache else None
    if hit is not None and hit[0] is values:
        return hit[1]
    temp_sliced = None
    if not isinstance(values, (np.ndarray, jax.Array)):
        from gw.v_source import VSource, is_v_source
        v_src = None
        if is_v_source(values) or q_store.is_q_store(values):
            v_src = VSource.of(values, mesh_xy=mesh_xy)
        else:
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
                    _OPERATOR_DIGESTS[id(values)] = (values, digest)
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
        _OPERATOR_DIGESTS[id(values)] = (values, digest)
    return digest


#: Whole n x n matrices a rank holds when it owns one parent of the dense
#: Dyson algebra: the operand rows (H, chi, dchi, Wc, dWc/ds) and the kernel's
#: working set (products, the LU factor and its inverse, W).
_WHOLE_PARENT_MATRICES = 13


def dense_layout(meta, config, mesh_xy, n):
    """The bank's dense algebra layout: 'local' when whole parents fit the shared
    ledger beside its live stages, else 'distributed' (``whole_parent_execution``).
    Every rank decides from the shapes and the shared ledger."""
    del config
    from .tangential_execution import whole_parent_execution
    whole = _WHOLE_PARENT_MATRICES * 16 * int(n) * int(n)
    execution, _, _ = whole_parent_execution(
        lambda e: (0, whole if e == "local" else -(-whole // int(mesh_xy.size))),
        ledger=meta.tangential_capacity, whole=int(n))
    return "local" if execution == "local" else "distributed"


def _reserve(meta, stage, resident, workspace=0, runs_in=None, book=True):
    """Reserve an actual-batch footprint in the shared ledger, priced in the
    section that allocates it (``runs_in``; ``book`` False: a live set later phases' rooms
    hold, no stage's own price). High-frequency ``book=False`` reservations reuse
    a per-stage slot when not nested to keep ``ledger.entries`` compact on large-Q runs."""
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


@lru_cache(maxsize=32)
def response_dense_workspace(mesh_xy, n, batch, layout, *, with_eigh, eigh_plan=None):
    """Query the providers of the actual bank programs, before allocation.

    Coulomb-root admission compiles checked_program.lower: its whole-chain
    EIGH runs on the complete mesh, including when the reconstruction GEMMs
    use local batches. Price that solver, not a local EIGH stack that the
    admitted executable does not run. When ``eigh_plan`` is supplied (e.g.,
    a distributed plan resolved to ``one_device`` by room), price that plan's
    workspace directly without bootstrapping an unused distributed context.
    """
    from distrib_la import plan, workspace_bytes_per_rank
    is_local = (layout == "local")
    route = "batch_reshard" if is_local else "auto"
    policy = plan("eigh", mesh_xy, n=n,
        backend="off" if is_local else "distributed",
        batched_route=route)
    gemm = workspace_bytes_per_rank(policy,"gemm",((batch,n,n),(batch,n,n)),np.complex128)
    if with_eigh:
        eig_policy = (eigh_plan if eigh_plan is not None else
                      plan("eigh", mesh_xy, n=n, backend="distributed", batched_route="auto")
                      if is_local else policy)
        eig = workspace_bytes_per_rank(eig_policy,"eigh",((batch,n,n),),np.complex128,checked=True)
    else:
        eig = 0
    return dict(gemm=gemm,eigh=eig,total=gemm+eig,scope="actual-shape ISERV query; GEMM persistent plus concurrent eigh scratch")


def _compiled(
    kernel,
    args,
    *,
    ahead=False,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
):
    """``kernel.lower(*args).compile()`` once per kernel and argument signature, per process.

    AOT lowering bypasses jit's executable cache, so an admission repeated at
    every sample of every SC map would recompile an unchanged program.  The
    kernels are module-cached builders, so their identity is stable; the
    caller still admits the executable's memory on every call.  An abstract
    leaf keys by its shape, dtype and sharding, as the array it stands for.
    The compile runs on a helper thread (``jax_compile_cache.compile_ahead``):
    ``ahead=True`` returns at once, from abstract ``args`` at the point the
    shapes become known, and the later call with the live arrays finds the
    executable or waits for it.
    """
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
        kernel = kernel.resolve(*args)          # the variant its decision names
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
        """``runtime_bytes``: what the executable draws at run time outside its
        buffer assignment (mathdx mode 11's split arm), admitted with it."""
        meta.tangential_capacity.at_phase()
        # Freeze the actual batch's program and LU together. Finish must use
        # this same checked program after donation, not a post-execution room.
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
            # The price over what is live at the dispatch's entry: the program's temporaries +
            # outputs - donated aliases (+ cuFFT plans), what it draws outside its buffers
            # (``runtime_bytes``), a dense stage's provider workspace, and the cuSOLVERMp Dyson
            # LU's native size query at the getrs cap posted for this dispatch (the room the
            # ledger leaves; the query sizes the chunk the solve then takes).
            new = compiled_new_bytes(executable) + int(runtime_bytes)
            lu = None
            if stream:
                # The caller reserves the sole carry; the ledger admits the Green/FFT workspace.
                _, row = _reserve(meta, stage + "_temporaries", 0,
                                  memory.temp_size_in_bytes + int(runtime_bytes),
                                  runs_in="bank.dispatch." + stage, book=False)
            else:
                layout = getattr(kernel, "dense_layout", None) or dense_layout(
                    meta, config, mesh_xy, args[0].shape[-1])
                native = response_dense_workspace(mesh_xy, args[0].shape[-1], args[0].shape[0], layout,
                    with_eigh=(stage == "coulomb_sqrt" and not isinstance(kernel, _LocalCoulombProgram)),
                    eigh_plan=getattr(kernel, "eigh_plan", None))
                receipt.setdefault("native_queries",[]).append(dict(stage=stage,**native))
                new += native["total"]
                lu = getattr(kernel, "lu", None)
                lu = lu if lu is not None and lu.backend == "cusolvermp" else None
                if lu is not None:
                    from distrib_la import lu_workspace_query
                    ledger, n_lu = meta.tangential_capacity, int(args[0].shape[-1])
                    # at_phase already counted every materialized argument;
                    # compiled_new_bytes is the additional XLA/dense work.
                    room = max(0, ledger.room_bytes_per_rank(ledger.live_stages) - new)
                    try:
                        # getrf, its pivots and one block column (cap 0: the native's narrowest
                        # chunk) sit beside the chunks: the cap is what the room leaves past them.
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
                # A checked program's executable returns its status too (checked_program).
                if hasattr(kernel, "finish"):
                    result = kernel.finish(args, result)
            finally:
                if lu is not None:
                    lu.chunk_room(n_lu, n_lu, None)
            receipt["seconds"][stage+"_dispatch"] = receipt["seconds"].get(stage+"_dispatch", 0.) + time.monotonic()-started
        return result
    return execute


def _quantize_room(room):
    """Quantize multi-GiB room budgets via :func:`lxkit.memory.bucket`; keep ``None`` and ``RoomExhausted`` intact."""
    if room is None:
        return None
    from distrib_la import RoomExhausted
    if isinstance(room, RoomExhausted):
        return room
    from lxkit import memory
    return memory.bucket(room)


class _LocalCoulombProgram:
    """Single-exchange local batch_reshard Coulomb root program with lazy distributed retry.

    Under ``linalg=local``, executes rank-local ``eigh_local`` + local GEMMs in
    one face->batch->face exchange (zero cuSOLVERMp context, zero 24k NCCL calls)
    with a backward-stability residual check. Falls back lazily to the checked
    whole-mesh distributed program only if a local solve ever fails its check.
    """

    def __init__(self, local_jit, fallback_builder, layout):
        self._local = local_jit
        self._fallback_builder = fallback_builder
        self._fallback = None
        self.dense_layout = layout
        self.lower = local_jit.lower

    def finish(self, args, result):
        out, failed = result
        if not bool(jax.device_get(failed)):
            return out
        del out
        if self._fallback is None:
            self._fallback = self._fallback_builder()
        return self._fallback(*args)

    def __call__(self, *args):
        return self.finish(args, self._local(*args))


@lru_cache(maxsize=8)
def _build_local_coulomb_cached(mesh_xy, n_packed: int, n_logical: int, dense_layout_name: str):
    """Cached local-batch H=V^(1/2) program, independent of transient room buckets.

    Keying without ``room`` guarantees that ``compile_coulomb_roots_ahead`` and
    ``_coulomb_roots`` share the exact same ``_LocalCoulombProgram`` executable
    even when intermediate allocations shift free device memory between them.
    """
    from distrib_la import checked_local_eigh
    from jax import shard_map

    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    rep = NamedSharding(mesh_xy, P())
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    world = px * py
    m_loc, n_loc = n_packed // px, n_packed // py
    tol = float(n_logical * np.finfo(np.float64).eps)
    check_tol = max(1.0e-7, 1.0e3 * float(n_packed) * float(np.finfo(np.float64).eps))

    @partial(jax.jit, in_shardings=(face,),
             out_shardings=((face, face, rep, rep), rep))
    def _local_sqrt_v(value):
        nb = int(value.shape[0])
        pad = (-nb) % world
        v_pad = jnp.pad(value, ((0, pad), (0, 0), (0, 0))) if pad else value
        local_b = (nb + pad) // world

        def _body(t):
            if world > 1:
                u = jax.lax.all_to_all(
                    t.reshape(world, local_b, m_loc, n_loc),
                    ("x", "y"), split_axis=0, concat_axis=0, tiled=False)
                v_loc = u.reshape(px, py, local_b, m_loc, n_loc).transpose(
                    2, 0, 3, 1, 4).reshape(local_b, n_packed, n_packed)
            else:
                v_loc = t
            r = jax.lax.axis_index("x") * py + jax.lax.axis_index("y")
            real = (r * local_b + jnp.arange(local_b)) < nb
            v_loc = jnp.where(real[:, None, None], v_loc, 0.0)
            # Direct batched checked_local_eigh on (local_b, n, n): deflates exact-zero
            # pad rows and synthetic batch slots, and retries failed GPU slices by Jacobi.
            lam, vec = checked_local_eigh(v_loc)
            scale = jnp.max(jnp.abs(lam), axis=-1, keepdims=True)
            supported = lam > tol * scale
            root = jnp.sqrt(jnp.where(supported, lam, 0.0))
            inv = jnp.where(supported, 1.0 / jnp.where(supported, root, 1.0), 0.0)
            vh = jnp.conj(jnp.swapaxes(vec, -1, -2))
            h_loc = (vec * root[:, None, :]) @ vh
            hi_loc = (vec * inv[:, None, :]) @ vh
            recon = (vec * lam[:, None, :]) @ vh
            v_norm = jnp.linalg.norm(v_loc, axis=(-2, -1))
            err = jnp.linalg.norm(v_loc - recon, axis=(-2, -1)) / jnp.maximum(
                v_norm, jnp.finfo(np.float64).tiny)
            finite = (jnp.all(jnp.isfinite(lam), axis=-1)
                      & jnp.all(jnp.isfinite(h_loc), axis=(-2, -1))
                      & jnp.all(jnp.isfinite(hi_loc), axis=(-2, -1)))
            fail_loc = (~finite) | ((v_norm > 0.0) & (err > check_tol))
            neg_loc = jnp.any(lam < -tol * scale, axis=-1)
            rank_loc = jnp.sum(supported, axis=-1, dtype=jnp.int64)
            neg_any = jnp.any(jnp.where(real, neg_loc, False))
            fail_any = jnp.any(jnp.where(real, fail_loc, False))
            if world > 1:
                # Fuse both (h, hi) face exchanges into one all_to_all and both
                # boolean status sums into one psum to cut HLO & collective count.
                pair = jnp.stack((h_loc, hi_loc), axis=1).reshape(
                    local_b, 2, px, m_loc, py, n_loc
                ).transpose(2, 4, 0, 1, 3, 5).reshape(world, local_b, 2, m_loc, n_loc)
                pair_f = jax.lax.all_to_all(
                    pair, ("x", "y"), split_axis=0, concat_axis=0, tiled=False
                ).reshape(nb + pad, 2, m_loc, n_loc)[:nb]
                h_f, hi_f = pair_f[:, 0], pair_f[:, 1]
                flags_g = jax.lax.psum(
                    jnp.stack((neg_any, fail_any)).astype(jnp.int32), ("x", "y")
                ) > 0  # exact-reduce: int32 boolean count
                neg_g, fail_g = flags_g[0], flags_g[1]
                ranks_g = jax.lax.all_gather(rank_loc, ("x", "y"), axis=0, tiled=True)[:nb]
            else:
                h_f, hi_f = h_loc[:nb], hi_loc[:nb]
                neg_g, fail_g = neg_any, fail_any
                ranks_g = rank_loc[:nb]
            return (h_f, hi_f, neg_g, ranks_g), fail_g

        return shard_map(
            _body, mesh=mesh_xy,
            in_specs=P(None, "x", "y"),
            out_specs=((P(None, "x", "y"), P(None, "x", "y"), P(), P()), P()),
            check_vma=False)(v_pad)

    return _LocalCoulombProgram(
        _local_sqrt_v,
        lambda: _coulomb_algebra(mesh_xy, n_packed, n_logical, "distributed"),
        dense_layout_name,
    )


def _coulomb_algebra(mesh_xy, n_packed, n_logical, layout="auto", room=None, nb=None):
    """One cached service plan for H=V^(1/2) and its supported inverse."""
    eff_nb = int(mesh_xy.size) if nb is None else max(1, int(nb))
    # Always resolve dynamic collective memory room OUTSIDE @lru_cache so:
    # (1) a stale HBM probe is never frozen under key (..., None, ...),
    # (2) an all-rank collective never executes conditionally on LRU hit/miss, and
    # (3) plan("eigh", backend="auto", budget_bytes=room) never gets budget_bytes=None.
    if room is None:
        from common.gpu_utils import shared_device_room
        room = shared_device_room("tangential bank Coulomb root eigh")
    return _coulomb_algebra_cached(
        mesh_xy, int(n_packed), int(n_logical), str(layout), _quantize_room(room), eff_nb)


@lru_cache(maxsize=8)
def _coulomb_algebra_cached(mesh_xy, n_packed, n_logical, layout, room=None, nb=None):
    """Cached builder for H=V^(1/2) and V^(-1/2), keyed on bucketed room and parent count."""
    import dataclasses
    from distrib_la import (ONE_DEVICE, ROUTE_BATCH_RESHARD, Plan, RoomExhausted,
                            analytic_op_bytes, checked_program, cuda_lhs_compiler_options,
                            decide_route, eigh_stack_proposal, matmul, mesh_platform, plan,
                            room_or_exhausted)
    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    rep = NamedSharding(mesh_xy, P())
    lhs_opts = cuda_lhs_compiler_options(mesh_xy)

    def _build_checked(eigh_plan, gemm_backend, gemm_route="auto"):
        # The checked eigh returns its status: no host callback.
        @partial(checked_program, mesh=mesh_xy, out_shardings=(face, face, rep, rep),
                 in_shardings=(face,), compiler_options=lhs_opts)
        def sqrt_v(value):
            tolerance = n_logical * np.finfo(np.float64).eps
            lam, vectors = eigh_plan.batched(value, cut=tolerance)     # checked on the supported columns
            scale = jnp.max(jnp.abs(lam), axis=-1, keepdims=True)
            supported = lam > tolerance * scale
            root = jnp.sqrt(jnp.where(supported, lam, 0.0))
            h = matmul(vectors * root[:, None, :], vectors, transb="C",
                       mesh=mesh_xy, backend=gemm_backend, batched_route=gemm_route)
            inverse = jnp.where(supported, 1.0 / jnp.where(supported, root, 1.0), 0.0)
            hi = matmul(vectors * inverse[:, None, :], vectors, transb="C",
                        mesh=mesh_xy, backend=gemm_backend, batched_route=gemm_route)
            return h, hi, jnp.any(lam < -tolerance * scale), jnp.sum(supported, axis=-1)
        sqrt_v.dense_layout = "distributed" if gemm_backend == "distributed" else "local"
        return sqrt_v

    def _whole_mesh_eigh(req_backend):
        try:
            p = plan("eigh", mesh_xy, n=n_packed, backend=req_backend,
                     budget_bytes=0, price_only=True,
                     **({} if req_backend == "auto" else dict(batched_route="auto")))
        except (RuntimeError, ValueError):
            return None
        if p.capacity_refusal is not None or p.is_native or p.backend == ONE_DEVICE:
            return None
        return dataclasses.replace(p, budget_bytes=None, price_only=False)

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    world = px * py
    eff_nb = world if nb is None else max(1, int(nb))
    ws_coul = int(eigh_stack_proposal(mesh_xy, (eff_nb, n_packed, n_packed), np.complex128))
    single_ws_coul = int(analytic_op_bytes("eigh", n_packed, np.complex128))

    def _record(route: str, reason: str, r_bytes, ws_bytes=None):
        Plan.record_routing_decision(
            stage="bank.dispatch.coulomb_sqrt", op="coulomb_sqrt",
            shape=f"({eff_nb}, {n_packed}, {n_packed}) complex128",
            workspace_bytes=ws_coul if ws_bytes is None else int(ws_bytes),
            room_bytes=None if r_bytes is None else int(r_bytes),
            route=route, reason=reason, platform=mesh_platform(mesh_xy),
        )

    def _local_coulomb_kernel(rounds: int):
        if rounds <= 1 and ws_coul <= int(room):
            return _build_local_coulomb_cached(mesh_xy, n_packed, n_logical, "local")
        eig_loc = plan(
            "eigh", mesh_xy, backend="off", batched_route=ROUTE_BATCH_RESHARD,
            n=n_packed, budget_bytes=plan_room,
        )
        kernel_loc = _build_checked(eig_loc, "auto", gemm_route="auto")
        kernel_loc.eigh_plan = eig_loc
        return kernel_loc

    if room is None:
        raise ValueError(
            "GATE coulomb_algebra_room_unresolved: _coulomb_algebra_cached requires "
            "quantized room resolved by caller _coulomb_algebra() outside @lru_cache."
        )

    plan_room = (
        room if isinstance(room, RoomExhausted)
        else room_or_exhausted(
            room,
            stage="tangential bank Coulomb root eigh",
            priced_bytes=int(ws_coul),
            available_bytes=max(0, int(room)),
        )
    )

    if layout == "distributed":
        if world > 1:
            mesh_eig = _whole_mesh_eigh("auto")
            if mesh_eig is not None:
                _record("distributed-face", "explicit distributed layout", room)
                kernel = _build_checked(mesh_eig, "distributed", gemm_route="auto")
                kernel.eigh_plan = mesh_eig
                return kernel
        eig = plan("eigh", mesh_xy, backend="auto", n=n_packed, budget_bytes=plan_room)
        _record("distributed-face", f"distributed layout fallback ({eig.backend})", room)
        kernel = _build_checked(eig, "distributed", gemm_route="auto")
        kernel.eigh_plan = eig
        return kernel

    dec = decide_route(
        "eigh", nb=eff_nb, n=n_packed, dtype=np.complex128, mesh=mesh_xy,
        room=int(room), whole_mesh_available=(world > 1), record=False,
    )
    if dec.local_batch:
        _record("local-batch", dec.reason, room, dec.workspace_bytes)
        return _local_coulomb_kernel(dec.rounds)
    if single_ws_coul <= int(room) and world > 1:
        # 2-D speed crossover (or LORRAX_FORCE_DISTRIBUTED_LA) prefers whole-mesh eigh;
        # use true whole-mesh library when present, else fall back cleanly to local-batch.
        mesh_eig = _whole_mesh_eigh("auto")
        if mesh_eig is not None:
            _record("distributed-face", dec.reason, room, dec.workspace_bytes)
            kernel = _build_checked(mesh_eig, "distributed", gemm_route="auto")
            kernel.eigh_plan = mesh_eig
            return kernel
        _record("local-batch", f"{dec.reason} (no whole-mesh library; local-batch fallback)", room)
        return _local_coulomb_kernel(dec.rounds)
    _record("distributed-face", dec.reason, room, dec.workspace_bytes)
    eig = plan("eigh", mesh_xy, backend="auto", n=n_packed, budget_bytes=plan_room)
    kernel = _build_checked(eig, "distributed", gemm_route="auto")
    kernel.eigh_plan = eig
    return kernel


def _select_coulomb_program(proposed, values, *, mesh_xy, n_logical, layout, room=None):
    """Admit the complete root program before running a whole-parent route.

    A single eigensolve fitting does not imply that the stack's two root
    reconstructions and its native workspace fit. Keep the existing local
    route when its actual compiled program fits; otherwise price the same
    algebra through the existing distributed backend.
    """
    from dataclasses import replace
    from lxkit import memory
    from runtime.aot_memory import compiled_price

    programs = {}
    ranks, n, batch = int(mesh_xy.size), int(values.shape[-1]), int(values.shape[0])
    proposed_layout = getattr(proposed, "dense_layout", layout)

    def price(candidate):
        import distrib_la
        kernel = (proposed if candidate == proposed_layout else
                  _coulomb_algebra(mesh_xy, n, n_logical, candidate, room, nb=batch))
        programs[candidate] = kernel
        with distrib_la.pricing_only():
            executable = _compiled(kernel, (values,))
            eig_plan = getattr(kernel, "eigh_plan", None)
            uses_distributed_ctx = (
                not isinstance(kernel, _LocalCoulombProgram)
                and (eig_plan is None or (
                    eig_plan.backend not in ("native", "native2d", "one_device")
                    and getattr(eig_plan, "batched_route", None) != distrib_la.ROUTE_BATCH_RESHARD
                ))
            )
            native = response_dense_workspace(mesh_xy, n, batch, candidate,
                with_eigh=not isinstance(kernel, _LocalCoulombProgram),
                eigh_plan=eig_plan)
        source = f"compiled {candidate} Coulomb roots plus native workspace"
        priced = replace(compiled_price(compiled=executable, extra=native["total"],
                         ranks=ranks, face=True, source=source,
                         contexts=ranks > 1 and uses_distributed_ctx),
                         whole=n if candidate == "local" else 0)
        # Both checked programs include the whole-mesh eigensolver retry.
        # The shared policy charges its contexts only when the run budget
        # did not already withhold them for distributed linalg.
        return priced

    candidates = (proposed_layout,) if proposed_layout != "local" else ("local", "distributed")
    admit_room = memory.room() if room is None else max(0, int(room))
    chosen = memory.admit("Coulomb root program",
        [(candidate, lambda candidate=candidate: price(candidate)) for candidate in candidates],
        admit_room)
    return programs[chosen]


@lru_cache(maxsize=8)
def _coulomb_pack(basis, mesh_xy):
    def pack_coulomb(v):
        return basis.pack_operator(v, spec=P(None, "x", "y"))
    return jax.jit(pack_coulomb)


#: V^(1/2), V^(-1/2) and support ranks of the run's bare Coulomb operator, per
#: requested q span.  V is the same operator at every SC map (fixed ISDF basis
#: and q set), so the bank, moments and constructor of every map after the
#: first reuse the first map's roots instead of re-reading V and re-solving its
#: eigenproblems. Keyed by the resource's operator token, basis (including the
#: logical extent that fixes the numerical cut), span and mesh. Accepted roots
#: have the same face contract under either dense execution layout: backend
#: choice belongs to the program cache, not the accepted-value identity. A new
#: operator drops the old roots. Held bytes per rank: 32 N_mu_packed^2 per
#: held q row / P; the bank, moments and constructor rounds share (0, N_q)
#: (a round slices its rows, one transient round slice), so
#: 32 N_q N_mu_packed^2 / P in all.
_COULOMB_ROOTS: dict = {}


def _release_if_non_resident(item) -> None:
    """Release a non-resident ``VSource`` or writable ``QStore`` / spill (no-op on resident arrays)."""
    if item is None:
        return
    from .v_source import is_v_source
    if is_v_source(item):
        if not item.is_resident:
            item.release()
        return
    try:
        st = q_store.wrap_q_store(item)
    except TypeError:
        return
    if not st.is_resident and st.writable:
        st.release()


def release_coulomb_cache():
    """Release the bare-operator, root, and photon-V host holds after their last screening use.

    Ordinary callers keep their arrays; only the cache's references are
    removed. Staged ``VSource`` / ``QStore`` root spills (``QHostSpill`` /
    ``QDiskSpill``) owned by ``_COULOMB_ROOTS`` are released deterministically.
    """
    for roots in list(_COULOMB_ROOTS.values()):
        for item in roots[:2]:
            _release_if_non_resident(item)
    _COULOMB_ROOTS.clear()
    _COULOMB_OPERATORS.clear()
    _OPERATOR_DIGESTS.clear()
    _PHOTON_V_HOST.clear()


def _spill_coulomb_cache_gpu(*, keep_sqrt: bool = False) -> None:
    """Spill any live GPU ``jax.Array`` entries in ``_COULOMB_ROOTS`` to host RAM (0 recompute)."""
    from common import collectives as _coll_c
    from .v_source import is_v_source
    for k, entry in list(_COULOMB_ROOTS.items()):
        h_val, hi_val, ranks = entry
        changed = False
        if not keep_sqrt and h_val is not None and not is_v_source(h_val):
            try:
                h_st = q_store.wrap_q_store(h_val)
            except TypeError:
                h_st = None
            if h_st is not None and h_st.is_resident and not h_st.is_deleted():
                h_val = _coll_c.spill_to_host(h_st.raw, delete=True)
                changed = True
        if hi_val is not None and not is_v_source(hi_val):
            try:
                hi_st = q_store.wrap_q_store(hi_val)
            except TypeError:
                hi_st = None
            if hi_st is not None and hi_st.is_resident and not hi_st.is_deleted():
                hi_val = _coll_c.spill_to_host(hi_st.raw, delete=True)
                changed = True
        if changed:
            _COULOMB_ROOTS[k] = (h_val, hi_val, ranks)


def _predict_roots_staged(meta, config, bank_io, mesh_xy, q_span, *, wfns=None) -> bool:
    """Analytically predict whether Coulomb roots will be host/disk-staged (0 B GPU allocation)."""
    if "photon_v" in bank_io:
        return False
    from .v_source import VSource, is_v_source
    resource = bank_io["coulomb"]
    basis = meta.mu_basis
    token = resource.get("operator")
    if token is not None:
        key = (token, (int(q_span[0]), int(q_span[1])),
               basis.n_packed, basis.n_logical, basis, mesh_xy)
        held = _COULOMB_ROOTS.get(key)
        if held is not None and held[0] is not None and not held[0].is_deleted():
            return bool(is_v_source(held[0]) and not held[0].is_resident)
    if resource.get("path") is None and token in _COULOMB_OPERATORS:
        v_src = VSource.of(_COULOMB_OPERATORS[token])
        use_staged, _ = _should_stage_coulomb_roots(
            meta, config, bank_io, mesh_xy, q_span, v_src, wfns=wfns,
        )
        return bool(use_staged)
    return False


def _bucket_coulomb_eigh_room(
    stage: str,
    mesh_xy,
    *,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
):
    """Resolve bucketed eigh room (or ``RoomExhausted``) from a StagePlan snapshot."""
    from distrib_la import room_or_exhausted
    from lxkit import memory as _lx_mem

    if stage_plan is not None:
        budget = int(stage_plan.budget_bytes)
        room_q = int(stage_plan.bucketed_room_bytes)
    elif room_bytes is not None:
        from common.gpu_utils import device_budget_bytes
        budget = int(device_budget_bytes())
        room_q = int(_lx_mem.bucket(max(0, int(room_bytes))))
    else:
        sp = _stage_plan_mod.plan_stage_memory(
            stage, mesh_xy=mesh_xy, host_budget_override=0,
        )
        budget = int(sp.budget_bytes)
        room_q = int(sp.bucketed_room_bytes)
    return room_or_exhausted(
        room_q, stage=stage, priced_bytes=max(0, budget - room_q), available_bytes=budget,
    )


@lru_cache(maxsize=32)
def _coulomb_recon_1q_program(
    mesh_xy, n_packed: int, n_logical: int, *, power: str, donate_vectors: bool = False,
    batch_width: int = 1,
):
    """Reconstruct ``H = V^(1/2)`` or ``H_pinv = V^(-1/2)`` from ``(vectors, lam)``."""
    from distrib_la import cuda_lhs_jit, panel_matmul

    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    tile_bytes = 16 * max((n_packed // px) * (n_packed // py), n_packed // px + n_packed // py)
    panel_cap = max(1, min(max(1, int(batch_width)) * int(tile_bytes), 256 << 20))
    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    rep = NamedSharding(mesh_xy, P())
    tol = float(int(n_logical) * np.finfo(np.float64).eps)
    donate = (0,) if donate_vectors else ()

    if power == "sqrt":
        @cuda_lhs_jit(mesh_xy, donate_argnums=donate, out_shardings=(face, rep, rep, rep))
        def _recon_sqrt(vectors, lam):
            scale = jnp.max(jnp.abs(lam), axis=-1, keepdims=True)
            supported = lam > tol * scale
            root = jnp.sqrt(jnp.where(supported, lam, 0.0))
            scaled = vectors * root[:, None, :]
            h = panel_matmul(scaled, vectors, mesh=mesh_xy, panel_bytes=panel_cap, transb="C")
            fin = (
                jnp.all(jnp.isfinite(lam))
                & jnp.all(jnp.isfinite(vectors))
                & jnp.all(jnp.isfinite(h))
            )
            return h, jnp.any(lam < -tol * scale), jnp.sum(supported, axis=-1), fin

        return _recon_sqrt

    if power == "inv_sqrt_checked":
        @cuda_lhs_jit(mesh_xy, donate_argnums=donate, out_shardings=(face, rep, rep, rep))
        def _recon_inv_checked(vectors, lam):
            scale = jnp.max(jnp.abs(lam), axis=-1, keepdims=True)
            supported = lam > tol * scale
            root = jnp.sqrt(jnp.where(supported, lam, 0.0))
            inv = jnp.where(supported, 1.0 / jnp.where(supported, root, 1.0), 0.0)
            scaled = vectors * inv[:, None, :]
            hi = panel_matmul(scaled, vectors, mesh=mesh_xy, panel_bytes=panel_cap, transb="C")
            fin = (
                jnp.all(jnp.isfinite(lam))
                & jnp.all(jnp.isfinite(vectors))
                & jnp.all(jnp.isfinite(hi))
            )
            return hi, jnp.any(lam < -tol * scale), jnp.sum(supported, axis=-1), fin

        return _recon_inv_checked

    @cuda_lhs_jit(mesh_xy, donate_argnums=donate, out_shardings=(face, rep))
    def _recon_inv(vectors, lam):
        scale = jnp.max(jnp.abs(lam), axis=-1, keepdims=True)
        supported = lam > tol * scale
        root = jnp.sqrt(jnp.where(supported, lam, 0.0))
        inv = jnp.where(supported, 1.0 / jnp.where(supported, root, 1.0), 0.0)
        scaled = vectors * inv[:, None, :]
        hi = panel_matmul(scaled, vectors, mesh=mesh_xy, panel_bytes=panel_cap, transb="C")
        fin = jnp.all(jnp.isfinite(lam)) & jnp.all(jnp.isfinite(hi))
        return hi, fin

    return _recon_inv


def _should_stage_coulomb_roots(meta, config, bank_io, mesh_xy, q_span, v_src, *, wfns=None):
    """Decide whether to compute/cache ``(H, H_pinv)`` 1-q into ``QHostSpill`` / ``QDiskSpill``.

    Returns ``(use_staged: bool, force_disk: bool | None)``.
    Preserves the Tier-1 resident fast path untouched when ``V_q`` is resident
    and the shared tangential Coulomb-root resident peak
    (``F + QM + 4*M + lu_ws + ctx``) fits within ``0.90 * budget``.
    """
    force_opt = bank_io.get("_force_staged_roots") if isinstance(bank_io, dict) else None
    if force_opt is False:
        return False, None
    if force_opt == "disk":
        return True, True
    if force_opt in (True, "host"):
        return True, False
    if not v_src.is_resident:
        return True, None
    plan = bank_io.get("host_staging_plan") if isinstance(bank_io, dict) else None
    if plan is not None and getattr(plan, "mode", None) == "host_staged":
        return True, None
    from distrib_la import mesh_platform
    plat = str(mesh_platform(mesh_xy)).upper()
    if plat == "CPU":
        return False, None
    from common.gpu_utils import device_budget_bytes
    from lxkit import memory as _lx_mem
    from .screening import (
        psi_face_bytes_per_rank,
        tangential_coulomb_roots_resident_peak,
    )
    from .w_dyson import dyson_lu_workspace, dyson_room
    nq = max(1, int(q_span[1]) - int(q_span[0]))
    n_packed = int(meta.mu_basis.n_packed)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    ranks = max(1, px * py)
    f_bytes = psi_face_bytes_per_rank(
        wfns if wfns is not None else (bank_io.get("wfns") if isinstance(bank_io, dict) else None),
        mesh_xy,
    )
    budget = float(device_budget_bytes())
    ctx_b = float(_lx_mem.contexts().at(ranks)) if ranks > 1 else 0.0
    lu_ws = 0.0
    if ranks > 1 and plat in ("CUDA", "ROCM") and budget > 0.0:
        try:
            rm = dyson_room(
                n_packed, nq, ranks, budget, ctx_b,
                allocator_room=max(0.0, budget - f_bytes),
                q_chunk=1, host_staged_tier=2,
            )
            lu_ws = float(dyson_lu_workspace(n_packed, px, py, platform=plat, room=rm).at(ranks))
        except (ValueError, RuntimeError):
            lu_ws = 0.0
    _, _, root_peak = tangential_coulomb_roots_resident_peak(
        n_mu=n_packed, n_q=nq, ranks=ranks, F_bytes=f_bytes,
        lu_ws_bytes=lu_ws, contexts_bytes=ctx_b, budget_bytes=budget,
    )
    if budget > 0.0 and root_peak > 0.90 * budget:
        return True, None
    return False, None


def _coulomb_roots_staged_1q(
    meta, basis, resource, layout, mesh_xy, q_span, *,
    wfns=None, bank_io=None, force_disk=None, need_sqrt: bool = True, need_inv: bool = True,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
):
    """Build ``(H, H_pinv)`` via room-sized ``B_q = k * P`` batched (or 1-q) ``eigh`` via ``staged_q_sweep`` + ``QStore``.

    Uses ``ROUTE_BATCH_RESHARD`` rank-local parallel ``syevd`` batches whenever
    ``B_q = k * P >= P`` matrices fit inside device room (eliminating per-q
    cuSOLVERMp NCCL overhead on large-Q grids), falling back cleanly to donated
    1-q ``eigh`` when a single matrix is huge or ``nq < P``.  When
    ``need_sqrt=False`` (or ``need_inv=False``), skips allocating, computing,
    and spilling the unneeded root (2x less work and 2x less spill).
    """
    from common import collectives
    from common.gpu_utils import device_budget_bytes
    from common.q_sweep import staged_q_sweep
    import distrib_la as _dla
    from distrib_la import checked_local_eigh, mesh_platform, plan as linalg_plan, workspace_bytes_per_rank
    from .screening import psi_face_bytes_per_rank
    from .v_source import VSource
    from .w_dyson import staged_batch_q_width

    v_obj = _COULOMB_OPERATORS[resource["operator"]]
    v_src = VSource.of(v_obj)
    q0, q1 = int(q_span[0]), int(q_span[1])
    nq = q1 - q0
    n_packed, n_logical = int(basis.n_packed), int(basis.n_logical)
    if not need_sqrt and not need_inv:
        return None, None, [n_logical] * nq
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    ranks = max(1, px * py)
    face = NamedSharding(mesh_xy, P(None, "x", "y"))
    face_bytes = 16 * n_packed * n_packed // ranks
    qm_bytes = nq * face_bytes

    platform = str(mesh_platform(mesh_xy)).upper()
    is_cpu = platform == "CPU"
    if is_cpu or force_disk is not None:
        host_cap = None
    elif stage_plan is not None and stage_plan.host_budget_bytes > 0:
        host_cap = float(stage_plan.host_budget_bytes) * (0.50 / 0.90)
    else:
        _sp_host = _stage_plan_mod.plan_stage_memory(
            "response_bank.coulomb_roots_host",
            mesh_xy=None,
            entry_room_override=0,
        )
        host_cap = float(_sp_host.host_budget_bytes) * (0.50 / 0.90)
    spill_mult = float(int(bool(need_sqrt)) + int(bool(need_inv)))
    use_disk = collectives.should_use_disk_q_spill(
        qm_bytes=spill_mult * float(qm_bytes),
        host_budget_bytes=host_cap,
        live_host_bytes=0.0,
        is_cpu=is_cpu,
        force=force_disk,
    )
    out_tier: _stage_plan_mod.Tier = "disk" if use_disk else "host"
    scratch_dir = bank_io.get("root") if isinstance(bank_io, dict) else None
    h_store = (
        q_store.allocate_q_store(
            (nq, n_packed, n_packed), np.complex128, face,
            tier=out_tier, scratch_dir=scratch_dir, tag="coulomb_h", preallocate=True,
        )
        if need_sqrt else None
    )
    hi_store = (
        q_store.allocate_q_store(
            (nq, n_packed, n_packed), np.complex128, face,
            tier=out_tier, scratch_dir=scratch_dir, tag="coulomb_hi", preallocate=True,
        )
        if need_inv else None
    )

    try:
        eigh_room = _bucket_coulomb_eigh_room(
            "tangential 1-q Coulomb root eigh",
            mesh_xy,
            stage_plan=stage_plan,
            room_bytes=room_bytes,
        )
        eigh_plan = linalg_plan(
            "eigh", mesh_xy, backend="auto", n=n_packed,
            budget_bytes=eigh_room,
        )
        eff_wfns = wfns if wfns is not None else (bank_io.get("wfns") if isinstance(bank_io, dict) else None)
        f_bytes = psi_face_bytes_per_rank(eff_wfns, mesh_xy)
        try:
            dev_budget = (
                float(stage_plan.budget_bytes)
                if (stage_plan is not None and stage_plan.budget_bytes > 0)
                else float(device_budget_bytes())
            )
            avail_room = max(0.0, dev_budget - float(f_bytes))
        except Exception:
            avail_room = 0.0
        from lxkit import memory as _lx_mem_bq
        b_q = (
            staged_batch_q_width(
                nq, n_packed, ranks, avail_room, matrices_per_q=5.0, max_mult=16,
            )
            if (
                isinstance(eigh_plan, _dla.Plan)
                and not (_lx_mem_bq.force_distributed_la() and ranks > 1)
                and (n_packed % px == 0)
                and (n_packed % py == 0)
            )
            else 1
        )
        try:
            eigh_ws_est = (
                int(workspace_bytes_per_rank(
                    eigh_plan, "eigh", ((1, n_packed, n_packed),), np.complex128, checked=True,
                ))
                if b_q == 1 else int(2 * ranks * face_bytes)
            )
        except Exception:
            eigh_ws_est = 0
        tol = float(n_logical * np.finfo(np.float64).eps)
        recon_sqrt = (
            _coulomb_recon_1q_program(
                mesh_xy, n_packed, n_logical, power="sqrt", donate_vectors=(not need_inv),
                batch_width=b_q,
            )
            if need_sqrt else None
        )
        recon_inv = (
            _coulomb_recon_1q_program(
                mesh_xy, n_packed, n_logical,
                power=("inv_sqrt" if need_sqrt else "inv_sqrt_checked"),
                donate_vectors=True,
                batch_width=b_q,
            )
            if need_inv else None
        )
        force_vac = bank_io.get("_force_vacate_coulomb") if isinstance(bank_io, dict) else None
        need_keep_mask = basis.n_packed > basis.n_canonical
        if need_keep_mask:
            from common.collectives import device_put_process_local_cached
            mx = device_put_process_local_cached(
                basis.packed_roundtrip_keep_mask(px), NamedSharding(mesh_xy, P("x")),
            )
            my = device_put_process_local_cached(
                basis.packed_roundtrip_keep_mask(py), NamedSharding(mesh_xy, P("y")),
            )
            q0_zero = device_put_process_local_cached(np.int32(0), NamedSharding(mesh_xy, P()))

        # distrib_la result-check failures raise ValueError("GATE distrib_la_result_check: ...");
        # also honor any custom distrib_la.LinalgFailed exception subclass if installed (e.g. unit tests).
        _linalg_failed = getattr(_dla, "LinalgFailed", None)
        _retry_exc_types = (
            (ValueError, _linalg_failed)
            if (isinstance(_linalg_failed, type) and issubclass(_linalg_failed, BaseException))
            else (ValueError,)
        )

        def _apply_mask_if_needed(arr, *, is_raw_in: bool):
            if not need_keep_mask:
                return arr
            prog = _coulomb_keep_mask_kernel(mesh_xy, int(arr.shape[0]))
            masked = prog(arr, q0_zero, mx, my)
            if masked is not arr and not is_raw_in and arr is not v_src.source:
                collectives.release_host_spill(arr)
            return masked

        ranks_out: list[int] = []
        peak_est = (
            f_bytes + float(max(4, 5 * b_q)) * float(face_bytes) + float(eigh_ws_est)
        )

        def _step(chunk_in, q_chunk, pos_chunk, reload_fn):
            qn = len(q_chunk)
            v_in = chunk_in[0]
            v_work = lam = vectors = h_b = hi_b = None
            try:
                if b_q == 1 and v_src.is_resident and v_in is v_src.source:
                    v_work = q_store.copy_q_array(v_in, mesh_xy)
                else:
                    v_work = v_in
                v_work = _apply_mask_if_needed(v_work, is_raw_in=(v_work is v_in))
                if eigh_plan.is_native and ranks == 1:
                    lam, vectors = checked_local_eigh(v_work)
                else:
                    eigh_kw = (
                        dict(cut=tol, _route=_dla.ROUTE_BATCH_RESHARD)
                        if b_q > 1 else dict(cut=tol, donate=True)
                    )
                    try:
                        lam, vectors = eigh_plan.batched(v_work, **eigh_kw)
                    except _retry_exc_types as _eigh_exc:
                        _is_check_fail = (
                            (_linalg_failed is not None and isinstance(_eigh_exc, _linalg_failed))
                            or "distrib_la_result_check" in str(_eigh_exc)
                        )
                        if not _is_check_fail:
                            raise
                        # Re-read clean input and retry with donate=False to restore
                        # distrib_la's full shifted + fallback retry chain (both b_q == 1 and b_q > 1).
                        if v_work is not None and v_work is not v_in and v_work is not v_src.source:
                            collectives.release_host_spill(v_work)
                        v_work = None
                        v_rel = reload_fn(0)
                        v_work = _apply_mask_if_needed(v_rel, is_raw_in=False)
                        lam, vectors = eigh_plan.batched(v_work, cut=tol, donate=False)
                if vectors is not v_work and v_work is not v_in and v_work is not v_src.source:
                    collectives.release_host_spill(v_work)
                v_work = None

                if need_sqrt:
                    h_b, neg_b, rank_b, fin_h = recon_sqrt(vectors, lam)
                    fin_h_val, neg_val, rank_val = jax.device_get((fin_h, neg_b, rank_b))
                    if not bool(fin_h_val):
                        raise ValueError(
                            "GATE response_coulomb_finite: non-finite Coulomb eigenpairs or V^(1/2) factor"
                        )
                    if bool(neg_val):
                        raise ValueError("GATE response_coulomb_psd: resolved negative eigenvalue")
                    ranks_out.extend(int(r_i) for r_i in np.asarray(rank_val).reshape(-1)[:qn])
                    if need_inv:
                        # Flush h_b before recon_inv allocates hi_b so GPU peak never holds both roots at once.
                        h_out = h_b
                        if int(h_out.shape[0]) > qn:
                            h_out = q_store.slice_q_span(h_b, 0, qn, mesh_xy)
                            collectives.release_host_spill(h_b)
                        h_b = None
                        h_store.put_device(pos_chunk[0], h_out, delete=True)

                if need_inv:
                    if need_sqrt:
                        hi_b, fin_hi = recon_inv(vectors, lam)
                        if not bool(jax.device_get(fin_hi)):
                            raise ValueError(
                                "GATE response_coulomb_finite: non-finite Coulomb V^(-1/2) factor"
                            )
                    else:
                        hi_b, neg_b, rank_b, fin_hi = recon_inv(vectors, lam)
                        fin_hi_val, neg_val, rank_val = jax.device_get((fin_hi, neg_b, rank_b))
                        if not bool(fin_hi_val):
                            raise ValueError(
                                "GATE response_coulomb_finite: non-finite Coulomb eigenpairs or V^(-1/2) factor"
                            )
                        if bool(neg_val):
                            raise ValueError("GATE response_coulomb_psd: resolved negative eigenvalue")
                        ranks_out.extend(int(r_i) for r_i in np.asarray(rank_val).reshape(-1)[:qn])
                    if hi_b is not vectors:
                        collectives.release_host_spill(vectors)
                    vectors = None
                    collectives.release_host_spill(lam)
                    lam = None
                    return (None, hi_b)
                collectives.release_host_spill(vectors)
                vectors = None
                collectives.release_host_spill(lam)
                lam = None
                return (h_b, None)
            except BaseException:
                for _buf in (v_work, lam, vectors, h_b, hi_b):
                    if _buf is not None and _buf is not v_in and _buf is not v_src.source:
                        collectives.release_host_spill(_buf)
                raise

        staged_q_sweep(
            range(q0, q1),
            mesh_xy=mesh_xy,
            batch_q=b_q,
            pad_mode="edge",
            inputs=(v_src,),
            outputs=(h_store, hi_store),
            step_fn=_step,
            wfns=eff_wfns,
            vacate_peak_bytes=peak_est,
            vacate_label=(
                f"tangential {b_q}-q batched Coulomb roots" if b_q > 1
                else "tangential 1-q Coulomb roots"
            ),
            force_vacate=force_vac,
            overlap_d2h=True,
            cleanup_outputs_on_error=True,
        )
        return (
            VSource.of(h_store) if h_store is not None else None,
            VSource.of(hi_store) if hi_store is not None else None,
            ranks_out,
        )
    except BaseException:
        if h_store is not None:
            h_store.release()
        if hi_store is not None:
            hi_store.release()
        raise


def _coulomb_batch(
    meta, config, bank_io, mesh_xy, q_span, execute, *,
    allow_staged: bool = False, need_sqrt: bool = True, need_inv: bool = True, wfns=None,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
):
    """Read one authenticated canonical V batch; convert through its owner."""
    if "photon_v" in bank_io:
        value = bank_io["photon_v"][q_span[0]:q_span[1]]
        return value, None, [value.shape[-1]] * (q_span[1] - q_span[0])
    from .v_source import VSource, is_v_source
    basis = meta.mu_basis
    resource = bank_io["coulomb"]
    layout = dense_layout(meta, config, mesh_xy, basis.n_packed)
    token = resource.get("operator")
    key = None if token is None else (token, (int(q_span[0]), int(q_span[1])),
                                      basis.n_packed, basis.n_logical, basis, mesh_xy)
    face = NamedSharding(mesh_xy, P(None, "x", "y"))

    def usable(roots, *, require_sqrt: bool = True, require_inv: bool = True):
        if roots is None:
            return False
        h_val, hi_val = roots[0], roots[1]
        if require_sqrt and h_val is None:
            return False
        if require_inv and hi_val is None:
            return False
        for value in (h_val, hi_val):
            if value is None:
                continue
            if is_v_source(value):
                if value.is_deleted():
                    return False
            else:
                try:
                    st = q_store.wrap_q_store(value, mesh_xy=mesh_xy)
                except TypeError:
                    if value.is_deleted() or value.sharding != face:
                        return False
                else:
                    if st.is_deleted() or st.sharding != face:
                        return False
        return True

    def _evict_entry(stale_key):
        old = _COULOMB_ROOTS.pop(stale_key, None)
        if old is not None:
            for item in old[:2]:
                _release_if_non_resident(item)

    def _materialize_span(cover, a: int, b: int):
        h_cov, hi_cov, r_cov = cover
        full_span = (a == 0 and b == len(r_cov))
        ranks_slice = list(r_cov) if full_span else list(r_cov[a:b])
        if is_v_source(h_cov) or is_v_source(hi_cov):
            if allow_staged:
                if full_span:
                    return (
                        h_cov if need_sqrt else None,
                        hi_cov if need_inv else None,
                        ranks_slice,
                    )
                row_range = list(range(a, b))
                return (
                    (h_cov.select_rows(row_range) if (need_sqrt and h_cov is not None) else None),
                    (hi_cov.select_rows(row_range) if (need_inv and hi_cov is not None) else None),
                    ranks_slice,
                )
            h_out = h_cov.read_q_span(a, b, mesh_xy) if (need_sqrt and h_cov is not None) else None
            hi_out = hi_cov.read_q_span(a, b, mesh_xy) if (need_inv and hi_cov is not None) else None
            return h_out, hi_out, ranks_slice

        def _take_root(arr):
            if arr is None:
                return None
            st = q_store.wrap_q_store(arr, mesh_xy=mesh_xy)
            if full_span:
                return st.raw if st.is_resident else st.materialize_device(consume=False)
            return st.get_device(a, b, mesh_xy=mesh_xy)

        return (
            _take_root(h_cov) if need_sqrt else None,
            _take_root(hi_cov) if need_inv else None,
            ranks_slice,
        )

    for stale_dead in [
        k for k, v in list(_COULOMB_ROOTS.items())
        if not usable(v, require_sqrt=False, require_inv=False)
    ]:
        _evict_entry(stale_dead)
    held = _COULOMB_ROOTS.get(key)
    if usable(held, require_sqrt=need_sqrt, require_inv=need_inv):
        return _materialize_span(held, 0, len(held[2]))
    partial_cover_key = None
    partial_cover = None
    if key is not None:
        # A constructor round asks for a sub-span of the parents the producer
        # already rooted (the held all-q entry): slice those rows instead of a
        # second read and eigensolve of the same V.
        for k_entry, cover in list(_COULOMB_ROOTS.items()):
            k_token, (k_lo, k_hi), *k_rest = k_entry
            if (k_token == token and tuple(k_rest) == key[2:] and k_lo <= key[1][0]
                    and key[1][1] <= k_hi):
                if usable(cover, require_sqrt=need_sqrt, require_inv=need_inv):
                    a, b = key[1][0] - k_lo, key[1][1] - k_lo
                    return _materialize_span(cover, a, b)
                if (partial_cover is None
                        and usable(cover, require_sqrt=False, require_inv=False)
                        and (cover[0] is not None or cover[1] is not None)):
                    partial_cover_key = k_entry
                    partial_cover = cover

    use_staged = False
    force_disk = None
    v_src = None
    if resource.get("path") is None:
        v_src = VSource.of(_COULOMB_OPERATORS[resource["operator"]])
        use_staged, force_disk = _should_stage_coulomb_roots(
            meta, config, bank_io, mesh_xy, q_span, v_src, wfns=wfns,
        )

    # If a covering full-span entry (e.g. Stage 2's H over (0, nq)) already exists
    # without the requested complementary root (Stage 4's H_pinv), compute ONLY the
    # missing root over the full covering span in ONE batched b_q = k * P pass
    # instead of solving dozens of small spans serially.
    if (partial_cover is not None and resource.get("path") is None
            and (use_staged or is_v_source(partial_cover[0]) or is_v_source(partial_cover[1]))):
        cov_lo, cov_hi = partial_cover_key[1]
        h_cov, hi_cov, r_cov = partial_cover
        miss_sqrt = bool(need_sqrt) and (h_cov is None)
        miss_inv = bool(need_inv) and (hi_cov is None)
        h_add, hi_add, r_add = _coulomb_roots_staged_1q(
            meta, basis, resource, layout, mesh_xy, (cov_lo, cov_hi),
            wfns=wfns, bank_io=bank_io, force_disk=force_disk,
            need_sqrt=miss_sqrt, need_inv=miss_inv,
            stage_plan=stage_plan, room_bytes=room_bytes,
        )
        merged = (
            h_add if miss_sqrt else h_cov,
            hi_add if miss_inv else hi_cov,
            r_cov if len(r_cov) == (cov_hi - cov_lo) else r_add,
        )
        _COULOMB_ROOTS[partial_cover_key] = merged
        for stale in [k for k in list(_COULOMB_ROOTS) if k != partial_cover_key]:
            _evict_entry(stale)
        return _materialize_span(merged, int(q_span[0]) - cov_lo, int(q_span[1]) - cov_lo)

    # On staged sub-span requests smaller than P (e.g. constructor-only resume),
    # compute the full (0, nq_total) span once at full b_q = k * P batching and
    # serve every subsequent round from the single cached entry.
    compute_span = (int(q_span[0]), int(q_span[1]))
    cache_key = key
    if (use_staged and key is not None and v_src is not None
            and (compute_span[1] - compute_span[0]) < int(mesh_xy.size)):
        q_irr_all = resource.get("q_irr_full_idx")
        nq_total = int(v_src.shape[0]) if q_irr_all is None else min(len(q_irr_all), int(v_src.shape[0]))
        if (nq_total >= int(mesh_xy.size)
                and 0 <= compute_span[0] < compute_span[1] <= nq_total
                and compute_span != (0, nq_total)):
            compute_span = (0, nq_total)
            cache_key = (token, compute_span, *key[2:])

    if use_staged:
        h, hi, ranks = _coulomb_roots_staged_1q(
            meta, basis, resource, layout, mesh_xy, compute_span,
            wfns=wfns, bank_io=bank_io, force_disk=force_disk,
            need_sqrt=bool(need_sqrt), need_inv=bool(need_inv),
            stage_plan=stage_plan, room_bytes=room_bytes,
        )
    else:
        h, hi, ranks = _coulomb_roots(
            meta, basis, resource, layout, mesh_xy, compute_span, execute,
            stage_plan=stage_plan, room_bytes=room_bytes,
        )
    if cache_key is not None:
        # Evict every prior entry (including disjoint sub-span QHostSpills) so
        # _COULOMB_ROOTS never leaks dozens of un-evicted host/disk spills.
        for stale in [k for k in list(_COULOMB_ROOTS) if k != cache_key]:
            _evict_entry(stale)
        _COULOMB_ROOTS[cache_key] = (h, hi, ranks)
    a_off = int(q_span[0]) - compute_span[0]
    b_off = int(q_span[1]) - compute_span[0]
    return _materialize_span((h, hi, ranks), a_off, b_off)


@lru_cache(maxsize=16)
def _coulomb_keep_mask_program(mesh_xy, width: int):
    """Rank-local mask reproducing ``pack_operator(unpack_operator(v[q0:q0 + width]))`` (0 all-to-alls).

    Keyed strictly on ``(mesh_xy, width)`` with traced ``q0`` via ``lax.dynamic_slice_in_dim``
    so varying ``q0`` spans share one compiled XLA executable.
    """
    from jax import shard_map
    w_i = int(width)

    def _mask(v_loc, q0, mx_loc, my_loc):
        sl = jax.lax.dynamic_slice_in_dim(v_loc, q0, w_i, axis=0)
        return jnp.where(mx_loc[None, :, None] & my_loc[None, None, :], sl, jnp.zeros((), sl.dtype))

    return jax.jit(shard_map(
        _mask, mesh=mesh_xy,
        in_specs=(P(None, "x", "y"), P(), P("x"), P("y")),
        out_specs=P(None, "x", "y"), check_vma=False))


class _BoundQ0KeepMask:
    """Thin non-cached compatibility wrapper binding a runtime ``q0`` onto ``_coulomb_keep_mask_program``."""

    __slots__ = ("_prog", "_mesh_xy", "_q0")

    def __init__(self, prog, mesh_xy, q0: int):
        self._prog = prog
        self._mesh_xy = mesh_xy
        self._q0 = int(q0)

    def _q0_dev(self):
        from common.collectives import device_put_process_local_cached
        return device_put_process_local_cached(
            np.int32(self._q0), NamedSharding(self._mesh_xy, P()),
        )

    def __call__(self, v, mx, my):
        return self._prog(v, self._q0_dev(), mx, my)

    def lower(self, v, mx, my):
        return self._prog.lower(v, self._q0_dev(), mx, my)


def _coulomb_keep_mask_kernel(mesh_xy, width_or_q0: int, q1: int | None = None):
    """Return the cached ``(mesh_xy, width)`` keep-mask JIT (accepts legacy ``(mesh_xy, q0, q1)`` too)."""
    if q1 is None:
        return _coulomb_keep_mask_program(mesh_xy, int(width_or_q0))
    q0_i, q1_i = int(width_or_q0), int(q1)
    prog = _coulomb_keep_mask_program(mesh_xy, q1_i - q0_i)
    return _BoundQ0KeepMask(prog, mesh_xy, q0_i)


def _coulomb_canonical_pack(basis, mesh_xy, q0, q1):
    """Parents [q0, q1) of the packed V with dropped canonical pad slots zeroed.

    Mathematically bit-identical to ``basis.pack_operator(basis.unpack_operator(v[q0:q1]))``:
    when ``n_packed <= n_canonical`` every packed slot survives (exact slice); when
    ``n_packed > n_canonical`` only slots whose canonical image fits ``n_canonical``
    survive (rank-local mask, 0 all-to-alls).  Resolves ``mx``, ``my``, and ``q0_dev``
    at call time via ``device_put_process_local_cached`` so no device arrays are ever
    pinned inside an ``@lru_cache`` closure.
    """
    q0_i, q1_i = int(q0), int(q1)
    if basis.n_packed <= basis.n_canonical:
        def _slice_only(v):
            return v if (q0_i == 0 and q1_i == int(v.shape[0])) else _q_span_slice(v, q0_i, q1_i, mesh_xy)
        return _slice_only
    kern = _coulomb_keep_mask_kernel(mesh_xy, q1_i - q0_i)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])

    def _masked(v):
        from common.collectives import device_put_process_local_cached
        mx = device_put_process_local_cached(
            basis.packed_roundtrip_keep_mask(px), NamedSharding(mesh_xy, P("x")))
        my = device_put_process_local_cached(
            basis.packed_roundtrip_keep_mask(py), NamedSharding(mesh_xy, P("y")))
        q0_dev = device_put_process_local_cached(np.int32(q0_i), NamedSharding(mesh_xy, P()))
        return kern(v, q0_dev, mx, my)
    return _masked


def _packed_v(mesh_xy, n_q, n_packed):
    """The abstract packed V of ``n_q`` parents, as ``_coulomb_roots`` hands it to H = V^(1/2)."""
    return jax.ShapeDtypeStruct((int(n_q), int(n_packed), int(n_packed)), jnp.complex128,
                                sharding=NamedSharding(mesh_xy, P(None, "x", "y")))


_PREWARM_LOCK = threading.Lock()
_PREWARM_THREAD: threading.Thread | None = None


def _prewarm_response_imports() -> None:
    """Start importing response-rule SciPy/minimax modules on a background thread.

    ``minimax.RESPONSE_NODE_CAPACITY`` lazily triggers ``minimax.response_rules``
    -> ``scipy.linalg`` + ``scipy.special`` (~5-8 s on shared HPC filesystems on
    first access). Starting that import in ``compile_coulomb_roots_ahead`` hides
    the filesystem latency behind the ISDF zeta fit and Coulomb build without
    changing any numerical or ordering contract.
    """
    global _PREWARM_THREAD
    if "minimax.response_rules" in sys.modules and "gw.response_pencil" in sys.modules:
        return
    with _PREWARM_LOCK:
        if _PREWARM_THREAD is not None:
            return

        def _load():
            try:
                import minimax
                _ = minimax.response_group_rules
                from . import response_pencil as _rp
                _ = _rp
            except Exception as exc:
                log.debug("optional minimax/response_pencil pre-import skipped: %s", exc)

        thread = threading.Thread(target=_load, name="lorrax-response-prewarm", daemon=True)
        thread.start()
        _PREWARM_THREAD = thread


def _wait_response_imports() -> None:
    """Wait for any in-flight background response-module prewarm."""
    thread = _PREWARM_THREAD
    if thread is not None and thread.is_alive():
        thread.join()


def compile_coulomb_roots_ahead(meta, config, mesh_xy, n_q):
    """Submit H = V^(1/2) of the parents (0, n_q) to a helper thread's compile.

    Its shape is the centroid basis's and the q wedge's, known before the
    zeta fit, and it is the bank's largest compile; the bank's
    ``_coulomb_roots`` then finds it compiled.  Skips compiling the full-stack
    ``nb = n_q`` program when staged Coulomb roots (``_coulomb_roots_staged_1q``)
    will be used instead.
    """
    _prewarm_response_imports()
    from distrib_la import mesh_platform
    from common.gpu_utils import device_budget_bytes, shared_device_room
    from lxkit import memory
    basis = meta.mu_basis
    plat = str(mesh_platform(mesh_xy)).upper()
    if plat != "CPU":
        from lxkit import memory as _lx_mem
        from .screening import tangential_coulomb_roots_resident_peak
        ranks = max(1, int(mesh_xy.shape["x"]) * int(mesh_xy.shape["y"]))
        budget = float(device_budget_bytes())
        ctx_b = float(_lx_mem.contexts().at(ranks)) if ranks > 1 else 0.0
        _, qm_bytes, root_peak = tangential_coulomb_roots_resident_peak(
            n_mu=int(basis.n_packed), n_q=int(n_q), ranks=ranks,
            F_bytes=0.0, lu_ws_bytes=0.0, contexts_bytes=ctx_b,
            budget_bytes=budget,
        )
        plan = getattr(meta, "host_staging_plan", None)
        if (
            (plan is not None and getattr(plan, "mode", None) == "host_staged")
            or (budget > 0.0 and (root_peak > 0.90 * budget or qm_bytes > 0.45 * budget))
        ):
            return
    room = shared_device_room("tangential bank Coulomb root eigh")
    if getattr(meta, "tangential_capacity", None) is not None:
        layout = dense_layout(meta, config, mesh_xy, basis.n_packed)
    else:
        whole = _WHOLE_PARENT_MATRICES * 16 * int(basis.n_packed) * int(basis.n_packed)
        if int(mesh_xy.size) > 1 and (memory.force_distributed_la() or whole > int(room) // 2):
            layout = "distributed"
        else:
            layout = "local"
    _compiled(_coulomb_algebra(mesh_xy, basis.n_packed, basis.n_logical, layout, room, nb=n_q),
              (_packed_v(mesh_xy, n_q, basis.n_packed),), ahead=True)


def _coulomb_roots(
    meta, basis, resource, layout, mesh_xy, q_span, execute, *,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
):
    """The PSD roots of the q span of V through the service plan.

    The scalar operator is held on the devices (``path`` None) and its parents
    are taken from it; a file resource is read in its canonical order.
    """
    from file_io.slab_io import SlabIO
    shape = (q_span[1]-q_span[0], basis.n_canonical, basis.n_canonical)
    spec = P(None, "x", "y")
    # A span the W-model setup did not submit (compile_coulomb_roots_ahead)
    # compiles beside the read and the pack below instead of after them.
    # Under linalg = local the root's eigh is placed in the stage-entry quantized
    # room (bucketed: the program is cached on it); every rank enters the agreement.
    room = _bucket_coulomb_eigh_room(
        "tangential bank Coulomb root eigh",
        mesh_xy,
        stage_plan=stage_plan,
        room_bytes=room_bytes,
    )
    kernel = _coulomb_algebra(mesh_xy, basis.n_packed, basis.n_logical, layout, room, nb=shape[0])
    _compiled(kernel, (_packed_v(mesh_xy, shape[0], basis.n_packed),), ahead=True)
    if resource.get("path") is None:
        from .v_source import VSource
        values = VSource.of(_COULOMB_OPERATORS[resource["operator"]]).source
        q0, q1 = int(q_span[0]), int(q_span[1])
        local_v = int(np.prod(values.sharding.shard_shape(values.shape), dtype=np.int64)) * int(values.dtype.itemsize)
        if basis.n_packed <= basis.n_canonical and q0 == 0 and q1 == int(values.shape[0]):
            _reserve(meta, "coulomb_read_pack", local_v, 0)
            v = values
        elif basis.n_packed <= basis.n_canonical:
            out_bytes = (local_v * (q1 - q0)) // max(1, int(values.shape[0]))
            _reserve(meta, "coulomb_read_pack", local_v, out_bytes)
            v = _q_span_slice(values, q0, q1, mesh_xy)
        else:
            from common.collectives import device_put_process_local_cached
            px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
            mx = device_put_process_local_cached(
                basis.packed_roundtrip_keep_mask(px), NamedSharding(mesh_xy, P("x")))
            my = device_put_process_local_cached(
                basis.packed_roundtrip_keep_mask(py), NamedSharding(mesh_xy, P("y")))
            q0_dev = device_put_process_local_cached(np.int32(q0), NamedSharding(mesh_xy, P()))
            mask_prog = _coulomb_keep_mask_kernel(mesh_xy, q1 - q0)
            exe_m = _compiled(mask_prog, (values, q0_dev, mx, my))
            memory = exe_m.memory_analysis()
            _reserve(meta, "coulomb_read_pack", memory.argument_size_in_bytes,
                     memory.output_size_in_bytes + memory.temp_size_in_bytes)
            v = exe_m(values, q0_dev, mx, my)
    else:
        abstract = jax.ShapeDtypeStruct(shape, jnp.complex128,
                                       sharding=NamedSharding(mesh_xy, spec))
        compiled = _compiled(_coulomb_pack(basis,mesh_xy), (abstract,))
        memory = compiled.memory_analysis()
        _reserve(meta, "coulomb_read_pack", memory.argument_size_in_bytes,
                 memory.output_size_in_bytes + memory.temp_size_in_bytes)
        with SlabIO(resource["path"], mode="r", mesh=mesh_xy) as io:
            canonical = io.read_slab(resource["dataset"], shape=shape,
                offset=(q_span[0], 0, 0), partition_spec=spec)
            v = compiled(canonical)
        del canonical
    with timing.section("bank.plan.coulomb_roots"):
        kernel = _select_coulomb_program(kernel, v, mesh_xy=mesh_xy,
                                         n_logical=basis.n_logical, layout=layout,
                                         room=room)
    h, hi, negative, ranks = execute(kernel, (v,), "coulomb_sqrt")
    if bool(negative):
        raise ValueError("GATE response_coulomb_psd: resolved negative eigenvalue")
    return h, hi, np.asarray(ranks).tolist()


def bank_points(sample_plan):
    """Deduplicate physical evaluations while preserving the role map.

    IINPUTS owns the flat role vocabulary. Infinity has distinct_id=-1 and
    is not a frequency evaluation. Every finite ID must describe exactly
    one upper-half-plane point and cannot mix held and fitted roles.
    """
    z = np.asarray(sample_plan["z_ry"], dtype=np.complex128)
    ids = np.asarray(sample_plan["distinct_id"], dtype=np.int64)
    held = np.asarray(sample_plan["held"], dtype=bool)
    role = np.asarray(sample_plan["role"])
    if z.ndim != 1 or not (z.shape == ids.shape == held.shape == role.shape):
        raise ValueError("GATE response_sample_plan: mismatched role arrays")
    finite = sorted(set(ids[ids >= 0].tolist()))
    if not finite or finite != list(range(len(finite))):
        raise ValueError("GATE response_sample_plan: noncontiguous evaluation IDs")
    points = []
    for sample_id in finite:
        rows = ids == sample_id
        point = z[rows][0]
        if (not np.isfinite(point) or point.imag <= 0
                or not np.all(z[rows] == point)
                or not np.all(held[rows] == held[rows][0])):
            raise ValueError("GATE response_sample_plan: mixed point/held roles "
                             "or noncausal evaluation")
        points.append(point)
    if len(set(points)) != len(points):
        raise ValueError("GATE response_sample_plan: duplicate physical evaluations")
    return np.asarray(points, dtype=np.complex128)


def response_sample_weights(f, u):
    """The sample weights on the one branch support; exact moments retain every weight.

    ``gw.efermi.band_in_occupation_window`` is the support Sigma and the
    fractional chi0 use, so the bank samples the same states.
    """
    ft = np.where(band_in_occupation_window(f), f, 0.0)
    ut = np.where(band_in_occupation_window(u), u, 0.0)
    return ft, ut, dict(occupation_activity_floor=OCCUPATION_WEIGHT_FLOOR,
        discarded_f_mass=float(np.sum(np.abs(f-ft))),
        discarded_u_mass=float(np.sum(np.abs(u-ut))))


def response_occupation_envelope(energy, f, u, mu):
    """Bound |f_n u_m| by amplitude*min(1, exp(beta*(E_m-E_n)))."""
    bounds, amplitude = [], 1.
    for weight, offset in ((np.abs(f), energy-mu), (np.abs(u), mu-energy)):
        maximum = max(1., float(weight.max()))
        amplitude *= maximum
        tails = (offset > 0) & (weight != 0)
        if np.any(tails):
            bounds.append(float(np.min(np.log(maximum/weight[tails])/offset[tails])))
    return min(bounds) if bounds else 0., amplitude


def authenticate_sample_plan(sample_plan, header):
    """Compare the caller's actual role plan with the authenticated scratch."""
    stored = header["bank_sample_plan"]
    if sample_plan["role_codes"] != stored["role_codes"]:
        raise ValueError("GATE response_sample_identity: role vocabulary differs")
    for key in ("z_ry", "role", "distinct_id", "held", "support_pair", "fit_ids", "held_ids"):
        values = stored[key]
        if key == "z_ry":
            values = [complex(v["real"], v["imag"]) if isinstance(v, dict)
                      else v for v in values]
        if not np.array_equal(np.asarray(sample_plan[key]),
                              np.asarray(values), equal_nan=True):
            raise ValueError(f"GATE response_sample_identity: stale {key}")
    return header["bank_plan_digest"]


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
    receipt["seconds"]["total"] = time.monotonic()-started
    receipt["bank_complete"] = bool(header["complete"])
    receipt["capacity"] = meta.tangential_capacity.receipt()
    stats = [d.memory_stats() for d in jax.local_devices()]
    local_peak = max((v.get("peak_bytes_in_use",0) for v in stats if v),default=0)
    from jax.experimental import multihost_utils
    peak = int(np.max(multihost_utils.process_allgather(np.asarray(local_peak,dtype=np.int64))))
    receipt["peak_bytes"] = peak or None
    receipt["peak_reason"] = "maximum JAX allocator high-water bytes across ranks; inherited arrays included, external native allocations excluded"
    receipt["plan_hash"] = header["bank_plan_digest"]
    return receipt


def parent_span(n_q, *, layer, parent_bytes, fixed_bytes=0, room_bytes=None):
    """Balanced parents per round of the bank's per-parent dense stages."""
    from lxkit import memory
    from runtime.tiles import TILE_BYTES, tile_units
    n_q, layer = int(n_q), max(1, int(layer))
    parent_b = max(1, int(parent_bytes))
    if room_bytes is not None and float(room_bytes) > 0.0:
        span_cap = min(
            int(0.80 * float(room_bytes)),
            memory.room_cap_bytes(0.50, floor=TILE_BYTES, ceil=1 << 50, room_bytes=room_bytes, snap=False),
        )
    else:
        span_cap = int(TILE_BYTES)
    avail = max(0, span_cap - int(fixed_bytes))
    if layer > 1 and n_q >= layer:
        if avail < layer * parent_b:
            return tile_units(parent_b, n_q, cap_bytes=avail, balanced=True)
        n_layers_total = -(-n_q // layer)
        layers = tile_units(layer * parent_b, n_layers_total, cap_bytes=avail)
        n_rounds = -(-n_layers_total // layers)
        span_layers = -(-n_layers_total // n_rounds)
        return min(n_q, span_layers * layer)
    return tile_units(parent_b, n_q, cap_bytes=avail, balanced=True)


def _parent_layer(receipt, mesh_xy):
    """Parents per mesh layer of the bank's dense algebra: P when it runs whole matrices per rank."""
    return int(mesh_xy.size) if receipt["algebra"]["execution"] == "local" else 1


@contextmanager
def _moment_phase(receipt, name):
    """One stage of a moment batch: a timing section, its wall summed in ``receipt["seconds"]``."""
    started = time.monotonic()
    with timing.section("bank.moment_" + name):
        yield
    receipt["seconds"][name] = receipt["seconds"].get(name, 0.0) + time.monotonic() - started


@lru_cache(maxsize=8)
def _moment_batch_major(mesh_xy, n_out, width, n_batch):
    """Pass carry ``[n_out, q, m, n]`` → ``[n_batch * n_out, width, m, n]``, batch-major
    (q padded with zeros to ``n_batch * width``), so a q batch's totals are one bank run."""
    spec = NamedSharding(mesh_xy, P(None, None, "x", "y"))

    def order(carry):
        pad = n_batch * width - carry.shape[1]
        carry = jnp.pad(carry, ((0, 0), (0, pad), (0, 0), (0, 0)))
        carry = carry.reshape((n_out, n_batch, width) + carry.shape[2:])
        return jnp.swapaxes(carry, 0, 1).reshape((n_batch * n_out, width) + carry.shape[3:])
    return jax.jit(order, out_shardings=spec)


def _run_priced(program, *args, label):
    """Run ``program`` as the executable it books in the open section: its own temp and outputs
    (``runtime.aot_memory.compiled_new_bytes``) beside the bytes in use, compiled once per signature."""
    from lxkit import memory
    from runtime.aot_memory import compiled_new_bytes
    from gw.tangential_execution import compiled_for
    executable = compiled_for(program, args)
    memory.book(memory.priced(compiled_new_bytes(executable), f"{label} (compiled)", increment=True))
    return executable(*args)


@lru_cache(maxsize=8)
def _moment_batch_split(mesh_xy, n_out, rows):
    """One q batch's bank run ``[n_out, width, m, n]`` → its ``n_out`` totals ``[rows, m, n]``."""
    face = NamedSharding(mesh_xy, P(None, "x", "y"))

    def split_batch(run):
        return tuple(run[o, :rows] for o in range(n_out))
    return jax.jit(split_batch, out_shardings=(face,) * n_out)


class _DirectMomentCarrier:
    """In-device carry of exact moments from the shared direct-stream executable."""

    def __init__(self, carry, n_total, nq):
        self.carry = carry
        self.n_total = int(n_total)
        self.nq = int(nq)
        self.seconds = {}

    def take_batch(self, q0, q1):
        rows = np.arange(int(q0), int(q1), dtype=np.int64)
        view = _MemberRows(self.carry, 0)
        totals = tuple(view[o, rows] for o in range(self.n_total))
        if int(q1) >= self.nq:
            self.carry = None
        return totals

    def release(self, *, suppress_error: bool = False):
        self.carry = None


def _batch_totals(run, finish, split):
    """A q batch's totals from its read run. The photon path's canonical copy (``finish``) is
    live beside the run and the totals: a part of its own. The split shares the read-back's
    part (they run in turn beside the same residents).
    """
    canonical = run if finish is None else _run_priced(finish, run, label="moment canonical order")
    return _run_priced(split, canonical, label="moment correlations")


def ordered_moments(steps, execute, h, a0, a1, o0, o1, *, support=None):
    """M0..M3 of an ordered charge bank from its scaled totals.

    Without a support callback (standard ordered GW), runs in ONE fused program
    (1 XLA compile and 1 local-batch round-trip instead of 14 dispatches). With
    ``support`` (``ordered_optical``), forms X0/X1 via ``steps.term``, records
    their bare support norms, then runs the remaining recurrence and M0..M3 in
    ``steps.tail``."""
    if support is None:
        return execute(steps.fused, (h, a0, a1, o0, o1), "moment_dyson")
    x0 = execute(steps.term, (h, o0), "moment_dyson")
    x1 = execute(steps.term, (h, a0), "moment_dyson")
    support(x0, x1)
    return execute(steps.tail, (h, x0, x1, o1, a1), "moment_dyson")


def streamed_moment_totals(wfns, meta, *, mesh_xy, qids, width, execute, ordered, receipt, root,
                           vertex=None):
    """Every parent's exact-moment totals from one pass of the row-pass engine, or ``None``.

    Charge carriers (``vertex is None``) reuse the 8 unique real-weighted t=0 parent Greens;
    four-current streams (``vertex``) run each correlation directly across its family pairs'
    passes.  Returns ``(bank_or_direct, finish)`` or ``None`` when unavailable/unfit.
    """
    from common.collectives import device_put_process_local
    from common.gpu_utils import host_bytes_per_process
    from file_io.slab_io import StreamedBank
    from lxkit import memory
    from .w_isdf import _w_solve_pref_scalar

    energy, f, u, reference, _ = response_weights(wfns, meta)
    erel, pref = energy - reference, _w_solve_pref_scalar(meta)
    totals = ([(terms, -1j) for terms in EVEN_MOMENT_TERMS]
              + ([(terms, 1.) for terms in ODD_MOMENT_TERMS] if ordered else []))
    n_out, nq = len(totals), len(qids)
    n_batch = -(-nq // int(width))
    n_nodes = sum(len(terms) for terms, _ in totals)
    ledger = meta.tangential_capacity
    scratch = _stream_scratch(wfns, meta, mesh_xy, vertex)
    cached = getattr(meta, "_last_direct_stream", None)
    can_reuse = (cached is not None and not cached["streamed"]
                 and cached["vertex"] is vertex and cached["ordered"] == ordered
                 and cached["q_ids"] == tuple(qids))
    # When n_batch > 1, _DirectMomentCarrier keeps the full device carry live
    # alongside one Dyson batch; require carry + batch headroom to fit in room.
    n_dim_reuse = int(meta.mu_basis.n_packed) if vertex is None else int(vertex.n)
    face_b_reuse = 16 * n_dim_reuse * n_dim_reuse // max(1, int(mesh_xy.size))
    per_q_reuse = (3 if vertex is None else 4) * n_out + 4
    reuse_batch_overhead = (
        0 if n_batch == 1
        else (per_q_reuse * int(width) + 16) * face_b_reuse
    )

    def _run_device_reuse(carry_bytes, run_fn, *, passes_count, extra=None):
        live = ledger.live_stages
        carries, _ = _reserve(meta, "moment_pass_carry", 0, carry_bytes, book=False)
        ledger.live_stages = live + (carries,)
        memory.book(memory.priced(carry_bytes, "moment direct device carry", increment=True))
        carry = run_fn()
        ledger.live_stages = live
        receipt["correlation_count"] += n_nodes
        receipt["moment_stream"] = dict(
            residence="device_reuse", passes=passes_count, nodes=n_nodes,
            q_batches=int(n_batch), width=int(width), **(extra or {}))
        return _DirectMomentCarrier(carry, n_out, nq), None

    def _run_streamed_bank(seg_list, tile_shape, common, tail, pass_builder, *, finish,
                           extra=None, scratch_bytes=None):
        eff_scratch = scratch if scratch_bytes is None else int(scratch_bytes)
        nbytes = n_batch * n_out * 16 * int(width) * sum(r * c for r, c, _ in seg_list)
        host_cap = int(host_bytes_per_process()) // 2
        if jax.default_backend() == "cpu":
            try:
                host_cap = min(host_cap, max(0, int(memory.room(bucketed=False)) // 2))
            except KeyError:
                pass
        bank = StreamedBank(
            mesh_xy, root=root, label="moments",
            kind="host" if nbytes <= host_cap else "file",
            n_out=n_batch * n_out, q=int(width), segments=seg_list, tile=tile_shape)
        if not bank.fits:
            return None
        try:
            order = _moment_batch_major(mesh_xy, n_out, int(width), n_batch)
            outputs = [(r, r) for r in range(n_batch * n_out)]
            live = ledger.live_stages
            in_flight = (bank.in_flight * 2 * n_batch * int(width) * n_out * 16
                         * max(r * c for r, c, _ in seg_list))
            carries, _ = _reserve(meta, "moment_pass_carry", 0, in_flight, book=False)
            ledger.live_stages = live + (carries,)
            memory.book(memory.priced(
                in_flight, "moment passes in flight (carry and its batch-major copy)",
                increment=True))
            passes = _passes_ahead(
                bank.shapes, (n_out, nq), mesh_xy, common, tail, pass_builder,
                stage_plan=_moment_stage_plan,
            )
            from common.collectives import device_put_process_local_cached
            rep0 = NamedSharding(mesh_xy, P())
            for p, (k_p, fix_p, shape) in enumerate(passes):
                carry = _group_zeros(mesh_xy, shape)
                p_d = device_put_process_local_cached(np.int32(p), rep0)
                carry = execute(k_p, common + tuple(fix_p) + tail + (carry, p_d),
                                "moment_correlation", runtime_bytes=eff_scratch)
                bank.put(p, order(carry), outputs)
                del carry
            bank.commit()
            ledger.live_stages = live
        except BaseException:
            bank.release(suppress_error=True)
            raise
        receipt["correlation_count"] += n_nodes
        receipt["moment_stream"] = dict(
            bank.receipt(), passes=len(bank.shapes), nodes=n_nodes,
            q_batches=n_batch, width=int(width), **(extra or {}))
        return bank, finish

    # Reuse the already-compiled direct frequency stream (node_poly=True) for
    # BOTH charge and photon when its carry fits in device room and its band
    # intervals enclose the exact moment weights (saves a 153 KB second
    # jit_integrate compile and shares _MemberRows carry shape).
    if can_reuse and cached["n_outputs"] >= n_out:
        import minimax
        cap = minimax.RESPONSE_NODE_CAPACITY
        mom_ranges = _effective_moment_band_ranges(f, u, erel)
        cbr = cached["band_ranges"]
        n_dim = int(meta.mu_basis.n_packed) if vertex is None else int(vertex.n)
        carry_bytes = cached["n_outputs"] * nq * (16 * n_dim * n_dim // mesh_xy.size)
        if (n_nodes <= cap and mom_ranges is not None
                and (cbr is None or all(a >= c and b <= d for (a, b), (c, d) in zip(mom_ranges, cbr)))
                and carry_bytes + reuse_batch_overhead <= ledger.room_bytes_per_rank(ledger.live_stages)):
            weights = np.zeros((2, cached["n_outputs"], cap), np.complex128)
            poly = np.zeros((2, 4, cap), np.complex128)
            idx = 0
            for o, (terms, scale) in enumerate(totals):
                for c, a, b in terms:
                    poly[0, a, idx] = 1.0
                    poly[1, b, idx] = -1j if scale == -1j else 1.0
                    weights[0, o, idx] = scale * pref * c
                    weights[1, o, idx] = -scale * pref * c
                    idx += 1
            times_d, weights_d, refs_d, poly_d = _direct_placed(
                mesh_xy, np.zeros(cap, np.complex128), weights,
                np.asarray([reference, reference], np.float64), poly)
            tail = (stream_weights(wfns, f, mesh_xy, dtype=np.float64),
                    stream_weights(wfns, u, mesh_xy, dtype=np.float64), refs_d, poly_d)
            kernel, fixed = response_stream(
                wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(qids), n_outputs=cached["n_outputs"],
                pair_mode="direct", bank_carry=True, ordered=ordered, vertex=vertex,
                band_ranges=cbr, node_poly=True)
            return _run_device_reuse(
                carry_bytes,
                lambda: execute(kernel, (times_d, weights_d) + tuple(fixed) + tail
                                + (_group_zeros(mesh_xy, (cached["n_outputs"], nq, n_dim, n_dim)),),
                                "moment_correlation", runtime_bytes=scratch),
                passes_count=1)

    if vertex is None:
        from common.collectives import device_put_process_local_cached
        from file_io.tangential_store import charge_representation
        from .subtile_stream import segment_blocks
        if not charge_representation(meta) or wfns.green_parent is None:
            return None
        plan = _charge_moment_passes(wfns, meta, mesh_xy, ordered)
        if plan is None:
            return None
        mom_scratch = _stream_scratch(wfns, meta, mesh_xy, None, rows=int(plan.rows))
        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        n_dim = int(meta.mu_basis.n_packed)
        band_ranges = _moment_band_ranges(f, u)
        tail = (
            stream_weights(wfns, np.stack([f * erel**a for a in range(4)]), mesh_xy, dtype=np.float64),
            stream_weights(wfns, np.stack([u * erel**b for b in range(4)]), mesh_xy, dtype=np.float64),
            device_put_process_local_cached(np.asarray(pref, np.float64), NamedSharding(mesh_xy, P())),
        )
        if can_reuse:
            carry_bytes = n_out * nq * (16 * n_dim * n_dim // mesh_xy.size)
            if carry_bytes + reuse_batch_overhead <= ledger.room_bytes_per_rank(ledger.live_stages):
                kernel, fixed, _ = _charge_moment_kernel(
                    wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(qids), ordered=ordered,
                    band_ranges=band_ranges, stream_pass=False)
                return _run_device_reuse(
                    carry_bytes,
                    lambda: execute(kernel, (*fixed, *tail), "moment_correlation", runtime_bytes=mom_scratch),
                    passes_count=len(plan.passes), extra=dict(unique_greens=8))
        seg_list = tuple(segment_blocks(plan, p, n_dim // py)[1:] for p in range(len(plan.passes)))
        kernel, fixed, _ = _charge_moment_kernel(
            wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(qids), ordered=ordered,
            band_ranges=band_ranges, stream_pass=True)
        return _run_streamed_bank(
            seg_list, (n_dim // px, n_dim // py), (), tail,
            lambda _p: (kernel, fixed), finish=None, extra=dict(unique_greens=8),
            scratch_bytes=mom_scratch)

    segments = stream_segments(wfns, meta, mesh_xy, len(qids), vertex)
    if segments is None:
        return None

    lower, upper, columns = [], [], []
    for o, (terms, scale) in enumerate(totals):
        for c, a, b in terms:
            lower.append(f * erel ** a)
            upper.append((-1j if scale == -1j else 1.) * u * erel ** b)
            column = np.zeros((2, len(totals)), np.complex128)
            column[:, o] = scale * pref * c * np.asarray([1., -1.])
            columns.append(column)
    rep1, rep0 = NamedSharding(mesh_xy, P(None)), NamedSharding(mesh_xy, P())
    common = (device_put_process_local(np.zeros(n_nodes, np.complex128), rep1),
              device_put_process_local(np.ascontiguousarray(np.stack(columns, axis=-1)), rep0))
    tail = (stream_weights(wfns, np.stack(lower), mesh_xy, dtype=np.complex128),
            stream_weights(wfns, np.stack(upper), mesh_xy, dtype=np.complex128),
            device_put_process_local(np.asarray([reference, reference], np.float64), rep0))
    return _run_streamed_bank(
        segments[0], segments[1], common, tail,
        lambda p: response_stream(
            wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(qids), n_outputs=n_out, pair_mode="direct",
            bank_carry=True, ordered=ordered, vertex=vertex, stream_pass=p),
        finish=segments[2])


def compute_moment_bank(wfns, meta, config, *, mesh_xy, sym, bank_io,
                        vertex=None, contact=None, direct_head=None):
    """Stage B: six exact correlations, physical recurrence, scratch write."""
    from file_io.tangential_store import write_tangential_bank
    state = response_weights(wfns, meta)
    header, qids, census = _bank_context(wfns, meta, sym, bank_io, mesh_xy, census=state[-1])
    receipt = _receipt("moments", census, bank_io)
    if not bool(sym.trs_allowed):
        # M1/M3 are the 1/s and 1/s^2 coefficients; the odd channel starts at
        # 1/z^3, so the same six correlations stay exact on an ordered bank.
        receipt["ordered"] = True
    _moment_stage_plan = _stage_plan_mod.plan_stage_memory(
        "response_bank.moment_bank", mesh_xy=mesh_xy, host_budget_override=0,
    )
    execute = _bank_execution(
        meta, mesh_xy, receipt, config,
        photon=vertex is not None, stage_plan=_moment_stage_plan,
    )
    ledger = meta.tangential_capacity
    ambient = ledger.live_stages
    started = time.monotonic()
    n = meta.mu_basis.n_packed if vertex is None else vertex.n
    face_bytes = 16*n**2 // mesh_xy.size
    # Two totals, next correlation, arithmetic temporaries and bounded H/solve.
    ordered = vertex is not None or not bool(sym.trs_allowed)
    _, _, moments, receipt["algebra"] = response_algebra(meta, config,
        mesh_xy=mesh_xy, n=n, ordered=ordered, photon=vertex is not None)
    support_policy = (header["recipe"].get("tail_compression") or {}).get("physical_support")
    if support_policy is not None:
        from .tangential_ordered_support import POLICY, bounds, norm_program, transition_span
        if support_policy != POLICY or not ordered or vertex is not None:
            raise ValueError("ordered_optical support policy requires ordered scalar charge moments")
        energy, occ = state[:2]
        n_band = census["band_stop"] - census["band_start"]
        gap = transition_span(energy[:, :n_band], occ[:, :n_band])
        support_rows = {}
        receipt["physical_support"] = dict(policy=POLICY, rows=support_rows)
    del state

    def record_support(x0, x1):
        norm = np.asarray(execute(norm_program(mesh_xy), (x0, x1), "support_norm"))
        ids = qids[q0:q1]
        for q, (a, b), upper in zip(ids, norm, bounds(gap, norm), strict=True):
            support_rows[str(int(q))] = dict(transfer_ry=gap, bare_0_upper_ry=float(a),
                                             bare_1_upper_ry2=float(b), upper_ry=float(upper))

    # Every parent's totals in one stream (correlations outer would repeat each
    # correlation's Greens and kconv calls per q batch); a bank partly written
    # by an earlier attempt and a backend without the row-pass engine take the
    # per-batch correlations.  A streamed batch holds its totals and the next
    # batch's (read ahead), H, the Dyson outputs and its temporaries (3 faces
    # per total plus 4 per parent; the four-current read's canonical copy one
    # more per total); a correlated batch two totals, the next correlation,
    # arithmetic temporaries and bounded H/solve.
    n_total = 4 if ordered else 2
    streamed = finish = None
    streamed_per_q = (3 if vertex is None else 4) * n_total + 4
    # A batch's outputs are (per_q·w + 16) faces; its Dyson runs in the dense layout.
    moment_room = int(ledger.room_bytes_per_rank(ambient))
    moment_width = lambda per_q: parent_span(
        len(qids), layer=_parent_layer(receipt, mesh_xy),
        parent_bytes=per_q * face_bytes, fixed_bytes=16 * face_bytes,
        room_bytes=moment_room,
    )
    if not np.asarray(header["moment_written"]).any():
        qwidth = moment_width(streamed_per_q)
        with timing.section("bank.moment_stream"):
            stream_started = time.monotonic()
            streamed = streamed_moment_totals(wfns, meta, mesh_xy=mesh_xy, qids=qids,
                width=qwidth, execute=execute, ordered=ordered, receipt=receipt,
                root=bank_io["root"], vertex=vertex)
            if streamed is not None:
                streamed, finish = streamed
            receipt["seconds"]["moment_stream"] = time.monotonic() - stream_started
    try:
        per_q = streamed_per_q if streamed is not None else (12 if ordered else 8)
        if streamed is None:
            qwidth = moment_width(per_q)
        receipt["q_width"] = int(qwidth)
        receipt["q_batches"] = [[q0, min(q0 + qwidth, len(qids))] for q0 in range(0, len(qids), qwidth)]
        # A batch's read-back and split run in turn beside the same residents: one part, the larger.
        direct_moments = isinstance(streamed, _DirectMomentCarrier)
        runs = (None if streamed is None or direct_moments else streamed.reader(
            [(j * n_total, (j + 1) * n_total) for j in range(len(receipt["q_batches"]))],
            run=partial(_run_priced, label="moment correlations")))
        # The q batches in their own section. Each program a batch runs is priced by its own
        # executable in its dispatch section (bank.dispatch.coulomb_sqrt, .moment_dyson); the
        # batch's ledger row admits its outputs and is no price of this section.
        q_batches = receipt["q_batches"]
        with timing.section("bank.moment_batches"):
            moment_prog = None
            if q_batches:
                moment_prog = LoopProgress(
                    len(q_batches),
                    title="response moments M1/M3",
                    item_name="q-batch",
                    max_updates=min(len(q_batches), 10),
                    quiet_single=True,
                )
                moment_prog.start()
            _moment_coulomb_plan = (
                _moment_stage_plan
                if (
                    "photon_v" not in bank_io
                    and (not np.asarray(header["moment_written"]).all() or support_policy is not None)
                )
                else None
            )
            for q0 in range(0,len(qids),qwidth):
                q1 = min(q0+qwidth,len(qids))
                ledger.live_stages = ambient
                name,_ = _reserve(meta,"bank_outputs_moments",(per_q*(q1-q0)+16)*face_bytes, book=False)
                ledger.live_stages = ambient+(name,)
                complete = np.asarray(header["moment_written"])[q0:q1].all()
                if complete and support_policy is not None:
                    # A partially completed bank can resume without its atomically
                    # committed per-q support receipt. Its stored Mj are *dressed*.
                    # Recover only the three equal-time terms in bare O0 and A0;
                    # the completed four physical moment arrays stay untouched.
                    with _moment_phase(receipt, "support_recovery"):
                        h, _, _ = _coulomb_batch(
                            meta, config, bank_io, mesh_xy, (q0, q1), execute,
                            need_inv=False, wfns=wfns,
                            stage_plan=_moment_coulomb_plan,
                        )
                        a0, o0, _ = exact_bare_moments(wfns, meta, mesh_xy=mesh_xy, q_ids=tuple(qids[q0:q1]),
                                                       execute=execute, ordered=True, first_pair_only=True)
                        record_support(execute(moments.term, (h, o0), "moment_dyson"),
                                       execute(moments.term, (h, a0), "moment_dyson"))
                        del h, o0, a0
                        receipt["correlation_count"] += 3
                if not complete:
                    # The roots first: their factorization runs beside no total.
                    with _moment_phase(receipt, "coulomb"):
                        h, hi, ranks = _coulomb_batch(
                            meta, config, bank_io, mesh_xy, (q0, q1), execute,
                            need_inv=False, wfns=wfns,
                            stage_plan=_moment_coulomb_plan,
                        )
                        del hi
                    with _moment_phase(receipt, "correlations"):
                        if direct_moments:
                            totals = streamed.take_batch(q0, q1)
                            a0, a1, o0, o1 = totals if ordered else (*totals, None, None)
                            del totals
                        elif runs is not None:
                            run = next(runs)
                            totals = _batch_totals(run, finish, _moment_batch_split(mesh_xy, n_total, q1 - q0))
                            del run
                            a0, a1, o0, o1 = totals if ordered else (*totals, None, None)
                            del totals
                        elif ordered:
                            a0, a1, o0, o1, _ = exact_bare_moments(wfns, meta, mesh_xy=mesh_xy,
                                q_ids=tuple(qids[q0:q1]), execute=execute, ordered=True, vertex=vertex)
                        else:
                            a0, a1, _ = exact_bare_moments(wfns, meta, mesh_xy=mesh_xy,
                                                      q_ids=tuple(qids[q0:q1]), execute=execute)
                        # The batch's totals finish here, so their device time is theirs.
                        timing.stage_wait((a0, a1) + ((o0, o1) if ordered else ()))
                    if _bank_strict_diagnostics(config):
                        with _moment_phase(receipt, "diagnostics"):
                            _check_bare_hermitian(mesh_xy, q0, receipt, A0=a0, A1=a1)
                    operands = (h,a0,a1,o0,o1) if ordered else (h,a0,a1)
                    with _moment_phase(receipt, "dyson"):
                        result = (ordered_moments(moments, execute, *operands,
                                                  support=record_support if support_policy is not None else None) if ordered and vertex is None
                                  else execute(moments, operands + (() if vertex is None else (contact,)),
                                               "moment_dyson"))
                        timing.stage_wait(result)
                    names = (("constant", "M0", "M1", "M2", "M3") if vertex is not None else
                             (("M0", "M1", "M2", "M3") if ordered else ("M1", "M3")))
                    values = dict(zip(names,result))
                    if direct_head is not None and q0 == 0:
                        if int(qids[0]) != 0:
                            raise ValueError("GATE photon_direct_gamma_parent: Γ is not the first q parent")
                        from .photon_direct_head import add_direct_gamma_field
                        for name, coefficient in (("constant", direct_head["constant"]),
                                *((f"M{i}", direct_head["moments"][i]) for i in range(4))):
                            values[name] = add_direct_gamma_field(values[name], coefficient,
                                gamma_vectors=direct_head["gamma_vectors"],
                                layout=bank_io["photon_layout"], mesh=mesh_xy)
                    if ordered and _bank_strict_diagnostics(config):
                        with _moment_phase(receipt, "diagnostics"):
                            _record_odd_moments(q0, *(values[name] for name in ("M0", "M1", "M2", "M3")),
                                                receipt)
                    # One write for a fresh batch; partial restarts group identical
                    # commit masks so no already committed field is overwritten.
                    marked = np.asarray(header["moment_written"], bool)[q0:q1]
                    edges = np.r_[0, 1+np.flatnonzero(np.any(marked[1:] != marked[:-1],axis=1)), q1-q0]
                    fields = ("M1", "M3", "M0", "M2", "constant")[:marked.shape[1]]
                    for lo,hi in zip(edges[:-1],edges[1:]):
                        if marked[lo].all():
                            continue
                        span = (int(q0+lo),int(q0+hi))
                        full_q = (int(lo) == 0 and int(hi) == int(q1 - q0))
                        io_started = time.monotonic()
                        header = write_tangential_bank(bank_io["path"], q_span=span,
                            **{name: (values[name] if full_q else _q_span_slice(values[name], int(lo), int(hi), mesh_xy))
                               for i,name in enumerate(fields) if not marked[lo,i]},
                            meta=meta, expected_identity=bank_io["identity"], mesh_xy=mesh_xy)
                        receipt["seconds"]["io"] = receipt["seconds"].get("io",0.)+time.monotonic()-io_started
                        receipt["batches"].append(dict(q_span=span,support_ranks=ranks[lo:hi]))
                    del h,a0,a1,operands,result,values
                    if ordered:
                        del o0,o1
                    if runs is None and not direct_moments:
                        receipt["correlation_count"] += 10 if ordered else 6
                if moment_prog is not None:
                    moment_prog.step()
            if moment_prog is not None:
                moment_prog.finish()
        if streamed is not None:
            for key, value in streamed.seconds.items():
                receipt["seconds"]["moment_stream_" + key] = value
            streamed.release()
            streamed = None
    finally:
        if streamed is not None:
            streamed.release(suppress_error=True)
    ledger.live_stages = ambient
    receipt["completion"] = bool(np.asarray(header["moment_written"]).all())
    return _finish_receipt(receipt,meta,header,started)


def _self_negative(q_full, meta):
    """True where q = -q on the canonical C-ordered full grid (a TRIM parent)."""
    grid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    return all((2*int(i)) % n == 0 for i, n in zip(np.unravel_index(q_full, grid), grid))


@jax.jit
def _census_scalars(chi, w, w_even):
    def mx(a):
        return jnp.max(jnp.abs(a))
    sym = 0.5*(chi + chi.T)
    odd = 0.5*(chi - chi.T)
    return jnp.stack([mx(odd)/mx(sym),
                      jnp.linalg.norm(odd)/jnp.linalg.norm(sym),
                      mx(chi - chi.conj().T)/mx(chi),
                      mx(w - w.conj().T)/mx(w),
                      mx(w_even - w_even.conj().T)/mx(w_even),
                      mx(w - w.T)/mx(w)])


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
            return (jnp.linalg.norm(a-transpose_xy(a, mesh)) /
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


def _tr_odd_census(receipt, solve_value, h, chi, value, z, q_full):
    """Measure the time-reversal-odd channel of an ordered bank at q = -q.

    At a self-negative q an imaginary-axis chi0 is real, and its transpose-
    antisymmetric part is the odd channel. Records that part against the
    symmetric part (max and Frobenius), the Hermiticity of the ordered
    W = V + Wc, of the even-route W from the symmetric part through the same
    Coulomb root and Dyson algebra, and max|W - W^T|/max|W|. Scalars only;
    every rank computes, rank 0 prints one line per sample. Runs only under
    ``sigma_freq_debug_output``: no gate reads it, and its extra Dyson solve
    per imaginary sample is debug work (owner rule: none in the prefactor).
    """
    imaginary = np.flatnonzero(np.real(np.asarray(z)) == 0.0)
    if not imaginary.size:
        return
    v = (h @ h)[0]
    names = ("chi_odd_max_rel", "chi_odd_fro_rel", "chi_hermiticity_rel",
             "w_hermiticity_rel", "w_even_route_hermiticity_rel", "w_transpose_rel")
    # The Dyson owner requires face-sharded [1,n,n] operands.
    from common.collectives import xy_tile_mesh
    symmetric = _symmetric_part(xy_tile_mesh(chi), h.sharding)
    for s in imaginary.tolist():
        sym = symmetric(chi[s:s+1])
        w_even = v + solve_value(h, sym)[0]
        values = np.asarray(_census_scalars(chi[s], v + value[s], w_even), dtype=np.float64)
        row = dict(q_full=q_full, z_ry=[float(z[s].real), float(z[s].imag)],
                   **{k: float(x) for k, x in zip(names, values)})
        receipt.setdefault("tr_odd_census", []).append(row)
        log.debug("TRBANK tr_odd_census " + " ".join(f"{k}={row[k]}" for k in row))


def response_groups(z, group_size):
    """Consecutive sample groups: imaginary axis by Im z, then the rest by Re z.

    Neighbouring samples need nearly the same exponentials, so a group costs
    about as many Green pairs as its hardest member.
    """
    order = sorted(range(len(z)), key=lambda i: (z[i].real != 0.,
                   z[i].real if z[i].real != 0. else z[i].imag))
    return [order[i:i+group_size] for i in range(0, len(order), group_size)]


#: Stands in a request's attempt table for a node whose attempt raised: the
#: walk stops there, and the refusal is raised only if the serial walk reaches it.
_REFUSED = object()


#: An idle process's speculative attempt may run this many times the round's
#: longest needed load (Fe V2 replay simulation: P=8 28.9 s against 41.5 s
#: without it; P=2 and P=4 unchanged).
_IDLE_SPECULATION_SPAN = 1.5


def _attempt_cost(tree, node):
    """Relative wall of one whole-group attempt, per pencil route.

    Host LAPACK pencils: (size/1000)^3, +0.85 for one sample. The shift
    pencil's QR/SVD is ~size^3 per geometry; a one-sample attempt scans without
    the stagnation patience. Fitted on 21 Frontier attempts of the Fe V2 call
    (7 BLAS threads; 3.8 s*(size/1000)^3 + 3.3 s per one-sample node, rms 1.3 s
    against 1.9 s for size^3 alone).

    Device pencils (``tree.pencil`` set): the pencil runs ahead of the host
    scan, so the scan dominates: (size/1000)^3 + 1.9, +3.0 for one sample.
    Fitted on the 14 attempts of the Fe V2 walk on one MI250X GCD (1.05 s*
    (size/1000)^3 + 1.96 s + 3.17 s per one-sample node, rms 1.1 s against 1.8
    s for the host form; pool log rcgpu_ab1). Only the planner's balance reads
    it, never a rule.

    A warm node (an earlier map's rule on the same member set) is tried first
    on that rule's nodes: one projection pass and no pencil when it fits, so
    it costs 0 here (Fe 8^3 SC maps 1-3: 0.2-0.8 s, against 2.4 s modelled,
    whose speculation then outlasted the round's needed work by ~3 s).
    """
    if tree.warm(node):
        return 0.
    one = len(node) == 1
    if getattr(tree, "pencil", None) is not None:
        return (tree.size(node)/1000.)**3 + 1.9 + (3.0 if one else 0.)
    return (tree.size(node)/1000.)**3 + (0.85 if one else 0.)


def _rule_round(trees, known, world):
    """One round's attempts per process: the serial walks' next nodes, then speculation.

    Every process computes the same plan from the same ``known`` tables. The
    nodes the walks need now are placed longest-first on the least-loaded
    process; the round then lasts about the longest load ``T``. Untried
    descendants of those nodes, most likely needed first (the product of
    their undecided tried ancestors' pencil sizes over the largest, since a
    wider shared pencil fails more often), fill each process up to ``T``. A
    speculative attempt that the walk never reaches is discarded; it never
    changes a rule. Costs are :func:`_attempt_cost`. A process the round
    left idle may take one candidate up to :data:`_IDLE_SPECULATION_SPAN`
    times ``T``: on many processes the next level of the chain then starts a
    round early instead of waiting for its own.
    """
    need = [(i, node) for i, tree in enumerate(trees) for node in tree.pending(known[i])]
    if not need:
        return None
    cost = {}

    def estimate(i, node):
        if (i, node) not in cost:
            cost[i, node] = _attempt_cost(trees[i], node)
        return cost[i, node]
    load, plan = [0.]*world, [[] for _ in range(world)]
    for task in sorted(need, key=lambda t: -estimate(*t)):
        r = min(range(world), key=lambda r: (load[r], r))
        plan[r].append(task)
        load[r] += estimate(*task)
    if world > 1:
        span = max(load)
        wide = max(float(t.size(t.root)) for t in trees)
        candidates = []

        def descend(i, node, odds, depth):
            tree = trees[i]
            for half in getattr(tree, "speculative_children", tree.children)(node):
                if trees[i].tried(half):
                    if half not in known[i]:
                        candidates.append((-odds, depth, len(candidates), i, half))
                    elif known[i][half] is not None:
                        continue
                    descend(i, half, odds*min(1., trees[i].size(half)/wide), depth+1)
                else:
                    descend(i, half, odds, depth+1)
        for i, node in need:
            descend(i, node, min(1., trees[i].size(node)/wide), 1)
        for *_, i, node in sorted(candidates):
            r = min(range(world), key=lambda r: (load[r], r))
            if load[r] + estimate(i, node) <= span or (
                    not load[r] and estimate(i, node) <= _IDLE_SPECULATION_SPAN*span):
                plan[r].append((i, node))
                load[r] += estimate(i, node)
    return plan


def _gather_group_rules(requests, tree):
    """Build every request's rule tree across hosts; replicate the small rules.

    ``tree(members)`` is the request's ``minimax.ResponseGroupTree``. Its
    serial walk is a chain of whole-group attempts, each a pure function of
    its node (one machine class, pinned BLAS threads; with device pencils, one
    device class), so any process may
    evaluate any attempt: rounds of attempts (:func:`_rule_round`) run on all
    processes, cross hosts as data, and every process walks the same tables
    to the serial walk's rules, byte for byte (one list per request). Refusals
    cross as data and are raised only where the serial walk would raise them.
    """
    import pickle
    from common.collectives import all_gather_processes, process_count, process_rank
    rank, world = int(process_rank()), int(process_count())
    trees = [tree(members) for members in requests]
    known = [dict() for _ in trees]
    errors = [dict() for _ in trees]
    while (plan := _rule_round(trees, known, world)) is not None:
        # A device pencil source compiles the round's shapes here, on every
        # rank in the same order (cross-rank compile agreement), each rank's
        # first attempt first; the attempts below, which differ per rank, then
        # only execute. Only the round's shapes: compiles share the rank's
        # cores with the host scans.
        for i, t in enumerate(trees):
            prepare = getattr(getattr(t, "pencil", None), "prepare", None)
            if prepare is not None:
                prepare([shape for position in range(max(map(len, plan)))
                         for tasks in plan if position < len(tasks) and tasks[position][0] == i
                         for shape in t.pencil_shapes(tasks[position][1])])
        local = []
        for i, node in plan[rank]:
            try:
                local.append((i, node, trees[i].attempt(node), None))
            except Exception as error:  # refusals cross hosts as data, then raise
                local.append((i, node, None, f"{type(error).__name__}: {error}"))
        if world == 1:
            shards = [local]
        else:
            payload = np.frombuffer(pickle.dumps(local, protocol=pickle.HIGHEST_PROTOCOL), np.uint8)
            lengths = np.asarray(all_gather_processes(np.asarray(payload.size, np.int32)), np.int64).reshape(-1)
            max_len = int(lengths.max())
            # Keep every gather strictly inside common.collectives' 64 KiB host KV
            # window so bank.rule_construction never triggers GPU device_put + XLA compile.
            chunk_bytes = max(1, 65536 // world)
            if max_len == 0:
                shards = [[] for _ in range(world)]
            elif max_len <= chunk_bytes:
                padded = np.zeros(max_len, np.uint8)
                padded[:payload.size] = payload
                gathered = np.asarray(all_gather_processes(padded), np.uint8)
                shards = [pickle.loads(np.ascontiguousarray(gathered[r, :int(n)]).tobytes())
                          for r, n in enumerate(lengths)]
            else:
                chunks_per_rank = [[] for _ in range(world)]
                for off in range(0, max_len, chunk_bytes):
                    width = min(chunk_bytes, max_len - off)
                    buf = np.zeros(width, np.uint8)
                    if off < payload.size:
                        take = min(width, payload.size - off)
                        buf[:take] = payload[off:off + take]
                    part = np.asarray(all_gather_processes(buf), np.uint8)
                    for r in range(world):
                        chunks_per_rank[r].append(part[r])
                shards = [pickle.loads(np.concatenate(chunks_per_rank[r])[:int(n)].tobytes())
                          for r, n in enumerate(lengths)]
        for shard in shards:
            for i, node, rules, error in shard:
                known[i][node] = _REFUSED if error is not None else rules
                if error is not None:
                    errors[i][node] = error
    out = []
    for i, t in enumerate(trees):
        attempts = {node: got for node, got in known[i].items() if got is not _REFUSED}
        refused = [node for node in t.pending(attempts) if node in errors[i]]
        if refused:
            raise ValueError(_response_fit_refusal(t, refused[0], errors[i][refused[0]]))
        out.append(t.rules(attempts))
    return out


def _response_fit_refusal(tree, node, error):
    """The deck-level refusal of a one-sample response fit (the service's text otherwise).

    The service refuses one bank sample whose complex-time fit over the chi0
    interval passes no acceptance; its sample sits at ``site + i*height`` of
    the tangential support. Measured on NiO (CONV_NIO T6, interval 4.3-379 eV,
    height 2.6 eV): the fit passes up to Re z = 67.0 eV and the mass gate
    refuses it from 67.7 eV, i.e. from Re z / Im z of about 26; height 3.0 eV
    admits sites to at least 78 eV.
    """
    if len(node) != 1 or "response exponential fit failed" not in error:
        return error
    z = complex(np.asarray(tree.z)[node[0]]) * RYD_TO_EV
    lo, hi = tree.lo * RYD_TO_EV, tree.hi * RYD_TO_EV
    gate = error.split("refused by: ", 1)[-1] if "refused by: " in error else "see below"
    return (
        f"GATE tangential_response_fit: got: the W bank sample z = {z.real:.3f} + "
        f"{z.imag:.3f}i eV (Re z / Im z = {z.real / z.imag:.1f}) over the chi0 interval "
        f"[{lo:.3f}, {hi:.3f}] eV, refused by the {gate}; want: a support whose line "
        f"samples keep Re z / Im z below about 26 (NiO, 2.6 eV height: passes to 67.0 eV, "
        f"refused from 67.7 eV); why: this sample's W(z) has no accepted exponential "
        f"rule, so the run cannot build W. The resolver puts its top line site near the "
        f"highest Sigma read, so a wider QP window raises it. Fix: "
        f"sigma_w_support_sites_ev = \"<line eV> | <imaginary eV> | <height eV>\": "
        f"the ladder of a narrower window that ran (its Sigma reads above the top site "
        f"then use the pole model's extrapolation), or a line height of at least "
        f"{z.real / 25.0:.2f} eV for this site. Service text: {error}")


#: The energy pad (eV) of a held SC response plan: the rule interval and the
#: compiled band bounds of the direct stream are rebuilt only when the support
#: moves past it.
RESPONSE_HOLD_PAD_EV = 4.0


def response_support(wfns, meta, sample_plan, receipt, *, print_fn=print):
    """Occupation weights, transition interval, envelope and band support."""
    energy, f_raw, u_raw, ref_mom, _ = response_weights(wfns, meta)
    f, u, receipt["sample_activity"] = response_sample_weights(f_raw, u_raw)
    refs = np.array([energy[f != 0].max(), energy[u != 0].min()])
    lo, hi = refs[1]-refs[0], float(energy[u != 0].max()-energy[f != 0].min())
    mu = sample_plan["census"]["mu_ry"]
    decay_rate, amplitude = response_occupation_envelope(energy, f, u, mu)
    from .greens_function_kernel import _phase_band_interval
    lo_band, hi_band = _phase_band_interval(np.stack((np.asarray(f), np.asarray(u))))
    # Enclose every parent's exact weight support. Fixed bounds share one
    # batched GEMM on the direct stream's band-complete ψ rows and remain safe
    # when a complex-time phase underflows.
    band_ranges = tuple((int(lo.min()), int(hi.max())) for lo, hi in zip(lo_band, hi_band))
    # When exact moment weights above float64 rounding add at most a few tail
    # bands (smeared metals), enclose them now (zero weights add no value) so
    # compute_moment_bank reuses the compiled direct stream instead of compiling
    # a second 153 KB jit_integrate kernel.
    eff_ranges = _effective_moment_band_ranges(f_raw, u_raw, energy - ref_mom)
    if eff_ranges is not None:
        widened = tuple((min(a, c), max(b, d)) for (a, b), (c, d) in zip(band_ranges, eff_ranges))
        if all((wb - wa) - (b - a) <= 8 for (a, b), (wa, wb) in zip(band_ranges, widened)):
            band_ranges = widened
    # SC: the bounds are compiled into the stream, so they are held across maps
    # with the response rule's own energy pad and widened only when the support
    # leaves them. Bands outside the support carry exact-zero weight, so a held
    # wider interval is the same product.
    session = getattr(meta, "tangential_response_rules", None)
    if session is not None:
        held = session.get("band_ranges")
        if held is None or any(a < c or b > d for (a, b), (c, d) in zip(band_ranges, held)):
            pad = RESPONSE_HOLD_PAD_EV / RYD_TO_EV
            hi_f = int(np.flatnonzero(energy.min(axis=0) <= energy[f != 0].max() + pad).max()) + 1
            lo_u = int(np.flatnonzero(energy.max(axis=0) >= energy[u != 0].min() - pad).min())
            padded = ((band_ranges[0][0], max(band_ranges[0][1], hi_f)),
                      (min(band_ranges[1][0], lo_u), band_ranges[1][1]))
            if held is not None:
                padded = tuple((min(a, c), max(b, d)) for (a, b), (c, d) in zip(padded, held))
            session["band_ranges"] = padded
        band_ranges = session["band_ranges"]
    log.debug(f"Response occupied/empty band intervals: {band_ranges} of {f.shape[-1]}")
    support = dict(f=f, u=u, refs=refs, lo=lo, hi=hi, mu=mu, decay_rate=decay_rate,
                   amplitude=amplitude, band_ranges=band_ranges)
    spec = getattr(meta, "tangential_response_blocks", None)
    if spec is not None:
        # The TD refit only (tdagw.dynsig.spm_screening): chi0 as four blocks on the
        # same stream; the band bounds above enclose every block's weights.
        support["blocks"] = response_blocks(energy, f, u, spec["active"])
    return support


#: The TD refit's chi0 pair blocks (hole space x electron space): F the frozen
#: bands (occupations 0/1 throughout), A the active range.  Only AA crosses zero.
RESPONSE_BLOCKS = ("FF", "FA", "AF", "AA")


def response_blocks(energy, f, u, active):
    """chi0 as four (hole x electron) blocks, each with its own transition interval.

    ``active`` = (a0, a1): the active bands A (0-based, half-open, on the band
    axis of ``energy``); F is every other live band and must hold 0/1
    occupations.  Hole weights are f (G^<), electron weights u = 1 - f (G^>),
    as on the one-block path; a block's weights are f and u masked to its
    hole and electron bands, so sum_b f_b u_b^T = f u^T exactly.  Each block's
    interval and references come from band energies only (F's occupied bands
    as holes and empty bands as electrons, every A band on both sides), never
    from the populations, so its rule is built once and held for the run
    (:func:`response_quadrature`).  FF, FA and AF must be strictly positive;
    AA, on [-span_A, +span_A], is the one crossing block (no occupation
    envelope: decay rate 0).  A block without hole or electron bands is dropped.
    """
    a0, a1 = (int(x) for x in active)
    band = np.arange(energy.shape[1])[None, :]
    live = (f != 0) | (u != 0)
    inside = (band >= a0) & (band < a1)
    A, F = inside & live, ~inside & live
    if not (0 <= a0 < a1 <= energy.shape[1]) or not np.any(A):
        raise ValueError(f"GATE response_blocks_active: got active bands [{a0}, {a1}) of "
                         f"{energy.shape[1]}; want a nonempty range of live chi0 bands")
    bad = F & (((f != 0) & (f != 1)) | ((u != 0) & (u != 1)))
    if np.any(bad):
        k, b = (int(x[0]) for x in np.nonzero(bad))
        raise ValueError("GATE response_blocks_frozen_fractional: got a fractional occupation "
                         f"f = {f[k, b]:.6g} on frozen band {b} (k row {k}) outside the active "
                         f"bands [{a0}, {a1}); want 0/1 on every frozen band; why: the frozen "
                         "blocks' rules are positive-interval rules built once for the run")
    holes, electrons = dict(F=F & (f == 1), A=A), dict(F=F & (u == 1), A=A)
    out = []
    for name in RESPONSE_BLOCKS:
        h, e = holes[name[0]], electrons[name[1]]
        if not np.any(h) or not np.any(e):
            continue
        refs = np.array([energy[h].max(), energy[e].min()])
        lo, hi = float(refs[1] - refs[0]), float(energy[e].max() - energy[h].min())
        if name != "AA" and not lo > 0:
            raise ValueError(f"GATE response_blocks_interval: got the {name} block's interval "
                             f"[{lo*RYD_TO_EV:.6g}, {hi*RYD_TO_EV:.6g}] eV with active bands "
                             f"[{a0}, {a1}); want lo > 0 (a band gap between A and F on that "
                             "side); fix: widen the active range to the next gap")
        out.append(dict(name=name, f=np.where(h, f, 0.), u=np.where(e, u, 0.), refs=refs,
                        lo=lo, hi=hi))
    return out


def _block_quadrature(meta, sample_plan, receipt, support, *, group_size, print_fn=print):
    """Every block's rule (held for the run) and the evaluation groups that add the blocks.

    A block's rule is built once on every sample (decay rate 0, its own
    interval and gauge reference; minimax ``panels`` for a sample whose pencil
    fails) and held in the block spec (``meta.tangential_response_blocks
    ["held"]``) while its interval and the samples are unchanged.  An
    evaluation group is at most ``group_size`` samples in the one-block order
    (:func:`response_groups`); its passes are every block rule group with a
    member in it, that rule's weights placed at the group's slots (zeros
    elsewhere), so every pass runs the one stream program into the group's
    one carry (:func:`integrate_response_group`).
    """
    import minimax
    from .sigma_box_plan import snap_outward
    from .response_pencil import response_pencil_source
    spec = meta.tangential_response_blocks
    held = spec.setdefault("held", {})
    z = bank_points(sample_plan)
    rel_tol = float(sample_plan["bank_rule_tolerance"])
    pencil = response_pencil_source()
    blocks, plans, reused = support["blocks"], [], []
    for blk in blocks:
        lo, hi = snap_outward(blk["lo"], 1., -1), snap_outward(blk["hi"], 1., +1)
        old = held.get(blk["name"])
        keep = (old is not None and old["lo"] == lo and old["hi"] == hi
                and old["rel_tol"] == rel_tol and np.array_equal(old["z"], z))
        if not keep:
            def tree(members, lo=lo, hi=hi):
                return minimax.ResponseGroupTree(lo, hi, z[members], rel_tol=rel_tol,
                                                 decay_rate=0., pencil=pencil, panels=True)
            requests = response_groups(z, len(z))
            with timing.section("bank.rule_construction", announce=True):
                rule_groups = [dict(rule, members=[members[m] for m in rule["members"]])
                               for members, rules in zip(requests, _gather_group_rules(requests, tree))
                               for rule in rules]
            held[blk["name"]] = old = dict(name=blk["name"], lo=lo, hi=hi, z=z, rel_tol=rel_tol,
                                           reference=lo, rule_groups=rule_groups)
        plans.append(old)
        reused.append(keep)
    order = response_groups(z, len(z))[0]
    groups = []
    for a in range(0, len(order), group_size):
        members = order[a:a+group_size]
        slot = {m: i for i, m in enumerate(members)}
        passes = []
        for b, plan in enumerate(plans):
            for rule in plan["rule_groups"]:
                rows = [(slot[m], j) for j, m in enumerate(rule["members"]) if m in slot]
                if rows:
                    passes.append(dict(block=b, rule=rule, rows=rows))
        error = np.zeros((len(members), 2, 2))
        mass = np.zeros((len(members), 2, 2))
        for p in passes:
            for i, j in p["rows"]:
                error[i] += p["rule"]["sampled_error"][j]
                mass[i] = np.maximum(mass[i], p["rule"]["coefficient_mass"][j])
        groups.append(dict(members=members, passes=passes,
                           count=int(sum(p["rule"]["count"] for p in passes)),
                           sampled_error=error, coefficient_mass=mass))
    receipt["rule_provider"] = ("minimax shared-node group fits per chi0 block (FF, FA, AF positive; "
                                "AA crossing, decay rate 0; closed-form panels where a pencil fails)")
    receipt["rule"] = dict(
        interval_ry=[min(p["lo"] for p in plans), max(p["hi"] for p in plans)],
        group_size=group_size, decay_rate_ry_inv=0., occupation_amplitude=1., reused=all(reused),
        blocks=[dict(name=p["name"], interval_ry=[p["lo"], p["hi"]], reused=r,
                     nodes=int(sum(g["count"] for g in p["rule_groups"])),
                     groups=[dict(members=[int(m) for m in g["members"]], count=int(g["count"]),
                                  panel=g.get("panel"), sampled_error=g["sampled_error"].tolist())
                             for g in p["rule_groups"]])
                for p, r in zip(plans, reused)],
        groups=[dict(members=[int(m) for m in g["members"]], count=g["count"], passes=len(g["passes"]),
                     sampled_error=g["sampled_error"].tolist()) for g in groups])
    receipt["nodes"] = int(sum(g["count"] for g in groups))
    for p, r in zip(plans, reused):
        log.debug(f"Response block {p['name']}: interval (eV) [{p['lo']*RYD_TO_EV:.8g}, "
                 f"{p['hi']*RYD_TO_EV:.8g}], {len(p['rule_groups'])} rule group(s), "
                 f"{sum(g['count'] for g in p['rule_groups'])} nodes; "
                 + ("held" if r else "constructed"))
    log.debug(f"Response quadrature: {len(z)} samples in {len(groups)} evaluation group(s) "
             f"(planned size {group_size}), {sum(len(g['passes']) for g in groups)} block passes, "
             f"{receipt['nodes']} total Green-pair evaluations")
    return dict(plan=None, groups=groups, slots=group_size, f=support["f"], u=support["u"],
                refs=support["refs"], band_ranges=support["band_ranges"],
                blocks=[dict(name=blk["name"], f=blk["f"], u=blk["u"], refs=blk["refs"],
                             reference=plan["reference"]) for blk, plan in zip(blocks, plans)])


def response_quadrature(meta, sample_plan, receipt, support, *, group_size, print_fn=print,
                        requests=None, rule_options=None):
    """Plan the shared complex-time rule on every sample; replicate small rules.

    Each node is ONE Green-pair evaluation that serves every member's forward
    and reverse orientation (see ``minimax.response_group_rules``).  The rule
    is fitted on the requested samples. A fresh compact, insulating bank can
    coalesce a costly line when all sample rows fit. Held rules keep their
    time nodes when memory changes. Evaluation streams at most
    ``group_size`` members per pass (``groups``).  A support with ``blocks``
    (the TD refit) takes :func:`_block_quadrature`.

    ``requests`` (default: every sample in one request, the bank's own) lists
    the member sets the rule trees are built on, one tree each (the CD memory
    windows, ``gw.cd.chi0_rules``); samples in no request get no rule.
    ``rule_options`` (``capacity``, ``max_kappa``) go to
    ``minimax.ResponseGroupTree``; a non-default capacity builds on the host
    pencils. The bank passes neither.
    """
    if "blocks" in support:
        if requests is not None or rule_options is not None:
            raise ValueError('the TD refit block quadrature takes no requests or rule_options')
        return _block_quadrature(meta, sample_plan, receipt, support,
                                 group_size=group_size, print_fn=print_fn)
    import minimax
    from .sigma_box_plan import snap_outward
    from .tangential_recipe import SHARED_LINE_TIME_RULE
    z = bank_points(sample_plan)
    f, u, refs = support["f"], support["u"], support["refs"].copy()
    mu = support["mu"]
    # Rule and reuse decision are functions of grid cells, not of the exact
    # support: a round-off change otherwise flips reuse and moves SC eqp.
    lo, hi = snap_outward(support["lo"], 1., -1), snap_outward(support["hi"], 1., +1)
    decay_rate = snap_outward(support["decay_rate"], 1., -1)
    amplitude = snap_outward(support["amplitude"], 1., +1)
    session = getattr(meta, "tangential_response_rules", None)
    old = None if session is None else session.get("frequency")
    metallic = sample_plan["census"]["partial_at_mu"]
    packet_rule = sample_plan.get("response_time_rule") if requests is None and not rule_options else None
    requests = (response_groups(z, len(z)) if requests is None
                else [[int(m) for m in members] for members in requests])
    options = dict(rule_options or {})
    # Packet slots only batch evaluation. Accuracy, requested members and construction gates
    # determine which scalar rows were certified and belong to the held rule.
    rule_request = (float(sample_plan["bank_rule_tolerance"]), tuple(map(tuple, requests)), options)
    if packet_rule:
        rule_request += (packet_rule,)
    same_request = old is not None and old.get("rule_request") == rule_request
    failed = [] if old is None else [
        text for text, held in (
            (f"lo {old['lo']:.6g} -> {lo:.6g} Ry", old["lo"] <= lo),
            (f"hi {old['hi']:.6g} -> {hi:.6g} Ry", hi <= old["hi"]),
            (f"decay_rate {old['decay_rate']:.6g} -> {decay_rate:.6g} /Ry",
             old["decay_rate"] <= decay_rate),
            (f"amplitude {old['amplitude']:.6g} -> {amplitude:.6g}", old["amplitude"] >= amplitude),
            (f"metallic {old['metallic']} -> {metallic}", old["metallic"] == metallic),
            ("rule tolerance, member groups or options changed", same_request),
            (f"z moved (max {np.max(np.abs(old['z']-z))*RYD_TO_EV:.3g} eV)"
             if np.shape(old["z"]) == np.shape(z) else "z sample count changed",
             np.array_equal(old["z"], z)))
        if not held]
    reuse = old is not None and not failed
    if reuse:
        plan = old
    else:
        if failed and jax.process_index() == 0:
            log.warning("Response rule rebuilt at a held map; failed reuse test: "
                     + "; ".join(failed))
        pad = RESPONSE_HOLD_PAD_EV/RYD_TO_EV if session is not None else 0.
        # Hold padding on decay_rate (-10%) and amplitude (+10%) in SC sessions so
        # minor map-to-map QP/occupation shifts reuse the certified rule without
        # triggering a rebuild or XLA recompile.  One-shot (session is None) stays exact.
        plan_decay_rate = (
            snap_outward(support["decay_rate"] * 0.90, 1., -1)
            if (session is not None and support["decay_rate"] > 0.0)
            else decay_rate)
        plan_amplitude = (
            snap_outward(support["amplitude"] * 1.10, 1., +1)
            if (session is not None and support["amplitude"] > 0.0)
            else amplitude)
        plan = dict(lo=snap_outward(support["lo"]-pad, 1., -1),
                    hi=snap_outward(support["hi"]+pad, 1., +1), z=z, metallic=metallic,
                    decay_rate=plan_decay_rate, amplitude=plan_amplitude, rule_request=rule_request)
        plan["reference"] = 0. if plan["decay_rate"] else plan["lo"]
        # A held rule certifies the same samples when evaluation batches shrink.
        previous = old["rule_groups"] if same_request else []
        from .response_pencil import response_pencil_source
        pencil = response_pencil_source()
        if options.get("capacity") not in (None, minimax.RESPONSE_RULE_CAPACITY):
            pencil = None                     # the device pencils serve the bank's rank only
        log.debug("Response rule pencils: " + ("device QR + dilation eigh, decisions on host"
                 if pencil is not None else "host LAPACK"))

        def tree(members):
            local = {m: i for i, m in enumerate(members)}
            warm = [dict(rule, members=[local[m] for m in rule["members"]])
                    for rule in previous if "causal_orders" not in rule and set(rule["members"]) <= set(members)]
            return minimax.ResponseGroupTree(
                plan["lo"], plan["hi"], z[members],
                rel_tol=sample_plan["bank_rule_tolerance"]/plan["amplitude"],
                decay_rate=plan["decay_rate"], previous=warm, pencil=pencil,
                causal_packets=bool(packet_rule),
                share_line=(packet_rule == SHARED_LINE_TIME_RULE and len(members) <= group_size),
                **options)

        with timing.section("bank.rule_construction", announce=True):
            plan["rule_groups"] = [
                dict(rule, members=[members[m] for m in rule["members"]])
                for members, rules in zip(requests, _gather_group_rules(requests, tree))
                for rule in rules]
        if session is not None:
            session["frequency"] = plan
    if plan["decay_rate"]:
        refs[:] = mu
    # Each evaluation pass streams its rule's whole node set for at most
    # group_size members (their own value and derivative rows).
    groups = [dict(rule, **{key: rule[key][a:a+group_size] for key in
                            ("members", "value", "derivative",
                             "sampled_error", "coefficient_mass")})
              for rule in plan["rule_groups"]
              for a in range(0, len(rule["members"]), group_size)]
    receipt["rule_provider"] = ("minimax shared-node group fit (forward t, reverse conj t from "
                                "one Green pair); sampled scalar accuracy")
    if any("shared_line_times" in g for g in groups):
        receipt["rule_provider"] += "; imaginary samples share the off-axis times"
    if any("causal_orders" in g for g in groups):
        receipt["rule_provider"] += "; causal orders mark continuum-bounded Gaussian packets"
    receipt["rule"] = dict(interval_ry=[plan["lo"], plan["hi"]], group_size=group_size,
        groups=[dict(members=[int(m) for m in g["members"]], count=int(g["count"]),
                     sampled_error=g["sampled_error"].tolist(),
                     coefficient_mass=g["coefficient_mass"].tolist(),
                     **({"causal_orders": g["causal_orders"]} if "causal_orders" in g else {})) for g in groups],
        decay_rate_ry_inv=plan["decay_rate"], occupation_amplitude=plan["amplitude"], reused=reuse)
    receipt["nodes"] = int(sum(g["count"] for g in groups))
    if jax.process_index() == 0:
        log.debug(f"Response interval (eV): [{plan['lo']*RYD_TO_EV:.8g}, {plan['hi']*RYD_TO_EV:.8g}]")
        log.debug(f"Response quadrature: {len(z)} samples in {len(groups)} shared-node groups "
                 f"(planned size {group_size}); each node is one Green pair serving value, "
                 "ds and both orientations; " + ("reused" if reuse else "constructed"))
        for g in groups:
            points = " ".join(f"{complex(z[m])*RYD_TO_EV:.4g}" for m in g["members"])
            log.debug(f"Response quadrature: nodes {g['count']:4d}  error {g['sampled_error'].max():.2e}  "
                     f"kappa {g['coefficient_mass'].max():.2e}  z(eV) {points}")
        log.debug(f"Response quadrature: {receipt['nodes']} total Green-pair evaluations "
                 f"(value + derivative, forward + reverse)",
                  extra=record("response.quadrature", samples=len(z), nodes=receipt["nodes"],
                               interval_ev=[plan["lo"] * RYD_TO_EV, plan["hi"] * RYD_TO_EV],
                               z_ev=[[complex(v).real * RYD_TO_EV, complex(v).imag * RYD_TO_EV]
                                     for v in z],
                               reused=bool(reuse), rule=receipt["rule"]))
    return dict(plan=plan, groups=groups, slots=group_size, f=f, u=u, refs=refs,
                band_ranges=support["band_ranges"])


def _group_stream_arguments(rules, group):
    """Shared times and [forward/reverse, value/ds per slot, node] weights.

    Every group has ``rules["slots"]`` member slots, a common capacity (the
    bank narrows it to the largest actual group). Empty slots carry zero
    weights, so every group runs one executable (a ragged last group compiled a third
    stream program at Fe/Ni 20^3).  An empty slot adds exact zeros to its own
    carry rows, which nothing reads; the members' rows are unchanged.
    """
    plan, refs = rules["plan"], rules["refs"]
    times = group["t"]
    # Translate the scalar gauge to the physical endpoint references; the
    # reverse orientation is evaluated at conj(t).
    shift = -(refs[1]-refs[0]-plan["reference"])
    gauge = (np.exp(shift*times), np.exp(shift*np.conj(times)))
    members = len(group["members"])
    weights = np.zeros((2, 2*max(members, int(rules["slots"])), times.size), np.complex128)
    for side in (0, 1):
        weights[side, 0:2*members:2] = -group["value"][:, side]*gauge[side]
        weights[side, 1:2*members:2] = -group["derivative"][:, side]*gauge[side]
    return times, weights


def _block_pass_arguments(rules, group, p):
    """Times and [forward/reverse, value/ds per slot, node] weights of one block pass.

    The rule's member rows go to the evaluation group's slots, every other
    slot is zero; the gauge is the block's (its references and its rule's
    reference), as :func:`_group_stream_arguments` does for the one block.
    """
    blk, rule = rules["blocks"][p["block"]], p["rule"]
    times = rule["t"]
    shift = -(blk["refs"][1]-blk["refs"][0]-blk["reference"])
    gauge = (np.exp(shift*times), np.exp(shift*np.conj(times)))
    weights = np.zeros((2, 2*max(len(group["members"]), int(rules["slots"])), times.size), np.complex128)
    for side in (0, 1):
        for slot, j in p["rows"]:
            weights[side, 2*slot] = -rule["value"][j, side]*gauge[side]
            weights[side, 2*slot+1] = -rule["derivative"][j, side]*gauge[side]
    return times, weights


@lru_cache(maxsize=8)
def _unit_node_poly(mesh_xy, capacity):
    """Constant unit polynomial [2, 4, capacity] for frequency nodes (erel^0 = 1)."""
    from common.collectives import device_put_process_local
    poly = np.zeros((2, 4, int(capacity)), np.complex128)
    poly[:, 0, :] = 1.0
    return device_put_process_local(poly, NamedSharding(mesh_xy, P()))


def _direct_placed(mesh_xy, times, weights, refs, poly=None):
    """Place direct-stream small host arrays with exact integrate in_shardings."""
    from common.collectives import device_put_process_local
    rep1, rep0 = NamedSharding(mesh_xy, P(None)), NamedSharding(mesh_xy, P())
    t_arr = np.ascontiguousarray(times, dtype=np.complex128)
    t_d = device_put_process_local(t_arr, rep1)
    w_d = device_put_process_local(np.ascontiguousarray(weights, dtype=np.complex128), rep0)
    r_d = device_put_process_local(np.ascontiguousarray(refs, dtype=np.float64), rep0)
    p_d = (_unit_node_poly(mesh_xy, int(t_arr.shape[0])) if poly is None
           else device_put_process_local(np.ascontiguousarray(poly, dtype=np.complex128), rep0))
    return t_d, w_d, r_d, p_d


def _integrate_block_passes(wfns, meta, mesh_xy, rules, group, *, q_ids, execute, receipt,
                            ordered, vertex, bank, outputs):
    """:func:`integrate_response_group` for an evaluation group of chi0 blocks.

    Every pass runs the one stream program (union band bounds, the block's
    masked weights and references as operands) and adds into the group's one
    donated carry, the previous pass's output.
    """
    from common.collectives import device_put_process_local
    rep0 = NamedSharding(mesh_xy, P())
    n = meta.mu_basis.n_packed if vertex is None else vertex.n
    args = [(p["block"], *_block_pass_arguments(rules, group, p)) for p in group["passes"]]
    poly_d = _unit_node_poly(mesh_xy, int(np.asarray(args[0][1]).shape[0]))
    tails = [(stream_weights(wfns, blk["f"], mesh_xy, dtype=np.float64),
              stream_weights(wfns, blk["u"], mesh_xy, dtype=np.float64),
              device_put_process_local(np.ascontiguousarray(blk["refs"], np.float64), rep0),
              poly_d) for blk in rules["blocks"]]
    width = args[0][2].shape[1]
    scratch = _stream_scratch(wfns, meta, mesh_xy, vertex)
    receipt["correlation_count"] += int(group["count"])
    if bank is not None:
        t0, w0, _, _ = _direct_placed(mesh_xy, args[0][1], args[0][2], rules["blocks"][args[0][0]]["refs"])
        passes = _passes_ahead(bank.shapes, (width, len(q_ids)), mesh_xy,
            (t0, w0), tails[args[0][0]],
            lambda p: response_stream(wfns, meta, mesh_xy=mesh_xy, q_ids=q_ids,
                n_outputs=width, pair_mode="direct", bank_carry=True, ordered=ordered,
                vertex=vertex, band_ranges=rules["band_ranges"], stream_pass=p, node_poly=True))
        for p, (kernel, fixed, shape) in enumerate(passes):
            raw = _group_zeros(mesh_xy, shape)
            for b, times, weights in args:
                t_d, w_d, _, _ = _direct_placed(mesh_xy, times, weights, rules["blocks"][b]["refs"])
                raw = execute(kernel, (t_d, w_d) + tuple(fixed)
                              + tails[b] + (raw, jnp.int32(p)), "direct", runtime_bytes=scratch)
            bank.put(p, raw, outputs)
            del raw
        return None
    kernel, fixed = response_stream(wfns, meta, mesh_xy=mesh_xy,
        q_ids=q_ids, n_outputs=width, pair_mode="direct", bank_carry=True,
        ordered=ordered, vertex=vertex, band_ranges=rules["band_ranges"], node_poly=True)
    raw = _group_zeros(mesh_xy, (width, len(q_ids), n, n))
    for b, times, weights in args:
        t_d, w_d, _, _ = _direct_placed(mesh_xy, times, weights, rules["blocks"][b]["refs"])
        raw = execute(kernel, (t_d, w_d) + tuple(fixed) + tails[b]
                      + (raw,), "direct", runtime_bytes=scratch)
    return raw


#: Per-rank local byte ceiling below which group carries are allocated directly
#: via ``device_put_process_tiles`` (0 XLA compiles).
_GROUP_ZERO_TILE_BYTES = 16 << 20


def _group_zeros(mesh_xy, shape):
    """The donated group carry [member, q, mu_X, nu_Y] (zero-compile tiles when small)."""
    shape = tuple(int(n) for n in shape)
    sharding = NamedSharding(mesh_xy, P(None, None, "x", "y"))
    local_shape = tuple(int(s) for s in sharding.shard_shape(shape))
    if int(np.prod(local_shape, dtype=np.int64)) * 16 <= _GROUP_ZERO_TILE_BYTES:
        from common.collectives import device_put_process_tiles
        buf = np.zeros(local_shape, dtype=np.complex128)
        return device_put_process_tiles(shape, sharding, lambda _idx: buf)
    return _group_zeros_program(mesh_xy, shape)()


@lru_cache(maxsize=16)
def _group_zeros_program(mesh_xy, shape):
    def make_group_zeros():
        return jnp.zeros(shape, jnp.complex128)
    return jax.jit(make_group_zeros,
                   out_shardings=NamedSharding(mesh_xy, P(None, None, "x", "y")))


def _group_carry(mesh_xy, shape):
    """:func:`_group_zeros`' carry as its abstract value: what a compile needs, no allocation."""
    return jax.ShapeDtypeStruct(shape, jnp.complex128,
                                sharding=NamedSharding(mesh_xy, P(None, None, "x", "y")))


def _passes_ahead(
    shapes, lead, mesh_xy, common, tail, stream, *,
    stage_plan: _stage_plan_mod.StagePlan | None = None,
    room_bytes: int | None = None,
):
    """``(kernel, fixed, carry shape)`` of every row pass of a streamed bank, each
    pass's program already handed to a helper thread's compile.

    The passes' programs differ by segment shape and run one after another, so
    they compile side by side here instead of one at each pass's first run.
    ``stream(p)`` is pass ``p``'s ``response_stream``; its fixed operands are
    the stream's resident tables, so building every pass up front allocates
    nothing.
    """
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    rep0 = NamedSharding(mesh_xy, P())
    p_abstract = jax.ShapeDtypeStruct((), jnp.int32, sharding=rep0)
    passes = [(*stream(p), (*lead, px * rows, py * cols)) for p, (rows, cols) in enumerate(shapes)]
    passes_plan = stage_plan
    if passes_plan is None and room_bytes is None and any(k in _STREAM_PROGRAMS for k, _, _ in passes):
        passes_plan = _stage_plan_mod.plan_stage_memory(
            "response_bank.passes_ahead", mesh_xy=mesh_xy, host_budget_override=0,
        )
    for p, (kernel, fixed, shape) in enumerate(passes):
        _compiled(
            kernel,
            common + tuple(fixed) + tail + (_group_carry(mesh_xy, shape), p_abstract),
            ahead=True,
            stage_plan=passes_plan,
            room_bytes=room_bytes,
        )
    return passes


def _choose_tangential_subtile_2d(
    wfns, meta, mesh_xy, *, n_out: int, n_q_out: int,
    out_host_spill: bool = False, _force_chi_subtile_2d=None,
    resident_bytes: float | None = None,
):
    """Select an orbit-closed 2D ``(μ_b, ν_c)`` sub-tile ``"axis"`` grid for tangential χ₀."""
    parent = getattr(wfns, "green_parent", None)
    if parent is None:
        return None
    from common.gpu_utils import device_budget_bytes
    from ffi.fft import chi_q_store_ok
    from lxkit import memory as _mem
    from .screening import psi_face_bytes_per_rank
    from .w_isdf import choose_chi_subtile_2d
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    ns = int(meta.nspinor)
    face_shape = (
        int(parent.plan.n_parent),
        int(wfns.slices.nb_full),
        int(meta.mu_basis.n_packed),
        ns,
    )
    q_store = bool(chi_q_store_ok(mesh_xy, kgrid, ns, 1))
    b_eff = float(device_budget_bytes())
    f_b = float(psi_face_bytes_per_rank(wfns, mesh_xy))
    if f_b <= 0.0:
        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        n_faces = 1.0 if (px == py and ns != 4) else 2.0
        f_b = (
            n_faces * 16.0 * float(face_shape[0]) * float(face_shape[1])
            * float(face_shape[2]) * float(ns) / float(max(1, int(mesh_xy.size)))
        )
    res_b = f_b if resident_bytes is None else max(f_b, float(resident_bytes))
    room_q = float(_mem.bucket(max(0.0, b_eff - res_b)))
    return choose_chi_subtile_2d(
        mesh_xy=mesh_xy,
        kgrid=kgrid,
        k_unfold_plan=parent.plan,
        face_shape=face_shape,
        n_out=int(n_out),
        n_q_out=int(n_q_out),
        complex_contour=True,
        real_times=False,
        out_host_spill=bool(out_host_spill),
        budget_bytes=b_eff,
        F_bytes=res_b,
        live_room_bytes=room_q,
        _force_chi_subtile_2d=_force_chi_subtile_2d,
        direct_stream=True,
        q_store=q_store,
    )


def integrate_response_group(wfns, meta, mesh_xy, rules, group, *, q_ids,
                             execute, receipt, ordered=False, vertex=None, bank=None, outputs=(),
                             subtile_2d=None, _force_chi_subtile_2d=None):
    """Donated [value/ds per member, q, mu_X, nu_Y]; one Green/FFT scan per group.

    With a streamed ``bank`` (``file_io.slab_io.StreamedBank``) the scan runs one row
    pass at a time into that pass's carry, and each finished pass goes to the
    bank (carry row ``r`` as bank output ``o`` for ``(r, o)`` in ``outputs``)
    while the next pass computes; nothing is returned.  When ``subtile_2d``
    (or ``_force_chi_subtile_2d``) activates for scalar charge, routes through
    the shared :func:`gw.subtile_stream.run_chi_subtile_2d_axis` 2D sub-tile
    driver (identical Col-Outer ``c`` / Row-Inner ``b`` frontend as GN-PPM).
    An evaluation group of chi0 blocks (``passes``) takes :func:`_integrate_block_passes`.
    """
    if "passes" in group:
        return _integrate_block_passes(wfns, meta, mesh_xy, rules, group, q_ids=q_ids,
            execute=execute, receipt=receipt, ordered=ordered, vertex=vertex, bank=bank,
            outputs=outputs)
    times, weights = _group_stream_arguments(rules, group)
    n = meta.mu_basis.n_packed if vertex is None else vertex.n
    t_d, w_d, refs_d, poly_d = _direct_placed(mesh_xy, times, weights, rules["refs"])
    common = (t_d, w_d)
    tail = (stream_weights(wfns, rules["f"], mesh_xy, dtype=np.float64),
            stream_weights(wfns, rules["u"], mesh_xy, dtype=np.float64),
            refs_d, poly_d)
    scratch = _stream_scratch(wfns, meta, mesh_xy, vertex)
    receipt["correlation_count"] += int(group["count"])

    grid_2d = subtile_2d
    if (grid_2d is None and _force_chi_subtile_2d is not None
            and vertex is None and getattr(wfns, "green_parent", None) is not None):
        grid_2d = _choose_tangential_subtile_2d(
            wfns, meta, mesh_xy,
            n_out=int(weights.shape[1]), n_q_out=len(q_ids),
            out_host_spill=(bank is not None),
            _force_chi_subtile_2d=_force_chi_subtile_2d,
        )
    if grid_2d is not None and vertex is None and getattr(wfns, "green_parent", None) is not None:
        from .subtile_stream import run_chi_subtile_2d_axis
        from .w_isdf import (
            _get_chi_direct_kernel_subtile_2d,
            _get_chi_direct_resident_zeros_fn,
            _get_chi_direct_subtile_resident_updater,
        )
        source = wfns.green_parent
        psi_mun = source.psi_nmu if source.psi_mun is None else source.psi_mun
        psi_nmu = source.psi_nmu
        ns = int(meta.nspinor)
        face_shape = (int(source.plan.n_parent), int(wfns.slices.nb_full), int(n), ns)
        n_out_g = int(weights.shape[1])
        sub_kern = _get_chi_direct_kernel_subtile_2d(
            mesh_xy, (int(meta.nkx), int(meta.nky), int(meta.nkz)),
            n_out_g, face_shape,
            k_unfold_plan=source.plan,
            plan_2d=grid_2d,
            selected_q=tuple(int(q) for q in q_ids),
            ordered=bool(ordered),
            band_ranges=rules["band_ranges"],
            node_poly=True,
        )
        receipt["subtile_2d"] = dict(
            n_row_slabs=int(grid_2d.n_row_slabs),
            n_col_slabs=int(grid_2d.n_col_slabs),
            S_rows=int(grid_2d.S_rows),
            S_cols=int(grid_2d.S_cols),
            R=int(grid_2d.R),
        )
        _in_layout = getattr(wfns, "layout", "face")
        if bank is not None:
            def _on_tile_bank(
                c_idx, b_idx, psi_left_b, psi_right_c, rw_d, cspec_d, **_kw,
            ):
                seg_idx = c_idx * int(grid_2d.n_row_slabs) + b_idx
                sub_out = sub_kern(
                    t_d, w_d, psi_left_b, psi_right_c, source.enk,
                    tail[0], tail[1], refs_d, poly_d, rw_d, cspec_d,
                )
                try:
                    bank.put(seg_idx, sub_out, outputs)
                except BaseException:
                    if isinstance(sub_out, jax.Array) and not sub_out.is_deleted():
                        sub_out.delete()
                    raise
                del sub_out

            run_chi_subtile_2d_axis(
                psi_mun, psi_nmu, grid_2d,
                mesh_xy=mesh_xy, ns=ns,
                on_tile_fn=_on_tile_bank,
                input_layout=_in_layout,
            )
            return None

        acc_box = [_get_chi_direct_resident_zeros_fn(mesh_xy, n_out_g, len(q_ids), int(n))()]
        upd_res = _get_chi_direct_subtile_resident_updater(
            mesh_xy, grid_2d.S_rows, grid_2d.S_cols,
        )
        try:
            def _on_tile_resident(
                _c_idx, _b_idx, psi_left_b, psi_right_c, rw_d, cspec_d,
                *, rs_d, rlo_d, rhi_d, cs_d, clo_d, chi_d, **_kw,
            ):
                sub_out = None
                try:
                    sub_out = sub_kern(
                        t_d, w_d, psi_left_b, psi_right_c, source.enk,
                        tail[0], tail[1], refs_d, poly_d, rw_d, cspec_d,
                    )
                    acc_box[0] = upd_res(
                        acc_box[0], sub_out, rs_d, rlo_d, rhi_d, cs_d, clo_d, chi_d,
                    )
                    jax.block_until_ready(acc_box[0])
                finally:
                    if isinstance(sub_out, jax.Array) and not sub_out.is_deleted():
                        sub_out.delete()

            run_chi_subtile_2d_axis(
                psi_mun, psi_nmu, grid_2d,
                mesh_xy=mesh_xy, ns=ns,
                on_tile_fn=_on_tile_resident,
                input_layout=_in_layout,
            )
            return acc_box[0]
        except BaseException:
            if isinstance(acc_box[0], jax.Array) and not acc_box[0].is_deleted():
                acc_box[0].delete()
            raise

    if bank is not None:
        from common.collectives import device_put_process_local_cached
        rep0 = NamedSharding(mesh_xy, P())
        passes = _passes_ahead(bank.shapes, (weights.shape[1], len(q_ids)), mesh_xy, common, tail,
            lambda p: response_stream(wfns, meta, mesh_xy=mesh_xy, q_ids=q_ids,
                n_outputs=weights.shape[1], pair_mode="direct", bank_carry=True, ordered=ordered,
                vertex=vertex, band_ranges=rules["band_ranges"], stream_pass=p, node_poly=True))
        for p, (kernel, fixed, shape) in enumerate(passes):
            raw = _group_zeros(mesh_xy, shape)
            p_d = device_put_process_local_cached(np.int32(p), rep0)
            raw = execute(kernel, common + tuple(fixed) + tail + (raw, p_d),
                          "direct", runtime_bytes=scratch)
            bank.put(p, raw, outputs)
            del raw
        return None
    kernel, fixed = response_stream(wfns, meta, mesh_xy=mesh_xy,
        q_ids=q_ids, n_outputs=weights.shape[1], pair_mode="direct", bank_carry=True,
        ordered=ordered, vertex=vertex, band_ranges=rules["band_ranges"], node_poly=True)
    raw = _group_zeros(mesh_xy, (weights.shape[1], len(q_ids), n, n))
    return execute(kernel, common + tuple(fixed) + tail + (raw,), "direct", runtime_bytes=scratch)


def _stream_executable(wfns, meta, mesh_xy, support, *, q_ids, n_outputs, ordered, vertex,
                       ahead=False):
    """The group stream at ``n_outputs``, compiled once under the key its dispatch
    looks up (:func:`_compiled`), using abstract ShapeDtypeStructs (zero stage compiles)."""
    import minimax
    n = meta.mu_basis.n_packed if vertex is None else vertex.n
    kernel, fixed = response_stream(wfns, meta, mesh_xy=mesh_xy, q_ids=q_ids,
        n_outputs=n_outputs, pair_mode="direct", bank_carry=True, ordered=ordered,
        vertex=vertex, band_ranges=support["band_ranges"], node_poly=True)
    capacity = minimax.RESPONSE_NODE_CAPACITY
    rep1 = NamedSharding(mesh_xy, P(None))
    rep0 = NamedSharding(mesh_xy, P())
    rep2 = NamedSharding(mesh_xy, P(None, None))
    S = jax.ShapeDtypeStruct
    occ_shape = tuple(int(v) for v in fixed[2].shape)
    args = (S((capacity,), jnp.complex128, sharding=rep1),
            S((2, int(n_outputs), capacity), jnp.complex128, sharding=rep0),
            *fixed,
            S(occ_shape, jnp.float64, sharding=rep2),
            S(occ_shape, jnp.float64, sharding=rep2),
            S(np.shape(support["refs"]), jnp.float64, sharding=rep0),
            S((2, 4, capacity), jnp.complex128, sharding=rep0),
            _group_carry(mesh_xy, (n_outputs, len(q_ids), n, n)))
    if ahead:
        return _compiled(kernel, args, ahead=True)
    with timing.section('bank.compile.direct', announce=True):
        compiled = _compiled(kernel, args)
    if compiled.memory_analysis() is None:
        raise ValueError("GATE response_capacity: compiled memory unavailable")
    return compiled


def _direct_passes(wfns, meta, mesh_xy, q_count):
    """The charge direct stream's row passes (``w_isdf._direct_pass_plan``), or ``None``
    without a raw-parent plan."""
    from .w_isdf import _direct_pass_plan
    import minimax
    parent = wfns.green_parent
    kgrid, ns = (meta.nkx, meta.nky, meta.nkz), int(meta.nspinor)
    if parent is None:
        return None
    return _direct_pass_plan(mesh_xy, kgrid, parent.plan, n_rmu=meta.mu_basis.n_packed, ns=ns,
                             n_band=int(wfns.slices.nb_full), q_count=q_count,
                             n_nodes=minimax.RESPONSE_NODE_CAPACITY)


def stream_segments(wfns, meta, mesh_xy, q_count, vertex, *, subtile_2d=None):
    """The direct stream's segments on the row-pass engine, or ``None`` without the engine.

    Returns ``(segments, tile, finish)``: per segment its local ``(rows, cols,
    rects)`` (``gw.subtile_stream.segment_blocks``: a charge row pass, a 2D
    ``SubTile2DGrid`` rectangular block in Col-Outer / Row-Inner order, or one
    family pair's row pass of the four-current stream), the local carry tile,
    and the program taking an assembled carry to the bank's layout (the
    four-current packed → canonical order; ``None`` for charge).
    """
    from .subtile_stream import segment_blocks
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    if vertex is None:
        n = int(meta.mu_basis.n_packed)
        if subtile_2d is not None:
            segments_2d = []
            for c_idx in range(int(subtile_2d.n_col_slabs)):
                cs = int(subtile_2d.col_starts[c_idx])
                clo, chi_c = (int(v) for v in subtile_2d.col_spans[c_idx])
                for b_idx in range(int(subtile_2d.n_row_slabs)):
                    rs = int(subtile_2d.row_starts[b_idx])
                    rlo, rhi = (int(v) for v in subtile_2d.row_spans[b_idx])
                    rect = (rlo, clo, rs + rlo, cs + clo, rhi - rlo, chi_c - clo)
                    segments_2d.append((int(subtile_2d.S_rows), int(subtile_2d.S_cols), (rect,)))
            return tuple(segments_2d), (n // px, n // py), None
        plan = _direct_passes(wfns, meta, mesh_xy, q_count)
        if plan is None:
            return None
        segments = tuple(segment_blocks(plan, p, n // py)[1:] for p in range(len(plan.passes)))
        return segments, (n // px, n // py), None
    from .w_isdf import photon_segments
    families = vertex.families
    plans = _photon_plans(wfns, meta, mesh_xy, families, q_count)
    segments = tuple(segment_blocks(plans[i], p, 0)[1:] for i, p in photon_segments(plans))
    packed = int(families.packed_layout.packed_extent) // int(families.layout.mesh_side)
    return segments, (packed, packed), _photon_canonical(families, mesh_xy)


def _photon_plans(wfns, meta, mesh_xy, families, q_count):
    """The four-current direct stream's window plans per family pair (``w_isdf._photon_pass_plans``)."""
    import minimax
    from .w_isdf import _photon_pass_plans
    half_plans = tuple(plan.dirac_halves()[0] for plan in families.plans)
    return _photon_pass_plans(mesh_xy, (meta.nkx, meta.nky, meta.nkz), families, half_plans,
                              n_band=int(wfns.slices.nb_full), q_count=int(q_count),
                              n_nodes=minimax.RESPONSE_NODE_CAPACITY)


@lru_cache(maxsize=4)
def _photon_canonical(families, mesh_xy):
    """The packed → canonical photon order of a ``[n, q, N, N]`` carry (one program)."""
    from .photon_layout import photon_carry_order

    def to_canonical(value):
        return photon_carry_order(value, families, mesh_xy, to_packed=False)
    return jax.jit(to_canonical, out_shardings=NamedSharding(mesh_xy, P(None, None, "x", "y")))


def _stream_scratch(wfns, meta, mesh_xy, vertex, *, rows=None, cols=None):
    """Run-time scratch of the stream outside its compiled temporaries:
    mathdx mode 11's split arm on a raw-parent plan (w_isdf direct stream); for
    the four-current stream, the largest family pair's kconv call on its whole tile
    (a bound on every row pass's). When ``rows`` / ``cols`` give the local slab
    height/width of a multi-pass kernel, prices the actual ``rows * cols`` slab
    area rather than the full ``n_rmu * n_rmu / P`` tile."""
    from .greens_function_kernel import chi0_kconv_scratch
    kgrid = (meta.nkx, meta.nky, meta.nkz)
    if vertex is not None:
        from .photon_layout import FAMILY_PAIRS, family_channels
        carrier = vertex.families.packed_layout.carrier_extent
        return max(int(chi0_kconv_scratch(
            kgrid=kgrid, n_parent=int(vertex.families.n_parent),
            n_rmu=carrier(family_channels(L)[0]), ns=2, mesh=mesh_xy,
            n_right=carrier(family_channels(R)[0]))) for L, R in FAMILY_PAIRS)
    parent = wfns.green_parent
    if parent is None:
        return 0
    ns = int(meta.nspinor)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    n_rmu_eff = int(meta.mu_basis.n_packed) if rows is None else px * int(rows)
    n_right_eff = None if (rows is None and cols is None) else (
        int(meta.mu_basis.n_packed) if cols is None else py * int(cols)
    )
    return int(chi0_kconv_scratch(kgrid=kgrid, n_parent=int(parent.plan.n_parent),
                                 n_rmu=n_rmu_eff, ns=ns, mesh=mesh_xy,
                                 n_right=n_right_eff))


def _stream_workspace(wfns, meta, mesh_xy, support, *, q_ids, n_outputs, ordered, vertex):
    """(compiled temporaries + run-time scratch of the group stream, its executable).

    Lowered with the production shapes, so the first group's dispatch reuses
    this compilation when every sample fits in one group.
    """
    compiled = _stream_executable(wfns, meta, mesh_xy, support, q_ids=q_ids,
                                  n_outputs=n_outputs, ordered=ordered, vertex=vertex)
    return (int(compiled.memory_analysis().temp_size_in_bytes)
            + _stream_scratch(wfns, meta, mesh_xy, vertex)), compiled


def _unitary_inversion(plan):
    """The plan's spatial row equal to -1 with a complete centroid map, or ``None``.

    The row must be one the symmetry layer authorizes as unitary
    (``SymMaps.active_symmetry_rows``, INVARIANTS 16): where QE types inversion
    with time reversal (a PT-symmetric antiferromagnet) inversion alone is no
    symmetry, so it supplies no chi_{-q} and the -q rows are streamed.
    """
    ops, perm = np.asarray(plan.spatial_ops), np.asarray(plan.sym_perm)
    permitted = set() if plan.sym is None else set(np.asarray(plan.sym.active_symmetry_rows).tolist())
    rows = [r for r in range(int(plan.n_sym_spatial)) if r in permitted
            and np.array_equal(ops[r], -np.eye(3, dtype=ops.dtype)) and np.all(perm[r] >= 0)]
    return rows[0] if rows else None


@lru_cache(maxsize=8)
def _photon_rows_order(families, mesh_xy, to_packed):
    """The −q mirror's crossing of ``[q, N, N]`` rows between the canonical and packed
    photon orders (:func:`gw.photon_layout.photon_carry_order`), one cached program
    each way: to packed, the given fields joined along q; to canonical, the joined
    rows split back into ``n_fields`` stacks."""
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
    """Accumulate one unfolded source block's Lorentz mix into ``n_keys`` class outputs.

    Unified cached program keyed strictly on ``(mesh_xy, n_keys)`` (1 program per class size,
    shared across all ``(C, D)`` source blocks, ``add=False/True``, ``n``, and ``inversion``):
    takes traced Lorentz weights ``weights[n_keys]``, traced ``is_add`` flag, and donated
    accumulator buffers ``*total``.
    """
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
    """The four-current ``chi_{-q}`` rows from ``chi_q`` rows by a unitary inversion, or ``None``.

    As :func:`_minus_q_mirror` on each Lorentz block, with the two families' plans on its endpoints and the inversion's
    Lorentz action (``symmetry_maps.mix_lorentz_blocks``), one source block
    at a time (``w_isdf.photon_blocks_full_q``'s restore), on the families'
    packed layout (the plans' centroid order).  Every field (χ and dχ/ds)
    given runs as one stack of rows.
    """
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
        # The plans act on each family's packed centroid order; the bank rows
        # are canonical, so the rows cross to the packed layout and back.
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

    Inversion maps every q to -q, so ``chi_{-q} = U_I chi_q U_I^dagger`` is the
    parent row unfolded by that operation (``symmetry_maps.unfold_isdf_operator``
    with the plan's packed centroid tables, as V and W are restored).  Taken
    when the plan holds a unitary (spatial) operation equal to -1 whose centroid
    map is complete.  Returns ``mirror(fields, q0, q1)``: each field's rows of the
    parents ``[q0, q1)`` mirrored.
    """
    from symmetry_maps import bgw_integer_q_to_fractional, unfold_isdf_operator
    n_spatial = int(plan.n_sym_spatial)
    inversion = _unitary_inversion(plan)
    if inversion is None:
        return None
    kgrid = (int(meta.nkx), int(meta.nky), int(meta.nkz))
    q_frac = np.asarray(bgw_integer_q_to_fractional(sym.q_irr_kgrid_int, kgrid))

    def mirror(fields, q0, q1):
        n = int(q1) - int(q0)
        return tuple(unfold_isdf_operator(
            rows, irr_idx=np.arange(n, dtype=np.int32),
            sym_idx=np.full(n, inversion, dtype=np.int32),
            sym_perm=plan.sym_perm, L_table=plan.L_table, q_irr_frac=q_frac[q0:q1],
            mesh_xy=mesh_xy, n_sym_spatial=n_spatial,
            axis_local_sym_perm=plan.centroid_local_perm) for rows in fields)
    return mirror


def sample_q_width(face_bytes, nq, layer, *, room_bytes=None):
    """Parents per q span of a streamed sample's read (:func:`parent_span`): the span's value
    and slope rows, its unpack and the next prefetch; ``None`` for one span."""
    width = parent_span(
        nq, layer=layer, parent_bytes=3 * 2 * int(face_bytes), room_bytes=room_bytes,
    )
    return None if width >= int(nq) else width


def _spill_line_panels(panels):
    """Spill one line span's GPU panel arrays to host RAM so VRAM stays O(1 span)."""
    from common import collectives
    out = dict(panels)
    for key in ("panels", "cross"):
        if key in panels and panels[key]:
            out[key] = {
                f: collectives.spill_to_host(arr, delete=True)
                for f, arr in panels[key].items()
            }
    return out


def _release_line_panels(held):
    """Release any live GPU or host-spilled panel arrays inside ``span_panels``."""
    from common import collectives
    for _, panels in held:
        for key in ("panels", "cross"):
            for arr in (panels.get(key) or {}).values():
                collectives.release_host_spill(arr)


def _widest(mesh, held):
    """``[(span, panels)]`` of one line sample with every family's panels (and cross
    panels) zero-padded to the sample's widest span: the store holds one width.
    Restores host-spilled spans one at a time and frees each span's GPU arrays after yield."""
    from common import collectives
    widths = {(key, f): max(p[key][f].shape[-1] for _, p in held)
              for key in ("panels", "cross") for f in held[0][1].get(key, {})}
    for span, panels in held:
        out = dict(panels, **{key: dict(panels[key]) for key in ("panels", "cross") if key in panels})
        restored: list = []
        try:
            for (key, f), width in widths.items():
                arr = out[key][f]
                if collectives.is_host_spill(arr):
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
        # The cached gather program, not eager indexing (several dispatches per take).
        return self.take(i, rows)


class _MemberRows:
    """``raw[i, rows]`` of one group member, read from the group carry ``[2m, q, μ, ν]``."""

    def __init__(self, carry, first):
        self.carry, self.first = carry, int(first)

    def take(self, i, rows, *, conjugate=False):
        sharding = getattr(self.carry, "sharding", None)
        if not isinstance(sharding, NamedSharding):
            return _member_rows(self.carry, self.first + int(i), np.asarray(rows), np.bool_(bool(conjugate)))
        # The member index and its rows repeat across groups: placed once per
        # distinct value instead of host transfers on every take.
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
    """``value[i:i+1]`` on device: the row index is a placed constant, not an eager slice's host start."""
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
            return jnp.copy(arr) if copy else arr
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


#: Face-sized arrays one parent's partner unfold holds at once per field (the
#: tile's gathered rows, their packed copy, the unfolded block, the mixed block
#: and the output on the four-current route), the bound the partner tile is
#: sized from.
MIRROR_TILE_STACKS = 5


@lru_cache(maxsize=16)
def _batch_to_face_stack(mesh_xy, nb: int):
    """Volume-preserving batch -> face reshard of one ``(Bp, n, n)`` stack, cropped to ``nb``."""
    from jax import shard_map
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    p = px * py

    def _body(a):
        if p == 1:
            return a[:nb]
        b, m, n = a.shape
        t = a.reshape(b, px, m // px, py, n // py).transpose(1, 3, 0, 2, 4).reshape(
            p * b, m // px, n // py)
        return jax.lax.all_to_all(
            t, ("x", "y"), split_axis=0, concat_axis=0, tiled=True)[:nb]

    return jax.jit(shard_map(
        _body, mesh=mesh_xy,
        in_specs=P(("x", "y"), None, None),
        out_specs=P(None, "x", "y"),
        check_vma=False))


@jax.jit
def _concat_axis0(parts):
    return jnp.concatenate(parts, axis=0)


@lru_cache(maxsize=16)
def _dyson_ordered_pair_kernel(mesh_xy, n: int, pref: float, nb: int):
    """Fused rank-local ordered (+q, -q) Dyson pair kernel for ``1 <= nb <= P``.

    - When ``2 * nb <= P`` and ``P > 1``: distributes ``+q`` to ranks ``0..nb-1`` and
      ``-q`` to ranks ``nb..2*nb-1`` in one ``all_to_all`` + one ``ppermute`` of ``H``
      so all ``2 * nb`` Dyson solves execute in parallel (2x speedup), then returns
      ``-q`` outputs to ranks ``0..nb-1`` in one reverse ``ppermute``.
    - When ``nb <= P < 2 * nb`` (or ``P == 1``): moves all 4 face stacks in one fused
      ``all_to_all``, shares ``V = H @ H`` between ``+q`` and ``-q``, and solves both
      in one compiled executable with zero extra copy of ``H``.
    """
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

        def _body(h_loc, cp, dcp, cm, dcm):
            c_both = jnp.concatenate((cp, cm), axis=0)
            dc_both = jnp.concatenate((dcp, dcm), axis=0)
            packed = jnp.stack((c_both, dc_both), axis=1)
            if pad:
                packed = jnp.pad(packed, ((0, pad), (0, 0), (0, 0), (0, 0)))
            u = jax.lax.all_to_all(
                packed, ("x", "y"), split_axis=0, concat_axis=0, tiled=False)
            loc = u.reshape(px, py, 2, m_loc, n_loc).transpose(
                2, 0, 3, 1, 4).reshape(2, 1, n, n)
            r = jax.lax.axis_index("x") * py + jax.lax.axis_index("y")
            h_shift = jax.lax.ppermute(h_loc, ("x", "y"), perm_fwd)
            h_r = jnp.where(r < nb, h_loc, h_shift)

            def _solve(ops):
                hr, cr, dcr = ops
                return dyson_sym_pair(
                    hr, cr, dcr, n=n, pref=pref, mm=mm, solve=jnp.linalg.solve)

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

        def _body(h_loc, cp, dcp, cm, dcm):
            if p > 1:
                packed = jnp.stack((cp, dcp, cm, dcm), axis=1)
                if pad:
                    packed = jnp.pad(packed, ((0, pad), (0, 0), (0, 0), (0, 0)))
                u = jax.lax.all_to_all(
                    packed, ("x", "y"), split_axis=0, concat_axis=0, tiled=False)
                loc = u.reshape(px, py, 4, m_loc, n_loc).transpose(
                    2, 0, 3, 1, 4).reshape(4, 1, n, n)
                cp_l, dcp_l, cm_l, dcm_l = loc[0], loc[1], loc[2], loc[3]
            else:
                cp_l, dcp_l, cm_l, dcm_l = cp, dcp, cm, dcm
            r = jax.lax.axis_index("x") * py + jax.lax.axis_index("y")

            def _solve_both(ops):
                hr, c0, dc0, c1, dc1 = ops
                v = hr @ hr
                eye = jnp.eye(n, dtype=hr.dtype)
                wc0 = dyson_sym_wc(hr, c0, n=n, pref=pref, mm=mm, solve=jnp.linalg.solve, eye=eye)
                w0 = wc0 + v
                dw0 = (w0 @ (pref * dc0)) @ w0
                wc1 = dyson_sym_wc(hr, c1, n=n, pref=pref, mm=mm, solve=jnp.linalg.solve, eye=eye)
                w1 = wc1 + v
                dw1 = (w1 @ (pref * dc1)) @ w1
                return (wc0, dw0), (wc1, dw1)

            def _zeros_both(ops):
                z = jnp.zeros_like(ops[0])
                return (z, z), (z, z)

            return jax.lax.cond(
                r < nb, _solve_both, _zeros_both, (h_loc, cp_l, dcp_l, cm_l, dcm_l))

    jit_fn = jax.jit(
        shard_map(
            _body, mesh=mesh_xy,
            in_specs=(batch_spec, face_spec, face_spec, face_spec, face_spec),
            out_specs=((batch_spec, batch_spec), (batch_spec, batch_spec)),
            check_vma=False,
        ),
        in_shardings=(batch_sh, face_sh, face_sh, face_sh, face_sh),
        out_shardings=((batch_sh, batch_sh), (batch_sh, batch_sh)),
    )
    return _LocalDysonVariant(jit_fn)


def _dyson_phase(dyson, solve_slope, roots, held_roots, mesh_xy, layout, *, nq, n, extra=(),
                 mirrored=False, ahead=False, pair_layout="face", ordered_pair=False, pref=None,
                 has_dense=True,
                 stage_plan: _stage_plan_mod.StagePlan | None = None,
                 room_bytes: int | None = None):
    """(resident, workspace) bytes per rank of the sample Dyson phase beside a group's carry.

    Counted as :func:`_bank_execution` admits them: the compiled arguments
    resident, the outputs, temporaries and native solver workspace on top.
    One ``sample_dyson`` pair ``(H held, chi, dchi) -> (Wc, dWc/ds)``; the
    photon pair also takes ``extra`` (the contact) and W_inf - V on the face.
    A deck without a pair (every face deck): ``sample_dyson`` takes ``(H, chi)``, donating
    chi, while the slope's dchi rows are already held (one more face stack); ``sample_slope``
    then takes ``(H, Wc, dchi)``.  Beside the operands: temporaries + outputs - donated
    aliases, the dense workspace and the Dyson LU's measured workspace on cuSOLVERMp.  Both at the full parent span ``nq``, the largest a sample solves.  ``mirrored``:
    a partner's χ and dχ/ds rows are collected from unfolded tiles before they
    are concatenated (two more stacks, plus one tile's unfold).  When ``ahead=True``,
    launches background compilation via ``compile_ahead`` and returns ``None`` so
    Dyson compilation overlaps CPU rule construction.
    """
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
    phase_plan = stage_plan
    if phase_plan is None and room_bytes is None and any(k in _STREAM_PROGRAMS for k, _, _ in stages):
        phase_plan = _stage_plan_mod.plan_stage_memory(
            "response_bank.dyson_phase", mesh_xy=mesh_xy, host_budget_override=0,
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
            if lu is not None and lu.backend == "cusolvermp":
                from distrib_la import lu_workspace_bytes
                workspace += lu_workspace_bytes(mesh_xy, int(n), np.complex128, lu.budget_bytes)
            phases.append((int(memory.argument_size_in_bytes) + kept,
                           compiled_new_bytes(executable) + workspace))
    return tuple(max(p[i] for p in phases) for i in (0, 1))


def _should_defer_line_route(
    *,
    p0: int,
    p1: int,
    carry_per_sample: int,
    room_bytes: int,
    plan_cap: int = 1,
    streamable: bool = True,
) -> bool:
    """Defer pre-``q_width`` ``line_route(len(qids), carry_per_sample)`` whenever ``plan_cap * carry > room``."""
    return bool(
        int(p1) > int(p0)
        and bool(streamable)
        and max(1, int(plan_cap)) * int(carry_per_sample) > int(room_bytes)
    )


def response_group_size(meta, mesh_xy, *, n_samples, carry_per_sample, stream_workspace,
                        selection=(0, 0)):
    """Largest sample group whose carry and stream workspace fit, and its room.

    One route and no dial: every sample in one group when it fits (symmetric
    decks), otherwise the largest group that does (about four on a
    two-component deck without q symmetry, where the carry is G/2 Green tiles).
    ``selection`` is the (resident, workspace) bytes that run beside the
    group's carry after its stream: the line selection's reservation plus the
    sample Dyson value and slope solves admitted inside it (:func:`_dyson_phase`).  The group must fit the
    capacity ledger (the deck budget ``memory_per_device_gb`` less the inherited
    peak, the reserved live stages and the runtime reserve): the one size that
    follows the budget, because a larger group buys more than 10 % per map and
    the group moves no number (the rule is fitted on every sample at once).  On
    the device the stream and the selection are two phases, so a group's new
    bytes are its carry plus the larger phase.  Returns ``(size, fixed, room,
    live)``: the group's bytes beside its carry, the ledger's room, and the
    budget less that room.  Every rank computes the same group.
    """
    from common.gpu_utils import device_budget_bytes
    from runtime.aot_memory import agreed_chunk, agreed_chunks
    ledger = meta.tangential_capacity
    # These compiled prices can differ between ranks. Agree them in a single
    # collective before choosing the first group signature, not only after
    # check_chunk has already built a size-dependent executable.
    neg_ws, *neg_sel, device_room = agreed_chunks(
        -int(stream_workspace),
        *(-int(value) for value in selection),
        int(ledger.room_bytes_per_rank(ledger.live_stages)),
    )
    stream_workspace = -neg_ws
    selection = tuple(-v for v in neg_sel)
    fixed = max(int(stream_workspace), int(selection[0]) + int(selection[1]))
    fits = lambda g: (ledger.preview(resident_bytes_per_rank=g*carry_per_sample+int(selection[0]),
        workspace_bytes_per_rank=max(stream_workspace, int(selection[1])),
        concurrent_with=ledger.live_stages)["device_budget_status"] == "PASS"
        and g*carry_per_sample + fixed <= device_room)
    size = 1   # at one sample the admission refuses with the actual compiled bytes
    while size < n_samples and fits(size+1):
        size += 1
    return agreed_chunk(size), fixed, device_room, int(device_budget_bytes()) - device_room


def response_bank_residence(meta, *, segments, n_samples, carry_per_sample, group_size, host_reserved=0):
    """Where this map's χ bank (value and slope of every sample) lives.

    The rule of the tangential bank (``tangential_screening._bank_residence``):
    on the devices when every sample fits one group (``group_size``, from the
    capacity ledger and the compiled stream); otherwise streamed, the stream
    running once with every sample and each row pass written out
    (``file_io.slab_io.StreamedBank``): to host memory when the bank takes at most
    half of this process's host budget beside ``host_reserved`` (a host-tier
    W bank), else to per-rank files.  A stream without the row-pass engine
    (``segments`` ``None``: the full-k Green route) keeps sample groups on
    the devices.  Every rank computes the same answer.
    Returns ``(residence, receipt)``.
    """
    from common.collectives import disk_q_spill_policy
    from common.gpu_utils import host_bytes_per_process
    total = int(n_samples) * int(carry_per_sample)
    receipt = dict(bytes_per_rank=total, group_size=int(group_size))
    if int(group_size) >= int(n_samples):
        return "device", dict(receipt, reason="every sample fits one group on the devices")
    if segments is None:
        return "device", dict(receipt, reason="no row-pass engine on this stream; sample groups")
    if disk_q_spill_policy() == "on":
        receipt["half_host_budget_bytes_per_rank"] = 0
        return "file", dict(receipt, reason="streamed; LORRAX_DISK_Q_SPILL=1 forces per-rank disk tier")
    # host_reserved (e.g. a host-tier W bank created via MAP_POPULATE mmap) is
    # ALREADY faulted into physical RAM and subtracted from live MemAvailable
    # (and CPU lxkit.memory.room).  Add back 0.9 * host_reserved (full hr on CPU)
    # before halving so we enforce (total + hr) <= 0.5 * 0.9 * M_0 instead of
    # double-subtracting hr and collapsing to disk while 60%+ RAM is free.
    hr = max(0, int(host_reserved))
    host_cap = int(host_bytes_per_process() + 0.9 * hr) // 2
    if jax.default_backend() == "cpu":
        from lxkit import memory as _lx_memory
        from runtime.aot_memory import agreed_chunk
        _cpu_room = int(agreed_chunk(int(_lx_memory.room(bucketed=False))))
        host_cap = min(host_cap, max(0, int(_cpu_room + hr) // 2))
    receipt["half_host_budget_bytes_per_rank"] = host_cap - hr
    if total <= receipt["half_host_budget_bytes_per_rank"]:
        return "host", dict(receipt, reason="streamed; fits half the host budget")
    return "file", dict(receipt, reason="streamed; exceeds half the host budget")


def _sample_members(members, line_span, committed):
    """One dense-first consumption order, retaining each raw carry's row index."""
    p0, p1 = line_span
    order = sorted(enumerate(members), key=lambda member: p0 <= member[1] < p1)
    return order, [(row, sample) for row, sample in order if not committed(sample)]


def produce_sample_bank(wfns, meta, config, *, mesh_xy, sym, sample_plan, bank_io,
                        vertex=None, contact=None, direct_head=None, print_fn=print):
    """Stage A: integrate value and derivative together, one frequency at a time.

    A fitted line sample off the imaginary axis stores only its direction
    panels: its directions are selected from W(z) itself and the constructor
    reads nothing else from it (``gw.tangential_directions.LineSelection``).
    Samples on the imaginary axis and held samples are stored dense.
    """
    _sb_holder = [None]
    try:
        return _produce_sample_bank_impl(
            wfns, meta, config, mesh_xy=mesh_xy, sym=sym, sample_plan=sample_plan,
            bank_io=bank_io, vertex=vertex, contact=contact,
            direct_head=direct_head, print_fn=print_fn, _sb_holder=_sb_holder,
        )
    finally:
        if _sb_holder[0] is not None:
            _sb_holder[0].release(suppress_error=True)


def _produce_sample_bank_impl(wfns, meta, config, *, mesh_xy, sym, sample_plan, bank_io,
                              vertex=None, contact=None, direct_head=None, print_fn=print,
                              _sb_holder=None):
    _prewarm_response_imports()
    with timing.section('bank.setup', announce=True):
        header,qids,census = _bank_context(wfns,meta,sym,bank_io,mesh_xy)
        authenticate_sample_plan(sample_plan,header)
        z = bank_points(sample_plan)
        receipt = _receipt("samples",census,bank_io)
        # Time reversal measured broken: both particle-hole orientations keep
        # independent weights. The retarded stream already forms the partner as
        # conj in R space (the -q orientation); remote cells add the odd kernel.
        # ordered=True stores the physical orientation W_q = FT_q[W].
        ordered = vertex is not None or not bool(sym.trs_allowed)
        tr_odd_census = bool(config.debug.sigma_freq_debug_output)
        certify_trim = (not ordered and sample_plan.get("tail_compression", {}).get("trim_closure")
                        == "verified-real-charge-v1")

        if ordered != bool(header.get("ordered")):
            raise ValueError("GATE response_representation: got: a bank whose ordered layout disagrees "
                             "with the measured time reversal; fix: rebuild the bank")
        # Line-panel samples [p0, p1). On the ordered route each one also needs
        # its minus-q partner W_q(-conj z) = conj(W_{-q}(z)): the exact -q rows of
        # the same stream, conjugated, through parent q's own V (and contact).
        # An imaginary node is its own partner.
        p0, p1 = (int(v) for v in header["line_panels"]["sample_span"])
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
                full_q_rows=len(set(qids.tolist()+partner_qids.tolist())),
                green_stream="union of exact q and minus-q output rows in the same response panel",
                dyson="original parent V/contact for both; consumed by the line selection, never stored")

        # A unitary operation that maps every q to -q (inversion) gives the
        # partner rows from the parent rows on load (TASTE 97), so the stream
        # carries no -q rows; otherwise they are streamed.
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
                rows = list(dict.fromkeys(rows+partner_qids[first:last].tolist()))
            return tuple(rows)

        def committed(sample):
            if p0 <= sample < p1:
                return bool(np.asarray(header["line_written"], bool)[:, sample-p0].all())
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
    face_bytes = 16*n*n//mesh_xy.size
    caller_live = ambient
    dyson, solve_slope, _, receipt["algebra"] = response_algebra(meta, config,
        mesh_xy=mesh_xy, n=n, photon=vertex is not None)
    from common import collectives as _coll_rb
    from .v_source import is_v_source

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

    roots_staged = False
    roots = held = None
    _held_spans: dict[tuple[int, int, int], object] = {}
    dyson_is_local = (vertex is None and receipt["algebra"]["execution"] == "local")
    if vertex is None:
        # Defer _coulomb_batch + dyson.place(roots) until AFTER integrate_response_group
        # so chi0(z) never loses ~1.87 GB of VRAM to idle Coulomb roots; also spill any
        # stale GPU cache entries from a prior SC map to host RAM (zero recompute).
        _spill_coulomb_cache_gpu(keep_sqrt=False)
        roots_staged = _predict_roots_staged(
            meta, config, bank_io, mesh_xy, (0, len(qids)), wfns=wfns,
        )
        if roots_staged:
            dyson_ambient = ambient
        else:
            root_stage, _ = _reserve(meta, "coulomb_roots", len(qids) * face_bytes, book=False)
            dyson_ambient = ambient + (root_stage,)
    else:
        roots = held = bank_io["photon_v"]
        dyson_ambient = ambient

    def _abstract_dyson_roots():
        if vertex is not None:
            return bank_io["photon_v"], bank_io["photon_v"]
        if roots_staged:
            return None, None
        face_sh = NamedSharding(mesh_xy, P(None, "x", "y"))
        r_abs = jax.ShapeDtypeStruct((len(qids), n, n), jnp.complex128, sharding=face_sh)
        if dyson_is_local:
            p_dev = int(mesh_xy.size)
            bp = -(-len(qids) // p_dev) * p_dev
            h_abs = jax.ShapeDtypeStruct(
                (bp, n, n), jnp.complex128,
                sharding=NamedSharding(mesh_xy, P(("x", "y"), None, None)),
            )
        else:
            h_abs = r_abs
        return r_abs, h_abs

    def _spill_face_roots():
        nonlocal roots
        if roots is None or roots_staged or vertex is not None or _coll_rb.is_host_spill(roots):
            return
        spilled = _coll_rb.spill_to_host(roots, delete=True)
        for _ck, _cent in list(_COULOMB_ROOTS.items()):
            if _cent[0] is roots:
                _COULOMB_ROOTS[_ck] = (spilled, _cent[1], _cent[2])
        _spill_coulomb_cache_gpu(keep_sqrt=True)
        roots = spilled

    def _get_face_root_span(q0: int, q1: int):
        h_base = roots
        restored = False
        if _coll_rb.is_host_spill(h_base):
            h_base = _coll_rb.restore_from_host(h_base, consume=False)
            restored = True
        if q0 == 0 and q1 == len(qids):
            return h_base, restored
        sl = _q_span_slice(h_base, q0, q1, mesh_xy)
        if restored:
            _coll_rb.release_host_spill(h_base)
        return sl, True

    def _get_held_span(q0: int, q1: int, pad_to: int | None = None):
        """Return placed roots for ``[q0, q1)`` (padded to ``pad_to``), cached per span on local Dyson."""
        nb_sp = int(q1 - q0)
        eff_w = nb_sp if pad_to is None else max(nb_sp, int(pad_to))
        key = (int(q0), int(q1), eff_w)
        cached = _held_spans.get(key)
        if cached is not None:
            if _coll_rb.is_host_spill(cached):
                cached = _coll_rb.restore_from_host(cached, consume=True)
                _held_spans[key] = cached
            return cached
        h_sp, owned = _get_face_root_span(q0, q1)
        try:
            if eff_w > nb_sp:
                from .w_dyson import _pad_zero_q_program
                h_pad = _pad_zero_q_program(mesh_xy, eff_w - nb_sp)(h_sp)
                if owned:
                    _coll_rb.release_host_spill(h_sp)
                h_sp, owned = h_pad, True
            placed = dyson.place(h_sp)
            if owned and placed is not h_sp:
                _coll_rb.release_host_spill(h_sp)
        except BaseException:
            if owned:
                _coll_rb.release_host_spill(h_sp)
            raise
        if dyson_is_local or (q0 == 0 and q1 == len(qids) and eff_w == len(qids)):
            _held_spans[key] = placed
        return placed

    def _ensure_roots_for_dyson(planned_spans=()):
        """Load Coulomb roots lazily after chi0 and build span-cached batch roots without holding duplicates."""
        nonlocal roots, held, roots_staged
        if vertex is not None:
            return
        if roots is None:
            roots, inverse, _ = _coulomb_batch(
                meta, config, bank_io, mesh_xy, (0, len(qids)), execute,
                allow_staged=True, need_inv=False, wfns=wfns,
                stage_plan=_sample_stage_plan,
            )
            del inverse
            roots_staged = is_v_source(roots) and not roots.is_resident
            _spill_coulomb_cache_gpu(keep_sqrt=True)
            if roots_staged:
                held = roots
                return
            if dyson_is_local and dyson.pair("batch") is not None and not certify_trim and not tr_odd_census:
                spans_to_place = list(planned_spans) if planned_spans else [(0, len(qids), len(qids))]
                for _q0, _q1, _pw in spans_to_place:
                    _get_held_span(_q0, _q1, _pw)
                # Spill face roots to host RAM once batch spans are placed: ZERO duplicate roots+held on GPU.
                _spill_face_roots()
            else:
                held = roots
        elif not roots_staged and not dyson_is_local and _coll_rb.is_host_spill(roots):
            roots = _coll_rb.restore_from_host(roots, consume=False)
            held = roots

    def _vacate_roots_for_chi0():
        """Spill any live GPU Coulomb roots / batch spans to host before subsequent groups' chi0."""
        nonlocal held
        if vertex is not None or roots_staged:
            return
        for _k, _v in list(_held_spans.items()):
            if _v is not None and isinstance(_v, jax.Array) and not _v.is_deleted():
                if _v is roots:
                    continue
                _held_spans[_k] = _coll_rb.spill_to_host(_v, delete=True)
        _spill_face_roots()
        if held is not None and isinstance(held, jax.Array) and held is not roots and not held.is_deleted():
            held = None

    def _release_held_spans():
        nonlocal held
        for _k, _v in list(_held_spans.items()):
            if _v is not None and _v is not roots and _v is not bank_io.get("photon_v"):
                _coll_rb.release_host_spill(_v)
        _held_spans.clear()
        held = None

    carry_per_sample = 2*len(response_rows)*face_bytes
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
        if not roots_staged or vertex is not None:
            return False
        import inspect
        from .w_isdf import dyson_sym_sweep_1q
        return "output_layout" in inspect.signature(dyson_sym_sweep_1q).parameters

    def _effective_line_layout(sel) -> str:
        if sel is None or sel.execution != "local":
            return "face"
        if roots_staged:
            return "batch" if _sweep_supports_batch_output() else "face"
        return "batch" if dyson.pair("batch") is not None else "face"

    def line_route(width, carry):
        """The line selection of ``width`` parents beside ``carry`` bytes: (selection,
        resident, workspace), its route admitted at ``width`` (local or face)."""
        ledger.live_stages = dyson_ambient
        execution, resident, workspace = line_selection_execution(
            _line_rows, mesh=mesh_xy, ledger=ledger, nq=width, carry=carry,
            eigh_backend=face_eigh_backend, line_direction_cap=_line_cap)
        # A face selection's eigh stacks are decided in the room its admission leaves.
        room = line_selection_room(ledger, resident, carry=carry) if execution == "face" else None
        return line_selector(execution, width, room), resident, workspace

    def line_selector(execution, width, room):
        if vertex is None:
            from .tangential_directions import charge_line_selection
            return charge_line_selection(meta, mesh_xy=mesh_xy, ordered=ordered,
                                         execution=execution, nq=width,
                                         eigh_backend=face_eigh_backend, room=room)
        from .tangential_sectors import sector_line_selection
        return sector_line_selection(bank_io, meta, mesh_xy=mesh_xy, execution=execution, nq=width,
                                     eigh_backend=face_eigh_backend, room=room)

    selection, selection_resident, selection_workspace = None, 0, 0
    _room_before_line = _plan_room(dyson_ambient)
    _streamable_line = bool(vertex is not None or getattr(wfns, "green_parent", None) is not None)
    _held_rule_pre = (getattr(meta, "tangential_response_rules", None) or {}).get("frequency")
    _est_plan_cap = (
        max(len(g["members"]) for g in _held_rule_pre["rule_groups"])
        if (_held_rule_pre is not None and _held_rule_pre.get("rule_groups"))
        else len(z)
    )
    # Defer pre-q_width line_route(len(qids), carry_per_sample) whenever
    # plan_cap * carry_per_sample > room (not only carry_per_sample > room!):
    # wait for q_width and admit line_route(line_width, ...) ONCE on streamed runs.
    _defer_line_route = _should_defer_line_route(
        p0=p0, p1=p1, carry_per_sample=carry_per_sample,
        room_bytes=_room_before_line, plan_cap=_est_plan_cap,
        streamable=_streamable_line,
    )
    if p1 > p0 and not _defer_line_route:
        # The line selection runs beside one sample's carry; its route is
        # admitted here so the group size below leaves room for it.
        selection, selection_resident, selection_workspace = line_route(len(qids), carry_per_sample)
        receipt["line_selection"] = dict(execution=selection.execution, samples=[p0, p1],
            resident_bytes_per_rank=selection_resident, workspace_bytes_per_rank=selection_workspace)
    # A q-local selection reads whole matrices per rank: its line samples leave
    # the Dyson pair in the batch layout, with no exchange to the face and back.
    line_layout = _effective_line_layout(selection)
    subtile_2d = None
    with timing.section('bank.window_geometry', announce=True,
                              label="tangential frequency rule construction"):
        support = response_support(wfns, meta, sample_plan, receipt, print_fn=print_fn)
        ledger.live_stages = ambient
        _force_2d = bank_io.get("_force_chi_subtile_2d") if isinstance(bank_io, dict) else None
        _ordered_pair_ok = bool(partnered and vertex is None and direct_head is None
                                and not certify_trim and not tr_odd_census)
        _has_dense_samples = bool(p0 > 0 or p1 < len(z))
        tables_reserved = []

        def reserve_kconv_tables():
            """The kconv tables a stream placed stay on the devices beside every later
            phase: a live stage, counted once (after the first stream program is built)."""
            nonlocal ambient, dyson_ambient
            if vertex is None and not tables_reserved:
                from .w_isdf import charge_kconv_table_bytes
                tables, _ = _reserve(meta, "kconv_tables", charge_kconv_table_bytes(), book=False)
                tables_reserved.append(tables)
                ambient += (tables,)
                dyson_ambient += (tables,)
                ledger.live_stages = ambient
        from runtime.aot_memory import agreed_chunk, check_chunk
        from lxkit import memory
        scratch = _stream_scratch(wfns, meta, mesh_xy, vertex)

        # Build the shared-node quadrature rule FIRST (when not using block
        # quadrature) because the rule does not depend on group_size: knowing
        # the largest actual rule group (plan_cap, e.g. 6 instead of len(z)=13)
        # lets BOTH SubTile2D and device_groups() price 2 * plan_cap instead of
        # 2 * len(z) (avoiding 32x32 sub-tile over-splitting and double compiles).
        _room_amb = _plan_room(ambient)
        _room_dyson_amb = _plan_room(dyson_ambient)
        rules_pre = (None if "blocks" in support else
                     response_quadrature(meta, sample_plan, receipt, support,
                                         group_size=len(z), print_fn=print_fn))
        plan_cap = (len(z) if rules_pre is None else
                    max(len(g["members"]) for g in rules_pre["groups"]))
        if (p1 > p0 and selection is None
                and not _should_defer_line_route(
                    p0=p0, p1=p1, carry_per_sample=carry_per_sample,
                    room_bytes=_room_dyson_amb, plan_cap=plan_cap, streamable=_streamable_line,
                )):
            selection, selection_resident, selection_workspace = line_route(len(qids), carry_per_sample)
            receipt["line_selection"] = dict(
                execution=selection.execution, samples=[p0, p1],
                resident_bytes_per_rank=selection_resident,
                workspace_bytes_per_rank=selection_workspace,
            )
            line_layout = _effective_line_layout(selection)

        def _choose_subtile_for(g_eff: int, *, out_host_spill: bool):
            if vertex is None and getattr(wfns, "green_parent", None) is not None and "blocks" not in support:
                return _choose_tangential_subtile_2d(
                    wfns, meta, mesh_xy,
                    n_out=2 * int(g_eff), n_q_out=len(response_rows),
                    out_host_spill=bool(out_host_spill),
                    _force_chi_subtile_2d=_force_2d,
                )
            return None

        subtile_2d = _choose_subtile_for(
            plan_cap,
            out_host_spill=bool(roots_staged or plan_cap * carry_per_sample > _room_amb),
        )
        segments = stream_segments(wfns, meta, mesh_xy, len(response_rows), vertex, subtile_2d=subtile_2d)

        if (p1 > p0 and selection is not None
                and not (segments is not None and plan_cap * carry_per_sample > _room_dyson_amb)
                and hasattr(selection, "precompile_ahead")):
            selection.precompile_ahead()

        def device_groups():
            """The largest sample group on the devices: the ledger's, then the compiled check
            (runtime.aot_memory.check_chunk: the carry a donated argument the caller
            allocates, the mode-11 scratch a run-time draw)."""
            nonlocal selection, selection_resident, selection_workspace, line_layout
            ledger.live_stages = dyson_ambient
            if p1 > p0 and selection is None:
                selection, selection_resident, selection_workspace = line_route(len(qids), carry_per_sample)
                receipt["line_selection"] = dict(
                    execution=selection.execution, samples=[p0, p1],
                    resident_bytes_per_rank=selection_resident,
                    workspace_bytes_per_rank=selection_workspace,
                )
                line_layout = _effective_line_layout(selection)
            chosen_d = (0, 0) if selection is None else (selection_resident, selection_workspace)
            if roots_staged:
                d_phase = (0, 3 * face_bytes)
            else:
                r_abs, h_abs = _abstract_dyson_roots()
                d_phase = _dyson_phase(
                    dyson, solve_slope, r_abs, h_abs, mesh_xy, receipt["algebra"]["execution"],
                    nq=len(qids), n=n, extra=() if vertex is None else (contact,),
                    mirrored=mirror is not None, pair_layout=line_layout,
                    ordered_pair=_ordered_pair_ok, pref=receipt["algebra"]["prefactor"],
                    has_dense=_has_dense_samples,
                )
            chosen_d = tuple(a + b for a, b in zip(chosen_d, d_phase))
            workspace, whole = _stream_workspace(wfns, meta, mesh_xy, support, q_ids=response_rows,
                n_outputs=2*plan_cap, ordered=ordered, vertex=vertex)
            reserve_kconv_tables()
            ledger.live_stages = dyson_ambient
            with timing.section('bank.plan.direct'):
                size, fixed, room, live = response_group_size(meta, mesh_xy, n_samples=plan_cap,
                    carry_per_sample=carry_per_sample, stream_workspace=workspace,
                    selection=chosen_d)
            with timing.section('bank.memcheck.direct'):
                check = check_chunk(
                    size, stage="response direct stream",
                    build=lambda g: _stream_executable(wfns, meta, mesh_xy, support,
                        q_ids=response_rows, n_outputs=2*g, ordered=ordered, vertex=vertex),
                    compiled=whole if size == plan_cap else None,
                    fixed=fixed, per_unit=carry_per_sample, room=room,
                    extra=lambda g, _: g*carry_per_sample + scratch)
            return check, agreed_chunk(check.chunk), live, room

        check = None
        if segments is not None and (
            plan_cap * carry_per_sample > _plan_room(dyson_ambient)
            or (subtile_2d is not None and bool(getattr(subtile_2d, "out_host_spill", False)))
        ):
            group_size = 0
        else:
            check, group_size, live, room = device_groups()
        host_reserved = (bank_io["path"].payload_bytes_per_rank()
                         if getattr(bank_io["path"], "memory_kind", None) == "host" else 0)
        residence, residence_receipt = response_bank_residence(
            meta, segments=segments, n_samples=plan_cap, carry_per_sample=carry_per_sample,
            group_size=group_size, host_reserved=host_reserved)
        stream_bank = None
        if residence != "device":
            from common.collectives import disk_q_spill_policy
            from file_io.slab_io import StreamedBank
            disk_group = plan_cap
            _force_disk_stream = (disk_q_spill_policy() == "on")
            if _force_disk_stream and residence != "file":
                residence = "file"
                residence_receipt = dict(
                    residence_receipt,
                    reason="streamed; LORRAX_DISK_Q_SPILL=1 forces per-rank disk tier",
                )

            def _rule_passes(g_val: int) -> int:
                g_i = max(1, int(g_val))
                if rules_pre is not None:
                    return sum(-(-len(r["members"]) // g_i) for r in rules_pre["plan"]["rule_groups"])
                return -(-plan_cap // g_i)

            _orig_passes = _rule_passes(plan_cap)
            _half_host = int(residence_receipt.get("half_host_budget_bytes_per_rank", 0))
            if (not _force_disk_stream and residence == "file" and carry_per_sample > 0
                    and 2 * carry_per_sample <= _half_host):
                _host_group = min(plan_cap, _half_host // carry_per_sample)
                if _host_group >= 2 and _rule_passes(_host_group) <= 2 * _orig_passes:
                    residence = "host"
                    disk_group = int(_host_group)
                    residence_receipt = dict(
                        residence_receipt,
                        bytes_per_rank=disk_group * carry_per_sample,
                        reason=f"streamed; fits half the host budget in host groups of {disk_group} samples",
                    )
            if disk_group != plan_cap:
                subtile_2d = _choose_subtile_for(disk_group, out_host_spill=True)
                segments = stream_segments(
                    wfns, meta, mesh_xy, len(response_rows), vertex, subtile_2d=subtile_2d,
                )
            # Avoid crushing SubTile2D below min_subtile_width=128 when halving
            # disk_group widens the sub-tile WITHOUT increasing full-BZ chi0 sweeps.
            _min_subtile_width = 128
            if (subtile_2d is not None and _force_2d is None
                    and min(int(subtile_2d.S_rows), int(subtile_2d.S_cols)) < _min_subtile_width
                    and disk_group > 1):
                _cand_group = max(1, -(-disk_group // 2))
                if _cand_group < disk_group and _rule_passes(_cand_group) <= _orig_passes:
                    _cand_sub = _choose_subtile_for(_cand_group, out_host_spill=True)
                    _cur_min = min(int(subtile_2d.S_rows), int(subtile_2d.S_cols))
                    _cand_better = (
                        _cand_sub is None
                        or min(int(_cand_sub.S_rows), int(_cand_sub.S_cols)) > _cur_min
                    )
                    if _cand_better:
                        disk_group = int(_cand_group)
                        subtile_2d = _cand_sub
                        segments = stream_segments(
                            wfns, meta, mesh_xy, len(response_rows), vertex, subtile_2d=subtile_2d,
                        )
                        if (not _force_disk_stream and residence == "file"
                                and disk_group * carry_per_sample <= _half_host):
                            residence = "host"
                            residence_receipt = dict(
                                residence_receipt,
                                bytes_per_rank=disk_group * carry_per_sample,
                                reason=(
                                    f"streamed; fits half the host budget in host groups of "
                                    f"{disk_group} samples (widened SubTile2D)"
                                ),
                            )
            while True:
                stream_bank = StreamedBank(mesh_xy, root=bank_io["root"], label="chi",
                    kind=residence, n_out=2*disk_group, q=len(response_rows),
                    segments=segments[0], tile=segments[1])
                if stream_bank.fits:
                    if _sb_holder is not None:
                        _sb_holder[0] = stream_bank
                    break
                stream_bank = None
                if check is None:
                    check, group_size, live, room = device_groups()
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
        if residence == "device":
            if subtile_2d is not None and bool(getattr(subtile_2d, "out_host_spill", False)):
                # P1-7: StreamedBank fell back to device residency while subtile_2d was
                # sized assuming out_host_spill=True (no resident acc_box[0] budget).
                # Re-plan consistently with out_host_spill=False for group_size (returns
                # None to fall back to the priced direct stream when acc_box[0] won't fit).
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
        receipt["bank_residence"] = dict(residence_receipt, residence=residence)
        if rules_pre is None:
            rules = response_quadrature(meta, sample_plan, receipt, support,
                                        group_size=group_size, print_fn=print_fn)
        else:
            rules = rules_pre
            if group_size < plan_cap:
                rules["groups"] = [
                    dict(rule, **{key: rule[key][a:a + group_size] for key in
                                  ("members", "value", "derivative",
                                   "sampled_error", "coefficient_mass")})
                    for rule in rules["plan"]["rule_groups"]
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
        # Every tier needs only the largest actual group, not the planned cap.
        # Empty carry rows add zeros and are never read by a sample's solve.
        rules["slots"] = max(len(g["members"]) for g in rules["groups"])
        meta._last_direct_stream = dict(
            n_outputs=2 * rules["slots"], q_ids=tuple(response_rows),
            band_ranges=rules["band_ranges"], ordered=ordered, vertex=vertex,
            streamed=(stream_bank is not None))
        # Overlap charge moment kernel compilation with sample-bank GPU execution
        # ONLY when streamed_moment_totals cannot reuse the direct stream itself.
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
            pass_carry = 2*rules["slots"]*len(response_rows)*16*max(r*c for r, c, _ in segments[0])
            # The first segment's program places the kconv tables the rest share.
            if subtile_2d is not None and vertex is None and getattr(wfns, "green_parent", None) is not None:
                from .w_isdf import _charge_window_kconv
                _charge_window_kconv(
                    mesh_xy, (int(meta.nkx), int(meta.nky), int(meta.nkz)),
                    wfns.green_parent.plan, subtile_2d.R, n_out=1, complete=False,
                    cols=subtile_2d.S_cols,
                )
            else:
                response_stream(wfns, meta, mesh_xy=mesh_xy, q_ids=response_rows,
                    n_outputs=2*rules["slots"], pair_mode="direct", bank_carry=True, ordered=ordered,
                    vertex=vertex, band_ranges=rules["band_ranges"], stream_pass=0, node_poly=True)
            reserve_kconv_tables()
            finish = segments[2]
            receipt["bank_residence"].update(stream_bank.receipt(),
                device_bytes_per_rank=max(stream_bank.in_flight*pass_carry, 3*carry_per_sample))
    # The group accumulator is all-P sharded. Dense work and slab I/O batch
    # the irreducible parents of one frequency, with their own admission.
    progress = LoopProgress(len(z), title="polarizability chi0(z) and W(q, z) sweep",
                            item_name="frequency",
                            max_updates=min(len(z), 10)).start()

    def read_constant(span, bank_handle):
        """The photon W_inf - V of parents ``span`` (0 for charge), read from the bank."""
        if vertex is None:
            return 0.
        io_started = time.monotonic()
        constant = read_tangential_bank(bank_handle, span, meta=meta, header=header,
                                         fields=("constant",))["constant"]
        receipt["seconds"]["io"] = receipt["seconds"].get("io",0.)+time.monotonic()-io_started
        return constant

    def solve(raw, partner, q0, q1, bank_handle, sample, need_value=True, layout="face",
              constant=None, preserve_raw=False, pad_to=None):
        """W and dW/ds of parents [q0, q1) at one sample, as the bank stores them.

        ``layout='batch'`` (a charge line sample beside a q-local selection)
        returns both in the batch layout.  ``constant``: the span's W_inf - V
        when the caller holds it (a line span's two solves), else read here.
        ``preserve_raw=True`` keeps ``_MemberPair._pair`` buffers live across
        orientation 0 when orientation 1 will still read ``raw`` (P0-1).
        """
        mirrored = partner and mirror is not None
        selected = (partner_qids if partner and not mirrored else qids)[q0:q1]
        rows = np.asarray([row_index[int(q)] for q in selected])
        # Resident/photon Dyson programs compile fixed donate_argnums for chi rows, so
        # copy _MemberPair._pair when orientation 1 will still read it; staged 1-q
        # Dyson preserves _MemberPair._pair without copying by disabling donation.
        copy_pair_for_donate = bool(preserve_raw and not (roots_staged and vertex is None))

        def chi_rows(fields, *, conjugate=False):
            """The rows of each field (0 χ, 1 dχ/ds), every field through one mirror call."""
            view = (raw if isinstance(raw, (_MemberRows, _MemberPair, _RowWindow, _MappedRowWindow))
                    else _MemberRows(raw, 0))
            if not mirrored:
                if copy_pair_for_donate and isinstance(view, _MemberPair):
                    return tuple(view.take(i, rows, conjugate=conjugate, copy=True) for i in fields)
                return tuple(view.take(i, rows, conjugate=conjugate) for i in fields)
            # The partner rows are formed in parent tiles (runtime.tiles): one
            # tile's unfold transients beside the collected stacks.
            from runtime.tiles import tile_units
            step = tile_units(MIRROR_TILE_STACKS * len(fields) * face_bytes, len(rows))
            parts = [mirror(tuple(view.take(i, rows[a:a+step]) for i in fields), q0+a,
                            q0+min(a+step, len(rows))) for a in range(0, len(rows), step)]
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
                direct_head["Wc_minus_q"][sample] if partner
                else direct_head["Wc"][sample])
            def gamma_add(packed, coefficient):
                return add_direct_gamma_field(packed, coefficient,
                    gamma_vectors=direct_head["gamma_vectors"],
                    layout=bank_io["photon_layout"], mesh=mesh_xy)
        # The rows this sample gathers from the carry (and a partner's conjugate beside them)
        # are live until its Dyson programs consume them: a named reservation every room sees.
        fields = 2 if need_value else 1
        live_rows = ledger.live_stages
        rows_stage, _ = _reserve(meta, "sample_rows", 0, (fields + bool(partner)) * len(rows) * face_bytes,
                                 book=False)
        ledger.live_stages = live_rows + (rows_stage,)
        chi, *chi_value = chi_rows((1, 0) if need_value else (1,), conjugate=bool(partner))
        if need_value:
            chi_value, = chi_value
        # The Dyson programs consume their χ rows (donated); the debug census reads them after.
        census_chi = chi_value + 0 if need_value and ordered and tr_odd_census and not partner else None
        if roots_staged and vertex is None:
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
            if need_value:
                _can_consume_chi = (id(chi_value) not in _preserved_ids)
                _sweep_params = inspect.signature(dyson_sym_sweep_1q).parameters
                _chi_box = [chi_value]
                _dchi_box = [chi]
                _donate_chi_eff = True if nb_span > 1 else _can_consume_chi
                _donate_dchi_eff = True if nb_span > 1 else _can_consume_dchi

                def _take_span(box, a: int, b: int, *, can_consume: bool, donate_eff: bool):
                    arr = box[0]
                    if a == 0 and b == nb_span:
                        if can_consume:
                            box[0] = None
                            return arr
                        return jnp.copy(arr) if donate_eff else arr
                    sl = _q_span_slice(arr, a, b, mesh_xy)
                    if can_consume and b >= nb_span:
                        box[0] = None
                        _coll_d.release_host_spill(arr)
                    return sl

                def _chi_1q(pos, _q):
                    return _take_span(
                        _chi_box, int(pos), int(pos) + 1,
                        can_consume=_can_consume_chi, donate_eff=_donate_chi_eff,
                    )

                def _dchi_1q(pos, _q):
                    return _take_span(
                        _dchi_box, int(pos), int(pos) + 1,
                        can_consume=_can_consume_dchi, donate_eff=_donate_dchi_eff,
                    )

                def _chi_span(a, b):
                    return _take_span(
                        _chi_box, int(a), int(b),
                        can_consume=_can_consume_chi, donate_eff=_donate_chi_eff,
                    )

                def _dchi_span(a, b):
                    return _take_span(
                        _dchi_box, int(a), int(b),
                        can_consume=_can_consume_dchi, donate_eff=_donate_dchi_eff,
                    )

                _sweep_kw = dict(
                    q_indices=range(q0, q1),
                    n=n,
                    pref=dyson_pref,
                    mesh_xy=mesh_xy,
                    backend=dyson_backend,
                    batched_route=dyson_route,
                    wfns=None,
                    donate_chi=_donate_chi_eff,
                    donate_dchi=_donate_dchi_eff,
                )
                if "chi_span_fn" in _sweep_params:
                    if _dchi_1q is not None and "dchi_span_fn" not in _sweep_params:
                        _sweep_kw["chi_span_fn"] = lambda a, b: (_chi_span(a, b), _dchi_span(a, b))
                    else:
                        _sweep_kw["chi_span_fn"] = _chi_span
                if "dchi_span_fn" in _sweep_params:
                    _sweep_kw["dchi_span_fn"] = _dchi_span
                if "output_layout" in _sweep_params and layout == "batch":
                    _sweep_kw["output_layout"] = "batch"
                try:
                    value, slope = dyson_sym_sweep_1q(
                        roots,
                        chi_1q_fn=_chi_1q,
                        dchi_1q_fn=_dchi_1q,
                        **_sweep_kw,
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
                    with roots.open_session(range(q0, q1)):
                        for pos, q_idx in enumerate(range(q0, q1)):
                            h_1q = wc_1q = dchi_1q = None
                            try:
                                h_1q = roots.read_1q(q_idx, mesh_xy)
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
                                s_1q = dyson_sym_slope_1q(
                                    h_1q, wc_1q, dchi_1q, n=n, pref=dyson_pref,
                                    mesh_xy=mesh_xy, donate_dchi=_don_dchi_s, consume_h=True,
                                )
                            finally:
                                if h_1q is not None:
                                    _coll_d.release_host_spill(h_1q)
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
                except BaseException:
                    for _sp in slope_parts:
                        _coll_d.release_host_spill(_sp)
                    slope_parts.clear()
                    raise
                finally:
                    if _can_consume_dchi and _dchi_s_box[0] is not None:
                        _coll_d.release_host_spill(_dchi_s_box[0])
                        _dchi_s_box[0] = None
            h = roots
        else:
            # Pad partial tail spans BEFORE Dyson so ONE 'batch' executable handles all spans
            # (zero tail 'batch' -> 'face' layout flip; padded zero rows solve A=I -> wc=dw=0).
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
            h = None
            if need_value and (use_batch_for_face or dyson.pair(layout) is not None):
                # Wc and dWc/ds in one program on span-cached placed roots (zero per-solve
                # dyson.place all-to-all). When line_layout=='batch', reuse the already-compiled
                # batch pair LU Dyson kernel and reshard each output to face sequentially.
                pair_kind = "batch" if use_batch_for_face else layout
                if _pad_rows > 0:
                    from .w_dyson import _pad_zero_q_program
                    _pfn = _pad_zero_q_program(mesh_xy, _pad_rows)
                    _cv_p = _pfn(chi_value)
                    _c_p = _pfn(chi)
                    if _cv_p is not chi_value:
                        _coll_rb.release_host_spill(chi_value)
                    if _c_p is not chi:
                        _coll_rb.release_host_spill(chi)
                    chi_value, chi = _cv_p, _c_p
                held_sp = _get_held_span(q0, q1, nb_span + _pad_rows if _pad_rows > 0 else None)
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
                h_face, h_owned = _get_face_root_span(q0, q1)
                try:
                    if need_value:
                        value = execute(dyson.value, (h_face, chi_value) + (() if vertex is None else (contact,)),
                                        "sample_dyson")
                        if vertex is not None:          # charge: constant 0 (no copy of Wc)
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
                    slope = execute(solve_slope, (h_face, w, chi), "sample_slope")
                    del w
                finally:
                    if h_owned and not (certify_trim or tr_odd_census):
                        _coll_rb.release_host_spill(h_face)
                    else:
                        h = h_face
        del chi
        ledger.live_stages = live_rows
        if head_update is not None:
            coefficient = (direct_head["dWc_minus_q_ds"][sample]
                           if partner else direct_head["dWc_ds"][sample])
            slope = gamma_add(slope, coefficient)
            value = gamma_add(value, head_update)
        if certify_trim and not partner:
            # Inspect the original dense operators while both fields still exist,
            # including real-line samples normally retained only as action panels.
            from common.collectives import xy_tile_mesh, release_host_spill as _rel_trim
            h_trim = h
            h_trim_owned = False
            if not roots_staged and h_trim is None:
                h_trim, h_trim_owned = _get_face_root_span(q0, q1)
            try:
                for iq in range(q0, q1):
                    full = int(qids[iq])
                    if _self_negative(full, meta):
                        roots_measured = receipt.setdefault("_trim_roots", {})
                        if iq not in roots_measured:
                            # Pass 3D (1, mu, nu) directly (matches _parent_row and avoids
                            # leaking a temporary 3D parent buffer from h.read_1q(...)[0]).
                            root = h_trim.read_1q(iq, mesh_xy) if roots_staged else _parent_row(h_trim, iq - q0, mesh_xy)
                            try:
                                roots_measured[iq] = _trim_field_program(xy_tile_mesh(root))(root, root)[0]
                            finally:
                                if roots_staged:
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
                # Both censuses read only self-negative (TRIM) parents at real
                # supports (Re z = 0); gated behind strict diagnostics so
                # production runs pay zero GPU->host sync overhead.
                trim_parents = [iq for iq in range(q0, q1) if _self_negative(int(qids[iq]), meta)]
                if trim_parents:
                    _reciprocity_census_batch(receipt, value, trim_parents, qids, q0,
                                              z[sample].imag, mesh_xy)
                    if ordered and tr_odd_census:
                        from common.collectives import release_host_spill as _rel_odd
                        h_odd = h
                        h_odd_owned = False
                        if not roots_staged and h_odd is None:
                            h_odd, h_odd_owned = _get_face_root_span(q0, q1)
                        try:
                            for iq in trim_parents:
                                part = slice(iq - q0, iq - q0 + 1)
                                h_part = h_odd.read_1q(iq, mesh_xy) if roots_staged else h_odd[part]
                                try:
                                    _tr_odd_census(receipt, dyson.value, h_part, census_chi[part], value[part], z[sample:sample + 1], int(qids[iq]))
                                finally:
                                    if roots_staged:
                                        _rel_odd(h_part)
                        finally:
                            if h_odd_owned:
                                _rel_odd(h_odd)
        return value, slope

    def solve_ordered_pair(raw, q0, q1):
        """Batched rank-local (+q, -q) charge Dyson pair for one ordered real-line span [q0, q1)."""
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
            held_span = _get_held_span(q0, q1)
            kern = _dyson_ordered_pair_kernel(
                mesh_xy, int(n), float(receipt["algebra"]["prefactor"]), int(nb))
            pair_p, pair_m = execute(
                kern, (held_span, chi_p, dchi_p, chi_m, dchi_m), "sample_dyson")
        finally:
            ledger.live_stages = live_rows
        return pair_p, pair_m

    def dense_spans(sample):
        """``[(q0, q1, need_value, need_slope), ...]`` of a dense sample still to write: a fresh
        frequency is one q_irr slab; partial restarts keep contiguous rows with identical
        value/slope masks together."""
        marked = np.asarray(header["sample_written"], bool)[:, dense_sample_rows(header, (sample,))[0]]
        edges = np.r_[0, 1+np.flatnonzero(np.any(marked[1:] != marked[:-1], axis=1)), len(qids)]
        return [(int(q0), int(q1), bool(~marked[q0][0]), bool(~marked[q0][1]))
                for q0, q1 in zip(edges[:-1], edges[1:]) if not marked[q0].all()]

    # On the streamed tier a sample's value and slope rows come back in q spans
    # (the read, its unpack and the next prefetch live at once), so a sample
    # larger than a card is solved span by span; one span when it fits.  Under
    # local linalg a span is at least P parents, one whole matrix per rank.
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
    # A line sample selects span by span too (including partnered non-centrosymmetric
    # magnets where mirror is None: +q is solved/selected, freed, and -q runs are read
    # into _MappedRowWindow). Only ONE LineSelection width (line_width) is compiled;
    # any short tail span is zero-padded BEFORE Dyson and masked via real_rows.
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
        if stream_bank is not None and int(w_val) < len(qids):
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
        """Shrink ``line_width`` down to a balanced span width when needed to unlock ``'local'``."""
        w_s = int(start_w)
        if w_s <= 1 or _line_local_fits(w_s):
            return _balance_span_width(len(qids), w_s) if w_s < len(qids) else w_s
        ranks_p = int(mesh_xy.size)
        if ranks_p > 1 and w_s > ranks_p:
            if not _line_local_fits(ranks_p):
                return w_s
            lo_k, hi_k = 1, (w_s - 1) // ranks_p
            best_k = 1
            while lo_k <= hi_k:
                mid_k = (lo_k + hi_k) // 2
                if _line_local_fits(mid_k * ranks_p):
                    best_k = mid_k
                    lo_k = mid_k + 1
                else:
                    hi_k = mid_k - 1
            n_l_tot = -(-len(qids) // ranks_p)
            n_r = -(-n_l_tot // best_k)
            bal_k = -(-n_l_tot // n_r)
            if 1 <= bal_k <= best_k and _line_local_fits(bal_k * ranks_p):
                return int(bal_k * ranks_p)
            return int(best_k * ranks_p)
        if ranks_p == 1 and _line_local_fits(1):
            lo_w, hi_w = 1, w_s - 1
            best_w = 1
            while lo_w <= hi_w:
                mid_w = (lo_w + hi_w) // 2
                if _line_local_fits(mid_w):
                    best_w = mid_w
                    lo_w = mid_w + 1
                else:
                    hi_w = mid_w - 1
            return int(best_w)
        return w_s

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
            selection, selection_resident, selection_workspace = line_route(_eff_lw, _line_carry(_eff_lw))
            if line_width is not None:
                line_selections = {line_width: selection}
            receipt.setdefault("line_selection", dict(samples=[p0, p1])).update(
                execution=selection.execution,
                resident_bytes_per_rank=selection_resident,
                workspace_bytes_per_rank=selection_workspace,
                **({"q_width": line_width} if line_width is not None else {}),
            )
            line_layout = _effective_line_layout(selection)
    if stream_bank is not None and (q_width is not None or line_width is not None):
        # Every read is one q span: its value and slope rows, the unpack and the prefetch.
        _span_read_w = q_width if q_width is not None else (
            line_width if (p0 == 0 and p1 == len(z)) else len(qids)
        )
        receipt["bank_residence"]["device_bytes_per_rank"] = max(
            stream_bank.in_flight * pass_carry,
            3 * 2 * int(_span_read_w) * face_bytes,
        )

    # Overlap first line-selection rSVD XLA compile and Round-0 constructor
    # direction-selection compiles with group direct-stream GPU execution.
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

    n_groups = len(rules["groups"])
    try:
      for g_idx, group in enumerate(rules["groups"], start=1):
        members = [int(m) for m in group["members"]]
        if all(committed(m) for m in members):
            for _ in members:
                progress.step()
            continue
        order, fresh = _sample_members(members, (p0, p1), committed)
        # Ensure zero Coulomb roots sit on GPU during chi0(z) quadrature.
        if stream_bank is not None and g_idx > 1:
            _vacate_roots_for_chi0()
        ledger.live_stages = ambient
        ledger.at_phase()
        name, _ = _reserve(meta, "bank_outputs", rules["slots"]*carry_per_sample if stream_bank is None
                           else receipt["bank_residence"]["device_bytes_per_rank"])
        ledger.live_stages = ambient+(name,)
        _grp_t0 = time.monotonic()
        if jax.process_index() == 0:
            log.info(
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
                log.info(
                    f"  [chi0] group {g_idx}/{n_groups} complete "
                    f"({time.monotonic() - _grp_t0:.2f} s)"
                )
            # Read the member's value and slope rows from the group carry at
            # each solve; no copy of its whole carry is made.
            take = lambda row: _MemberRows(raw_group, 2*row)
        else:
            # Each pass's rows of every member go to the bank as they finish;
            # each member's value and slope come back one ahead of its solve.
            with timing.section("spole.chi0"):
                integrate_response_group(wfns, meta, mesh_xy, rules, group, q_ids=response_rows,
                    execute=execute, receipt=receipt, ordered=ordered, vertex=vertex, bank=stream_bank,
                    outputs=[(2*row+k, 2*row+k) for row in sorted(row for row, _ in fresh) for k in (0, 1)],
                    subtile_2d=subtile_2d)
            with timing.section('bank.stream_commit'):
                stream_bank.commit()
            if jax.process_index() == 0:
                log.info(
                    f"  [chi0] group {g_idx}/{n_groups} complete "
                    f"({time.monotonic() - _grp_t0:.2f} s)"
                )
            # A sample larger than its q width reads one q span per solve (the
            # loop's own order); partnered non-centrosymmetric line samples also
            # emit each span's contiguous -q partner runs right after the +q span.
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
            raw_group = stream_bank.reader(_reader_schedule)
            take = ((lambda row: next(raw_group)) if finish is None
                    else (lambda row: finish(next(raw_group))))
        # Load / restore Coulomb roots lazily AFTER chi0 finishes (reclaims ~1.87 GB during chi0).
        ledger.live_stages = dyson_ambient + (name,)
        _ensure_roots_for_dyson(_planned_root_spans())
        io_started = time.monotonic()
        # One collective writer transaction per group, not per sample.
        # Vacate idle psi faces ONCE across the group's entire Dyson sweep when
        # F + 3M + lu_ws > 0.85 * budget (no-op on small/resident systems).
        from .screening import psi_face_bytes_per_rank as _psi_f_b, vacate_psi_faces_for_class2 as _vacate_f
        from .w_isdf import dyson_contexts as _dyson_ctx
        from distrib_la import lu_workspace_bytes as _lu_ws_b, mesh_platform as _mp_dyson
        _mp_name = str(_mp_dyson(mesh_xy))
        _dyson_vac_eligible = (vertex is None and (roots_staged or stream_bank is not None))
        _f_dyson = _psi_f_b(wfns, mesh_xy) if _dyson_vac_eligible else 0.0
        _is_dist_dyson = (receipt["algebra"]["execution"] != "local")
        _lu_ws_dyson = (
            float(_lu_ws_b(mesh_xy, int(n), np.complex128))
            if (_dyson_vac_eligible and _is_dist_dyson and _mp_name.upper() == "CUDA")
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
        with _vacate_f(
            wfns if _dyson_vac_eligible else None,
            mesh_xy,
            estimated_peak_with_f=_est_dyson_peak,
            stage_label="tangential sample Dyson",
            _force=bank_io.get("_force_vacate_dyson") if isinstance(bank_io, dict) else None,
        ), timing.section("spole.dyson"), tangential_bank_writer(bank_io["path"], meta=meta,
                expected_identity=bank_io["identity"], mesh_xy=mesh_xy) as (bank_handle, header, write):
            receipt["seconds"]["io"] = receipt["seconds"].get("io",0.)+time.monotonic()-io_started
            # Dense members first, line members (the selection, the bank's largest phase) last;
            # on the devices the last member's rows leave the group carry, which is freed
            # before that member's solves.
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
                if p0 <= sample < p1:
                    # Select from W(z) itself, then act with the minus-q partner on
                    # the same directions; only the panels reach the bank.
                    if np.asarray(header["line_written"], bool)[:, sample-p0].any():
                        raise ValueError(f"GATE response_line_panel: sample {sample} is partly committed; "
                                         "a line sample commits every parent at once; fix: rebuild the bank")
                    # The selection's phases are priced by their own programs (below).
                    stage, _ = _reserve(meta, "line_selection", selection_resident,
                                                    selection_workspace, book=False)
                    live = ledger.live_stages
                    ledger.live_stages = live + (stage,)
                    # line_selection times the selection alone: this sample's Dyson
                    # solves stay under their own dispatch keys, so the keys partition.
                    solved = lambda: sum(receipt["seconds"].get(k + "_dispatch", 0.)
                                         for k in ("sample_dyson", "sample_slope"))
                    started_selection = time.monotonic() - solved()
                    # A span's panels are spilled to host RAM whenever multiple spans
                    # exist so GPU VRAM holds at most one span at a time; tail spans
                    # are zero-padded to line_width so only ONE LineSelection compiles.
                    from .w_dyson import _pad_zero_q_program
                    from common import collectives as _coll_lp
                    _l_spans = line_spans()
                    _multi_span = len(_l_spans) > 1
                    _span_prog = (
                        LoopProgress(
                            len(_l_spans), title=f"line selection sample {sample}",
                            item_name="q-span", max_updates=min(len(_l_spans), 10),
                        ).start()
                        if _multi_span else None
                    )
                    span_panels = []
                    try:
                        for span in _l_spans:
                            nb_span = int(span[1] - span[0])
                            _pad_tail = (line_width is not None and nb_span < int(line_width))
                            sel = line_selections.get(line_width, selection) if line_width is not None else selection
                            # Pad partial tail spans BEFORE Dyson on charge batch runs so ONE 'batch'
                            # executable serves every span (zero tail 'batch' -> 'face' layout flip).
                            _pre_pad_batch = bool(
                                _pad_tail and line_layout == "batch" and not roots_staged
                                and vertex is None and not certify_trim and not tr_odd_census
                                and dyson.pair("batch") is not None
                            )
                            _span_layout = line_layout if _pre_pad_batch else ("face" if _pad_tail else line_layout)
                            _solve_pad_to = int(line_width) if _pre_pad_batch else None
                            rows = _RowWindow(take(row), span[0]) if _line_stream_chunked else raw
                            # The span's W_inf - V serves both orientations' solves.
                            constant = read_constant(span, bank_handle)
                            # The pair goes to the selection as a list it empties: W and dW/ds are
                            # freed once their selection blocks are cut.
                            ranks_xy = int(mesh_xy.size)
                            px_xy, py_xy = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
                            _chunked_noncentro = bool(partnered and mirror is None and _line_stream_chunked)
                            batch_ordered_pair = False
                            if (_ordered_pair_ok and _span_layout == "batch"
                                    and not roots_staged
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
                                    rows = raw = None      # every row of this member is read
                                pair = list(pair_p)
                                del pair_p
                            else:
                                pair = list(solve(rows, 0, *span, bank_handle, sample, layout=_span_layout,
                                                  constant=constant,
                                                  preserve_raw=bool(ordered or (_multi_span and not _line_stream_chunked)),
                                                  pad_to=_solve_pad_to))
                                pair_m = None
                                if (not ordered or _chunked_noncentro) and not _multi_span:
                                    rows = raw = None      # every row of this member is read
                                elif _chunked_noncentro:
                                    # Release +q span before reading -q partner runs.
                                    _coll_lp.release_host_spill(rows.value)
                                    rows = None
                            if _pad_tail and not _pre_pad_batch:
                                _pad_fn = _pad_zero_q_program(mesh_xy, int(line_width) - nb_span)
                                padded_pair = []
                                for _arr in pair:
                                    _p_arr = _pad_fn(_arr) if is_face(_arr) else _arr
                                    if _p_arr is not _arr:
                                        _coll_lp.release_host_spill(_arr)
                                    padded_pair.append(_p_arr)
                                pair = padded_pair
                            # Each phase over what is live at its entry: the cut blocks and normal
                            # matrices (the admitted resident) and the eigh stack's own program
                            # (place()); the mirror cuts the partner's blocks; the panels are to_face
                            # compiled at their fields.
                            memory.book(memory.priced(selection_resident + sel.eigh_bytes(), "line selection: "
                                "cut blocks (admitted) + the eigh stack's program", increment=True), stage='bank.line_select')
                            with timing.section('bank.line_select'):
                                lines = sel.select(sample, pair, real_rows=nb_span if _pad_tail else None)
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
                                                _coll_lp.release_host_spill(_pp)
                                        rows = _MappedRowWindow(_m_buf, _idx_map)
                                        pair = list(solve(rows, 1, *span, bank_handle, sample,
                                                          layout=_span_layout, constant=constant,
                                                          pad_to=_solve_pad_to))
                                        _coll_lp.release_host_spill(_m_buf)
                                        rows = None
                                    else:
                                        pair = list(solve(rows, 1, *span, bank_handle, sample,
                                                          layout=_span_layout, constant=constant,
                                                          preserve_raw=bool(_multi_span and not _line_stream_chunked),
                                                          pad_to=_solve_pad_to))
                                        if not _multi_span:
                                            rows = raw = None  # every row of this member is read
                                if _pad_tail and not _pre_pad_batch:
                                    _pad_fn = _pad_zero_q_program(mesh_xy, int(line_width) - nb_span)
                                    padded_pair = []
                                    for _arr in pair:
                                        _p_arr = _pad_fn(_arr) if is_face(_arr) else _arr
                                        if _p_arr is not _arr:
                                            _coll_lp.release_host_spill(_arr)
                                        padded_pair.append(_p_arr)
                                    pair = padded_pair
                                memory.book(memory.priced(selection_resident, "line mirror: the partner's cut "
                                    "blocks (admitted)", increment=True), stage='bank.line_mirror')
                                with timing.section('bank.line_mirror'):
                                    sel.mirror(sample, lines, pair)
                            del pair, pair_m
                            del constant
                            memory.book(memory.priced(sum(_to_face_compiled_bytes(sel.to_face, fields)
                                                          for _, _, fields in sel.panel_fields(lines)),
                                "line panels: to_face compiled at its fields", increment=True), stage='bank.line_panels')
                            with timing.section('bank.line_panels'):
                                _sp_panels = sel.panels(sample, lines, real_rows=nb_span if _pad_tail else None)
                                if _multi_span:
                                    _sp_panels = _spill_line_panels(_sp_panels)
                                span_panels.append((span, _sp_panels))
                            del lines, rows
                            if _span_prog is not None:
                                _span_prog.step()
                        if _span_prog is not None:
                            _span_prog.finish()
                        raw = None
                        receipt["seconds"]["line_selection"] = (receipt["seconds"].get("line_selection", 0.)
                            + time.monotonic() - solved() - started_selection)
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
                                    and dyson.pair("batch") is not None and not roots_staged
                                    and vertex is None and not certify_trim and not tr_odd_census)
                                else None
                            )
                            value, slope = solve(rows, 0, *span, bank_handle, sample,
                                                 need_value=need_value, pad_to=_pad_d)
                            del rows
                            io_started = time.monotonic()
                            if need_slope:
                                write(q_span=span, sample_span=(sample,sample+1),
                                      dWc_ds=_expand_sample_axis(slope))
                            if need_value:
                                write(q_span=span, sample_span=(sample,sample+1),
                                      Wc=_expand_sample_axis(value))
                            receipt["seconds"]["io"] = receipt["seconds"].get("io",0.)+time.monotonic()-io_started
                            del value, slope
                receipt["batches"].append(dict(sample=sample, group=members))
                del raw
                progress.step()
            io_started = time.monotonic()
        receipt["seconds"]["io"] += time.monotonic()-io_started
        raw_group = take = None
    finally:
      _release_held_spans()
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
        layout = ("" if passes is None else
                  f", {len(passes.passes)} row pass(es) of <= {max(r for _, r in passes.passes)} "
                  f"local rows, {passes.chunk} node(s) per accumulate")
        log.debug(f"Response quadrature: chi build {receipt['seconds'].get('direct_dispatch', 0.):.2f} s "
                 f"({len(rules['groups'])} group(s), {receipt['correlation_count']} node evaluations"
                 f"{layout}); bank write {receipt['seconds'].get('io', 0.):.2f} s")
        residence = receipt["bank_residence"]
        log.debug(f"Response quadrature: chi bank {residence['residence']}, "
                  f"{residence['bytes_per_rank'] / 2**30:.2f} GiB/rank; {residence['reason']}"
                  + ("" if residence["residence"] == "device" else
                     f"; q spans of {residence.get('q_width')} parents"
                     f"; write {receipt['seconds']['bank_write']:.2f} s, read "
                     f"{receipt['seconds']['bank_read']:.2f} s, waited {receipt['seconds']['bank_wait']:.2f} s"
                     + (f"; {residence['rereads']} span(s) re-read after a failed check"
                        if residence.get("rereads") else "")))
        if residence["residence"] != "device" and residence.get("rereads"):
            log.warning(f"Response quadrature: {residence['rereads']} chi bank span(s) "
                        "re-read after a failed check",
                        extra=message("response_bank_span_reread"))
        log.debug("Response quadrature: seconds " + " ".join(
            f"{key}={value:.3f}" for key, value in receipt["seconds"].items()),
                  extra=record("response.bank", samples=len(z),
                               node_evaluations=receipt["correlation_count"],
                               groups=len(rules["groups"]), seconds=dict(receipt["seconds"]),
                               residence=dict(residence)))
    roots = held = None
    ledger.live_stages = caller_live
    receipt["stream_passes"] = len(rules["groups"])
    receipt["batch_reason"] = ("one stream per sample group; each Green pair serves every member's value, "
                               "derivative and both orientations")
    receipt["io_scope"] = "I/O envelope includes device readiness, packing, and finite checks; not pure storage time"
    receipt["completion"] = all(committed(sample) for sample in range(len(z)))
    return _finish_receipt(receipt,meta,header,started)


_PHOTON_SECTOR_BLOCKS = (("CC", ((0, 0),)),
                         ("CT", tuple((0, b) for b in range(1, 4))),
                         ("TC", tuple((a, 0) for a in range(1, 4))),
                         ("TT", tuple((a, b) for a in range(1, 4) for b in range(1, 4))))


@lru_cache(maxsize=8)
def _photon_norm_program(layout, mesh_xy):
    """Frobenius norms of the CC/CT/TC/TT blocks of every parent in one program, not ~70 eager passes."""
    from .photon_layout import photon_block_view

    @jax.jit
    def norms(value):
        face = P(None, "x", "y")
        return jnp.stack([jnp.sqrt(sum(ordered_sum(jnp.abs(photon_block_view(value, layout, a, b, mesh_xy))**2,
                                                   axis=(-2, -1), mesh=mesh_xy, spec=face) for a, b in pairs))
                          for _, pairs in _PHOTON_SECTOR_BLOCKS], axis=-1)
    return norms


def _photon_sample_norms(receipt, value, parent, first, layout, mesh_xy):
    """Record Frobenius norms of CC/CT/TC/TT without gathering operators."""
    values = np.asarray(_photon_norm_program(layout, mesh_xy)(value))
    receipt.setdefault("sector_sample_norms", []).extend(
        dict(parent=int(parent)+i, first_sample=int(first),
             **{name: [float(v)] for (name, _), v in zip(_PHOTON_SECTOR_BLOCKS, row)})
        for i, row in enumerate(values))


#: The packed photon V of the run's V file, held on the host as each process's
#: device shards (one entry, a ``common.collectives.HostSpill``): V does not
#: change across SC maps, so every map places it on the devices from this copy
#: instead of re-reading the file, and no device memory is held between banks.
_PHOTON_V_HOST: dict = {}


def photon_bare_operator(wfns, wfns_transverse, meta, *, path, mu_bases, layout, mesh_xy):
    """Read authenticated raw-parent photon V through its sole packing owner.

    The reader returns MuBasis-packed family tiles. Undo that family packing
    before the photon owner inserts canonical channel chunks, exactly as for
    the endpoint carriers. All operators stay at P(None,x,y).  The packed V
    is read once per V file (path, size, modification time), endpoint bases
    and q parents, and moved to its host copy (:data:`_PHOTON_V_HOST`); every
    call places that copy (``common.collectives.restore_from_host``: each
    process its own shards, no collective).
    """
    from common.collectives import restore_from_host, spill_to_host
    from .v_q_bispinor import ResidentBispinorV
    plans = (wfns.green_parent.plan, wfns_transverse.green_parent.plan)
    generation = ((path.label, path.generation) if isinstance(path, ResidentBispinorV)
                  else (lambda st: (int(st.st_size), int(st.st_mtime_ns)))(os.stat(path)))
    # By content, so a later map's endpoint objects of the same bases hit.
    bases = hashlib.sha256(b"".join(
        np.asarray(b.canonical_indices, dtype="<i4").tobytes()
        + (np.asarray(b.lattice, dtype="<i8").tobytes()
           if getattr(b, "lattice", None) is not None else b"")
        + str(int(b.n_packed)).encode()
        for b in mu_bases)).hexdigest()
    key = (str(path), *generation, layout, mesh_xy, bases,
           tuple(int(q) for q in plans[0].sym.q_irr_full_idx))
    held = _PHOTON_V_HOST.get(key)
    if held is None:
        from common.gpu_utils import record_host_hold
        value = _read_photon_bare_operator(path, plans, mu_bases, layout, mesh_xy)
        _PHOTON_V_HOST.clear()
        record_host_hold("packed photon V (photon_bare_operator)",
                         sum(s.data.nbytes for s in value.addressable_shards))
        held = _PHOTON_V_HOST[key] = spill_to_host(value, delete=True)
    return restore_from_host(held)


def _read_photon_bare_operator(path, plans, mu_bases, layout, mesh_xy):
    """The packed photon V read from the V file (:func:`photon_bare_operator`)."""
    from file_io.restart_bundle import BispinorVqReader
    from .photon_layout import pack_photon_operator
    from .v_q_bispinor import ZERO_TILES
    nq = len(plans[0].sym.q_irr_full_idx)
    with BispinorVqReader(path, mesh_xy, mu_bases=mu_bases, family_plans=plans) as reader:
        if reader.n_q_total != nq:
            raise ValueError("GATE photon_bank_coulomb: parent census differs")
        def block(a, b):
            if (a, b) in ZERO_TILES:
                return None
            value = reader.get_tile(a, b)
            left, right = mu_bases[int(a != 0)], mu_bases[int(b != 0)]
            if left is right:
                return left.unpack_operator(value, spec=P(None, "x", "y"))
            value = left.unpack_axis(value, 1, spec=P(None, "x", "y"))
            return right.unpack_axis(value, 2, spec=P(None, "x", "y"))
        return pack_photon_operator(block, nq, layout, mesh_xy)


def compute_photon_bank(wfns, wfns_transverse, meta, config, *, mesh_xy, sym,
                        mu_bases, layout, occupation_state, sample_plan, bank_io,
                        wfn=None, photon_g0_vectors=None,
                        wfn_fingerprint_binding=None, photon_head_cache=None,
                        photon_head_state=None,
                        print_fn=print):
    """Build a full photon bank through the existing sample/moment stages.

    ``bank_io`` names the initialized scratch path, current identity and
    ``bispinor_v_q_path``. The stored samples are W-W_infinity; the committed
    ``constant`` field is W_infinity-V. M0..M3 use the same convention as the
    ordered charge bank. Both CT and TC are retained. The scalar producer,
    memory planner, quadrature, transaction masks and reader are shared.
    Every call, every SC map included, builds its own static contact: the
    Ward proxy subtracts the static limit of this map's response.
    ``photon_head_state = (rotation, wfns, occupation_state, velocity)``
    sets the direct head's state (``sc_head_update``): None entries are the
    bank's own state, no rotation and the dipole velocity (one-shot); SC
    ``dft_velocity`` passes the map's QP rotation, ``parallel_transport``
    also this map's ``qsgw_head.qp_velocity`` (DFT basis, head storage), and
    ``off`` the DFT bundle and its fixed-N state.
    """
    from file_io.tangential_store import _basis_digest, validate_tangential_bank

    started = time.monotonic()
    # The photon bank's head, fenced so it is no longer an unnamed band of
    # spole.bank (P2-S): scratch validation, the V-file digest, the census.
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
    # Packed V, contact/reference/D, all XY tiled.  The stream reads the two
    # families' resident raw-parent carriers; it prepares no endpoint copy.
    vbytes = 16*(nq+4)*n*n//mesh_xy.size
    name, row = _reserve(meta, "photon_endpoints_and_V", vbytes)
    ledger.live_stages = ambient+(name,)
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
            # V tiles cross from orbit-packed centroids into PhotonBasisLayout's
            # canonical family carriers above. Make the same basis conversion for
            # their G=0 vectors at this bank boundary, using its shared owner.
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
    receipt["seconds"]["endpoints_and_V"] = time.monotonic()-before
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
        # Persist the contact's two physically defined pieces as bank diagnostics;
        # the constructor consumes the separately committed constant, not these.
        write_bank_contact(bank["path"], dict(Pi_grid=grid, Drude=drude, TT_contact=contact),
                           mesh_xy=mesh_xy)
    receipt["seconds"]["static_contact"] = time.monotonic()-before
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
    receipt["seconds"]["moments"] = time.monotonic()-before
    before = time.monotonic()
    log.debug("photon bank: ordered samples and derivatives")
    receipt["samples"] = produce_sample_bank(wfns, meta, config, mesh_xy=mesh_xy,
        sym=sym, sample_plan=sample_plan, bank_io=bank, vertex=vertex,
        contact=contact, direct_head=direct_head, print_fn=print_fn)
    receipt["seconds"]["samples"] = time.monotonic()-before
    header = validate_tangential_bank(bank["path"], expected_identity=bank["identity"],
                                       mesh_xy=mesh_xy, require_complete=True)
    ledger.live_stages = ambient
    receipt["completion"] = True
    receipt["bank_header"] = header
    return _finish_receipt(receipt, meta, header, started)
