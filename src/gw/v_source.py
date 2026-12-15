"""Unified read-only source protocol for bare/rooted Coulomb operators ``V(q)``, ``H(q)``, ``H_pinv(q)``.

Wraps any residency tier behind one minimal interface shared by GN-PPM,
HL-PPM, COHSEX, and Tangential screening consumers:

* ``tier == "device"`` — GPU/device-resident ``jax.Array`` (zero-copy slice)
* ``tier == "host"``   — per-q :class:`common.collectives.QHostSpill` (or :class:`HostSpill`)
* ``tier == "disk"``   — rank-local :class:`file_io.slab_io.QDiskSpill` or lazy
  :class:`file_io.restart_bundle.DiskVStaticSource`

Every method is purely read-only with respect to the wrapped backing store
and preserves Tier-1 GPU residency with zero overhead when ``is_resident`` is
``True``.
"""
from __future__ import annotations

import contextlib
from functools import lru_cache
import hashlib

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common import collectives


@lru_cache(maxsize=32)
def _slice_q_span_program(mesh_xy, width: int, replicated: bool = False):
    """Cached zero-communication slice ``v[q0:q0 + width]`` along axis 0 (dynamic ``q0``)."""
    w_i = int(width)
    spec = P() if replicated else P(None, "x", "y")

    def _local(v, q0):
        return jax.lax.dynamic_slice_in_dim(v, q0, w_i, axis=0)

    return jax.jit(
        jax.shard_map(
            _local, mesh=mesh_xy, in_specs=(spec, P()), out_specs=spec, check_vma=False,
        )
    )


@lru_cache(maxsize=8)
def _squeeze_1q_program(mesh_xy):
    """Cached zero-communication squeeze ``(1, mu, nu) -> (mu, nu)`` on ``P('x', 'y')``."""

    def _local(v_1q):
        return v_1q[0]

    return jax.jit(
        jax.shard_map(
            _local,
            mesh=mesh_xy,
            in_specs=P(None, "x", "y"),
            out_specs=P("x", "y"),
            check_vma=False,
        )
    )


@lru_cache(maxsize=8)
def _concat_q_program(mesh_xy, n_parts: int):
    """Cached axis-0 concatenation of ``n_parts`` 3D face arrays at ``P(None, 'x', 'y')``."""
    del n_parts
    spec = P(None, "x", "y")

    def _local(*parts):
        return jnp.concatenate(parts, axis=0)

    return jax.jit(
        jax.shard_map(
            _local,
            mesh=mesh_xy,
            in_specs=spec,
            out_specs=spec,
            check_vma=False,
        )
    )


@lru_cache(maxsize=8)
def _take_q_rows_program(mesh_xy, replicated: bool = False):
    """Cached axis-0 gather of traced row indices on ``P(None, 'x', 'y')`` (or replicated)."""
    spec = P() if replicated else P(None, "x", "y")

    def _local(v, rows_idx):
        return jnp.take(v, rows_idx, axis=0)

    return jax.jit(
        jax.shard_map(
            _local, mesh=mesh_xy, in_specs=(spec, P()), out_specs=spec, check_vma=False,
        )
    )


@lru_cache(maxsize=16)
def _squeeze_lead_3d_program(sharding_3d):
    """Zero-copy squeeze ``(1, nq, mu, nu) -> (nq, mu, nu)`` donating the 4D input."""
    return jax.jit(lambda a: a[0], donate_argnums=(0,), out_shardings=sharding_3d)


@lru_cache(maxsize=32)
def _slice_3d_subtile_program(mesh_xy, S_mu: int, S_nu: int):
    """Cached ``shard_map`` 2D local slicer for resident 3D ``(nq, mu, nu)`` arrays."""
    sm, sn = int(S_mu), int(S_nu)
    spec = P(None, "x", "y")

    def _local(a, r0, c0):
        r_sl = jax.lax.dynamic_slice_in_dim(a, r0, sm, axis=1)
        return jax.lax.dynamic_slice_in_dim(r_sl, c0, sn, axis=2)

    return jax.jit(
        jax.shard_map(
            _local, mesh=mesh_xy, in_specs=(spec, P(), P()), out_specs=spec, check_vma=False,
        )
    )


@lru_cache(maxsize=8)
def _digest_1q_program(mesh_xy, n: int, m: int, total_words: int):
    """Cached 1-q SplitMix64 uint64 accumulator, bit-identical to ``operator_digest``.

    Computes the exact per-q contribution to the two nonlinear uint64 modular
    word sums in :func:`gw.response_bank._operator_digest_program`. Because
    uint64 modular addition is associative and commutative, summing these
    per-q pairs over ``q = 0 .. nq - 1`` yields the exact same 128-bit witness
    and SHA-256 digest as hashing the full resident ``(nq, n, m)`` array.
    """
    n_i, m_i = int(n), int(m)
    px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
    total_w = int(total_words)
    ragged = bool((n_i % px) or (m_i % py))

    def _mix(word):
        word = (word ^ (word >> 30)) * jnp.uint64(0xBF58476D1CE4E5B9)
        word = (word ^ (word >> 27)) * jnp.uint64(0x94D049BB133111EB)
        return word ^ (word >> 31)

    def _local(v_1q, q_idx):
        q_u = q_idx.astype(jnp.uint64)
        if ragged:
            v_flat = v_1q.reshape(-1)
            local_n = int(v_flat.shape[0])
            # Replicated ragged 1-q tile: split disjointly across ranks.
            world = px * py
            rank = jax.lax.axis_index("x") * py + jax.lax.axis_index("y")
            width = (local_n + world - 1) // world
            rel = rank * width + jnp.arange(width, dtype=jnp.int64)
            v_sel = jnp.take(v_flat, rel, mode="fill", fill_value=0)
            in_row = rel < local_n
            g = 2 * (q_u * jnp.uint64(n_i * m_i) + rel.astype(jnp.uint64))
            bits = jax.lax.bitcast_convert_type(
                jnp.stack([v_sel.real, v_sel.imag], -1), jnp.uint64,
            )
            positions = g[..., None] + jnp.arange(2, dtype=jnp.uint64)
            words = bits ^ _mix(positions + jnp.uint64(0x9E3779B97F4A7C15))
            valid = in_row[..., None] & (positions < jnp.uint64(total_w))
        else:
            r0 = jax.lax.axis_index("x") * (n_i // px)
            c0 = jax.lax.axis_index("y") * (m_i // py)
            r = (r0 + jnp.arange(v_1q.shape[1])).astype(jnp.uint64)[None, :, None]
            c = (c0 + jnp.arange(v_1q.shape[2])).astype(jnp.uint64)[None, None, :]
            g = 2 * ((q_u * jnp.uint64(n_i) + r) * jnp.uint64(m_i) + c)
            bits = jax.lax.bitcast_convert_type(
                jnp.stack([v_1q.real, v_1q.imag], -1), jnp.uint64,
            )
            positions = g[..., None] + jnp.arange(2, dtype=jnp.uint64)
            words = bits ^ _mix(positions + jnp.uint64(0x9E3779B97F4A7C15))
            valid = positions < jnp.uint64(total_w)
        first = jnp.sum(jnp.where(valid, _mix(words), jnp.uint64(0)), dtype=jnp.uint64)
        second = jnp.sum(
            jnp.where(valid, _mix(words + jnp.uint64(0xD1B54A32D192ED03)), jnp.uint64(0)),
            dtype=jnp.uint64,
        )
        return jax.lax.psum(jnp.stack([first, second]), ("x", "y"))  # exact-reduce: uint64 modular sum

    in_spec = P() if ragged else P(None, "x", "y")
    return jax.jit(
        jax.shard_map(
            _local,
            mesh=mesh_xy,
            in_specs=(in_spec, P()),
            out_specs=P(),
            check_vma=False,
        )
    )


def _is_disk_v(obj) -> bool:
    from file_io.restart_bundle import is_disk_v_source
    return bool(is_disk_v_source(obj))


def _resolve_tier(source) -> str:
    if isinstance(source, jax.Array):
        return "device"
    if collectives.is_disk_spill(source) or _is_disk_v(source):
        return "disk"
    if collectives.is_host_spill(source):
        return "host"
    raise TypeError(
        f"VSource expects jax.Array, QHostSpill, HostSpill, QDiskSpill, or "
        f"DiskVStaticSource; got {type(source).__name__}"
    )


class VSource:
    """Unified read-only 3D ``(nq, mu, nu)`` operator source across device/host/disk tiers.

    Parameters
    ----------
    source : jax.Array | QHostSpill | HostSpill | QDiskSpill | DiskVStaticSource
        Underlying backing storage on ``P(None, 'x', 'y')`` (or replicated for
        ragged small carriers).
    row_indices : tuple[int, ...] | None, optional
        Optional logical-to-backing row map along axis 0 when selecting a
        subset of parent ``q`` rows from a whole-zone backing store without
        materializing the full zone.
    """

    active_q_indices = None

    def __init__(self, source, *, row_indices: tuple[int, ...] | None = None, mesh_xy=None) -> None:
        if isinstance(source, VSource):
            base_rows = source._row_indices
            self._source = source._source
            self._mesh_xy = mesh_xy if mesh_xy is not None else source._mesh_xy
            if row_indices is None:
                self._row_indices = base_rows
            elif base_rows is None:
                self._row_indices = tuple(int(r) for r in row_indices)
            else:
                self._row_indices = tuple(base_rows[int(r)] for r in row_indices)
        else:
            self._source = source
            self._mesh_xy = mesh_xy
            self._row_indices = (
                None if row_indices is None else tuple(int(r) for r in row_indices)
            )
        self._tier = _resolve_tier(self._source)
        raw_shape = tuple(int(s) for s in self._source.shape)
        if len(raw_shape) != 3:
            raise ValueError(
                f"VSource requires a 3D (nq, mu, nu) operator; got shape {raw_shape!r}"
            )
        if self._row_indices is not None:
            if any(r < 0 or r >= raw_shape[0] for r in self._row_indices):
                raise IndexError(
                    f"VSource row_indices out of bounds for backing nq={raw_shape[0]}"
                )
            self._shape = (len(self._row_indices), raw_shape[1], raw_shape[2])
        else:
            self._shape = raw_shape
        raw_dtype = getattr(self._source, "dtype", None)
        if raw_dtype is None:
            shards = getattr(self._source, "shards", ())
            raw_dtype = shards[0][1].dtype if shards else np.complex128
        self._dtype = np.dtype(raw_dtype)
        self._cached_digest: str | None = None

    @classmethod
    def of(cls, value, *, row_indices: tuple[int, ...] | None = None, mesh_xy=None) -> "VSource":
        """Wrap ``value`` (``VSource``, ``QirrOperator``, or raw backing store) as a :class:`VSource`."""
        if isinstance(value, cls) and row_indices is None and (mesh_xy is None or value._mesh_xy is mesh_xy):
            return value
        inner = getattr(value, "values", value)
        if isinstance(inner, cls) and row_indices is None and (mesh_xy is None or inner._mesh_xy is mesh_xy):
            return inner
        return cls(inner, row_indices=row_indices, mesh_xy=mesh_xy)

    @property
    def source(self):
        """Underlying backing object (``jax.Array``, spill, or ``DiskVStaticSource``)."""
        return self._source

    @property
    def shape(self) -> tuple[int, int, int]:
        return self._shape

    @property
    def ndim(self) -> int:
        return 3

    @property
    def size(self) -> int:
        return int(self._shape[0]) * int(self._shape[1]) * int(self._shape[2])

    @property
    def dtype(self) -> np.dtype:
        return self._dtype

    @property
    def sharding(self):
        return getattr(self._source, "sharding", None)

    @property
    def mesh_xy(self):
        if self._mesh_xy is not None:
            return self._mesh_xy
        sh = getattr(self._source, "sharding", None)
        return getattr(sh, "mesh", None) or getattr(self._source, "mesh_xy", None)

    @property
    def prefer_1q_stream(self) -> bool:
        return bool(getattr(self._source, "prefer_1q_stream", False))

    @property
    def is_resident(self) -> bool:
        return self._tier == "device"

    @property
    def tier(self) -> str:
        return self._tier

    def is_deleted(self) -> bool:
        fn = getattr(self._source, "is_deleted", None)
        return bool(fn()) if callable(fn) else False

    def select_rows(self, rows) -> "VSource":
        """Return a zero-copy logical row-subset view along axis 0."""
        idx = tuple(int(r) for r in np.asarray(rows, dtype=np.int64).reshape(-1))
        if self._row_indices is None and idx == tuple(range(self._shape[0])):
            return self
        if _is_disk_v(self._source) and self._row_indices is None:
            return VSource(self._source.select_rows(idx))
        return VSource(self, row_indices=idx)

    def _infer_mesh(self, mesh_xy):
        if mesh_xy is not None:
            return mesh_xy
        mesh = self.mesh_xy
        if mesh is not None:
            return mesh
        raise ValueError("VSource requires mesh_xy when backing store carries no mesh")

    def prefetch(self, q: int) -> None:
        """Trigger asynchronous disk prefetch for logical row ``q`` when disk-backed."""
        if collectives.is_disk_spill(self._source):
            self._source.prefetch(self._backing_index(q))

    def _backing_index(self, q: int) -> int:
        q_i = int(q)
        if q_i < 0 or q_i >= self._shape[0]:
            raise IndexError(f"VSource q={q_i} out of bounds for nq={self._shape[0]}")
        return q_i if self._row_indices is None else int(self._row_indices[q_i])

    @contextlib.contextmanager
    def open_session(self, q_order=None):
        """Open a batched reader session (single SlabIO + prefetcher for ``DiskVStaticSource``)."""
        if _is_disk_v(self._source):
            if q_order is None:
                backing_order = (
                    range(self._shape[0]) if self._row_indices is None
                    else self._row_indices
                )
            else:
                backing_order = [self._backing_index(q) for q in q_order]
            with self._source.open_session(q_order=backing_order):
                yield self
            return
        yield self

    def read_1q(self, q: int, mesh_xy=None) -> jax.Array:
        """Read single parent row ``q`` as a ``(1, mu, nu)`` sharded device array."""
        src_q = self._backing_index(q)
        if self._tier == "device":
            mesh = self._infer_mesh(mesh_xy)
            if int(self._source.shape[0]) == 1 and src_q == 0:
                return self._source
            is_rep_ragged = bool(
                getattr(getattr(self._source, "sharding", None), "is_fully_replicated", False)
                and ((self._shape[1] % int(mesh.shape["x"])) or (self._shape[2] % int(mesh.shape["y"])))
            )
            q0_dev = collectives.device_put_process_local_cached(
                np.int32(src_q), NamedSharding(mesh, P()),
            )
            return _slice_q_span_program(mesh, 1, replicated=is_rep_ragged)(self._source, q0_dev)
        if _is_disk_v(self._source):
            return self._source.read_1q_3d(src_q)
        return collectives.slice_host_spill(self._source, src_q, src_q + 1)

    def read_1q_3d(self, q: int, sharding_3d=None) -> jax.Array:
        """Read single logical row ``q`` as an owned ``(1, mu, nu)`` sharded array."""
        mesh = getattr(sharding_3d, "mesh", None)
        if self._tier == "device":
            mesh = self._infer_mesh(mesh)
            src_q = self._backing_index(q)
            is_rep_ragged = bool(
                getattr(getattr(self._source, "sharding", None), "is_fully_replicated", False)
                and ((self._shape[1] % int(mesh.shape["x"])) or (self._shape[2] % int(mesh.shape["y"])))
            )
            q0_dev = collectives.device_put_process_local_cached(
                np.int32(src_q), NamedSharding(mesh, P()),
            )
            return _slice_q_span_program(mesh, 1, replicated=is_rep_ragged)(self._source, q0_dev)
        return self.read_1q(q, mesh_xy=mesh)

    def read_subtile_3d(self, rs: int, S_mu: int, cs: int, S_nu: int, sharding_3d) -> jax.Array:
        """Read 2D local sub-tile ``[:, rs:rs+S_mu, cs:cs+S_nu]`` as a 3D device array."""
        mesh = self._infer_mesh(getattr(sharding_3d, "mesh", None))
        sm, sn = int(S_mu), int(S_nu)
        if self._tier == "device":
            rep = NamedSharding(mesh, P())
            sub = _slice_3d_subtile_program(mesh, sm, sn)(
                self._source,
                collectives.device_put_process_local_cached(np.int32(rs), rep),
                collectives.device_put_process_local_cached(np.int32(cs), rep),
            )
            if self._row_indices is None:
                return sub
            try:
                rows_dev = collectives.device_put_process_local_cached(
                    np.asarray(self._row_indices, dtype=np.int32), rep,
                )
                return _take_q_rows_program(mesh)(sub, rows_dev)
            finally:
                if isinstance(sub, jax.Array) and not sub.is_deleted():
                    sub.delete()
        if _is_disk_v(self._source):
            src = self._source if self._row_indices is None else self._source.select_rows(self._row_indices)
            return src.read_subtile_3d(int(rs), sm, int(cs), sn, sharding_3d)
        if collectives.is_q_spill(self._source):
            sp = (
                self._source if self._row_indices is None
                else collectives.view_q_spill_rows(self._source, self._row_indices)
            )
            sh_4d = NamedSharding(mesh, P(None, None, "x", "y"))
            arr_4d = collectives.stream_q_host_subtile_4d(
                sp, int(rs), sm, int(cs), sn, sh_4d, consume=False,
            )
            return _squeeze_lead_3d_program(sharding_3d)(arr_4d)
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        r0, r1 = int(rs), int(rs) + sm
        c0, c1 = int(cs), int(cs) + sn
        rows = self._row_indices
        sub_shards = [
            (
                dev,
                np.ascontiguousarray(
                    (np.asarray(buf) if rows is None else np.asarray(buf)[list(rows)])[:, r0:r1, c0:c1]
                ),
            )
            for dev, buf in self._source.shards
        ]
        return collectives.restore_from_host(collectives.HostSpill(
            shape=(self._shape[0], px * sm, py * sn),
            sharding=sharding_3d,
            shards=sub_shards,
        ))

    def read_q_span(self, q0: int, q1: int, mesh_xy=None) -> jax.Array:
        """Read contiguous logical parent span ``[q0, q1)`` as ``(q1 - q0, mu, nu)``."""
        q0_i, q1_i = int(q0), int(q1)
        if q0_i < 0 or q1_i <= q0_i or q1_i > self._shape[0]:
            raise IndexError(
                f"VSource.read_q_span [{q0_i}:{q1_i}) invalid for nq={self._shape[0]}"
            )
        if q1_i - q0_i == 1:
            return self.read_1q(q0_i, mesh_xy)
        mesh = self._infer_mesh(mesh_xy)

        # Check whether logical [q0, q1) maps to a contiguous backing range.
        if self._row_indices is None:
            b0, b1 = q0_i, q1_i
            contiguous = True
        else:
            mapped = self._row_indices[q0_i:q1_i]
            b0 = mapped[0]
            b1 = mapped[-1] + 1
            contiguous = mapped == tuple(range(b0, b1))

        if self._tier == "device":
            if contiguous and b0 == 0 and b1 == int(self._source.shape[0]):
                return self._source
            is_rep_ragged = bool(
                getattr(getattr(self._source, "sharding", None), "is_fully_replicated", False)
                and ((self._shape[1] % int(mesh.shape["x"])) or (self._shape[2] % int(mesh.shape["y"])))
            )
            if contiguous:
                q0_dev = collectives.device_put_process_local_cached(
                    np.int32(b0), NamedSharding(mesh, P()),
                )
                return _slice_q_span_program(mesh, b1 - b0, replicated=is_rep_ragged)(self._source, q0_dev)
            rows_dev = collectives.device_put_process_local_cached(
                np.asarray(self._row_indices[q0_i:q1_i], dtype=np.int32),
                NamedSharding(mesh, P()),
            )
            return _take_q_rows_program(mesh, replicated=is_rep_ragged)(self._source, rows_dev)

        if _is_disk_v(self._source):
            parts: list[jax.Array] = []
            try:
                with self.open_session(q_order=range(q0_i, q1_i)):
                    for q in range(q0_i, q1_i):
                        parts.append(self.read_1q(q, mesh))
                out = _concat_q_program(mesh, len(parts))(*parts)
            finally:
                for p in parts:
                    if isinstance(p, jax.Array) and not p.is_deleted():
                        p.delete()
            return out

        if contiguous:
            return collectives.slice_host_spill(self._source, b0, b1)

        parts = []
        try:
            for q in range(q0_i, q1_i):
                parts.append(self.read_1q(q, mesh))
            out = _concat_q_program(mesh, len(parts))(*parts)
        finally:
            for p in parts:
                if isinstance(p, jax.Array) and not p.is_deleted():
                    p.delete()
        return out

    def gamma_row(self, q0_idx: int, mesh_xy=None) -> jax.Array:
        """Read the 2D ``(mu, nu)`` Gamma matrix at parent index ``q0_idx`` on ``P('x', 'y')``."""
        mesh = self._infer_mesh(mesh_xy)
        v_1q = self.read_1q(int(q0_idx), mesh)
        try:
            out = _squeeze_1q_program(mesh)(v_1q)
            if not self.is_resident:
                jax.block_until_ready(out)
        finally:
            if (not self.is_resident
                    and v_1q is not self._source
                    and isinstance(v_1q, jax.Array)
                    and not v_1q.is_deleted()):
                v_1q.delete()
        return out

    def digest(self, mesh_xy=None) -> str:
        """Exact SplitMix64 operator digest, bit-identical to ``response_bank.operator_digest``.

        Streams 1 ``q`` at a time on GPU when non-resident so host/disk-backed
        ``V(q)`` never materializes more than ``1 * M`` on device and performs
        zero single-threaded host NumPy scans.
        """
        if self._cached_digest is not None:
            return self._cached_digest
        mesh = self._infer_mesh(mesh_xy)
        if self.is_resident and self._row_indices is None:
            from .response_bank import operator_digest
            dig = operator_digest(self._source, mesh)
            self._cached_digest = dig
            return dig

        nq, n, m = self._shape
        total_words = 2 * nq * n * m
        prog = _digest_1q_program(mesh, n, m, total_words)
        rep0 = NamedSharding(mesh, P())
        acc = np.zeros(2, dtype=np.uint64)
        with self.open_session(q_order=range(nq)):
            if nq > 0:
                self.prefetch(0)
            for q in range(nq):
                if q + 1 < nq:
                    self.prefetch(q + 1)
                v_1q = self.read_1q(q, mesh)
                try:
                    q_dev = collectives.device_put_process_local_cached(
                        np.uint64(q), rep0,
                    )
                    part = np.asarray(jax.device_get(prog(v_1q, q_dev)), dtype=np.uint64)
                finally:
                    if (v_1q is not self._source
                            and isinstance(v_1q, jax.Array)
                            and not v_1q.is_deleted()):
                        v_1q.delete()
                with np.errstate(over="ignore"):
                    acc = acc + part
        witness = "".join(f"{int(word):016x}" for word in acc)
        dig = hashlib.sha256(
            f"operator-mix128-v1:{self._shape}:{witness}".encode()
        ).hexdigest()
        self._cached_digest = dig
        return dig

    def release(self) -> None:
        """Release underlying host/disk spill storage (no-op on borrowed ``DiskVStaticSource``)."""
        if _is_disk_v(self._source):
            return
        collectives.release_host_spill(self._source)


def is_v_source(obj) -> bool:
    """Return ``True`` when ``obj`` is a :class:`VSource`."""
    return isinstance(obj, VSource)


__all__ = ["VSource", "is_v_source"]
