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
import inspect

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common import collectives, q_store

# Shared cached zero-comm L3 array primitives (single compile table across QStore & VSource).
_slice_q_span_program = q_store._slice_q_program
_take_q_rows_program = q_store._take_q_rows_program


@lru_cache(maxsize=8)
def _squeeze_1q_program(mesh_xy):
    """Cached zero-communication non-donating squeeze ``(1, mu, nu) -> (mu, nu)`` on ``P('x', 'y')``."""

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


class _ReadOnly1ArgAdapter:
    """Thin adapter for duck-typed read-only sources whose ``read_1q_3d(q)`` omits ``sharding_3d``."""

    def __init__(self, inner) -> None:
        self._inner = inner

    def read_1q_3d(self, q: int, sharding_3d=None):
        del sharding_3d
        return self._inner.read_1q_3d(int(q))

    def __getattr__(self, name: str):
        return getattr(self._inner, name)


def _adapt_readonly_source(src):
    fn = getattr(src, "read_1q_3d", None)
    if not callable(fn):
        return src
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return src
    params = list(sig.parameters.values())
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    pos_count = sum(
        1 for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    )
    if has_varargs or pos_count >= 2:
        return src
    return _ReadOnly1ArgAdapter(src)


class VSource:
    """Unified read-only 3D ``(nq, mu, nu)`` operator source across device/host/disk tiers.

    Delegates storage and 3-tier dispatch to :class:`common.q_store.QStore`.

    Parameters
    ----------
    source : jax.Array | QHostSpill | HostSpill | QDiskSpill | DiskVStaticSource | QStore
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
            base_store = source._store
            self._source = source._source
            self._mesh_xy = mesh_xy if mesh_xy is not None else source._mesh_xy
            self._store: q_store.QStoreBase = (
                base_store if row_indices is None
                else base_store.select_rows(tuple(int(r) for r in row_indices))
            )
        else:
            if q_store.is_q_store(source):
                base_store = source
                raw = source.raw
                self._source = raw._inner if isinstance(raw, _ReadOnly1ArgAdapter) else raw
            else:
                self._source = source
                base_store = q_store.wrap_q_store(_adapt_readonly_source(source), mesh_xy=mesh_xy)
            if len(base_store.shape) != 3:
                raise ValueError(
                    f"VSource requires a 3D (nq, mu, nu) operator; got shape {base_store.shape!r}"
                )
            self._mesh_xy = mesh_xy
            self._store = (
                base_store if row_indices is None
                else base_store.select_rows(tuple(int(r) for r in row_indices))
            )
        self._tier = self._store.tier
        self._shape = (
            int(self._store.shape[0]),
            int(self._store.shape[1]),
            int(self._store.shape[2]),
        )
        self._dtype = np.dtype(self._store.dtype)
        self._row_indices: tuple[int, ...] | None = (
            self._store.rows if isinstance(self._store, q_store.QStoreRowView) else None
        )
        self._cached_digest: str | None = None
        self._in_session: int = 0

    @classmethod
    def of(cls, value, *, row_indices: tuple[int, ...] | None = None, mesh_xy=None) -> "VSource":
        """Wrap ``value`` (``VSource``, ``QirrOperator``, ``QStore``, or raw backing store) as a :class:`VSource`."""
        if isinstance(value, cls) and row_indices is None and (mesh_xy is None or value._mesh_xy is mesh_xy):
            return value
        inner = getattr(value, "values", value)
        if isinstance(inner, cls) and row_indices is None and (mesh_xy is None or inner._mesh_xy is mesh_xy):
            return inner
        return cls(inner, row_indices=row_indices, mesh_xy=mesh_xy)

    @property
    def store(self) -> q_store.QStoreBase:
        """Underlying :class:`common.q_store.QStoreBase` instance."""
        return self._store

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
        return self._store.sharding

    @property
    def mesh_xy(self):
        if self._mesh_xy is not None:
            return self._mesh_xy
        return self._store.mesh_xy

    @property
    def prefer_1q_stream(self) -> bool:
        return bool(getattr(self._source, "prefer_1q_stream", False))

    @property
    def is_resident(self) -> bool:
        return self._store.is_resident

    @property
    def is_device(self) -> bool:
        return self._tier == "device"

    @property
    def is_host(self) -> bool:
        return self._tier == "host"

    @property
    def is_disk(self) -> bool:
        return self._tier == "disk"

    @property
    def tier(self) -> str:
        return self._tier

    def is_deleted(self) -> bool:
        return self._store.is_deleted()

    def host_resident_bytes(self) -> int:
        """Return deterministic host-resident bytes (``0`` for device/disk stores)."""
        return self._store.host_resident_bytes()

    def select_rows(self, rows) -> "VSource":
        """Return a zero-copy logical row-subset view along axis 0."""
        idx = tuple(int(r) for r in np.asarray(rows, dtype=np.int64).reshape(-1))
        if self._row_indices is None and idx == tuple(range(self._shape[0])):
            return self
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
        if isinstance(q, (int, np.integer)):
            self._backing_index(int(q))
            self._store.prefetch(int(q))
            return
        qs = [int(x) for x in q]
        for x in qs:
            self._backing_index(x)
        if qs:
            self._store.prefetch(qs)

    def _backing_index(self, q: int) -> int:
        q_i = int(q)
        if q_i < 0 or q_i >= self._shape[0]:
            raise IndexError(f"VSource q={q_i} out of bounds for nq={self._shape[0]}")
        return q_i if self._row_indices is None else int(self._row_indices[q_i])

    @contextlib.contextmanager
    def open_session(self, q_order=None):
        """Open a batched reader session (single SlabIO + prefetcher for ``DiskVStaticSource``)."""
        if self._in_session > 0:
            yield self
            return
        self._in_session += 1
        try:
            with self._store.open_session(q_order=q_order):
                yield self
        finally:
            self._in_session -= 1

    def read_1q(self, q: int, mesh_xy=None) -> jax.Array:
        """Read single parent row ``q`` as a ``(1, mu, nu)`` sharded device array."""
        q_i = int(q)
        self._backing_index(q_i)
        mesh = self._infer_mesh(mesh_xy) if self.is_resident else (mesh_xy if mesh_xy is not None else self.mesh_xy)
        return self._store.get_device(q_i, q_i + 1, mesh_xy=mesh, agree=(self._tier == "disk"))

    def read_1q_3d(self, q: int, sharding_3d=None) -> jax.Array:
        """Read single logical row ``q`` as an owned ``(1, mu, nu)`` sharded array."""
        q_i = int(q)
        self._backing_index(q_i)
        mesh = getattr(sharding_3d, "mesh", None)
        if self.is_resident:
            mesh = self._infer_mesh(mesh)
        else:
            mesh = mesh if mesh is not None else self.mesh_xy
        return self._store.get_device(
            q_i, q_i + 1, mesh_xy=mesh, copy_if_resident=True, agree=(self._tier == "disk"),
        )

    def read_subtile_3d(self, rs: int, S_mu: int, cs: int, S_nu: int, sharding_3d) -> jax.Array:
        """Read 2D local sub-tile ``[:, rs:rs+S_mu, cs:cs+S_nu]`` as a 3D device array."""
        return self._store.get_subtile(int(rs), int(S_mu), int(cs), int(S_nu), sharding_3d)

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
        if self._tier == "disk" and not self._store.writable and self._in_session == 0:
            with self.open_session(q_order=range(q0_i, q1_i)):
                return self._store.get_device(q0_i, q1_i, mesh_xy=mesh, agree=True)
        return self._store.get_device(q0_i, q1_i, mesh_xy=mesh, agree=(self._tier == "disk"))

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
        """Release underlying host/disk spill storage (no-op on read-only / row-view sources)."""
        if not self._store.writable:
            return
        self._store.release()


def is_v_source(obj) -> bool:
    """Return ``True`` when ``obj`` is a :class:`VSource`."""
    return isinstance(obj, VSource)


__all__ = ["VSource", "is_v_source"]
