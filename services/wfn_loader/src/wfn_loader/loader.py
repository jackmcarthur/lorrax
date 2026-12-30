"""``WfnLoader`` — single entry point for ψ(G) loading.

Replaces the {WFNReader + PhdfWfnReader + SymMaps.get_cnk_fullzone[_batch] +
SymMaps.get_gvecs_kfull + load_wfns.read_Gvecs_to_devices + load_kpoint_fftbox}
mess with one class.  Caller never thinks about backend, symmetry unfold,
padding, or τ-phase.

Returns ψ in **G-flat** layout (per-k, per-band, per-spinor, ngk_max_pad-padded).
Downstream consumers compose with :mod:`common.wfn_transforms` (P3 landing
target) to get FFT-box / r-space / centroid-gather outputs.  This split
keeps the loader cheap (g_flat is ~6-11% of g_box) so band-chunk loops
never have to materialise the FFT box just to access a real-space slice.

Backends
--------
There are TWO, and ``backend='auto'`` (default) picks the lightest that
works:

- **eager** (host h5py + numpy unfold + ``device_put``): single-process,
  mesh-less, or an explicit ``LORRAX_WFN_BACKEND=eager``.  At P>1 with a
  mesh it still reads only THIS rank's band block (``_eager_build_process_local``).
- **phdf5** (collective parallel-HDF5 FFI + on-device unfold): multi-rank
  + 2-D mesh + an FFI .so exporting the kchunk-union read handler on
  the mesh's platform. Reuses the same union-read + unfold kernel that
  powered the legacy ``PhdfWfnReader.coeffs_gspace`` path, but stops one
  step short of the FFT-box scatter so the output stays G-flat (the
  loader's defining layout).

Both backends produce **byte-identical** output for the same ``(bands, k,
sharding, bispinor)`` request — that's the P2 test contract, and it is
the only reason ``LORRAX_WFN_BACKEND`` is safe to expose at all
(``docs/architecture/services.md``).

There was a third, ``phdf5_host``, deleted 2026-08-06: a duplicate compute
path over the eager backend's own POSIX transport, auto-selected by a
missing ``.so`` — which the 2026-08-01 ruling makes a refusal, not a
demotion.  Full history: ``docs/services/wfn_loader.md`` (Backends).  The
two refusal entry points below are the tombstone and are load-bearing.

Public surface
--------------
* :class:`MfHeader` attributes — same names :class:`WFNReader` exposes
  (``nkpts``, ``nbands``, ``nspinor``, ``kgrid``, ``fft_grid``, ``bvec``,
  ``sym_matrices``, ``translations``, …).  Drop-in source.
* :meth:`load` — one call: ψ array for a (band_range, k) window.
* :meth:`bands` — band-chunked iterator for GW driver loops.
* :meth:`full_k_parent_groups` / :meth:`unfold_parent_to_full_k` — ordered
  parent/star streaming without re-reading a raw IBZ row for every child.
* :meth:`gvecs` — cached G-vector lists per k-set.
* :meth:`ngk_valid` — per-k logical ngk (for callers that care).
* :meth:`get_gvec_nk` — the unpadded G list of one k, straight from the raw slab.

P-roadmap — STATUS, not plan (2026-08-07, wave-1 wfn_loader branch)
------------------------------------------------------------------
- P1 DONE: eager backend, bit-matching the legacy WFNReader+SymMaps path.
- P2 DONE: phdf5 backend, bit-identical to eager — ``np.array_equal``, no
  atol, at world 4 on hostile geometry, CPU and CUDA.
- P3 DONE: ``common/wfn_transforms.py`` owns to_box / to_rbox / to_rmu /
  to_rchunk.  It is a CONSUMER of this loader, not part of it (the
  service boundary decision), which is why the old ``load_wfns`` helpers
  live THERE rather than being deleted.
- P4 DONE for every consumer this branch owns: the step-3 replumb moved
  lorrax onto the public API, 45 old-path import edges over 36 files → 3 over
  3 (converted delta 42).  The ``SymMaps`` unfold helpers are gone (see
  ``common/symmetry_maps.py``'s head comment for where they went).  The
  three remaining edges ride sibling wave-1 branches by ruling, not by
  oversight.
- P5 NOT DONE, deliberately.  ``PhdfWfnReader`` is gone, but ``WFNReader``
  is a live ALIAS of this class (the same class object, not a subclass)
  and ``src/file_io/wfn_loader.py`` is a transitional SHIM re-exporting
  the public API's own objects.  Both STAY until the phase-wide cleanup commit
  after all four wave-1 branches land (coordination ruling 2) — the other
  branches are written against the old spellings and have not rebased.
  That cleanup is the gate; nothing here may delete either early.

Docs: ``docs/services/wfn_loader.md`` (API, contract, backends, and why
the multi-window union read replaces n single reads).
"""
from __future__ import annotations

import functools
import logging
import math
import os
import sys
import warnings
from concurrent.futures import wait
from dataclasses import dataclass
import types
from pathlib import Path
from typing import Iterator, Literal, Sequence

import h5py as h5
import jax
import jax.numpy as jnp
import numpy as np
from jax import shard_map
from jax.sharding import Mesh, NamedSharding, PartitionSpec, PartitionSpec as P

from ._collectives import device_put_process_local

#: A service is independently installable and imports no ``common.log``: it logs on the
#: ``lorrax.`` namespace directly (the handlers in ``common.log`` sit on that root).
_LOG = logging.getLogger("lorrax.wfn_loader")


__all__ = [
    "IBZRows", "WfnLoader", "WfnProvenance", "read_wfn_provenance",
    "uniform_band_windows",
]


@dataclass(frozen=True)
class IBZRows:
    """Explicit raw WFN-file IBZ rows, without symmetry unfolding."""

    rows: tuple[int, ...]


KSpec = Sequence[int] | IBZRows | Literal["ibz", "full_bz"]


@dataclass(frozen=True)
class _OccupationSummary:
    nelec: int
    state_capacity: float
    num_electrons: float
    exact_integer: bool
    density_band_stop: int


def _occupation_summary(mf) -> _OccupationSummary:
    """Canonical immutable occupation metadata derived from one MfHeader."""
    nspin = int(mf.nspin)
    nspinor = int(mf.nspinor)
    nkpts = int(mf.nkpts)
    nbands = int(mf.nbands)
    if min(nspin, nspinor, nkpts, nbands) <= 0:
        raise ValueError(
            "WFN occupation dimensions must be positive; got "
            f"nspin={nspin}, nspinor={nspinor}, nkpts={nkpts}, "
            f"nbands={nbands}.")
    occs = np.asarray(mf.occs, dtype=np.float64)
    expected_shape = (nspin, nkpts, nbands)
    if occs.shape != expected_shape:
        raise ValueError(
            f"WFN occupations have shape {occs.shape}, expected "
            f"{expected_shape}.")
    if np.size(mf.ifmax) > 0:
        nelec = int(np.max(mf.ifmax))
    else:
        nelec = int(np.max(np.sum(occs > 0.5, axis=-1)))
    if not 0 <= nelec <= nbands:
        raise ValueError(
            f"WFN ifmax implies band boundary {nelec}, outside [0,{nbands}].")
    if not np.all(np.isfinite(occs)):
        raise ValueError("WFN occupations must be finite.")
    weights = np.asarray(mf.kweights, dtype=np.float64)
    weight_sum = float(weights.sum())
    if (weights.shape != (nkpts,)
            or not np.all(np.isfinite(weights)) or np.any(weights < 0.0)
            or not np.isfinite(weight_sum) or weight_sum <= 0.0):
        raise ValueError(
            "WFN k-point weights must be finite, nonnegative, and have "
            f"positive sum; got shape={weights.shape}, sum={weight_sum}.")
    capacity = 2.0 / (float(nspin) * float(nspinor))
    num_electrons = capacity * float(np.einsum(
        "k,skb->", weights / weight_sum, occs, optimize=True))
    exact = bool(np.all(occs[:, :, :nelec] == 1.0)
                 and np.all(occs[:, :, nelec:] == 0.0))
    if exact:
        density_stop = nelec
    else:
        nonzero = np.flatnonzero(np.any(occs != 0.0, axis=(0, 1)))
        density_stop = 0 if nonzero.size == 0 else int(nonzero[-1]) + 1
    if density_stop <= 0:
        raise ValueError(
            "physical WFN density has no occupied states; exact Hartree "
            "requires at least one exactly nonzero occupation.")
    return _OccupationSummary(
        nelec, capacity, num_electrons, exact, density_stop)


@dataclass(frozen=True)
class WfnProvenance:
    """Lightweight WFN identity/occupation view; no G or psi payloads."""
    path: str
    energies: np.ndarray
    kpoints: np.ndarray
    nelec: int
    nspinor: int
    nbands: int
    num_electrons: float
    occupations_are_exact_integer: bool
    physical_density_band_stop: int


def read_wfn_provenance(path: str) -> WfnProvenance:
    """Read one canonical MfHeader into the post-hoc authentication view."""
    from file_io.commit_state import assert_committed, open_h5_settled
    from file_io.mf_header import read_mf_header_from_file
    resolved = str(Path(path).expanduser().resolve())
    WfnLoader.sync_read_staging()
    with open_h5_settled(resolved, "r") as handle:
        assert_committed(handle, path=resolved)
        mf = read_mf_header_from_file(handle)
    summary = _occupation_summary(mf)
    energies = np.array(mf.energies, dtype=np.float64, copy=True)
    kpoints = np.array(mf.kpoints, dtype=np.float64, copy=True)
    energies.flags.writeable = kpoints.flags.writeable = False
    return WfnProvenance(
        resolved, energies, kpoints, summary.nelec, int(mf.nspinor),
        int(mf.nbands), summary.num_electrons,
        summary.exact_integer, summary.density_band_stop)


_CONTIG_BAND_SUBBLOCK_BYTES = 64 << 20
_CONTIG_PARALLEL_MIN_BYTES = 16 << 20
_CONTIG_DEFAULT_IO_THREADS = 4


def _contig_io_threads(world: int | None = None) -> int:
    """Throttle per-rank POSIX pread threads by world size (aggregate streams <= 256).

    ``P <= 64 -> 4``, ``P == 128 -> 2``, ``P >= 256 -> 1`` (so ``P = 576`` issues
    576 streams instead of 2,304 concurrent preads fighting one WFN.h5 inode).
    """
    try:
        from file_io._rank_local_scratch import capped_stripe_workers

        return capped_stripe_workers(_CONTIG_DEFAULT_IO_THREADS, n_ranks=world)
    except ImportError:
        if world is None:
            try:
                w = max(1, int(jax.process_count()))
            except (RuntimeError, ValueError, TypeError):
                w = 1
        else:
            w = max(1, int(world))
        return max(1, min(_CONTIG_DEFAULT_IO_THREADS, 256 // w))


def _advise_wfn_dontneed(handle, file_offset: int, byte_len: int) -> None:
    """Drop read-once WFN.h5 band pages from Linux page cache without touching disk."""
    fd = getattr(handle, "_fd", None)
    if fd is None or int(byte_len) <= 0 or not hasattr(os, "posix_fadvise"):
        return
    try:
        os.posix_fadvise(
            int(fd), int(file_offset), int(byte_len), os.POSIX_FADV_DONTNEED,
        )
    except OSError:
        pass


def _contig_read_band_subblock_into(
    handle,
    dst_arr: np.ndarray,
    *,
    b_start: int,
    sub_nb: int,
    rel_b0: int,
    ns: int,
    kpt_starts: np.ndarray,
    ngk_arr: np.ndarray,
    ibz_unique_sorted: np.ndarray,
    position_in_reads: np.ndarray,
    unfold_mode: bool,
    g_lo: int,
    span_g: int,
    dense_span: bool,
) -> None:
    """Pure-POSIX/NumPy worker: read ``[b_start : b_start + sub_nb)`` and unpack into ``dst_arr``."""
    b_end_rel = rel_b0 + sub_nb
    if dense_span:
        raw = handle.read_block(
            "wfns/coeffs",
            (b_start, 0, g_lo, 0),
            (sub_nb, ns, span_g, 2),
        )
        if unfold_mode:
            for r_idx, ibz in enumerate(ibz_unique_sorted):
                ibz_i = int(ibz)
                s0 = int(kpt_starts[ibz_i]) - g_lo
                ng = int(ngk_arr[ibz_i])
                dst_arr[rel_b0:b_end_rel, :, r_idx, :ng, :] = raw[:, :, s0 : s0 + ng, :]
        else:
            cview = raw.view(np.complex128)[..., 0]
            for j, r_idx in enumerate(position_in_reads):
                ibz_i = int(ibz_unique_sorted[int(r_idx)])
                s0 = int(kpt_starts[ibz_i]) - g_lo
                ng = int(ngk_arr[ibz_i])
                dst_arr[j, rel_b0:b_end_rel, :, :ng] = cview[:, :, s0 : s0 + ng]
        del raw
        return

    # Sparse k subset: read each unique IBZ k-window individually without pulling the gap.
    for r_idx, ibz in enumerate(ibz_unique_sorted):
        ibz_i = int(ibz)
        start = int(kpt_starts[ibz_i])
        ng = int(ngk_arr[ibz_i])
        raw = handle.read_block(
            "wfns/coeffs",
            (b_start, 0, start, 0),
            (sub_nb, ns, ng, 2),
        )
        if unfold_mode:
            dst_arr[rel_b0:b_end_rel, :, r_idx, :ng, :] = raw
        else:
            cview = raw.view(np.complex128)[..., 0]
            for j in range(int(position_in_reads.size)):
                if int(position_in_reads[j]) == r_idx:
                    dst_arr[j, rel_b0:b_end_rel, :, :ng] = cview
        del raw


def _contig_fill_local_band_slab(
    handle,
    *,
    b_rank_lo: int,
    n_real: int,
    local_nb: int,
    ns: int,
    ngkmax: int,
    ngktot: int,
    kpt_starts: np.ndarray,
    ngk_arr: np.ndarray,
    ibz_unique_sorted: np.ndarray,
    position_in_reads: np.ndarray,
    unfold_mode: bool,
    stripe_pool=None,
    io_threads: int = _CONTIG_DEFAULT_IO_THREADS,
) -> np.ndarray:
    """Pure-POSIX/NumPy build of one local device's contiguous band slab."""
    n_reads = int(ibz_unique_sorted.size)
    n_k = int(position_in_reads.size)
    if unfold_mode:
        out = np.zeros((local_nb, ns, n_reads, ngkmax, 2), dtype=np.float64)
    else:
        out = np.zeros((n_k, local_nb, ns, ngkmax), dtype=np.complex128)
    if n_real <= 0 or n_reads <= 0:
        return out

    g_lo = int(kpt_starts[int(ibz_unique_sorted[0])])
    last_ibz = int(ibz_unique_sorted[-1])
    g_hi = int(kpt_starts[last_ibz]) + int(ngk_arr[last_ibz])
    span_g = max(0, g_hi - g_lo)
    used_g = sum(int(ngk_arr[int(ibz)]) for ibz in ibz_unique_sorted)
    dense_span = bool(span_g > 0 and (used_g * 2 >= span_g or n_reads == 1))

    band_bytes = max(1, int(ns) * max(1, span_g if dense_span else used_g) * 16)
    max_step = max(1, _CONTIG_BAND_SUBBLOCK_BYTES // band_bytes)
    total_bytes = int(n_real) * band_bytes

    n_thr = max(1, int(io_threads))
    if (
        stripe_pool is not None
        and n_thr > 1
        and n_real >= 2
        and total_bytes >= _CONTIG_PARALLEL_MIN_BYTES
    ):
        sub_step = max(1, min(max_step, -(-n_real // n_thr)))
        futs = []
        try:
            for rel_b0 in range(0, n_real, sub_step):
                sub_nb = min(sub_step, n_real - rel_b0)
                futs.append(stripe_pool.submit(
                    _contig_read_band_subblock_into,
                    handle,
                    out,
                    b_start=b_rank_lo + rel_b0,
                    sub_nb=sub_nb,
                    rel_b0=rel_b0,
                    ns=ns,
                    kpt_starts=kpt_starts,
                    ngk_arr=ngk_arr,
                    ibz_unique_sorted=ibz_unique_sorted,
                    position_in_reads=position_in_reads,
                    unfold_mode=unfold_mode,
                    g_lo=g_lo,
                    span_g=span_g,
                    dense_span=dense_span,
                ))
            first_err: BaseException | None = None
            for fut in futs:
                try:
                    fut.result()
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc
            if first_err is not None:
                raise first_err
        finally:
            if futs:
                wait(futs)
    else:
        for rel_b0 in range(0, n_real, max_step):
            sub_nb = min(max_step, n_real - rel_b0)
            _contig_read_band_subblock_into(
                handle,
                out,
                b_start=b_rank_lo + rel_b0,
                sub_nb=sub_nb,
                rel_b0=rel_b0,
                ns=ns,
                kpt_starts=kpt_starts,
                ngk_arr=ngk_arr,
                ibz_unique_sorted=ibz_unique_sorted,
                position_in_reads=position_in_reads,
                unfold_mode=unfold_mode,
                g_lo=g_lo,
                span_g=span_g,
                dense_span=dense_span,
            )

    if dense_span and g_lo == 0 and span_g == ngktot:
        base_off = int(handle.offsets.get("wfns/coeffs", -1))
        if base_off >= 0:
            row_bytes = int(ns) * int(ngktot) * 16
            _advise_wfn_dontneed(
                handle,
                base_off + int(b_rank_lo) * row_bytes,
                int(n_real) * row_bytes,
            )
    return out


def _contig_read_plan_worker(
    handle,
    dev_tasks: tuple[tuple[object, int, int, int], ...],
    *,
    ns: int,
    ngkmax: int,
    ngktot: int,
    kpt_starts: np.ndarray,
    ngk_arr: np.ndarray,
    ibz_unique_sorted: np.ndarray,
    position_in_reads: np.ndarray,
    unfold_mode: bool,
    io_threads: int = _CONTIG_DEFAULT_IO_THREADS,
    stripe_pool=None,
) -> list[tuple[object, np.ndarray]]:
    """Pure-POSIX/NumPy worker building ``[(dev, host_ndarray), ...]`` for one read chunk."""
    unique_keys: list[tuple[int, int, int]] = []
    seen: set[tuple[int, int, int]] = set()
    for _, b_rank_lo, n_real, local_nb in dev_tasks:
        key = (b_rank_lo, n_real, local_nb)
        if key not in seen:
            seen.add(key)
            unique_keys.append(key)

    n_thr = max(1, int(io_threads))
    max_real = max((n_real for _, n_real, _ in unique_keys), default=0)
    use_pool = n_thr > 1 and max_real >= 2
    built: dict[tuple[int, int, int], np.ndarray] = {}
    if use_pool and stripe_pool is not None:
        for key in unique_keys:
            b_rank_lo, n_real, local_nb = key
            built[key] = _contig_fill_local_band_slab(
                handle,
                b_rank_lo=b_rank_lo,
                n_real=n_real,
                local_nb=local_nb,
                ns=ns,
                ngkmax=ngkmax,
                ngktot=ngktot,
                kpt_starts=kpt_starts,
                ngk_arr=ngk_arr,
                ibz_unique_sorted=ibz_unique_sorted,
                position_in_reads=position_in_reads,
                unfold_mode=unfold_mode,
                stripe_pool=stripe_pool,
                io_threads=n_thr,
            )
    elif use_pool:
        from file_io._rank_local_scratch import (
            acquire_shared_stripe_pool,
            release_shared_stripe_pool,
        )

        shared_pool = acquire_shared_stripe_pool()
        try:
            for key in unique_keys:
                b_rank_lo, n_real, local_nb = key
                built[key] = _contig_fill_local_band_slab(
                    handle,
                    b_rank_lo=b_rank_lo,
                    n_real=n_real,
                    local_nb=local_nb,
                    ns=ns,
                    ngkmax=ngkmax,
                    ngktot=ngktot,
                    kpt_starts=kpt_starts,
                    ngk_arr=ngk_arr,
                    ibz_unique_sorted=ibz_unique_sorted,
                    position_in_reads=position_in_reads,
                    unfold_mode=unfold_mode,
                    stripe_pool=shared_pool,
                    io_threads=n_thr,
                )
        finally:
            release_shared_stripe_pool()
    else:
        for key in unique_keys:
            b_rank_lo, n_real, local_nb = key
            built[key] = _contig_fill_local_band_slab(
                handle,
                b_rank_lo=b_rank_lo,
                n_real=n_real,
                local_nb=local_nb,
                ns=ns,
                ngkmax=ngkmax,
                ngktot=ngktot,
                kpt_starts=kpt_starts,
                ngk_arr=ngk_arr,
                ibz_unique_sorted=ibz_unique_sorted,
                position_in_reads=position_in_reads,
                unfold_mode=unfold_mode,
                stripe_pool=None,
                io_threads=n_thr,
            )

    used_once: set[tuple[int, int, int]] = set()
    shards: list[tuple[object, np.ndarray]] = []
    for dev, b_rank_lo, n_real, local_nb in dev_tasks:
        key = (b_rank_lo, n_real, local_nb)
        arr = built[key]
        if key in used_once:
            arr = np.array(arr, copy=True, order="C")
        else:
            used_once.add(key)
        shards.append((dev, arr))
    return shards


try:
    from file_io._collective_io_guard import CollectiveIOGuard as _CollectiveIOGuard
except ImportError:  # standalone service import without src/ on sys.path
    class _CollectiveIOGuard:  # type: ignore[no-redef]
        pass


class _WfnContigBandPrefetcher(_CollectiveIOGuard):
    """Depth-1 async pure-POSIX band-chunk host prefetcher for :class:`WfnLoader`.

    Background thread executes ONLY :func:`_contig_read_plan_worker` (POSIX
    ``SlabContigHandle.read_block`` + NumPy unpack); cross-rank error agreement,
    strip-chunked H2D (``restore_from_host``), symmetry unfold, and bispinor lift
    all run strictly on the main thread.
    """

    def __init__(
        self,
        loader: "WfnLoader",
        handle,
        *,
        k: KSpec,
        k_idxs: np.ndarray,
        unfold: bool,
        ibz_unique_sorted: np.ndarray,
        position_in_reads: np.ndarray,
        sharding: PartitionSpec,
        named_sharding: NamedSharding,
        p_band: int,
        bispinor: bool,
        bispinor_lift: str | None,
        phase_rows: np.ndarray | None,
    ) -> None:
        from file_io._rank_local_scratch import SerialLane, _get_shared_io_pool

        self._loader = loader
        self._handle = handle
        self._k = k
        self._k_idxs = k_idxs
        self._unfold = bool(unfold)
        self._ibz_unique_sorted = ibz_unique_sorted
        self._position_in_reads = position_in_reads
        self._sharding = sharding
        self._named_sharding = named_sharding
        self._p_band = int(p_band)
        self._bispinor = bool(bispinor)
        self._bispinor_lift = bispinor_lift
        self._phase_rows = phase_rows
        self._init_io_guard(
            io_path=str(loader._path),
            io_stage_prefix="wfn_loader.contig_prefetch",
            collective_close=True,
        )
        self._exec = SerialLane(_get_shared_io_pool)
        self._in_flight = None

    @property
    def _closed(self) -> bool:
        return self._io_closed

    @_closed.setter
    def _closed(self, value: bool) -> None:
        self._io_closed = bool(value)

    def submit(self, b_lo: int, b_hi: int, *, pad_to: int | None = None):
        if self._closed or self._exec is None:
            raise RuntimeError("_WfnContigBandPrefetcher is closed")
        b_lo_i, b_hi_i = int(b_lo), int(b_hi)
        file_nb = int(self._loader.nbands)
        b_hi_in_file = min(b_hi_i, file_nb)
        if b_lo_i >= b_hi_in_file:
            return None
        from runtime.padding import padded_axis

        nb_total = b_hi_i - b_lo_i
        raw_target = max(nb_total, int(pad_to)) if pad_to is not None else nb_total
        nb_out = padded_axis(
            raw_target, self._p_band, name="WfnLoader.prefetch.band",
        ).carrier
        world = int(self._loader._mesh.size)
        ns = int(self._loader.nspinor)
        ngkmax = int(self._loader.ngkmax)
        n_reads = int(self._ibz_unique_sorted.size)
        n_k = int(self._position_in_reads.size)
        if self._unfold:
            nb_read = padded_axis(
                nb_out, world, name="WfnLoader.prefetch.unfold_band",
            ).carrier
            global_shape = (nb_read, ns, n_reads, ngkmax, 2)
            read_sharding = NamedSharding(
                self._loader._mesh, P(("x", "y"), None, None, None, None),
            )
            band_axis = 0
        else:
            nb_read = nb_out
            global_shape = (n_k, nb_read, ns, ngkmax)
            read_sharding = self._named_sharding
            band_axis = 1
        dev_tasks = self._loader._contig_dev_band_tasks(
            global_shape=global_shape,
            sharding=read_sharding,
            band_axis=band_axis,
            b_lo=b_lo_i,
            band_extent=b_hi_in_file,
        )
        if dev_tasks is None:
            raise RuntimeError(
                "_WfnContigBandPrefetcher requires band-only sharding"
            )
        ngktot = (
            int(self._loader._kpt_starts[-1]) + int(self._loader.ngk[-1])
            if len(self._loader.ngk) > 0 else 0
        )
        if self._in_flight is not None:
            prev_fut = self._in_flight
            self._in_flight = None
            try:
                prev_fut.result()
            except BaseException as exc:
                self.record_io_error(exc)
        fut = self._exec.submit(
            _contig_read_plan_worker,
            self._handle,
            dev_tasks,
            ns=ns,
            ngkmax=ngkmax,
            ngktot=ngktot,
            kpt_starts=np.asarray(self._loader._kpt_starts, dtype=np.int64),
            ngk_arr=np.asarray(self._loader.ngk, dtype=np.int64),
            ibz_unique_sorted=self._ibz_unique_sorted,
            position_in_reads=self._position_in_reads,
            unfold_mode=self._unfold,
            io_threads=_contig_io_threads(),
            stripe_pool=self._loader._ensure_contig_io_pool(),
        )
        self._in_flight = fut
        return (fut, global_shape, read_sharding, nb_read, nb_out)

    def get(self, token) -> jax.Array | None:
        if token is None:
            return None
        from common.collectives import HostSpill, restore_from_host

        fut, global_shape, read_sharding, nb_read, nb_out = token
        if self._in_flight is fut:
            self._in_flight = None
        read_err: BaseException | None = None
        shards = None
        try:
            shards = fut.result()
        except BaseException as exc:
            read_err = exc
            self.record_io_error(exc)
        self.agree_io("get", extra_error=read_err, full_stage="wfn_loader.contig_prefetch")
        if shards is None:
            raise RuntimeError("_WfnContigBandPrefetcher returned no shards")
        arr = restore_from_host(
            HostSpill(shape=global_shape, sharding=read_sharding, shards=shards),
            consume=True,
        )
        if self._unfold:
            world = int(self._loader._mesh.size)
            read_out_sharding = (
                NamedSharding(self._loader._mesh, P(None, ("x", "y"), None, None))
                if nb_read != nb_out else self._named_sharding
            )
            psi = self._loader._phdf5_unfold_and_shard(
                arr,
                k_idxs=self._k_idxs,
                unfold=True,
                n_reads=int(self._ibz_unique_sorted.size),
                n_k=int(self._position_in_reads.size),
                bands_per_rank=nb_read // world,
                ns=int(self._loader.nspinor),
                ngkmax=int(self._loader.ngkmax),
                position_in_reads=self._position_in_reads,
                out_sharding=read_out_sharding,
                phase_rows=self._phase_rows,
            )
            if hasattr(arr, "delete") and not arr.is_deleted():
                arr.delete()
            if nb_read != nb_out:
                psi_out = _phdf5_reshard_and_slice_kernel(
                    self._loader._mesh, self._named_sharding.spec, nb_out,
                )(psi)
                if psi_out is not psi and hasattr(psi, "delete") and not psi.is_deleted():
                    psi.delete()
                psi = psi_out
        else:
            psi = arr
        if self._bispinor:
            psi = self._loader._apply_bispinor_lift(
                psi,
                k=self._k,
                sharding=self._named_sharding,
                representation=self._bispinor_lift,
            )
        return psi

    def _drain_io_workers(self) -> None:
        fut = self._in_flight
        self._in_flight = None
        if fut is not None:
            try:
                fut.result()
            except BaseException as exc:
                self.record_io_error(exc)
        ex = self._exec
        if ex is not None:
            ex.shutdown(wait=True)

    def _release_io_resources(self) -> None:
        self._exec = None


def uniform_band_windows(b_lo: int, b_hi: int, width: int) -> list:
    """Fixed-width ``(lo, mask)`` windows covering a band range once.

    The final window overlaps instead of shortening, so every consumer sees
    one compiled FFT shape; its 0/1 mask removes the overlap exactly.
    """
    b_lo, b_hi = int(b_lo), int(b_hi)
    span = b_hi - b_lo
    if span <= 0:
        return []
    width = min(max(1, int(width)), span)
    out, counted = [], b_lo
    while counted < b_hi:
        lo = min(counted, b_hi - width)
        mask = np.zeros(width, dtype=np.float64)
        mask[counted - lo:] = 1.0
        out.append((lo, mask))
        counted = lo + width
    return out


def _probe_pseudobands_norm(handle, hdr) -> tuple[float, int, float] | None:
    """Bounded rank-0 check for non-unit-norm BerkeleyGW stochastic pseudobands.

    Returns ``(norm0, band_idx_0based, bad_norm)`` when band 0 at ``k = 0`` is
    unit-normalized (``|norm0 - 1| <= 0.05``) while a sampled upper band has
    squared L2 norm ``> 1.10`` (matching BerkeleyGW stochastic pseudobands,
    whose compressed empty slices carry norm ``|S_m| / N_xi >= 1.5``).  Reads at
    most 7 contiguous single-band slices at ``k = 0`` (a few MB even on 1 TB
    wavefunctions) and skips stub or non-complex/non-``nspin=1`` fixtures cleanly.
    """
    if int(hdr.flavor) != 2 or int(hdr.nspin) != 1:
        return None
    if "wfns/coeffs" not in handle:
        return None
    ds = handle["wfns/coeffs"]
    if ds.ndim != 4:
        return None
    mnband = int(ds.shape[0])
    if mnband < 2 or len(hdr.ngk) == 0:
        return None
    ng0 = int(hdr.ngk[0])
    if ng0 <= 0 or int(ds.shape[2]) < ng0 or int(ds.shape[3]) != 2:
        return None

    def _band_norm_sq(b: int) -> float:
        blk = np.asarray(ds[b, :, :ng0, :], dtype=np.float64)
        return float(np.sum(blk * blk))

    norm0 = _band_norm_sq(0)
    if not np.isfinite(norm0) or abs(norm0 - 1.0) > 0.05:
        return None

    raw_upper = (
        mnband // 2,
        (3 * mnband) // 4,
        (7 * mnband) // 8,
        (15 * mnband) // 16,
        mnband - 3,
        mnband - 1,
    )
    upper = sorted({min(mnband - 1, max(1, int(b))) for b in raw_upper})
    for b in upper:
        nb_norm = _band_norm_sq(b)
        if np.isfinite(nb_norm) and nb_norm > 1.10:
            return (norm0, b, nb_norm)
    return None


class WfnLoader:
    """Reader for a BerkeleyGW ``WFN.h5``: header, G tables and ψ(G).

    Parameters
    ----------
    path
        The ``WFN.h5`` file.  Complex flavor (``flavor = 2``) and
        ``nspin = 1`` only; ``nspinor`` may be 1 or 2.  Anything else raises
        ``ValueError`` before the coefficients are touched.
    mesh
        Optional 2-D ``('x', 'y')`` device mesh.  Required for
        ``backend='phdf5'``; may be bound later with :meth:`adopt_mesh`.
    backend
        ``'auto'`` (default), ``'eager'`` (per-rank h5py) or ``'phdf5'``
        (collective MPI-IO).  The two transports are byte-identical;
        ``LORRAX_WFN_BACKEND`` forces one under ``'auto'``.
    qe_schema
        Path to QE's ``data-file-schema.xml``.  ``None`` searches next to
        the WFN; an explicit path must authenticate against the WFN.

    The constructor binds every ``mf_header`` field as an attribute (``nkpts``,
    ``nbands``, ``nspinor``, ``kgrid``, ``fft_grid``, ``kpoints`` (crystal),
    ``energies`` (Ry), ``bvec`` (units of ``blat``), ``blat`` (1/bohr),
    ``cell_volume`` (bohr³), ``sym_matrices``, ``translations`` (BGW ``tnp``
    = 2π·τ), …), derives ``nelec``, ``vbm``, ``cbm``, ``efermi`` (Ry) and
    ``atom_crys``, and runs the two-component time-reversal check whose
    verdict is ``trs_holds``.

    ψ comes back G-flat, ``(n_k, n_b, n_spinor, ngkmax)`` complex128, from
    :meth:`load` (global, band-sharded), :meth:`load_process_local` (this
    process only) or :meth:`bands` (band-chunked).  Pair it with
    :meth:`gvecs` / :meth:`ngk_valid` / :meth:`kvecs` for the same ``k``.
    Use as a context manager or call :meth:`close`.
    """

    uniform_band_windows = staticmethod(uniform_band_windows)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def __init__(
        self,
        path: str | Path,
        *,
        mesh: Mesh | None = None,
        backend: Literal["auto", "eager", "phdf5"] = "auto",
        qe_schema: str | Path | None = None,
    ) -> None:
        from file_io.commit_state import (
            assert_committed, open_h5_settled, rank0_read_payload)
        self._path = str(path)
        self._filename = self._path  # legacy WFNReader compat
        self._mesh = mesh
        self._file_handle = None
        self._gvecs_raw_override = None
        self._closed = False
        from common.collectives import exception_mark
        self._exception_at_open = exception_mark()
        self._slab_io = None
        self._contig_handle = None
        self._contig_probed = False
        self._contig_io_pool = None
        self._contig_io_pool_held = False
        self._contig_io_pool_finalizer = None
        self._phdf5_static_dev: dict | None = None
        self._coeffs_ds = None
        self._sym = None
        self._gvecs_cache: dict[tuple, np.ndarray] = {}
        self._ngk_valid_cache: dict[tuple, np.ndarray] = {}
        self._gvecs_dev_cache: dict[tuple, "jax.Array"] = {}
        self._parent_unfold_g_cache: tuple[int, "jax.Array"] | None = None
        self._parent_g_host_cache: tuple[int, np.ndarray] | None = None
        self._qp_wfn_source: str | None = None
        self._backend_was_auto = (backend == "auto")
        # ``None`` means bounded WFN-anchored discovery, not "disabled".
        # Resolution is lazy at symmetry initialization so header-only users
        # pay no XML cost.  An explicit path is authenticated and mismatch is
        # a refusal rather than a fallback.
        self._qe_schema_request = qe_schema
        self._qe_symmetry_checked = False
        self.qe_symmetry_binding = None
        self.qe_symmetry_diagnostic = "symmetry has not been initialized"
        self._hybrid_wfn_attrs: dict | None = None
        self._resolved_hybrid_metadata = None

        if backend == "auto":
            backend = self._auto_pick_backend()
            # The auto-pick is invisible otherwise, and it is a REAL fork
            # in behaviour (collective MPI-IO FFI read vs h5py union read
            # vs per-rank eager) selected by whether an FFI .so happens to
            # be on LD_LIBRARY_PATH.  Two GPU campaigns differed only in
            # this and nothing in either log said so (scorecard AG).
            self._announce_backend(backend)
        if backend == "phdf5_host":
            raise ValueError(
                "WfnLoader: backend='phdf5_host' was deleted 2026-08-06.  It "
                "was not a third transport — it read with the same "
                "independent POSIX h5py hyperslabs the 'eager' backend "
                "already uses at P>1, and was auto-selected only by a "
                "missing FFI .so, which the 2026-08-01 ruling makes a "
                "refusal rather than a demotion.  Use backend='phdf5' (the "
                "collective FFI read) or backend='eager'.")
        if backend not in ("eager", "phdf5"):
            raise ValueError(
                f"unknown backend {backend!r}; accepted: "
                f"'auto', 'eager', 'phdf5'")
        if backend == "phdf5" and mesh is None:
            raise ValueError(
                f"WfnLoader: backend={backend!r} requires a Mesh; pass mesh=...")
        self.backend = backend

        self.sync_read_staging()
        from file_io.mf_header import (
            MfHeader, bind_mf_attrs, kpt_starts, read_mf_header_from_file)
        # Broadcast WFN metadata from rank 0 whenever running collectively on a
        # multi-process mesh so P ranks never storm Lustre MDS with concurrent
        # serial h5py opens.  When mesh is None, WfnLoader may be constructed on
        # a single rank inside an active MPI world (e.g. rank-0-only diagnostics
        # or hsuite post-checks), so it must NOT enter a cross-rank collective.
        broadcast_header = (mesh is not None) and (int(jax.process_count()) > 1)
        self._gvecs_shape: tuple[int, ...] | None = None
        self._gvecs_dtype: np.dtype | None = None
        try:
            if broadcast_header:
                def _read_header():
                    from file_io.hybrid_metadata import read_wfn_hybrid_attrs
                    with open_h5_settled(self._path, "r") as handle:
                        assert_committed(handle, path=self._path)
                        hdr_local = read_mf_header_from_file(handle)
                        src = handle.attrs.get("qp_wfn_source", "")
                        src = src.decode() if isinstance(src, bytes) else str(src)
                        hyb_attrs = read_wfn_hybrid_attrs(handle)
                        gds = handle["wfns/gvecs"]
                        g_shape = tuple(int(s) for s in gds.shape)
                        g_dtype = np.dtype(gds.dtype)
                        pb_hit = _probe_pseudobands_norm(handle, hdr_local)
                    return hdr_local._asdict(), src, hyb_attrs, g_shape, g_dtype, pb_hit

                (hdr_dict, self._qp_wfn_source, self._hybrid_wfn_attrs,
                 self._gvecs_shape, self._gvecs_dtype, pseudoband_hit) = rank0_read_payload(
                    self._path, stage="wfn_loader.init/header",
                    read=_read_header, mesh=mesh)
                hdr = MfHeader(**hdr_dict)
            else:
                from file_io.hybrid_metadata import read_wfn_hybrid_attrs
                self._file_handle = open_h5_settled(self._path, "r")
                assert_committed(self._file_handle, path=self._path)
                hdr = read_mf_header_from_file(self._file_handle)
                src = self._file_handle.attrs.get("qp_wfn_source", "")
                self._qp_wfn_source = (
                    src.decode() if isinstance(src, bytes) else str(src))
                self._hybrid_wfn_attrs = read_wfn_hybrid_attrs(self._file_handle)
                self._coeffs_ds = (
                    self._file_handle["wfns/coeffs"]
                    if self.backend == "eager" else None)
                self._gvecs_raw_override = self._file_handle["wfns/gvecs"]
                self._gvecs_shape = tuple(int(s) for s in self._gvecs_raw_override.shape)
                self._gvecs_dtype = np.dtype(self._gvecs_raw_override.dtype)
                pseudoband_hit = _probe_pseudobands_norm(self._file_handle, hdr)

            # mf_header surface — same names WFNReader exposes (drop-in compat).
            bind_mf_attrs(self, hdr)
            # Layout refusals, before ANYTHING slices wfns/coeffs — including
            # ``_run_density_symmetry_check`` at the end of ``__init__``, whose
            # ``_raw_ibz_psi_k`` reads ``loader._file["wfns/coeffs"]`` directly.
            if int(self.flavor) != 2:
                raise ValueError(
                    "WfnLoader: real-flavor WFN unsupported: got mf_header/"
                    f"flavor={int(self.flavor)}, want 2 (complex).  BGW sizes "
                    "the trailing axis of wfns/coeffs by iflavor (Common/"
                    "wfn_io_hdf5.F90 setup_hdf5_wfn_file: a3(1)=iflavor); this "
                    "loader hardcodes that re/im axis extent as 2 at every "
                    "coeffs slice, so a flavor=1 file dies as an opaque "
                    "IndexError / FFI over-request instead of here.  Fix: "
                    "convert with BGW's wfn utilities, or write complex "
                    "wavefunctions (pw2bgw real_or_complex=2).")
            if int(self.nspin) != 1:
                # ``symmetry_maps/density_symmetry_check.py`` (nspin==2 arm,
                # ~:870) documents the same layout gap but stays permissive;
                # this refusal supersedes it upstream.
                raise ValueError(
                    "WfnLoader: spin-polarized WFN unsupported: got mf_header/"
                    f"kpoints/nspin={int(self.nspin)}, want 1 (nspinor may be "
                    "1 or 2).  BGW packs coeffs axis 1 as nspin*nspinor "
                    "(Common/wfn_io_hdf5.F90 setup_hdf5_wfn_file: "
                    "a3(3)=nspin*nspinor) and this loader treats that axis as "
                    "the SPINOR axis alone, so an nspin=2 file would silently "
                    "read only the spin-up channel.  Fix: produce an nspin=1 "
                    "WFN (non-spin-polarized, or noncollinear for magnetism).")
            if pseudoband_hit is not None:
                norm0, bad_b, bad_norm = pseudoband_hit
                raise ValueError(
                    f"GATE wfn_pseudobands_unsupported: {self._path} has non-unit-norm "
                    f"upper bands at k=0 (band 1 norm={norm0:.4f}, band {bad_b + 1} "
                    f"norm={bad_norm:.4f}), matching BerkeleyGW stochastic pseudobands. "
                    "LORRAX does not support stochastic pseudobands: random band mixing "
                    "defeats ISDF compression, biases the Weyl band-extrapolation fit, "
                    "adds self-correlation bias, and breaks time-reversal symmetry in "
                    "tangential GW. Fix: supply exact DFT wavefunctions (from QE + "
                    "lorrax qe2wfn) and rely on band_extrapolation = true (default)."
                )
            # Cartesian-→-crystal: same expression legacy WFNReader exposed.
            self.atom_crys = np.einsum(
                'ij,kj->ki', np.linalg.inv(self.avec).T, self.atom_positions)

            # Immutable occupation metadata is derived by the same bounded header
            # helper used by the lightweight post-hoc provenance reader.
            occupation = _occupation_summary(hdr)
            self.nelec = occupation.nelec
            self._occupation_state_capacity = occupation.state_capacity
            self.num_electrons = occupation.num_electrons
            self._occupations_are_exact_integer = occupation.exact_integer
            self._physical_density_band_stop = occupation.density_band_stop
            _nb = int(self.energies.shape[-1])
            _occs = np.asarray(self.occs, dtype=np.float64)
            _ifmax_arr = np.asarray(self.ifmax, dtype=np.int64)
            if (_ifmax_arr.size == int(self.energies.shape[0]) * int(self.energies.shape[1])
                    and np.any(_ifmax_arr > 0)):
                _ifmax_sk = _ifmax_arr.reshape(self.energies.shape[:2])
                _b_idx = np.arange(_nb, dtype=np.int64)[None, None, :]
                _occ_mask = _b_idx < _ifmax_sk[:, :, None]
            else:
                _occ_mask = _occs > 0.5
            if np.any(_occ_mask):
                self.vbm = float(np.max(self.energies[_occ_mask]))
            else:
                _occ_idx = max(0, min(self.nelec - 1, _nb - 1))
                self.vbm = float(np.max(self.energies[:, :, _occ_idx]))
            _unocc_mask = ~_occ_mask
            if np.any(_unocc_mask):
                self.cbm = float(np.min(self.energies[_unocc_mask]))
                self.efermi = 0.5 * (self.vbm + self.cbm)
            else:
                self.cbm = float(self.vbm)
                self.efermi = float(self.vbm)

            # kpt_starts = cumulative (exclusive prefix) sum of ngk.
            self._kpt_starts = kpt_starts(self.ngk)

            # Two-component DFT-reference TRS check (default on).  It compares
            # occupied one-particle density operators in G space, using only raw
            # k/-k pairs, spatial-only unfolding, or TRIM closure.  A state made
            # with an antiunitary row is never evidence.  SymMaps consumes the
            # verdict before selecting any time-reversal row.
            self.trs_reference = None
            # Compatibility name retained while report consumers migrate.
            self.density_symmetry = None
            self.trs_holds = None
            self._run_density_symmetry_check()
        except BaseException:
            self._close_local_file()
            raise

    @property
    def _file(self):
        if self._file_handle is None and not getattr(self, "_closed", False):
            from file_io.commit_state import open_h5_settled
            self.sync_read_staging()
            self._file_handle = open_h5_settled(self._path, "r")
        return self._file_handle

    @_file.setter
    def _file(self, value) -> None:
        self._file_handle = value

    def _read_gvecs_slice_rank0(self, start: int, end: int) -> np.ndarray:
        """Read ``wfns/gvecs[start:end]`` on rank 0 alone and broadcast to all ranks.

        Eliminates all-rank concurrent serial ``h5py`` opens (Lustre MDS storm)
        and avoids keeping a leaked ``_file_handle`` open alongside ``_slab_io``.
        """
        from file_io.commit_state import open_h5_settled, rank0_read_payload

        s0, s1 = int(start), int(end)

        def _read_slice():
            with open_h5_settled(self._path, "r") as handle:
                return np.asarray(handle["wfns/gvecs"][s0:s1])

        return rank0_read_payload(
            self._path,
            stage=f"wfn_loader.gvecs/{s0}:{s1}",
            read=_read_slice,
            mesh=self._mesh,
        )

    _GVEC_MPI_BCAST_MIN_WORLD = 16
    _GVEC_MPI_BCAST_CHUNK_BYTES = 128 << 20

    def _broadcast_gvecs_all_rank0(self) -> np.ndarray:
        """Broadcast ``wfns/gvecs`` from rank 0 via host MPI HSN (at P>=16) or bounded <= 64 MiB KV chunks."""
        from common.collectives import _host_mpi_comm, agree_io_error
        from file_io.commit_state import open_h5_settled, rank0_read_payload

        shape = self._gvecs_shape
        dtype = self._gvecs_dtype
        world = int(jax.process_count())
        rank = int(jax.process_index())
        mpi_comm = _host_mpi_comm(world) if world >= self._GVEC_MPI_BCAST_MIN_WORLD else None
        if mpi_comm is not None:
            from mpi4py import MPI as _MPI

            if shape is None or dtype is None:
                meta = None
                read_err: BaseException | None = None
                if rank == 0:
                    try:
                        with open_h5_settled(self._path, "r") as handle:
                            ds = handle["wfns/gvecs"]
                            meta = (tuple(int(s) for s in ds.shape), np.dtype(ds.dtype).str)
                    except BaseException as exc:  # noqa: BLE001
                        read_err = exc
                agree_io_error(read_err, path=self._path, stage="wfn_loader.gvecs/shape")
                meta = mpi_comm.bcast(meta, root=0)
                shape, dtype = tuple(int(s) for s in meta[0]), np.dtype(meta[1])
                self._gvecs_shape, self._gvecs_dtype = shape, dtype
            total_rows = int(shape[0]) if shape else 0
            row_bytes = max(
                1,
                int(np.dtype(dtype).itemsize) * int(np.prod(shape[1:]) if len(shape) > 1 else 1),
            )
            # Chunk <= 128 MiB for MPI int32 count safety (well under 2 GiB).
            chunk_rows = max(1, self._GVEC_MPI_BCAST_CHUNK_BYTES // row_bytes)
            out = np.empty(shape, dtype=dtype)
            h5_handle = None
            open_err: BaseException | None = None
            if rank == 0 and total_rows > 0:
                try:
                    h5_handle = open_h5_settled(self._path, "r")
                except BaseException as exc:  # noqa: BLE001
                    open_err = exc
            try:
                agree_io_error(open_err, path=self._path, stage="wfn_loader.gvecs/open")
                for r0 in range(0, total_rows, chunk_rows):
                    r1 = min(r0 + chunk_rows, total_rows)
                    chunk_err: BaseException | None = None
                    if rank == 0:
                        try:
                            out[r0:r1] = np.asarray(h5_handle["wfns/gvecs"][r0:r1], dtype=dtype)
                        except BaseException as exc:  # noqa: BLE001
                            chunk_err = exc
                    agree_io_error(chunk_err, path=self._path, stage=f"wfn_loader.gvecs/{r0}:{r1}")
                    view = out[r0:r1].view(np.uint8).reshape(-1)
                    mpi_comm.Bcast([view, _MPI.BYTE], root=0)
            finally:
                if h5_handle is not None:
                    h5_handle.close()
            return out

        if shape is None or dtype is None:
            def _read_meta():
                with open_h5_settled(self._path, "r") as handle:
                    ds = handle["wfns/gvecs"]
                    return tuple(int(s) for s in ds.shape), np.dtype(ds.dtype)

            shape, dtype = rank0_read_payload(
                self._path, stage="wfn_loader.gvecs/shape",
                read=_read_meta, mesh=self._mesh)
            self._gvecs_shape, self._gvecs_dtype = shape, dtype
        total_rows = int(shape[0]) if shape else 0
        row_bytes = max(1, int(np.dtype(dtype).itemsize) * int(np.prod(shape[1:]) if len(shape) > 1 else 1))
        chunk_rows = max(1, (64 << 20) // row_bytes)
        if total_rows <= chunk_rows:
            return self._read_gvecs_slice_rank0(0, total_rows)
        out = np.empty(shape, dtype=dtype)
        for r0 in range(0, total_rows, chunk_rows):
            r1 = min(r0 + chunk_rows, total_rows)
            out[r0:r1] = self._read_gvecs_slice_rank0(r0, r1)
        return out

    @property
    def _gvecs_raw(self):
        if self._gvecs_raw_override is not None:
            return self._gvecs_raw_override
        if self._mesh is not None and int(jax.process_count()) > 1:
            self.sync_read_staging()
            self._gvecs_raw_override = self._broadcast_gvecs_all_rank0()
            return self._gvecs_raw_override
        handle = self._file
        if handle is None:
            return None
        self._gvecs_raw_override = handle["wfns/gvecs"]
        return self._gvecs_raw_override

    @_gvecs_raw.setter
    def _gvecs_raw(self, value) -> None:
        self._gvecs_raw_override = value

    def _ensure_contig_io_pool(
        self, io_threads: int | None = None,
    ):
        """Return a refcounted hold on the process-wide shared stripe I/O pool."""
        n_thr = _contig_io_threads() if io_threads is None else max(1, int(io_threads))
        if n_thr <= 1 or getattr(self, "_closed", False):
            return None
        pool = getattr(self, "_contig_io_pool", None)
        if pool is None:
            from file_io._rank_local_scratch import acquire_shared_stripe_pool

            pool = acquire_shared_stripe_pool()
            self._contig_io_pool = pool
            self._contig_io_pool_held = True
        return pool

    def _shutdown_contig_io_pool(self, *, wait: bool = True) -> None:
        """Release this loader's refcounted hold on the shared stripe I/O pool."""
        del wait
        self._contig_io_pool = None
        if getattr(self, "_contig_io_pool_held", False):
            self._contig_io_pool_held = False
            from file_io._rank_local_scratch import release_shared_stripe_pool

            release_shared_stripe_pool()

    def _close_local_file(self) -> None:
        handle = getattr(self, "_file_handle", None)
        self._file_handle = None
        self._gvecs_raw_override = None
        self._coeffs_ds = None
        contig = getattr(self, "_contig_handle", None)
        self._contig_handle = None
        self._contig_probed = False
        first_err: BaseException | None = None
        try:
            self._shutdown_contig_io_pool(wait=False)
        except BaseException as exc:
            first_err = exc
        if handle is not None:
            try:
                handle.close()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if contig is not None:
            try:
                contig.close(agree=False, suppress_error=True)
            except TypeError:
                contig.close()
            except BaseException as exc:
                if first_err is None:
                    first_err = exc
        if first_err is not None:
            raise first_err

    # ------------------------------------------------------------------
    # Public identity (DESIGN DECISION 3)
    # ------------------------------------------------------------------
    @property
    def path(self) -> str:
        """The WFN.h5 this loader was constructed on.

        Consumers that re-open a SECOND loader/reader off the same file
        (``file_io/qp_wfn.py``, ``centroid/{charge,current}_density.py``,
        ``psp/dft_operators.py``) were reaching into ``_filename``; this is
        the same string under a public name.  ``_filename`` stays as a
        compat attribute — it costs one assignment in ``__init__`` and the
        legacy ``WFNReader`` spelling is still exported by the shim for
        the sibling wave-1 branches.
        """
        return self._path

    @property
    def occupations_are_exact_integer(self) -> bool:
        """Whether the complete WFN table is exactly ``[1...1,0...0]``.

        ``nelec=max(ifmax)`` is only nominal: smearing tails can extend past
        it, so the complete stored table participates in this predicate.
        """
        return bool(self._occupations_are_exact_integer)

    @property
    def occupation_state_capacity(self) -> float:
        """Electrons represented by one unit WFN occupation."""
        return float(self._occupation_state_capacity)

    @property
    def physical_density_band_stop(self) -> int:
        """Exclusive exact support for a physical WFN density quadrature."""
        return int(self._physical_density_band_stop)

    def physical_density_occupations(
        self,
        *,
        k: str,
        unit_as_none: bool = False,
    ) -> np.ndarray | None:
        """Canonical ``(nk, nb)`` occupation operand for physical density.

        Full-BZ rows use the same cached ``SymMaps.irr_idx_k`` as the
        wavefunction unfold.  ``unit_as_none`` preserves the exact insulating
        reduction.  Collinear ``nspin=2`` is refused because the coefficient
        carrier has no explicit spin-channel axis.
        """
        stop = self.physical_density_band_stop
        if int(self.nspin) != 1:
            raise ValueError(
                "physical_density_occupations: WfnLoader has no explicit "
                "collinear-spin wavefunction axis, so it cannot pair nspin="
                f"{int(self.nspin)} occupations with its psi carrier.")
        occs = np.asarray(self.occs, dtype=np.float64)
        if k == "file":
            selected = occs[0, :, :stop]
        elif k == "full_bz":
            sym = self.symmetry()
            source_rows = np.asarray(
                sym.irr_idx_k, dtype=np.int64)
            if (source_rows.shape != (int(sym.nk_tot),)
                    or np.any(source_rows < 0)
                    or np.any(source_rows >= int(self.nkpts))):
                raise ValueError(
                    "physical_density_occupations: cached full-BZ source-row "
                    f"map is invalid for nk_file={int(self.nkpts)}: "
                    f"shape={source_rows.shape}.")
            selected = occs[0, source_rows, :stop]
        else:
            raise ValueError(
                "physical_density_occupations: k must be 'file' or "
                f"'full_bz', got {k!r}.")
        selected = np.ascontiguousarray(selected, dtype=np.float64)
        if not np.all(np.isfinite(selected)):
            raise ValueError(
                "physical_density_occupations: WFN weights must be finite.")
        if k == "full_bz":
            unfolded_electrons = (self.occupation_state_capacity
                                  * float(np.sum(selected))
                                  / float(selected.shape[0]))
            tol = (256.0 * np.finfo(np.float64).eps
                   * max(1.0, abs(self.num_electrons), float(stop)))
            if not np.isclose(unfolded_electrons, self.num_electrons,
                              rtol=0.0, atol=tol):
                raise ValueError(
                    "full-BZ occupation unfold changes fixed N: "
                    f"{unfolded_electrons:.16e} != "
                    f"{self.num_electrons:.16e} (tol={tol:.3e}).")
        if unit_as_none and np.array_equal(
                selected, np.ones_like(selected)):
            return None
        return selected

    @property
    def kpt_starts(self) -> np.ndarray:
        """Exclusive prefix sum of ``ngk`` — the per-k offset into the
        flat ``wfns/coeffs`` / ``wfns/gvecs`` G axis.

        Public for the two-component reference check, which reads bounded
        raw coefficient slabs without invoking a full-BZ loader path.
        """
        return self._kpt_starts

    def _run_density_symmetry_check(self) -> None:
        """Check the two-component DFT reference before TRS unfolding."""
        from symmetry_maps import cached_density_symmetry_check
        if (self._mesh is not None
                and int(jax.process_count()) > 1
                and int(getattr(self, "nspinor", 1) or 1) == 2
                and self._gvecs_raw_override is None):
            # Populate _gvecs_raw collectively from rank 0 before the 2c TRS
            # stamp/check runs so non-0 ranks never open h5py on WFN.h5 and
            # rank-partitioned evidence checks never issue mismatched collectives.
            self._gvecs_raw_override = self._broadcast_gvecs_all_rank0()
        report = cached_density_symmetry_check(self)
        self.trs_reference = report
        self.density_symmetry = report
        self.trs_holds = bool(report.trs_holds)

    # ------------------------------------------------------------------
    def release_read_staging(self) -> None:
        """Close the collective SlabIO read handle, freeing its host staging.

        The ψ(G) k-chunk UNION reads stage through the file context's
        writer-thread buffer (``ctx->pinned_buf``, ``src/ffi/cpp/phdf5/
        read_ffi.cc``), which stays at the largest read until the context
        closes: after the parent ψ(G) read that is ~ψ(G)/P per rank.  The
        context's own retirement (3175fbbb) covers only the synchronous
        ``read_buf``, so this close is still the owner of the union
        staging.  The next read reopens the handle lazily.  COLLECTIVE: every
        process calls it at the same point.  A no-op when no handle is open.
        """
        handle, self._slab_io = self._slab_io, None
        contig, self._contig_handle = self._contig_handle, None
        self._contig_probed = False
        first_err: BaseException | None = None
        try:
            self._shutdown_contig_io_pool(wait=True)
        except BaseException as exc:
            first_err = exc
        for h in (handle, contig):
            if h is not None:
                try:
                    h.close()
                except BaseException as exc:
                    if first_err is None:
                        first_err = exc
        if first_err is not None:
            raise first_err

    @staticmethod
    def sync_read_staging() -> None:
        """Finish posted native I/O before a direct host metadata read.

        This opens no file or communicator. Looking up the already-loaded
        public transport leaves standalone eager/header callers independent
        of the native backend and its initialization.
        """
        transport = sys.modules.get('file_io.slab_io')
        if transport is not None:
            transport.quiesce_pending_io()

    def close(self) -> None:
        """Release both handles and caches, propagating the first cleanup failure.

        Detach before closing so destructor cleanup cannot repeat a failed
        collective close.  Still close the SlabIO handle if h5py close fails.
        """
        error = None
        self._closed = True
        try:
            from common.collectives import exception_since
            if exception_since(getattr(self, "_exception_at_open", None)) is None:
                self.sync_read_staging()      # else: a posted collective read may never end
        except BaseException as exc:
            error = exc
        file_handle = getattr(self, "_file_handle", None)
        self._file_handle = None
        self._gvecs_raw_override = None
        self._coeffs_ds = None
        slab_io = getattr(self, "_slab_io", None)
        self._slab_io = None
        contig = getattr(self, "_contig_handle", None)
        self._contig_handle = None
        self._contig_probed = False
        try:
            self._shutdown_contig_io_pool(wait=True)
        except BaseException as exc:
            if error is None:
                error = exc
        for handle in (file_handle, slab_io, contig):
            if handle is not None:
                try:
                    handle.close()
                except BaseException as exc:
                    if error is None:
                        error = exc
        self._parent_unfold_g_cache = None
        self._parent_g_host_cache = None
        if getattr(self, "_gvecs_cache", None) is not None:
            self._gvecs_cache.clear()
        if getattr(self, "_ngk_valid_cache", None) is not None:
            self._ngk_valid_cache.clear()
        if getattr(self, "_gvecs_dev_cache", None) is not None:
            self._gvecs_dev_cache.clear()
        self._phdf5_static_dev = None
        if error is not None:
            raise error

    def __enter__(self) -> "WfnLoader":
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def __del__(self) -> None:
        # NEVER invoke collective ``_slab_io.close()`` inside GC finalization:
        # ranks garbage-collect asynchronously, so a collective MPI-IO close in
        # ``__del__`` can deadlock MPI_COMM_WORLD.  Close only the rank-local
        # h5py handle and warn if a collective SlabIO handle was leaked.
        try:
            self._closed = True
            slab_io = getattr(self, "_slab_io", None)
            self._slab_io = None
            if slab_io is not None:
                warnings.warn(
                    f"WfnLoader({getattr(self, '_path', '?')!r}) was garbage-collected "
                    "with an open collective SlabIO handle; call .close() or use "
                    "'with WfnLoader(...)' explicitly.",
                    ResourceWarning,
                    stacklevel=2,
                )
            self._close_local_file()
        except BaseException as exc:
            try:
                print(f"WfnLoader destructor cleanup failed: "
                      f"{type(exc).__name__}: {exc}", file=sys.stderr)
            except BaseException:
                pass

    # ------------------------------------------------------------------
    # Backend selection
    # ------------------------------------------------------------------
    _BACKEND_ANNOUNCED: set = set()

    def _announce_backend(self, backend: str) -> None:
        """Debug-print the auto-picked backend once per (backend, world).

        Rank-0 only, once per distinct decision — so a driver that opens
        several loaders does not spam, but a run whose read path changed
        because an ``.so`` appeared on ``LD_LIBRARY_PATH`` says so.
        """
        from runtime import debug_print_enabled
        if not debug_print_enabled():
            return
        try:
            world = int(jax.process_count())
            if int(jax.process_index()) != 0:
                return
        except Exception:
            world = 1
        key = (backend, world)
        if key in WfnLoader._BACKEND_ANNOUNCED:
            return
        WfnLoader._BACKEND_ANNOUNCED.add(key)
        why = {
            "eager": "single-process or mesh-less: host h5py read per rank",
            "phdf5": "collective MPI-IO read through the phdf5 FFI .so",
        }.get(backend, "")
        _LOG.debug(f"  [WfnLoader] read backend = {backend} "
                   f"(auto, {world} process{'es' if world != 1 else ''}) — {why}")

    def _auto_pick_backend(self) -> str:
        """Pick the lightest backend that works.

        Rules:
          * ``LORRAX_WFN_BACKEND`` env set → honour it verbatim (escape
            hatch for A/B testing / forcing eager).
          * Mesh missing → eager (single-device / laptop / pytest).
          * Single-process JAX → eager (no benefit from a collective /
            union read).
          * Multi-process JAX + mesh + its platform's FFI .so exposes the
            phdf5 read handlers → phdf5. A CPU mesh probes only the host
            leg, so selecting an I/O backend cannot load CUDA libraries.
            The parallel-HDF5 read core is shared; FFI lowering and the
            file lifecycle follow the mesh platform, including its device
            staging or host memcpy.
          * Multi-process JAX + mesh, no phdf5-capable FFI .so for its
            platform → **REFUSE**, quoting ``probe_target``'s three-way
            reason.  No demotion to the retired ``phdf5_host``
            tier (``docs/services/wfn_loader.md``); an operator who wants
            the host read asks by name, ``LORRAX_WFN_BACKEND=eager``,
            which is checked above and never reaches the probe.
        """
        import os
        # A mesh-less loader can only run eager — there is no device mesh
        # to express a sharded read against.  This dominates the env
        # override: forcing a sharded backend onto a metadata-only,
        # mesh-less loader (htransform builds one before its mesh exists)
        # must not raise.
        if self._mesh is None:
            return "eager"
        forced = os.environ.get("LORRAX_WFN_BACKEND", "").strip().lower()
        if forced == "eager":
            return "eager"
        if forced == "phdf5":
            return forced           # mesh present (checked above) → viable
        if forced == "phdf5_host":
            # A deleted spelling must not resolve to something else: an
            # operator who exported this asked for a specific read path,
            # and silently giving them the FFI one (or eager) is how an
            # A/B measures the wrong arm.
            raise ValueError(
                "LORRAX_WFN_BACKEND=phdf5_host names a backend deleted on "
                "2026-08-06 (it was the eager backend's own POSIX h5py "
                "transport with a different unfold kernel, auto-selected "
                "by a missing FFI .so).  Set 'eager' for the host read or "
                "'phdf5' for the collective FFI read, or unset it.")
        try:
            if int(jax.process_count()) <= 1:
                return "eager"
        except Exception:
            return "eager"
        # Probe the leg that SlabIO will actually execute on this mesh.
        # Probing every accelerator first dlopens CUDA on CPU ranks solely
        # to choose a backend (219 MiB/rank in the MoS2 BSE profile).
        from file_io.slab_io import probe_read_availability
        from lxkit import LEGS, accelerator_legs, mesh_ffi_platform
        platform = mesh_ffi_platform(self._mesh)
        # Keep the compatibility probe order for a vendor without a known leg.
        platforms = ([platform] if platform in LEGS else
                     [leg.key for leg in accelerator_legs()] + [LEGS["cpu"].key])
        reasons = []
        for _plat in platforms:
            usable, why = probe_read_availability(_plat)
            if usable:
                return "phdf5"
            reasons.append(f"  {_plat}: {why}")
        raise RuntimeError(
            "WfnLoader: no FFI library can serve the collective WFN read "
            f"(jax.process_count()={int(jax.process_count())}, mesh "
            f"{tuple(self._mesh.devices.shape)}), and there is no second "
            "transport to demote to — the h5py 'phdf5_host' tier was "
            "deleted 2026-08-06 (why: docs/services/wfn_loader.md, "
            "Backends; decisions.md 2026-08-01).\n"
            + "\n".join(reasons)
            + "\nRepair the library named above, or set "
              "LORRAX_WFN_BACKEND=eager to take the per-rank host read "
              "deliberately (it is byte-identical, and at P>1 it still "
              "reads only this rank's band block).")

    def adopt_mesh(self, mesh) -> str:
        """Late-bind the device mesh and re-run the auto backend pick.

        For the driver whose mesh cannot exist at construction time:
        kmeans sizes its mesh from the FFT grid THIS file declares (and
        from the charge density read against it), so the loader is
        necessarily built mesh-less and, at P>1, lands on the per-rank
        eager read even though every ψ load it will do is mesh-wide
        (scorecard BD.2).  Calling this right after ``dist.build_mesh``
        gives it the same collective phdf5 route htransform picks.

        Deliberately narrow: only a loader constructed with
        ``backend="auto"`` that resolved to ``eager`` adopts — an explicit
        ``backend=`` request (A/B forcing) is never overridden and a loader
        already on a sharded backend keeps its mesh.  A single-process run
        adopts the mesh too, so it holds the same loader state as a driver
        that constructed with ``mesh=`` (gwjax, htransform): the one-k
        parent-stream entry points (``full_k_box_index_one_dev``,
        ``unfold_parent_to_full_k``) need it at every P, and the re-pick
        still resolves ``eager`` there.  The switch is safe mid-life
        because the phdf5 collective context is created lazily on the
        first ``load`` and the eager state kept so far (the ``coeffs``
        dataset HANDLE — no data) remains valid for
        ``load_process_local``.  Returns the backend now in force.

        MAY RAISE since 2026-08-06: it re-runs :meth:`_auto_pick_backend`,
        which refuses at P>1 rather than demoting, and startup — this is
        called right after ``dist.build_mesh`` — is the intended place for
        that (``docs/services/wfn_loader.md``).
        """
        if mesh is None or self._mesh is not None:
            return self.backend
        if not self._backend_was_auto or self.backend != "eager":
            return self.backend
        self._mesh = mesh
        self._shutdown_contig_io_pool(wait=True)
        contig, self._contig_handle = self._contig_handle, None
        self._contig_probed = False
        if contig is not None:
            contig.close()
        backend = self._auto_pick_backend()
        if backend != self.backend:
            self._announce_backend(backend)
            self.backend = backend
        return self.backend

    # ------------------------------------------------------------------
    # k-set resolution
    # ------------------------------------------------------------------
    def symmetry(self):
        """The loader's ``SymMaps``, built on first use and cached.

        Public accessor (DESIGN DECISION 3).  Idempotent: every call after
        the first returns the SAME object, which is what the two external
        consumers (``common/wfn_transforms.py``, ``common/psi_G_store.py``)
        rely on — they hand it straight to kernels keyed on its identity.
        """
        from symmetry_maps import SymMaps
        if self._sym is None:
            self.resolve_qe_symmetry()
            self._sym = SymMaps(self._sym_wfn_stub())
        return self._sym

    def resolve_qe_symmetry(self):
        """The authenticated QE operation typing (``QESymmetryBinding``), or None; resolved once.

        A ``WFN_qp.h5`` is also discovered from its stamped source WFN
        (``qp_wfn_source``), so it gets the schema, and the TRS verdict, its
        source got wherever it sits.
        """
        if not self._qe_symmetry_checked:
            from symmetry_maps import resolve_qe_symmetry_binding
            source = getattr(self, "_qp_wfn_source", None)
            if source is None:
                self.sync_read_staging()
                source = self._file.attrs.get("qp_wfn_source", "")
                source = source.decode() if isinstance(source, bytes) else str(source)
            self.qe_symmetry_binding, self.qe_symmetry_diagnostic = (
                resolve_qe_symmetry_binding(
                    self, wfn_path=(self._path, *((source,) if source else ())),
                    schema=self._qe_schema_request))
            self._qe_symmetry_checked = True
        return self.qe_symmetry_binding

    @property
    def spinorbit(self) -> bool | None:
        """QE ``<spinorbit>`` from the authenticated schema; None if none binds."""
        binding = self.resolve_qe_symmetry()
        return None if binding is None else binding.spinorbit

    def resolve_hybrid_metadata(self, *, warn: bool = True):
        """Resolve and cache hybrid starting-point provenance (``WFN.h5`` + authenticated QE XML)."""
        if self._resolved_hybrid_metadata is None:
            from file_io.hybrid_metadata import resolve_hybrid_metadata
            binding = self.resolve_qe_symmetry()
            xml_path = None if binding is None else getattr(binding, "schema_path", None)
            self._resolved_hybrid_metadata = resolve_hybrid_metadata(
                wfn_path=self._path,
                xml_path=xml_path,
                wfn_attrs=self._hybrid_wfn_attrs,
                mesh=self._mesh,
                warn=warn,
            )
        return self._resolved_hybrid_metadata

    @property
    def hybrid_metadata(self):
        """Cached :class:`file_io.hybrid_metadata.ResolvedHybridMetadata` for this WFN."""
        return self.resolve_hybrid_metadata()

    #: Compat alias.  Internal call sites and the sibling wave-1 branches
    #: still spell ``_ensure_sym``; one line keeps them working.
    _ensure_sym = symmetry

    def _sym_wfn_stub(self):
        """Minimal namespace SymMaps's __init__ reads; lets us construct
        SymMaps without holding a circular ref to the loader."""
        return types.SimpleNamespace(
            ntran=int(self.ntran),
            sym_matrices=self.sym_matrices,
            translations=self.translations,
            kpoints=self.kpoints,
            kgrid=self.kgrid,
            shift=self.shift,
            nkpts=int(self.nkpts),
            nspinor=int(self.nspinor),
            bvec=self.bvec,
            avec=self.avec,
            atom_types=self.atom_types,
            atom_positions=self.atom_positions,
            atom_crys=np.einsum(
                "ij,kj->ki",
                np.linalg.inv(self.avec).T, self.atom_positions),
            fft_grid=self.fft_grid,
            # CHECKED (not inferred) time-reversal verdict — see
            # ``_run_density_symmetry_check``.  ``SymMaps`` refuses to
            # select time-reversal rows when this is False, whatever the
            # ``ntran``/k-weight flags imply.
            trs_holds=self._required_trs_verdict(),
            # Authenticated QE operation typing, or an explicit explanation
            # that SymMaps must announce before using the WFN-only fallback.
            qe_symmetry_binding=self.qe_symmetry_binding,
            qe_symmetry_diagnostic=self.qe_symmetry_diagnostic,
        )

    def _required_trs_verdict(self) -> bool:
        """Return the automatic loader verdict, refusing an absent result."""
        verdict = getattr(self, "trs_holds", None)
        if not isinstance(verdict, (bool, np.bool_)):
            raise ValueError(
                "GATE wfn_loader_needs_trs_verdict: WfnLoader has no "
                "completed time-reversal verdict. The occupied-density "
                "check is automatic and cannot be replaced by a permissive "
                "default; reconstruct the loader and inspect trs_reference.")
        return bool(verdict)

    def _resolve_k(self, k: KSpec) -> tuple[np.ndarray, bool]:
        """Resolve a k-spec to (k_idxs, unfold).

        - ``'ibz'``: raw IBZ — returns np.arange(nkpts), unfold=False.
        - ``'full_bz'``: full-BZ unfold — returns np.arange(sym.nk_tot),
          unfold=True.
        - explicit list: interpreted as **full-BZ indices**, unfold=True.
        """
        if isinstance(k, IBZRows):
            return np.asarray(k.rows, dtype=np.int32), False
        if isinstance(k, str):
            if k == "ibz":
                return np.arange(self.nkpts, dtype=np.int32), False
            if k == "full_bz":
                sym = self._ensure_sym()
                return np.arange(int(sym.nk_tot), dtype=np.int32), True
            raise ValueError(f"unknown k-spec {k!r}")
        return np.asarray(k, dtype=np.int32), True

    def _k_cache_key(self, k: KSpec) -> tuple:
        if isinstance(k, IBZRows):
            return ("ibz_rows", tuple(int(v) for v in k.rows))
        if isinstance(k, str):
            return (k,)
        return ("list", tuple(int(v) for v in k))

    def full_k_parent_groups(
        self,
        full_k: Sequence[int] | None = None,
    ) -> tuple[tuple[int, np.ndarray], ...]:
        """Group ordered full-BZ rows by their raw WFN parent.

        This is the loader-side star-order primitive for streaming consumers.
        A caller receives ``(parent, children)`` pairs, loads the raw
        ``parent`` row once, and realizes the listed full-BZ ``children`` in
        their requested order.  The caller never reads or re-groups
        ``SymMaps.irr_idx_k`` itself.

        Parent groups follow first occurrence in ``full_k``; rows within a
        group retain their input order.  The default is the canonical complete
        full-BZ row order.  Duplicate requested rows refuse because inserting
        the same logical full-k output twice would make the streaming schedule
        ambiguous.
        """
        sym = self._ensure_sym()
        nk_full = int(sym.nk_tot)
        if full_k is None:
            requested = np.arange(nk_full, dtype=np.int32)
        else:
            raw = np.asarray(full_k)
            if raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer):
                raise ValueError(
                    "WfnLoader.full_k_parent_groups: full_k must be a "
                    f"one-dimensional integer sequence; got {raw!r}.")
            if np.any(raw < 0) or np.any(raw >= nk_full):
                raise ValueError(
                    "WfnLoader.full_k_parent_groups: full-k row outside "
                    f"[0,{nk_full}); got {raw.tolist()}.")
            requested = raw.astype(np.int32, copy=False)
        if np.any(requested < 0) or np.any(requested >= nk_full):
            raise ValueError(
                "WfnLoader.full_k_parent_groups: full-k row outside "
                f"[0,{nk_full}); got {requested.tolist()}.")
        parent_for_full = np.asarray(sym.irr_idx_k, dtype=np.int32)
        if parent_for_full.shape != (nk_full,):
            raise ValueError(
                "WfnLoader.full_k_parent_groups: SymMaps parent table has "
                f"shape {parent_for_full.shape}, want {(nk_full,)}.")
        requested_parents = parent_for_full[requested]
        if (np.any(requested_parents < 0)
                or np.any(requested_parents >= int(self.nkpts))):
            raise ValueError(
                "WfnLoader.full_k_parent_groups: SymMaps parent row outside "
                f"the raw WFN k axis [0,{int(self.nkpts)}); got "
                f"{requested_parents.tolist()}.")

        # Python dict insertion order gives the required stable order in one
        # pass: first parent occurrence orders groups, and append order keeps
        # each parent's requested children ordered.  Do not boolean-scan the
        # complete k axis once per parent; that turns a star schedule into
        # O(n_parent * nk_full) host work on dense production grids.
        grouped: dict[int, list[int]] = {}
        seen_children: set[int] = set()
        for child_value, parent_value in zip(requested, requested_parents):
            child = int(child_value)
            if child in seen_children:
                raise ValueError(
                    "WfnLoader.full_k_parent_groups: duplicate full-k rows "
                    "are not a valid streaming schedule; got "
                    f"{requested.tolist()}.")
            seen_children.add(child)
            grouped.setdefault(int(parent_value), []).append(child)
        return tuple(
            (parent, np.asarray(children, dtype=np.int32))
            for parent, children in grouped.items()
        )

    def unfold_parent_to_full_k(
        self,
        parent_psi: jax.Array,
        *,
        parent: int,
        full_k: int,
        bispinor: bool = False,
        bispinor_lift: str | None = None,
    ) -> jax.Array:
        """Realize one full-BZ child from one already-loaded raw parent.

        ``parent_psi`` must be the one-row, raw 1c/2c G-flat payload returned
        by ``load(..., k=IBZRows((parent,)))`` with the canonical band-sharded
        layout.  Rotation, nonsymmorphic phase, antiunitary conjugation and
        spinor action come from the loader's cached typed ``SymMaps`` tables.
        The optional four-component lift is deliberately applied *after* this
        two-component unfold, exactly as in :meth:`load`; it therefore retains
        the existing ``sigma.(k+G)`` small-component convention instead of
        inventing a block-diagonal 4c symmetry action.

        The method validates that ``full_k`` really belongs to ``parent``.
        It returns a one-k carrier with the same band/G sharding, so callers
        can keep a strict one-k transform workspace while reusing the parent
        read for every child in its star.
        """
        if self._mesh is None:
            raise ValueError(
                "WfnLoader.unfold_parent_to_full_k requires the loader's "
                "mesh; construct with mesh= or call adopt_mesh first.")
        if bispinor and int(self.nspinor) != 2:
            raise ValueError(
                "WfnLoader.unfold_parent_to_full_k(bispinor=True) "
                "requires a 2-spinor WFN; file has nspinor="
                f"{int(self.nspinor)}.")
        _check_bispinor_lift(bispinor, bispinor_lift)
        parent = int(parent)
        full_k = int(full_k)
        sym = self._ensure_sym()
        nk_full = int(sym.nk_tot)
        if parent < 0 or parent >= int(self.nkpts):
            raise ValueError(
                "WfnLoader.unfold_parent_to_full_k: parent outside the raw "
                f"WFN k axis [0,{int(self.nkpts)}); got {parent}.")
        if full_k < 0 or full_k >= nk_full:
            raise ValueError(
                "WfnLoader.unfold_parent_to_full_k: full_k outside "
                f"[0,{nk_full}); got {full_k}.")
        expected_parent = int(np.asarray(
            sym.irr_idx_k, dtype=np.int32)[full_k])
        if expected_parent != parent:
            raise ValueError(
                "WfnLoader.unfold_parent_to_full_k: requested child does not "
                f"belong to the supplied parent: full_k={full_k} maps to "
                f"parent {expected_parent}, got parent={parent}.")

        shape = tuple(int(v) for v in parent_psi.shape)
        expected_tail = (int(self.nspinor), int(self.ngkmax))
        if (len(shape) != 4 or shape[0] != 1
                or shape[2:] != expected_tail):
            raise ValueError(
                "WfnLoader.unfold_parent_to_full_k: parent_psi must be "
                "(1, nb, nspinor, ngkmax) in the raw WFN representation; "
                f"got {shape}, want tail {expected_tail}.")
        sharding = getattr(parent_psi, "sharding", None)
        expected_spec = P(None, ("x", "y"), None, None)
        if (not isinstance(sharding, NamedSharding)
                or sharding.mesh != self._mesh
                or sharding.spec != expected_spec):
            raise ValueError(
                "WfnLoader.unfold_parent_to_full_k requires the canonical "
                f"band-sharded parent layout {expected_spec}; got "
                f"{sharding!r}.")

        static = self._ensure_phdf5_static()
        sym_row = int(np.asarray(sym.sym_idx_k, dtype=np.int32)[full_k])
        _, translation_host, _ = sym.operation_rows(sym_row)
        with_phase = bool(np.any(
            np.abs(np.asarray(translation_host, dtype=np.float64)) > 1e-12))
        g_parent = None
        if with_phase or bispinor:
            g_parent = self._parent_g_row_device(parent)
        if with_phase:
            # Keep exp() in its own ngk-vector executable. Otherwise XLA may
            # fuse it into the band/spin multiply and recompute it per
            # coefficient. The returned row is consumed immediately and is
            # never cached across children.
            phase_child = _parent_phase_kernel(self._mesh)(
                static["reciprocal_per_full"][full_k],
                static["translation_per_full"][full_k],
                g_parent,
            )
            child = _parent_to_full_k_unfold_kernel(
                self._mesh, True)(
                    parent_psi,
                    static["U_per_full"][full_k],
                    phase_child,
                    static["tr_mask_per_full"][full_k],
                )
        else:
            child = _parent_to_full_k_unfold_kernel(
                self._mesh, False)(
                    parent_psi,
                    static["U_per_full"][full_k],
                    static["tr_mask_per_full"][full_k],
                )
        if bispinor:
            child = _parent_bispinor_lift_kernel(
                self._mesh, str(bispinor_lift).strip().lower())(
                    child,
                    g_parent,
                    static["reciprocal_per_full"][full_k],
                    static["umklapp_per_full"][full_k],
                    static["kvec_per_full"][full_k],
                    static["bvec_cart_bohr"],
                )
        return child

    def little_group_rows(self, parent: int) -> np.ndarray:
        """The permitted operation rows that map raw parent ``parent`` onto itself.

        ``SymMaps.active_symmetry_rows`` whose k action takes the parent's k to
        itself modulo a reciprocal lattice vector, unitary and antiunitary
        rows alike (the identity row included).
        """
        sym = self._ensure_sym()
        k = np.asarray(self.kpoints[int(parent)], dtype=np.float64)
        rows = np.asarray(sym.active_symmetry_rows, dtype=np.int32)
        image = np.einsum("rij,j->ri", np.asarray(sym.sym_mats_k)[rows], k)
        delta = image - k[None, :]
        return rows[np.all(np.abs(delta - np.rint(delta)) < 1e-6, axis=1)]

    def unfold_parent_by_row(self, parent_psi: jax.Array, *, parent: int, row: int):
        """``R ψ`` of one raw parent under one row of its little group, and that row's G list.

        The same typed action as :meth:`unfold_parent_to_full_k` (rotation,
        nonsymmorphic phase, antiunitary conjugation, spinor action), for an
        operation row ``row`` of :meth:`little_group_rows` instead of the
        full-k row's stored operation.  Returns ``(child, gvecs)``: the
        one-k carrier in the parent's G slot order, and the ``(ngk, 3)``
        Miller indices each slot carries after the action (the parent's
        sphere, permuted).
        """
        from symmetry_maps import unfold_reciprocal_carriers
        if self._mesh is None:
            raise ValueError("WfnLoader.unfold_parent_by_row requires the loader's mesh.")
        parent, row = int(parent), int(row)
        if row not in set(int(r) for r in self.little_group_rows(parent)):
            raise ValueError(
                f"WfnLoader.unfold_parent_by_row: row {row} is not a permitted "
                f"operation that maps parent {parent} onto itself.")
        sym = self._ensure_sym()
        reciprocal_rows, translation, antiunitary = sym.operation_rows(np.asarray([row]))
        reciprocal = np.asarray(reciprocal_rows[0], dtype=np.int32)
        # The image lands on the parent's own stored representative: the
        # umklapp is taken against the parent's k, not its full-grid row, so
        # the image carries the parent's G sphere.
        k = np.asarray(self.kpoints[parent], dtype=np.float64)
        shift = k - reciprocal @ k
        umklapp = np.rint(shift).astype(np.int32)
        if not np.allclose(shift, umklapp, atol=1e-6):
            raise ValueError(
                f"WfnLoader.unfold_parent_by_row: row {row} does not map parent "
                f"{parent} onto itself (k - R k = {shift.tolist()}).")
        U = np.asarray(sym.spinor_action(np.asarray([row]), nspinor=int(self.nspinor))[0])
        rep = lambda a, spec: device_put_process_local(np.asarray(a), NamedSharding(self._mesh, spec))
        tr = rep(np.asarray(bool(antiunitary[0])), P())
        U_dev = rep(U, P(None, None))
        if np.any(np.abs(np.asarray(translation[0], dtype=np.float64)) > 1e-12):
            phase = _parent_phase_kernel(self._mesh)(
                rep(np.asarray(reciprocal_rows[0]), P(None, None)),
                rep(np.asarray(translation[0]), P(None)),
                self._parent_g_row_device(parent))
            child = _parent_to_full_k_unfold_kernel(self._mesh, True)(parent_psi, U_dev, phase, tr)
        else:
            child = _parent_to_full_k_unfold_kernel(self._mesh, False)(parent_psi, U_dev, tr)
        ngk = int(self.ngk[parent])
        g = self._host_parent_g_row(parent)[:ngk]
        return child, np.asarray(unfold_reciprocal_carriers(reciprocal, g, umklapp), dtype=np.int64)

    # ------------------------------------------------------------------
    # G-vector and ngk_valid accessors
    # ------------------------------------------------------------------
    def kvecs(self, *, k: KSpec = "full_bz") -> np.ndarray:
        """Return the fractional k representatives paired with ``gvecs``.

        This is the coordinate half of the loader's G-flat gauge contract.
        For raw IBZ rows it returns the WFN file's own ``kpoints``; for a
        full-BZ request it returns ``SymMaps.unfolded_kpts`` in the exact
        requested row order. Consumers that form ``k+G`` or apply a Bloch
        phase must take both tables from this loader: rebuilding k from an
        integer grid can choose a different reciprocal-lattice image without
        applying the compensating shift to G.
        """
        k_idxs, unfold = self._resolve_k(k)
        if unfold:
            table = np.asarray(
                self._ensure_sym().unfolded_kpts, dtype=np.float64)
        else:
            table = np.asarray(self.kpoints, dtype=np.float64)
        out = np.asarray(table[np.asarray(k_idxs, dtype=np.int32)],
                         dtype=np.float64)
        if out.shape != (len(k_idxs), 3) or not np.all(np.isfinite(out)):
            raise ValueError(
                "WfnLoader.kvecs: resolved k table must be finite with shape "
                f"({len(k_idxs)}, 3); got {out.shape}.")
        return np.ascontiguousarray(out)

    def gvecs(self, *, k: KSpec = "full_bz", cache: bool = True) -> np.ndarray:
        """Return ``(n_k, ngkmax, 3)`` int32 — G-vector list per k, padded
        beyond logical ``ngk`` with the FFT-box **pad sentinel**.

        The pad rows are ``common.gvec_fft_box.fft_box_pad_sentinel(
        self.fft_grid)`` — the Nyquist-corner Miller index — NOT zeros.
        Zeros are the Miller index of Γ, a physical component of every
        G-sphere, so a consumer that dropped the ``ngk_valid`` mask used
        to add ``ngkmax − ngk`` extra copies of ψ(Γ) without any symptom.
        The sentinel is a cell no physical G occupies (enforced by
        :func:`~common.gvec_fft_box.pad_gvecs_to_sentinel`, which refuses
        the table otherwise), so the same mistake is now *detectable* —
        see ``gw.kin_ion_io.get_kin_ion_k``'s refusal.

        This is the SAME padded representation ``zeta_q.h5`` stores in
        ``isdf_header/gvec_components``, built by the same routine; the
        two on-disk layouts (ragged ψ, ngkmax-rectangular ζ) differ only
        in how they are read, not in what they become.

        Cached per k-set by default. ``cache=False`` bypasses cache lookup
        and insertion for bounded requests whose tables should die with
        their consumer.
        """
        from common.gvec_fft_box import pad_gvecs_to_sentinel
        key = self._k_cache_key(k)
        if cache and key in self._gvecs_cache:
            return self._gvecs_cache[key]

        k_idxs, unfold = self._resolve_k(k)
        sym = self._ensure_sym() if unfold else None

        # On P > 1 with >1 unique IBZ k-point, fetch the full IBZ G-table ONCE via
        # _broadcast_gvecs_all_rank0() instead of up to N_k serial HDF5 open/close +
        # rank-0 KV broadcasts inside get_gvec_nk().
        _temp_gvecs_override = False
        if (
            self._gvecs_raw_override is None
            and self._mesh is not None
            and int(jax.process_count()) > 1
        ):
            if not unfold:
                ibz_needed = k_idxs
            else:
                ibz_needed = np.asarray(sym.irr_idx_k, dtype=np.int32)[k_idxs]
            if int(np.unique(ibz_needed).size) > 1:
                self.sync_read_staging()
                self._gvecs_raw_override = self._broadcast_gvecs_all_rank0()
                _temp_gvecs_override = not bool(cache)

        try:
            if not unfold:
                rows = []
                for ik in k_idxs:
                    rows.append(self.get_gvec_nk(int(ik)))
            else:
                from symmetry_maps import unfold_reciprocal_carriers

                rows = []
                for nk in k_idxs:
                    # Inlines the former ``sym.get_gvecs_kfull`` body — see
                    # the unfold derivation in ``test_wfn_loader_eager.py``
                    # ``test_gvecs_full_bz_matches_legacy``.  Each full-BZ k
                    # rotates its IBZ-source G-list by ``sym_krep`` and
                    # subtracts the BGW umklapp ``kg0``.
                    nk_int = int(nk)
                    sym_idx = int(sym.sym_idx_k[nk_int])
                    kbar = int(sym.irr_idx_k[nk_int])
                    sym_krep, _, _ = sym.operation_rows(sym_idx)
                    sym_krep = np.asarray(sym_krep, dtype=np.int32)
                    k_gvecs = self.get_gvec_nk(kbar)
                    Gkk = sym.get_umklapp_vector(
                        self, nk_int, sym_idx, kbar, sym_krep)
                    rows.append(unfold_reciprocal_carriers(
                        sym_krep, k_gvecs, Gkk))
        finally:
            if _temp_gvecs_override:
                self._gvecs_raw_override = None
                self._parent_g_host_cache = None

        # ``ngkmax=self.ngkmax`` (the FILE's max), not max(len(rows)):
        # an explicit k-subset may not contain the widest k, but every
        # ψ buffer in this loader is cut to the file's ngkmax.
        out, _ = pad_gvecs_to_sentinel(
            rows, tuple(int(s) for s in self.fft_grid),
            ngkmax=int(self.ngkmax))
        if cache:
            self._gvecs_cache[key] = out
        return out

    def ngk_valid(self, *, k: KSpec = "full_bz", cache: bool = True) -> np.ndarray:
        """Per-k logical ngk (without pad).  Host numpy int32."""
        key = self._k_cache_key(k)
        if cache and key in self._ngk_valid_cache:
            return self._ngk_valid_cache[key]
        k_idxs, unfold = self._resolve_k(k)
        if not unfold:
            out = np.asarray(self.ngk[k_idxs], dtype=np.int32)
        else:
            sym = self._ensure_sym()
            ibz_per_full = np.asarray(sym.irr_idx_k, dtype=np.int32)
            out = np.asarray(self.ngk[ibz_per_full[k_idxs]], dtype=np.int32)
        if cache:
            self._ngk_valid_cache[key] = out
        return out

    def get_gvec_nk(self, ik: int) -> np.ndarray:
        """The (ngk[ik], 3) IBZ G-list for one k, read from the raw slab.

        A single parent row is cached on the host. Native I/O is drained
        before a cache miss reads the file-backed dataset; repeated band
        tiles for that parent perform no further G-vector reads.
        """
        ik = int(ik)
        if not 0 <= ik < int(self.nkpts):
            raise ValueError(f'raw WFN G-vector row {ik} outside [0,{self.nkpts})')
        cached = self._parent_g_host_cache
        if cached is not None and cached[0] == ik:
            return cached[1]
        self._parent_g_host_cache = None
        del cached
        self.sync_read_staging()
        start = int(self._kpt_starts[ik])
        end = start + int(self.ngk[ik])
        if self._gvecs_raw_override is not None:
            row = self._gvecs_raw_override[start:end]
        elif self._mesh is not None and int(jax.process_count()) > 1:
            row = self._read_gvecs_slice_rank0(start, end)
        else:
            row = self._gvecs_raw[start:end]
        self._parent_g_host_cache = (ik, row)
        return row

    # ------------------------------------------------------------------
    # G-flat → FFT-box index (zero-sentinel gather table)
    # ------------------------------------------------------------------
    def box_index(self, *, k: KSpec = "full_bz", cache: bool = True) -> np.ndarray:
        """Return ``(n_k, ngkmax)`` int32 — the per-k sphere index.

        Entry ``[k, g]`` is the flat C-order FFT-box cell of sphere slot
        ``g``; pad slots hold the distinct out-of-box value ``n_rtot + g``.
        THE one ψ(G)↔box table
        (:func:`common.gvec_fft_box.build_sphere_box_index`): every
        transform computes box order from it, and no ``(n_k, nx, ny, nz)``
        table exists (loader tables 2026-09-23; the retired dense gather
        table cost ``n_k·n_rtot·4`` bytes, 0.80 GB at VI3 12×12).

        Cached per (k-set, ``self.fft_grid``) by default. ``cache=False``
        also bypasses the nested G-vector and valid-length caches.
        """
        cache_key = ("box_index", *self._k_cache_key(k),
                     tuple(int(s) for s in self.fft_grid))
        if cache and cache_key in self._gvecs_cache:
            return self._gvecs_cache[cache_key]

        from common.gvec_fft_box import build_sphere_box_index

        g_index = build_sphere_box_index(
            self.gvecs(k=k, cache=cache), tuple(int(s) for s in self.fft_grid),
            int(self.ngkmax), ngk_valid=self.ngk_valid(k=k, cache=cache))
        if cache:
            self._gvecs_cache[cache_key] = g_index
        return g_index

    def box_index_dev(
        self,
        *,
        k: KSpec = "full_bz",
        mesh: "Mesh | None" = None,
        sharding: "NamedSharding | PartitionSpec | None" = None,
        cache: bool = True,
    ) -> "jax.Array":
        """Return ``box_index(k=k)`` — the ``(n_k, ngkmax)`` sphere index — as
        a REPLICATED ``jax.Array`` on ``mesh``, placed once per ``(k, mesh)``.

        Fixes the sphere-idx replicated leak (agent_h §3 Finding 3):
        every fresh ``psi_G_store._populate_from_loader`` used to call
        ``jax.device_put(loader.box_index("full_bz"), ...)`` which
        allocated a NEW REPLICATED ``(nk, nx, ny, nz) int32`` buffer
        per channel (0.16 GB/rank each).  After 4 bispinor channels +
        a couple of one-off calls the leak grew to 8 buffers ≈ 1.3
        GB/rank.  Caching the ``jax.Array`` here means **every caller
        for the same (k, mesh) gets the same device buffer**; the
        XLA allocator references it once and Python GC retains it
        through the loader's lifetime.

        Parameters
        ----------
        k : KSpec
            Same as :meth:`box_index` (defaults to ``"full_bz"`` — the
            only path that's ever been observed to leak in production).
        mesh : Mesh, optional
            Device mesh to replicate over.  If absent, falls back to
            ``self._mesh`` (the loader's own mesh, set at construction).
            Raises if both are absent — there's no sensible single-device
            fallback for a sharding-aware accessor.
        sharding : NamedSharding | PartitionSpec, optional
            For callers that need a non-default replicated layout.
            Default ``None`` ⇒ ``NamedSharding(mesh, P(None, None))``
            (the only layout used in production; centralised here so
            future shape changes (e.g. 5-D ψ for bispinor) update one
            site instead of three).
        cache : bool, optional
            Default True reuses the loader-owned host/device tables.
            False bypasses lookup and insertion at every nested table
            accessor, so bounded request tables are owned by the caller.
        """
        from jax.sharding import NamedSharding, PartitionSpec as P
        mesh = mesh if mesh is not None else self._mesh
        if mesh is None:
            raise ValueError(
                "box_index_dev: pass `mesh=` or construct the WfnLoader "
                "with a mesh; cannot device_put without one.")
        # Resolve placement before cache lookup: different layouts own
        # different local index rows even when the physical table is shared.
        default_sharding = NamedSharding(mesh, P(None, None))
        if sharding is None:
            sharding = default_sharding
        elif isinstance(sharding, P):
            sharding = NamedSharding(mesh, sharding)
        # Preserve the established default key/object reuse. NamedSharding
        # includes mesh and memory kind as well as the partition spec.
        cache_key = ("box_index_dev", *self._k_cache_key(k),
                     tuple(int(s) for s in self.fft_grid), id(mesh))
        if sharding != default_sharding:
            cache_key += ("sharding", sharding)
        if cache and cache_key in self._gvecs_dev_cache:
            return self._gvecs_dev_cache[cache_key]
        # Process-local placement (``common.collectives``): every rank
        # builds the SAME index table from the same file, so each may
        # simply declare its own shard.  ``jax.device_put(numpy,
        # multi_process_named_sharding)`` would instead fire JAX's silent
        # ``multihost_utils.assert_equal`` → ``process_allgather``, which
        # for THIS table is ``P·nk·n_rtot·4`` B on every rank: 6.45 GB at
        # P=64, 14.5 GB projected at P=144 (scorecard Y.3, the larger of
        # the two "P-LINEAR loader allgathers").  It was the single
        # biggest collective in a ζ-fit at 276 centroids.
        g_idx_np = self.box_index(k=k, cache=cache)
        dev = device_put_process_local(g_idx_np, sharding)
        if cache:
            self._gvecs_dev_cache[cache_key] = dev
        return dev

    # ------------------------------------------------------------------
    # Sharding + padding
    # ------------------------------------------------------------------
    def _default_sharding(
        self,
        sharding: PartitionSpec | None,
        *,
        n_k: int,
    ) -> tuple[NamedSharding | None, int]:
        """Return ``(named_sharding, p_band)`` for the (k, nb, ns, ngk) layout.

        - If caller passed ``sharding`` explicitly, use it; ``p_band`` is
          the product of mesh axes on the band dim (for padding).
        - Else default: if mesh available and multi-device, shard band
          on ``('x','y')`` (the GW production layout); if not, replicate.
        """
        if sharding is None:
            if self._mesh is None or len(self._mesh.devices.flat) <= 1:
                return None, 1                   # replicated
            sharding = P(None, ("x", "y"), None, None)

        if self._mesh is None:
            return None, 1                       # replicated even with explicit spec
        named = NamedSharding(self._mesh, sharding)
        # Band-axis pad factor, derived from the spec by the SHARED helper.
        # ``common.mtxel_sweep`` derives its own with the same call, so the
        # sweep can consume this loader's psi without re-padding; a second
        # local copy of this arithmetic is how the two would silently drift.
        from runtime.padding import spec_divisor
        return named, spec_divisor(self._mesh, sharding, 1)

    # ------------------------------------------------------------------
    # Shared sharded-read scaffolding (used by the phdf5 path AND the
    # §5b process-local eager path — single-sourced so the "learn my
    # band block / assemble sharded" idiom is written exactly once)
    # ------------------------------------------------------------------
    def _kplan(
        self, k_idxs: np.ndarray, unfold: bool,
    ) -> tuple[np.ndarray, int, np.ndarray, int]:
        """Union-read bookkeeping for the phdf5 collective read.

        Maps the requested k-set to the ascending-sorted union of IBZ
        source k-points (each read from disk exactly once) and each
        request's position in that union — the axis along which the
        union read concatenates its output.

        Returns ``(ibz_unique_sorted, n_reads, position_in_reads, n_k)``.
        """
        if unfold:
            static = self._ensure_phdf5_static()
            ibz_per_full = np.asarray(static["ibz_per_full"])
            ibz_per_k = ibz_per_full[np.asarray(k_idxs, dtype=np.int32)]
        else:
            # k_idxs are already IBZ indices.
            ibz_per_k = np.asarray(k_idxs, dtype=np.int32)
        ibz_unique_sorted = np.unique(ibz_per_k).astype(np.int32)
        n_reads = int(ibz_unique_sorted.size)
        # ``position_in_reads[j]`` = where ibz_per_k[j] sits in the
        # ascending-sorted union.
        position_in_reads = np.searchsorted(
            ibz_unique_sorted, ibz_per_k).astype(np.int32)
        return ibz_unique_sorted, n_reads, position_in_reads, int(len(k_idxs))

    def _assemble_process_local(
        self,
        *,
        global_shape: tuple[int, ...],
        sharding: NamedSharding,
        dtype,
        sharded_axis: int,
        fill_local,
    ) -> jax.Array:
        """Learn THIS rank's block of a band-sharded global array and
        assemble it from a per-rank host build — the scaffold
        :meth:`_eager_build_process_local` runs on.

        Steps (the slab-io process-local idiom, written once):

          1. The sharding gives this rank's slab (one addressable device
             per process): its global offset and shape, with no array.
          2. Validate that ONLY ``sharded_axis`` is sharded — a stray
             non-band spec fails loud rather than silently wrong.
          3. ``fill_local(axis_offset, local_shape) -> np.ndarray``
             builds the rank's host block (caller owns zero-fill of pad
             rows / past-EOF rows).
          4. ``jax.make_array_from_single_device_arrays`` assembles the
             global array — no rank materialises the full host slab.
        """
        global_shape = tuple(int(s) for s in global_shape)
        idx_map = sharding.addressable_devices_indices_map(global_shape)
        if len(idx_map) != 1:
            raise RuntimeError(
                f"process-local load expects 1 addressable device per process; "
                f"got {len(idx_map)} for global {global_shape}.")
        target_dev = next(iter(idx_map))
        offset = tuple(0 if s.start is None else int(s.start) for s in idx_map[target_dev])
        local_shape = tuple(int(x) for x in sharding.shard_shape(global_shape))
        if any(
            ax != sharded_axis
            and (int(offset[ax]) != 0 or local_shape[ax] != global_shape[ax])
            for ax in range(len(global_shape))
        ):
            raise ValueError(
                f"process-local load supports only axis-{sharded_axis} "
                f"(band) sharding; got offset={tuple(int(o) for o in offset)} "
                f"local_shape={local_shape} for global {global_shape}.")
        local_np = fill_local(int(offset[sharded_axis]), local_shape)
        local_arr = jax.device_put(local_np, target_dev)
        return jax.make_array_from_single_device_arrays(
            global_shape, sharding, [local_arr])

    # ------------------------------------------------------------------
    # phdf5 backend — collective FFI read + on-device unfold
    # ------------------------------------------------------------------
    def _host_parent_g_row(self, parent: int) -> np.ndarray:
        """Return one zero-padded raw-parent G row for a device action."""
        parent = int(parent)
        if parent < 0 or parent >= int(self.nkpts):
            raise ValueError(
                "WfnLoader parent-G row outside the raw WFN k axis "
                f"[0,{int(self.nkpts)}); got {parent}.")
        ngk = int(self.ngk[parent])
        row = np.zeros((int(self.ngkmax), 3), dtype=np.int32)
        row[:ngk] = self.get_gvec_nk(parent)
        return row

    def _parent_g_row_device(self, parent: int) -> jax.Array:
        """Stage at most one replicated parent-G row per loader."""
        parent = int(parent)
        cached = self._parent_unfold_g_cache
        if cached is not None and cached[0] == parent:
            return cached[1]
        host_row = self._host_parent_g_row(parent)
        # Every preceding child is synchronized by the streaming consumer.
        # Drop the sole old device reference before allocating its successor
        # so a parent transition does not transiently require two huge rows.
        self._parent_unfold_g_cache = None
        del cached
        sharding = NamedSharding(self._mesh, P(None, None))
        row = device_put_process_local(
            host_row, sharding)
        self._parent_unfold_g_cache = (parent, row)
        return row

    def full_k_box_index_one_dev(self, full_k: int) -> jax.Array:
        """Build one full-zone child's FFT gather index on device.

        The general :meth:`box_index_dev` API intentionally caches a complete
        requested k set. A strict one-k parent stream must not ask it for
        ``"full_bz"``: that would retain both ``O(nk*ngkmax)`` host G vectors
        and an ``O(nk*n_r)`` replicated device index. This entry point instead
        reuses the loader's single parent-G slot and returns only
        ``(1, ngkmax)`` for the requested child.
        """
        if self._mesh is None:
            raise ValueError(
                "WfnLoader.full_k_box_index_one_dev requires the loader's "
                "mesh; construct with mesh= or call adopt_mesh first.")
        full_k = int(full_k)
        sym = self._ensure_sym()
        nk_full = int(sym.nk_tot)
        if full_k < 0 or full_k >= nk_full:
            raise ValueError(
                "WfnLoader.full_k_box_index_one_dev: full_k outside "
                f"[0,{nk_full}); got {full_k}.")
        parent = int(np.asarray(sym.irr_idx_k, dtype=np.int32)[full_k])
        static = self._ensure_phdf5_static()
        return _parent_box_index_kernel(
            self._mesh, tuple(int(v) for v in self.fft_grid),
            int(self.ngkmax))(
                self._parent_g_row_device(parent),
                static["reciprocal_per_full"][full_k],
                static["umklapp_per_full"][full_k],
                static["ngk_per_parent"][parent],
            )

    def ibz_box_index_one_dev(self, parent: int) -> jax.Array:
        """Build one raw WFN parent's FFT gather index on device.

        This is the raw-parent twin of :meth:`full_k_box_index_one_dev`.
        It reuses the same one-row G-vector slot and the same scatter kernel,
        with identity reciprocal action and zero umklapp.  It never populates
        the complete host/device IBZ index caches, so a parent-major centroid
        stream stays bounded by one FFT box.
        """
        if self._mesh is None:
            raise ValueError(
                "WfnLoader.ibz_box_index_one_dev requires the loader's "
                "mesh; construct with mesh= or call adopt_mesh first.")
        parent = int(parent)
        if parent < 0 or parent >= int(self.nkpts):
            raise ValueError(
                "WfnLoader.ibz_box_index_one_dev: parent outside the raw "
                f"WFN k axis [0,{int(self.nkpts)}); got {parent}.")
        return _parent_box_index_kernel(
            self._mesh, tuple(int(v) for v in self.fft_grid),
            int(self.ngkmax))(
                self._parent_g_row_device(parent),
                jnp.eye(3, dtype=jnp.int32),
                jnp.zeros((3,), dtype=jnp.int32),
                jnp.asarray(int(self.ngk[parent]), dtype=jnp.int32),
            )

    def _host_phase_rows_for_full_k(
        self, full_k_rows: np.ndarray,
    ) -> np.ndarray:
        """Build canonical nonsymmorphic phases for requested full-k rows.

        ``SymMaps.reciprocal_phase`` remains the physics owner.  This helper
        owns only loader padding and row selection.  It returns exactly the
        requested rows and never caches them, so one-child parent streaming
        cannot grow into a dense ``(nk_full, ngkmax)`` resident table.
        """
        raw = np.asarray(full_k_rows)
        sym = self._ensure_sym()
        nk_full = int(sym.nk_tot)
        if (raw.ndim != 1 or not np.issubdtype(raw.dtype, np.integer)
                or np.any(raw < 0) or np.any(raw >= nk_full)):
            raise ValueError(
                "WfnLoader typed-action rows must be one-dimensional full-k "
                f"indices in [0,{nk_full}); got {raw!r}.")
        rows = raw.astype(np.int32, copy=False)
        sym_rows_all = np.asarray(sym.sym_idx_k, dtype=np.int32)
        parents_all = np.asarray(sym.irr_idx_k, dtype=np.int32)
        if sym_rows_all.shape != (nk_full,) or parents_all.shape != (nk_full,):
            raise ValueError(
                "WfnLoader typed-action map shape mismatch: "
                f"sym={sym_rows_all.shape}, parent={parents_all.shape}, "
                f"want {(nk_full,)}.")
        sym_rows = sym_rows_all[rows]
        parents = parents_all[rows]
        if (np.any(parents < 0)
                or np.any(parents >= int(self.nkpts))):
            raise ValueError(
                "WfnLoader typed-action parent row outside the raw WFN k "
                f"axis [0,{int(self.nkpts)}); got {parents.tolist()}.")

        # Check translations BEFORE touching file-backed G vectors: on every
        # symmorphic crystal (or symmorphic row subset), all τ = 0 so the
        # phase is identically 1 and zero G-vector HDF5 reads or H2D transfers
        # are needed.
        _, translations, _ = sym.operation_rows(sym_rows)
        nonzero = np.flatnonzero(
            np.any(np.abs(np.asarray(translations, dtype=np.float64)) > 1e-12,
                   axis=1))
        if nonzero.size == 0:
            return None

        ngkmax = int(self.ngkmax)
        phase = np.ones((len(rows), ngkmax), dtype=np.complex128)
        # Group nonzero-translation rows by parent so the single-slot
        # _parent_g_host_cache hits for every star member of each parent.
        order = nonzero[np.argsort(parents[nonzero], kind="stable")]
        for out in order:
            sym_row = int(sym_rows[out])
            parent = int(parents[out])
            ngk_k = int(self.ngk[parent])
            g_parent = self.get_gvec_nk(parent)
            phase_valid = sym.reciprocal_phase(sym_row, g_parent)
            if phase_valid is not None:
                phase_valid = np.asarray(phase_valid, dtype=np.complex128)
                if (phase_valid.shape != (ngk_k,)
                        or not np.all(np.isfinite(phase_valid))):
                    raise ValueError(
                        "SymMaps.reciprocal_phase returned an invalid row: "
                        f"shape={phase_valid.shape}, want {(ngk_k,)}, "
                        f"finite={bool(np.all(np.isfinite(phase_valid)))}.")
                phase[int(out), :ngk_k] = phase_valid
        return np.ascontiguousarray(phase)

    def _ensure_phdf5_static(self) -> dict:
        """Lazy build of the per-full-BZ-k symmetry tables on device.

        Builds once per ``WfnLoader`` instance; subsequent ``load()`` calls
        reuse the O(nk) parent, row, TR, reciprocal, translation and spin
        tables. Bulk nonsymmorphic phase rows are request-local through
        :meth:`_host_phase_rows_for_full_k`; parent streaming generates one
        child phase inside the device action. Neither route retains
        O(nk*ngkmax) phase state.

        Touches NO FFI: these are numpy tables staged process-locally, so
        the collective handle lives in :meth:`_ensure_slab_io` instead of
        being a side effect of building them (it used to be one, gated on
        a ``self.backend`` test that made the pure table build un-callable
        without an ``.so``; ``docs/services/wfn_loader.md``).
        """
        if self._phdf5_static_dev is not None:
            return self._phdf5_static_dev

        sym = self._ensure_sym()
        nk_full = int(sym.nk_tot)
        ibz_per_full = np.asarray(sym.irr_idx_k, dtype=np.int32)[:nk_full]
        sym_idx_per_full = np.asarray(sym.sym_idx_k, dtype=np.int32)[:nk_full]
        n_tran = int(sym.sym_matrices.shape[0])
        reciprocal_per, translation_per, tr_mask = sym.operation_rows(
            sym_idx_per_full)
        U_per = sym.spinor_action(
            sym_idx_per_full, nspinor=int(self.nspinor))
        umklapp_per = np.stack([
            sym.get_umklapp_vector(
                self, full_k, int(sym_idx_per_full[full_k]),
                int(ibz_per_full[full_k]), reciprocal_per[full_k])
            for full_k in range(nk_full)
        ]).astype(np.int32, copy=False)
        ngk_per_parent = np.asarray(self.ngk, dtype=np.int32)
        kvec_per = np.asarray(sym.unfolded_kpts, dtype=np.float64)[:nk_full]
        bvec_cart_bohr = (
            float(self.blat) * np.asarray(self.bvec, dtype=np.float64))

        # Device-stage the static tables once.  Sharding choice mirrors
        # ``PhdfWfnReader._device_put_static_tables`` — all replicated
        # since they're per-full-BZ-k metadata, not per-band data.
        rep1 = NamedSharding(self._mesh, P(None))
        rep2 = NamedSharding(self._mesh, P(None, None))
        rep3 = NamedSharding(self._mesh, P(None, None, None))
        # Process-local placement, NOT ``jax.device_put(numpy, sharding)``.
        # On a multi-process mesh the latter fires JAX's silent
        # ``multihost_utils.assert_equal`` → ``process_allgather(tiled=True)``
        # per table (see ``common.collectives.device_put_process_local``).
        self._phdf5_static_dev = {
            "ibz_per_full": device_put_process_local(ibz_per_full, rep1),
            "sym_idx_per_full": device_put_process_local(
                sym_idx_per_full, rep1),
            "tr_mask_per_full": device_put_process_local(tr_mask, rep1),
            "reciprocal_per_full": device_put_process_local(
                reciprocal_per, rep3),
            "translation_per_full": device_put_process_local(
                translation_per, rep2),
            "umklapp_per_full": device_put_process_local(
                umklapp_per, rep2),
            "ngk_per_parent": device_put_process_local(
                ngk_per_parent, rep1),
            "kvec_per_full": device_put_process_local(kvec_per, rep2),
            "bvec_cart_bohr": device_put_process_local(
                bvec_cart_bohr, rep2),
            "U_per_full": device_put_process_local(U_per, rep3),
            "n_tran": n_tran,
            "nk_full": nk_full,
        }
        return self._phdf5_static_dev

    def _ensure_slab_io(self):
        """The SlabIO handle this loader reads psi through, opened once.

        Held for the loader's lifetime; :meth:`close` closes it.  SlabIO's
        constructor runs the collective open's real guards — the capability
        probe, the MPI-world check against the LIVE communicator, and the
        read-side stripe-layout announcement — which this loader used to
        hand-copy from ``_FfiBackend.__init__`` because it called
        ``ffi.io.open_file`` itself.  It no longer does; SlabIO is the
        only phdf5 opener.

        ``ffi.io`` caches one ``PhdfCtx`` per PATH, so a loader and a
        SlabIO on the same file share one collective context and one
        H5Fopen (measured on the step-0 legs: both handles printed equal).
        """
        if self._slab_io is None:
            from file_io._slab_io_ffi import prechecked_ro_open
            from file_io.slab_io import SlabIO
            with prechecked_ro_open(self._path):
                self._slab_io = SlabIO(self._path, mode="r", mesh=self._mesh)
        return self._slab_io

    def _skip_contig_for_shared_scale(self, world: int) -> bool:
        """True at world >= 256 on shared filesystems (Lustre/GPFS/NFS) to route to collective PHDF5."""
        if int(world) < 256:
            return False
        from file_io._rank_local_scratch import _SHARED_FS_TYPES, fstype_of_path
        fs = (fstype_of_path(self._path) or "").lower()
        return fs in _SHARED_FS_TYPES

    def _ensure_contig_handle(self):
        """Lazily probe & open a rank-local :class:`SlabContigHandle` for ``wfns/coeffs``.

        Uses :meth:`file_io.slab_io.SlabIO.open_contig_local` (ONE rank-0 metadata
        probe + rank-local POSIX ``os.O_RDONLY`` fd) so contiguous native-endian
        ``WFN.h5`` files completely bypass PHDF5 ``read_ffi.cc``'s ``700 MiB``
        pinned-buffer thrash and single-threaded 4D ``H5S_SELECT_OR`` reads.
        Skipped at ``world >= 256`` on shared parallel filesystems (Lustre/GPFS/NFS)
        so large-scale runs route through collective PHDF5 / ROMIO two-phase
        aggregation instead of opening 256-4,096 independent POSIX read streams.
        Returns ``None`` on chunked, compressed, filtered, non-native, or short
        datasets so callers fall back transparently to PHDF5 / eager.
        """
        if self._contig_probed:
            return self._contig_handle
        self._contig_probed = True
        if self._closed or self._mesh is None:
            return None
        world = int(self._mesh.shape["x"]) * int(self._mesh.shape["y"])
        if self._skip_contig_for_shared_scale(world):
            return None
        ngktot = (
            int(self._kpt_starts[-1]) + int(self.ngk[-1])
            if len(self.ngk) > 0 else 0
        )
        if ngktot <= 0:
            return None
        from file_io.slab_io import SlabIO
        expected_shape = (int(self.nbands), int(self.nspinor), ngktot, 2)
        self._contig_handle = SlabIO.open_contig_local(
            self._path,
            {"wfns/coeffs": (expected_shape, np.float64)},
            mode="r",
            mesh=self._mesh,
            require_committed=True,
        )
        return self._contig_handle

    def _contig_dev_band_tasks(
        self,
        *,
        global_shape: tuple[int, ...],
        sharding: NamedSharding,
        band_axis: int,
        b_lo: int,
        band_extent: int,
    ) -> tuple[tuple[object, int, int, int], ...] | None:
        """Return per-local-device ``(dev, b_rank_lo, n_real, local_nb)`` or ``None`` if non-band sharded."""
        idx_map = sharding.addressable_devices_indices_map(global_shape)
        nb_logical = max(0, int(band_extent) - int(b_lo))
        tasks: list[tuple[object, int, int, int]] = []
        for dev in self._mesh.local_devices:
            sl = idx_map[dev]
            for ax in range(len(global_shape)):
                if ax == band_axis:
                    continue
                s = sl[ax]
                s0 = 0 if s.start is None else int(s.start)
                s1 = int(global_shape[ax]) if s.stop is None else int(s.stop)
                if s0 != 0 or s1 != int(global_shape[ax]):
                    return None
            bs = sl[band_axis]
            b_off = 0 if bs.start is None else int(bs.start)
            b_end = int(global_shape[band_axis]) if bs.stop is None else int(bs.stop)
            local_nb = b_end - b_off
            real_hi = min(b_off + local_nb, nb_logical)
            n_real = max(0, real_hi - b_off)
            tasks.append((dev, int(b_lo) + b_off, n_real, local_nb))
        return tuple(tasks)

    def _contig_build(
        self,
        *,
        b_lo: int,
        b_hi: int,
        k_idxs: np.ndarray,
        unfold: bool,
        nb_padded: int,
        out_sharding: NamedSharding,
    ) -> jax.Array | None:
        """Contiguous POSIX band-slab fast path via ``SlabIO.open_contig_local``.

        Returns a sharded ``jax.Array`` bit-identical to :meth:`_phdf5_build` and
        :meth:`_eager_build`, or ``None`` to fall back transparently to PHDF5.
        """
        handle = self._ensure_contig_handle()
        if handle is None:
            return None
        from common.collectives import HostSpill, agree_io_error, restore_from_host

        p_x = int(self._mesh.shape["x"])
        p_y = int(self._mesh.shape["y"])
        world = p_x * p_y
        ns = int(self.nspinor)
        ngkmax = int(self.ngkmax)
        nb = int(nb_padded)
        b_lo_logical = int(b_lo)
        band_extent = min(int(b_hi), int(self.nbands))
        ibz_unique_sorted, n_reads, position_in_reads, n_k = self._kplan(
            k_idxs, unfold,
        )
        if unfold:
            if nb % world != 0:
                return None
            global_shape = (nb, ns, n_reads, ngkmax, 2)
            read_sharding = NamedSharding(
                self._mesh, P(("x", "y"), None, None, None, None),
            )
            band_axis = 0
            phase_rows = self._host_phase_rows_for_full_k(k_idxs)
        else:
            global_shape = (n_k, nb, ns, ngkmax)
            read_sharding = out_sharding
            band_axis = 1
            phase_rows = None

        dev_tasks = self._contig_dev_band_tasks(
            global_shape=global_shape,
            sharding=read_sharding,
            band_axis=band_axis,
            b_lo=b_lo_logical,
            band_extent=band_extent,
        )
        if dev_tasks is None:
            return None

        ngktot = (
            int(self._kpt_starts[-1]) + int(self.ngk[-1])
            if len(self.ngk) > 0 else 0
        )
        read_err: BaseException | None = None
        shards = None
        try:
            shards = _contig_read_plan_worker(
                handle,
                dev_tasks,
                ns=ns,
                ngkmax=ngkmax,
                ngktot=ngktot,
                kpt_starts=np.asarray(self._kpt_starts, dtype=np.int64),
                ngk_arr=np.asarray(self.ngk, dtype=np.int64),
                ibz_unique_sorted=ibz_unique_sorted,
                position_in_reads=position_in_reads,
                unfold_mode=bool(unfold),
                io_threads=_contig_io_threads(),
                stripe_pool=self._ensure_contig_io_pool(),
            )
        except BaseException as exc:
            read_err = exc
        agree_io_error(
            read_err,
            path=self._path,
            stage="wfn_loader.contig_read",
        )
        if shards is None:
            return None

        arr = restore_from_host(
            HostSpill(shape=global_shape, sharding=read_sharding, shards=shards),
            consume=True,
        )
        if not unfold:
            return arr
        try:
            return self._phdf5_unfold_and_shard(
                arr,
                k_idxs=k_idxs,
                unfold=True,
                n_reads=n_reads,
                n_k=n_k,
                bands_per_rank=nb // world,
                ns=ns,
                ngkmax=ngkmax,
                position_in_reads=position_in_reads,
                out_sharding=out_sharding,
                phase_rows=phase_rows,
            )
        finally:
            if hasattr(arr, "delete") and not arr.is_deleted():
                arr.delete()

    def open_contig_band_prefetch(
        self,
        *,
        k: KSpec = "ibz",
        sharding: PartitionSpec | None = None,
        bispinor: bool = False,
        bispinor_lift: str | None = None,
    ) -> _WfnContigBandPrefetcher | None:
        """Open a depth-1 async pure-POSIX band-chunk prefetcher, or ``None`` if unavailable."""
        if self.backend != "phdf5" or self._mesh is None:
            return None
        if bispinor and int(self.nspinor) != 2:
            raise ValueError(
                f"WfnLoader.open_contig_band_prefetch(bispinor=True) requires a 2-spinor WFN; "
                f"file has nspinor={int(self.nspinor)}.")
        _check_bispinor_lift(bispinor, bispinor_lift)
        handle = self._ensure_contig_handle()
        if handle is None:
            return None
        k_idxs, unfold = self._resolve_k(k)
        named_sharding, p_band = self._default_sharding(sharding, n_k=len(k_idxs))
        if named_sharding is None:
            named_sharding = NamedSharding(self._mesh, P(*([None] * 4)))
            p_band = 1
        ibz_unique_sorted, _, position_in_reads, n_k = self._kplan(k_idxs, unfold)
        if not unfold:
            probe_tasks = self._contig_dev_band_tasks(
                global_shape=(n_k, max(1, p_band), int(self.nspinor), int(self.ngkmax)),
                sharding=named_sharding,
                band_axis=1,
                b_lo=0,
                band_extent=min(1, int(self.nbands)),
            )
            if probe_tasks is None:
                return None
        phase_rows = self._host_phase_rows_for_full_k(k_idxs) if unfold else None
        return _WfnContigBandPrefetcher(
            self,
            handle,
            k=k,
            k_idxs=k_idxs,
            unfold=unfold,
            ibz_unique_sorted=ibz_unique_sorted,
            position_in_reads=position_in_reads,
            sharding=sharding if sharding is not None else P(None, ("x", "y"), None, None),
            named_sharding=named_sharding,
            p_band=p_band,
            bispinor=bool(bispinor),
            bispinor_lift=bispinor_lift,
            phase_rows=phase_rows,
        )

    def _phdf5_build(
        self,
        *,
        b_lo: int,
        b_hi: int,
        k_idxs: np.ndarray,
        unfold: bool,
        nb_padded: int,
        out_sharding: NamedSharding,
    ) -> jax.Array:
        """Collective read through contiguous POSIX SlabIO (or PHDF5 fallback) + on-device unfold.

        Output: ``(n_k, nb_padded, nspinor, ngkmax)`` c128 sharded as
        ``out_sharding`` (typically ``P(None, ('x','y'), None, None)``).

        The read is ONE call: n_reads windows of the SAME padded slab
        shape, one per IBZ source k, in one collective H5Dread.  This
        method builds the request — where each window starts and how much
        of the slab is real — and states nothing about hyperslabs, ranks
        or FFI targets; ``SlabIO.read_slabs`` owns all of that, including
        the per-rank clip that used to be a second copy of the arithmetic
        living here (see its docstring, and _slab_io_ffi's
        ``_derive_window_counts``).
        """
        p_x = int(self._mesh.shape["x"])
        p_y = int(self._mesh.shape["y"])
        world = p_x * p_y
        ns = int(self.nspinor)
        ngkmax = int(self.ngkmax)
        nb_out = int(nb_padded)
        from runtime.padding import spec_divisor
        p_band = spec_divisor(self._mesh, out_sharding.spec, 1)
        read_step = math.lcm(p_band, world)
        nb = -(-nb_out // read_step) * read_step
        bands_per_rank = nb // world
        b_lo_logical = int(b_lo)
        b_hi_logical = int(b_hi)
        mnband_file = int(self.nbands)

        band_extent = min(b_hi_logical, mnband_file)
        if b_lo_logical >= mnband_file:
            raise ValueError(
                f"_phdf5_build: b_lo={b_lo_logical} >= mnband={mnband_file}; "
                "entire band window past file extent")

        if not self._skip_contig_for_shared_scale(world):
            if nb == nb_out or not unfold:
                psi_contig = self._contig_build(
                    b_lo=b_lo_logical,
                    b_hi=b_hi_logical,
                    k_idxs=k_idxs,
                    unfold=unfold,
                    nb_padded=nb_out,
                    out_sharding=out_sharding,
                )
                if psi_contig is not None:
                    return psi_contig
            else:
                full_band_sharding = NamedSharding(
                    self._mesh, P(None, ("x", "y"), None, None))
                psi_contig = self._contig_build(
                    b_lo=b_lo_logical,
                    b_hi=b_hi_logical,
                    k_idxs=k_idxs,
                    unfold=unfold,
                    nb_padded=nb,
                    out_sharding=full_band_sharding,
                )
                if psi_contig is not None:
                    psi_out = _phdf5_reshard_and_slice_kernel(
                        self._mesh, out_sharding.spec, nb_out)(psi_contig)
                    if (psi_out is not psi_contig
                            and hasattr(psi_contig, "delete")
                            and not psi_contig.is_deleted()):
                        psi_contig.delete()
                    return psi_out

        self._ensure_phdf5_static()

        # Union-read k-plan (shared with the host twin via _kplan).
        ibz_unique_sorted, n_reads, position_in_reads, n_k = self._kplan(
            k_idxs, unfold)

        # One window per IBZ source k, in ascending file order (which is
        # what _kplan's sort buys — SlabIO.read_slabs requires the windows disjoint
        # and ascending).  Dataset layout: (mnband, nspinor, ngktot, 2) f64,
        # so the window axis goes at 2, immediately before the G axis that
        # varies across windows.
        offsets = np.stack([
            [b_lo_logical, 0, int(self._kpt_starts[ibz]), 0]
            for ibz in ibz_unique_sorted
        ], axis=0).astype(np.int64)
        # ...and how much of the padded slab is REAL in each: the band
        # rows up to the logical window end, this k's own ngk on the G
        # axis, everything on the replicated axes.  Stating extents is the
        # whole request; the clip against them, per rank, is SlabIO.read_slabs' job.
        valid_shapes = np.stack([
            [band_extent - b_lo_logical, ns, int(self.ngk[ibz]), 2]
            for ibz in ibz_unique_sorted
        ], axis=0).astype(np.int64)

        # Prepare any file-backed G metadata before posting this async read.
        # Cache misses drain prior native I/O through get_gvec_nk's owner.
        phase_rows = (self._host_phase_rows_for_full_k(k_idxs)
                      if unfold else None)
        from file_io._slab_io_ffi import (
            _ATOMIC_OBJECT_DESCEND_BYTES,
            adaptive_chunk_bytes,
        )
        per_k_bytes = bands_per_rank * ns * ngkmax * 16
        union_local_bytes = per_k_bytes * n_reads
        decision = adaptive_chunk_bytes(
            op="read",
            local_bytes=union_local_bytes,
            row_bytes=ns * n_reads * ngkmax * 16,
            nranks=world,
            is_1d_sharded=True,
        )
        slab_io = self._ensure_slab_io()
        if (decision.descend_inner_axis
                and union_local_bytes > _ATOMIC_OBJECT_DESCEND_BYTES
                and n_reads > 1):
            # Huge single band (> 512 MiB, e.g. 797 MiB 12x12 SOC): descend
            # cleanly along the IBZ k-window axis into <= 256 MiB/rank union
            # reads instead of pinning multi-GB host staging.
            k_batch = max(1, decision.chunk_bytes // max(1, per_k_bytes))
            k_parts = []
            for r0 in range(0, n_reads, k_batch):
                r1 = min(r0 + k_batch, n_reads)
                k_parts.append(slab_io.read_slabs(
                    "wfns/coeffs",
                    shape=(nb, ns, ngkmax, 2),
                    offsets=offsets[r0:r1],
                    valid_shapes=valid_shapes[r0:r1],
                    partition_spec=P(("x", "y"), None, None, None),
                    window_axis=2,
                    dtype=np.float64,
                ))
            if len(k_parts) == 1:
                cnk_at_ibz = k_parts[0]
            else:
                cnk_at_ibz = _phdf5_concat_k_parts_kernel(
                    self._mesh, len(k_parts),
                )(*k_parts)
                for _kp in k_parts:
                    if _kp is not cnk_at_ibz and hasattr(_kp, "delete") and not _kp.is_deleted():
                        _kp.delete()
        else:
            cnk_at_ibz = slab_io.read_slabs(
                "wfns/coeffs",
                shape=(nb, ns, ngkmax, 2),
                offsets=offsets,
                valid_shapes=valid_shapes,
                partition_spec=P(("x", "y"), None, None, None),
                window_axis=2,
                dtype=np.float64,
            )
        # cnk_at_ibz layout: per-rank
        # (bands_per_rank, ns, n_reads, ngkmax, 2) f64 sharded
        # P(('x','y'), None, None, None, None).

        read_out_sharding = (
            NamedSharding(self._mesh, P(None, ("x", "y"), None, None))
            if nb != nb_out else out_sharding
        )
        psi = self._phdf5_unfold_and_shard(
            cnk_at_ibz, k_idxs=k_idxs, unfold=unfold, n_reads=n_reads,
            n_k=n_k, bands_per_rank=bands_per_rank, ns=ns, ngkmax=ngkmax,
            position_in_reads=position_in_reads, out_sharding=read_out_sharding,
            phase_rows=phase_rows)
        if nb == nb_out:
            return psi
        psi_out = _phdf5_reshard_and_slice_kernel(
            self._mesh, out_sharding.spec, nb_out)(psi)
        if psi_out is not psi and hasattr(psi, "delete") and not psi.is_deleted():
            psi.delete()
        return psi_out

    def _phdf5_unfold_and_shard(
        self, cnk_at_ibz, *, k_idxs, unfold, n_reads, n_k, bands_per_rank,
        ns, ngkmax, position_in_reads, out_sharding, phase_rows,
    ) -> jax.Array:
        """Tail of the phdf5 read: on-device symmetry unfold (+ transpose
        to WfnLoader's G-flat layout) of the union buffer ``cnk_at_ibz``
        ``(bands_per_rank, ns, n_reads, ngkmax, 2)`` sharded
        ``P(('x','y'), None, None, None, None)``.

        Kept a separate method from :meth:`_phdf5_build` because it is
        the only piece of the collective path that runs without an
        ``.so``, so it is the piece a single-process test can pin against
        ``_eager_build`` (``tests/test_wfn_loader_eager.py``).
        """
        static = self._ensure_phdf5_static()
        has_phase = bool(unfold and phase_rows is not None)
        unfold_jit = _phdf5_unfold_kernel(
            self._mesh, n_reads=n_reads, n_k=n_k, bands_per_rank=bands_per_rank,
            nspinor=ns, ngkmax=ngkmax, unfold=unfold, has_phase=has_phase)
        rep1 = NamedSharding(self._mesh, P(None))
        position_in_reads_dev = device_put_process_local(
            np.asarray(position_in_reads, dtype=np.int32), rep1)

        if unfold:
            U_k = jnp.take(static["U_per_full"],
                           jnp.asarray(k_idxs, dtype=jnp.int32), axis=0)
            tr_mask_k = jnp.take(static["tr_mask_per_full"],
                                  jnp.asarray(k_idxs, dtype=jnp.int32), axis=0)
            if has_phase:
                phase_sh = NamedSharding(self._mesh, P(None, None))
                phase_k = device_put_process_local(
                    phase_rows, phase_sh)
                psi = unfold_jit(cnk_at_ibz, U_k, phase_k, tr_mask_k,
                                  position_in_reads_dev)
            else:
                psi = unfold_jit(cnk_at_ibz, U_k, tr_mask_k,
                                  position_in_reads_dev)
        else:
            psi = unfold_jit(cnk_at_ibz, position_in_reads_dev)

        # psi shape after the kernel: (n_k, nb_padded, ns, ngkmax) c128
        # with band-axis sharding propagated from the read.
        return jax.lax.with_sharding_constraint(psi, out_sharding)

    # ------------------------------------------------------------------
    def load(
        self,
        *,
        bands: tuple[int, int],
        k: KSpec = "full_bz",
        sharding: PartitionSpec | None = None,
        bispinor: bool = False,
        bispinor_lift: str | None = None,
        pad_to: int | None = None,
    ) -> jax.Array:
        """ψ(G) for a (band_range, k-set) window.

        Returns ``(n_k, nb_padded, nspinor_out, ngkmax)`` complex128.

        Padding contract:
        * Band axis pad rows are zero-filled.
        * G axis pad rows are zero-filled; the matching ``gvecs(k=...)``
          rows beyond ``ngk_valid(k=...)`` hold the FFT-box pad sentinel
          (:func:`common.gvec_fft_box.fft_box_pad_sentinel`).  Zero
          COEFFICIENT + sentinel G-VECTOR is the whole contract: the
          coefficient makes the slot inert in any contraction, the
          sentinel makes an unmasked slot detectable rather than
          silently aliased onto Γ.
        * For ``k='full_bz'`` (or explicit list): symmetry unfold +
          τ-phase + TR conjugation applied internally.
        * For ``k='ibz'``: raw WFN-file IBZ slab; no unfold.

        ``bispinor=True`` lifts the small spinor components via the selected
        canonical ``bispinor_lift`` representation. ``nspinor_out`` is then 4; else 2 (or
        the file's ``nspinor``).  Requires the WFN file to have
        ``nspinor == 2`` (BGW Pauli convention); ``ValueError``
        otherwise.
        """
        if bispinor and int(self.nspinor) != 2:
            raise ValueError(
                f"WfnLoader.load(bispinor=True) requires a 2-spinor WFN; "
                f"file has nspinor={int(self.nspinor)}.")
        _check_bispinor_lift(bispinor, bispinor_lift)

        b_lo, b_hi = int(bands[0]), int(bands[1])
        nb_logical = b_hi - b_lo
        if nb_logical <= 0:
            raise ValueError(f"empty band range: {bands}")
        if b_lo < 0 or b_hi > int(self.nbands):
            raise ValueError(
                f"band range {bands} out of [0, {self.nbands}); use "
                f"bands_pad_to-style external padding for over-file requests")

        k_idxs, unfold = self._resolve_k(k)
        named_sharding, p_band = self._default_sharding(
            sharding, n_k=len(k_idxs))
        from runtime.padding import padded_axis
        raw_target = (
            max(nb_logical, int(pad_to)) if pad_to is not None else nb_logical
        )
        nb_padded = padded_axis(
            raw_target, p_band, name="WfnLoader.band").carrier

        # Backends produce 2-spinor ψ in the canonical layout
        # ``(n_k, nb_padded, nspinor, ngkmax)`` c128.  The optional
        # bispinor lift below promotes the spinor axis 2 → 4 in one
        # k-vectorised pass (eager: numpy → jnp; phdf5: stays on
        # device).  Eager output is host-staged at the end via
        # ``device_put``; the bispinor-True case routes through
        # ``jnp`` for the lift but follows the same staging path.
        if self.backend == "phdf5":
            # phdf5 path requires a NamedSharding to express the
            # collective output layout.  Caller passed sharding=None on
            # a phdf5 loader → replicate output (rare in production but
            # used by bit-equality tests).  The same NamedSharding serves
            # the post-lift 4-spinor shape: a spec names mesh axes, not
            # dim extents.
            if named_sharding is None:
                named_sharding = NamedSharding(
                    self._mesh, P(*([None] * 4)))
            psi = self._phdf5_build(
                b_lo=b_lo, b_hi=b_hi, k_idxs=k_idxs, unfold=unfold,
                nb_padded=nb_padded, out_sharding=named_sharding)
            if bispinor:
                psi = self._apply_bispinor_lift(
                    psi, k=k, sharding=named_sharding,
                    representation=bispinor_lift)
            return psi

        if named_sharding is not None and int(jax.process_count()) > 1:
            # (§5b) Build ONLY this process's band shard and assemble via the
            # slab-io process-local idiom -- no rank materialises the full
            # (n_k, nb_padded, ns, ngkmax) host array, which grows with
            # world_size and OOMs past ~16 nodes.  When ``bispinor=True``, the
            # lift runs sharded on device so O(WFN) is never replicated in host
            # RAM or HBM.
            psi = self._eager_build_process_local(
                b_lo=b_lo, b_hi=b_hi, k_idxs=k_idxs, unfold=unfold,
                nb_padded=nb_padded, named_sharding=named_sharding)
            if bispinor:
                psi = self._apply_bispinor_lift(
                    psi, k=k, sharding=named_sharding,
                    representation=bispinor_lift)
            return psi

        if bispinor:
            psi_np = self._eager_build(
                b_lo=b_lo, b_hi=b_hi, k_idxs=k_idxs, unfold=unfold,
                nb_padded=nb_padded)
            psi_j = (jnp.asarray(psi_np) if named_sharding is None
                     else device_put_process_local(psi_np, named_sharding))
            return self._apply_bispinor_lift(
                psi_j, k=k, sharding=named_sharding,
                representation=bispinor_lift)

        # Single-process / replicated: the full host build is fine (no OOM).
        psi_np = self._eager_build(
            b_lo=b_lo, b_hi=b_hi, k_idxs=k_idxs, unfold=unfold,
            nb_padded=nb_padded)
        if named_sharding is None:
            return jnp.asarray(psi_np)
        return device_put_process_local(psi_np, named_sharding)

    def load_process_local(
        self,
        *,
        bands: tuple[int, int],
        k: KSpec = "full_bz",
        bispinor: bool = False,
        bispinor_lift: str | None = None,
        as_numpy: bool = False,
    ) -> jax.Array | np.ndarray:
        """ψ(G) for THIS PROCESS ALONE — a **single-device** ``jax.Array`` (or host ``np.ndarray``).

        Layout contract
        ---------------
        Returns ``(n_k, nb, nspinor_out, ngkmax)`` c128 committed to
        ``jax.local_devices()[0]`` (or directly as a contiguous host ``np.ndarray``
        when ``as_numpy=True``, skipping the H2D transfer).  ``nb = bands[1] - bands[0]``
        exactly: **no mesh-divisibility band padding**, because nothing
        about this array is global.

        How it differs from :meth:`load` — and why that matters
        -------------------------------------------------------
        :meth:`load` always returns a *global* array: every rank must
        request the SAME ``(bands, k)`` window and each ends up owning a
        band shard of one logical object.  That is the right primitive
        for the GW pipeline, and the wrong one for any kernel whose
        parallelism is over k, because rank *r* asking for ``k=[7]``
        while rank *s* asks for ``k=[9]`` builds a global array whose
        shards are pieces of different physical objects.

        This method is the other primitive: the array it returns is
        addressable by this process only, so each rank may load a
        DIFFERENT ``(bands, k)`` window and run ordinary ``jax.jit``
        computations on it with no collective, no barrier and no
        cross-rank shape agreement.  Combining the per-rank results is
        then an explicit, auditable step (one ``psum`` / one
        ``process_allgather``) rather than something XLA's SPMD
        partitioner infers.

        Used by the exact-V_H kernel (``gw.kin_ion_io``), whose ρ sweep
        and ⟨mk|V_H|nk⟩ sweep are both partitioned over k.

        Identical values to ``load(..., sharding=None)`` on a mesh-less
        loader — same ``_eager_build``, same symmetry unfold — so a P=1
        run is bit-for-bit what the serial path produced.
        """
        if bispinor and int(self.nspinor) != 2:
            raise ValueError(
                f"load_process_local(bispinor=True) requires a 2-spinor WFN; "
                f"file has nspinor={int(self.nspinor)}.")
        _check_bispinor_lift(bispinor, bispinor_lift)
        b_lo, b_hi = int(bands[0]), int(bands[1])
        if b_hi <= b_lo:
            raise ValueError(f"empty band range: {bands}")
        if b_lo < 0 or b_hi > int(self.nbands):
            raise ValueError(
                f"band range {bands} out of [0, {self.nbands})")

        k_idxs, unfold = self._resolve_k(k)
        # The phdf5 backend never opens the coeffs dataset (it reads it
        # collectively through the FFI), but the host build below needs
        # the handle.  Opening it lazily costs one h5py lookup and keeps
        # this method usable from a driver whose loader is phdf5-backed.
        if self._coeffs_ds is None:
            self.sync_read_staging()
            self._coeffs_ds = self._file["wfns/coeffs"]

        psi_np = self._eager_build(
            b_lo=b_lo, b_hi=b_hi, k_idxs=k_idxs, unfold=unfold,
            nb_padded=b_hi - b_lo)
        if bispinor:
            from common.bispinor_init import lift_to_4spinor_host
            gvecs = np.asarray(self.gvecs(k=k, cache=False), dtype=np.float64)
            kvecs_np = np.asarray(self.kvecs(k=k), dtype=np.float64)
            bvec_cart_bohr = (
                float(self.blat) * np.asarray(self.bvec, dtype=np.float64))
            psi_np = lift_to_4spinor_host(
                psi_np, gvecs, kvecs_np, bvec_cart_bohr,
                representation=bispinor_lift)
        if as_numpy:
            return np.ascontiguousarray(psi_np, dtype=np.complex128)
        return jax.device_put(psi_np, jax.local_devices()[0])

    def _eager_build_process_local(
        self,
        *,
        b_lo: int,
        b_hi: int,
        k_idxs: np.ndarray,
        unfold: bool,
        nb_padded: int,
        named_sharding: NamedSharding,
    ) -> jax.Array:
        """(§5b) Process-local eager load: each rank builds only its band shard.

        Runs on the shared :meth:`_assemble_process_local` scaffold (the
        sharding's own slab → per-rank host build →
        ``jax.make_array_from_single_device_arrays``) so no rank
        allocates the full (n_k, nb_padded, ns, ngkmax) host array.  The only
        WFN-specific part is the symmetry unfold, which stays in ``_eager_build``.

        Assumes the BAND axis (1) is the only sharded axis (the centroid-load
        spec ``P(None, ('x','y'), None, None)``); asserts the rest are
        replicated so a different spec fails loud rather than silently wrong.
        """
        ns = int(self.nspinor)
        ngkmax = int(self.ngkmax)
        n_k = int(len(k_idxs))
        nb_logical = int(b_hi) - int(b_lo)

        def _fill(band_off: int, local_shape: tuple[int, ...]) -> np.ndarray:
            # Real bands in this rank's block map to its FRONT [0:n_real);
            # the rest (pad bands, or blocks past nb_logical) stay zero.
            local_nb = local_shape[1]
            real_hi = min(band_off + local_nb, nb_logical)
            n_real = max(0, real_hi - band_off)
            if n_real > 0:
                return self._eager_build(
                    b_lo=int(b_lo) + band_off,
                    b_hi=int(b_lo) + band_off + n_real,
                    k_idxs=k_idxs, unfold=unfold, nb_padded=local_nb)
            return np.zeros(local_shape, dtype=np.complex128)

        return self._assemble_process_local(
            global_shape=(n_k, int(nb_padded), ns, ngkmax),
            sharding=named_sharding,
            dtype=jnp.complex128,
            sharded_axis=1,
            fill_local=_fill)

    # ------------------------------------------------------------------
    # Iterator: band chunks
    # ------------------------------------------------------------------
    def bands(
        self,
        b_lo: int,
        b_hi: int,
        *,
        chunk: int,
        k: KSpec = "full_bz",
        sharding: PartitionSpec | None = None,
        bispinor: bool = False,
        bispinor_lift: str | None = None,
    ) -> Iterator[tuple[tuple[int, int], jax.Array]]:
        """Yield ``((bc_lo, bc_hi), psi)`` for a chunked sweep over bands."""
        if chunk <= 0:
            raise ValueError(f"chunk must be positive, got {chunk}")
        for bc_lo in range(int(b_lo), int(b_hi), int(chunk)):
            bc_hi = min(bc_lo + int(chunk), int(b_hi))
            yield (bc_lo, bc_hi), self.load(
                bands=(bc_lo, bc_hi), k=k, sharding=sharding,
                bispinor=bispinor, bispinor_lift=bispinor_lift)

    # ------------------------------------------------------------------
    # Bispinor lift (G-flat)
    # ------------------------------------------------------------------
    def _apply_bispinor_lift(
        self,
        psi_2: jax.Array,
        *,
        k: KSpec,
        sharding: NamedSharding | None,
        representation: str,
    ) -> jax.Array:
        """ψ (2-spinor) → ψ (4-spinor) by appending the lower components.

        ``representation`` names the bispinor carrier
        (:func:`common.bispinor_init.lift_to_4spinor`): the raw
        kinetic-balance lift ``(α/2) σ·(k+G) ψ_L`` or the large-block
        carrier (zero lower block), on G-flat directly — no FFT box.
        Sharding propagates through (the lift is k-vectorised +
        band-broadcast; no cross-rank op).

        Pad rows of ψ are zero → small components of pad rows are also
        zero (clean propagation, no per-k mask needed).

        ``k`` is resolved once by :meth:`kvecs`, the same public loader entry point
        whose representatives are paired with :meth:`gvecs`.
        """
        gvecs = np.asarray(self.gvecs(k=k, cache=False), dtype=np.float64)
        kvecs_np = np.asarray(self.kvecs(k=k), dtype=np.float64)
        # WFN stores bvec in reciprocal-lattice units and blat=2π/alat in
        # bohr⁻¹.  This file-format boundary is the one place the bispinor
        # lift converts to the Cartesian momentum its API requires.
        bvec_cart_bohr = (
            float(self.blat) * np.asarray(self.bvec, dtype=np.float64))
        if sharding is not None:
            mesh = sharding.mesh
            gvecs_dev = device_put_process_local(
                gvecs, NamedSharding(mesh, P(None, None, None)))
            kvecs_dev = device_put_process_local(
                kvecs_np, NamedSharding(mesh, P(None, None)))
            bvec_dev = device_put_process_local(
                bvec_cart_bohr, NamedSharding(mesh, P(None, None)))
        else:
            gvecs_dev = jnp.asarray(gvecs)
            kvecs_dev = jnp.asarray(kvecs_np)
            bvec_dev = jnp.asarray(bvec_cart_bohr)
        return _bispinor_lift_kernel(
            psi_2,
            gvecs_dev,
            kvecs_dev,
            bvec_dev,
            sharding=sharding, representation=representation,
        )

    # ------------------------------------------------------------------
    # Eager unfold core
    # ------------------------------------------------------------------
    def _eager_build(
        self,
        *,
        b_lo: int,
        b_hi: int,
        k_idxs: np.ndarray,
        unfold: bool,
        nb_padded: int,
    ) -> np.ndarray:
        """Compose the (n_k, nb_padded, nspinor, ngkmax) host slab.

        Algorithm (matches SymMaps.get_cnk_fullzone_batch +
        WFNReader.get_cnk_batch byte-for-byte under the same inputs):

          1. For each requested k, look up (sym_idx, kbar_idx, sym_krep).
          2. Read raw IBZ band-block from ``self._coeffs_raw`` at
             ``kpt_starts[kbar]:..+ngk[kbar]``; convert (re, im) → c128.
          3. Apply the canonical rotation, translation phase and TR action.
          5. Place into output at ``[j, :nb_logical, :, :ngk]``; rest zero.
        """
        self.sync_read_staging()
        if self._coeffs_ds is None:
            self._coeffs_ds = self._file["wfns/coeffs"]
        nb_logical = b_hi - b_lo
        ns = int(self.nspinor)
        ngkmax = int(self.ngkmax)
        out = np.zeros((len(k_idxs), nb_padded, ns, ngkmax),
                       dtype=np.complex128)

        if not unfold:
            # Raw IBZ — bypass sym entirely.
            for j, ik in enumerate(k_idxs):
                ibz = int(ik)
                start = int(self._kpt_starts[ibz])
                end = start + int(self.ngk[ibz])
                raw = self._coeffs_ds[b_lo:b_hi, :, start:end, :]
                out[j, :nb_logical, :, : end - start] = (
                    raw[..., 0] + 1j * raw[..., 1])
            return out

        # Full-BZ unfold path: group by unique IBZ parent kbar so each parent's
        # coeffs slab (and G-vectors, when non-symmorphic) is read from HDF5
        # once instead of up to 48x redundantly across its star.
        sym = self._ensure_sym()
        k_arr = np.asarray(k_idxs, dtype=np.int64)
        parents_k = np.asarray(sym.irr_idx_k[k_arr], dtype=np.int64)
        sym_rows_k = np.asarray(sym.sym_idx_k[k_arr], dtype=np.int64)
        _, trans_k, _ = sym.operation_rows(sym_rows_k)
        needs_g_k = np.any(
            np.abs(np.asarray(trans_k, dtype=np.float64)) > 1e-12, axis=1)
        parent_groups: dict[int, list[int]] = {}
        for j, kbar in enumerate(parents_k):
            parent_groups.setdefault(int(kbar), []).append(j)
        for kbar, positions in parent_groups.items():
            ngk_k = int(self.ngk[kbar])
            start = int(self._kpt_starts[kbar])
            end = start + ngk_k
            raw = self._coeffs_ds[b_lo:b_hi, :, start:end, :]
            cnk_parent = raw[..., 0] + 1j * raw[..., 1]             # (nb, ns, ngk_k)
            g_bar = (self.get_gvec_nk(kbar)
                     if any(needs_g_k[j] for j in positions) else None)
            for j in positions:
                cnk = sym.unfold_wavefunction(
                    cnk_parent, row=int(sym_rows_k[j]), g_parent=g_bar)
                out[j, :nb_logical, :, :ngk_k] = cnk
        return out


# ---------------------------------------------------------------------------
# Bispinor small-component lift kernel
# ---------------------------------------------------------------------------
#
# 2-spinor ψ (..., 2, ngkmax) → 4-spinor ψ (..., 4, ngkmax) for the named
# carrier (the raw kinetic-balance lift (α/2) σ · (k+G) ψ_L, or the
# large-block carrier's zero lower block).  The constant + σ·p contraction
# lives once in :func:`common.bispinor_init.lift_to_4spinor` (vectorised
# across k).  The loader only owns the jit-cache-by-sharding wrapper below.


def _check_bispinor_lift(bispinor: bool, bispinor_lift) -> None:
    """A bispinor load names its carrier; a two-component load names none.

    ``bispinor_lift`` has no default: the charge and current vertices take
    different carriers (``common.four_current_model``), so a default would
    silently pick one of them for a caller that never chose.
    """
    if bispinor and bispinor_lift is None:
        raise ValueError(
            "WfnLoader: bispinor=True requires bispinor_lift (the carrier "
            "named by common.four_current_model."
            "resolve_four_current_representation)")
    if not bispinor and bispinor_lift is not None:
        raise ValueError(
            "bispinor_lift selects a four-spinor transform and requires "
            "bispinor=True")


@functools.lru_cache(maxsize=None)
def _get_bispinor_lift_jit(
    sharding: NamedSharding | None,
    representation: str,
):
    """Cache one jit'd copy of the bispinor lift per output sharding.

    Without this, each call to ``_bispinor_lift_kernel`` traces every
    inner ``jnp`` op (``broadcast_in_dim``, ``_take``, ``concatenate``…)
    through pjit's per-op cache.  The parent function id is stable but
    JAX's "tracing context" comparison fires on calls from different
    enclosing scopes, blowing the cache.  Wrapping the whole body in a
    single ``jax.jit`` collapses all inner ops into one cached compile.
    """
    from common.bispinor_init import lift_to_4spinor

    @jax.jit
    def _kernel(psi_2, gvecs, kvecs, bvec_cart_bohr):
        out = lift_to_4spinor(
            psi_2, gvecs, kvecs, bvec_cart_bohr,
            representation=representation)
        if sharding is not None:
            out = jax.lax.with_sharding_constraint(out, sharding)
        return out
    return _kernel


def _bispinor_lift_kernel(
    psi_2: jax.Array,
    gvecs: jax.Array,
    kvecs: jax.Array,
    bvec_cart_bohr: jax.Array,
    *,
    sharding: NamedSharding | None,
    representation: str,
) -> jax.Array:
    """Append the lower components of the named carrier → 4-spinor ψ.

    psi_2: (n_k, nb, 2, ngkmax) c128
    gvecs: (n_k, ngkmax, 3)  float64 (already cast)
    kvecs: (n_k, 3)          float64
    bvec_cart_bohr : (3, 3)  float64, reciprocal rows in bohr⁻¹
    """
    return _get_bispinor_lift_jit(sharding, str(representation).strip().lower())(
        psi_2, gvecs, kvecs, bvec_cart_bohr)


# ---------------------------------------------------------------------------
# phdf5 unfold-and-relayout kernel (module-level so the JIT cache
# survives multiple ``load()`` calls at the same shape signature)
# ---------------------------------------------------------------------------
#
# ``@functools.lru_cache`` keys on the static shape signature; the
# closure ``_per_rank`` is defined INSIDE the cached factory so its
# Python ``id()`` is stable per cache entry.  Repeat invocations with
# the same signature reuse the same closure, which lets JAX's
# trace-cache hit on every inner op (``_where``, ``_take``,
# ``broadcast_in_dim`` …) instead of re-tracing them on each call.


def _apply_typed_2c_action(coeff_last, U, phase, antiunitary):
    """Canonical typed action on spinor-last raw 1c/2c coefficients.

    Callers own only their carrier layout: they move the spinor axis last and
    shape the replicated row operands for broadcasting.  This helper owns the
    physical order shared by collective unfolds and parent/star realization:
    antiunitary conjugation, nonsymmorphic reciprocal phase, then the
    canonical scalar/Pauli spinor factor.  The four-component lift is
    deliberately downstream and never enters this action.
    """
    from symmetry_maps import apply_spinor_rotation

    coeff = jnp.where(antiunitary, jnp.conj(coeff_last), coeff_last)
    if phase is not None:
        coeff = coeff * phase
    return apply_spinor_rotation(U, coeff)


@functools.lru_cache(maxsize=None)
def _phdf5_unfold_kernel(
    mesh: Mesh,
    *,
    n_reads: int,
    n_k: int,
    bands_per_rank: int,
    nspinor: int,
    ngkmax: int,
    unfold: bool,
    has_phase: bool = True,
):
    """Jitted shard_map that takes the FFI's re/im-packed IBZ read and
    returns G-flat ψ in WfnLoader's output layout.

    Steps inside the kernel (mirroring ``PhdfWfnReader._make_unfold_kernel``
    but rearranged to emit ``(n_k, nb_padded, ns, ngkmax)`` c128 directly
    instead of the FFT-box-bound ``(bpr, ns, n_k, ngkmax, 2)``):

      1. Re/im → c128.
      2. ``jnp.take(axis=2, indices=position_in_reads)`` expands the
         IBZ-union axis to the full requested k-set.
      3. If ``unfold``: apply ``where(tr_mask, conj, identity)`` then
         (when ``has_phase``) multiply by τ-phase then ``U_spinor`` spinor
         rotation.  If not ``unfold`` (IBZ raw mode): skip step 3.
      4. Transpose ``(bpr, ns, n_k, ngkmax) → (n_k, bpr, ns, ngkmax)``;
         the rank's ``bpr`` slab becomes the local shard of the global
         band axis.

    Output sharding ``P(None, ('x','y'), None, None)`` on global shape
    ``(n_k, nb_padded, ns, ngkmax)``.
    """
    if unfold and has_phase:
        def _per_rank(cnk_at_ibz, U_per_k, phase_per_k, tr_mask_per_k,
                       position_in_reads):
            cnk = cnk_at_ibz[..., 0] + 1j * cnk_at_ibz[..., 1]
            cnk = jnp.take(cnk, position_in_reads, axis=2)
            cnk_last = jnp.transpose(cnk, (0, 2, 3, 1))
            cnk_last = _apply_typed_2c_action(
                cnk_last,
                U_per_k[None, :, None, :, :],
                phase_per_k[None, :, :, None],
                tr_mask_per_k[None, :, None, None],
            )
            return jnp.transpose(cnk_last, (1, 0, 3, 2))

        in_specs = (
            P(("x", "y"), None, None, None, None),     # cnk_at_ibz
            P(None, None, None),                        # U_per_k
            P(None, None),                              # phase_per_k
            P(None),                                    # tr_mask_per_k
            P(None),                                    # position_in_reads
        )
    elif unfold:
        def _per_rank(cnk_at_ibz, U_per_k, tr_mask_per_k,  # type: ignore[misc]
                       position_in_reads):
            cnk = cnk_at_ibz[..., 0] + 1j * cnk_at_ibz[..., 1]
            cnk = jnp.take(cnk, position_in_reads, axis=2)
            cnk_last = jnp.transpose(cnk, (0, 2, 3, 1))
            cnk_last = _apply_typed_2c_action(
                cnk_last,
                U_per_k[None, :, None, :, :],
                None,
                tr_mask_per_k[None, :, None, None],
            )
            return jnp.transpose(cnk_last, (1, 0, 3, 2))

        in_specs = (
            P(("x", "y"), None, None, None, None),     # cnk_at_ibz
            P(None, None, None),                        # U_per_k
            P(None),                                    # tr_mask_per_k
            P(None),                                    # position_in_reads
        )
    else:
        # IBZ raw: skip unfold; just take(position_in_reads) and convert.
        def _per_rank(cnk_at_ibz, position_in_reads):  # type: ignore[misc]
            cnk = cnk_at_ibz[..., 0] + 1j * cnk_at_ibz[..., 1]
            cnk = jnp.take(cnk, position_in_reads, axis=2)
            return jnp.transpose(cnk, (2, 0, 1, 3))

        in_specs = (
            P(("x", "y"), None, None, None, None),     # cnk_at_ibz
            P(None),                                    # position_in_reads
        )

    out_specs = P(None, ("x", "y"), None, None)        # (n_k, bpr→band, ns, ngkmax)
    return jax.jit(shard_map(
        _per_rank, mesh=mesh, in_specs=in_specs, out_specs=out_specs,
        check_vma=False,
    ))


@functools.lru_cache(maxsize=64)
def _phdf5_reshard_and_slice_kernel(
    mesh: Mesh, out_spec: PartitionSpec, nb_out: int,
):
    """Redistribute internal world-padded PHDF5 read and slice back to ``nb_out``."""
    out_sharding = NamedSharding(mesh, out_spec)

    def _slice(psi):
        return psi[:, :nb_out, :, :]

    return jax.jit(_slice, out_shardings=out_sharding)


@functools.lru_cache(maxsize=32)
def _phdf5_concat_k_parts_kernel(mesh: Mesh, n_parts: int):
    """Concatenate world-band-sharded PHDF5 IBZ k-window parts along axis 2."""
    del n_parts
    out_sharding = NamedSharding(mesh, P(("x", "y"), None, None, None, None))

    def _concat(*parts):
        return jnp.concatenate(parts, axis=2)

    return jax.jit(_concat, out_shardings=out_sharding)


@functools.lru_cache(maxsize=None)
def _parent_phase_kernel(mesh: Mesh):
    """One replicated ``ngk`` phase row, computed exactly once per G."""
    from symmetry_maps import tau_phase_row_jax

    return jax.jit(shard_map(
        tau_phase_row_jax,
        mesh=mesh,
        in_specs=(P(None, None), P(None), P(None, None)),
        out_specs=P(None),
        check_vma=False,
    ))


@functools.lru_cache(maxsize=None)
def _parent_box_index_kernel(
    mesh: Mesh,
    fft_grid: tuple[int, int, int],
    ngkmax: int,
):
    """One child's replicated ``(1, ngkmax)`` sphere index from one parent G row.

    The same table :func:`common.gvec_fft_box.build_sphere_box_index` builds
    on host: the flat box cell of each rotated G, ``n_rtot + g`` on a pad
    slot.
    """
    from symmetry_maps import unfold_reciprocal_carriers

    fft_grid = tuple(int(v) for v in fft_grid)
    ngkmax = int(ngkmax)
    n_rtot = int(np.prod(fft_grid))

    def _per_rank(g_parent, reciprocal_child, umklapp_child, ngk_child):
        g_child = unfold_reciprocal_carriers(
            reciprocal_child, g_parent, umklapp_child)
        gx = jnp.mod(g_child[:, 0], fft_grid[0])
        gy = jnp.mod(g_child[:, 1], fft_grid[1])
        gz = jnp.mod(g_child[:, 2], fft_grid[2])
        cells = (gx * (fft_grid[1] * fft_grid[2])
                 + gy * fft_grid[2] + gz)
        slot = jnp.arange(ngkmax, dtype=jnp.int32)
        cells = jnp.where(slot < ngk_child, cells, jnp.int32(n_rtot) + slot)
        return cells.astype(jnp.int32).reshape(1, ngkmax)

    return jax.jit(shard_map(
        _per_rank,
        mesh=mesh,
        in_specs=(P(None, None), P(None, None), P(None), P()),
        out_specs=P(None, None),
        check_vma=False,
    ))


@functools.lru_cache(maxsize=None)
def _parent_to_full_k_unfold_kernel(mesh: Mesh, with_phase: bool):
    """One-k typed symmetry action on an already-loaded raw parent.

    The large operand stays band-sharded over the full XY mesh.  All typed
    action tables are replicated operands supplied by the loader's canonical
    typed-action builder. The nonzero-translation route consumes one phase row
    from :func:`_parent_phase_kernel`; the zero-translation route has no phase
    operand or exponential. No dense full-k phase table is initialized.
    """
    with_phase = bool(with_phase)

    def _action(parent_psi, U_child, tr_child, phase_child):
        coeff_last = jnp.moveaxis(parent_psi, 2, -1)
        coeff_last = _apply_typed_2c_action(
            coeff_last,
            U_child[None, None, None, :, :],
            phase_child,
            tr_child,
        )
        return jnp.moveaxis(coeff_last, -1, 2)

    band_spec = P(None, ("x", "y"), None, None)
    if with_phase:
        def _per_rank(parent_psi, U_child, phase_child, tr_child):
            return _action(
                parent_psi, U_child, tr_child,
                phase_child[None, None, :, None])

        in_specs = (band_spec, P(None, None), P(None), P())
    else:
        def _per_rank(parent_psi, U_child, tr_child):
            return _action(parent_psi, U_child, tr_child, None)

        in_specs = (band_spec, P(None, None), P())

    return jax.jit(shard_map(
        _per_rank,
        mesh=mesh,
        in_specs=in_specs,
        out_specs=band_spec,
        check_vma=False,
    ))


@functools.lru_cache(maxsize=None)
def _parent_bispinor_lift_kernel(mesh: Mesh, representation: str):
    """Lift one unfolded child without host child-G construction/staging."""
    from common.bispinor_init import lift_to_4spinor
    from symmetry_maps import unfold_reciprocal_carriers

    representation = str(representation).strip().lower()

    def _per_rank(
            psi_2, g_parent, reciprocal_child, umklapp_child, kvec_child,
            bvec_cart_bohr):
        g_child = unfold_reciprocal_carriers(
            reciprocal_child, g_parent, umklapp_child)
        return lift_to_4spinor(
            psi_2,
            g_child[None, :, :].astype(jnp.float64),
            kvec_child[None, :],
            bvec_cart_bohr,
            representation=representation,
        )

    band_spec = P(None, ("x", "y"), None, None)
    return jax.jit(shard_map(
        _per_rank,
        mesh=mesh,
        in_specs=(band_spec, P(None, None), P(None, None), P(None),
                  P(None), P(None, None)),
        out_specs=band_spec,
        check_vma=False,
    ))
