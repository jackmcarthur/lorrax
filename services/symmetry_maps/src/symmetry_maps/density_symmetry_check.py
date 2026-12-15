"""Time-reversal verdict for a two-component DFT reference.

QE's data decides (:func:`qe_trs_off_reason`). TRS holds only if no QE row is
typed t_rev = 1 (if Theta were a symmetry, g = Theta^-1 (Theta g) would be
one too and QE would type the row unitary) and the SCF absolute
magnetization is below ``TOL_ABS_MAGNETIZATION``: in noncollinear DFT the
only TR-odd Kohn-Sham term is sigma.B_xc[m] (+U through the spin-resolved
occupations), so TRS holds iff m(r) = 0. Without an authenticated schema or
an SCF magnetization, TRS is off.

When QE says nonmagnetic, the wavefunction check is a consistency guard. A
raw-pair or TRIM residual above tolerance refuses when QE's moment is 0
(``GATE trs_qe_nonmagnetic_wfn_consistent``); at 0 < m <
``TOL_ABS_MAGNETIZATION``, or on a spatial-pair failure, TRS goes off with a
loud warning. It compares occupied one-particle
density operators at ``k`` and ``-k`` directly in G space, from a raw stored
partner, the spatial unfold of a stored partner, or Kramers closure at a
TRIM; when QE says magnetic it does not run.

The comparison is gauge invariant and accepts fractional occupations. It
does not build an FFT box or a real-space density, and it is intentionally
inactive for scalar, collinear-two-channel, and four-component inputs.

A loader built with a mesh over every process deals the planned evidence
items round-robin: each process reads only its own k pairs, then one
all-gather of the per-item residuals, minimum singular values and covered k
rows follows.  Every process classifies the same merged numbers, so the
verdict is identical everywhere.  A mesh-less loader keeps the serial sweep.

A completed measurement is stamped across processes (``_STAMP_SCHEMA``): a
JSON receipt in ``lxkit.user_cache_dir("wfn_trs")``, never beside the WFN,
keyed by the file's identity (resolved path, size, mtime_ns, inode), a
SHA-256 of the header arrays and G lists the verdict reads, the algorithm
version, a digest of this module's source (the code that measured and
classified) and ``(tol, max_k, nocc)``.  The coefficients are not hashed: the
stored band energies are a round-off fingerprint of the run that wrote them,
so a regenerated WFN changes the digest even if size and mtime survive.  A
check that raised is never stamped, and a stamp holding one is a miss.  The
receipt is published with ``lxkit.atomic_write_bytes`` and carries a SHA-256
of its report; a stamp whose digest, types or coverage do not check is a miss,
never a verdict.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
import json
import logging
import math
import os
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

#: A service is independently installable and imports no ``common.log``: it logs on the
#: ``lorrax.`` namespace directly (the handlers in ``common.log`` sit on that root).
_LOG = logging.getLogger("lorrax.symmetry_maps")

__all__ = [
    "DensitySymmetryReport",
    "cached_density_symmetry_check",
    "check_density_symmetries",
    "check_spinor_reference_trs",
    "occupation_operator_residual",
    "qe_trs_off_reason",
    "trs_check_mode",
]

TOL_TRS = 1.0e-6
#: SCF absolute magnetization (muB/cell) below which QE's reference counts as
#: nonmagnetic. With a Stoner I ~ 1 eV/muB it splits Kramers pairs by about
#: 0.1 meV, under the 1 meV Sigma budget, and is above SCF noise on m = 0.
TOL_ABS_MAGNETIZATION = 1.0e-4
MAX_K_DEFAULT = 12
_ALGORITHM_VERSION = "qe-magnetization-decides-v3"
_STAMP_SCHEMA = "wfn-trs-stamp-v2"
#: A stamp is ~1.6 kB and one exists per (WFN, tol, max_k, nocc); test runs
#: leave one per temporary WFN.  A write that finds more than this many drops
#: the least recently written half, so the directory stays bounded.
_STAMP_KEEP = 2000
#: Loader arrays a verdict depends on: the k set, weights, occupations and
#: band energies, the symmetry and lattice tables the spatial unfold uses, and
#: the per-k G lists. Raw G vectors may remain a file-backed dataset.
_STAMP_FIELDS = (
    "nspin", "nspinor", "nkpts", "nbands", "ngkmax", "ecutwfc", "kgrid",
    "shift", "ngk", "ifmin", "ifmax", "kweights", "kpoints", "energies",
    "occs", "ng", "ecutrho", "fft_grid", "ntran", "sym_matrices",
    "translations", "alat", "blat", "avec", "bvec", "atom_types",
    "atom_positions", "_gvecs_raw",
)


@dataclass(frozen=True)
class DensitySymmetryReport:
    """Retained TRS receipt; density/spatial fields are compatibility data."""

    trs_holds: bool
    trs_basis: str
    m_rel: float | None
    m_rel_total: float | None
    trs_coverage: float
    tol_trs: float
    trs_implied_by_mesh: bool | None
    spatial_ops_ok: bool
    spatial_residual: np.ndarray
    spatial_untested: tuple[int, ...]
    spatial_failed: tuple[int, ...]
    tol_spatial: float
    charge: float
    charge_expected: float
    charge_rel_err: float
    rho_min_rel: float
    invariants_ok: bool
    manifold_gap: float
    path: str
    nocc: int
    nspin: int
    nspinor: int
    n_k_used: int
    n_k_total: int
    subsampled: bool
    fft_grid: tuple[int, ...]
    seconds: float
    seconds_io: float = 0.0
    seconds_quad: float = 0.0
    messages: tuple[str, ...] = field(default_factory=tuple)
    method: str = "real-space-density"
    subspace_residual: float | None = None
    min_overlap_singular_value: float | None = None
    evidence_counts: tuple[tuple[str, int], ...] = field(default_factory=tuple)
    conclusive: bool = True

    @property
    def ok(self) -> bool:
        return bool(self.trs_holds and self.spatial_ops_ok
                    and self.invariants_ok)

    def summary(self) -> str:
        residual = ("n/a" if self.subspace_residual is None else
                    f"{self.subspace_residual:.2e}")
        evidence = ", ".join(
            f"{kind}={count}" for kind, count in self.evidence_counts)
        if self.trs_basis == "not-2c":
            state = "NOT APPLICABLE"
        elif not self.trs_holds:
            state = "BROKEN"
        elif self.conclusive:
            state = "CONSISTENT"
        else:
            state = "INCONCLUSIVE"
        return (
            f"[2c-TRS] {os.path.basename(self.path)}: {state} "
            f"({self.trs_basis}, residual={residual}, "
            f"coverage={self.trs_coverage:.0%}, {evidence or 'no evidence'}) "
            f"| {self.seconds:.2f}s "
            f"(io {self.seconds_io:.2f} + overlap {self.seconds_quad:.2f})"
        )


@dataclass(frozen=True)
class _TRSEvidence:
    kind: str
    source: int
    target_raw: int
    spatial_op: int | None = None


def trs_check_mode() -> str:
    """Return ``on`` or ``strict`` from ``LORRAX_TRS_CHECK``.

    The historical off values are refused: disabling the measurement made
    ``WfnLoader.trs_holds`` fall back to True and was therefore an input-side
    assertion of time reversal, not merely a diagnostic opt-out.
    """
    raw = os.environ.get("LORRAX_TRS_CHECK", "1").strip().lower()
    if raw in {"0", "false", "off", "no"}:
        raise ValueError(
            "GATE retired_LORRAX_TRS_CHECK_off: LORRAX_TRS_CHECK="
            f"{raw!r} is retired because it asserted time reversal by "
            "skipping the occupied-density verdict. Leave the variable "
            "unset (automatic measurement) or use 'strict' to turn a "
            "broken/inconclusive verdict into a refusal.")
    if raw == "strict":
        return "strict"
    if raw in {"", "1", "true", "on", "yes"}:
        return "on"
    raise ValueError(
        "LORRAX_TRS_CHECK must be 1/on or strict; "
        f"got {raw!r}")


def _is_reporting_process() -> bool:
    try:
        import jax
        return int(jax.process_index()) == 0
    except Exception:
        return True


def _periodic_max_delta(a: np.ndarray, b: np.ndarray) -> float:
    delta = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    delta -= np.rint(delta)
    return float(np.max(np.abs(delta)))


def _periodic_first_match_linf(
    ref: np.ndarray,
    queries: np.ndarray,
    tol: float,
) -> np.ndarray:
    """Smallest ``j`` per query row with ``_periodic_max_delta(ref[j], queries[i]) < tol``, else ``-1``.

    Pure-NumPy 3D periodic tolerance-grid spatial bucketing: cell width
    ``h = 1 / period > tol`` guarantees every minimum-image match lies within
    the 27 periodic neighbor cells (``{-1, 0, 1}^3``) while preserving exact
    smallest-``j`` semantics bit-for-bit without importing ``scipy``.
    """
    ref_a = np.asarray(ref, dtype=np.float64)
    q_a = np.asarray(queries, dtype=np.float64)
    n_ref = int(ref_a.shape[0])
    n_q = int(q_a.shape[0])
    out = np.full(n_q, -1, dtype=np.int64)
    tol_f = float(tol)
    if n_ref == 0 or n_q == 0 or not math.isfinite(tol_f) or tol_f <= 0.0:
        return out
    if tol_f > 0.5:
        out[:] = 0
        return out

    period = max(1, min(1 << 20, int(math.floor(1.0 / (tol_f * (1.0 + 1.0e-9))))))
    if period < 3 or n_ref <= 32:
        chunk_q = max(1, min(2048, 524_288 // max(1, n_ref)))
        for start in range(0, n_q, chunk_q):
            end = min(start + chunk_q, n_q)
            d = ref_a[None, :, :] - q_a[start:end, None, :]
            d -= np.rint(d)
            hits = np.max(np.abs(d), axis=2) < tol_f
            has_hit = np.any(hits, axis=1)
            if np.any(has_hit):
                out[start:end][has_hit] = np.argmax(hits[has_hit], axis=1)
        return out

    ref_w = np.mod(ref_a, 1.0)
    q_w = np.mod(q_a, 1.0)
    p64 = np.int64(period)
    p2 = p64 * p64

    ref_cell = np.floor(ref_w * float(period)).astype(np.int64) % p64
    q_cell = np.floor(q_w * float(period)).astype(np.int64) % p64

    ref_keys = ref_cell[:, 0] * p2 + ref_cell[:, 1] * p64 + ref_cell[:, 2]
    order = np.argsort(ref_keys, kind="stable")
    sorted_keys = ref_keys[order]
    uniq_keys, starts, counts = np.unique(
        sorted_keys, return_index=True, return_counts=True
    )
    n_uniq = int(uniq_keys.size)

    best = np.full(n_q, n_ref, dtype=np.int64)
    for dx in (-1, 0, 1):
        cx = (q_cell[:, 0] + dx) % p64
        for dy in (-1, 0, 1):
            cy = (q_cell[:, 1] + dy) % p64
            cxy = cx * p2 + cy * p64
            for dz in (-1, 0, 1):
                nkeys = cxy + (q_cell[:, 2] + dz) % p64
                pos = np.searchsorted(uniq_keys, nkeys)
                in_bounds = pos < n_uniq
                safe_pos = np.where(in_bounds, pos, 0)
                hit_q = np.flatnonzero(in_bounds & (uniq_keys[safe_pos] == nkeys))
                if hit_q.size == 0:
                    continue
                bucket_idx = pos[hit_q]
                b_starts = starts[bucket_idx]
                b_counts = counts[bucket_idx]
                total_pairs = int(b_counts.sum())
                if total_pairs == 0:
                    continue
                q_rep = np.repeat(hit_q, b_counts)
                cum = np.cumsum(b_counts)
                intra = np.arange(total_pairs, dtype=np.int64) - np.repeat(cum - b_counts, b_counts)
                cand_j = order[np.repeat(b_starts, b_counts) + intra]
                d = ref_a[cand_j] - q_a[q_rep]
                d -= np.rint(d)
                ok = np.max(np.abs(d), axis=1) < tol_f
                if np.any(ok):
                    np.minimum.at(best, q_rep[ok], cand_j[ok])

    found = best < n_ref
    out[found] = best[found]
    return out


def _plan_two_component_evidence(
    kpoints: np.ndarray,
    sym_mats_k: np.ndarray,
    weights: np.ndarray,
    *,
    max_k: int,
    tol: float = 1.0e-7,
) -> list[_TRSEvidence]:
    """Choose raw, spatial-only, and TRIM comparisons.

    Every row is a spatial partner: the check runs only when QE types every
    row unitary (:func:`qe_trs_off_reason`).
    """
    kpts = np.asarray(kpoints, dtype=np.float64)
    spatial = np.asarray(sym_mats_k, dtype=np.int64)
    nk = int(kpts.shape[0])
    n_sym = int(spatial.shape[0])
    candidates: list[_TRSEvidence] = []
    if nk == 0:
        return candidates

    neg_kpts = -kpts
    raw_hits = _periodic_first_match_linf(kpts, neg_kpts, tol)
    unmatched: list[int] = []
    for i in range(nk):
        hit_j = int(raw_hits[i])
        if hit_j >= 0:
            if hit_j == i:
                candidates.append(_TRSEvidence("trim", i, hit_j))
            elif i < hit_j:
                candidates.append(_TRSEvidence("raw-pair", i, hit_j))
        else:
            unmatched.append(i)

    if unmatched and n_sym > 0:
        # Layout (nk, n_sym, 3) -> flat = j * n_sym + s so ascending flat index
        # matches the exact (smallest j, smallest s) search order.
        imgs = np.einsum("sij,kj->ksi", spatial, kpts).reshape(nk * n_sym, 3)
        unmatched_arr = np.asarray(unmatched, dtype=np.int64)
        sp_hits = _periodic_first_match_linf(imgs, neg_kpts[unmatched_arr], tol)
        for u_idx, i in enumerate(unmatched):
            flat = int(sp_hits[u_idx])
            if flat >= 0:
                j, s = divmod(flat, n_sym)
                candidates.append(_TRSEvidence("spatial-pair", i, j, s))

    priority = {"raw-pair": 0, "spatial-pair": 1, "trim": 2}
    candidates.sort(key=lambda e: (
        -float(weights[e.source]), priority[e.kind], e.source,
        e.target_raw, -1 if e.spatial_op is None else e.spatial_op))
    return candidates if max_k <= 0 else candidates[:max_k]


def _evidence_partition(loader) -> tuple[int, int]:
    """``(rank, world)`` over which the evidence items are dealt.

    Only a loader constructed with a mesh spanning every process is known to
    be opened by all of them together (its ``load`` is itself collective).  A
    mesh-less loader may be opened by one rank alone -- ``file_io.qp_wfn``
    does so for its rank-0 writer -- so it keeps the serial sweep and issues
    no collective.
    """
    mesh = getattr(loader, "_mesh", None)
    if mesh is None:
        return 0, 1
    import jax
    world = int(jax.process_count())
    if world <= 1:
        return 0, 1
    owners = {int(d.process_index)
              for d in np.asarray(mesh.devices).reshape(-1)}
    if len(owners) != world:
        return 0, 1
    return int(jax.process_index()), world


_TRS_KV_SEQ = itertools.count()


def _kv_wait(client, key: str) -> bytes:
    """Wait without a short deadline on a JAX coordination KV key."""
    while True:
        try:
            return client.blocking_key_value_get_bytes(key, 60_000)
        except Exception as exc:                              # noqa: BLE001
            text = str(exc).upper()
            if (isinstance(exc, TimeoutError) or "DEADLINE" in text
                    or "TIMED OUT" in text or "TIMEOUT" in text):
                continue
            raise


def _kv_gather_process_rows(row: np.ndarray, world: int) -> np.ndarray | None:
    """Gather tiny float64 rows via JAX's host KV store (zero XLA compile / GPU clique)."""
    import jax
    from jax._src.distributed import global_state

    client = getattr(global_state, "client", None)
    if client is None or not hasattr(client, "key_value_dir_get_bytes"):
        return None
    rank = int(jax.process_index())
    prefix = f"lorrax/symmetry_maps/trs_gather/v1/{next(_TRS_KV_SEQ)}"
    payload = np.ascontiguousarray(row, dtype=np.float64).tobytes()
    client.key_value_set_bytes(f"{prefix}/rank/{rank}", payload)
    if client.key_value_increment(f"{prefix}/arrived", 1) == world:
        client.key_value_set_bytes(f"{prefix}/complete", b"1")
    if rank == 0:
        _kv_wait(client, f"{prefix}/complete")
        recs: list[bytes | None] = [None] * world
        for name, val in client.key_value_dir_get_bytes(f"{prefix}/rank"):
            tail = name.rsplit("/", 1)[-1]
            if tail.isdigit() and int(tail) < world:
                recs[int(tail)] = val
        if any(r is None for r in recs):
            raise RuntimeError(
                f"2c-TRS host gather missing rank record(s) under {prefix}")
        combined = b"".join(recs)                             # type: ignore[arg-type]
        client.key_value_set_bytes(f"{prefix}/result", combined)
        _kv_wait(client, f"{prefix}/read/complete")
        try:
            client.key_value_delete(prefix)
        except Exception:                                     # noqa: BLE001
            pass
    else:
        combined = _kv_wait(client, f"{prefix}/result")
        if client.key_value_increment(f"{prefix}/read/arrived", 1) == world - 1:
            client.key_value_set_bytes(f"{prefix}/read/complete", b"1")
    return np.frombuffer(combined, dtype=np.float64).copy().reshape(world, row.size)


def _gather_process_rows(row: np.ndarray, world: int) -> np.ndarray:
    """``(world, n)`` float64 rows, one per process (host KV store at P > 1)."""
    row = np.asarray(row, dtype=np.float64).reshape(-1)
    if world <= 1:
        return row[None, :]
    gathered = _kv_gather_process_rows(row, world)
    if gathered is not None:
        return gathered
    import jax
    from jax.experimental import multihost_utils
    local = jax.device_put(row, jax.local_devices()[0])
    rows = np.asarray(multihost_utils.process_allgather(local),
                      dtype=np.float64)
    return rows.reshape(world, row.size)


def _merge_process_evidence(row: np.ndarray, world: int) -> np.ndarray:
    """Elementwise max over processes of a non-negative evidence row.

    Every entry is filled by exactly one process and is zero elsewhere, so the
    max returns the owner's value bit for bit.  It is one all-gather of a few
    dozen doubles.
    """
    return _gather_process_rows(row, world).max(axis=0)


def _raw_ibz_psi_k(loader, ik: int, nb: int, *, b_lo: int = 0) -> np.ndarray:
    """Read one raw stored coefficient slab as ``(band,spinor,G)``."""
    if hasattr(loader, 'sync_read_staging'):
        loader.sync_read_staging()
    ds = loader._file["wfns/coeffs"]
    start = int(loader.kpt_starts[int(ik)])
    ngk = int(loader.ngk[int(ik)])
    raw = ds[int(b_lo):int(nb), :, start:start + ngk, :]
    return raw[..., 0] + 1j * raw[..., 1]


def _theta_overlap(
    source: np.ndarray,
    source_g: np.ndarray,
    source_k: np.ndarray,
    target: np.ndarray,
    target_g: np.ndarray,
    target_k: np.ndarray,
) -> np.ndarray:
    """Return ``<target_a|Theta source_b>`` with ``Theta=i sigma_y K``."""
    src = np.asarray(source, dtype=np.complex128)
    dst = np.asarray(target, dtype=np.complex128)
    if src.ndim != 3 or dst.ndim != 3 or src.shape[1] != 2 or dst.shape[1] != 2:
        raise ValueError("2c TRS overlap requires (band,2,G) coefficients")
    if src.shape[0] != dst.shape[0]:
        raise ValueError("source and target occupation supports differ")

    shift_f = np.asarray(source_k) + np.asarray(target_k)
    shift = np.rint(shift_f).astype(np.int64)
    if np.max(np.abs(shift_f - shift)) > 1.0e-7:
        raise ValueError(
            "TRS target is not reciprocal-equivalent to -k_source: "
            f"k_source+k_target={shift_f.tolist()}")

    tg = np.asarray(target_g, dtype=np.int64)
    sg_wanted = -np.asarray(source_g, dtype=np.int64) - shift[None, :]
    if tg.shape[0] == 0 or sg_wanted.shape[0] == 0:
        return np.zeros((dst.shape[0], src.shape[0]), dtype=np.complex128)

    _G_OFF = np.int64(1 << 20)
    if (int(np.max(np.abs(tg))) < (1 << 20)
            and int(np.max(np.abs(sg_wanted))) < (1 << 20)):
        tkeys = (((tg[:, 0] + _G_OFF) << np.int64(42))
                 | ((tg[:, 1] + _G_OFF) << np.int64(21))
                 | (tg[:, 2] + _G_OFF))
        skeys = (((sg_wanted[:, 0] + _G_OFF) << np.int64(42))
                 | ((sg_wanted[:, 1] + _G_OFF) << np.int64(21))
                 | (sg_wanted[:, 2] + _G_OFF))
        order = np.argsort(tkeys, kind="stable")
        tkeys_sorted = tkeys[order]
        pos = np.searchsorted(tkeys_sorted, skeys, side="right") - 1
        in_bounds = pos >= 0
        safe_pos = np.where(in_bounds, pos, 0)
        matched = in_bounds & (tkeys_sorted[safe_pos] == skeys)
        si = np.flatnonzero(matched).astype(np.int64)
        ti = order[safe_pos[matched]].astype(np.int64)
    else:
        target_lookup = {tuple(int(v) for v in g): i for i, g in enumerate(tg)}
        src_rows: list[int] = []
        dst_rows: list[int] = []
        for ig, g in enumerate(sg_wanted):
            jg = target_lookup.get(tuple(int(v) for v in g))
            if jg is not None:
                src_rows.append(ig)
                dst_rows.append(jg)
        si = np.asarray(src_rows, dtype=np.int64)
        ti = np.asarray(dst_rows, dtype=np.int64)

    if si.size == 0:
        return np.zeros((dst.shape[0], src.shape[0]), dtype=np.complex128)

    return _theta_gemm(dst, src, ti, si)


_THETA_G_BLOCK = 16384


def _theta_on_device() -> bool:
    try:
        import jax
        return bool(jax.config.jax_enable_x64)
    except Exception:
        return False


def _theta_gemm(dst, src, ti, si) -> np.ndarray:
    """``conj(dst↑)·(Θsrc)↑ᵀ + conj(dst↓)·(Θsrc)↓ᵀ`` over the matched G rows.

    Two (n_occ × N_G × n_occ) complex GEMMs: ~2 TFLOP at 816 bands and
    183k G, about 50 s in single-threaded host BLAS (the runtime pins
    OpenBLAS to one thread).  They run on the local JAX device (a GPU, or
    XLA:CPU's threaded dot) when x64 is on, as ONE compiled program over
    zero-padded G blocks of fixed width, so every item and every process
    use the same executable (:func:`_warm_theta_gemm`); NumPy otherwise.
    """
    if not _theta_on_device():
        return (np.conj(dst[:, 0, ti]) @ np.conj(src[:, 1, si]).T
                - np.conj(dst[:, 1, ti]) @ np.conj(src[:, 0, si]).T)
    import jax
    import jax.numpy as jnp
    device = jax.local_devices()[0]
    with jax.default_device(device):
        acc = jnp.zeros((dst.shape[0], src.shape[0]), dtype=jnp.complex128)
    step = _theta_block()
    for lo in range(0, ti.size, _THETA_G_BLOCK):
        t, s = ti[lo:lo + _THETA_G_BLOCK], si[lo:lo + _THETA_G_BLOCK]
        blocks = []
        for x in (dst[:, 0, t], src[:, 1, s], dst[:, 1, t], src[:, 0, s]):
            pad = np.zeros((x.shape[0], _THETA_G_BLOCK), dtype=np.complex128)
            pad[:, :x.shape[1]] = x
            blocks.append(jax.device_put(pad, device))
        acc = step(acc, *blocks)
    return np.asarray(acc)


def _warm_theta_gemm(n_rows: int) -> None:
    """Compile the device overlap program on every process (zeros input)."""
    if _theta_on_device():
        import jax
        import jax.numpy as jnp
        device = jax.local_devices()[0]
        with jax.default_device(device):
            acc = jnp.zeros((int(n_rows), int(n_rows)), dtype=jnp.complex128)
        zero = jax.device_put(np.zeros((int(n_rows), _THETA_G_BLOCK),
                                       dtype=np.complex128), device)
        _theta_block()(acc, zero, zero, zero, zero).block_until_ready()


_THETA_BLOCK = None


def _theta_block():
    global _THETA_BLOCK
    if _THETA_BLOCK is None:
        import jax
        import jax.numpy as jnp
        _THETA_BLOCK = jax.jit(
            lambda acc, d_up, s_dn, d_dn, s_up: (
                acc + jnp.conj(d_up) @ jnp.conj(s_dn).T
                - jnp.conj(d_dn) @ jnp.conj(s_up).T),
            donate_argnums=(0,))
    return _THETA_BLOCK


def occupation_operator_residual(
    overlap: np.ndarray,
    target_occupations: np.ndarray,
    source_occupations: np.ndarray,
    contraction: int = 1,
) -> tuple[float, float]:
    """Distance between target and time-reversed one-particle densities.

    ``contraction`` is the length of the dot products behind ``overlap``
    (spinor x G).  Their roundoff grows like sqrt(length) eps, so the
    negative-distance guard scales with it: at 816 occupied spinor bands and
    2 x 229k coefficients, overlaps from rows orthonormal to 1e-13 gave
    -5e-10 (host BLAS) and -1.3e-9 (GPU), above the length-blind bound
    128 eps denom = 4.6e-11, and time reversal was switched off.
    """
    M = np.asarray(overlap, dtype=np.complex128)
    ft = np.asarray(target_occupations, dtype=np.float64).reshape(-1)
    fs = np.asarray(source_occupations, dtype=np.float64).reshape(-1)
    if M.shape != (ft.size, fs.size):
        raise ValueError(
            f"overlap shape {M.shape} does not match occupations "
            f"({ft.size}, {fs.size})")
    if not (np.all(np.isfinite(ft)) and np.all(np.isfinite(fs))):
        raise ValueError("occupations must be finite")
    denom = float(np.dot(ft, ft) + np.dot(fs, fs))
    if denom <= np.finfo(np.float64).tiny:
        raise ValueError("empty occupied one-particle density operator")
    cross = float(np.einsum(
        "a,b,ab->", ft, fs, np.abs(M) ** 2, optimize=True))
    distance2 = denom - 2.0 * cross
    roundoff = (128.0 * np.finfo(np.float64).eps * max(1.0, denom)
                * np.sqrt(max(1, int(contraction))))
    if distance2 < -roundoff:
        raise ValueError(
            "negative density-operator distance: coefficient rows are not "
            f"orthonormal enough for the overlap identity ({distance2:.3e})")
    residual = float(np.sqrt(max(0.0, distance2) / denom))
    singular = np.linalg.svd(M, compute_uv=False)
    return residual, (float(np.min(singular)) if singular.size else 0.0)


def _classify_trs_evidence(
    evidence: list[_TRSEvidence], residuals: list[float], *, tol_trs: float,
) -> tuple[bool, str]:
    """``(failed, basis)``: the failing evidence kind, else the strongest measured."""
    if len(evidence) != len(residuals):
        raise ValueError("TRS evidence and residual counts differ")
    for kind in ("raw-pair", "trim", "spatial-pair"):
        if any(e.kind == kind and r > tol_trs for e, r in zip(evidence, residuals)):
            return True, f"{kind}-falsified"
    kinds = {e.kind for e in evidence}
    return False, next((k for k in ("raw-pair", "spatial-pair", "trim") if k in kinds),
                       "no-evidence")


def _empty_report(
    loader,
    *,
    basis: str,
    message: str,
    tol_trs: float,
    nspin: int,
    nspinor: int,
    conclusive: bool,
    trs_holds: bool = True,
) -> DensitySymmetryReport:
    return DensitySymmetryReport(
        trs_holds=bool(trs_holds), trs_basis=basis, m_rel=None,
        m_rel_total=None,
        trs_coverage=0.0, tol_trs=tol_trs, trs_implied_by_mesh=None,
        spatial_ops_ok=True, spatial_residual=np.zeros(0),
        spatial_untested=(), spatial_failed=(), tol_spatial=float("nan"),
        charge=float("nan"), charge_expected=float("nan"),
        charge_rel_err=0.0, rho_min_rel=0.0, invariants_ok=True,
        manifold_gap=float("nan"),
        path=str(getattr(loader, "path", getattr(loader, "_path", "<wfn>"))),
        nocc=0, nspin=nspin, nspinor=nspinor, n_k_used=0,
        n_k_total=int(getattr(loader, "nkpts", 0)), subsampled=False,
        fft_grid=tuple(int(v) for v in getattr(loader, "fft_grid", ())),
        seconds=0.0, messages=(message,),
        method="occupied-density-subspace", conclusive=conclusive,
    )


def _check_two_component_trs(
    loader,
    *,
    tol_trs: float,
    max_k: int,
    nocc: int | None,
) -> DensitySymmetryReport:
    t0 = time.perf_counter()
    if loader is not None:
        # Materialize lazy collective raw-G storage unconditionally on every
        # rank before entering the round-robin evidence loop (at P > len(evidence),
        # idle ranks would otherwise skip _gvecs_raw and deadlock in
        # rank0_read_payload).
        getattr(loader, "_gvecs_raw", None)
    kpoints = np.asarray(loader.kpoints, dtype=np.float64)
    weights = np.asarray(loader.kweights, dtype=np.float64)
    if weights.shape != (kpoints.shape[0],) or not np.all(np.isfinite(weights)):
        raise ValueError("WFN k weights are missing or non-finite")
    weight_norm = float(np.sum(weights))
    if weight_norm <= 0.0:
        raise ValueError("WFN k weights have non-positive sum")

    stop = int(loader.physical_density_band_stop if nocc is None else nocc)
    stop = max(1, min(stop, int(loader.nbands)))
    occupations = np.asarray(
        loader.physical_density_occupations(k="file", unit_as_none=False),
        dtype=np.float64)[:, :stop]
    ntran = int(getattr(loader, "ntran", 1) or 1)
    spatial = np.asarray(loader.sym_matrices, dtype=np.int64)[:ntran]
    sym_mats_k = spatial.transpose(0, 2, 1)
    evidence = _plan_two_component_evidence(
        kpoints, sym_mats_k, weights, max_k=max_k)

    raw_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    t_io = 0.0

    def raw(ik: int) -> tuple[np.ndarray, np.ndarray]:
        nonlocal t_io
        if ik not in raw_cache:
            tic = time.perf_counter()
            coeff = _raw_ibz_psi_k(loader, ik, stop)
            start = int(loader.kpt_starts[ik])
            ngk = int(loader.ngk[ik])
            gvec = np.asarray(loader._gvecs_raw[start:start + ngk],
                              dtype=np.int64)
            t_io += time.perf_counter() - tic
            raw_cache[ik] = (coeff, gvec)
        return raw_cache[ik]

    operator_tables = None

    def measure(item: _TRSEvidence) -> tuple[float, float, float]:
        """``(residual, min singular value, overlap seconds)`` of one item."""
        nonlocal operator_tables
        source, source_g = raw(item.source)
        if item.kind == "spatial-pair":
            if operator_tables is None:
                from symmetry_maps.maps import build_spatial_operator_tables
                operator_tables = build_spatial_operator_tables(loader)
            from symmetry_maps.maps import unfold_psi
            s = int(item.spatial_op)
            if not 0 <= s < ntran:
                raise AssertionError("antiunitary row entered 2c TRS evidence")
            target_raw, target_raw_g = raw(item.target_raw)
            target = unfold_psi(
                target_raw, sym_idx=s, g_kbar=target_raw_g,
                sym_mats_k=operator_tables.sym_mats_k,
                translations=operator_tables.translations,
                U_spinor_spatial=operator_tables.U_spinor)
            S = np.asarray(operator_tables.sym_mats_k[s], dtype=np.int64)
            target_k = -np.asarray(kpoints[item.source], dtype=np.float64)
            sk = S @ np.asarray(kpoints[item.target_raw], dtype=np.float64)
            kg0_f = target_k - sk
            kg0 = np.rint(kg0_f).astype(np.int64)
            if np.max(np.abs(kg0_f - kg0)) > 1.0e-7:
                raise ValueError("spatial TRS partner has non-integer umklapp")
            target_g = np.einsum(
                "ij,gj->gi", S, target_raw_g, optimize=True) - kg0
        else:
            target, target_g = raw(item.target_raw)
            target_k = np.asarray(kpoints[item.target_raw], dtype=np.float64)

        tic = time.perf_counter()
        overlap = _theta_overlap(
            source, source_g, kpoints[item.source],
            target, target_g, target_k)
        residual, min_singular = occupation_operator_residual(
            overlap, occupations[item.target_raw], occupations[item.source],
            contraction=2 * int(np.shape(source)[-1]))
        return residual, min_singular, time.perf_counter() - tic

    # Items are dealt round-robin; each process reads only its own k pairs.
    rank, world = _evidence_partition(loader)
    # Every process compiles the one device overlap program here, whether or
    # not it owns an evidence item, so the compile sequence stays rank-uniform.
    _warm_theta_gemm(stop)
    n_items = len(evidence)
    residual_row = np.zeros(n_items, dtype=np.float64)
    singular_row = np.zeros(n_items, dtype=np.float64)
    covered_row = np.zeros(kpoints.shape[0], dtype=np.float64)
    t_overlap = 0.0
    local_error = None
    for index, item in enumerate(evidence):
        if index % world != rank:
            continue
        try:
            residual, min_singular, seconds = measure(item)
        except Exception as exc:     # every process must still reach the merge
            local_error = exc
            break
        finally:
            raw_cache.clear()
        t_overlap += seconds
        residual_row[index] = residual
        singular_row[index] = min_singular
        covered_row[item.source] = 1.0
        covered_row[item.target_raw] = 1.0

    # Error severity code merged via max: 0 = ok, 1 = non-GATE error, 2 = GATE error.
    # Preserving the GATE tier guarantees peers also re-raise under mode="warn"
    # instead of swallowing the failure while the failing rank aborts.
    err_code = (
        0.0 if local_error is None
        else (2.0 if str(local_error).startswith("GATE ") else 1.0)
    )
    merged = _merge_process_evidence(np.concatenate([
        residual_row, singular_row, covered_row, [err_code]]), world)
    if merged[-1] >= 2.0:
        if local_error is not None and str(local_error).startswith("GATE "):
            raise local_error
        if local_error is not None:
            raise RuntimeError(
                "GATE trs_peer_failure: 2c TRS evidence measurement raised a "
                "GATE error on another process (and failed locally with "
                f"{local_error!r})") from local_error
        raise RuntimeError(
            "GATE trs_peer_failure: 2c TRS evidence measurement failed with a "
            "GATE error on another process; that process raised the exception "
            "itself")
    if local_error is not None:
        raise local_error
    if merged[-1] > 0.0:
        raise RuntimeError(
            "2c TRS evidence measurement failed on another process; that "
            "process raised the exception itself")
    residuals = [float(v) for v in merged[:n_items]]
    singular_values = [float(v) for v in merged[n_items:2 * n_items]]
    covered = merged[2 * n_items:-1] > 0.0
    counts = {"raw-pair": 0, "spatial-pair": 0, "trim": 0}
    for item in evidence:
        counts[item.kind] += 1

    max_residual = max(residuals, default=None)
    min_singular = min(singular_values, default=None)
    failed, basis = _classify_trs_evidence(evidence, residuals, tol_trs=tol_trs)
    # QE's m = 0 (do_magnetization false) makes Theta exact, so a falsified
    # Kramers pair is an inconsistent WFN.  A moment 0 < m < 1e-4 muB/cell
    # breaks Theta at ~Delta/gap and QE did not TR-reduce that mesh, and a
    # spatial-pair failure may be the unfold's: both take TRS off, loudly.
    messages = ()
    if failed:
        m = loader.resolve_qe_symmetry().scf_absolute_magnetization
        message = (f"the WFN fails the TRS guard ({basis}, residual "
                   f"{max_residual:.3e} > {tol_trs:.1e}) for "
                   f"{getattr(loader, 'path', '<wfn>')}")
        if m == 0.0 and basis != "spatial-pair-falsified":
            raise RuntimeError(
                "GATE trs_qe_nonmagnetic_wfn_consistent: QE reports no t_rev "
                f"row and m = 0, but {message}.")
        messages = (f"TRS off: SCF |m| = {m:.1e} muB/cell and {message}.",)
    if basis == "no-evidence":
        messages = (
            "no TRS k-point evidence pairs available to verify time-reversal symmetry",
        )
    charge_expected = float(getattr(loader, "num_electrons", np.nan))
    n_used = int(np.count_nonzero(covered))
    return DensitySymmetryReport(
        trs_holds=not failed, trs_basis=basis,
        m_rel=max_residual, m_rel_total=None,
        trs_coverage=float(np.sum(weights[covered]) / weight_norm),
        tol_trs=tol_trs, trs_implied_by_mesh=None,
        spatial_ops_ok=True, spatial_residual=np.zeros(0),
        spatial_untested=(), spatial_failed=(), tol_spatial=float("nan"),
        charge=charge_expected, charge_expected=charge_expected,
        charge_rel_err=0.0, rho_min_rel=0.0, invariants_ok=True,
        manifold_gap=float("nan"),
        path=str(getattr(loader, "path", getattr(loader, "_path", "<wfn>"))),
        nocc=stop, nspin=1, nspinor=2, n_k_used=n_used,
        n_k_total=int(kpoints.shape[0]), subsampled=bool(n_used < kpoints.shape[0]),
        fft_grid=tuple(int(v) for v in loader.fft_grid),
        seconds=time.perf_counter() - t0, seconds_io=t_io,
        seconds_quad=t_overlap, messages=messages,
        method="occupied-density-subspace",
        subspace_residual=max_residual,
        min_overlap_singular_value=min_singular,
        evidence_counts=tuple((kind, counts[kind]) for kind in
                              ("raw-pair", "spatial-pair", "trim")),
        conclusive=(basis != "no-evidence"),
    )


def qe_trs_off_reason(loader) -> str | None:
    """Why QE's data says TRS is broken or unknown, or None when it holds."""
    binding = (loader.resolve_qe_symmetry()
               if hasattr(loader, "resolve_qe_symmetry") else None)
    if binding is None:
        return ("no authenticated QE data-file-schema.xml; WFN.h5 does not "
                "say whether the reference is magnetic")
    if binding.n_antiunitary:
        return (f"QE types {binding.n_antiunitary} operation(s) t_rev = 1, "
                "so Theta is not a symmetry")
    m = binding.scf_absolute_magnetization
    if m is None:
        return ("no SCF schema whose charge density matches the bound .save; "
                "the absolute magnetization is unknown")
    if not m < TOL_ABS_MAGNETIZATION:
        return (f"SCF absolute magnetization {m:.3e} muB/cell >= "
                f"{TOL_ABS_MAGNETIZATION:.0e}")
    return None


def check_spinor_reference_trs(
    loader,
    *,
    tol_trs: float | None = None,
    max_k: int | None = None,
    nocc: int | None = None,
) -> DensitySymmetryReport:
    """Check a two-component DFT reference before antiunitary unfolding."""
    tol = TOL_TRS if tol_trs is None else float(tol_trs)
    cap = MAX_K_DEFAULT if max_k is None else int(max_k)
    nspin = int(getattr(loader, "nspin", 1) or 1)
    nspinor = int(getattr(loader, "nspinor", 1) or 1)
    if (nspin, nspinor) != (1, 2):
        return _empty_report(
            loader, basis="not-2c",
            message=("DFT reference TRS check is intentionally limited to "
                     "nspin=1, nspinor=2 wavefunctions."),
            tol_trs=tol, nspin=nspin, nspinor=nspinor, conclusive=True)
    reason = qe_trs_off_reason(loader)
    if reason is not None:
        return _empty_report(
            loader, basis="qe-magnetic", message=f"TRS off: {reason}.",
            tol_trs=tol, nspin=nspin, nspinor=nspinor, conclusive=True,
            trs_holds=False)
    return _check_two_component_trs(
        loader, tol_trs=tol, max_k=cap, nocc=nocc)


check_density_symmetries = check_spinor_reference_trs


_CACHE: dict[tuple, DensitySymmetryReport] = {}


# ---------------------------------------------------------------------------
# Cross-process stamp
# ---------------------------------------------------------------------------

def _stamp_dir():
    from lxkit import user_cache_dir
    return user_cache_dir("wfn_trs")


_CODE_KEY: list = []


def _code_key() -> str:
    """SHA-256 (16 hex) of this module's source: a changed measurement misses."""
    if not _CODE_KEY:
        try:
            with open(__file__, "rb") as handle:
                _CODE_KEY.append(hashlib.sha256(handle.read()).hexdigest()[:16])
        except OSError:
            _CODE_KEY.append("unreadable")
    return _CODE_KEY[0]


def _report_digest(report_json: dict) -> str:
    return hashlib.sha256(json.dumps(report_json, sort_keys=True).encode()).hexdigest()


def _report_values_ok(report: DensitySymmetryReport) -> bool:
    """The fields a hit hands downstream have the types and range a measurement gives."""
    cov = report.trs_coverage
    return (isinstance(report.trs_holds, bool) and isinstance(report.conclusive, bool)
            and isinstance(report.spatial_ops_ok, bool)
            and isinstance(report.invariants_ok, bool)
            and isinstance(cov, (int, float)) and 0.0 <= float(cov) <= 1.0)


def _content_digest(loader) -> str:
    """SHA-256 over named header arrays and bounded raw-G dataset slices.

    Serialization matches the historical contiguous-array bytes, including
    dtype byte order and the shape label. Streaming raw G vectors avoids
    materializing all stored k rows merely to validate the TRS stamp.
    """
    if hasattr(loader, 'sync_read_staging'):
        loader.sync_read_staging()
    h = hashlib.sha256()
    for name in _STAMP_FIELDS:
        source = getattr(loader, name)
        if (name == '_gvecs_raw' and not isinstance(source, np.ndarray)
                and hasattr(source, 'shape') and hasattr(source, 'dtype')):
            shape = tuple(int(n) for n in source.shape)
            dtype = np.dtype(source.dtype)
            h.update(f"{name}|{dtype.str}|{shape}|".encode())
            row_bytes = dtype.itemsize * int(np.prod(shape[1:]))
            rows = max(1, (8 << 20) // max(1, row_bytes))
            for first in range(0, shape[0], rows):
                block = np.ascontiguousarray(np.asarray(source[first:first+rows]))
                if block.size:
                    h.update(memoryview(block).cast('B'))
        else:
            value = np.ascontiguousarray(np.asarray(source))
            h.update(f"{name}|{value.dtype.str}|{value.shape}|".encode())
            if value.size:
                h.update(memoryview(value).cast('B'))
    return h.hexdigest()


def _stamp_identity(loader, nocc: int, tol_trs: float,
                    max_k: int) -> dict | None:
    """The stamp key, or ``None`` when the file cannot be identified."""
    if loader is not None:
        try:
            # Materialize lazy collective raw-G storage unconditionally before
            # os.stat so a rank-local stat miss cannot skip _content_digest's
            # collective broadcast.
            getattr(loader, "_gvecs_raw", None)
        except (AttributeError, OSError, TypeError, ValueError):
            return None
    try:
        path = os.path.realpath(str(loader.path))
        st = os.stat(path)
        digest = _content_digest(loader)
    except (AttributeError, OSError, TypeError, ValueError):
        return None
    return {
        "qe_trs_off": qe_trs_off_reason(loader),
        "schema": _STAMP_SCHEMA, "algorithm": _ALGORITHM_VERSION,
        "code": _code_key(),
        "path": path, "size": int(st.st_size),
        "mtime_ns": int(st.st_mtime_ns), "inode": int(st.st_ino),
        "content_sha256": digest, "tol_trs": repr(float(tol_trs)),
        "max_k": int(max_k), "nocc": int(nocc),
    }


def _identity_digest(identity: dict) -> str:
    blob = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()


def _stamp_path(identity: dict):
    return _stamp_dir() / f"trs_{_identity_digest(identity)}.json"


def _is_measured(report: DensitySymmetryReport) -> bool:
    """A completed 2c measurement: not a failed run, not the trivial arm."""
    return (report.method == "occupied-density-subspace"
            and report.trs_basis not in {"skipped", "not-2c"}
            and report.nspinor == 2)


def _report_to_json(report: DensitySymmetryReport) -> dict:
    out = {}
    for f in dataclasses.fields(report):
        value = getattr(report, f.name)
        if isinstance(value, np.ndarray):
            value = [float(v) for v in value.reshape(-1)]
        elif isinstance(value, tuple):
            value = [list(v) if isinstance(v, tuple) else v for v in value]
        out[f.name] = value
    return out


def _report_from_json(data: dict) -> DensitySymmetryReport:
    kwargs = {}
    for f in dataclasses.fields(DensitySymmetryReport):
        value = data[f.name]
        if f.name == "spatial_residual":
            value = np.asarray(value, dtype=np.float64)
        elif f.name == "evidence_counts":
            value = tuple((str(k), int(n)) for k, n in value)
        elif f.name in {"spatial_untested", "spatial_failed", "fft_grid"}:
            value = tuple(int(v) for v in value)
        elif f.name == "messages":
            value = tuple(str(v) for v in value)
        kwargs[f.name] = value
    return DensitySymmetryReport(**kwargs)


def _read_stamp(identity: dict | None):
    """``(report, path)`` for a valid stamp with this exact key, else None."""
    if identity is None:
        return None
    path = _stamp_path(identity)
    try:
        with open(path, encoding="utf-8") as handle:
            record = json.load(handle)
        if record.get("identity") != identity or not record.get("measured"):
            return None
        if record.get("report_sha256") != _report_digest(record["report"]):
            return None
        report = _report_from_json(record["report"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    if not _is_measured(report) or not _report_values_ok(report):
        return None
    return report, path


def _write_stamp(identity: dict | None,
                 report: DensitySymmetryReport) -> str | None:
    """Write the stamp atomically; only a completed measurement is written."""
    if identity is None or not _is_measured(report):
        return None
    from lxkit import atomic_write_bytes
    path = _stamp_path(identity)
    try:
        report_json = _report_to_json(report)
        text = json.dumps({"identity": identity, "measured": True,
                           "written_unix": time.time(),
                           "report": report_json,
                           "report_sha256": _report_digest(report_json)},
                          sort_keys=True)
        atomic_write_bytes(path, text.encode("utf-8"))
    except (OSError, TypeError, ValueError) as exc:
        warnings.warn(f"2c-TRS stamp not written at {path}: {exc!r}",
                      RuntimeWarning)
        return None
    _prune_stamps(path.parent)
    return str(path)


def _prune_stamps(directory) -> None:
    """Keep the newest ``_STAMP_KEEP // 2`` stamps once past ``_STAMP_KEEP``.

    A pruned stamp only costs one re-measurement.
    """
    try:
        entries = [e for e in os.scandir(directory)
                   if e.name.startswith("trs_") and e.name.endswith(".json")]
        if len(entries) <= _STAMP_KEEP:
            return
        entries.sort(key=lambda e: e.stat().st_mtime_ns)
        for entry in entries[:len(entries) - _STAMP_KEEP // 2]:
            os.unlink(entry.path)
    except OSError:
        pass


def _all_processes_hit(loader, hit, identity: dict | None) -> bool:
    """One branch for every process that shares the check's collective.

    The check all-gathers only for a loader whose mesh spans every process
    (:func:`_evidence_partition`); under that same condition every process
    all-gathers ``[hit, token]`` here, and the stamp is used only if all hit
    with the same key and payload.  Otherwise every process measures.
    """
    local = hit is not None
    _, world = _evidence_partition(loader)
    if world <= 1:
        return local
    token = hashlib.sha256(
        (_identity_digest(identity) if identity is not None else "none")
        .encode()
        + (json.dumps(_report_to_json(hit[0]), sort_keys=True).encode()
           if local else b"miss")).digest()
    words = [float(int.from_bytes(token[i:i + 3], "little"))
             for i in range(0, 24, 3)]
    rows = _gather_process_rows(np.asarray([float(local), *words]), world)
    return bool(np.all(rows[:, 0] == 1.0)
                and np.all(rows[:, 1:] == rows[0:1, 1:]))


def _qe_schema_cache_id(loader) -> tuple:
    req = getattr(loader, "_qe_schema_request", None)
    req_norm = None if req is None else os.path.realpath(str(req))
    two_component = (int(getattr(loader, "nspin", 1) or 1),
                     int(getattr(loader, "nspinor", 1) or 1)) == (1, 2)
    binding = getattr(loader, "qe_symmetry_binding", None)
    if binding is None and two_component and hasattr(loader, "resolve_qe_symmetry"):
        binding = loader.resolve_qe_symmetry()
    if binding is None:
        return (req_norm, None, None)
    schema_path = getattr(binding, "schema_path", None)
    return (
        req_norm,
        None if schema_path is None else os.path.realpath(str(schema_path)),
        getattr(binding, "schema_sha256", None),
    )


def _cache_key(loader, nocc: int, tol_trs: float, max_k: int) -> tuple:
    path = os.path.realpath(str(getattr(loader, "path", "")))
    try:
        st = os.stat(path)
        stamp = (int(st.st_mtime_ns), int(st.st_size))
    except OSError:
        stamp = (0, 0)
    # The collective world and resolved qe_schema identity are in the key:
    # a rank-0-only open (world 1) must not answer a later all-rank open, and
    # changing qe_schema on the same WFN.h5 must not return a stale verdict.
    return (path, *stamp, _ALGORITHM_VERSION, int(nocc), float(tol_trs),
            int(max_k), _evidence_partition(loader)[1],
            _qe_schema_cache_id(loader))


def _enforce_policy(
    report: DensitySymmetryReport,
    mode: str,
    *,
    announce: bool,
    note: str = "",
) -> None:
    if report.trs_basis == "not-2c":
        return
    strict_inconclusive = mode == "strict" and not report.conclusive
    if mode == "strict" and (not report.ok or strict_inconclusive):
        detail = "\n  ".join(report.messages)
        state = "INCONCLUSIVE" if not report.conclusive else "FAILED"
        raise RuntimeError(
            f"WFN two-component TRS check {state} for {report.path}:\n  "
            f"{detail}")
    if not announce:
        return
    if _is_reporting_process():
        _LOG.debug(report.summary() + note)
    if not report.ok:
        detail = "\n  ".join(report.messages)
        text = (f"WFN two-component TRS check FAILED for {report.path}:\n  "
                f"{detail}")
        warnings.warn(text, RuntimeWarning)


def cached_density_symmetry_check(loader) -> DensitySymmetryReport:
    """Cached entry point used by ``WfnLoader``: process cache, then stamp."""
    mode = trs_check_mode()
    tol = TOL_TRS
    max_k = MAX_K_DEFAULT
    nocc = int(loader.physical_density_band_stop)
    key = _cache_key(loader, nocc, tol, max_k)
    report = _CACHE.get(key)
    if report is not None:
        _enforce_policy(report, mode, announce=False)
        return report

    two_component = (int(getattr(loader, "nspin", 1) or 1),
                     int(getattr(loader, "nspinor", 1) or 1)) == (1, 2)
    t_stamp = time.perf_counter()
    identity = (_stamp_identity(loader, nocc, tol, max_k)
                if two_component else None)
    if two_component:
        hit = _read_stamp(identity)
        if _all_processes_hit(loader, hit, identity):
            # The receipt names this loader's path; the resolved file is
            # the same one (it is in the key).
            report = dataclasses.replace(hit[0], path=str(loader.path))
            _CACHE[key] = report
            _enforce_policy(
                report, mode, announce=True,
                note=(f" [stamp hit in {time.perf_counter() - t_stamp:.2f}s,"
                      f" not re-measured: {hit[1]}]"))
            return report

    try:
        report = check_spinor_reference_trs(
            loader, tol_trs=tol, max_k=max_k)
    except Exception as exc:
        if mode == "strict" or str(exc).startswith("GATE "):
            raise
        warnings.warn(
            "two-component TRS reference check failed to run on "
            f"{getattr(loader, 'path', '<wfn>')}: {exc!r}. Global time "
            "reversal is disabled because a failed measurement is not "
            "evidence that it holds.", RuntimeWarning)
        report = _empty_report(
            loader, basis="skipped", message=repr(exc), tol_trs=tol,
            nspin=int(getattr(loader, "nspin", 0) or 0),
            nspinor=int(getattr(loader, "nspinor", 0) or 0),
            conclusive=False, trs_holds=False)
    _CACHE[key] = report
    note = ""
    if two_component and _is_reporting_process():
        written = _write_stamp(identity, report)
        if written is not None:
            note = f" [stamp written {written}]"
    _enforce_policy(report, mode, announce=True, note=note)
    return report
