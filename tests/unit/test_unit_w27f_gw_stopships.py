"""Wave 27F Builder 1 unit tests: GWJAX, Screening, Distributed-LA & ROCm stop-ships.

Covers all 7 deliverables:
1. Host-direct / 1-q ``finalize_host_staged_gn_ppm_fit`` tail coarsening (0 B GPU
   monolithic restore, ``omega_out`` elimination, bit-exact parity vs
   ``_coarsen_gn_ppm_tail_mask_impl`` for both ``trs=True`` and ``trs=False``,
   full-BZ and q-wedge with non-trivial centroid permutations and star weights).
2. In-place chunked threaded ``gn_ppm.fit.b_odd_cpu`` (0 B extra full-tile RAM,
   ``< 1e-14`` parity vs reference formula, read-only defensive copy safety).
3. ``screening.py`` ``+2*M`` (``W0_gamma + W_probe_gamma``) & ``release_v=False`` /
   ``release_w0=False`` host accounting, Frontier ROCm 73k ``disk_backed_v`` trigger,
   and ``_probe_1q_d2h_overlap_allowed`` with ``anti_q`` when ``ordered=True``.
4. ``sigma_dispatch._static_sigma_channels`` passing ``QHostSpill`` /
   ``QirrOperator(values=QHostSpill)`` directly into bare exchange without calling
   ``restore_any_host_spill``.
5. ``mpa/sigma.py`` ``_SpilledPole4DSubtileSource._spill_field`` routed through
   ``collectives.write_q_host_slice`` (0 ``copy_to_host_async``) and
   ``_pre_subtile_faces`` / 1x1 ``"axis"`` compile gated off for ``host_staged``.
6. ``distrib_la._result_check`` rank-agreed ``verdict`` (``_all_ranks`` pmin) and
   ``live_negative`` (``_any_rank`` pmax) on a 4-device 2x2 CPU mesh.
7. Zero negative ``axis`` literals in ``jax.lax.all_gather`` across
   ``tangential_directions.py``, ``tangential_head.py``, ``tangential_reduction.py``.
"""
from __future__ import annotations

import ast
import inspect
import math
from pathlib import Path
from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


REPO_ROOT = Path(__file__).resolve().parents[2]


def _mesh2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _make_q_host_spill(arr_np: np.ndarray, sharding: NamedSharding, *, writable: bool = True):
    from common import collectives

    arr_dev = jax.device_put(arr_np, sharding)
    sp = collectives.spill_to_q_host(arr_dev, delete=True)
    if not writable:
        for slot in sp.q_shards:
            for buf in slot.values():
                buf.setflags(write=False)
    return sp


def _assemble_q_host_spill(sp, mesh: Mesh) -> np.ndarray:
    """Reassemble a P(None, 'x', 'y') QHostSpill on an emulated mesh into a full NumPy array."""
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    nq, n_mu, n_nu = sp.shape
    ml, nl = n_mu // px, n_nu // py
    out = np.empty((nq, n_mu, n_nu), dtype=sp.dtype)
    for q in range(nq):
        slot = sp.q_shards[q]
        for ix in range(px):
            for iy in range(py):
                d = mesh.devices[ix, iy]
                out[q, ix * ml:(ix + 1) * ml, iy * nl:(iy + 1) * nl] = slot[d][0]
    return out


# ---------------------------------------------------------------------------
# 1. Host-direct / 1-q finalize_host_staged_gn_ppm_fit tail coarsening
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("with_ties", [False, True])
def test_w27f_1_tail_coarsening_bit_exact_full_bz_no_monolithic_restore(
    monkeypatch, ordered: bool, with_ties: bool
):
    """Host-direct tail coarsening matches GPU _coarsen_gn_ppm_tail_mask_impl bit-exactly
    for both trs=True (ordered=False) and trs=False (ordered=True) with zero monolithic restore."""
    from common import collectives
    from gw import minimax_screening as ms

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    nq, n_mu = 4, 32  # 4 * 1024 = 4096 modes -> budget = 4096 // 500 = 8
    q_neg = np.array([0, 3, 2, 1], dtype=np.int32)

    rng = np.random.default_rng(27001 + (10 if ordered else 0) + (100 if with_ties else 0))
    om_np = rng.uniform(0.25, 4.0, size=(nq, n_mu, n_mu)).astype(np.float64)
    # Symmetrize orbits on most entries, break a few to exercise orbit-interior rejection!
    for q in range(nq):
        mq = int(q_neg[q])
        if mq >= q:
            base = 0.5 * (om_np[q] + om_np[q].T)
            om_np[q] = base
            om_np[mq] = base.copy()
    # Inject orbit-closed low & high tails + one non-orbit-closed outlier.
    for idx in [(0, 1), (0, 2), (1, 2)]:
        i, j = idx
        om_np[1, i, j] = om_np[1, j, i] = om_np[3, i, j] = om_np[3, j, i] = 1e-5 * (i + j + 1)
        om_np[0, i, j] = om_np[0, j, i] = 1e3 * (i + j + 1)
    # Non-orbit-closed outlier (only on q=1, not q=3) -> must be rejected by orbit interior!
    om_np[1, 5, 6] = 1e-9
    om_np[1, 6, 5] = 1e-9
    if with_ties:
        # Inject exact tie cluster near boundary to test use_le / use_ge parity.
        om_np[2, 0:4, 0:4] = 0.2500001
        om_np[2, 8:12, 8:12] = 3.9999999

    val_np = np.ones((nq, n_mu, n_mu), dtype=bool)
    val_np[0, 3, 4] = False
    om_np[0, 3, 4] = -2.0  # invalid negative
    val_np[2, 7, 7] = False
    om_np[2, 7, 7] = np.nan

    b_np = (rng.normal(size=(nq, n_mu, n_mu)) + 1j * rng.normal(size=(nq, n_mu, n_mu))).astype(np.complex128)
    a_odd_np = (
        (rng.normal(size=(nq, n_mu, n_mu)) + 1j * rng.normal(size=(nq, n_mu, n_mu))).astype(np.complex128)
        if ordered else None
    )
    z_probe = 0.0 + 1.25j
    fallback_omega = 1.5

    # Reference GPU/resident _coarsen_gn_ppm_tail_mask_impl (also tests omega_out fix!).
    om_dev = jax.device_put(om_np, sh)
    val_dev = jax.device_put(val_np, sh)
    (tail_ref, anchor_raw_ref, anchor_rep_ref, n_low_ref, n_high_ref,
     omin_ref, omax_ref, omega_out_ref) = ms._coarsen_gn_ppm_tail_mask_impl(
        om_dev, val_dev, q_neg, jnp.asarray(fallback_omega, jnp.float64),
        tail_divisor=ms.GN_PPM_EXTREME_TAIL_DIVISOR,
        xy_mesh=mesh,
    )
    # Verify _coarsen_gn_ppm_tail_mask (compute_omega_out=False) agrees bit-exactly with impl.
    (tail_m, anchor_m, n_low_m, n_high_m, omin_m, omax_m) = ms._coarsen_gn_ppm_tail_mask(
        om_dev, val_dev, q_neg, jnp.asarray(fallback_omega, jnp.float64),
        tail_divisor=ms.GN_PPM_EXTREME_TAIL_DIVISOR,
        xy_mesh=mesh,
    )
    np.testing.assert_array_equal(np.asarray(tail_m), np.asarray(tail_ref))
    assert float(anchor_m) == float(anchor_rep_ref)
    assert int(n_low_m) == int(n_low_ref)
    assert int(n_high_m) == int(n_high_ref)
    assert float(omin_m) == float(omin_ref)
    assert float(omax_m) == float(omax_ref)

    tail_ref_np = np.asarray(tail_ref)
    om_ref_np = np.asarray(omega_out_ref)
    anchor_ref_f = float(anchor_rep_ref)
    b_ref_np = b_np.copy()
    if np.any(tail_ref_np):
        b_ref_np[tail_ref_np] *= (anchor_ref_f / om_np[tail_ref_np])

    # Guard: monolithic GPU restore MUST NEVER be called during finalize_host_staged_gn_ppm_fit!
    def _forbid_restore(*args, **kwargs):
        raise AssertionError("Monolithic GPU restore of Omega_host/valid_host must not be called!")

    monkeypatch.setattr(collectives, "restore_q_host_spill_streaming", _forbid_restore)
    monkeypatch.setattr(collectives, "restore_any_host_spill", _forbid_restore)
    monkeypatch.setattr(collectives, "restore_q_host_spill", _forbid_restore)

    elig = val_np & np.isfinite(om_np) & (om_np > 0.0)
    om_h = _make_q_host_spill(om_np, sh)
    b_h = _make_q_host_spill(b_np, sh)
    val_h = _make_q_host_spill(val_np, sh)
    a_odd_h = _make_q_host_spill(a_odd_np, sh) if ordered else None

    om_out_h, b_out_h, b_odd_out_h, stats = ms.finalize_host_staged_gn_ppm_fit(
        om_h, b_h, val_h,
        a_odd_host=a_odd_h,
        z_probe=z_probe,
        fallback_omega=fallback_omega,
        n_valid=int(np.count_nonzero(elig)),
        omega_min_raw=float(om_np[elig].min()),
        omega_max_raw=float(om_np[elig].max()),
        coarsen_extreme_tails=True,
        ordered=ordered,
        q_neg_index=q_neg,
        xy_mesh=mesh,
        _chunk_bytes=2048,  # force multiple chunks + ThreadPoolExecutor!
    )

    assert stats["n_tail_low"] == int(n_low_ref)
    assert stats["n_tail_high"] == int(n_high_ref)
    assert stats["n_tail_low"] > 0 and stats["n_tail_high"] > 0
    assert stats["omega_min_after"] == float(omin_ref)
    assert stats["omega_max_after"] == float(omax_ref)
    assert stats["tail_anchor_omega"] == anchor_ref_f

    om_got = _assemble_q_host_spill(om_out_h, mesh)
    b_got = _assemble_q_host_spill(b_out_h, mesh)
    np.testing.assert_array_equal(om_got, om_ref_np)
    np.testing.assert_allclose(b_got, b_ref_np, rtol=0.0, atol=0.0)

    if ordered:
        d_ref = np.asarray(ms._gn_ppm_odd_residue(a_odd_np, om_ref_np, z_probe))
        d_got = _assemble_q_host_spill(b_odd_out_h, mesh)
        np.testing.assert_allclose(d_got, d_ref, rtol=1e-14, atol=1e-14)
        exp_ratio = float(np.max(np.abs(d_ref)) / np.max(np.abs(b_ref_np)))
        assert stats["odd_even_residue_ratio"] == pytest.approx(exp_ratio, rel=1e-14, abs=1e-14)
    else:
        assert b_odd_out_h is None
        assert stats["odd_even_residue_ratio"] is None


def test_w27f_1_tail_coarsening_bit_exact_q_wedge_with_centroid_perm(monkeypatch):
    """Host-direct 1-q orbit interior matches QirrOperator.minus_q_partner with non-trivial
    star weights and cross-shard centroid permutations, with zero monolithic restore."""
    from common import collectives
    from gw import minimax_screening as ms

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    n_wedge, n_mu = 3, 32
    q_star = np.array([1, 4, 2], dtype=np.int64)
    p_rows = np.array([0, 2, 1], dtype=np.int32)

    # Non-local involution centroid permutations crossing X/Y shard boundaries!
    id_perm = np.arange(n_mu, dtype=np.int32)
    rev_perm = np.arange(n_mu - 1, -1, -1, dtype=np.int32)
    used_perm = np.stack([id_perm, rev_perm, rev_perm], axis=0)

    def _ref_partner(mask):
        at_rows = jnp.take(mask, jnp.asarray(p_rows), axis=0)
        gp = jnp.asarray(used_perm)
        px = jnp.take_along_axis(at_rows, gp[:, :, None], axis=1)
        return jnp.take_along_axis(px, gp[:, None, :], axis=2)

    rng = np.random.default_rng(27011)
    om_np = rng.uniform(0.3, 3.0, size=(n_wedge, n_mu, n_mu)).astype(np.float64)
    # Build orbit-closed low & high tails under rev_perm between wedge rows 1 and 2.
    om_np[0, 0, 1] = om_np[0, 1, 0] = 1e-4
    om_np[0, 2, 3] = om_np[0, 3, 2] = 5e2
    for (i, j) in [(1, 4), (2, 5)]:
        ri, rj = int(rev_perm[i]), int(rev_perm[j])
        om_np[1, i, j] = om_np[1, j, i] = om_np[2, ri, rj] = om_np[2, rj, ri] = 2e-4
        om_np[1, ri, rj] = om_np[1, rj, ri] = om_np[2, i, j] = om_np[2, j, i] = 4e2
    val_np = np.ones((n_wedge, n_mu, n_mu), dtype=bool)
    b_np = (rng.normal(size=(n_wedge, n_mu, n_mu)) + 1j * rng.normal(size=(n_wedge, n_mu, n_mu))).astype(np.complex128)
    fallback_omega = 1.2

    om_dev = jax.device_put(om_np, sh)
    val_dev = jax.device_put(val_np, sh)
    (tail_ref, _ar, anchor_rep_ref, n_low_ref, n_high_ref,
     omin_ref, omax_ref, omega_out_ref) = ms._coarsen_gn_ppm_tail_mask_impl(
        om_dev, val_dev, np.arange(n_wedge, dtype=np.int32),
        jnp.asarray(fallback_omega, jnp.float64),
        tail_divisor=ms.GN_PPM_EXTREME_TAIL_DIVISOR,
        xy_mesh=mesh,
        q_star=tuple(int(v) for v in q_star),
        q_partner=_ref_partner,
    )

    def _forbid_restore(*args, **kwargs):
        raise AssertionError("Monolithic restore forbidden on q-wedge q_partner_table path!")

    monkeypatch.setattr(collectives, "restore_q_host_spill_streaming", _forbid_restore)
    monkeypatch.setattr(collectives, "restore_any_host_spill", _forbid_restore)

    n_valid = int(np.sum(q_star[:, None, None] * val_np))
    om_h = _make_q_host_spill(om_np, sh)
    b_h = _make_q_host_spill(b_np, sh)
    val_h = _make_q_host_spill(val_np, sh)

    om_out_h, b_out_h, _, stats = ms.finalize_host_staged_gn_ppm_fit(
        om_h, b_h, val_h,
        z_probe=1j,
        fallback_omega=fallback_omega,
        n_valid=n_valid,
        omega_min_raw=float(om_np.min()),
        omega_max_raw=float(om_np.max()),
        coarsen_extreme_tails=True,
        ordered=False,
        q_star=q_star,
        q_partner=_ref_partner,
        q_partner_table=(p_rows, used_perm),
        xy_mesh=mesh,
        _chunk_bytes=2048,
    )

    assert stats["n_tail_low"] == int(n_low_ref)
    assert stats["n_tail_high"] == int(n_high_ref)
    assert stats["n_tail_low"] > 0 and stats["n_tail_high"] > 0
    assert stats["omega_min_after"] == float(omin_ref)
    assert stats["omega_max_after"] == float(omax_ref)
    assert stats["tail_anchor_omega"] == float(anchor_rep_ref)
    np.testing.assert_array_equal(_assemble_q_host_spill(om_out_h, mesh), np.asarray(omega_out_ref))
    tail_ref_np = np.asarray(tail_ref)
    b_ref_np = b_np.copy()
    b_ref_np[tail_ref_np] *= (float(anchor_rep_ref) / om_np[tail_ref_np])
    np.testing.assert_allclose(_assemble_q_host_spill(b_out_h, mesh), b_ref_np, rtol=0.0, atol=0.0)


# ---------------------------------------------------------------------------
# 2. In-place chunked threaded b_odd_cpu (0 extra full-tile allocations, < 1e-14)
# ---------------------------------------------------------------------------


def test_w27f_2_inplace_b_odd_cpu_zero_alloc_and_parity():
    """_inplace_b_odd_cpu_host mutates writable a_odd_host buffers in place (0 extra
    full-tile RAM), matches exact formula to < 1e-14, and handles read-only buffers."""
    from gw import minimax_screening as ms

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    nq, n_mu = 3, 40
    rng = np.random.default_rng(27022)
    om_np = rng.uniform(0.1, 8.0, size=(nq, n_mu, n_mu)).astype(np.float64)
    om_np[0, 0, :] = 0.0
    om_np[1, 3, 5] = -1.5
    om_np[2, 2, 2] = np.nan
    b_np = (rng.normal(size=(nq, n_mu, n_mu)) + 1j * rng.normal(size=(nq, n_mu, n_mu))).astype(np.complex128)
    a_np = (rng.normal(size=(nq, n_mu, n_mu)) + 1j * rng.normal(size=(nq, n_mu, n_mu))).astype(np.complex128)
    a_np[2, 2, 2] = np.nan + 1j * np.nan  # dead lane with NaN must zero cleanly
    z_probe = 0.0 + 0.75j

    omega_p = abs(z_probe.imag)
    scale_ref = (omega_p * omega_p + om_np * om_np) / (2.0 * omega_p)
    d_ref = np.where(om_np > 0.0, (1j * a_np) * scale_ref, 0.0 + 0.0j)
    ratio_ref = float(np.max(np.abs(d_ref)) / np.max(np.abs(b_np)))

    # A) Writable a_odd_host -> mutated strictly in-place (exact same ndarray id, 0 extra full-tile alloc!).
    om_h = _make_q_host_spill(om_np, sh, writable=True)
    b_h = _make_q_host_spill(b_np, sh, writable=True)
    a_h = _make_q_host_spill(a_np, sh, writable=True)
    orig_ids = [{d: id(arr) for d, arr in a_h.q_shards[q].items()} for q in range(nq)]

    d_h, ratio = ms._inplace_b_odd_cpu_host(
        a_h, om_h, b_h, z_probe=z_probe, workers=4, chunk_bytes=2048,
    )
    for q in range(nq):
        assert a_h.q_shards[q] is None
        assert {d: id(arr) for d, arr in d_h.q_shards[q].items()} == orig_ids[q]

    d_got = _assemble_q_host_spill(d_h, mesh)
    np.testing.assert_allclose(d_got, d_ref, rtol=1e-14, atol=1e-14)
    assert math.isfinite(ratio) and ratio == pytest.approx(ratio_ref, rel=1e-14, abs=1e-14)

    # B) Read-only a_odd_host -> defensive copy, identical numeric output.
    a_ro = _make_q_host_spill(a_np, sh, writable=False)
    d_ro, ratio_ro = ms._inplace_b_odd_cpu_host(
        a_ro, om_h, b_h, z_probe=z_probe, workers=4, chunk_bytes=2048,
    )
    np.testing.assert_allclose(_assemble_q_host_spill(d_ro, mesh), d_ref, rtol=1e-14, atol=1e-14)
    assert ratio_ro == pytest.approx(ratio_ref, rel=1e-14, abs=1e-14)


# ---------------------------------------------------------------------------
# 3. screening.py +2*M, release_v=False / release_w0=False, & anti_q overlap
# ---------------------------------------------------------------------------


def test_w27f_3_screening_host_bytes_gamma_rows_qsgw_and_anti_q(monkeypatch):
    """_screening_host_bytes includes +2*M (W0_gamma + W_probe_gamma) and non-releasable
    V_host/W0_host; Frontier ROCm 73k triggers disk_backed_v; _probe_1q_d2h_overlap_allowed
    includes anti_q when ordered=True."""
    from common import collectives
    from gw.gw_config import ComputeMode
    from gw.screening import (
        _probe_1q_d2h_overlap_allowed,
        _screening_host_bytes,
        _submit_probe_1q_pole_writes,
        screening_host_staging_plan,
    )

    # 80 Ry / 73k centroids, Q=5, P=16: M = 5.36 GB, QM = 26.80 GB
    M = 16.0 * (73216.0 ** 2) / 16.0
    QM = 5.0 * M

    # 1) _screening_host_bytes adds +2*M for PPM and respects release_v=False / release_w0=False.
    assert _screening_host_bytes(
        QM, is_ppm=True, trs_allowed=True, disk_backed_v=True, disk_backed_w0=True,
        m_bytes=M, release_v=True, release_w0=True,
    ) == pytest.approx(1.5625 * QM + 2.0 * M)

    assert _screening_host_bytes(
        QM, is_ppm=True, trs_allowed=True, disk_backed_v=False, disk_backed_w0=False,
        m_bytes=M, release_v=False, release_w0=False,
    ) == pytest.approx(3.5625 * QM + 2.0 * M)

    assert _screening_host_bytes(
        QM, is_ppm=True, trs_allowed=False, disk_backed_v=False, disk_backed_w0=False,
        m_bytes=M, release_v=False, release_w0=False,
    ) == pytest.approx(4.5625 * QM + 2.0 * M)

    assert _screening_host_bytes(
        QM, is_ppm=True, trs_allowed=False, disk_backed_v=False, disk_backed_w0=True,
        m_bytes=M, release_v=False, release_w0=True,
    ) == pytest.approx(3.5625 * QM + 2.0 * M)

    # 2) Frontier ROCm 73k (host_budget=54.98 GB): 2*QM=53.61 GB < 54.98 GB, but
    #    2*QM + 2*M = 64.33 GB > 54.98 GB -> disk_backed_v MUST engage!
    plan_rocm = screening_host_staging_plan(
        n_mu=73216, n_q=5, ranks=16, F_bytes=12.0e9,
        budget_bytes=48.99e9, platform="ROCM", mode=ComputeMode.GN_PPM,
        trs_allowed=True, persist_w0=True, persist_v=True,
        host_budget_bytes=54.98e9,
    )
    assert plan_rocm.mode == "host_staged"
    assert plan_rocm.disk_backed_w0 is True
    assert plan_rocm.disk_backed_v is True
    assert plan_rocm.host_bytes == pytest.approx(1.5625 * QM + 2.0 * M)

    # 3) QSGW (release_v=False): disk_backed_v stays False and host_bytes includes V_host!
    plan_qsgw = screening_host_staging_plan(
        n_mu=73216, n_q=5, ranks=16, F_bytes=12.0e9,
        budget_bytes=63.4e9, platform="CUDA", mode=ComputeMode.GN_PPM,
        trs_allowed=False, persist_w0=False, persist_v=True,
        release_v=False, release_w0=False,
        host_budget_bytes=51.2e9,
    )
    assert plan_qsgw.disk_backed_v is False
    assert plan_qsgw.host_bytes == pytest.approx(4.5625 * QM + 2.0 * M)

    # 4) _probe_1q_d2h_overlap_allowed + _submit_probe_1q_pole_writes includes anti_q when ordered=True.
    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    o_q = jax.device_put(np.ones((1, 16, 16), dtype=np.float64), sh)
    b_q = jax.device_put(np.ones((1, 16, 16), dtype=np.complex128), sh)
    g_q = jax.device_put(np.ones((1, 16, 16), dtype=bool), sh)
    anti_q = jax.device_put(np.ones((1, 16, 16), dtype=np.complex128), sh)

    # Per-shard bytes: o_q=512, b_q=1024, g_q=64 -> 1600 B; + anti_q(1024) -> 2624 B.
    assert _probe_1q_d2h_overlap_allowed(o_q, b_q, g_q, limit_bytes=2000) is True
    assert _probe_1q_d2h_overlap_allowed(o_q, b_q, g_q, anti_q, limit_bytes=2000) is False

    class _Rec:
        def __init__(self):
            self.calls: list[dict] = []

        def submit(self, spill, q0, arr, *, delete=True, overlap=True, flush_prior=True):
            self.calls.append(dict(overlap=overlap, flush_prior=flush_prior))

    monkeypatch.setattr(collectives, "PINNED_BURST_FLUSH_BYTES", 2000)
    om_sp = collectives.allocate_q_host_spill((1, 16, 16), np.float64, sh)
    b_sp = collectives.allocate_q_host_spill((1, 16, 16), np.complex128, sh)
    g_sp = collectives.allocate_q_host_spill((1, 16, 16), bool, sh)
    a_sp = collectives.allocate_q_host_spill((1, 16, 16), np.complex128, sh)

    # ordered=False -> 1600 < 2000 -> overlap=True
    w_trs = _Rec()
    _submit_probe_1q_pole_writes(
        w_trs, 0, Omega_host=om_sp, B_host=b_sp, valid_host=g_sp, a_odd_host=None,
        o_q=o_q, b_q=b_q, g_q=g_q, anti_q=None, ordered=False,
    )
    assert all(c["overlap"] is True and c["flush_prior"] is False for c in w_trs.calls)

    # ordered=True -> 2624 >= 2000 -> serialized (overlap=False, flush_prior=True) for ALL submits!
    w_ord = _Rec()
    _submit_probe_1q_pole_writes(
        w_ord, 0, Omega_host=om_sp, B_host=b_sp, valid_host=g_sp, a_odd_host=a_sp,
        o_q=o_q, b_q=b_q, g_q=g_q, anti_q=anti_q, ordered=True,
    )
    assert len(w_ord.calls) == 4
    assert all(c["overlap"] is False and c["flush_prior"] is True for c in w_ord.calls)


# ---------------------------------------------------------------------------
# 4. sigma_dispatch._static_sigma_channels: QHostSpill V_q without restore
# ---------------------------------------------------------------------------


def test_w27f_4_sigma_dispatch_x_only_passes_qhostspill_without_restore(monkeypatch):
    """_static_sigma_channels passes QHostSpill and QirrOperator(values=QHostSpill)
    directly to compute_bare_exchange_channel without calling restore_any_host_spill."""
    from common import collectives
    from gw import sigma_dispatch as sd
    from gw.gw_config import ComputeMode
    from symmetry_maps import QirrOperator

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    v_np = np.ones((2, 8, 8), dtype=np.complex128)
    v_spill = _make_q_host_spill(v_np, sh)
    v_qirr = QirrOperator.whole_zone(v_spill)

    def _forbid(*args, **kwargs):
        raise AssertionError("restore_any_host_spill must never be called for Sigma_x!")

    monkeypatch.setattr(collectives, "restore_any_host_spill", _forbid)
    monkeypatch.setattr(collectives, "restore_q_host_spill", _forbid)
    monkeypatch.setattr(collectives, "restore_q_host_spill_streaming", _forbid)

    seen_v = []

    def _fake_bare_x(wfns, V_q, meta, mesh_xy, **kwargs):
        seen_v.append(V_q)
        return jnp.zeros((2, 4, 4), dtype=jnp.complex128), None

    monkeypatch.setattr(sd, "compute_bare_exchange_channel", _fake_bare_x)
    monkeypatch.setattr(sd, "packed_photon_replaces_charge_sigma", lambda cfg: False)
    monkeypatch.setattr(sd, "uses_dynamic_packed_photon_route", lambda cfg: False)
    monkeypatch.setattr(sd, "uses_static_photon_response", lambda cfg: False)

    for v_in in (v_spill, v_qirr):
        res = sd._static_sigma_channels(
            None, v_in, {}, None, NS(), None, mesh, NS(), ComputeMode.X_ONLY,
            None, None, None, None, None, NS(), None,
        )
        assert res[1].shape == (2, 4, 4)

    assert len(seen_v) == 2
    assert seen_v[0] is v_spill
    assert seen_v[1] is v_qirr
    assert isinstance(seen_v[1].values, collectives.QHostSpill)


# ---------------------------------------------------------------------------
# 5. mpa/sigma.py: _SpilledPole4DSubtileSource uses write_q_host_slice + gate
# ---------------------------------------------------------------------------


def test_w27f_5_mpa_sigma_spill_4d_uses_write_q_host_slice_and_gates_pre_faces(monkeypatch):
    """_SpilledPole4DSubtileSource._spill_field routes through collectives.write_q_host_slice
    with zero copy_to_host_async, and compute_sigma_c gates _pre_subtile_faces for host_staged."""
    from common import collectives
    from gw.mpa import sigma as mpa_sigma

    # A) Verify zero copy_to_host_async remains in mpa/sigma.py and _pre_subtile_faces is gated.
    src_text = (REPO_ROOT / "src" / "gw" / "mpa" / "sigma.py").read_text(encoding="utf-8")
    assert "copy_to_host_async" not in src_text
    fn_src = inspect.getsource(mpa_sigma.compute_sigma_c_mpa_omega_grid)
    assert "if ((tangential or not host_staged)" in fn_src
    assert "_pre_subtile_faces = None" in fn_src.split("integrate_sigma_store(")[0].split("else:")[-1]

    # B) Functional round-trip on 2x2 mesh verifying write_q_host_slice is invoked per (p, q).
    mesh = _mesh2x2()
    sh_4d = NamedSharding(mesh, P(None, None, "x", "y"))
    n_p, n_q, n_mu = 2, 3, 16
    rng = np.random.default_rng(27051)
    om_np = rng.uniform(0.5, 3.0, size=(n_p, n_q, n_mu, n_mu)).astype(np.float64)
    b_np = (rng.normal(size=(n_p, n_q, n_mu, n_mu)) + 1j * rng.normal(size=(n_p, n_q, n_mu, n_mu))).astype(np.complex128)

    write_calls = []
    orig_write = collectives.write_q_host_slice

    def _spy_write(spill, q0, arr, *, delete=True):
        write_calls.append((int(q0), tuple(int(s) for s in arr.shape), bool(delete)))
        return orig_write(spill, q0, arr, delete=delete)

    monkeypatch.setattr(collectives, "write_q_host_slice", _spy_write)

    om_dev = jax.device_put(om_np, sh_4d)
    b_dev = jax.device_put(b_np, sh_4d)
    src = mpa_sigma._SpilledPole4DSubtileSource(om_dev, b_dev, None, mesh, delete=True)

    # 2 fields (Omega, B) * n_p(2) * n_q(3) = 12 write_q_host_slice calls, all delete=True.
    assert len(write_calls) == 2 * n_p * n_q
    assert all(shape == (1, n_mu, n_mu) and d is True for _, shape, d in write_calls)

    # Verify full 2D sub-tile round-trip matches original arrays bit-exactly.
    om_rt, b_rt, d_rt = src.read_subtile_2d(0, n_mu // 2, 0, n_mu // 2, consume=True)
    np.testing.assert_array_equal(np.asarray(om_rt), om_np)
    np.testing.assert_array_equal(np.asarray(b_rt), b_np)
    assert d_rt is None


# ---------------------------------------------------------------------------
# 6. distrib_la._result_check: rank-agreed verdict & live_negative on 2x2 mesh
# ---------------------------------------------------------------------------


def test_w27f_6_distrib_la_result_check_rank_agreed_verdict_and_live_negative():
    """checked() agrees verdict across all devices via _all_ranks (pmin) and
    deflate_zero_rows agrees live_negative via _any_rank (pmax != 0) on a 4-device mesh."""
    from distrib_la._result_check import checked, deflate_zero_rows, eigh_layout

    mesh = _mesh2x2()
    face_sh = NamedSharding(mesh, P("x", "y"))
    rep_sh = NamedSharding(mesh, P())
    n = 8

    # A) Rank-divergent error in checked(): device (0,0) reports NaN / huge error,
    #    devices (0,1), (1,0), (1,1) report 0.0. ALL 4 devices MUST take retry attempt 2!
    def _divergent_errors(res):
        def _loc(x):
            ix = jax.lax.axis_index("x")
            iy = jax.lax.axis_index("y")
            is_r0 = (ix == 0) & (iy == 0)
            # First attempt returns x with x[0,0] == 0 -> rank 0 sees huge error;
            # second attempt returns x with x[0,0] == 1 -> all ranks pass!
            bad = jnp.where(is_r0 & (x[0, 0].real < 0.5), jnp.float64(1.0), jnp.float64(0.0))
            return bad
        err = jax.shard_map(
            _loc, mesh=mesh, in_specs=P("x", "y"), out_specs=P(), check_vma=False,
        )(res)
        return (err,)

    def _att1(a):
        return jnp.zeros_like(a)

    def _att2(a):
        return jnp.ones_like(a)

    a0 = jax.device_put(np.zeros((n, n), dtype=np.float64), face_sh)

    @jax.jit
    def _run_checked(a):
        return checked("eigh", (_att1, _att2), _divergent_errors, (a,), mesh=mesh)

    out, (failed, _table) = _run_checked(a0)
    assert bool(failed) is False
    # All 4 shards must hold ones (meaning ALL 4 ranks took attempt 2 in lockstep!).
    np.testing.assert_array_equal(np.asarray(out), np.ones((n, n), dtype=np.float64))

    # B) deflate_zero_rows with rank-divergent sign near 0 on a matrix with exact zero rows:
    #    rank 0 returns -1e-16 on one eigenvalue while ranks 1..3 return +1e-16.
    #    Without _any_rank pmax, rank 0 would enter cross-device column reorder while peers skip!
    rng = np.random.default_rng(27061)
    h_small = rng.normal(size=(4, 4))
    h_small = 0.5 * (h_small + h_small.T)
    # Shift so it has both negative and positive eigenvalues, padded with 4 exact zero rows/cols.
    h_pad = np.zeros((n, n), dtype=np.float64)
    h_pad[:4, :4] = h_small
    h_dev = jax.device_put(h_pad, face_sh)

    # Solver wrapper that injects a rank-0-only -1e-16 nudge on a PSD matrix with zero rows
    # (so rank 0 sees live_negative=True while ranks 1..3 see live_negative=False!).
    psd_pad = np.zeros((n, n), dtype=np.float64)
    psd_pad[:4, :4] = h_small @ h_small.T + 1.0 * np.eye(4)
    # Put one tiny zero-ish live eigenvalue right at 0 so rank-0 perturbation flips sign.
    u, s, vt = np.linalg.svd(psd_pad[:4, :4])
    s[-1] = 0.0
    psd_pad[:4, :4] = (u * s) @ vt
    psd_dev = jax.device_put(psd_pad, face_sh)

    def _eigh_rank0_neg_nudge(mat):
        w, v = jnp.linalg.eigh(mat)
        # Rank-0-only negative 1-ulp sign flip on a non-sentinel zero eigenvalue!
        def _nudge(w_in):
            is_r0 = (jax.lax.axis_index("x") == 0) & (jax.lax.axis_index("y") == 0)
            return jnp.where(is_r0 & (jnp.abs(w_in) < 1e-12), jnp.float64(-1e-16), w_in)
        w_div = jax.shard_map(
            _nudge, mesh=mesh, in_specs=P(), out_specs=P(), check_vma=False,
        )(w)
        return w_div, jax.lax.with_sharding_constraint(v, face_sh)

    pin = eigh_layout(mesh, 2)
    solve_div = jax.jit(deflate_zero_rows(_eigh_rank0_neg_nudge, constrain=pin, mesh=mesh))
    w_out, v_out = solve_div(psd_dev)
    w_ref, _ = np.linalg.eigh(psd_pad)
    np.testing.assert_allclose(np.asarray(w_out), w_ref, rtol=1e-12, atol=1e-12)
    # Check eigenvector residual on full reassembled matrix.
    v_np = np.asarray(v_out)
    np.testing.assert_allclose(v_np.T @ v_np, np.eye(n), atol=1e-12)
    np.testing.assert_allclose(psd_pad @ v_np, v_np * np.asarray(w_out)[None, :], atol=1e-11)

    # Also verify exact negative + zero eigenvalues on standard Hermitian matrix!
    def _eigh_clean(mat):
        w, v = jnp.linalg.eigh(mat)
        return jax.lax.with_sharding_constraint(w, rep_sh), jax.lax.with_sharding_constraint(v, face_sh)

    solve_clean = jax.jit(deflate_zero_rows(_eigh_clean, constrain=pin, mesh=mesh))
    w_h, v_h = solve_clean(h_dev)
    w_href, _ = np.linalg.eigh(h_pad)
    np.testing.assert_allclose(np.asarray(w_h), w_href, rtol=1e-12, atol=1e-12)
    v_hnp = np.asarray(v_h)
    np.testing.assert_allclose(h_pad @ v_hnp, v_hnp * np.asarray(w_h)[None, :], atol=1e-11)


# ---------------------------------------------------------------------------
# 7. Tangential all_gather: zero negative axis literals (Frontier JAX 0.9.1)
# ---------------------------------------------------------------------------


def test_w27f_7_tangential_all_gather_no_negative_axis_literals():
    """All jax.lax.all_gather calls in tangential_directions.py, tangential_head.py,
    and tangential_reduction.py use explicit non-negative axes, and runtime paths pass."""
    files = [
        REPO_ROOT / "src" / "gw" / "tangential_directions.py",
        REPO_ROOT / "src" / "gw" / "tangential_head.py",
        REPO_ROOT / "src" / "gw" / "tangential_reduction.py",
    ]
    found_calls = 0
    for path in files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            is_ag = (
                (isinstance(func, ast.Attribute) and func.attr == "all_gather")
                or (isinstance(func, ast.Name) and func.id == "all_gather")
            )
            if not is_ag:
                continue
            found_calls += 1
            for kw in node.keywords:
                if kw.arg == "axis":
                    val = kw.value
                    # Reject unary minus on constant (e.g. axis=-1, axis=-2) or negative constant.
                    is_neg = (
                        isinstance(val, ast.UnaryOp)
                        and isinstance(val.op, ast.USub)
                        and isinstance(val.operand, ast.Constant)
                    ) or (
                        isinstance(val, ast.Constant)
                        and isinstance(val.value, (int, float))
                        and val.value < 0
                    )
                    assert not is_neg, (
                        f"Negative all_gather axis literal at {path.name}:{node.lineno}"
                    )
    assert found_calls >= 10

    # Runtime check on 2x2 mesh for _face_diagonal_real (tangential_reduction.py:352).
    from gw.tangential_reduction import _face_diagonal_real

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(27071)
    a_np = (rng.normal(size=(2, 8, 8)) + 1j * rng.normal(size=(2, 8, 8))).astype(np.complex128)
    diag = _face_diagonal_real(jax.device_put(a_np, sh))
    np.testing.assert_allclose(np.asarray(diag), np.real(np.diagonal(a_np, axis1=-2, axis2=-1)), atol=1e-14)
