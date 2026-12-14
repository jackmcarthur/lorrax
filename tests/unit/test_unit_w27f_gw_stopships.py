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
    #    Wave 28B: 4.5625*QM + 2*M > 51.2 GB auto-engages disk_backed_poles -> drops end peak
    #    from 4.5625*QM + 2*M down to start peak; Wave 28F auto-engages disk_backed_chi0
    #    (QDiskSpill, chi0_live = min(QM, M + 0.5 GB)) so start peak drops from 3.0*QM + 2*M
    #    to 2.0*QM + min(QM, M + 0.5 GB) + 2*M (V_host + W0_host + chi0_disk + gamma rows).
    plan_qsgw = screening_host_staging_plan(
        n_mu=73216, n_q=5, ranks=16, F_bytes=12.0e9,
        budget_bytes=63.4e9, platform="CUDA", mode=ComputeMode.GN_PPM,
        trs_allowed=False, persist_w0=False, persist_v=True,
        release_v=False, release_w0=False,
        host_budget_bytes=51.2e9,
    )
    assert plan_qsgw.disk_backed_v is False
    assert plan_qsgw.disk_backed_poles is True
    assert plan_qsgw.disk_backed_chi0 is True
    chi0_disk = min(QM, M + 0.5e9)
    assert plan_qsgw.host_bytes == pytest.approx(2.0 * QM + chi0_disk + 2.0 * M)
    plan_qsgw_ram = screening_host_staging_plan(
        n_mu=73216, n_q=5, ranks=16, F_bytes=12.0e9,
        budget_bytes=63.4e9, platform="CUDA", mode=ComputeMode.GN_PPM,
        trs_allowed=False, persist_w0=False, persist_v=True,
        release_v=False, release_w0=False,
        host_budget_bytes=51.2e9, _force_disk_poles=False,
    )
    assert plan_qsgw_ram.host_bytes == pytest.approx(4.5625 * QM + 2.0 * M)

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

    # A) Verify zero copy_to_host_async remains in mpa/{sigma,sigma_pole_source}.py and _pre_subtile_faces is gated.
    for rel_name in ("sigma.py", "sigma_pole_source.py"):
        src_text = (REPO_ROOT / "src" / "gw" / "mpa" / rel_name).read_text(encoding="utf-8")
        assert "copy_to_host_async" not in src_text, f"copy_to_host_async found in {rel_name}"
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


# ---------------------------------------------------------------------------
# Adversarial Audit #1 regressions (P1-1..P1-5, P2-1..P2-5)
# ---------------------------------------------------------------------------


def test_w27f_audit_p1_1_reusable_stage_buf_concurrent_lease():
    """_checkout_reusable_stage_buf gives exclusive slot leases; concurrent callers
    get uncached fallbacks and cache clears while leased never re-insert stale buffers."""
    import threading
    from common import collectives

    collectives.clear_collectives_staging_cache()
    entered = threading.Event()
    release = threading.Event()
    holder: dict[str, object] = {}

    def _worker():
        with collectives._checkout_reusable_stage_buf((1, 8, 8), np.complex128, slot=0) as buf:
            buf[:] = 1.5 - 2.5j
            holder["ptr"] = buf.ctypes.data
            entered.set()
            assert release.wait(timeout=5.0)
            holder["intact"] = bool(np.all(buf == (1.5 - 2.5j)))

    t = threading.Thread(target=_worker)
    t.start()
    try:
        assert entered.wait(timeout=5.0)
        assert 0 in collectives._REUSABLE_STAGE_CHECKED_OUT
        assert 0 not in collectives._REUSABLE_STAGE_BUF
        # Concurrent checkout of busy slot 0 must allocate an uncached distinct buffer.
        with collectives._checkout_reusable_stage_buf((1, 8, 8), np.complex128, slot=0) as other:
            assert other.ctypes.data != holder["ptr"]
            other[:] = 99.0 + 1.0j
        release.set()
    finally:
        release.set()
        t.join(timeout=5.0)

    assert holder["intact"] is True
    assert 0 not in collectives._REUSABLE_STAGE_CHECKED_OUT
    assert 0 in collectives._REUSABLE_STAGE_BUF

    # Sequential checkout after release reuses the exact same backing buffer.
    with collectives._checkout_reusable_stage_buf((1, 4, 4), np.complex128, slot=0) as reused:
        assert reused.ctypes.data == holder["ptr"]

    # Clearing cache while a buffer is leased must NOT re-insert it on exit.
    with collectives._checkout_reusable_stage_buf((1, 8, 8), np.complex128, slot=1) as _leased:
        collectives.clear_collectives_staging_cache()
        assert len(collectives._REUSABLE_STAGE_BUF) == 0
    assert len(collectives._REUSABLE_STAGE_BUF) == 0
    assert len(collectives._REUSABLE_STAGE_CHECKED_OUT) == 0


def test_w27f_audit_p1_2_80ry_86910_fit_ppm_and_staged_fit_under_76gb():
    """Wave 27F host-direct GN-PPM fit & screening staged_fit stay O(M) (< 76 GB)
    on 80 Ry 8x8 N_mu=86,910 centroids with large Q (no stale 0.75*QM / 1.0*QM+2*F cliff)."""
    from common.memory_plan import build_gw_memory_plan
    from gw.gw_config import ComputeMode
    from gw.screening import screening_host_staging_plan
    from gw.stage_inventory import Deck, stage_prices

    # 80 Ry 8x8 MoS2 (N_mu=86,910, Q=10 -> QM=75.5 GB, P=16, F~17.4 GB):
    # stale 0.75*QM + F = 74.1 GB and 1.0*QM + 2*F = 110.3 GB (> 76 GB)!
    budget = 63.4e9
    m_bytes = 16.0 * (86910.0 ** 2) / 16.0
    f_bytes = 17.4e9
    scr = screening_host_staging_plan(
        n_mu=86910, n_q=10, ranks=16, F_bytes=f_bytes,
        budget_bytes=budget, platform="CUDA", mode=ComputeMode.GN_PPM,
        trs_allowed=True, persist_w0=True, persist_v=True,
        host_budget_bytes=51.2e9,
    )
    assert scr.mode == "host_staged"
    assert scr.staged_peak_bytes == pytest.approx(max(scr.dyson_t2_bytes, f_bytes + m_bytes))
    assert scr.staged_peak_bytes < 76.0e9

    deck = Deck(
        nk=64, n_parent=10, nq=10, ns=1, nb=20032, nb_qp=1216, ng=200000,
        fft=(160, 160, 128), nmu=86910, kgrid=(8, 8, 1), trs=True, sys_dim=2,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False, ng_zeta=130000,
    )
    prices = stage_prices(deck, 16, budget=budget, platform="CUDA", linalg="distributed")
    fit_price = dict(prices["GN-PPM fit"])["only"]
    assert fit_price.bytes() < 76.0e9
    assert "0.75*QM" not in fit_price.xla.source

    plan = build_gw_memory_plan(
        nk=64, n_parent=10, nq_irr=10, nb_sigma=1216, nb_chi=20032, n_mu=86910, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=budget, limit_bytes=76.0e9, total_bytes=85.0e9,
        linalg="distributed", backend="CUDA", ngkmax=200000, ng_zeta=130000,
        compute_mode="gn_ppm", sys_dim=2, fft_grid=(160, 160, 128), kgrid=(8, 8, 1),
        trs_allowed=True, persist_w0=True, include_hartree=False, self_consistent=False,
        write_zeta_file=False,
    )
    sigma_stage = {s.name: s for s in plan.stages}["4. Self-energy Sigma"]
    assert sigma_stage.peak_bytes < 76.0e9


def test_w27f_audit_p1_3_disk_backed_v_triggers_at_2_5_qm_when_w0_not_disk_backed():
    """With disk_backed_w0=False (persist_w0=False) and host budget between
    2*QM+2*M and 3*QM+2*M (e.g. 2.5*QM), disk_backed_v MUST engage to avoid host OOM."""
    from gw.gw_config import ComputeMode
    from gw.screening import screening_host_staging_plan

    n_mu, n_q, ranks = 32768, 10, 16
    m = 16.0 * (float(n_mu) ** 2) / float(ranks)
    qm = float(n_q) * m

    plan_25 = screening_host_staging_plan(
        n_mu=n_mu, n_q=n_q, ranks=ranks, F_bytes=8.0e9,
        budget_bytes=20.0e9, platform="CUDA", mode=ComputeMode.GN_PPM,
        trs_allowed=True, persist_w0=False, persist_v=True, release_v=True,
        host_budget_bytes=2.5 * qm,
    )
    assert plan_25.mode == "host_staged"
    assert plan_25.disk_backed_w0 is False
    assert plan_25.disk_backed_v is True
    assert plan_25.host_bytes == pytest.approx(2.0 * qm + 2.0 * m)
    assert plan_25.host_bytes <= 2.5 * qm

    # Above 3*QM + 2*M, disk_backed_v stays False.
    plan_35 = screening_host_staging_plan(
        n_mu=n_mu, n_q=n_q, ranks=ranks, F_bytes=8.0e9,
        budget_bytes=20.0e9, platform="CUDA", mode=ComputeMode.GN_PPM,
        trs_allowed=True, persist_w0=False, persist_v=True, release_v=True,
        host_budget_bytes=3.5 * qm,
    )
    assert plan_35.disk_backed_w0 is False
    assert plan_35.disk_backed_v is False
    assert plan_35.host_bytes == pytest.approx(3.0 * qm + 2.0 * m)


def test_w27f_audit_p1_4_write_w0_qmunu_does_not_delete_aliased_v_p(monkeypatch, tmp_path):
    """write_w0_qmunu_to_h5 must not delete v_p before writing when unfold_isdf_operator
    short-circuits and returns v_p unchanged (row_q is v_p)."""
    import h5py
    import symmetry_maps
    from gw import gw_output
    from symmetry_maps import QirrOperator

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(27104)
    n_mu = 8
    w_np = (rng.normal(size=(1, n_mu, n_mu)) + 1j * rng.normal(size=(1, n_mu, n_mu))).astype(np.complex128)
    w_spill = _make_q_host_spill(w_np, sh)

    # Non-zero L_table[0] makes id_sym0=False so _unfold_op is called with sym_i=0;
    # mock _unfold_op to short-circuit and return v_p identically (row_q is v_p).
    w_qirr = QirrOperator(
        values=w_spill,
        irr_idx=np.asarray([0], dtype=np.int32),
        sym_idx=np.asarray([0], dtype=np.int32),
        sym_perm=np.arange(n_mu, dtype=np.int32)[None, :],
        L_table=np.ones((1, n_mu, 3), dtype=np.int32),
        q_irr_frac=np.zeros((1, 3), dtype=np.float64),
        n_sym_spatial=1,
        full_rows=1,
        trs_rule="conj",
    )

    unfold_called = []

    def _identity_unfold(v_p, **kwargs):
        unfold_called.append(True)
        return v_p

    monkeypatch.setattr(symmetry_maps, "unfold_isdf_operator", _identity_unfold)

    h5_path = tmp_path / "w0_alias.h5"
    gw_output._stream_write_w0_slab(str(h5_path), w_qirr, n_rmu_logical=n_mu, mesh=mesh)
    assert len(unfold_called) == 1
    with h5py.File(h5_path, "r") as hf:
        np.testing.assert_array_equal(np.asarray(hf["W0_qmunu"]), w_np)


def test_w27f_audit_p1_5_parallel_copy_and_map_host_chunks_drain_futures_on_error(monkeypatch):
    """_parallel_copy_2d (scatter & direct) and _map_host_chunks wait for all sibling
    futures to finish before propagating an exception (preventing use-after-free)."""
    import threading
    import time
    from common import collectives
    from gw import minimax_screening as ms

    # A) _map_host_chunks drains sibling thread before raising.
    sibling_started = threading.Event()
    sibling_done = threading.Event()

    def _task_fn(idx: int):
        if idx == 0:
            sibling_started.wait(timeout=2.0)
            raise RuntimeError("chunk0 boom")
        sibling_started.set()
        time.sleep(0.05)
        sibling_done.set()
        return idx

    with pytest.raises(RuntimeError, match="chunk0 boom"):
        ms._map_host_chunks(_task_fn, [(0,), (1,)], workers=2, parallel=True)
    assert sibling_done.is_set()

    # B) _parallel_copy_2d (both direct and col-scatter paths) drains siblings on error.
    for scatter in (False, True):
        sib_started = threading.Event()
        sib_done = threading.Event()
        call_n = {"n": 0}
        lock = threading.Lock()
        orig_copyto = np.copyto

        def _flaky_copyto(dst, src, *args, **kwargs):
            with lock:
                idx = call_n["n"]
                call_n["n"] += 1
            if idx == 0:
                sib_started.wait(timeout=2.0)
                raise RuntimeError(f"copyto boom scatter={scatter}")
            sib_started.set()
            time.sleep(0.05)
            orig_copyto(dst, src, *args, **kwargs)
            sib_done.set()

        monkeypatch.setattr(np, "copyto", _flaky_copyto)
        src = np.ones((8, 8), dtype=np.float64)
        dst = np.zeros((8, 8), dtype=np.float64)
        kw = dict(src_cols=np.arange(8), dst_cols=np.arange(8)) if scatter else {}
        with pytest.raises(RuntimeError, match=f"copyto boom scatter={scatter}"):
            collectives._parallel_copy_2d(dst, src, min_bytes=1, max_workers=2, **kw)
        monkeypatch.setattr(np, "copyto", orig_copyto)
        assert sib_done.is_set()


def test_w27f_audit_p2_1_distrib_la_plan_checked_passes_explicit_mesh_under_jit(monkeypatch):
    """Plan._checked_solve and _reshard_stack_program_cached pass mesh=mesh explicitly to
    checked(...) so _all_ranks(verdict, eff_mesh) runs inside jax.jit on DynamicJaxprTracers."""
    import importlib
    from distrib_la import _result_check as rc
    dla_plan = importlib.import_module("distrib_la.plan")

    mesh = _mesh2x2()
    face_sh = NamedSharding(mesh, P("x", "y"))
    n = 8

    # Spy on solve_errors so rank (0,0) sees huge error while peers see 0.0.
    def _rank0_bad_solve_errors(sketch, x, m):
        def _loc(a):
            is_r0 = (jax.lax.axis_index("x") == 0) & (jax.lax.axis_index("y") == 0)
            return jnp.where(is_r0, jnp.float64(1.0), jnp.float64(0.0))
        err = jax.shard_map(_loc, mesh=m, in_specs=P("x", "y"), out_specs=P(), check_vma=False)(x)
        return (err,)

    monkeypatch.setattr(rc, "solve_errors", _rank0_bad_solve_errors)

    dummy_plan = object.__new__(dla_plan.Plan)
    safe_fn = dummy_plan._checked_solve(lambda A, B, *, mesh, **kw: B)

    a_dev = jax.device_put(np.eye(n, dtype=np.float64), face_sh)
    b_dev = jax.device_put(np.ones((n, n), dtype=np.float64), face_sh)

    @jax.jit
    def _jitted_solve(a, b):
        return safe_fn(a, b, mesh=mesh)

    out, (failed, _tbl) = _jitted_solve(a_dev, b_dev)
    assert bool(failed) is True
    # Every device must agree on failure and poison all 4 shards with NaN.
    assert np.all(np.isnan(np.asarray(out)))

    # Verify _reshard_stack_program_cached also forwards mesh=mesh explicitly.
    seen_meshes = []
    orig_checked = rc.checked

    def _spy_checked(*args, **kwargs):
        seen_meshes.append(kwargs.get("mesh"))
        return orig_checked(*args, **kwargs)

    monkeypatch.setattr(rc, "checked", _spy_checked)
    dla_plan._reshard_stack_program_cached.cache_clear()
    prog = dla_plan._reshard_stack_program("eigh", mesh, (1, n, n), "float64", 1, "first")
    x_stack = jax.device_put(np.eye(n, dtype=np.float64)[None, :, :], NamedSharding(mesh, P(None, "x", "y")))
    prog(x_stack)
    assert seen_meshes and seen_meshes[-1] is mesh


def test_w27f_audit_p2_2_memory_plan_qsgw_passes_release_v_false():
    """memory_plan computes is_sc before screening_host_staging_plan and passes
    release_v=(not is_sc) so QSGW truthfully keeps V_host (+1.0*QM) and disables disk_backed_v."""
    from common.memory_plan import _evaluate_gw_stage_model
    from gw.stage_inventory import Deck

    # 80 Ry / 73k MoS2 at P=16, host_budget=51.2 GB:
    # Wave 27G eager_head_fold=True removes -2*M from Stage 3 screening host peak.
    # Wave 28B DiskPoleSource + Wave 28F QDiskSpill auto-engage for QSGW because
    # keeping V_host in RAM (release_v=False -> disk_backed_v=False) pushes
    # V_host + poles (2.5625*QM = 68.68 GB) and V_host + chi0 (2.0*QM = 53.61 GB)
    # over 51.2 GB, bringing QSGW Stage 3 host peak down to QM + min(QM, M + 0.5 GB)
    # (~32.66 GB), while one-shot (disk-V, 1.5625*QM = 41.88 GB <= 51.2 GB) keeps
    # poles and chi0 in fast Host RAM!
    n_mu, n_q, ranks = 73216, 5, 16
    m = 16.0 * (float(n_mu) ** 2) / float(ranks)
    qm = float(n_q) * m
    chi0_disk = min(qm, m + 0.5e9)
    psi_g = 16.0 * 5.0 * 20032.0 * 200000.0 / float(ranks)
    deck = Deck(
        nk=9, n_parent=5, nq=n_q, ns=1, nb=20032, nb_qp=1216, ng=200000,
        fft=(160, 160, 128), nmu=n_mu, kgrid=(3, 3, 1), trs=True, sys_dim=2,
        compute_mode="gn_ppm", persist_w0=True, write_zeta_file=False, ng_zeta=130000,
    )
    common_kw = dict(
        deck=deck, mesh_shape=(4, 4), budget_bytes=63.4e9, linalg="distributed",
        backend="CUDA", host_budget_bytes=51.2e9,
    )
    m_oneshot = _evaluate_gw_stage_model(**common_kw, self_consistent=False)
    m_qsgw = _evaluate_gw_stage_model(**common_kw, self_consistent=True)
    assert m_oneshot.host_extra == pytest.approx(max(1.5625 * qm, psi_g + qm))
    assert m_qsgw.host_extra == pytest.approx(max(qm + chi0_disk, psi_g + qm))
    assert "disk-V" in m_oneshot.host_policies
    assert "disk-V" not in m_qsgw.host_policies
    assert "DiskPoleSource" in m_qsgw.host_policies
    assert "QDiskSpill" in m_qsgw.host_policies

    m_oneshot_r = _evaluate_gw_stage_model(**common_kw, restart=True, self_consistent=False)
    m_qsgw_r = _evaluate_gw_stage_model(**common_kw, restart=True, self_consistent=True)
    assert m_oneshot_r.host_extra == pytest.approx(1.5625 * qm)
    assert m_qsgw_r.host_extra == pytest.approx(qm + chi0_disk)
    assert "disk-V" in m_oneshot_r.host_policies
    assert "disk-V" not in m_qsgw_r.host_policies
    assert "DiskPoleSource" in m_qsgw_r.host_policies
    assert "QDiskSpill" in m_qsgw_r.host_policies
    assert m_qsgw_r.host_extra <= 51.2e9

    # With ample host RAM (no auto-disk), QSGW's retained V_host adds +1.0*QM over one-shot.
    hi_kw = {**common_kw, "host_budget_bytes": 100.0e9}
    m_oneshot_hi = _evaluate_gw_stage_model(**hi_kw, restart=True, self_consistent=False)
    m_qsgw_hi = _evaluate_gw_stage_model(**hi_kw, restart=True, self_consistent=True)
    assert m_qsgw_hi.host_extra > m_oneshot_hi.host_extra


def test_w27f_audit_p2_3_advise_hugepage_non_contiguous_and_dcl_order(monkeypatch):
    """_advise_hugepage rejects non-contiguous views without calling madvise and checks
    _LIBC_MADVISE_INIT before reading _LIBC_MADVISE."""
    from common import collectives

    calls = []

    def _spy_madvise(addr, length, advice):
        calls.append((addr, length, advice))
        return 0

    monkeypatch.setattr(collectives, "_LIBC_MADVISE_INIT", True)
    monkeypatch.setattr(collectives, "_LIBC_MADVISE", _spy_madvise)
    monkeypatch.setattr(collectives, "_HUGEPAGE_MIN_BYTES", 4096)

    # Non-contiguous view >= threshold must return False without calling madvise.
    base = np.empty((64, 128), dtype=np.float64, order="C")
    non_contig = base[:, ::2]
    assert not non_contig.flags.c_contiguous
    assert non_contig.nbytes >= 4096
    assert collectives._advise_hugepage(non_contig) is False
    assert calls == []

    # C-contiguous array >= threshold succeeds and invokes madvise.
    contig = np.empty((64, 128), dtype=np.float64, order="C")
    assert collectives._advise_hugepage(contig) is True
    assert len(calls) == 1

    # DCL source check: _LIBC_MADVISE_INIT must be tested before reading fn = _LIBC_MADVISE.
    src = inspect.getsource(collectives._advise_hugepage)
    assert src.index("if not _LIBC_MADVISE_INIT:") < src.index("fn = _LIBC_MADVISE")


def test_w27f_audit_p2_4_finite_max_abs_slice_subnormal_later_tiles():
    """_finite_max_abs_slice scans later tiles with underflowing squares (tile_max2 == 0)
    whenever best_mag2 == 0.0, even after an earlier subnormal set best_abs > 0."""
    from gw.gw_init import _finite_max_abs_slice

    tile_elems = (1 << 20) // 16  # 65,536 complex128 elements per 1 MiB tile
    arr = np.zeros(3 * tile_elems, dtype=np.complex128)
    arr[5] = 1.0e-200 + 0.0j
    arr[tile_elems + 17] = 5.0e-180 + 0.0j
    arr[2 * tile_elems + 29] = 0.0 + 9.0e-170j

    n_bad, n_nan, max_abs = _finite_max_abs_slice(arr)
    assert (n_bad, n_nan) == (0, 0)
    assert max_abs == pytest.approx(9.0e-170, rel=1e-14, abs=0.0)


def test_w27f_audit_p2_5_write_q_host_subtile_nq0_and_invalid_static_double_buf_cap(monkeypatch):
    """write_q_host_subtile handles nq_sub == 0 cleanly on the strip path, and
    _InvalidStaticSubtileSource respects collectives._double_buf_strip_cap()."""
    from common import collectives
    from gw import ppm_sigma as ps

    mesh = _mesh2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))

    # A) write_q_host_subtile with nq_sub == 0 (forced onto GPU strip branch) must not IndexError.
    spill = collectives.allocate_q_host_spill((2, 8, 8), np.complex128, sh, preallocate=True)
    empty_sub = jax.device_put(np.zeros((0, 8, 8), dtype=np.complex128), sh)
    monkeypatch.setattr(collectives, "_is_cpu_array", lambda _a: False)
    collectives.write_q_host_subtile(spill, empty_sub, 0, 0, 4, 0, 0, 4, delete=True)
    assert empty_sub.is_deleted()
    spill.delete()

    # B) _InvalidStaticSubtileSource respects PINNED_BURST_FLUSH_BYTES via _double_buf_strip_cap().
    rng = np.random.default_rng(27205)
    nq, n_mu = 1, 16
    om_np = (0.5 + np.abs(rng.standard_normal((nq, n_mu, n_mu)))).astype(np.float64)
    b_np = (rng.normal(size=(nq, n_mu, n_mu)) + 1j * rng.normal(size=(nq, n_mu, n_mu))).astype(np.complex128)
    val_np = rng.random((nq, n_mu, n_mu)) > 0.4
    om_sp = _make_q_host_spill(om_np, sh)
    b_sp = _make_q_host_spill(b_np, sh)
    val_sp = _make_q_host_spill(val_np, sh)

    # Lower ONLY PINNED_BURST_FLUSH_BYTES (leave _H2D_CHUNK_BYTES & _INVALID_STATIC_STRIP_CAP_BYTES large):
    # strip_cap = 800 // 2 = 400 B -> at 25 B/elem & 8 cols/row (200 B/row) => strip_rows = 2 (<= 4 strips).
    monkeypatch.setattr(collectives, "PINNED_BURST_FLUSH_BYTES", 800)
    put_shapes: list[tuple[int, ...]] = []
    orig_put = collectives.put_local_device_shards

    def _spy_put(gshape, shd, pairs):
        put_shapes.append(tuple(int(s) for s in gshape))
        return orig_put(gshape, shd, pairs)

    monkeypatch.setattr(collectives, "put_local_device_shards", _spy_put)
    src = ps._InvalidStaticSubtileSource(
        mesh_xy=mesh, omega_q=om_sp, b_q=b_sp, valid_mask_q=val_sp,
        fallback_omega=1.25, n_invalid_q=np.array([10], dtype=np.int64),
    )
    got = np.asarray(collectives.gather_to_host(src.read_subtile_3d(0, n_mu // 2, 0, n_mu // 2, sh)))
    ref = np.where((om_np > 1e-14) & (~val_np), (-2.0 / 1.25) * b_np, 0.0)
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)
    # 4 strips * 3 fields (Omega, B, valid) = 12 puts, each strip global height = 2 * 2 = 4 (local h = 2).
    assert len(put_shapes) == 12
    assert all(s == (1, 4, 16) for s in put_shapes)
    om_sp.delete()
    b_sp.delete()
    val_sp.delete()
