"""Wave 28B unit tests: DiskPoleSource (SlabIO), eager Host RAM releases,
first-class Host RAM planning, and per-stage Host RSS peak telemetry.

Covers:
1. ``DiskPoleStore`` & ``DiskPoleSource`` bit-exact (``0.0``) parity vs ``MemoryPoleSource``:
   - ``P=1`` and ``P=4`` (``2x2``) meshes, multi-``q``, non-32-multiple ``nl`` (bit-packed
     ``int32`` ``valid_mask_bits``), ``n_p=1`` GN-PPM (TRS + broken-TRS ``B_odd``) and
     ``n_p=2`` MPA (``complex128`` poles).
   - ``read_subtile_2d`` (1-col, 2-col, 3-col, partial trailing), ``read_row_slab``,
     ``read(pole_slice=...)``, ``summarize_host_staged()``, clean scratch file unlink on
     ``release()`` and on error, plus DVS collective guard (``GATE disk_poles_on_dvs``).
2. ``finalize_disk_gn_ppm_fit`` bit-exact parity vs ``finalize_host_staged_gn_ppm_fit``
   (TRS and broken-TRS ``ordered=True``, extreme tail coarsening, ``odd_even_residue_ratio``).
3. End-to-end ``compute_screening_host_staged`` -> ``compute_sigma_c_ppm_omega_grid``
   bit-exact (``0.000e+00 eV``) parity between ``LORRAX_DISK_POLES=1`` and ``0`` across
   TRS / broken-TRS and ``invalid_mode="static_limit"`` / ``"zero"``, plus tri-state policy.
4. ``MEMORY PLAN`` Host RAM pricing, ``Host Est`` column, ``memory_plan_host_warning``,
   and SLURM/cgroup budget detection (verifying 80 Ry 86,910 ``P=16`` drops cleanly to
   ``<= 47 GB/rank = 188 GB/node`` on ``restart=True``, and 60k auto vs forced).
5. Eager host releases (``_maybe_trim_host_heap``, ``_release_screening_spills``) and
   per-stage measured Host RSS peak tracking (``common.timing`` + ``GWProductionReport.timings``).
"""
from __future__ import annotations

import os
import sys
import types
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh(px: int, py: int) -> Mesh:
    devs = jax.devices()
    if len(devs) < px * py:
        pytest.skip(f"Need >= {px * py} JAX devices; got {len(devs)}")
    return Mesh(np.array(devs[: px * py]).reshape(px, py), ("x", "y"))


def _make_pole_arrays(rng, *, n_p: int, n_q: int, n_mu: int, complex_omega: bool, ordered: bool):
    om_re = rng.uniform(0.15, 6.5, size=(n_p, n_q, n_mu, n_mu))
    if complex_omega:
        om_im = -rng.uniform(0.01, 0.4, size=(n_p, n_q, n_mu, n_mu))
        om = (om_re + 1j * om_im).astype(np.complex128)
    else:
        om = om_re.astype(np.float64)
    b = (rng.normal(size=(n_p, n_q, n_mu, n_mu)) + 1j * rng.normal(size=(n_p, n_q, n_mu, n_mu))).astype(
        np.complex128
    ) * 0.25
    b_odd = (
        (rng.normal(size=(n_p, n_q, n_mu, n_mu)) + 1j * rng.normal(size=(n_p, n_q, n_mu, n_mu))).astype(
            np.complex128
        ) * 0.05
        if ordered else None
    )
    valid = rng.random(size=(n_q, n_mu, n_mu)) > 0.12
    # Inject a few invalid entries on q=0 to exercise masking and invalid-static paths.
    valid[0, 0, 0] = False
    valid[0, -1, -1] = False
    return om, b, b_odd, valid


# ---------------------------------------------------------------------------
# 1. DiskPoleStore & DiskPoleSource bit-exact parity vs MemoryPoleSource
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mesh_shape,n_mu_pad,n_mu_log", [((1, 1), 38, 38), ((2, 2), 76, 75)])
@pytest.mark.parametrize("ordered", [False, True])
def test_w28b_1_disk_pole_source_ppm_bit_exact_parity_and_cleanup(
    tmp_path, monkeypatch, mesh_shape, n_mu_pad, n_mu_log, ordered
):
    from common import collectives as coll
    from file_io import _slab_io_serial, slab_io
    from gw.mpa.poles import (
        DiskPoleSource,
        DiskPoleStore,
        make_disk_pole_scratch_path,
        pack_bool_mask_bits_np,
        unpack_bool_mask_bits_np,
    )
    from gw.mpa.sigma import MemoryPoleSource

    if mesh_shape == (1, 1) and not slab_io.probe_availability()[0]:
        monkeypatch.setattr(slab_io, "mesh_is_emulated", lambda m: True)
        monkeypatch.setattr(_slab_io_serial, "mesh_is_emulated", lambda m: True)

    # Unit check on bit-packing with non-32-multiple nl (nl=38 -> 2 int32 words).
    rng = np.random.default_rng(28001 + mesh_shape[0] * 10 + int(ordered))
    m_raw = rng.random(size=(3, 5, 38)) > 0.3
    packed = pack_bool_mask_bits_np(m_raw)
    assert packed.dtype == np.int32 and packed.shape == (3, 5, 2)
    np.testing.assert_array_equal(unpack_bool_mask_bits_np(packed, n_cols=38), m_raw)

    mesh = _mesh(*mesh_shape)
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    n_q = 3
    om, b, b_odd, valid = _make_pole_arrays(
        rng, n_p=1, n_q=n_q, n_mu=n_mu_pad, complex_omega=False, ordered=ordered
    )

    # Build DiskPoleStore via 1-q streaming writes (tiny strip cap to exercise multi-strip).
    scratch_path = make_disk_pole_scratch_path(str(tmp_path), tag="unit_ppm")
    store = DiskPoleStore(
        scratch_path,
        n_p=1,
        n_q=n_q,
        n_mu_pad=n_mu_pad,
        mesh_xy=mesh,
        omega_dtype=np.float64,
        ordered=ordered,
        has_valid=True,
        owned=True,
        write_strip_cap_bytes=8192,
        read_strip_cap_bytes=16384,
    )
    store.open_write()
    for q in range(n_q):
        o_q = coll.device_put_process_local(om[0, q : q + 1], sh3)
        b_q = coll.device_put_process_local(b[0, q : q + 1], sh3)
        g_q = coll.device_put_process_local(valid[q : q + 1], sh3)
        d_q = coll.device_put_process_local(b_odd[0, q : q + 1], sh3) if ordered else None
        store.write_1q(q, o_q, b_q, g_q, d_q, delete=True)
    store.finish_writes()
    assert store._posix_fd is not None and store.unlinked and not os.path.exists(store.path)

    # Verify count_invalid() matches numpy exactly.
    n_tot_q, inv_q = store.count_invalid()
    exp_inv_q = np.array([int(np.count_nonzero(~valid[q])) for q in range(n_q)], dtype=np.int64)
    exp_tot_q = np.full(n_q, n_mu_pad * n_mu_pad, dtype=np.int64)
    np.testing.assert_array_equal(inv_q, exp_inv_q)
    np.testing.assert_array_equal(n_tot_q, exp_tot_q)

    # Build reference MemoryPoleSource(host_staged=True) with identical live masking.
    live = valid & (om[0] > 1e-14)
    om_masked = np.where(live, om[0], 0.0)
    b_masked = np.where(live, b[0], 0.0)
    d_masked = np.where(live, b_odd[0], 0.0) if ordered else None
    om_sp = coll.spill_to_q_host(coll.device_put_process_local(om_masked, sh3), delete=True)
    b_sp = coll.spill_to_q_host(coll.device_put_process_local(b_masked, sh3), delete=True)
    d_sp = (
        coll.spill_to_q_host(coll.device_put_process_local(d_masked, sh3), delete=True)
        if ordered else None
    )
    mem_src = MemoryPoleSource(
        om_sp, b_sp, d_sp,
        consume=False, n_mu_logical=n_mu_log, mesh_xy=mesh,
        already_packed=False, provenance={}, host_staged=True,
    )
    disk_src = DiskPoleSource.from_ppm_disk_store(
        store,
        consume=True,
        keep_invalid=False,
        n_mu_logical=n_mu_log,
        mesh_xy=mesh,
        already_packed=False,
        provenance={},
    )

    try:
        with disk_src:
            # 1) summarize_host_staged exact parity
            from gw.ppm_sigma import branches_for_omega_grid
            branches = branches_for_omega_grid(
                np.linspace(-0.2, 0.2, 5, dtype=np.float64),
                E_cond=np.array([[0.3, 0.8]], dtype=np.float64),
                H_val=np.array([[0.4, 0.9]], dtype=np.float64),
                cond_mask=np.ones((1, 2), dtype=bool),
                val_mask=np.ones((1, 2), dtype=bool),
            )
            sum_mem = mem_src.summarize_host_staged(
                branches, regularization_width_ry=0.03, edge_factor=1.5
            )
            sum_disk = disk_src.summarize_host_staged(
                branches, regularization_width_ry=0.03, edge_factor=1.5
            )
            assert sum_disk == sum_mem

            # 2) read_subtile_2d bit-exact parity across 1-col, 2-col, 3-col, partial trailing
            ml = n_mu_pad // mesh_shape[0]
            nl = n_mu_pad // mesh_shape[1]
            for r0, r_cnt, c0, c_cnt in [
                (0, 5, 0, 1),
                (3, 7, 4, 2),
                (ml - 4, 4, nl - 5, 5),
                (0, ml, 0, nl),
            ]:
                om_m, b_m, d_m = mem_src.read_subtile_2d(r0, r_cnt, c0, c_cnt)
                om_d, b_d, d_d = disk_src.read_subtile_2d(r0, r_cnt, c0, c_cnt)
                np.testing.assert_array_equal(np.asarray(jax.device_get(om_d)), np.asarray(jax.device_get(om_m)))
                np.testing.assert_array_equal(np.asarray(jax.device_get(b_d)), np.asarray(jax.device_get(b_m)))
                if ordered:
                    np.testing.assert_array_equal(
                        np.asarray(jax.device_get(d_d)), np.asarray(jax.device_get(d_m))
                    )
                else:
                    assert d_d is None and d_m is None

            # 3) read_row_slab bit-exact parity
            om_ms, b_ms, d_ms = mem_src.read_row_slab(2, min(9, ml - 2))
            om_ds, b_ds, d_ds = disk_src.read_row_slab(2, min(9, ml - 2))
            np.testing.assert_array_equal(np.asarray(jax.device_get(om_ds)), np.asarray(jax.device_get(om_ms)))
            np.testing.assert_array_equal(np.asarray(jax.device_get(b_ds)), np.asarray(jax.device_get(b_ms)))
            if ordered:
                np.testing.assert_array_equal(
                    np.asarray(jax.device_get(d_ds)), np.asarray(jax.device_get(d_ms))
                )

            # 4) full read(pole_slice=slice(0, 1)) bit-exact parity
            bm = mem_src.read(pole_slice=slice(0, 1), return_sharded=True, include_odd=ordered)
            bd = disk_src.read(pole_slice=slice(0, 1), return_sharded=True, include_odd=ordered)
            np.testing.assert_array_equal(np.asarray(jax.device_get(bd[0])), np.asarray(jax.device_get(bm[0])))
            np.testing.assert_array_equal(np.asarray(jax.device_get(bd[1])), np.asarray(jax.device_get(bm[1])))
            if ordered:
                np.testing.assert_array_equal(
                    np.asarray(jax.device_get(bd[2])), np.asarray(jax.device_get(bm[2]))
                )
    finally:
        disk_src.release()
        mem_src.release()

    # Scratch file MUST be unlinked after release()!
    assert not os.path.exists(scratch_path)


def test_w28b_1b_disk_pole_source_multipole_mpa_and_dvs_guard(tmp_path, monkeypatch):
    """Multi-pole MPA (n_p=2, complex128) bit-exact parity + DVS collective limit refusal."""
    from common import collectives as coll
    from file_io import paths as io_paths
    from gw.mpa.poles import DiskPoleSource, make_disk_pole_scratch_path
    from gw.mpa.sigma import MemoryPoleSource

    mesh = _mesh(2, 2)
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(28011)
    n_p, n_q, n_mu = 2, 2, 12
    om, b, _, _ = _make_pole_arrays(rng, n_p=n_p, n_q=n_q, n_mu=n_mu, complex_omega=True, ordered=False)
    om_j = coll.device_put_process_local(om, sh4)
    b_j = coll.device_put_process_local(b, sh4)

    mem_src = MemoryPoleSource(
        om_j, b_j, None,
        consume=False, n_mu_logical=10, mesh_xy=mesh, already_packed=False,
        provenance={},
    )
    disk_src = DiskPoleSource.from_arrays(
        om_j, b_j, None,
        scratch_path=make_disk_pole_scratch_path(str(tmp_path), tag="mpa_unit"),
        n_mu_logical=10,
        mesh_xy=mesh,
        provenance={},
        already_packed=False,
        consume=False,
    )
    scratch_path = disk_src.path
    assert disk_src._store._posix_fd is not None and disk_src._store.unlinked and not os.path.exists(scratch_path)
    try:
        with disk_src:
            for ps in (slice(0, 1), slice(1, 2), slice(0, 2)):
                bm = mem_src.read(pole_slice=ps, return_sharded=True)
                bd = disk_src.read(pole_slice=ps, return_sharded=True)
                np.testing.assert_array_equal(
                    np.asarray(jax.device_get(bd[0])), np.asarray(jax.device_get(bm[0]))
                )
                np.testing.assert_array_equal(
                    np.asarray(jax.device_get(bd[1])), np.asarray(jax.device_get(bm[1]))
                )
            # 2D sub-tile read across all n_p=2 poles!
            om_sub, b_sub, d_sub = disk_src.read_subtile_2d(1, 3, 2, 4, pole_slice=slice(0, 2))
            assert d_sub is None
            assert om_sub.shape == (2, 2, 6, 8)
            om_full = np.asarray(jax.device_get(mem_src.read(pole_slice=slice(0, 2), return_sharded=True)[0]))
            # Check rank-0 local slice (rows [1:4], cols [2:6])
            np.testing.assert_array_equal(
                np.asarray(jax.device_get(om_sub))[:, :, :3, :4],
                om_full[:, :, 1:4, 2:6],
            )
    finally:
        disk_src.release()
    assert not os.path.exists(scratch_path)

    # DVS guard refuses large scratch files on DVS mountpoints.
    monkeypatch.setattr(io_paths, "dvs_reason", lambda p: "path is on CFS/DVS")
    with pytest.raises(RuntimeError, match="GATE disk_poles_on_dvs"):
        make_disk_pole_scratch_path(
            str(tmp_path), tag="dvs_test", expected_bytes=io_paths.DVS_COLLECTIVE_LIMIT + 1
        )


# ---------------------------------------------------------------------------
# 2. finalize_disk_gn_ppm_fit bit-exact parity vs finalize_host_staged_gn_ppm_fit
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ordered", [False, True])
def test_w28b_2_finalize_disk_gn_ppm_fit_bit_exact_parity(tmp_path, ordered):
    """Exact global tail coarsening + in-place B_odd on DiskPoleStore vs QHostSpill."""
    from common import collectives as coll
    from gw.minimax_screening import finalize_host_staged_gn_ppm_fit
    from gw.mpa.poles import DiskPoleStore, finalize_disk_gn_ppm_fit, make_disk_pole_scratch_path

    mesh = _mesh(2, 2)
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(28021 + int(ordered))
    # Choose large enough mode count (3 * 36 * 36 = 3888) so n_valid // 1000 >= 3 tails coarsen!
    n_q, n_mu = 3, 36
    om_raw = np.exp(rng.normal(0.0, 2.5, size=(n_q, n_mu, n_mu))).astype(np.float64)
    # Inject extreme low/high tails symmetrically under (q, mu, nu) <-> (-q, nu, mu)
    # so the orbit-interior rule keeps BOTH low and high tails!
    om_raw[0, 0, :6] = 1e-6 * np.arange(1, 7)
    om_raw[0, :6, 0] = 1e-6 * np.arange(1, 7)
    om_raw[1, 1, :6] = 1e-6 * np.arange(1, 7)
    om_raw[2, :6, 1] = 1e-6 * np.arange(1, 7)
    om_raw[0, 2, :6] = 1e5 * np.arange(1, 7)
    om_raw[0, :6, 2] = 1e5 * np.arange(1, 7)
    om_raw[1, 3, :6] = 1e5 * np.arange(1, 7)
    om_raw[2, :6, 3] = 1e5 * np.arange(1, 7)
    b_raw = (rng.normal(size=(n_q, n_mu, n_mu)) + 1j * rng.normal(size=(n_q, n_mu, n_mu))).astype(np.complex128)
    valid_raw = rng.random(size=(n_q, n_mu, n_mu)) > 0.05
    valid_raw[0, 0, :6] = valid_raw[0, :6, 0] = True
    valid_raw[1, 1, :6] = valid_raw[2, :6, 1] = True
    valid_raw[0, 2, :6] = valid_raw[0, :6, 2] = True
    valid_raw[1, 3, :6] = valid_raw[2, :6, 3] = True
    a_odd_raw = (
        (rng.normal(size=(n_q, n_mu, n_mu)) + 1j * rng.normal(size=(n_q, n_mu, n_mu))).astype(np.complex128) * 0.1
        if ordered else None
    )

    # q=0 self-negative, q=1 <-> q=2 partner pair (involution)
    p_rows = np.array([0, 2, 1], dtype=np.int32)
    stars = np.array([1, 2, 2], dtype=np.int64)
    elig = valid_raw & np.isfinite(om_raw) & (om_raw > 0.0)
    n_valid = int(np.sum([stars[q] * int(np.count_nonzero(elig[q])) for q in range(n_q)]))
    om_min = float(om_raw[elig].min())
    om_max = float(om_raw[elig].max())

    # Reference host-staged QHostSpill finalize
    om_sp = coll.spill_to_q_host(coll.device_put_process_local(om_raw, sh3), delete=True)
    b_sp = coll.spill_to_q_host(coll.device_put_process_local(b_raw, sh3), delete=True)
    v_sp = coll.spill_to_q_host(coll.device_put_process_local(valid_raw, sh3), delete=True)
    ao_sp = (
        coll.spill_to_q_host(coll.device_put_process_local(a_odd_raw, sh3), delete=True)
        if ordered else None
    )
    om_ref, b_ref, d_ref, stats_ref = finalize_host_staged_gn_ppm_fit(
        om_sp, b_sp, v_sp,
        a_odd_host=ao_sp,
        z_probe=1.0j,
        fallback_omega=1.0,
        n_valid=n_valid,
        omega_min_raw=om_min,
        omega_max_raw=om_max,
        coarsen_extreme_tails=True,
        ordered=ordered,
        q_star=stars,
        q_partner_table=(p_rows, None),
        xy_mesh=mesh,
        _chunk_bytes=4096,
    )
    assert stats_ref["n_tail_low"] > 0 and stats_ref["n_tail_high"] > 0

    # DiskPoleStore finalize
    path = make_disk_pole_scratch_path(str(tmp_path), tag="fin_unit")
    store = DiskPoleStore(
        path,
        n_p=1,
        n_q=n_q,
        n_mu_pad=n_mu,
        mesh_xy=mesh,
        omega_dtype=np.float64,
        ordered=ordered,
        has_valid=True,
        owned=True,
        write_strip_cap_bytes=4096,
        read_strip_cap_bytes=8192,
    )
    store.open_write()
    for q in range(n_q):
        store.write_1q(
            q,
            coll.device_put_process_local(om_raw[q : q + 1], sh3),
            coll.device_put_process_local(b_raw[q : q + 1], sh3),
            coll.device_put_process_local(valid_raw[q : q + 1], sh3),
            coll.device_put_process_local(a_odd_raw[q : q + 1], sh3) if ordered else None,
            delete=True,
        )
    store.finish_writes()

    try:
        store, stats_disk = finalize_disk_gn_ppm_fit(
            store,
            z_probe=1.0j,
            fallback_omega=1.0,
            n_valid=n_valid,
            omega_min_raw=om_min,
            omega_max_raw=om_max,
            coarsen_extreme_tails=True,
            ordered=ordered,
            q_star=stars,
            q_partner_table=(p_rows, None),
            xy_mesh=mesh,
            _chunk_bytes=4096,
        )
        assert stats_disk["n_tail_low"] == stats_ref["n_tail_low"]
        assert stats_disk["n_tail_high"] == stats_ref["n_tail_high"]
        assert stats_disk["omega_min_after"] == stats_ref["omega_min_after"]
        assert stats_disk["omega_max_after"] == stats_ref["omega_max_after"]
        assert stats_disk["tail_anchor_omega"] == stats_ref["tail_anchor_omega"]
        if ordered:
            assert stats_disk["odd_even_residue_ratio"] == pytest.approx(
                stats_ref["odd_even_residue_ratio"], rel=0.0, abs=0.0
            )
        else:
            assert stats_disk["odd_even_residue_ratio"] is None

        # Compare every single element of Omega, B, and B_odd bit-for-bit!
        io = store.open_io("r")
        for q in range(n_q):
            om_d = np.asarray(jax.device_get(store.read_1q_field(io, "Omega", q, p_idx=0)))
            b_d = np.asarray(jax.device_get(store.read_1q_field(io, "B", q, p_idx=0)))
            om_m = np.asarray(jax.device_get(coll.slice_host_spill(om_ref, q, q + 1)))
            b_m = np.asarray(jax.device_get(coll.slice_host_spill(b_ref, q, q + 1)))
            np.testing.assert_array_equal(om_d, om_m)
            np.testing.assert_array_equal(b_d, b_m)
            if ordered:
                d_d = np.asarray(jax.device_get(store.read_1q_field(io, "B_odd", q, p_idx=0)))
                d_m = np.asarray(jax.device_get(coll.slice_host_spill(d_ref, q, q + 1)))
                np.testing.assert_array_equal(d_d, d_m)
    finally:
        store.release()
        for sp in (om_ref, b_ref, v_sp, d_ref):
            if sp is not None:
                coll.release_host_spill(sp)
    assert not os.path.exists(path)


# ---------------------------------------------------------------------------
# 3. End-to-end screening -> Sigma_c bit-exact parity (LORRAX_DISK_POLES=1 vs 0)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("trs_allowed", [True, False])
@pytest.mark.parametrize("invalid_mode", ["static_limit", "zero"])
def test_w28b_3_end_to_end_screening_to_sigma_c_bit_exact_parity(
    tmp_path, monkeypatch, trs_allowed, invalid_mode
):
    """End-to-end compute_screening_host_staged -> compute_sigma_c_ppm_omega_grid
    produces 0.000e+00 bit-exact Sigma_c parity between HostPoleSource and DiskPoleSource,
    with 0 B host pole retention and clean scratch unlink."""
    from dataclasses import replace

    from common import collectives as coll
    from ffi import fft as F
    from gw.gw_config import ComputeMode, HeadCorrection
    from gw.minimax_screening import build_static_quadrature
    from gw.ppm_sigma import compute_sigma_c_ppm_omega_grid
    from gw.screening import (
        ScreeningRequest,
        compute_screening_host_staged,
        screening_host_staging_plan,
    )
    from lxkit import memory as _lx_mem

    # Keep available room constant across RAM vs Disk runs so both pick identical
    # axis/face summation order for bit-exact (0.000e+00 eV) comparison.
    monkeypatch.setattr(_lx_mem, "room", lambda **kw: 4.0e9)

    # Import small crystal fixture helper from w27g tests.
    tests_unit_dir = str(Path(__file__).resolve().parent)
    if tests_unit_dir not in sys.path:
        sys.path.insert(0, tests_unit_dir)
    from test_unit_w27g_memory_floors import _build_small_crystal, _make_cfg

    mesh = _mesh(2, 2)
    fx = _build_small_crystal(mesh, trs_allowed=trs_allowed, seed=28031 + int(trs_allowed))
    mu = int(fx.meta.n_rmu)
    cfg = _make_cfg(ComputeMode.GN_PPM, head_correction=HeadCorrection.OFF, omega_p=1.0)
    cfg.ppm = replace(cfg.ppm, invalid_mode=invalid_mode)
    quad, e_ref = build_static_quadrature(fx.wfns, cfg.minimax_config, print_fn=lambda *a, **k: None)
    requests = [
        ScreeningRequest(omega_ry=0.0j, role="static"),
        ScreeningRequest(omega_ry=1.0j, role="probe"),
    ]
    omega_grid_ry = np.linspace(-0.2, 0.2, 5, dtype=np.float64)

    def _run_once(env_val: str):
        monkeypatch.setenv("LORRAX_DISK_POLES", env_val)
        host_plan = screening_host_staging_plan(
            n_mu=mu, n_q=fx.meta.nk_tot, ranks=4, F_bytes=1e6, budget_bytes=1e9,
            platform="CPU", mode=ComputeMode.GN_PPM, trs_allowed=trs_allowed,
            persist_w0=False, persist_v=False, eager_head_fold=True,
            _force_host_staged=True,
        )
        assert host_plan.disk_backed_poles is (env_val == "1")
        with F.xla_reference():
            W_res = compute_screening_host_staged(
                fx.wfns, fx.V_op, requests,
                quad=quad, e_ref=e_ref, sym=fx.sym, centroid_indices=fx.cidx,
                config=cfg, meta=fx.meta, mesh_xy=mesh, host_plan=host_plan,
                release_v=False, release_w0=True, run_dir=str(tmp_path),
                print_fn=lambda *a, **k: None,
            )
            ppm = W_res["ppm_prefitted"]
            scratch_path = None
            if env_val == "1":
                assert ppm.B_q is None and ppm.Omega_q is None and ppm.valid_mask_q is None
                assert ppm.disk_pole_store is not None
                scratch_path = ppm.disk_pole_store.path
                assert ppm.disk_pole_store._posix_fd is not None and ppm.disk_pole_store.unlinked and not os.path.exists(scratch_path)
            else:
                assert ppm.disk_pole_store is None
                assert coll.is_host_spill(ppm.B_q) and coll.is_host_spill(ppm.Omega_q)

            sig = compute_sigma_c_ppm_omega_grid(
                fx.wfns, ppm, fx.meta, mesh,
                ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
                ansatz="gn_ppm", screening_diagrams=cfg.screening.diagrams,
                omega_grid_ry=omega_grid_ry,
                consume_ppm=True,
                print_fn=lambda *a, **k: None,
            )
            if scratch_path is not None:
                assert not os.path.exists(scratch_path), "DiskPoleStore scratch file was not unlinked!"
            def _extract_cube(obj):
                if obj is None:
                    return None
                if hasattr(obj, "matrices"):
                    return np.stack([np.asarray(jax.device_get(m)) for m in obj.matrices], axis=0)
                return np.asarray(jax.device_get(obj))

            sig_c = _extract_cube(sig.sigma_c_kij)
            sig_odd = _extract_cube(sig.sigma_c_odd_kij)
            odd_ratio = ppm.odd_even_residue_ratio
            for g in W_res.get("_gamma_rows", {}).values():
                coll.release_host_spill(g)
            return sig_c, sig_odd, odd_ratio

    sig_ram, odd_ram, ratio_ram = _run_once("0")
    sig_disk, odd_disk, ratio_disk = _run_once("1")
    np.testing.assert_array_equal(sig_disk, sig_ram)
    assert odd_disk is None and odd_ram is None
    if trs_allowed:
        assert ratio_ram is None and ratio_disk is None
    else:
        assert ratio_ram is not None and ratio_ram > 0.0
        assert ratio_disk == ratio_ram


def test_w28b_3b_disk_poles_env_policy_and_small_gpu_promotion(monkeypatch):
    """LORRAX_DISK_POLES=1|0|auto policy including promotion on small 4xA100 runs."""
    from gw.gw_config import ComputeMode
    from gw.mpa.poles import disk_poles_policy
    from gw.screening import screening_host_staging_plan

    for raw, exp in [("auto", "auto"), ("", "auto"), ("1", "on"), ("on", "on"), ("0", "off"), ("false", "off")]:
        monkeypatch.setenv("LORRAX_DISK_POLES", raw)
        assert disk_poles_policy() == exp

    # Small 4xA100 deck where resident_peak << 63.4 GB:
    small_kw = dict(
        n_mu=4096, n_q=4, ranks=4, F_bytes=1.0e9, budget_bytes=63.4e9,
        platform="CUDA", mode=ComputeMode.GN_PPM, trs_allowed=True,
        host_budget_bytes=42.2e9,
    )
    monkeypatch.setenv("LORRAX_DISK_POLES", "auto")
    p_auto = screening_host_staging_plan(**small_kw)
    assert p_auto.mode == "resident" and p_auto.disk_backed_poles is False

    # Setting LORRAX_DISK_POLES=1 promotes small 4xA100 run so parity can be force-tested!
    monkeypatch.setenv("LORRAX_DISK_POLES", "1")
    p_on = screening_host_staging_plan(**small_kw)
    assert p_on.mode == "host_staged" and p_on.disk_backed_poles is True
    assert "forced_disk_poles" in p_on.reason


# ---------------------------------------------------------------------------
# 4. MEMORY PLAN Host RAM pricing, Host Est column, warning & SLURM detection
# ---------------------------------------------------------------------------


def test_w28b_4_memory_plan_host_pricing_warnings_and_slurm_detection(monkeypatch):
    """80 Ry 86.9k P=16 drops cleanly to <= 47 GB/rank (188 GB/node) with DiskPoleSource;
    Host Est column, host warnings, and SLURM_MEM_PER_NODE detection work cleanly."""
    from common import gpu_utils, memory_plan as mp
    from common.report_blocks import WIDTH

    base80 = dict(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=86910,
        nspinor=1, mesh_shape=(4, 4), budget_bytes=63.4e9, ngkmax=45000,
        fft_grid=(120, 120, 120), kgrid=(3, 3, 1), compute_mode="gn_ppm",
        restart=True,
    )
    M = 16.0 * (86910.0 ** 2) / 16.0
    QM = 5.0 * M

    # 1) DiskPoleSource OFF: Screening = 68.01 GB/rank (272 GB/node), Sigma = 65.65 GB/rank -> OVER-NODE WARNING!
    monkeypatch.setenv("LORRAX_DISK_POLES", "0")
    plan_off = mp.build_gw_memory_plan(**base80)
    assert "DiskPoleSource" not in plan_off.host_policies
    assert plan_off.host_peak_bytes == pytest.approx(9.0e9 + 1.5625 * QM, rel=1e-3)
    assert plan_off.stages[3].host_peak_bytes == pytest.approx(9.0e9 + 1.5 * QM, rel=1e-3)
    warn_off = mp.memory_plan_host_warning(plan_off)
    assert warn_off is not None and warn_off.id == "estimated_host_memory_over_node"
    assert "LORRAX_DISK_POLES=1" in (warn_off.fix or "")

    # 2) DiskPoleSource AUTO: auto-triggers on 256 GB Perlmutter node!
    #    Drops peak Host RAM to 46.77 GB/rank = 187.07 GB/node <= 47 GB/rank (NO warning!)
    #    and drops Stage 4 Sigma from 65.65 GB -> 9.00 GB/rank (-56.65 GB/rank = -226.6 GB/node)!
    monkeypatch.setenv("LORRAX_DISK_POLES", "auto")
    plan_on = mp.build_gw_memory_plan(**base80)
    assert "DiskPoleSource" in plan_on.host_policies
    assert plan_on.host_peak_bytes == pytest.approx(9.0e9 + QM, rel=1e-3)
    assert plan_on.host_peak_bytes <= 47.0e9
    assert plan_on.host_peak_bytes * 4.0 <= 188.0e9
    assert plan_on.stages[3].host_peak_bytes == pytest.approx(9.0e9, rel=1e-3)
    assert plan_off.stages[3].host_peak_bytes - plan_on.stages[3].host_peak_bytes > 56.0e9
    assert plan_on.host_peak_stage == "Screening chi0 & W"
    assert mp.memory_plan_host_warning(plan_on) is None

    for verbose in (False, True):
        lines = mp.memory_plan_lines(plan_on, verbose=verbose)
        txt = "\n".join(lines)
        assert "Host Est" in txt
        assert "host peak est." in txt
        assert "DiskPoleSource" in txt
        assert all(len(ln) <= WIDTH for ln in lines), f"Line > {WIDTH}: {[ln for ln in lines if len(ln) > WIDTH]}"
        if verbose:
            assert "host budget" in txt

    # 3) 80 Ry 60,000 P=16 restart=True: auto keeps poles in RAM (45 GB/rank), forced drops Sigma -27 GB/rank.
    base60 = dict(base80, n_mu=60000)
    monkeypatch.setenv("LORRAX_DISK_POLES", "auto")
    p60_auto = mp.build_gw_memory_plan(**base60)
    assert "DiskPoleSource" not in p60_auto.host_policies
    assert mp.memory_plan_host_warning(p60_auto) is None
    monkeypatch.setenv("LORRAX_DISK_POLES", "1")
    p60_on = mp.build_gw_memory_plan(**base60)
    assert "DiskPoleSource" in p60_on.host_policies
    assert p60_auto.stages[3].host_peak_bytes - p60_on.stages[3].host_peak_bytes == pytest.approx(
        1.5 * 5.0 * 16.0 * (60000.0 ** 2) / 16.0, rel=1e-3
    )

    # 4) CPU plans omit Host Est column, host peak est., and host warnings.
    monkeypatch.setenv("LORRAX_DISK_POLES", "auto")
    plan_cpu = mp.build_gw_memory_plan(**dict(base80, n_mu=1000, backend="CPU"))
    assert plan_cpu.host_peak_bytes is None
    assert mp.memory_plan_host_warning(plan_cpu) is None
    cpu_txt = "\n".join(mp.memory_plan_lines(plan_cpu, verbose=True))
    assert "Host Est" not in cpu_txt and "host peak est." not in cpu_txt

    # 5) SLURM_MEM_PER_NODE / SLURM_MEM_PER_CPU detection in gpu_utils.
    monkeypatch.setenv("SLURM_MEM_PER_NODE", "196608")  # 192 GiB in MiB
    monkeypatch.setenv("SLURM_NTASKS_PER_NODE", "4(x4)")
    assert gpu_utils.slurm_mem_limit_bytes() == 196608 * 1024 * 1024
    assert gpu_utils.local_ranks_per_node() == 4
    monkeypatch.setattr(gpu_utils, "get_host_memory_total_gb", lambda: 196608 * 1024 * 1024 / 1e9)
    per_r, node_b, rpn = gpu_utils.detect_host_ram_budget()
    assert rpn == 4
    assert node_b == pytest.approx(196608 * 1024 * 1024, rel=1e-6)
    assert per_r == pytest.approx(0.8 * node_b / 4.0, rel=1e-6)

    monkeypatch.delenv("SLURM_MEM_PER_NODE", raising=False)
    monkeypatch.setenv("SLURM_MEM_PER_CPU", "2048")
    monkeypatch.setenv("SLURM_CPUS_ON_NODE", "64")
    assert gpu_utils.slurm_mem_limit_bytes() == 2048 * 64 * 1024 * 1024


# ---------------------------------------------------------------------------
# 5. Eager host releases + per-stage Host RSS peak telemetry & TIMING host GB
# ---------------------------------------------------------------------------


def test_w28b_5_eager_host_release_and_per_stage_host_rss_telemetry(tmp_path, monkeypatch):
    """Verify _maybe_trim_host_heap opt-out, _release_screening_spills teardown,
    per-stage non-monotonic host_peak in TimingCollector, and host GB column in GW TIMING."""
    from common import collectives as coll, report_blocks as blocks, timing
    from gw.gw_jax import _release_screening_spills
    from gw.production_report import GWProductionReport

    # 1) _maybe_trim_host_heap respects threshold and runtime._MALLOC_TUNE opt-out.
    trimmed = []

    class _FakeMallinfo:
        fordblks = 256 * 1024 * 1024

    monkeypatch.setattr(
        coll, "_glibc_malloc_hooks",
        lambda: (lambda: _FakeMallinfo(), lambda pad: trimmed.append(pad) or 1),
    )
    import runtime
    orig_tune = dict(runtime._MALLOC_TUNE)
    try:
        runtime._MALLOC_TUNE["applied"] = True
        runtime._MALLOC_TUNE["trim_mb"] = 128
        assert coll._maybe_trim_host_heap(64 * 1024 * 1024) is False
        assert trimmed == []
        assert coll._maybe_trim_host_heap(256 * 1024 * 1024) is True
        assert trimmed == [0]
        runtime._MALLOC_TUNE["applied"] = False
        assert coll._maybe_trim_host_heap(256 * 1024 * 1024) is False
        assert len(trimmed) == 1
    finally:
        runtime._MALLOC_TUNE.clear()
        runtime._MALLOC_TUNE.update(orig_tune)

    # 2) _release_screening_spills unconditionally releases DiskPoleStore + QHostSpills.
    released = []

    class _FakeStore:
        def release(self):
            released.append("disk_pole_store")

    mesh = _mesh(1, 1)
    sh3 = NamedSharding(mesh, P(None, "x", "y"))
    sp_om = coll.spill_to_q_host(coll.device_put_process_local(np.ones((1, 4, 4)), sh3), delete=True)
    sp_w0 = coll.spill_to_q_host(coll.device_put_process_local(np.ones((1, 4, 4)), sh3), delete=True)
    sp_gam = coll.spill_to_q_host(coll.device_put_process_local(np.ones((1, 4, 4)), sh3), delete=True)
    W_by_role = {
        "ppm_prefitted": NS(disk_pole_store=_FakeStore(), Omega_q=sp_om, B_q=None, valid_mask_q=None, B_odd_q=None),
        "static": NS(values=sp_w0),
        "_gamma_rows": {"static": sp_gam},
    }
    _release_screening_spills(W_by_role)
    assert released == ["disk_pole_store"]
    assert coll.q_host_spill_nbytes(sp_om) == 0
    assert coll.q_host_spill_nbytes(sp_w0) == 0
    assert coll.q_host_spill_nbytes(sp_gam) == 0
    assert W_by_role["_gamma_rows"] == {}

    # 3) TimingCollector per-stage host_peak does NOT smear Stage A's ru_maxrss onto Stage B!
    tc = timing.TimingCollector()
    # Simulate: Stage A spikes ru_maxrss to 47 GB (RSS 47 GB at exit);
    # Stage B runs at steady 9 GB RSS while ru_maxrss stays flat at 47 GB.
    hw_seq = iter([
        (10_000_000_000, 0),            # Stage A enter
        (47_000_000_000, 37_000_000_000),  # Stage A leave (ru_maxrss rose!)
        (47_000_000_000, 0),            # Stage B enter (ru_maxrss flat)
        (47_000_000_000, 0),            # Stage B leave (ru_maxrss flat)
    ])
    rss_seq = iter([
        10_000_000_000,   # Stage A enter
        12_000_000_000,   # Stage A leave (transient spike already freed before exit!)
        9_000_000_000,    # Stage B enter
        9_500_000_000,    # Stage B leave
    ])
    monkeypatch.setattr(timing, "_host_high_water", lambda: next(hw_seq))
    monkeypatch.setattr(timing, "_host_current_rss", lambda: next(rss_seq))
    with tc.section("stage_a"):
        pass
    with tc.section("stage_b"):
        pass
    recs = {r["name"]: r for r in tc.records()}
    # Stage A caught the 47 GB transient peak because ru_maxrss rose during Stage A!
    assert recs["stage_a"]["host_peak"] == 47_000_000_000
    # Stage B reflects its real 9.5 GB RSS peak instead of inheriting 47 GB!
    assert recs["stage_b"]["host_peak"] == 9_500_000_000
    assert recs["stage_b"]["host"] == 47_000_000_000

    # 4) GWProductionReport.timings renders aligned `host GB` column + peak stage + GB/node!
    def _mk_rec(name, path, secs, dev_b, host_b, host_peak_b):
        return {
            "name": name, "path": path, "depth": len(path) - 1, "count": 1,
            "inclusive": float(secs), "exclusive": float(secs),
            "peak": dev_b, "peak_self": dev_b,
            "peak_ranks": [dev_b, dev_b * 0.95], "peak_self_ranks": [dev_b, dev_b * 0.95],
            "host": host_b, "host_rise": 0,
            "host_ranks": [host_b, host_b * 0.95], "host_rise_ranks": [0, 0],
            "host_peak": host_peak_b, "host_peak_ranks": [host_peak_b, host_peak_b * 0.95],
        }

    gw_recs = [
        _mk_rec("gw_jax.screening", ("gw_jax.screening",), 30.0, 58e9, 46.8e9, 46.8e9),
        _mk_rec("chi.exec", ("gw_jax.screening", "chi.exec"), 12.0, 53.8e9, 46.8e9, 46.8e9),
        _mk_rec("W.exec", ("gw_jax.screening", "W.exec"), 18.0, 60.9e9, 46.8e9, 46.8e9),
        _mk_rec("gw_jax.sigma", ("gw_jax.sigma",), 20.0, 58.7e9, 46.8e9, 9.0e9),
        _mk_rec("sigma.tau_sweep", ("gw_jax.sigma", "sigma.tau_sweep"), 20.0, 58.7e9, 46.8e9, 9.0e9),
    ]
    out_file = tmp_path / "gw_host_timing.out"
    rep = GWProductionReport(str(out_file), runtime=types.SimpleNamespace(process_index=0, facts={}),
                             debug=False, stdout=lambda *a: None)
    monkeypatch.setenv("SLURM_NTASKS_PER_NODE", "4")
    with patch("lxkit.memory.run", return_value={"budget": 63.4e9}):
        rep.timings(gw_recs, wall=50.0, config=NS(compute_mode=NS(value="gn_ppm")))
    rep.close()
    txt = out_file.read_text()
    assert "device GB" in txt and "host GB" in txt
    assert "46.80" in txt and "9.00" in txt
    assert "host peak" in txt and "46.80 GB/rank" in txt and "GB/node" in txt
    assert all(len(ln) <= blocks.WIDTH for ln in txt.splitlines())
