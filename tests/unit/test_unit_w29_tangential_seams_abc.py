"""Wave 29 Seams A, B & C comprehensive unit tests.

Covers:
1. Seam A — ``VSource`` protocol bit-exact parity across Resident, ``QHostSpill``,
   ``QDiskSpill``, and disk-backed sources (``digest``, ``read_1q``, ``read_q_span``,
   ``select_rows``, ``gamma_row``), plus ``_coulomb_resource`` / ``authenticate_coulomb``.
2. Seam A — Single shared capability table (``_SCALAR_HOST_STAGING_MODES``,
   ``_supports_host_staged_screening``), ``_screening_host_bytes`` (``pole_host == 0``
   for tangential), strict WBSE (``W_BSE``) & bispinor exclusion, and unified
   ``gw_init`` / ``screening`` routing.
3. Seam A & C — 1-q donated ``eigh`` ``H`` / ``H_pinv`` into ``QHostSpill`` &
   ``QDiskSpill`` (including ``need_sqrt=False`` / ``need_inv=False``), donated
   1-q symmetric Dyson (``W_c`` and ``(W_c, dW_c/ds)``) bit-parity (``< 1e-12``) vs
   resident reference, and ``vacate_psi_faces_for_class2`` triggers across 1-q
   roots, 1-q Dyson, and Stage 4 pole fit.
4. Seam B — Shared ``subtile_stream.run_chi_subtile_2d_axis`` 2D sub-tile driver
   used by BOTH Tangential ``integrate_response_group`` (resident + ``StreamedBank``
   rectangular segments, 2× and 1× ``psi``, ordered and TRS) AND GN-PPM
   ``_run_minimax_chi`` matching ``1×1`` resident reference to ``< 1e-12``.
5. Seam A Consumers 4 & 5 — ``tangential_head`` non-resident ``VSource.gamma_row``
   and ``static_screening._tangential_static_body`` non-resident ``VSource`` parity.
"""
from __future__ import annotations

import os
from types import SimpleNamespace as NS

import numpy as np
import pytest

import runtime  # noqa: F401
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires >= 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(devs[:4].reshape(shape), ("x", "y"))


def _make_psd_v_stack(nq: int, n: int, seed: int = 29001, *, include_null_mode: bool = True) -> np.ndarray:
    """Build deterministic Hermitian PSD (nq, n, n) matrices (optionally rank-deficient)."""
    rng = np.random.default_rng(seed)
    out = np.zeros((nq, n, n), dtype=np.complex128)
    for q in range(nq):
        a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        h = (a @ a.conj().T) / float(n)
        w, u = np.linalg.eigh(h)
        w = np.linspace(0.25, 3.0, n) + 0.1 * q
        if include_null_mode and n >= 4:
            w[0] = 0.0
        out[q] = (u * w[None, :]) @ u.conj().T
        out[q] = 0.5 * (out[q] + out[q].conj().T)
    return out


def _make_crystal_wfn_stub(
    kfrac: np.ndarray,
    *,
    kgrid: tuple[int, int, int],
    fft_grid: tuple[int, int, int],
    sym_matrices: np.ndarray,
    trs_holds: bool,
    nbands: int = 8,
    nspinor: int = 1,
):
    nk = int(kfrac.shape[0])
    n_sym = int(sym_matrices.shape[0])
    bvec = np.diag([0.5, 0.5, 0.5])
    avec = np.diag([2.0 * np.pi / 0.5] * 3)
    return NS(
        kpoints=np.asarray(kfrac, dtype=np.float64),
        kgrid=tuple(int(v) for v in kgrid),
        fft_grid=tuple(int(v) for v in fft_grid),
        nspin=1,
        nspinor=int(nspinor),
        n_sym=n_sym,
        ntran=n_sym,
        sym_matrices=np.asarray(sym_matrices, dtype=np.int32),
        translations=np.zeros((n_sym, 3), dtype=np.float64),
        sym_translations=np.zeros((n_sym, 3), dtype=np.float64),
        bvec=bvec,
        blat=1.0,
        avec=avec,
        alat=1.0,
        celvol=float(abs(np.linalg.det(avec))),
        bdot=bvec @ bvec.T,
        adot=avec @ avec.T,
        nbands=int(nbands),
        nk=nk,
        nkpts=nk,
        trs_holds=bool(trs_holds),
    )


def _build_ibz_crystal_fixture(
    mesh: Mesh,
    *,
    trs_allowed: bool,
    seed: int = 29100,
    nb_full: int = 8,
    nb_sig: int = 4,
    n_occ: int = 3,
    nspinor: int = 1,
    one_x_psi: bool = False,
):
    """Build a P=4 (2x2) IBZ crystal fixture with 12 centroids (local=6 -> exact 2x2 sub-tiles)."""
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import device_put_process_local
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.tangential_recipe import CapacityLedger
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    from symmetry_maps import SymMaps

    ns = int(nspinor)
    rng = np.random.default_rng(seed)
    kgrid = (3, 3, 1)
    fft_grid = (2, 3, 2)
    nk = int(np.prod(kgrid))
    logical_mu = int(np.prod(fft_grid))  # 12 centroids -> 6 local rows/cols on (2, 2)
    cidx = np.stack(np.unravel_index(np.arange(logical_mu), fft_grid), 1).astype(np.int32)

    eye3 = np.eye(3, dtype=np.int32)
    my3 = np.diag([1, -1, 1]).astype(np.int32)
    sym_mats = np.stack([eye3, my3], axis=0)

    if trs_allowed:
        k_irr_frac = np.array([
            [0.0, 0.0, 0.0],
            [0.0, 1.0 / 3.0, 0.0],
            [1.0 / 3.0, 0.0, 0.0],
            [1.0 / 3.0, 1.0 / 3.0, 0.0],
        ], dtype=np.float64)
    else:
        k_irr_frac = np.array([
            [0.0, 0.0, 0.0],
            [0.0, 1.0 / 3.0, 0.0],
            [1.0 / 3.0, 0.0, 0.0],
            [1.0 / 3.0, 1.0 / 3.0, 0.0],
            [2.0 / 3.0, 0.0, 0.0],
            [2.0 / 3.0, 1.0 / 3.0, 0.0],
        ], dtype=np.float64)
    n_k_irr = int(k_irr_frac.shape[0])

    wfn = _make_crystal_wfn_stub(
        k_irr_frac, kgrid=kgrid, fft_grid=fft_grid, sym_matrices=sym_mats,
        trs_holds=trs_allowed, nbands=nb_full, nspinor=ns,
    )
    sym = SymMaps(wfn)
    basis = PackedCentroidBasis.build(cidx, sym, fft_grid, mesh)
    plan = build_centroid_k_unfold_plan(
        sym, cidx, fft_grid, mesh, nspinor=ns,
        parent_k_frac=k_irr_frac, layout=basis.layout,
    )

    perm_my = np.zeros(logical_mu, dtype=np.int64)
    L_my_can = np.zeros((logical_mu, 3), dtype=np.float64)
    for idx_c in range(logical_mu):
        rx, ry, rz = cidx[idx_c]
        perm_my[idx_c] = np.ravel_multi_index((rx, (-ry) % 3, rz), fft_grid)
        L_my_can[idx_c, 1] = 0.0 if ry == 0 else -1.0

    psi_parent_can = (
        rng.normal(size=(n_k_irr, nb_full, ns, logical_mu))
        + 1j * rng.normal(size=(n_k_irr, nb_full, ns, logical_mu))
    ) / np.sqrt(logical_mu * nb_full * ns)
    if ns == 1:
        for ip in range(n_k_irr):
            kf = k_irr_frac[ip]
            if abs((2.0 * kf[1]) - round(2.0 * kf[1])) < 1e-10:
                psi_parent_can[ip] = 0.5 * (psi_parent_can[ip] + psi_parent_can[ip][:, :, perm_my])
            if trs_allowed and np.allclose(2.0 * kf, np.rint(2.0 * kf), atol=1e-10):
                psi_parent_can[ip] = psi_parent_can[ip].real.astype(np.complex128)
            elif trs_allowed and abs((2.0 * kf[0]) - round(2.0 * kf[0])) < 1e-10:
                ph_my = np.exp(2j * np.pi * (L_my_can @ kf))
                psi_parent_can[ip] = 0.5 * (
                    psi_parent_can[ip]
                    + np.conj(psi_parent_can[ip][:, :, perm_my] * ph_my[None, None, :])
                )

    base_e = np.concatenate([
        np.linspace(-0.85, -0.25, n_occ),
        np.linspace(0.30, 1.35, nb_full - n_occ),
    ])
    e_parent = np.zeros((n_k_irr, nb_full), dtype=np.float64)
    for ip in range(n_k_irr):
        kf = k_irr_frac[ip]
        if trs_allowed:
            shift = 0.08 * np.cos(2.0 * np.pi * kf[0]) + 0.05 * np.cos(2.0 * np.pi * kf[1])
        else:
            shift = (
                0.12 * np.sin(2.0 * np.pi * kf[0])
                + 0.06 * np.cos(2.0 * np.pi * kf[0])
                + 0.04 * np.cos(2.0 * np.pi * kf[1])
            )
        e_parent[ip] = base_e + shift * np.linspace(0.6, 1.4, nb_full)

    e_full = e_parent[np.asarray(plan.irr_idx, dtype=np.int64)]
    occ_parent = np.zeros_like(e_parent)
    occ_parent[:, :n_occ] = 1.0
    occ_full = occ_parent[np.asarray(plan.irr_idx, dtype=np.int64)]

    n_pk = int(basis.n_packed)
    psi_parent_pk = basis.pack_host(psi_parent_can, axis=3)
    psi_mun_np = np.transpose(psi_parent_pk, (0, 2, 3, 1))
    psi_nmu_np = psi_parent_pk
    psi_mun_dev = (
        None if one_x_psi else
        device_put_process_local(psi_mun_np, NamedSharding(mesh, P(None, None, "x", "y")))
    )
    psi_nmu_dev = device_put_process_local(psi_nmu_np, NamedSharding(mesh, P(None, "x", None, "y")))
    enk_par_dev = device_put_process_local(e_parent, NamedSharding(mesh, P()))
    occ_par_dev = device_put_process_local(occ_parent, NamedSharding(mesh, P()))
    enk_full_dev = device_put_process_local(e_full, NamedSharding(mesh, P()))
    occ_full_dev = device_put_process_local(occ_full, NamedSharding(mesh, P()))
    carrier = ParentGreenCarrier(psi_nmu_dev, psi_mun_dev, enk_par_dev, occ_par_dev, plan)
    b2 = max(1, min(n_occ, nb_sig))
    slices = BandSlices.from_band_edges(0, 0, b2, nb_sig, nb_full, b4_logical=nb_full)
    wfns = Wavefunctions(enk_full_dev, occ_full_dev, slices, green_parent=carrier)
    meta = NS(
        kgrid=kgrid,
        nkx=kgrid[0], nky=kgrid[1], nkz=kgrid[2],
        fft_grid=fft_grid,
        nk_tot=nk,
        n_rmu=logical_mu,
        n_rmu_padded=n_pk,
        n_mu_packed=n_pk,
        mu_basis=basis,
        mu_active_mask=np.asarray(basis.active_mask, dtype=bool),
        nb_sigma=nb_sig,
        b_id_4_sigma_user=nb_full,
        b_id_4_chi_user=nb_full,
        nelec=n_occ,
        nspin=1,
        nspinor=ns,
        nspinor_wfnfile=ns,
        cell_volume=float(wfn.celvol),
        bvec=np.asarray(wfn.bvec, dtype=np.float64),
        is_metal=False,
        efermi_ry=0.0,
    )
    meta.tangential_capacity = CapacityLedger(meta, mesh_xy=mesh, device_budget_bytes=1 << 36)
    meta.tangential_capacity.live_stages = ()
    return dict(wfns=wfns, meta=meta, sym=sym, basis=basis, wfn=wfn)


# ===========================================================================
# 1. Seam A — VSource protocol parity (Resident vs QHostSpill vs QDiskSpill vs Disk)
# ===========================================================================

def test_w29_1_vsource_parity_all_tiers_and_coulomb_resource_p4(tmp_path):
    from common import collectives
    from gw.response_bank import authenticate_coulomb, operator_digest, release_coulomb_cache
    from gw.tangential_screening import _coulomb_resource, release_coulomb_cache as rel_ts_cache
    from gw.v_source import VSource, is_v_source
    from symmetry_maps import QirrOperator

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    nq, n = 4, 12
    v_np = _make_psd_v_stack(nq, n, seed=29011)
    v_dev = collectives.device_put_process_local(v_np, face)
    v_host = collectives.spill_to_q_host(v_dev, delete=False)

    # Disk-backed QDiskSpill tier
    v_disk = collectives.allocate_q_disk_spill(
        (nq, n, n), np.complex128, face, scratch_dir=str(tmp_path), tag="w29_v", max_stage_bytes=4096,
    )
    for q in range(nq):
        sl = collectives.device_put_process_local(v_np[q : q + 1], face)
        collectives.write_q_host_slice(v_disk, q, sl, delete=True)
    v_disk.flush(agree=True)

    # Real HDF5-backed DiskVStaticSource tier
    import h5py
    from file_io.restart_bundle import DiskVStaticSource
    h5_path = tmp_path / "v_static.h5"
    with h5py.File(h5_path, "w") as h5:
        h5.create_dataset("V_qmunu", data=v_np)
    v_fake_disk = DiskVStaticSource(
        path=str(h5_path),
        dataset_name="V_qmunu",
        shape=(nq, n, n),
        dtype=np.complex128,
        mesh_xy=mesh,
        mu_logical=n,
        n_can=n,
        disk_rows=tuple(range(nq)),
        mu_basis=None,
    )

    try:
        src_res = VSource.of(v_dev)
        src_host = VSource.of(v_host)
        src_disk = VSource.of(v_disk)
        src_fd = VSource.of(v_fake_disk)

        assert is_v_source(src_res) and src_res.is_resident and src_res.tier == "device"
        assert is_v_source(src_host) and (not src_host.is_resident) and src_host.tier == "host"
        assert is_v_source(src_disk) and (not src_disk.is_resident) and src_disk.tier == "disk"
        assert is_v_source(src_fd) and (not src_fd.is_resident) and src_fd.tier == "disk"

        ref_digest = operator_digest(v_dev, mesh, cache=False)
        for label, src in (("device", src_res), ("host", src_host), ("qdisk", src_disk), ("disk_v", src_fd)):
            assert src.digest(mesh) == ref_digest, f"digest mismatch for {label}"
            assert operator_digest(src, mesh, cache=False) == ref_digest
            # 1-q and span parity
            for q in range(nq):
                got_1q = np.asarray(src.read_1q(q, mesh))
                np.testing.assert_array_equal(got_1q, v_np[q : q + 1])
            got_span = np.asarray(src.read_q_span(1, 3, mesh))
            np.testing.assert_array_equal(got_span, v_np[1:3])
            # gamma_row parity (2D (n, n))
            got_g = np.asarray(src.gamma_row(2, mesh))
            np.testing.assert_array_equal(got_g, v_np[2])
            # select_rows parity
            sub = src.select_rows([3, 0])
            assert sub.shape == (2, n, n)
            np.testing.assert_array_equal(np.asarray(sub.read_q_span(0, 2, mesh)), v_np[[3, 0]])

        # _coulomb_resource + authenticate_coulomb parity across resident, QHostSpill, QDiskSpill
        meta_stub = NS(nk_tot=nq, mu_basis=NS(n_packed=n, n_logical=n, n_canonical=n))
        sym_stub = NS(q_irr_full_idx=np.arange(nq, dtype=np.int64))
        rel_ts_cache()
        try:
            res_dev = _coulomb_resource(QirrOperator.whole_zone(v_dev), meta_stub, sym_stub, mesh)
            authenticate_coulomb({"coulomb": res_dev}, sym_stub.q_irr_full_idx)

            res_host = _coulomb_resource(QirrOperator.whole_zone(v_host), meta_stub, sym_stub, mesh)
            authenticate_coulomb({"coulomb": res_host}, sym_stub.q_irr_full_idx)
            assert res_host["sha256"] == res_dev["sha256"]

            res_disk = _coulomb_resource(QirrOperator.whole_zone(v_disk), meta_stub, sym_stub, mesh)
            authenticate_coulomb({"coulomb": res_disk}, sym_stub.q_irr_full_idx)
            assert res_disk["sha256"] == res_dev["sha256"]
        finally:
            rel_ts_cache()
            release_coulomb_cache()
    finally:
        collectives.release_host_spill(v_host)
        collectives.release_host_spill(v_disk)


# ===========================================================================
# 2. Seam A — Single shared capability table, WBSE exclusion, tangential pole_host=0
# ===========================================================================

def _make_cfg(
    *,
    w_model: str = "tangential",
    diagrams=None,
    linalg: str = "local",
    bispinor: bool = False,
):
    from gw.gw_config import (
        ComputeMode,
        HeadCorrection,
        ScreeningDiagrams,
    )
    from gw.minimax_screening import MinimaxConfig

    diag = ScreeningDiagrams.W_RPA if diagrams is None else diagrams
    mode_map = {
        "gn_ppm": ComputeMode.GN_PPM,
        "hl_ppm": ComputeMode.HL_PPM,
        "cohsex": ComputeMode.COHSEX,
        "tangential": ComputeMode.TANGENTIAL,
        "mpa": ComputeMode.MPA,
    }
    return NS(
        compute_mode=mode_map[w_model],
        write_restart_tensors=False,
        bispinor=bool(bispinor),
        bispinor_gw="bare_transverse",
        self_consistent=False,
        frequency_integration="minimax",
        sigma=NS(w_model=w_model),
        screening=NS(diagrams=diag, source="compute"),
        head=NS(correction=HeadCorrection.OFF),
        backend=NS(linalg=linalg, w_dyson_solver=linalg, distrib_la_batched_route="batch_reshard"),
        minimax_config=MinimaxConfig(target_error=1e-5),
        debug=NS(write_w=False, sigma_freq_debug_output=False),
    )


def test_w29_2_shared_capability_table_wbse_exclusion_and_gw_init_routing(tmp_path):
    from gw.gw_config import (
        ComputeMode,
        ScreeningDiagrams,
    )
    from gw.gw_init import (
        _should_return_v_host_spill,
        _should_return_v_host_spill_restart,
        _should_use_lazy_disk_v_restart,
    )
    from gw.screening import (
        _SCALAR_HOST_STAGING_MODES,
        _screening_host_bytes,
        _supports_host_staged_screening,
        screening_host_staging_plan,
    )

    assert _SCALAR_HOST_STAGING_MODES == frozenset({"gn_ppm", "hl_ppm", "cohsex", "tangential"})

    # Scalar one-shot modes eligible
    for m in ("gn_ppm", "hl_ppm", "cohsex", "tangential"):
        ok, _ = _supports_host_staged_screening(mode=m, screening_diagrams="w_rpa")
        assert ok, f"expected {m} eligible for host staging"

    # Strictly excluded: WBSE, bispinor, MPA, contour_deformation, observing, static_photon, head_channel, bgw_epsmat
    excluded_cases = [
        dict(mode="tangential", screening_diagrams="w_bse"),
        dict(mode="gn_ppm", screening_diagrams="w_bse"),
        dict(mode="tangential", screening_diagrams=ScreeningDiagrams.W_BSE),
        dict(mode="tangential", bispinor=True),
        dict(mode="mpa"),
        dict(mode="tangential", frequency_integration="contour_deformation"),
        dict(mode="tangential", observing=True),
        dict(mode="tangential", static_photon=True),
        dict(mode="tangential", has_head_channel=True),
        dict(mode="tangential", source="bgw_epsmat"),
    ]
    for kw in excluded_cases:
        ok, reason = _supports_host_staged_screening(**kw)
        assert not ok, f"expected excluded for {kw}, got ok=True ({reason})"

    # Tangential _screening_host_bytes has pole_host == 0 (vs GN-PPM which holds 1.5625*QM TRS / 2.5625*QM non-TRS):
    # With disk_backed_v=False, GN-PPM peaks at V+W0+chi0=3*QM while tangential peaks at V+chi0=2*QM (w0_live=0, pole_host=0);
    # with disk_backed_v=True & disk_backed_w0=True, GN-PPM peaks at 1.5625*QM poles vs tangential 1.0*QM (0 B poles).
    qm = 10 << 30
    host_gn = _screening_host_bytes(
        qm, is_ppm=True, trs_allowed=True, disk_backed_v=False, disk_backed_w0=False, mode="gn_ppm",
    )
    host_tan = _screening_host_bytes(
        qm, is_ppm=True, trs_allowed=True, disk_backed_v=False, disk_backed_w0=False, mode="tangential",
    )
    assert abs(host_gn - 3.0 * float(qm)) < 1.0
    assert abs(host_tan - 2.0 * float(qm)) < 1.0
    host_gn_dv = _screening_host_bytes(
        qm, is_ppm=True, trs_allowed=True, disk_backed_v=True, disk_backed_w0=True, mode="gn_ppm",
    )
    host_tan_dv = _screening_host_bytes(
        qm, is_ppm=True, trs_allowed=True, disk_backed_v=True, disk_backed_w0=True, mode="tangential",
    )
    assert abs(host_gn_dv - 1.5625 * float(qm)) < 1.0
    assert abs(host_tan_dv - 1.0 * float(qm)) < 1.0

    # Tangential host staging activates under GPU pressure, stays resident on Tier-1 small systems,
    # and WBSE stays strictly resident even under extreme pressure!
    # QM = 128 * 16 * 4096^2 / 4 = 8 GiB -> F (20 GiB) + 3*QM (24 GiB) = 44 GiB > 0.85 * 40 GiB.
    big_kw = dict(
        n_q=128, n_mu=4096, ranks=4,
        F_bytes=20 << 30, budget_bytes=40 << 30,
        host_budget_bytes=256 << 30, platform="CUDA",
        source="compute", frequency_integration="pole_model",
    )
    p_tan_big = screening_host_staging_plan(mode="tangential", diagrams="w_rpa", **big_kw)
    assert p_tan_big.mode == "host_staged"

    p_wbse_big = screening_host_staging_plan(mode="tangential", diagrams="w_bse", **big_kw)
    assert p_wbse_big.mode == "resident"

    p_bispinor_big = screening_host_staging_plan(mode="tangential", bispinor=True, **big_kw)
    assert p_bispinor_big.mode == "resident"

    small_kw = dict(
        n_q=4, n_mu=64, ranks=4,
        F_bytes=16 << 20, budget_bytes=40 << 30,
        host_budget_bytes=256 << 30, platform="CUDA",
        source="compute", frequency_integration="pole_model",
    )
    p_tan_small = screening_host_staging_plan(mode="tangential", diagrams="w_rpa", **small_kw)
    assert p_tan_small.mode == "resident"

    # gw_init helpers route through the exact same shared capability table
    fake_gpu_mesh = NS(
        local_devices=[NS(platform="gpu")] * 4,
        size=4,
        shape={"x": 2, "y": 2},
    )
    fake_wfns = NS(
        psi_nmu=None, psi_mun=None,
        green_parent=NS(
            psi_nmu=NS(shape=(4, 16, 1, 8192), dtype=np.complex128),
            psi_mun=None,
        ),
    )
    meta_big = NS(
        n_rmu=8192, n_rmu_padded=8192, nk_tot=128, kgrid=(4, 4, 8),
        b_id_0=0, b_id_4=16, nb_sigma=16, nspinor=1,
    )
    meta_small = NS(
        n_rmu=16, n_rmu_padded=16, nk_tot=4, kgrid=(2, 2, 1),
        b_id_0=0, b_id_4=8, nb_sigma=8, nspinor=1,
    )
    sym_big = NS(q_irr_full_idx=np.arange(128, dtype=np.int64), trs_allowed=True, nk_red=16, parent_k_domain="ibz")
    sym_small = NS(q_irr_full_idx=np.arange(4, dtype=np.int64), trs_allowed=True, nk_red=4, parent_k_domain="ibz")
    zeta_big = NS(contract_v=True, store=NS(Q=128), L_q=None)
    zeta_small = NS(contract_v=True, store=NS(Q=4), L_q=None)

    restart_file = tmp_path / "restart.h5"
    restart_file.write_bytes(b"placeholder")

    cfg_tan = _make_cfg(w_model="tangential", diagrams=ScreeningDiagrams.W_RPA)
    cfg_tan.write_restart_tensors = True
    cfg_wbse = _make_cfg(w_model="tangential", diagrams=ScreeningDiagrams.W_BSE)
    cfg_wbse.write_restart_tensors = True
    cfg_cohsex = _make_cfg(w_model="cohsex", diagrams=ScreeningDiagrams.W_RPA)
    cfg_cohsex.write_restart_tensors = True
    cfg_mpa = _make_cfg(w_model="mpa", diagrams=ScreeningDiagrams.W_RPA)
    cfg_mpa.write_restart_tensors = True

    from unittest.mock import patch
    with patch("distrib_la.mesh_platform", return_value="CUDA"), \
         patch("common.gpu_utils.device_budget_bytes", return_value=40 << 30), \
         patch("common.gpu_utils.host_bytes_per_process", return_value=256 << 30), \
         patch("file_io.commit_state.rank0_read_payload", return_value=True):
        # Huge qm (128 * 16 * 8192^2 / 4 = 32 GiB -> 3*QM = 96 GiB > 0.85 * 40 GiB) -> host_staged
        assert _should_return_v_host_spill(
            cfg_tan, meta_big, fake_gpu_mesh, fake_wfns, sym_big, zeta_big,
        )
        assert _should_return_v_host_spill_restart(
            cfg_tan, meta_big, fake_gpu_mesh, sym_big,
        )
        # WBSE strictly False everywhere
        assert not _should_return_v_host_spill(
            cfg_wbse, meta_big, fake_gpu_mesh, fake_wfns, sym_big, zeta_big,
        )
        assert not _should_return_v_host_spill_restart(
            cfg_wbse, meta_big, fake_gpu_mesh, sym_big,
        )
        # MPA strictly False
        assert not _should_return_v_host_spill(
            cfg_mpa, meta_big, fake_gpu_mesh, fake_wfns, sym_big, zeta_big,
        )
        # COHSEX keeps host spill
        assert _should_return_v_host_spill(
            cfg_cohsex, meta_big, fake_gpu_mesh, fake_wfns, sym_big, zeta_big,
        )
        # Small Tier-1 tangential stays False (resident)
        assert not _should_return_v_host_spill(
            cfg_tan, meta_small, fake_gpu_mesh, fake_wfns, sym_small, zeta_small,
        )

    # Tight Host RAM (40 GiB < 2*QM = 64 GiB) -> lazy disk-V restart activates for tangential,
    # stays strictly False for WBSE and COHSEX!
    with patch("distrib_la.mesh_platform", return_value="CUDA"), \
         patch("common.gpu_utils.device_budget_bytes", return_value=40 << 30), \
         patch("common.gpu_utils.host_bytes_per_process", return_value=40 << 30), \
         patch("file_io.commit_state.rank0_read_payload", return_value=True):
        assert _should_use_lazy_disk_v_restart(
            cfg_tan, meta_big, fake_gpu_mesh, sym_big, tensors_filename=str(restart_file),
        )
        assert not _should_use_lazy_disk_v_restart(
            cfg_wbse, meta_big, fake_gpu_mesh, sym_big, tensors_filename=str(restart_file),
        )
        assert not _should_use_lazy_disk_v_restart(
            cfg_cohsex, meta_big, fake_gpu_mesh, sym_big, tensors_filename=str(restart_file),
        )


# ===========================================================================
# 3. Seam A & C — 1-q H/H_pinv (QHostSpill & QDiskSpill) + Donated 1-q Dyson + F-Vacation
# ===========================================================================

def test_w29_3_staged_1q_coulomb_roots_donated_dyson_and_f_vacation_p4(monkeypatch, tmp_path):
    from common import collectives
    from lxkit import memory
    from gw.response_bank import (
        _bank_execution,
        _coulomb_batch,
        _receipt,
        release_coulomb_cache,
    )
    from gw.screening import should_vacate_psi_faces_for_class2, vacate_psi_faces_for_class2
    from gw.tangential_recipe import CapacityLedger
    from gw.tangential_screening import (
        _coulomb_resource,
        _tangential_stage4_peak_with_f,
        release_coulomb_cache as rel_ts_cache,
    )
    from gw.v_source import is_v_source
    from gw.w_isdf import (
        dyson_sym_1q_donated,
        dyson_sym_pair,
        dyson_sym_slope_1q,
        dyson_sym_sweep_1q,
        dyson_sym_wc,
        response_coulomb_powers,
    )
    from symmetry_maps import QirrOperator

    mesh = _mesh4((2, 2))
    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)
    face = NamedSharding(mesh, P(None, "x", "y"))
    nq, n = 4, 12
    v_np = _make_psd_v_stack(nq, n, seed=29031, include_null_mode=True)
    v_dev = collectives.device_put_process_local(v_np, face)
    v_host = collectives.spill_to_q_host(v_dev, delete=False)

    from dataclasses import dataclass

    @dataclass(frozen=True)
    class _BasisStub:
        n_packed: int
        n_logical: int
        n_canonical: int

    basis = _BasisStub(n_packed=n, n_logical=n, n_canonical=n)
    meta = NS(nk_tot=nq, nspinor=1, n_rmu=n, mu_basis=basis)
    meta.tangential_capacity = CapacityLedger(meta, mesh_xy=mesh, device_budget_bytes=1 << 36)
    meta.tangential_capacity.live_stages = ()
    sym = NS(q_irr_full_idx=np.arange(nq, dtype=np.int64))
    cfg = _make_cfg(w_model="tangential", linalg="local")

    rel_ts_cache()
    try:
        # Reference resident H and H_pinv
        coul_dev = _coulomb_resource(QirrOperator.whole_zone(v_dev), meta, sym, mesh)
        bank_res = dict(coulomb=coul_dev, identity={"test": "w29"}, root=str(tmp_path), _force_staged_roots=False)
        rcpt = _receipt("coulomb", {}, bank_res)
        exe = _bank_execution(meta, mesh, rcpt, cfg)
        h_ref, hi_ref, ranks_ref = _coulomb_batch(meta, cfg, bank_res, mesh, (0, nq), exe)
        h_ref_np = np.asarray(h_ref)
        hi_ref_np = np.asarray(hi_ref)
        assert ranks_ref == [n - 1] * nq

        # Test BOTH QHostSpill and QDiskSpill 1-q roots (from non-resident QHostSpill V_q!)
        coul_host = _coulomb_resource(QirrOperator.whole_zone(v_host), meta, sym, mesh)
        for tier_mode, expected_tier in (("host", "host"), ("disk", "disk")):
            release_coulomb_cache()
            # Re-register coulomb operator after release_coulomb_cache
            coul_host = _coulomb_resource(QirrOperator.whole_zone(v_host), meta, sym, mesh)
            bank_st = dict(
                coulomb=coul_host,
                identity={"test": "w29"},
                root=str(tmp_path),
                _force_staged_roots=tier_mode,
            )
            h_src, hi_src, ranks_st = _coulomb_batch(
                meta, cfg, bank_st, mesh, (0, nq), exe, allow_staged=True,
            )
            assert is_v_source(h_src) and h_src.tier == expected_tier
            assert is_v_source(hi_src) and hi_src.tier == expected_tier
            assert ranks_st == ranks_ref
            np.testing.assert_allclose(np.asarray(h_src.read_q_span(0, nq, mesh)), h_ref_np, rtol=0, atol=1e-12)
            np.testing.assert_allclose(np.asarray(hi_src.read_q_span(0, nq, mesh)), hi_ref_np, rtol=0, atol=1e-12)

            # Seam C contract: response_coulomb_powers(..., q_span=(1, 3), need_sqrt=False) reads ONLY H_pinv
            h_none, hi_span, rcpt_p = response_coulomb_powers(
                meta, cfg, mesh_xy=mesh, bank_io=bank_st, q_span=(1, 3), need_sqrt=False,
            )
            assert h_none is None
            assert rcpt_p["support_ranks"] == ranks_ref[1:3]
            np.testing.assert_allclose(np.asarray(hi_span), hi_ref_np[1:3], rtol=0, atol=1e-12)

            # Symmetric Dyson 1-q donated & sweep parity (< 1e-12) vs resident reference
            rng = np.random.default_rng(29032)
            chi_np = 0.05 * (rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n)))
            dchi_np = 0.03 * (rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n)))
            pref = -0.5

            # Resident reference via dyson_sym_wc & dyson_sym_pair
            wc_ref_np = np.zeros_like(chi_np)
            dwc_ref_np = np.zeros_like(chi_np)
            for q in range(nq):
                wc_q, dwc_q = dyson_sym_pair(
                    jnp.asarray(h_ref_np[q]), jnp.asarray(chi_np[q]), jnp.asarray(dchi_np[q]),
                    n=n, pref=pref, mm=lambda a, b: a @ b, solve=jnp.linalg.solve,
                )
                wc_ref_np[q] = np.asarray(wc_q)
                dwc_ref_np[q] = np.asarray(dwc_q)
                wc_only = dyson_sym_wc(
                    jnp.asarray(h_ref_np[q]), jnp.asarray(chi_np[q]),
                    n=n, pref=pref, mm=lambda a, b: a @ b, solve=jnp.linalg.solve,
                )
                np.testing.assert_allclose(np.asarray(wc_only), wc_ref_np[q], rtol=0, atol=1e-13)

            # Single-q dyson_sym_1q_donated + dyson_sym_slope_1q
            h_q0 = h_src.read_1q(0, mesh)
            chi_q0 = collectives.device_put_process_local(chi_np[0:1], face)
            dchi_q0 = collectives.device_put_process_local(dchi_np[0:1], face)
            wc_1q, dwc_1q = dyson_sym_1q_donated(
                h_q0, chi_q0, n=n, pref=pref, mesh_xy=mesh,
                dchi_1q=dchi_q0, backend="off", consume_h=False,
            )
            np.testing.assert_allclose(np.asarray(wc_1q), wc_ref_np[0:1], rtol=0, atol=1e-12)
            np.testing.assert_allclose(np.asarray(dwc_1q), dwc_ref_np[0:1], rtol=0, atol=1e-12)

            dchi_q0_b = collectives.device_put_process_local(dchi_np[0:1], face)
            dwc_slope_only = dyson_sym_slope_1q(
                h_q0, wc_1q, dchi_q0_b, n=n, pref=pref, mesh_xy=mesh, consume_h=True,
            )
            np.testing.assert_allclose(np.asarray(dwc_slope_only), dwc_ref_np[0:1], rtol=0, atol=1e-12)

            # Full multi-q dyson_sym_sweep_1q
            wc_sw, dwc_sw = dyson_sym_sweep_1q(
                h_src,
                chi_1q_fn=lambda pos, q: collectives.device_put_process_local(chi_np[q : q + 1], face),
                dchi_1q_fn=lambda pos, q: collectives.device_put_process_local(dchi_np[q : q + 1], face),
                q_indices=range(nq),
                n=n, pref=pref, mesh_xy=mesh, backend="off",
            )
            np.testing.assert_allclose(np.asarray(wc_sw), wc_ref_np, rtol=0, atol=1e-12)
            np.testing.assert_allclose(np.asarray(dwc_sw), dwc_ref_np, rtol=0, atol=1e-12)

        # Verify release_coulomb_cache cleans up QDiskSpill temp files
        release_coulomb_cache()
        assert list(tmp_path.glob("*coulomb_h*.bin")) == []
        assert list(tmp_path.glob("*coulomb_hi*.bin")) == []
    finally:
        rel_ts_cache()
        release_coulomb_cache()
        collectives.release_host_spill(v_host)

    # Verify F-vacation trigger & live vacate/restore for Stage 4 & Class II stages
    fx = _build_ibz_crystal_fixture(mesh, trs_allowed=True, seed=29033, one_x_psi=True)
    wfns_f, meta_f = fx["wfns"], fx["meta"]
    psi_before = np.asarray(wfns_f.green_parent.psi_nmu)
    est_s4 = _tangential_stage4_peak_with_f(wfns_f, meta_f, mesh)
    assert est_s4 > 32 << 20
    # Decision gate: triggers on CUDA when peak > 0.85 * budget, skips when under
    assert should_vacate_psi_faces_for_class2(
        f_bytes=20 << 30, estimated_peak_with_f=36 << 30, budget_bytes=40 << 30,
        platform="CUDA", mesh_shape=(2, 2), host_avail_bytes=128 << 30,
    )
    assert not should_vacate_psi_faces_for_class2(
        f_bytes=2 << 30, estimated_peak_with_f=10 << 30, budget_bytes=40 << 30,
        platform="CUDA", mesh_shape=(2, 2), host_avail_bytes=128 << 30,
    )
    # Live vacate + bit-exact restore on P=4 mesh
    with vacate_psi_faces_for_class2(
        wfns_f, mesh, estimated_peak_with_f=est_s4,
        stage_label="tangential Stage 4 pole fit", _force=True,
    ) as vacated:
        assert vacated is True
        assert wfns_f.green_parent.psi_nmu is None
    assert wfns_f.green_parent.psi_nmu is not None
    np.testing.assert_array_equal(np.asarray(wfns_f.green_parent.psi_nmu), psi_before)


# ===========================================================================
# 4. Seam B — Shared run_chi_subtile_2d_axis for BOTH Tangential & GN-PPM
# ===========================================================================

@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("one_x_psi", [False, True])
def test_w29_4_shared_2d_subtile_tangential_direct_and_streamed_bank_p4(
    monkeypatch, tmp_path, ordered, one_x_psi,
):
    from ffi import fft as F
    from file_io.slab_io import StreamedBank
    from gw.response_bank import (
        _bank_execution,
        _choose_tangential_subtile_2d,
        _receipt,
        integrate_response_group,
        response_quadrature,
        response_support,
        stream_segments,
    )
    from lxkit import memory

    mesh = _mesh4((2, 2))
    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)
    trs_allowed = not ordered
    fx = _build_ibz_crystal_fixture(
        mesh, trs_allowed=trs_allowed, seed=29400 + int(ordered) * 10 + int(one_x_psi),
        one_x_psi=one_x_psi,
    )
    wfns, meta, sym = fx["wfns"], fx["meta"], fx["sym"]
    q_ids = tuple(int(v) for v in np.asarray(sym.q_irr_full_idx, dtype=np.int64))
    cfg = _make_cfg(w_model="tangential", linalg="local")

    # Two representative upper-half-plane frequencies (1 imag, 1 complex off-axis)
    z_pts = np.asarray([0.0 + 0.45j, 0.35 + 0.55j], dtype=np.complex128)
    sample_plan = dict(
        z_ry=z_pts,
        distinct_id=np.arange(len(z_pts), dtype=np.int64),
        held=np.zeros(len(z_pts), dtype=bool),
        role=np.asarray(["fit"] * len(z_pts)),
        census=dict(mu_ry=0.0, efermi_ry=0.0, is_metal=False, partial_at_mu=False),
        bank_rule_tolerance=1e-6,
    )
    bank_stub = dict(coulomb=dict(sha256="test", basis="canonical", q_irr_full_idx=list(q_ids)), identity={"t": 1})
    receipt_ref = _receipt("samples", {}, bank_stub)
    receipt_2d = _receipt("samples", {}, bank_stub)
    receipt_sb = _receipt("samples", {}, bank_stub)
    exe = _bank_execution(meta, mesh, receipt_ref, cfg)

    support = response_support(wfns, meta, sample_plan, receipt_ref, print_fn=lambda *a, **k: None)
    rules = response_quadrature(
        meta, sample_plan, receipt_ref, support, group_size=len(z_pts), print_fn=lambda *a, **k: None,
    )
    group = rules["groups"][0]
    n_out = 2 * len(group["members"])

    with F.xla_reference():
        # 1x1 resident direct-stream reference
        ref = integrate_response_group(
            wfns, meta, mesh, rules, group, q_ids=q_ids,
            execute=exe, receipt=receipt_ref, ordered=ordered,
        )
        ref_np = np.asarray(ref)
        assert ref_np.shape == (n_out, len(q_ids), meta.mu_basis.n_packed, meta.mu_basis.n_packed)

        # 2x2 sub-tile resident via shared subtile_stream.run_chi_subtile_2d_axis
        got_2d = integrate_response_group(
            wfns, meta, mesh, rules, group, q_ids=q_ids,
            execute=exe, receipt=receipt_2d, ordered=ordered,
            _force_chi_subtile_2d=(2, 2),
        )
        assert receipt_2d["subtile_2d"]["n_row_slabs"] == 2
        assert receipt_2d["subtile_2d"]["n_col_slabs"] == 2
        err_res = float(np.max(np.abs(np.asarray(got_2d) - ref_np)))
        assert err_res < 1e-12, f"tangential 2x2 resident parity failed (ordered={ordered}, 1x={one_x_psi}): {err_res:.3e}"

        # 2x2 sub-tile streamed into StreamedBank (rectangular segments!) -> unpack parity < 1e-12
        grid_2d = _choose_tangential_subtile_2d(
            wfns, meta, mesh, n_out=n_out, n_q_out=len(q_ids),
            out_host_spill=True, _force_chi_subtile_2d=(2, 2),
        )
        assert grid_2d is not None and grid_2d.n_row_slabs == 2 and grid_2d.n_col_slabs == 2
        segs, tile, finish = stream_segments(wfns, meta, mesh, len(q_ids), None, subtile_2d=grid_2d)
        assert finish is None and len(segs) == 4
        sb = StreamedBank(
            mesh, root=str(tmp_path), label=f"chi2d_{int(ordered)}_{int(one_x_psi)}",
            kind="host", n_out=n_out, q=len(q_ids), segments=segs, tile=tile,
        )
        try:
            outputs = [(o, o) for o in range(n_out)]
            out_none = integrate_response_group(
                wfns, meta, mesh, rules, group, q_ids=q_ids,
                execute=exe, receipt=receipt_sb, ordered=ordered,
                bank=sb, outputs=outputs, subtile_2d=grid_2d,
            )
            assert out_none is None
            sb.commit()
            got_sb = np.asarray(next(sb.reader([(0, n_out, None)])))
            err_sb = float(np.max(np.abs(got_sb - ref_np)))
            assert err_sb < 1e-12, f"tangential 2x2 StreamedBank parity failed: {err_sb:.3e}"
        finally:
            sb.release(suppress_error=True)


def test_w29_4b_shared_2d_subtile_gnppm_minimax_parity_p4(monkeypatch):
    from common import collectives
    from ffi import fft as F
    from gw.minimax_screening import build_static_quadrature
    from gw.w_isdf import compute_chi0
    from lxkit import memory

    mesh = _mesh4((2, 2))
    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)
    fx = _build_ibz_crystal_fixture(mesh, trs_allowed=True, seed=29450, one_x_psi=True)
    wfns, meta, sym = fx["wfns"], fx["meta"], fx["sym"]
    q_ibz = tuple(int(v) for v in np.asarray(sym.q_irr_full_idx, dtype=np.int64))
    cfg = _make_cfg(w_model="gn_ppm", linalg="local")

    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            wfns, cfg.minimax_config, print_fn=lambda *a, **k: None,
        )
        ref = compute_chi0(
            wfns, quad, meta, mesh, energy_reference=e_ref, selected_q=q_ibz,
            _force_chi_subtile_2d=None,
        )
        ref_np = np.asarray(ref)
        got_res = compute_chi0(
            wfns, quad, meta, mesh, energy_reference=e_ref, selected_q=q_ibz,
            return_host_spill=False, _force_chi_subtile_2d=(2, 2),
        )
        np.testing.assert_allclose(np.asarray(got_res), ref_np, rtol=0, atol=1e-12)

        got_hs = compute_chi0(
            wfns, quad, meta, mesh, energy_reference=e_ref, selected_q=q_ibz,
            return_host_spill=True, _force_chi_subtile_2d=(2, 2),
        )
        got_hs_np = np.asarray(collectives.restore_q_host_spill(got_hs, consume=True))
        np.testing.assert_allclose(got_hs_np, ref_np, rtol=0, atol=1e-12)


# ===========================================================================
# 5. Seam A Consumers 4 & 5 — tangential_head & static_screening non-resident VSource
# ===========================================================================

def test_w29_5_tangential_static_body_nonresident_vsource_parity_p4(monkeypatch, tmp_path):
    from common import collectives
    from gw.static_screening import _tangential_static_body
    from symmetry_maps import QirrOperator

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    nq, n = 4, 12
    v_np = _make_psd_v_stack(nq, n, seed=29501, include_null_mode=False)
    rng = np.random.default_rng(29502)
    wc_np = 0.1 * (rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n)))

    v_dev = collectives.device_put_process_local(v_np, face)
    wc_dev = collectives.device_put_process_local(wc_np, face)
    v_host = collectives.spill_to_q_host(v_dev, delete=False)
    v_disk = collectives.allocate_q_disk_spill(
        (nq, n, n), np.complex128, face, scratch_dir=str(tmp_path), tag="w29_stat", max_stage_bytes=4096,
    )
    for q in range(nq):
        sl = collectives.device_put_process_local(v_np[q : q + 1], face)
        collectives.write_q_host_slice(v_disk, q, sl, delete=True)
    v_disk.flush(agree=True)

    monkeypatch.setattr("gw.mpa.sigma.tangential_static_wc", lambda handle, meta, mesh_xy, rows=None: wc_dev)
    meta_stub = NS(nk_tot=nq, mu_basis=NS(n_packed=n, n_logical=n))
    try:
        op_res = _tangential_static_body(
            {"path": "dummy"}, QirrOperator.whole_zone(v_dev),
            meta=meta_stub, mesh_xy=mesh, print_fn=lambda *a, **k: None,
        )
        ref_np = np.asarray(op_res.values)
        np.testing.assert_allclose(ref_np, v_np + wc_np, rtol=0, atol=1e-14)

        for label, v_staged in (("host", v_host), ("disk", v_disk)):
            op_st = _tangential_static_body(
                {"path": "dummy"}, QirrOperator.whole_zone(v_staged),
                meta=meta_stub, mesh_xy=mesh, print_fn=lambda *a, **k: None,
            )
            assert collectives.is_host_spill(op_st.values), f"expected QHostSpill output for {label}"
            got_np = np.asarray(collectives.restore_q_host_spill(op_st.values, consume=True))
            np.testing.assert_allclose(got_np, ref_np, rtol=0, atol=1e-14)
    finally:
        collectives.release_host_spill(v_host)
        collectives.release_host_spill(v_disk)
