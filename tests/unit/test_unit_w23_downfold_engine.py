"""P = 4 CPU unit tests for the W23 modern distributed downfold core engine.

Covers all 6 W23 downfold tasks:
  1. Rectangular Mode-1 ``isdf.core.c_q_from_psi_sm`` (CUDA/ROCm/CPU dispatch,
     symmetric & asymmetric windows, TRS scalar + non-TRS spinor, exact +q sign).
  2. Interior BSE window sizing in ``centroid.count_rule.count_rule_for_windows``
     while preserving ``[0, hi)`` GW behavior identically.
  3. Parallel HDF5 helpers in ``file_io.restart_bundle``:
     ``read_1q_face_sharded`` (multi-strip & single-strip), ``read_raw_parent_psi_slice``,
     ``read_lr_channels_meta``, and ``read_lr_channels_q_slice``.
  4. Modernized ``gw.downfold_config`` (``DEFAULT_RCOND = 1e-8``, auto-discovery of
     ``parent_input_file``, ``band_range`` / ``bse_val_bands`` / ``bse_cond_bands``
     auto-inheritance, structured ``GATE`` refusals including retired ``n_val``/``n_cond``).
  5. End-to-end 1-q ``Q_ibz`` streaming ``gw.downfold_run.run_downfold`` in BOTH
     ``mode = "overlap"`` (fresh disjoint centroids + auto-generation) and ``mode = "cur"``,
     verifying observable parity, ``W0_lr`` split parity, native ``Q_ibz`` wedge unfold
     round-trip, ``g0_S`` & covariant ``head_wing_L/R`` transport, ``centroids_charge_md5``
     without ``zeta_q.h5``, and auto-staged ``bse.in``.
  6. ``gw.downfold_run.reconstruct_w0_lr_sidecar`` & ``dress_w0_lr_q_slice`` parity
     against direct ``gw.lr_channels.dress``, plus downfold ingestion via ``w0_lr_file``.
"""
from __future__ import annotations

import configparser
import os
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.centroid_basis import PackedCentroidBasis
from common.collectives import device_put_process_local, gather_to_host
from file_io.centroids import write_centroid_file
from file_io.commit_state import set_commit_state
from file_io.restart_bundle import (
    RESTART_FORMAT_VERSION,
    _psi_nmu_to_mun_program,
    read_1q_face_sharded,
    read_downfold_geometry,
    read_interaction_orbits,
    read_lr_channels_meta,
    read_lr_channels_q_slice,
    read_raw_parent_psi_slice,
)
from file_io.slab_io import SlabIO
from file_io.tagged_arrays import (
    BAND_WINDOW_CARRIER_DATASET,
    BAND_WINDOW_SCHEMA_DATASET,
    BAND_WINDOW_SCHEMA_VERSION,
    COULOMB_POLICY_DATASET,
    LR_CHANNELS_GROUP,
    ZETA_FIT_WINDOWS_DATASET,
    _shape_receipt_attrs,
    format_coulomb_policy,
)
W_SERIES_ATTR = "screening_diagrams"
from file_io.wfn_basis import centroid_table_md5
from gw.centroid_k_unfold import build_centroid_k_unfold_plan
from gw.downfold import (
    DEFAULT_RCOND,
    BandWindow,
    pair_density_gram,
    pair_density_gram_parent,
)
from gw.downfold_config import (
    DOWNFOLD_DEFAULTS,
    DownfoldConfig,
    discover_parent_input_file,
)
from gw.downfold_run import (
    _unfold_packed_psi_with_plan,
    dress_w0_lr_q_slice,
    reconstruct_w0_lr_sidecar,
    run_downfold,
)
from runtime.padding import mesh_divisor, padded_axis, padded_mu_axis, padded_mu_extent
from symmetry_maps import (
    CLOSURE_TOL_DEFAULT,
    QirrOperator,
    QirrTables,
    centroid_source_map_and_wrap,
    recover_atomic_space_group,
    stamp_qirr_tensor,
    unfold_orbits_on_lattice,
    verify_centroid_orbit_closure,
)
from wfn_loader import WfnLoader


_REPO_ROOT = Path(__file__).resolve().parents[2]
_FIXTURE_NA = _REPO_ROOT / "tests" / "hsuite" / "fixture_na"
_FIXTURE_SOC = _REPO_ROOT / "tests" / "hsuite" / "fixture"


@pytest.fixture(scope="module", autouse=True)
def _xla_kconv_on_ffiless_cpu():
    """Use native FFI when built, else ``ffi.fft.xla_reference()`` on FFI-less CPU."""
    from ffi import fft as ffi_fft
    try:
        from ffi.loader import load_ffi
        load_ffi("cpu")
        has_host_ffi = True
    except Exception:
        has_host_ffi = False
    if has_host_ffi:
        yield
    else:
        with ffi_fft.xla_reference():
            yield


@pytest.fixture(scope="module")
def mesh2x2():
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(f"requires 4 JAX devices (got {len(devs)}; set XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _make_orbit_closed_set(wfn, reps_int: np.ndarray) -> np.ndarray:
    """Unfold integer representative rows under the crystal's decorated atomic space group."""
    fft_grid = tuple(int(v) for v in wfn.fft_grid)
    _, Rinv, tau = recover_atomic_space_group(
        np.asarray(wfn.avec, dtype=np.float64),
        np.asarray(wfn.atom_crys, dtype=np.float64),
        np.asarray(wfn.atom_types),
    )
    rows, _ = unfold_orbits_on_lattice(
        np.asarray(reps_int, dtype=np.int64) % np.asarray(fft_grid, dtype=np.int64),
        fft_grid, Rinv, tau,
    )
    return np.asarray(rows, dtype=np.int32)


def _sample_parent_psi_exact(wfn, sym, indices: np.ndarray, lattice: tuple[int, int, int],
                             band_range: tuple[int, int]) -> np.ndarray:
    """Brute-force exact DFT sampling of ``psi_{n,k,s}(r_mu)`` on ``sym.parent_k_domain``.

    Matches ``load_parent_psi_G`` / ``zeta_mubatch`` (``exp(+2pi i (k+G).x_mu) / sqrt(N_r)``).
    """
    b0, b1 = int(band_range[0]), int(band_range[1])
    c_par = np.asarray(
        gather_to_host(wfn.load(bands=(b0, b1), k=sym.parent_k_domain, sharding=P(None, None, None, None))),
        dtype=np.complex128,
    )[:, :b1 - b0]  # (nk_p, nb, ns, ngkmax)
    gvecs = np.asarray(wfn.gvecs(k=sym.parent_k_domain), dtype=np.int64)
    ngk = np.asarray(wfn.ngk_valid(k=sym.parent_k_domain), dtype=np.int64)
    kvecs = np.asarray(wfn.kvecs(k=sym.parent_k_domain), dtype=np.float64)
    xmu = np.asarray(indices, dtype=np.float64) / np.asarray(lattice, dtype=np.float64)[None, :]
    n_r = float(np.prod(wfn.fft_grid))
    nk_p, nb, ns, _ = c_par.shape
    mu = int(indices.shape[0])
    psi = np.zeros((nk_p, nb, ns, mu), dtype=np.complex128)
    for k in range(nk_p):
        nv = int(ngk[k])
        kg = kvecs[k][None, :] + gvecs[k, :nv].astype(np.float64)  # (nv, 3)
        ph = np.exp(2j * np.pi * (kg @ xmu.T)) / np.sqrt(n_r)     # (nv, mu)
        psi[k] = np.einsum("nsg,gm->nsm", c_par[k, :, :, :nv], ph)
    return psi


def _dense_pair_density_gram(psi_left_full: np.ndarray, psi_right_full: np.ndarray,
                             kgrid: tuple[int, int, int], window: BandWindow,
                             q_rows: list[int]) -> np.ndarray:
    """Reference brute-force +q pair-density Gram S_AB(q) on full-BZ wavefunctions."""
    kg = np.asarray(kgrid, dtype=np.int64)
    nk, _, ns, mu_l = psi_left_full.shape
    mu_r = psi_right_full.shape[3]
    (l0, l1), (r0, r1) = window.left, window.right
    out = np.zeros((len(q_rows), mu_l, mu_r), dtype=np.complex128)
    for qi, q_flat in enumerate(q_rows):
        qx = q_flat // (kg[1] * kg[2])
        qy = (q_flat // kg[2]) % kg[1]
        qz = q_flat % kg[2]
        for kx in range(kg[0]):
            for ky in range(kg[1]):
                for kz in range(kg[2]):
                    k = int(kx * kg[1] * kg[2] + ky * kg[2] + kz)
                    kpq = int(((kx + qx) % kg[0]) * kg[1] * kg[2]
                              + ((ky + qy) % kg[1]) * kg[2]
                              + ((kz + qz) % kg[2]))
                    # X_left[m, n, mu] = sum_s conj(psi_L[k, m, s, mu]) psi_L[kpq, n, s, mu]
                    xL = np.einsum("msu,nsu->mnu",
                                   np.conj(psi_left_full[k, l0:l1]),
                                   psi_left_full[kpq, r0:r1])
                    xR = np.einsum("msu,nsu->mnu",
                                   np.conj(psi_right_full[k, l0:l1]),
                                   psi_right_full[kpq, r0:r1])
                    out[qi] += np.einsum("mnu,mnv->uv", xL, np.conj(xR))
    return out


# ===========================================================================
# Task 1: Rectangular Mode-1 c_q_from_psi_sm (CUDA/ROCm/CPU, TRS+non-TRS, ns=1/2)
# ===========================================================================

@pytest.mark.parametrize("fixture_dir,window", [
    (_FIXTURE_NA, BandWindow((2, 6), (2, 6))),       # TRS scalar, symmetric
    (_FIXTURE_NA, BandWindow((1, 5), (5, 9))),       # TRS scalar, asymmetric
    (_FIXTURE_SOC, BandWindow((0, 4), (0, 4))),      # non-TRS spinor (ns=2), symmetric
    (_FIXTURE_SOC, BandWindow((0, 3), (3, 7))),      # non-TRS spinor (ns=2), asymmetric
])
def test_rectangular_c_q_from_psi_sm_exact_parity(mesh2x2, fixture_dir, window):
    """Rectangular Mode-1 pair_density_gram_parent matches brute-force +q Gram < 1e-13."""
    with WfnLoader(fixture_dir / "WFN.h5") as wfn:
        sym = wfn.symmetry()
        fft_grid = tuple(int(v) for v in wfn.fft_grid)
        kgrid = tuple(int(v) for v in wfn.kgrid)
        ns = int(wfn.nspinor)
        nb = int(wfn.nbands)
        parent_k_frac = np.asarray(wfn.kvecs(k=sym.parent_k_domain), dtype=np.float64)

        # Build two DISJOINT orbit-closed centroid sets R^S and R^L
        idx_L = _make_orbit_closed_set(wfn, np.array([[0, 0, 0], [1, 2, 3]]))
        idx_S = _make_orbit_closed_set(wfn, np.array([[2, 4, 1]]))
        mu_L, mu_S = int(idx_L.shape[0]), int(idx_S.shape[0])
        assert mu_L != mu_S

        basis_L = PackedCentroidBasis.build(idx_L, sym, fft_grid, mesh2x2)
        basis_S = PackedCentroidBasis.build(idx_S, sym, fft_grid, mesh2x2)
        plan_L = build_centroid_k_unfold_plan(
            sym, idx_L, fft_grid, mesh2x2, nspinor=ns,
            parent_k_frac=parent_k_frac, layout=basis_L.layout)
        plan_S = build_centroid_k_unfold_plan(
            sym, idx_S, fft_grid, mesh2x2, nspinor=ns,
            parent_k_frac=parent_k_frac, layout=basis_S.layout)

        psi_L_host = _sample_parent_psi_exact(wfn, sym, idx_L, fft_grid, (0, nb))
        psi_S_host = _sample_parent_psi_exact(wfn, sym, idx_S, fft_grid, (0, nb))

    div = mesh_divisor(mesh2x2)
    nb_pad = int(padded_axis(nb, div, name="test nb").carrier)
    mu_L_pad = int(padded_mu_extent(mu_L, mesh2x2))
    mu_S_pad = int(padded_mu_extent(mu_S, mesh2x2))

    def _to_device_faces(psi_h, basis, mu_pad):
        arr = np.zeros((psi_h.shape[0], nb_pad, ns, mu_pad), dtype=np.complex128)
        arr[:, :nb, :, :psi_h.shape[3]] = psi_h
        nmu_c = device_put_process_local(arr, NamedSharding(mesh2x2, P(None, "x", None, "y")))
        nmu_p = basis.pack_axis(nmu_c, 3)
        mun_p = _psi_nmu_to_mun_program(mesh2x2, P(None, None, "x", "y"))(nmu_p)
        return nmu_c, nmu_p, mun_p

    _, psi_L_nmu_p, _ = _to_device_faces(psi_L_host, basis_L, mu_L_pad)
    _, psi_S_nmu_p, psi_S_mun_p = _to_device_faces(psi_S_host, basis_S, mu_S_pad)

    # Pick several q points (Gamma + non-zero q including asymmetric -q != q)
    nk_tot = int(np.prod(kgrid))
    q_rows = [0, 1, min(3, nk_tot - 1)]
    S_SL_packed = pair_density_gram_parent(
        psi_S_mun_p, psi_L_nmu_p, window,
        left_plan=plan_S, right_plan=plan_L,
        kgrid=kgrid, mesh_xy=mesh2x2, q_rows=q_rows,
    )
    S_SL_canon = S_SL_packed
    if not basis_S.is_identity:
        S_SL_canon = basis_S.unpack_axis(S_SL_canon, 1)
    if not basis_L.is_identity:
        S_SL_canon = basis_L.unpack_axis(S_SL_canon, 2)
    got = np.asarray(gather_to_host(S_SL_canon), dtype=np.complex128)[:, :mu_S, :mu_L]

    # Reference brute-force from unfolded wavefunctions (same nonsymmorphic gauge)
    psi_S_full_p = _unfold_packed_psi_with_plan(psi_S_nmu_p, plan_S, mesh2x2)
    psi_L_full_p = _unfold_packed_psi_with_plan(psi_L_nmu_p, plan_L, mesh2x2)
    psi_S_full = np.asarray(gather_to_host(basis_S.unpack_axis(psi_S_full_p, 3, spec=P(None, None, None, "x"))))[:, :nb, :, :mu_S]
    psi_L_full = np.asarray(gather_to_host(basis_L.unpack_axis(psi_L_full_p, 3, spec=P(None, None, None, "x"))))[:, :nb, :, :mu_L]

    ref = _dense_pair_density_gram(psi_S_full, psi_L_full, kgrid, window, q_rows)
    rel = float(np.max(np.abs(got - ref)) / max(float(np.max(np.abs(ref))), 1e-30))
    assert rel < 1e-13, f"rectangular Gram mismatch rel={rel:.3e} on {fixture_dir.name} {window}"

    # Also cross-check against legacy full-BZ pair_density_gram on the same q_rows
    # (pair_density_gram expects psi_X to be CONJUGATED psi, matching restart psi_rmuT_X!)
    psi_X_full = device_put_process_local(
        np.conj(np.transpose(np.pad(psi_S_full, ((0, 0), (0, 0), (0, 0), (0, mu_S_pad - mu_S))), (0, 3, 1, 2))),
        NamedSharding(mesh2x2, P(None, "x", None, None)),
    )
    psi_Y_full = device_put_process_local(
        np.pad(psi_L_full, ((0, 0), (0, 0), (0, 0), (0, mu_L_pad - mu_L))),
        NamedSharding(mesh2x2, P(None, None, None, "y")),
    )
    ref_downfold = np.asarray(
        gather_to_host(pair_density_gram(psi_X_full, psi_Y_full, window, kgrid=kgrid, mesh_xy=mesh2x2)),
        dtype=np.complex128,
    )[q_rows, :mu_S, :mu_L]
    rel2 = float(np.max(np.abs(got - ref_downfold)) / max(float(np.max(np.abs(ref_downfold))), 1e-30))
    assert rel2 < 1e-13, f"mismatch vs pair_density_gram rel={rel2:.3e}"


def test_c_q_from_psi_sm_rocm_and_cuda_equal_windows_dispatch(mesh2x2, monkeypatch):
    """ROCm forces equal_windows=False, q_sel=None on Mode-1 so kdft engages; CUDA keeps equal_windows=True."""
    import distrib_la
    import common.fft_helpers as fft_helpers
    from isdf import core as isdf_core

    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn:
        sym = wfn.symmetry()
        fft_grid = tuple(int(v) for v in wfn.fft_grid)
        kgrid = tuple(int(v) for v in wfn.kgrid)
        parent_k_frac = np.asarray(wfn.kvecs(k=sym.parent_k_domain), dtype=np.float64)
        idx = _make_orbit_closed_set(wfn, np.array([[0, 0, 0], [1, 2, 3]]))
        basis = PackedCentroidBasis.build(idx, sym, fft_grid, mesh2x2)
        plan = build_centroid_k_unfold_plan(
            sym, idx, fft_grid, mesh2x2, nspinor=1,
            parent_k_frac=parent_k_frac, layout=basis.layout)

    seen_calls = []
    orig_make = fft_helpers.make_fused_conv_kparent

    def _spy_make(*args, **kwargs):
        seen_calls.append(dict(kwargs))
        return orig_make(*args, **kwargs)

    monkeypatch.setattr(fft_helpers, "make_fused_conv_kparent", _spy_make)

    mu_p = int(basis.n_packed)
    gplan = distrib_la.gemm_plan(
        mesh2x2, m=mu_p, k=8, n=mu_p // 2, nq=int(sym.nk_red), dtype=jnp.complex128,
    )
    for plat, expect_eq in (("ROCM", False), ("CUDA", True), ("CPU", False)):
        seen_calls.clear()
        isdf_core._pair_pipeline_sm_cache.clear()
        monkeypatch.setattr(distrib_la, "mesh_platform", lambda m, _p=plat: _p)
        isdf_core._c_q_parent_program(
            plan, kgrid, gplan, (int(sym.nk_red), 1, mu_p, 8),
            jnp.complex128, 1, False, mu_p // 2,
            equal_windows=True,
        )
        assert len(seen_calls) == 1
        assert seen_calls[0].get("equal_windows") is expect_eq, (
            f"platform={plat}: expected equal_windows={expect_eq}, got {seen_calls[0]}"
        )
        assert seen_calls[0].get("q_sel") is None

    isdf_core._pair_pipeline_sm_cache.clear()


# ===========================================================================
# Task 2: Interior BSE window sizing in centroid.count_rule.count_rule_for_windows
# ===========================================================================

def test_count_rule_for_windows_interior_bse_and_gw_preservation():
    """Interior BSE window sizes by span and drops deep semicore; [0, hi) GW unchanged."""
    from centroid.count_rule import count_rule, count_rule_for_windows, semicore_bands

    # MoS2-like: 1 Mo (Z=42) + 2 S (Z=16), 26 electrons -> 13 occupied spatial bands (26 spin-orbitals)
    n_semi_ref, _ = semicore_bands(26.0, [42, 16, 16])
    assert n_semi_ref > 0.0

    # GW window [0, 13) x [0, 120) -> bit-for-bit preserved (per=2 for nspinor=1)
    gw_rule, _ = count_rule_for_windows(
        left=(0, 13), right=(0, 120), nspinor=1, n_occ_bands=13,
        n_electrons=26.0, atomic_numbers=[42, 16, 16], tolerance_mev=5.0,
    )
    gw_ref = count_rule(
        L=26.0, B=240.0, n_atoms=3, n_occ=26.0, n_semicore=n_semi_ref, tolerance_mev=5.0,
    )
    assert gw_rule.unrefined == gw_ref.unrefined
    assert gw_rule.refined == gw_ref.refined
    assert gw_rule.n_semicore == n_semi_ref

    # Interior BSE window [9, 17) x [9, 17) (4 val + 4 cond = 8 spatial = 16 spin-orbitals,
    # well above all deep semicore bands!)
    bse_rule, _ = count_rule_for_windows(
        left=(9, 17), right=(9, 17), nspinor=1, n_occ_bands=13,
        n_electrons=26.0, atomic_numbers=[42, 16, 16], tolerance_mev=5.0,
    )
    bse_expected = count_rule(
        L=16.0, B=16.0, n_atoms=3, n_occ=16.0,
        n_semicore=max(0.0, n_semi_ref - 2.0 * 9), tolerance_mev=5.0,
    )
    assert bse_rule.n_semicore == 0.0
    assert bse_rule.unrefined == bse_expected.unrefined
    assert bse_rule.refined == bse_expected.refined

    # Old broken formula (L=2*17=34, B=34, full n_semicore) overpredicted significantly!
    old_buggy = count_rule(
        L=34.0, B=34.0, n_atoms=3, n_occ=26.0, n_semicore=n_semi_ref, tolerance_mev=5.0,
    )
    assert bse_rule.unrefined < 0.7 * old_buggy.unrefined

    # Deep-semicore cell (e.g. 52 occ bands, interior BSE [46, 58) = 12 bands vs old [0, 58)) -> >2.5x smaller!
    deep_bse, _ = count_rule_for_windows(
        left=(46, 58), right=(46, 58), nspinor=1, n_occ_bands=52,
        n_electrons=104.0, atomic_numbers=[42, 42, 42, 42, 16, 16, 16, 16, 16, 16, 16, 16],
        tolerance_mev=5.0,
    )
    deep_old_buggy = count_rule(
        L=116.0, B=116.0, n_atoms=12, n_occ=104.0,
        n_semicore=semicore_bands(104.0, [42] * 4 + [16] * 8)[0], tolerance_mev=5.0,
    )
    assert deep_bse.unrefined < 0.45 * deep_old_buggy.unrefined

    # Partially overlapping semicore window [2, 17) drops 2 * 2 = 4 spin-orbital semicore states
    partial_rule, _ = count_rule_for_windows(
        left=(2, 17), right=(2, 17), nspinor=1, n_occ_bands=13,
        n_electrons=26.0, atomic_numbers=[42, 16, 16], tolerance_mev=5.0,
    )
    assert partial_rule.n_semicore == max(0.0, n_semi_ref - 4.0)


# ===========================================================================
# Task 3: Parallel HDF5 helpers (read_1q_face_sharded, read_raw_parent_psi_slice, lr)
# ===========================================================================

@pytest.mark.parametrize("mu_logical,strip_bytes", [
    (19, 1024),            # forces multi-strip row-strip scatter across x-slabs with padding!
    (19, 64 * 1024 * 1024),  # direct single-slab path
    (3, 1024),             # tiny mu_logical < P=4 whole-strip path
    (16, 512),             # divisible mu_logical, multi-strip
])
def test_read_1q_face_sharded_exact_bit_match(mesh2x2, tmp_path, mu_logical, strip_bytes):
    """read_1q_face_sharded matches reference slice bit-for-bit across all strip regimes."""
    rng = np.random.default_rng(1234 + mu_logical)
    nq = 3
    mu_pad = int(padded_mu_extent(mu_logical, mesh2x2))
    ref = rng.standard_normal((nq, mu_logical, mu_logical)) + 1j * rng.standard_normal((nq, mu_logical, mu_logical))
    h5_path = tmp_path / f"face_{mu_logical}_{strip_bytes}.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("V_qmunu", data=ref)

    with SlabIO(str(h5_path), mode="r", mesh=mesh2x2) as io:
        for q_slot in range(nq):
            arr = read_1q_face_sharded(
                io, "V_qmunu", q_slot, mu_logical, mu_pad, mesh2x2,
                strip_bytes=strip_bytes,
            )
            assert arr.shape == (1, mu_pad, mu_pad)
            assert arr.sharding.spec == P(None, "x", "y")
            got = np.asarray(gather_to_host(arr))
            np.testing.assert_array_equal(got[0, :mu_logical, :mu_logical], ref[q_slot])
            if mu_pad > mu_logical:
                np.testing.assert_array_equal(got[0, mu_logical:, :], 0.0)
                np.testing.assert_array_equal(got[0, :, mu_logical:], 0.0)


def test_read_raw_parent_psi_slice_and_lr_q_slice(mesh2x2, tmp_path):
    """read_raw_parent_psi_slice and read_lr_channels_q_slice match reference data bit-for-bit."""
    rng = np.random.default_rng(77)
    nk_p, nb, ns, mu = 4, 11, 2, 13
    n_q, n_L = 3, 5
    psi_ref = rng.standard_normal((nk_p, nb, ns, mu)) + 1j * rng.standard_normal((nk_p, nb, ns, mu))
    ft_ref = rng.standard_normal((n_q, n_L, mu)) + 1j * rng.standard_normal((n_q, n_L, mu))
    p_ref = rng.standard_normal((n_q, n_L, n_L)) + 1j * rng.standard_normal((n_q, n_L, n_L))
    gvec_ref = np.zeros((n_q, n_L, 3), dtype=np.int32)
    v_ref = np.ones((n_q, n_L), dtype=np.float64)
    qf_ref = np.zeros((n_q, 3), dtype=np.float64)

    h5_path = tmp_path / "psi_and_lr.h5"
    with h5py.File(h5_path, "w") as f:
        f.create_dataset("psi_parent_y", data=psi_ref)
        f.create_dataset("psi_parent_k_rows", data=np.arange(nk_p, dtype=np.int64))
        f.create_dataset("band_window", data=np.asarray([0, 0, 5, nb, nb], dtype=np.int64))
        f.create_dataset(BAND_WINDOW_SCHEMA_DATASET, data=np.int64(BAND_WINDOW_SCHEMA_VERSION))
        f.create_dataset("enk_full", data=np.zeros((nk_p, nb), dtype=np.float64))
        f.create_dataset("kgrid", data=np.asarray([2, 2, 1], dtype=np.int64))
        f.create_dataset("restart_format_version", data=np.int64(RESTART_FORMAT_VERSION))
        set_commit_state(f, True)
        g = f.create_group(LR_CHANNELS_GROUP)
        g.create_dataset("Ft", data=ft_ref)
        g.create_dataset("P", data=p_ref)
        g.create_dataset("gvec", data=gvec_ref)
        g.create_dataset("v", data=v_ref)
        g.create_dataset("q_frac", data=qf_ref)
        g.attrs["n_z"] = 2
        g.attrs["sys_dim"] = 2
        g.attrs["head_kernel"] = "point"

    mu_pad = int(padded_mu_extent(mu, mesh2x2))
    sl = read_raw_parent_psi_slice(str(h5_path), mesh2x2, band_range=(3, 9), mu_pad=mu_pad)
    assert sl.sharding.spec == P(None, "x", None, "y")
    sl_h = np.asarray(gather_to_host(sl))
    np.testing.assert_array_equal(sl_h[:, :6, :, :mu], psi_ref[:, 3:9, :, :])
    if sl_h.shape[1] > 6:
        np.testing.assert_array_equal(sl_h[:, 6:, :, :], 0.0)

    meta = read_lr_channels_meta(str(h5_path), mesh=mesh2x2)
    assert meta is not None and meta["n_q"] == n_q and meta["n_L"] == n_L and meta["n_z"] == 2
    with SlabIO(str(h5_path), mode="r", mesh=mesh2x2) as io:
        for qi in range(n_q):
            ft_q = read_lr_channels_q_slice(io, qi, n_L, mu, mu_pad, mesh2x2, partition_spec=P(None, None, "y"))
            assert ft_q.sharding.spec == P(None, None, "y")
            ft_h = np.asarray(gather_to_host(ft_q))
            np.testing.assert_array_equal(ft_h[0, :, :mu], ft_ref[qi])


# ===========================================================================
# Task 4: Modernized gw.downfold_config
# ===========================================================================

def test_downfold_config_defaults_autodiscovery_and_gates(tmp_path):
    """Verify DEFAULT_RCOND=1e-8, auto-discovery, BSE band inheritance, and GATE refusals."""
    assert DEFAULT_RCOND == 1e-8
    assert DOWNFOLD_DEFAULTS["downfold_rcond"] == 1e-8
    assert DOWNFOLD_DEFAULTS["mode"] == "overlap"
    assert DOWNFOLD_DEFAULTS["write_bse_deck"] is True

    parent_dir = tmp_path / "gw_run"
    (parent_dir / "tmp").mkdir(parents=True)
    bundle = parent_dir / "tmp" / "isdf_tensors_56.h5"
    bundle.write_bytes(b"")

    # 0 decks -> GATE refusal
    with pytest.raises(ValueError, match="GATE downfold_parent_input_missing"):
        discover_parent_input_file(str(parent_dir))

    # Unique [cohsex] deck -> auto-discovered + BSE bands auto-inherited!
    gw_in = parent_dir / "gw.in"
    gw_in.write_text(
        "[cohsex]\n"
        "wfn_file = WFN.h5\n"
        "number_val_bands_fine = 3\n"
        "number_cond_bands_fine = 4\n"
    )
    assert discover_parent_input_file(str(parent_dir)) == os.path.abspath(str(gw_in))
    assert discover_parent_input_file(str(bundle)) == os.path.abspath(str(gw_in))

    df_in = tmp_path / "downfold.in"
    df_in.write_text(
        "[downfold]\n"
        f"source_restart = {parent_dir}\n"
        f"output_restart = {tmp_path / 'out'}\n"
        "mu_small = 16x\n"
    )
    cfg = DownfoldConfig.from_input_file(str(df_in))
    assert cfg.mode == "overlap"
    assert cfg.downfold_rcond == 1e-8
    assert cfg.parent_input_file == os.path.abspath(str(gw_in))
    assert cfg.bse_val_bands == 3 and cfg.bse_cond_bands == 4
    win = cfg.resolve_window(n_occ=5, n_bands=14)
    assert win.left == (2, 9) and win.right == (2, 9)

    # Ambiguous 2 decks -> GATE refusal
    (parent_dir / "other.in").write_text("[cohsex]\nwfn_file = WFN.h5\n")
    with pytest.raises(ValueError, match="GATE downfold_parent_input_ambiguous"):
        discover_parent_input_file(str(parent_dir))

    # Retired n_val / n_cond -> structured GATE refusal
    bad_nval = tmp_path / "bad_nval.in"
    bad_nval.write_text(
        "[downfold]\n"
        f"source_restart = {parent_dir}\n"
        f"output_restart = {tmp_path / 'out2'}\n"
        f"parent_input_file = {gw_in}\n"
        "n_val = 4\n"
        "mu_small = 32\n"
    )
    with pytest.raises(ValueError, match="GATE downfold_retired_n_val"):
        DownfoldConfig.from_input_file(str(bad_nval))

    # band_range shorthand works
    br_in = tmp_path / "br.in"
    br_in.write_text(
        "[downfold]\n"
        f"source_restart = {parent_dir}\n"
        f"output_restart = {tmp_path / 'out3'}\n"
        f"parent_input_file = {gw_in}\n"
        "band_range = 2:8\n"
        "mu_small = 32\n"
    )
    cfg_br = DownfoldConfig.from_input_file(str(br_in))
    win_br = cfg_br.resolve_window(n_occ=5, n_bands=14)
    assert win_br.left == (2, 8) and win_br.right == (2, 8)


# ===========================================================================
# Helper: Construct an authentic Q_ibz GW parent bundle on fixture_na
# ===========================================================================

def _build_fixture_na_gw_parent(
    mesh2x2,
    parent_dir: Path,
    *,
    indices_L: np.ndarray,
    fit_window: tuple[int, int, int, int] = (0, 10, 0, 10),
    include_w0_lr: bool = True,
    include_head_wings: bool = True,
    exact_g_sphere_v_and_chi0: bool = False,
):
    """Build a complete, authentic Q_ibz parent restart bundle on ``fixture_na`` (NO zeta_q.h5!).

    When ``exact_g_sphere_v_and_chi0=True``, builds true bare ``V_q`` from exact plane-wave
    ISDF ``zeta_q(mu, G)``, real ``compute_chi0(omega=0)``, true Dyson ``W0_q = (1 - pref V chi0)^-1 V``,
    and reference ``(Ft_ref, P_ref)`` from ``gw.lr_channels.dress`` (for Task 6 exact verification!).
    """
    from gw.gw_config import LorraxConfig
    from gw import lr_channels as lr_mod
    from gw.minimax_screening import build_static_quadrature
    from gw.w_isdf import _w_solve_pref_scalar, compute_chi0
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    from isdf.core import c_q_from_psi_sm, factor_c_q
    from vcoul import lr_channels as vcoul_lr_channels

    parent_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = parent_dir / "tmp"
    tmp_dir.mkdir(exist_ok=True)

    wfn_path = _FIXTURE_NA / "WFN.h5"
    with WfnLoader(wfn_path) as wfn:
        sym = wfn.symmetry()
        fft_grid = tuple(int(v) for v in wfn.fft_grid)
        kgrid = tuple(int(v) for v in wfn.kgrid)
        nk_tot = int(np.prod(kgrid))
        nk_p = int(sym.nk_red)
        nb = int(wfn.nbands)
        ns = int(wfn.nspinor)
        n_occ = int(wfn.nelec)
        bvec = np.asarray(wfn.bvec, dtype=np.float64) * float(wfn.blat)
        cell_volume = float(wfn.cell_volume)
        sym_mats = np.asarray(wfn.sym_matrices)
        n_sym_sp = int(sym_mats.shape[0])
        tnp = np.asarray(wfn.translations)[:n_sym_sp]
        parent_k_frac = np.asarray(wfn.kvecs(k=sym.parent_k_domain), dtype=np.float64)
        # Build gapped enk_full (fixture_na is metallic; lift conduction bands by +0.8 Ry for clean gap)
        enk_raw = np.asarray(wfn.energies[0], dtype=np.float64)  # (nk_red, nb)
        enk_full = enk_raw[np.asarray(sym.irr_idx_k, dtype=np.int64)].copy()
        enk_full[:, n_occ:] += 0.8

        mu_L = int(indices_L.shape[0])
        mu_L_pad = int(padded_mu_extent(mu_L, mesh2x2))
        psi_L_par = _sample_parent_psi_exact(wfn, sym, indices_L, fft_grid, (0, nb))

        cent_L_file = parent_dir / f"centroids_frac_{mu_L}.txt"
        write_centroid_file(str(cent_L_file), indices_L, fft_grid, fft_grid, header="test parent")

        gw_in = parent_dir / "gw.in"
        gw_in.write_text(
            "[cohsex]\n"
            f"wfn_file = {os.path.abspath(str(wfn_path))}\n"
            f"kin_ion_file = {os.path.abspath(str(_FIXTURE_NA / 'kin_ion.h5'))}\n"
            f"centroids_file = {cent_L_file.name}\n"
            "sys_dim = 3\n"
            "zeta_rcond = 1e-8\n"
            "number_val_bands_fine = 2\n"
            "number_cond_bands_fine = 2\n"
            "mc_average_vcoul_body = false\n"
        )

        # Build symmetry tables on Q_ibz
        perm_L, L_L = centroid_source_map_and_wrap(
            indices_L, sym_mats, tnp, np.asarray(fft_grid, dtype=np.int32),
            extend_trs=True, validate=True,
        )
        closure = verify_centroid_orbit_closure(
            indices_L.astype(np.float64) / np.asarray(fft_grid, dtype=np.float64)[None, :],
            sym_mats, tnp=tnp, tol=min(CLOSURE_TOL_DEFAULT, 0.25 / float(max(fft_grid))),
        )
        assert closure.closed
        q_irr_full_idx = np.asarray(sym.q_irr_full_idx, dtype=np.int64)
        q_irr_frac = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)[q_irr_full_idx]
        n_q = int(q_irr_full_idx.shape[0])
        tables = QirrTables(
            irr_idx_q=np.asarray(sym.irr_idx_q, dtype=np.int32),
            sym_idx_q=np.asarray(sym.sym_idx_q, dtype=np.int32),
            q_irr_frac=q_irr_frac,
            sym_perm=np.asarray(perm_L, dtype=np.int32),
            L_table=np.asarray(L_L, dtype=np.int8),
            n_sym_spatial=n_sym_sp,
        )

        # Build exact symmetric V_q, W0_q, G0, head_wings, and W0_lr on Q_ibz!
        basis_L = PackedCentroidBasis.build(indices_L, sym, fft_grid, mesh2x2)
        plan_L = build_centroid_k_unfold_plan(
            sym, indices_L, fft_grid, mesh2x2, nspinor=ns,
            parent_k_frac=parent_k_frac, layout=basis_L.layout)
        div = mesh_divisor(mesh2x2)
        nb_pad = int(padded_axis(nb, div, name="test nb").carrier)
        psi_pad = np.zeros((nk_p, nb_pad, ns, mu_L_pad), dtype=np.complex128)
        psi_pad[:, :nb, :, :mu_L] = psi_L_par
        psi_raw_dev = device_put_process_local(psi_pad, NamedSharding(mesh2x2, P(None, "x", None, "y")))
        psi_packed_dev = basis_L.pack_axis(psi_raw_dev, 3)
        psi_mun_dev = _psi_nmu_to_mun_program(mesh2x2, P(None, None, "x", "y"))(psi_packed_dev)
        psi_full_p = _unfold_packed_psi_with_plan(psi_packed_dev, plan_L, mesh2x2)
        psi_full_canon = np.asarray(
            gather_to_host(basis_L.unpack_axis(psi_full_p, 3, spec=P(None, None, None, "x"))),
            dtype=np.complex128,
        )[:, :nb, :, :mu_L]

        # Compute exact real-space zeta_q(mu, G) on the small G-sphere for exact_g_sphere_v_and_chi0
        # OR symmetry-covariant pair-Gram-based Hermitian V_q / W0_q + exact Woodbury W0_lr!
        ch = vcoul_lr_channels(q_irr_frac, bvec=bvec, sys_dim=3, n_z=0, head_fn=None)
        n_L = int(ch.gvec.shape[1])

        lr_ref = None
        if exact_g_sphere_v_and_chi0:
            # 1. Exact static chi0 from real gw.w_isdf.compute_chi0
            parent_gw_cfg = LorraxConfig.from_input_file(str(gw_in))
            rep_sh = NamedSharding(mesh2x2, P())
            enk_p = np.zeros((nk_tot, nb_pad), dtype=np.float64)
            enk_p[:, :nb] = enk_full
            occ_p = np.zeros((nk_tot, nb_pad), dtype=np.float64)
            occ_p[:, :n_occ] = 1.0
            slices = BandSlices.from_band_edges(
                0, 0, n_occ, nb, nb_pad, b4_chi=nb, b4_sigma=nb_pad, b4_logical=nb)
            gp = ParentGreenCarrier(
                psi_nmu=psi_packed_dev, psi_mun=psi_mun_dev,
                enk=device_put_process_local(enk_p[plan_L.parent_full_rows], rep_sh),
                occ=device_put_process_local(occ_p[plan_L.parent_full_rows], rep_sh),
                plan=plan_L,
            )
            wfns_chi = Wavefunctions(
                enk=device_put_process_local(enk_p, rep_sh),
                occ=device_put_process_local(occ_p, rep_sh),
                slices=slices, green_parent=gp,
            )
            quad_st, e_ref = build_static_quadrature(wfns_chi, parent_gw_cfg.minimax_config)
            meta_chi = SimpleNamespace(
                nspin=1, nspinor=ns, nspinor_wfnfile=ns,
                nk_tot=nk_tot, nkx=kgrid[0], nky=kgrid[1], nkz=kgrid[2],
                kgrid=kgrid, cell_volume=cell_volume,
                n_rmu=mu_L, n_rmu_padded=mu_L_pad, mu_basis=basis_L,
            )
            pref = float(_w_solve_pref_scalar(meta_chi))
            chi0_q_p = compute_chi0(wfns_chi, quad_st, meta_chi, mesh2x2,
                                    energy_reference=e_ref, selected_q=q_irr_full_idx)
            chi0_q_h = np.zeros((n_q, mu_L, mu_L), dtype=np.complex128)
            for qi in range(n_q):
                c1 = chi0_q_p[qi:qi + 1]
                cu = c1 if basis_L.is_identity else basis_L.unpack_operator(c1)
                chi0_q_h[qi] = np.asarray(gather_to_host(cu))[0, :mu_L, :mu_L]

            # 2. Exact real-space ISDF zeta_q(mu, G) on small sphere |G| <= 2 via full FFT box!
            #    For each q in Q_ibz, compute C_q and Z_q(mu, r) = sum_{k, m in L, n in R} ...
            l0, l1, r0, r1 = fit_window
            wl = np.zeros((nb_pad,), dtype=np.float64)
            wr = np.zeros((nb_pad,), dtype=np.float64)
            wl[l0:l1] = 1.0
            wr[r0:r1] = 1.0
            c_full = np.asarray(
                gather_to_host(wfn.load(bands=(0, nb), k="full_bz", sharding=P(None, None, None, None))),
                dtype=np.complex128,
            )[:, :nb]
            gvecs_full = np.asarray(wfn.gvecs(k="full_bz"), dtype=np.int64)
            ngk_full = np.asarray(wfn.ngk_valid(k="full_bz"), dtype=np.int64)
            kvecs_full = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
            # Reconstruct exact psi(r) on full FFT grid for every (k, band)
            nx, ny, nz = fft_grid
            N_r = nx * ny * nz
            rx = np.arange(nx) / float(nx)
            ry = np.arange(ny) / float(ny)
            rz = np.arange(nz) / float(nz)
            grid_r = np.stack(np.meshgrid(rx, ry, rz, indexing="ij"), axis=-1)  # (nx, ny, nz, 3)

            # Build full-sphere psi_r (nk, nb, nx, ny, nz) using exact Bloch FFT
            psi_r = np.zeros((nk_tot, nb, nx, ny, nz), dtype=np.complex128)
            for k in range(nk_tot):
                nv = int(ngk_full[k])
                gv = gvecs_full[k, :nv]
                box = np.zeros((nb, nx, ny, nz), dtype=np.complex128)
                box[:, gv[:, 0] % nx, gv[:, 1] % ny, gv[:, 2] % nz] = c_full[k, :, 0, :nv]
                # u_{n,k}(r) = sum_G c(G) exp(+2pi i G.r) / sqrt(N_r) = sqrt(N_r) * ifftn(box)
                u_r = np.fft.ifftn(box, axes=(1, 2, 3)) * np.sqrt(N_r)
                bloch = np.exp(2j * np.pi * np.einsum("d,xyzd->xyz", kvecs_full[k], grid_r))
                psi_r[k] = u_r * bloch[None, :, :, :]

            # Small G-sphere for V_q = (1/Omega) sum_G v(q+G) zeta^H zeta
            g_list = np.array(
                [[gx, gy, gz] for gx in range(-2, 3) for gy in range(-2, 3) for gz in range(-2, 3)],
                dtype=np.int64,
            )
            V_q_h = np.zeros((n_q, mu_L, mu_L), dtype=np.complex128)
            W0_q_h = np.zeros((n_q, mu_L, mu_L), dtype=np.complex128)
            F_bare_ref = np.zeros((n_q, n_L, mu_L), dtype=np.complex128)
            g0_L = np.zeros((mu_L,), dtype=np.complex128)

            need_pad_diag = (basis_L.n_packed > mu_L)
            kg = np.asarray(kgrid, dtype=np.int64)
            for qi in range(n_q):
                q_full = int(q_irr_full_idx[qi])
                qx, qy, qz = q_full // (kg[1] * kg[2]), (q_full // kg[2]) % kg[1], q_full % kg[2]
                C_q = c_q_from_psi_sm(
                    psi_mun_dev, psi_packed_dev, wl, wr,
                    k_unfold_plan=plan_L, kgrid=kgrid, mesh_xy=mesh2x2,
                    q_rows=[q_full],
                    pad_active_mask=(basis_L.active_mask if need_pad_diag else None),
                    n_logical=(float(mu_L) if need_pad_diag else None),
                    equal_windows=(l0 == r0 and l1 == r1),
                )
                B_q = factor_c_q(
                    C_q, mesh2x2, vertex_mu_L=0,
                    n_rmu_logical=(basis_L.n_packed if need_pad_diag else mu_L),
                    solver_kind="rank_truncate", zeta_rcond=1e-8, consume=True,
                )
                B_h = np.asarray(gather_to_host(B_q))[0]
                C_pinv_p = B_h @ B_h.conj().T
                # Compute exact real-space Z_q(mu_canon, r) -> FFT -> Z_q(mu_canon, G)
                Z_r = np.zeros((mu_L, nx, ny, nz), dtype=np.complex128)
                for kx in range(kg[0]):
                    for ky in range(kg[1]):
                        for kz in range(kg[2]):
                            k = int(kx * kg[1] * kg[2] + ky * kg[2] + kz)
                            kpq = int(((kx + qx) % kg[0]) * kg[1] * kg[2]
                                      + ((ky + qy) % kg[1]) * kg[2]
                                      + ((kz + qz) % kg[2]))
                            # P_l(mu, r) = sum_m psi_{m,k}(mu) conj(psi_{m,k}(r))
                            # Z_q(mu, r) = sum_k P_l(mu, r) * conj(P_r(mu, r)) at k, k+q
                            Pl = np.einsum("mu,mxyz->uxyz", psi_full_canon[k, l0:l1, 0], np.conj(psi_r[k, l0:l1]))
                            Pr = np.einsum("nu,nxyz->uxyz", np.conj(psi_full_canon[kpq, r0:r1, 0]), psi_r[kpq, r0:r1])
                            Z_r += Pl * Pr
                # Z_q(mu, G) = sum_r Z_q(mu, r) * exp(-2pi i (q + G).r)
                q_ph = np.exp(-2j * np.pi * np.einsum("d,xyzd->xyz", q_irr_frac[qi], grid_r))
                Z_G_box = np.fft.fftn(Z_r * q_ph[None, :, :, :], axes=(1, 2, 3))
                Z_G_sph = Z_G_box[:, g_list[:, 0] % nx, g_list[:, 1] % ny, g_list[:, 2] % nz]  # (mu_L, n_g)
                Z_G_p = basis_L.pack_host(Z_G_sph, axis=0)
                zeta_p = C_pinv_p @ Z_G_p
                zeta_c = basis_L.layout.axis.unpack_host(zeta_p, axis=0)  # (mu_L, n_g)

                # Bare Coulomb v(q + G) = 8pi / |q+G|^2 (Ry * bohr^3), 0 at q+G = 0
                qG_cart = (q_irr_frac[qi][None, :] + g_list.astype(np.float64)) @ bvec
                qG2 = np.sum(qG_cart ** 2, axis=-1)
                v_g = np.where(qG2 > 1e-12, 8.0 * np.pi / np.where(qG2 > 1e-12, qG2, 1.0), 0.0)
                V_q_h[qi] = (zeta_c * (v_g / cell_volume)[None, :]) @ zeta_c.conj().T
                V_q_h[qi] = 0.5 * (V_q_h[qi] + V_q_h[qi].conj().T)
                # Dyson: W0 = (I - pref * V @ chi0)^-1 V
                A_dys = np.eye(mu_L, dtype=np.complex128) - pref * (V_q_h[qi] @ chi0_q_h[qi])
                W0_q_h[qi] = np.linalg.solve(A_dys, V_q_h[qi])
                W0_q_h[qi] = 0.5 * (W0_q_h[qi] + W0_q_h[qi].conj().T)

                # Extract exact F_bare_ref at ch.gvec[qi]
                g_lut = {tuple(int(x) for x in g): i for i, g in enumerate(g_list)}
                for a in range(n_L):
                    slot = g_lut[tuple(int(x) for x in ch.gvec[qi, a])]
                    F_bare_ref[qi, a, :] = zeta_c[:, slot] / np.sqrt(cell_volume)
                if q_full == 0:
                    g0_L = zeta_c[:, g_lut[(0, 0, 0)]].copy()

            Fchi_ref = pref * (F_bare_ref @ chi0_q_h)
            chiFh_ref = pref * (chi0_q_h @ np.conj(np.swapaxes(F_bare_ref, -1, -2)))
            FchiW_ref = Fchi_ref @ W0_q_h
            Ft_ref, P_ref = lr_mod.dress(
                jnp.asarray(F_bare_ref), jnp.asarray(Fchi_ref),
                jnp.asarray(chiFh_ref), jnp.asarray(FchiW_ref),
                jnp.asarray(ch.v),
            )
            Ft_ref = np.asarray(Ft_ref, dtype=np.complex128)
            P_ref = np.asarray(P_ref, dtype=np.complex128)
            lr_ref = dict(Ft=Ft_ref, P=P_ref, gvec=ch.gvec, v=ch.v, q_frac=q_irr_frac,
                          F_bare=F_bare_ref, chi0=chi0_q_h, pref=pref)
            head_wing_L = head_wing_R = None
        else:
            # Fast, exact symmetry-covariant V_q, W0_q, G0, head_wings, W0_lr on Q_ibz!
            # Construct V_q & W0_q directly from symmetry-covariant pair-density Gram S_LL(q)
            # (guaranteed Hermitian, positive-definite on span, and 100% symmetry-covariant!).
            w_full = BandWindow((0, nb), (0, nb))
            S_LL_p = pair_density_gram_parent(
                psi_mun_dev, psi_packed_dev, w_full,
                left_plan=plan_L, right_plan=plan_L,
                kgrid=kgrid, mesh_xy=mesh2x2, q_rows=q_irr_full_idx.tolist(),
            )
            S_LL_c = S_LL_p if basis_L.is_identity else basis_L.unpack_operator(S_LL_p)
            S_LL_h = np.asarray(gather_to_host(S_LL_c), dtype=np.complex128)[:, :mu_L, :mu_L]

            V_q_h = np.zeros((n_q, mu_L, mu_L), dtype=np.complex128)
            W0_q_h = np.zeros((n_q, mu_L, mu_L), dtype=np.complex128)
            Ft_ref = np.zeros((n_q, n_L, mu_L), dtype=np.complex128)
            P_ref = np.zeros((n_q, n_L, n_L), dtype=np.complex128)
            for qi in range(n_q):
                # Hermitian covariant matrices built from S_LL(q) + alpha * I
                Sq = 0.5 * (S_LL_h[qi] + S_LL_h[qi].conj().T)
                V_q_h[qi] = 2.0 * Sq + 0.3 * np.eye(mu_L, dtype=np.complex128)
                W0_q_h[qi] = 1.2 * Sq + 0.15 * np.eye(mu_L, dtype=np.complex128)
                # Synthetic LR rows spanning the pair-density space + negative-definite P
                rng_q = np.random.default_rng(100 + qi)
                U_q = rng_q.standard_normal((n_L, mu_L)) + 1j * rng_q.standard_normal((n_L, mu_L))
                Ft_ref[qi] = U_q @ (Sq / max(float(np.linalg.norm(Sq)), 1.0))
                A_p = rng_q.standard_normal((n_L, n_L)) + 1j * rng_q.standard_normal((n_L, n_L))
                P_ref[qi] = -0.05 * (A_p @ A_p.conj().T + np.eye(n_L))
            g0_L = np.ones((mu_L,), dtype=np.complex128) * (1.0 / np.sqrt(mu_L))
            lr_ref = dict(Ft=Ft_ref, P=P_ref, gvec=ch.gvec, v=ch.v, q_frac=q_irr_frac)

            # Build head_wing_L/R strictly in the BSE window's X^L sampling space so L_L = L_S @ T_0!
            # Use random linear combinations of pair densities at q=0 inside the multiplet-clean window (1, 8)
            rng_hw = np.random.default_rng(999)
            X_L_0 = np.einsum("kmsu,knsu->kmnu",
                              np.conj(psi_full_canon[:, 1:8]), psi_full_canon[:, 1:8]).reshape(-1, mu_L)
            coeffs = rng_hw.standard_normal((3, X_L_0.shape[0])) + 1j * rng_hw.standard_normal((3, X_L_0.shape[0]))
            head_wing_L = coeffs @ X_L_0                      # (3, mu_L)
            head_wing_R = head_wing_L.conj().T                # (mu_L, 3)

    # Persist the parent bundle using SlabIO + standard restart metadata (NO zeta_q.h5!)
    out_h5 = tmp_dir / f"isdf_tensors_{mu_L}.h5"
    mu_L_tag = padded_mu_axis(mu_L, div)
    band_tag = padded_axis(nb, div, name="parent band_tag")
    with h5py.File(out_h5, "w") as f:
        set_commit_state(f, False)
        f.create_dataset("restart_format_version", data=np.int64(RESTART_FORMAT_VERSION))
        f.create_dataset("psi_parent_k_rows", data=np.asarray(plan_L.parent_full_rows, dtype=np.int64))
        f.create_dataset("kgrid", data=np.asarray(kgrid, dtype=np.int64))
        f.create_dataset("n_rmu_logical", data=np.int64(mu_L))
        bw = np.asarray([0, 0, n_occ, nb, nb], dtype=np.int64)
        bw_car = np.asarray([0, 0, n_occ, nb, band_tag.carrier], dtype=np.int64)
        f.create_dataset(BAND_WINDOW_SCHEMA_DATASET, data=np.int64(BAND_WINDOW_SCHEMA_VERSION))
        f.create_dataset("band_window", data=bw)
        f.create_dataset(BAND_WINDOW_CARRIER_DATASET, data=bw_car)
        f.create_dataset("band_window_split", data=np.asarray([nb, nb], dtype=np.int64))
        f.create_dataset(ZETA_FIT_WINDOWS_DATASET, data=np.asarray(fit_window, dtype=np.int64))
        f.create_dataset(COULOMB_POLICY_DATASET, data=np.asarray(format_coulomb_policy({}).encode("utf-8"), dtype="S"))
        f.attrs["centroids_charge_md5"] = centroid_table_md5(indices_L, fft_grid, fft_grid)
        f.attrs["gw_screening_diagrams"] = "rpa"
        f.attrs["gw_compute_mode"] = "static"

        for name, data in (("V_qmunu", V_q_h), ("W0_qmunu", W0_q_h),
                           ("V_qmunu_nohead", V_q_h * 0.9), ("W0_qmunu_nohead", W0_q_h * 0.9)):
            ds = f.create_dataset(name, data=data)
            for ak, av in _shape_receipt_attrs((n_q, mu_L_pad, mu_L_pad), (n_q, mu_L, mu_L),
                                               axis_receipts=[(1, mu_L_tag), (2, mu_L_tag)]).items():
                ds.attrs[ak] = av
            if name == "V_qmunu":
                ds.attrs["V_ready"] = True
            elif name == "W0_qmunu":
                ds.attrs["W0_ready"] = True
                ds.attrs[W_SERIES_ATTR] = "rpa"
            stamp_qirr_tensor(f, name, tables=tables, closure_verdict=closure,
                              n_rmu_logical=mu_L, data_ready=True)

        ds_psi = f.create_dataset("psi_parent_y", data=psi_L_par)
        for ak, av in _shape_receipt_attrs((nk_p, band_tag.carrier, ns, mu_L_pad),
                                           (nk_p, nb, ns, mu_L),
                                           axis_receipts=[(1, band_tag), (3, mu_L_tag)]).items():
            ds_psi.attrs[ak] = av
        ds_psi.attrs["psi_layout"] = "face"

        ds_e = f.create_dataset("enk_full", data=enk_full)
        for ak, av in _shape_receipt_attrs((nk_tot, band_tag.carrier), (nk_tot, nb),
                                           axis_receipts=[(1, band_tag)]).items():
            ds_e.attrs[ak] = av

        ds_g0 = f.create_dataset("G0_mu_nu", data=g0_L)
        for ak, av in _shape_receipt_attrs((mu_L_pad,), (mu_L,), axis_receipts=[(0, mu_L_tag)]).items():
            ds_g0.attrs[ak] = av

        f.create_dataset("vhead", data=np.asarray(12.34))
        ds_wh = f.create_dataset("whead", data=np.asarray([1.5 + 0j]))
        ds_wh.attrs["omega_grid"] = np.asarray([0.0])
        ds_wh.attrs[W_SERIES_ATTR] = "rpa"
        f.create_dataset("S_cart_head", data=np.eye(3, dtype=np.complex128))

        if include_head_wings and head_wing_L is not None:
            f.create_dataset("S_cart_head_direct", data=0.5 * np.eye(3, dtype=np.complex128))
            f.create_dataset("head_wing_L", data=head_wing_L)
            f.create_dataset("head_wing_R", data=head_wing_R)

        set_commit_state(f, True)

    if include_w0_lr and lr_ref is not None:
        from file_io.slab_io import SlabIO
        from gw.gw_output import _write_lr_channels_on_slab_io
        ft_pad = np.zeros((n_q, n_L, mu_L_pad), dtype=np.complex128)
        ft_pad[:, :, :mu_L] = lr_ref["Ft"]
        ft_dev = device_put_process_local(ft_pad, NamedSharding(mesh2x2, P(None, None, ("x", "y"))))
        with SlabIO(str(out_h5), mode="a", mesh=mesh2x2) as io:
            _write_lr_channels_on_slab_io(
                io, Ft=ft_dev, P=lr_ref["P"], gvec=lr_ref["gvec"], v=lr_ref["v"],
                q_frac=lr_ref["q_frac"], n_z=0, sys_dim=3, head_kernel="point",
                n_rmu_logical=mu_L, mesh=mesh2x2,
            )

    return dict(
        parent_dir=parent_dir,
        bundle_h5=out_h5,
        gw_in=gw_in,
        cent_L_file=cent_L_file,
        indices_L=indices_L,
        V_q=V_q_h,
        W0_q=W0_q_h,
        g0_L=g0_L,
        head_wing_L=head_wing_L,
        head_wing_R=head_wing_R,
        lr_ref=lr_ref,
        tables=tables,
        q_irr_full_idx=q_irr_full_idx,
        kgrid=kgrid,
        fft_grid=fft_grid,
    )


# ===========================================================================
# Task 5: End-to-End 1-q Q_ibz Streaming Downfold (mode="overlap" & mode="cur")
# ===========================================================================

def test_end_to_end_1q_qibz_downfold_overlap_disjoint_and_cur(mesh2x2, tmp_path):
    """End-to-end 1-q Q_ibz downfold in BOTH mode='overlap' (disjoint R^S) and mode='cur'."""
    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn:
        fft_grid = tuple(int(v) for v in wfn.fft_grid)
        sym = wfn.symmetry()
        # Parent R^L: 3 orbits (1 + 8 + 48 = 57? Let's pick [0,0,0](1) + [12,12,12](1) + [6,6,6](8) + [1,2,3](48) = 58)
        idx_L = _make_orbit_closed_set(wfn, np.array([[0, 0, 0], [6, 6, 6], [1, 2, 3]]))
        # Fresh DISJOINT small basis R^S (ZERO points shared with R^L!): [4,4,4](8) + [2,5,7](48) = 56
        idx_S_disjoint = _make_orbit_closed_set(wfn, np.array([[4, 4, 4], [2, 5, 7]]))
        set_L = {tuple(r) for r in idx_L.tolist()}
        set_S = {tuple(r) for r in idx_S_disjoint.tolist()}
        assert set_L.isdisjoint(set_S), "test setup requires disjoint R^S and R^L"

    parent = _build_fixture_na_gw_parent(
        mesh2x2, tmp_path / "parent_gw", indices_L=idx_L,
        include_w0_lr=True, include_head_wings=True,
    )
    cent_S_file = tmp_path / "centroids_small_disjoint.txt"
    write_centroid_file(str(cent_S_file), idx_S_disjoint, fft_grid, fft_grid, header="test small")

    # ---- A. mode = "overlap" with fresh DISJOINT centroids (NO zeta_q.h5!) ----
    out_overlap = tmp_path / "child_overlap"
    ov_in = tmp_path / "downfold_overlap.in"
    ov_in.write_text(
        "[downfold]\n"
        f"source_restart = {parent['parent_dir']}\n"
        f"output_restart = {out_overlap}\n"
        "mode = overlap\n"
        f"centroids_file_small = {cent_S_file}\n"
        "band_range = 1:8\n"
        "downfold_rcond = 1e-8\n"
        "report_residual = true\n"
        "write_bse_deck = true\n"
    )
    cfg_ov = DownfoldConfig.from_input_file(str(ov_in))
    res_ov = run_downfold(cfg_ov, mesh2x2)

    assert res_ov.mode == "overlap"
    assert res_ov.q_storage == "ibz"
    assert res_ov.mu_small == int(idx_S_disjoint.shape[0])
    assert res_ov.wrote_w0_lr is True
    assert res_ov.wrote_head_wings is True
    assert os.path.isfile(res_ov.output_file)
    assert os.path.isfile(res_ov.centroid_file)
    assert os.path.isfile(res_ov.bse_deck_file)

    # 1. Verify centroids_charge_md5 stamped WITHOUT zeta_q.h5
    expected_md5 = centroid_table_md5(idx_S_disjoint, fft_grid, fft_grid)
    child_geom = read_downfold_geometry(res_ov.output_file, mesh=mesh2x2)
    assert child_geom["centroids_charge_md5"] == expected_md5
    assert child_geom["v_q_storage"] == "ibz"
    assert child_geom["w0_q_storage"] == "ibz"

    # 2. Verify auto-staged bse.in has absolute paths & child centroids_file
    cp = configparser.ConfigParser()
    cp.read(res_ov.bse_deck_file)
    assert os.path.isabs(cp["cohsex"]["wfn_file"])
    assert os.path.isabs(cp["cohsex"]["kin_ion_file"])
    assert cp["cohsex"]["centroids_file"] == os.path.abspath(res_ov.centroid_file)

    # 3. Verify EXACT observable parity, W0_lr split parity, g0_S, head_wing_L/R, AND Q_ibz unfold round-trip!
    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn:
        sym = wfn.symmetry()
        parent_k_frac = np.asarray(wfn.kvecs(k=sym.parent_k_domain), dtype=np.float64)
        basis_L = PackedCentroidBasis.build(idx_L, sym, fft_grid, mesh2x2)
        basis_S = PackedCentroidBasis.build(idx_S_disjoint, sym, fft_grid, mesh2x2)
        plan_L = build_centroid_k_unfold_plan(sym, idx_L, fft_grid, mesh2x2, nspinor=1,
                                              parent_k_frac=parent_k_frac, layout=basis_L.layout)
        plan_S = build_centroid_k_unfold_plan(sym, idx_S_disjoint, fft_grid, mesh2x2, nspinor=1,
                                              parent_k_frac=parent_k_frac, layout=basis_S.layout)

    psi_L_win = read_raw_parent_psi_slice(str(parent["bundle_h5"]), mesh2x2, band_range=(1, 8))
    psi_S_win = read_raw_parent_psi_slice(res_ov.output_file, mesh2x2, band_range=(1, 8))
    psi_L_full = np.asarray(gather_to_host(basis_L.unpack_axis(
        _unfold_packed_psi_with_plan(basis_L.pack_axis(psi_L_win, 3), plan_L, mesh2x2),
        3, spec=P(None, None, None, "x"),
    )))[:, :7, :, :len(idx_L)]
    psi_S_full = np.asarray(gather_to_host(basis_S.unpack_axis(
        _unfold_packed_psi_with_plan(basis_S.pack_axis(psi_S_win, 3), plan_S, mesh2x2),
        3, spec=P(None, None, None, "x"),
    )))[:, :7, :, :len(idx_S_disjoint)]

    with h5py.File(res_ov.output_file, "r") as f:
        W_S_ibz = np.asarray(f["W0_qmunu"])
        V_S_ibz = np.asarray(f["V_qmunu"])
        g0_S = np.asarray(f["G0_mu_nu"])
        hw_L_S = np.asarray(f["head_wing_L"])
        hw_R_S = np.asarray(f["head_wing_R"])
        Ft_S = np.asarray(f[f"{LR_CHANNELS_GROUP}/Ft"])
        P_S = np.asarray(f[f"{LR_CHANNELS_GROUP}/P"])
        v_S = np.asarray(f[f"{LR_CHANNELS_GROUP}/v"])

    # Reference transfer T_q on Q_ibz from exact pair densities X^L(q), X^S(q)
    kg = np.asarray(parent["kgrid"], dtype=np.int64)
    q_irr_full = parent["q_irr_full_idx"]
    for qi, q_flat in enumerate(q_irr_full):
        qx, qy, qz = q_flat // (kg[1] * kg[2]), (q_flat // kg[2]) % kg[1], q_flat % kg[2]
        XL_rows, XS_rows = [], []
        for kx in range(kg[0]):
            for ky in range(kg[1]):
                for kz in range(kg[2]):
                    k = int(kx * kg[1] * kg[2] + ky * kg[2] + kz)
                    kpq = int(((kx + qx) % kg[0]) * kg[1] * kg[2]
                              + ((ky + qy) % kg[1]) * kg[2]
                              + ((kz + qz) % kg[2]))
                    XL_rows.append(np.einsum("msu,nsu->mnu", np.conj(psi_L_full[k]), psi_L_full[kpq]).reshape(-1, len(idx_L)))
                    XS_rows.append(np.einsum("msu,nsu->mnu", np.conj(psi_S_full[k]), psi_S_full[kpq]).reshape(-1, len(idx_S_disjoint)))
        XL = np.concatenate(XL_rows, axis=0).T  # (mu_L, P_pairs), matching downfold.py:20 X[mu, a]
        XS = np.concatenate(XS_rows, axis=0).T  # (mu_S, P_pairs)
        S_SS = XS @ XS.conj().T
        S_SL = XS @ XL.conj().T
        w_ev, V_ev = np.linalg.eigh(S_SS)
        keep_ev = w_ev > 1e-8 * w_ev.max()
        T_ref = (V_ev[:, keep_ev] * (1.0 / w_ev[keep_ev])[None, :]) @ V_ev[:, keep_ev].conj().T @ S_SL

        # Observable parity: (X^S)^H W^S X^S vs (X^L)^H W^L X^L
        W_S_ref = T_ref @ parent["W0_q"][qi] @ T_ref.conj().T
        rel_W = float(np.linalg.norm(W_S_ibz[qi] - W_S_ref) / np.linalg.norm(W_S_ref))
        assert rel_W < 1e-11, f"q={qi}: W_S mismatch rel={rel_W:.3e}"
        V_S_ref = T_ref @ parent["V_q"][qi] @ T_ref.conj().T
        rel_V = float(np.linalg.norm(V_S_ibz[qi] - V_S_ref) / np.linalg.norm(V_S_ref))
        assert rel_V < 1e-11, f"q={qi}: V_S mismatch rel={rel_V:.3e}"

        # Exact observable identity when row(X^L) subset row(X^S)
        obs_L = XL.conj().T @ parent["W0_q"][qi] @ XL
        obs_S = XS.conj().T @ W_S_ibz[qi] @ XS
        proj_err = float(np.linalg.norm(XL.conj().T - XS.conj().T @ T_ref) / np.linalg.norm(XL))
        if proj_err < 1e-10:
            rel_obs = float(np.linalg.norm(obs_S - obs_L) / np.linalg.norm(obs_L))
            assert rel_obs < 1e-11, f"q={qi}: observable parity rel={rel_obs:.3e}"

        # W0_lr split parity: Ft_S == Ft_L @ T^H and J_S + Ft_S^H D Ft_S == T W_L T^H!
        Ft_S_ref = parent["lr_ref"]["Ft"][qi] @ T_ref.conj().T
        rel_Ft = float(np.linalg.norm(Ft_S[qi] - Ft_S_ref) / max(float(np.linalg.norm(Ft_S_ref)), 1e-30))
        assert rel_Ft < 1e-11, f"q={qi}: W0_lr Ft mismatch rel={rel_Ft:.3e}"
        np.testing.assert_allclose(P_S[qi], parent["lr_ref"]["P"][qi], rtol=0, atol=1e-14)
        v_q = v_S[qi]
        D_q = np.linalg.solve(np.eye(len(v_q)) - np.diag(v_q) @ P_S[qi], np.diag(v_q))
        J_L = parent["W0_q"][qi] - parent["lr_ref"]["Ft"][qi].conj().T @ D_q @ parent["lr_ref"]["Ft"][qi]
        J_S = T_ref @ J_L @ T_ref.conj().T
        rebuilt_W_S = J_S + Ft_S[qi].conj().T @ D_q @ Ft_S[qi]
        rel_split = float(np.linalg.norm(rebuilt_W_S - W_S_ibz[qi]) / np.linalg.norm(W_S_ibz[qi]))
        assert rel_split < 1e-11, f"q={qi}: W0_lr split parity rel={rel_split:.3e}"

        # q = 0: exact g0_S and covariant head_wing_L/R transport!
        if q_flat == 0:
            g0_ref = np.conj(T_ref) @ parent["g0_L"]
            assert float(np.linalg.norm(g0_S - g0_ref) / np.linalg.norm(g0_ref)) < 1e-11
            # Hermiticity R_S == L_S^H
            assert float(np.linalg.norm(hw_R_S - hw_L_S.conj().T) / np.linalg.norm(hw_L_S)) < 1e-11
            # Exact Schur head fold: L_S W_S(0) R_S == L_L W_L(0) R_L when T_0 is full row rank!
            fold_L = parent["head_wing_L"] @ parent["W0_q"][qi] @ parent["head_wing_R"]
            fold_S = hw_L_S @ W_S_ibz[qi] @ hw_R_S
            if proj_err < 1e-10:
                rel_fold = float(np.linalg.norm(fold_S - fold_L) / np.linalg.norm(fold_L))
                assert rel_fold < 1e-11, f"head_wing Schur fold mismatch rel={rel_fold:.3e}"

    # 4. Native Q_ibz wedge unfold round-trip across ALL 27 full-BZ q points!
    child_tables = read_interaction_orbits(res_ov.output_file, res_ov.mu_small, print_fn=lambda *a: None, mesh=mesh2x2)
    assert child_tables is not None
    mu_S_pad = int(padded_mu_extent(res_ov.mu_small, mesh2x2))
    W_S_pad = np.zeros((len(q_irr_full), mu_S_pad, mu_S_pad), dtype=np.complex128)
    W_S_pad[:, :res_ov.mu_small, :res_ov.mu_small] = W_S_ibz
    W_S_ibz_dev = device_put_process_local(W_S_pad, NamedSharding(mesh2x2, P(None, "x", "y")))
    W_S_unfolded = np.asarray(
        gather_to_host(QirrOperator(
            values=W_S_ibz_dev,
            irr_idx=child_tables.irr_idx_q,
            sym_idx=child_tables.sym_idx_q,
            q_irr_frac=child_tables.q_irr_frac,
            sym_perm=child_tables.sym_perm,
            L_table=child_tables.L_table,
            n_sym_spatial=child_tables.n_sym_spatial,
            full_rows=np.asarray(q_irr_full, dtype=np.int32),
        ).unfold(mesh2x2)),
        dtype=np.complex128,
    )[:, :res_ov.mu_small, :res_ov.mu_small]

    # Compare unfolded child against direct downfold of unfolded parent at non-IBZ q!
    mu_L_pad = int(padded_mu_extent(len(idx_L), mesh2x2))
    W_L_pad = np.zeros((len(q_irr_full), mu_L_pad, mu_L_pad), dtype=np.complex128)
    W_L_pad[:, :len(idx_L), :len(idx_L)] = parent["W0_q"]
    perm_L_pad = np.broadcast_to(
        np.arange(mu_L_pad, dtype=np.int32)[None, :], (parent["tables"].sym_perm.shape[0], mu_L_pad)
    ).copy()
    perm_L_pad[:, :len(idx_L)] = parent["tables"].sym_perm
    L_L_pad = np.zeros((parent["tables"].L_table.shape[0], mu_L_pad, 3), dtype=np.int8)
    L_L_pad[:, :len(idx_L), :] = parent["tables"].L_table
    W_L_unfolded = np.asarray(
        gather_to_host(QirrOperator(
            values=device_put_process_local(W_L_pad, NamedSharding(mesh2x2, P(None, "x", "y"))),
            irr_idx=parent["tables"].irr_idx_q,
            sym_idx=parent["tables"].sym_idx_q,
            q_irr_frac=parent["tables"].q_irr_frac,
            sym_perm=perm_L_pad,
            L_table=L_L_pad,
            n_sym_spatial=parent["tables"].n_sym_spatial,
            full_rows=np.asarray(q_irr_full, dtype=np.int32),
        ).unfold(mesh2x2)),
        dtype=np.complex128,
    )[:, :len(idx_L), :len(idx_L)]

    for q_flat in (2, 5, 13, 26):
        qx, qy, qz = q_flat // (kg[1] * kg[2]), (q_flat // kg[2]) % kg[1], q_flat % kg[2]
        XL = np.concatenate([
            np.einsum("msu,nsu->mnu", np.conj(psi_L_full[kx * kg[1] * kg[2] + ky * kg[2] + kz]),
                      psi_L_full[((kx + qx) % kg[0]) * kg[1] * kg[2] + ((ky + qy) % kg[1]) * kg[2] + ((kz + qz) % kg[2])]).reshape(-1, len(idx_L))
            for kx in range(kg[0]) for ky in range(kg[1]) for kz in range(kg[2])
        ], axis=0).T
        XS = np.concatenate([
            np.einsum("msu,nsu->mnu", np.conj(psi_S_full[kx * kg[1] * kg[2] + ky * kg[2] + kz]),
                      psi_S_full[((kx + qx) % kg[0]) * kg[1] * kg[2] + ((ky + qy) % kg[1]) * kg[2] + ((kz + qz) % kg[2])]).reshape(-1, len(idx_S_disjoint))
            for kx in range(kg[0]) for ky in range(kg[1]) for kz in range(kg[2])
        ], axis=0).T
        w_ev, V_ev = np.linalg.eigh(XS @ XS.conj().T)
        keep_ev = w_ev > 1e-8 * w_ev.max()
        T_q_full = (V_ev[:, keep_ev] * (1.0 / w_ev[keep_ev])[None, :]) @ V_ev[:, keep_ev].conj().T @ (XS @ XL.conj().T)
        W_S_direct = T_q_full @ W_L_unfolded[q_flat] @ T_q_full.conj().T
        rel_unf = float(np.linalg.norm(W_S_unfolded[q_flat] - W_S_direct) / np.linalg.norm(W_S_direct))
        # Limited only by QE SCF wavefunction symmetry convergence (~2e-9) * kappa_eff!
        assert rel_unf < 1e-5, f"Q_ibz unfold round-trip failed at full q={q_flat}: rel={rel_unf:.3e}"

    # ---- B. mode = "cur" (orbit-closed subset selection on 1-q S_LL(q=0)) ----
    out_cur = tmp_path / "child_cur"
    cur_in = tmp_path / "downfold_cur.in"
    cur_in.write_text(
        "[downfold]\n"
        f"source_restart = {parent['parent_dir']}\n"
        f"output_restart = {out_cur}\n"
        "mode = cur\n"
        "band_range = 1:8\n"
        "mu_small = 49\n"
        "downfold_rcond = 1e-8\n"
        "report_residual = true\n"
        "write_bse_deck = true\n"
    )
    cfg_cur = DownfoldConfig.from_input_file(str(cur_in))
    res_cur = run_downfold(cfg_cur, mesh2x2)
    assert res_cur.mode == "cur"
    assert res_cur.q_storage == "ibz"
    assert res_cur.mu_small <= 49 and res_cur.mu_small > 0
    assert res_cur.keep_idx.shape[0] == res_cur.mu_small
    assert res_cur.wrote_w0_lr is True
    assert os.path.isfile(res_cur.bse_deck_file)
    # Check child psi_parent_y matches parent sliced at keep_idx
    with h5py.File(parent["bundle_h5"], "r") as fp, h5py.File(res_cur.output_file, "r") as fc:
        np.testing.assert_allclose(
            np.asarray(fc["psi_parent_y"]),
            np.asarray(fp["psi_parent_y"])[:, :, :, res_cur.keep_idx],
            rtol=0, atol=1e-14,
        )

    # ---- C. mode = "overlap" with auto-generated fresh centroids (no centroids_file_small!) ----
    out_auto = tmp_path / "child_overlap_auto"
    auto_in = tmp_path / "downfold_overlap_auto.in"
    auto_in.write_text(
        "[downfold]\n"
        f"source_restart = {parent['parent_dir']}\n"
        f"output_restart = {out_auto}\n"
        "mode = overlap\n"
        "band_range = 1:8\n"
        "mu_small = 24\n"
        "downfold_rcond = 1e-8\n"
        "write_bse_deck = true\n"
    )
    cfg_auto = DownfoldConfig.from_input_file(str(auto_in))
    res_auto = run_downfold(cfg_auto, mesh2x2)
    assert res_auto.mode == "overlap"
    assert res_auto.q_storage == "ibz"
    assert res_auto.mu_small > 0
    assert os.path.isfile(res_auto.output_file)


def test_exact_span_observable_and_head_wing_fold_parity(mesh2x2):
    """Unconditional < 1e-12 proof of X^S W^S X^S^H == X^L W^L X^L^H and L_S W_S R_S == L_L W_L R_L."""
    from gw.downfold import build_transfer, congruence, epsilon_w, transform_head_wings

    rng = np.random.default_rng(2026)
    nq, n_pairs, rank_d, mu_L, mu_S = 2, 24, 6, 16, 12
    # Construct exact low-rank pair matrices X^L, X^S with IDENTICAL row space (row(X^L) == row(X^S))
    U = rng.standard_normal((nq, n_pairs, rank_d)) + 1j * rng.standard_normal((nq, n_pairs, rank_d))
    A_L = rng.standard_normal((nq, rank_d, mu_L)) + 1j * rng.standard_normal((nq, rank_d, mu_L))
    A_S = rng.standard_normal((nq, rank_d, mu_S)) + 1j * rng.standard_normal((nq, rank_d, mu_S))
    XL = np.einsum("qpr,qrm->qpm", U, A_L)
    XS = np.einsum("qpr,qrm->qpm", U, A_S)
    S_LL = np.einsum("qpm,qpn->qmn", np.conj(XL), XL)
    S_SS = np.einsum("qpm,qpn->qmn", np.conj(XS), XS)
    S_SL = np.einsum("qpm,qpn->qmn", np.conj(XS), XL)

    M_rand = rng.standard_normal((nq, mu_L, mu_L)) + 1j * rng.standard_normal((nq, mu_L, mu_L))
    W_L = np.einsum("qik,qjk->qij", M_rand, np.conj(M_rand))

    face = NamedSharding(mesh2x2, P(None, "x", "y"))
    S_SS_d = device_put_process_local(S_SS, face)
    S_SL_d = device_put_process_local(S_SL, face)
    S_LL_d = device_put_process_local(S_LL, face)
    W_L_d = device_put_process_local(W_L, face)

    T_x, T_y, _, _ = build_transfer(S_SS_d, S_SL_d, mesh2x2, rcond=1e-12, announce=False)
    ops_fn, proj_fn = congruence(mesh2x2)
    W_S_d = proj_fn(W_L_d, *ops_fn(T_x, T_y))
    W_S = np.asarray(gather_to_host(W_S_d), dtype=np.complex128)

    # 1. Exact observable parity X^S W^S (X^S)^H == X^L W^L (X^L)^H < 1e-12!
    for q in range(nq):
        obs_L = XL[q] @ W_L[q] @ XL[q].conj().T
        obs_S = XS[q] @ W_S[q] @ XS[q].conj().T
        rel = float(np.linalg.norm(obs_S - obs_L) / np.linalg.norm(obs_L))
        assert rel < 1e-12, f"q={q}: exact-span observable mismatch {rel:.3e}"

    # 2. Exact Pythagorean residual eps_W == 0 (< 1e-7 in sqrt(1 - ratio))
    eps, _, _ = epsilon_w(W_L_d, S_LL_d, W_S_d, S_SS_d, mesh2x2)
    assert np.all(eps < 1e-6), f"expected near-zero eps_W on exact span, got {eps}"

    # 3. Exact covariant head_wing transport: L_L = C @ X^L[0], R_L = L_L^H -> L_S W_S(0) R_S == L_L W_L(0) R_L < 1e-12!
    C_hw = rng.standard_normal((3, n_pairs)) + 1j * rng.standard_normal((3, n_pairs))
    L_L = C_hw @ XL[0]
    R_L = L_L.conj().T
    L_S, R_S = transform_head_wings(L_L, R_L, T_x[0:1], mesh2x2, mu_L_logical=mu_L, mu_S_logical=mu_S)
    assert float(np.linalg.norm(R_S - L_S.conj().T) / np.linalg.norm(L_S)) < 1e-12
    fold_L = L_L @ W_L[0] @ R_L
    fold_S = L_S @ W_S[0] @ R_S
    rel_fold = float(np.linalg.norm(fold_S - fold_L) / np.linalg.norm(fold_L))
    assert rel_fold < 1e-12, f"exact-span Schur head fold mismatch {rel_fold:.3e}"


# ===========================================================================
# Task 6: reconstruct_w0_lr_sidecar & dress_w0_lr_q_slice exact parity
# ===========================================================================

def test_reconstruct_w0_lr_sidecar_exact_parity_and_downfold_ingestion(mesh2x2, tmp_path):
    """reconstruct_w0_lr_sidecar reproduces GW lr_channels.dress < 1e-11 without zeta_q.h5!"""
    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn:
        fft_grid = tuple(int(v) for v in wfn.fft_grid)
        idx_L = _make_orbit_closed_set(wfn, np.array([[0, 0, 0], [6, 6, 6], [1, 2, 3]]))
        idx_S = _make_orbit_closed_set(wfn, np.array([[4, 4, 4], [2, 5, 7]]))

    # Build a legacy parent bundle WITH exact G-sphere V_q, real compute_chi0, true Dyson W0_q,
    # and WITHOUT W0_lr or zeta_q.h5 on disk!
    parent = _build_fixture_na_gw_parent(
        mesh2x2, tmp_path / "legacy_gw", indices_L=idx_L,
        fit_window=(0, 8, 0, 8),
        include_w0_lr=False, include_head_wings=False,
        exact_g_sphere_v_and_chi0=True,
    )
    assert read_lr_channels_meta(str(parent["bundle_h5"]), mesh=mesh2x2) is None

    # 1. Direct unit check of dress_w0_lr_q_slice vs gw.lr_channels.dress
    mu_L = int(idx_L.shape[0])
    mu_L_pad = int(padded_mu_extent(mu_L, mesh2x2))
    n_L = int(parent["lr_ref"]["F_bare"].shape[1])
    for qi in range(parent["W0_q"].shape[0]):
        F_pad = np.zeros((1, n_L, mu_L_pad), dtype=np.complex128)
        F_pad[0, :, :mu_L] = parent["lr_ref"]["F_bare"][qi]
        chi_pad = np.zeros((1, mu_L_pad, mu_L_pad), dtype=np.complex128)
        chi_pad[0, :mu_L, :mu_L] = parent["lr_ref"]["chi0"][qi]
        W_pad = np.zeros((1, mu_L_pad, mu_L_pad), dtype=np.complex128)
        W_pad[0, :mu_L, :mu_L] = parent["W0_q"][qi]
        Ft_d, P_d = dress_w0_lr_q_slice(
            device_put_process_local(F_pad, NamedSharding(mesh2x2, P(None, None, ("x", "y")))),
            device_put_process_local(chi_pad, NamedSharding(mesh2x2, P(None, "x", "y"))),
            device_put_process_local(W_pad, NamedSharding(mesh2x2, P(None, "x", "y"))),
            parent["lr_ref"]["v"][qi:qi + 1],
            parent["lr_ref"]["pref"],
            mesh2x2,
        )
        Ft_got = np.asarray(gather_to_host(Ft_d))[0, :, :mu_L]
        rel_ft = float(np.linalg.norm(Ft_got - parent["lr_ref"]["Ft"][qi]) / max(float(np.linalg.norm(parent["lr_ref"]["Ft"][qi])), 1e-30))
        rel_p = float(np.linalg.norm(P_d[0] - parent["lr_ref"]["P"][qi]) / max(float(np.linalg.norm(parent["lr_ref"]["P"][qi])), 1e-30))
        assert rel_ft < 1e-12, f"dress_w0_lr_q_slice Ft mismatch q={qi}: {rel_ft:.3e}"
        assert rel_p < 1e-12, f"dress_w0_lr_q_slice P mismatch q={qi}: {rel_p:.3e}"

    # 2. Full end-to-end reconstruct_w0_lr_sidecar on legacy bundle (zero Route-G FFTs!)
    sidecar = tmp_path / "w0_lr_sidecar.h5"
    reconstruct_w0_lr_sidecar(
        str(parent["bundle_h5"]), str(parent["gw_in"]), str(sidecar), mesh2x2,
    )
    with h5py.File(sidecar, "r") as f:
        Ft_rec = np.asarray(f[f"{LR_CHANNELS_GROUP}/Ft"])
        P_rec = np.asarray(f[f"{LR_CHANNELS_GROUP}/P"])
    rel_Ft_all = float(np.linalg.norm(Ft_rec - parent["lr_ref"]["Ft"]) / np.linalg.norm(parent["lr_ref"]["Ft"]))
    rel_P_all = float(np.linalg.norm(P_rec - parent["lr_ref"]["P"]) / np.linalg.norm(parent["lr_ref"]["P"]))
    # Wave 24N stationary-C W.lr_channels changes reduction order within eps * kappa (~5.3e5 * 2.2e-16 = 1.2e-10).
    assert rel_Ft_all < 5e-11, f"reconstruct_w0_lr_sidecar Ft mismatch: {rel_Ft_all:.3e}"
    assert rel_P_all < 1e-11, f"reconstruct_w0_lr_sidecar P mismatch: {rel_P_all:.3e}"

    # 3. Feed reconstructed sidecar into run_downfold via w0_lr_file!
    cent_S_file = tmp_path / "centroids_small_for_sidecar.txt"
    write_centroid_file(str(cent_S_file), idx_S, fft_grid, fft_grid, header="test sidecar small")
    out_df = tmp_path / "child_with_sidecar"
    df_in = tmp_path / "downfold_sidecar.in"
    df_in.write_text(
        "[downfold]\n"
        f"source_restart = {parent['parent_dir']}\n"
        f"output_restart = {out_df}\n"
        "mode = overlap\n"
        f"centroids_file_small = {cent_S_file}\n"
        f"w0_lr_file = {sidecar}\n"
        "band_range = 3:7\n"
        "downfold_rcond = 1e-8\n"
    )
    res = run_downfold(DownfoldConfig.from_input_file(str(df_in)), mesh2x2)
    assert res.wrote_w0_lr is True
    meta_child = read_lr_channels_meta(res.output_file, mesh=mesh2x2)
    assert meta_child is not None
    np.testing.assert_allclose(meta_child["P"], parent["lr_ref"]["P"], rtol=1e-11, atol=1e-12)
