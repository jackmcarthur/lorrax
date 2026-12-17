"""CPU unit tests for v1.0.1 QSGW rotated-orbital downfold, accuracy-sized CUR, and metal fixes.

Covers:
1. Rotated-orbital ``mode = "overlap"`` on QSGW parents (Case A: matched ``WFN_qp.h5``,
   Case B: QP-rotated parent + sibling ``sigma_mnk.h5`` ``/qp_rotations``, Case C: DFT
   parent + explicit ``qp_rotations_file = sigma_mnk.h5``) proving sub-meV observable
   parity on a nontrivial band-mixing unitary ``U_mnk`` (and large error without rotation).
2. Accuracy-sized ``mode = "cur"`` with ``mu_small = "auto"`` (eliminating ``AUTO_HAZARD``):
   exact cancellation-free observable residual vs dense NumPy reference even under a huge
   ``q = 0`` head, automatic orbit-closed sizing to ``<= downfold_tolerance_mev``, and
   fail-closed ``GATE downfold_cur_auto_accuracy_unmet`` when unattainable.
3. Metal completeness fixes: ``Meta.from_system`` occupation-support fields,
   ``head_correction.build_S_cart_omega`` fallback guard on stubs with fractional ``occs``,
   and ``ppm_sigma.assert_gapped_occupations_for_ppm`` catching Gamma-only, non-crossing
   smeared, and Methfessel-Paxton negative/over-one occupations.
"""
from __future__ import annotations

import runtime  # noqa: F401  (must precede numpy/jax/h5py)

import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import h5py
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.collectives import device_put_process_local, gather_to_host
from common.parallel_transport import WFN_FINGERPRINT_SCHEME, wfn_fingerprint
from common.units import RYD_TO_EV
from file_io.commit_state import set_commit_state
from file_io.qp_wfn import (
    QP_STATE_SOURCE_DATASET,
    QP_STATE_SOURCE_SCHEMA,
    QP_WFN_ATTR,
    QP_WFN_SCHEME,
    encode_qp_state_source_provenance,
    write_qp_rotations_h5,
)
from file_io.restart_bundle import read_downfold_provenance
from gw.centroid_k_unfold import build_centroid_k_unfold_plan
from gw.downfold import measure_subset_observable_error
from gw.downfold_config import DownfoldConfig
from gw.downfold_report import peek_downfold_memory_inputs
from gw.downfold_run import run_downfold
from runtime.padding import padded_mu_extent
from wfn_loader import WfnLoader

from tests.unit.test_unit_w23_downfold_engine import (
    _build_fixture_na_gw_parent,
    _make_orbit_closed_set,
    _sample_parent_psi_exact,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FIXTURE_NA = _REPO_ROOT / "tests" / "hsuite" / "fixture_na"
_FIXTURE_SOC = _REPO_ROOT / "tests" / "hsuite" / "fixture"
_RY_TO_MEV = float(RYD_TO_EV) * 1.0e3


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
        pytest.skip(
            f"requires 4 JAX devices (got {len(devs)}; set XLA_FLAGS=--xla_force_host_platform_device_count=4)"
        )
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _make_covariant_qsgw_unitary(
    psi_L_par: np.ndarray,
    enk_ibz: np.ndarray,
    sym,
    sym_perm: np.ndarray,
    b0: int,
    b1: int,
    *,
    seed: int = 12345,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build an exact space-group-covariant QSGW unitary ``U_mnk`` and eigenvalues ``E_qp``.

    Constructs ``H_QP(k) = diag(E_dft) + V_sym(k)`` where ``V_sym`` is built from an
    orbit-constant (hence exactly crystal-symmetry-invariant) real potential on ``R^L``.
    Its eigenvectors strongly mix bands of the same little-group irrep across ``[b0, b1)``
    while preserving exact ``Q_ibz`` covariance of the rotated pair-density Grams.
    """
    from gw.downfold import centroid_orbit_id

    orb_id = centroid_orbit_id(sym_perm)
    n_orb = int(orb_id.max()) + 1
    rng = np.random.default_rng(seed)
    orb_w = rng.uniform(-15.0, 15.0, size=n_orb)
    w_mu = orb_w[orb_id]
    nk_red = int(psi_L_par.shape[0])
    nb_rot = b1 - b0
    u_ibz = np.empty((nk_red, nb_rot, nb_rot), dtype=np.complex128)
    e_ibz = np.empty((nk_red, nb_rot), dtype=np.float64)
    for ir in range(nk_red):
        p = psi_L_par[ir, b0:b1, 0, :]  # (nb_rot, mu)
        v_k = (p.conj() * w_mu[None, :]) @ p.T
        h_k = np.diag(enk_ibz[ir, b0:b1]) + 0.5 * (v_k + v_k.conj().T)
        ev, vec = np.linalg.eigh(h_k)
        e_ibz[ir] = ev
        u_ibz[ir] = vec
        assert np.max(np.abs(vec.conj().T @ vec - np.eye(nb_rot))) < 1.0e-13

    irr_idx = np.asarray(sym.irr_idx_k, dtype=np.int64)
    sym_idx = np.asarray(sym.sym_idx_k, dtype=np.int64)
    n_sp = int(sym.sym_matrices.shape[0])
    nk_tot = int(sym.nk_tot)
    u_full = np.empty((nk_tot, nb_rot, nb_rot), dtype=np.complex128)
    e_full = np.empty((nk_tot, nb_rot), dtype=np.float64)
    for kf in range(nk_tot):
        ir = int(irr_idx[kf])
        u_full[kf] = np.conj(u_ibz[ir]) if int(sym_idx[kf]) >= n_sp else u_ibz[ir]
        e_full[kf] = e_ibz[ir]
    assert float(np.max(np.abs(u_ibz - np.eye(nb_rot)[None, :, :]))) > 0.5
    return u_full, u_ibz, e_full


def _unfold_parent_psi_host(
    psi_par: np.ndarray,
    sym,
    indices: np.ndarray,
    lattice: tuple[int, int, int],
    wfn,
    mesh_xy,
) -> np.ndarray:
    """Exact unfold of ``psi_par (nk_p, nb, ns, mu)`` to ``(nk_tot, nb, ns, mu)`` via ``plan``."""
    from common.centroid_basis import PackedCentroidBasis
    from gw.downfold_run import _unfold_packed_psi_with_plan
    from runtime.padding import mesh_divisor, padded_axis

    par_k = np.asarray(wfn.kvecs(k=sym.parent_k_domain), dtype=np.float64)
    nk_p, nb, ns, mu = psi_par.shape
    basis = PackedCentroidBasis.build(indices, sym, lattice, mesh_xy)
    plan = build_centroid_k_unfold_plan(
        sym, indices, lattice, mesh_xy, nspinor=ns, parent_k_frac=par_k, layout=basis.layout
    )
    div = int(mesh_divisor(mesh_xy))
    nb_pad = int(padded_axis(nb, div, name="test.unfold_nb").carrier)
    mu_pad = int(padded_mu_extent(mu, mesh_xy))
    psi_pad = np.zeros((nk_p, nb_pad, ns, mu_pad), dtype=np.complex128)
    psi_pad[:, :nb, :, :mu] = psi_par
    psi_dev = device_put_process_local(psi_pad, NamedSharding(mesh_xy, P(None, "x", None, "y")))
    psi_p = basis.pack_axis(psi_dev, 3)
    full_p = _unfold_packed_psi_with_plan(psi_p, plan, mesh_xy)
    full_c = basis.unpack_axis(full_p, 3, spec=P(None, None, None, "x"))
    out = np.asarray(gather_to_host(full_c), dtype=np.complex128)[:, :nb, :, :mu]
    for arr in (full_c, full_p, psi_p, psi_dev):
        if isinstance(arr, jax.Array) and not arr.is_deleted():
            arr.delete()
    return out


def _unfold_full_q_host(h5_path: Path | str, name: str, mu: int, mesh_xy) -> np.ndarray:
    """Unfold an IBZ ISDF operator ``(n_q_ibz, mu, mu)`` to full BZ ``(nk_tot, mu, mu)``."""
    from file_io.restart_bundle import read_interaction_orbits

    tbl = read_interaction_orbits(str(h5_path), mu, lambda *a, **k: None, mesh=mesh_xy)
    with h5py.File(h5_path, "r") as fh:
        ibz = np.asarray(fh[name], dtype=np.complex128)[:, :mu, :mu]
    nk = len(tbl.irr_idx_q)
    out = np.empty((nk, mu, mu), dtype=np.complex128)
    for q in range(nk):
        ir = int(tbl.irr_idx_q[q])
        s = int(tbl.sym_idx_q[q])
        p = tbl.sym_perm[s, :mu]
        ph = np.exp(2j * np.pi * (tbl.L_table[s, :mu] @ tbl.q_irr_frac[ir]))
        mat = ibz[ir][np.ix_(p, p)] * (ph[:, None] * np.conj(ph[None, :]))
        out[q] = np.conj(mat) if s >= int(tbl.n_sym_spatial) else mat
    return out


def _bse_tda_eigs_1v1c(
    enk_ry: np.ndarray,
    psi_full: np.ndarray,
    V_full: np.ndarray,
    W0_full: np.ndarray,
    *,
    v_idx: int,
    c_idx: int,
    kgrid: tuple[int, int, int],
) -> np.ndarray:
    """Exact Tamm-Dancoff BSE eigenvalues (Ry) for a 1v x 1c window across the full BZ."""
    kg = np.asarray(kgrid, dtype=np.int64)
    nk = int(np.prod(kg))
    H = np.diag(enk_ry[:, c_idx] - enk_ry[:, v_idx]).astype(np.complex128)
    rho_vc = np.conj(psi_full[:, v_idx, 0, :]) * psi_full[:, c_idx, 0, :]  # (nk, mu)
    K_x = (2.0 / nk) * (rho_vc.conj() @ V_full[0] @ rho_vc.T)
    K_d = np.zeros((nk, nk), dtype=np.complex128)
    for k in range(nk):
        kx, ky, kz = k // (kg[1] * kg[2]), (k // kg[2]) % kg[1], k % kg[2]
        for kp in range(nk):
            kpx, kpy, kpz = kp // (kg[1] * kg[2]), (kp // kg[2]) % kg[1], kp % kg[2]
            q = (
                ((kpx - kx) % kg[0]) * (kg[1] * kg[2])
                + ((kpy - ky) % kg[1]) * kg[2]
                + ((kpz - kz) % kg[2])
            )
            rc = np.conj(psi_full[k, c_idx, 0, :]) * psi_full[kp, c_idx, 0, :]
            rv = np.conj(psi_full[k, v_idx, 0, :]) * psi_full[kp, v_idx, 0, :]
            K_d[k, kp] = -(1.0 / nk) * (rc.conj() @ W0_full[q] @ rv)
    H = 0.5 * ((H + K_x + K_d) + (H + K_x + K_d).conj().T)
    return np.linalg.eigvalsh(H)


# ===========================================================================
# 1. QSGW rotated-orbital mode="overlap" (Cases A, B, C) -> sub-meV parity
# ===========================================================================


def test_qsgw_rotated_overlap_downfold_sub_mev_parity_cases_a_b_c(mesh2x2, tmp_path):
    """Rotated-orbital ``mode='overlap'`` achieves sub-meV BSE parity across all 3 QSGW cases."""
    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn_raw:
        fft_grid = tuple(int(v) for v in wfn_raw.fft_grid)
        # Orbit-closed parent basis R^L (105 points) covering core + interstitials
        idx_L = _make_orbit_closed_set(
            wfn_raw,
            np.array([[0, 0, 0], [6, 6, 6], [3, 0, 0], [4, 4, 4], [1, 2, 3], [2, 5, 7]]),
        )

    # Build authentic DFT-orbital parent bundle with REAL plane-wave Coulomb V_q & RPA Dyson W0_q
    parent = _build_fixture_na_gw_parent(
        mesh2x2,
        tmp_path / "parent_qsgw_dft",
        indices_L=idx_L,
        fit_window=(0, 10, 0, 10),
        include_w0_lr=False,
        include_head_wings=False,
        exact_g_sphere_v_and_chi0=True,
    )
    b_rot_lo, b_rot_hi = 0, 10
    win = (4, 6)  # 1v x 1c BSE window strictly inside [0, 10) (strongly mixed by U_mnk)

    with WfnLoader(parent["wfn_path"]) as wfn:
        sym = wfn.symmetry()
        kgrid = tuple(int(v) for v in wfn.kgrid)
        k_full_crys = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
        k_red_crys = np.asarray(wfn.kpoints, dtype=np.float64)
        kirr_to_kfull = np.asarray(sym.kirr_fullids, dtype=np.int32)
        enk_ibz = np.asarray(wfn.energies[0], dtype=np.float64)
        psi_L_dft_par = _sample_parent_psi_exact(wfn, sym, idx_L, fft_grid, (0, int(wfn.nbands)))
        u_full, u_ibz, e_qp_ry = _make_covariant_qsgw_unitary(
            psi_L_dft_par, enk_ibz, sym, parent["tables"].sym_perm, b_rot_lo, b_rot_hi
        )

        sigma_h5 = parent["parent_dir"] / "sigma_mnk.h5"
        write_qp_rotations_h5(
            str(sigma_h5),
            U_mnk=u_full,
            E_qp_nk=0.5 * e_qp_ry,
            band_start=b_rot_lo,
            band_stop=b_rot_hi,
            kpoints_crys=k_full_crys,
            nkx=kgrid[0],
            nky=kgrid[1],
            nkz=kgrid[2],
            kpoints_reduced=k_red_crys,
            kirr_to_kfull=kirr_to_kfull,
            source_wfn=wfn,
            group="qp_rotations",
        )
        wfn_fp = str(wfn_fingerprint(wfn))

        psi_L_qp_par = psi_L_dft_par.copy()
        psi_L_qp_par[:, b_rot_lo:b_rot_hi] = np.einsum(
            "kmsu,kmn->knsu", psi_L_dft_par[:, b_rot_lo:b_rot_hi], u_ibz, optimize=True
        )
        psi_L_qp_full = _unfold_parent_psi_host(psi_L_qp_par, sym, idx_L, fft_grid, wfn, mesh2x2)

    # --- Case C: DFT parent + explicit qp_rotations_file = sigma_mnk.h5 (fresh compressed R^S!) ---
    df_c = tmp_path / "df_case_c.in"
    df_c.write_text(
        "[downfold]\n"
        f"source_restart = {parent['parent_dir']}\n"
        f"output_restart = {tmp_path / 'child_case_c'}\n"
        f"qp_rotations_file = {sigma_h5}\n"
        f"band_range = {win[0]}:{win[1]}\n"
        "mu_small = 96\n"
        "downfold_rcond = 1e-8\n",
        encoding="utf-8",
    )
    cfg_c = DownfoldConfig.from_input_file(str(df_c))
    res_c = run_downfold(cfg_c, mesh2x2)
    assert res_c.mode == "overlap"
    assert res_c.mu_small < len(idx_L), f"expected compression mu_S ({res_c.mu_small}) < mu_L ({len(idx_L)})"
    prov_c = read_downfold_provenance(res_c.output_file)
    assert bool(prov_c["qp_rotated_in_downfold"]) is True
    assert os.path.abspath(str(prov_c["qp_rotations_file"])) == os.path.abspath(str(sigma_h5))

    with h5py.File(res_c.output_file, "r") as fh:
        idx_S = np.asarray(fh["r_mu_fft_idx"], dtype=np.int32)
        psi_S_c = np.asarray(fh["psi_parent_y"], dtype=np.complex128)
        enk_c = np.asarray(fh["enk_full"], dtype=np.float64)
        W0_S_c = np.asarray(fh["W0_qmunu"], dtype=np.complex128)
        assert QP_STATE_SOURCE_DATASET in fh
    with WfnLoader(parent["wfn_path"]) as wfn:
        sym = wfn.symmetry()
        psi_S_dft_par = _sample_parent_psi_exact(wfn, sym, idx_S, fft_grid, (0, int(wfn.nbands)))
        psi_S_qp_par = psi_S_dft_par.copy()
        psi_S_qp_par[:, b_rot_lo:b_rot_hi] = np.einsum(
            "kmsu,kmn->knsu", psi_S_dft_par[:, b_rot_lo:b_rot_hi], u_ibz, optimize=True
        )
        psi_S_qp_full = _unfold_parent_psi_host(psi_S_qp_par, sym, idx_S, fft_grid, wfn, mesh2x2)

    np.testing.assert_allclose(psi_S_c[:, win[0]:win[1]], psi_S_qp_par[:, win[0]:win[1]], atol=1.0e-11, rtol=1.0e-11)
    np.testing.assert_allclose(enk_c[:, b_rot_lo:b_rot_hi], e_qp_ry, atol=1.0e-12, rtol=1.0e-12)

    # Exact 27x27 Tamm-Dancoff QSGW BSE exciton eigenvalue parity (parent vs rotated child)
    V_L_full = _unfold_full_q_host(parent["bundle_h5"], "V_qmunu", len(idx_L), mesh2x2)
    W_L_full = _unfold_full_q_host(parent["bundle_h5"], "W0_qmunu", len(idx_L), mesh2x2)
    V_c_full = _unfold_full_q_host(res_c.output_file, "V_qmunu", len(idx_S), mesh2x2)
    W_c_full = _unfold_full_q_host(res_c.output_file, "W0_qmunu", len(idx_S), mesh2x2)
    e_par = _bse_tda_eigs_1v1c(enk_c, psi_L_qp_full, V_L_full, W_L_full, v_idx=win[0], c_idx=win[0] + 1, kgrid=kgrid)
    e_rot = _bse_tda_eigs_1v1c(enk_c, psi_S_qp_full, V_c_full, W_c_full, v_idx=win[0], c_idx=win[0] + 1, kgrid=kgrid)
    lowest_err_rot_mev = float(abs(e_rot[0] - e_par[0])) * _RY_TO_MEV
    max_err_rot_mev = float(np.max(np.abs(e_rot - e_par))) * _RY_TO_MEV
    assert lowest_err_rot_mev < 1.0, f"Case C rotated lowest-exciton error {lowest_err_rot_mev:.4f} meV >= 1 meV"
    assert max_err_rot_mev < 2.0, f"Case C rotated max-exciton error {max_err_rot_mev:.4f} meV >= 2 meV"

    # Negative control: UNROTATED DFT downfold on the exact same centroids fails strictly worse!
    cent_S_file = res_c.centroid_file
    df_unrot = tmp_path / "df_unrot.in"
    df_unrot.write_text(
        "[downfold]\n"
        f"source_restart = {parent['parent_dir']}\n"
        f"output_restart = {tmp_path / 'child_unrot'}\n"
        f"centroids_file_small = {cent_S_file}\n"
        f"band_range = {win[0]}:{win[1]}\n"
        "downfold_rcond = 1e-8\n",
        encoding="utf-8",
    )
    res_unrot = run_downfold(DownfoldConfig.from_input_file(str(df_unrot)), mesh2x2)
    V_u_full = _unfold_full_q_host(res_unrot.output_file, "V_qmunu", len(idx_S), mesh2x2)
    W_u_full = _unfold_full_q_host(res_unrot.output_file, "W0_qmunu", len(idx_S), mesh2x2)
    e_unrot = _bse_tda_eigs_1v1c(enk_c, psi_S_qp_full, V_u_full, W_u_full, v_idx=win[0], c_idx=win[0] + 1, kgrid=kgrid)
    max_err_unrot_mev = float(np.max(np.abs(e_unrot - e_par))) * _RY_TO_MEV
    assert max_err_unrot_mev > 2.0 * max(max_err_rot_mev, 1.0e-3), (
        f"expected unrotated BSE error ({max_err_unrot_mev:.3f} meV) >> rotated ({max_err_rot_mev:.3f} meV)"
    )

    # --- Case B: Already QP-rotated parent bundle + auto-discovered sibling sigma_mnk.h5 ---
    parent_b_dir = tmp_path / "parent_case_b"
    shutil.copytree(parent["parent_dir"], parent_b_dir)
    # Fix gw.in wfn_file path to point inside parent_b_dir
    gw_b_txt = (parent_b_dir / "gw.in").read_text(encoding="utf-8").replace(
        os.path.abspath(str(parent["wfn_path"])),
        os.path.abspath(str(parent_b_dir / "WFN_gapped.h5")),
    )
    (parent_b_dir / "gw.in").write_text(gw_b_txt, encoding="utf-8")
    # Overwrite parent psi_parent_y with QP-rotated orbitals & stamp qp_state_source
    qp_rec_b = {
        "schema": QP_STATE_SOURCE_SCHEMA,
        "wfn_fingerprint_scheme": WFN_FINGERPRINT_SCHEME,
        "wfn_fingerprint": wfn_fp,
        "qp_wfn_stamp": {
            "scheme": QP_WFN_SCHEME,
            "band_start": b_rot_lo,
            "band_stop": b_rot_hi,
            "source": "sigma_mnk.h5",
        },
    }
    bundle_b = parent_b_dir / "tmp" / os.path.basename(parent["bundle_h5"])
    with h5py.File(bundle_b, "r+") as fh:
        fh["psi_parent_y"][...] = psi_L_qp_par
        if QP_STATE_SOURCE_DATASET in fh:
            del fh[QP_STATE_SOURCE_DATASET]
        fh.create_dataset(QP_STATE_SOURCE_DATASET, data=encode_qp_state_source_provenance(qp_rec_b))
        set_commit_state(fh, True)

    df_b = tmp_path / "df_case_b.in"
    df_b.write_text(
        "[downfold]\n"
        f"source_restart = {parent_b_dir}\n"
        f"output_restart = {tmp_path / 'child_case_b'}\n"
        f"centroids_file_small = {cent_S_file}\n"
        f"band_range = {win[0]}:{win[1]}\n"
        "downfold_rcond = 1e-8\n",
        encoding="utf-8",
    )
    cfg_b = DownfoldConfig.from_input_file(str(df_b))
    pf_b = peek_downfold_memory_inputs(cfg_b)
    assert pf_b["is_qp_rotated"] is True
    assert pf_b["has_qp_rotations"] is True
    assert pf_b["resolved_mode"] == "overlap"
    res_b = run_downfold(cfg_b, mesh2x2)
    assert res_b.mode == "overlap"
    with h5py.File(res_b.output_file, "r") as fh:
        W0_S_b = np.asarray(fh["W0_qmunu"], dtype=np.complex128)
        psi_S_b = np.asarray(fh["psi_parent_y"], dtype=np.complex128)
    np.testing.assert_allclose(psi_S_b[:, win[0]:win[1]], psi_S_qp_par[:, win[0]:win[1]], atol=1.0e-11, rtol=1.0e-11)
    assert float(np.linalg.norm(W0_S_b - W0_S_c) / np.linalg.norm(W0_S_c)) < 1.0e-7
    np.testing.assert_allclose(W0_S_b, W0_S_c, atol=1.0e-2, rtol=1.0e-6)

    # --- Case A: Already QP-rotated parent built on a matched stamped WFN_qp.h5 (NO sigma_mnk.h5!) ---
    parent_a_dir = tmp_path / "parent_case_a"
    shutil.copytree(parent_b_dir, parent_a_dir)
    (parent_a_dir / "sigma_mnk.h5").unlink()
    wfn_qp_a = parent_a_dir / "WFN_qp.h5"
    shutil.copy2(parent_a_dir / "WFN_gapped.h5", wfn_qp_a)
    with h5py.File(wfn_qp_a, "r+") as wf:
        ngk_arr = np.asarray(wf["mf_header/kpoints/ngk"], dtype=np.int64)
        coeffs = wf["wfns/coeffs"]  # (nb, ns, sum_ngk, 2)
        c_raw = np.asarray(coeffs[b_rot_lo:b_rot_hi], dtype=np.float64)
        c_cplx = c_raw[..., 0] + 1j * c_raw[..., 1]
        c_rot = np.empty_like(c_cplx)
        off = 0
        for ik, ng in enumerate(ngk_arr.tolist()):
            c_rot[:, :, off:off + ng] = np.einsum(
                "msg,mn->nsg", c_cplx[:, :, off:off + ng], u_ibz[ik], optimize=True
            )
            off += ng
        coeffs[b_rot_lo:b_rot_hi] = np.stack([c_rot.real, c_rot.imag], axis=-1)
        wf.attrs[QP_WFN_ATTR] = QP_WFN_SCHEME
        wf.attrs["qp_wfn_band_start"] = np.int64(b_rot_lo)
        wf.attrs["qp_wfn_band_stop"] = np.int64(b_rot_hi)
        wf.attrs["qp_wfn_source"] = "unit_test_qsgw"
        set_commit_state(wf, True)
    with WfnLoader(wfn_qp_a) as w_a:
        wfn_a_fp = str(wfn_fingerprint(w_a))
    gw_a_txt = (parent_a_dir / "gw.in").read_text(encoding="utf-8").replace(
        os.path.abspath(str(parent_b_dir / "WFN_gapped.h5")),
        os.path.abspath(str(wfn_qp_a)),
    )
    (parent_a_dir / "gw.in").write_text(gw_a_txt, encoding="utf-8")
    qp_rec_a = {
        "schema": QP_STATE_SOURCE_SCHEMA,
        "wfn_fingerprint_scheme": WFN_FINGERPRINT_SCHEME,
        "wfn_fingerprint": wfn_a_fp,
        "qp_wfn_stamp": {
            "scheme": QP_WFN_SCHEME,
            "band_start": b_rot_lo,
            "band_stop": b_rot_hi,
            "source": "unit_test_qsgw",
        },
    }
    with h5py.File(parent_a_dir / "tmp" / os.path.basename(parent["bundle_h5"]), "r+") as fh:
        del fh[QP_STATE_SOURCE_DATASET]
        fh.create_dataset(QP_STATE_SOURCE_DATASET, data=encode_qp_state_source_provenance(qp_rec_a))
        set_commit_state(fh, True)

    df_a = tmp_path / "df_case_a.in"
    df_a.write_text(
        "[downfold]\n"
        f"source_restart = {parent_a_dir}\n"
        f"output_restart = {tmp_path / 'child_case_a'}\n"
        f"centroids_file_small = {cent_S_file}\n"
        f"band_range = {win[0]}:{win[1]}\n"
        "downfold_rcond = 1e-8\n",
        encoding="utf-8",
    )
    cfg_a = DownfoldConfig.from_input_file(str(df_a))
    pf_a = peek_downfold_memory_inputs(cfg_a)
    assert pf_a["is_qp_rotated"] is True
    assert pf_a["wfn_is_matched_qp"] is True
    assert pf_a["resolved_mode"] == "overlap"
    res_a = run_downfold(cfg_a, mesh2x2)
    assert res_a.mode == "overlap"
    with h5py.File(res_a.output_file, "r") as fh:
        W0_S_a = np.asarray(fh["W0_qmunu"], dtype=np.complex128)
    assert float(np.linalg.norm(W0_S_a - W0_S_c) / np.linalg.norm(W0_S_c)) < 1.0e-7
    np.testing.assert_allclose(W0_S_a, W0_S_c, atol=1.0e-2, rtol=1.0e-6)
    V_a_full = _unfold_full_q_host(res_a.output_file, "V_qmunu", len(idx_S), mesh2x2)
    W_a_full = _unfold_full_q_host(res_a.output_file, "W0_qmunu", len(idx_S), mesh2x2)
    e_a = _bse_tda_eigs_1v1c(enk_c, psi_S_qp_full, V_a_full, W_a_full, v_idx=win[0], c_idx=win[0] + 1, kgrid=kgrid)
    assert float(abs(e_a[0] - e_par[0])) * _RY_TO_MEV < 1.0


# ===========================================================================
# 2. Accuracy-sized CUR (mu_small = "auto") & cancellation-free error metric
# ===========================================================================


def test_measure_subset_observable_error_cancellation_free_under_huge_head(mesh2x2):
    """``measure_subset_observable_error`` matches exact dense NumPy residual with a 1e5 Ry head."""
    rng = np.random.default_rng(77)
    mu_L = 16
    n_pairs = 12
    X = rng.standard_normal((mu_L, n_pairs)) + 1j * rng.standard_normal((mu_L, n_pairs))
    S_LL = X @ X.conj().T  # PSD Hermitian (16, 16), rank 12
    # Add huge rank-1 q=0 head (1e5 Ry) + modest smooth body (~0.5 Ry)
    v_head = np.ones((mu_L, 1), dtype=np.complex128) / np.sqrt(mu_L)
    B = rng.standard_normal((mu_L, mu_L)) + 1j * rng.standard_normal((mu_L, mu_L))
    A_L = 1.0e5 * (v_head @ v_head.conj().T) + 0.05 * (B @ B.conj().T)
    A_L = 0.5 * (A_L + A_L.conj().T)

    keep = np.array([0, 1, 2, 4, 5, 7, 9, 11, 13, 15], dtype=np.int64)
    rcond = 1.0e-10
    nk_tot = 8
    n_left = 4

    # Exact dense reference
    S_SS = S_LL[np.ix_(keep, keep)]
    S_SL = S_LL[keep, :]
    ev, V = np.linalg.eigh(S_SS)
    ev_keep = ev > rcond * np.max(ev)
    T = (V * np.where(ev_keep, 1.0 / np.where(ev_keep, ev, 1.0), 0.0)[None, :]) @ V.conj().T @ S_SL
    A_S = T @ A_L @ T.conj().T
    obs_L = X.conj().T @ A_L @ X
    X_S = X[keep, :]
    obs_S = X_S.conj().T @ A_S @ X_S
    d_obs = obs_L - obs_S
    ref_op_mev = float(np.linalg.norm(d_obs)) / nk_tot * _RY_TO_MEV
    ref_tr_mev = abs(float(np.real(np.trace(d_obs)))) / (nk_tot * n_left) * _RY_TO_MEV
    ref_eps = float(np.linalg.norm(d_obs) / np.linalg.norm(obs_L))

    face_sh = NamedSharding(mesh2x2, P(None, "x", "y"))
    S_dev = device_put_process_local(S_LL[None, :, :], face_sh)
    A_dev = device_put_process_local(A_L[None, :, :], face_sh)
    try:
        got = measure_subset_observable_error(
            keep,
            [("q0", S_dev, {"W0": A_dev})],
            nk_tot=nk_tot,
            n_left=n_left,
            rcond=rcond,
            mesh_xy=mesh2x2,
        )
    finally:
        S_dev.delete()
        A_dev.delete()

    assert got["delta_op_mev"] == pytest.approx(ref_op_mev, rel=1.0e-9, abs=1.0e-9)
    assert got["delta_tr_mev"] == pytest.approx(ref_tr_mev, rel=1.0e-9, abs=1.0e-9)
    assert got["eps_w"] == pytest.approx(ref_eps, rel=1.0e-9, abs=1.0e-12)


def test_cur_auto_accuracy_sizing_and_fail_closed_gate(mesh2x2, tmp_path):
    """CUR ``mu_small='auto'`` sizes by true observable error and fails closed when unattainable."""
    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn_raw:
        # 4 orbits: [0,0,0](1) + [12,12,12](1) + [6,6,6](8) + [1,2,3](48) = 58
        idx_L = _make_orbit_closed_set(
            wfn_raw, np.array([[0, 0, 0], [12, 12, 12], [6, 6, 6], [1, 2, 3]])
        )

    parent = _build_fixture_na_gw_parent(
        mesh2x2,
        tmp_path / "parent_cur_auto",
        indices_L=idx_L,
        fit_window=(0, 8, 0, 8),
        include_w0_lr=False,
        include_head_wings=False,
        exact_g_sphere_v_and_chi0=True,
    )
    # Mark parent QP-rotated with NO sigma_mnk.h5 / WFN_qp.h5 so mode="auto" -> "cur"
    with WfnLoader(parent["wfn_path"]) as wfn:
        wfn_fp = str(wfn_fingerprint(wfn))
    qp_rec = {
        "schema": QP_STATE_SOURCE_SCHEMA,
        "wfn_fingerprint_scheme": WFN_FINGERPRINT_SCHEME,
        "wfn_fingerprint": wfn_fp,
        "qp_wfn_stamp": {
            "scheme": QP_WFN_SCHEME,
            "band_start": 0,
            "band_stop": 8,
            "source": "unit_test_cur_auto",
        },
    }
    with h5py.File(parent["bundle_h5"], "r+") as fh:
        if QP_STATE_SOURCE_DATASET in fh:
            del fh[QP_STATE_SOURCE_DATASET]
        fh.create_dataset(QP_STATE_SOURCE_DATASET, data=encode_qp_state_source_provenance(qp_rec))
        set_commit_state(fh, True)

    # (a) Attainable accuracy target: mu_small = auto selects minimal orbit-closed subset <= 1.0 meV
    df_ok = tmp_path / "df_cur_auto_ok.in"
    df_ok.write_text(
        "[downfold]\n"
        f"source_restart = {parent['parent_dir']}\n"
        f"output_restart = {tmp_path / 'child_cur_auto_ok'}\n"
        "band_range = 3:7\n"
        "mu_small = auto\n"
        "downfold_tolerance_mev = 1.0\n"
        "downfold_rcond = 1e-10\n",
        encoding="utf-8",
    )
    cfg_ok = DownfoldConfig.from_input_file(str(df_ok))
    res_ok = run_downfold(cfg_ok, mesh2x2)
    assert res_ok.mode == "cur"
    assert res_ok.selection.accuracy_sized is True
    assert res_ok.selection.achieved_error_mev is not None
    assert res_ok.selection.achieved_error_mev <= 1.0
    assert res_ok.selection.star is not None and res_ok.selection.star.closed
    prov_ok = read_downfold_provenance(res_ok.output_file)
    assert bool(prov_ok["accuracy_sized"]) is True
    assert float(prov_ok["achieved_error_mev"]) <= 1.0

    # (b) Unattainable target (aggressive rcond drops load-bearing modes) -> fails closed!
    df_bad = tmp_path / "df_cur_auto_unmet.in"
    df_bad.write_text(
        "[downfold]\n"
        f"source_restart = {parent['parent_dir']}\n"
        f"output_restart = {tmp_path / 'child_cur_auto_unmet'}\n"
        "band_range = 1:7\n"
        "mu_small = auto\n"
        "downfold_tolerance_mev = 1.0\n"
        "downfold_rcond = 5e-2\n",
        encoding="utf-8",
    )
    cfg_bad = DownfoldConfig.from_input_file(str(df_bad))
    with pytest.raises(ValueError, match="GATE downfold_cur_auto_accuracy_unmet"):
        run_downfold(cfg_bad, mesh2x2)


# ===========================================================================
# 3. Metal completeness quick wins (Meta, head_correction, ppm_sigma)
# ===========================================================================


def test_metal_todo_fixes_meta_head_and_ppm_sigma():
    """Verify Meta occupation-support fields, head_correction fallback guard, and ppm_sigma gate."""
    from common.meta import Meta
    from gw.head_correction import build_S_cart_omega
    from gw.ppm_sigma import assert_gapped_occupations_for_ppm

    # (a) Meta.from_system on metallic fixture_na vs insulating fixture (SOC)
    with WfnLoader(_FIXTURE_NA / "WFN.h5") as wfn_na:
        sym_na = wfn_na.symmetry()
        meta_na = Meta.from_system(wfn_na, sym_na, nval=2, ncond=2, nband=10, n_rmu=16)
        assert meta_na.occupations_are_exact_integer is False
        assert meta_na.is_metallic is True
        assert meta_na.occ_band_full < meta_na.occ_band_stop
        assert meta_na.partial_occ_band_range == (meta_na.occ_band_full, meta_na.occ_band_stop)
        assert meta_na.b_id_2 == int(wfn_na.nelec)

    with WfnLoader(_FIXTURE_SOC / "WFN.h5") as wfn_ins:
        sym_ins = wfn_ins.symmetry()
        meta_ins = Meta.from_system(wfn_ins, sym_ins, nval=2, ncond=2, nband=8, n_rmu=16)
        assert meta_ins.occupations_are_exact_integer is True
        assert meta_ins.is_metallic is False
        assert meta_ins.occ_band_full == meta_ins.occ_band_stop == meta_ins.b_id_2
        assert meta_ins.partial_occ_band_range == (meta_ins.b_id_2, meta_ins.b_id_2)

    # (b) head_correction.build_S_cart_omega refuses BOTH explicit flag=False AND fractional occs stub
    stub_flag = SimpleNamespace(occupations_are_exact_integer=False, nelec=2)
    with pytest.raises(ValueError, match="GATE head_s_tensor_metal_unsupported"):
        build_S_cart_omega(stub_flag, SimpleNamespace(nk_tot=1), SimpleNamespace(), {}, "d.h5", 0.0)

    stub_occs_only = SimpleNamespace(
        occs=np.array([[[1.0, 0.65, 0.0]]], dtype=np.float64),
        ifmax=np.array([[2]], dtype=np.int32),
        nelec=2,
    )
    with pytest.raises(ValueError, match="GATE head_s_tensor_metal_unsupported"):
        build_S_cart_omega(stub_occs_only, SimpleNamespace(nk_tot=1), SimpleNamespace(), {}, "d.h5", 0.0)

    # (c) ppm_sigma.assert_gapped_occupations_for_ppm catches ALL non-gapped/non-binary occupations
    assert assert_gapped_occupations_for_ppm(np.array([[1.0, 1.0, 0.0, 0.0]])) == 0
    assert assert_gapped_occupations_for_ppm(np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 0.0]])) == 0

    for label, bad_occ in (
        ("gamma_only_fractional", np.array([[1.0, 0.65, 0.0]])),
        ("non_crossing_smeared", np.array([[1.0, 0.85, 0.0], [1.0, 0.72, 0.0]])),
        ("mp1_negative_lobe", np.array([[1.0, -0.002, 0.0], [1.0, -0.001, 0.0]])),
        ("mp1_over_one_lobe", np.array([[1.03, 0.0], [1.02, 0.0]])),
        ("fermi_crossing", np.array([[1.0, 1.0, 0.0], [1.0, 0.0, 0.0]])),
        ("nan_entry", np.array([[1.0, np.nan, 0.0]])),
    ):
        with pytest.raises(ValueError, match="GATE ppm_sigma_gapped_occupations"):
            assert_gapped_occupations_for_ppm(bad_occ)
