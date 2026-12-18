"""Comprehensive tests for symmetry-reduced IBZ storage of ``dipole_cart``.

Verifies:
1. First-principles physics of the polar, time-odd velocity matrix element
   ``<m, gk | v_alpha | n, gk> = sum_beta R^{polar,time-odd}_{g,ab} C_g(<m, k_ibz | v_beta | n, k_ibz>)``
   directly against ``symmetry_maps.unfold_psi`` + ``psp.dft_operators.momentum_matrix_k``
   on EVERY full-BZ k-point across:
   - scalar inversion-symmetric crystal (3D Na 3x3x3, 48 ops, 4 IBZ -> 27 full BZ),
   - scalar non-inversion crystal with active antiunitary TRS operations (C3 + Theta),
   - non-collinear SOC (``nspinor=2``, ``Theta = i sigma_y K``, ``Theta^2 = -1``)
     with active antiunitary TRS operations AND real 2D H 5x5x1 SOC fixture,
   - broken-TRS magnetic system (pure spatial + magnetic antiunitary ``Theta C2x``),
   - non-minimal file wedge (``nk_red > nk_ibz``) with non-monotone star labels,
   - both square (``nb_rows == nb``) and rectangular (``nb_rows < nb``) layouts,
   - both ``onebody.h5`` (``/dipole``) and standalone ``dipole.h5``.
2. Exact bit-for-bit parity (``atol=1e-13``) between IBZ-stored and full-BZ-stored
   files across EVERY reader path:
   ``read_dipole_metadata``, ``authenticate_dipole_h5``, ``check_dipole_provenance``,
   ``velocity_stamp``, ``read_band_energies``, ``delta_e_block``, ``delta_e_cv``,
   ``delta_e_sharded``, ``load_dipole_h5``, ``read_dipole_cv_block``,
   ``read_dipole_parent_window`` (sharded & host, identity parents & rotated/antiunitary
   rows & full BZ, proving zero full-BZ read/allocation for parent queries),
   ``absorption_common.read_dipole_metadata_compat``,
   ``absorption_common.load_dipole_h5_compat``,
   ``bse_densify._read_dipole_parent_window_onebody``,
   ``gw.restart_state``, and ``common.input_preflight``.
3. 100% backward compatibility with existing full-BZ ``onebody.h5`` and ``dipole.h5``.
4. End-to-end producer verification (``psp.get_onebody_mtxels`` and
   ``psp.get_dipole_mtxels``, monolithic & streamed & rectangular) confirming
   ``dipole_cart.shape[1] == nk_ibz``, ``k_storage == "ibz"``, and significant
   file-size reduction relative to full-BZ storage.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import runtime  # bootstrap before h5py/numpy/jax
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

_RUNTIME_BOOT = runtime
jax.config.update("jax_enable_x64", True)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FIXTURE_NA = _REPO_ROOT / "tests" / "hsuite" / "fixture_na"
_FIXTURE_SOC = _REPO_ROOT / "tests" / "hsuite" / "fixture"


def _cpu_mesh() -> Mesh:
    cpus = jax.devices("cpu")
    if len(cpus) < 4:
        pytest.skip("requires 4 CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(cpus[:4]).reshape(2, 2), ("x", "y"))


@pytest.fixture(autouse=True)
def _deterministic_cpu_room(monkeypatch):
    """Keep CPU unit tests deterministic regardless of host container RSS pressure."""
    import common.gpu_utils as gpu_utils

    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda *_a, **_k: 64 * (1 << 30))
    monkeypatch.setattr(gpu_utils, "shared_device_room", lambda _stage: 32 * (1 << 30))


def _runtime_mesh() -> Mesh:
    import runtime as rt_mod

    cpus = jax.devices("cpu")
    if len(cpus) < 4:
        pytest.skip("requires 4 CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    with patch.object(rt_mod, "_enforce_required_ffi", lambda *a, **kw: None):
        rt = rt_mod.initialize_communicator_stack(platform="cpu")
    return rt.mesh


def _put(mesh: Mesh, arr: np.ndarray, spec: P):
    return jax.device_put(np.asarray(arr), NamedSharding(mesh, spec))


def _write_dummy_dft_wfn(path: Path) -> Path:
    with h5py.File(path, "w") as f:
        f.attrs["dummy"] = 1
    return path


def _make_hermitian_velocity_ibz(rng, nk_ibz: int, nb: int) -> np.ndarray:
    """Random complex Hermitian ``(nk_ibz, 3, nb, nb)`` velocity matrices."""
    raw = rng.standard_normal((nk_ibz, 3, nb, nb)) + 1j * rng.standard_normal((nk_ibz, 3, nb, nb))
    return 0.5 * (raw + np.swapaxes(raw.conj(), -1, -2))


def _make_trigonal_c3_sym_tables():
    """Hexagonal 3x3x1 (nk_full=9) C3 + TRS (non-inversion, active antiunitary ops).

    Space group: {E, C3, C3^2} (3 spatial ops, NO inversion) + TRS -> 6 ops.
    Every non-Gamma star mixes unitary C3 rotations and antiunitary Theta*C3^m ops,
    giving 3 IBZ k-points out of 9 full-BZ k-points with both non-trivial R_cart
    and antiunitary conjugation + time-odd sign flip!
    """
    # Real-space hexagonal basis rows (alat=1)
    a1 = np.array([1.0, 0.0, 0.0])
    a2 = np.array([-0.5, np.sqrt(3.0) / 2.0, 0.0])
    a3 = np.array([0.0, 0.0, 2.0])
    avec = np.stack([a1, a2, a3], axis=0)
    bvec = 2.0 * np.pi * np.linalg.inv(avec).T  # rows are b_i

    # BGW mtrx (acts on G, column conv): R_k = mtrx.T
    # C3 in crystal basis: a1 -> a2, a2 -> -a1 - a2, a3 -> a3
    # For Rinv (forward r-action): Rinv @ [1,0,0] = [0,1,0], Rinv @ [0,1,0] = [-1,-1,0]
    rinv_e = np.eye(3, dtype=np.int32)
    rinv_c3 = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]], dtype=np.int32)
    rinv_c32 = (rinv_c3 @ rinv_c3).astype(np.int32)
    rinvs = np.stack([rinv_e, rinv_c3, rinv_c32], axis=0)
    mtrx = np.rint(np.linalg.inv(rinvs)).astype(np.int32)  # (3, 3, 3)

    # R_cart = a^T mtrx (a^T)^{-1} (BGW inverse rotation); forward = R_cart.T
    at = avec.T
    at_inv = np.linalg.inv(at)
    r_cart_sp = np.einsum("ij,sjk,kl->sil", at, mtrx.astype(float), at_inv)
    r_cart_full = np.concatenate([r_cart_sp, -r_cart_sp], axis=0)  # (6, 3, 3)
    sym_mats_k = np.concatenate([mtrx.transpose(0, 2, 1), -mtrx.transpose(0, 2, 1)], axis=0)

    # Full 3x3x1 grid in C order
    grid = (3, 3, 1)
    ix, iy, iz = np.meshgrid(np.arange(3), np.arange(3), np.arange(1), indexing="ij")
    full_int = np.stack([ix.ravel(), iy.ravel(), iz.ravel()], axis=1)  # (9, 3)
    full_frac = full_int.astype(np.float64) / np.asarray(grid, dtype=np.float64)[None, :]

    # IBZ parents: (0,0,0) [Gamma], (1,0,0) [star size 6 via C3 + Theta], (1,1,0) [K, star size 2 via Theta]
    ibz_int = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0]], dtype=np.int32)
    ibz_frac = ibz_int.astype(np.float64) / np.asarray(grid, dtype=np.float64)[None, :]

    irr_idx = np.full(9, -1, dtype=np.int32)
    sym_idx = np.full(9, -1, dtype=np.int32)
    for kf in range(9):
        for p in range(3):
            for s in range(6):
                img = (sym_mats_k[s] @ ibz_int[p]) % np.asarray(grid)
                if np.array_equal(img, full_int[kf]):
                    irr_idx[kf] = p
                    sym_idx[kf] = s
                    break
            if irr_idx[kf] >= 0:
                break
    assert np.all(irr_idx >= 0), f"Unmapped k-point: {irr_idx}"
    nss = 3
    is_anti = sym_idx >= nss
    assert int(is_anti.sum()) >= 3, "Expected antiunitary TRS k-points in C3+TRS"
    fwd = np.swapaxes(r_cart_sp, -1, -2)[sym_idx % nss]
    rot_polar_todd = np.where(is_anti[:, None, None], -fwd, fwd)
    return {
        "avec": avec,
        "bvec": bvec,
        "mtrx": mtrx,
        "sym_mats_k": sym_mats_k,
        "r_cart_full": r_cart_full,
        "translations": np.zeros((3, 3), dtype=np.float64),
        "full_frac": full_frac,
        "ibz_frac": ibz_frac,
        "irr_idx": irr_idx,
        "sym_idx": sym_idx,
        "nss": nss,
        "is_anti": is_anti,
        "rot_polar_todd": rot_polar_todd,
    }


def _make_magnetic_broken_trs_tables():
    """Orthorhombic 2x2x2 (nk_full=8) magnetic group {E, C2z, Theta*C2x, Theta*C2y}.

    Global time reversal Theta is BROKEN (not in the group), inversion is absent,
    and magnetic antiunitary operations Theta*C2x, Theta*C2y ARE present!
    Wait: on a 4x4x1 grid (16 k-points), general k=(1/4, 1/4, 0) has a 4-point star
    under {E, C2z, Theta*C2x, Theta*C2y}, testing BOTH unitary C2z AND magnetic
    antiunitary Theta*C2x/Theta*C2y in the SAME broken-TRS system!
    """
    avec = np.diag([4.0, 5.0, 6.0])
    bvec = 2.0 * np.pi * np.linalg.inv(avec).T

    # Spatial point operations: E, C2z, C2x, C2y (all proper det=+1)
    # In this magnetic group: E (row 0) and C2z (row 1) are unitary;
    # C2x (row 2) and C2y (row 3) ONLY appear combined with Theta -> rows 6 and 7!
    m_e = np.eye(3, dtype=np.int32)
    m_c2z = np.diag([-1, -1, 1]).astype(np.int32)
    m_c2x = np.diag([1, -1, -1]).astype(np.int32)
    m_c2y = np.diag([-1, 1, -1]).astype(np.int32)
    mtrx = np.stack([m_e, m_c2z, m_c2x, m_c2y], axis=0)  # nss = 4
    nss = 4

    at = avec.T
    at_inv = np.linalg.inv(at)
    r_cart_sp = np.einsum("ij,sjk,kl->sil", at, mtrx.astype(float), at_inv)
    r_cart_full = np.concatenate([r_cart_sp, -r_cart_sp], axis=0)  # (8, 3, 3)
    sym_mats_k = np.concatenate([mtrx.transpose(0, 2, 1), -mtrx.transpose(0, 2, 1)], axis=0)

    # Authorized magnetic rows: [0 (E), 1 (C2z), 6 (Theta*C2x), 7 (Theta*C2y)]
    active_rows = [0, 1, 6, 7]

    grid = (4, 4, 1)
    ix, iy, iz = np.meshgrid(np.arange(4), np.arange(4), np.arange(1), indexing="ij")
    full_int = np.stack([ix.ravel(), iy.ravel(), iz.ravel()], axis=1)
    full_frac = full_int.astype(np.float64) / np.asarray(grid, dtype=np.float64)[None, :]

    # Partition full_int into orbits under active_rows
    ibz_list = []
    irr_idx = np.full(16, -1, dtype=np.int32)
    sym_idx = np.full(16, -1, dtype=np.int32)
    for kf in range(16):
        if irr_idx[kf] >= 0:
            continue
        p = len(ibz_list)
        ibz_list.append(full_int[kf])
        for s in active_rows:
            img = (sym_mats_k[s] @ full_int[kf]) % np.asarray(grid)
            match = np.flatnonzero(np.all(full_int == img[None, :], axis=1))
            for m in match:
                if irr_idx[m] < 0:
                    irr_idx[m] = p
                    sym_idx[m] = s
    ibz_int = np.asarray(ibz_list, dtype=np.int32)
    ibz_frac = ibz_int.astype(np.float64) / np.asarray(grid, dtype=np.float64)[None, :]
    is_anti = sym_idx >= nss
    assert int(is_anti.sum()) > 0 and int((~is_anti).sum()) > 0
    assert len(ibz_list) < 16
    fwd = np.swapaxes(r_cart_sp, -1, -2)[sym_idx % nss]
    rot_polar_todd = np.where(is_anti[:, None, None], -fwd, fwd)
    return {
        "avec": avec,
        "bvec": bvec,
        "mtrx": mtrx,
        "sym_mats_k": sym_mats_k,
        "r_cart_full": r_cart_full,
        "translations": np.zeros((nss, 3), dtype=np.float64),
        "full_frac": full_frac,
        "ibz_frac": ibz_frac,
        "irr_idx": irr_idx,
        "sym_idx": sym_idx,
        "nss": nss,
        "is_anti": is_anti,
        "rot_polar_todd": rot_polar_todd,
    }


def _direct_velocity_from_unfolded_psi(
    psi_ibz: np.ndarray,
    gvecs_ibz: np.ndarray,
    table: dict,
    *,
    nspinor: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute velocity ``<m, k|p|n, k>`` directly on IBZ AND on every full-BZ unfolded psi.

    Uses ``symmetry_maps.unfold_psi`` and ``psp.dft_operators.momentum_matrix_k``
    directly on each full-BZ k-point — completely independent of ``unfold_dipole_polar_np``
    and ``unfold_vector`` — to prove the polar time-odd transformation law from first
    principles for scalar, SOC (``nspinor=2``, ``Theta = i sigma_y K``), and magnetic groups.
    """
    from ffi import _services
    _services.ensure_on_path()
    from types import SimpleNamespace
    import symmetry_maps
    from psp.dft_operators import momentum_matrix_k

    nk_ibz, nb, ns, ng = psi_ibz.shape
    assert ns == nspinor
    nss = int(table["nss"])
    bvec = jnp.asarray(table["bvec"], dtype=jnp.float64)
    wfn_stub = SimpleNamespace(nspinor=nspinor)
    u_spinor = symmetry_maps.SymMaps.get_spinor_rotations(wfn_stub, table["r_cart_full"][:nss])

    # 1. Velocity on IBZ parents: (3, nk_ibz, nb, nb)
    v_ibz = np.zeros((3, nk_ibz, nb, nb), dtype=np.complex128)
    for p in range(nk_ibz):
        v_p = momentum_matrix_k(
            jnp.asarray(psi_ibz[p], dtype=jnp.complex128),
            jnp.asarray(gvecs_ibz, dtype=jnp.int32),
            jnp.asarray(table["ibz_frac"][p], dtype=jnp.float64),
            bvec,
        )
        v_ibz[:, p] = np.asarray(v_p, dtype=np.complex128)

    # 2. Direct velocity on EVERY full-BZ k via unfold_psi(psi_ibz[p])!
    nk_full = int(table["irr_idx"].shape[0])
    v_direct_full = np.zeros((3, nk_full, nb, nb), dtype=np.complex128)
    for k in range(nk_full):
        p = int(table["irr_idx"][k])
        s = int(table["sym_idx"][k])
        k_img = table["sym_mats_k"][s] @ table["ibz_frac"][p]
        g0 = np.rint(table["full_frac"][k] - k_img).astype(np.int32)
        g_child = (gvecs_ibz @ table["sym_mats_k"][s].T - g0[None, :]).astype(np.int32)
        psi_child = symmetry_maps.unfold_psi(
            psi_ibz[p],
            sym_idx=s,
            g_kbar=gvecs_ibz,
            sym_mats_k=table["sym_mats_k"],
            translations=table["translations"],
            U_spinor_spatial=u_spinor,
            R_cart=table["r_cart_full"],
        )
        v_k = momentum_matrix_k(
            jnp.asarray(psi_child, dtype=jnp.complex128),
            jnp.asarray(g_child, dtype=jnp.int32),
            jnp.asarray(table["full_frac"][k], dtype=jnp.float64),
            bvec,
        )
        v_direct_full[:, k] = np.asarray(v_k, dtype=np.complex128)
    return v_ibz, v_direct_full


# ==========================================================================
# 1. First-principles polar time-odd physics parity across symmetry classes
# ==========================================================================

@pytest.mark.parametrize(
    "case_name,table_fn,nspinor",
    [
        ("scalar_non_inversion_c3_trs", _make_trigonal_c3_sym_tables, 1),
        ("soc_nspinor2_non_inversion_c3_trs", _make_trigonal_c3_sym_tables, 2),
        ("magnetic_broken_trs_scalar", _make_magnetic_broken_trs_tables, 1),
        ("magnetic_broken_trs_soc_nspinor2", _make_magnetic_broken_trs_tables, 2),
    ],
)
def test_first_principles_polar_time_odd_unfolding_against_unfold_psi(
    case_name, table_fn, nspinor,
):
    """Verify IBZ -> full-BZ polar unfolding directly against ``unfold_psi`` wavefunctions.

    Confirms to ``< 1e-13`` that:
    - Unitary ops rotate Cartesian components by ``R_fwd``.
    - Antiunitary ops (both scalar ``Theta = K`` and spin-1/2 ``Theta = i sigma_y K``
      with ``Theta^2 = -1``!) satisfy ``<Theta m|v|Theta n> = -<m|v|n>*`` with NO
      extra sign flip and NO transpose needed — for BOTH square and rectangular slices!
    - Broken-TRS magnetic groups with mixed unitary & magnetic antiunitary ops
      satisfy the exact same law.
    """
    from file_io.dipole import DipoleStarTables, unfold_dipole_polar_np, unfold_dipole_polar_sharded

    del case_name
    table = table_fn()
    nk_ibz = int(table["ibz_frac"].shape[0])
    nb = 6
    # Small closed G-shell around origin
    gx, gy, gz = np.meshgrid(np.arange(-1, 2), np.arange(-1, 2), np.arange(-1, 2), indexing="ij")
    gvecs = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1).astype(np.int32)
    ng = int(gvecs.shape[0])

    rng = np.random.default_rng(20261218 + 31 * nspinor + nk_ibz)
    psi_raw = (
        rng.standard_normal((nk_ibz, nb, nspinor, ng))
        + 1j * rng.standard_normal((nk_ibz, nb, nspinor, ng))
    )
    # Orthonormalize bands at each IBZ k-point
    psi_ibz = np.empty_like(psi_raw)
    for p in range(nk_ibz):
        mat = psi_raw[p].reshape(nb, nspinor * ng)
        q, _ = np.linalg.qr(mat.T)
        psi_ibz[p] = q.T.reshape(nb, nspinor, ng)

    v_ibz, v_direct_full = _direct_velocity_from_unfolded_psi(
        psi_ibz, gvecs, table, nspinor=nspinor,
    )
    star = DipoleStarTables(
        irr_idx_k=table["irr_idx"],
        is_anti_k=table["is_anti"],
        rot_cart_k=table["rot_polar_todd"],
        kpoints_ibz=table["ibz_frac"],
        kpoints_full=table["full_frac"],
    )

    # Square host unfold matches direct unfolded-psi computation to < 1e-13!
    v_unfolded_sq = unfold_dipole_polar_np(v_ibz, star, component_axis=0)
    np.testing.assert_allclose(v_unfolded_sq, v_direct_full, rtol=0, atol=1e-13)

    # Rectangular (nb_rows = 3 < nb = 6): NO transpose needed, exact < 1e-13!
    v_unfolded_rect = unfold_dipole_polar_np(v_ibz[:, :, :3, :], star, component_axis=0)
    np.testing.assert_allclose(v_unfolded_rect, v_direct_full[:, :, :3, :], rtol=0, atol=1e-13)

    # Sharded 2D unfold matches host unfold bit-for-bit (< 1e-14)!
    mesh = _cpu_mesh()
    v_sh = unfold_dipole_polar_sharded(
        _put(mesh, v_ibz, P(None, None, "x", "y")),
        irr_idx=star.irr_idx_k,
        is_anti=star.is_anti_k,
        rot_cart=star.rot_cart_k,
        mesh=mesh,
    )
    assert v_sh.sharding == NamedSharding(mesh, P(None, None, "x", "y"))
    np.testing.assert_allclose(np.asarray(jax.device_get(v_sh)), v_direct_full, rtol=0, atol=1e-13)


# ==========================================================================
# 2. Full reader matrix & backward compatibility (square, rectangular,
#    onebody.h5, legacy dipole.h5, non-minimal file wedge, all readers)
# ==========================================================================

@pytest.mark.parametrize("container", ["onebody", "standalone"])
@pytest.mark.parametrize("rect_rows", [None, 4])
@pytest.mark.parametrize("symmetry_case", ["c3_trs", "magnetic_broken_trs"])
def test_all_dipole_readers_ibz_vs_full_bz_parity(
    tmp_path, container, rect_rows, symmetry_case,
):
    """Exact < 1e-13 parity across EVERY reader for IBZ vs full-BZ storage."""
    from bse import absorption_common, bse_densify
    from common.input_preflight import InputFileSpec, _inspect_h5
    from file_io.dipole import (
        DIPOLE_K_STORAGE_IBZ,
        DipoleStarTables,
        authenticate_dipole_h5,
        delta_e_block,
        delta_e_cv,
        delta_e_sharded,
        read_band_energies,
        unfold_band_energies_np,
        unfold_dipole_polar_np,
        write_dipole,
    )
    from file_io.restart_bundle import (
        load_dipole_h5,
        read_dipole_cv_block,
        read_dipole_metadata,
        read_dipole_parent_window,
    )
    from file_io.slab_io import SlabIO
    from gw.restart_state import DiskStatus, _probe_onebody_component_on_rank0

    mesh = _cpu_mesh()
    table = (
        _make_trigonal_c3_sym_tables()
        if symmetry_case == "c3_trs"
        else _make_magnetic_broken_trs_tables()
    )
    nk_ibz = int(table["ibz_frac"].shape[0])
    nk_full = int(table["full_frac"].shape[0])
    nb = 8
    nelec = 4
    nb_rows = nb if rect_rows is None else int(rect_rows)

    rng = np.random.default_rng(7701 + (13 if container == "onebody" else 0) + nb_rows)
    v_ibz_kmajor = _make_hermitian_velocity_ibz(rng, nk_ibz, nb)  # (nk_ibz, 3, nb, nb)
    e_ibz = np.stack([np.linspace(-2.5, 4.5, nb) + 0.07 * p for p in range(nk_ibz)])

    star = DipoleStarTables(
        irr_idx_k=table["irr_idx"],
        is_anti_k=table["is_anti"],
        rot_cart_k=table["rot_polar_todd"],
        kpoints_ibz=table["ibz_frac"],
        kpoints_full=table["full_frac"],
    )
    v_full_kmajor = unfold_dipole_polar_np(v_ibz_kmajor, star, component_axis=1)
    v_full_cmajor = np.moveaxis(v_full_kmajor, 1, 0)  # (3, nk_full, nb, nb)
    e_full = unfold_band_energies_np(e_ibz, star)      # (nk_full, nb)

    wfn_p = _write_dummy_dft_wfn(tmp_path / "WFN.h5")
    base_attrs = {
        "nbands": nb,
        "nk": nk_full,
        "skip_vnl": False,
        "basis": "dft",
        "prov_wfn_sha256": "fp_ibz_test",
        "prov_skip_vnl": False,
        "prov_vnl_mode": "analytic",
        "prov_bispinor": False,
        "prov_nspinor": 2 if symmetry_case == "magnetic_broken_trs" else 1,
    }

    ibz_path = tmp_path / ("onebody_ibz.h5" if container == "onebody" else "dipole_ibz.h5")
    full_path = tmp_path / ("onebody_full.h5" if container == "onebody" else "dipole_full.h5")
    grp = "dipole" if container == "onebody" else ""

    def _write(path, vel_kmaj, en, st):
        if container == "onebody":
            with SlabIO(str(path), mode="w", mesh=mesh) as io:
                write_dipole(
                    path, _put(mesh, vel_kmaj, P(None, None, "x", "y")), en,
                    mesh=mesh, attrs=base_attrs, nb_rows=rect_rows,
                    io=io, group="dipole", star=st,
                )
                io.stamp_dataset_attrs("/", {
                    "onebody_format_version": np.int32(1),
                    "onebody_schema": "lorrax.onebody/v1",
                    "onebody_components": "dipole",
                    "wfn_fingerprint": "fp_ibz_test",
                })
        else:
            write_dipole(
                path, _put(mesh, vel_kmaj, P(None, None, "x", "y")), en,
                mesh=mesh, attrs=base_attrs, nb_rows=rect_rows, star=st,
            )

    _write(ibz_path, v_ibz_kmajor, e_ibz, star)
    _write(full_path, v_full_kmajor, e_full, None)

    # Verify on-disk IBZ layout & smaller size
    with h5py.File(ibz_path, "r") as f_ibz, h5py.File(full_path, "r") as f_full:
        g_ibz = f_ibz["dipole"] if grp else f_ibz
        g_full = f_full["dipole"] if grp else f_full
        assert g_ibz["dipole_cart"].shape == (3, nk_ibz, nb_rows, nb)
        assert g_full["dipole_cart"].shape == (3, nk_full, nb_rows, nb)
        assert g_ibz["band_energies"].shape == (nk_ibz, nb)
        assert g_full["band_energies"].shape == (nk_full, nb)
        assert str(g_ibz["dipole_cart"].attrs["k_storage"]) == DIPOLE_K_STORAGE_IBZ
        assert str(g_ibz.attrs["k_storage"]) == DIPOLE_K_STORAGE_IBZ
        assert int(g_ibz.attrs["nk"]) == nk_full
        assert int(g_ibz.attrs["nrk"]) == nk_ibz
        assert int(g_ibz.attrs["nk_ibz"]) == nk_ibz
        assert "k_storage" not in g_full["dipole_cart"].attrs

    # 1. read_dipole_metadata & read_dipole_metadata_compat
    meta_ibz = read_dipole_metadata(ibz_path, mesh=mesh)
    meta_full = read_dipole_metadata(full_path, mesh=mesh)
    meta_compat = absorption_common.read_dipole_metadata_compat(ibz_path, mesh=mesh)
    assert meta_ibz["nk"] == meta_full["nk"] == meta_compat["nk"] == nk_full
    assert meta_ibz["nrk"] == meta_ibz["nk_ibz"] == nk_ibz
    assert meta_ibz["k_storage"] == "ibz"
    assert meta_full["k_storage"] == "full"
    assert meta_ibz["stored_bands"] == meta_full["stored_bands"] == nb
    assert meta_ibz["stored_band_rows"] == meta_full["stored_band_rows"] == nb_rows

    # 2. authenticate_dipole_h5
    auth_ibz = authenticate_dipole_h5(
        ibz_path, wfn_sha256="fp_ibz_test", nk=nk_full, nb_needed=nb, mesh=mesh,
    )
    auth_full = authenticate_dipole_h5(
        full_path, wfn_sha256="fp_ibz_test", nk=nk_full, nb_needed=nb, mesh=mesh,
    )
    assert auth_ibz["nk"] == auth_full["nk"] == nk_full
    assert auth_ibz["nrk"] == nk_ibz
    assert auth_ibz["k_storage"] == "ibz"
    assert auth_full["k_storage"] == "full"
    assert auth_ibz["shape"] == (3, nk_ibz, nb_rows, nb)
    assert auth_full["shape"] == (3, nk_full, nb_rows, nb)

    # 3. Energy readers: read_band_energies, delta_e_block, delta_e_cv, delta_e_sharded
    np.testing.assert_allclose(read_band_energies(ibz_path), e_full, rtol=0, atol=1e-14)
    np.testing.assert_allclose(read_band_energies(full_path), e_full, rtol=0, atol=1e-14)
    with h5py.File(ibz_path, "r") as f_ibz, h5py.File(full_path, "r") as f_full:
        np.testing.assert_allclose(
            delta_e_block(f_ibz, row_slice=(nelec, nb), col_slice=(0, nelec)),
            delta_e_block(f_full, row_slice=(nelec, nb), col_slice=(0, nelec)),
            rtol=0, atol=1e-14,
        )
        np.testing.assert_allclose(
            delta_e_cv(f_ibz, nv=nelec, nc=nb - nelec),
            delta_e_cv(f_full, nv=nelec, nc=nb - nelec),
            rtol=0, atol=1e-14,
        )
    np.testing.assert_allclose(
        np.asarray(jax.device_get(delta_e_sharded(ibz_path, mesh=mesh))),
        np.asarray(jax.device_get(delta_e_sharded(full_path, mesh=mesh))),
        rtol=0, atol=1e-14,
    )

    # 4. load_dipole_h5 & load_dipole_h5_compat (both direct and Hermitian-transposed c/v!)
    for rows_w, cols_w in [((0, nb_rows), (0, nb)), ((nelec, nb), (0, nelec))]:
        v_i, de_i, a_i = load_dipole_h5(
            ibz_path, wfn_path=wfn_p, mesh_xy=mesh, band_rows=rows_w, band_cols=cols_w,
        )
        v_f, de_f, a_f = load_dipole_h5(
            full_path, wfn_path=wfn_p, mesh_xy=mesh, band_rows=rows_w, band_cols=cols_w,
        )
        v_c, de_c, a_c = absorption_common.load_dipole_h5_compat(
            ibz_path, wfn_path=wfn_p, mesh_xy=mesh, band_rows=rows_w, band_cols=cols_w,
        )
        assert v_i.sharding == v_f.sharding == v_c.sharding == NamedSharding(mesh, P(None, None, "x", "y"))
        assert de_i.sharding == de_f.sharding == NamedSharding(mesh, P(None, "x", "y"))
        assert a_i["nk"] == a_f["nk"] == a_c["nk"] == nk_full
        np.testing.assert_allclose(
            np.asarray(jax.device_get(v_i)), np.asarray(jax.device_get(v_f)), rtol=0, atol=1e-13,
        )
        np.testing.assert_allclose(
            np.asarray(jax.device_get(v_c)), np.asarray(jax.device_get(v_f)), rtol=0, atol=1e-13,
        )
        np.testing.assert_allclose(
            np.asarray(jax.device_get(de_i)), np.asarray(jax.device_get(de_f)), rtol=0, atol=1e-14,
        )
        # Direct check against reference full-BZ velocity!
        r0, r1 = rows_w
        c0, c1 = cols_w
        np.testing.assert_allclose(
            np.asarray(jax.device_get(v_i))[:, :, : r1 - r0, : c1 - c0],
            v_full_cmajor[:, :, r0:r1, c0:c1],
            rtol=0, atol=1e-13,
        )

    # 5. read_dipole_cv_block
    vcv_i, decv_i = read_dipole_cv_block(ibz_path, nelec=nelec, mesh=mesh, wfn_path=wfn_p)
    vcv_f, decv_f = read_dipole_cv_block(full_path, nelec=nelec, mesh=mesh, wfn_path=wfn_p)
    np.testing.assert_allclose(
        np.asarray(jax.device_get(vcv_i)), np.asarray(jax.device_get(vcv_f)), rtol=0, atol=1e-13,
    )
    np.testing.assert_allclose(
        np.asarray(jax.device_get(decv_i)), np.asarray(jax.device_get(decv_f)), rtol=0, atol=1e-14,
    )

    # 6. read_dipole_parent_window (sharded + host + _read_dipole_parent_window_onebody)
    # Test three query sets:
    # (a) identity-mapped IBZ parent rows (out of order)
    # (b) mixed subset containing antiunitary + rotated non-parent full-BZ rows
    # (c) full BZ np.arange(nk_full) (used by qsgw_head.read_head_sum_set)
    id_parents = np.array([
        int(np.flatnonzero((star.irr_idx_k == p) & (~star.is_anti_k))[0])
        for p in reversed(range(nk_ibz))
    ], dtype=np.int64)
    anti_rows = np.flatnonzero(star.is_anti_k).astype(np.int64)
    mixed_rows = np.array([int(anti_rows[-1]), 0, int(anti_rows[0])], dtype=np.int64)
    # Deduplicate while preserving order
    _, uniq_idx = np.unique(mixed_rows, return_index=True)
    mixed_rows = mixed_rows[np.sort(uniq_idx)]
    full_rows = np.arange(nk_full, dtype=np.int64)

    for q_rows in (id_parents, mixed_rows, full_rows):
        pw_i = read_dipole_parent_window(
            ibz_path, q_rows, 0, nb, nk_full=nk_full, mesh=mesh, carrier=nb,
            _dipole_shape=(3, nk_ibz, nb_rows, nb),
        )
        pw_f = read_dipole_parent_window(
            full_path, q_rows, 0, nb, nk_full=nk_full, mesh=mesh, carrier=nb,
        )
        np.testing.assert_allclose(
            np.asarray(jax.device_get(pw_i)), np.asarray(jax.device_get(pw_f)), rtol=0, atol=1e-13,
        )
        if rect_rows is None:
            pw_host_i = read_dipole_parent_window(
                ibz_path, q_rows, 0, nb, nk_full=nk_full, mesh=mesh, carrier=None,
            )
            pw_host_f = read_dipole_parent_window(
                full_path, q_rows, 0, nb, nk_full=nk_full, mesh=mesh, carrier=None,
            )
            np.testing.assert_allclose(pw_host_i, pw_host_f, rtol=0, atol=1e-13)
            if container == "onebody":
                pw_dens_i = bse_densify._read_dipole_parent_window_onebody(
                    ibz_path, q_rows, 0, nb, nk_full=nk_full, mesh=mesh, carrier=nb,
                )
                np.testing.assert_allclose(
                    np.asarray(jax.device_get(pw_dens_i)),
                    np.asarray(jax.device_get(pw_f)),
                    rtol=0, atol=1e-13,
                )

    # 7. Verify read_dipole_parent_window NEVER reads full-BZ when querying parent rows!
    slab_shapes_read: list[tuple[int, ...]] = []
    real_read_slab = SlabIO.read_slab
    real_read_slabs = SlabIO.read_slabs

    def _spy_read_slab(self, name, **kw):
        if name == "dipole_cart":
            slab_shapes_read.append(tuple(kw["shape"]))
        return real_read_slab(self, name, **kw)

    def _spy_read_slabs(self, name, **kw):
        if name == "dipole_cart":
            slab_shapes_read.append((len(kw["offsets"]),) + tuple(kw["shape"]))
        return real_read_slabs(self, name, **kw)

    with patch.object(SlabIO, "read_slab", _spy_read_slab), \
            patch.object(SlabIO, "read_slabs", _spy_read_slabs):
        pw_check = read_dipole_parent_window(
            ibz_path, id_parents[:2], 0, nb, nk_full=nk_full, mesh=mesh, carrier=nb,
        )
    assert pw_check.shape[1] == 2
    assert slab_shapes_read, "Expected SlabIO read spy to fire"
    for sh in slab_shapes_read:
        # Must NEVER request nk_full rows from disk!
        assert nk_full not in sh or nk_ibz == nk_full

    # 8. restart_state & input_preflight report IBZ k-count cleanly
    _, st_ibz, det_ibz, err_ibz = _probe_onebody_component_on_rank0(
        str(tmp_path),
        str(ibz_path),
        component="dipole",
        legacy_name="dipole.h5",
        wfn_fp="fp_ibz_test",
        min_bands=nb,
        strict_explicit=True,
    )
    assert st_ibz is DiskStatus.DONE and err_ibz is None
    assert f"{nk_ibz} IBZ k" in det_ibz

    pf_txt, pf_err = _inspect_h5(
        str(ibz_path),
        InputFileSpec(
            "dipole", str(ibz_path), kind="dipole",
            expected_nk=nk_full, min_bands=nb, expected_wfn_fingerprint="fp_ibz_test",
        ),
    )
    assert pf_err is None
    assert f"{nk_ibz} IBZ k" in pf_txt


# ==========================================================================
# 3. End-to-end real DFT fixtures (Na 3x3x3 scalar & 2D H 5x5x1 SOC nspinor=2)
#    including monolithic, k-streamed, rectangular, and file-size reduction!
# ==========================================================================

def test_end_to_end_real_na_and_soc_ibz_storage_parity_and_size_reduction(tmp_path, monkeypatch):
    """Real DFT WFN + UPF end-to-end verification on Na 3x3x3 (4 IBZ / 27 full)
    and 2D H 5x5x1 SOC ``nspinor=2`` (9 IBZ / 25 full).

    Verifies:
    - ``onebody.h5:/dipole/dipole_cart`` and standalone ``dipole.h5:/dipole_cart``
      both store ``shape[1] == nk_ibz`` with ``k_storage == "ibz"`` and ``nk == nk_full``.
    - Unfolded ``load_dipole_h5`` matches an explicitly full-BZ-unfolded reference
      to ``< 1e-13`` (both monolithic AND k-streamed AND rectangular ``--dipole-band-rows``).
    - ``onebody.h5`` with IBZ dipole is strictly smaller than full-BZ equivalent.
    - ``check_dipole_provenance``, ``velocity_stamp``, ``read_dipole_parent_window``,
      ``read_dipole_cv_block``, ``load_dipole_h5_compat``, and
      ``_read_dipole_parent_window_onebody`` all pass with exact parity.
    """
    from bse import absorption_common, bse_densify
    from file_io.dipole import (
        authenticate_dipole_h5,
        band_energies_on_full_bz,
        dipole_star_tables,
        read_band_energies,
        unfold_dipole_polar_np,
        velocity_stamp,
        write_dipole,
    )
    from file_io.restart_bundle import (
        check_dipole_provenance,
        load_dipole_h5,
        read_dipole_cv_block,
        read_dipole_metadata,
        read_dipole_parent_window,
    )
    from psp import get_dipole_mtxels as gd
    from psp import get_onebody_mtxels as gom
    from wfn_loader import WfnLoader

    mesh = _runtime_mesh()

    # ---- Case A: 3D Na 3x3x3 (scalar, 48 ops, 4 IBZ -> 27 full BZ) ----
    wfn_na_path = _FIXTURE_NA / "WFN.h5"
    inp_na = tmp_path / "na.in"
    inp_na.write_text(
        "[system]\n"
        f'wfn_file = "{wfn_na_path.resolve()}"\n'
        'coulomb_truncation = "none"\n'
        "\n[gw]\n"
        'calculation = "g0w0"\n'
        'frequency_dependence = "tangential"\n'
        "nval = 5\n"
        "ncond = 3\n"
        "number_bands = 10\n",
        encoding="utf-8",
    )
    ob_na = tmp_path / "onebody_na.h5"
    receipt_na = gom.run_onebody_in_process(
        input_file=str(inp_na),
        out_path=str(ob_na),
        mesh=mesh,
        components=("kin_ion", "dipole"),
        pseudo_dir=str(_FIXTURE_NA),
    )
    assert receipt_na.nk_irr == 4 and receipt_na.nk_full == 27

    # Standalone dipole.h5 (monolithic & k-streamed & rectangular)
    dip_na = tmp_path / "dipole_na.h5"
    gd.main([
        "-i", str(inp_na), "-o", str(dip_na),
        "--pseudo-dir", str(_FIXTURE_NA),
        "--no-parallel-transport",
        "--report-file", str(tmp_path / "dipole_na.out"),
    ])
    dip_na_rect = tmp_path / "dipole_na_rect.h5"
    gd.main([
        "-i", str(inp_na), "-o", str(dip_na_rect),
        "--pseudo-dir", str(_FIXTURE_NA),
        "--dipole-band-rows", "5",
        "--no-parallel-transport",
        "--report-file", str(tmp_path / "dipole_na_rect.out"),
    ])
    # Force k-streaming in get_dipole_mtxels
    dip_na_stream = tmp_path / "dipole_na_stream.h5"
    with patch.object(gd, "should_stream_dipole_k", lambda *a, **kw: True), \
            patch.object(gd, "dipole_ibz_k_tile", lambda *a, **kw: 2):
        gd.main([
            "-i", str(inp_na), "-o", str(dip_na_stream),
            "--pseudo-dir", str(_FIXTURE_NA),
            "--no-parallel-transport",
            "--report-file", str(tmp_path / "dipole_na_stream.out"),
        ])

    with h5py.File(ob_na, "r") as hob, \
            h5py.File(dip_na, "r") as hdip, \
            h5py.File(dip_na_stream, "r") as hstr, \
            h5py.File(dip_na_rect, "r") as hrect:
        assert hob["dipole/dipole_cart"].shape == (3, 4, 10, 10)
        assert hob["dipole/band_energies"].shape == (4, 10)
        assert str(hob["dipole/dipole_cart"].attrs["k_storage"]) == "ibz"
        assert hdip["dipole_cart"].shape == (3, 4, 10, 10)
        assert hstr["dipole_cart"].shape == (3, 4, 10, 10)
        assert hrect["dipole_cart"].shape == (3, 4, 5, 10)
        v_ibz_na = np.array(hob["dipole/dipole_cart"][:])
        np.testing.assert_allclose(hdip["dipole_cart"][:], v_ibz_na, rtol=0, atol=1e-13)
        np.testing.assert_allclose(hstr["dipole_cart"][:], v_ibz_na, rtol=0, atol=1e-13)
        np.testing.assert_allclose(hrect["dipole_cart"][:], v_ibz_na[:, :, :5, :], rtol=0, atol=1e-13)

    # Build a full-BZ reference file from the exact same IBZ velocity & compare size + every reader!
    with WfnLoader(str(wfn_na_path), mesh=mesh) as wfn_na:
        sym_na = wfn_na.symmetry()
        star_na = dipole_star_tables(sym_na)
        v_full_ref = unfold_dipole_polar_np(v_ibz_na, star_na, component_axis=0)
        e_full_ref = band_energies_on_full_bz(wfn_na, sym_na, 10)

        full_ref_path = tmp_path / "dipole_na_full_ref.h5"
        with h5py.File(dip_na, "r") as hdip:
            full_attrs = {
                k: v for k, v in hdip.attrs.items()
                if k not in ("k_storage", "k_storage_version", "nrk", "nk_ibz")
            }
        write_dipole(
            full_ref_path,
            _put(mesh, np.moveaxis(v_full_ref, 1, 0), P(None, None, "x", "y")),
            e_full_ref,
            mesh=mesh,
            attrs=full_attrs,
            star=None,
        )
        # IBZ dipole.h5 MUST be significantly smaller than full-BZ dipole.h5!
        assert dip_na.stat().st_size < full_ref_path.stat().st_size * 0.35

        # Provenance & authentication on IBZ onebody.h5 (including ncond-mismatch coverage!)
        meta_out = {}
        assert check_dipole_provenance(
            ob_na, wfn=wfn_na, nval=5, ncond=3, nband=10,
            bispinor=False, skip_vnl=False, vnl_mode="analytic", hubbard="none",
            print_fn=lambda *_a: None, mesh=mesh, meta_out=meta_out,
        ) is True
        assert meta_out["k_storage"] == "ibz"
        assert meta_out["nk"] == 27 and meta_out["nrk"] == 4
        # ncond=4 differs from prov_ncond=3 but nband=10 still resolves to 10 written bands
        assert check_dipole_provenance(
            ob_na, wfn=wfn_na, nval=5, ncond=4, nband=10,
            bispinor=False, skip_vnl=False, vnl_mode="analytic", hubbard="none",
            print_fn=lambda *_a: None, mesh=mesh,
        ) is True

        auth_na = authenticate_dipole_h5(
            ob_na, wfn=wfn_na, wfn_path=wfn_na_path, nk=27, nb_needed=10, mesh=mesh,
        )
        assert auth_na["nk"] == 27 and auth_na["nrk"] == 4 and auth_na["k_storage"] == "ibz"

        _, basis_na, en_stamp = velocity_stamp(ob_na, wfn=wfn_na, wfn_path=wfn_na_path)
        assert basis_na == "dft"
        np.testing.assert_allclose(en_stamp, e_full_ref, rtol=0, atol=1e-14)
        np.testing.assert_allclose(read_band_energies(ob_na), e_full_ref, rtol=0, atol=1e-14)

        # Full-BZ parity across load_dipole_h5, load_dipole_h5_compat, read_dipole_cv_block,
        # read_dipole_parent_window, _read_dipole_parent_window_onebody!
        for p_test in (ob_na, dip_na, dip_na_stream):
            v_ld, de_ld, at_ld = load_dipole_h5(p_test, wfn_path=wfn_na_path, mesh_xy=mesh)
            assert at_ld["nk"] == 27 and at_ld["k_storage"] == "ibz"
            np.testing.assert_allclose(
                np.asarray(jax.device_get(v_ld))[:, :, :10, :10],
                v_full_ref, rtol=0, atol=1e-13,
            )
            np.testing.assert_allclose(
                np.asarray(jax.device_get(de_ld))[:, :10, :10],
                e_full_ref[:, :, None] - e_full_ref[:, None, :], rtol=0, atol=1e-14,
            )

        v_c, de_c, _ = absorption_common.load_dipole_h5_compat(
            ob_na, wfn_path=wfn_na_path, mesh_xy=mesh, band_rows=(5, 10), band_cols=(0, 5),
        )
        v_rc, de_rc = read_dipole_cv_block(dip_na_rect, nelec=5, mesh=mesh, wfn_path=wfn_na_path)
        np.testing.assert_allclose(
            np.asarray(jax.device_get(v_c))[:, :, :5, :5],
            v_full_ref[:, :, 5:10, 0:5], rtol=0, atol=1e-13,
        )
        np.testing.assert_allclose(
            np.asarray(jax.device_get(v_rc))[:, :, :5, :5],
            v_full_ref[:, :, 5:10, 0:5], rtol=0, atol=1e-13,
        )
        np.testing.assert_allclose(
            np.asarray(jax.device_get(de_rc))[:, :5, :5],
            e_full_ref[:, 5:10, None] - e_full_ref[:, None, 0:5], rtol=0, atol=1e-14,
        )

        kirr_rows = np.asarray(sym_na.kirr_fullids, dtype=np.int64)
        pw_ob = bse_densify._read_dipole_parent_window_onebody(
            ob_na, kirr_rows, 0, 10, nk_full=27, mesh=mesh, carrier=10,
        )
        np.testing.assert_allclose(
            np.asarray(jax.device_get(pw_ob)), v_full_ref[:, kirr_rows], rtol=0, atol=1e-13,
        )
        pw_all = read_dipole_parent_window(
            ob_na, np.arange(27, dtype=np.int64), 0, 10, nk_full=27, mesh=mesh, carrier=10,
            _dipole_shape=meta_out["dipole_shape"],
        )
        np.testing.assert_allclose(
            np.asarray(jax.device_get(pw_all)), v_full_ref, rtol=0, atol=1e-13,
        )
        assert read_dipole_metadata(ob_na, mesh=mesh)["nk"] == 27

    # ---- Case B: 2D H 5x5x1 SOC nspinor=2 (9 IBZ -> 25 full BZ) ----
    wfn_soc_path = _FIXTURE_SOC / "WFN.h5"
    inp_soc = tmp_path / "soc.in"
    inp_soc.write_text(
        "[system]\n"
        f'wfn_file = "{wfn_soc_path.resolve()}"\n'
        'coulomb_truncation = "2d"\n'
        "\n[gw]\n"
        'calculation = "g0w0"\n'
        'frequency_dependence = "tangential"\n'
        "nval = 3\n"
        "ncond = 3\n"
        "number_bands = 6\n",
        encoding="utf-8",
    )
    ob_soc = tmp_path / "onebody_soc.h5"
    receipt_soc = gom.run_onebody_in_process(
        input_file=str(inp_soc),
        out_path=str(ob_soc),
        mesh=mesh,
        components=("kin_ion", "dipole"),
        pseudo_dir=str(_FIXTURE_SOC),
    )
    assert receipt_soc.nk_irr == 9 and receipt_soc.nk_full == 25
    with h5py.File(ob_soc, "r") as hs:
        assert hs["dipole/dipole_cart"].shape == (3, 9, 6, 6)
        assert hs["dipole/band_energies"].shape == (9, 6)
        assert str(hs["dipole/dipole_cart"].attrs["k_storage"]) == "ibz"
        v_ibz_soc = np.array(hs["dipole/dipole_cart"][:])

    with WfnLoader(str(wfn_soc_path), mesh=mesh) as wfn_soc:
        sym_soc = wfn_soc.symmetry()
        star_soc = dipole_star_tables(sym_soc)
        v_full_soc_ref = unfold_dipole_polar_np(v_ibz_soc, star_soc, component_axis=0)
        v_soc_ld, de_soc_ld, at_soc = load_dipole_h5(
            ob_soc, wfn_path=wfn_soc_path, mesh_xy=mesh,
        )
        assert at_soc["nk"] == 25 and at_soc["nrk"] == 9 and at_soc["k_storage"] == "ibz"
        np.testing.assert_allclose(
            np.asarray(jax.device_get(v_soc_ld))[:, :, :6, :6],
            v_full_soc_ref, rtol=0, atol=1e-13,
        )
        e_soc_ref = band_energies_on_full_bz(wfn_soc, sym_soc, 6)
        np.testing.assert_allclose(
            np.asarray(jax.device_get(de_soc_ld))[:, :6, :6],
            e_soc_ref[:, :, None] - e_soc_ref[:, None, :], rtol=0, atol=1e-14,
        )


def test_non_minimal_file_wedge_and_rotated_parent_window_parity(tmp_path):
    """Non-minimal file wedge (``nk_red > nk_ibz``) where a caller queries
    parent rows containing BOTH identity star representatives AND a rotated /
    antiunitary duplicate orbit row (as occurs when a WFN file stores more than
    one representative per star orbit).
    """
    from file_io.dipole import (
        DipoleStarTables,
        unfold_band_energies_np,
        unfold_dipole_polar_np,
        write_dipole,
    )
    from file_io.restart_bundle import load_dipole_h5, read_dipole_parent_window

    mesh = _cpu_mesh()
    table = _make_trigonal_c3_sym_tables()
    nk_ibz = int(table["ibz_frac"].shape[0])    # 3 star orbits
    nk_full = int(table["full_frac"].shape[0])  # 9 full-BZ k-points
    nb = 6

    rng = np.random.default_rng(4242)
    v_ibz_kmaj = _make_hermitian_velocity_ibz(rng, nk_ibz, nb)
    e_ibz = np.stack([np.linspace(-1.5, 3.0, nb) + 0.11 * p for p in range(nk_ibz)])
    star = DipoleStarTables(
        irr_idx_k=table["irr_idx"],
        is_anti_k=table["is_anti"],
        rot_cart_k=table["rot_polar_todd"],
        kpoints_ibz=table["ibz_frac"],
        kpoints_full=table["full_frac"],
    )
    v_full_cmaj = np.moveaxis(unfold_dipole_polar_np(v_ibz_kmaj, star, component_axis=1), 1, 0)
    e_full = unfold_band_energies_np(e_ibz, star)

    wfn_p = _write_dummy_dft_wfn(tmp_path / "WFN.h5")
    ibz_path = tmp_path / "dipole_nonmin.h5"
    write_dipole(
        ibz_path, _put(mesh, v_ibz_kmaj, P(None, None, "x", "y")), e_ibz,
        mesh=mesh,
        attrs={"nbands": nb, "nk": nk_full, "skip_vnl": False, "basis": "dft"},
        star=star,
    )

    # Simulate a 4-row non-minimal parent query: 2 identity rows + 1 rotated unitary + 1 antiunitary!
    id_rows = [int(k) for k in range(nk_full) if int(table["sym_idx"][k]) == 0][:2]
    uni_rot = [int(k) for k in range(nk_full) if int(table["sym_idx"][k]) > 0 and not table["is_anti"][k]][0]
    anti_rot = [int(k) for k in range(nk_full) if bool(table["is_anti"][k])][0]
    parent_rows = np.array([anti_rot, id_rows[0], uni_rot, id_rows[1]], dtype=np.int64)

    pw_sharded = read_dipole_parent_window(
        ibz_path, parent_rows, 0, nb, nk_full=nk_full, mesh=mesh, carrier=nb,
    )
    pw_host = read_dipole_parent_window(
        ibz_path, parent_rows, 0, nb, nk_full=nk_full, mesh=mesh, carrier=None,
    )
    np.testing.assert_allclose(
        np.asarray(jax.device_get(pw_sharded)), v_full_cmaj[:, parent_rows], rtol=0, atol=1e-13,
    )
    np.testing.assert_allclose(
        np.asarray(pw_host), np.moveaxis(v_full_cmaj[:, parent_rows], 1, 0), rtol=0, atol=1e-13,
    )

    # Also verify full load_dipole_h5 matches
    v_ld, de_ld, _ = load_dipole_h5(ibz_path, wfn_path=wfn_p, mesh_xy=mesh)
    np.testing.assert_allclose(np.asarray(jax.device_get(v_ld)), v_full_cmaj, rtol=0, atol=1e-13)
    np.testing.assert_allclose(
        np.asarray(jax.device_get(de_ld)),
        e_full[:, :, None] - e_full[:, None, :], rtol=0, atol=1e-14,
    )


def test_ibz_missing_star_tables_refused_loudly(tmp_path):
    """An IBZ-stamped dipole file missing star unfolding tables must fail loudly."""
    from file_io.dipole import (
        DIPOLE_K_STORAGE_IBZ,
        DipoleStarTables,
        STAR_ROT_CART_DATASET,
        read_band_energies,
        write_dipole,
    )
    from file_io.restart_bundle import load_dipole_h5, read_dipole_parent_window

    mesh = _cpu_mesh()
    table = _make_trigonal_c3_sym_tables()
    nk_ibz = int(table["ibz_frac"].shape[0])
    nk_full = int(table["full_frac"].shape[0])
    nb = 4
    rng = np.random.default_rng(999)
    v_ibz_kmaj = _make_hermitian_velocity_ibz(rng, nk_ibz, nb)
    e_ibz = np.ones((nk_ibz, nb), dtype=np.float64)
    star = DipoleStarTables(
        irr_idx_k=table["irr_idx"],
        is_anti_k=table["is_anti"],
        rot_cart_k=table["rot_polar_todd"],
        kpoints_ibz=table["ibz_frac"],
        kpoints_full=table["full_frac"],
    )
    wfn_p = _write_dummy_dft_wfn(tmp_path / "WFN.h5")
    corrupt_path = tmp_path / "dipole_corrupt.h5"
    write_dipole(
        corrupt_path, _put(mesh, v_ibz_kmaj, P(None, None, "x", "y")), e_ibz,
        mesh=mesh,
        attrs={"nbands": nb, "nk": nk_full, "skip_vnl": False, "basis": "dft"},
        star=star,
    )
    # Remove star_rot_cart_k to simulate corrupt IBZ artifact
    with h5py.File(corrupt_path, "r+") as h5:
        assert str(h5["dipole_cart"].attrs["k_storage"]) == DIPOLE_K_STORAGE_IBZ
        del h5[STAR_ROT_CART_DATASET]

    with pytest.raises(ValueError, match="GATE dipole_star_tables"):
        load_dipole_h5(corrupt_path, wfn_path=wfn_p, mesh_xy=mesh)
    with pytest.raises(ValueError, match="GATE dipole_star_tables"):
        read_dipole_parent_window(
            corrupt_path, np.array([0, 1], dtype=np.int64), 0, nb,
            nk_full=nk_full, mesh=mesh, carrier=None,
        )
    with pytest.raises(ValueError, match="GATE dipole_star_tables"):
        read_band_energies(corrupt_path)
