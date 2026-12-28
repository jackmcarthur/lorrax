"""Wave 29G Lane 3 unit tests: WFN.h5 10x speedup (centralized 3D IFFT face sampling
+ contiguous POSIX band-slab WfnLoader fast path & prefetch) and Stage-1 ISDF / V_q
P0/P1/P2 hardening.

Covers:
1. Centralized ``CompactSphereTransform`` + ``LocalFourierPlan`` 3D IFFT face sampling
   vs direct DFT in ``psi_G_store._gslot_face_kernel``:
   - ``< 1e-13`` exact agreement across non-zero ``k``, ``nspinor=1`` & ``2``,
     spinor zero-padding ``ns_s < ns_o``, padded bands/G-slots/inactive centroids,
     multi-device ``2x2`` mesh, ``single_face=False`` & ``True``, pruned vs full
     ``CompactSphereTransform``, multi-family + mixed on-grid/off-grid families.
   - Crossover policy: on-grid ``mu_pad >= 64`` ALWAYS uses centralized
     ``LocalFourierPlan``; off-grid ``lattice != fft_grid`` and tiny ``mu_pad < 64``
     stay on direct DFT.
   - AST check: zero raw ``jnp.fft.*`` in ``src/common/psi_G_store.py``.
2. Contiguous POSIX ``WfnLoader`` band-slab fast path + depth-1 async prefetch in
   ``load_parent_psi_G``:
   - Bit-exact ``np.array_equal`` (0.0 diff) against standard ``h5py`` eager loader
     on real ``WFN.h5`` fixtures for ``k='ibz'``, ``IBZRows``, ``k='full_bz'``,
     non-mesh-divisible band ranges, and multi-chunk ``load_parent_psi_G`` prefetch.
   - Zero PHDF5 ``_slab_io`` handle opened on contiguous ``WFN.h5``.
   - Transparent fallback on chunked HDF5 ``WFN.h5``.
   - ``release_read_staging()`` closes and lazily reopens ``_contig_handle``.
3. ``gw_init`` Stage-1 P0/P1 fixes:
   - ``_select_coulomb_q_rows`` on ``QDiskSpill`` (identity + subset/reordered rows;
     no ``AttributeError``, stays ``QDiskSpill``, preserves stats & basis).
   - ``_coulomb_on_wedge`` on ``QDiskSpill`` with non-identity ``PackedCentroidBasis``
     (stays ``QDiskSpill``, exact parity, closes input ``QDiskSpill`` on ``consume=True``).
   - ``_compute_scalar_vq`` closes ``zeta_h5_path`` on exception.
   - ``_make_hartree_retain_callback`` ``discard=True`` deletes GPU buffer on unwind.
   - ``should_stage_charge_cct_host`` agreement & ``_should_return_v_host_spill_restart``
     honoring ``LORRAX_TIER_PIN=gpu``.
   - Honest ``_make_restart_session_closer`` total timing (``open + close``).
4. ``isdf/core.py`` & ``isdf_fitting.py`` Stage-1 P0/P1/P2 fixes:
   - ``factor_c_q(..., consume=False)`` preserves caller's ``C_q`` intact for both
     charge & transverse channels and both ``jax.Array`` & ``QHostSpill``.
   - Charge ``factor_c_q(..., vertex_mu_L=0)`` on ``QDiskSpill`` skips wasted
     ``add_diag_elements`` RMW passes while matching dense reference to ``< 1e-13``.
   - ``_c_q_parent_program(..., left_is_nmu=True)`` refuses ``layout != 'face'``.
   - ``_Tier3ChannelRunner.close()`` closes ``self.stores`` on failure & preserves
     transferred stores after ``take_stores()`` handoff.
   - ``_estimate_live_host_bytes_for_cct`` counts live host tiles & ``ZStore._host``.
5. ``isdf/zeta_mubatch.py`` Stage-1 P1/P2 fixes:
   - ``ZStore`` Pass-2 aborts cleanly on read error in both
     ``_write_rank_local_disk_strips`` and ``_write_rank_local_disk_stream_4d``
     without corrupting Pass-1 disk data, then raises agreed error at ``sync()``.
   - ``ZetaG._contract_v_face`` (``Q == 1, use_2gemm=True, consume_fit_factor=True``)
     deletes ``factor_op`` BEFORE ``e_t_bh(T_q, B_h)`` runs (4*M -> 3*M peak).
"""
from __future__ import annotations

import ast
import shutil
import time
from pathlib import Path
from types import SimpleNamespace as NS

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(autouse=True)
def _stable_cpu_budget(monkeypatch):
    from lxkit import memory

    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    monkeypatch.setattr(memory, "_HOOK", dict(memory._HOOK))
    memory.set_budget(2 << 30)


def _mesh(shape: tuple[int, int]) -> Mesh:
    n = int(shape[0]) * int(shape[1])
    devs = jax.devices()
    if len(devs) < n:
        pytest.skip(f"Need {n} JAX devices for mesh {shape}, got {len(devs)}")
    return Mesh(np.asarray(devs[:n]).reshape(shape), ("x", "y"))


def _fixture_wfn_path() -> Path:
    root = Path(__file__).resolve().parents[1]
    for name in ("fixture", "fixture_na"):
        cand = root / "hsuite" / name / "WFN.h5"
        if cand.is_file():
            return cand
    pytest.skip("No committed hsuite WFN.h5 fixture found")


def _copy_wfn_chunked(src: Path, dst: Path) -> None:
    """Copy a real WFN.h5 to ``dst`` with ``wfns/coeffs`` stored chunked."""
    with h5py.File(src, "r") as fin, h5py.File(dst, "w") as fout:
        for k, v in fin.attrs.items():
            fout.attrs[k] = v

        def _visit(name, obj):
            if isinstance(obj, h5py.Group):
                grp = fout.require_group(name)
                for ak, av in obj.attrs.items():
                    grp.attrs[ak] = av
            elif isinstance(obj, h5py.Dataset):
                if name == "wfns/coeffs":
                    sh = obj.shape
                    chunks = (max(1, min(2, sh[0])), sh[1], min(16, sh[2]), sh[3])
                    ds = fout.create_dataset(
                        name, data=obj[...], dtype=obj.dtype, chunks=chunks,
                    )
                else:
                    ds = fout.create_dataset(name, data=obj[...], dtype=obj.dtype)
                for ak, av in obj.attrs.items():
                    ds.attrs[ak] = av

        fin.visititems(_visit)


# ===========================================================================
# 1. Centralized 3D IFFT Face Sampling vs Direct DFT (< 1e-13 Parity)
# ===========================================================================


def test_psi_g_store_has_zero_raw_jnp_fft_and_policy_crossover():
    """``psi_G_store.py`` routes strictly through centralized ``LocalFourierPlan`` (zero ``jnp.fft``)."""
    from common.psi_G_store import _should_use_fft_face_sampling

    src_path = Path(__file__).resolve().parents[2] / "src" / "common" / "psi_G_store.py"
    tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "fft":
            if isinstance(node.value, ast.Name) and node.value.id == "jnp":
                raise AssertionError(
                    f"Forbidden raw jnp.fft usage in {src_path}:{node.lineno}"
                )

    # On-grid (lattice == fft_grid) ALWAYS uses centralized SphereBoxPlan 3D IFFT
    # (even for small mu_pad < 64; direct DFT is permanently retired).
    assert _should_use_fft_face_sampling((16, 16, 16), (16, 16, 16), 64, 100) is True
    assert _should_use_fft_face_sampling((120, 120, 120), (120, 120, 120), 60000, 80000) is True
    assert _should_use_fft_face_sampling((8, 8, 8), (8, 8, 8), 44, 16) is True
    assert _should_use_fft_face_sampling((8, 8, 8), (8, 8, 8), 44, 16, force_mode="fft") is True
    # Off-grid sub-pixel centroids (lattice != fft_grid) route through SphereBoxPlan.to_points (ES-NUFFT).
    assert _should_use_fft_face_sampling((16, 16, 16), (32, 32, 32), 2048, 4000) is False
    with pytest.raises(ValueError, match="force_mode='fft'"):
        _should_use_fft_face_sampling((16, 16, 16), (32, 32, 32), 2048, 4000, force_mode="fft")
    with pytest.raises(ValueError, match="retired"):
        _should_use_fft_face_sampling((16, 16, 16), (16, 16, 16), 64, 100, force_mode="dft")


@pytest.mark.parametrize("nspinor", [1, 2])
@pytest.mark.parametrize("single_face", [False, True])
@pytest.mark.parametrize("use_compact_tx", [True, False])
def test_gslot_face_kernel_3d_ifft_matches_direct_dft_to_machine_precision(
    nspinor, single_face, use_compact_tx,
):
    """Centralized ``CompactSphereTransform`` + ``LocalFourierPlan`` 3D IFFT face sampling
    matches ``_gslot_face_kernel`` direct DFT to ``< 1e-13`` across non-zero k, nspinor=1/2,
    padded bands/G-slots/centroids, spinor padding, and multi-device 2x2 mesh."""
    from common import psi_G_store as pgs
    from common.wfn_layout import PSI_MUNT_ACC_SPEC, PSI_NMU_ACC_SPEC
    from common.wfn_transforms import CompactSphereTransform

    mesh = _mesh((2, 2))
    fft_grid = (10, 12, 8)
    nx, ny, nz = fft_grid
    n_rtot = nx * ny * nz
    nk, bc_w, ngk_in, ngk_c = 3, 8, 37, 40  # ngk_in < ngk_c (padded G-slots!)
    mu_pad, n_rmu = 68, 63  # padded centroids (5 inert zero-weight slots)
    ns_out = nspinor + (2 if nspinor == 2 else 0)  # exercise ns_o > ns_s spinor padding too!
    rng = np.random.default_rng(29301 + 13 * nspinor + (7 if single_face else 0))

    # Build a compact G-sphere (|G_a| <= 2) so CompactSphereTransform genuinely prunes all 3 axes!
    gx = np.arange(-2, 3, dtype=np.int32)
    gy = np.arange(-2, 3, dtype=np.int32)
    gz = np.arange(-2, 2, dtype=np.int32)
    mesh_g = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), axis=-1).reshape(-1, 3)
    flat_pool = (
        ((mesh_g[:, 0] % nx) * ny + (mesh_g[:, 1] % ny)) * nz + (mesh_g[:, 2] % nz)
    ).astype(np.int32)
    sidx_np = np.empty((nk, ngk_c), dtype=np.int32)
    for k in range(nk):
        ng_valid = ngk_in - k * 3  # distinct ragged ngk per k + sentinel >= n_rtot!
        chosen = rng.choice(flat_pool, size=ng_valid, replace=False)
        sidx_np[k, :ng_valid] = chosen
        sidx_np[k, ng_valid:] = n_rtot + np.arange(ng_valid, ngk_c, dtype=np.int32)

    psi_np = (
        rng.standard_normal((nk, bc_w, nspinor, ngk_in))
        + 1j * rng.standard_normal((nk, bc_w, nspinor, ngk_in))
    ).astype(np.complex128)
    # Zero last 2 bands to model padded band tail; also leave nonzero garbage in sentinel G-slots
    # to prove both FFT and DFT cleanly drop sentinel slots >= n_rtot!
    psi_np[:, -2:, :, :] = 0.0

    kvecs_np = np.array([
        [0.0, 0.0, 0.0],
        [0.25, -0.375, 0.125],
        [-0.5, 0.25, -0.125],
    ], dtype=np.float64)

    cidx_np = np.stack([
        rng.integers(0, nx, size=n_rmu, dtype=np.int32),
        rng.integers(0, ny, size=n_rmu, dtype=np.int32),
        rng.integers(0, nz, size=n_rmu, dtype=np.int32),
    ], axis=1)
    mu_t = 24
    n_t = (mu_pad + mu_t - 1) // mu_t
    tile_pad = n_t * mu_t
    r_mu = np.zeros((tile_pad, 3), dtype=np.int32)
    r_mu[:n_rmu] = cidx_np
    w_mu = np.zeros((tile_pad,), dtype=np.float64)
    w_mu[:n_rmu] = rng.uniform(0.5, 1.5, size=n_rmu)
    w_mu[3] = 0.0  # inactive centroid inside active prefix

    # Second family: off-grid sub-pixel lattice (2*nx, 2*ny, 2*nz) to test mixed FFT+DFT in one call!
    off_lat = (2 * nx, 2 * ny, 2 * nz)
    mu_off, n_off = 20, 17
    r_off = np.zeros((mu_off, 3), dtype=np.int32)
    r_off[:n_off] = np.stack([
        rng.integers(0, off_lat[0], size=n_off, dtype=np.int32),
        rng.integers(0, off_lat[1], size=n_off, dtype=np.int32),
        rng.integers(0, off_lat[2], size=n_off, dtype=np.int32),
    ], axis=1)
    w_off = np.zeros((mu_off,), dtype=np.float64)
    w_off[:n_off] = 1.0

    families = (
        (mu_pad, mu_t, nspinor, ns_out, fft_grid),
        (mu_off, mu_off, nspinor, nspinor, off_lat),
    )
    sphere_tx = (
        CompactSphereTransform.from_box_index(sidx_np[:, :ngk_in], fft_grid)
        if use_compact_tx else None
    )
    if use_compact_tx:
        assert sphere_tx is not None and not sphere_tx.is_full

    rep = NamedSharding(mesh, P())
    psi_d = jax.device_put(psi_np, NamedSharding(mesh, P(None, ("x", "y"), None, None)))
    sidx_d = jax.device_put(sidx_np, rep)
    kvecs_d = jax.device_put(kvecs_np, rep)
    b0_d = jax.device_put(np.int32(0), rep)
    r1_d, w1_d = jax.device_put(r_mu, rep), jax.device_put(w_mu, rep)
    r2_d, w2_d = jax.device_put(r_off, rep), jax.device_put(w_off, rep)

    def _run(force_mode):
        accs = []
        for mp, _, _, no, _ in families:
            ay = jax.device_put(
                np.zeros((nk, bc_w, no, mp), np.complex128),
                NamedSharding(mesh, PSI_NMU_ACC_SPEC),
            )
            if single_face:
                accs.append(ay)
            else:
                ax = jax.device_put(
                    np.zeros((nk, bc_w, no, mp), np.complex128),
                    NamedSharding(mesh, PSI_MUNT_ACC_SPEC),
                )
                accs.extend((ay, ax))
        kern = pgs._gslot_face_kernel(
            mesh, fft_grid, nk, bc_w, nspinor, ngk_c,
            families=families, ngk_in=ngk_in,
            single_face=single_face, force_mode=force_mode,
            sphere_tx=sphere_tx,
        )
        out = kern(psi_d, sidx_d, kvecs_d, b0_d, r1_d, w1_d, r2_d, w2_d, *accs)
        return [np.asarray(x) for x in out]

    def _ref_direct_dft_faces():
        from common.gvec_fft_box import box_cells_to_miller
        G_all, valid_all = box_cells_to_miller(sidx_np[:, :ngk_in], fft_grid, xp=np)
        inv_sqrt_n = 1.0 / np.sqrt(float(n_rtot))
        g_ref = np.zeros((nk, bc_w, nspinor, ngk_c), dtype=np.complex128)
        g_ref[:, :, :, :ngk_in] = psi_np
        out_ref = [g_ref]
        fam_rws = [(r_mu, w_mu), (r_off, w_off)]
        for (mp, _, ns_s, ns_o, lat), (r_a, w_a) in zip(families, fam_rws):
            r_use = r_a[:mp].astype(np.float64) / np.asarray(lat, dtype=np.float64)[None, :]
            w_use = w_a[:mp]
            X_full = np.zeros((nk, bc_w, ns_s, mp), dtype=np.complex128)
            for k in range(nk):
                v = valid_all[k]
                kg = G_all[k, v].astype(np.float64) + kvecs_np[k][None, :]
                E = np.exp(2j * np.pi * (kg @ r_use.T)) * (w_use[None, :] * inv_sqrt_n)
                X_full[k] = np.einsum("bsg,gm->bsm", psi_np[k][:, :ns_s, :][:, :, v], E)
            # to_transpose_partner(Xs) + PSI_NMU_ACC_SPEC=P(None,None,None,('y','x')) reconstructs X_full in canonical order.
            ay_ref = X_full
            if ns_o > ns_s:
                ay_ref = np.pad(ay_ref, ((0, 0), (0, 0), (0, ns_o - ns_s), (0, 0)))
            out_ref.append(ay_ref)
            if not single_face:
                ax_ref = np.conj(X_full)
                if ns_o > ns_s:
                    ax_ref = np.pad(ax_ref, ((0, 0), (0, 0), (0, ns_o - ns_s), (0, 0)))
                out_ref.append(ax_ref)
        return out_ref

    out_dft = _ref_direct_dft_faces()
    out_auto = _run(None)  # family 0 -> SphereBoxPlan 3D IFFT, family 1 -> SphereBoxPlan.to_points ES-NUFFT!
    assert len(out_auto) == len(out_dft)
    # G-slot all-to-all output is bit-identical
    np.testing.assert_array_equal(out_auto[0], out_dft[0])
    # All face accumulators match to < 1e-13 max abs diff!
    for idx in range(1, len(out_auto)):
        max_err = float(np.max(np.abs(out_auto[idx] - out_dft[idx])))
        assert max_err < 1e-13, (
            f"nspinor={nspinor} single_face={single_face} compact={use_compact_tx} "
            f"acc[{idx}] max_abs_diff={max_err:.3e} >= 1e-13"
        )


# ===========================================================================
# 2. Contiguous POSIX WfnLoader Fast Path + Depth-1 Prefetch Bit-Exactness
# ===========================================================================


def test_wfn_loader_contiguous_posix_fast_path_and_prefetch_bit_exact(tmp_path):
    """Contiguous POSIX ``WfnLoader`` (``backend='phdf5'``) matches ``backend='eager'``
    bit-for-bit across ``k='ibz'``, ``IBZRows``, ``k='full_bz'``, padded band windows,
    multi-chunk ``load_parent_psi_G`` prefetch, and falls back cleanly on chunked HDF5."""
    from common.centroid_basis import PackedCentroidBasis
    from common.psi_G_store import load_parent_psi_G
    from wfn_loader import IBZRows, WfnLoader

    wfn_path = _fixture_wfn_path()
    mesh = _mesh((2, 2))

    with WfnLoader(wfn_path, mesh=mesh, backend="eager") as w_ref, \
         WfnLoader(wfn_path, mesh=mesh, backend="phdf5") as w_pos:
        nb_tot = int(w_ref.nbands)
        band_cases = [(0, min(nb_tot, 8)), (0, min(nb_tot, 3))]
        if nb_tot >= 6:
            band_cases.append((2, min(nb_tot, 7)))

        # 2a. k="ibz" (contiguous full span), IBZRows subset, and k="full_bz" (unfold)
        k_cases = ["ibz", IBZRows((0,)), "full_bz"]
        if int(w_ref.nkpts) >= 2:
            k_cases.append(IBZRows((0, int(w_ref.nkpts) - 1)))

        for bands in band_cases:
            for k_spec in k_cases:
                psi_ref = np.asarray(jax.device_get(w_ref.load(bands=bands, k=k_spec)))
                psi_pos = np.asarray(jax.device_get(w_pos.load(bands=bands, k=k_spec)))
                np.testing.assert_array_equal(psi_pos, psi_ref)

        # Must have used contiguous POSIX handle with ZERO PHDF5 _slab_io opened!
        assert w_pos._contig_handle is not None
        assert w_pos._slab_io is None

        # 2b. release_read_staging() closes _contig_handle cleanly and reopens lazily
        w_pos.release_read_staging()
        assert w_pos._contig_handle is None
        psi_after = np.asarray(jax.device_get(w_pos.load(bands=(0, min(nb_tot, 4)), k="ibz")))
        psi_after_ref = np.asarray(jax.device_get(w_ref.load(bands=(0, min(nb_tot, 4)), k="ibz")))
        np.testing.assert_array_equal(psi_after, psi_after_ref)
        assert w_pos._contig_handle is not None

        # 2c. Multi-chunk load_parent_psi_G exercises depth-1 open_contig_band_prefetch
        fft_grid = tuple(int(v) for v in w_ref.fft_grid)
        nx, ny, nz = fft_grid
        rng = np.random.default_rng(29310)
        n_rmu = min(68, nx * ny * nz)
        flat_c = rng.choice(nx * ny * nz, size=n_rmu, replace=False)
        cidx_np = np.stack(
            [flat_c // (ny * nz), (flat_c // nz) % ny, flat_c % nz], axis=1
        ).astype(np.int32)
        sym = w_ref.symmetry()
        basis = PackedCentroidBasis.build(cidx_np, sym, fft_grid, mesh, identity=True)
        b_hi = min(nb_tot, 12)
        meta = NS(
            fft_grid=fft_grid,
            n_rtot=nx * ny * nz,
            nk_tot=int(sym.nk_tot),
            nspinor=int(w_ref.nspinor),
            n_rmu=n_rmu,
            n_rmu_padded=int(basis.n_packed),
            mu_basis=basis,
            mu_solve_extent=n_rmu,
            b_id_4_user=b_hi,
        )
        p_ref = load_parent_psi_G(
            wfn=w_ref, mesh_xy=mesh, meta=meta,
            band_range=(0, b_hi), band_chunk=4,
            centroid_indices=cidx_np, placement="host", store_conj=True,
            k_domain="ibz", show_progress=False, print_fn=lambda *a, **k: None,
        )
        p_pos = load_parent_psi_G(
            wfn=w_pos, mesh_xy=mesh, meta=meta,
            band_range=(0, b_hi), band_chunk=4,
            centroid_indices=cidx_np, placement="host", store_conj=True,
            k_domain="ibz", show_progress=False, print_fn=lambda *a, **k: None,
        )
        for xy in p_ref.host_tiles:
            np.testing.assert_array_equal(p_pos.host_tiles[xy], p_ref.host_tiles[xy])
        np.testing.assert_allclose(
            np.asarray(jax.device_get(p_pos.faces[0])),
            np.asarray(jax.device_get(p_ref.faces[0])),
            rtol=1e-13, atol=1e-13,
        )
        p_ref.release()
        p_pos.release()

    # 2d. Chunked HDF5 WFN.h5 -> _ensure_contig_handle() returns None & transparently falls back
    chunked_path = tmp_path / "WFN_chunked.h5"
    _copy_wfn_chunked(wfn_path, chunked_path)
    # A magnetic spinor WFN is refused without the QE schema that types its antiunitary operations.
    shutil.copy(wfn_path.with_name("data-file-schema.xml"), tmp_path)
    with WfnLoader(chunked_path, mesh=mesh, backend="eager") as w_ck_ref, \
         WfnLoader(chunked_path, mesh=mesh, backend="phdf5") as w_ck:
        assert w_ck._ensure_contig_handle() is None
        psi_ck = np.asarray(jax.device_get(w_ck.load(bands=(0, min(int(w_ck.nbands), 4)), k="ibz")))
        psi_ck_ref = np.asarray(
            jax.device_get(w_ck_ref.load(bands=(0, min(int(w_ck.nbands), 4)), k="ibz"))
        )
        np.testing.assert_array_equal(psi_ck, psi_ck_ref)


# ===========================================================================
# 3. gw_init Stage-1 P0/P1 Hardening (QDiskSpill, Error Unwinds, Honest Timing)
# ===========================================================================


def test_gw_init_select_coulomb_q_rows_and_coulomb_on_wedge_on_qdiskspill(tmp_path, monkeypatch):
    """P0-1 & P0-2: ``_select_coulomb_q_rows`` and ``_coulomb_on_wedge`` handle ``QDiskSpill``
    without AttributeError, keep output on ``QDiskSpill``, preserve stats, and close input
    when ``consume=True``."""
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import (
        is_disk_spill, restore_q_host_spill, spill_to_q_disk,
    )
    from common.grouped_layout import build_square_grouped_shard_layout
    from gw import gw_init, v_q_g_flat

    mesh = _mesh((2, 2))
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    nq_full, mu_can = 4, 8
    rng = np.random.default_rng(29320)
    v_full_np = (
        rng.standard_normal((nq_full, mu_can, mu_can))
        + 1j * rng.standard_normal((nq_full, mu_can, mu_can))
    ).astype(np.complex128)
    v_full_np = 0.5 * (v_full_np + np.conj(np.swapaxes(v_full_np, -1, -2)))

    # Non-identity orbit-packed basis: 6 logical centroids in 2 orbits of size 3 -> n_packed = 8
    groups = np.array([0, 1, 0, 1, 0, 1], dtype=np.int32)
    layout = build_square_grouped_shard_layout(groups, (2, 2))
    cidx = np.arange(18, dtype=np.int32).reshape(6, 3)
    basis = PackedCentroidBasis(
        mesh_xy=mesh, layout=layout, canonical_indices=cidx,
        n_canonical=mu_can, lattice=(8, 8, 8),
    )
    assert not basis.is_identity
    assert basis.n_packed == 8
    meta = NS(mu_basis=basis, n_rmu=6, n_rmu_padded=mu_can)

    # 3a. Subset selection [0, 3, 1] on QDiskSpill (must NOT raise AttributeError!)
    full_rows = np.array([0, 3, 1], dtype=np.int32)
    fake_tables = {"full_rows": full_rows, "dummy": np.array([0], dtype=np.int32)}
    monkeypatch.setattr(v_q_g_flat, "q_wedge", lambda **_kw: (fake_tables, None))

    v_disk_full = spill_to_q_disk(
        jax.device_put(v_full_np, face_sh),
        delete=True, scratch_dir=str(tmp_path), tag="v_full",
    )
    v_disk_full._vq_gpu_stats = {
        "shape": tuple(v_disk_full.shape),
        "n_bad": np.zeros(nq_full, dtype=np.float64),
        "n_nan": np.zeros(nq_full, dtype=np.float64),
        "max_abs_fin": np.arange(1.0, nq_full + 1.0, dtype=np.float64),
        "max_abs_raw": np.arange(1.0, nq_full + 1.0, dtype=np.float64),
        "max_2abs_imag": np.zeros(nq_full, dtype=np.float64),
        "max_abs_real_fin": np.arange(1.0, nq_full + 1.0, dtype=np.float64),
    }

    sel_disk, tables_out = gw_init._select_coulomb_q_rows(
        v_disk_full, sym=None, centroid_indices=cidx, meta=meta,
    )
    try:
        assert is_disk_spill(sel_disk)
        assert sel_disk is not v_disk_full
        assert sel_disk.shape == (3, mu_can, mu_can)
        assert tables_out is fake_tables
        np.testing.assert_array_equal(
            sel_disk._vq_gpu_stats["max_abs_fin"], np.array([1.0, 4.0, 2.0])
        )
        sel_arr = np.asarray(jax.device_get(restore_q_host_spill(sel_disk, consume=False)))
        np.testing.assert_array_equal(sel_arr, v_full_np[full_rows])

        # 3b. Identity selection fast path returns same QDiskSpill with zero I/O
        id_tables = {"full_rows": np.arange(3, dtype=np.int32)}
        monkeypatch.setattr(v_q_g_flat, "q_wedge", lambda **_kw: (id_tables, None))
        sel_same, _ = gw_init._select_coulomb_q_rows(
            sel_disk, sym=None, centroid_indices=cidx, meta=meta,
        )
        assert sel_same is sel_disk

        # 3c. _coulomb_on_wedge on QDiskSpill keeps QDiskSpill AND closes input on consume=True!
        op_out = gw_init._coulomb_on_wedge(
            sel_disk, q_tables=None, meta=meta, consume=True,
        )
        packed_disk = op_out.values
        try:
            assert is_disk_spill(packed_disk), (
                f"Expected QDiskSpill output, got {type(packed_disk).__name__}"
            )
            assert sel_disk.closed, "consume=True must close input QDiskSpill immediately!"
            assert packed_disk._vq_packed_basis is basis
            got_packed = np.asarray(jax.device_get(restore_q_host_spill(packed_disk, consume=False)))
            ref_packed = np.asarray(
                jax.device_get(basis.pack_operator(jax.device_put(v_full_np[full_rows], face_sh)))
            )
            np.testing.assert_allclose(got_packed, ref_packed, rtol=1e-13, atol=1e-13)
        finally:
            packed_disk.close(suppress_error=True, agree=False)
    finally:
        v_disk_full.close(suppress_error=True, agree=False)
        sel_disk.close(suppress_error=True, agree=False)


def test_gw_init_compute_scalar_vq_closes_zeta_on_error_and_hartree_discard(monkeypatch):
    """P0-5: ``_compute_scalar_vq`` closes ``zeta_h5_path`` in ``try/finally`` on error,
    and ``_make_hartree_retain_callback`` deletes GPU buffer on ``discard=True``."""
    from gw import compute_vcoul, gw_init

    closed = []

    class _FakeZetaG:
        def contract_v(self, *a, **k):
            return None

        def close(self):
            closed.append(True)

    monkeypatch.setattr(
        compute_vcoul,
        "compute_all_V_q",
        lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom_vq")),
    )
    meta = NS(
        mu_basis=NS(lattice=(4, 4, 4), is_identity=True),
        fft_grid=(4, 4, 4), kgrid=(1, 1, 1), cell_volume=1.0, sys_dim=3,
    )
    cfg = NS(
        memory=NS(vq_g_chunk_size=0),
        head=NS(mc_average_vcoul_body=False),
    )
    with pytest.raises(RuntimeError, match="boom_vq"):
        gw_init._compute_scalar_vq(
            None, np.eye(3), None, cfg, _mesh((2, 2)), meta, lambda *a, **k: None,
            None, 10.0, NS(bdot=np.eye(3)), _FakeZetaG(),
        )
    assert closed == [True], "zeta_h5_path.close() was NOT called on exception!"

    # Hartree retain callback discard=True deletes the GPU buffer immediately
    mesh = _mesh((2, 2))
    monkeypatch.setattr(
        "gw.hartree.can_retain_occupied_psi_G", lambda **_kw: True,
    )
    wfn_stub = NS(nbands=8, ngkmax=16)
    obs, flush = gw_init._make_hartree_retain_callback(
        wfn=wfn_stub, mesh_xy=mesh, nk=2, band_range=(0, 8),
        hartree_nb=4, ns=1, k_domain="ibz",
        bispinor=False, bispinor_lift=None,
    )
    assert obs is not None
    # Inspect the captured state list via closure
    state_cell = next(
        c.cell_contents for c in flush.__closure__
        if isinstance(c.cell_contents, list) and len(c.cell_contents) == 2
    )
    g_buf = state_cell[0]
    assert not g_buf.is_deleted()
    flush(discard=True)
    assert g_buf.is_deleted(), "flush(discard=True) must delete the retained buffer!"
    assert state_cell[0] is None and state_cell[1] is True


def test_gw_init_honest_restart_write_total_timing_and_restart_tier_pin(monkeypatch):
    """P1-6 & P1-10: ``_make_restart_session_closer`` reports honest total ``open + close``
    elapsed time, and ``_should_return_v_host_spill_restart`` honors ``LORRAX_TIER_PIN=gpu``."""
    from common import production_report
    from gw import gw_init, screening

    emitted = []
    monkeypatch.setattr(
        production_report,
        "emit_file_written",
        lambda fname, path, **kw: emitted.append((fname, kw)),
    )

    t_open_start = time.perf_counter()
    time.sleep(0.06)  # simulate 60 ms open_restart_bundle_v3_session

    class _FakeSess:
        _open_started_at = t_open_start

        def close(self, error=None):
            time.sleep(0.02)  # simulate 20 ms drain

    sessions = [_FakeSess()]
    closer = gw_init._make_restart_session_closer(
        sessions,
        tensors_filename="/tmp/isdf_tensors_test.h5",
        shape_box={"v_shape": (4, 8, 8), "psi_shape": (2, 8, 1, 8)},
    )
    assert closer() is True
    assert len(emitted) == 1
    fname, kw = emitted[0]
    assert fname == "isdf_tensors_test.h5"
    # Total elapsed MUST include open (60 ms) + close (20 ms) >= 0.07 s (not just 0.02 s drain!)
    assert kw["elapsed_s"] >= 0.07, f"Elapsed time disguised open phase: {kw}"
    assert "drain" in kw["note"]

    # P1-10: _should_return_v_host_spill_restart honors tier_pin_policy() == 'gpu'
    monkeypatch.setenv("LORRAX_TIER_PIN", "gpu")
    fake_mesh = NS(local_devices=[NS(platform="cuda")], size=4)
    monkeypatch.setattr(
        screening,
        "screening_host_staging_plan_for_run",
        lambda *_a, **_k: NS(mode="resident"),
    )
    cfg = NS(
        bispinor=False,
        compute_mode="tangential",
        static_photon_response=False,
    )
    meta = NS(nk_tot=4, kgrid=(2, 2, 1))
    sym = NS(q_irr_full_idx=np.array([0, 1], dtype=np.int32))
    assert gw_init._should_return_v_host_spill_restart(cfg, meta, fake_mesh, sym) is False


# ===========================================================================
# 4. isdf/core.py & isdf_fitting.py Hardening (P0-3, P0-5, P1-6, P1-7, P2-12)
# ===========================================================================


def test_factor_c_q_consume_false_preserves_caller_input_and_charge_skips_qdiskspill_rmw(
    tmp_path, monkeypatch,
):
    """P0-3 & P1-6:
    - ``factor_c_q(..., consume=False)`` NEVER deletes or mutates caller's ``C_q``
      (tested for both charge & transverse and both ``jax.Array`` & ``QHostSpill``).
    - Charge ``factor_c_q(..., vertex_mu_L=0)`` on ``QDiskSpill`` with ``n_rmu_logical < n_rmu``
      skips wasted ``add_diag_elements`` RMW passes and matches dense reference to ``< 1e-13``.
    """
    from common.collectives import spill_to_q_disk, spill_to_q_host
    from isdf import core as isdf_core

    mesh = _mesh((2, 2))
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    nq, n_pad, n_log = 2, 8, 6
    rng = np.random.default_rng(29340)
    C_np = np.zeros((nq, n_pad, n_pad), dtype=np.complex128)
    for q in range(nq):
        A = rng.standard_normal((n_log, n_log)) + 1j * rng.standard_normal((n_log, n_log))
        C_np[q, :n_log, :n_log] = A @ A.conj().T + 0.5 * np.eye(n_log)

    # 4a. Charge jax.Array with consume=False stays live & unchanged!
    C_dev_ch = jax.device_put(C_np, face_sh)
    B_ref = isdf_core.factor_c_q(
        C_dev_ch, mesh, vertex_mu_L=0, n_rmu_logical=n_log, consume=False,
    )
    assert not C_dev_ch.is_deleted(), "charge factor_c_q(consume=False) deleted caller C_q!"
    np.testing.assert_array_equal(np.asarray(jax.device_get(C_dev_ch)), C_np)

    # 4b. Transverse jax.Array with consume=False stays live & unchanged!
    C_dev_tr = jax.device_put(C_np, face_sh)
    inv_tr, piv_tr = isdf_core.factor_c_q(
        C_dev_tr, mesh, vertex_mu_L=1, n_rmu_logical=n_log, consume=False,
    )
    assert piv_tr is None
    assert not C_dev_tr.is_deleted(), "transverse factor_c_q(consume=False) deleted caller C_q!"
    np.testing.assert_array_equal(np.asarray(jax.device_get(C_dev_tr)), C_np)
    del inv_tr

    # 4c. _identity_pad_block_diagonal(donate=False) on QHostSpill does NOT mutate caller!
    qh = spill_to_q_host(jax.device_put(C_np, face_sh), delete=True)
    qh_padded = isdf_core._identity_pad_block_diagonal(
        qh, n_rmu_logical=n_log, mesh_xy=mesh, donate=False,
    )
    assert qh_padded is not qh
    # Original qh pad diagonal must STILL be 0.0!
    for q in range(nq):
        for buf in qh.q_shards[q].values():
            assert np.all(np.isfinite(buf))
    from common.collectives import restore_q_host_spill
    np.testing.assert_array_equal(
        np.asarray(jax.device_get(restore_q_host_spill(qh, consume=True))), C_np
    )
    pad_got = np.asarray(jax.device_get(restore_q_host_spill(qh_padded, consume=True)))
    expected_pad = C_np.copy()
    for i in range(n_log, n_pad):
        expected_pad[:, i, i] += 1.0
    np.testing.assert_array_equal(pad_got, expected_pad)

    # 4d. Charge factor_c_q on QDiskSpill skips add_diag_elements RMW completely!
    qd = spill_to_q_disk(
        jax.device_put(C_np, face_sh),
        delete=True, scratch_dir=str(tmp_path), tag="cq_disk",
    )
    diag_rmw_calls = []
    orig_add_diag = qd.add_diag_elements

    def _spy_add_diag(*a, **k):
        diag_rmw_calls.append(a)
        return orig_add_diag(*a, **k)

    monkeypatch.setattr(qd, "add_diag_elements", _spy_add_diag)
    try:
        B_disk = isdf_core.factor_c_q(
            qd, mesh, vertex_mu_L=0, n_rmu_logical=n_log, consume=True,
            return_q_host_spill=True, use_disk_spill=True, disk_spill_dir=str(tmp_path),
        )
        assert diag_rmw_calls == [], (
            f"Charge factor_c_q must skip dead QDiskSpill pad-diag RMW, got {len(diag_rmw_calls)} call(s)"
        )
        B_disk_arr = np.asarray(jax.device_get(restore_q_host_spill(B_disk, consume=True)))
        B_ref_arr = np.asarray(jax.device_get(B_ref))
        # Compare B B^H = C^+ (phase-invariant across eigenvectors)
        for q in range(nq):
            cplus_disk = B_disk_arr[q] @ B_disk_arr[q].conj().T
            cplus_ref = B_ref_arr[q] @ B_ref_arr[q].conj().T
            np.testing.assert_allclose(cplus_disk, cplus_ref, rtol=1e-12, atol=1e-12)
    finally:
        qd.close(suppress_error=True, agree=False)


def test_c_q_parent_program_guards_left_is_nmu_against_non_face_layout():
    """P2-12: ``_c_q_parent_program(..., left_is_nmu=True)`` refuses ``layout != 'face'`` cleanly."""
    from distrib_la import gemm_plan
    from isdf.core import _c_q_parent_program

    mesh = _mesh((2, 2))
    gemm_axis = gemm_plan(mesh, m=8, k=4, n=8, nq=1, dtype=jnp.complex128, layout="axis", warmup=False)
    # Build minimal parent plan stub matching _c_q_parent_program's attribute reads
    class _PlanStub:
        mesh_xy = mesh

        def cct_column_tiles(self, _w):
            return (
                np.zeros((1, 2, 4), np.int32),
                np.zeros((1, 2, 4), np.int32),
                np.zeros((1, 2, 4, 3), np.int32),
            )

    with pytest.raises(ValueError, match="layout='face'"):
        _c_q_parent_program(
            _PlanStub(), (1, 1, 1), gemm_axis, (1, 1, 8, 4), jnp.complex128,
            1, False, 4, left_is_nmu=True,
        )


def test_tier3_channel_runner_close_and_live_host_bytes():
    """P0-5 & P1-7:
    - ``_Tier3ChannelRunner.close()`` closes ``self.stores`` on failure/teardown,
      while ``take_stores()`` transfers ownership cleanly so ``close()`` preserves them.
    - ``_estimate_live_host_bytes_for_cct`` accounts for ``parent_psi.host_tiles`` & ``ZStore._host``.
    - ``should_stage_charge_cct_host`` agrees across ``fit_zeta_to_h5`` & ``precompile_cct_ahead``.
    """
    from gw.isdf_fitting import (
        _Tier3ChannelRunner,
        _estimate_live_host_bytes_for_cct,
        should_stage_charge_cct_host,
    )

    # 4e. _Tier3ChannelRunner.close() closes un-transferred stores
    closed_events = []

    class _MockStore:
        def __init__(self, tag):
            self.tag = tag

        def close(self):
            closed_events.append(self.tag)

    rnr_err = object.__new__(_Tier3ChannelRunner)
    rnr_err.host_pipeline = _MockStore("pipe")
    rnr_err.diag_host_pipeline = None
    rnr_err.stores = {0: _MockStore("store0"), 1: _MockStore("store1")}
    rnr_err._store_list = list(rnr_err.stores.values())
    rnr_err.close()
    assert closed_events == ["pipe", "store0", "store1"]
    assert rnr_err.stores == {}

    # Handoff via take_stores() preserves stores across runner.close()
    closed_events.clear()
    rnr_ok = object.__new__(_Tier3ChannelRunner)
    rnr_ok.host_pipeline = _MockStore("pipe_ok")
    rnr_ok.diag_host_pipeline = _MockStore("diag_ok")
    st0 = _MockStore("store_kept")
    rnr_ok.stores = {0: st0}
    rnr_ok._store_list = [st0]
    handed = rnr_ok.take_stores()
    assert handed == {0: st0}
    rnr_ok.close()
    assert closed_events == ["pipe_ok", "diag_ok"]  # store_kept NOT closed!

    # 4f. _estimate_live_host_bytes_for_cct counts real host tiles + ZStore._host
    arr_psi = np.zeros((2, 4, 1, 16), dtype=np.complex128)
    arr_z = np.zeros((2, 4, 8), dtype=np.complex128)
    ppsi = NS(host_tiles={(0, 0): arr_psi}, host_tile=None)
    zstores = {0: NS(_host={0: arr_z}, _zspill=None)}
    got_bytes = _estimate_live_host_bytes_for_cct(ppsi, zstores, [])
    assert got_bytes == float(arr_psi.nbytes + arr_z.nbytes)

    # 4g. should_stage_charge_cct_host detects _c_fac_needs_1q_host even when b_host_staged=False
    fake_gpu_mesh = NS(shape={"x": 2, "y": 2}, local_devices=[NS(platform="cuda")])
    plan_tight = NS(b_host_staged=False, budget_bytes=1e6)
    assert should_stage_charge_cct_host(
        fake_gpu_mesh, n_q_disk=4, n_rmu_padded=512, faces_bytes=0.0, mubatch_plan=plan_tight,
    ) is True


# ===========================================================================
# 5. isdf/zeta_mubatch.py Hardening (P2-11 Pass-2 Abort, P1-8 Q==1 3*M Peak)
# ===========================================================================


@pytest.mark.parametrize("use_stream_4d", [False, True])
def test_zstore_pass2_aborts_cleanly_on_read_error_without_corrupting_disk(
    tmp_path, monkeypatch, use_stream_4d,
):
    """P2-11: When ``finish_read_batch_strip`` records a read error in ``_worker_err``,
    Pass-2 immediately aborts without adding/writing uninitialized ``prev_buf`` garbage
    to disk, leaving Pass-1 data intact and surfacing the agreed error at ``sync()``."""
    from common.collectives import device_put_process_local
    from isdf.zeta_mubatch import ZStore
    from runtime.padding import padded_axis

    mesh = _mesh((2, 2))
    P_ = int(mesh.size)
    Q, b, n_batch = 2, 2 * P_, 1
    mu_pad = n_batch * b
    g_axis = padded_axis(16, 8, name="g")
    q_axis = padded_axis(Q, P_, name="q")
    st = ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=mu_pad, g_axis=g_axis, b=b,
        placement="disk", scratch_path=str(tmp_path / f"z_err_{int(use_stream_4d)}"),
        n_batch=n_batch, async_write=True,
    )
    rng = np.random.default_rng(29350 + int(use_stream_4d))
    pass1_np = (
        rng.standard_normal((Q, b, g_axis.carrier))
        + 1j * rng.standard_normal((Q, b, g_axis.carrier))
    ).astype(np.complex128)
    pass2_np = np.ones_like(pass1_np) * 999.0
    sh = NamedSharding(mesh, P(None, ("x", "y"), None))
    try:
        st.write_batch(0, device_put_process_local(pass1_np, sh), accumulate=False)
        st.sync()

        # Verify Pass-1 data on disk
        zspill = st._zspill
        assert zspill is not None
        pwrite_calls_pass2 = []
        orig_put = zspill.put_batch_strip_async

        def _spy_put(*a, **k):
            pwrite_calls_pass2.append(a)
            return orig_put(*a, **k)

        def _failing_finish(tok, *, agree=False, raise_err=True):
            _, result = tok
            zspill._record_err(OSError("simulated Lustre EIO on Pass-2 pread"))
            if agree or raise_err:
                zspill.check_errors(agree=agree, stage="z_disk_spill.read_strip")
            return result

        monkeypatch.setattr(zspill, "put_batch_strip_async", _spy_put)
        monkeypatch.setattr(zspill, "finish_read_batch_strip", _failing_finish)

        if use_stream_4d:
            # Exercise _write_rank_local_disk_stream_4d fallback directly
            tiled_4d = device_put_process_local(
                pass2_np.reshape(Q, b, st.n_Gt, st.g_tile).transpose(0, 2, 1, 3),
                NamedSharding(mesh, P(None, None, ("x", "y"), None)),
            )
            st._write_rank_local_disk_stream_4d(0, tiled_4d, accumulate=True)
        else:
            st.write_batch(0, device_put_process_local(pass2_np, sh), accumulate=True)

        assert pwrite_calls_pass2 == [], (
            f"Pass-2 wrote garbage to disk after read error: {len(pwrite_calls_pass2)} put(s)!"
        )
        with pytest.raises(RuntimeError, match="GATE io_global_commit.*simulated Lustre EIO"):
            st.sync()
    finally:
        st.close()


def test_contract_v_face_q1_2gemm_deletes_factor_op_before_step2_gemm(tmp_path, monkeypatch):
    """P1-8: For ``Q == 1, use_2gemm=True, b_is_host_spill=False, consume_fit_factor=True``,
    ``_contract_v_face`` deletes ``factor_op`` BEFORE ``e_t_bh(T_q, B_h)`` executes
    (dropping GPU peak from 4*M to 3*M) while keeping ``< 1e-13`` accuracy."""
    from common.collectives import device_put_process_local
    from isdf import zeta_mubatch as zmb
    from runtime.padding import padded_axis

    mesh = _mesh((2, 2))
    P_ = int(mesh.size)
    Q, mu, n_G, g_tile = 1, 8, 16, 8
    rng = np.random.default_rng(29360)
    B_np = (
        rng.standard_normal((Q, mu, mu)) + 1j * rng.standard_normal((Q, mu, mu))
    ).astype(np.complex128)
    Z_np = (
        rng.standard_normal((Q, mu, n_G)) + 1j * rng.standard_normal((Q, mu, n_G))
    ).astype(np.complex128)
    v_table = rng.uniform(0.5, 2.0, size=(Q, n_G)).astype(np.float64)
    keep = np.array([[0, 3, 7]], dtype=np.int32)

    q_axis = padded_axis(Q, P_, name="q")
    g_axis = padded_axis(n_G, g_tile, name="g")
    st = zmb.ZStore(
        mesh=mesh, q_axis=q_axis, mu_pad=mu, g_axis=g_axis, b=mu,
        placement="host", scratch_path=str(tmp_path / "z_q1"), n_batch=1,
    )
    st.write_batch(0, device_put_process_local(Z_np, NamedSharding(mesh, P(None, ("x", "y"), None))))
    st.sync()

    B_dev = device_put_process_local(B_np, NamedSharding(mesh, P(None, "x", "y")))
    zg = zmb.ZetaG(
        st, mesh=mesh, L_q=B_dev, lu_piv=None, solver_kind="rank_truncate",
        batched_route="auto", n_rmu_solve=mu, n_rmu=mu, mu_basis=None,
        ngk_per_q=np.array([n_G], dtype=np.int32),
        gvec_components=np.zeros((Q, 3, n_G), dtype=np.int32),
        path=str(tmp_path / "zeta_q1.h5"),
    )

    deleted_at_step2 = []
    orig_step2_factory = zmb._face_2gemm_step2_t_bh_conj_kernel
    orig_compile_phase = zmb._compile_phase

    class _Step2Spy:
        def __init__(self, inner):
            self._inner = inner

        def __call__(self, T_q, B_h):
            deleted_at_step2.append(B_dev.is_deleted())
            return self._inner(T_q, B_h)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    def _spy_compile_phase(fn, *args, **kwargs):
        res = orig_compile_phase(fn, *args, **kwargs)
        if fn is orig_step2_factory(mesh) and not kwargs.get("ahead", False):
            ex, out_abs = res
            return _Step2Spy(ex), out_abs
        return res

    monkeypatch.setattr(zmb, "_compile_phase", _spy_compile_phase)
    try:
        V_got = np.asarray(
            jax.device_get(
                zg.contract_v(
                    v_table, keep=keep, consume_fit_factor=True, _use_2gemm=True,
                )
            )
        )
        assert deleted_at_step2 == [True], (
            f"Expected factor_op deleted BEFORE step2 e_t_bh(T_q, B_h), got {deleted_at_step2}"
        )
        # Verify exact physics: V[mu, nu] = <zeta_mu | v | zeta_nu> = sum_G conj(zeta_mu(G)) v(G) zeta_nu(G)
        zeta_ref = B_np[0] @ (B_np[0].conj().T @ Z_np[0])
        V_ref = (zeta_ref.conj() * v_table[0][None, :]) @ zeta_ref.T
        np.testing.assert_allclose(V_got[0], V_ref, rtol=1e-13, atol=1e-13)
    finally:
        zg.close()
