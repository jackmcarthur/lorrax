"""Unit tests for Wave 3B-2: zeta-free vq_interp/exciton_bands/kgrid_fine and canonical 1.0 BSE file families."""
from __future__ import annotations

import json
from pathlib import Path

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _cpu_mesh_2x2() -> Mesh:
    devs = jax.devices("cpu")
    assert len(devs) >= 4, f"Expected >= 4 CPU devices, got {len(devs)}"
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _write_minimal_wfn_h5(
    path: Path,
    *,
    bvec_phys: np.ndarray,
    cell_volume: float,
    kgrid: tuple[int, int, int],
    fft_grid: tuple[int, int, int],
    sym_matrices: np.ndarray,
    nbands: int = 4,
    nelec: int = 2,
) -> None:
    """Create a minimal BGW-format WFN.h5 suitable for mf_header + dipole basis checks."""
    blat = 1.0
    bvec = np.asarray(bvec_phys, dtype=np.float64) / blat
    avec = 2.0 * np.pi * np.linalg.inv(bvec_phys).T
    adot = avec @ avec.T
    bdot = bvec_phys @ bvec_phys.T
    nk = int(np.prod(kgrid))
    idx = np.stack(np.unravel_index(np.arange(nk), kgrid), axis=-1).astype(np.float64)
    rk = idx / np.asarray(kgrid, dtype=np.float64)[None, :]
    ntran = int(sym_matrices.shape[0])
    mtrx = np.zeros((48, 3, 3), dtype=np.int32)
    mtrx[:ntran] = sym_matrices
    with h5py.File(path, "w") as f:
        mh = f.create_group("mf_header")
        mh.create_dataset("versionnumber", data=np.int32(1))
        mh.create_dataset("flavor", data=np.int32(2))
        kp = mh.create_group("kpoints")
        kp.create_dataset("nspin", data=np.int32(1))
        kp.create_dataset("nspinor", data=np.int32(1))
        kp.create_dataset("nrk", data=np.int32(nk))
        kp.create_dataset("mnband", data=np.int32(nbands))
        kp.create_dataset("ngkmax", data=np.int32(8))
        kp.create_dataset("ecutwfc", data=np.float64(16.0))
        kp.create_dataset("kgrid", data=np.asarray(kgrid, dtype=np.int32))
        kp.create_dataset("shift", data=np.zeros(3, dtype=np.float64))
        kp.create_dataset("ngk", data=np.full(nk, 8, dtype=np.int32))
        kp.create_dataset("ifmin", data=np.ones((1, nk), dtype=np.int32))
        kp.create_dataset("ifmax", data=np.full((1, nk), nelec, dtype=np.int32))
        kp.create_dataset("w", data=np.full(nk, 1.0 / nk, dtype=np.float64))
        kp.create_dataset("rk", data=rk)
        kp.create_dataset("el", data=np.linspace(-1.0, 1.0, nk * nbands).reshape(1, nk, nbands))
        kp.create_dataset("occ", data=(np.arange(nbands)[None, None, :] < nelec).astype(np.float64) * np.ones((1, nk, 1)))
        gs = mh.create_group("gspace")
        gs.create_dataset("ng", data=np.int32(8))
        gs.create_dataset("ecutrho", data=np.float64(64.0))
        gs.create_dataset("FFTgrid", data=np.asarray(fft_grid, dtype=np.int32))
        sym = mh.create_group("symmetry")
        sym.create_dataset("ntran", data=np.int32(ntran))
        sym.create_dataset("cell_symmetry", data=np.int32(0))
        sym.create_dataset("mtrx", data=mtrx)
        sym.create_dataset("tnp", data=np.zeros((48, 3), dtype=np.float64))
        cr = mh.create_group("crystal")
        cr.create_dataset("celvol", data=np.float64(cell_volume))
        cr.create_dataset("recvol", data=np.float64((2.0 * np.pi) ** 3 / cell_volume))
        cr.create_dataset("alat", data=np.float64(1.0))
        cr.create_dataset("blat", data=np.float64(blat))
        cr.create_dataset("nat", data=np.int32(1))
        cr.create_dataset("avec", data=avec)
        cr.create_dataset("bvec", data=bvec)
        cr.create_dataset("adot", data=adot)
        cr.create_dataset("bdot", data=bdot)
        cr.create_dataset("atyp", data=np.array([14], dtype=np.int32))
        cr.create_dataset("apos", data=np.zeros((1, 3), dtype=np.float64))


def _write_legacy_zeta_q_h5(
    path: Path,
    *,
    zg_full: np.ndarray,
    gvec_sphere: np.ndarray,
    ngk_per_q: np.ndarray,
    q_frac: np.ndarray,
    bvec_phys: np.ndarray,
    cell_volume: float,
    kgrid: tuple[int, int, int],
    fft_grid: tuple[int, int, int],
    r_mu_fft_idx: np.ndarray,
    sym_matrices: np.ndarray,
    zeta_cutoff_ry: float,
    fit_provenance: dict,
) -> None:
    """Create a complete G_flat legacy zeta_q.h5 matching ZetaLoader's format."""
    blat = 1.0
    bvec = np.asarray(bvec_phys, dtype=np.float64) / blat
    avec = 2.0 * np.pi * np.linalg.inv(bvec_phys).T
    adot = avec @ avec.T
    bdot = bvec_phys @ bvec_phys.T
    nq = int(zg_full.shape[0])
    ntran = int(sym_matrices.shape[0])
    mtrx = np.zeros((48, 3, 3), dtype=np.int32)
    mtrx[:ntran] = sym_matrices
    with h5py.File(path, "w") as f:
        f.create_dataset("commit_state", data=np.int32(1))
        mh = f.create_group("mf_header")
        mh.create_dataset("versionnumber", data=np.int32(1))
        mh.create_dataset("flavor", data=np.int32(2))
        kp = mh.create_group("kpoints")
        kp.create_dataset("nspin", data=np.int32(1))
        kp.create_dataset("nspinor", data=np.int32(1))
        kp.create_dataset("nrk", data=np.int32(nq))
        kp.create_dataset("mnband", data=np.int32(4))
        kp.create_dataset("ngkmax", data=np.int32(zg_full.shape[2]))
        kp.create_dataset("ecutwfc", data=np.float64(zeta_cutoff_ry))
        kp.create_dataset("kgrid", data=np.asarray(kgrid, dtype=np.int32))
        kp.create_dataset("shift", data=np.zeros(3, dtype=np.float64))
        kp.create_dataset("ngk", data=np.asarray(ngk_per_q, dtype=np.int32))
        kp.create_dataset("ifmin", data=np.ones((1, nq), dtype=np.int32))
        kp.create_dataset("ifmax", data=np.full((1, nq), 2, dtype=np.int32))
        kp.create_dataset("w", data=np.full(nq, 1.0 / nq, dtype=np.float64))
        kp.create_dataset("rk", data=np.asarray(q_frac, dtype=np.float64))
        kp.create_dataset("el", data=np.zeros((1, nq, 4), dtype=np.float64))
        kp.create_dataset("occ", data=np.zeros((1, nq, 4), dtype=np.float64))
        gs = mh.create_group("gspace")
        gs.create_dataset("ng", data=np.int32(zg_full.shape[2]))
        gs.create_dataset("ecutrho", data=np.float64(4.0 * zeta_cutoff_ry))
        gs.create_dataset("FFTgrid", data=np.asarray(fft_grid, dtype=np.int32))
        sym = mh.create_group("symmetry")
        sym.create_dataset("ntran", data=np.int32(ntran))
        sym.create_dataset("cell_symmetry", data=np.int32(0))
        sym.create_dataset("mtrx", data=mtrx)
        sym.create_dataset("tnp", data=np.zeros((48, 3), dtype=np.float64))
        cr = mh.create_group("crystal")
        cr.create_dataset("celvol", data=np.float64(cell_volume))
        cr.create_dataset("recvol", data=np.float64((2.0 * np.pi) ** 3 / cell_volume))
        cr.create_dataset("alat", data=np.float64(1.0))
        cr.create_dataset("blat", data=np.float64(blat))
        cr.create_dataset("nat", data=np.int32(1))
        cr.create_dataset("avec", data=avec)
        cr.create_dataset("bvec", data=bvec)
        cr.create_dataset("adot", data=adot)
        cr.create_dataset("bdot", data=bdot)
        cr.create_dataset("atyp", data=np.array([14], dtype=np.int32))
        cr.create_dataset("apos", data=np.zeros((1, 3), dtype=np.float64))

        ih = f.create_group("isdf_header")
        ih.create_dataset("density", data=np.bytes_("charge"))
        ih.create_dataset("vertex_mu_L", data=np.int32(0))
        ih.create_dataset("zeta_layout", data=np.bytes_("G_flat"))
        ih.create_dataset("zeta_is_done", data=np.bool_(True))
        ih.create_dataset("n_rmu", data=np.int32(zg_full.shape[1]))
        ih.create_dataset("zeta_cutoff_ry", data=np.float64(zeta_cutoff_ry))
        cg = ih.create_group("centroids")
        cg.create_dataset("r_mu_fft_idx", data=np.asarray(r_mu_fft_idx, dtype=np.int32))
        cg.create_dataset(
            "r_mu_crystal",
            data=np.asarray(r_mu_fft_idx, dtype=np.float64) / np.asarray(fft_grid, dtype=np.float64)[None, :],
        )
        ih.create_dataset("ngk", data=np.asarray(ngk_per_q, dtype=np.int32))
        ih.create_dataset("gvec_components", data=np.asarray(gvec_sphere, dtype=np.int32))
        ih.create_dataset("fit_provenance", data=np.bytes_(json.dumps(fit_provenance)))
        f.create_dataset("zeta_q_G", data=np.asarray(zg_full, dtype=np.complex128))


def _build_synthetic_2d_slab_fixture(
    tmp_path: Path,
    mesh: Mesh,
    *,
    ibz_mode: bool,
):
    """Build matched 1.0 (zeta-free) and legacy (zeta_q.h5) 2D slab fixtures.

    Uses a 2D square slab (a=5.0 bohr, c=6.0 bohr, kgrid=2x2x1) with C4+TRS
    symmetry on symmetric centroids so IBZ unfolding is exact to machine precision.
    """
    from types import SimpleNamespace
    from bse import vq_interp
    from file_io.restart_bundle import open_restart_bundle_v3_session
    from gw.lr_channels import slab_vq_lr_gset, slab_vq_lr_slots

    a_bohr, c_bohr = 5.0, 6.0
    bvec = np.diag([2.0 * np.pi / a_bohr, 2.0 * np.pi / a_bohr, 2.0 * np.pi / c_bohr])
    avec = np.diag([a_bohr, a_bohr, c_bohr])
    adot = avec @ avec.T
    celvol = float(a_bohr * a_bohr * c_bohr)
    kgrid = (2, 2, 1)
    fft_grid = (12, 12, 12)
    nk = 4
    nb, ns = 4, 1
    n_mu = 4
    # C4-symmetric 4 centroids in the xy plane: (2,0,0), (0,2,0), (10,0,0), (0,10,0)
    r_mu_fft_idx = np.array(
        [[2, 0, 0], [0, 2, 0], [10, 0, 0], [0, 10, 0]],
        dtype=np.int32,
    )
    rmu_frac = r_mu_fft_idx.astype(np.float64) / np.asarray(fft_grid, dtype=np.float64)[None, :]

    # Spatial ops: identity (0) and 90-deg rotation R90 (1): (x,y,z)->(-y,x,z)
    # In BGW convention: S_sp = mtrx.transpose(0, 2, 1); for k: q' = S_sp @ q.
    I3 = np.eye(3, dtype=np.int32)
    R90_k = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int32)
    sym_matrices = np.stack([I3, R90_k.T], axis=0)  # mtrx[s]^T = S_sp[s]
    n_sym_spatial = 2

    # Full-BZ C-order wrapped q: (0,0,0), (0,0.5,0), (0.5,0,0), (0.5,0.5,0)
    q_full = np.array(
        [[0.0, 0.0, 0.0], [0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0]],
        dtype=np.float64,
    )
    # IBZ parents: p=0:(0,0,0), p=1:(0.5,0,0), p=2:(0.5,0.5,0)
    # Full q=1=(0,0.5,0) = R90_k @ (0.5,0,0) -> p=1, s=1
    q_irr = np.array(
        [[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0]],
        dtype=np.float64,
    )
    irr_idx = np.array([0, 1, 1, 2], dtype=np.int32)
    sym_idx = np.array([0, 1, 0, 0], dtype=np.int32)
    # For R90_r: r' = (S_sp^{-1})^T r = R90_k r = (-y, x, z) mod 1:
    # mu=0 (2/12,0) -> (0,2/12) = mu=1; mu=1 -> (-2/12,0) = (10/12,0) = mu=2;
    # mu=2 -> (0,-2/12) = (0,10/12) = mu=3; mu=3 -> (2/12,0) = mu=0.
    # Source map alpha_s(mu): r_{alpha_s(mu)} = S^{-1} r_mu mod 1 ->
    # alpha_1 = [3, 0, 1, 2], L_table: S r_{alpha} - r_mu in Z^3:
    # mu=0: R90(0,10/12) - (2/12,0) = (-10/12, 0) - (2/12, 0) = (-1, 0, 0)
    # mu=1: R90(2/12,0) - (0,2/12) = (0, 0, 0)
    # mu=2: R90(0,2/12) - (10/12,0) = (-2/12,0) - (10/12,0) = (-1, 0, 0)
    # mu=3: R90(10/12,0) - (0,10/12) = (0, 0, 0)
    sym_perm_sp = np.array([[0, 1, 2, 3], [3, 0, 1, 2]], dtype=np.int32)
    sym_perm = np.concatenate([sym_perm_sp, sym_perm_sp], axis=0)
    L_sp = np.zeros((2, n_mu, 3), dtype=np.int32)
    L_sp[1, 0] = [-1, 0, 0]
    L_sp[1, 2] = [-1, 0, 0]
    L_table = np.concatenate([L_sp, L_sp], axis=0)

    # Low-G LR shell (with IBZ closure when ibz_mode) + high-G SR shells far above K2max
    # so v_lr on the extra high-G SR shells is < 1e-16 (clean separation!).
    g_lr, n_z = slab_vq_lr_gset(
        bvec,
        q_irr_frac=(q_irr if ibz_mode else None),
        q_full_frac=(q_full if ibz_mode else None),
        irr_idx=(irr_idx if ibz_mode else None),
        sym_idx=(sym_idx if ibz_mode else None),
        sym_matrices=(sym_matrices if ibz_mode else None),
        n_sym_spatial=(n_sym_spatial if ibz_mode else None),
    )
    # High-G SR shell vectors (invariant under R90_k and inversion, |G|^2 ~ 20 Ry so exp(-K^2/0.36) < 1e-24)
    g_sr_extra = np.array(
        [[4, -4, 0, 0], [0, 0, 4, -4], [0, 0, 0, 0]],
        dtype=np.int32,
    )
    lr_set = {tuple(int(x) for x in g_lr[:, j]) for j in range(g_lr.shape[1])}
    extra_cols = [g_sr_extra[:, j] for j in range(g_sr_extra.shape[1]) if tuple(int(x) for x in g_sr_extra[:, j]) not in lr_set]
    g_sphere_common = (
        np.concatenate([g_lr, np.stack(extra_cols, axis=1)], axis=1)
        if extra_cols else g_lr.copy()
    )
    nG_sph = int(g_sphere_common.shape[1])

    # Build exact C4-covariant smooth zeta_q(mu, G) = exp(-2pi i (q+G).r_mu) * f_local(|q+G|)
    # Notice: because f_local depends only on (q+G) via C4-symmetric function,
    # F_mu(q; G) = exp(+2pi i (q+G).r_mu) zeta_q(mu, G) obeys exact symmetry covariance!
    rng = np.random.default_rng(42)
    # Smooth real-space-invariant weight per (|K_xy|^2, K_z^2) + weak mu-dependent C4-invariant factor
    def _build_zg_for_q(q_vec: np.ndarray, g_mat: np.ndarray) -> np.ndarray:
        qG = q_vec[:, None] + g_mat.astype(np.float64)  # (3, nG)
        K = bvec.T @ qG
        Kxy2 = K[0] ** 2 + K[1] ** 2
        Kz2 = K[2] ** 2
        amp = np.exp(-0.08 * (Kxy2 + Kz2)) * (1.0 + 0.15 * Kxy2 / (1.0 + Kxy2))
        ph = np.exp(-2j * np.pi * (rmu_frac @ qG))
        return ph * amp[None, :]

    zg_full = np.stack([_build_zg_for_q(q_full[q], g_sphere_common) for q in range(nk)], axis=0)
    # Build exact V_qmunu from full-sphere zg_full using slab kernel (q=0 G=0 excluded automatically)
    zx_geom = {"bvec": bvec, "celvol": celvol}
    V_full = np.empty((nk, n_mu, n_mu), dtype=np.complex128)
    for q in range(nk):
        v_q = vq_interp.v_slab_on_set(zx_geom, q_full[q], g_sphere_common, kind="slab")
        A = zg_full[q] * np.sqrt(v_q)[None, :]
        V_full[q] = np.conj(A) @ A.T

    # Build well-conditioned psi(k, b, s, mu) so C_q has full rank on all q
    psi_full = (
        rng.standard_normal((nk, nb, ns, n_mu))
        + 1j * rng.standard_normal((nk, nb, ns, n_mu))
    )
    # Symmetrize C_q/psi under R90 on k so IBZ C_q matches full-BZ C_q!
    # Under R90: k=2 (0.5,0) -> k=1 (0,0.5) and mu -> perm_inv(mu)
    psi_full[1, :, :, :] = psi_full[2, :, :, :][:, :, sym_perm[1]]
    # Also make k=0 and k=3 R90-invariant across centroids by cycling bands
    for ki_fix in (0, 3):
        base_v = psi_full[ki_fix, 0, 0, :].copy()
        p1 = sym_perm[1]
        for b in range(nb):
            v = base_v.copy()
            for _ in range(b):
                v = v[p1]
            psi_full[ki_fix, b, 0, :] = v

    # Extract exact zeta_vq_lr on g_lr
    sh_v = NamedSharding(mesh, P(None, "x", "y"))
    if ibz_mode:
        from gw.restart_q_storage import PreUnfoldCapture, RestartQStorage
        from symmetry_maps import verify_centroid_orbit_closure

        parent_full = np.array([0, 2, 3], dtype=np.int64)
        zg_stored = zg_full[parent_full]
        q_stored = q_irr
        V_write = V_full[parent_full]
        verdict = verify_centroid_orbit_closure(
            rmu_frac, sym_matrices, tau=np.zeros((n_sym_spatial, 3), dtype=np.float64),
            fft_grid=fft_grid,
        )
        assert verdict.closed
        res_stub = SimpleNamespace(
            verdict=verdict,
            use_ibz=True,
            n_sym_spatial=n_sym_spatial,
            tables=lambda: (sym_perm, L_table),
        )
        cap = PreUnfoldCapture(
            name="V_qmunu",
            X_ibz=jax.device_put(jnp.asarray(V_write), sh_v),
            n_rmu_logical=n_mu,
            q_irr_frac=q_irr,
            irr_idx_q=irr_idx,
            sym_idx_q=sym_idx,
            sym_perm=sym_perm,
            L_table=L_table,
            n_sym_spatial=n_sym_spatial,
        )
        qirr_arg = RestartQStorage(
            mode="ibz",
            requested="ibz",
            resolution=res_stub,
            reason="synthetic C4-closed fixture",
            capture=cap,
        )
    else:
        zg_stored = zg_full
        q_stored = q_full
        V_write = V_full
        qirr_arg = None

    nq_st = int(zg_stored.shape[0])
    g_sph_st = np.broadcast_to(g_sphere_common[None, :, :], (nq_st, 3, nG_sph)).copy()
    ngk_st = np.full(nq_st, nG_sph, dtype=np.int32)
    slots = slab_vq_lr_slots(g_sph_st, g_lr, ngk_per_q=ngk_st)
    assert np.all(slots >= 0)
    zeta_lr_arr = np.take_along_axis(zg_stored, slots[:, None, :], axis=2)

    zcut = float(
        max(
            np.max(np.sum((bvec.T @ (q_full[q][:, None] + g_sphere_common.astype(np.float64))) ** 2, axis=0))
            for q in range(nk)
        )
        + 0.5
    )
    fit_prov = {
        "schema": 2,
        "charge_zeta_solve": "rank_truncate",
        "zeta_rcond": 1e-6,
        "band_range_left_logical": [0, nb],
        "band_range_right_logical": [0, nb],
        "zeta_cutoff_ry": zcut,
    }
    bs = SimpleNamespace(b0=0, b1=0, b2=2, b3=nb, b4=nb, b4_logical=nb)
    sh_v = NamedSharding(mesh, P(None, "x", "y"))
    sh_psi = NamedSharding(mesh, P(None, None, None, ("x", "y")))

    # Write 1.0 canonical bundle (WITH embedded zeta_vq_lr, NO zeta.h5 in dir_10!)
    dir_10 = tmp_path / ("canon_ibz" if ibz_mode else "canon_full")
    dir_10.mkdir(parents=True)
    h5_10 = dir_10 / "interactions.h5"
    sess_10 = open_restart_bundle_v3_session(
        str(h5_10),
        V_qmunu=jax.device_put(jnp.asarray(V_write), sh_v),
        enk_full=np.linspace(-1.0, 1.0, nk * nb).reshape(nk, nb),
        psi_parent_y=jax.device_put(jnp.asarray(psi_full), sh_psi),
        parent_k_rows=np.arange(nk, dtype=np.int64),
        band_slices=bs,
        n_rmu_logical=n_mu,
        kgrid=kgrid,
        mesh=mesh,
        qirr=qirr_arg,
        coulomb_policy={"sys_dim": "2"},
        zeta_vq_lr={
            "zeta": zeta_lr_arr,
            "gvec": g_lr,
            "q_frac": q_stored,
            "alpha": 0.30,
            "eps_lr": 1e-8,
            "e_cut_fit": 1.0,
            "n_z": n_z,
            "bvec": bvec,
            "adot": adot,
            "cell_volume": celvol,
            "zeta_cutoff_ry": zcut,
            "n_rmu_logical": n_mu,
            "q_storage": ("ibz" if ibz_mode else "full"),
        },
        zeta_fit_provenance=fit_prov,
        zeta_cutoff_ry=zcut,
        r_mu_fft_idx=r_mu_fft_idx,
        r_mu_fft_idx_attrs={"centroid_lattice": fft_grid, "fft_grid": fft_grid},
        sym_matrices=sym_matrices,
    )
    sess_10.close()

    # Write legacy bundle (WITHOUT embedded zeta_vq_lr) + legacy zeta_q.h5 in dir_leg
    dir_leg = tmp_path / ("legacy_ibz" if ibz_mode else "legacy_full")
    dir_leg.mkdir(parents=True)
    h5_leg = dir_leg / "isdf_tensors_4.h5"
    sess_leg = open_restart_bundle_v3_session(
        str(h5_leg),
        V_qmunu=jax.device_put(jnp.asarray(V_write), sh_v),
        enk_full=np.linspace(-1.0, 1.0, nk * nb).reshape(nk, nb),
        psi_parent_y=jax.device_put(jnp.asarray(psi_full), sh_psi),
        parent_k_rows=np.arange(nk, dtype=np.int64),
        band_slices=bs,
        n_rmu_logical=n_mu,
        kgrid=kgrid,
        mesh=mesh,
        qirr=qirr_arg,
        coulomb_policy={"sys_dim": "2"},
    )
    sess_leg.close()
    zeta_leg = dir_leg / "zeta_q.h5"
    _write_legacy_zeta_q_h5(
        zeta_leg,
        zg_full=zg_stored,
        gvec_sphere=g_sph_st,
        ngk_per_q=ngk_st,
        q_frac=q_stored,
        bvec_phys=bvec,
        cell_volume=celvol,
        kgrid=kgrid,
        fft_grid=fft_grid,
        r_mu_fft_idx=r_mu_fft_idx,
        sym_matrices=sym_matrices,
        zeta_cutoff_ry=zcut,
        fit_provenance=fit_prov,
    )
    return h5_10, h5_leg, zeta_leg


@pytest.mark.parametrize("ibz_mode", [False, True])
def test_zeta_free_vq_interp_numerical_parity_full_and_ibz(tmp_path, monkeypatch, ibz_mode):
    """Embedded zeta_vq_lr + V_qmunu (ZERO zeta.h5!) matches legacy zeta_q.h5 to < 1e-12."""
    from bse import vq_interp
    from ffi.fft import xla_reference
    import file_io.restart_bundle as _rb
    from lxkit import memory as _lx_mem

    monkeypatch.setattr(_rb, "unfold_parent_faces", lambda faces, *a, **kw: tuple(faces))
    monkeypatch.setattr(_lx_mem, "room", lambda **kw: 2 * 1024**3)
    mesh = _cpu_mesh_2x2()
    h5_10, h5_leg, zeta_leg = _build_synthetic_2d_slab_fixture(
        tmp_path, mesh, ibz_mode=ibz_mode,
    )

    # Confirm zero zeta files exist beside the 1.0 bundle
    assert not (h5_10.parent / "zeta.h5").exists()
    assert not (h5_10.parent / "zeta_q.h5").exists()

    # Run BOTH pipelines end-to-end (including run_gates + run_nulls diagnostics!)
    with xla_reference():
        vqm_10 = vq_interp.build_vq_evaluator(
            str(h5_10), mesh, n_rmu_pad=4, zeta_file=None, run_diagnostics=True,
        )
        vqm_leg = vq_interp.build_vq_evaluator(
            str(h5_leg), mesh, n_rmu_pad=4, zeta_file=str(zeta_leg), run_diagnostics=True,
        )

        assert vqm_10.zx["zeta_source"] == "bundle_vq_lr"
        assert vqm_10.zx["zeta_file"] is None
        assert vqm_leg.zx["zeta_source"] == "zeta_file"

        # V_SRc and Fch parity to < 1e-12
        vsrc_10 = np.asarray(jax.device_get(vqm_10.prep["V_SRc"]))
        vsrc_leg = np.asarray(jax.device_get(vqm_leg.prep["V_SRc"]))
        err_vsrc = float(np.max(np.abs(vsrc_10 - vsrc_leg)))
        assert err_vsrc < 1e-12, f"V_SRc parity failed (ibz={ibz_mode}): max|Δ|={err_vsrc:.3e}"

        for key in sorted(vqm_10.prep["Fch"]):
            err_f = float(np.max(np.abs(vqm_10.prep["Fch"][key] - vqm_leg.prep["Fch"][key])))
            assert err_f < 1e-12, f"Fch[{key}] parity failed: max|Δ|={err_f:.3e}"

        # eval_vq parity at q=0, on-grid finite q, and off-grid arbitrary Q
        test_qs = [
            np.array([0.0, 0.0, 0.0]),
            np.array([0.5, 0.0, 0.0]),
            np.array([0.0, 0.5, 0.0]),
            np.array([0.17, 0.31, 0.0]),
            np.array([0.5, 0.25, 0.0]),
        ]
        for qvec in test_qs:
            q_dev = jnp.asarray(qvec, dtype=jnp.float64)
            vq_10 = np.asarray(
                jax.device_get(
                    vqm_10.eval_vq(q_dev, vqm_10.prep["V_SRc"], vqm_10.pinvF, vqm_10.coeffs_packed)
                )
            )
            vq_leg = np.asarray(
                jax.device_get(
                    vqm_leg.eval_vq(q_dev, vqm_leg.prep["V_SRc"], vqm_leg.pinvF, vqm_leg.coeffs_packed)
                )
            )
            err_q = float(np.max(np.abs(vq_10 - vq_leg)))
            assert err_q < 1e-12, f"eval_vq({qvec.tolist()}) parity failed (ibz={ibz_mode}): max|Δ|={err_q:.3e}"

        # Also test production run_diagnostics=False path (streams V_qmunu via SlabIO directly!)
        vqm_prod = vq_interp.build_vq_evaluator(
            str(h5_10), mesh, n_rmu_pad=4, zeta_file=None, run_diagnostics=False,
        )
        assert "Vqmunu" not in vqm_prod.zx
        for qvec in (np.array([0.0, 0.0, 0.0]), np.array([0.17, 0.31, 0.0])):
            q_dev = jnp.asarray(qvec, dtype=jnp.float64)
            vq_prod = np.asarray(
                jax.device_get(
                    vqm_prod.eval_vq(q_dev, vqm_prod.prep["V_SRc"], vqm_prod.pinvF, vqm_prod.coeffs_packed)
                )
            )
            vq_leg = np.asarray(
                jax.device_get(
                    vqm_leg.eval_vq(q_dev, vqm_leg.prep["V_SRc"], vqm_leg.pinvF, vqm_leg.coeffs_packed)
                )
            )
            assert float(np.max(np.abs(vq_prod - vq_leg))) < 1e-12


def test_zeta_free_refit_read_vq_payload_on_3d_bulk(tmp_path, monkeypatch):
    """3D bulk bundle with embedded fit metadata (no zeta_vq_lr, no zeta.h5) loads for refit."""
    from types import SimpleNamespace
    from bse import vq_interp
    import file_io.restart_bundle as _rb
    from file_io.restart_bundle import open_restart_bundle_v3_session

    monkeypatch.setenv("LORRAX_KCONV_FFI", "xla")
    monkeypatch.setattr(_rb, "unfold_parent_faces", lambda faces, *a, **kw: tuple(faces))

    mesh = _cpu_mesh_2x2()
    bvec = np.eye(3, dtype=np.float64) * (2.0 * np.pi / 10.0)
    celvol = 1000.0
    kgrid = (2, 2, 1)
    fft_grid = (8, 8, 8)
    nk, nb, ns, n_mu = 4, 4, 1, 4
    sym_matrices = np.eye(3, dtype=np.int32)[None, :, :]
    r_mu_fft_idx = np.array([[0, 0, 0], [4, 0, 0], [0, 4, 0], [4, 4, 0]], dtype=np.int32)
    fit_prov = {
        "schema": 2,
        "charge_zeta_solve": "rank_truncate",
        "zeta_rcond": 1e-5,
        "band_range_left_logical": [0, nb],
        "band_range_right_logical": [0, nb],
    }

    wfn_path = tmp_path / "WFN.h5"
    _write_minimal_wfn_h5(
        wfn_path, bvec_phys=bvec, cell_volume=celvol, kgrid=kgrid,
        fft_grid=fft_grid, sym_matrices=sym_matrices, nbands=nb, nelec=2,
    )
    deck = tmp_path / "deck.in"
    deck.write_text(f"[cohsex]\nsys_dim = 3\nwfn_file = {wfn_path.name}\n", encoding="utf-8")

    tmp_dir = tmp_path / "tmp"
    tmp_dir.mkdir()
    h5_bulk = tmp_dir / "interactions.h5"
    bs = SimpleNamespace(b0=0, b1=0, b2=2, b3=nb, b4=nb, b4_logical=nb)
    sh_v = NamedSharding(mesh, P(None, "x", "y"))
    sh_psi = NamedSharding(mesh, P(None, None, None, ("x", "y")))
    sess = open_restart_bundle_v3_session(
        str(h5_bulk),
        V_qmunu=jax.device_put(jnp.zeros((nk, n_mu, n_mu), dtype=jnp.complex128), sh_v),
        enk_full=np.zeros((nk, nb), dtype=np.float64),
        psi_parent_y=jax.device_put(jnp.ones((nk, nb, ns, n_mu), dtype=jnp.complex128), sh_psi),
        parent_k_rows=np.arange(nk, dtype=np.int64),
        band_slices=bs,
        n_rmu_logical=n_mu,
        kgrid=kgrid,
        mesh=mesh,
        coulomb_policy={"sys_dim": "3"},
        zeta_fit_provenance=fit_prov,
        zeta_cutoff_ry=12.5,
        r_mu_fft_idx=r_mu_fft_idx,
        r_mu_fft_idx_attrs={"centroid_lattice": fft_grid, "fft_grid": fft_grid},
        sym_matrices=sym_matrices,
    )
    sess.close()

    zx = vq_interp.read_vq_payload(
        str(h5_bulk), zeta_file=None, mesh=mesh, input_file=str(deck),
        require_slab=False, require_full_bz_zeta=False, include_interactions=False,
    )
    assert zx["zeta_source"] == "bundle_refit_meta"
    assert zx["zeta_file"] is None
    assert zx["zeta_fit_provenance"]["charge_zeta_solve"] == "rank_truncate"
    assert zx["zeta_cutoff"] == pytest.approx(12.5)
    assert (zx["nx"], zx["ny"], zx["nz"]) == fft_grid
    np.testing.assert_allclose(zx["bvec"], bvec, atol=1e-14)
    np.testing.assert_allclose(zx["rmu_frac"][:n_mu], r_mu_fft_idx / np.asarray(fft_grid), atol=1e-14)
    assert vq_interp.read_zeta_fit_provenance(str(h5_bulk)) == fit_prov


def test_require_zeta_for_interp_embedded_and_legacy_fallback(tmp_path):
    """exciton_bands.require_zeta_for_interp returns '' with zero zeta.h5 for 1.0 bundles and refuses bare legacy bundles."""
    from bse.exciton_bands import require_zeta_for_interp

    mesh = _cpu_mesh_2x2()
    h5_10, h5_leg, zeta_leg = _build_synthetic_2d_slab_fixture(tmp_path, mesh, ibz_mode=False)

    # 1.0 slab bundle with embedded zeta_vq_lr + r_mu_fft_idx (ZERO zeta.h5 on disk)
    assert require_zeta_for_interp(str(h5_10), "ongrid", (2, 2, 1)) == ""
    assert require_zeta_for_interp(str(h5_10), "interp", (2, 2, 1)) == ""
    assert require_zeta_for_interp(str(h5_10), "refit", (2, 2, 1)) == ""

    # 1.0 bulk bundle with r_mu_fft_idx only (NO zeta_vq_lr, NO zeta.h5 on disk)
    bulk_dir = tmp_path / "bulk_only"
    bulk_dir.mkdir()
    bulk_h5 = bulk_dir / "interactions.h5"
    with h5py.File(bulk_h5, "w") as f:
        f.create_dataset("commit_state", data=np.int32(1))
        f.create_dataset("r_mu_fft_idx", data=np.zeros((4, 3), dtype=np.int32))
    assert require_zeta_for_interp(str(bulk_h5), "ongrid", (2, 2, 1)) == ""
    assert require_zeta_for_interp(str(bulk_h5), "refit", (2, 2, 1)) == ""
    with pytest.raises(SystemExit, match="lacks embedded zeta_vq_lr"):
        require_zeta_for_interp(str(bulk_h5), "interp", (2, 2, 1))

    # Legacy bundle WITH zeta_q.h5 beside it falls back cleanly
    assert require_zeta_for_interp(str(h5_leg), "interp", (2, 2, 1)) == str(zeta_leg)
    assert require_zeta_for_interp(str(h5_leg), "refit", (2, 2, 1)) == str(zeta_leg)

    # Canonical tmp/zeta.h5 preferred over legacy tmp/zeta_q.h5 when both exist on legacy bundle
    zeta_canon = h5_leg.parent / "zeta.h5"
    zeta_canon.write_bytes(zeta_leg.read_bytes())
    assert require_zeta_for_interp(str(h5_leg), "interp", (2, 2, 1)) == str(zeta_canon)

    # Bare legacy bundle lacking BOTH embedded metadata AND zeta files refuses cleanly
    bare_dir = tmp_path / "bare_legacy"
    bare_dir.mkdir()
    bare_h5 = bare_dir / "isdf_tensors_4.h5"
    with h5py.File(bare_h5, "w") as f:
        f.create_dataset("commit_state", data=np.int32(1))
    assert require_zeta_for_interp(str(bare_h5), "ongrid", (2, 2, 1)) == ""
    with pytest.raises(SystemExit, match="lacks embedded"):
        require_zeta_for_interp(str(bare_h5), "interp", (2, 2, 1))
    with pytest.raises(SystemExit, match="lacks embedded"):
        require_zeta_for_interp(str(bare_h5), "refit", (2, 2, 1))


def test_bse_canonical_restart_dipole_and_qp_rotations_discovery_and_io(tmp_path):
    """Canonical 1.0 tmp/interactions.h5, onebody.h5 (/dipole), and sigma_mnk.h5 (/qp_rotations) discovery & I/O."""
    from bse import absorption_common, bse_deck, bse_densify, bse_io, bse_qp_rotation
    from file_io.dipole import DIPOLE_FORMAT_VERSION

    mesh = _cpu_mesh_2x2()

    # 1. Restart discovery: prefers tmp/interactions.h5, falls back to single isdf_tensors_*.h5, refuses ambiguity
    run_dir = tmp_path / "run_rst"
    tmp_dir = run_dir / "tmp"
    tmp_dir.mkdir(parents=True)
    deck = run_dir / "deck.in"
    deck.write_text("wfn_file = WFN.h5\n", encoding="utf-8")

    leg1 = tmp_dir / "isdf_tensors_16.h5"
    leg1.write_bytes(b"")
    assert bse_io.find_restart_file(str(deck)) == str(leg1)

    leg2 = tmp_dir / "isdf_tensors_32.h5"
    leg2.write_bytes(b"")
    with pytest.raises(ValueError, match="GATE bse_restart_ambiguous"):
        bse_deck.find_restart_file(str(deck))

    canon = tmp_dir / "interactions.h5"
    canon.write_bytes(b"")
    assert bse_deck.find_restart_file(str(deck)) == str(canon)

    # 2. onebody.h5 (/dipole) vs legacy dipole.h5: discovery, check_dipole_operator, load_dipole_h5_compat, parent window
    dip_dir = tmp_path / "run_dip"
    dip_dir.mkdir()
    bvec = np.eye(3, dtype=np.float64) * 1.0
    wfn_p = dip_dir / "WFN.h5"
    nk, nb = 2, 4
    _write_minimal_wfn_h5(
        wfn_p, bvec_phys=bvec, cell_volume=100.0, kgrid=(2, 1, 1),
        fft_grid=(8, 8, 8), sym_matrices=np.eye(3, dtype=np.int32)[None],
        nbands=nb, nelec=2,
    )
    rng = np.random.default_rng(11)
    dip_arr = rng.standard_normal((3, nk, nb, nb)) + 1j * rng.standard_normal((3, nk, nb, nb))
    dip_arr = 0.5 * (dip_arr + np.swapaxes(dip_arr.conj(), -1, -2))
    band_e = np.array([[-0.5, -0.2, 0.3, 0.7], [-0.4, -0.1, 0.4, 0.8]], dtype=np.float64)
    dip_attrs = {
        "format_version": int(DIPOLE_FORMAT_VERSION),
        "nbands": int(nb),
        "nk": int(nk),
        "skip_vnl": False,
        "psi_basis": "dft",
        "complete": 1,
    }
    legacy_dip = dip_dir / "dipole.h5"
    with h5py.File(legacy_dip, "w") as f:
        f.create_dataset("commit_state", data=np.int32(1))
        for k, v in dip_attrs.items():
            f.attrs[k] = v
        f.create_dataset("dipole_cart", data=dip_arr)
        f.create_dataset("band_energies", data=band_e)

    # Legacy fallback when onebody.h5 is absent
    p_res, g_res = bse_deck.resolve_dipole_path(dip_dir, "dipole.h5", mesh=mesh)
    assert p_res == str(legacy_dip) and g_res == ""

    # Create canonical onebody.h5 with /dipole group
    onebody_p = dip_dir / "onebody.h5"
    with h5py.File(onebody_p, "w") as f:
        f.create_dataset("commit_state", data=np.int32(1))
        f.attrs["onebody_components"] = "dipole"
        grp = f.create_group("dipole")
        for k, v in dip_attrs.items():
            grp.attrs[k] = v
        grp.create_dataset("dipole_cart", data=dip_arr)
        grp.create_dataset("band_energies", data=band_e)

    # Prefers onebody.h5 over legacy dipole.h5
    p_res, g_res = bse_deck.resolve_dipole_path(dip_dir, "dipole.h5", mesh=mesh)
    assert p_res == str(onebody_p) and g_res == "dipole"
    p_res2, g_res2 = bse_deck.resolve_dipole_path(dip_dir, None, mesh=mesh)
    assert p_res2 == str(onebody_p) and g_res2 == "dipole"

    # check_dipole_operator works on both onebody.h5 and legacy dipole.h5
    bse_deck.check_dipole_operator({"use_velocity": True}, {"use_velocity"}, str(onebody_p))
    with pytest.raises(bse_deck.DeckError, match="use_momentum"):
        bse_deck.check_dipole_operator({"use_momentum": True}, {"use_momentum"}, str(onebody_p))

    # load_dipole_h5_compat & read_dipole_metadata_compat parity
    m_ob = absorption_common.read_dipole_metadata_compat(str(onebody_p), mesh=mesh)
    m_leg = absorption_common.read_dipole_metadata_compat(str(legacy_dip), mesh=mesh)
    assert m_ob["stored_bands"] == m_leg["stored_bands"] == nb
    v_ob, de_ob, a_ob = absorption_common.load_dipole_h5_compat(
        str(onebody_p), wfn_path=str(wfn_p), mesh_xy=mesh,
        band_rows=(2, 4), band_cols=(0, 2), band_shape=(2, 2),
    )
    v_leg, de_leg, a_leg = absorption_common.load_dipole_h5_compat(
        str(legacy_dip), wfn_path=str(wfn_p), mesh_xy=mesh,
        band_rows=(2, 4), band_cols=(0, 2), band_shape=(2, 2),
    )
    np.testing.assert_allclose(np.asarray(jax.device_get(v_ob)), np.asarray(jax.device_get(v_leg)), atol=1e-15)
    np.testing.assert_allclose(np.asarray(jax.device_get(de_ob)), np.asarray(jax.device_get(de_leg)), atol=1e-15)
    assert a_ob["band_rows"] == a_leg["band_rows"] == (2, 4)

    # bse_densify parent-window parity on onebody.h5 (/dipole) vs legacy dipole.h5
    from file_io.restart_bundle import read_dipole_parent_window
    pw_ob = bse_densify._read_dipole_parent_window_onebody(
        str(onebody_p), np.array([1, 0], dtype=np.int64), 0, 4,
        nk_full=nk, mesh=mesh, carrier=4, slab_group="dipole",
    )
    pw_leg = read_dipole_parent_window(
        str(legacy_dip), np.array([1, 0], dtype=np.int64), 0, 4,
        nk_full=nk, mesh=mesh, carrier=4, require_square=True,
    )
    np.testing.assert_allclose(np.asarray(jax.device_get(pw_ob)), np.asarray(jax.device_get(pw_leg)), atol=1e-15)

    # 3. sigma_mnk.h5 (/qp_rotations) vs legacy qp_wfn_rotations.h5 discovery & dual-read
    qp_dir = tmp_path / "run_qp"
    qp_dir.mkdir()
    U_raw = rng.standard_normal((nk, nb, nb)) + 1j * rng.standard_normal((nk, nb, nb))
    U_unit = np.stack([np.linalg.qr(U_raw[k])[0] for k in range(nk)], axis=0)
    E_qp = np.array([[-0.6, -0.3, 0.4, 0.8], [-0.5, -0.2, 0.5, 0.9]], dtype=np.float64)
    kpts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    fp = "a" * 64

    def _populate_qp_group(grp):
        grp.attrs["source_wfn_fingerprint_scheme"] = "wfn-sha256-v1"
        grp.attrs["source_wfn_fingerprint"] = fp
        grp.create_dataset("U_mnk", data=U_unit)
        grp.create_dataset("E_qp_nk_rydberg", data=E_qp)
        grp.create_dataset("band_range", data=np.array([0, nb], dtype=np.int32))
        grp.create_dataset("kpoints_crys", data=kpts)
        grp.create_dataset("kgrid", data=np.array([2, 1, 1], dtype=np.int32))
        grp.create_dataset("kirr_to_kfull", data=np.array([0, 1], dtype=np.int32))

    sigma_p = qp_dir / "sigma_mnk.h5"
    with h5py.File(sigma_p, "w") as f:
        f.create_dataset("commit_state", data=np.int32(1))
        _populate_qp_group(f.create_group("qp_rotations"))

    # Prefers sigma_mnk.h5 when qp_wfn_rotations.h5 is absent (even if legacy name asked!)
    assert bse_deck.resolve_qp_rotations_file(qp_dir, None, mesh=mesh) == str(sigma_p)
    assert bse_deck.resolve_qp_rotations_file(qp_dir, "qp_wfn_rotations.h5", mesh=mesh) == str(sigma_p)

    # Read metadata & full artifact from sigma_mnk.h5 (/qp_rotations)
    meta_sig = bse_qp_rotation._read_qp_rotations_metadata(str(sigma_p))
    assert meta_sig["_group_prefix"] == "qp_rotations"
    assert meta_sig["source_wfn_fingerprint"] == fp
    np.testing.assert_allclose(meta_sig["E_qp_nk_rydberg"], E_qp, atol=1e-15)

    art_sig, star_sig = bse_qp_rotation._read_qp_rotations_artifact_compat(str(sigma_p))
    assert star_sig is None
    np.testing.assert_allclose(art_sig["U_mnk"], U_unit, atol=1e-15)

    # Legacy qp_wfn_rotations.h5 fallback when sigma_mnk.h5 is absent
    leg_qp_dir = tmp_path / "run_qp_leg"
    leg_qp_dir.mkdir()
    leg_qp = leg_qp_dir / "qp_wfn_rotations.h5"
    with h5py.File(leg_qp, "w") as f:
        f.create_dataset("commit_state", data=np.int32(1))
        _populate_qp_group(f)

    assert bse_deck.resolve_qp_rotations_file(leg_qp_dir, None, mesh=mesh) == str(leg_qp)
    meta_leg_qp = bse_qp_rotation._read_qp_rotations_metadata(str(leg_qp))
    assert meta_leg_qp["_group_prefix"] == ""
    art_leg_qp, _ = bse_qp_rotation._read_qp_rotations_artifact_compat(str(leg_qp))
    np.testing.assert_allclose(art_leg_qp["U_mnk"], U_unit, atol=1e-15)
