"""Wave 24C unit & parity test suite on P=4 CPU:
- Test 1: Automatic budget trigger (`screening_host_staging_plan`) & hard CPU backend guard
          (for BOTH Screening and K-slab Sigma `choose_sigma_pole_slabs`), disqualifiers,
          Tier 1 vs Tier 2 vs disk-backed W(0).
- Test 2: 1-q host-staged `solve_w` Tier 1 & Tier 2 vs resident (`local` and `distributed`,
          unpadded and padded), verifying `< 1e-13` parity, `on_q_solved` callback,
          `write_output=False`, and progressive `release_chi` host RAM release.
- Test 3: Fused 1-q GN-PPM fit (`compute_screening_host_staged` Tier 1 & Tier 2) +
          factored `_coarsen_gn_ppm_tail_mask` + invalid-static `(-2/fallback)*B` COHSEX
          reconstruction across ALL 4 combinations
          `{trs_allowed=True, False} x {IBZ wedge, nosym full-BZ}` -> `< 1e-13` parity
          AND `IBZ == nosym` invariance!
- Test 4: 1-q streaming `persist_w0` (`_stream_write_w0_slab` from `QHostSpill`, whole-zone
          and IBZ wedge) + `W0_lr` (`lr_channels.finish_from_fchiw` vs `finish`, 2D & 3D)
          + `disk_backed_w0=True` end-to-end -> `< 1e-14` / `< 1e-13` parity!
- Test 5: Automatic `K`-slab host-staged `pole_store` for `Sigma` (`K=2` and `K=3`,
          non-divisible windows, both TRS and broken-TRS `B_odd`, both resident and
          `host_staged=True` `MemoryPoleSource`, both `OnShellRequest` and `omega_grid_ry`)
          vs `K=1` resident -> `< 1e-13` parity!
- Test 6: Early `Sigma_x` (`compute_bare_exchange_channel` + `precomputed_sigma_x`) +
          QSGW `V_q_host` reuse (`release_v=False`) + `GWProductionReport.timings`
          exact wall-time accounting (resident, host-staged one-shot, host-staged SC,
          default and verbose).
"""
from __future__ import annotations

import dataclasses
import io
import re
from pathlib import Path
from types import SimpleNamespace as NS

# Import runtime before numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(devs[:4].reshape(shape), ("x", "y"))


def _make_crystal_wfn_stub(
    kfrac: np.ndarray,
    *,
    kgrid: tuple[int, int, int],
    fft_grid: tuple[int, int, int],
    sym_matrices: np.ndarray,
    trs_holds: bool,
    nbands: int = 10,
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
        nspinor=1,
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


def _build_symmetric_crystal_pair(
    mesh: Mesh,
    *,
    trs_allowed: bool,
    seed: int = 24001,
    nb_full: int = 8,
    nb_sig: int = 4,
    n_occ: int = 3,
):
    """Build an EXACTLY symmetry-consistent pair of (IBZ wedge, nosym full-BZ) fixtures.

    Uses ``kgrid = (3, 3, 1)``, ``fft_grid = (2, 3, 2)`` (12 centroids, non-zero
    umklapp ``L_table`` under mirror ``M_y = diag(1, -1, 1)``).
    - When ``trs_allowed=True``: exact ``M_y`` + TRS symmetry, IBZ has 4 k/q-points vs 9 full BZ.
    - When ``trs_allowed=False``: exact ``M_y`` symmetry with broken TRS (``E(k) != E(-k)``),
      IBZ has 6 k/q-points vs 9 full BZ, and ``W(i omega_p)`` has a strictly non-zero
      anti-Hermitian TR-odd component (``B_odd_q != 0``).
    Both fixtures represent the EXACT same physical crystal so ``IBZ == nosym`` holds to < 1e-12.
    """
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import device_put_process_local
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.v_q_g_flat import q_wedge
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    from symmetry_maps import QirrOperator, SymMaps, q_negation_index

    rng = np.random.default_rng(seed)
    kgrid = (3, 3, 1)
    fft_grid = (2, 3, 2)
    nk = int(np.prod(kgrid))
    logical_mu = int(np.prod(fft_grid))  # 12 centroids -> local_rows=6 on (2, 2) mesh!
    cidx = np.stack(np.unravel_index(np.arange(logical_mu), fft_grid), 1).astype(np.int32)

    kfull = np.stack(np.unravel_index(np.arange(nk), kgrid), 1) / np.asarray(kgrid, dtype=np.float64)
    eye3 = np.eye(3, dtype=np.int32)
    my3 = np.diag([1, -1, 1]).astype(np.int32)
    sym_mats_ibz = np.stack([eye3, my3], axis=0)
    sym_mats_nosym = eye3[None, :, :]

    # Exact IBZ representatives of kfull = (3, 3, 1) under {I, M_y} (+ TRS when trs_allowed):
    # - trs_allowed=True:  kx in {0, 1/3}, ky in {0, 1/3} -> 4 IBZ k-points vs 9 full BZ
    # - trs_allowed=False: kx in {0, 1/3, 2/3}, ky in {0, 1/3} -> 6 IBZ k-points vs 9 full BZ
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
    assert n_k_irr < nk, f"expected nontrivial IBZ reduction, got {n_k_irr} vs {nk}"

    wfn_ibz = _make_crystal_wfn_stub(
        k_irr_frac, kgrid=kgrid, fft_grid=fft_grid, sym_matrices=sym_mats_ibz,
        trs_holds=trs_allowed, nbands=nb_full,
    )
    sym_ibz = SymMaps(wfn_ibz)
    basis_ibz = PackedCentroidBasis.build(cidx, sym_ibz, fft_grid, mesh)
    plan_ibz = build_centroid_k_unfold_plan(
        sym_ibz, cidx, fft_grid, mesh, nspinor=1,
        parent_k_frac=k_irr_frac, layout=basis_ibz.layout,
    )

    wfn_nosym = _make_crystal_wfn_stub(
        kfull, kgrid=kgrid, fft_grid=fft_grid, sym_matrices=sym_mats_nosym,
        trs_holds=trs_allowed, nbands=nb_full,
    )
    sym_nosym = SymMaps(wfn_nosym)
    basis_nosym = PackedCentroidBasis.build(cidx, sym_nosym, fft_grid, mesh)
    plan_nosym = build_centroid_k_unfold_plan(
        sym_nosym, cidx, fft_grid, mesh, nspinor=1,
        parent_k_frac=kfull, layout=basis_nosym.layout,
    )

    # Generate parent wavefunctions on IBZ parents (symmetrized over M_y/TRS at fixed points
    # so the unfolded full-BZ crystal is strictly invariant under all crystal symmetries!).
    # Construct canonical real-space Bloch amplitudes on the 12 centroids (rx, ry, rz).
    # Under M_y: ry -> (-ry) % 3, so perm_my swaps ry=1 <-> ry=2 and fixes ry=0.
    perm_my = np.zeros(logical_mu, dtype=np.int64)
    L_my_can = np.zeros((logical_mu, 3), dtype=np.float64)
    for idx_c in range(logical_mu):
        rx, ry, rz = cidx[idx_c]
        perm_my[idx_c] = np.ravel_multi_index((rx, (-ry) % 3, rz), fft_grid)
        L_my_can[idx_c, 1] = 0.0 if ry == 0 else -1.0

    psi_parent_can = (
        rng.normal(size=(n_k_irr, nb_full, 1, logical_mu))
        + 1j * rng.normal(size=(n_k_irr, nb_full, 1, logical_mu))
    ) / np.sqrt(logical_mu * nb_full)
    # Symmetrize parent states at ALL little-group fixed k-points so the unfolded
    # full-BZ crystal is strictly invariant under {I, M_y} (and {T, T*M_y} when trs_allowed):
    # - M_y fixes kf iff 2*ky is integer (ky == 0)
    # - T fixes kf iff 2*k is integer (Gamma)
    # - T*M_y fixes kf iff 2*kx is integer (kx == 0, e.g. k=(0, 1/3, 0))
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

    # Distinct energies per k_irr with clear HOMO-LUMO gap; break E(k) == E(-k) when trs_allowed=False!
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
            # sin(2 pi kx) is EVEN under M_y (ky -> -ky) and ODD under TRS (kx -> -kx)!
            shift = (
                0.12 * np.sin(2.0 * np.pi * kf[0])
                + 0.06 * np.cos(2.0 * np.pi * kf[0])
                + 0.04 * np.cos(2.0 * np.pi * kf[1])
            )
        e_parent[ip] = base_e + shift * np.linspace(0.6, 1.4, nb_full)

    # Unfold parent wavefunctions & energies through plan_ibz so IBZ and nosym are IDENTICAL!
    psi_parent_pk = basis_ibz.pack_host(psi_parent_can, axis=3)
    psi_parent_dev = device_put_process_local(
        psi_parent_pk, NamedSharding(mesh, P(None, None, None, "y"))
    )
    psi_full_ibz_pk = np.asarray(
        jax.shard_map(
            lambda x: plan_ibz.unfold_face(x, spin_axis=2, mu_axis=3, mesh_axis="y"),
            mesh=mesh,
            in_specs=P(None, None, None, "y"),
            out_specs=P(None, None, None, "y"),
            check_vma=False,
        )(psi_parent_dev)
    )
    psi_full_can = basis_ibz.unpack_host(psi_full_ibz_pk, axis=3)
    psi_full_nosym_pk = basis_nosym.pack_host(psi_full_can, axis=3)

    irr_idx_k = np.asarray(sym_ibz.irr_idx_k, dtype=np.int64)
    e_full = e_parent[irr_idx_k]
    f_parent = np.zeros_like(e_parent)
    f_parent[:, :n_occ] = 1.0
    f_full = f_parent[irr_idx_k]

    def _make_wfns_and_meta(sym_obj, basis_obj, plan_obj, psi_pk, e_par, f_par):
        nmu = device_put_process_local(psi_pk, NamedSharding(mesh, P(None, "x", None, "y")))
        mun = device_put_process_local(
            psi_pk.transpose(0, 2, 3, 1), NamedSharding(mesh, P(None, None, "x", "y"))
        )
        enk_par_dev = device_put_process_local(e_par, NamedSharding(mesh, P()))
        occ_par_dev = device_put_process_local(f_par, NamedSharding(mesh, P()))
        enk_full_dev = device_put_process_local(e_full, NamedSharding(mesh, P()))
        occ_full_dev = device_put_process_local(f_full, NamedSharding(mesh, P()))
        parent = ParentGreenCarrier(nmu, mun, enk_par_dev, occ_par_dev, plan_obj)
        b2 = max(1, min(n_occ, nb_sig))
        slices = BandSlices.from_band_edges(0, 0, b2, nb_sig, nb_full, b4_logical=nb_full)
        wfns = Wavefunctions(enk_full_dev, occ_full_dev, slices, green_parent=parent)
        meta = NS(
            kgrid=kgrid,
            nkx=kgrid[0], nky=kgrid[1], nkz=kgrid[2],
            nk_tot=nk,
            nb_sigma=nb_sig,
            b_id_4_sigma_user=nb_full,
            nelec=n_occ,
            nspin=1,
            nspinor=1,
            nspinor_wfnfile=1,
            mu_basis=basis_obj,
            mu_active_mask=np.asarray(basis_obj.active_mask, dtype=bool),
            n_rmu=logical_mu,
            cell_volume=float(wfn_ibz.celvol),
            bvec=np.asarray(wfn_ibz.bvec, dtype=np.float64),
            fft_grid=fft_grid,
        )
        return wfns, meta

    wfns_ibz, meta_ibz = _make_wfns_and_meta(
        sym_ibz, basis_ibz, plan_ibz, psi_parent_pk, e_parent, f_parent
    )
    wfns_nosym, meta_nosym = _make_wfns_and_meta(
        sym_nosym, basis_nosym, plan_nosym, psi_full_nosym_pk, e_full, f_full
    )

    # Build a physically positive-definite, crystal-covariant bare Coulomb V_q on IBZ wedge,
    # then unfold to full BZ for nosym!
    # Include a mix of strong and weak modes so GN-PPM has valid poles, extreme tail poles,
    # AND some invalid poles (via an intentionally tweaked off-diagonal sign in one mode if needed).
    wedge_ibz = q_wedge(sym=sym_ibz, centroid_indices=cidx, meta=meta_ibz, context="test V_q")
    assert wedge_ibz is not None, "IBZ fixture must produce a reduced q_wedge"
    tables_q, policy_q = wedge_ibz
    nq_ibz = int(tables_q["q_irr_frac"].shape[0])
    n_pk_ibz = int(basis_ibz.n_packed)
    active_ibz = np.asarray(basis_ibz.active_mask, dtype=bool)
    V_wedge_np = np.zeros((nq_ibz, n_pk_ibz, n_pk_ibz), dtype=np.complex128)
    for iq in range(nq_ibz):
        a = (rng.normal(size=(logical_mu, logical_mu))
             + 1j * rng.normal(size=(logical_mu, logical_mu))) * 0.22
        v_log = a @ a.conj().T + 0.65 * np.eye(logical_mu, dtype=np.complex128)
        # Symmetrize under M_y (ky == 0) and T*M_y (kx == 0 when trs_allowed) so V_q is
        # strictly covariant under ALL point-group + antiunitary little-group ops!
        qf = tables_q["q_irr_frac"][iq]
        if abs((2.0 * qf[1]) - round(2.0 * qf[1])) < 1e-10:
            v_log = 0.5 * (v_log + v_log[np.ix_(perm_my, perm_my)])
        if trs_allowed and abs((2.0 * qf[0]) - round(2.0 * qf[0])) < 1e-10:
            ph_q = np.exp(2j * np.pi * (L_my_can @ qf))
            v_tmy = np.conj(
                v_log[np.ix_(perm_my, perm_my)] * ph_q[:, None] * np.conj(ph_q)[None, :]
            )
            v_log = 0.5 * (v_log + v_tmy)
        V_wedge_np[iq] = basis_ibz.pack_host(basis_ibz.pack_host(v_log, axis=0), axis=1)
    face = NamedSharding(mesh, P(None, "x", "y"))
    V_wedge_dev = device_put_process_local(V_wedge_np, face)
    # Enforce exact little-group + fixed-q TRS covariance and Hermiticity on IBZ wedge!
    V_wedge_dev, _ = policy_q.project_fixed_q(V_wedge_dev, sym_ibz.q_irr_full_idx, donate=True)
    V_wedge_np = np.asarray(V_wedge_dev)
    V_wedge_np = 0.5 * (V_wedge_np + np.swapaxes(V_wedge_np, -1, -2).conj())
    # Re-enforce q <-> -q reciprocity across distinct IBZ pairs (when trs_allowed=False,
    # M_y alone does not map (1/3, 0) to (2/3, 0), so enforce V(-q) = conj(V(q)) explicitly
    # because bare Coulomb V(r, r') is ALWAYS real in real space!).
    V_op_tmp = QirrOperator(values=device_put_process_local(V_wedge_np, face), **tables_q)
    V_full_ibz_pk = np.asarray(V_op_tmp.unfold(mesh))
    q_neg = np.asarray(q_negation_index(kgrid), dtype=np.int64)
    V_full_ibz_pk = 0.5 * (V_full_ibz_pk + np.conj(V_full_ibz_pk[q_neg]))
    V_full_ibz_pk = 0.5 * (V_full_ibz_pk + np.swapaxes(V_full_ibz_pk, -1, -2).conj())
    # Restrict back to IBZ wedge rows and re-project to be 100% consistent!
    V_wedge_final = device_put_process_local(
        V_full_ibz_pk[np.asarray(tables_q["full_rows"], dtype=np.int64)], face
    )
    V_wedge_final, _ = policy_q.project_fixed_q(V_wedge_final, sym_ibz.q_irr_full_idx, donate=True)
    V_op_ibz = QirrOperator(values=V_wedge_final, **tables_q)

    # Unfold V_op_ibz -> canonical -> pack into basis_nosym!
    V_full_ibz_final = np.asarray(V_op_ibz.unfold(mesh))
    V_full_can = basis_ibz.unpack_host(basis_ibz.unpack_host(V_full_ibz_final, axis=1), axis=2)
    V_full_nosym_pk = basis_nosym.pack_host(basis_nosym.pack_host(V_full_can, axis=1), axis=2)
    V_op_nosym = QirrOperator.whole_zone(device_put_process_local(V_full_nosym_pk, face))

    return dict(
        ibz=dict(wfns=wfns_ibz, meta=meta_ibz, sym=sym_ibz, V_q=V_op_ibz, cidx=cidx),
        nosym=dict(wfns=wfns_nosym, meta=meta_nosym, sym=sym_nosym, V_q=V_op_nosym, cidx=cidx),
    )


def _make_gn_ppm_config(*, fallback_omega: float = 2.0, invalid_mode: str = "static_limit",
                        coarsen_extreme_tails: bool = True, write_restart_tensors: bool = False):
    from gw.gw_config import (
        ComputeMode, DynamicSigmaConfig, HeadCorrection, MPAConfig,
        PPMConfig, ScreeningDiagrams,
    )
    from gw.minimax_screening import MinimaxConfig

    ppm_cfg = PPMConfig(
        model="gn",
        omega_p=1.25,
        fallback_omega=float(fallback_omega),
        head_omega_h_ry=None,
        invalid_mode=str(invalid_mode),
    )
    sigma_cfg = DynamicSigmaConfig(
        omega_min_ev=-5.0,
        omega_max_ev=5.0,
        omega_step_ev=0.5,
        regularization_ev=0.4,
        window_edge_factor=1.5,
        sigma_at_dft_energies=True,
        quadrature_eps=1e-4,
    )
    mpa_cfg = MPAConfig(
        n_poles=1,
        sampling_alpha=None,
        sampling_alpha_provenance="default",
        sampling_schedule="nested",
        pole_solver="loewner",
        varpi_near_ry=0.1,
        varpi_far_ry=1.0,
        metal_origin_shift_ry=None,
        pole_batch_size=4,
    )
    return NS(
        compute_mode=ComputeMode.GN_PPM,
        write_restart_tensors=bool(write_restart_tensors),
        sys_dim=3,
        do_G0=False,
        bispinor=False,
        bispinor_gw="bare_transverse",
        self_consistent=False,
        ppm=ppm_cfg,
        sigma=sigma_cfg,
        mpa=mpa_cfg,
        minimax_config=MinimaxConfig(target_error=1e-5),
        screening=NS(
            diagrams=ScreeningDiagrams.W_RPA,
            source="compute",
            coarsen_extreme_tails=bool(coarsen_extreme_tails),
        ),
        backend=NS(
            w_dyson_solver="local",
            distrib_la_batched_route="batch_reshard",
        ),
        head=NS(correction=HeadCorrection.OFF),
        debug=NS(
            gn_ppm_coarsen_extreme_tails=bool(coarsen_extreme_tails),
            odd_sigma_zero_d_reference=False,
        ),
    )


def _fit_ppm_resident(W_res, V_q, cfg, meta, mesh, *, trs_allowed: bool):
    """Exact production resident fit_ppm call (mirroring ppm_pipeline.py)."""
    from gw.ppm_sigma import fit_ppm
    from symmetry_maps import QirrOperator, q_negation_index

    W0_op = QirrOperator.of(W_res["static"])
    Wp_op = QirrOperator.of(W_res["probe"])
    V_op = QirrOperator.of(V_q)
    on_wedge = not W0_op.is_whole_zone()
    if on_wedge:
        W0_val = W0_op.values
        Wp_val = Wp_op.values
        V_val = V_op.restrict(W0_op).values
        q_star = W0_op.star_sizes()
        q_partner = W0_op.minus_q_partner(meta.kgrid, mesh)
        q_neg = None
        q_wedge_arg = dataclasses.replace(W0_op, values=None, load=None)
    else:
        W0_val = W0_op.unfold(mesh)
        Wp_val = Wp_op.unfold(mesh)
        V_val = V_op.unfold(mesh)
        q_star = None
        q_partner = None
        q_neg = q_negation_index(meta.kgrid)
        q_wedge_arg = None
    return fit_ppm(
        W0_val, Wp_val, V_val,
        probe_omega=1j * float(cfg.ppm.omega_p),
        mesh_xy=mesh,
        fallback_omega=float(cfg.ppm.fallback_omega),
        n_mu_logical=int(meta.n_rmu),
        mu_active_mask=meta.mu_active_mask,
        q_neg_index=q_neg,
        coarsen_extreme_tails=bool(cfg.screening.coarsen_extreme_tails),
        ordered_orientations=(not bool(trs_allowed)),
        q_star=q_star,
        q_partner=q_partner,
        q_wedge=q_wedge_arg,
        print_fn=lambda *a, **k: None,
    )


# ---------------------------------------------------------------------------
# Test 1: Automatic Budget Trigger & Hard CPU Backend Guard
# ---------------------------------------------------------------------------


def test_w24c_1_budget_trigger_and_hard_cpu_guard_p4():
    from gw.gw_config import ComputeMode, ScreeningDiagrams
    from gw.mpa.sigma import choose_sigma_pole_slabs
    from gw.screening import screening_host_staging_plan

    # 1. Hard CPU guard: ALWAYS stays resident even at budget = 1 byte and 73k sites!
    plan_cpu = screening_host_staging_plan(
        n_mu=73728, n_q=8, ranks=64, F_bytes=10e9,
        budget_bytes=1.0, platform="cpu", mode=ComputeMode.GN_PPM,
    )
    assert plan_cpu.mode == "resident"
    assert "cpu_backend" in plan_cpu.reason

    # Test-only override works on CPU for unit tests (always Tier 2)
    plan_cpu_force = screening_host_staging_plan(
        n_mu=16, n_q=4, ranks=4, F_bytes=1e6,
        budget_bytes=32e9, platform="cpu", mode=ComputeMode.GN_PPM,
        _force_host_staged=True,
    )
    assert plan_cpu_force.mode == "host_staged"
    assert plan_cpu_force.dyson_tier == 2
    assert not hasattr(plan_cpu_force, "dyson_t1_bytes")

    # 2. Small CUDA deck stays resident
    plan_small = screening_host_staging_plan(
        n_mu=1024, n_q=8, ranks=4, F_bytes=0.5e9,
        budget_bytes=32e9, platform="cuda", mode=ComputeMode.GN_PPM,
    )
    assert plan_small.mode == "resident"
    assert plan_small.dyson_tier == 0

    # 3. Medium-tight CUDA deck triggers Tier 2 directly (Tier 1 collapsed into Tier 2)
    # M = 16 * 16384^2 / 4 = 1.074 GB, QM = 8.590 GB -> resident ~30 GB > 20 GB -> T2
    # Wave 27F: PPM host accounting includes +2*M for retained Gamma rows (W0_gamma + W_probe_gamma).
    m_med = 16.0 * (16384.0 ** 2) / 4.0
    qm_med = 8.0 * m_med
    plan_med = screening_host_staging_plan(
        n_mu=16384, n_q=8, ranks=4, F_bytes=1.0e9,
        budget_bytes=20e9, platform="cuda", mode=ComputeMode.GN_PPM,
        host_budget_bytes=3.5 * qm_med, persist_w0=True,
    )
    assert plan_med.mode == "host_staged"
    assert plan_med.dyson_tier == 2
    assert plan_med.disk_backed_w0 is False
    assert plan_med.host_bytes == pytest.approx(3.0 * qm_med + 2.0 * m_med)

    # 3b. 3*QM + 2*M host-RAM pricing: 2.5*QM host budget MUST trigger disk_backed_w0=True (2*QM + 2*M live)!
    plan_med_25 = screening_host_staging_plan(
        n_mu=16384, n_q=8, ranks=4, F_bytes=1.0e9,
        budget_bytes=20e9, platform="cuda", mode=ComputeMode.GN_PPM,
        host_budget_bytes=2.5 * qm_med, persist_w0=True,
    )
    assert plan_med_25.mode == "host_staged"
    assert plan_med_25.dyson_tier == 2
    assert plan_med_25.disk_backed_w0 is True
    assert plan_med_25.host_bytes == pytest.approx(2.0 * qm_med + 2.0 * m_med)

    # 3c. COHSEX host-RAM pricing: 2*QM regardless of persist_w0 (V_host + chi0/W0_host live)
    plan_coh_p = screening_host_staging_plan(
        n_mu=16384, n_q=8, ranks=4, F_bytes=1.0e9,
        budget_bytes=20e9, platform="cuda", mode=ComputeMode.COHSEX,
        host_budget_bytes=3.5 * qm_med, persist_w0=True,
    )
    assert plan_coh_p.mode == "host_staged" and plan_coh_p.dyson_tier == 2
    assert plan_coh_p.host_bytes == pytest.approx(2.0 * qm_med)
    plan_coh_np = screening_host_staging_plan(
        n_mu=16384, n_q=8, ranks=4, F_bytes=1.0e9,
        budget_bytes=10e9, platform="cuda", mode=ComputeMode.COHSEX,
        host_budget_bytes=3.5 * qm_med, persist_w0=False,
    )
    assert plan_coh_np.mode == "host_staged" and plan_coh_np.dyson_tier == 2
    assert plan_coh_np.host_bytes == pytest.approx(2.0 * qm_med)

    # 3d. Broken-TRS PPM (trs_allowed=False) accounts for B_odd_host (+0.5625*QM -> 3.5625*QM + 2*M)
    plan_notrs = screening_host_staging_plan(
        n_mu=16384, n_q=8, ranks=4, F_bytes=1.0e9,
        budget_bytes=20e9, platform="cuda", mode=ComputeMode.GN_PPM,
        host_budget_bytes=4.0 * qm_med, persist_w0=True, trs_allowed=False,
    )
    assert plan_notrs.disk_backed_w0 is False
    assert plan_notrs.host_bytes == pytest.approx(3.5625 * qm_med + 2.0 * m_med)
    plan_notrs_disk = screening_host_staging_plan(
        n_mu=16384, n_q=8, ranks=4, F_bytes=1.0e9,
        budget_bytes=20e9, platform="cuda", mode=ComputeMode.GN_PPM,
        host_budget_bytes=3.2 * qm_med, persist_w0=True, trs_allowed=False,
    )
    assert plan_notrs_disk.disk_backed_w0 is True
    assert plan_notrs_disk.host_bytes == pytest.approx(2.5625 * qm_med + 2.0 * m_med)

    # 4. Production 73k-site CUDA deck with realistic cuSOLVERMp workspace + contexts triggers Tier 2
    plan_t2 = screening_host_staging_plan(
        n_mu=73728, n_q=8, ranks=64, F_bytes=10e9,
        budget_bytes=32e9, platform="cuda", mode=ComputeMode.GN_PPM,
        contexts_bytes=3.5e9, lu_ws_res_bytes=4.0e9,
        host_budget_bytes=100e9, persist_w0=True,
    )
    assert plan_t2.mode == "host_staged"
    assert plan_t2.dyson_tier == 2
    assert plan_t2.disk_backed_w0 is False

    # Tight host RAM triggers disk_backed_w0 when persist_w0=True
    plan_disk = screening_host_staging_plan(
        n_mu=73728, n_q=8, ranks=64, F_bytes=10e9,
        budget_bytes=32e9, platform="cuda", mode=ComputeMode.GN_PPM,
        contexts_bytes=3.5e9, lu_ws_res_bytes=4.0e9,
        host_budget_bytes=20e9, persist_w0=True,
    )
    assert plan_disk.mode == "host_staged"
    assert plan_disk.dyson_tier == 2
    assert plan_disk.disk_backed_w0 is True

    # 5. Disqualifiers stay resident even under tight GPU budget
    for label, kw in [
        ("w_bse", dict(diagrams=ScreeningDiagrams.W_BSE)),
        ("bgw_epsmat", dict(source="bgw_epsmat")),
        ("static_photon", dict(static_photon=True)),
        ("head_channel", dict(has_head_channel=True)),
        ("observing", dict(observing=True)),
        ("mpa_mode", dict(mode=ComputeMode.MPA)),
    ]:
        p_dis = screening_host_staging_plan(
            n_mu=73728, n_q=8, ranks=64, F_bytes=10e9,
            budget_bytes=32e9, platform="cuda",
            **({"mode": ComputeMode.GN_PPM} | kw),
        )
        assert p_dis.mode == "resident", f"disqualifier {label} must stay resident"

    # 6. Hard CPU guard for K-slab Sigma (`choose_sigma_pole_slabs`)
    mesh = _mesh4((2, 2))
    pair = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=24101)
    nosym = pair["nosym"]
    k_plan = nosym["wfns"].green_parent.plan
    assert choose_sigma_pole_slabs(
        mesh_xy=mesh, kgrid=nosym["meta"].kgrid, k_unfold_plan=k_plan,
        q_wedge=nosym["V_q"], face_shape=(9, 8, 12, 1), face_band_extent=4,
        n_q_pole=9, n_p_batch=1, has_odd=False, omega_is_complex=False,
        F_bytes=1e9, budget_bytes=1.0,  # 1 byte budget on CPU -> still None!
    ) is None


# ---------------------------------------------------------------------------
# Test 2: 1-q Host-Staged solve_w Tier 1 & Tier 2 vs Resident (P=4)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dyson_solver", ["local", "distributed"])
@pytest.mark.parametrize("n_log,n_ext", [(12, 12), (10, 12)])
def test_w24c_2_solve_w_host_staged_tier1_and_tier2_p4(monkeypatch, dyson_solver, n_log, n_ext):
    from common import collectives
    from common.collectives import device_put_process_local
    from gw import w_isdf
    from gw.w_isdf import solve_w

    mesh = _mesh4((2, 2))
    if dyson_solver == "distributed":
        # Exercise the real distributed _solve_dist path via pure-JAX native2d when
        # liblorrax_ffi_host.so (ScaLAPACK) is not built on CPU.
        import importlib
        _dla_plan = importlib.import_module("distrib_la.plan")
        _orig_resolve = _dla_plan.resolve_backend

        def _resolve_native2d(op, requested, mesh_xy, **kw):
            if op == "solve_lu" and str(requested).strip().lower() == "distributed":
                return _orig_resolve(op, "native2d", mesh_xy, **kw)
            return _orig_resolve(op, requested, mesh_xy, **kw)

        monkeypatch.setattr(_dla_plan, "resolve_backend", _resolve_native2d)
        w_isdf._w_solve_cache.clear()
    face = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(24200 + n_log + (100 if dyson_solver == "distributed" else 0))
    nq = 5

    # Build positive-definite V and negative-definite chi0 on logical [0:n_log, 0:n_log]
    V_np = np.zeros((nq, n_ext, n_ext), dtype=np.complex128)
    chi_np = np.zeros((nq, n_ext, n_ext), dtype=np.complex128)
    for q in range(nq):
        a = (rng.normal(size=(n_log, n_log)) + 1j * rng.normal(size=(n_log, n_log))) * 0.25
        b = (rng.normal(size=(n_log, n_log)) + 1j * rng.normal(size=(n_log, n_log))) * 0.20
        V_np[q, :n_log, :n_log] = a @ a.conj().T + 0.5 * np.eye(n_log)
        chi_np[q, :n_log, :n_log] = -(b @ b.conj().T + 0.3 * np.eye(n_log))

    meta = NS(n_rmu=n_log, nk_tot=nq, kgrid=(nq, 1, 1), nspin=1, nspinor=1, nspinor_wfnfile=1)

    # Reference resident solve
    V_res = device_put_process_local(V_np, face)
    chi_res = device_put_process_local(chi_np, face)
    W_ref = np.asarray(solve_w(V_res, chi_res, meta, mesh, dyson_solver=dyson_solver))

    # Mixed (V_spill, device chi0): auto-promotes to Tier 2 and restores device jax.Array!
    V_spill = collectives.spill_to_q_host(device_put_process_local(V_np, face), delete=True)
    chi_mixed = device_put_process_local(chi_np, face)
    W_mixed_dev = solve_w(V_spill, chi_mixed, meta, mesh, dyson_solver=dyson_solver)
    assert isinstance(W_mixed_dev, jax.Array), "mixed (V_spill, chi_dev) must restore jax.Array when out_host is None"
    W_mixed = np.asarray(W_mixed_dev)
    err_mixed = float(np.max(np.abs(W_mixed - W_ref)))
    assert err_mixed < 1e-13, f"Auto-promoted Tier 2 parity failed ({dyson_solver}, {n_log}/{n_ext}): {err_mixed:.3e}"
    assert collectives.q_host_spill_nbytes(V_spill) > 0, "auto-promoted solve must not release caller V_spill"

    # Tier 2: BOTH V_q and chi0 on QHostSpill -> out_host + on_q_solved + release_chi
    chi_spill = collectives.spill_to_q_host(device_put_process_local(chi_np, face), delete=True)
    W_out_host = collectives.allocate_q_host_spill((nq, n_ext, n_ext), np.complex128, face)
    seen_q: list[int] = []
    cb_max_err = [0.0]

    def _on_q(q_idx, W_1q):
        seen_q.append(int(q_idx))
        cb_max_err[0] = max(cb_max_err[0], float(np.max(np.abs(np.asarray(W_1q) - W_ref[q_idx:q_idx + 1]))))
        return W_1q

    ret_t2 = solve_w(
        V_spill, chi_spill, meta, mesh, dyson_solver=dyson_solver,
        out_host=W_out_host, on_q_solved=_on_q, release_chi=True, write_output=True,
    )
    assert ret_t2 is W_out_host
    assert seen_q == list(range(nq))
    assert cb_max_err[0] < 1e-13
    assert collectives.q_host_spill_nbytes(chi_spill) == 0, "release_chi=True must free chi0 per-q"
    W_t2 = np.asarray(collectives.restore_q_host_spill(W_out_host, consume=True))
    err_t2 = float(np.max(np.abs(W_t2 - W_ref)))
    assert err_t2 < 1e-13, f"Tier 2 parity failed ({dyson_solver}, {n_log}/{n_ext}): {err_t2:.3e}"

    # Tier 2 fused probe style: write_output=False (callback consumes 1-q W directly)
    chi_spill2 = collectives.spill_to_q_host(device_put_process_local(chi_np, face), delete=True)
    fused_rows = {}

    def _on_q_consume(q_idx, W_1q):
        fused_rows[int(q_idx)] = np.asarray(W_1q).copy()
        return None

    ret_fused = solve_w(
        V_spill, chi_spill2, meta, mesh, dyson_solver=dyson_solver,
        on_q_solved=_on_q_consume, release_chi=True, write_output=False,
    )
    assert ret_fused is None
    assert collectives.q_host_spill_nbytes(chi_spill2) == 0
    W_fused = np.concatenate([fused_rows[q] for q in range(nq)], axis=0)
    assert float(np.max(np.abs(W_fused - W_ref))) < 1e-13


# ---------------------------------------------------------------------------
# Test 3: Fused 1-q GN-PPM + Tail Coarsening + Invalid-Static Reconstruction
#         across ALL 4 combinations {TRS, broken-TRS} x {IBZ, nosym}
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("trs_allowed", [True, False])
def test_w24c_3_fused_gn_ppm_all_4_sym_trs_and_ibz_invariance_p4(monkeypatch, trs_allowed):
    from common import collectives
    from ffi import fft as F
    from gw.gw_config import ComputeMode, ScreeningDiagrams
    from gw.minimax_screening import build_static_quadrature
    from gw.ppm_sigma import compute_sigma_c_ppm_omega_grid, fit_ppm
    from gw.screening import compute_screening_model
    from lxkit import memory

    mesh = _mesh4((2, 2))
    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)
    pair = _build_symmetric_crystal_pair(mesh, trs_allowed=trs_allowed, seed=24300 + int(trs_allowed))
    # Use a non-default fallback_omega (1.7 != 2.0) to exercise the general (-2/fallback)*B formula!
    cfg = _make_gn_ppm_config(
        fallback_omega=1.7, invalid_mode="static_limit", coarsen_extreme_tails=True,
    )
    omega_grid_ry = np.array([-0.35, 0.0, 0.45], dtype=np.float64)

    sigma_by_sym = {}
    with F.xla_reference():
        for sym_kind in ("ibz", "nosym"):
            fx = pair[sym_kind]
            wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
            quad, e_ref = build_static_quadrature(
                wfns, cfg.minimax_config, print_fn=lambda *a, **k: None,
            )

            # 1. Resident baseline
            W_res = compute_screening_model(
                ComputeMode.GN_PPM, wfns, V_q, quad=quad, e_ref=e_ref, sym=sym,
                centroid_indices=cidx, config=cfg, meta=meta, mesh_xy=mesh,
                run_dir="/tmp", label="res", material_class="insulator",
                _force_host_staged=False, print_fn=lambda *a, **k: None,
            )
            ppm_res = _fit_ppm_resident(W_res, V_q, cfg, meta, mesh, trs_allowed=trs_allowed)
            sig_res = compute_sigma_c_ppm_omega_grid(
                wfns, ppm_res, meta, mesh,
                ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
                ansatz="gn_ppm", screening_diagrams=ScreeningDiagrams.W_RPA,
                omega_grid_ry=omega_grid_ry, consume_ppm=False,
                print_fn=lambda *a, **k: None,
            )
            sig_res_np = np.asarray(sig_res.sigma_c_kij.point(0))
            sigma_by_sym[sym_kind] = sig_res_np

            if not trs_allowed:
                assert ppm_res.B_odd_q is not None
                max_odd = float(np.max(np.abs(np.asarray(ppm_res.B_odd_q))))
                assert max_odd > 1e-4, f"broken-TRS fixture must have nonzero B_odd_q, got {max_odd}"
            else:
                assert ppm_res.B_odd_q is None

            # Also verify resident reconstruction when Wc0_q is None gives < 1e-13 parity!
            ppm_no_wc0 = dataclasses.replace(ppm_res, Wc0_q=None)
            sig_no_wc0 = compute_sigma_c_ppm_omega_grid(
                wfns, ppm_no_wc0, meta, mesh,
                ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
                ansatz="gn_ppm", screening_diagrams=ScreeningDiagrams.W_RPA,
                omega_grid_ry=omega_grid_ry, consume_ppm=False,
                print_fn=lambda *a, **k: None,
            )
            assert float(np.max(np.abs(np.asarray(sig_no_wc0.sigma_c_kij.point(0)) - sig_res_np))) < 1e-13

            # 2. Host-staged Tier 2 parity against resident!
            # Pass a copy of V_q as QHostSpill so we verify progressive release_v=True too
            V_copy = dataclasses.replace(
                V_q, values=collectives.spill_to_q_host(V_q.values, delete=False)
            )
            W_hs = compute_screening_model(
                ComputeMode.GN_PPM, wfns, V_copy, quad=quad, e_ref=e_ref, sym=sym,
                centroid_indices=cidx, config=cfg, meta=meta, mesh_xy=mesh,
                run_dir="/tmp", label="hs_t2", material_class="insulator",
                _force_host_staged=True,
                release_v=True, release_w0=True,
                print_fn=lambda *a, **k: None,
            )
            assert W_hs["_host_staged_plan"].dyson_tier == 2
            assert collectives.q_host_spill_nbytes(V_copy.values) == 0, (
                "release_v=True must progressively free V_host"
            )
            ppm_hs = W_hs["ppm_prefitted"]
            assert ppm_hs.host_staged is True
            assert ppm_hs.Wc0_q is None

            om_hs = np.asarray(collectives.restore_q_host_spill(ppm_hs.Omega_q, consume=False))
            b_hs = np.asarray(collectives.restore_q_host_spill(ppm_hs.B_q, consume=False))
            val_hs = np.asarray(collectives.restore_q_host_spill(ppm_hs.valid_mask_q, consume=False))

            assert np.array_equal(val_hs, np.asarray(ppm_res.valid_mask_q)), (
                f"valid_mask mismatch (trs={trs_allowed}, {sym_kind})"
            )
            err_om = float(np.max(np.abs(om_hs - np.asarray(ppm_res.Omega_q))))
            err_b = float(np.max(np.abs(b_hs - np.asarray(ppm_res.B_q))))
            assert err_om < 1e-13, f"Omega parity failed (trs={trs_allowed}, {sym_kind}): {err_om:.3e}"
            assert err_b < 1e-13, f"B parity failed (trs={trs_allowed}, {sym_kind}): {err_b:.3e}"
            if not trs_allowed:
                d_hs = np.asarray(collectives.restore_q_host_spill(ppm_hs.B_odd_q, consume=False))
                err_d = float(np.max(np.abs(d_hs - np.asarray(ppm_res.B_odd_q))))
                assert err_d < 1e-13, f"B_odd parity failed ({sym_kind}): {err_d:.3e}"
                assert abs(ppm_hs.probe_hermiticity_residual - ppm_res.probe_hermiticity_residual) < 1e-13
                assert abs(ppm_hs.odd_even_residue_ratio - ppm_res.odd_even_residue_ratio) < 1e-13

            # End-to-end Sigma_c from host-staged PPMBuildResult (with consume_ppm=True)
            sig_hs = compute_sigma_c_ppm_omega_grid(
                wfns, ppm_hs, meta, mesh,
                ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
                ansatz="gn_ppm", screening_diagrams=ScreeningDiagrams.W_RPA,
                omega_grid_ry=omega_grid_ry, consume_ppm=True,
                print_fn=lambda *a, **k: None,
            )
            err_sig = float(np.max(np.abs(np.asarray(sig_hs.sigma_c_kij.point(0)) - sig_res_np)))
            assert err_sig < 1e-13, (
                f"Sigma_c host-staged parity failed (trs={trs_allowed}, {sym_kind}): {err_sig:.3e}"
            )

    # 3. IBZ == nosym physical invariance (with coarsen_extreme_tails=False, as required for
    #    strict parity gates because exact-int64 order-statistic tie-breaks can split symmetry
    #    orbits by 1 ULP on nosym when budget < orbit size; verify BOTH resident and host-staged!).
    cfg_exact = _make_gn_ppm_config(
        fallback_omega=1.7, invalid_mode="static_limit", coarsen_extreme_tails=False,
    )
    sigma_exact_res = {}
    sigma_exact_hs = {}
    with F.xla_reference():
        for sym_kind in ("ibz", "nosym"):
            fx = pair[sym_kind]
            wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
            quad, e_ref = build_static_quadrature(
                wfns, cfg_exact.minimax_config, print_fn=lambda *a, **k: None,
            )
            W_r = compute_screening_model(
                ComputeMode.GN_PPM, wfns, V_q, quad=quad, e_ref=e_ref, sym=sym,
                centroid_indices=cidx, config=cfg_exact, meta=meta, mesh_xy=mesh,
                run_dir="/tmp", label="exact_res", material_class="insulator",
                _force_host_staged=False, print_fn=lambda *a, **k: None,
            )
            ppm_r = _fit_ppm_resident(W_r, V_q, cfg_exact, meta, mesh, trs_allowed=trs_allowed)
            sigma_exact_res[sym_kind] = np.asarray(
                compute_sigma_c_ppm_omega_grid(
                    wfns, ppm_r, meta, mesh,
                    ppm_cfg=cfg_exact.ppm, sigma_cfg=cfg_exact.sigma, mpa_cfg=cfg_exact.mpa,
                    ansatz="gn_ppm", screening_diagrams=ScreeningDiagrams.W_RPA,
                    omega_grid_ry=omega_grid_ry, consume_ppm=False,
                    print_fn=lambda *a, **k: None,
                ).sigma_c_kij.point(0)
            )
            V_sp = dataclasses.replace(
                V_q, values=collectives.spill_to_q_host(V_q.values, delete=False)
            )
            W_h = compute_screening_model(
                ComputeMode.GN_PPM, wfns, V_sp, quad=quad, e_ref=e_ref, sym=sym,
                centroid_indices=cidx, config=cfg_exact, meta=meta, mesh_xy=mesh,
                run_dir="/tmp", label="exact_hs", material_class="insulator",
                _force_host_staged=True,
                _coarsen_extreme_tails=False,
                release_v=True, release_w0=True, print_fn=lambda *a, **k: None,
            )
            sigma_exact_hs[sym_kind] = np.asarray(
                compute_sigma_c_ppm_omega_grid(
                    wfns, W_h["ppm_prefitted"], meta, mesh,
                    ppm_cfg=cfg_exact.ppm, sigma_cfg=cfg_exact.sigma, mpa_cfg=cfg_exact.mpa,
                    ansatz="gn_ppm", screening_diagrams=ScreeningDiagrams.W_RPA,
                    omega_grid_ry=omega_grid_ry, consume_ppm=True,
                    print_fn=lambda *a, **k: None,
                ).sigma_c_kij.point(0)
            )
            assert float(np.max(np.abs(sigma_exact_hs[sym_kind] - sigma_exact_res[sym_kind]))) < 1e-13

    err_ibz_nosym_res = float(np.max(np.abs(sigma_exact_res["ibz"] - sigma_exact_res["nosym"])))
    err_ibz_nosym_hs = float(np.max(np.abs(sigma_exact_hs["ibz"] - sigma_exact_hs["nosym"])))
    assert err_ibz_nosym_res < 1e-12, (
        f"IBZ vs nosym resident Sigma_c invariance failed (trs={trs_allowed}): {err_ibz_nosym_res:.3e}"
    )
    assert err_ibz_nosym_hs < 1e-12, (
        f"IBZ vs nosym host-staged Sigma_c invariance failed (trs={trs_allowed}): {err_ibz_nosym_hs:.3e}"
    )


# ---------------------------------------------------------------------------
# Test 4: 1-q Streaming persist_w0 + W0_lr finish_from_fchiw + disk_backed_w0
# ---------------------------------------------------------------------------


def test_w24c_4_persist_w0_w0_lr_and_disk_backed_w0_p4(monkeypatch, tmp_path):
    from common import collectives
    from common.collectives import device_put_process_local
    from ffi import fft as F
    from gw import lr_channels as LC
    from gw import restart_q_storage as RQS
    from gw.gw_config import ComputeMode
    from gw.gw_output import _stream_write_w0_slab
    from gw.minimax_screening import build_static_quadrature
    from gw.ppm_sigma import fit_ppm
    from gw.screening import (
        ScreeningHostStagingPlan,
        compute_screening_host_staged,
        compute_screening_model,
        screening_requests_for,
    )
    from lxkit import memory
    from runtime.padding import padded_mu_extent

    mesh = _mesh4((2, 2))
    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)
    face = NamedSharding(mesh, P(None, "x", "y"))

    # Part A: lr_channels.finish_from_fchiw vs lr_channels.finish (2D & 3D)
    from ffi import _services as _svc
    _svc.ensure_on_path()
    from vcoul import lr_channels as _vcoul_lr
    from gw import w_isdf as _WI
    monkeypatch.setattr(_WI, "_w_solve_pref_scalar", lambda _m: 1.0)
    for sys_dim in (2, 3):
        rng = np.random.default_rng(24400 + sys_dim)
        kgrid = (2, 2, 1) if sys_dim == 2 else (2, 1, 1)
        nq = int(np.prod(kgrid))
        q_frac = np.stack(np.unravel_index(np.arange(nq), kgrid), 1) / np.asarray(kgrid, np.float64)
        bvec = np.diag([0.5, 0.5, 0.25]) if sys_dim == 2 else np.diag([0.6, 0.6, 0.6])
        cell_vol = float((2.0 * np.pi) ** 3 / abs(np.linalg.det(bvec)))
        n_rmu = 10
        carrier = int(padded_mu_extent(n_rmu, mesh))
        n_z = LC.slab_shells(bvec) if sys_dim == 2 else 0
        ch = _vcoul_lr(q_frac, bvec=bvec, sys_dim=sys_dim, n_z=n_z)
        n_ch = int(ch.gvec.shape[1])

        F_np = np.zeros((nq, n_ch, carrier), dtype=np.complex128)
        F_np[:, :, :n_rmu] = (rng.normal(size=(nq, n_ch, n_rmu)) + 1j * rng.normal(size=(nq, n_ch, n_rmu))) * 0.1
        V_np = np.zeros((nq, carrier, carrier), dtype=np.complex128)
        chi0_np = np.zeros((nq, carrier, carrier), dtype=np.complex128)
        W_np = np.zeros((nq, carrier, carrier), dtype=np.complex128)
        eye_l = np.eye(n_rmu, dtype=np.complex128)
        for q in range(nq):
            a = rng.normal(size=(n_rmu, n_rmu)) + 1j * rng.normal(size=(n_rmu, n_rmu))
            b = rng.normal(size=(n_rmu, n_rmu)) + 1j * rng.normal(size=(n_rmu, n_rmu))
            F_q = F_np[q, :, :n_rmu]
            v_sr = 0.05 * (a @ a.conj().T) + 0.5 * eye_l
            v_l = F_q.conj().T @ np.diag(np.asarray(ch.v[q], dtype=np.float64)) @ F_q + v_sr
            c_l = -0.01 * (b @ b.conj().T + 0.2 * eye_l)
            w_l = np.linalg.solve(eye_l - v_l @ c_l, v_l)
            V_np[q, :n_rmu, :n_rmu] = v_l
            chi0_np[q, :n_rmu, :n_rmu] = c_l
            W_np[q, :n_rmu, :n_rmu] = w_l

        F_dev = device_put_process_local(F_np, NamedSharding(mesh, P(None, None, ("x", "y"))))
        chi0_dev = device_put_process_local(chi0_np, face)
        W_dev = device_put_process_local(W_np, face)
        cfg_lr = NS(input_dir=str(tmp_path), head=NS(mc_average_vcoul_body=False))
        meta_lr = NS(
            sys_dim=sys_dim, n_rmu=n_rmu, kgrid=kgrid, nk_tot=nq,
            cell_volume=cell_vol, bvec=bvec, mu_basis=None,
            nspin=1, nspinor=1, nspinor_wfnfile=1,
        )
        wedge_lr = ({"q_irr_frac": q_frac}, None)
        with RQS.capture_scope():
            RQS.deposit_bare_lr_channels(
                dict(
                    F_spill=collectives.spill_to_host(F_dev),
                    q_frac=np.ascontiguousarray(q_frac, dtype=np.float64),
                    bvec=np.ascontiguousarray(bvec, dtype=np.float64),
                    cell_volume=cell_vol,
                    sys_dim=sys_dim,
                    n_z=n_z,
                    gvec=np.ascontiguousarray(ch.gvec, dtype=np.int32),
                    n_rmu=n_rmu,
                    mesh_shape=(int(mesh.shape["x"]), int(mesh.shape["y"])),
                    device_ids=tuple(int(d.id) for d in np.asarray(mesh.devices).flat),
                )
            )
            st1 = LC.begin(chi0_dev, config=cfg_lr, meta=meta_lr, sym=None,
                           centroid_indices=None, wedge=wedge_lr, mesh_xy=mesh)
            assert st1 is not None
            LC.finish(st1, W_dev)
            ref_lr = RQS.take_lr_channels()

            st2 = LC.begin(chi0_dev, config=cfg_lr, meta=meta_lr, sym=None,
                           centroid_indices=None, wedge=wedge_lr, mesh_xy=mesh)
            fchiw_list = [LC.fchiw_slice(st2, q, W_dev[q:q + 1]) for q in range(nq)]
            LC.finish_from_fchiw(st2, fchiw_list)
            got_lr = RQS.take_lr_channels()
        RQS.clear_bare_lr_channels()

        assert ref_lr is not None and got_lr is not None
        assert float(np.max(np.abs(np.asarray(got_lr["Ft"]) - np.asarray(ref_lr["Ft"])))) < 1e-14
        assert float(np.max(np.abs(np.asarray(got_lr["P"]) - np.asarray(ref_lr["P"])))) < 1e-14

    # Part B: _stream_write_w0_slab from QHostSpill vs resident jax.Array (IBZ + whole-zone)
    pair = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=24450)
    for kind in ("ibz", "nosym"):
        fx = pair[kind]
        W_op = fx["V_q"]
        W_arr = W_op.values
        W_spill = collectives.spill_to_q_host(W_arr, delete=False)
        f_res = tmp_path / f"w0_res_{kind}.h5"
        f_hs = tmp_path / f"w0_hs_{kind}.h5"
        with h5py.File(f_res, "w"), h5py.File(f_hs, "w"):
            pass
        _stream_write_w0_slab(
            str(f_res), W_arr, n_rmu_logical=fx["meta"].n_rmu,
            mesh=mesh, mu_basis=fx["meta"].mu_basis, qirr=None, name="W0_qmunu",
        )
        _stream_write_w0_slab(
            str(f_hs), W_spill, n_rmu_logical=fx["meta"].n_rmu,
            mesh=mesh, mu_basis=fx["meta"].mu_basis, qirr=None, name="W0_qmunu",
        )
        with h5py.File(f_res, "r") as hf_r, h5py.File(f_hs, "r") as hf_h:
            a_r = np.asarray(hf_r["W0_qmunu"])
            a_h = np.asarray(hf_h["W0_qmunu"])
            assert a_r.shape == a_h.shape
            assert float(np.max(np.abs(a_r - a_h))) < 1e-14

    # Part C: disk_backed_w0=True end-to-end inside compute_screening_host_staged
    fx = pair["ibz"]
    wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
    cfg = _make_gn_ppm_config(write_restart_tensors=True)
    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            wfns, cfg.minimax_config, print_fn=lambda *a, **k: None,
        )
        W_res = compute_screening_model(
            ComputeMode.GN_PPM, wfns, V_q, quad=quad, e_ref=e_ref, sym=sym,
            centroid_indices=cidx, config=cfg, meta=meta, mesh_xy=mesh,
            run_dir=str(tmp_path), label="res_disk", material_class="insulator",
            _force_host_staged=False, print_fn=lambda *a, **k: None,
        )
        ppm_res = _fit_ppm_resident(W_res, V_q, cfg, meta, mesh, trs_allowed=True)
        disk_file = tmp_path / "tensors_disk_w0.h5"
        with h5py.File(disk_file, "w"):
            pass
        disk_plan = ScreeningHostStagingPlan(
            mode="host_staged", dyson_tier=2, disk_backed_w0=True,
            reason="test_disk_backed_w0",
            resident_peak_bytes=0.0, staged_peak_bytes=0.0,
            dyson_t2_bytes=0.0,
            budget_bytes=0.0, host_bytes=0.0,
        )
        V_spill_op = dataclasses.replace(V_q, values=collectives.spill_to_q_host(V_q.values, delete=False))
        W_disk = compute_screening_host_staged(
            wfns, V_spill_op, screening_requests_for(ComputeMode.GN_PPM, cfg),
            quad=quad, e_ref=e_ref, sym=sym, centroid_indices=cidx,
            config=cfg, meta=meta, mesh_xy=mesh, host_plan=disk_plan,
            release_v=True, release_w0=False, tensors_filename=str(disk_file),
            print_fn=lambda *a, **k: None,
        )
    assert W_disk.get("_w0_flushed_to_disk") is True
    assert collectives.q_host_spill_nbytes(W_disk["static"].values) == 0, (
        "disk_backed_w0 must release W0 host RAM right after HDF5 flush"
    )
    ppm_disk = W_disk["ppm_prefitted"]
    om_disk = np.asarray(collectives.restore_q_host_spill(ppm_disk.Omega_q, consume=True))
    b_disk = np.asarray(collectives.restore_q_host_spill(ppm_disk.B_q, consume=True))
    assert float(np.max(np.abs(om_disk - np.asarray(ppm_res.Omega_q)))) < 1e-13
    assert float(np.max(np.abs(b_disk - np.asarray(ppm_res.B_q)))) < 1e-13

    # Verify disk W0_qmunu matches resident W0 unpacked!
    f_ref_disk = tmp_path / "tensors_ref_w0.h5"
    with h5py.File(f_ref_disk, "w"):
        pass
    _stream_write_w0_slab(
        str(f_ref_disk), W_res["static"].values, n_rmu_logical=meta.n_rmu,
        mesh=mesh, mu_basis=meta.mu_basis, qirr=None, name="W0_qmunu",
    )
    with h5py.File(disk_file, "r") as hf_d, h5py.File(f_ref_disk, "r") as hf_r:
        assert float(np.max(np.abs(np.asarray(hf_d["W0_qmunu"]) - np.asarray(hf_r["W0_qmunu"])))) < 1e-14


# ---------------------------------------------------------------------------
# Test 5: K-Slab Host-Staged pole_store for Sigma (K=2 and K=3, TRS & non-TRS)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("trs_allowed", [True, False])
def test_w24c_5_k_slab_host_staged_sigma_p4(monkeypatch, trs_allowed):
    from common import collectives
    from ffi import fft as F
    from gw.gw_config import ComputeMode, ScreeningDiagrams
    from gw.minimax_screening import build_static_quadrature
    from gw.mpa.sigma import MemoryPoleSource, compute_sigma_c_mpa_omega_grid
    from gw.ppm_sigma import compute_sigma_c_ppm_omega_grid, fit_ppm
    from gw.ppm_tau_kernel import plan_sigma_pole_slabs
    from gw.screening import compute_screening_model
    from lxkit import memory

    mesh = _mesh4((2, 2))
    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)
    pair = _build_symmetric_crystal_pair(mesh, trs_allowed=trs_allowed, seed=24500 + int(trs_allowed))
    # Test on IBZ wedge (nontrivial symmetry orbits + local_rows=6 -> cuts allow K=2 and K=3!)
    fx = pair["ibz"]
    wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
    cfg = _make_gn_ppm_config(invalid_mode="static_limit", coarsen_extreme_tails=True)
    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            wfns, cfg.minimax_config, print_fn=lambda *a, **k: None,
        )

        W_res = compute_screening_model(
            ComputeMode.GN_PPM, wfns, V_q, quad=quad, e_ref=e_ref, sym=sym,
            centroid_indices=cidx, config=cfg, meta=meta, mesh_xy=mesh,
            run_dir="/tmp", label="kslab_res", material_class="insulator",
            _force_host_staged=False, print_fn=lambda *a, **k: None,
        )
        ppm_res = _fit_ppm_resident(W_res, V_q, cfg, meta, mesh, trs_allowed=trs_allowed)

        # Confirm plan_sigma_pole_slabs genuinely splits local_rows for K=2 and K=3!
        k_plan = wfns.green_parent.plan
        n_pk = int(meta.mu_basis.n_packed)
        p2 = plan_sigma_pole_slabs(
            k_unfold_plan=k_plan, q_wedge=ppm_res.q_wedge,
            face_shape=(k_plan.n_parent, int(wfns.slices.nb_sigma_sum), n_pk, 1),
            face_band_extent=int(meta.nb_sigma), mesh_xy=mesh, kgrid=meta.kgrid,
            target_slabs=2,
        )
        p3 = plan_sigma_pole_slabs(
            k_unfold_plan=k_plan, q_wedge=ppm_res.q_wedge,
            face_shape=(k_plan.n_parent, int(wfns.slices.nb_sigma_sum), n_pk, 1),
            face_band_extent=int(meta.nb_sigma), mesh_xy=mesh, kgrid=meta.kgrid,
            target_slabs=3,
        )
        assert p2 is not None and p2.n_slabs == 2
        assert p3 is not None and p3.n_slabs == 3

        omega_grid_ry = np.array([-0.4, 0.0, 0.5], dtype=np.float64)

        # A) Grid mode: K=1 resident vs K=2, K=3 (both resident MemoryPoleSource and host_staged!)
        sig_grid_k1 = compute_sigma_c_ppm_omega_grid(
            wfns, ppm_res, meta, mesh,
            ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
            ansatz="gn_ppm", screening_diagrams=ScreeningDiagrams.W_RPA,
            omega_grid_ry=omega_grid_ry, consume_ppm=False,
            _force_pole_slabs=1, print_fn=lambda *a, **k: None,
        )
        ref_grid = np.asarray(sig_grid_k1.sigma_c_kij.point(0))

        for k_slabs in (2, 3):
            # Resident MemoryPoleSource with K-slab host staging
            sig_k_res = compute_sigma_c_ppm_omega_grid(
                wfns, ppm_res, meta, mesh,
                ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
                ansatz="gn_ppm", screening_diagrams=ScreeningDiagrams.W_RPA,
                omega_grid_ry=omega_grid_ry, consume_ppm=False,
                _force_pole_slabs=k_slabs, print_fn=lambda *a, **k: None,
            )
            err_r = float(np.max(np.abs(np.asarray(sig_k_res.sigma_c_kij.point(0)) - ref_grid)))
            assert err_r < 1e-13, f"K={k_slabs} resident grid parity failed (trs={trs_allowed}): {err_r:.3e}"

            # Host-staged PPMBuildResult (QHostSpill) + host-staged MemoryPoleSource + K-slab!
            ppm_hs = dataclasses.replace(
                ppm_res,
                Wc0_q=None,
                Omega_q=collectives.spill_to_q_host(ppm_res.Omega_q, delete=False),
                B_q=collectives.spill_to_q_host(ppm_res.B_q, delete=False),
                valid_mask_q=collectives.spill_to_q_host(ppm_res.valid_mask_q, delete=False),
                B_odd_q=(None if ppm_res.B_odd_q is None
                         else collectives.spill_to_q_host(ppm_res.B_odd_q, delete=False)),
                host_staged=True,
            )
            sig_k_hs = compute_sigma_c_ppm_omega_grid(
                wfns, ppm_hs, meta, mesh,
                ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
                ansatz="gn_ppm", screening_diagrams=ScreeningDiagrams.W_RPA,
                omega_grid_ry=omega_grid_ry, consume_ppm=True,
                _force_pole_slabs=k_slabs, print_fn=lambda *a, **k: None,
            )
            err_h = float(np.max(np.abs(np.asarray(sig_k_hs.sigma_c_kij.point(0)) - ref_grid)))
            assert err_h < 1e-13, f"K={k_slabs} host_staged grid parity failed (trs={trs_allowed}): {err_h:.3e}"

        # B) OnShellRequest mode (exercises defer_finish=True, antihermitian delta, pair + slots!)
        from gw.ppm_sigma import on_shell_request
        from common.units import RYD_TO_EV

        e_dft_ev = np.asarray(wfns.enk[:, :meta.nb_sigma], dtype=np.float64) * RYD_TO_EV
        e_eval_ev = e_dft_ev + 0.07  # shifted slightly from DFT to exercise both eval0 and dft0!

        def _req_for(ef_ry):
            ef_ev = float(ef_ry) * RYD_TO_EV
            return on_shell_request(
                e_eval_rel_ev=e_eval_ev - ef_ev,
                e_dft_rel_ev=e_dft_ev - ef_ev,
                omega_range_ev=np.array([-5.0, 5.0], dtype=np.float64),
                out_of_grid="static",
                irr_idx=k_plan.irr_idx,
                n_parent=k_plan.n_parent,
            )

        sig_os_k1 = compute_sigma_c_ppm_omega_grid(
            wfns, ppm_res, meta, mesh,
            ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
            ansatz="gn_ppm", screening_diagrams=ScreeningDiagrams.W_RPA,
            request_for=_req_for, consume_ppm=False,
            _force_pole_slabs=1, print_fn=lambda *a, **k: None,
        )
        os_k1 = sig_os_k1.sigma_c_kij.point(0)
        os_ref_pair = np.asarray(os_k1.pair)
        os_ref_slots = np.asarray(os_k1.slots)
        os_ref_diag_pair = os_k1.diagonal("pair")
        os_ref_diag_deriv = os_k1.diagonal("derivative")

        for k_slabs in (2, 3):
            ppm_hs_os = dataclasses.replace(
                ppm_res,
                Wc0_q=None,
                Omega_q=collectives.spill_to_q_host(ppm_res.Omega_q, delete=False),
                B_q=collectives.spill_to_q_host(ppm_res.B_q, delete=False),
                valid_mask_q=collectives.spill_to_q_host(ppm_res.valid_mask_q, delete=False),
                B_odd_q=(None if ppm_res.B_odd_q is None
                         else collectives.spill_to_q_host(ppm_res.B_odd_q, delete=False)),
                host_staged=True,
            )
            sig_os_k = compute_sigma_c_ppm_omega_grid(
                wfns, ppm_hs_os, meta, mesh,
                ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
                ansatz="gn_ppm", screening_diagrams=ScreeningDiagrams.W_RPA,
                request_for=_req_for, consume_ppm=True,
                _force_pole_slabs=k_slabs, print_fn=lambda *a, **k: None,
            )
            os_k = sig_os_k.sigma_c_kij.point(0)
            assert float(np.max(np.abs(np.asarray(os_k.pair) - os_ref_pair))) < 1e-13
            assert float(np.max(np.abs(np.asarray(os_k.slots) - os_ref_slots))) < 1e-13
            assert float(np.max(np.abs(os_k.diagonal("pair") - os_ref_diag_pair))) < 1e-13
            assert float(np.max(np.abs(os_k.diagonal("derivative") - os_ref_diag_deriv))) < 1e-13


# ---------------------------------------------------------------------------
# Test 6: Early Sigma_x + QSGW V_q_host Reuse + ProductionReport Timing Scope
# ---------------------------------------------------------------------------


def test_w24c_6_early_sigma_x_qsgw_v_reuse_and_timing_report_p4(monkeypatch, tmp_path):
    from common import collectives
    from ffi import fft as F
    from gw.gw_config import ComputeMode
    from gw.production_report import GWProductionReport
    from gw.sigma_dispatch import compute_bare_exchange_channel, _static_sigma_channels
    from lxkit import memory

    mesh = _mesh4((2, 2))
    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)
    pair = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=24600)
    fx = pair["ibz"]
    wfns, meta, V_q = fx["wfns"], fx["meta"], fx["V_q"]
    cfg = _make_gn_ppm_config()

    with F.xla_reference():
        # 1. Early compute_bare_exchange_channel matches _static_sigma_channels bit-identically
        sx_early, _ = compute_bare_exchange_channel(
            wfns, V_q, meta, mesh,
            config=cfg, mode=ComputeMode.GN_PPM, static_head_terms=None,
        )
        _sc_common = dict(
            Gij=None, W_by_role={}, bispinor_v_q_path=None, config=cfg,
            hartree_basis_rotation=None, mesh_xy=mesh, meta=meta,
            mode=ComputeMode.GN_PPM, mu_bases=None, occupation_state=None,
            photon_response=None, print_fn=lambda *a, **k: None,
            static_head_terms=None, wfns=wfns, wfns_transverse=None,
        )
        _, sx_res, _, _, _, _, _ = _static_sigma_channels(V_q=V_q, **_sc_common)
        assert float(np.max(np.abs(np.asarray(sx_early) - np.asarray(sx_res)))) < 1e-14

        # 2. Passing precomputed_sigma_x works even when V_q=None!
        _, sx_pre, _, _, _, _, _ = _static_sigma_channels(
            V_q=None, precomputed_sigma_x=(sx_early, None), **_sc_common,
        )
        assert float(np.max(np.abs(np.asarray(sx_pre) - np.asarray(sx_res)))) < 1e-14

        # 3. QSGW host-staged V_q (QHostSpill): restores transiently for Sigma_x and stays intact!
        V_q_host = dataclasses.replace(V_q, values=collectives.spill_to_q_host(V_q.values, delete=False))
        nbytes_before = collectives.q_host_spill_nbytes(V_q_host.values)
        _, sx_qsgw, _, _, _, _, _ = _static_sigma_channels(V_q=V_q_host, **_sc_common)
        assert float(np.max(np.abs(np.asarray(sx_qsgw) - np.asarray(sx_res)))) < 1e-14
        assert collectives.q_host_spill_nbytes(V_q_host.values) == nbytes_before, (
            "QSGW V_q_host must remain intact across iterations!"
        )

    # 4. GWProductionReport.timings exact wall accounting across resident, host-staged one-shot,
    #    and host-staged SC (both default and verbose)!
    def _rec(name, path, inclusive):
        return dict(name=name, path=tuple(path), inclusive=float(inclusive), self_s=float(inclusive))

    cases = {
        "resident_oneshot": (140.0, [
            _rec("gw_jax.screening", ("gw_jax.screening",), 90.0),
            _rec("chi.exec", ("gw_jax.screening", "gw_jax.chi0_W_static", "chi.exec"), 20.0),
            _rec("W.exec", ("gw_jax.screening", "gw_jax.chi0_W_static", "W.exec"), 25.0),
            _rec("chi.exec", ("gw_jax.screening", "gw_jax.chi0_W_probe", "chi.exec"), 20.0),
            _rec("W.exec", ("gw_jax.screening", "gw_jax.chi0_W_probe", "W.exec"), 24.0),
            _rec("gw_jax.sigma", ("gw_jax.sigma",), 50.0),
            _rec("sigma.exchange", ("gw_jax.sigma", "sigma.exchange"), 5.0),
            _rec("sigma.hartree", ("gw_jax.sigma", "sigma.hartree"), 2.0),
            _rec("gn_ppm.fit", ("gw_jax.sigma", "gn_ppm.fit"), 5.0),
            _rec("sigma.tau_sweep", ("gw_jax.sigma", "sigma.tau_sweep"), 35.0),
        ]),
        "host_staged_oneshot": (140.0, [
            _rec("gw_jax.screening", ("gw_jax.screening",), 100.0),
            _rec("sigma.exchange", ("gw_jax.screening", "sigma.exchange"), 5.0),
            _rec("chi.exec", ("gw_jax.screening", "gw_jax.chi0_W_static", "chi.exec"), 20.0),
            _rec("W.exec", ("gw_jax.screening", "gw_jax.chi0_W_static", "W.exec"), 25.0),
            _rec("chi.exec", ("gw_jax.screening", "gw_jax.chi0_W_probe", "chi.exec"), 20.0),
            _rec("W.exec", ("gw_jax.screening", "gw_jax.chi0_W_probe", "W.exec"), 28.0),
            _rec("gn_ppm.fit", ("gw_jax.screening", "gw_jax.chi0_W_probe", "W.exec", "gn_ppm.fit"), 4.0),
            _rec("gn_ppm.fit", ("gw_jax.screening", "gn_ppm.fit"), 1.0),
            _rec("gw_jax.sigma", ("gw_jax.sigma",), 40.0),
            _rec("sigma.hartree", ("gw_jax.sigma", "sigma.hartree"), 2.0),
            _rec("sigma.tau_sweep", ("gw_jax.sigma", "sigma.tau_sweep"), 35.0),
        ]),
        "host_staged_sc": (140.0, [
            _rec("gw_jax.sc_driver", ("gw_jax.sc_driver",), 140.0),
            _rec("sc.w_response", ("gw_jax.sc_driver", "sc.w_response"), 95.0),
            _rec("gn_ppm.fit", ("gw_jax.sc_driver", "sc.w_response", "gw_jax.chi0_W_probe", "W.exec", "gn_ppm.fit"), 4.0),
            _rec("gn_ppm.fit", ("gw_jax.sc_driver", "sc.w_response", "gn_ppm.fit"), 1.0),
            _rec("sigma.exchange", ("gw_jax.sc_driver", "sigma.exchange"), 5.0),
            _rec("sigma.hartree", ("gw_jax.sc_driver", "sigma.hartree"), 2.0),
            _rec("sigma.tau_sweep", ("gw_jax.sc_driver", "sigma.tau_sweep"), 35.0),
        ]),
    }

    rt_stub = NS(processes=4, platform="CPU", device_name="cpu", host="test")
    # Parse top-level stage seconds from emitted TIMING table (lines with depth-0 stage label + "<num> s")
    for case_name, (wall_s, recs) in cases.items():
        for debug_flag in (False, True):
            out_lines: list[str] = []
            log_p = tmp_path / f"timing_{case_name}_{int(debug_flag)}.log"
            rep = GWProductionReport(str(log_p), runtime=rt_stub, debug=debug_flag, stdout=out_lines.append)
            rep.timings(recs, wall=wall_s, config=cfg)
            text = "\n".join(out_lines)
            # Every emitted table must report exact total wall time and NEVER have negative/clipped sig_rest
            assert re.search(rf"total run\s+{wall_s:.2f}\s+100\.00%", text), (
                f"{case_name} (debug={debug_flag}): total run row missing:\n{text}"
            )
            # Verify top-level stage rows sum to wall_s (within 0.05 s rounding)
            top_secs = []
            for line in text.splitlines():
                m = re.match(r"^\s{2}([A-Za-z][^\n]*?)\s+(\d+\.\d{2})\s+\d+\.\d{2}%", line)
                if m and not line.startswith("    "):
                    lbl = m.group(1).strip()
                    if lbl.lower() != "total run":
                        top_secs.append((lbl, float(m.group(2))))
            total_top = sum(s for _, s in top_secs)
            assert abs(total_top - wall_s) < 0.05, (
                f"{case_name} (debug={debug_flag}): top-level rows {top_secs} sum to "
                f"{total_top:.2f} != {wall_s:.2f}\n{text}"
            )
            if case_name == "host_staged_oneshot":
                # Verify sig_rest == 3.00 s (40 - 2 - 35 = 3, NOT clipped to 0 by early Sigma_x / fused fit!)
                rest_lbl = "Sigma other" if debug_flag else "Sigma_c head, at-DFT & I/O"
                assert re.search(rf"{re.escape(rest_lbl)}\s+3\.00\b", text), (
                    f"{case_name} (debug={debug_flag}): expected {rest_lbl} == 3.00:\n{text}"
                )
                # Verify GN-PPM fit == 5.00 s (4 + 1) and bare exchange == 5.00 s
                fit_lbl = "GN-PPM fit" if debug_flag else "GN-PPM pole fit"
                assert re.search(rf"{re.escape(fit_lbl)}\s+5\.00\b", text), (
                    f"{case_name} (debug={debug_flag}): expected {fit_lbl} == 5.00:\n{text}"
                )
                x_lbl = "Sigma exchange" if debug_flag else "bare exchange Sigma_x"
                assert re.search(rf"{re.escape(x_lbl)}\s+5\.00\b", text), (
                    f"{case_name} (debug={debug_flag}): expected {x_lbl} == 5.00:\n{text}"
                )


# ---------------------------------------------------------------------------
# Wave 24H Tests: _post_dyson_chunk_room, Sparse CPU Tail/B_odd, Deferred TRS,
#                 Fused W.gate & Zero-Roundtrip CPU Sigma Counting
# ---------------------------------------------------------------------------


def test_w24h_1_post_dyson_chunk_room_exact_cap_p4(monkeypatch):
    """Verify unbucketed exact cap (64 MiB quant), unres_ctx, and zero d_ws_s(1) double-subtraction."""
    import distrib_la
    from common import collectives
    from common.collectives import device_put_process_local
    from gw import w_isdf
    from lxkit import memory

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    n_ext = 12
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    tile_bytes = 16 * max((n_ext // px) * (n_ext // py), n_ext // px + n_ext // py)
    rm_scratch = 2 * tile_bytes

    saved_run = dict(memory._RUN)
    posted_caps: list = []
    queried_caps: list[int] = []
    room_bucketed_flags: list[bool] = []

    class _FakeCusolverPlan:
        backend = "cusolvermp"

        def __init__(self, budget_bytes):
            self.budget_bytes = budget_bytes

        def route_for(self, _shape, _dtype):
            return distrib_la.ROUTE_SCAN

        def chunk_room(self, _n, _nrhs, nbytes):
            posted_caps.append(nbytes)

        def batched(self, _A, B):
            return B

    monkeypatch.setattr(distrib_la, "plan", lambda op, m, **kw: _FakeCusolverPlan(kw.get("budget_bytes")))

    V_np = np.eye(n_ext, dtype=np.complex128)[None]
    chi_np = np.zeros((1, n_ext, n_ext), dtype=np.complex128)
    V_spill = collectives.spill_to_q_host(device_put_process_local(V_np, face), delete=True)
    chi_spill = collectives.spill_to_q_host(device_put_process_local(chi_np, face), delete=True)
    pref = device_put_process_local(np.asarray(1.0, dtype=np.complex128), NamedSharding(mesh, P()))

    def _q64(x: int) -> int:
        return 0 if x < (64 << 20) else (int(x) >> 26) << 26

    try:
        # Case A (cuda_async): Shared/reused getrf+getrs workspace (q_hi <= avail_room) + non-GiB live_free.
        # Under cuda_async, reserve (lim - bud = 4 GiB) fully covers dyson_contexts (3.5 GiB) -> unres_ctx = 0.
        # Stale room_key (10 GiB) must NOT clamp live_free (15.75 GiB) when _mem.run() is active.
        monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "cuda_async")
        live_free_a = (15 << 30) + (768 << 20)  # 15.75 GiB
        base_a = 4 << 30
        memory.set_budget(28 << 30, limit_bytes=32 << 30, linalg="auto")
        monkeypatch.setattr("gw.w_dyson.dyson_contexts", lambda _p="CUDA": memory.Term(fixed=3.5 * (1 << 30)))

        def _room_a(*, bucketed: bool = True):
            room_bucketed_flags.append(bool(bucketed))
            return memory.bucket(live_free_a) if bucketed else live_free_a

        def _query_shared(_m, _n, _nrhs, _dt, cap, _bud):
            queried_caps.append(int(cap))
            return max(base_a, int(cap))

        monkeypatch.setattr(memory, "room", _room_a)
        monkeypatch.setattr(distrib_la, "lu_workspace_query", _query_shared)

        w_isdf._w_solve_cache.clear()
        fn_a = w_isdf._get_w_solve_fn(
            mesh, 1, n_ext, n_ext, mode="distributed", room=10 << 30, q_chunk=1,
        )
        out_a = fn_a(V_spill, chi_spill, pref, write_output=True)
        assert out_a is not None
        assert room_bucketed_flags == [False], "must read exact unbucketed live free room"
        avail_a = live_free_a - 2 * tile_bytes - rm_scratch
        exp_cap_a = _q64(avail_a)
        assert exp_cap_a % (1 << 30) != 0, "64 MiB quantization must not drop sub-GiB room"
        assert queried_caps == [exp_cap_a], "must NOT query cap=0 or double-subtract base when q_hi <= avail_room"
        # No redundant second p.chunk_room(hi_cap) post when q_hi <= avail_room!
        assert posted_caps == [exp_cap_a, None]

        # Case B (cuda_async): Unreserved context (ctx=3.5 GiB, lim-bud=2 GiB -> unres_ctx=1.5 GiB) AND
        # additive workspace (q_hi = base + hi_cap > avail_room -> falls back to avail_room - base).
        posted_caps.clear()
        queried_caps.clear()
        room_bucketed_flags.clear()
        base_b = (3 << 30) + (128 << 20)
        memory.set_budget(30 << 30, limit_bytes=32 << 30, linalg="auto")

        def _query_additive(_m, _n, _nrhs, _dt, cap, _bud):
            queried_caps.append(int(cap))
            return base_b + int(cap)

        monkeypatch.setattr(distrib_la, "lu_workspace_query", _query_additive)
        w_isdf._w_solve_cache.clear()
        fn_b = w_isdf._get_w_solve_fn(
            mesh, 1, n_ext, n_ext, mode="distributed", room=10 << 30, q_chunk=1,
        )
        fn_b(V_spill, chi_spill, pref, write_output=False)
        unres_ctx_b = int(3.5 * (1 << 30)) - (2 << 30)
        avail_b = live_free_a - 2 * tile_bytes - rm_scratch - unres_ctx_b
        hi_b = _q64(avail_b)
        exp_cap_b = _q64(avail_b - base_b)
        assert queried_caps == [hi_b, 0]
        assert posted_caps == [hi_b, 0, exp_cap_b, None]

        # Case C: Inactive _mem.run() ({}) falls back to room_key - rm_scratch.
        posted_caps.clear()
        queried_caps.clear()
        memory._RUN.clear()
        monkeypatch.setattr(distrib_la, "lu_workspace_query", _query_shared)
        w_isdf._w_solve_cache.clear()
        room_c = (12 << 30) + (256 << 20)
        fn_c = w_isdf._get_w_solve_fn(
            mesh, 1, n_ext, n_ext, mode="distributed", room=room_c, q_chunk=1,
        )
        fn_c(V_spill, chi_spill, pref, write_output=False)
        # Note _get_w_solve_fn quantizes room_key to 256 MiB (1 << 28).
        room_key_c = (room_c >> 28) << 28
        exp_cap_c = _q64(room_key_c - rm_scratch)
        assert posted_caps == [exp_cap_c, None]

        # Case D (M3 — BFC guard): Under BFC, (lim - bud = 4 GiB) is INSIDE BFC so the full
        # dyson_contexts (3.5 GiB) must be subtracted (unres_ctx == ctx_b, NOT 0).
        posted_caps.clear()
        queried_caps.clear()
        monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "bfc")
        memory.set_budget(28 << 30, limit_bytes=32 << 30, linalg="auto")
        monkeypatch.setattr(distrib_la, "lu_workspace_query", _query_shared)
        w_isdf._w_solve_cache.clear()
        fn_d = w_isdf._get_w_solve_fn(
            mesh, 1, n_ext, n_ext, mode="distributed", room=10 << 30, q_chunk=1,
        )
        fn_d(V_spill, chi_spill, pref, write_output=False)
        avail_d = live_free_a - 2 * tile_bytes - rm_scratch - int(3.5 * (1 << 30))
        exp_cap_d = _q64(avail_d)
        assert exp_cap_d < exp_cap_a, "BFC must withhold full ctx_b rather than offsetting by lim - bud"
        assert queried_caps == [exp_cap_d]
        assert posted_caps == [exp_cap_d, None]

        # Case E (C1 — multi-rank min(avail_room) & max(q_hi)/max(base) agreement):
        # Even when rank 0's local q_hi fits avail_room, a larger peer q_hi forces ALL
        # ranks into the base-query branch and caps using the peer's larger max(base).
        import runtime.aot_memory as _aot_mem
        posted_caps.clear()
        queried_caps.clear()
        monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "cuda_async")
        memory.set_budget(28 << 30, limit_bytes=32 << 30, linalg="auto")
        peer_avail = (12 << 30) + (512 << 20)
        peer_base = (4 << 30) + (64 << 20)
        monkeypatch.setattr(_aot_mem, "agreed_chunk", lambda v: min(int(v), peer_avail))

        gather_calls: list[int] = []

        def _fake_all_gather(x, *, tiled: bool = False):
            val = int(np.asarray(x).reshape(-1)[0])
            gather_calls.append(val)
            if len(gather_calls) == 1:
                # Local q_hi fits peer_avail, but peer reports q_hi > peer_avail!
                return np.asarray([val, peer_avail + (1 << 30)], dtype=np.int64)
            # Local base is small (base_a), but peer reports larger peer_base!
            return np.asarray([val, peer_base], dtype=np.int64)

        monkeypatch.setattr(collectives, "all_gather_processes", _fake_all_gather)
        w_isdf._w_solve_cache.clear()
        fn_e = w_isdf._get_w_solve_fn(
            mesh, 1, n_ext, n_ext, mode="distributed", room=10 << 30, q_chunk=1,
        )
        fn_e(V_spill, chi_spill, pref, write_output=False)
        hi_e = _q64(peer_avail)
        exp_cap_e = _q64(peer_avail - peer_base)
        assert queried_caps == [hi_e, 0]
        assert len(gather_calls) == 2
        assert posted_caps == [hi_e, 0, exp_cap_e, None]

        # Case F (H2 — last-chunk sync when posted and write_output=False, Tier 2 & Tier 1):
        # Verify jax.block_until_ready runs BEFORE p.chunk_room(..., None) is posted!
        monkeypatch.undo()
        # Re-apply only the minimal mocks for Case F
        events: list = []

        class _EventCusolverPlan(_FakeCusolverPlan):
            def chunk_room(self, _n, _nrhs, nbytes):
                events.append(("chunk_room", nbytes))

        orig_block = jax.block_until_ready

        def _spy_block(x):
            events.append(("block_until_ready", getattr(x, "shape", None)))
            return orig_block(x)

        monkeypatch.setenv("XLA_PYTHON_CLIENT_ALLOCATOR", "cuda_async")
        monkeypatch.setattr(distrib_la, "plan", lambda op, m, **kw: _EventCusolverPlan(kw.get("budget_bytes")))
        monkeypatch.setattr(memory, "room", _room_a)
        monkeypatch.setattr(distrib_la, "lu_workspace_query", _query_shared)
        monkeypatch.setattr("gw.w_dyson.dyson_contexts", lambda _p="CUDA": memory.Term(fixed=3.5 * (1 << 30)))
        monkeypatch.setattr(jax, "block_until_ready", _spy_block)
        memory.set_budget(28 << 30, limit_bytes=32 << 30, linalg="auto")

        # Tier 2 (write_output=False, no pending writer)
        events.clear()
        w_isdf._w_solve_cache.clear()
        fn_f2 = w_isdf._get_w_solve_fn(
            mesh, 1, n_ext, n_ext, mode="distributed", room=10 << 30, q_chunk=1,
        )
        fn_f2(V_spill, chi_spill, pref, write_output=False)
        withdraw_idx = events.index(("chunk_room", None))
        block_idxs = [i for i, ev in enumerate(events) if ev[0] == "block_until_ready"]
        assert block_idxs and max(block_idxs) < withdraw_idx, (
            f"Tier 2 write_output=False must block_until_ready before chunk_room(None): {events}"
        )

        # Resident q-chunked (V_res + chi_res, write_output=False) also blocks before chunk_room(None)
        events.clear()
        V_res_f = device_put_process_local(V_np, face)
        chi_res_f = device_put_process_local(chi_np, face)
        w_isdf._w_solve_cache.clear()
        fn_res_q = w_isdf._get_w_solve_fn(
            mesh, 2, n_ext, n_ext, mode="distributed", room=10 << 30, q_chunk=1,
        )
        V_res_2 = device_put_process_local(np.concatenate([V_np, V_np], axis=0), face)
        chi_res_2 = device_put_process_local(np.concatenate([chi_np, chi_np], axis=0), face)
        fn_res_q(V_res_2, chi_res_2, pref, write_output=False)
        withdraw_idx_r = events.index(("chunk_room", None))
        block_idxs_r = [i for i, ev in enumerate(events) if ev[0] == "block_until_ready"]
        assert block_idxs_r and max(block_idxs_r) < withdraw_idx_r, (
            f"Resident q-chunked write_output=False must block_until_ready before chunk_room(None): {events}"
        )
        # Direct _solve_dist refuses mixed (V_spill, device chi) (callers must enter via solve_w)
        with pytest.raises(ValueError, match="solve_w"):
            fn_f2(V_spill, chi_res_f, pref, write_output=False)
        V_res_f.delete()
        chi_res_f.delete()
    finally:
        memory._RUN.clear()
        memory._RUN.update(saved_run)
        w_isdf._w_solve_cache.clear()


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("coarsen_tails", [True, False])
def test_w24h_2_sparse_cpu_tail_coarsening_and_readonly_buffers_p4(ordered, coarsen_tails):
    """Verify sparse CPU tail coarsening + CPU B_odd match GPU reference to < 1e-13 on read-only buffers."""
    from common import collectives
    from common.collectives import device_put_process_local
    from gw.minimax_screening import (
        GN_PPM_EXTREME_TAIL_DIVISOR,
        _coarsen_gn_ppm_extreme_tails,
        _gn_ppm_odd_residue,
        finalize_host_staged_gn_ppm_fit,
    )
    from symmetry_maps import q_negation_index

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    kgrid = (2, 2, 1)
    nq = int(np.prod(kgrid))
    q_neg = np.asarray(q_negation_index(kgrid), dtype=np.int32)
    # Use enough modes (4 * 48^2 = 9216 >> GN_PPM_EXTREME_TAIL_DIVISOR=2000) so low & high tails trigger!
    n_log, n_ext = 46, 48
    rng = np.random.default_rng(24802 + int(ordered) * 10 + int(coarsen_tails))

    # Build orbit-symmetric Omega and Hermitian Wc0 with wide dynamic range (extreme low & high tails)
    # plus dead pad lanes (Omega=0) and a few invalid modes (valid=False).
    om_raw = np.zeros((nq, n_ext, n_ext), dtype=np.float64)
    wc0_np = np.zeros((nq, n_ext, n_ext), dtype=np.complex128)
    val_np = np.zeros((nq, n_ext, n_ext), dtype=bool)
    a_odd_np = np.zeros((nq, n_ext, n_ext), dtype=np.complex128)
    for q in range(nq):
        base = np.exp(rng.uniform(-4.0, 4.0, size=(n_log, n_log)))
        base = 0.5 * (base + base.T)
        om_raw[q, :n_log, :n_log] = base
        w = rng.normal(size=(n_log, n_log)) + 1j * rng.normal(size=(n_log, n_log))
        wc0_np[q, :n_log, :n_log] = 0.5 * (w + w.conj().T)
        v_mask = np.ones((n_log, n_log), dtype=bool)
        v_mask[0, 1] = v_mask[1, 0] = False  # invalid pair
        val_np[q, :n_log, :n_log] = v_mask
        a_m = rng.normal(size=(n_log, n_log)) + 1j * rng.normal(size=(n_log, n_log))
        a_odd_np[q, :n_log, :n_log] = 0.5 * (a_m - a_m.conj().T)
    # Enforce q <-> -q symmetry on Omega and valid so orbits close cleanly.
    om_raw = 0.5 * (om_raw + om_raw[q_neg])
    val_np = val_np & val_np[q_neg]
    b_raw = -0.5 * wc0_np * om_raw.astype(np.complex128)

    fallback = 2.0
    z_probe = 1j * 1.25
    valid_om = om_raw[val_np]
    n_valid = int(np.count_nonzero(val_np))
    om_min_raw = float(np.min(valid_om))
    om_max_raw = float(np.max(valid_om))

    # Resident GPU reference
    om_dev = device_put_process_local(om_raw, face)
    b_dev = device_put_process_local(b_raw, face)
    val_dev = device_put_process_local(val_np, face)
    wc0_dev = device_put_process_local(wc0_np, face)
    if coarsen_tails:
        (om_ref, b_ref, n_low_ref, n_high_ref,
         omin_ref, omax_ref, anchor_ref) = _coarsen_gn_ppm_extreme_tails(
            om_dev, b_dev, val_dev, wc0_dev, q_neg, jnp.float64(fallback),
            tail_divisor=GN_PPM_EXTREME_TAIL_DIVISOR, xy_mesh=mesh,
        )
        om_ref_np = np.asarray(om_ref)
        b_ref_np = np.asarray(b_ref)
        assert int(n_low_ref) > 0 and int(n_high_ref) > 0, "fixture must trigger both low and high tails"
    else:
        om_ref_np = om_raw.copy()
        b_ref_np = b_raw.copy()

    if ordered:
        a_dev = device_put_process_local(a_odd_np, face)
        d_ref_np = np.asarray(_gn_ppm_odd_residue(a_dev, device_put_process_local(om_ref_np, face), jnp.complex128(z_probe)))
        b_max_ref = float(np.max(np.abs(b_ref_np)))
        d_max_ref = float(np.max(np.abs(d_ref_np)))
        ratio_ref = d_max_ref / b_max_ref if b_max_ref > 0.0 else d_max_ref

    # Host-staged QHostSpills with READ-ONLY buffers (simulating PJRT host literals)
    om_host = collectives.spill_to_q_host(device_put_process_local(om_raw, face), delete=True)
    b_host = collectives.spill_to_q_host(device_put_process_local(b_raw, face), delete=True)
    val_host = collectives.spill_to_q_host(device_put_process_local(val_np, face), delete=True)
    a_host = (
        collectives.spill_to_q_host(device_put_process_local(a_odd_np, face), delete=True)
        if ordered else None
    )
    for spill in (om_host, b_host, val_host, a_host):
        if spill is None:
            continue
        for slot in spill.q_shards:
            for buf in slot.values():
                buf.setflags(write=False)

    om_out_h, b_out_h, d_out_h, stats = finalize_host_staged_gn_ppm_fit(
        om_host, b_host, val_host,
        a_odd_host=a_host,
        z_probe=z_probe,
        fallback_omega=fallback,
        n_valid=n_valid,
        omega_min_raw=om_min_raw,
        omega_max_raw=om_max_raw,
        coarsen_extreme_tails=coarsen_tails,
        ordered=ordered,
        q_neg_index=q_neg,
        xy_mesh=mesh,
    )
    om_got = np.asarray(collectives.restore_q_host_spill(om_out_h, consume=False))
    b_got = np.asarray(collectives.restore_q_host_spill(b_out_h, consume=False))
    assert float(np.max(np.abs(om_got - om_ref_np))) < 1e-14
    b_rel = float(np.max(np.abs(b_got - b_ref_np))) / max(1.0, float(np.max(np.abs(b_ref_np))))
    assert b_rel < 1e-14, f"B relative parity failed: {b_rel:.3e}"
    if coarsen_tails:
        assert stats["n_tail_low"] == int(n_low_ref)
        assert stats["n_tail_high"] == int(n_high_ref)
        assert abs(stats["tail_anchor_omega"] - float(anchor_ref)) < 1e-14
    if ordered:
        assert d_out_h is not None
        assert collectives.q_host_spill_nbytes(a_host) == 0, "a_odd_host must be progressively released"
        d_got = np.asarray(collectives.restore_q_host_spill(d_out_h, consume=False))
        d_rel = float(np.max(np.abs(d_got - d_ref_np))) / max(1.0, float(np.max(np.abs(d_ref_np))))
        assert d_rel < 1e-14, f"B_odd relative parity failed: {d_rel:.3e}"
        assert abs(stats["odd_even_residue_ratio"] - ratio_ref) < 1e-14
    else:
        assert d_out_h is None


@pytest.mark.parametrize("trs_allowed", [True, False])
def test_w24h_3_deferred_qgrid_trs_policy_parity_p4(monkeypatch, trs_allowed):
    """Verify defer_host_sync=True in QgridTrsPolicy matches sync identically with 0 device_get inside loop."""
    from common.collectives import device_put_process_local
    from gw.v_q_g_flat import q_wedge

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    pair = _build_symmetric_crystal_pair(mesh, trs_allowed=trs_allowed, seed=24803 + int(trs_allowed))
    fx = pair["ibz"]
    tables, policy = q_wedge(
        sym=fx["sym"], centroid_indices=fx["cidx"], meta=fx["meta"], context="test_defer"
    )
    q_full_idx = np.asarray(fx["sym"].q_irr_full_idx, dtype=np.int64)
    q_irr_frac = tables["q_irr_frac"]
    sym_perm, L_table = tables["sym_perm"], tables["L_table"]
    nq = int(q_full_idx.shape[0])

    # Add small non-covariant + anti-TRS noise so BOTH cov["max_rel"] > 0 and removed > 0!
    rng = np.random.default_rng(24830 + int(trs_allowed))
    V_np = np.asarray(fx["V_q"].values).copy()
    V_np += 1e-3 * (rng.normal(size=V_np.shape) + 1j * rng.normal(size=V_np.shape))

    n_self_neg = int(np.count_nonzero(policy.self_negative_q[q_full_idx]))
    ops_budget = max(1, 64 // max(1, n_self_neg))

    # 1. Synchronous baseline per-q
    sync_proj = []
    sync_rem = []
    sync_cov = []
    for q in range(nq):
        w_q = device_put_process_local(V_np[q:q + 1], face)
        c_q = policy.measure_covariance(
            w_q, q_irr_frac=q_irr_frac[q:q + 1], q_irr_full_idx=q_full_idx[q:q + 1],
            sym_mats_k=fx["sym"].sym_mats_k, sym_perm=sym_perm, L_table=L_table,
            ops_budget=ops_budget,
        )
        sync_cov.append(c_q)
        w_p, r_q = policy.project_fixed_q(w_q, q_full_idx[q:q + 1], donate=True)
        sync_proj.append(np.asarray(w_p))
        sync_rem.append(r_q)

    # 2. Deferred path: spy on jax.device_get to PROVE zero host syncs inside the q loop!
    orig_device_get = jax.device_get
    sync_calls = [0]

    def _counting_device_get(x):
        sync_calls[0] += 1
        return orig_device_get(x)

    def_proj_devs = []
    def_rem_devs = []
    def_cov_pairs = []
    monkeypatch.setattr(jax, "device_get", _counting_device_get)
    try:
        for q in range(nq):
            w_q = device_put_process_local(V_np[q:q + 1], face)
            c_dev, c_fin = policy.measure_covariance(
                w_q, q_irr_frac=q_irr_frac[q:q + 1], q_irr_full_idx=q_full_idx[q:q + 1],
                sym_mats_k=fx["sym"].sym_mats_k, sym_perm=sym_perm, L_table=L_table,
                ops_budget=ops_budget, defer_host_sync=True,
            )
            def_cov_pairs.append((c_dev, c_fin))
            w_p, r_dev = policy.project_fixed_q(
                w_q, q_full_idx[q:q + 1], donate=True, defer_host_sync=True,
            )
            def_proj_devs.append(w_p)
            def_rem_devs.append(r_dev)
        assert sync_calls[0] == 0, f"defer_host_sync=True performed {sync_calls[0]} jax.device_get calls!"
    finally:
        monkeypatch.setattr(jax, "device_get", orig_device_get)

    # Single batched device_get after the loop
    cov_idxs = [i for i, (d, _) in enumerate(def_cov_pairs) if d is not None]
    cov_devs = [def_cov_pairs[i][0] for i in cov_idxs]
    rem_idxs = [i for i, r in enumerate(def_rem_devs) if r is not None]
    rem_devs = [def_rem_devs[i] for i in rem_idxs]
    cov_hosts, rem_hosts = jax.device_get((cov_devs, rem_devs))

    cov_by_i = dict(zip(cov_idxs, cov_hosts))
    rem_by_i = dict(zip(rem_idxs, rem_hosts))
    for q in range(nq):
        assert np.array_equal(np.asarray(def_proj_devs[q]), sync_proj[q])
        got_rem = None if q not in rem_by_i else float(np.asarray(rem_by_i[q]))
        if sync_rem[q] is None:
            assert got_rem is None
        else:
            assert abs(got_rem - float(sync_rem[q])) < 1e-15
        got_cov = def_cov_pairs[q][1](cov_by_i.get(q))
        for k, v_ref in sync_cov[q].items():
            v_got = got_cov[k]
            if isinstance(v_ref, float) and np.isnan(v_ref):
                assert np.isnan(v_got)
            elif isinstance(v_ref, float):
                assert abs(v_got - v_ref) < 1e-15, f"cov[{q}][{k}]: {v_got} vs {v_ref}"
            else:
                assert v_got == v_ref
    # Verify non-TRIM rows produced c_dev is None (zero GPU work!)
    assert any(d is None for d, _ in def_cov_pairs)


@pytest.mark.parametrize("trs_allowed", [True, False])
def test_w24h_4_fused_wgate_cpu_sigma_count_and_e2e_parity_p4(monkeypatch, trs_allowed):
    """Verify fused W.gate (0 fallback calls on TRS IBZ, partial on broken-TRS),
    CPU-only ppm_sigma counting/masking, and < 1e-12 E2E parity + IBZ==nosym invariance."""
    from common import collectives
    from ffi import fft as F
    from gw import ppm_sigma, screening
    from gw.gw_config import ComputeMode, ScreeningDiagrams
    from gw.minimax_screening import build_static_quadrature
    from gw.ppm_sigma import compute_sigma_c_ppm_omega_grid
    from gw.screening import compute_screening_model
    from lxkit import memory

    mesh = _mesh4((2, 2))
    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)
    pair = _build_symmetric_crystal_pair(mesh, trs_allowed=trs_allowed, seed=24804 + int(trs_allowed))
    cfg = _make_gn_ppm_config(
        fallback_omega=1.7, invalid_mode="static_limit", coarsen_extreme_tails=False,
    )
    omega_grid_ry = np.array([-0.3, 0.0, 0.4], dtype=np.float64)

    # Spy on _q_conjugate_pair_stats_host_staged to verify fusion into _on_static_q!
    orig_conj_fn = screening._q_conjugate_pair_stats_host_staged
    conj_calls: list[list[int] | None] = []

    def _spy_conj(W_host, W_template, kgrid, mesh_xy, *, q_indices=None):
        conj_calls.append(None if q_indices is None else list(q_indices))
        return orig_conj_fn(W_host, W_template, kgrid, mesh_xy, q_indices=q_indices)

    monkeypatch.setattr(screening, "_q_conjugate_pair_stats_host_staged", _spy_conj)

    # Spy on GPU _ppm_1q_invalid_counts / _ppm_1q_mask_live_fields to PROVE CPU path took over!
    gpu_count_calls = [0]
    gpu_mask_calls = [0]
    orig_cnt = ppm_sigma._ppm_1q_invalid_counts
    orig_msk = ppm_sigma._ppm_1q_mask_live_fields

    def _spy_cnt(*a, **k):
        gpu_count_calls[0] += 1
        return orig_cnt(*a, **k)

    def _spy_msk(*a, **k):
        gpu_mask_calls[0] += 1
        return orig_msk(*a, **k)

    monkeypatch.setattr(ppm_sigma, "_ppm_1q_invalid_counts", _spy_cnt)
    monkeypatch.setattr(ppm_sigma, "_ppm_1q_mask_live_fields", _spy_msk)

    sig_hs_by_sym = {}
    with F.xla_reference():
        for sym_kind in ("ibz", "nosym"):
            fx = pair[sym_kind]
            wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
            quad, e_ref = build_static_quadrature(
                wfns, cfg.minimax_config, print_fn=lambda *a, **k: None,
            )

            W_res = compute_screening_model(
                ComputeMode.GN_PPM, wfns, V_q, quad=quad, e_ref=e_ref, sym=sym,
                centroid_indices=cidx, config=cfg, meta=meta, mesh_xy=mesh,
                run_dir="/tmp", label="w24h_res", material_class="insulator",
                _force_host_staged=False, print_fn=lambda *a, **k: None,
            )
            ppm_res = _fit_ppm_resident(W_res, V_q, cfg, meta, mesh, trs_allowed=trs_allowed)
            sig_res_np = np.asarray(
                compute_sigma_c_ppm_omega_grid(
                    wfns, ppm_res, meta, mesh,
                    ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
                    ansatz="gn_ppm", screening_diagrams=ScreeningDiagrams.W_RPA,
                    omega_grid_ry=omega_grid_ry, consume_ppm=False,
                    print_fn=lambda *a, **k: None,
                ).sigma_c_kij.point(0)
            )

            conj_calls.clear()
            gpu_count_calls[0] = 0
            gpu_mask_calls[0] = 0
            V_sp = dataclasses.replace(V_q, values=collectives.spill_to_q_host(V_q.values, delete=False))
            W_hs = compute_screening_model(
                ComputeMode.GN_PPM, wfns, V_sp, quad=quad, e_ref=e_ref, sym=sym,
                centroid_indices=cidx, config=cfg, meta=meta, mesh_xy=mesh,
                run_dir="/tmp", label="w24h_hs", material_class="insulator",
                _force_host_staged=True,
                _coarsen_extreme_tails=False,
                release_v=True, release_w0=True, print_fn=lambda *a, **k: None,
            )
            if sym_kind == "ibz":
                if trs_allowed:
                    assert conj_calls == [], (
                        f"TRS IBZ must fuse 100% of W.gate into _on_static_q, got fallback {conj_calls}"
                    )
                else:
                    # Broken-TRS IBZ has TRIM rows fused (parent_mq == q) and non-TRIM deferred.
                    assert len(conj_calls) == 1
                    nq_ibz = int(np.asarray(sym.q_irr_full_idx).shape[0])
                    assert 0 < len(conj_calls[0]) < nq_ibz

            ppm_hs = W_hs["ppm_prefitted"]
            # Mark QHostSpill buffers read-only to test defensive CPU masking too!
            for sp in (ppm_hs.Omega_q, ppm_hs.B_q, ppm_hs.valid_mask_q, ppm_hs.B_odd_q):
                if sp is not None:
                    for sl in sp.q_shards:
                        for buf in sl.values():
                            buf.setflags(write=False)

            sig_hs_np = np.asarray(
                compute_sigma_c_ppm_omega_grid(
                    wfns, ppm_hs, meta, mesh,
                    ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
                    ansatz="gn_ppm", screening_diagrams=ScreeningDiagrams.W_RPA,
                    omega_grid_ry=omega_grid_ry, consume_ppm=True,
                    print_fn=lambda *a, **k: None,
                ).sigma_c_kij.point(0)
            )
            assert gpu_count_calls[0] == 0, "host-staged ppm_sigma must count invalid modes on CPU"
            assert gpu_mask_calls[0] == 0, "host-staged ppm_sigma must mask QHostSpill poles on CPU"
            err_e2e = float(np.max(np.abs(sig_hs_np - sig_res_np)))
            assert err_e2e < 1e-12, f"E2E host-staged vs resident parity ({sym_kind}, trs={trs_allowed}): {err_e2e:.3e}"
            sig_hs_by_sym[sym_kind] = sig_hs_np

    err_ibz = float(np.max(np.abs(sig_hs_by_sym["ibz"] - sig_hs_by_sym["nosym"])))
    assert err_ibz < 1e-12, f"IBZ == nosym invariance failed (trs={trs_allowed}): {err_ibz:.3e}"


def test_w24h_5_slice_1q_axis0_single_compile_and_ppm_sigma_guards_p4(monkeypatch):
    """Verify M2 (_slice_1q_axis0 single compiled program on sharded tail_mask) and
    L1 (ppm_sigma defensive sharding/slot/dtype guards on QHostSpill inputs)."""
    from common import collectives
    from common.collectives import device_put_process_local, device_put_process_local_cached
    from ffi import fft as F
    from gw import ppm_sigma
    from gw.gw_config import ComputeMode, ScreeningDiagrams
    from gw.minimax_screening import _slice_1q_axis0, build_static_quadrature
    from gw.ppm_sigma import compute_sigma_c_ppm_omega_grid
    from gw.screening import compute_screening_model
    from lxkit import memory

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep0 = NamedSharding(mesh, P())
    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)

    # 1. M2: _slice_1q_axis0 preserves sharding and compiles exactly once across nq slices
    rng = np.random.default_rng(24805)
    nq = 6
    mask_np = rng.random((nq, 12, 12)) > 0.7
    mask_dev = device_put_process_local(mask_np, face)
    _slice_1q_axis0.clear_cache()
    for q in range(nq):
        q_dev = device_put_process_local_cached(np.int32(q), rep0)
        sl = _slice_1q_axis0(mask_dev, q_dev)
        assert sl.sharding == mask_dev.sharding
        assert np.array_equal(np.asarray(sl), mask_np[q:q + 1])
        sl.delete()
    assert _slice_1q_axis0._cache_size() == 1, (
        f"_slice_1q_axis0 must compile once for all nq={nq}, got {_slice_1q_axis0._cache_size()}"
    )
    mask_dev.delete()

    # 2. L1: ppm_sigma defensive guards (released slot -> RuntimeError, mismatched sharding ->
    #    GPU fallback, and b_buf/d_buf complex128 normalization even when all modes are live).
    pair = _build_symmetric_crystal_pair(mesh, trs_allowed=False, seed=24850)
    fx = pair["ibz"]
    wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
    cfg = _make_gn_ppm_config(invalid_mode="static_limit", coarsen_extreme_tails=False)
    omega_grid_ry = np.array([0.0], dtype=np.float64)

    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            wfns, cfg.minimax_config, print_fn=lambda *a, **k: None,
        )
        W_res = compute_screening_model(
            ComputeMode.GN_PPM, wfns, V_q, quad=quad, e_ref=e_ref, sym=sym,
            centroid_indices=cidx, config=cfg, meta=meta, mesh_xy=mesh,
            run_dir="/tmp", label="l1_res", material_class="insulator",
            _force_host_staged=False, print_fn=lambda *a, **k: None,
        )
        ppm_res = _fit_ppm_resident(W_res, V_q, cfg, meta, mesh, trs_allowed=False)

        # 2a. Released slot in Omega_q raises explicit RuntimeError in _cpu_count_disjoint
        ppm_missing_om = dataclasses.replace(
            ppm_res,
            Wc0_q=None,
            Omega_q=collectives.spill_to_q_host(ppm_res.Omega_q, delete=False),
            B_q=collectives.spill_to_q_host(ppm_res.B_q, delete=False),
            valid_mask_q=collectives.spill_to_q_host(ppm_res.valid_mask_q, delete=False),
            B_odd_q=collectives.spill_to_q_host(ppm_res.B_odd_q, delete=False),
            host_staged=True,
        )
        collectives.release_q_slice(ppm_missing_om.Omega_q, 0, 1)
        with pytest.raises(RuntimeError, match="Omega_q QHostSpill slot q=0"):
            compute_sigma_c_ppm_omega_grid(
                wfns, ppm_missing_om, meta, mesh,
                ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
                ansatz="gn_ppm", screening_diagrams=ScreeningDiagrams.W_RPA,
                omega_grid_ry=omega_grid_ry, consume_ppm=True,
                print_fn=lambda *a, **k: None,
            )

        # 2b. Released slot in B_q raises explicit RuntimeError in _cpu_mask_qhost
        cfg_zero = _make_gn_ppm_config(invalid_mode="zero", coarsen_extreme_tails=False)
        ppm_missing_b = dataclasses.replace(
            ppm_res,
            Wc0_q=None,
            Omega_q=collectives.spill_to_q_host(ppm_res.Omega_q, delete=False),
            B_q=collectives.spill_to_q_host(ppm_res.B_q, delete=False),
            valid_mask_q=collectives.spill_to_q_host(ppm_res.valid_mask_q, delete=False),
            B_odd_q=collectives.spill_to_q_host(ppm_res.B_odd_q, delete=False),
            host_staged=True,
        )
        collectives.release_q_slice(ppm_missing_b.B_q, 0, 1)
        with pytest.raises(RuntimeError, match="B_q QHostSpill slot q=0"):
            compute_sigma_c_ppm_omega_grid(
                wfns, ppm_missing_b, meta, mesh,
                ppm_cfg=cfg_zero.ppm, sigma_cfg=cfg_zero.sigma, mpa_cfg=cfg_zero.mpa,
                ansatz="gn_ppm", screening_diagrams=ScreeningDiagrams.W_RPA,
                omega_grid_ry=omega_grid_ry, consume_ppm=True,
                print_fn=lambda *a, **k: None,
            )

        # 2c. Mismatched valid_mask_q sharding forces fallback to GPU counting & masking
        gpu_cnt = [0]
        gpu_msk = [0]
        orig_cnt = ppm_sigma._ppm_1q_invalid_counts
        orig_msk = ppm_sigma._ppm_1q_mask_live_fields
        monkeypatch.setattr(ppm_sigma, "_ppm_1q_invalid_counts", lambda *a, **k: (gpu_cnt.__setitem__(0, gpu_cnt[0] + 1) or orig_cnt(*a, **k)))
        monkeypatch.setattr(ppm_sigma, "_ppm_1q_mask_live_fields", lambda *a, **k: (gpu_msk.__setitem__(0, gpu_msk[0] + 1) or orig_msk(*a, **k)))
        alt_sh = NamedSharding(mesh, P(None, "y", "x"))
        val_alt = device_put_process_local(np.asarray(ppm_res.valid_mask_q), alt_sh)
        ppm_mismatch = dataclasses.replace(
            ppm_res,
            Wc0_q=None,
            Omega_q=collectives.spill_to_q_host(ppm_res.Omega_q, delete=False),
            B_q=collectives.spill_to_q_host(ppm_res.B_q, delete=False),
            valid_mask_q=collectives.spill_to_q_host(val_alt, delete=True),
            B_odd_q=collectives.spill_to_q_host(ppm_res.B_odd_q, delete=False),
            host_staged=True,
        )
        compute_sigma_c_ppm_omega_grid(
            wfns, ppm_mismatch, meta, mesh,
            ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
            ansatz="gn_ppm", screening_diagrams=ScreeningDiagrams.W_RPA,
            omega_grid_ry=omega_grid_ry, consume_ppm=False,
            print_fn=lambda *a, **k: None,
        )
        assert gpu_cnt[0] > 0 and gpu_msk[0] > 0, (
            "mismatched valid_mask_q sharding must bypass CPU fast paths and fall back to GPU"
        )
        monkeypatch.setattr(ppm_sigma, "_ppm_1q_invalid_counts", orig_cnt)
        monkeypatch.setattr(ppm_sigma, "_ppm_1q_mask_live_fields", orig_msk)

        # 2d. All-live shards (not np.any(not_live)) still normalize B_q/B_odd_q to complex128!
        om_all_live = np.full(ppm_res.Omega_q.shape, 1.5, dtype=np.float64)
        b_c64 = np.asarray(ppm_res.B_q, dtype=np.complex64)
        d_c64 = np.asarray(ppm_res.B_odd_q, dtype=np.complex64)
        val_all_live = np.ones(ppm_res.Omega_q.shape, dtype=bool)
        b_spill_c64 = collectives.spill_to_q_host(device_put_process_local(b_c64, face), delete=True)
        d_spill_c64 = collectives.spill_to_q_host(device_put_process_local(d_c64, face), delete=True)
        ppm_c64 = dataclasses.replace(
            ppm_res,
            Wc0_q=None,
            Omega_q=collectives.spill_to_q_host(device_put_process_local(om_all_live, face), delete=True),
            B_q=b_spill_c64,
            valid_mask_q=collectives.spill_to_q_host(device_put_process_local(val_all_live, face), delete=True),
            B_odd_q=d_spill_c64,
            host_staged=True,
        )
        observed_dtypes: list[tuple[str, np.dtype]] = []
        from gw.mpa import sigma as _mpa_sigma
        orig_mps = _mpa_sigma.MemoryPoleSource

        class _SpyMPS(orig_mps):
            def __init__(self, om_h, b_h, d_h, *a, **k):
                for tag, sp in (("B", b_h), ("D", d_h)):
                    assert sp is not None and sp.dtype == np.dtype(np.complex128)
                    for sl in sp.q_shards:
                        assert sl is not None
                        for buf in sl.values():
                            observed_dtypes.append((tag, buf.dtype))
                super().__init__(om_h, b_h, d_h, *a, **k)

        monkeypatch.setattr(_mpa_sigma, "MemoryPoleSource", _SpyMPS)
        compute_sigma_c_ppm_omega_grid(
            wfns, ppm_c64, meta, mesh,
            ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
            ansatz="gn_ppm", screening_diagrams=ScreeningDiagrams.W_RPA,
            omega_grid_ry=omega_grid_ry, consume_ppm=True,
            print_fn=lambda *a, **k: None,
        )
        assert len(observed_dtypes) > 0
        assert all(dt == np.dtype(np.complex128) for _, dt in observed_dtypes)


def test_w24i_invalid_static_reconstruction_deletes_om_q_no_leak_p4(monkeypatch):
    """Regression test: _ppm_1q_reconstruct_invalid_static (donate_argnums=(1,)) must
    explicitly delete om_q, b_q, val_q, and w_st_q so the f64 om_q slice is never left
    alive in compute_sigma_c_ppm_omega_grid's frame when CPU pole masking skips the GPU
    else-branch (which previously held +0.254 GB on 4x4 MoS2 and demoted Sigma_c from
    'axis' to 'face' layout)."""
    from common import collectives
    from common.collectives import device_put_process_local
    from ffi import fft as F
    from gw import ppm_sigma
    from gw.gw_config import ComputeMode, ScreeningDiagrams
    from gw.minimax_screening import build_static_quadrature
    from gw.ppm_sigma import compute_sigma_c_ppm_omega_grid
    from gw.screening import compute_screening_model

    mesh = _mesh4((2, 2))
    pair = _build_symmetric_crystal_pair(mesh, trs_allowed=True, seed=24901)
    fx = pair["ibz"]
    wfns, meta, sym, V_q, cidx = fx["wfns"], fx["meta"], fx["sym"], fx["V_q"], fx["cidx"]
    cfg = _make_gn_ppm_config(
        fallback_omega=2.0, invalid_mode="static_limit", coarsen_extreme_tails=False,
    )
    omega_grid_ry = np.array([0.0, 0.25], dtype=np.float64)

    with F.xla_reference():
        quad, e_ref = build_static_quadrature(
            wfns, cfg.minimax_config, print_fn=lambda *a, **k: None,
        )
        W_res = compute_screening_model(
            ComputeMode.GN_PPM, wfns, V_q, quad=quad, e_ref=e_ref, sym=sym,
            centroid_indices=cidx, config=cfg, meta=meta, mesh_xy=mesh,
            run_dir="/tmp", label="w24i_res", material_class="insulator",
            _force_host_staged=False, print_fn=lambda *a, **k: None,
        )
        ppm_res = _fit_ppm_resident(W_res, V_q, cfg, meta, mesh, trs_allowed=True)
        # Force at least one invalid pole on q=0 so invalid_static reconstruction runs.
        val_np = np.asarray(ppm_res.valid_mask_q, dtype=bool).copy()
        val_np[0, 0, 0] = False
        face = ppm_res.Omega_q.sharding
        ppm_hs = dataclasses.replace(
            ppm_res,
            Wc0_q=None,
            Omega_q=collectives.spill_to_q_host(ppm_res.Omega_q, delete=False),
            B_q=collectives.spill_to_q_host(ppm_res.B_q, delete=False),
            valid_mask_q=collectives.spill_to_q_host(device_put_process_local(val_np, face), delete=True),
            B_odd_q=None,
            host_staged=True,
        )

        # Spy on _ppm_1q_reconstruct_invalid_static inputs to assert om_q/b_q/val_q
        # are ALL deleted before MemoryPoleSource is even constructed.
        seen_inputs: list[jax.Array] = []
        orig_rec = ppm_sigma._ppm_1q_reconstruct_invalid_static

        def _spy_rec(om_q, b_q, val_q, fb_dev):
            seen_inputs.extend([om_q, b_q, val_q])
            return orig_rec(om_q, b_q, val_q, fb_dev)

        monkeypatch.setattr(ppm_sigma, "_ppm_1q_reconstruct_invalid_static", _spy_rec)

        from gw.mpa import sigma as _mpa_sigma
        orig_mps = _mpa_sigma.MemoryPoleSource

        class _CheckDeletedMPS(orig_mps):
            def __init__(self, *a, **k):
                assert len(seen_inputs) >= 3, "expected invalid-static reconstruction to run"
                undeleted = [
                    (i, tuple(arr.shape), str(arr.dtype))
                    for i, arr in enumerate(seen_inputs)
                    if isinstance(arr, jax.Array) and not arr.is_deleted()
                ]
                assert undeleted == [], (
                    f"invalid-static reconstruction left undeleted device arrays before MemoryPoleSource: {undeleted}"
                )
                super().__init__(*a, **k)

        monkeypatch.setattr(_mpa_sigma, "MemoryPoleSource", _CheckDeletedMPS)
        compute_sigma_c_ppm_omega_grid(
            wfns, ppm_hs, meta, mesh,
            ppm_cfg=cfg.ppm, sigma_cfg=cfg.sigma, mpa_cfg=cfg.mpa,
            ansatz="gn_ppm", screening_diagrams=ScreeningDiagrams.W_RPA,
            omega_grid_ry=omega_grid_ry, consume_ppm=True,
            print_fn=lambda *a, **k: None,
        )


def test_w24j_lr_channels_1q_qhostspill_parity_and_aot_scaling_p4(monkeypatch, tmp_path):
    """Verify 1-q lr_channels begin()/finish():
    - Native QHostSpill & HostSpill support (< 1e-14 parity vs device jax.Array for 2D & 3D,
      including n_q == 1 without deleting caller arrays or releasing QHostSpill slots).
    - len(LC._LR_COMPILED) == 3 (fchi@1, chif@1, dressed@Q), zero extra compiles on repeat,
      and memory.admit called once per contraction (admit=(q == 0)).
    - AOT compiled_new_bytes of 1-q fchi drops proportionally vs full-Q fchi.
    """
    from common import collectives
    from common.collectives import device_put_process_local
    from ffi import _services as _svc
    from gw import lr_channels as LC
    from gw import restart_q_storage as RQS
    from gw import w_isdf as _WI
    from lxkit import memory
    from runtime.aot_memory import compiled_new_bytes
    from runtime.padding import padded_mu_extent

    _svc.ensure_on_path()
    from vcoul import lr_channels as _vcoul_lr

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    row_sh = NamedSharding(mesh, P(None, None, ("x", "y")))
    monkeypatch.setattr(memory, "room", lambda **kw: 1 << 40)
    monkeypatch.setattr(_WI, "_w_solve_pref_scalar", lambda _m: 1.0)

    # 1. Parity across 2D (nq=4), 3D (nq=2), and n_q=1 (device, QHostSpill, HostSpill)
    for sys_dim, kgrid in ((2, (2, 2, 1)), (3, (2, 1, 1)), (3, (1, 1, 1))):
        rng = np.random.default_rng(24910 + sys_dim * 10 + int(np.prod(kgrid)))
        nq = int(np.prod(kgrid))
        q_frac = np.stack(np.unravel_index(np.arange(nq), kgrid), 1) / np.asarray(kgrid, np.float64)
        bvec = np.diag([0.5, 0.5, 0.25]) if sys_dim == 2 else np.diag([0.6, 0.6, 0.6])
        cell_vol = float((2.0 * np.pi) ** 3 / abs(np.linalg.det(bvec)))
        n_rmu = 10
        carrier = int(padded_mu_extent(n_rmu, mesh))
        n_z = LC.slab_shells(bvec) if sys_dim == 2 else 0
        ch = _vcoul_lr(q_frac, bvec=bvec, sys_dim=sys_dim, n_z=n_z)
        n_ch = int(ch.gvec.shape[1])

        F_np = np.zeros((nq, n_ch, carrier), dtype=np.complex128)
        F_np[:, :, :n_rmu] = (
            rng.normal(size=(nq, n_ch, n_rmu)) + 1j * rng.normal(size=(nq, n_ch, n_rmu))
        ) * 0.1
        chi0_np = np.zeros((nq, carrier, carrier), dtype=np.complex128)
        W_np = np.zeros((nq, carrier, carrier), dtype=np.complex128)
        eye_l = np.eye(n_rmu, dtype=np.complex128)
        for q in range(nq):
            a = rng.normal(size=(n_rmu, n_rmu)) + 1j * rng.normal(size=(n_rmu, n_rmu))
            b = rng.normal(size=(n_rmu, n_rmu)) + 1j * rng.normal(size=(n_rmu, n_rmu))
            F_q = F_np[q, :, :n_rmu]
            v_l = F_q.conj().T @ np.diag(np.asarray(ch.v[q], dtype=np.float64)) @ F_q + 0.05 * (a @ a.conj().T) + 0.5 * eye_l
            c_l = -0.01 * (b @ b.conj().T + 0.2 * eye_l)
            chi0_np[q, :n_rmu, :n_rmu] = c_l
            W_np[q, :n_rmu, :n_rmu] = np.linalg.solve(eye_l - v_l @ c_l, v_l)

        # Analytic Woodbury reference
        G_r = F_np + (F_np @ chi0_np) @ W_np
        Q_r = G_r @ (chi0_np @ F_np.conj().transpose(0, 2, 1))
        A_r = np.eye(n_ch)[None] + Q_r * np.asarray(ch.v)[:, None, :]
        exp_Ft = np.linalg.solve(A_r, G_r)
        exp_P = np.linalg.solve(A_r, Q_r)
        exp_P = 0.5 * (exp_P + exp_P.conj().transpose(0, 2, 1))

        F_dev = device_put_process_local(F_np, row_sh)
        chi0_dev = device_put_process_local(chi0_np, face)
        W_dev = device_put_process_local(W_np, face)
        chi0_qhost = collectives.spill_to_q_host(chi0_dev, delete=False)
        W_qhost = collectives.spill_to_q_host(W_dev, delete=False)
        chi0_hspill = collectives.HostSpill(
            shape=tuple(chi0_dev.shape), sharding=chi0_dev.sharding,
            shards=[(s.device, np.asarray(s.data).copy()) for s in chi0_dev.addressable_shards],
        )
        W_hspill = collectives.HostSpill(
            shape=tuple(W_dev.shape), sharding=W_dev.sharding,
            shards=[(s.device, np.asarray(s.data).copy()) for s in W_dev.addressable_shards],
        )
        cfg_lr = NS(input_dir=str(tmp_path), head=NS(mc_average_vcoul_body=False))
        meta_lr = NS(
            sys_dim=sys_dim, n_rmu=n_rmu, kgrid=kgrid, nk_tot=nq,
            cell_volume=cell_vol, bvec=bvec, mu_basis=None,
            nspin=1, nspinor=1, nspinor_wfnfile=1,
        )
        wedge_lr = ({"q_irr_frac": q_frac}, None)

        LC._LR_COMPILED.clear()
        admit_names: list[str] = []
        orig_admit = memory.admit

        def _spy_admit(name, *a, **k):
            admit_names.append(str(name))
            return orig_admit(name, *a, **k)

        monkeypatch.setattr(memory, "admit", _spy_admit)
        with RQS.capture_scope():
            RQS.deposit_bare_lr_channels(
                dict(
                    F_spill=collectives.spill_to_host(F_dev),
                    q_frac=np.ascontiguousarray(q_frac, dtype=np.float64),
                    bvec=np.ascontiguousarray(bvec, dtype=np.float64),
                    cell_volume=cell_vol, sys_dim=sys_dim, n_z=n_z,
                    gvec=np.ascontiguousarray(ch.gvec, dtype=np.int32),
                    n_rmu=n_rmu,
                    mesh_shape=(int(mesh.shape["x"]), int(mesh.shape["y"])),
                    device_ids=tuple(int(d.id) for d in np.asarray(mesh.devices).flat),
                )
            )
            # Device array path
            admit_names.clear()
            st_dev = LC.begin(chi0_dev, config=cfg_lr, meta=meta_lr, sym=None,
                              centroid_indices=None, wedge=wedge_lr, mesh_xy=mesh)
            assert st_dev is not None
            assert not chi0_dev.is_deleted() and not st_dev["F_run"].is_deleted()
            LC.finish(st_dev, W_dev)
            assert not W_dev.is_deleted()
            res_dev = RQS.take_lr_channels()
            assert len(LC._LR_COMPILED) == 3, f"Expected 3 cached LR programs, got {len(LC._LR_COMPILED)}"
            # One admit per contraction regardless of nq!
            assert admit_names.count("LR F chi") == 1
            assert admit_names.count("LR chi Fh") == 1
            assert admit_names.count("LR F chi W (1-q)") == 1
            assert admit_names.count("LR Woodbury dressing") == 1
            keys_after_dev = set(LC._LR_COMPILED)

            # QHostSpill path (must NOT release chi0_qhost slots!)
            chi0_nbytes_before = collectives.q_host_spill_nbytes(chi0_qhost)
            st_qh = LC.begin(chi0_qhost, config=cfg_lr, meta=meta_lr, sym=None,
                             centroid_indices=None, wedge=wedge_lr, mesh_xy=mesh)
            assert collectives.q_host_spill_nbytes(chi0_qhost) == chi0_nbytes_before
            LC.finish(st_qh, W_qhost)
            res_qh = RQS.take_lr_channels()
            assert set(LC._LR_COMPILED) == keys_after_dev, "QHostSpill path must trigger 0 extra compiles"

            # HostSpill path
            st_hs = LC.begin(chi0_hspill, config=cfg_lr, meta=meta_lr, sym=None,
                             centroid_indices=None, wedge=wedge_lr, mesh_xy=mesh)
            LC.finish(st_hs, W_hspill)
            res_hs = RQS.take_lr_channels()
            assert set(LC._LR_COMPILED) == keys_after_dev, "HostSpill path must trigger 0 extra compiles"
        RQS.clear_bare_lr_channels()
        monkeypatch.setattr(memory, "admit", orig_admit)

        for lbl, got in (("dev", res_dev), ("qhost", res_qh), ("hspill", res_hs)):
            assert got is not None
            assert float(np.max(np.abs(np.asarray(got["Ft"]) - exp_Ft))) < 5e-14, f"{lbl} Ft mismatch"
            assert float(np.max(np.abs(np.asarray(got["P"]) - exp_P))) < 5e-14, f"{lbl} P mismatch"

    # 2. AOT temp scaling: 1-q fchi executable uses ~1/Q temp bytes vs Q-batched fchi
    fchi, chif, _ = LC._lr_programs(mesh)
    nq_scale, nl_scale, mu_scale = 5, 4, 64
    f_q = device_put_process_local(np.zeros((nq_scale, nl_scale, mu_scale), dtype=np.complex128), row_sh)
    c_q = device_put_process_local(np.zeros((nq_scale, mu_scale, mu_scale), dtype=np.complex128), face)
    f_1 = device_put_process_local(np.zeros((1, nl_scale, mu_scale), dtype=np.complex128), row_sh)
    c_1 = device_put_process_local(np.zeros((1, mu_scale, mu_scale), dtype=np.complex128), face)
    b_fchi_q = compiled_new_bytes(fchi.lower(f_q, c_q, np.float64(1.0)).compile())
    b_fchi_1 = compiled_new_bytes(fchi.lower(f_1, c_1, np.float64(1.0)).compile())
    b_chif_q = compiled_new_bytes(chif.lower(c_q, f_q, np.float64(1.0)).compile())
    b_chif_1 = compiled_new_bytes(chif.lower(c_1, f_1, np.float64(1.0)).compile())
    assert b_fchi_1 < b_fchi_q / 2.5, f"expected ~5x AOT drop for 1-q fchi: {b_fchi_1} vs {b_fchi_q}"
    assert b_chif_1 < b_chif_q / 2.5, f"expected ~5x AOT drop for 1-q chif: {b_chif_1} vs {b_chif_q}"


def test_w24j_dyson_pinned_burst_flush_guard_p4(monkeypatch):
    """Verify PJRT pinned-memory burst guard in w_isdf._solve_dist:
    - When 1*M shard < _PINNED_BURST_FLUSH_BYTES (e.g. 4x4), q H2D precedes q-1 flush (full overlap).
    - When 1*M shard >= _PINNED_BURST_FLUSH_BYTES (e.g. 8x8), q-1 flush precedes q H2D (no overlap burst).
    """
    import importlib
    from common import collectives
    from common.collectives import device_put_process_local
    from gw import w_isdf
    from gw.w_isdf import solve_w

    mesh = _mesh4((2, 2))
    face = NamedSharding(mesh, P(None, "x", "y"))
    _dla_plan = importlib.import_module("distrib_la.plan")
    _orig_resolve = _dla_plan.resolve_backend
    monkeypatch.setattr(
        _dla_plan, "resolve_backend",
        lambda op, req, m, **kw: (
            _orig_resolve(op, "native2d", m, **kw)
            if (op == "solve_lu" and str(req).strip().lower() == "distributed")
            else _orig_resolve(op, req, m, **kw)
        ),
    )

    nq, n_ext = 3, 12
    rng = np.random.default_rng(24920)
    V_np = np.zeros((nq, n_ext, n_ext), dtype=np.complex128)
    chi_np = np.zeros((nq, n_ext, n_ext), dtype=np.complex128)
    for q in range(nq):
        a = rng.normal(size=(n_ext, n_ext)) * 0.1
        V_np[q] = a @ a.T + np.eye(n_ext)
        chi_np[q] = -0.1 * np.eye(n_ext)
    meta = NS(n_rmu=n_ext, nk_tot=nq, kgrid=(nq, 1, 1), nspin=1, nspinor=1, nspinor_wfnfile=1)

    for label, thresh in (("overlap_small_shard", 512 * 1024 * 1024), ("flush_before_h2d_large_shard", 1)):
        monkeypatch.setattr("gw.w_dyson._PINNED_BURST_FLUSH_BYTES", thresh)
        w_isdf._w_solve_cache.clear()
        V_sp = collectives.spill_to_q_host(device_put_process_local(V_np, face), delete=True)
        chi_sp = collectives.spill_to_q_host(device_put_process_local(chi_np, face), delete=True)
        W_out = collectives.allocate_q_host_spill((nq, n_ext, n_ext), np.complex128, face)

        events: list[tuple] = []
        orig_slice = collectives.slice_host_spill

        def _spy_slice(sp, q0, q1):
            events.append(("h2d", int(q0)))
            return orig_slice(sp, q0, q1)

        class _SpyWriter(collectives.AsyncQHostWriter):
            def flush(self):
                events.append(("flush",))
                return super().flush()

            def submit(self, spill, q0, arr, **kw):
                events.append(("submit", int(q0)))
                return super().submit(spill, q0, arr, **kw)

        monkeypatch.setattr(collectives, "slice_host_spill", _spy_slice)
        with _SpyWriter() as wr:
            solve_w(
                V_sp, chi_sp, meta, mesh, dyson_solver="distributed",
                out_host=W_out, release_chi=True, write_output=True, async_writer=wr,
            )
        monkeypatch.setattr(collectives, "slice_host_spill", orig_slice)
        # Inspect ordering between submit(0) and first h2d(1):
        sub0 = events.index(("submit", 0))
        h2d1 = events.index(("h2d", 1))
        between = events[sub0 + 1:h2d1]
        if label == "overlap_small_shard":
            assert ("flush",) not in between, f"small shard must overlap D2H(0)/H2D(1): {events}"
        else:
            assert ("flush",) in between, f"large shard (>=512 MiB) must flush D2H(0) before H2D(1): {events}"


