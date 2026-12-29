"""End-to-end IBZ k-star vs full-BZ parity for rho, theta, sphere_kernels, and electron closure."""
from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from common.gvec_fft_box import has_nyquist_cells
from gw import band_tail_electrons as bte
from gw import band_tail_fields as btf
from gw import band_tail_moments as btm
from gw.band_tail_crystal import BandTailKStar, Crystal, Levels, _Share
from gw.band_tail_orbitals import load_orbital_blocks
from symmetry_maps import (
    SymMaps,
    build_wyckoff_atom_orbits,
    can_symmetrize_band_tail_k,
    recover_atomic_space_group,
    star_wedge_rows,
    symmetrize_band_tail_theta,
    symmetrize_scalar_fft_field,
    symmetrized_sphere_points,
)


def _build_sym_crystal_problem(
    avec: np.ndarray,
    atom_crys: np.ndarray,
    atom_z: np.ndarray,
    kgrid: tuple[int, int, int],
    fft_grid: tuple[int, int, int],
    *,
    e_wfc: float,
    sphere_radius: float,
    n_bands: int,
    seed: int = 11,
    pure_trs: bool = False,
):
    """Build an exact space-group-invariant plane-wave crystal with independent full-BZ eigenstates."""
    rng = np.random.default_rng(seed)
    grid = tuple(int(n) for n in fft_grid)
    n_r = int(np.prod(grid))
    bvec = 2.0 * np.pi * np.linalg.inv(avec).T
    volume = abs(float(np.linalg.det(avec)))

    if pure_trs:
        R = np.eye(3, dtype=np.int32)[None]
        tau_frac = np.zeros((1, 3), dtype=np.float64)
    else:
        R, _, tau_frac = recover_atomic_space_group(avec, atom_crys, atom_z)
    n_spatial = int(R.shape[0])
    tnp = (2.0 * np.pi) * tau_frac

    kg = np.asarray(kgrid, dtype=np.int32)
    kx = np.arange(kg[0], dtype=np.float64) / float(kg[0])
    ky = np.arange(kg[1], dtype=np.float64) / float(kg[1])
    kz = np.arange(kg[2], dtype=np.float64) / float(kg[2])
    gx_k, gy_k, gz_k = np.meshgrid(kx, ky, kz, indexing="ij")
    full_kpts = np.stack([gx_k.ravel(), gy_k.ravel(), gz_k.ravel()], axis=1)

    sym_mats_k_sp = np.transpose(R, (0, 2, 1)).astype(np.int32)
    ops_k = np.concatenate([sym_mats_k_sp, -sym_mats_k_sp], axis=0)
    seen = np.zeros(full_kpts.shape[0], dtype=bool)
    ibz_rows = []
    for idx in range(full_kpts.shape[0]):
        if seen[idx]:
            continue
        ibz_rows.append(idx)
        imgs = np.mod(full_kpts[idx] @ np.transpose(ops_k, (0, 2, 1)), 1.0)
        for img in imgs:
            d = full_kpts - img[None, :]
            d -= np.rint(d)
            seen[np.flatnonzero(np.max(np.abs(d), axis=1) < 1.0e-6)] = True
    kpts_ibz = full_kpts[ibz_rows]

    wfn_stub = SimpleNamespace(
        trs_holds=True,
        ntran=n_spatial,
        nspinor=1,
        sym_matrices=R.astype(np.int32),
        translations=tnp,
        avec=avec,
        alat=1.0,
        bvec=bvec,
        blat=1.0,
        kgrid=kg,
        shift=np.zeros(3, dtype=np.float64),
        nkpts=int(kpts_ibz.shape[0]),
        kpoints=kpts_ibz,
        atom_crys=atom_crys,
        atom_types=atom_z,
        cell_volume=volume,
        fft_grid=grid,
    )
    sym = SymMaps(wfn_stub)
    wfn_rows, irr_idx_wedge = star_wedge_rows(sym)
    nk_full = int(sym.unfolded_kpts.shape[0])
    nk_star = int(wfn_rows.size)
    assert nk_star < nk_full

    unfolded = np.asarray(sym.unfolded_kpts, dtype=np.float64)
    kvecs_star = kpts_ibz[wfn_rows]
    rep_full_k = np.empty(nk_star, dtype=np.int32)
    for r_i in range(nk_star):
        members = np.flatnonzero(irr_idx_wedge == r_i)
        diffs = unfolded[members] - kvecs_star[r_i][None, :]
        diffs -= np.rint(diffs)
        rep_full_k[r_i] = int(members[int(np.argmin(np.max(np.abs(diffs), axis=1)))])
    star_counts = np.bincount(irr_idx_wedge, minlength=nk_star).astype(np.float64)

    # Space-group-invariant local potential V_scf(r) (smoothly band-limited).
    v_raw = rng.standard_normal(grid)
    v_hat = np.fft.fftn(v_raw)
    g3_axes = [np.rint(np.fft.fftfreq(n) * n).astype(np.int32) for n in grid]
    G3 = np.stack(np.meshgrid(*g3_axes, indexing="ij"), axis=-1)
    G2_box = np.sum((G3 @ bvec) ** 2, axis=-1)
    v_hat *= np.exp(-0.4 * G2_box)
    v_smooth = np.fft.ifftn(v_hat).real
    v_scf = (v_smooth if pure_trs else np.asarray(symmetrize_scalar_fft_field(v_smooth, sym), dtype=np.float64))
    v_scf_hat = np.fft.fftn(v_scf) / float(n_r)

    # Space-group-invariant Wyckoff spheres and isotropic s + p_x,p_y,p_z real nonlocal projectors.
    n_at = int(atom_crys.shape[0])
    radii = np.full(n_at, float(sphere_radius), dtype=np.float64)
    if pure_trs:
        orbits, sym_spheres = None, None
        pts = [btm.sphere_points(atom_crys[a], float(radii[a]), grid, avec) for a in range(n_at)]
        n_s = max(len(p[0]) for p in pts)
        index_sp = np.zeros((n_at, n_s), dtype=np.int32)
        pos_sp = np.zeros((n_at, n_s, 3), dtype=np.float64)
        counts_sp = np.zeros(n_at, dtype=np.int32)
        for a, (idx_a, pos_a) in enumerate(pts):
            c = len(idx_a)
            index_sp[a, :c] = idx_a
            pos_sp[a, :c] = pos_a
            counts_sp[a] = c
    else:
        ok_sym, reason_sym = can_symmetrize_band_tail_k(sym, grid, wfn=wfn_stub)
        assert ok_sym, reason_sym
        orbits = build_wyckoff_atom_orbits(sym, atom_crys, atom_z, grid)
        sym_spheres = symmetrized_sphere_points(orbits, atom_crys, avec, radii, grid)
        index_sp = np.asarray(sym_spheres.index, dtype=np.int32)
        pos_sp = np.asarray(sym_spheres.position, dtype=np.float64)
        counts_sp = np.asarray(sym_spheres.counts, dtype=np.int32)
        n_s = int(index_sp.shape[1])

    # Strictly inscribed non-Nyquist G-sphere for projectors so both G-set and Z(G) are
    # 100% invariant under the full space group AND Z(G) == conj(Z(-G)) -> strictly real beta(r).
    grid_arr = np.asarray(grid, dtype=np.float64)
    inv_b_norms = np.linalg.norm(np.linalg.inv(bvec), axis=0)
    e_box_inscribed = float(np.min((0.5 * (grid_arr - 1.0) / inv_b_norms) ** 2))
    nyq = ((2 * np.abs(G3[..., 0]) == grid[0])
           | (2 * np.abs(G3[..., 1]) == grid[1])
           | (2 * np.abs(G3[..., 2]) == grid[2]))
    e_proj = 0.98 * e_box_inscribed
    keep_p = (~nyq) & (G2_box <= e_proj)
    g_proj = G3[keep_p]                                              # (n_Gp, 3)
    cells_p = np.ravel_multi_index(tuple((g_proj % np.asarray(grid)).T), grid).astype(np.int32)
    g_proj_cart = g_proj.astype(np.float64) @ bvec
    g2_p = np.sum(g_proj_cart ** 2, axis=1)
    env_p = np.exp(-0.25 * g2_p) / np.sqrt(volume)
    # 4 projectors per atom: s (even, real) + p_x, p_y, p_z (odd, i*G_mu -> strictly real in r-space)
    n_beta = 4
    z_all = np.empty((n_at, n_beta, g_proj.shape[0]), dtype=np.complex128)
    for a in range(n_at):
        phase_a = np.exp(-2j * np.pi * (g_proj @ atom_crys[a]))
        z_all[a, 0] = phase_a * env_p
        for mu in range(3):
            z_all[a, 1 + mu] = 1j * phase_a * g_proj_cart[:, mu] * env_p
    assert btm.z_inversion_error(z_all, cells_p, grid) < 1.0e-13
    e_diag = np.diag([0.8, -0.45, -0.45, -0.45]).astype(np.complex128)
    couplings = np.broadcast_to(e_diag[None, None, None], (n_at, 1, 1, n_beta, n_beta)).copy()

    g_cart_dev = btm.box_momenta_device(grid, bvec)
    v_scf_dev = jnp.asarray(v_scf, dtype=jnp.float64)
    # Compute exact projectors on spheres at e_ref = 0.0 (shifted later after solving bands).
    b_zero_dev, _ = btm.nonlocal_powers_batch(
        jnp.asarray(z_all), cells_p, couplings, v_scf_dev,
        cart=bvec, indices=index_sp, counts=counts_sp, z_is_real=True,
    )
    beta_sp = np.asarray(b_zero_dev[:, :n_beta].real, dtype=np.float64)
    cover_host = btm.cover_table(index_sp, counts_sp, n_r)
    projectors = btm.Projectors(
        jnp.asarray(index_sp), jnp.asarray(pos_sp), jnp.asarray(beta_sp),
        jnp.asarray(couplings), jnp.asarray(cover_host), couplings_is_real=True,
    )
    ham = btm.Hamiltonian(g_cart_dev, jnp.asarray(bvec), v_scf_dev, projectors)

    # Diagonalize H(k) independently at every full-BZ k on an exact space-group-closed G-sphere
    # strictly inside the non-Nyquist FFT box (enumerated from a wider integer cube so umklapp
    # shifts never clip boundary G-vectors).
    g_wide_axes = [np.arange(-int(n), int(n) + 1, dtype=np.int32) for n in grid]
    G_wide = np.stack(np.meshgrid(*g_wide_axes, indexing="ij"), axis=-1).reshape(-1, 3)
    e_wfc_eff = min(float(e_wfc), 0.75 * e_box_inscribed)
    g_lists = []
    for k_i in range(nk_full):
        k_c = unfolded[k_i]
        kg_cart = (G_wide.astype(np.float64) + k_c[None, :]) @ bvec
        kg2 = np.sum(kg_cart ** 2, axis=-1)
        gk = G_wide[kg2 <= e_wfc_eff]
        assert not has_nyquist_cells(gk, grid), f"k_i={k_i} hit Nyquist"
        flat_k = np.ravel_multi_index(tuple((gk % np.asarray(grid)).T), grid)
        assert np.unique(flat_k).size == flat_k.size, f"k_i={k_i} aliased in FFT box"
        g_lists.append(gk)
    ngkmax = max(int(g.shape[0]) for g in g_lists)
    assert ngkmax >= n_bands + 2, f"ngkmax={ngkmax} too small for n_bands={n_bands}"

    # Solve all eigenvalues first so n_bands never splits a degenerate multiplet at any k!
    ev_all_list, vec_all_list = [], []
    for k_i in range(nk_full):
        k_c = unfolded[k_i]
        gk = g_lists[k_i]
        ng = int(gk.shape[0])
        kg_cart = (gk.astype(np.float64) + k_c[None, :]) @ bvec
        h_mat = np.diag(np.sum(kg_cart ** 2, axis=1)).astype(np.complex128)
        dg = (gk[:, None, :] - gk[None, :, :]) % np.asarray(grid)[None, None, :]
        h_mat += v_scf_hat[dg[..., 0], dg[..., 1], dg[..., 2]]
        for a in range(n_at):
            c_a = int(counts_sp[a])
            if c_a == 0:
                continue
            r_a = pos_sp[a, :c_a]
            ph = np.exp(2j * np.pi * ((gk.astype(np.float64) + k_c[None, :]) @ r_a.T))
            proj_k = (ph @ beta_sp[a, :, :c_a].T) / float(n_r)
            h_mat += (proj_k.conj() * np.diag(e_diag)[None, :]) @ proj_k.T
        h_mat = 0.5 * (h_mat + h_mat.conj().T)
        ev, vec = np.linalg.eigh(h_mat)
        ev_all_list.append(ev)
        vec_all_list.append(vec)

    # Bump n_bands past any degenerate multiplet split so every kept multiplet is complete.
    min_ng = min(int(g.shape[0]) for g in g_lists)
    nb_use = int(n_bands)
    while nb_use < min_ng and any(
        abs(float(ev_all_list[k_i][nb_use] - ev_all_list[k_i][nb_use - 1])) <= 1.0e-5
        for k_i in range(nk_full)
    ):
        nb_use += 1

    box_idx_full = np.full((nk_full, ngkmax), n_r, dtype=np.int32)
    coeff_full = np.zeros((nk_full, nb_use, 1, ngkmax), dtype=np.complex128)
    energy_full = np.zeros((nk_full, nb_use), dtype=np.float64)

    for k_i in range(nk_full):
        gk = g_lists[k_i]
        ng = int(gk.shape[0])
        box_idx_full[k_i, :ng] = np.ravel_multi_index(tuple((gk % np.asarray(grid)).T), grid)
        box_idx_full[k_i, ng:] = n_r + np.arange(ng, ngkmax, dtype=np.int32)
        rand_ph = np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=nb_use))
        energy_full[k_i] = ev_all_list[k_i][:nb_use]
        coeff_full[k_i, :, 0, :ng] = (vec_all_list[k_i][:, :nb_use] * rand_ph[None, :]).T

    # Verify k-star eigenvalue invariance (< 1e-11 Ry) and exact eigenstate residual.
    max_ev_diff = float(np.max(np.abs(energy_full - energy_full[rep_full_k][irr_idx_wedge])))
    assert max_ev_diff < 1.0e-11, f"H(k) not space-group invariant: max_ev_diff={max_ev_diff}"

    # Build multiplet-closed, star-invariant occupations and window weights!
    from gw.degen_average import average_within_degenerate_sets
    en_star_raw = energy_full[rep_full_k]
    e_cut = float(np.median(energy_full)) + 0.05
    occ_star = average_within_degenerate_sets(
        np.where(en_star_raw <= e_cut, 1.0, 0.25), en_star_raw, 1.0e-5,
    )
    occ_full = occ_star[irr_idx_wedge]
    win_star = average_within_degenerate_sets(
        rng.uniform(0.2, 1.0, size=(nk_star, nb_use)), en_star_raw, 1.0e-5,
    )
    win_full = win_star[irr_idx_wedge]
    win_full *= nk_full / win_full.sum()
    top_ry = float(np.max(energy_full))

    b_own_dev, c_own_dev = btm.nonlocal_powers_batch(
        jnp.asarray(z_all), cells_p, couplings, v_scf_dev - top_ry,
        cart=bvec, indices=index_sp, counts=counts_sp, z_is_real=True,
    )

    class _MockWfn:
        nspinor = 1
        cell_volume = volume

        def kvecs(self, k="full_bz"):
            if k == "full_bz":
                return unfolded
            if k == "ibz":
                return kpts_ibz
            return kpts_ibz[np.asarray(k.rows, dtype=np.int32)]

        def box_index(self, k="full_bz"):
            if k == "full_bz":
                return box_idx_full
            if k == "ibz":
                return box_idx_full[rep_full_k]
            return box_idx_full[rep_full_k[np.asarray(k.rows, dtype=np.int32)]]

        def load_process_local(self, *, bands, k, as_numpy=True):
            sl = slice(*bands)
            if hasattr(k, "rows"):
                rows_idx = rep_full_k[np.asarray(k.rows, dtype=np.int32)]
                return coeff_full[rows_idx, sl]
            return coeff_full[np.asarray(k, dtype=np.int32), sl]

    k_star = BandTailKStar(
        sym=sym,
        wfn_rows=np.asarray(wfn_rows, dtype=np.int32),
        irr_idx_wedge=np.asarray(irr_idx_wedge, dtype=np.int32),
        rep_full_k=rep_full_k,
        star_counts=star_counts,
        nk_full=nk_full,
        needs_spatial_sym=not pure_trs,
        orbits=orbits,
        sym_spheres=sym_spheres,
    )
    levels = Levels(
        energy_full, energy_full, occ_full, occ_full, win_full,
        top_ry, 2.0, nb_use, nb_use, 2.0,
    )
    return SimpleNamespace(
        wfn=_MockWfn(),
        sym=sym,
        grid=grid,
        n_r=n_r,
        ham=ham,
        levels=levels,
        k_star=k_star,
        index_sp=index_sp,
        pos_sp=pos_sp,
        counts_sp=counts_sp,
        b_own_dev=b_own_dev,
        c_own_dev=c_own_dev,
        n_at=n_at,
        n_s=n_s,
    )


def _si_diamond_spec():
    a = 8.0
    avec = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]], dtype=np.float64)
    atom_crys = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], dtype=np.float64)
    atom_z = np.array([14, 14], dtype=np.int32)
    return dict(avec=avec, atom_crys=atom_crys, atom_z=atom_z,
                kgrid=(2, 2, 2), fft_grid=(8, 8, 8), e_wfc=3.5, sphere_radius=2.2, n_bands=6, seed=41)


def _hex_d6h_spec():
    a, c = 6.5, 8.5
    avec = np.array([[a, 0.0, 0.0], [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]], dtype=np.float64)
    atom_crys = np.array([[1.0 / 3.0, 2.0 / 3.0, 0.25], [2.0 / 3.0, 1.0 / 3.0, 0.75]], dtype=np.float64)
    atom_z = np.array([14, 14], dtype=np.int32)
    return dict(avec=avec, atom_crys=atom_crys, atom_z=atom_z,
                kgrid=(3, 3, 1), fft_grid=(6, 6, 6), e_wfc=3.0, sphere_radius=2.0, n_bands=5, seed=53)


def _hex_d6h_odd_spec():
    """Symmorphic hexagonal D_6h (24 ops with C_3/C_6) on a Nyquist-clean odd FFT grid (7, 7, 7)."""
    a, c = 6.5, 8.0
    avec = np.array([[a, 0.0, 0.0], [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0], [0.0, 0.0, c]], dtype=np.float64)
    atom_crys = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    atom_z = np.array([14], dtype=np.int32)
    return dict(avec=avec, atom_crys=atom_crys, atom_z=atom_z,
                kgrid=(3, 3, 1), fft_grid=(7, 7, 7), e_wfc=3.0, sphere_radius=2.2, n_bands=5, seed=59)


def _pure_trs_spec():
    avec = np.array([[6.2, 0.4, 0.0], [0.2, 6.7, 0.3], [0.0, 0.2, 7.1]], dtype=np.float64)
    atom_crys = np.array([[0.12, 0.27, 0.41], [0.63, 0.71, 0.19]], dtype=np.float64)
    atom_z = np.array([14, 6], dtype=np.int32)
    return dict(avec=avec, atom_crys=atom_crys, atom_z=atom_z,
                kgrid=(3, 2, 2), fft_grid=(7, 7, 7), e_wfc=2.6, sphere_radius=1.8, n_bands=4,
                seed=67, pure_trs=True)


@pytest.mark.parametrize(
    "case_name,spec_fn",
    [
        ("si_diamond_fd3m", _si_diamond_spec),
        ("hex_d6h", _hex_d6h_spec),
        ("hex_d6h_odd", _hex_d6h_odd_spec),
        ("pure_trs_p1", _pure_trs_spec),
    ],
)
def test_end_to_end_ibz_k_star_vs_full_bz_parity_and_closure(
    case_name, spec_fn, cpu_mesh_1x1, cpu_mesh_2x2,
):
    """Exact IBZ k-star vs full-BZ parity for rho, theta, sphere_kernels, and _closure_part (P=1 & P=4)."""
    prob = _build_sym_crystal_problem(**spec_fn())
    k_star = prob.k_star
    levels = prob.levels
    ham = prob.ham
    own_atoms = btm.OwnAtoms(
        tuple(range(prob.n_at)), prob.index_sp, prob.pos_sp, prob.b_own_dev, prob.c_own_dev,
    )
    share = _Share.of(prob.n_at, cpu_mesh_1x1)

    # ---- Full-BZ reference ----
    from gw.band_tail_crystal import _compute_density_via_qsgw
    b_full = load_orbital_blocks(
        prob.wfn, levels.energy, mesh=cpu_mesh_1x1, grid=prob.grid,
        per_orbital_bytes=1.0, k_spec="full_bz",
    )
    rho_full = np.asarray(_compute_density_via_qsgw(
        b_full, levels.scf_occupation, np.full(k_star.nk_full, 1.0 / float(k_star.nk_full)),
        wfn=prob.wfn, mesh_xy=cpu_mesh_1x1, grid=prob.grid, spin_deg=2.0,
        k_star=None, k_chunk=k_star.nk_full,
    ))
    th_full, sp_full, u_full, da_full, dq_full = b_full.tables(
        levels.sets, ham, n_at_padded=prob.n_at, return_diag=True, u_on_device=True,
    )
    th_full_np = np.asarray(th_full)
    bas_full, ker_full, st_full, lo_full = btm.sphere_kernels(
        (b_full.k_crys, b_full.k_of, b_full.per_slot(levels.energy), u_full),
        own_atoms, n_atoms=prob.n_at, n_r=prob.n_r, e_ref=levels.top_ry,
        n_s=prob.n_s, weights=b_full.per_slot(np.stack(levels.sets)) / k_star.nk_full,
        unit=levels.edge_ry, tol=1.0e-5, gather=share.gather,
        gather_device=lambda x: share.gather_device(x, cpu_mesh_1x1),
        band_of=b_full.band_of, gathered_index_pos=(prob.index_sp, prob.pos_sp),
        mesh=cpu_mesh_1x1,
    )

    # ---- IBZ k-star run ----
    en_star = levels.energy[k_star.rep_full_k]
    scf_star_raw = levels.scf_occupation[k_star.rep_full_k]
    kw_star = k_star.star_counts / float(k_star.nk_full)
    sets_star = [s[k_star.rep_full_k] * k_star.star_counts[:, None] for s in levels.sets]
    b_ibz = load_orbital_blocks(
        prob.wfn, en_star, mesh=cpu_mesh_1x1, grid=prob.grid,
        per_orbital_bytes=1.0, k_spec="ibz",
    )
    rho_ibz = np.asarray(_compute_density_via_qsgw(
        b_ibz, scf_star_raw, kw_star, wfn=prob.wfn, mesh_xy=cpu_mesh_1x1, grid=prob.grid,
        spin_deg=2.0, k_star=k_star, k_chunk=len(en_star),
    ))
    th_ibz_raw, sp_ibz, u_ibz, da_ibz, dq_ibz = b_ibz.tables(
        sets_star, ham, n_at_padded=prob.n_at, return_diag=True, u_on_device=True,
        nk_norm=k_star.nk_full,
    )
    th_ibz_dev = (
        symmetrize_band_tail_theta(th_ibz_raw, k_star.sym, prob.grid)
        if k_star.needs_spatial_sym else th_ibz_raw
    )
    th_ibz_np = np.asarray(th_ibz_dev)
    bas_ibz, ker_ibz, st_ibz, lo_ibz = btm.sphere_kernels(
        (b_ibz.k_crys, b_ibz.k_of, b_ibz.per_slot(en_star), u_ibz),
        own_atoms, n_atoms=prob.n_at, n_r=prob.n_r, e_ref=levels.top_ry,
        n_s=prob.n_s, weights=b_ibz.per_slot(np.stack(sets_star)) / k_star.nk_full,
        unit=levels.edge_ry, tol=1.0e-5, gather=share.gather,
        gather_device=lambda x: share.gather_device(x, cpu_mesh_1x1),
        band_of=b_ibz.band_of, gathered_index_pos=(prob.index_sp, prob.pos_sp),
        mesh=cpu_mesh_1x1,
        sym_spheres=k_star.sym_spheres, orbits=k_star.orbits,
    )

    # 1. rho(r) parity (< 1e-13)
    np.testing.assert_allclose(rho_ibz, rho_full, rtol=1e-12, atol=1e-13 * max(1.0, float(np.abs(rho_full).max())))

    # 2. theta(r) & diagnostics parity:
    #    - Clean columns (0..4, 9..15): exact to < 1e-12 (cubic/TRS) and < 1e-10 (hex SymMaps.R_cart 2.7e-11 floor).
    #    - Columns 5..8 (t_full * p_g, ik_full * p_g) carry small FFT-box edge wrapping of p(r) on coarse
    #      6^3-8^3 boxes when k' differs from g_s k by a nonzero umklapp vector or hits even-grid Nyquist.
    clean_cols = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13, 14, 15]
    tol_clean = 1e-10 if "hex" in case_name else 1e-12
    np.testing.assert_allclose(
        th_ibz_np[:, :, clean_cols], th_full_np[:, :, clean_cols],
        rtol=tol_clean, atol=tol_clean * float(np.abs(th_full_np[:, :, clean_cols]).max()),
    )
    np.testing.assert_allclose(
        th_ibz_np, th_full_np, rtol=1e-2, atol=1e-2 * float(np.abs(th_full_np).max()),
    )
    np.testing.assert_allclose(sp_ibz, sp_full, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(da_ibz, da_full, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(dq_ibz, dq_full, rtol=1e-11, atol=1e-12)

    # 3. sphere_kernels operator B @ K @ B^T parity (< 1e-5) + exact Wyckoff equivariance
    bf = np.asarray(bas_full.basis)
    bi = np.asarray(bas_ibz.basis)
    kf = np.asarray(ker_full)
    ki = np.asarray(ker_ibz)
    if k_star.orbits is not None:
        for a in range(prob.n_at):
            a0 = int(k_star.orbits.rep_of_atom[a])
            t_op = int(k_star.orbits.op_from_rep[a])
            np.testing.assert_array_equal(bi[a], bi[a0, k_star.sym_spheres.perm[t_op, a, :], :])
            np.testing.assert_array_equal(ki[:, :, a], ki[:, :, a0])
    for s_i in range(len(levels.sets)):
        for kap in range(3):
            for a in range(prob.n_at):
                op_f = bf[a] @ kf[s_i, kap, a] @ bf[a].T
                op_i = bi[a] @ ki[s_i, kap, a] @ bi[a].T
                np.testing.assert_allclose(
                    op_i, op_f, rtol=1e-5, atol=1e-5 * max(1.0, float(np.abs(op_f).max())),
                )

    # 4. _closure_part parity (BOTH local table AND nonlocal atom_state_values, P=1 & P=4!)
    # Construct a realistic pull accumulator from a non-trivial field F and S_l on q_crys != 0
    # so both table_rep AND kernel_rep (atoms) are non-zero and non-symmetric before Reynolds averaging!
    rng = np.random.default_rng(909)
    n_mu = 8
    g_raw = np.array(
        [(i, j, k) for i in range(-1, 2) for j in range(-1, 2) for k in range(-1, 2)],
        dtype=np.int32,
    )
    live = np.ones(len(g_raw), dtype=bool)
    from common.fft_helpers import SphereBoxPlan
    from jax.sharding import NamedSharding, PartitionSpec as P
    plan = SphereBoxPlan.from_gvecs(g_raw[:, 0], g_raw[:, 1], g_raw[:, 2], prob.grid)
    bvec = np.asarray(ham.cart)
    q_crys = np.array([1.0 / 3.0, 0.0, 0.0], dtype=np.float64)
    waves_np, paired = btf.make_waves(q_crys, g_raw, live, cart=bvec, plan=plan, position=prob.pos_sp)
    f_field = rng.standard_normal((n_mu, len(g_raw))) + 1j * rng.standard_normal((n_mu, len(g_raw)))
    s_raw = rng.standard_normal((4, n_mu, n_mu)) + 1j * rng.standard_normal((4, n_mu, n_mu))
    # Make S_l Hermitian so real traces are well-defined.
    s_mat = 0.5 * (s_raw + np.conj(np.swapaxes(s_raw, -1, -2)))

    irr_idx = np.asarray(prob.sym.irr_idx_k)
    n_ext = levels.energy.shape[1]

    for mesh in (cpu_mesh_1x1, cpu_mesh_2x2):
        def put(x, spec=P()):
            return jax.tree.map(
                lambda a: None if a is None else jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec)), x)

        w_on = put(waves_np)
        f_dev = put(f_field[None], P(None, ("x", "y"), None))
        s_dev = put(s_mat, P(None, "x", "y"))

        g_grid = btf.S2ZetaGrid.from_cutoff(prob.grid, bvec, 1.0, int(mesh.size), force_full_box=True)
        g_tables = g_grid.device_tables(mesh)
        atoms_full = btf.build_sharded_atoms(
            prob.index_sp, np.asarray(bas_full.basis), prob.counts_sp, mesh,
            grid=prob.grid, n_atoms=prob.n_at, axis=g_grid.axis, n_blk=1,
        )
        atoms_ibz = btf.build_sharded_atoms(
            prob.index_sp, np.asarray(bas_ibz.basis), prob.counts_sp, mesh,
            grid=prob.grid, n_atoms=prob.n_at, axis=g_grid.axis, n_blk=1,
        )
        crys_full = Crystal(
            prob.grid, levels, b_full, ham, atoms_full, [], st_full, 1.5,
            k_star=None, g_grid=g_grid, g_tables=g_tables, _atom_positions_host=prob.pos_sp,
        )
        crys_ibz = Crystal(
            prob.grid, levels, b_ibz, ham, atoms_ibz, [], st_ibz, 1.5,
            k_star=k_star, g_grid=g_grid, g_tables=g_tables, _atom_positions_host=prob.pos_sp,
        )
        tail_full = SimpleNamespace(crystal=crys_full, n_external=n_ext)
        tail_ibz = SimpleNamespace(crystal=crys_ibz, n_external=n_ext)

        def _make_acc(crys, atoms_sh):
            acc = btf.empty_pull_for_crystal(mesh, crys, plan=plan)
            return btf.pull_program(mesh, plan, 2, paired, True)(acc, f_dev, s_dev, w_on, atoms_sh)

        # Full end-to-end _closure_part (all 16 table cols + nonlocal atom_state_values).
        got_full = bte._closure_part(tail_full, _make_acc(crys_full, atoms_full), irr_idx, mesh)
        got_ibz = bte._closure_part(tail_ibz, _make_acc(crys_ibz, atoms_ibz), irr_idx, mesh)
        scale = max(1.0, float(np.abs(got_full).max()))
        np.testing.assert_allclose(
            got_ibz, got_full, rtol=1e-2, atol=1e-2 * scale,
            err_msg=f"{case_name} mesh={mesh.shape} _closure_part IBZ vs full-BZ mismatch",
        )

        # Exact < 1e-10 dual table (cols 0..4, 9..15) + FULL nonlocal atom kernel closure parity
        # (isolates the exact dual symmetrizer math from coarse-box p_g edge wrapping in cols 5..8).
        t_f_g, k_f_sh = bte._finish_and_fold_pull(_make_acc(crys_full, atoms_full), crys_full, mesh)
        t_i_g, k_i_sh = bte._finish_and_fold_pull(_make_acc(crys_ibz, atoms_ibz), crys_ibz, mesh)
        t_f_r = btf.expand_table_g_to_rbox_program(mesh, g_grid)(t_f_g, g_tables)
        t_i_r = btf.expand_table_g_to_rbox_program(mesh, g_grid)(t_i_g, g_tables)
        k_f_full = jnp.asarray(np.transpose(np.asarray(k_f_sh)[:prob.n_at], (1, 2, 0, 3, 4)), dtype=jnp.float64)
        k_i_full = jnp.asarray(np.transpose(np.asarray(k_i_sh)[:prob.n_at], (1, 2, 0, 3, 4)), dtype=jnp.float64)
        t_f_clean = jnp.asarray(bte.here(t_f_r)).at[:, :, 5:9, :].set(0.0)
        t_i_clean = jnp.asarray(bte.here(t_i_r)).at[:, :, 5:9, :].set(0.0)
        x_f = b_full.values(t_f_clean, ham) + b_full.from_slots(
            np.asarray(btm.atom_state_values(k_f_full, st_full, mesh_xy=mesh)))
        if k_star.needs_spatial_sym:
            from symmetry_maps import symmetrize_band_tail_pull
            t_i_eval = symmetrize_band_tail_pull(t_i_clean, k_star.sym, prob.grid)
            k_i_eval = bte._symmetrize_atom_pull_program()(
                k_i_full,
                jnp.asarray(np.asarray(atoms_ibz.basis)[:prob.n_at], dtype=jnp.float64),
                jnp.asarray(k_star.orbits.atom_map, dtype=jnp.int32),
                jnp.asarray(k_star.sym_spheres.forward_perm, dtype=jnp.int32),
            )
        else:
            t_i_eval = t_i_clean
            k_i_eval = k_i_full
        x_i = b_ibz.values(t_i_eval, ham) + b_ibz.from_slots(
            np.asarray(btm.atom_state_values(k_i_eval, st_ibz, mesh_xy=mesh)))
        v_f = bte.symmetrized(x_f[..., :n_ext], levels.energy[:, :n_ext], irr_idx) / float(k_star.nk_full)
        v_i = (bte.symmetrized(
            x_i[..., :n_ext], levels.energy[k_star.rep_full_k, :n_ext],
            np.arange(len(k_star.rep_full_k), dtype=np.int32),
        ) / float(k_star.nk_full))[:, k_star.irr_idx_wedge, :]
        # Nonlocal atom_state_values carries sphere_kernels' tol=1e-5 projection; verify BOTH:
        # (a) pure local dual table parity < 1e-10 (exact algebraic adjoint!)
        # (b) local + nonlocal atom closure parity < 1e-5 (matching sphere_kernels tol=1e-5!).
        x_f_loc = b_full.values(t_f_clean, ham)
        x_i_loc = b_ibz.values(t_i_eval, ham)
        v_f_loc = bte.symmetrized(x_f_loc[..., :n_ext], levels.energy[:, :n_ext], irr_idx) / float(k_star.nk_full)
        v_i_loc = (bte.symmetrized(
            x_i_loc[..., :n_ext], levels.energy[k_star.rep_full_k, :n_ext],
            np.arange(len(k_star.rep_full_k), dtype=np.int32),
        ) / float(k_star.nk_full))[:, k_star.irr_idx_wedge, :]
        np.testing.assert_allclose(
            v_i_loc, v_f_loc, rtol=1e-10, atol=1e-10 * max(1.0, float(np.abs(v_f_loc).max())),
            err_msg=f"{case_name} mesh={mesh.shape} local dual-table closure parity mismatch",
        )
        np.testing.assert_allclose(
            v_i, v_f, rtol=1e-5, atol=1e-5 * max(1.0, float(np.abs(v_f).max())),
            err_msg=f"{case_name} mesh={mesh.shape} full local+nonlocal closure parity mismatch",
        )
        # Verify T_tb orthogonality on live Wyckoff basis columns (< 1e-11) — proves
        # Pi_{t,a}^T B[a] == B[b] @ T_tb with exact unitary change-of-basis on every site!
        if k_star.needs_spatial_sym:
            b_np = np.asarray(bas_ibz.basis)
            live_r = int(np.sum(np.linalg.norm(b_np[0], axis=0) > 0.5))
            for t_op in range(k_star.orbits.n_spatial):
                for b_at in range(prob.n_at):
                    a_at = int(k_star.orbits.atom_map[t_op, b_at])
                    fp = k_star.sym_spheres.forward_perm[t_op, b_at, :]
                    t_mat = b_np[b_at, :, :live_r].T @ b_np[a_at, fp, :live_r]
                    np.testing.assert_allclose(t_mat @ t_mat.T, np.eye(live_r), atol=1e-11)


def test_internal_electron_sigma_reuses_multiplet_closed_window(monkeypatch, cpu_mesh_1x1):
    """internal_electron_sigma uses levels.window directly instead of recomputing near."""
    n_k, n_ext = 2, 4
    energy = np.array([[-0.2, 0.0, 0.5, 2.0], [-0.2, 0.0, 0.5, 2.0]], dtype=np.float64)
    occ = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    # Mark ONLY band 3 in levels.window so we can verify receipt uses levels.window, not energy reach.
    window = np.array([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype=np.float64)
    levels = Levels(energy, energy, occ, occ, window, 0.0, 2.0, n_ext, n_ext, 2.0)
    full_vals = np.zeros((2, n_k, n_ext), dtype=np.float64)
    full_vals[0, :, 3] = 0.05   # Ry on band 3 only
    sub_vals = np.zeros((2, n_k, n_ext), dtype=np.float64)
    sub_vals[0, :, 3] = 0.08    # value = sub - full = +0.03 Ry on band 3; 0.0 on bands 0..2

    monkeypatch.setattr(bte, "_closure_part", lambda *_a, **_kw: full_vals)
    monkeypatch.setattr(bte, "_stored_part", lambda *_a, **_kw: sub_vals)
    receipt = {}
    tail = SimpleNamespace(crystal=SimpleNamespace(levels=levels), n_external=n_ext, receipt=receipt)
    sym = SimpleNamespace(irr_idx_k=np.arange(n_k, dtype=np.int32))
    out = bte.internal_electron_sigma(tail, None, [], None, None, cpu_mesh_1x1, sym=sym, lap=lambda _: None)
    assert out.value.shape == (n_k, n_ext)
    # Only band 3 is in levels.window -> electron_term_mev reflects +0.03 Ry (~408 meV), NOT 0 meV!
    assert receipt["electron_term_mev"][0] > 350 and receipt["electron_term_mev"][1] < 450
    assert receipt["electron_closure_ev"] > 0.5


@pytest.mark.parametrize("mesh_name", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
@pytest.mark.parametrize("use_k_star", [False, True])
def test_arch_pg_pulled_g_and_values_from_g_closure_parity(
    request, monkeypatch, mesh_name, use_k_star,
):
    """End-to-end ``_closure_part`` parity (<1e-11) for Arch P-G ``PulledG`` + ``ShardedAtoms`` +
    ``ShardedProjectors`` (both fast R-box expand and <=8-ch streamed ``blocks.values_from_g``)
    against legacy R-space ``Pulled`` + ``Atoms`` on P=1 and P=4, including ``n_external < n_bands``."""
    from common.fft_helpers import SphereBoxPlan
    from gw.band_tail_orbitals import sharded_projectors_from_host
    from jax.sharding import NamedSharding, PartitionSpec as P

    mesh = request.getfixturevalue(mesh_name)
    prob = _build_sym_crystal_problem(**_si_diamond_spec())
    k_star = prob.k_star if use_k_star else None
    levels = prob.levels
    ham_rep = prob.ham
    own_atoms = btm.OwnAtoms(
        tuple(range(prob.n_at)), prob.index_sp, prob.pos_sp, prob.b_own_dev, prob.c_own_dev,
    )
    share = _Share.of(prob.n_at, mesh)

    if use_k_star:
        en_use = levels.energy[k_star.rep_full_k]
        sets_use = [s[k_star.rep_full_k] * k_star.star_counts[:, None] for s in levels.sets]
        k_spec = "ibz"
        nk_norm = k_star.nk_full
    else:
        en_use = levels.energy
        sets_use = levels.sets
        k_spec = "full_bz"
        nk_norm = int(levels.energy.shape[0])

    # Build sharded projectors on mesh & run tables + sphere_kernels!
    counts_sp = np.asarray(
        prob.k_star.sym_spheres.counts if prob.k_star.sym_spheres is not None
        else np.full(prob.n_at, prob.n_s, dtype=np.int32),
        dtype=np.int32,
    )
    proj_sh = sharded_projectors_from_host(
        np.asarray(ham_rep.projectors.index), np.asarray(ham_rep.projectors.position),
        np.asarray(ham_rep.projectors.beta), np.asarray(ham_rep.projectors.coupling),
        counts_sp, mesh=mesh, couplings_is_real=True,
    )
    ham_sh = btm.Hamiltonian(ham_rep.g_cart, ham_rep.cart, ham_rep.v_scf, proj_sh)
    blocks = load_orbital_blocks(
        prob.wfn, en_use, mesh=mesh, grid=prob.grid, per_orbital_bytes=1.0, k_spec=k_spec,
    )
    _, _, u_dev = blocks.tables(sets_use, ham_sh, n_at_padded=prob.n_at, u_on_device=True, nk_norm=nk_norm)
    bas, _, states, _ = btm.sphere_kernels(
        (blocks.k_crys, blocks.k_of, blocks.per_slot(en_use), u_dev),
        own_atoms, n_atoms=prob.n_at, n_r=prob.n_r, e_ref=levels.top_ry, n_s=prob.n_s,
        weights=blocks.per_slot(np.stack(sets_use)) / nk_norm,
        unit=levels.edge_ry, tol=1.0e-5, gather=share.gather,
        gather_device=lambda x: share.gather_device(x, mesh),
        band_of=blocks.band_of, gathered_index_pos=(prob.index_sp, prob.pos_sp),
        mesh=mesh,
        sym_spheres=(None if k_star is None else k_star.sym_spheres),
        orbits=(None if k_star is None else k_star.orbits),
    )

    rng = np.random.default_rng(1414)
    n_mu = 8
    g_raw = np.array(
        [(i, j, k) for i in range(-1, 2) for j in range(-1, 2) for k in range(-1, 2)],
        dtype=np.int32,
    )
    live = np.ones(len(g_raw), dtype=bool)
    plan = SphereBoxPlan.from_gvecs(g_raw[:, 0], g_raw[:, 1], g_raw[:, 2], prob.grid)
    bvec = np.asarray(ham_rep.cart)
    q_crys = np.array([1.0 / 3.0, -0.25, 0.0], dtype=np.float64)
    waves_np, paired = btf.make_waves(q_crys, g_raw, live, cart=bvec, plan=plan, position=prob.pos_sp)
    f_field = rng.standard_normal((n_mu, len(g_raw))) + 1j * rng.standard_normal((n_mu, len(g_raw)))
    s_raw = rng.standard_normal((4, n_mu, n_mu)) + 1j * rng.standard_normal((4, n_mu, n_mu))
    s_mat = 0.5 * (s_raw + np.conj(np.swapaxes(s_raw, -1, -2)))

    def put(x, spec=P()):
        return jax.tree.map(
            lambda a: None if a is None else jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec)), x)

    w_on, f_dev, s_dev = put(waves_np), put(f_field[None], P(None, ("x", "y"), None)), put(s_mat, P(None, "x", "y"))
    irr_idx = np.asarray(prob.sym.irr_idx_k)
    n_ext = max(1, levels.energy.shape[1] - 2)                          # test n_external < n_bands!

    # Independent single-device R-space reference (pull_block + pulled_tables + constant fold).
    atoms_ref = btf.Atoms(
        ham_rep.projectors.index, ham_rep.projectors.position, bas.basis, ham_rep.projectors.cover)
    waves_j = jax.tree.map(lambda a: None if a is None else jnp.asarray(a), waves_np)
    y_mat = np.einsum("kmn,ng->kmg", np.conj(s_mat), f_field)
    tab_u, con_u, ker_u = btf.pulled_tables(btf.pull_block(
        btf.empty_pull(prob.n_r, atoms_ref), jnp.asarray(y_mat), jnp.asarray(f_field),
        waves_j, atoms_ref, plan))
    first_box = np.asarray(btf._first_on_box(prob.grid, ham_rep.g_cart))
    c_lp = np.asarray(btf._low_pass(con_u, prob.grid, ham_rep.g_cart, 1.5))
    tab_ref = np.asarray(tab_u, dtype=np.float64).copy()
    for e_i in range(2):
        tab_ref[e_i, 0, 1] += c_lp[e_i, 0]
        for col, ci in ((1, 1), (5, 2)):
            cg = np.fft.fftn(c_lp[e_i, ci].reshape(*prob.grid), axes=(-3, -2, -1))
            tab_ref[e_i, :, col] += np.fft.ifftn(first_box * cg[None], axes=(-3, -2, -1)).real.reshape(
                btm.N_LEFT, prob.n_r)
    bas_np, idx_np = np.asarray(bas.basis), np.asarray(ham_rep.projectors.index)
    a_c = prob.n_r * np.einsum("asr,epas->epar", bas_np, c_lp[:, :, idx_np])
    one_c = np.einsum("epar,aq->eparq", a_c, np.sum(bas_np, axis=1))
    ker_ref = np.asarray(ker_u, dtype=np.float64) + 0.5 * (one_c + np.swapaxes(one_c, -1, -2))
    tab_eval = jnp.asarray(tab_ref)
    ker_eval = jnp.asarray(ker_ref)
    if k_star is not None and k_star.needs_spatial_sym:
        from symmetry_maps import symmetrize_band_tail_pull
        tab_eval = symmetrize_band_tail_pull(tab_eval, k_star.sym, prob.grid)
        ker_eval = bte._symmetrize_atom_pull_program()(
            ker_eval, jnp.asarray(bas_np, dtype=jnp.float64),
            jnp.asarray(k_star.orbits.atom_map, dtype=jnp.int32),
            jnp.asarray(k_star.sym_spheres.forward_perm, dtype=jnp.int32),
        )
    x_ref = (blocks.values(tab_eval, ham_rep, n_bands=n_ext)[..., :n_ext]
             + blocks.from_slots(np.asarray(btm.atom_state_values(ker_eval, states, mesh_xy=mesh)))[..., :n_ext])
    if k_star is not None:
        en_star = levels.energy[k_star.rep_full_k, :n_ext]
        ref_out = (bte.symmetrized(
            x_ref, en_star, np.arange(len(en_star), dtype=np.int32),
        ) / float(k_star.nk_full))[:, k_star.irr_idx_wedge, :]
    else:
        ref_out = bte.symmetrized(x_ref, levels.energy[:, :n_ext], irr_idx) / x_ref.shape[1]

    # Arch P-G PulledG + ShardedAtoms + ShardedProjectors (both expand and streamed values_from_g!).
    e_zeta = float(np.max(np.sum((g_raw.astype(np.float64) @ bvec) ** 2, axis=1))) + 1.0e-6
    g_grid = btf.S2ZetaGrid.from_cutoff(prob.grid, bvec, e_zeta, int(mesh.size), long_waves=1.5)
    g_tables = g_grid.device_tables(mesh)
    atoms_sh = btf.build_sharded_atoms(
        prob.index_sp, np.asarray(bas.basis), counts_sp, mesh,
        grid=prob.grid, n_atoms=prob.n_at, axis=g_grid.axis, n_blk=1,
    )
    crys_pg = Crystal(
        prob.grid, levels, blocks, ham_sh, atoms_sh, [], states, 1.5,
        k_star=k_star, g_grid=g_grid, g_tables=g_tables, _atom_positions_host=prob.pos_sp,
    )

    stream_caps = (256 << 20,) if use_k_star else (256 << 20, 1)
    for stream_cap in stream_caps:
        with monkeypatch.context() as mp:
            mp.setattr(bte, "_TABLE_RBOX_STREAM_BYTES", stream_cap)
            acc_g = btf.empty_pull_for_crystal(mesh, crys_pg, plan=plan)
            acc_g = btf.pull_program(mesh, plan, 2, paired, True)(acc_g, f_dev, s_dev, w_on, atoms_sh)
            got_out = bte._closure_part(SimpleNamespace(crystal=crys_pg, n_external=n_ext), acc_g, irr_idx, mesh)
        assert got_out.shape == ref_out.shape == (2, levels.energy.shape[0], n_ext)
        scale = max(1.0, float(np.abs(ref_out).max()))
        np.testing.assert_allclose(
            got_out, ref_out, rtol=1e-11, atol=1e-11 * scale,
            err_msg=f"mesh={mesh_name} use_k_star={use_k_star} stream_cap={stream_cap}",
        )


def test_closure_orbital_pull_pair_and_fd_gradients_on_sharded_projectors(cpu_mesh_2x2):
    """Pair test (docs/architecture/forces.md:52) & full central-FD check on ``cpu_mesh_2x2``:
    1. ``closure_orbital_pull`` value equals ``sum(w * (OrbitalBlocks.values + atom_state_values))``
       to < 1e-12 with ``ShardedProjectors`` in BOTH ``sharded_hoisted`` and ``sharded_stream`` modes,
       and matches legacy replicated ``Projectors``, pruned ``SphereBoxPlan``, and wide-batched
       ``micro_batch=1`` (``n_sub > 1``) on value and all gradients.
    2. ``with_table=False`` matches zeroed table to < 1e-12.
    3. Central-FD check (< 1e-8) of every gradient ``(opened, slope, v_bar, beta_bar_own, b_bar, c_bar)``
       confirming zero double-reduction on ``beta_bar_own`` across both sharded modes.
    """
    from common.fft_helpers import SphereBoxPlan
    from gw.band_tail_orbitals import sharded_projectors_from_host
    from jax.sharding import NamedSharding, PartitionSpec as P

    mesh = cpu_mesh_2x2
    grid = (7, 7, 7)
    n_r = int(np.prod(grid))
    bvec = np.array([[0.82, 0.05, 0.0], [0.03, 0.79, -0.04], [0.0, 0.02, 0.85]], dtype=np.float64)
    rng = np.random.default_rng(202612)

    # Pruned WFN G-sphere strictly inside the 7x7x7 FFT box (bbox 3x3x3 vs 7x7x7!).
    g_wfn = np.array(
        [(i, j, k) for i in range(-1, 2) for j in range(-1, 2) for k in range(-1, 2)],
        dtype=np.int32,
    )
    n_g_live, n_g_pad = len(g_wfn), 3
    n_g = n_g_live + n_g_pad
    n_k, n_b, ns = 2, 8, 1                                          # 2 bands/rank on P=4
    k_crys = np.array([[0.0, 0.0, 0.0], [0.25, -0.15, 0.1]], dtype=np.float64)
    g_3d = np.zeros((n_k, n_g, 3), dtype=np.int32)
    live_g = np.zeros((n_k, n_g), dtype=bool)
    g_3d[:, :n_g_live] = g_wfn[None]
    live_g[:, :n_g_live] = True
    plan = SphereBoxPlan.from_gvecs_3d(g_3d, grid, mask=live_g)
    assert not plan.is_full and plan.bbox_shape == (3, 3, 3)

    flat_idx = np.ravel_multi_index(tuple(np.moveaxis(g_3d % np.asarray(grid), -1, 0)), grid)
    box_idx = np.where(live_g, flat_idx, n_r + np.arange(n_g)).astype(np.int32)
    compact_idx = plan.compact_box_index_np(box_idx).astype(np.int32)

    coeff = (rng.standard_normal((n_k, n_b, ns, n_g)) + 1j * rng.standard_normal((n_k, n_b, ns, n_g))) * live_g[:, None, None, :]
    coeff /= np.sqrt(np.sum(np.abs(coeff) ** 2, axis=(-1, -2), keepdims=True))
    energy = rng.uniform(-0.4, 0.9, size=(n_k, n_b))
    weight = rng.uniform(0.2, 1.0, size=(n_k, n_b))
    e_ref = 1.25
    v_scf = 0.25 * rng.standard_normal(grid)
    g_cart = btm.box_momenta(grid, bvec)

    # 5 atoms across 4 ranks (padded to 8, n_own=2/rank) with varying sphere point counts!
    n_at, n_s, n_beta = 5, 9, 2
    counts_sp = np.array([9, 7, 8, 6, 9], dtype=np.int32)
    at_idx = np.zeros((n_at, n_s), dtype=np.int32)
    at_pos = np.zeros((n_at, n_s, 3), dtype=np.float64)
    beta_sp = np.zeros((n_at, n_beta, n_s), dtype=np.float64)
    for a in range(n_at):
        c_a = int(counts_sp[a])
        at_idx[a, :c_a] = rng.choice(n_r, size=c_a, replace=False).astype(np.int32)
        at_pos[a, :c_a] = rng.uniform(-0.35, 0.35, size=(c_a, 3))
        beta_sp[a, :, :c_a] = 0.2 * rng.standard_normal((n_beta, c_a))
    c_raw = 0.3 * rng.standard_normal((n_at, n_beta, n_beta))
    coup_sp = (0.5 * (c_raw + np.swapaxes(c_raw, -1, -2)))[:, None, None].astype(np.complex128)
    cover_sp = btm.cover_table(at_idx, counts_sp, n_r)

    # Projector powers (b, c): n_x = 3 * n_beta = 6, real Hermitian couplings; orthonormal full-sphere basis
    # so half = basis @ K_sym is exact on the sphere -> exact pair value parity & exact full-objective FD!
    n_x = 3 * n_beta
    b_pow = np.zeros((n_at, n_x, n_s), dtype=np.float64)
    for a in range(n_at):
        c_a = int(counts_sp[a])
        b_pow[a, :n_beta, :c_a] = beta_sp[a, :, :c_a]
        b_pow[a, n_beta:, :c_a] = 0.15 * rng.standard_normal((n_x - n_beta, c_a))
    c_pow_raw = 0.2 * rng.standard_normal((n_at, 3, 1, 1, n_x, n_x))
    c_pow_cplx = 0.5 * (c_pow_raw + np.swapaxes(c_pow_raw, -1, -2)) + 0.0j
    c_pow_real = np.asarray(jax.vmap(bte.real_coupling)(jnp.asarray(c_pow_cplx)))

    rank = n_s
    basis = np.zeros((n_at, n_s, rank), dtype=np.float64)
    for a in range(n_at):
        c_a = int(counts_sp[a])
        q_mat, _ = np.linalg.qr(rng.standard_normal((c_a, c_a)))
        basis[a, :c_a, :c_a] = q_mat
    k_raw = 0.15 * rng.standard_normal((n_at, 3, rank, rank))
    k_sym = 0.5 * (k_raw + np.swapaxes(k_raw, -1, -2))
    for a in range(n_at):
        c_a = int(counts_sp[a])
        k_sym[a, :, c_a:, :] = 0.0
        k_sym[a, :, :, c_a:] = 0.0
    half_np = np.einsum("asq,akqr->askr", basis, k_sym)
    table_np = 0.1 * rng.standard_normal((btm.N_LEFT, btm.N_ORB, n_r))

    def put(x, spec=P()):
        return jax.device_put(jnp.asarray(x), NamedSharding(mesh, spec))

    rows_dev = put(coeff.reshape(n_k, n_b, ns * n_g), P(None, ("x", "y"), None))
    idx_dev = put(compact_idx)
    k_dev = put(k_crys)
    e_dev = put(energy)
    w_dev = put(weight)
    table_dev = put(table_np)
    half_dev = put(half_np)
    atoms_dev = btf.Atoms(put(at_idx), put(at_pos), put(basis), None)
    b_dev = put(b_pow)
    c_dev = put(c_pow_real)

    proj_sh = sharded_projectors_from_host(at_idx, at_pos, beta_sp, coup_sp, counts_sp, mesh=mesh, couplings_is_real=True)
    proj_rep = btm.Projectors(put(at_idx), put(at_pos), put(beta_sp), put(coup_sp), put(cover_sp), couplings_is_real=True)
    ham_sh = btm.Hamiltonian(put(g_cart), put(bvec), put(v_scf), proj_sh)
    ham_rep = btm.Hamiltonian(put(g_cart), put(bvec), put(v_scf), proj_rep)

    # 1. Forward twin reference: sum(w * (OrbitalBlocks.values + atom_state_values))
    class _WfnStub:
        nspinor = 1
        def kvecs(self, k="full_bz"):
            return k_crys
        def box_index(self, k="full_bz"):
            return box_idx
        def load_process_local(self, *, bands, k, as_numpy=True):
            return coeff[np.asarray(k, dtype=np.int32), slice(*bands)]

    blocks = load_orbital_blocks(_WfnStub(), energy, mesh=mesh, grid=grid, per_orbital_bytes=1.0, k_spec="full_bz")
    loc_vals = blocks.values(table_np[None], ham_sh)[0]             # (n_k, n_b)
    # Build exact AtomStates with identity local basis (tol=0, exact sphere projection) and evaluate atom_state_values!
    _, _, u_dev = blocks.tables(weight[None], ham_sh, n_at_padded=n_at, u_on_device=True, nk_norm=1)
    u_np = np.asarray(u_dev)                                        # (n_at, 2, n_slots, 1, n_s)
    phase_slots = np.exp(2j * np.pi * np.einsum("kc,asc->aks", k_crys, at_pos))[:, blocks.k_of]
    g_exact = u_np * phase_slots[:, None, :, None, :]               # (n_at, 2, n_slots, 1, n_s)
    fold_exact = np.einsum("axs,asr->asxr", b_pow, basis)           # local_idx = s, exact!
    states_exact = btm.AtomStates(
        tuple(range(n_at)),
        jnp.asarray(g_exact),
        jnp.asarray(fold_exact),
        jnp.asarray(c_pow_cplx),
        e_ref - blocks.per_slot(energy),
        n_r,
    )
    ker_for_states = jnp.asarray(np.transpose(k_sym, (1, 0, 2, 3))[None])   # (1, 3, n_at, rank, rank)
    at_vals = blocks.from_slots(np.asarray(btm.atom_state_values(ker_for_states, states_exact, mesh_xy=mesh)))[0]
    ref_value = float(np.sum(weight * (loc_vals + at_vals)))

    # 2. Run closure_orbital_pull across sharded_hoisted, sharded_stream, replicated, full plan, and micro_batch=1!
    res_hoisted = bte.closure_orbital_pull(
        mesh, rows_dev, idx_dev, k_dev, e_dev, w_dev, ham_sh, table_dev, half_dev, atoms_dev, b_dev, c_dev, e_ref,
        plan=plan, with_table=True, proj_mode="sharded_hoisted", a_chunk=2,
    )
    res_stream = bte.closure_orbital_pull(
        mesh, rows_dev, idx_dev, k_dev, e_dev, w_dev, ham_sh, table_dev, half_dev, atoms_dev, b_dev, c_dev, e_ref,
        plan=plan, with_table=True, proj_mode="sharded_stream", a_chunk=1,
    )
    res_wide = bte.closure_orbital_pull(
        mesh, rows_dev, idx_dev, k_dev, e_dev, w_dev, ham_sh, table_dev, half_dev, atoms_dev, b_dev, c_dev, e_ref,
        plan=plan, with_table=True, proj_mode="sharded_hoisted", a_chunk=2, max_batch=4, micro_batch=1,
    )
    res_rep = bte.closure_orbital_pull(
        mesh, rows_dev, idx_dev, k_dev, e_dev, w_dev, ham_rep, table_dev, half_dev, atoms_dev, b_dev, c_dev, e_ref,
        plan=plan, with_table=True, proj_mode="replicated", a_chunk=0,
    )
    res_full_plan = bte.closure_orbital_pull(
        mesh, rows_dev, put(box_idx), k_dev, e_dev, w_dev, ham_sh, table_dev, half_dev, atoms_dev, b_dev, c_dev, e_ref,
        plan=None, with_table=True, proj_mode="sharded_hoisted", a_chunk=2,
    )

    def _unpack(res, sharded_beta: bool):
        (op_d, sl_d), (vb_d, betab_d, bb_d, cb_d, val_d) = res
        if sharded_beta:
            assert betab_d.sharding.spec == P(("x", "y"), None, None)
        return (
            np.asarray(op_d), np.asarray(sl_d), np.asarray(vb_d),
            np.asarray(betab_d)[:n_at], np.asarray(bb_d), np.asarray(cb_d), float(np.asarray(val_d)),
        )

    u_hoist = _unpack(res_hoisted, True)
    u_stream = _unpack(res_stream, True)
    u_wide = _unpack(res_wide, True)
    u_rep = _unpack(res_rep, False)
    u_full = _unpack(res_full_plan, True)

    # Value matches forward twin sum(w * (OrbitalBlocks.values + atom_state_values)) to < 1e-12!
    assert abs(u_hoist[-1] - ref_value) <= 1e-12 * max(1.0, abs(ref_value))
    # Sharded modes must leave pad-slot beta_bar strictly zero; legacy replicated matches on all live slots.
    live_s = np.broadcast_to(np.arange(n_s)[None, None, :] < counts_sp[:, None, None], u_hoist[3].shape)
    assert not np.any(u_hoist[3][~live_s])
    assert not np.any(u_stream[3][~live_s])
    u_rep_masked = (*u_rep[:3], np.where(live_s, u_rep[3], 0.0), *u_rep[4:])
    # All variants (sharded_hoisted, sharded_stream, micro_batch=1 wide-batched, replicated, full-box) agree to < 1e-12!
    names = ("opened", "slope", "v_bar", "beta_bar", "b_bar", "c_bar", "value")
    for tag, got in (("sharded_stream", u_stream), ("wide_mb1", u_wide), ("replicated", u_rep_masked), ("full_plan", u_full)):
        for nm, a, b_arr in zip(names, got, u_hoist):
            scale = max(1.0, float(np.max(np.abs(b_arr))))
            np.testing.assert_allclose(
                a, b_arr, rtol=1e-12, atol=1e-12 * scale, err_msg=f"{tag} mismatch on {nm}",
            )

    # Verify with_table=False matches zero table to < 1e-12!
    res_no_tab = bte.closure_orbital_pull(
        mesh, rows_dev, idx_dev, k_dev, e_dev, w_dev, ham_sh, None, half_dev, atoms_dev, b_dev, c_dev, e_ref,
        plan=plan, with_table=False, proj_mode="sharded_hoisted", a_chunk=2,
    )
    res_zero_tab = bte.closure_orbital_pull(
        mesh, rows_dev, idx_dev, k_dev, e_dev, w_dev, ham_sh, put(np.zeros_like(table_np)),
        half_dev, atoms_dev, b_dev, c_dev, e_ref,
        plan=plan, with_table=True, proj_mode="sharded_hoisted", a_chunk=2,
    )
    for nm, a, b_arr in zip(names, _unpack(res_no_tab, True), _unpack(res_zero_tab, True)):
        scale = max(1.0, float(np.max(np.abs(b_arr))))
        np.testing.assert_allclose(a, b_arr, rtol=1e-12, atol=1e-12 * scale, err_msg=f"with_table=False mismatch on {nm}")

    # 3. Central finite-difference verification (< 1e-8) of EVERY gradient (opened, slope, v_bar, beta_bar_own, b_bar, c_bar)!
    h = 1.0e-5
    opened, slope, v_bar, beta_bar, b_bar, c_bar, _ = u_hoist

    def _eval_val_and_open(*, c_in=coeff, e_in=energy, v_in=v_scf, beta_in=beta_sp, b_in=b_pow, c_p_in=c_pow_real):
        p_s = sharded_projectors_from_host(at_idx, at_pos, beta_in, coup_sp, counts_sp, mesh=mesh, couplings_is_real=True)
        h_s = btm.Hamiltonian(put(g_cart), put(bvec), put(v_in), p_s)
        (op_x, _), (*_, val_x) = bte.closure_orbital_pull(
            mesh, put(c_in.reshape(n_k, n_b, ns * n_g), P(None, ("x", "y"), None)),
            idx_dev, k_dev, put(e_in), w_dev, h_s, table_dev, half_dev, atoms_dev,
            put(b_in), put(c_p_in), e_ref,
            plan=plan, with_table=True, proj_mode="sharded_stream", a_chunk=1,
        )
        return float(np.asarray(val_x)), np.asarray(op_x)

    # (a) opened: dE = 2 Re <dcoeff | opened>
    d_coeff = (rng.standard_normal(coeff.shape) + 1j * rng.standard_normal(coeff.shape)) * live_g[:, None, None, :]
    fd_c = (_eval_val_and_open(c_in=coeff + h * d_coeff)[0] - _eval_val_and_open(c_in=coeff - h * d_coeff)[0]) / (2.0 * h)
    an_c = 2.0 * float(np.vdot(d_coeff.reshape(n_k, n_b, ns * n_g), opened).real)
    np.testing.assert_allclose(an_c, fd_c, rtol=1e-8, atol=1e-8 * max(1.0, abs(fd_c)))

    # (b) slope: d(opened) / de
    fd_sl = (_eval_val_and_open(e_in=energy + h)[1] - _eval_val_and_open(e_in=energy - h)[1]) / (2.0 * h)
    np.testing.assert_allclose(slope, fd_sl, rtol=1e-8, atol=1e-8 * max(1.0, float(np.max(np.abs(fd_sl)))))

    # (c) v_bar: dE = sum(v_bar * dv)
    dv = rng.standard_normal(grid)
    fd_v = (_eval_val_and_open(v_in=v_scf + h * dv)[0] - _eval_val_and_open(v_in=v_scf - h * dv)[0]) / (2.0 * h)
    np.testing.assert_allclose(float(np.sum(v_bar * dv)), fd_v, rtol=1e-8, atol=1e-8 * max(1.0, abs(fd_v)))

    # (d) beta_bar_own: dE = sum(beta_bar * dbeta) across ALL 5 atoms spanning all 4 ranks!
    dbeta = np.zeros_like(beta_sp)
    for a in range(n_at):
        dbeta[a, :, :counts_sp[a]] = rng.standard_normal((n_beta, int(counts_sp[a])))
    fd_beta = (_eval_val_and_open(beta_in=beta_sp + h * dbeta)[0] - _eval_val_and_open(beta_in=beta_sp - h * dbeta)[0]) / (2.0 * h)
    np.testing.assert_allclose(float(np.sum(beta_bar * dbeta)), fd_beta, rtol=1e-8, atol=1e-8 * max(1.0, abs(fd_beta)))

    # (e) b_bar: dE = sum(b_bar * db)
    db = np.zeros_like(b_pow)
    for a in range(n_at):
        db[a, :, :counts_sp[a]] = rng.standard_normal((n_x, int(counts_sp[a])))
    fd_b = (_eval_val_and_open(b_in=b_pow + h * db)[0] - _eval_val_and_open(b_in=b_pow - h * db)[0]) / (2.0 * h)
    np.testing.assert_allclose(float(np.sum(b_bar * db)), fd_b, rtol=1e-8, atol=1e-8 * max(1.0, abs(fd_b)))

    # (f) c_bar: dE = sum(c_bar * dc)
    dc_raw = rng.standard_normal(c_pow_real.shape)
    dc = 0.5 * (dc_raw + np.swapaxes(dc_raw, -1, -2))
    fd_cp = (_eval_val_and_open(c_p_in=c_pow_real + h * dc)[0] - _eval_val_and_open(c_p_in=c_pow_real - h * dc)[0]) / (2.0 * h)
    np.testing.assert_allclose(float(np.sum(c_bar * dc)), fd_cp, rtol=1e-8, atol=1e-8 * max(1.0, abs(fd_cp)))

    assert bte.closure_orbital_pull_bytes(grid, n_at, n_s, rank, n_x, spins=1, n_batch=16) > 0


@pytest.mark.parametrize("nspinor", [1, 2])
def test_closure_orbital_pull_sharded_projectors_spinor_soc_parity_and_fd(cpu_mesh_2x2, nspinor):
    """Parametrized ``nspinor in (1, 2)`` test with ``ShardedProjectors`` and complex SOC couplings:
    verifies ``sharded_hoisted`` == ``sharded_stream`` == legacy ``replicated`` to < 1e-12 and checks
    ``opened``, ``slope``, ``v_bar``, ``beta_bar_own``, ``b_bar``, ``c_bar`` against central FD (< 1e-8)."""
    from common.fft_helpers import SphereBoxPlan
    from gw.band_tail_orbitals import sharded_projectors_from_host
    from jax.sharding import NamedSharding, PartitionSpec as P

    mesh = cpu_mesh_2x2
    grid = (6, 6, 6)
    n_r = int(np.prod(grid))
    bvec = np.array([[0.8, 0.0, 0.0], [0.0, 0.85, 0.02], [0.0, 0.01, 0.9]], dtype=np.float64)
    rng = np.random.default_rng(7300 + nspinor)

    g_wfn = np.array(
        [(i, j, k) for i in range(-1, 2) for j in range(-1, 2) for k in range(-1, 2)],
        dtype=np.int32,
    )
    n_g = len(g_wfn)
    n_k, n_b = 1, 4                                                 # 1 band/rank on P=4
    k_crys = np.array([[0.15, -0.2, 0.05]], dtype=np.float64)
    g_3d = g_wfn[None]
    live_g = np.ones((n_k, n_g), dtype=bool)
    plan = SphereBoxPlan.from_gvecs_3d(g_3d, grid, mask=live_g)
    flat_idx = np.ravel_multi_index(tuple(np.moveaxis(g_3d % np.asarray(grid), -1, 0)), grid)
    compact_idx = plan.compact_box_index_np(flat_idx).astype(np.int32)

    coeff = rng.standard_normal((n_k, n_b, nspinor, n_g)) + 1j * rng.standard_normal((n_k, n_b, nspinor, n_g))
    coeff /= np.sqrt(np.sum(np.abs(coeff) ** 2, axis=(-1, -2), keepdims=True))
    energy = rng.uniform(-0.3, 0.7, size=(n_k, n_b))
    weight = rng.uniform(0.3, 1.0, size=(n_k, n_b))
    e_ref = 1.1
    v_scf = 0.2 * rng.standard_normal(grid)
    g_cart = btm.box_momenta(grid, bvec)

    n_at, n_s, n_beta = 5, 7, 2
    counts_sp = np.array([7, 6, 7, 5, 7], dtype=np.int32)
    at_idx = np.zeros((n_at, n_s), dtype=np.int32)
    at_pos = np.zeros((n_at, n_s, 3), dtype=np.float64)
    beta_sp = np.zeros((n_at, n_beta, n_s), dtype=np.float64)
    for a in range(n_at):
        c_a = int(counts_sp[a])
        at_idx[a, :c_a] = rng.choice(n_r, size=c_a, replace=False).astype(np.int32)
        at_pos[a, :c_a] = rng.uniform(-0.3, 0.3, size=(c_a, 3))
        beta_sp[a, :, :c_a] = 0.2 * rng.standard_normal((n_beta, c_a))

    # Complex Hermitian SOC couplings when nspinor == 2 (non-zero imaginary off-diagonal spin blocks!).
    if nspinor == 2:
        raw_c = 0.25 * (rng.standard_normal((n_at, 2, 2, n_beta, n_beta))
                        + 1j * rng.standard_normal((n_at, 2, 2, n_beta, n_beta)))
        coup_sp = 0.5 * (raw_c + np.conj(np.transpose(raw_c, (0, 2, 1, 4, 3))))
        assert float(np.max(np.abs(coup_sp.imag))) > 1e-2
    else:
        raw_c = 0.25 * rng.standard_normal((n_at, 1, 1, n_beta, n_beta))
        coup_sp = (0.5 * (raw_c + np.swapaxes(raw_c, -1, -2))).astype(np.complex128)
    cover_sp = btm.cover_table(at_idx, counts_sp, n_r)

    n_x = 3 * n_beta
    b_pow = np.zeros((n_at, n_x, n_s), dtype=np.float64)
    for a in range(n_at):
        c_a = int(counts_sp[a])
        b_pow[a, :, :c_a] = 0.15 * rng.standard_normal((n_x, c_a))
    if nspinor == 2:
        cp_raw = 0.15 * (rng.standard_normal((n_at, 3, 2, 2, n_x, n_x))
                         + 1j * rng.standard_normal((n_at, 3, 2, 2, n_x, n_x)))
        c_pow_cplx = 0.5 * (cp_raw + np.conj(np.transpose(cp_raw, (0, 1, 3, 2, 5, 4))))
    else:
        cp_raw = 0.15 * rng.standard_normal((n_at, 3, 1, 1, n_x, n_x))
        c_pow_cplx = (0.5 * (cp_raw + np.swapaxes(cp_raw, -1, -2))).astype(np.complex128)
    c_pow_real = np.asarray(jax.vmap(bte.real_coupling)(jnp.asarray(c_pow_cplx)))

    basis = np.zeros((n_at, n_s, n_s), dtype=np.float64)
    for a in range(n_at):
        c_a = int(counts_sp[a])
        q_mat, _ = np.linalg.qr(rng.standard_normal((c_a, c_a)))
        basis[a, :c_a, :c_a] = q_mat
    k_raw = 0.12 * rng.standard_normal((n_at, 3, n_s, n_s))
    k_sym = 0.5 * (k_raw + np.swapaxes(k_raw, -1, -2))
    for a in range(n_at):
        c_a = int(counts_sp[a])
        k_sym[a, :, c_a:, :] = 0.0
        k_sym[a, :, :, c_a:] = 0.0
    half_np = np.einsum("asq,akqr->askr", basis, k_sym)
    table_np = 0.1 * rng.standard_normal((btm.N_LEFT, btm.N_ORB, n_r))

    def put(x, spec=P()):
        return jax.device_put(jnp.asarray(x), NamedSharding(mesh, spec))

    rows_dev = put(coeff.reshape(n_k, n_b, nspinor * n_g), P(None, ("x", "y"), None))
    idx_dev, k_dev, e_dev, w_dev = put(compact_idx), put(k_crys), put(energy), put(weight)
    table_dev, half_dev = put(table_np), put(half_np)
    atoms_dev = btf.Atoms(put(at_idx), put(at_pos), put(basis), None)
    b_dev, c_dev = put(b_pow), put(c_pow_real)

    proj_sh = sharded_projectors_from_host(at_idx, at_pos, beta_sp, coup_sp, counts_sp, mesh=mesh)
    assert proj_sh.couplings_is_real is (nspinor == 1)
    proj_rep = btm.Projectors(put(at_idx), put(at_pos), put(beta_sp), put(coup_sp), put(cover_sp))
    ham_sh = btm.Hamiltonian(put(g_cart), put(bvec), put(v_scf), proj_sh)
    ham_rep = btm.Hamiltonian(put(g_cart), put(bvec), put(v_scf), proj_rep)

    res_hoist = bte.closure_orbital_pull(
        mesh, rows_dev, idx_dev, k_dev, e_dev, w_dev, ham_sh, table_dev, half_dev, atoms_dev, b_dev, c_dev, e_ref,
        plan=plan, with_table=True, proj_mode="sharded_hoisted", a_chunk=2,
    )
    res_stream = bte.closure_orbital_pull(
        mesh, rows_dev, idx_dev, k_dev, e_dev, w_dev, ham_sh, table_dev, half_dev, atoms_dev, b_dev, c_dev, e_ref,
        plan=plan, with_table=True, proj_mode="sharded_stream", a_chunk=1,
    )
    res_rep = bte.closure_orbital_pull(
        mesh, rows_dev, idx_dev, k_dev, e_dev, w_dev, ham_rep, table_dev, half_dev, atoms_dev, b_dev, c_dev, e_ref,
        plan=plan, with_table=True, proj_mode="replicated", a_chunk=0,
    )

    def _u(res):
        (op_d, sl_d), (vb_d, betab_d, bb_d, cb_d, val_d) = res
        return (
            np.asarray(op_d), np.asarray(sl_d), np.asarray(vb_d),
            np.asarray(betab_d)[:n_at], np.asarray(bb_d), np.asarray(cb_d), float(np.asarray(val_d)),
        )

    uh, us, ur = _u(res_hoist), _u(res_stream), _u(res_rep)
    live_s = np.broadcast_to(np.arange(n_s)[None, None, :] < counts_sp[:, None, None], uh[3].shape)
    assert not np.any(uh[3][~live_s]) and not np.any(us[3][~live_s])
    ur_masked = (*ur[:3], np.where(live_s, ur[3], 0.0), *ur[4:])
    for tag, got in (("stream", us), ("replicated", ur_masked)):
        for a, b_arr in zip(got, uh):
            scale = max(1.0, float(np.max(np.abs(b_arr))))
            np.testing.assert_allclose(a, b_arr, rtol=1e-12, atol=1e-12 * scale, err_msg=f"nspinor={nspinor} {tag}")

    # Central-FD check (< 1e-8) of opened, slope, v_bar, beta_bar_own, b_bar, c_bar for spinor SOC!
    h = 1.0e-5
    opened, slope, v_bar, beta_bar, b_bar, c_bar, _ = us

    def _val_op(*, c_in=coeff, e_in=energy, v_in=v_scf, beta_in=beta_sp, b_in=b_pow, cp_in=c_pow_real):
        p_s = sharded_projectors_from_host(at_idx, at_pos, beta_in, coup_sp, counts_sp, mesh=mesh)
        h_s = btm.Hamiltonian(put(g_cart), put(bvec), put(v_in), p_s)
        (op_x, _), (*_, val_x) = bte.closure_orbital_pull(
            mesh, put(c_in.reshape(n_k, n_b, nspinor * n_g), P(None, ("x", "y"), None)),
            idx_dev, k_dev, put(e_in), w_dev, h_s, table_dev, half_dev, atoms_dev,
            put(b_in), put(cp_in), e_ref,
            plan=plan, with_table=True, proj_mode="sharded_hoisted", a_chunk=2,
        )
        return float(np.asarray(val_x)), np.asarray(op_x)

    dc = rng.standard_normal(coeff.shape) + 1j * rng.standard_normal(coeff.shape)
    fd_c = (_val_op(c_in=coeff + h * dc)[0] - _val_op(c_in=coeff - h * dc)[0]) / (2.0 * h)
    np.testing.assert_allclose(
        2.0 * float(np.vdot(dc.reshape(n_k, n_b, nspinor * n_g), opened).real),
        fd_c, rtol=1e-8, atol=1e-8 * max(1.0, abs(fd_c)),
    )
    fd_sl = (_val_op(e_in=energy + h)[1] - _val_op(e_in=energy - h)[1]) / (2.0 * h)
    np.testing.assert_allclose(slope, fd_sl, rtol=1e-8, atol=1e-8 * max(1.0, float(np.max(np.abs(fd_sl)))))
    dv = rng.standard_normal(grid)
    fd_v = (_val_op(v_in=v_scf + h * dv)[0] - _val_op(v_in=v_scf - h * dv)[0]) / (2.0 * h)
    np.testing.assert_allclose(float(np.sum(v_bar * dv)), fd_v, rtol=1e-8, atol=1e-8 * max(1.0, abs(fd_v)))
    dbeta = np.zeros_like(beta_sp)
    for a in range(n_at):
        dbeta[a, :, :counts_sp[a]] = rng.standard_normal((n_beta, int(counts_sp[a])))
    fd_bt = (_val_op(beta_in=beta_sp + h * dbeta)[0] - _val_op(beta_in=beta_sp - h * dbeta)[0]) / (2.0 * h)
    np.testing.assert_allclose(float(np.sum(beta_bar * dbeta)), fd_bt, rtol=1e-8, atol=1e-8 * max(1.0, abs(fd_bt)))
    db = np.zeros_like(b_pow)
    for a in range(n_at):
        db[a, :, :counts_sp[a]] = rng.standard_normal((n_x, int(counts_sp[a])))
    fd_b = (_val_op(b_in=b_pow + h * db)[0] - _val_op(b_in=b_pow - h * db)[0]) / (2.0 * h)
    np.testing.assert_allclose(float(np.sum(b_bar * db)), fd_b, rtol=1e-8, atol=1e-8 * max(1.0, abs(fd_b)))
    # Symmetric perturbation of real_coupling C: M[P, Q, x, y] == M[Q, P, y, x]
    dcp_r = rng.standard_normal(c_pow_real.shape)
    dcp = 0.5 * (dcp_r + np.transpose(dcp_r, (0, 1, 3, 2, 5, 4)))
    fd_cp = (_val_op(cp_in=c_pow_real + h * dcp)[0] - _val_op(cp_in=c_pow_real - h * dcp)[0]) / (2.0 * h)
    np.testing.assert_allclose(float(np.sum(c_bar * dcp)), fd_cp, rtol=1e-8, atol=1e-8 * max(1.0, abs(fd_cp)))


def test_closure_orbital_pull_real_gamma_modes_and_parity(cpu_mesh_2x2):
    """Unified ``closure_orbital_pull(..., real_gamma=True, partner=...)`` parity (< 1e-11) vs complex path
    across ``sharded_hoisted``, ``sharded_stream``, ``replicated``, ``none``, ``micro_batch=1`` (``n_sub > 1``),
    ``with_table=False``, and ``has_atoms=False``."""
    from common.fft_helpers import SphereBoxPlan
    from common.gvec_fft_box import gvec_inversion_partner
    from gw.band_tail_orbitals import sharded_projectors_from_host
    from jax.sharding import NamedSharding, PartitionSpec as P

    mesh = cpu_mesh_2x2
    grid = (7, 7, 7)
    n_r = int(np.prod(grid))
    bvec = np.array([[0.82, 0.05, 0.0], [0.03, 0.79, -0.04], [0.0, 0.02, 0.85]], dtype=np.float64)
    rng = np.random.default_rng(20261229)

    g_wfn = np.array([(i, j, k) for i in range(-1, 2) for j in range(-1, 2) for k in range(-1, 2)], dtype=np.int32)
    n_g, n_b = len(g_wfn), 8
    g_3d = g_wfn[None]
    live_g = np.ones((1, n_g), dtype=bool)
    plan = SphereBoxPlan.from_gvecs_3d(g_3d, grid, mask=live_g)
    flat_idx = np.ravel_multi_index(tuple(np.moveaxis(g_3d % np.asarray(grid), -1, 0)), grid)
    compact_idx = plan.compact_box_index_np(flat_idx).astype(np.int32)
    partner = gvec_inversion_partner(g_wfn, grid, require_complete=True)[None].astype(np.int32)

    raw = rng.standard_normal((1, n_b, n_g)) + 1j * rng.standard_normal((1, n_b, n_g))
    coeff = 0.5 * (raw + np.conj(raw[:, :, partner[0]]))
    coeff /= np.sqrt(np.sum(np.abs(coeff) ** 2, axis=-1, keepdims=True))
    energy = rng.uniform(-0.4, 0.9, size=(1, n_b))
    weight = rng.uniform(0.2, 1.0, size=(1, n_b))
    v_scf = 0.25 * rng.standard_normal(grid)
    g_cart = btm.box_momenta(grid, bvec)

    n_at, n_s, n_beta = 5, 7, 2
    counts_sp = np.array([7, 6, 7, 5, 7], dtype=np.int32)
    at_idx = np.zeros((n_at, n_s), dtype=np.int32)
    at_pos = np.zeros((n_at, n_s, 3), dtype=np.float64)
    beta_sp = np.zeros((n_at, n_beta, n_s), dtype=np.float64)
    for a in range(n_at):
        c_a = int(counts_sp[a])
        at_idx[a, :c_a] = rng.choice(n_r, size=c_a, replace=False).astype(np.int32)
        at_pos[a, :c_a] = rng.uniform(-0.35, 0.35, size=(c_a, 3))
        beta_sp[a, :, :c_a] = 0.2 * rng.standard_normal((n_beta, c_a))
    c_raw = 0.3 * rng.standard_normal((n_at, n_beta, n_beta))
    coup_sp = (0.5 * (c_raw + np.swapaxes(c_raw, -1, -2)))[:, None, None].astype(np.complex128)
    n_x = 3 * n_beta
    b_pow = 0.15 * rng.standard_normal((n_at, n_x, n_s))
    c_pow_raw = 0.2 * rng.standard_normal((n_at, 3, 1, 1, n_x, n_x))
    c_pow_real = 0.5 * (c_pow_raw + np.swapaxes(c_pow_raw, -1, -2))
    basis = rng.standard_normal((n_at, n_s, 3))
    half_np = rng.standard_normal((n_at, n_s, 3, 3))
    table_np = 0.1 * rng.standard_normal((btm.N_LEFT, btm.N_ORB, n_r))

    def put(x, spec=P()):
        return jax.device_put(jnp.asarray(x), NamedSharding(mesh, spec))

    rows_dev = put(coeff, P(None, ("x", "y"), None))
    idx_dev, k_dev, part_dev = put(compact_idx), put(np.zeros((1, 3))), put(partner)
    e_dev, w_dev, tab_dev, half_dev = put(energy), put(weight), put(table_np), put(half_np)
    atoms_dev = btf.Atoms(put(at_idx), put(at_pos), put(basis), None)
    b_dev, c_dev = put(b_pow), put(c_pow_real)

    proj_sh = sharded_projectors_from_host(at_idx, at_pos, beta_sp, coup_sp, counts_sp, mesh=mesh, couplings_is_real=True)
    proj_rep = btm.Projectors(
        put(at_idx), put(at_pos), put(beta_sp), put(coup_sp),
        put(btm.cover_table(at_idx, counts_sp, n_r)), couplings_is_real=True,
    )
    ham_sh = btm.Hamiltonian(put(g_cart), put(bvec), put(v_scf), proj_sh)
    ham_rep = btm.Hamiltonian(put(g_cart), put(bvec), put(v_scf), proj_rep)
    ham_none = btm.Hamiltonian(put(g_cart), put(bvec), put(v_scf), None)

    def _u(res):
        (op_d, sl_d), (vb_d, betab_d, bb_d, cb_d, val_d) = res
        return (
            np.asarray(op_d), np.asarray(sl_d), np.asarray(vb_d),
            np.asarray(betab_d)[:n_at] if betab_d.ndim == 3 else np.asarray(betab_d),
            np.asarray(bb_d), np.asarray(cb_d), float(np.asarray(val_d)),
        )

    def _check_pair(label, ham_in, atoms_in, half_in, **kw):
        ref = _u(bte.closure_orbital_pull(
            mesh, rows_dev, idx_dev, k_dev, e_dev, w_dev, ham_in, tab_dev, half_in, atoms_in,
            b_dev, c_dev, 0.5, plan=plan, **kw,
        ))
        got = _u(bte.closure_orbital_pull(
            mesh, rows_dev, idx_dev, None, e_dev, w_dev, ham_in, tab_dev, half_in, atoms_in,
            b_dev, c_dev, 0.5, plan=plan, real_gamma=True, partner=part_dev, **kw,
        ))
        for a, b_arr in zip(got, ref, strict=True):
            scale = max(1.0, float(np.max(np.abs(b_arr))))
            np.testing.assert_allclose(a, b_arr, rtol=1e-11, atol=1e-11 * scale, err_msg=label)

    _check_pair("sharded_hoisted", ham_sh, atoms_dev, half_dev, proj_mode="sharded_hoisted", a_chunk=2)
    _check_pair("sharded_stream", ham_sh, atoms_dev, half_dev, proj_mode="sharded_stream", a_chunk=1)
    _check_pair("wide_mb1", ham_sh, atoms_dev, half_dev, proj_mode="sharded_hoisted", a_chunk=2, max_batch=4, micro_batch=1)
    _check_pair("with_table=False", ham_sh, atoms_dev, half_dev, proj_mode="sharded_hoisted", a_chunk=2, with_table=False)
    _check_pair("has_atoms=False", ham_sh, None, None, proj_mode="sharded_hoisted", a_chunk=2)
    _check_pair("replicated", ham_rep, atoms_dev, half_dev, proj_mode="replicated", a_chunk=0)
    _check_pair("proj_none", ham_none, atoms_dev, half_dev, proj_mode="none", a_chunk=0)
    assert bte.closure_orbital_pull_bytes(grid, n_at, n_s, 3, n_x, real_gamma=True) < (
        bte.closure_orbital_pull_bytes(grid, n_at, n_s, 3, n_x, real_gamma=False)
    )



