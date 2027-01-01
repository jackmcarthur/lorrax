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
from gw import band_tail_orbitals as bto
from gw.band_tail_crystal import BandTailKStar, Crystal, Levels, _Share
from gw.band_tail_orbitals import load_orbital_blocks
from tests._closure_tools import (
    assert_same,
    atom_slopes,
    closure_problem,
    hamiltonian,
    how,
    operands,
    orbital_blocks,
    pulls,
    put,
    table_slopes,
)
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
        levels.sets, ham, n_at_padded=prob.n_at, return_diag=True,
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
        sets_star, ham, n_at_padded=prob.n_at, return_diag=True,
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
            prob.index_sp, np.asarray(bas_full.basis), prob.counts_sp, mesh, grid=prob.grid, n_atoms=prob.n_at,
        )
        atoms_ibz = btf.build_sharded_atoms(
            prob.index_sp, np.asarray(bas_ibz.basis), prob.counts_sp, mesh, grid=prob.grid, n_atoms=prob.n_at,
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

        def _make_acc(crys):
            return pulls(mesh, plan, 2, paired, f_dev, s_dev, w_on, crys)

        # Full end-to-end _closure_part (all 16 table cols + nonlocal atom_state_values).
        got_full = bte._closure_part(tail_full, _make_acc(crys_full), irr_idx, mesh)
        got_ibz = bte._closure_part(tail_ibz, _make_acc(crys_ibz), irr_idx, mesh)
        scale = max(1.0, float(np.abs(got_full).max()))
        np.testing.assert_allclose(
            got_ibz, got_full, rtol=1e-2, atol=1e-2 * scale,
            err_msg=f"{case_name} mesh={mesh.shape} _closure_part IBZ vs full-BZ mismatch",
        )

        # Exact < 1e-10 dual table (cols 0..4, 9..15) + FULL nonlocal atom kernel closure parity
        # (isolates the exact dual symmetrizer math from coarse-box p_g edge wrapping in cols 5..8).
        t_f_g, k_f_sh = bte._finish_and_fold_pull(_make_acc(crys_full), crys_full, mesh)
        t_i_g, k_i_sh = bte._finish_and_fold_pull(_make_acc(crys_ibz), crys_ibz, mesh)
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
    _, _, u_dev = blocks.tables(sets_use, ham_sh, n_at_padded=prob.n_at, nk_norm=nk_norm)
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
        prob.index_sp, np.asarray(bas.basis), counts_sp, mesh, grid=prob.grid, n_atoms=prob.n_at,
    )
    crys_pg = Crystal(
        prob.grid, levels, blocks, ham_sh, atoms_sh, [], states, 1.5,
        k_star=k_star, g_grid=g_grid, g_tables=g_tables, _atom_positions_host=prob.pos_sp,
    )

    stream_caps = (256 << 20,) if use_k_star else (256 << 20, 1)
    for stream_cap in stream_caps:
        with monkeypatch.context() as mp:
            mp.setattr(bte, "_TABLE_RBOX_STREAM_BYTES", stream_cap)
            acc_g = pulls(mesh, plan, 2, paired, f_dev, s_dev, w_on, crys_pg)
            got_out = bte._closure_part(SimpleNamespace(crystal=crys_pg, n_external=n_ext), acc_g, irr_idx, mesh)
        assert got_out.shape == ref_out.shape == (2, levels.energy.shape[0], n_ext)
        scale = max(1.0, float(np.abs(ref_out).max()))
        np.testing.assert_allclose(
            got_out, ref_out, rtol=1e-11, atol=1e-11 * scale,
            err_msg=f"mesh={mesh_name} use_k_star={use_k_star} stream_cap={stream_cap}",
        )


@pytest.mark.parametrize("nspinor", [1, 2])
def test_backward_pass_starts_from_the_value_of_the_states(cpu_mesh_2x2, nspinor):
    """``sum_n w_n X_n`` with the ``X_n`` that enter the energies of the states, ``OrbitalBlocks.values`` for the table
    and ``atom_state_values`` for the atoms, is the value that the backward pass differentiates."""
    pb = closure_problem(cpu_mesh_2x2, nspinor=nspinor, seed=41)
    pb.constant = np.zeros_like(pb.constant)                        # folded into the matrices before they get here
    mesh, ham = pb.mesh, hamiltonian(pb)
    blocks = orbital_blocks(pb)
    on_grid = blocks.values(pb.table[None], ham)[0]
    np.testing.assert_allclose(
        np.sum(pb.weight * on_grid), table_slopes(pb, put(mesh, pb.table))["value"], rtol=1e-12)

    on_spheres = blocks.tables(pb.weight[None], ham, n_at_padded=pb.n_at, nk_norm=1)[2].read(0, pb.n_at)
    phase = np.exp(2j * np.pi * np.einsum("kc,asc->aks", pb.k_crys, pb.position))[:, blocks.k_of]
    states = btm.AtomStates(                                        # local functions: the points themselves
        tuple(range(pb.n_at)), jnp.asarray(np.asarray(on_spheres) * phase[:, None, :, None]),
        jnp.asarray(np.einsum("axs,asr->asxr", pb.b, pb.basis)), jnp.asarray(pb.c_spin),
        pb.e_ref - blocks.per_slot(pb.energy), pb.n_r)
    kernels = np.einsum("asq,askr->kaqr", pb.basis, pb.half)[None]
    on_atoms = blocks.from_slots(np.asarray(btm.atom_state_values(jnp.asarray(kernels), states, mesh_xy=mesh)))[0]
    np.testing.assert_allclose(np.sum(pb.weight * on_atoms), atom_slopes(pb)["value"], rtol=1e-12)


@pytest.mark.parametrize("real_gamma,nspinor", [(False, 1), (False, 2), (True, 1)])
def test_orbitals_on_the_spheres_in_parts(cpu_mesh_2x2, monkeypatch, real_gamma, nspinor):
    """``AtomValues.sweep`` hands over in parts, each with its places, what ``AtomValues.read`` returns at once: every
    orbital once and -1 for the steps behind the last one.

    Ten bands on four ranks, two of a rank per step, three steps per part; all k at once and one after the other."""
    pb = closure_problem(cpu_mesh_2x2, n_b=10, nspinor=nspinor, real_gamma=real_gamma, table=False, seed=42)
    blocks, ham = orbital_blocks(pb, width=2), hamiltonian(pb)
    live = blocks.band_of >= 0
    monkeypatch.setattr(bto.AtomValues, "_steps", staticmethod(lambda size, steps: min(3, steps)))
    for k_chunk in (None, 1):
        values = blocks.tables(pb.weight[None], ham, n_at_padded=pb.n_at, nk_norm=1, k_chunk=k_chunk)[2]
        want = np.asarray(values.read(0, pb.n_at))
        assert want.shape[2] == len(live) and live.sum() == pb.n_k * pb.n_b < len(live)
        got, times, empty = np.zeros_like(want), np.zeros(len(live), int), []

        def take(u, slots):
            assert u.shape == (*want.shape[:2], len(slots), *want.shape[3:])
            got[:, :, slots[slots >= 0]] = np.asarray(u)[:, :, slots >= 0]
            np.add.at(times, slots[slots >= 0], 1)
            empty.append((slots < 0).sum())
        values.sweep(take)
        values.close()
        np.testing.assert_array_equal(times, 1)
        np.testing.assert_allclose(got[:, :, live], want[:, :, live], atol=1e-13 * np.abs(want).max())
        assert len(empty) >= pb.n_k and (real_gamma or k_chunk == 1 or max(empty) > 0)


@pytest.mark.parametrize("real_gamma,nspinor", [(False, 1), (False, 2), (True, 1)])
def test_closure_orbital_pull_remat_orbital_parity_all_modes(cpu_mesh_2x2, monkeypatch, real_gamma, nspinor):
    """Wall #1 F4 ``remat_orbital=True`` matches ``remat_orbital=False`` across all ``proj_mode`` and ``table_mode``
    combinations (including ``btm.table_value_and_slope`` for ``ch65``/``ch42`` and ``with_de=True`` for streams)."""
    pb = closure_problem(cpu_mesh_2x2, nspinor=nspinor, real_gamma=real_gamma, seed=43)
    mesh = pb.mesh

    def _table_for(mode: str) -> tuple:
        if mode == "full80":
            return put(mesh, pb.table), {}
        few = mode.endswith("42")
        if mode.startswith("stream_"):
            waves = btf.compress_pull_table_g_program(mesh, pb.g_grid, few)(pb.table_g, pb.g_tables)
            return 0.05 * waves, dict(g_grid=pb.g_grid, g_tables=pb.g_tables, ch_chunk=4)
        on_grid = btf.expand_table_g_value_to_rbox_program(mesh, pb.g_grid, few)(pb.table_g, pb.g_tables)
        return 0.05 * on_grid, {}

    # 1. sharded_hoisted across all 5 table modes (full80, ch65, ch42, stream_ch65, stream_ch42).
    modes = ("full80", "ch65", "ch42", "stream_ch65", "stream_ch42") if (not real_gamma and nspinor == 1) else (
        "full80", "ch42", "stream_ch65" if nspinor == 2 else "stream_ch42")
    hoisted_ref = {}
    for mode in modes:
        table, more = _table_for(mode)
        ref = table_slopes(pb, table, table_mode=mode, remat_orbital=False, **more)
        got = table_slopes(pb, table, table_mode=mode, remat_orbital=True, **more)
        assert_same(got, ref, 1e-12, f"hoisted {mode}")
        hoisted_ref[mode] = ref

    # 2. sharded_stream across full80, ch42 (table_value_and_slope), and stream mode.
    with monkeypatch.context() as mp:
        mp.setattr(bto, "_PROJ_HOIST_CAP_BYTES", 1)
        for mode in ("full80", "ch42", modes[-1]):
            table, more = _table_for(mode)
            ref = table_slopes(pb, table, table_mode=mode, remat_orbital=False, **more)
            got = table_slopes(pb, table, table_mode=mode, remat_orbital=True, **more)
            assert_same(got, ref, 1e-12, f"stream {mode}")
            assert_same(got, hoisted_ref[mode], 1e-12, f"stream_vs_hoisted {mode}")

    # 3. replicated (ordered_psum beta_bar + beta_spec) and proj_mode='none' on full80 and ch42.
    rows, idx, k_dev, e_dev, w_dev, _ = operands(pb)
    proj_rep = btm.Projectors(
        put(mesh, pb.index), put(mesh, pb.position), put(mesh, pb.beta),
        put(mesh, pb.coupling), put(mesh, pb.cover), couplings_is_real=(nspinor == 1),
    )
    ham_rep = btm.Hamiltonian(put(mesh, pb.g_cart), put(mesh, pb.cart), put(mesh, pb.v), proj_rep)
    ham_none = btm.Hamiltonian(put(mesh, pb.g_cart), put(mesh, pb.cart), put(mesh, pb.v), None)
    live_s = (np.arange(pb.n_s) < pb.count[:, None])[:, None]

    def _unpack_direct(res):
        (op_d, sl_d), (vb_d, betab_d, val_d) = res
        bb = np.asarray(betab_d)
        return dict(
            value=float(np.asarray(val_d)), opened=np.asarray(op_d), slope=np.asarray(sl_d),
            v_bar=np.asarray(vb_d), beta_bar=np.where(live_s, bb[:pb.n_at], 0.0) if bb.ndim == 3 else bb,
        )

    for tag, ham_in in (("replicated", ham_rep), ("none", ham_none)):
        for mode in ("full80", "ch42"):
            table, more = _table_for(mode)
            ref = _unpack_direct(bte.closure_orbital_pull(
                mesh, rows, idx, k_dev, e_dev, w_dev, ham_in, table,
                **how(pb), table_mode=mode, remat_orbital=False, **more))
            got = _unpack_direct(bte.closure_orbital_pull(
                mesh, rows, idx, k_dev, e_dev, w_dev, ham_in, table,
                **how(pb), table_mode=mode, remat_orbital=True, **more))
            for nm in ("value", "opened", "slope", "v_bar", "beta_bar"):
                scale = max(1.0, float(np.max(np.abs(ref[nm]))))
                np.testing.assert_allclose(got[nm], ref[nm], rtol=1e-12, atol=1e-12 * scale, err_msg=f"{tag} {mode} {nm}")
            if tag == "replicated":
                assert_same(got, hoisted_ref[mode], 1e-12, f"replicated_vs_hoisted {mode}")


@pytest.mark.parametrize("nspinor", [1, 2])
def test_atom_matrices_program_with_envelope_and_kernel_none_fold(cpu_mesh_2x2, nspinor):
    """``atom_matrices_program(..., with_envelope=True)`` matches ``with_envelope=False`` to <1e-14;
    ``_finish_and_fold_pull`` skips atom folding when ``acc.kernel is None``; default stream cap is dynamic."""
    from tests._closure_tools import by_atom

    assert bte._TABLE_RBOX_STREAM_BYTES is None

    pb = closure_problem(cpu_mesh_2x2, nspinor=nspinor, seed=71)
    mesh = pb.mesh
    on_mesh, e_ref = operands(pb), put(mesh, np.float64(pb.e_ref))
    env_np = np.asarray(btm._envelope_weights(jnp.asarray(pb.b)), dtype=np.float64)
    local_np = pb.tilde * env_np[:, None, :]
    index, position, basis, local, b, c, half, env_f = (by_atom(mesh, x) for x in (
        pb.index, pb.position, pb.basis, local_np, pb.b, pb.c, pb.half, env_np,
    ))
    n_own = int(index.shape[0]) // int(mesh.size)
    first = put(mesh, np.int32(0))
    rho = bte.closure_on_atoms(
        mesh, *on_mesh, e_ref, first, n_own, (index, position, local), int(c.shape[2]), **how(pb),
    )
    const = put(mesh, pb.constant)
    ref = bte.atom_matrices_program(mesh, pb.n_r, n_own)(
        first, first, half, const, index, basis, b, c, local, rho,
    )
    got = bte.atom_matrices_program(mesh, pb.n_r, n_own, with_envelope=True)(
        first, first, half, const, index, basis, b, c, local, rho, env_f,
    )
    for g_a, r_a in zip(got, ref, strict=True):
        scale = max(1.0, float(np.max(np.abs(np.asarray(r_a)))))
        np.testing.assert_allclose(np.asarray(g_a), np.asarray(r_a), rtol=1e-14, atol=1e-14 * scale)

    # _finish_and_fold_pull with crystal.atoms != None and acc.kernel == None (acc_outside indicators path).
    if nspinor == 1:
        atoms_sh = btf.build_sharded_atoms(
            pb.index, pb.basis, pb.count, mesh, grid=pb.grid, n_atoms=pb.n_at,
        )
        crys_with_atoms = SimpleNamespace(
            g_grid=pb.g_grid, g_tables=pb.g_tables, atoms=atoms_sh, grid=pb.grid, long_waves=1.8,
        )
        crys_no_atoms = SimpleNamespace(
            g_grid=pb.g_grid, g_tables=pb.g_tables, atoms=None, grid=pb.grid, long_waves=1.8,
        )
        acc_no_ker = btf.empty_pull_for_crystal(mesh, crys_no_atoms)
        assert acc_no_ker.kernel is None
        tab, ker = bte._finish_and_fold_pull(acc_no_ker, crys_with_atoms, mesh)
        assert ker is None and np.isfinite(np.asarray(tab)).all()

