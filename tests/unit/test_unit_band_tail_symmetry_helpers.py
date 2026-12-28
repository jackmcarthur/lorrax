"""Unit tests for canonical band-tail symmetry tensor/Wyckoff, G-partner, and spill-tree helpers."""
from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from common import collectives, host_spill
from common.gvec_fft_box import (
    gvec_inversion_partner,
    has_nyquist_cells,
    negate_box_cells,
)
from gw import band_tail_moments as btm
from symmetry_maps import (
    SymMaps,
    SymmetrizedSpheres,
    WyckoffAtomOrbits,
    band_tail_orbital_rep,
    build_wyckoff_atom_orbits,
    can_symmetrize_band_tail_k,
    fft_grid_pullback_affine,
    fft_grid_pullback_perm,
    recover_atomic_space_group,
    symmetrize_band_tail_pull,
    symmetrize_band_tail_theta,
    symmetrize_scalar_fft_field,
    symmetrized_sphere_points,
)


# ---------------------------------------------------------------------------
# Synthetic crystal / SymMaps builders (Si diamond Fd-3m & hexagonal D_6h)
# ---------------------------------------------------------------------------

def _make_crystal_sym(
    avec: np.ndarray,
    atom_crys: np.ndarray,
    atom_z: np.ndarray,
    kgrid: tuple[int, int, int],
    *,
    shift: tuple[float, float, float] = (0.0, 0.0, 0.0),
    exact_r_cart: bool = True,
    trs_allowed: bool = True,
):
    """Build a real crystal space group and a SymMaps-compatible object (or genuine SymMaps)."""
    R, Rinv, tau_frac = recover_atomic_space_group(avec, atom_crys, atom_z)
    n_spatial = int(R.shape[0])
    tnp = (2.0 * np.pi) * tau_frac

    bvec = 2.0 * np.pi * np.linalg.inv(avec).T
    # Full uniform k-grid
    kg = np.asarray(kgrid, dtype=np.int32)
    sh = np.asarray(shift, dtype=np.float64)
    kx = (np.arange(kg[0], dtype=np.float64) + sh[0]) / float(kg[0])
    ky = (np.arange(kg[1], dtype=np.float64) + sh[1]) / float(kg[1])
    kz = (np.arange(kg[2], dtype=np.float64) + sh[2]) / float(kg[2])
    gx, gy, gz = np.meshgrid(kx, ky, kz, indexing="ij")
    full_kpts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    sym_mats_k_sp = np.transpose(R, (0, 2, 1)).astype(np.int32)
    sym_mats_k = np.concatenate([sym_mats_k_sp, -sym_mats_k_sp], axis=0)

    # Pick one representative per orbit so the mock WFN can construct a real SymMaps too.
    if not exact_r_cart:
        # Build a genuine SymMaps via a minimal WFN-shaped namespace.
        # Compute irreducible k-points under spatial + TRS (if trs_allowed).
        ops = sym_mats_k if trs_allowed else sym_mats_k_sp
        seen = np.zeros(full_kpts.shape[0], dtype=bool)
        ibz_rows = []
        for idx in range(full_kpts.shape[0]):
            if seen[idx]:
                continue
            ibz_rows.append(idx)
            imgs = np.mod(full_kpts[idx] @ np.transpose(ops, (0, 2, 1)), 1.0)
            for img in imgs:
                d = full_kpts - img[None, :]
                d -= np.rint(d)
                hits = np.flatnonzero(np.max(np.abs(d), axis=1) < 1.0e-6)
                seen[hits] = True
        kpts_ibz = full_kpts[ibz_rows]
        wfn = SimpleNamespace(
            trs_holds=bool(trs_allowed),
            ntran=n_spatial,
            nspinor=1,
            sym_matrices=R.astype(np.int32),
            translations=tnp,
            avec=avec,
            bvec=bvec,
            kgrid=kg,
            shift=sh,
            nkpts=int(kpts_ibz.shape[0]),
            kpoints=kpts_ibz,
            atom_crys=atom_crys,
            atom_types=atom_z,
        )
        sym = SymMaps(wfn)
        return sym, wfn, bvec

    A_T = avec.T
    A_T_inv = np.linalg.inv(A_T)
    R_sp = np.einsum("ij,njk,kl->nil", A_T, R.astype(np.float64), A_T_inv)
    R_cart = np.concatenate([R_sp, -R_sp], axis=0)

    def _cartesian_action(rows, *, axial, time_odd):
        raw = np.asarray(rows, dtype=np.int32)
        sp = raw % n_spatial
        anti = raw >= n_spatial
        fwd = np.swapaxes(R_cart[:n_spatial], -1, -2)[sp]
        if axial:
            fwd = np.linalg.det(fwd)[..., None, None] * fwd
        if time_odd:
            fwd = np.where(anti[..., None, None], -fwd, fwd)
        return fwd

    wfn = SimpleNamespace(
        trs_holds=bool(trs_allowed),
        ntran=n_spatial,
        nspinor=1,
        sym_matrices=R.astype(np.int32),
        translations=tnp,
        avec=avec,
        bvec=bvec,
        kgrid=kg,
        shift=sh,
        atom_crys=atom_crys,
        atom_types=atom_z,
    )

    sym = SimpleNamespace(
        trs_allowed=bool(trs_allowed),
        parent_k_domain="ibz",
        sym_matrices=R.astype(np.int32),
        translations=tnp,
        sym_mats_k=sym_mats_k,
        R_cart=R_cart,
        unfolded_kpts=full_kpts,
        _q_map_grid=kg,
        cartesian_action=_cartesian_action,
        validate_atomic_symmetries=lambda w, tol=1e-6: SymMaps.validate_atomic_symmetries(
            SimpleNamespace(
                _wrap_to_bz=SymMaps._wrap_to_bz,
                _periodic_delta=SymMaps._periodic_delta,
            ),
            w,
            tol=tol,
        ),
    )
    return sym, wfn, bvec


def _si_diamond_geometry():
    """Primitive FCC Si diamond (Fd-3m, 48 spatial ops with (1/4,1/4,1/4) glides/screws)."""
    a = 10.26
    avec = 0.5 * a * np.array(
        [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    atom_crys = np.array(
        [[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]],
        dtype=np.float64,
    )
    atom_z = np.array([14, 14], dtype=np.int32)
    return avec, atom_crys, atom_z


def _hex_d6h_geometry():
    """Hexagonal D_6h 2-atom honeycomb cell (24 spatial ops with 60/120 deg rotations)."""
    a, c = 4.65, 12.0
    avec = np.array(
        [
            [a, 0.0, 0.0],
            [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0],
            [0.0, 0.0, c],
        ],
        dtype=np.float64,
    )
    atom_crys = np.array(
        [[1.0 / 3.0, 2.0 / 3.0, 0.0], [2.0 / 3.0, 1.0 / 3.0, 0.0]],
        dtype=np.float64,
    )
    atom_z = np.array([6, 6], dtype=np.int32)
    return avec, atom_crys, atom_z


def _hex_two_species_geometry():
    """2-species hexagonal cell (D_3h, 12 spatial ops) with 2 distinct Wyckoff orbits (2 + 2 atoms)."""
    a, c = 5.9, 14.0
    avec = np.array(
        [
            [a, 0.0, 0.0],
            [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0],
            [0.0, 0.0, c],
        ],
        dtype=np.float64,
    )
    # Species 42 at z=0.5 (1/3, 2/3) & (2/3, 1/3) under C_6v/D_6h; make a 4-atom 2-orbit cell:
    # Orbit 0 (species 42): (0, 0, 0) and (0, 0, 1/2) -> wait, under inversion/mirror at z=0.25:
    # Use 2 atoms of species 42 at (0, 0, 1/4) and (0, 0, 3/4) (orbit size 2 under D_6h)
    # and 2 atoms of species 16 at (1/3, 2/3, 0) and (2/3, 1/3, 0) (orbit size 2 under D_6h)!
    atom_crys = np.array(
        [
            [0.0, 0.0, 0.25],
            [1.0 / 3.0, 2.0 / 3.0, 0.0],
            [0.0, 0.0, 0.75],
            [2.0 / 3.0, 1.0 / 3.0, 0.0],
        ],
        dtype=np.float64,
    )
    atom_z = np.array([42, 16, 42, 16], dtype=np.int32)
    return avec, atom_crys, atom_z


def _symmetrized_v_loc(sym, fft_grid: tuple[int, int, int], seed: int) -> np.ndarray:
    """Build a nontrivial real scalar potential strictly invariant under all spatial ops."""
    rng = np.random.default_rng(seed)
    n_spatial = int(sym.sym_matrices.shape[0])
    raw = rng.standard_normal(int(np.prod(fft_grid)))
    perm = fft_grid_pullback_perm(sym.sym_matrices, sym.translations[:n_spatial], fft_grid)
    inv = np.mean(raw[perm], axis=0)
    return inv.reshape(fft_grid)


def _symmetric_projectors(orbits: WyckoffAtomOrbits, atom_crys, avec, radii, fft_grid):
    """Build crystal-invariant s-like nonlocal projectors so all 16 ORBITAL_FUNCTIONS are active."""
    spheres = symmetrized_sphere_points(orbits, atom_crys, avec, radii, fft_grid)
    n_at, n_s = spheres.index.shape
    beta = np.zeros((n_at, 1, n_s), dtype=np.float64)
    for a in range(n_at):
        c = int(spheres.counts[a])
        disp = (spheres.position[a, :c] - atom_crys[a][None, :]) @ avec
        r2 = np.sum(disp * disp, axis=1)
        sigma = 0.4 * float(radii[a])
        val = np.exp(-r2 / (2.0 * sigma * sigma))
        beta[a, 0, :c] = val / max(float(np.linalg.norm(val)), 1.0e-12)
    coupling = np.zeros((n_at, 1, 1, 1, 1), dtype=np.complex128)
    for a in range(n_at):
        coupling[a, 0, 0, 0, 0] = 0.75 + 0.1 * float(orbits.rep_of_atom[a])
    n_r = int(np.prod(fft_grid))
    cover = btm.cover_table(spheres.index, spheres.counts, n_r)
    return btm.Projectors(
        jnp.asarray(spheres.index),
        jnp.asarray(spheres.position),
        jnp.asarray(beta),
        jnp.asarray(coupling),
        jnp.asarray(cover),
        couplings_is_real=True,
    )


def _full_bz_theta_from_single_k(sym, bvec, fft_grid, ham, k0, g_sphere, coeff0, eps0, weights0):
    """Compute exact full-BZ orbital theta by explicitly rotating plane waves under every spatial op."""
    nx, ny, nz = fft_grid
    n_r = nx * ny * nz
    n_spatial = int(sym.sym_matrices.shape[0])
    tnp = np.asarray(sym.translations[:n_spatial], dtype=np.float64)
    theta_acc = jnp.zeros((weights0.shape[0], btm.N_LEFT, btm.N_ORB, n_r), dtype=jnp.float64)
    spill_acc = jnp.zeros((weights0.shape[0],), dtype=jnp.float64)
    grid_arr = np.asarray(fft_grid, dtype=np.int64)
    for s in range(n_spatial):
        S_k = np.asarray(sym.sym_mats_k[s], dtype=np.int64)
        k_rot_raw = S_k @ k0
        # Keep k_s wrapped in [0, 1) and fold integer umklapp into G_s so k_s + G_s == S_k (k0 + G0).
        k_umk = np.floor(k_rot_raw + 1.0e-12).astype(np.int64)
        k_s = k_rot_raw - k_umk
        g_s = (g_sphere @ S_k.T) + k_umk[None, :]
        wrapped = g_s % grid_arr[None, :]
        box_idx = ((wrapped[:, 0] * ny + wrapped[:, 1]) * nz + wrapped[:, 2]).astype(np.int32)
        # Non-symmorphic phase: exp(-i (S_k (k0 + G0)) . tnp[s])
        # (matches psi_{g_s k}(r) = psi_k(O_s^T (r - tau_s))).
        kg_rot = (k0[None, :] + g_sphere) @ S_k.T
        phase = np.exp(-1j * (kg_rot @ tnp[s]))
        c_s = coeff0 * phase[None, None, :]
        funcs = btm.orbital_functions(
            jnp.asarray(c_s),
            jnp.asarray(box_idx),
            jnp.asarray(k_s, dtype=jnp.float64),
            jnp.asarray(eps0, dtype=jnp.float64),
            ham,
        )
        theta_acc, spill_acc = btm.add_tables(
            theta_acc, spill_acc, funcs, jnp.asarray(weights0, dtype=jnp.float64)
        )
    return np.asarray(theta_acc) / float(n_spatial)


# ---------------------------------------------------------------------------
# 1. Canonical 16-component representation band_tail_orbital_rep(O_s)
# ---------------------------------------------------------------------------

def test_band_tail_orbital_rep_homomorphism_and_non_orthogonality():
    avec_hex, atoms_hex, z_hex = _hex_d6h_geometry()
    sym_hex, _, _ = _make_crystal_sym(avec_hex, atoms_hex, z_hex, (4, 4, 2), exact_r_cart=True)
    n_sp = int(sym_hex.sym_matrices.shape[0])
    assert n_sp == 24

    O_all = sym_hex.cartesian_action(np.arange(n_sp, dtype=np.int32), axial=False, time_odd=False)
    M_all = band_tail_orbital_rep(O_all)
    assert M_all.shape == (n_sp, 16, 16)
    assert M_all.dtype == np.float64

    # Single (3, 3) input matches batched output
    np.testing.assert_allclose(band_tail_orbital_rep(O_all[0]), M_all[0], atol=0.0, rtol=0.0)
    np.testing.assert_allclose(band_tail_orbital_rep(np.eye(3)), np.eye(16), atol=1e-15)

    # Metric identity D2(O)^T W D2(O) = W with W = diag(1, 2, 2, 1, 2, 1)
    W = np.diag([1.0, 2.0, 2.0, 1.0, 2.0, 1.0])
    max_orth_defect = 0.0
    for s in range(n_sp):
        D2 = M_all[s, 9:15, 9:15]
        np.testing.assert_allclose(D2.T @ W @ D2, W, atol=1e-14)
        np.testing.assert_allclose(
            M_all[s] @ band_tail_orbital_rep(O_all[s].T),
            np.eye(16),
            atol=1e-14,
        )
        max_orth_defect = max(max_orth_defect, float(np.max(np.abs(D2.T @ D2 - np.eye(6)))))
    # Hexagonal 60/120-deg rotations make D2(O) strictly non-orthogonal by O(1)
    assert max_orth_defect > 0.25

    # Group homomorphism M(O_a @ O_b) == M(O_a) @ M(O_b)
    for a in range(0, n_sp, 3):
        for b in range(0, n_sp, 3):
            np.testing.assert_allclose(
                band_tail_orbital_rep(O_all[a] @ O_all[b]),
                M_all[a] @ M_all[b],
                atol=1e-14,
            )


# ---------------------------------------------------------------------------
# 2. Primal & dual symmetrizers: nonsymmorphic Si diamond (Fd-3m, 48 ops)
# ---------------------------------------------------------------------------

def test_symmetrize_band_tail_theta_and_pull_si_diamond_nonsymmorphic():
    avec, atom_crys, atom_z = _si_diamond_geometry()
    fft_grid = (8, 8, 8)
    sym, _, bvec = _make_crystal_sym(avec, atom_crys, atom_z, (4, 4, 4), exact_r_cart=True)
    n_spatial = int(sym.sym_matrices.shape[0])
    assert n_spatial == 48
    # Confirm nonsymmorphic fractional translations are genuinely present.
    tau_frac = sym.translations[:n_spatial] / (2.0 * np.pi)
    assert float(np.max(np.abs(tau_frac))) > 0.2

    orbits = build_wyckoff_atom_orbits(sym, atom_crys, atom_z, fft_grid)
    v_loc = _symmetrized_v_loc(sym, fft_grid, seed=101)
    ham_local = btm.Hamiltonian(
        btm.box_momenta_device(fft_grid, bvec),
        jnp.asarray(bvec, dtype=jnp.float64),
        jnp.asarray(v_loc, dtype=jnp.float64),
        None,
    )

    # Small G-sphere strictly inside (-4, 4)^3 (no Nyquist aliasing)
    g_pts = np.array(
        [[gx, gy, gz] for gx in (-1, 0, 1) for gy in (-1, 0, 1) for gz in (-1, 0, 1)],
        dtype=np.int64,
    )
    rng = np.random.default_rng(7)
    nb = 2
    coeff0 = rng.standard_normal((nb, 1, len(g_pts))) + 1j * rng.standard_normal((nb, 1, len(g_pts)))
    coeff0 /= np.linalg.norm(coeff0, axis=-1, keepdims=True)
    k0 = np.array([0.125, 0.25, 0.375], dtype=np.float64)
    eps0 = np.array([-0.25, 0.15], dtype=np.float64)
    weights0 = np.array([[1.0, 0.7], [0.4, 1.3]], dtype=np.float64)

    nx, ny, nz = fft_grid
    n_r = nx * ny * nz
    w0 = g_pts % np.asarray(fft_grid, dtype=np.int64)[None, :]
    idx0 = ((w0[:, 0] * ny + w0[:, 1]) * nz + w0[:, 2]).astype(np.int32)
    funcs0 = btm.orbital_functions(
        jnp.asarray(coeff0),
        jnp.asarray(idx0),
        jnp.asarray(k0, dtype=jnp.float64),
        jnp.asarray(eps0, dtype=jnp.float64),
        ham_local,
    )
    theta_star, _ = btm.add_tables(
        jnp.zeros((2, btm.N_LEFT, btm.N_ORB, n_r), dtype=jnp.float64),
        jnp.zeros((2,), dtype=jnp.float64),
        funcs0,
        jnp.asarray(weights0, dtype=jnp.float64),
    )
    theta_star_np = np.asarray(theta_star)

    theta_ref = _full_bz_theta_from_single_k(
        sym, bvec, fft_grid, ham_local, k0, g_pts, coeff0, eps0, weights0,
    )
    # Host NumPy primal symmetrizer (< 1e-13 vs explicit 48-op full-BZ sum)
    theta_sym_np = symmetrize_band_tail_theta(theta_star_np, sym, fft_grid)
    assert isinstance(theta_sym_np, np.ndarray)
    rel_err = float(np.max(np.abs(theta_sym_np - theta_ref)) / np.max(np.abs(theta_ref)))
    assert rel_err < 1.0e-13, f"Si diamond primal full-BZ mismatch: rel_err={rel_err:.3e}"

    # Also exercise all 16 columns (including nonlocal p and h*p) using symmetric projectors:
    # verify col 1 (p = -V_NL psi) matches to < 1e-13 on the nonsymmorphic 48-op grid!
    projs = _symmetric_projectors(orbits, atom_crys, avec, np.array([1.8, 1.8]), fft_grid)
    ham_nl = btm.Hamiltonian(
        btm.box_momenta_device(fft_grid, bvec),
        jnp.asarray(bvec, dtype=jnp.float64),
        jnp.asarray(v_loc, dtype=jnp.float64),
        projs,
    )
    funcs_nl = btm.orbital_functions(
        jnp.asarray(coeff0),
        jnp.asarray(idx0),
        jnp.asarray(k0, dtype=jnp.float64),
        jnp.asarray(eps0, dtype=jnp.float64),
        ham_nl,
    )
    theta_nl_star, _ = btm.add_tables(
        jnp.zeros((2, btm.N_LEFT, btm.N_ORB, n_r), dtype=jnp.float64),
        jnp.zeros((2,), dtype=jnp.float64),
        funcs_nl,
        jnp.asarray(weights0, dtype=jnp.float64),
    )
    theta_nl_star_np = np.asarray(theta_nl_star)
    assert float(np.min(np.max(np.abs(theta_nl_star_np), axis=(0, 1, 3)))) > 1.0e-4
    theta_nl_ref = _full_bz_theta_from_single_k(
        sym, bvec, fft_grid, ham_nl, k0, g_pts, coeff0, eps0, weights0,
    )
    theta_nl_sym = symmetrize_band_tail_theta(theta_nl_star_np, sym, fft_grid)
    non_nyq_cols = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13, 14, 15]
    rel_nl_err = float(
        np.max(np.abs(theta_nl_sym[:, :, non_nyq_cols, :] - theta_nl_ref[:, :, non_nyq_cols, :]))
        / np.max(np.abs(theta_nl_ref[:, :, non_nyq_cols, :]))
    )
    assert rel_nl_err < 1.0e-13, f"Si diamond nonlocal p/non-Nyquist mismatch: {rel_nl_err:.3e}"

    # Device JAX primal symmetrizer on a 4-device NamedSharding mesh
    devs = jax.devices()
    if len(devs) >= 4:
        mesh = Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))
    else:
        mesh = Mesh(np.asarray(devs[:1]).reshape(1, 1), ("x", "y"))
    sh_rep = NamedSharding(mesh, P())
    theta_dev = jax.device_put(theta_star_np, sh_rep)
    theta_sym_dev = symmetrize_band_tail_theta(theta_dev, sym, fft_grid)
    assert isinstance(theta_sym_dev, jax.Array)
    assert theta_sym_dev.sharding == sh_rep
    np.testing.assert_allclose(np.asarray(theta_sym_dev), theta_ref, rtol=1e-13, atol=1e-13)

    # Also test leading-axis sharded NamedSharding P("x", None, None, None) when P >= 4
    if mesh.shape["x"] == 2:
        sh_lead = NamedSharding(mesh, P("x", None, None, None))
        theta_lead = jax.device_put(theta_star_np, sh_lead)
        theta_lead_sym = symmetrize_band_tail_theta(theta_lead, sym, fft_grid)
        assert theta_lead_sym.sharding == sh_lead
        np.testing.assert_allclose(np.asarray(theta_lead_sym), theta_ref, rtol=1e-13, atol=1e-13)

    # Exact primal-dual adjoint identity on Si diamond: <S_pull(P), T> == <P, S_theta(T)>
    P_rand = rng.standard_normal((2, 5, 16, n_r))
    T_rand = rng.standard_normal((2, 5, 16, n_r))
    lhs_np = float(np.sum(symmetrize_band_tail_pull(P_rand, sym, fft_grid) * T_rand))
    rhs_np = float(np.sum(P_rand * symmetrize_band_tail_theta(T_rand, sym, fft_grid)))
    scale = float(np.linalg.norm(P_rand) * np.linalg.norm(T_rand))
    assert abs(lhs_np - rhs_np) / scale < 1.0e-14

    P_dev = jax.device_put(P_rand, sh_rep)
    pull_sym_dev = symmetrize_band_tail_pull(P_dev, sym, fft_grid)
    assert isinstance(pull_sym_dev, jax.Array)
    assert pull_sym_dev.sharding == sh_rep
    lhs_dev = float(np.sum(np.asarray(pull_sym_dev) * T_rand))
    assert abs(lhs_dev - rhs_np) / scale < 1.0e-14


# ---------------------------------------------------------------------------
# 3. Hexagonal D_6h: primal full-BZ, exact dual adjoint, and naive-dual failure
# ---------------------------------------------------------------------------

def test_symmetrize_band_tail_hexagonal_d6h_primal_and_nonorthogonal_dual():
    avec, atom_crys, atom_z = _hex_d6h_geometry()
    # Odd hexagonal grid (9, 9, 5) has zero Nyquist planes, so even localized nonlocal
    # projectors give < 1e-13 full-BZ equivalence across ALL 16 ORBITAL_FUNCTIONS!
    fft_grid = (9, 9, 5)
    sym_exact, _, bvec = _make_crystal_sym(avec, atom_crys, atom_z, (3, 3, 2), exact_r_cart=True)
    sym_real, _, _ = _make_crystal_sym(avec, atom_crys, atom_z, (3, 3, 2), exact_r_cart=False)
    n_spatial = int(sym_exact.sym_matrices.shape[0])
    assert n_spatial == 24

    orbits = build_wyckoff_atom_orbits(sym_exact, atom_crys, atom_z, fft_grid)
    v_loc = _symmetrized_v_loc(sym_exact, fft_grid, seed=202)
    ham_local = btm.Hamiltonian(
        btm.box_momenta_device(fft_grid, bvec),
        jnp.asarray(bvec, dtype=jnp.float64),
        jnp.asarray(v_loc, dtype=jnp.float64),
        None,
    )

    # G-sphere closed under all 24 D_6h hex operations and strictly inside (9, 9, 5)
    g_pts = np.array(
        [[gx, gy, gz] for gx in range(-2, 3) for gy in range(-2, 3) for gz in (-1, 0, 1)
         if abs(gx + gy) <= 2 and gx * gx + gy * gy + gx * gy <= 3],
        dtype=np.int64,
    )
    # Verify g_pts is closed under every hex spatial sym_mats_k
    g_set = {tuple(row.tolist()) for row in g_pts}
    for s in range(n_spatial):
        rot_g = g_pts @ sym_exact.sym_mats_k[s].T
        assert all(tuple(row.tolist()) in g_set for row in rot_g)

    rng = np.random.default_rng(19)
    coeff0 = rng.standard_normal((2, 1, len(g_pts))) + 1j * rng.standard_normal((2, 1, len(g_pts)))
    coeff0 /= np.linalg.norm(coeff0, axis=-1, keepdims=True)
    k0 = np.array([1.0 / 6.0, 1.0 / 3.0, 0.25], dtype=np.float64)
    eps0 = np.array([-0.1, 0.3], dtype=np.float64)
    weights0 = np.array([[1.2, 0.8]], dtype=np.float64)

    nx, ny, nz = fft_grid
    n_r = nx * ny * nz
    w0 = g_pts % np.asarray(fft_grid, dtype=np.int64)[None, :]
    idx0 = ((w0[:, 0] * ny + w0[:, 1]) * nz + w0[:, 2]).astype(np.int32)
    funcs0 = btm.orbital_functions(
        jnp.asarray(coeff0),
        jnp.asarray(idx0),
        jnp.asarray(k0, dtype=jnp.float64),
        jnp.asarray(eps0, dtype=jnp.float64),
        ham_local,
    )
    theta_star, _ = btm.add_tables(
        jnp.zeros((1, btm.N_LEFT, btm.N_ORB, n_r), dtype=jnp.float64),
        jnp.zeros((1,), dtype=jnp.float64),
        funcs0,
        jnp.asarray(weights0, dtype=jnp.float64),
    )
    theta_star_np = np.asarray(theta_star)
    theta_ref = _full_bz_theta_from_single_k(
        sym_exact, bvec, fft_grid, ham_local, k0, g_pts, coeff0, eps0, weights0,
    )

    # Primal full-BZ equivalence with exact float64 R_cart (< 1e-13)
    theta_sym = symmetrize_band_tail_theta(theta_star_np, sym_exact, fft_grid)
    rel_err = float(np.max(np.abs(theta_sym - theta_ref)) / np.max(np.abs(theta_ref)))
    assert rel_err < 1.0e-13, f"Hex D_6h primal full-BZ mismatch: rel_err={rel_err:.3e}"

    # Also verify nonlocal p (col 1) on symmetric hex projectors matches to < 1e-13
    projs = _symmetric_projectors(orbits, atom_crys, avec, np.array([1.2, 1.2]), fft_grid)
    ham_nl = btm.Hamiltonian(
        btm.box_momenta_device(fft_grid, bvec),
        jnp.asarray(bvec, dtype=jnp.float64),
        jnp.asarray(v_loc, dtype=jnp.float64),
        projs,
    )
    funcs_nl = btm.orbital_functions(
        jnp.asarray(coeff0),
        jnp.asarray(idx0),
        jnp.asarray(k0, dtype=jnp.float64),
        jnp.asarray(eps0, dtype=jnp.float64),
        ham_nl,
    )
    theta_nl_star, _ = btm.add_tables(
        jnp.zeros((1, btm.N_LEFT, btm.N_ORB, n_r), dtype=jnp.float64),
        jnp.zeros((1,), dtype=jnp.float64),
        funcs_nl,
        jnp.asarray(weights0, dtype=jnp.float64),
    )
    theta_nl_ref = _full_bz_theta_from_single_k(
        sym_exact, bvec, fft_grid, ham_nl, k0, g_pts, coeff0, eps0, weights0,
    )
    theta_nl_sym = symmetrize_band_tail_theta(np.asarray(theta_nl_star), sym_exact, fft_grid)
    non_corner_cols = [0, 1, 2, 3, 4, 9, 10, 11, 12, 13, 14, 15]
    rel_nl = float(
        np.max(np.abs(theta_nl_sym[:, :, non_corner_cols, :] - theta_nl_ref[:, :, non_corner_cols, :]))
        / np.max(np.abs(theta_nl_ref[:, :, non_corner_cols, :]))
    )
    assert rel_nl < 1.0e-13, f"Hex D_6h nonlocal p/non-corner mismatch: {rel_nl:.3e}"

    # Primal full-BZ equivalence with genuine SymMaps (R_CART_DECIMALS=10)
    theta_sym_real = symmetrize_band_tail_theta(theta_star_np, sym_real, fft_grid)
    rel_err_real = float(np.max(np.abs(theta_sym_real - theta_ref)) / np.max(np.abs(theta_ref)))
    assert rel_err_real < 1.0e-9

    # Exact primal-dual adjoint identity (< 1e-14) on BOTH exact & genuine SymMaps, host & device
    P_rand = rng.standard_normal((5, 16, n_r))
    T_rand = rng.standard_normal((5, 16, n_r))
    scale = float(np.linalg.norm(P_rand) * np.linalg.norm(T_rand))

    for sym_obj in (sym_exact, sym_real):
        lhs = float(np.sum(symmetrize_band_tail_pull(P_rand, sym_obj, fft_grid) * T_rand))
        rhs = float(np.sum(P_rand * symmetrize_band_tail_theta(T_rand, sym_obj, fft_grid)))
        assert abs(lhs - rhs) / scale < 1.0e-14

        lhs_j = float(jnp.sum(
            symmetrize_band_tail_pull(jnp.asarray(P_rand), sym_obj, fft_grid) * jnp.asarray(T_rand)
        ))
        rhs_j = float(jnp.sum(
            jnp.asarray(P_rand) * symmetrize_band_tail_theta(jnp.asarray(T_rand), sym_obj, fft_grid)
        ))
        assert abs(lhs_j - rhs_j) / scale < 1.0e-14

    # Confirm exact formula match: (1/n_s) sum_t M_L(O_t) @ P(p_t(r)) @ M(O_t.T)
    perm_pull = fft_grid_pullback_perm(
        sym_exact.sym_matrices, sym_exact.translations[:n_spatial], fft_grid,
    )
    O_t = sym_exact.cartesian_action(np.arange(n_spatial, dtype=np.int32), axial=False, time_odd=False)
    M_t = band_tail_orbital_rep(O_t)
    M_t_T = band_tail_orbital_rep(np.swapaxes(O_t, -1, -2))
    pull_explicit = np.zeros_like(P_rand)
    pull_naive = np.zeros_like(P_rand)
    for t in range(n_spatial):
        p_g = P_rand[..., perm_pull[t]]
        ML_t = M_t[t, :5, :5]
        # Exact dual: untransposed M(O_t.T) on right
        pull_explicit += np.einsum("ik,klr,lj->ijr", ML_t, p_g, M_t_T[t])
        # Naive WRONG dual: M(O_t).T on right
        pull_naive += np.einsum("ik,klr,jl->ijr", ML_t, p_g, M_t[t])
    pull_explicit /= float(n_spatial)
    pull_naive /= float(n_spatial)

    np.testing.assert_allclose(
        symmetrize_band_tail_pull(P_rand, sym_exact, fft_grid),
        pull_explicit,
        rtol=1e-13,
        atol=1e-13,
    )
    # Negative control: naive M(O_t).T fails adjointness by O(1) on hexagonal D_6h!
    naive_diff = pull_naive - pull_explicit
    naive_rel_tensor = float(np.linalg.norm(naive_diff) / np.linalg.norm(pull_explicit))
    assert naive_rel_tensor > 0.1, (
        f"Expected naive M(O_t).T dual tensor to differ by O(1), got {naive_rel_tensor:.3e}"
    )
    rhs_probe = float(np.sum(P_rand * symmetrize_band_tail_theta(naive_diff, sym_exact, fft_grid)))
    lhs_probe_naive = float(np.sum(pull_naive * naive_diff))
    probe_scale = float(np.linalg.norm(P_rand) * np.linalg.norm(naive_diff))
    naive_adjoint_err = abs(lhs_probe_naive - rhs_probe) / probe_scale
    assert naive_adjoint_err > 1.0e-2, (
        f"Expected naive M(O_t).T dual adjoint error to be O(1), got {naive_adjoint_err:.3e}"
    )

    # Idempotence on exact group
    T_s1 = symmetrize_band_tail_theta(T_rand, sym_exact, fft_grid)
    T_s2 = symmetrize_band_tail_theta(T_s1, sym_exact, fft_grid)
    np.testing.assert_allclose(T_s2, T_s1, rtol=1e-13, atol=1e-13)
    P_s1 = symmetrize_band_tail_pull(P_rand, sym_exact, fft_grid)
    P_s2 = symmetrize_band_tail_pull(P_s1, sym_exact, fft_grid)
    np.testing.assert_allclose(P_s2, P_s1, rtol=1e-13, atol=1e-13)


def test_symmetrize_band_tail_trivial_identity_short_circuit():
    sym_id = SimpleNamespace(
        sym_matrices=np.eye(3, dtype=np.int32)[None],
        translations=np.zeros((1, 3), dtype=np.float64),
    )
    arr = np.arange(5 * 16 * 8, dtype=np.float64).reshape(5, 16, 8)
    out_t = symmetrize_band_tail_theta(arr, sym_id, (2, 2, 2))
    out_p = symmetrize_band_tail_pull(arr, sym_id, (2, 2, 2))
    assert out_t is arr
    assert out_p is arr


# ---------------------------------------------------------------------------
# 4. Readiness gate: can_symmetrize_band_tail_k
# ---------------------------------------------------------------------------

def test_can_symmetrize_band_tail_k_positive_and_negative_gates():
    avec_si, atoms_si, z_si = _si_diamond_geometry()
    sym_si, wfn_si, _ = _make_crystal_sym(avec_si, atoms_si, z_si, (4, 4, 4), exact_r_cart=False)

    ok, reason = can_symmetrize_band_tail_k(sym_si, (8, 8, 8), wfn=wfn_si)
    assert ok and reason == ""

    # Half-shifted Monkhorst-Pack (0.5, 0.5, 0.5) on SIMPLE CUBIC 4x4x4 is closed under O_h and -I
    avec_sc = 5.0 * np.eye(3, dtype=np.float64)
    sym_sc, wfn_sc, _ = _make_crystal_sym(
        avec_sc, np.array([[0.0, 0.0, 0.0]]), np.array([14], dtype=np.int32),
        (4, 4, 4), shift=(0.5, 0.5, 0.5), exact_r_cart=True,
    )
    ok_mp, reason_mp = can_symmetrize_band_tail_k(sym_sc, (8, 8, 8), wfn=wfn_sc)
    assert ok_mp and reason_mp == ""

    # On primitive FCC, shift=(0.5, 0.5, 0.5) is NOT O_h-closed (breaks C_2/C_4)!
    sym_fcc_mp, wfn_fcc_mp, _ = _make_crystal_sym(
        avec_si, atoms_si, z_si, (4, 4, 4), shift=(0.5, 0.5, 0.5), exact_r_cart=True,
    )
    ok_fcc_mp, reason_fcc_mp = can_symmetrize_band_tail_k(sym_fcc_mp, (8, 8, 8), wfn=wfn_fcc_mp)
    assert not ok_fcc_mp and "not closed" in reason_fcc_mp

    # Negative 1: sym is None
    ok, reason = can_symmetrize_band_tail_k(None, (8, 8, 8))
    assert not ok and "None" in reason

    # Negative 2: n_spatial <= 1 / trivial_view (parent_k_domain == "full_bz")
    triv = sym_si.trivial_view()
    ok, reason = can_symmetrize_band_tail_k(triv, (8, 8, 8))
    assert not ok and "full_bz" in reason

    sym_1op = SimpleNamespace(
        parent_k_domain="ibz",
        sym_matrices=np.eye(3, dtype=np.int32)[None],
        translations=np.zeros((1, 3), dtype=np.float64),
        sym_mats_k=np.concatenate([np.eye(3, dtype=np.int32)[None], -np.eye(3, dtype=np.int32)[None]], axis=0),
        unfolded_kpts=sym_si.unfolded_kpts,
    )
    ok, reason = can_symmetrize_band_tail_k(sym_1op, (8, 8, 8))
    assert not ok and "n_spatial" in reason

    # Negative 3: shifted non-G-closed k-grid (shift=(0.5, 0, 0) on cubic O_h)
    sym_bad_shift, _, _ = _make_crystal_sym(
        avec_si, atoms_si, z_si, (4, 4, 4), shift=(0.5, 0.0, 0.0), exact_r_cart=True,
    )
    ok, reason = can_symmetrize_band_tail_k(sym_bad_shift, (8, 8, 8))
    assert not ok and "not closed" in reason

    # Negative 4: shifted grid closed under C_3 but NOT under -I with trs_allowed=True
    sym_bad_trs_shift, _, _ = _make_crystal_sym(
        avec_si, atoms_si, z_si, (4, 4, 4), shift=(0.25, 0.25, 0.25), exact_r_cart=True, trs_allowed=True,
    )
    ok, reason = can_symmetrize_band_tail_k(sym_bad_trs_shift, (8, 8, 8))
    assert not ok and "not closed" in reason

    # Negative 5: anisotropic k-grid (4, 4, 2) on cubic O_h
    sym_aniso_k, _, _ = _make_crystal_sym(avec_si, atoms_si, z_si, (4, 4, 2), exact_r_cart=True)
    ok, reason = can_symmetrize_band_tail_k(sym_aniso_k, (8, 8, 8))
    assert not ok and "not closed" in reason

    # Negative 6: incommensurate FFT grid (tau = 1/4 on grid 6 -> 1.5 grid steps)
    ok, reason = can_symmetrize_band_tail_k(sym_si, (6, 6, 6))
    assert not ok and "commensurate" in reason

    # Negative 7: anisotropic FFT grid (8, 8, 4) breaks cubic rotation grid-preservation
    ok, reason = can_symmetrize_band_tail_k(sym_si, (8, 8, 4))
    assert not ok and "FFT grid" in reason

    # Negative 8: wfn fails validate_atomic_symmetries
    bad_wfn = SimpleNamespace(**vars(wfn_si))
    bad_wfn.atom_crys = np.array([[0.0, 0.0, 0.0], [0.27, 0.25, 0.25]], dtype=np.float64)
    ok, reason = can_symmetrize_band_tail_k(sym_si, (8, 8, 8), wfn=bad_wfn)
    assert not ok and "validate_atomic_symmetries" in reason


# ---------------------------------------------------------------------------
# 5. Wyckoff atom orbits & symmetrized_sphere_points (Si diamond & 2-species hex)
# ---------------------------------------------------------------------------

def test_wyckoff_atom_orbits_and_spheres_si_diamond():
    avec, atom_crys, atom_z = _si_diamond_geometry()
    fft_grid = (8, 8, 8)
    sym, _, _ = _make_crystal_sym(avec, atom_crys, atom_z, (4, 4, 4), exact_r_cart=True)

    orbits = build_wyckoff_atom_orbits(sym, atom_crys, atom_z, fft_grid)
    assert isinstance(orbits, WyckoffAtomOrbits)
    assert orbits.n_spatial == 48
    assert orbits.n_atoms == 2
    assert orbits.reps == (0,)
    np.testing.assert_array_equal(orbits.rep_of_atom, np.array([0, 0], dtype=np.int32))

    # Verify exact wrap_L equation: M_s^{-1} tau_b + tau_s == tau_{g_s(b)} + L_{s,b}
    tau_frac = sym.translations[:48] / (2.0 * np.pi)
    for s in range(48):
        for b in range(2):
            a = int(orbits.atom_map[s, b])
            assert int(orbits.inv_atom_map[s, a]) == b
            lhs = orbits.Rinv[s] @ atom_crys[b] + tau_frac[s]
            rhs = atom_crys[a] + orbits.wrap_L[s, b]
            np.testing.assert_allclose(lhs, rhs, atol=1e-13)

    spheres = symmetrized_sphere_points(orbits, atom_crys, avec, np.array([2.0, 2.0]), fft_grid)
    assert isinstance(spheres, SymmetrizedSpheres)
    assert int(spheres.counts[0]) == int(spheres.counts[1]) > 0
    n_s = int(spheres.counts[0])
    assert spheres.index.shape == (2, n_s)
    assert spheres.position.shape == (2, n_s, 3)
    assert spheres.perm.shape == (48, 2, n_s)
    assert spheres.forward_perm.shape == (48, 2, n_s)

    pull_grid = fft_grid_pullback_perm(sym.sym_matrices, sym.translations[:48], fft_grid)
    expected_range = np.arange(n_s, dtype=np.int32)
    for s in range(48):
        for a in range(2):
            b = int(orbits.inv_atom_map[s, a])
            p = spheres.perm[s, a]
            np.testing.assert_array_equal(np.sort(p), expected_range)
            # Mutual inverse with forward_perm
            np.testing.assert_array_equal(spheres.forward_perm[s, b, p], expected_range)
            # Exact pullback FFT-grid correspondence
            np.testing.assert_array_equal(spheres.index[b, p], pull_grid[s, spheres.index[a]])
            # Exact distance preservation from atom center
            d_a = np.linalg.norm((spheres.position[a] - atom_crys[a]) @ avec, axis=1)
            d_b = np.linalg.norm((spheres.position[b, p] - atom_crys[b]) @ avec, axis=1)
            np.testing.assert_allclose(d_a, d_b, atol=1e-12)


def test_wyckoff_atom_orbits_and_spheres_hex_two_species_boundary_tie():
    avec, atom_crys, atom_z = _hex_two_species_geometry()
    fft_grid = (6, 6, 8)
    sym, _, _ = _make_crystal_sym(avec, atom_crys, atom_z, (3, 3, 2), exact_r_cart=True)
    n_sp = int(sym.sym_matrices.shape[0])
    assert n_sp == 24

    # Shift one atom by a lattice vector to test unwrapped atom_crys handling too.
    atom_crys_unwrapped = atom_crys.copy()
    atom_crys_unwrapped[3] += np.array([1.0, -1.0, 0.0])

    orbits = build_wyckoff_atom_orbits(sym, atom_crys_unwrapped, atom_z, fft_grid)
    assert orbits.reps == (0, 1)
    np.testing.assert_array_equal(orbits.rep_of_atom, np.array([0, 1, 0, 1], dtype=np.int32))
    tau_frac = sym.translations[:n_sp] / (2.0 * np.pi)
    for s in range(n_sp):
        for b in range(4):
            a = int(orbits.atom_map[s, b])
            assert int(orbits.inv_atom_map[s, a]) == b
            np.testing.assert_allclose(
                orbits.Rinv[s] @ atom_crys_unwrapped[b] + tau_frac[s],
                atom_crys_unwrapped[a] + orbits.wrap_L[s, b],
                atol=1e-13,
            )

    # Pick radius of species 16 right on an exact hex grid shell distance to trigger 1e-16 ties!
    # Grid step along a_1 is a / 6.
    shell_r = float(np.linalg.norm((np.array([1.0 / 6.0, 0.0, 0.0])) @ avec))
    radii = np.array([2.2, shell_r, 2.2, shell_r], dtype=np.float64)
    spheres = symmetrized_sphere_points(orbits, atom_crys_unwrapped, avec, radii, fft_grid)

    # Identical counts within each Wyckoff orbit, distinct counts across species (padding exercised!)
    assert int(spheres.counts[0]) == int(spheres.counts[2]) > int(spheres.counts[1])
    assert int(spheres.counts[1]) == int(spheres.counts[3]) > 0
    n_s = int(spheres.index.shape[1])
    assert n_s == int(spheres.counts[0])

    pull_grid = fft_grid_pullback_perm(sym.sym_matrices, sym.translations[:n_sp], fft_grid)
    for s in range(n_sp):
        for a in range(4):
            c = int(spheres.counts[a])
            b = int(orbits.inv_atom_map[s, a])
            p = spheres.perm[s, a]
            # Bijection on full [0, n_s), preserving live [0, c) and identity on padded [c, n_s)
            np.testing.assert_array_equal(np.sort(p[:c]), np.arange(c, dtype=np.int32))
            np.testing.assert_array_equal(p[c:], np.arange(c, n_s, dtype=np.int32))
            np.testing.assert_array_equal(
                spheres.forward_perm[s, b, p], np.arange(n_s, dtype=np.int32),
            )
            np.testing.assert_array_equal(
                spheres.index[b, p[:c]], pull_grid[s, spheres.index[a, :c]],
            )


# ---------------------------------------------------------------------------
# 6. Shared -G inversion partner & Nyquist helpers in common.gvec_fft_box
# ---------------------------------------------------------------------------

def test_gvec_inversion_partner_and_has_nyquist_cells():
    grid_even = (4, 6, 8)
    grid_odd = (5, 7, 9)

    # Complete Miller list (no Nyquist)
    g_complete = np.array(
        [[0, 0, 0], [1, -1, 2], [-1, 1, -2], [0, 2, -1], [0, -2, 1]],
        dtype=np.int32,
    )
    assert not has_nyquist_cells(g_complete, grid_even)
    assert not has_nyquist_cells(g_complete, grid_odd)

    p_miller = gvec_inversion_partner(g_complete, grid_even, require_complete=True)
    assert p_miller.dtype == np.int32
    np.testing.assert_array_equal(p_miller, np.array([0, 2, 1, 4, 3], dtype=np.int32))
    np.testing.assert_array_equal(g_complete[p_miller], -g_complete)

    # 1D flat cells representation matches Miller representation
    fg = np.asarray(grid_even, dtype=np.int64)
    w = g_complete % fg[None, :]
    cells = ((w[:, 0] * grid_even[1] + w[:, 1]) * grid_even[2] + w[:, 2]).astype(np.int32)
    assert not has_nyquist_cells(cells, grid_even)
    p_cells = gvec_inversion_partner(cells, grid_even, require_complete=True)
    np.testing.assert_array_equal(p_cells, p_miller)
    np.testing.assert_array_equal(cells[p_cells], negate_box_cells(cells, grid_even))

    # Incomplete Miller list: -1 when require_complete=False, ValueError when True
    g_inc = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, -1, 0]], dtype=np.int32)
    p_inc = gvec_inversion_partner(g_inc, grid_even, require_complete=False)
    np.testing.assert_array_equal(p_inc, np.array([0, -1, 3, 2], dtype=np.int32))
    with pytest.raises(ValueError, match="unpaired"):
        gvec_inversion_partner(g_inc, grid_even, require_complete=True)

    # Shifted pairing G -> -G - 2q (e.g. 2q = (1, 0, 0))
    g_shift = np.array([[0, 0, 0], [-1, 0, 0], [1, 1, 0], [-2, -1, 0]], dtype=np.int32)
    p_sh = gvec_inversion_partner(g_shift, grid_even, require_complete=True, shift=(1, 0, 0))
    np.testing.assert_array_equal(p_sh, np.array([1, 0, 3, 2], dtype=np.int32))

    # Nyquist detection on even axes (+N/2 and -N/2) vs odd axes vs pad cells
    assert has_nyquist_cells(np.array([[2, 0, 0]], dtype=np.int32), grid_even)
    assert has_nyquist_cells(np.array([[-2, 0, 0]], dtype=np.int32), grid_even)
    assert has_nyquist_cells(np.array([[0, -3, 0]], dtype=np.int32), grid_even)
    assert not has_nyquist_cells(np.array([[2, 3, 4]], dtype=np.int32), grid_odd)
    nyq_cell = (2 * grid_even[1] + 0) * grid_even[2] + 0
    assert has_nyquist_cells(np.array([0, nyq_cell], dtype=np.int32), grid_even)
    # Out-of-box pad cells are ignored by 1D has_nyquist_cells and get -1 partner
    n_r_even = int(np.prod(grid_even))
    pad_cells = np.array([0, n_r_even, n_r_even + 5], dtype=np.int32)
    assert not has_nyquist_cells(pad_cells, grid_even)
    np.testing.assert_array_equal(
        gvec_inversion_partner(pad_cells, grid_even, require_complete=False),
        np.array([0, -1, -1], dtype=np.int32),
    )

    # Empty inputs
    assert not has_nyquist_cells(np.empty((0, 3), dtype=np.int32), grid_even)
    assert gvec_inversion_partner(np.empty((0, 3), dtype=np.int32), grid_even).size == 0
    assert gvec_inversion_partner(np.empty(0, dtype=np.int32), grid_even).size == 0


# ---------------------------------------------------------------------------
# 7. Shared spill-tree release & host-byte accounting (host_spill / collectives)
# ---------------------------------------------------------------------------

def test_release_spill_tree_and_spill_tree_host_bytes():
    assert collectives.release_spill_tree is host_spill.release_spill_tree
    assert collectives.spill_tree_host_bytes is host_spill.spill_tree_host_bytes

    dev0 = jax.local_devices()[0]
    sh = jax.sharding.SingleDeviceSharding(dev0)

    # Construct HostSpill (including one None shard entry), QHostSpill, duck-QStore, np.ndarray, jax.Array
    buf_h1 = np.ones((4, 8), dtype=np.float64)               # 256 B
    sp_host = host_spill.HostSpill((4, 8), sh, [(dev0, buf_h1), (dev0, None)])

    buf_q0 = np.ones((1, 10), dtype=np.complex128)           # 160 B
    sp_q = host_spill.QHostSpill((2, 10), np.complex128, sh, [{dev0: buf_q0}, None])

    class _DummyStore:
        def __init__(self, nbytes: int):
            self._nbytes = nbytes
            self.released = False

        def host_resident_bytes(self) -> int:
            return 0 if self.released else self._nbytes

        def release(self) -> None:
            self.released = True

    store = _DummyStore(512)
    arr_np = np.zeros((16,), dtype=np.float32)               # 64 B
    arr_jax = jnp.ones((8, 8), dtype=jnp.float64)            # device array -> 0 host bytes

    # Aliased leaves (sp_host, arr_np, store each appear twice!) must be counted ONCE.
    tree = {
        "a": sp_host,
        "a_alias": sp_host,
        "q": sp_q,
        "store": store,
        "store_alias": store,
        "np": arr_np,
        "np_alias": arr_np,
        "jax": arr_jax,
        "none": None,
        "scalar": 42,
    }

    expected_with_np = 256 + 160 + 512 + 64
    expected_no_np = 256 + 160 + 512
    assert collectives.spill_tree_host_bytes(tree) == expected_with_np
    assert collectives.spill_tree_host_bytes(tree, include_numpy=False) == expected_no_np

    # Release everything safely (including aliased leaves and live jax.Array)
    collectives.release_spill_tree(tree)
    assert sp_host.is_deleted()
    assert sp_q.is_deleted()
    assert store.released
    assert arr_jax.is_deleted()

    # After release, spill host bytes drop to 0 (only plain np.ndarray remains if include_numpy=True)
    assert collectives.spill_tree_host_bytes(tree, include_numpy=False) == 0
    assert collectives.spill_tree_host_bytes(tree, include_numpy=True) == 64

    # Idempotent second release must not raise
    collectives.release_spill_tree(tree)

    # Tracer safety: release_spill_tree inside jax.jit ignores tracers cleanly
    @jax.jit
    def _traced_noop(x):
        collectives.release_spill_tree({"x": x, "none": None})
        return x + 1.0

    np.testing.assert_allclose(np.asarray(_traced_noop(jnp.array([1.0, 2.0]))), [2.0, 3.0])


# ---------------------------------------------------------------------------
# 8. Zero-table affine fft_grid_pullback_affine & symmetrize_scalar_fft_field
# ---------------------------------------------------------------------------

def _dense_scalar_symmetrize_ref(field: np.ndarray, sym, rows: np.ndarray) -> np.ndarray:
    """Reference Reynolds average via dense fft_grid_pullback_perm."""
    grid = field.shape[-3:]
    n_spatial = int(sym.sym_matrices.shape[0])
    sp = rows % n_spatial
    is_anti = rows >= n_spatial
    perm = fft_grid_pullback_perm(sym.sym_matrices[sp], sym.translations[sp], grid, validate=True)
    is_cplx = bool(np.issubdtype(field.dtype, np.complexfloating))
    flat = field.reshape(field.shape[:-3] + (-1,)).astype(np.complex128 if is_cplx else np.float64)
    acc = np.zeros_like(flat)
    for op in range(int(rows.size)):
        term = flat[..., perm[op]]
        if is_cplx and bool(is_anti[op]):
            term = np.conj(term)
        acc += term
    acc /= float(rows.size)
    return acc.astype(field.dtype, copy=False).reshape(field.shape)


def test_fft_grid_pullback_affine_and_zero_table_scalar_symmetrize():
    from symmetry_maps.orbit_syms import _band_tail_spatial_grid_action_memo

    devs = jax.devices()
    mesh = (
        Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))
        if len(devs) >= 4
        else Mesh(np.asarray(devs[:1]).reshape(1, 1), ("x", "y"))
    )
    sh_rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(202612)

    cases = [
        ("si_diamond", _si_diamond_geometry(), (8, 8, 8), (4, 4, 4)),
        ("hex_aniso", _hex_two_species_geometry(), (6, 6, 8), (3, 3, 2)),
    ]
    for label, (avec, atom_crys, atom_z), grid, kgrid in cases:
        sym, wfn, _ = _make_crystal_sym(avec, atom_crys, atom_z, kgrid, exact_r_cart=True)
        n_sp = int(sym.sym_matrices.shape[0])
        nx, ny, nz = grid
        nyz = ny * nz
        ix = np.arange(nx, dtype=np.int64)[:, None, None]
        iy = np.arange(ny, dtype=np.int64)[None, :, None]
        iz = np.arange(nz, dtype=np.int64)[None, None, :]

        # 1. Bit-exact pullback permutation equivalence for spatial + antiunitary rows
        rows_full = np.arange(2 * n_sp, dtype=np.int32)
        coeffs, shifts, is_anti = fft_grid_pullback_affine(sym, grid, rows=rows_full, validate=True)
        assert coeffs.shape == (2 * n_sp, 3, 3) and coeffs.dtype == np.int32
        assert shifts.shape == (2 * n_sp, 3) and shifts.dtype == np.int32
        assert is_anti.shape == (2 * n_sp,) and is_anti.dtype == np.bool_
        assert not coeffs.flags.writeable and not shifts.flags.writeable and not is_anti.flags.writeable
        np.testing.assert_array_equal(is_anti, rows_full >= n_sp)

        perm_dense = fft_grid_pullback_perm(
            sym.sym_matrices[rows_full % n_sp], sym.translations[rows_full % n_sp], grid, validate=True,
        )
        for op in range(2 * n_sp):
            c = coeffs[op].astype(np.int64)
            s = shifts[op].astype(np.int64)
            ox = (c[0, 0] * ix + c[0, 1] * iy + c[0, 2] * iz + s[0]) % nx
            oy = (c[1, 0] * ix + c[1, 1] * iy + c[1, 2] * iz + s[1]) % ny
            oz = (c[2, 0] * ix + c[2, 1] * iy + c[2, 2] * iz + s[2]) % nz
            idx = (ox * nyz + oy * nz + oz).reshape(-1).astype(np.int32)
            np.testing.assert_array_equal(idx, perm_dense[op], err_msg=f"{label} op={op}")

        # 2. Zero-table symmetrize_scalar_fft_field matches dense reference to < 1e-15
        #    on real & complex fields (3D & 4D), host CPU & 2x2 NamedSharding mesh,
        #    including full TRS (2*n_sp) AND partial magnetic antiunitary subgroups!
        sym.fft_grid_pullback = lambda *a, **k: (_ for _ in ()).throw(
            AssertionError("symmetrize_scalar_fft_field must not call dense fft_grid_pullback")
        )
        row_sets = [
            np.arange(n_sp, dtype=np.int32),
            np.arange(2 * n_sp, dtype=np.int32),
            np.array([0, n_sp], dtype=np.int32),
        ]
        for rset in row_sets:
            sym.active_symmetry_rows = rset
            f_real_3d = rng.standard_normal(grid)
            f_cplx_3d = rng.standard_normal(grid) + 1j * rng.standard_normal(grid)
            f_cplx_4d = rng.standard_normal((2, *grid)) + 1j * rng.standard_normal((2, *grid))

            for field_np in (f_real_3d, f_cplx_3d, f_cplx_4d):
                ref = _dense_scalar_symmetrize_ref(field_np, sym, rset)
                got_host = symmetrize_scalar_fft_field(field_np, sym)
                assert isinstance(got_host, np.ndarray) and got_host.dtype == field_np.dtype
                np.testing.assert_allclose(got_host, ref, rtol=1e-15, atol=1e-15)

                dev_rep = collectives.device_put_process_local(field_np, sh_rep)
                got_dev = symmetrize_scalar_fft_field(dev_rep, sym)
                assert isinstance(got_dev, jax.Array) and got_dev.sharding == sh_rep
                np.testing.assert_allclose(np.asarray(got_dev), ref, rtol=1e-15, atol=1e-15)

                if field_np.ndim == 4 and mesh.shape["x"] == 2:
                    sh_lead = NamedSharding(mesh, P("x", None, None, None))
                    dev_lead = collectives.device_put_process_local(field_np, sh_lead)
                    got_lead = symmetrize_scalar_fft_field(dev_lead, sym)
                    assert isinstance(got_lead, jax.Array) and got_lead.sharding == sh_lead
                    np.testing.assert_allclose(np.asarray(got_lead), ref, rtol=1e-15, atol=1e-15)

        # 3. Cached _band_tail_spatial_grid_action avoids recomputing np.linalg.inv 3x
        _band_tail_spatial_grid_action_memo.cache_clear()
        ok, reason = can_symmetrize_band_tail_k(sym, grid, wfn=wfn)
        assert ok and reason == ""
        c_after_1 = _band_tail_spatial_grid_action_memo.cache_info()
        assert c_after_1.misses == 1
        _ = build_wyckoff_atom_orbits(sym, atom_crys, atom_z, grid)
        _ = symmetrize_band_tail_theta(np.zeros((5, 16, nx * ny * nz)), sym, grid)
        _ = symmetrize_band_tail_pull(np.zeros((5, 16, nx * ny * nz)), sym, grid)
        c_after_4 = _band_tail_spatial_grid_action_memo.cache_info()
        assert c_after_4.misses == 1 and c_after_4.hits >= 3

    # 4. Negative controls for fft_grid_pullback_affine
    avec_si, atoms_si, z_si = _si_diamond_geometry()
    sym_si, _, _ = _make_crystal_sym(avec_si, atoms_si, z_si, (4, 4, 4), exact_r_cart=True)
    with pytest.raises(RuntimeError, match="commensurate"):
        fft_grid_pullback_affine(sym_si, (6, 6, 6))
    with pytest.raises(RuntimeError, match="preserve FFT grid"):
        fft_grid_pullback_affine(sym_si, (8, 8, 4))
    with pytest.raises(ValueError, match="rows must lie"):
        fft_grid_pullback_affine(sym_si, (8, 8, 8), rows=np.array([999], dtype=np.int32))
    bad_sym = SimpleNamespace(
        sym_matrices=np.array([[[2, 0, 0], [0, 1, 0], [0, 0, 1]]], dtype=np.int32),
        translations=np.zeros((1, 3), dtype=np.float64),
    )
    with pytest.raises(RuntimeError, match="exact integer inverse"):
        fft_grid_pullback_affine(bad_sym, (4, 4, 4), validate=True)

    # 5. Exotic mock fallback when sym lacks sym_matrices/translations
    mock_perm = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0]], dtype=np.int32)
    mock_sym = SimpleNamespace(
        active_symmetry_rows=np.array([0, 1], dtype=np.int32),
        fft_grid_pullback=lambda rows, g, validate=True: mock_perm,
    )
    f_mock = np.arange(8, dtype=np.float64).reshape(2, 2, 2)
    got_mock = symmetrize_scalar_fft_field(f_mock, mock_sym)
    np.testing.assert_allclose(got_mock, np.full((2, 2, 2), 3.5), atol=1e-15)


def test_l1_density_affine_unification_and_hartree_clear_retained(monkeypatch):
    from common.wfn_layout import band_sphere_spec
    from gw import hartree, qsgw_density
    from psp import dft_scalars

    # 1. _RHO_SYM_PERM_CACHE deleted from dft_scalars; symmetrize_valence_density is zero-table affine
    assert not hasattr(dft_scalars, "_RHO_SYM_PERM_CACHE")
    avec, atom_crys, atom_z = _si_diamond_geometry()
    grid = (8, 8, 8)
    sym, wfn_sym, _ = _make_crystal_sym(avec, atom_crys, atom_z, (4, 4, 4), exact_r_cart=True)
    sym.active_symmetry_rows = np.arange(int(sym.sym_matrices.shape[0]), dtype=np.int32)

    rng = np.random.default_rng(202613)
    rho_raw = rng.uniform(0.1, 1.5, size=grid)
    ref_rho = _dense_scalar_symmetrize_ref(rho_raw, sym, sym.active_symmetry_rows)
    got_dft = dft_scalars.symmetrize_valence_density(
        jnp.asarray(rho_raw), wfn_sym, warn_tol=10.0, print_fn=lambda *_: None,
    )
    np.testing.assert_allclose(np.asarray(got_dft), ref_rho, rtol=1e-14, atol=1e-14)

    # build_hartree_potential(..., already_symmetrized=True) skips symmetrize_valence_density
    wfn_h = SimpleNamespace(
        cell_volume=64.0, bdot=np.eye(3) * (2 * np.pi / 4.0) ** 2,
        bvec=np.eye(3), blat=2 * np.pi / 4.0,
        ntran=int(sym.sym_matrices.shape[0]),
        sym_matrices=sym.sym_matrices, translations=sym.translations,
    )
    monkeypatch.setattr(
        dft_scalars, "symmetrize_valence_density",
        lambda *a, **k: (_ for _ in ()).throw(AssertionError("should skip when already_symmetrized=True")),
    )
    rho_norm = jnp.full((4, 4, 4), 2.0 / 64.0)
    vh = dft_scalars.build_hartree_potential(
        rho_norm, wfn_h, truncation_2d=False, expected_electrons=2.0,
        already_symmetrized=True, print_fn=lambda *_: None,
    )
    assert vh.shape == (4, 4, 4)

    # 2. qsgw_density.rho_from_wfns & reduce_local_density with sym=sym & non-uniform kweights
    devs = jax.devices()
    mesh = (
        Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))
        if len(devs) >= 4
        else Mesh(np.asarray(devs[:1]).reshape(1, 1), ("x", "y"))
    )
    nk, nb, ngk = 3, 4, 12
    psi_np = rng.standard_normal((nk, nb, 1, ngk)) + 1j * rng.standard_normal((nk, nb, 1, ngk))
    psi_dev = collectives.device_put_process_local(psi_np, NamedSharding(mesh, band_sphere_spec()))
    occ = np.ones((nk, nb), dtype=np.float64)
    kweights = np.array([0.1, 0.3, 0.6], dtype=np.float64)
    box_index = rng.integers(0, int(np.prod(grid)), size=(nk, ngk), dtype=np.int32)

    # Still refuses non-uniform kweights when both sym=None and sym_perm=None
    with pytest.raises(ValueError, match="kweights are non-uniform"):
        qsgw_density.rho_from_wfns(
            psi_dev, occ, kweights, mesh=mesh, box_index=box_index,
            fft_grid=grid, cell_volume=100.0, spin_degeneracy=2.0,
        )

    # Passing sym=sym lifts guard and matches legacy sym_perm= to < 1e-14 without dense table
    perm_ref = fft_grid_pullback_perm(sym.sym_matrices, sym.translations[:int(sym.sym_matrices.shape[0])], grid)
    rho_perm = qsgw_density.rho_from_wfns(
        psi_dev, occ, kweights, mesh=mesh, box_index=box_index,
        fft_grid=grid, cell_volume=100.0, spin_degeneracy=2.0, sym_perm=perm_ref,
    )
    sym.fft_grid_pullback = lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("rho_from_wfns(sym=sym) must use zero-table affine symmetrization")
    )
    rho_affine = qsgw_density.rho_from_wfns(
        psi_dev, occ, kweights, mesh=mesh, box_index=box_index,
        fft_grid=grid, cell_volume=100.0, spin_degeneracy=2.0, sym=sym,
    )
    np.testing.assert_allclose(np.asarray(rho_affine), np.asarray(rho_perm), rtol=1e-14, atol=1e-14)

    # rho_from_wfns_local + reduce_local_density(..., sym=sym) also matches bit-accurately
    part = qsgw_density.rho_from_wfns_local(
        psi_dev, occ, kweights, mesh=mesh, box_index=box_index,
        fft_grid=grid, cell_volume=100.0, spin_degeneracy=2.0,
    )
    rho_red = qsgw_density.reduce_local_density(part, mesh=mesh, sym=sym)
    np.testing.assert_allclose(np.asarray(rho_red), np.asarray(rho_perm), rtol=1e-14, atol=1e-14)

    # 3. hartree public exports + clear_retained=False keeps retained spill alive
    for name in ("trim_retained_psi_G", "k_sub_spec", "hartree_k_chunk_size"):
        assert name in hartree.__all__ and hasattr(hartree, name)

    hartree.clear_retained_psi_G()
    wfn_mock = SimpleNamespace(
        path="/virtual/test_clear_retained.h5",
        nbands=nb, ngkmax=ngk, nspinor=1,
        nelec=2, occupations_are_exact_integer=True,
        physical_density_band_stop=2, occupation_state_capacity=2.0,
        cell_volume=100.0, num_electrons=4.0,
        box_index_dev=lambda **kw: (_ for _ in ()).throw(_StopAfterRetain()),
    )

    class _StopAfterRetain(Exception):
        pass

    hartree.retain_occupied_psi_G(
        wfn=wfn_mock, k_domain="ibz", nb_logical=nb,
        bispinor=False, bispinor_lift=None, mesh=mesh, psi_G=psi_dev,
    )
    monkeypatch.setattr(hartree, "star_wedge_kspec", lambda _w, _s: ("ibz", None, nk))
    monkeypatch.setattr(hartree, "_book_density_price", lambda **_kw: 0)
    import psp.dft_operators as _dft_ops
    monkeypatch.setattr(
        _dft_ops, "padded_gvectors",
        lambda _w, k=None: SimpleNamespace(gvecs=np.zeros((nk, ngk, 3), dtype=np.int32)),
    )
    meta_mock = SimpleNamespace(nspinor=1, fft_grid=grid)
    try:
        # clear_retained=False keeps the host spill intact for downstream peek_retained_occupied_psi_G
        with pytest.raises(_StopAfterRetain):
            hartree.direct_field_matrices(
                wfn_mock, SimpleNamespace(nk_tot=nk, active_symmetry_rows=(0,)),
                meta_mock, truncation_2d=False, nb=2, mesh=mesh, clear_retained=False,
            )
        peeked = hartree.peek_retained_occupied_psi_G(wfn_mock, min_nb=2, mesh=mesh)
        assert peeked is not None and peeked[1] == nb and peeked[2] == "ibz"

        # Default clear_retained=True consumes and clears the retained slot
        with pytest.raises(_StopAfterRetain):
            hartree.direct_field_matrices(
                wfn_mock, SimpleNamespace(nk_tot=nk, active_symmetry_rows=(0,)),
                meta_mock, truncation_2d=False, nb=2, mesh=mesh,
            )
        assert hartree.peek_retained_occupied_psi_G(wfn_mock, min_nb=2, mesh=mesh) is None
    finally:
        hartree.clear_retained_psi_G()
