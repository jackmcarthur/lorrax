"""Unit tests for sharded G-space ``S_{2z}`` band-tail crystal symmetrization.

Covers :func:`symmetry_maps.symmetrize_band_tail_theta_g` (primal) and
:func:`symmetry_maps.symmetrize_band_tail_pull_g` (exact Frobenius dual) across:

1. Exact ``< 1e-13`` parity against FFT of R-space ``symmetrize_band_tail_theta``
   and ``symmetrize_band_tail_pull`` for ``full80``, ``ch65``, and ``ch42``
   layouts on:
   - cubic non-symmorphic Si diamond (``Fd-3m``, 48 ops, ``O_h``),
   - non-symmorphic hexagonal hcp (``P6_3/mmc``, 24 ops, ``C6`` screw axis
     ``tau = (0, 0, 1/2)``, non-orthogonal ``D2(O)``) on anisotropic even grid
     ``(6, 6, 8)``,
   - non-symmorphic orthorhombic (``P2_12_12_1``, 4 ops, fractional screws) on
     fully anisotropic even grid ``(6, 8, 10)`` (``N_0 != N_1 != N_2``),
   testing both full-box (including Nyquist planes) and cutoff-sphere
   ``S2ZetaGrid`` (with inactive padding slots).
2. Exact ``< 1e-14`` Frobenius adjointness ``<pull_g(A), B> == <A, theta_g(B)>``
   and idempotence across all layouts, including genuine ``SymMaps`` with
   rounded ``R_cart``.
3. Parity between fast path (``all_gather``) and forced ``O(N_{2z}/P)`` ring
   ``lax.ppermute`` path (``ring_threshold_bytes=0``) as well as mixed
   multiplet thresholds, plus exact ``0.0`` bit-equality on integer-valued
   symmorphic inputs and structural Jaxpr proof of zero ``all_gather`` on the
   ring path.
"""
from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from gw import band_tail_fields as btf
from symmetry_maps import (
    SymMaps,
    recover_atomic_space_group,
    symmetrize_band_tail_pull,
    symmetrize_band_tail_pull_g,
    symmetrize_band_tail_theta,
    symmetrize_band_tail_theta_g,
)
from symmetry_maps.orbit_syms import _BT_G_MULTIPLETS, _band_tail_sym_g_program


# ---------------------------------------------------------------------------
# Crystal / SymMaps builders
# ---------------------------------------------------------------------------

def _make_crystal_sym(
    avec: np.ndarray,
    atom_crys: np.ndarray,
    atom_z: np.ndarray,
    kgrid: tuple[int, int, int] = (2, 2, 2),
    *,
    exact_r_cart: bool = True,
):
    """Build crystal space group and a SymMaps-compatible object (or genuine SymMaps)."""
    R, _, tau_frac = recover_atomic_space_group(avec, atom_crys, atom_z)
    n_spatial = int(R.shape[0])
    tnp = (2.0 * np.pi) * tau_frac
    bvec = 2.0 * np.pi * np.linalg.inv(avec).T

    kg = np.asarray(kgrid, dtype=np.int32)
    kx = np.arange(kg[0], dtype=np.float64) / float(kg[0])
    ky = np.arange(kg[1], dtype=np.float64) / float(kg[1])
    kz = np.arange(kg[2], dtype=np.float64) / float(kg[2])
    gx, gy, gz = np.meshgrid(kx, ky, kz, indexing="ij")
    full_kpts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    sym_mats_k_sp = np.transpose(R, (0, 2, 1)).astype(np.int32)
    sym_mats_k = np.concatenate([sym_mats_k_sp, -sym_mats_k_sp], axis=0)

    if not exact_r_cart:
        seen = np.zeros(full_kpts.shape[0], dtype=bool)
        ibz_rows = []
        for idx in range(full_kpts.shape[0]):
            if seen[idx]:
                continue
            ibz_rows.append(idx)
            imgs = np.mod(full_kpts[idx] @ np.transpose(sym_mats_k, (0, 2, 1)), 1.0)
            for img in imgs:
                d = full_kpts - img[None, :]
                d -= np.rint(d)
                seen[np.flatnonzero(np.max(np.abs(d), axis=1) < 1.0e-6)] = True
        kpts_ibz = full_kpts[ibz_rows]
        wfn = SimpleNamespace(
            trs_holds=True,
            ntran=n_spatial,
            nspinor=1,
            sym_matrices=R.astype(np.int32),
            translations=tnp,
            avec=avec,
            bvec=bvec,
            kgrid=kg,
            shift=np.zeros(3, dtype=np.float64),
            nkpts=int(kpts_ibz.shape[0]),
            kpoints=kpts_ibz,
            atom_crys=atom_crys,
            atom_types=atom_z,
        )
        return SymMaps(wfn), bvec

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

    sym = SimpleNamespace(
        trs_allowed=True,
        parent_k_domain="ibz",
        sym_matrices=R.astype(np.int32),
        translations=tnp,
        sym_mats_k=sym_mats_k,
        R_cart=R_cart,
        unfolded_kpts=full_kpts,
        cartesian_action=_cartesian_action,
    )
    return sym, bvec


def _si_diamond_geometry():
    """Primitive FCC Si diamond (Fd-3m, 48 spatial ops, O_h with (1/4,1/4,1/4) glides)."""
    a = 10.26
    avec = 0.5 * a * np.array(
        [[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]],
        dtype=np.float64,
    )
    atom_crys = np.array([[0.0, 0.0, 0.0], [0.25, 0.25, 0.25]], dtype=np.float64)
    atom_z = np.array([14, 14], dtype=np.int32)
    return avec, atom_crys, atom_z


def _simple_cubic_oh_geometry():
    """Symmorphic simple cubic crystal (Pm-3m, 48 spatial ops, O_h, tau=0)."""
    a = 6.0
    avec = a * np.eye(3, dtype=np.float64)
    atom_crys = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
    atom_z = np.array([14], dtype=np.int32)
    return avec, atom_crys, atom_z


def _hex_hcp_p63mmc_geometry():
    """Non-symmorphic hexagonal hcp (P6_3/mmc, 24 ops, C6 screw axis tau=(0,0,1/2))."""
    a, c = 6.06, 9.84
    avec = np.array(
        [
            [a, 0.0, 0.0],
            [-0.5 * a, 0.5 * np.sqrt(3.0) * a, 0.0],
            [0.0, 0.0, c],
        ],
        dtype=np.float64,
    )
    atom_crys = np.array(
        [[1.0 / 3.0, 2.0 / 3.0, 0.25], [2.0 / 3.0, 1.0 / 3.0, 0.75]],
        dtype=np.float64,
    )
    atom_z = np.array([12, 12], dtype=np.int32)
    return avec, atom_crys, atom_z


def _orthorhombic_p212121_geometry():
    """Non-symmorphic orthorhombic cell (P2_12_12_1, 4 ops, fractional screws, a != b != c)."""
    avec = np.diag([5.1, 6.7, 8.3]).astype(np.float64)
    x, y, z = 0.11, 0.23, 0.37
    atom_crys = np.array(
        [
            [x, y, z],
            [0.5 - x, -y, 0.5 + z],
            [-x, 0.5 + y, 0.5 - z],
            [0.5 + x, 0.5 - y, -z],
        ],
        dtype=np.float64,
    ) % 1.0
    atom_z = np.array([6, 6, 6, 6], dtype=np.int32)
    return avec, atom_crys, atom_z


# ---------------------------------------------------------------------------
# R-space <-> S_{2z} G-space helpers matching band_tail_fields.py exactly
# ---------------------------------------------------------------------------

def _rbox_to_s2z_real_rows(arr_r: np.ndarray, g_grid: btf.S2ZetaGrid, mesh) -> jax.Array:
    """Forward FFT ``(*lead, n_r)`` float64 -> sharded ``(n_2z_pad, *lead)`` real_rows."""
    lead = arr_r.shape[:-1]
    nx, ny, nz = g_grid.grid
    f_g = np.fft.fftn(arr_r.reshape(*lead, nx, ny, nz), axes=(-3, -2, -1), norm="forward")
    f_flat = f_g.reshape(*lead, nx * ny * nz)
    n_pad = g_grid.n_2z_pad
    out_np = np.zeros((n_pad, *lead), dtype=np.float64)
    live = g_grid.valid_all
    cells = g_grid.flat_cell_all[live]
    # Pick live G-modes -> (n_live, *lead) complex128, pack Re - Im.
    vals = np.moveaxis(f_flat[..., cells], -1, 0)
    out_np[live] = vals.real - vals.imag
    sh = NamedSharding(mesh, P(("x", "y"), *(None,) * len(lead)))
    return jax.device_put(out_np, sh)


def _compress_g_from_full80(
    th_g_80: jax.Array,
    g_tables: btf.S2ZetaDeviceTables,
    mesh,
    *,
    alias_free: bool,
    co_g: jax.Array | None = None,
) -> jax.Array:
    """Compress sharded ``(n_2z_pad, n_sets, 5, 16)`` -> ``(n_2z_pad, n_sets, 42|65)``."""
    n_pad, n_sets = int(th_g_80.shape[0]), int(th_g_80.shape[1])
    th_np = np.asarray(th_g_80)
    co_np = np.zeros((n_pad, n_sets, 3), dtype=np.float64) if co_g is None else np.asarray(co_g)
    valid_np = np.asarray(g_tables.valid)
    parts = []
    for s_i in range(n_sets):
        comp_s, _ = btf.compress_theta_g_local(
            jnp.asarray(th_np[:, s_i]), jnp.asarray(co_np[:, s_i]), alias_free=alias_free,
        )
        comp_s = np.where(valid_np[:, None], np.asarray(comp_s), 0.0)
        parts.append(comp_s)
    out_np = np.stack(parts, axis=1)
    return jax.device_put(out_np, NamedSharding(mesh, P(("x", "y"), None, None)))


def _make_random_sym5_theta_r(rng: np.random.Generator, n_sets: int, n_r: int) -> np.ndarray:
    """Random real-space ``(n_sets, 5, 16, n_r)`` with symmetric ``[:, :5, :5, :]`` block."""
    arr = rng.standard_normal((n_sets, 5, 16, n_r))
    sym5 = 0.5 * (arr[:, :5, :5, :] + np.swapaxes(arr[:, :5, :5, :], 1, 2))
    arr[:, :5, :5, :] = sym5
    return arr


# ---------------------------------------------------------------------------
# 1. Multiplet decomposition invariants & public API checks
# ---------------------------------------------------------------------------

def test_multiplet_decompositions_are_disjoint_complete_and_bounded():
    expected_totals = {"full80": 80, "ch65": 65, "ch42": 42}
    max_caps = {"full80": 18, "ch65": 18, "ch42": 9}
    for layout, n_tot in expected_totals.items():
        seen = []
        for kind, idxs in _BT_G_MULTIPLETS[layout]:
            assert len(idxs) <= max_caps[layout], f"{layout}:{kind} has C={len(idxs)} > {max_caps[layout]}"
            seen.extend(idxs)
        assert len(seen) == n_tot
        assert sorted(seen) == list(range(n_tot))


# ---------------------------------------------------------------------------
# 2. Exact <1e-13 parity vs FFT of R-space primal & dual (full80, ch65, ch42)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "case_name, geom_fn, fft_grid, force_full_box, ecut_zeta",
    [
        ("cubic_oh_nonsymm_fullbox", _si_diamond_geometry, (8, 8, 8), True, 1.0),
        ("cubic_oh_nonsymm_cutoff", _si_diamond_geometry, (8, 8, 8), False, 0.35),
        ("hex_c6_screw_aniso_even_fullbox", _hex_hcp_p63mmc_geometry, (6, 6, 8), True, 1.0),
        ("hex_c6_screw_aniso_even_cutoff", _hex_hcp_p63mmc_geometry, (6, 6, 8), False, 0.6),
        ("ortho_screw_aniso_3way_fullbox", _orthorhombic_p212121_geometry, (6, 8, 10), True, 1.0),
    ],
)
def test_primal_and_dual_g_match_fft_of_rspace_all_layouts(
    cpu_mesh_2x2, case_name, geom_fn, fft_grid, force_full_box, ecut_zeta,
):
    """Exact <1e-13 parity of theta_g and pull_g vs FFT of R-space across full80/ch65/ch42."""
    avec, atom_crys, atom_z = geom_fn()
    sym, bvec = _make_crystal_sym(avec, atom_crys, atom_z, exact_r_cart=True)
    n_spatial = int(sym.sym_matrices.shape[0])
    # Confirm non-symmorphic fractional translations are actually present in every case.
    assert float(np.max(np.abs(sym.translations[:n_spatial]))) > 0.5

    g_grid = btf.S2ZetaGrid.from_cutoff(
        fft_grid, bvec, ecut_zeta, int(cpu_mesh_2x2.size), force_full_box=force_full_box,
    )
    if not force_full_box:
        assert not g_grid.is_full_box
        assert g_grid.n_2z < g_grid.n_r
    g_tables = g_grid.device_tables(cpu_mesh_2x2)

    rng = np.random.default_rng(abs(hash(case_name)) % (2**31))
    n_sets = 2
    theta_r = _make_random_sym5_theta_r(rng, n_sets, g_grid.n_r)
    pull_r = rng.standard_normal((n_sets, 5, 16, g_grid.n_r))

    # R-space reference -> FFT onto S_{2z}
    theta_ref_r = symmetrize_band_tail_theta(theta_r, sym, fft_grid)
    pull_ref_r = symmetrize_band_tail_pull(pull_r, sym, fft_grid)
    theta_ref_g80 = _rbox_to_s2z_real_rows(theta_ref_r, g_grid, cpu_mesh_2x2)
    pull_ref_g80 = _rbox_to_s2z_real_rows(pull_ref_r, g_grid, cpu_mesh_2x2)

    # Sharded G-space inputs
    theta_in_g80 = _rbox_to_s2z_real_rows(theta_r, g_grid, cpu_mesh_2x2)
    pull_in_g80 = _rbox_to_s2z_real_rows(pull_r, g_grid, cpu_mesh_2x2)

    # Inject garbage into inactive padding slots to prove valid mask zeroes them out.
    if not bool(np.all(g_grid.valid_all)):
        th_dirty = np.asarray(theta_in_g80).copy()
        th_dirty[~g_grid.valid_all] = 1.0e6
        theta_in_g80 = jax.device_put(th_dirty, theta_in_g80.sharding)

    for thr_label, thr_bytes in (("fast", 128 << 20), ("ring", 0)):
        # (a) full80 primal (4D with n_sets=2)
        out_th80 = symmetrize_band_tail_theta_g(
            theta_in_g80, sym, fft_grid, g_tables.g_int, g_tables.partner_loc,
            valid=g_tables.valid, mesh=cpu_mesh_2x2, ring_threshold_bytes=thr_bytes,
        )
        assert out_th80.shape == theta_in_g80.shape
        assert out_th80.sharding.is_equivalent_to(theta_in_g80.sharding, out_th80.ndim)
        np.testing.assert_allclose(
            np.asarray(out_th80), np.asarray(theta_ref_g80), rtol=1e-13, atol=1e-13,
            err_msg=f"{case_name} full80 primal ({thr_label}) mismatch",
        )
        if not bool(np.all(g_grid.valid_all)):
            assert np.all(np.asarray(out_th80)[~g_grid.valid_all] == 0.0)

        # (b) full80 dual (4D with n_sets=2)
        out_pu80 = symmetrize_band_tail_pull_g(
            pull_in_g80, sym, fft_grid, g_tables.g_int, g_tables.partner_loc,
            valid=g_tables.valid, mesh=cpu_mesh_2x2, ring_threshold_bytes=thr_bytes,
        )
        assert out_pu80.shape == pull_in_g80.shape
        np.testing.assert_allclose(
            np.asarray(out_pu80), np.asarray(pull_ref_g80), rtol=1e-13, atol=1e-13,
            err_msg=f"{case_name} full80 dual ({thr_label}) mismatch",
        )

        # (c) ch65 and ch42 primal (3D with n_sets=2; also 2D on representative case)
        for alias_free, label in ((False, "ch65"), (True, "ch42")):
            in_comp = _compress_g_from_full80(theta_in_g80, g_tables, cpu_mesh_2x2, alias_free=alias_free)
            ref_comp = _compress_g_from_full80(theta_ref_g80, g_tables, cpu_mesh_2x2, alias_free=alias_free)
            out_comp = symmetrize_band_tail_theta_g(
                in_comp, sym, fft_grid, g_tables.g_int, g_tables.partner_loc,
                valid=g_tables.valid, mesh=cpu_mesh_2x2, ring_threshold_bytes=thr_bytes,
            )
            assert out_comp.shape == in_comp.shape
            np.testing.assert_allclose(
                np.asarray(out_comp), np.asarray(ref_comp), rtol=1e-13, atol=1e-13,
                err_msg=f"{case_name} {label} primal ({thr_label}) mismatch",
            )
            if case_name == "hex_c6_screw_aniso_even_cutoff" and thr_label == "fast":
                in_2d = jax.device_put(np.asarray(in_comp)[:, 0, :], NamedSharding(cpu_mesh_2x2, P(("x", "y"), None)))
                out_2d = symmetrize_band_tail_theta_g(
                    in_2d, sym, fft_grid, g_tables.g_int, g_tables.partner_loc,
                    valid=g_tables.valid, mesh=cpu_mesh_2x2, ring_threshold_bytes=thr_bytes,
                )
                assert out_2d.shape == in_2d.shape
                np.testing.assert_allclose(
                    np.asarray(out_2d), np.asarray(ref_comp)[:, 0, :], rtol=1e-13, atol=1e-13,
                    err_msg=f"{case_name} {label} 2D primal ({thr_label}) mismatch",
                )


def test_ch42_commutes_with_constant_field_rows_and_expand(cpu_mesh_2x2):
    """Compressing with nonzero ``constant_field_rows_g_local`` commutes with ``theta_g``."""
    avec, atom_crys, atom_z = _hex_hcp_p63mmc_geometry()
    fft_grid = (6, 6, 8)
    sym, bvec = _make_crystal_sym(avec, atom_crys, atom_z, exact_r_cart=True)
    g_grid = btf.S2ZetaGrid.from_cutoff(fft_grid, bvec, 0.6, int(cpu_mesh_2x2.size), force_full_box=False)
    g_tables = g_grid.device_tables(cpu_mesh_2x2)

    rng = np.random.default_rng(314)
    theta_r = _make_random_sym5_theta_r(rng, 1, g_grid.n_r)
    th_g80 = _rbox_to_s2z_real_rows(theta_r, g_grid, cpu_mesh_2x2)
    th_sym_g80 = symmetrize_band_tail_theta_g(
        th_g80, sym, fft_grid, g_tables.g_int, g_tables.partner_loc,
        valid=g_tables.valid, mesh=cpu_mesh_2x2,
    )

    # Compute rank-local constant_field_rows on both unsymmetrized and symmetrized G-space tables.
    g_cart_all = g_grid.g_int_all.astype(np.float64) @ bvec
    lw = 1.2

    def _co_of(th_arr):
        th_np = np.asarray(th_arr)[:, 0]
        p_sz, n_loc = int(cpu_mesh_2x2.size), g_grid.n_2z_loc
        co_all = np.zeros((g_grid.n_2z_pad, 1, 3), dtype=np.float64)
        for r in range(p_sz):
            sl = slice(r * n_loc, (r + 1) * n_loc)
            t_loc = jnp.asarray(th_np[sl])
            co_loc = btf.constant_field_rows_g_local(
                t_loc[:, 0, 1], t_loc[:, :, 1], t_loc[:, :, 5], None,
                jnp.asarray(g_cart_all[sl]),
                jnp.asarray(g_grid.partner_loc_all[sl]),
                jnp.asarray(g_grid.valid_all[sl]),
                lw,
            )
            co_all[sl, 0] = np.asarray(co_loc)
        return jax.device_put(co_all, NamedSharding(cpu_mesh_2x2, P(("x", "y"), None, None)))

    co_raw = _co_of(th_g80)
    co_sym = _co_of(th_sym_g80)

    for alias_free in (False, True):
        c_raw = _compress_g_from_full80(th_g80, g_tables, cpu_mesh_2x2, alias_free=alias_free, co_g=co_raw)
        c_sym_after = symmetrize_band_tail_theta_g(
            c_raw, sym, fft_grid, g_tables.g_int, g_tables.partner_loc,
            valid=g_tables.valid, mesh=cpu_mesh_2x2,
        )
        c_sym_before = _compress_g_from_full80(
            th_sym_g80, g_tables, cpu_mesh_2x2, alias_free=alias_free, co_g=co_sym,
        )
        np.testing.assert_allclose(
            np.asarray(c_sym_after), np.asarray(c_sym_before), rtol=1e-13, atol=1e-13,
        )


# ---------------------------------------------------------------------------
# 3. Exact Frobenius adjoint <pull_g(A), B> == <A, theta_g(B)> & idempotence
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("exact_r_cart", [True, False])
@pytest.mark.parametrize("geom_name, geom_fn, fft_grid", [
    ("cubic_fd3m", _si_diamond_geometry, (8, 8, 8)),
    ("hex_p63mmc", _hex_hcp_p63mmc_geometry, (6, 6, 8)),
])
def test_frobenius_adjoint_and_idempotence_all_layouts(
    cpu_mesh_2x2, exact_r_cart, geom_name, geom_fn, fft_grid,
):
    """Exact <pull_g(A), B> == <A, theta_g(B)> (<1e-14) across full80/ch65/ch42 & both paths."""
    avec, atom_crys, atom_z = geom_fn()
    sym, bvec = _make_crystal_sym(avec, atom_crys, atom_z, exact_r_cart=exact_r_cart)
    g_grid = btf.S2ZetaGrid.from_cutoff(fft_grid, bvec, 0.5, int(cpu_mesh_2x2.size), force_full_box=False)
    g_tables = g_grid.device_tables(cpu_mesh_2x2)
    rng = np.random.default_rng(77 + int(exact_r_cart) + (0 if geom_name == "cubic_fd3m" else 10))
    n_pad = g_grid.n_2z_pad
    live_mask = g_grid.valid_all

    for layout, shape_tail in (("full80", (2, 5, 16)), ("ch65", (2, 65)), ("ch42", (2, 42))):
        a_np = rng.standard_normal((n_pad, *shape_tail))
        b_np = rng.standard_normal((n_pad, *shape_tail))
        a_np[~live_mask] = 0.0
        b_np[~live_mask] = 0.0
        sh = NamedSharding(cpu_mesh_2x2, P(("x", "y"), *(None,) * len(shape_tail)))
        a_dev = jax.device_put(a_np, sh)
        b_dev = jax.device_put(b_np, sh)
        scale = float(np.linalg.norm(a_np) * np.linalg.norm(b_np))

        for thr_bytes in (128 << 20, 0):
            pa = symmetrize_band_tail_pull_g(
                a_dev, sym, fft_grid, g_tables.g_int, g_tables.partner_loc,
                valid=g_tables.valid, mesh=cpu_mesh_2x2, ring_threshold_bytes=thr_bytes,
            )
            tb = symmetrize_band_tail_theta_g(
                b_dev, sym, fft_grid, g_tables.g_int, g_tables.partner_loc,
                valid=g_tables.valid, mesh=cpu_mesh_2x2, ring_threshold_bytes=thr_bytes,
            )
            lhs = float(np.sum(np.asarray(pa) * b_np))
            rhs = float(np.sum(a_np * np.asarray(tb)))
            assert abs(lhs - rhs) / scale < 1.0e-14, (
                f"Adjoint error {abs(lhs - rhs) / scale:.3e} on {geom_name} {layout} "
                f"(exact_r_cart={exact_r_cart}, thr={thr_bytes})"
            )

            # Idempotence on exact group
            if exact_r_cart:
                tb2 = symmetrize_band_tail_theta_g(
                    tb, sym, fft_grid, g_tables.g_int, g_tables.partner_loc,
                    valid=g_tables.valid, mesh=cpu_mesh_2x2, ring_threshold_bytes=thr_bytes,
                )
                pa2 = symmetrize_band_tail_pull_g(
                    pa, sym, fft_grid, g_tables.g_int, g_tables.partner_loc,
                    valid=g_tables.valid, mesh=cpu_mesh_2x2, ring_threshold_bytes=thr_bytes,
                )
                np.testing.assert_allclose(np.asarray(tb2), np.asarray(tb), rtol=1e-13, atol=1e-13)
                np.testing.assert_allclose(np.asarray(pa2), np.asarray(pa), rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 4. Fast path vs forced ring-ppermute path parity + Jaxpr collective audit
# ---------------------------------------------------------------------------

def test_fast_vs_ring_path_bit_exact_integer_and_fp64_parity(cpu_mesh_2x2, cpu_mesh_1x1):
    """Exact bit-for-bit equality on integer symmorphic O_h & 1x1, and <1e-14 on general fp64."""
    # (A) Symmorphic simple cubic O_h with exact integer-valued inputs:
    # all O_s, D2(O_s), and phases are exact integers, so addition order is 0-ULP bit-exact!
    avec_sc, atoms_sc, z_sc = _simple_cubic_oh_geometry()
    fft_sc = (6, 6, 6)
    sym_sc, bvec_sc = _make_crystal_sym(avec_sc, atoms_sc, z_sc, exact_r_cart=True)
    g_sc = btf.S2ZetaGrid.from_cutoff(fft_sc, bvec_sc, 1.0, int(cpu_mesh_2x2.size), force_full_box=True)
    gt_sc = g_sc.device_tables(cpu_mesh_2x2)
    rng = np.random.default_rng(2026)

    for layout, shape_tail in (("full80", (2, 5, 16)), ("ch65", (2, 65)), ("ch42", (2, 42))):
        # Multiples of 48 keep every average exact in IEEE 754 float64!
        arr_int = (48 * rng.integers(-4, 5, size=(g_sc.n_2z_pad, *shape_tail))).astype(np.float64)
        sh = NamedSharding(cpu_mesh_2x2, P(("x", "y"), *(None,) * len(shape_tail)))
        arr_dev = jax.device_put(arr_int, sh)

        for fn in (symmetrize_band_tail_theta_g, symmetrize_band_tail_pull_g):
            out_fast = fn(
                arr_dev, sym_sc, fft_sc, gt_sc.g_int, gt_sc.partner_loc,
                valid=gt_sc.valid, mesh=cpu_mesh_2x2, ring_threshold_bytes=128 << 20,
            )
            out_ring = fn(
                arr_dev, sym_sc, fft_sc, gt_sc.g_int, gt_sc.partner_loc,
                valid=gt_sc.valid, mesh=cpu_mesh_2x2, ring_threshold_bytes=0,
            )
            # Mixed threshold: puts small multiplets on fast path and large multiplets on ring path.
            mid_thr = 16 * g_sc.n_2z_pad * 8
            out_mixed = fn(
                arr_dev, sym_sc, fft_sc, gt_sc.g_int, gt_sc.partner_loc,
                valid=gt_sc.valid, mesh=cpu_mesh_2x2, ring_threshold_bytes=mid_thr,
            )
            np.testing.assert_array_equal(np.asarray(out_fast), np.asarray(out_ring))
            np.testing.assert_array_equal(np.asarray(out_fast), np.asarray(out_mixed))

    # (B) Non-symmorphic hexagonal C6 on anisotropic even grid (6, 6, 8) with general float64:
    avec_h, atoms_h, z_h = _hex_hcp_p63mmc_geometry()
    fft_h = (6, 6, 8)
    sym_h, bvec_h = _make_crystal_sym(avec_h, atoms_h, z_h, exact_r_cart=True)
    g_h4 = btf.S2ZetaGrid.from_cutoff(fft_h, bvec_h, 0.6, int(cpu_mesh_2x2.size), force_full_box=False)
    gt_h4 = g_h4.device_tables(cpu_mesh_2x2)
    for layout, shape_tail in (("full80", (2, 5, 16)), ("ch65", (2, 65)), ("ch42", (2, 42))):
        arr = rng.standard_normal((g_h4.n_2z_pad, *shape_tail))
        arr[~g_h4.valid_all] = 0.0
        sh = NamedSharding(cpu_mesh_2x2, P(("x", "y"), *(None,) * len(shape_tail)))
        arr_dev = jax.device_put(arr, sh)
        for fn in (symmetrize_band_tail_theta_g, symmetrize_band_tail_pull_g):
            out_fast = fn(
                arr_dev, sym_h, fft_h, gt_h4.g_int, gt_h4.partner_loc,
                valid=gt_h4.valid, mesh=cpu_mesh_2x2, ring_threshold_bytes=128 << 20,
            )
            out_ring = fn(
                arr_dev, sym_h, fft_h, gt_h4.g_int, gt_h4.partner_loc,
                valid=gt_h4.valid, mesh=cpu_mesh_2x2, ring_threshold_bytes=0,
            )
            np.testing.assert_allclose(
                np.asarray(out_fast), np.asarray(out_ring), rtol=1e-14, atol=1e-14,
            )

    # (C) On 1x1 mesh, fast and ring paths execute identical single-shard accumulation (0.0 exact).
    g_h1 = btf.S2ZetaGrid.from_cutoff(fft_h, bvec_h, 0.6, int(cpu_mesh_1x1.size), force_full_box=False)
    gt_h1 = g_h1.device_tables(cpu_mesh_1x1)
    arr1 = rng.standard_normal((g_h1.n_2z_pad, 1, 42))
    arr1_dev = jax.device_put(arr1, NamedSharding(cpu_mesh_1x1, P(("x", "y"), None, None)))
    f1 = symmetrize_band_tail_theta_g(
        arr1_dev, sym_h, fft_h, gt_h1.g_int, gt_h1.partner_loc,
        valid=gt_h1.valid, mesh=cpu_mesh_1x1, ring_threshold_bytes=128 << 20,
    )
    r1 = symmetrize_band_tail_theta_g(
        arr1_dev, sym_h, fft_h, gt_h1.g_int, gt_h1.partner_loc,
        valid=gt_h1.valid, mesh=cpu_mesh_1x1, ring_threshold_bytes=0,
    )
    np.testing.assert_array_equal(np.asarray(f1), np.asarray(r1))


def test_ring_path_emits_ppermute_and_zero_all_gather(cpu_mesh_2x2):
    """Structural StableHLO/HLO audit: fast path uses all_gather; ring path uses ppermute with 0 all_gather."""
    n_pad = 32
    n_sp = 6
    sh_3d = NamedSharding(cpu_mesh_2x2, P(("x", "y"), None, None))
    sh_2d = NamedSharding(cpu_mesh_2x2, P(("x", "y"), None))
    sh_1d = NamedSharding(cpu_mesh_2x2, P(("x", "y"),))
    rep = NamedSharding(cpu_mesh_2x2, P())

    args = (
        jax.ShapeDtypeStruct((n_pad, 1, 42), jnp.float64, sharding=sh_3d),
        jax.ShapeDtypeStruct((n_pad, 3), jnp.int32, sharding=sh_2d),
        jax.ShapeDtypeStruct((n_pad,), jnp.int32, sharding=sh_1d),
        jax.ShapeDtypeStruct((n_pad,), jnp.bool_, sharding=sh_1d),
        jax.ShapeDtypeStruct((3,), jnp.int32, sharding=rep),
        jax.ShapeDtypeStruct((n_sp, 3, 3), jnp.int32, sharding=rep),
        jax.ShapeDtypeStruct((n_sp, 3), jnp.int32, sharding=rep),
        jax.ShapeDtypeStruct((n_sp, 3, 3), jnp.float64, sharding=rep),
        jax.ShapeDtypeStruct((n_sp, 6, 6), jnp.float64, sharding=rep),
    )

    n_mult = len(_BT_G_MULTIPLETS["ch42"])
    fast_prog = _band_tail_sym_g_program(cpu_mesh_2x2, "ch42", False, (False,) * n_mult)
    ring_prog = _band_tail_sym_g_program(cpu_mesh_2x2, "ch42", False, (True,) * n_mult)

    fast_hlo = fast_prog.lower(*args).as_text("hlo")
    ring_hlo = ring_prog.lower(*args).as_text("hlo")

    assert "all-gather" in fast_hlo
    assert "collective-permute" not in fast_hlo
    assert "collective-permute" in ring_hlo
    assert "all-gather" not in ring_hlo


# ---------------------------------------------------------------------------
# 5. Short-circuit, host NumPy inputs, and validation errors
# ---------------------------------------------------------------------------

def test_identity_short_circuit_and_validation(cpu_mesh_2x2):
    sym_id = SimpleNamespace(
        sym_matrices=np.eye(3, dtype=np.int32)[None],
        translations=np.zeros((1, 3), dtype=np.float64),
    )
    sh = NamedSharding(cpu_mesh_2x2, P(("x", "y"), None, None))
    arr = jax.device_put(np.arange(16 * 1 * 42, dtype=np.float64).reshape(16, 1, 42), sh)
    g_int = np.zeros((16, 3), dtype=np.int32)
    partner = np.tile(np.arange(4, dtype=np.int32), 4)

    assert symmetrize_band_tail_theta_g(arr, sym_id, (4, 4, 4), g_int, partner, mesh=cpu_mesh_2x2) is arr
    assert symmetrize_band_tail_pull_g(arr, sym_id, (4, 4, 4), g_int, partner, mesh=cpu_mesh_2x2) is arr

    # Complex input refused
    with pytest.raises(TypeError, match="complex"):
        symmetrize_band_tail_theta_g(arr.astype(jnp.complex128), sym_id, (4, 4, 4), g_int, partner)
    # Invalid channel layout refused
    bad_ch = jax.device_put(np.zeros((16, 1, 37), dtype=np.float64), sh)
    with pytest.raises(ValueError, match="shape"):
        symmetrize_band_tail_theta_g(bad_ch, sym_id, (4, 4, 4), g_int, partner)
    # Non-divisible n_2z_pad refused
    bad_n = np.zeros((15, 1, 42), dtype=np.float64)
    with pytest.raises(ValueError, match="multiple of mesh.size"):
        symmetrize_band_tail_theta_g(bad_n, sym_id, (4, 4, 4), np.zeros((15, 3), np.int32),
                                     np.zeros((15,), np.int32), mesh=cpu_mesh_2x2)
    # Negative ring_threshold_bytes refused
    with pytest.raises(ValueError, match="ring_threshold_bytes"):
        symmetrize_band_tail_theta_g(arr, sym_id, (4, 4, 4), g_int, partner, ring_threshold_bytes=-1)
    # Missing mesh with host NumPy inputs refused
    with pytest.raises(ValueError, match="mesh"):
        symmetrize_band_tail_theta_g(np.zeros((16, 1, 42)), sym_id, (4, 4, 4), g_int, partner)
