"""Phase 10 Lane 5 unit tests: symmetry_maps, kmeans_isdf, and sketch_select optimizations.

Covers mathematical parity (< 1e-13 or bit-exact) AND structural properties
(no K=3 dot_general, lax.scan HLO in _device_group_average, no permanent GPU
pullback cache, no (P, n_sym) tie_mask in Lloyd, O(1)-in-n_sym HLO, orbit-reduced
k-means++ init, canonical cache reuse, lax.while_loop early exit in sketch_select).
"""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from lxkit import device_put_process_local, placement_cache_stats
from symmetry_maps import SymMaps, orbit_syms, maps as sym_maps
from symmetry_maps.density_symmetry_check import (
    _TRSEvidence,
    _periodic_max_delta,
    _plan_two_component_evidence,
    _theta_overlap,
)
from symmetry_maps.directed_edges import directed_edge_orbit_table
from centroid import kmeans_isdf as km
from centroid import sketch_select as ss


def _mesh_1x1():
    return Mesh(np.array(jax.local_devices()[:1]).reshape(1, 1), ("x", "y"))


def _mesh_2x2():
    devs = jax.local_devices()
    if len(devs) < 4:
        pytest.skip("requires 4 CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _d4h_group():
    """8-element D4h-like subgroup on a tetragonal/orthorhombic cell."""
    R_list = []
    for sx in (1, -1):
        for sy in (1, -1):
            R_list.append(np.diag([sx, sy, 1]))
            R_list.append(np.array([[0, sx, 0], [sy, 0, 0], [0, 0, 1]]))
    R = np.stack(R_list).astype(np.int64)
    Rinv = np.stack([np.rint(np.linalg.inv(m)).astype(np.int64) for m in R_list])
    tau = np.zeros((len(R_list), 3), dtype=np.float64)
    return R, Rinv, tau


def _nonsymmorphic_c4_group():
    """8-element C4z screw + glide space group commensurate with an (8, 8, 8) grid."""
    c4 = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
    inv_z = np.array([[1, 0, 0], [0, 1, 0], [0, 0, -1]], dtype=np.int64)
    R_list = []
    tau_list = []
    cur = np.eye(3, dtype=np.int64)
    for k in range(4):
        R_list.append(cur.copy())
        tau_list.append(np.array([0.0, 0.0, (k * 0.25) % 1.0]))
        R_list.append((inv_z @ cur).copy())
        tau_list.append(np.array([0.5, 0.5, ((-k) * 0.25) % 1.0]))
        cur = c4 @ cur
    R = np.stack(R_list)
    Rinv = np.stack([np.rint(np.linalg.inv(m)).astype(np.int64) for m in R_list])
    tau = np.stack(tau_list)
    return R, Rinv, tau


# ─────────────────────────────────────────────────────────────────────────
# 1. orbit_syms.py
# ─────────────────────────────────────────────────────────────────────────

def test_r_action_forward_one_parity_and_no_dot_general():
    rng = np.random.default_rng(101)
    pts_np = rng.random((50, 3))
    Rinv_np = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]], dtype=np.int64)
    tau_np = np.array([0.25, 0.5, 0.125], dtype=np.float64)

    for wrap in (False, True):
        ref = pts_np @ Rinv_np.T + tau_np
        if wrap:
            ref = ref % 1.0
        # NumPy path
        got_np = orbit_syms.r_action_forward_one(pts_np, Rinv_np, tau_np, wrap=wrap)
        assert isinstance(got_np, np.ndarray)
        np.testing.assert_allclose(got_np, ref, rtol=0.0, atol=1e-15)
        # 1D vector path
        got_1d = orbit_syms.r_action_forward_one(pts_np[0], Rinv_np, tau_np, wrap=wrap)
        np.testing.assert_allclose(got_1d, ref[0], rtol=0.0, atol=1e-15)
        # JAX path
        pts_j = jnp.asarray(pts_np)
        Rinv_j = jnp.asarray(Rinv_np)
        tau_j = jnp.asarray(tau_np)
        got_j = orbit_syms.r_action_forward_one(pts_j, Rinv_j, tau_j, wrap=wrap)
        np.testing.assert_allclose(np.asarray(got_j), ref, rtol=0.0, atol=1e-15)

    # Verify zero dot_general primitives in JAXPR
    jaxpr = jax.make_jaxpr(
        lambda p, r, t: orbit_syms.r_action_forward_one(p, r, t, wrap=False)
    )(jnp.asarray(pts_np), jnp.asarray(Rinv_np), jnp.asarray(tau_np))
    prims = [eq.primitive.name for eq in jaxpr.jaxpr.eqns]
    assert "dot_general" not in prims


def test_project_polar_fft_field_device_scan_matches_host_and_no_perm_cache():
    assert not hasattr(orbit_syms, "_DEVICE_PULLBACKS")
    assert not hasattr(orbit_syms, "_device_pullback")

    # 3-fold C3z screw group on (6, 6, 4) grid with unitary + antiunitary rows
    rot = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]], dtype=np.int64)
    powers = (np.eye(3, dtype=np.int64), rot, rot @ rot)
    spatial = np.asarray([m for _ in range(4) for m in powers], dtype=np.int64)
    translations = np.asarray(
        [[0.0, 0.0, j / 4.0] for j in range(4) for _ in powers],
        dtype=np.float64,
    ) * (2.0 * np.pi)
    n_sp = spatial.shape[0]
    avec = np.array([[1.0, 0.0, 0.0], [-0.5, np.sqrt(3) / 2, 0.0], [0.0, 0.0, 2.0]])
    A = avec.T
    Ainv = np.linalg.inv(A)
    # Forward polar Cartesian action for spatial rows: A @ inv(S) @ A^-1; antiunitary flips sign (time-odd)
    R_cart_sp = np.stack([A @ np.linalg.inv(S) @ Ainv for S in spatial])
    R_cart_all = np.concatenate([R_cart_sp, -R_cart_sp], axis=0)

    sym = SimpleNamespace(
        sym_matrices=spatial,
        translations=translations,
        active_symmetry_rows=np.arange(2 * n_sp, dtype=np.int32),
        cartesian_action=lambda rows, axial=False, time_odd=True: R_cart_all[np.asarray(rows)],
    )

    rng = np.random.default_rng(202)
    for is_complex in (False, True):
        field_np = rng.standard_normal((3, 6, 6, 4))
        if is_complex:
            field_np = field_np + 1j * rng.standard_normal((3, 6, 6, 4))
        host_res = orbit_syms.project_polar_fft_field(field_np, sym)
        dev_res = orbit_syms.project_polar_fft_field(jnp.asarray(field_np), sym)

        np.testing.assert_allclose(
            np.asarray(dev_res.field), host_res.field, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            dev_res.relative_movement, host_res.relative_movement, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            dev_res.relative_residual, host_res.relative_residual, rtol=1e-12, atol=1e-13)
        assert dev_res.n_symmetry_rows == host_res.n_symmetry_rows == 2 * n_sp

    # Confirm _device_group_average uses lax.scan (not unrolled Python loop)
    fn = orbit_syms._device_group_average((6, 6, 4))
    flat_j = jnp.zeros((3, 6 * 6 * 4), dtype=jnp.complex128)
    coeffs_j = jnp.zeros((2 * n_sp, 3, 3), dtype=jnp.int32)
    shifts_j = jnp.zeros((2 * n_sp, 3), dtype=jnp.int32)
    anti_j = jnp.zeros((2 * n_sp,), dtype=bool)
    rots_j = jnp.zeros((2 * n_sp, 3, 3), dtype=jnp.float64)
    hlo = fn.lower(flat_j, coeffs_j, shifts_j, anti_j, rots_j).as_text()
    assert "while(" in hlo or "scan" in hlo.lower()


def test_min_image_residual_packed_int64_parity():
    rng = np.random.default_rng(303)
    cent = rng.random((80, 3))
    # Include exact hits, near-zero-wrap hits, duplicates, and genuine misses
    cent[5] = cent[2] + np.array([1e-9, -1e-9, 0.0])
    images = np.concatenate([
        cent[:30] + rng.uniform(-1e-8, 1e-8, size=(30, 3)),
        (cent[30:50] + np.array([1.0, -1.0, 0.0])) % 1.0,
        rng.random((25, 3)),
    ], axis=0)

    got = orbit_syms._min_image_residual(images, cent)
    # Naive reference
    d = images[:, None, :] - cent[None, :, :]
    d -= np.rint(d)
    ref = np.sqrt((d * d).sum(axis=-1)).min(axis=1)
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-14)
    assert orbit_syms._min_image_residual(np.zeros((0, 3)), cent).size == 0


# ─────────────────────────────────────────────────────────────────────────
# 2. maps.py, density_symmetry_check.py, directed_edges.py
# ─────────────────────────────────────────────────────────────────────────

def test_validate_atomic_symmetries_ckdtree_parity():
    sym = SymMaps.__new__(SymMaps)
    R, Rinv, tau = _nonsymmorphic_c4_group()
    rng = np.random.default_rng(404)

    # Build a valid multi-species crystal closed under the nonsymmorphic group,
    # including atoms right on the 0/1 boundary.
    seeds = np.array([
        [0.0, 0.0, 0.0],
        [0.13, 0.27, 0.08],
        [0.9999999, 0.5, 0.12],
    ])
    species_seeds = [1, 2, 1]
    coords, types = [], []
    for pos, sp in zip(seeds, species_seeds):
        imgs = (pos[None, :] @ Rinv.transpose(0, 2, 1) + tau) % 1.0
        for p in imgs.reshape(-1, 3):
            if not any(
                np.max(np.abs((p - q) - np.round(p - q))) < 1e-5
                for q, t in zip(coords, types) if t == sp
            ):
                coords.append(p)
                types.append(sp)
    atom_crys = np.asarray(coords, dtype=np.float64)
    atom_types = np.asarray(types, dtype=np.int32)
    wfn_ok = SimpleNamespace(
        atom_crys=atom_crys,
        atom_types=atom_types,
        ntran=len(R),
        sym_matrices=R,
        translations=tau * (2.0 * np.pi),
    )
    assert sym.validate_atomic_symmetries(wfn_ok, tol=1e-6) == []

    # Break symmetry by perturbing one atom and verify exact first-failing match
    broken_crys = atom_crys.copy()
    broken_crys[3] = (broken_crys[3] + np.array([0.07, 0.0, 0.0])) % 1.0
    wfn_bad = SimpleNamespace(
        atom_crys=broken_crys,
        atom_types=atom_types,
        ntran=len(R),
        sym_matrices=R,
        translations=tau * (2.0 * np.pi),
    )
    got_fail = sym.validate_atomic_symmetries(wfn_bad, tol=1e-6)

    # Reference O(n_sym * N^2)
    ref_fail = []
    for sym_idx in range(len(R)):
        rot = np.rint(np.linalg.inv(R[sym_idx])).astype(np.int64)
        t = tau[sym_idx]
        avail = list(range(len(broken_crys)))
        for atom_idx, pos in enumerate(broken_crys):
            tr = sym._wrap_to_bz(rot @ pos + t)
            same = [j for j in avail if atom_types[j] == atom_types[atom_idx]]
            m = np.max(np.abs(sym._periodic_delta(broken_crys[same], tr)), axis=1)
            best = int(np.argmin(m))
            if m[best] > 1e-6:
                ref_fail.append(
                    f"sym {sym_idx}: atom {atom_idx} maps to {tr.tolist()} "
                    "with no unique same-species match"
                )
                break
            avail.remove(same[best])
    assert got_fail == ref_fail and len(got_fail) > 0


def test_find_irreducible_bz_points_vectorized_bit_exact():
    R, _, _ = _d4h_group()
    Smk = np.concatenate([R, -R], axis=0)
    kg = np.array([6, 6, 4], dtype=np.int64)
    ix, iy, iz = np.meshgrid(
        np.arange(kg[0]), np.arange(kg[1]), np.arange(kg[2]), indexing="ij")
    full = np.stack([ix.ravel(), iy.ravel(), iz.ravel()], axis=1)

    # Branch 1: irr_kgrid_int is None
    irr_idx, sym_idx, irr_out = sym_maps.find_irreducible_bz_points(full, Smk)
    for iq in range(full.shape[0]):
        img = (Smk[sym_idx[iq]] @ irr_out[irr_idx[iq]]) % kg
        np.testing.assert_array_equal(img, full[iq])
        # Verify lowest sym_idx
        for s in range(int(sym_idx[iq])):
            assert not np.array_equal((Smk[s] @ irr_out[irr_idx[iq]]) % kg, full[iq])

    # Branch 2: explicit irr_kgrid_int WITH duplicate-orbit entries to test exact
    # (highest ikbar, lowest sym) tie-breaking!
    irr_with_dup = np.concatenate([irr_out, irr_out[:3]], axis=0)
    irr_idx2, sym_idx2, _ = sym_maps.find_irreducible_bz_points(
        full, Smk, irr_kgrid_int=irr_with_dup)

    # Exact naive reference matching original loop
    def _key(qs):
        return (qs[..., 0] * kg[1] + qs[..., 1]) * kg[2] + qs[..., 2]

    full_keys = _key(full)
    irr_imgs = np.einsum("sij,qj->sqi", Smk, irr_with_dup % kg[None, :]) % kg[None, None, :]
    irr_keys = _key(irr_imgs)
    ref_irr = np.full(full.shape[0], -1, dtype=np.int32)
    ref_sym = np.full(full.shape[0], -1, dtype=np.int32)
    for iq in range(full.shape[0]):
        for ikbar in range(irr_with_dup.shape[0]):
            hits = np.where(irr_keys[:, ikbar] == full_keys[iq])[0]
            if hits.size > 0:
                ref_irr[iq] = ikbar
                ref_sym[iq] = int(hits[0])
    np.testing.assert_array_equal(irr_idx2, ref_irr)
    np.testing.assert_array_equal(sym_idx2, ref_sym)


def test_unfold_isdf_one_leg_vectorized_cached_and_traced():
    mesh = _mesh_1x1()
    R, Rinv, tau = _nonsymmorphic_c4_group()
    Smk = np.concatenate([R, -R], axis=0)
    kgrid = np.array([2, 2, 2], dtype=np.int64)
    ix, iy, iz = np.meshgrid(np.arange(2), np.arange(2), np.arange(2), indexing="ij")
    q_full_int = np.stack([ix.ravel(), iy.ravel(), iz.ravel()], axis=1)
    irr_idx_q, sym_idx_q, q_irr_int = sym_maps.find_irreducible_bz_points(q_full_int, Smk)
    q_irr_frac = sym_maps.bgw_integer_q_to_fractional(q_irr_int, kgrid)

    # Minimal 4-centroid closed set on (4, 4, 4) grid: identity-like closure
    fft_grid = np.array([4, 4, 4], dtype=np.int64)
    seed_pts = np.array([[0.0, 0.0, 0.0]])
    c_frac, _ = orbit_syms.unfold_orbit_unique_with_id(seed_pts, Rinv, tau)
    c_idx = np.rint(c_frac * fft_grid[None, :]).astype(np.int64) % fft_grid[None, :]
    perm_sp, L_sp = orbit_syms.centroid_source_map_and_wrap(
        c_idx, R, tau * (2.0 * np.pi), fft_grid)
    perm_all = np.concatenate([perm_sp, perm_sp], axis=0)
    L_all = np.concatenate([L_sp, L_sp], axis=0)
    n_mu = c_idx.shape[0]
    n_q_irr = q_irr_int.shape[0]

    sym = SimpleNamespace(
        sym_matrices=R,
        sym_mats_k=Smk,
        translations=tau * (2.0 * np.pi),
        kvecs_asints=q_full_int,
        q_irr_kgrid_int=q_irr_int,
        irr_idx_q=irr_idx_q,
    )
    rng = np.random.default_rng(505)
    zeta_np = rng.standard_normal((n_q_irr, n_mu)) + 1j * rng.standard_normal((n_q_irr, n_mu))
    zeta_dev = device_put_process_local(zeta_np, NamedSharding(mesh, P(None, "x")))
    src_gvec = np.zeros((n_q_irr, 3), dtype=np.int32)

    # Reference unfold on host
    q_full_frac = sym_maps.bgw_integer_q_to_fractional(q_full_int, kgrid)
    ref = np.empty((q_full_int.shape[0], n_mu), dtype=np.complex128)
    for iq in range(q_full_int.shape[0]):
        s = int(sym_idx_q[iq])
        p = int(irr_idx_q[iq])
        s_sp = s % len(R)
        ph_tau = sym_maps.tau_phase_row(R[s_sp], tau[s_sp] * 2 * np.pi, q_irr_frac[p][None, :])
        t_val = 1.0 if ph_tau is None else ph_tau[0]
        qL = L_all[s] @ q_irr_frac[p]
        val = t_val * np.exp(-2j * np.pi * qL) * zeta_np[p, perm_all[s]]
        ref[iq] = np.conj(val) if s >= len(R) else val

    before = placement_cache_stats()["hits"]
    out1 = sym_maps.unfold_isdf_one_leg(
        zeta_dev, sym=sym, sym_idx=sym_idx_q, sym_perm=perm_all, L_table=L_all,
        q_irr_frac=q_irr_frac, kgrid=kgrid, mesh_xy=mesh,
        component_action="scalar", source_gvec_components=src_gvec,
    )
    out2 = sym_maps.unfold_isdf_one_leg(
        zeta_dev, sym=sym, sym_idx=sym_idx_q, sym_perm=perm_all, L_table=L_all,
        q_irr_frac=q_irr_frac, kgrid=kgrid, mesh_xy=mesh,
        component_action="scalar", source_gvec_components=src_gvec,
    )
    after = placement_cache_stats()["hits"]
    assert after > before, "eager unfold_isdf_one_leg should hit device_put_process_local_cached"
    np.testing.assert_allclose(np.asarray(out1), ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(out2), ref, rtol=1e-13, atol=1e-13)

    # Also verify tracer-safe execution under outer jax.jit
    @jax.jit
    def wrapped(z):
        return sym_maps.unfold_isdf_one_leg(
            z, sym=sym, sym_idx=sym_idx_q, sym_perm=perm_all, L_table=L_all,
            q_irr_frac=q_irr_frac, kgrid=kgrid, mesh_xy=mesh,
            component_action="scalar", source_gvec_components=src_gvec,
        )

    out_jit = wrapped(zeta_dev)
    np.testing.assert_allclose(np.asarray(out_jit), ref, rtol=1e-13, atol=1e-13)


def test_mix_lorentz_blocks_keys_fused_eager_and_jitted():
    mesh = _mesh_1x1()
    rng = np.random.default_rng(606)
    nq, m = 4, 6
    act = np.zeros((nq, 4, 4), dtype=np.float64)
    act[:, 0, 0] = 1.0
    act[:, 1:, 1:] = rng.standard_normal((nq, 3, 3))
    sym = SimpleNamespace(lorentz_action=lambda rows: act[rows])
    sym_idx = np.arange(nq, dtype=np.int32)

    blocks_h = {
        (a, b): rng.standard_normal((nq, m, m)) + 1j * rng.standard_normal((nq, m, m))
        for a in (1, 2, 3) for b in (1, 2, 3)
    }
    blocks_h[(0, 0)] = rng.standard_normal((nq, m, m)) + 1j * rng.standard_normal((nq, m, m))
    spec = NamedSharding(mesh, P(None, "x", "y"))
    blocks = {k: device_put_process_local(v, spec) for k, v in blocks_h.items()}

    # Partial keys in non-lex order + key from absent sector (0, 2)
    req_keys = [(3, 1), (1, 2), (0, 0), (0, 2), (2, 3)]
    got = sym_maps.mix_lorentz_blocks(
        blocks, sym=sym, sym_idx=sym_idx, mesh_xy=mesh, keys=req_keys)
    assert list(got.keys()) == [(3, 1), (1, 2), (0, 0), (2, 3)]

    for a, b in got:
        ref = sum(
            (act[:, a, c] * act[:, b, d])[:, None, None] * blocks_h[(c, d)]
            for (c, d) in blocks_h
            if (a == 0) == (c == 0) and (b == 0) == (d == 0)
        )
        np.testing.assert_allclose(np.asarray(got[(a, b)]), ref, rtol=1e-13, atol=1e-13)

    # Single-block streamed + outer jax.jit (as in response_bank._photon_mirror_mix)
    cc_keys = tuple((a, b) for a in (1, 2, 3) for b in (1, 2, 3))

    @jax.jit
    def mix_one(src):
        mixed = sym_maps.mix_lorentz_blocks(
            {(1, 2): src}, sym=sym, sym_idx=sym_idx, mesh_xy=mesh, keys=cc_keys)
        return tuple(mixed.values())

    res_tuple = mix_one(blocks[(1, 2)])
    assert len(res_tuple) == 9
    for (a, b), arr in zip(cc_keys, res_tuple):
        ref = (act[:, a, 1] * act[:, b, 2])[:, None, None] * blocks_h[(1, 2)]
        np.testing.assert_allclose(np.asarray(arr), ref, rtol=1e-13, atol=1e-13)


def test_density_symmetry_check_vectorized_evidence_and_theta_overlap():
    R, _, _ = _d4h_group()
    # Non-trivial k-point list with TRIM, raw-pairs, spatial-pairs, and near-0/1 wrap
    kpts = np.array([
        [0.0, 0.0, 0.0],
        [0.5, 0.0, 0.0],
        [0.25, 0.0, 0.0],
        [0.75, 0.0, 0.0],
        [0.125, 0.25, 0.0],
        [0.25, 0.875, 0.0],   # spatial partner of -k[4]
        [0.1, 0.3, 0.2],      # unmatched
    ], dtype=np.float64)
    weights = np.array([0.05, 0.1, 0.2, 0.2, 0.15, 0.15, 0.15])
    tol = 1e-7

    got = _plan_two_component_evidence(kpts, R, weights, max_k=0, tol=tol)

    # Exact naive triple-loop reference
    ref: list[_TRSEvidence] = []
    for i, ki in enumerate(kpts):
        raw = [j for j, kj in enumerate(kpts) if _periodic_max_delta(kj, -ki) < tol]
        if raw:
            j = int(raw[0])
            if j == i:
                ref.append(_TRSEvidence("trim", i, j))
            elif i < j:
                ref.append(_TRSEvidence("raw-pair", i, j))
            continue
        hit = None
        for j, kj in enumerate(kpts):
            for s, S in enumerate(R):
                if _periodic_max_delta(S @ kj, -ki) < tol:
                    hit = _TRSEvidence("spatial-pair", i, j, s)
                    break
            if hit is not None:
                break
        if hit is not None:
            ref.append(hit)
    prio = {"raw-pair": 0, "spatial-pair": 1, "trim": 2}
    ref.sort(key=lambda e: (
        -float(weights[e.source]), prio[e.kind], e.source,
        e.target_raw, -1 if e.spatial_op is None else e.spatial_op))
    assert got == ref

    # _theta_overlap parity against dict lookup
    rng = np.random.default_rng(707)
    ng_s, ng_t, nb = 250, 260, 4
    source_k = np.array([0.25, 0.5, 0.0])
    target_k = np.array([0.75, 0.5, 0.0])  # sum = [1, 1, 0]
    shift = np.array([1, 1, 0], dtype=np.int64)
    all_g = rng.integers(-12, 13, size=(400, 3), dtype=np.int64)
    all_g = np.unique(all_g, axis=0)
    source_g = all_g[:min(ng_s, len(all_g))]
    target_g = np.unique(
        np.concatenate([-source_g[:120] - shift[None, :], all_g[-80:]], axis=0),
        axis=0,
    )
    src = rng.standard_normal((nb, 2, len(source_g))) + 1j * rng.standard_normal((nb, 2, len(source_g)))
    dst = rng.standard_normal((nb, 2, len(target_g))) + 1j * rng.standard_normal((nb, 2, len(target_g)))

    got_ov = _theta_overlap(src, source_g, source_k, dst, target_g, target_k)
    # Reference dict lookup
    lut = {tuple(int(v) for v in g): i for i, g in enumerate(target_g)}
    ref_ov = np.zeros((nb, nb), dtype=np.complex128)
    for ig, g in enumerate(source_g):
        jg = lut.get(tuple(int(v) for v in (-g - shift)))
        if jg is not None:
            # Theta = i sigma_y K: (u, d) -> (conj(d), -conj(u))
            th_up = np.conj(src[:, 1, ig])
            th_dn = -np.conj(src[:, 0, ig])
            ref_ov += np.outer(np.conj(dst[:, 0, jg]), th_up) + np.outer(np.conj(dst[:, 1, jg]), th_dn)
    np.testing.assert_allclose(got_ov, ref_ov, rtol=1e-13, atol=1e-13)


def test_directed_edge_orbit_table_vectorized_parity():
    R, _, _ = _d4h_group()
    Smk = np.concatenate([R, -R], axis=0)
    kgrid = np.array([4, 4, 2], dtype=np.int64)
    ix, iy, iz = np.meshgrid(np.arange(4), np.arange(4), np.arange(2), indexing="ij")
    full = np.stack([ix.ravel(), iy.ravel(), iz.ravel()], axis=1)
    irr_idx, sym_idx, irr_out = sym_maps.find_irreducible_bz_points(full, Smk)
    src_full_ids = (irr_out[:, 0] * 8 + irr_out[:, 1] * 2 + irr_out[:, 2]).astype(np.int32)
    nk = full.shape[0]

    # Case 1: Incomplete source steps triggers exact PT-EDGE-INCOMPLETE refusal
    with pytest.raises(ValueError, match="PT-EDGE-INCOMPLETE"):
        directed_edge_orbit_table(
            kgrid=kgrid,
            kgrid_shift=np.zeros(3),
            sym_mats_k=Smk,
            irr_idx_k=irr_idx,
            sym_idx_k=sym_idx,
            source_full_ids=src_full_ids,
            source_steps=np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int32),
            n_sym_spatial=len(R),
        )

    # Case 2: Signed steps with D4h+TRS covers every full-BZ directed edge
    signed_steps = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.int32,
    )
    tbl_sym = directed_edge_orbit_table(
        kgrid=kgrid,
        kgrid_shift=np.zeros(3),
        sym_mats_k=Smk,
        irr_idx_k=irr_idx,
        sym_idx_k=sym_idx,
        source_full_ids=src_full_ids,
        source_steps=signed_steps,
        n_sym_spatial=len(R),
    )

    # Case 3: Identity group with positive-only source steps exercises BOTH
    # forward (reverse=False) and adjoint (reverse=True) branches!
    eye_mats = np.stack([np.eye(3, dtype=np.int64), -np.eye(3, dtype=np.int64)])
    pos_steps = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int32)
    tbl_rev = directed_edge_orbit_table(
        kgrid=kgrid,
        kgrid_shift=np.zeros(3),
        sym_mats_k=eye_mats,
        irr_idx_k=np.arange(nk, dtype=np.int32),
        sym_idx_k=np.zeros(nk, dtype=np.int32),
        source_full_ids=np.arange(nk, dtype=np.int32),
        source_steps=pos_steps,
        n_sym_spatial=1,
    )
    assert np.any(tbl_rev["reverse"]) and np.any(~tbl_rev["reverse"])

    for tbl, mats, s_steps in ((tbl_sym, Smk, signed_steps), (tbl_rev, eye_mats, pos_steps)):
        target_steps = tbl["target_steps"]
        assert tbl["source_row"].shape == (nk, target_steps.shape[0])
        for t in range(nk):
            for idir, _ in enumerate(target_steps):
                s = int(tbl["sym_idx"][t, idir])
                jdir = int(tbl["source_direction"][t, idir])
                rev = bool(tbl["reverse"][t, idir])
                src_start = int(tbl["stored_start_full"][t, idir])
                src_end = int(tbl["stored_end_full"][t, idir])
                end = int(tbl["target_end_full"][t, idir])
                s_vec = full[src_start]
                e_vec = full[src_end]
                assert np.array_equal((e_vec - s_vec) % kgrid, s_steps[jdir] % kgrid)
                mapped_start = (mats[s] @ s_vec) % kgrid
                mapped_end = (mats[s] @ e_vec) % kgrid
                if not rev:
                    assert np.array_equal(mapped_start, full[t])
                    assert np.array_equal(mapped_end, full[end])
                else:
                    assert np.array_equal(mapped_start, full[end])
                    assert np.array_equal(mapped_end, full[t])


# ─────────────────────────────────────────────────────────────────────────
# 3. kmeans_isdf.py & sketch_select.py
# ─────────────────────────────────────────────────────────────────────────

def test_kmeans_fused_notie_parity_and_hlo_properties():
    R_np, Rinv_np, tau_np = _nonsymmorphic_c4_group()
    R = jnp.asarray(R_np, dtype=jnp.int32)
    Rinv = jnp.asarray(Rinv_np, dtype=jnp.int32)
    tau = jnp.asarray(tau_np, dtype=jnp.float64)

    rng = np.random.default_rng(808)
    P_pts, n_rep = 96, 6
    positions = jnp.asarray(rng.random((P_pts, 3)), dtype=jnp.float64)
    reps = jnp.asarray(rng.random((n_rep, 3)), dtype=jnp.float64)
    # High-symmetry positions to stress multi-op ties!
    reps = reps.at[0].set(jnp.array([0.0, 0.0, 0.0]))
    reps = reps.at[1].set(jnp.array([0.5, 0.5, 0.25]))
    rho = jnp.asarray(rng.uniform(0.1, 2.0, size=(P_pts,)), dtype=jnp.float64)
    # Skew metric with len(offsets) > 1
    avec = np.array([[5.0, 0.0, 0.0], [1.5, 4.8, 0.0], [0.5, 0.8, 6.0]])
    metric = jnp.asarray(avec @ avec.T, dtype=jnp.float64)
    offsets = km.static_offsets(km.build_min_image_offsets(np.asarray(metric)))
    assert len(offsets) > 1

    # Compare fused no-tie-mask path vs explicit tie_mask reference
    labels_ref, best_d2_ref, tie_mask = km.assign_labels_orbit_chunked(
        positions, reps, metric, n_rep, c_block=4, offsets=offsets, Rinv=Rinv, tau=tau)
    labels_got, best_d2_got = km._assign_labels_orbit_nearest(
        positions, reps, metric, n_rep, c_block=4, offsets=offsets, Rinv=Rinv, tau=tau)
    np.testing.assert_array_equal(np.asarray(labels_got), np.asarray(labels_ref))
    np.testing.assert_allclose(np.asarray(best_d2_got), np.asarray(best_d2_ref), rtol=1e-14, atol=1e-14)

    packed_ref = km._orbit_local_update_packed(
        positions, reps, rho, labels_ref, tie_mask, n_rep, metric, offsets, R, Rinv, tau)
    packed_got = km._orbit_local_update_packed_fused(
        positions, reps, rho, labels_got, best_d2_got, n_rep, metric, offsets, R, Rinv, tau)
    np.testing.assert_allclose(np.asarray(packed_got), np.asarray(packed_ref), rtol=1e-13, atol=1e-13)

    # Check _orbit_finalize_update has no dot_general and matches canonicalize_orbit
    canon, mv_sq = km._orbit_finalize_update(
        reps, packed_got[:, :3], packed_got[:, 3], metric, offsets, Rinv, tau)
    ref_canon = orbit_syms.canonicalize_orbit(
        (reps + jnp.where(packed_got[:, 3:4] > 0,
                          packed_got[:, :3] / jnp.maximum(packed_got[:, 3:4], 1e-10),
                          0.0)) % 1.0,
        Rinv, tau)
    np.testing.assert_allclose(np.asarray(canon), np.asarray(ref_canon), rtol=0.0, atol=1e-15)

    # HLO / JAXPR invariants:
    # 1. Zero dot_general in _orbit_local_update_packed_fused and _finalize_update
    jp_upd = jax.make_jaxpr(
        lambda p, r, w, l, d, m, Rm, Rim, t: km._orbit_local_update_packed_fused(
            p, r, w, l, d, n_rep, m, offsets, Rm, Rim, t)
    )(positions, reps, rho, labels_got, best_d2_got, metric, R, Rinv, tau)
    assert "dot_general" not in str(jp_upd)
    jp_fin = jax.make_jaxpr(
        lambda c, swd, sw, m: km._finalize_update(c, swd, sw, m, offsets)
    )(reps, packed_got[:, :3], packed_got[:, 3], metric)
    assert "dot_general" not in str(jp_fin)

    # 2. _assign_labels_orbit_nearest HLO does NOT unroll n_sym (size independent of n_sym)
    hlo_2 = km._assign_labels_orbit_nearest.lower(
        positions, reps, metric, n_rep, c_block=4, offsets=offsets,
        Rinv=Rinv[:2], tau=tau[:2]).as_text()
    hlo_8 = km._assign_labels_orbit_nearest.lower(
        positions, reps, metric, n_rep, c_block=4, offsets=offsets,
        Rinv=Rinv, tau=tau).as_text()
    assert abs(len(hlo_8.splitlines()) - len(hlo_2.splitlines())) < 15


def test_kmeans_orbit_reduced_kpp_and_canonical_cache_reuse():
    mesh = _mesh_1x1()
    R, Rinv, tau = _d4h_group()
    grid = (6, 6, 4)
    # Build an orbit-invariant density
    km._GRID_ORBIT_CANONICAL_CACHE.clear()
    canon_first = km.grid_orbit_canonical(grid, Rinv, tau, R=R)
    assert not canon_first.flags.writeable
    # Calling again without R (as _restore_orbit_pool does) hits the exact cached object!
    canon_second = km.grid_orbit_canonical(grid, Rinv, tau)
    assert canon_second is canon_first

    rho = (1.0 + (canon_first % 7) * 0.3).reshape(grid)
    flat_idx, orb_w = km.grid_orbit_representatives(rho, Rinv, tau, R=R)
    assert flat_idx.size == 40 and flat_idx.size < rho.size // 3
    np.testing.assert_allclose(orb_w.sum(), rho.sum(), rtol=1e-14, atol=1e-14)

    # Confirm weighted_kmeans_jax passes the orbit-reduced set (n_logical == len(flat_idx))
    # directly into kmeans_pp_init (up to n_sym x speedup!)
    seen = {}
    orig_kpp = km.kmeans_pp_init

    def spy_kpp(*args, **kwargs):
        seen["n_logical"] = kwargs.get("n_logical")
        seen["pos_len"] = int(args[0].shape[0])
        return orig_kpp(*args, **kwargs)

    avec = np.diag([5.0, 5.0, 7.0])
    with patch.object(km, "kmeans_pp_init", side_effect=spy_kpp):
        labels, centroids, steps, mv_sq = km.weighted_kmeans_jax(
            avec, rho, N_c=4, max_steps=10, tolerance=1e-8, seed=42,
            mesh=mesh, mesh_axis=("x", "y"), init_method="kpp",
            R=R, Rinv=Rinv, tau=tau, return_labels=False, orbit_init=True,
        )
    assert labels is None
    assert seen["n_logical"] == flat_idx.size
    assert seen["pos_len"] == flat_idx.size
    assert centroids.shape == (4, 3)

    # Confirm _restore_orbit_pool also reuses the cached canonical array
    seed_coords = np.column_stack(np.unravel_index(
        np.flatnonzero(canon_first == flat_idx[0]), grid))
    with patch.object(km._sym, "fft_grid_pullback_perm",
                      side_effect=AssertionError("should hit canonical cache")):
        repaired = km._restore_orbit_pool(seed_coords, grid, rho, Rinv, tau, target=12)
    assert repaired.shape[0] <= 12 and repaired.shape[0] >= seed_coords.shape[0]


def test_sketch_select_while_loop_early_exit_and_vectorized_members():
    from tests.test_centroid_sketch_select_cpu import _numpy_group_order, _select

    mesh = _mesh_1x1()
    rng = np.random.default_rng(909)
    # Mix Wyckoff special positions (sizes 1, 2, 4) with general orbits (size 8)
    sizes = [1, 1, 2, 2, 4, 4, 8, 8, 8, 8]
    gid = np.repeat(np.arange(len(sizes), dtype=np.int32), sizes)
    rng.shuffle(gid)
    M = int(gid.size)
    n_groups = len(sizes)
    budget = 26
    r = ss.sketch_rows_default(budget)
    Y_host = rng.standard_normal((r, M)) + 1j * rng.standard_normal((r, M))

    # Exact greedy reference (n_slots=1, gamma=1.0)
    G_host = Y_host.conj().T @ Y_host
    piv_ref = _numpy_group_order(G_host, gid, budget)
    piv_got, rank_got, _, d_taken_got, *_ = _select(
        mesh, Y_host, gid, n_groups, budget, n_slots=1, gamma=1.0)
    assert rank_got == len(piv_ref)
    np.testing.assert_array_equal(piv_got, piv_ref)
    assert np.all(np.isfinite(d_taken_got)) and d_taken_got.size == len(piv_ref)

    # Multi-slot run also exercises heterogeneous early-exit across slots
    piv_m, rank_m, d_final_m, d_taken_m, *_ = _select(
        mesh, Y_host, gid, n_groups, budget, n_slots=4, gamma=0.75)
    assert piv_m.size <= budget and piv_m.size == np.unique(piv_m).size
    assert rank_m > 0 and np.all(np.isfinite(d_final_m))
