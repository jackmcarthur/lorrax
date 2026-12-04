"""Wave 9 Lane 2: Vectorized tetrahedron Fermi surface, deep-pair gate,
deterministic rank-0 safeguarded Newton-bisection E_F, and metallic Drude /
static-head deduplication.

Covers:
  (a) Vectorized & geometry-cached ``tetrahedron_delta_weights``: exact parity
      <= 1e-13 against the historical edge-polygon reference across degenerate
      corners, metallic bands, insulators, and 2D/3D grids; symmetric
      tie-breaker audit; >= 20x speedup on a 12x12x12 metallic grid.
  (b) ``intraband_pair_fraction`` deep-pair ``f_diff`` gate: rejects 30 kBT
      deep pairs while preserving exact Fermi-surface intraband ``phi`` and
      metallic sum rules (<= 1e-12) on ``tests/hsuite/fixture_na/WFN.h5``.
  (c) Deterministic host safeguarded Newton-bisection ``E_F``: <= 1e-14 parity
      vs 64-step bisection on FD and MP1 (clamped & unclamped), 0-ULP
      cross-rank determinism under simulated 1-ULP per-rank energy drift, and
      3x content-keyed memoization cache hits.
  (d) ``qsgw_head.py`` deduplication: single-pass Drude tensor (cell + spread +
      physical) reused by ``head_s_tensor_sharded``, ``minibz_coulomb_moment``
      LRU cache hits, and fused single-pass ``u = sum_s |psi|^2`` static wings
      + ``chi_FS`` + ``chi_FS - chi_FS^FD`` swap parity <= 1e-13 across 1x1 and
      2x2 meshes, full-BZ and parents-only storage, face and axis layouts.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import time

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]
NA_WFN_PATH = REPO_ROOT / "tests" / "hsuite" / "fixture_na" / "WFN.h5"


# ---------------------------------------------------------------------------
# Historical reference implementations (kept strictly inside tests for parity
# and benchmark comparisons).
# ---------------------------------------------------------------------------

_REF_VERTICES = np.asarray(
    ((0.0, 0.0, 0.0),
     (1.0, 0.0, 0.0),
     (0.0, 1.0, 0.0),
     (0.0, 0.0, 1.0)),
    dtype=np.float64,
)
_REF_EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))


def _ref_tetra_delta_vertex_weights(energy4, chemical_potential):
    """Original edge-intersection polygon reference for one tetrahedron."""
    energy = np.asarray(energy4, dtype=np.float64)
    mu = float(np.nextafter(float(chemical_potential), np.inf))
    if mu <= float(np.min(energy)) or mu >= float(np.max(energy)):
        return np.zeros(4, dtype=np.float64)
    gradient = energy[1:] - energy[0]
    gradient_norm = float(np.linalg.norm(gradient))
    if gradient_norm <= 1.0e-15:
        return np.zeros(4, dtype=np.float64)
    points = []
    barycentric = []
    for i, j in _REF_EDGES:
        di = mu - energy[i]
        dj = mu - energy[j]
        if di * dj >= 0.0:
            continue
        t = di / (energy[j] - energy[i])
        lam = np.zeros(4, dtype=np.float64)
        lam[i] = 1.0 - t
        lam[j] = t
        points.append((1.0 - t) * _REF_VERTICES[i] + t * _REF_VERTICES[j])
        barycentric.append(lam)
    if len(points) not in (3, 4):
        return np.zeros(4, dtype=np.float64)
    points = np.asarray(points, dtype=np.float64)
    barycentric = np.asarray(barycentric, dtype=np.float64)
    centroid = np.mean(points, axis=0)
    normal = gradient / gradient_norm
    u = points[0] - centroid
    u_norm = float(np.linalg.norm(u))
    if u_norm <= 1.0e-15:
        return np.zeros(4, dtype=np.float64)
    u /= u_norm
    v = np.cross(normal, u)
    angles = np.arctan2((points - centroid) @ v, (points - centroid) @ u)
    order = np.argsort(angles)
    points = points[order]
    barycentric = barycentric[order]
    result = np.zeros(4, dtype=np.float64)
    for i in range(1, len(points) - 1):
        area = 0.5 * float(np.linalg.norm(np.cross(
            points[i] - points[0], points[i + 1] - points[0])))
        result += (
            area / (3.0 * gradient_norm)
            * (barycentric[0] + barycentric[i] + barycentric[i + 1])
        )
    return result


def _ref_tetrahedron_delta_weights(energies_kn, kpoints_crystal, kgrid,
                                   chemical_potential, *, symmetry_matrices=None):
    """Original Python-loop reference for full-grid tetrahedron weights."""
    from gw.fermi_surface import (
        _TETRA_OFFSETS, _tetrahedron_decomposition_orbit, _uniform_grid_indices,
    )
    energies = np.asarray(energies_kn, dtype=np.float64)
    grid = np.asarray(kgrid, dtype=np.int64)
    nk_expected = int(np.prod(grid))
    indices = _uniform_grid_indices(kpoints_crystal, grid)
    grid_to_flat = np.full(tuple(grid), -1, dtype=np.int64)
    for flat, ijk in enumerate(indices):
        grid_to_flat[tuple(int(x) for x in ijk)] = flat
    decompositions = ((_TETRA_OFFSETS,) if symmetry_matrices is None else
                      _tetrahedron_decomposition_orbit(symmetry_matrices))
    weights = np.zeros_like(energies)
    cell_jacobian = 1.0 / (float(len(decompositions)) * float(nk_expected))
    bases = np.asarray(list(np.ndindex(*(int(x) for x in grid))),
                       dtype=np.int64).reshape(-1, 3)
    offsets = np.stack([o for d in decompositions for o in d])
    vertices = np.mod(bases[:, None, None, :] + offsets[None], grid)
    flat = grid_to_flat[vertices[..., 0], vertices[..., 1],
                        vertices[..., 2]].reshape(-1, 4)
    mu_edge = float(np.nextafter(float(chemical_potential), np.inf))
    for start in range(0, flat.shape[0], 4096):
        corner = energies[flat[start:start + 4096]]
        straddles = ((np.min(corner, axis=1) < mu_edge)
                     & (np.max(corner, axis=1) > mu_edge))
        for tet, band in zip(*np.nonzero(straddles)):
            vertex = flat[start + tet]
            local = _ref_tetra_delta_vertex_weights(
                energies[vertex, band], chemical_potential)
            np.add.at(weights, (vertex, band), cell_jacobian * local)
    return weights


def _ref_bisect_smearing(E, w, target, broadening, capacity, clamp_tol, family):
    """Reference 64-step bisection in float64."""
    from scipy.special import erf

    def values(mu):
        if family == "fd":
            u = (mu - E) / broadening
            pos = u >= 0.0
            en = np.exp(np.where(pos, -u, u))
            return np.where(pos, 1.0 / (1.0 + en), en / (1.0 + en))
        x = (E - mu) / (2.0 * broadening)
        gaus = np.exp(-x * x)
        corr = np.where(np.isfinite(x), x * gaus, 0.0)
        f = 0.5 * (1.0 - erf(x)) - corr / (2.0 * np.sqrt(np.pi))
        if clamp_tol > 0.0:
            f = np.where(np.abs(f) < clamp_tol, 0.0, f)
            f = np.where(np.abs(1.0 - f) < clamp_tol, 1.0, f)
        return f

    tail = (64.0 if family == "fd" else 16.0) * broadening
    lo = float(np.min(E)) - tail
    hi = float(np.max(E)) + tail
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        cnt = capacity * float(np.dot(w, np.sum(values(mid), axis=1)))
        if cnt < target:
            lo = mid
        else:
            hi = mid
    mu = 0.5 * (lo + hi)
    return mu, values(mu)


def _uniform_kgrid_crys(kgrid):
    axes = [np.arange(n, dtype=np.float64) / float(n) for n in kgrid]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return (grid + 0.5) % 1.0 - 0.5


def _meshes():
    out = [(Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y")), 4)]
    if len(jax.devices()) >= 4:
        out.append((Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y")), 4))
    return out


# ===========================================================================
# (a) Vectorized & cached tetrahedron_delta_weights + tie-breaker audit
# ===========================================================================

def test_tetrahedron_degenerate_corners_and_symmetry_audit():
    """Exact parity <= 1e-13 across all degenerate corners and exact PH symmetry."""
    import itertools
    from gw.fermi_surface import _tetra_delta_vertex_weights

    # Strict-interior cases covering every single degeneracy pattern & vertex order.
    strict_cases = [
        ((0.0, 0.2, 0.7, 1.0), 0.1),     # Case 1 generic
        ((0.0, 0.2, 0.7, 1.0), 0.2),     # mu == e1 boundary
        ((0.0, 0.2, 0.7, 1.0), 0.45),    # Case 2 generic
        ((0.0, 0.2, 0.7, 1.0), 0.7),     # mu == e2 boundary
        ((0.0, 0.2, 0.7, 1.0), 0.85),    # Case 3 generic
        ((0.0, 0.0, 0.6, 1.0), 0.3),     # e0 == e1 < mu < e2 < e3
        ((0.0, 0.0, 0.6, 1.0), 0.8),     # e0 == e1 < e2 < mu < e3
        ((0.0, 0.5, 0.5, 1.0), 0.25),    # e0 < mu < e1 == e2 < e3
        ((0.0, 0.5, 0.5, 1.0), 0.5),     # e0 < mu == e1 == e2 < e3
        ((0.0, 0.5, 0.5, 1.0), 0.75),    # e0 < e1 == e2 < mu < e3
        ((0.0, 0.4, 1.0, 1.0), 0.2),     # e0 < mu < e1 < e2 == e3
        ((0.0, 0.4, 1.0, 1.0), 0.7),     # e0 < e1 < mu < e2 == e3
        ((0.0, 0.0, 0.0, 1.0), 0.4),     # e0 == e1 == e2 < mu < e3
        ((0.0, 1.0, 1.0, 1.0), 0.6),     # e0 < mu < e1 == e2 == e3
        ((0.0, 0.0, 1.0, 1.0), 0.5),     # e0 == e1 < mu < e2 == e3
        ((0.5, 0.5, 0.5, 0.5), 0.5),     # all equal (flat) -> exact 0
        ((0.0, 0.1, 0.2, 0.3), -0.1),    # mu below e0 -> exact 0
        ((0.0, 0.1, 0.2, 0.3), 0.4),     # mu above e3 -> exact 0
    ]
    for e4, mu in strict_cases:
        ref = _ref_tetra_delta_vertex_weights(e4, mu)
        got = _tetra_delta_vertex_weights(e4, mu)
        np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-14)
        assert np.all(got >= 0.0)
        # Particle-hole symmetry: W(-E, -mu) == W(E, mu)
        flipped = _tetra_delta_vertex_weights([-x for x in e4], -mu)
        np.testing.assert_allclose(flipped, got, rtol=0.0, atol=1e-15)
        # Vertex permutation invariance
        for perm in itertools.permutations(range(4)):
            p = list(perm)
            got_p = _tetra_delta_vertex_weights([e4[i] for i in p], mu)
            np.testing.assert_allclose(got_p, got[p], rtol=0.0, atol=1e-15)

    # Coplanar face tie-breaker audit: E = (0, 0, 0, 1) vs (-1, 0, 0, 0) at mu = 0.
    # Historical nextafter(+inf) gave 1/6 on (0,0,0,1) and 0 on (-1,0,0,0),
    # breaking particle-hole symmetry; our symmetric midpoint limit gives
    # exact half-face weight 1/12 on each of the 3 face vertices for BOTH.
    w_lo = _tetra_delta_vertex_weights([0.0, 0.0, 0.0, 1.0], 0.0)
    w_hi = _tetra_delta_vertex_weights([-1.0, 0.0, 0.0, 0.0], 0.0)
    np.testing.assert_allclose(w_lo, [1.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0, 0.0],
                               rtol=0.0, atol=1e-15)
    np.testing.assert_allclose(w_hi, [0.0, 1.0 / 12.0, 1.0 / 12.0, 1.0 / 12.0],
                               rtol=0.0, atol=1e-15)
    # Exact bit-level particle-hole symmetry W(-E, -mu) == W(E, mu) on coplanar faces:
    np.testing.assert_array_equal(
        _tetra_delta_vertex_weights([0.0, 0.0, 0.0, 1.0], 0.0),
        _tetra_delta_vertex_weights([0.0, 0.0, 0.0, -1.0], 0.0),
    )


def test_tetrahedron_weights_parity_3d_2d_insulator_and_cache():
    """Exact parity <= 1e-13 across 3D cubic, 2D slab, and insulating grids + cache hit."""
    from gw.fermi_surface import (
        clear_tetrahedron_geometry_cache,
        tetrahedron_delta_weights,
        tetrahedron_geometry_cache_info,
    )
    from symmetry_maps import lattice_grid_point_group

    clear_tetrahedron_geometry_cache()

    # 3D metallic + insulating bands on a 6x6x6 grid with full cubic point group (48 ops)
    kgrid3 = (6, 6, 6)
    crys3 = _uniform_kgrid_crys(kgrid3)
    bvec3 = 2.0 * np.pi * np.eye(3)
    kcart3 = crys3 @ bvec3
    sym3 = lattice_grid_point_group(bvec3, kgrid3)
    e_metal = np.column_stack([
        np.sum(kcart3 * kcart3, axis=1) - 40.0,                       # deep valence (< mu)
        np.sum(kcart3 * kcart3, axis=1),                              # crossing band 1
        2.0 - 0.6 * np.sum(np.cos(2.0 * np.pi * crys3), axis=1),      # crossing band 2
        np.sum(kcart3 * kcart3, axis=1) + 25.0,                       # empty conduction (> mu)
    ])
    mu = 2.15
    ref3 = _ref_tetrahedron_delta_weights(e_metal, crys3, kgrid3, mu, symmetry_matrices=sym3)
    got3 = tetrahedron_delta_weights(e_metal, crys3, kgrid3, mu, symmetry_matrices=sym3)
    np.testing.assert_allclose(got3, ref3, rtol=1e-13, atol=1e-14)
    assert np.all(got3[:, 0] == 0.0) and np.all(got3[:, 3] == 0.0)
    info = tetrahedron_geometry_cache_info()
    assert info["misses"] == 1 and info["hits"] == 0

    # Second call with shifted mu hits cached geometry (no rebuild!)
    got3_b = tetrahedron_delta_weights(e_metal, crys3, kgrid3, mu + 0.13, symmetry_matrices=sym3)
    ref3_b = _ref_tetrahedron_delta_weights(e_metal, crys3, kgrid3, mu + 0.13, symmetry_matrices=sym3)
    np.testing.assert_allclose(got3_b, ref3_b, rtol=1e-13, atol=1e-14)
    info2 = tetrahedron_geometry_cache_info()
    assert info2["misses"] == 1 and info2["hits"] == 1

    # Insulator (mu deep inside gap) -> exact zeros
    got_ins = tetrahedron_delta_weights(e_metal[:, [0, 3]], crys3, kgrid3, 12.0,
                                        symmetry_matrices=sym3)
    np.testing.assert_array_equal(got_ins, np.zeros((crys3.shape[0], 2)))

    # 2D slab grid (8, 8, 1): repeated vertices along the 1-point z-axis
    kgrid2 = (8, 8, 1)
    crys2 = _uniform_kgrid_crys(kgrid2)
    bvec2 = np.diag([2.0 * np.pi, 2.0 * np.pi, 0.5])
    kcart2 = crys2 @ bvec2
    sym2 = lattice_grid_point_group(bvec2, kgrid2)
    e_2d = np.column_stack([
        np.sum(kcart2[:, :2] ** 2, axis=1),
        1.5 - 0.4 * (np.cos(2.0 * np.pi * crys2[:, 0])
                     + np.cos(2.0 * np.pi * crys2[:, 1])),
    ])
    ref2 = _ref_tetrahedron_delta_weights(e_2d, crys2, kgrid2, 1.35, symmetry_matrices=sym2)
    got2 = tetrahedron_delta_weights(e_2d, crys2, kgrid2, 1.35, symmetry_matrices=sym2)
    np.testing.assert_allclose(got2, ref2, rtol=1e-13, atol=1e-14)

    # Periodic plane-crossing DOS sum rule: E = 2*z on [0, 1) periodic? Use linear
    # cosine band E = cos(2*pi*kx) + cos(2*pi*ky) + cos(2*pi*kz) at exact mu = 0:
    # verify exact particle-hole symmetry W(-E, 0) == W(E, 0) on the full grid.
    e_tb = np.sum(np.cos(2.0 * np.pi * crys3), axis=1)[:, None]
    w_pos = tetrahedron_delta_weights(e_tb, crys3, kgrid3, 0.0, symmetry_matrices=sym3)
    w_neg = tetrahedron_delta_weights(-e_tb, crys3, kgrid3, 0.0, symmetry_matrices=sym3)
    np.testing.assert_allclose(w_pos, w_neg, rtol=0.0, atol=1e-14)


def test_tetrahedron_vectorized_speedup_12x12x12():
    """Vectorized tetrahedron_delta_weights is >= 20x faster than Python loop on 12^3."""
    from gw.fermi_surface import (
        clear_tetrahedron_geometry_cache,
        tetrahedron_delta_weights,
    )
    from symmetry_maps import lattice_grid_point_group

    kgrid = (12, 12, 12)
    crys = _uniform_kgrid_crys(kgrid)
    bvec = 2.0 * np.pi * np.eye(3)
    kcart = crys @ bvec
    sym = lattice_grid_point_group(bvec, kgrid)
    # 12 bands: 4 deep valence, 2 crossing E_F, 6 empty conduction
    r2 = np.sum(kcart * kcart, axis=1)
    bands = [r2 - 12.0 + 0.5 * i for i in range(4)]
    bands.append(r2)
    bands.append(2.5 - 0.7 * np.sum(np.cos(2.0 * np.pi * crys), axis=1))
    bands.extend([r2 + 10.0 + i for i in range(6)])
    energies = np.column_stack(bands)
    mu = 2.25

    t0 = time.perf_counter()
    ref = _ref_tetrahedron_delta_weights(energies, crys, kgrid, mu, symmetry_matrices=sym)
    t_ref = time.perf_counter() - t0

    clear_tetrahedron_geometry_cache()
    # Warm geometry cache once, then measure cached steady-state solve (also check cold!)
    t1 = time.perf_counter()
    got_cold = tetrahedron_delta_weights(energies, crys, kgrid, mu, symmetry_matrices=sym)
    t_cold = time.perf_counter() - t1

    t2 = time.perf_counter()
    got_warm = tetrahedron_delta_weights(energies, crys, kgrid, mu, symmetry_matrices=sym)
    t_warm = time.perf_counter() - t2

    np.testing.assert_allclose(got_cold, ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(got_cold, got_warm)
    speedup_cold = t_ref / max(t_cold, 1e-9)
    speedup_warm = t_ref / max(t_warm, 1e-9)
    assert speedup_cold >= 20.0, (
        f"cold speedup {speedup_cold:.1f}x < 20x (ref={t_ref*1e3:.2f}ms, cold={t_cold*1e3:.2f}ms)")
    assert speedup_warm >= 20.0, (
        f"warm speedup {speedup_warm:.1f}x < 20x (ref={t_ref*1e3:.2f}ms, warm={t_warm*1e3:.2f}ms)")


# ===========================================================================
# (b) Deep-pair f_diff gate in intraband_pair_fraction + Na fixture sum rules
# ===========================================================================

def test_intraband_pair_fraction_deep_pair_gate_and_na_fixture():
    """Gate rejects 30 kBT deep pairs while keeping exact FS phi & sum rules on Na."""
    from gw.degen_average import TOL_DEGENERACY_RY
    from gw.efermi import OCCUPATION_CLAMP_TOL_DEFAULT, OccupationState, fd_occupations
    from gw.fermi_surface import (
        FermiSurfaceIntraband,
        intraband_pair_fraction,
        metal_head_surface_weights,
    )
    from vcoul import CoulombGeometry, minibz_coulomb_moment
    from wfn_loader import WfnLoader

    # 1. Controlled 30 kBT deep-pair test (both below mu and above mu) vs
    #    Fe-like 7 kBT near-degeneracy.
    kT = 0.02
    mu = 0.0
    # Bands: [0,1] at -30 kBT (split by 1e-4 Ry), [2,3] at +30 kBT (split by 1e-4 Ry),
    # [4,5] at -7 kBT (Fe 4^3 near-degeneracy, split by 1.4e-5 Ry), [6,7] on E_F.
    e = np.array([[
        -30.0 * kT, -30.0 * kT + 1.0e-4,
        +30.0 * kT, +30.0 * kT + 1.0e-4,
        -7.0 * kT, -7.0 * kT + 1.4e-5,
        -1.0e-3, +1.0e-3,
    ]], dtype=np.float64)
    f = np.asarray(fd_occupations(e, mu, kT), dtype=np.float64)
    f_diff = f[:, None, :] - f[:, :, None]
    dE = e[:, :, None] - e[:, None, :]
    # Verify IEEE float64 actually makes 30 kBT f_diff nonzero!
    assert abs(float(f_diff[0, 0, 1])) > 0.0
    assert abs(float(f_diff[0, 2, 3])) > 0.0
    assert abs(float(f_diff[0, 0, 1])) < OCCUPATION_CLAMP_TOL_DEFAULT
    assert abs(float(f_diff[0, 2, 3])) < OCCUPATION_CLAMP_TOL_DEFAULT
    assert abs(float(f_diff[0, 4, 5])) > OCCUPATION_CLAMP_TOL_DEFAULT

    nb = e.shape[1]
    rng = np.random.default_rng(7)
    v = (rng.normal(size=(3, 1, nb, nb)) + 1j * rng.normal(size=(3, 1, nb, nb)))
    v = 0.5 * (v + np.conj(np.swapaxes(v, -1, -2)))
    diag = np.real(np.diagonal(v, axis1=-2, axis2=-1))
    w = np.zeros((1, nb), dtype=np.float64)
    w[0, 6] = 1.2
    w[0, 7] = 0.8
    Q = 0.02 * np.eye(3)

    phi_gated = np.asarray(intraband_pair_fraction(
        jnp.asarray(v), jnp.asarray(dE), jnp.asarray(diag), jnp.asarray(diag),
        jnp.asarray(w), jnp.asarray(w), Q, TOL_DEGENERACY_RY,
        f_diff=jnp.asarray(f_diff)))
    phi_unclamped = np.asarray(intraband_pair_fraction(
        jnp.asarray(v), jnp.asarray(dE), jnp.asarray(diag), jnp.asarray(diag),
        jnp.asarray(w), jnp.asarray(w), Q, TOL_DEGENERACY_RY,
        f_diff=jnp.asarray(f_diff), f_diff_tol=0.0))

    # Unclamped leaked huge phi ~ 1 onto the 30 kBT deep pairs; gated rejects them cleanly.
    assert phi_unclamped[0, 0, 1] > 0.99
    assert phi_unclamped[0, 2, 3] > 0.99
    assert phi_gated[0, 0, 1] == 0.0 and phi_gated[0, 1, 0] == 0.0
    assert phi_gated[0, 2, 3] == 0.0 and phi_gated[0, 3, 2] == 0.0
    # Thermally active 7 kBT near-degeneracy remains regularized:
    assert phi_gated[0, 4, 5] == phi_unclamped[0, 4, 5] and phi_gated[0, 4, 5] > 0.99
    # Fermi-surface pairs (w_bra + w_ket > 0) are bit-identical:
    np.testing.assert_array_equal(phi_gated[0, 6:8, :], phi_unclamped[0, 6:8, :])
    np.testing.assert_array_equal(phi_gated[0, :, 6:8], phi_unclamped[0, :, 6:8])

    # 2. Real Na fixture (tests/hsuite/fixture_na/WFN.h5):
    wfn = WfnLoader(str(NA_WFN_PATH))
    sym = wfn.symmetry()
    e_full = np.asarray(wfn.energies[0], dtype=np.float64)[sym.irr_idx_k]
    nk, nb_na = e_full.shape
    kw = np.full(nk, 1.0 / nk, dtype=np.float64)
    capacity = float(wfn.occupation_state_capacity)
    occ_state = OccupationState.solve_smearing(
        e_full, kw, float(wfn.num_electrons), 0.01,
        family="fd", state_capacity=capacity)
    f_na = np.asarray(occ_state.f_kn, dtype=np.float64)
    bvec = np.asarray(CoulombGeometry.from_wfn(wfn).bvec, dtype=np.float64)
    w_na = metal_head_surface_weights(
        e_full, occ_state.mu_ry, sym=sym, kgrid=wfn.kgrid, bvec_cart=bvec)
    Q_na = minibz_coulomb_moment(bvec, wfn.kgrid, is_2d=False)

    rng_na = np.random.default_rng(19)
    v_na = (rng_na.normal(size=(3, nk, nb_na, nb_na))
            + 1j * rng_na.normal(size=(3, nk, nb_na, nb_na)))
    v_na = 0.5 * (v_na + np.conj(np.swapaxes(v_na, -1, -2)))
    diag_na = np.real(np.diagonal(v_na, axis1=-2, axis2=-1))
    dE_na = e_full[:, :, None] - e_full[:, None, :]
    fdiff_na = f_na[:, None, :] - f_na[:, :, None]

    phi_na_gated = np.asarray(intraband_pair_fraction(
        jnp.asarray(v_na), jnp.asarray(dE_na),
        jnp.asarray(diag_na), jnp.asarray(diag_na),
        jnp.asarray(w_na), jnp.asarray(w_na), Q_na, TOL_DEGENERACY_RY,
        f_diff=jnp.asarray(fdiff_na)))
    phi_na_raw = np.asarray(intraband_pair_fraction(
        jnp.asarray(v_na), jnp.asarray(dE_na),
        jnp.asarray(diag_na), jnp.asarray(diag_na),
        jnp.asarray(w_na), jnp.asarray(w_na), Q_na, TOL_DEGENERACY_RY,
        f_diff=jnp.asarray(fdiff_na), f_diff_tol=0.0))

    # Every Fermi-surface pair (w_bra + w_ket > 0) and exact degeneracy is bit-exact!
    fs_mask = ((w_na[:, :, None] + w_na[:, None, :]) > 0.0) | (np.abs(dE_na) < TOL_DEGENERACY_RY)
    np.testing.assert_array_equal(phi_na_gated[fs_mask], phi_na_raw[fs_mask])

    # Deep non-FS pairs with 0 < |f_diff| <= 1e-8 had leaked into phi_na_raw; gated zeros them.
    deep_mask = (~fs_mask) & (np.abs(fdiff_na) > 0.0) & (np.abs(fdiff_na) <= OCCUPATION_CLAMP_TOL_DEFAULT)
    assert np.count_nonzero(deep_mask) > 100
    assert np.all(phi_na_raw[deep_mask] > 0.0)
    assert np.all(phi_na_gated[deep_mask] == 0.0)

    # Metallic sum rules on Na fixture (N0 and Drude tensor moment identity <= 1e-12):
    phi_d = np.asarray(intraband_pair_fraction(
        jnp.asarray(v_na), jnp.asarray(dE_na),
        jnp.asarray(diag_na), jnp.asarray(diag_na),
        jnp.asarray(w_na), jnp.asarray(w_na), Q_na, TOL_DEGENERACY_RY))
    omega = float(CoulombGeometry.from_wfn(wfn).cell_volume)
    pref = capacity / (omega * nk)
    wbar = 0.5 * (w_na[:, :, None] + w_na[:, None, :])
    D_na = pref * np.einsum("akij,kij,bkij->ab", np.conj(v_na), phi_d * wbar, v_na)
    offdiag = ~np.eye(nb_na, dtype=bool)[None]
    spread_na = np.real(np.einsum("akij,kij,bkij->kiab",
                                  np.conj(v_na), np.where(offdiag, phi_d, 0.0), v_na))
    atoms = FermiSurfaceIntraband(
        w_na, diag_na, spread_na, D_na,
        capacity=capacity, cell_volume=omega, nk_tot=nk)
    assert atoms.moment_error <= 1e-12 * float(np.max(np.abs(np.real(D_na))))
    np.testing.assert_allclose(atoms.dos, capacity * float(w_na.sum()) / (omega * nk),
                               rtol=1e-13, atol=1e-14)


# ===========================================================================
# (c) Deterministic rank-0 Newton-bisection E_F, 0-ULP broadcast, & 3x cache
# ===========================================================================

def test_efermi_newton_bisection_parity_and_3x_memoization():
    """Newton-bisection matches 64-step bisection <= 1e-14 and caches 3x DFT solves."""
    from gw.efermi import (
        OCCUPATION_CLAMP_TOL_DEFAULT,
        OccupationState,
        assert_fixed_n,
        clear_smearing_cache,
        smearing_cache_info,
        solve_smearing_occupations,
    )
    from wfn_loader import WfnLoader

    clear_smearing_cache()
    wfn = WfnLoader(str(NA_WFN_PATH))
    sym = wfn.symmetry()
    e_ibz = np.asarray(wfn.energies[0], dtype=np.float64)
    w_ibz = np.asarray(wfn.kweights, dtype=np.float64)
    w_ibz = w_ibz / w_ibz.sum()
    e_full = e_ibz[sym.irr_idx_k]
    w_full = np.full(e_full.shape[0], 1.0 / e_full.shape[0], dtype=np.float64)
    nelec = float(wfn.num_electrons)
    cap = float(wfn.occupation_state_capacity)

    # Parity vs 64-step bisection across FD, MP1 (clamped & unclamped), IBZ & full BZ
    cases = [
        (e_ibz, w_ibz, nelec, 0.01, cap, 0.0, "fd"),
        (e_full, w_full, nelec, 0.02, cap, 0.0, "fd"),
        (e_ibz, w_ibz, nelec, 0.015, cap, OCCUPATION_CLAMP_TOL_DEFAULT, "mp1"),
        (e_full, w_full, nelec, 0.02, cap, 0.0, "mp1"),
    ]
    for E, w, target, width, capacity, ctol, family in cases:
        mu_ref, f_ref = _ref_bisect_smearing(E, w, target, width, capacity, ctol, family)
        st = OccupationState.solve_smearing(
            E, w, target, width,
            state_capacity=capacity, family=family, clamp_tol=ctol)
        assert abs(st.mu_ry - mu_ref) <= 1e-14 * max(1.0, abs(mu_ref))
        np.testing.assert_allclose(np.asarray(st.f_kn), f_ref, rtol=1e-13, atol=1e-14)
        assert_fixed_n(st, w, state_capacity=capacity, atol=1e-12)

    # Logical band prefix leaves padding columns exact zero
    e_pad = np.hstack([e_full, np.full((e_full.shape[0], 4), -100.0)])
    mu_p, f_p = solve_smearing_occupations(
        e_pad, w_full, nelec, 0.02,
        state_capacity=cap, family="fd", logical_nband=e_full.shape[1])
    mu_ref, f_ref = _ref_bisect_smearing(e_full, w_full, nelec, 0.02, cap, 0.0, "fd")
    assert abs(float(mu_p) - mu_ref) <= 1e-14
    np.testing.assert_allclose(np.asarray(f_p)[:, :e_full.shape[1]], f_ref, rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(np.asarray(f_p)[:, e_full.shape[1]:], 0.0)

    # 3x redundant startup/map-0 DFT solves hit cache in < 1 ms
    clear_smearing_cache()
    s1 = OccupationState.solve_smearing(e_full, w_full, nelec, 0.01,
                                        state_capacity=cap, family="fd")
    t0 = time.perf_counter()
    s2 = OccupationState.solve_smearing(e_full, w_full, nelec, 0.01,
                                        state_capacity=cap, family="fd")
    s3 = OccupationState.solve_smearing(e_full, w_full, nelec, 0.01,
                                        state_capacity=cap, family="fd")
    dt_hits = (time.perf_counter() - t0) / 2.0
    info = smearing_cache_info()
    assert info["misses"] == 1 and info["hits"] == 2
    assert s1.mu_ry == s2.mu_ry == s3.mu_ry
    assert s1.occ_hash == s2.occ_hash == s3.occ_hash
    np.testing.assert_array_equal(np.asarray(s1.f_kn), np.asarray(s2.f_kn))
    assert dt_hits < 0.005, f"cache hit took {dt_hits*1e3:.3f} ms"


def test_efermi_multirank_zero_ulp_determinism(monkeypatch):
    """Rank-0 solve + host broadcast yields 0-ULP bit-identical E_F and occ_hash
    even when non-root ranks hold 1-ULP-perturbed eigenvalues."""
    import common.collectives as collectives
    from gw.efermi import OccupationState, clear_smearing_cache, fermi_level_step

    clear_smearing_cache()
    rng = np.random.default_rng(123)
    E_rank0 = np.sort(rng.uniform(-1.0, 1.0, (16, 10)), axis=1)
    # Perturb every entry on rank 1 by +2 ULPs — enough to flip occ_hash if solved locally!
    E_rank1 = np.nextafter(np.nextafter(E_rank0, np.inf), np.inf)
    w = np.full(16, 1.0 / 16.0, dtype=np.float64)

    # First prove independent local solves DO differ in bits / occ_hash!
    st0_indep = OccupationState.solve_smearing(E_rank0, w, 9.3, 0.015,
                                               state_capacity=2.0, family="fd")
    st1_indep = OccupationState.solve_smearing(E_rank1, w, 9.3, 0.015,
                                               state_capacity=2.0, family="fd")
    assert st0_indep.occ_hash != st1_indep.occ_hash

    # Now simulate P=2 with rank0_read broadcasting rank 0's serialized payload.
    clear_smearing_cache()
    kv_store = {}
    current_rank = [0]

    def fake_process_count():
        return 2

    def fake_rank0_read(path, *, stage, read):
        key = (path, stage)
        if current_rank[0] == 0:
            kv_store[key] = read()
        return kv_store[key]

    monkeypatch.setattr(collectives, "process_count", fake_process_count)
    monkeypatch.setattr(collectives, "rank0_read", fake_rank0_read)

    current_rank[0] = 0
    st0_bcast = OccupationState.solve_smearing(E_rank0, w, 9.3, 0.015,
                                               state_capacity=2.0, family="fd")
    current_rank[0] = 1
    st1_bcast = OccupationState.solve_smearing(E_rank1, w, 9.3, 0.015,
                                               state_capacity=2.0, family="fd")

    # 0-ULP bit-identical across ranks!
    assert np.float64(st0_bcast.mu_ry).tobytes() == np.float64(st1_bcast.mu_ry).tobytes()
    assert st0_bcast.occ_hash == st1_bcast.occ_hash
    np.testing.assert_array_equal(np.asarray(st0_bcast.f_kn), np.asarray(st1_bcast.f_kn))

    # Also verify fermi_level_step broadcasts 0-ULP identical scalar from rank 0:
    E_ins0 = np.column_stack([rng.uniform(-1.0, -0.2, (8, 3)),
                              rng.uniform(0.3, 1.0, (8, 3))])
    E_ins1 = np.nextafter(E_ins0, np.inf)
    w8 = np.full(8, 1.0 / 8.0, dtype=np.float64)
    current_rank[0] = 0
    ef0 = fermi_level_step(E_ins0, w8, 3.0)
    current_rank[0] = 1
    ef1 = fermi_level_step(E_ins1, w8, 3.0)
    assert np.float64(ef0).tobytes() == np.float64(ef1).tobytes()


# ===========================================================================
# (d) qsgw_head.py: single-pass Drude, minibz moment cache, fused static head
# ===========================================================================

def _shard_v(v_np, mesh):
    from common.collectives import device_put_process_local
    return device_put_process_local(
        jnp.asarray(v_np, dtype=jnp.complex128),
        NamedSharding(mesh, P(None, None, "x", "y")),
    )


@pytest.mark.parametrize("mesh_mu", _meshes(), ids=lambda m: f"mesh{m[0].devices.size}")
def test_qsgw_head_drude_single_pass_and_moment_cache(mesh_mu, monkeypatch):
    """Single-pass Drude (cell + spread + physical) matches separate passes <= 1e-14,
    is reused by head_s_tensor_sharded (1 pass instead of 3), and caches minibz moment."""
    import dataclasses
    import gw.qsgw_head as qh
    from vcoul import minibz_coulomb_moment

    mesh, _mu = mesh_mu
    qh.clear_minibz_moment_cache()

    rng = np.random.default_rng(42)
    nk, nb = 4, 4
    bvec = 2.0 * np.pi / 7.5 * np.eye(3)
    kgrid = (2, 2, 1)
    # Create bands with an exact degeneracy (0 & 1) and a near-degeneracy (2 & 3)
    e = np.array([
        [0.0, 0.0, 0.01, 0.012],
        [0.02, 0.02, 0.03, 0.035],
        [-0.01, -0.01, 0.0, 0.004],
        [0.05, 0.05, 0.06, 0.061],
    ], dtype=np.float64)
    f = 1.0 / (1.0 + np.exp((e - 0.015) / 0.02))
    surface = np.array([
        [0.6, 0.6, 0.9, 0.4],
        [0.5, 0.5, 0.8, 0.2],
        [0.7, 0.7, 1.0, 0.5],
        [0.2, 0.2, 0.3, 0.1],
    ], dtype=np.float64)
    v_np = (rng.normal(size=(3, nk, nb, nb)) + 1j * rng.normal(size=(3, nk, nb, nb)))
    v_np = 0.5 * (v_np + np.conj(np.swapaxes(v_np, -1, -2)))
    v_sh = _shard_v(v_np, mesh)

    # 1. Verify minibz_coulomb_moment cache miss -> hit and parity
    split1 = qh.metal_pair_split(v_sh, mesh=mesh, bvec_cart=bvec, kgrid=kgrid, is_2d=False)
    info1 = qh.minibz_moment_cache_info()
    assert info1["misses"] == 1 and info1["hits"] == 0
    split2 = qh.metal_pair_split(v_sh, mesh=mesh, bvec_cart=bvec, kgrid=kgrid, is_2d=False)
    info2 = qh.minibz_moment_cache_info()
    assert info2["misses"] == 1 and info2["hits"] == 1
    np.testing.assert_array_equal(split1.moment, split2.moment)
    ref_moment = minibz_coulomb_moment(bvec, kgrid, is_2d=False)
    np.testing.assert_allclose(split1.moment, ref_moment, rtol=0.0, atol=1e-15)

    # Different is_2d triggers a fresh miss and matches vcoul exactly
    split_2d = qh.metal_pair_split(v_sh, mesh=mesh, bvec_cart=bvec, kgrid=kgrid, is_2d=True)
    assert qh.minibz_moment_cache_info()["misses"] == 2
    np.testing.assert_allclose(
        split_2d.moment, minibz_coulomb_moment(bvec, kgrid, is_2d=True),
        rtol=0.0, atol=1e-15)

    # 2. Verify fused (drude, spread, physical_drude) parity <= 1e-14 vs separate passes
    drude_sep, spread_sep = qh.head_drude_tensor_sharded(
        v_sh, surface, e, mesh=mesh, nb_logical=nb,
        cell_volume=100.0, nk_tot=nk, nspin=1, nspinor=1,
        pair_split=split1, with_spread=True, with_physical=False)
    phys_split = dataclasses.replace(split1, moment=np.zeros_like(split1.moment))
    phys_sep = qh.head_drude_tensor_sharded(
        v_sh, surface, e, mesh=mesh, nb_logical=nb,
        cell_volume=100.0, nk_tot=nk, nspin=1, nspinor=1,
        pair_split=phys_split)

    drude_fused, spread_fused, phys_fused = qh.head_drude_tensor_sharded(
        v_sh, surface, e, mesh=mesh, nb_logical=nb,
        cell_volume=100.0, nk_tot=nk, nspin=1, nspinor=1,
        pair_split=split1, with_spread=True, with_physical=True)

    np.testing.assert_allclose(np.asarray(drude_fused), np.asarray(drude_sep), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(spread_fused, spread_sep, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(phys_fused), np.asarray(phys_sep), rtol=1e-14, atol=1e-14)

    # 3. Verify metal_intraband_model + head_s_tensor_sharded(..., drude_tensor=D)
    #    invokes head_drude_tensor_sharded EXACTLY ONCE (down from 3x!) and matches
    #    the unfused path to <= 1e-14.
    omegas = np.array([0.0j, 0.25j, 1.1j], dtype=np.complex128)
    S_ref = qh.head_s_tensor_sharded(
        v_sh, e, f, omegas, mesh=mesh, nb_logical=nb,
        cell_volume=100.0, nk_tot=nk, nspin=1, nspinor=1,
        surface_weight_kn=surface, pair_split=split1)

    drude_calls = [0]
    orig_drude = qh.head_drude_tensor_sharded

    def counting_drude(*args, **kwargs):
        drude_calls[0] += 1
        return orig_drude(*args, **kwargs)

    monkeypatch.setattr(qh, "head_drude_tensor_sharded", counting_drude)
    drude_m, atoms_m, split_m = qh.metal_intraband_model(
        v_sh, surface, e, mesh=mesh, nb_logical=nb,
        cell_volume=100.0, nk_tot=nk, nspin=1, nspinor=1,
        bvec_cart=bvec, kgrid=kgrid)
    S_reused = qh.head_s_tensor_sharded(
        v_sh, e, f, omegas, mesh=mesh, nb_logical=nb,
        cell_volume=100.0, nk_tot=nk, nspin=1, nspinor=1,
        surface_weight_kn=surface, pair_split=split_m, drude_tensor=drude_m)

    assert drude_calls[0] == 1, f"expected 1 Drude pass, got {drude_calls[0]}"
    np.testing.assert_allclose(np.asarray(S_reused), np.asarray(S_ref), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(atoms_m.physical_drude, np.asarray(phys_sep), rtol=1e-14, atol=1e-14)


def _make_static_wfns(psi_np, layout, mesh, parents=False):
    from common.collectives import device_put_process_local
    from common.wfn_layout import psi_specs

    nmu_spec, mun_spec = psi_specs(layout)
    psi_mun = device_put_process_local(
        jnp.asarray(psi_np, dtype=jnp.complex128), NamedSharding(mesh, mun_spec))
    psi_nmu = device_put_process_local(
        jnp.asarray(psi_np.transpose(0, 3, 1, 2), dtype=jnp.complex128),
        NamedSharding(mesh, nmu_spec))
    base = SimpleNamespace(layout=layout, psi_mun=psi_mun, psi_nmu=psi_nmu,
                           enk=None, occ=None, slices=None, green_parent=None)
    if not parents:
        return base
    mu = psi_np.shape[2]
    n_shards = mesh.devices.shape[0]
    loc = mu // n_shards
    ident = np.tile(np.arange(loc), n_shards)
    swap = ident.copy()
    swap[0::loc], swap[1::loc] = ident[1::loc], ident[0::loc]
    local_perm = np.stack([ident, swap]).astype(np.int32)
    nk_p = psi_np.shape[0]
    irr_idx = np.tile(np.arange(nk_p), 2)
    class_of_row = np.concatenate([np.zeros(nk_p, dtype=np.int32),
                                   np.ones(nk_p, dtype=np.int32)])
    plan = SimpleNamespace(
        irr_idx=irr_idx, n_parent=nk_p, n_full=2 * nk_p,
        operation_classes=lambda: SimpleNamespace(
            ops=np.arange(2), class_of_row=class_of_row, local_perm=local_perm))
    parent = SimpleNamespace(**vars(base), plan=plan)
    return SimpleNamespace(layout=layout, psi_mun=None, psi_nmu=None,
                           slices=None, green_parent=parent)


@pytest.mark.parametrize("layout", ["face", "axis"])
@pytest.mark.parametrize("parents", [False, True])
@pytest.mark.parametrize("mesh_mu", _meshes(), ids=lambda m: f"mesh{m[0].devices.size}")
def test_qsgw_head_fused_static_metal_passes_parity_and_single_pass(
    mesh_mu, parents, layout, monkeypatch,
):
    """Fused single-pass static wings + chi_FS + swap matches 3 separate passes <= 1e-13."""
    import gw.qsgw_head as qh

    mesh, mu = mesh_mu
    nk_p, ns, nb = 2, 2, 4
    rng = np.random.default_rng(77)
    psi_np = (rng.normal(size=(nk_p, ns, mu, nb))
              + 1j * rng.normal(size=(nk_p, ns, mu, nb))).astype(np.complex128)
    wfns = _make_static_wfns(psi_np, layout, mesh, parents=parents)
    nk = 2 * nk_p if parents else nk_p
    surface = np.zeros((nk, nb), dtype=np.float64)
    surface[:, 1] = rng.uniform(0.2, 1.2, size=nk)
    surface[:, 2] = rng.uniform(0.0, 0.8, size=nk)
    f_kn = np.clip(rng.uniform(0.0, 1.0, size=(nk, nb)), 0.0, 1.0)
    f_kn[:, 0] = 1.0
    f_kn[:, 3] = 0.0
    kT = 0.02
    fd_weight = f_kn * (1.0 - f_kn) / kT

    # Reference 3 separate passes:
    Y_ref, Z_ref = qh.static_head_wings_sharded(
        wfns, surface, mesh=mesh, nb_logical=nb, nk_tot=nk, nspin=1, nspinor=ns)
    chi_fs_ref = qh.static_intraband_body_sharded(
        wfns, surface, mesh=mesh, nb_logical=nb, nk_tot=nk, nspin=1, nspinor=ns)
    chi_fd_ref = qh.static_intraband_body_sharded(
        wfns, fd_weight, mesh=mesh, nb_logical=nb, nk_tot=nk, nspin=1, nspinor=ns)
    swap_ref = chi_fs_ref - chi_fd_ref

    # Fused 1-pass execution:
    meta = SimpleNamespace(nk_tot=nk, cell_volume=45.0)
    config = SimpleNamespace(mpa=SimpleNamespace(metal_origin_shift_ry=None))

    # Spy to guarantee neither legacy pass is called when fused path + swap reuse run
    legacy_calls = [0]

    def _forbid(*args, **kwargs):
        legacy_calls[0] += 1
        raise AssertionError("legacy separate static pass should not be invoked")

    monkeypatch.setattr(qh, "static_head_wings_sharded", _forbid)
    monkeypatch.setattr(qh, "static_intraband_body_sharded", _forbid)

    kappa2, Y_f, Z_f, chi_fs_f, swap_f = qh._metal_static_head(
        wfns, surface, (0j,), mesh=mesh, meta=meta, config=config,
        nb_logical=nb, nspin=1, nspinor=ns, fd_weight_kn=fd_weight)
    swap_key = qh._static_swap_cache_key(wfns, fd_weight, nb, 1, ns)
    response = SimpleNamespace(
        static_kappa2_bohr2=kappa2,
        static_Y_x=Y_f,
        static_Z_y=Z_f,
        static_chi_fs=chi_fs_f,
        static_fs_shape=(nb, 1, ns),
        static_chi_fs_swap=swap_f,
        static_chi_fs_swap_key=swap_key,
    )
    occ = SimpleNamespace(f_kn=f_kn, smearing_family="fd", smearing_width_ry=kT)
    swap_reused = qh.static_fermi_surface_swap(response, wfns, occ, meta=meta, mesh=mesh)

    assert legacy_calls[0] == 0
    assert swap_reused is swap_f
    np.testing.assert_allclose(np.asarray(Y_f), np.asarray(Y_ref), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(Z_f), np.asarray(Z_ref), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(chi_fs_f), np.asarray(chi_fs_ref), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(swap_reused), np.asarray(swap_ref), rtol=1e-13, atol=1e-13)

    # Verify swap key invalidates cleanly when kT changes and falls back accurately
    monkeypatch.undo()
    occ_shifted = SimpleNamespace(f_kn=f_kn, smearing_family="fd", smearing_width_ry=2.0 * kT)
    swap_shifted = qh.static_fermi_surface_swap(response, wfns, occ_shifted, meta=meta, mesh=mesh)
    assert swap_shifted is not swap_f
    fd_shifted = qh.static_intraband_body_sharded(
        wfns, f_kn * (1.0 - f_kn) / (2.0 * kT), mesh=mesh,
        nb_logical=nb, nk_tot=nk, nspin=1, nspinor=ns)
    np.testing.assert_allclose(
        np.asarray(swap_shifted), np.asarray(chi_fs_ref - fd_shifted),
        rtol=1e-13, atol=1e-13)
