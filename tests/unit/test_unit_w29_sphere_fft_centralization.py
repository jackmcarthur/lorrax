"""Wave 29 Round-2B unit tests: SphereBoxPlan centralization, zero-sentinel scatter & caller parity.

Covers:
  1. ``SphereBoxPlan`` constructors (``from_box_index``, ``from_gvecs``, ``from_gvecs_3d``,
     ``from_supports``, ``union``, ``full``), context interoperability, and re-exports
     in ``common.fft_helpers`` and ``common.wfn_transforms``.
  2. Zero-sentinel gather scatter (``scatter_to_compact``, ``scatter_gvecs``) & masked
     gather (``gather_from_compact``, ``gather_gvecs``) including padded ``(0,0,0)`` tail
     safety and zero complex ``.at[...].add``.
  3. Exact ``< 1e-13`` (c128) / ``< 1e-5`` (c64) parity of ``SphereBoxPlan.to_rbox``,
     ``from_rbox``, and ``apply_realspace_op`` across ``nspinor=1,2``, non-zero ``k``,
     all FFT norms, and both ``from_box_index`` and ``from_gvecs``.
  4. Exact ``< 1e-13`` (c128) / ``< 1e-5`` (c64) parity of ``SphereBoxPlan.to_points``
     both on-grid (``lattice == fft_grid``) and off-grid (``lattice != fft_grid`` &
     continuous ``u_frac`` via Barnett ES Type-2 NUFFT) with non-zero ``k``.
  5. ``gw.hartree`` & ``common.mtxel_sweep`` pruned forward+backward ``SphereBoxPlan``
     usage and exact ``< 1e-13`` parity (scalar + 4-current) + legacy purge checks.
  6. ``gw.qsgw_density.rho_from_wfns`` (``bands_density`` via ``SphereBoxPlan.to_rbox``)
     exact ``< 1e-13`` parity (scalar, 4-current, rotated).
  7. ``gw.mixed_basis_pair_convolution`` (``_GatherFFT`` removed, ordered signed-Miller
     ``SphereBoxPlan.box_transform`` router vs xla ``< 1e-13`` parity).
  8. ``psp.dft_operators`` (``apply_H_k``, ``apply_H_k_from_G``, ``apply_H_k_batched``,
     ``build_matrix_k``) & ``psp.h_dft`` (``make_apply_H``, ``_apply_H_sparse``) exact
     ``< 1e-13`` parity for scalar and noncollinear spin-matrix ``V_scf``.
  9. ``psp.scf_potential.build_rho_val_from_wfn`` exact ``< 1e-13`` parity on both
     ``full_bz`` and star-wedge ``ibz`` domains.
"""
from __future__ import annotations

from types import SimpleNamespace

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest


def _rel_err(got, ref) -> float:
    g = np.asarray(got)
    r = np.asarray(ref)
    denom = max(float(np.linalg.norm(r)), 1e-30)
    return float(np.linalg.norm(g - r) / denom)


def _mesh_local() -> Mesh:
    devs = jax.devices()
    if len(devs) >= 4:
        return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))
    return Mesh(np.asarray(devs[:1]).reshape(1, 1), ("x", "y"))


def _make_sphere_fixture(
    rng: np.random.Generator,
    fft_grid: tuple[int, int, int] = (12, 14, 16),
    nk: int = 3,
    cutoff_sq: float = 5.5,
):
    """Build ragged per-k G-spheres strictly smaller than ``fft_grid`` (compact bbox)."""
    nx, ny, nz = fft_grid
    gx = np.fft.fftfreq(nx, d=1.0 / nx).astype(np.int32)
    gy = np.fft.fftfreq(ny, d=1.0 / ny).astype(np.int32)
    gz = np.fft.fftfreq(nz, d=1.0 / nz).astype(np.int32)
    G_all = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), axis=-1).reshape(-1, 3)

    kvecs = rng.uniform(-0.45, 0.45, size=(nk, 3))
    rows = []
    for k in range(nk):
        kg2 = np.sum((G_all.astype(np.float64) + kvecs[k][None, :]) ** 2, axis=-1)
        g_k = G_all[kg2 <= cutoff_sq]
        # Ensure G=(0,0,0) is always included so pad-(0,0,0) clobber bugs get caught.
        if not np.any(np.all(g_k == 0, axis=-1)):
            g_k = np.vstack([np.zeros((1, 3), dtype=np.int32), g_k])
        rows.append(g_k)
    ngk = np.array([r.shape[0] for r in rows], dtype=np.int32)
    ngkmax = int(ngk.max()) + 5  # deliberate tail padding

    from common.gvec_fft_box import build_sphere_box_index, pad_gvecs_to_sentinel
    gvecs_pad, ngk_valid = pad_gvecs_to_sentinel(rows, fft_grid, ngkmax=ngkmax)
    box_index = build_sphere_box_index(gvecs_pad, fft_grid, ngkmax, ngk_valid=ngk_valid)
    gmask = (np.arange(ngkmax)[None, :] < ngk_valid[:, None]).astype(np.float64)
    return dict(
        fft_grid=fft_grid,
        kvecs=kvecs,
        gvecs=gvecs_pad,
        ngk=ngk_valid,
        ngkmax=ngkmax,
        box_index=box_index,
        gmask=gmask,
    )


def _ref_scatter_full_box(psi_np: np.ndarray, box_index: np.ndarray, fft_grid: tuple[int, int, int]) -> np.ndarray:
    """Reference NumPy scatter ``(nk, nb, ns, ngkmax) -> (nk, nb, ns, nx, ny, nz)``."""
    nk, nb, ns, ngkmax = psi_np.shape
    n_rtot = int(np.prod(fft_grid))
    out = np.zeros((nk, nb, ns, n_rtot), dtype=psi_np.dtype)
    for k in range(nk):
        for g in range(ngkmax):
            idx = int(box_index[k, g])
            if 0 <= idx < n_rtot:
                out[k, :, :, idx] = psi_np[k, :, :, g]
    return out.reshape(nk, nb, ns, *fft_grid)


def _ref_bloch_rbox(
    psi_np: np.ndarray,
    box_index: np.ndarray,
    fft_grid: tuple[int, int, int],
    *,
    norm: str = "ortho",
    kvecs: np.ndarray | None = None,
    phase_sign: int = 1,
) -> np.ndarray:
    box = _ref_scatter_full_box(psi_np, box_index, fft_grid)
    rbox = np.fft.ifftn(box, axes=(-3, -2, -1), norm=norm)
    if kvecs is not None:
        nx, ny, nz = fft_grid
        fx = np.arange(nx, dtype=np.float64) / nx
        fy = np.arange(ny, dtype=np.float64) / ny
        fz = np.arange(nz, dtype=np.float64) / nz
        px = np.exp(phase_sign * 2j * np.pi * kvecs[:, 0:1] * fx[None, :])[:, None, None, :, None, None]
        py = np.exp(phase_sign * 2j * np.pi * kvecs[:, 1:2] * fy[None, :])[:, None, None, None, :, None]
        pz = np.exp(phase_sign * 2j * np.pi * kvecs[:, 2:3] * fz[None, :])[:, None, None, None, None, :]
        rbox = rbox * px * py * pz
    return rbox.astype(psi_np.dtype)


# ===========================================================================
# 1. Re-exports, constructors, context interoperability & dead-legacy purge
# ===========================================================================

def test_exports_context_and_legacy_purge():
    import common.fft_helpers as fh
    import common.sphere_fft as sf
    import common.wfn_transforms as wt
    import gw.hartree as hartree
    import gw.mixed_basis_pair_convolution as mbpc

    assert fh.SphereBoxPlan is sf.SphereBoxPlan
    assert fh.sphere_plan_context is sf.sphere_plan_context
    assert fh.active_sphere_plan is sf.active_sphere_plan

    # Full backward compatibility with CompactSphereTransform callers (e.g. run_sternheimer).
    assert wt.CompactSphereTransform is sf.SphereBoxPlan
    assert wt.compact_sphere_context is sf.sphere_plan_context
    assert wt.active_sphere_transform is sf.active_sphere_plan

    # Context interoperability in both directions.
    p = sf.SphereBoxPlan.from_supports((10, 12, 14), [0, 1, 9], [0, 1, 11], [0, 1, 2, 13])
    assert not p.is_full
    assert p.bbox_shape == (3, 3, 4)
    assert sf.active_sphere_plan((10, 12, 14)) is None
    with wt.compact_sphere_context(p):
        assert sf.active_sphere_plan((10, 12, 14)) is p
        assert sf.active_sphere_plan((8, 8, 8)) is None
    assert sf.active_sphere_plan((10, 12, 14)) is None

    # Verified dead legacy wrappers removed.
    for dead in (
        "to_rmu",
        "to_rchunk",
        "gflat_to_rchunk_aot_memory",
        "gflat_to_rchunk_aot_peak_bytes",
        "iter_psi_rchunk_bandwise",
        "read_Gvecs_to_devices",
        "iter_kpoint_fftbox_local",
        "_apply_local_potential_box",
        "_apply_four_current_potential_box",
    ):
        assert not hasattr(wt, dead), f"dead wrapper {dead} still on common.wfn_transforms"
    assert not hasattr(hartree, "_hartree_sweep_operator")
    assert not hasattr(mbpc, "_GatherFFT")


def test_constructors_device_and_host_agree():
    rng = np.random.default_rng(42)
    fx = _make_sphere_fixture(rng)
    from common.sphere_fft import SphereBoxPlan

    p_np = SphereBoxPlan.from_box_index(fx["box_index"], fx["fft_grid"])
    p_dev = SphereBoxPlan.from_box_index(jnp.asarray(fx["box_index"]), fx["fft_grid"])
    p_g_np = SphereBoxPlan.from_gvecs_3d(fx["gvecs"], fx["fft_grid"], mask=fx["gmask"])
    p_g_dev = SphereBoxPlan.from_gvecs(
        jnp.asarray(fx["gvecs"][..., 0]),
        jnp.asarray(fx["gvecs"][..., 1]),
        jnp.asarray(fx["gvecs"][..., 2]),
        fx["fft_grid"],
        mask=jnp.asarray(fx["gmask"]),
    )
    assert p_np is not None and not p_np.is_full
    assert p_np == p_dev == p_g_np == p_g_dev
    assert hash(p_np) == hash(p_g_dev)

    # Union across per-k plans matches global plan.
    per_k = [
        SphereBoxPlan.from_box_index(fx["box_index"][k:k + 1], fx["fft_grid"])
        for k in range(fx["kvecs"].shape[0])
    ]
    assert SphereBoxPlan.union(*per_k) == p_np


# ===========================================================================
# 2. SphereBoxPlan.{to_rbox, from_rbox, apply_realspace_op} parity
# ===========================================================================

@pytest.mark.parametrize("dtype,tol", [(np.complex128, 1e-13), (np.complex64, 1e-5)])
@pytest.mark.parametrize("nspinor", [1, 2])
@pytest.mark.parametrize("norm", ["backward", "ortho", "forward"])
def test_sphere_box_plan_to_rbox_and_from_rbox_parity(dtype, tol, nspinor, norm):
    from common.sphere_fft import SphereBoxPlan

    rng = np.random.default_rng(101 + nspinor)
    fx = _make_sphere_fixture(rng, fft_grid=(12, 14, 16), nk=3, cutoff_sq=5.2)
    nk, nb, ngkmax = 3, 4, fx["ngkmax"]
    psi_np = (rng.standard_normal((nk, nb, nspinor, ngkmax))
              + 1j * rng.standard_normal((nk, nb, nspinor, ngkmax))).astype(dtype)
    # Put non-zero garbage in pad slots to confirm zero-sentinel masking ignores them.
    psi_np = np.where(fx["gmask"][:, None, None, :] > 0, psi_np, dtype(99.0 - 77.0j))

    plan = SphereBoxPlan.from_box_index(fx["box_index"], fx["fft_grid"])
    assert plan is not None and not plan.is_full

    psi_j = jnp.asarray(psi_np)
    bidx_j = jnp.asarray(fx["box_index"])
    kv_j = jnp.asarray(fx["kvecs"])

    # 1. to_rbox via sphere_index (with non-zero k Bloch phase)
    rbox_got = plan.to_rbox(psi_j, bidx_j, norm=norm, kvecs_frac=kv_j)
    rbox_ref = _ref_bloch_rbox(psi_np, fx["box_index"], fx["fft_grid"], norm=norm, kvecs=fx["kvecs"])
    assert rbox_got.dtype == jnp.dtype(dtype)
    assert _rel_err(rbox_got, rbox_ref) < tol

    # 2. from_rbox round-trip back to G-sphere via sphere_index (undoing Bloch phase)
    # NumPy/JAX FFT convention: fftn(ifftn(x, norm=N), norm=N) == x for all N in {backward, ortho, forward}.
    psi_back = plan.from_rbox(rbox_got, bidx_j, norm=norm, kvecs_frac=kv_j, phase_sign=-1)
    psi_valid = np.where(fx["gmask"][:, None, None, :] > 0, psi_np, 0.0)
    assert psi_back.dtype == jnp.dtype(dtype)
    assert _rel_err(psi_back, psi_valid) < tol

    # 3. Single-k from_gvecs path with padded (0,0,0) tail slots (proves zero-sentinel scatter
    #    never clobbers G=(0,0,0)!)
    k0 = 1
    ng0 = int(fx["ngk"][k0])
    g0 = fx["gvecs"][k0].copy()
    g0[ng0:] = 0  # explicit (0,0,0) tail padding like psp.dft_operators
    m0 = (np.arange(ngkmax) < ng0)
    plan_k0 = SphereBoxPlan.from_gvecs(g0[:, 0], g0[:, 1], g0[:, 2], fx["fft_grid"], mask=m0)
    rbox_g = plan_k0.to_rbox(
        psi_j[k0],
        Gx=jnp.asarray(g0[:, 0]), Gy=jnp.asarray(g0[:, 1]), Gz=jnp.asarray(g0[:, 2]),
        mask=jnp.asarray(m0), norm=norm, kvecs_frac=kv_j[k0],
    )
    assert _rel_err(rbox_g, rbox_ref[k0]) < tol

    psi_g_back = plan_k0.from_rbox(
        rbox_g,
        Gx=jnp.asarray(g0[:, 0]), Gy=jnp.asarray(g0[:, 1]), Gz=jnp.asarray(g0[:, 2]),
        mask=jnp.asarray(m0), norm=norm, kvecs_frac=kv_j[k0], phase_sign=-1,
    )
    assert _rel_err(psi_g_back, psi_valid[k0]) < tol


@pytest.mark.parametrize("dtype,tol", [(np.complex128, 1e-13), (np.complex64, 1e-5)])
def test_sphere_box_plan_apply_realspace_op_parity(dtype, tol):
    from common.sphere_fft import SphereBoxPlan

    rng = np.random.default_rng(202)
    fx = _make_sphere_fixture(rng, fft_grid=(12, 14, 16), nk=2, cutoff_sq=5.0)
    psi_np = (rng.standard_normal((2, 3, 2, fx["ngkmax"]))
              + 1j * rng.standard_normal((2, 3, 2, fx["ngkmax"]))).astype(dtype)
    V_r = rng.standard_normal(fx["fft_grid"]).astype(np.float64)

    plan = SphereBoxPlan.from_box_index(fx["box_index"], fx["fft_grid"])
    assert not plan.is_full

    got = plan.apply_realspace_op(
        jnp.asarray(psi_np),
        lambda r: r * jnp.asarray(V_r, dtype=r.dtype),
        sphere_index=jnp.asarray(fx["box_index"]),
        norm="ortho",
        in_scale=1.7,
        out_scale=0.35,
    )
    ref_box = _ref_scatter_full_box(psi_np, fx["box_index"], fx["fft_grid"])
    ref_r = np.fft.ifftn(ref_box, axes=(-3, -2, -1), norm="ortho") * 1.7
    ref_G = np.fft.fftn(ref_r * V_r, axes=(-3, -2, -1), norm="ortho") * 0.35
    ref_out = np.zeros_like(psi_np)
    n_rtot = int(np.prod(fx["fft_grid"]))
    ref_G_flat = ref_G.reshape(2, 3, 2, n_rtot)
    for k in range(2):
        for g in range(fx["ngkmax"]):
            idx = int(fx["box_index"][k, g])
            if 0 <= idx < n_rtot:
                ref_out[k, :, :, g] = ref_G_flat[k, :, :, idx]
    assert _rel_err(got, ref_out) < tol


# ===========================================================================
# 3. SphereBoxPlan.to_points — on-grid & off-grid (Barnett ES-NUFFT) parity
# ===========================================================================

@pytest.mark.parametrize("dtype,tol", [(np.complex128, 1e-13), (np.complex64, 1e-5)])
@pytest.mark.parametrize("nspinor", [1, 2])
def test_sphere_box_plan_to_points_ongrid_and_offgrid_parity(dtype, tol, nspinor):
    from common.sphere_fft import SphereBoxPlan

    rng = np.random.default_rng(303 + nspinor)
    fft_grid = (12, 14, 16)
    fx = _make_sphere_fixture(rng, fft_grid=fft_grid, nk=3, cutoff_sq=4.8)
    nk, nb, ngkmax = 3, 2, fx["ngkmax"]
    psi_np = (rng.standard_normal((nk, nb, nspinor, ngkmax))
              + 1j * rng.standard_normal((nk, nb, nspinor, ngkmax))).astype(dtype)
    psi_np = np.where(fx["gmask"][:, None, None, :] > 0, psi_np, 0.0).astype(dtype)

    plan = SphereBoxPlan.from_box_index(fx["box_index"], fft_grid)
    assert plan is not None and not plan.is_full

    # Direct exact Fourier sum reference at arbitrary fractional coordinates u (n_mu, 3).
    def _direct_dft(pts_frac: np.ndarray, norm: str = "ortho") -> np.ndarray:
        n_rtot = int(np.prod(fft_grid))
        scale = 1.0 / np.sqrt(n_rtot) if norm == "ortho" else (1.0 if norm == "forward" else 1.0 / n_rtot)
        out = np.zeros((nk, nb, nspinor, pts_frac.shape[0]), dtype=np.complex128)
        for k in range(nk):
            valid = fx["gmask"][k] > 0
            kg = fx["gvecs"][k, valid].astype(np.float64) + fx["kvecs"][k][None, :]
            E = np.exp(2j * np.pi * (kg @ pts_frac.T)) * scale
            out[k] = np.einsum("bsg,gm->bsm", psi_np[k][:, :, valid].astype(np.complex128), E)
        return out.astype(dtype)

    # A. On-grid: lattice == fft_grid
    n_mu = 25
    r_mu_on = np.stack([
        rng.integers(0, fft_grid[0], size=n_mu),
        rng.integers(0, fft_grid[1], size=n_mu),
        rng.integers(0, fft_grid[2], size=n_mu),
    ], axis=-1).astype(np.int32)
    u_on = r_mu_on.astype(np.float64) / np.asarray(fft_grid, dtype=np.float64)[None, :]
    got_on = plan.to_points(
        jnp.asarray(psi_np), jnp.asarray(fx["box_index"]),
        r_mu=r_mu_on, lattice=fft_grid, norm="ortho", kvecs_frac=jnp.asarray(fx["kvecs"]),
    )
    assert got_on.dtype == jnp.dtype(dtype)
    assert _rel_err(got_on, _direct_dft(u_on, norm="ortho")) < tol

    # B. Off-grid via finer lattice != fft_grid (ES-NUFFT arm)
    fine_lattice = (120, 140, 160)
    r_mu_fine = np.stack([
        rng.integers(0, fine_lattice[0], size=n_mu),
        rng.integers(0, fine_lattice[1], size=n_mu),
        rng.integers(0, fine_lattice[2], size=n_mu),
    ], axis=-1).astype(np.int32)
    u_fine = r_mu_fine.astype(np.float64) / np.asarray(fine_lattice, dtype=np.float64)[None, :]
    got_fine = plan.to_points(
        jnp.asarray(psi_np), jnp.asarray(fx["box_index"]),
        r_mu=r_mu_fine, lattice=fine_lattice, norm="ortho", kvecs_frac=jnp.asarray(fx["kvecs"]),
    )
    assert got_fine.dtype == jnp.dtype(dtype)
    assert _rel_err(got_fine, _direct_dft(u_fine, norm="ortho")) < tol

    # C. Off-grid continuous fractional coordinates u_frac via (Gx, Gy, Gz, mask) (single k)
    u_cont = rng.uniform(0.0, 1.0, size=(19, 3))
    k0 = 2
    g0 = fx["gvecs"][k0]
    m0 = fx["gmask"][k0] > 0
    plan_k0 = SphereBoxPlan.from_gvecs(g0[:, 0], g0[:, 1], g0[:, 2], fft_grid, mask=m0)
    got_cont = plan_k0.to_points(
        jnp.asarray(psi_np[k0]),
        Gx=jnp.asarray(g0[:, 0]), Gy=jnp.asarray(g0[:, 1]), Gz=jnp.asarray(g0[:, 2]),
        mask=jnp.asarray(m0), u_frac=u_cont, norm="backward", kvecs_frac=jnp.asarray(fx["kvecs"][k0]),
    )
    assert got_cont.dtype == jnp.dtype(dtype)
    assert _rel_err(got_cont, _direct_dft(u_cont, norm="backward")[k0]) < tol


@pytest.mark.parametrize("dtype,tol", [(np.complex128, 1e-13), (np.complex64, 1e-5)])
@pytest.mark.parametrize("norm", ["ortho", "forward", "backward"])
def test_sphere_box_plan_from_points_is_exact_adjoint_of_to_points(dtype, tol, norm):
    """Pair test for ``SphereBoxPlan.from_points``: ``<v, to_points(c)> == <from_points(v), c>``
    for on-grid, fine-lattice off-grid, and continuous fractional ``u_frac``."""
    from common.sphere_fft import SphereBoxPlan

    rng = np.random.default_rng(319 + hash(norm) % 100)
    fft_grid = (12, 14, 16)
    fx = _make_sphere_fixture(rng, fft_grid=fft_grid, nk=3, cutoff_sq=4.8)
    nk, nb, nspinor, ngkmax = 3, 2, 2, fx["ngkmax"]
    psi_np = (rng.standard_normal((nk, nb, nspinor, ngkmax))
              + 1j * rng.standard_normal((nk, nb, nspinor, ngkmax))).astype(dtype)
    psi_np = np.where(fx["gmask"][:, None, None, :] > 0, psi_np, 0.0).astype(dtype)
    plan = SphereBoxPlan.from_box_index(fx["box_index"], fft_grid)

    def _check_adjoint(v_np, **kw):
        fwd = plan.to_points(jnp.asarray(psi_np), jnp.asarray(fx["box_index"]), norm=norm, **kw)
        adj = plan.from_points(jnp.asarray(v_np), jnp.asarray(fx["box_index"]), norm=norm, **kw)
        assert adj.dtype == jnp.dtype(dtype)
        lhs = complex(np.vdot(v_np.astype(np.complex128), np.asarray(fwd, dtype=np.complex128)))
        rhs = complex(np.vdot(np.asarray(adj, dtype=np.complex128), psi_np.astype(np.complex128)))
        assert abs(lhs - rhs) <= tol * max(abs(lhs), abs(rhs), 1.0)

    n_mu = 23
    v_np = (rng.standard_normal((nk, nb, nspinor, n_mu))
            + 1j * rng.standard_normal((nk, nb, nspinor, n_mu))).astype(dtype)
    kvecs = jnp.asarray(fx["kvecs"])

    # A. On-grid (lattice == fft_grid)
    r_on = np.stack([rng.integers(0, n, size=n_mu) for n in fft_grid], axis=-1).astype(np.int32)
    _check_adjoint(v_np, r_mu=r_on, lattice=fft_grid, kvecs_frac=kvecs)

    # B. Fine sub-grid off-grid (ES Type-1 NUFFT)
    fine_lat = (120, 140, 160)
    r_fine = np.stack([rng.integers(0, n, size=n_mu) for n in fine_lat], axis=-1).astype(np.int32)
    _check_adjoint(v_np, r_mu=r_fine, lattice=fine_lat, kvecs_frac=kvecs)

    # C. Continuous u_frac with single k and (Gx, Gy, Gz, mask)
    u_cont = rng.uniform(0.0, 1.0, size=(17, 3))
    k0 = 1
    g0, m0 = fx["gvecs"][k0], fx["gmask"][k0] > 0
    v0 = (rng.standard_normal((nb, nspinor, 17)) + 1j * rng.standard_normal((nb, nspinor, 17))).astype(dtype)
    plan_k0 = SphereBoxPlan.from_gvecs(g0[:, 0], g0[:, 1], g0[:, 2], fft_grid, mask=m0)
    fwd0 = plan_k0.to_points(
        jnp.asarray(psi_np[k0]), Gx=jnp.asarray(g0[:, 0]), Gy=jnp.asarray(g0[:, 1]),
        Gz=jnp.asarray(g0[:, 2]), mask=jnp.asarray(m0), u_frac=u_cont,
        norm=norm, kvecs_frac=jnp.asarray(fx["kvecs"][k0]),
    )
    adj0 = plan_k0.from_points(
        jnp.asarray(v0), Gx=jnp.asarray(g0[:, 0]), Gy=jnp.asarray(g0[:, 1]),
        Gz=jnp.asarray(g0[:, 2]), mask=jnp.asarray(m0), u_frac=u_cont,
        norm=norm, kvecs_frac=jnp.asarray(fx["kvecs"][k0]),
    )
    lhs0 = complex(np.vdot(v0.astype(np.complex128), np.asarray(fwd0, dtype=np.complex128)))
    rhs0 = complex(np.vdot(np.asarray(adj0, dtype=np.complex128), psi_np[k0].astype(np.complex128)))
    assert abs(lhs0 - rhs0) <= tol * max(abs(lhs0), abs(rhs0), 1.0)


# ===========================================================================
# 4. gw.hartree / common.mtxel_sweep: pruned forward+backward verification
# ===========================================================================

def test_hartree_and_mtxel_sweep_pruned_forward_and_backward_parity(monkeypatch):
    from common.mtxel_sweep import (
        SweepGeometry,
        blocks_to_host,
        four_current_potential_operator,
        local_potential_operator,
        sweep_matrix_elements,
    )
    from common.sphere_fft import SphereBoxPlan

    mesh = _mesh_local()
    rng = np.random.default_rng(404)
    fft_grid = (12, 14, 16)
    fx = _make_sphere_fixture(rng, fft_grid=fft_grid, nk=2, cutoff_sq=5.0)
    nk, nb, ns = 2, 4, 4
    psi_np = (rng.standard_normal((nk, nb, ns, fx["ngkmax"]))
              + 1j * rng.standard_normal((nk, nb, ns, fx["ngkmax"])))
    psi_np *= fx["gmask"][:, None, None, :]
    V0 = rng.standard_normal(fft_grid)
    V1 = rng.standard_normal((3, *fft_grid))
    vol = 123.45

    # Track calls to plan_to_rbox (pruned IFFT) and plan_to_gsphere (pruned forward FFT).
    calls = {"to_rbox": [], "to_gsphere": []}
    orig_to_rbox = SphereBoxPlan.plan_to_rbox
    orig_to_gsphere = SphereBoxPlan.plan_to_gsphere

    def spy_to_rbox(self, *args, **kwargs):
        calls["to_rbox"].append((self.is_full, self.bbox_shape))
        return orig_to_rbox(self, *args, **kwargs)

    def spy_to_gsphere(self, *args, **kwargs):
        calls["to_gsphere"].append((self.is_full, self.bbox_shape))
        return orig_to_gsphere(self, *args, **kwargs)

    monkeypatch.setattr(SphereBoxPlan, "plan_to_rbox", spy_to_rbox)
    monkeypatch.setattr(SphereBoxPlan, "plan_to_gsphere", spy_to_gsphere)

    sh_psi = NamedSharding(mesh, P(None, ("x", "y"), None, None))
    psi_dev = jax.device_put(jnp.asarray(psi_np), sh_psi)
    geom = SweepGeometry(
        mesh=mesh, fft_grid=fft_grid, ngkmax=fx["ngkmax"],
        nb=nb, ns=ns, nk=nk, cell_volume=vol,
    )

    # Scalar local_potential_operator (delegated to by gw.hartree)
    op_scalar = local_potential_operator(geom, V0)
    H_s = blocks_to_host(
        sweep_matrix_elements(
            psi_dev, operator=op_scalar, geom=geom,
            gvecs=fx["gvecs"], gmask=fx["gmask"],
            box_index=fx["box_index"], kvecs=fx["kvecs"],
        ),
        nb=nb,
    )
    assert any(not is_full for is_full, _ in calls["to_rbox"]), "expected pruned backward IFFT"
    assert any(not is_full for is_full, _ in calls["to_gsphere"]), "expected pruned forward FFT"

    # Reference scalar matrix element: <m|V0|n> = (1/N_r) * sum_r conj(u_m(r)) V0(r) u_n(r)
    box_ref = _ref_scatter_full_box(psi_np, fx["box_index"], fft_grid)
    u_r = np.fft.ifftn(box_ref, axes=(-3, -2, -1), norm="ortho")
    H_s_ref = np.einsum("kmsxyz,xyz,knsxyz->kmn", np.conj(u_r), V0, u_r)
    assert _rel_err(H_s, H_s_ref) < 1e-13

    # Four-current operator (delegated to by gw.hartree with_transverse=True)
    calls["to_rbox"].clear()
    calls["to_gsphere"].clear()
    op_4c = four_current_potential_operator(geom, V0, V1, charge_nspinor=2)
    H_4c = blocks_to_host(
        sweep_matrix_elements(
            psi_dev, operator=op_4c, geom=geom,
            gvecs=fx["gvecs"], gmask=fx["gmask"],
            box_index=fx["box_index"], kvecs=fx["kvecs"],
        ),
        nb=nb,
    )
    assert any(not is_full for is_full, _ in calls["to_rbox"])
    assert any(not is_full for is_full, _ in calls["to_gsphere"])

    from common.gamma_matrices import gamma_apply, gamma_perm_phase
    H_c0_ref = np.einsum("kmsxyz,xyz,knsxyz->kmn", np.conj(u_r[:, :, :2]), V0, u_r[:, :, :2])
    v_ket = np.zeros_like(u_r)
    for i, (perm, phase) in enumerate(gamma_perm_phase(mu) for mu in (1, 2, 3)):
        v_ket = v_ket + V1[i] * np.asarray(gamma_apply(jnp.asarray(u_r), perm, phase, axis=2))
    H_c1_ref = np.einsum("kmsxyz,knsxyz->kmn", np.conj(u_r), v_ket)
    assert _rel_err(H_4c[:, 0], H_c0_ref) < 1e-13
    assert _rel_err(H_4c[:, 1], H_c1_ref) < 1e-13


# ===========================================================================
# 5. gw.qsgw_density.rho_from_wfns (bands_density via SphereBoxPlan.to_rbox)
# ===========================================================================

def test_qsgw_density_bands_density_parity():
    from gw.qsgw_density import rho_from_wfns

    mesh = _mesh_local()
    rng = np.random.default_rng(505)
    fft_grid = (12, 14, 16)
    fx = _make_sphere_fixture(rng, fft_grid=fft_grid, nk=2, cutoff_sq=5.0)
    nk, nb, ns = 2, 4, 2
    vol = 87.5
    f_spin = 1.0
    psi_np = (rng.standard_normal((nk, nb, ns, fx["ngkmax"]))
              + 1j * rng.standard_normal((nk, nb, ns, fx["ngkmax"])))
    psi_np *= fx["gmask"][:, None, None, :]
    occ = np.array([[1.0, 1.0, 0.25, 0.0], [1.0, 0.5, 0.0, 0.0]], dtype=np.float64)
    kw = np.array([0.5, 0.5], dtype=np.float64)

    sh_psi = NamedSharding(mesh, P(None, ("x", "y"), None, None))
    psi_dev = jax.device_put(jnp.asarray(psi_np), sh_psi)

    rho_got = np.asarray(rho_from_wfns(
        psi_dev, occ, kw, mesh=mesh, box_index=fx["box_index"],
        fft_grid=fft_grid, cell_volume=vol, spin_degeneracy=f_spin,
    ))
    box_ref = _ref_scatter_full_box(psi_np, fx["box_index"], fft_grid)
    scale = np.sqrt(np.prod(fft_grid) / vol)
    psi_r_ref = np.fft.ifftn(box_ref, axes=(-3, -2, -1), norm="ortho") * scale
    rho_ref = np.einsum("k,kn,knsxyz->xyz", f_spin * kw, occ, np.abs(psi_r_ref) ** 2)
    assert _rel_err(rho_got, rho_ref) < 1e-13

    # Also test rotated U path (exercises g_split / band_2d with SphereBoxPlan.to_rbox).
    U_list = []
    for _ in range(nk):
        M = rng.standard_normal((nb, nb)) + 1j * rng.standard_normal((nb, nb))
        Q, _ = np.linalg.qr(M)
        U_list.append(Q)
    U_np = np.stack(U_list, axis=0)
    U_dev = jax.device_put(jnp.asarray(U_np), NamedSharding(mesh, P(None, "x", "y")))
    rho_rot = np.asarray(rho_from_wfns(
        psi_dev, occ, kw, mesh=mesh, box_index=fx["box_index"],
        fft_grid=fft_grid, cell_volume=vol, spin_degeneracy=f_spin, U=U_dev,
    ))
    psi_rot_np = np.einsum("kmn,kmsg->knsg", U_np, psi_np)
    psi_r_rot = np.fft.ifftn(_ref_scatter_full_box(psi_rot_np, fx["box_index"], fft_grid),
                             axes=(-3, -2, -1), norm="ortho") * scale
    rho_rot_ref = np.einsum("k,kn,knsxyz->xyz", f_spin * kw, occ, np.abs(psi_r_rot) ** 2)
    assert _rel_err(rho_rot, rho_rot_ref) < 1e-13


# ===========================================================================
# 6. gw.mixed_basis_pair_convolution ordered SphereBoxPlan.box_transform parity
# ===========================================================================

def test_mixed_basis_pair_convolution_box_transform_parity():
    from common.sphere_fft import SphereBoxPlan
    from gw.mixed_basis_pair_convolution import (
        MixedBasisPairConvolution,
        PairOperand,
        SphereSet,
        SphereTransport,
    )

    rng = np.random.default_rng(606)
    # Direct ordered signed-Miller support parity (router vs force_xla vs numpy)
    fft_grid = (8, 8, 8)
    sup = (np.array([-2, -1, 0, 1, 2]), np.array([-1, 0, 1]), np.array([-2, -1, 0, 1]))
    plan = SphereBoxPlan.from_supports(fft_grid, *sup, preserve_order=True)
    x_in = rng.standard_normal((2, 5, 3, 4)) + 1j * rng.standard_normal((2, 5, 3, 4))
    fn_r = plan.box_transform(sign=+1, norm="forward", compact_input=True, force_xla=False)
    fn_x = plan.box_transform(sign=+1, norm="forward", compact_input=True, force_xla=True)
    assert _rel_err(fn_r(jnp.asarray(x_in)), fn_x(jnp.asarray(x_in))) < 1e-13

    # Full MixedBasisPairConvolution router vs xla parity (both trace and scalar products)
    mesh = _mesh_local()
    all_g = np.stack(np.meshgrid(*[[-2, -1, 0, 1, 2]] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    kfr = np.stack(np.unravel_index(np.arange(8), (2, 2, 2)), axis=1) / 2.0

    def _sph(fr, cut):
        rows = [all_g[np.sum((all_g + k[None]) ** 2, axis=1) <= cut] for k in fr]
        wm = max(r.shape[0] for r in rows)
        w = wm + ((-wm) % max(int(mesh.size), 1))
        g_ = np.zeros((len(rows), w, 3), dtype=np.int64)
        ng = np.array([r.shape[0] for r in rows], dtype=np.int64)
        for i, r in enumerate(rows):
            g_[i, :r.shape[0]] = r
        return SphereSet(g_, ng, fr), w

    sa, wa = _sph(kfr, 1.55)
    sc, wc = _sph(kfr, 1.05)
    so, _ = _sph(kfr[[0, 2, 5]], 1.55)
    opa = PairOperand(sa, SphereTransport.identity(sa, 1))
    opc = PairOperand(sc, SphereTransport.identity(sc, 1))
    Ad = jax.device_put(
        jnp.asarray(rng.standard_normal((8, wa, 1, wa, 1)) + 1j * rng.standard_normal((8, wa, 1, wa, 1))),
        NamedSharding(mesh, P(None, "x", None, "y", None)),
    )
    Cd = jax.device_put(
        jnp.asarray(rng.standard_normal((8, wc, wc)) + 1j * rng.standard_normal((8, wc, wc))),
        NamedSharding(mesh, P(None, "x", "y")),
    )
    from ffi import fft as F
    with F.xla_reference():
        cr = MixedBasisPairConvolution(mesh, kgrid=(2, 2, 2), fft_grid=(6, 6, 6),
                                       left=opa, right=opc, out=so, product="scalar", backend="router")
        cx = MixedBasisPairConvolution(mesh, kgrid=(2, 2, 2), fft_grid=(6, 6, 6),
                                       left=opa, right=opc, out=so, product="scalar", backend="xla")
        assert _rel_err(jax.device_get(cr(Ad, Cd)), jax.device_get(cx(Ad, Cd))) < 1e-13


# ===========================================================================
# 7. psp.dft_operators & psp.h_dft parity (scalar & noncollinear spin-matrix)
# ===========================================================================

@pytest.mark.parametrize("magnetic", [False, True])
def test_psp_dft_operators_and_h_dft_parity(magnetic):
    from common.sphere_fft import SphereBoxPlan, sphere_plan_context
    from psp.dft_operators import (
        HamiltonianK,
        apply_H_k,
        apply_H_k_batched,
        apply_H_k_from_G,
        build_matrix_k,
    )
    from psp.h_dft import _apply_H_sparse, make_apply_H

    rng = np.random.default_rng(707 + int(magnetic))
    fft_grid = (12, 14, 16)
    fx = _make_sphere_fixture(rng, fft_grid=fft_grid, nk=1, cutoff_sq=4.8)
    ng_act = int(fx["ngk"][0])
    ngkmax = fx["ngkmax"]
    ns = 2 if magnetic else 1
    nb = 4

    # Build gvecs with explicit (0,0,0) tail padding (exact setup_H_k_from_kvec layout).
    g = fx["gvecs"][0].copy()
    g[ng_act:] = 0
    mask = np.arange(ngkmax) < ng_act
    Gx, Gy, Gz = (jnp.asarray(g[:, a], dtype=jnp.int32) for a in range(3))
    mask_j = jnp.asarray(mask, dtype=jnp.bool_)

    T_diag = np.where(mask, rng.uniform(0.1, 10.0, size=ngkmax), 1e10)
    if magnetic:
        V_loc = rng.standard_normal(fft_grid)
        Bx, By, Bz = (rng.standard_normal(fft_grid) for _ in range(3))
        V_scf = np.stack([
            np.stack([V_loc + Bz, Bx - 1j * By]),
            np.stack([Bx + 1j * By, V_loc - Bz]),
        ]).astype(np.complex128)
    else:
        V_scf = rng.standard_normal(fft_grid).astype(np.float64)

    n_proj = 5
    vnl_Z = (rng.standard_normal((n_proj, ngkmax)) + 1j * rng.standard_normal((n_proj, ngkmax)))
    vnl_Z[:, ~mask] = 0.0
    E_raw = rng.standard_normal((ns, ns, n_proj, n_proj)) + 1j * rng.standard_normal((ns, ns, n_proj, n_proj))
    vnl_E = 0.5 * (E_raw + np.conj(np.transpose(E_raw, (1, 0, 3, 2))))

    psi_G_np = rng.standard_normal((nb, ns, ngkmax)) + 1j * rng.standard_normal((nb, ns, ngkmax))
    # Put garbage in padded slots to test mask isolation.
    psi_G_np[:, :, ~mask] = 123.0 - 456.0j

    # Exact NumPy reference Hamiltonian H|psi>
    psi_G_m = np.where(mask[None, None, :], psi_G_np, 0.0)
    psi_box_ref = np.zeros((nb, ns, *fft_grid), dtype=np.complex128)
    for ig in range(ng_act):
        psi_box_ref[:, :, g[ig, 0] % fft_grid[0], g[ig, 1] % fft_grid[1], g[ig, 2] % fft_grid[2]] = psi_G_m[:, :, ig]
    psi_r_ref = np.fft.ifftn(psi_box_ref, axes=(-3, -2, -1), norm="ortho")
    Vpsi_r_ref = np.einsum("abxyz,vbxyz->vaxyz", V_scf, psi_r_ref) if magnetic else (psi_r_ref * V_scf)
    Vpsi_box_ref = np.fft.fftn(Vpsi_r_ref, axes=(-3, -2, -1), norm="ortho")
    Vpsi_G_ref = np.zeros((nb, ns, ngkmax), dtype=np.complex128)
    for ig in range(ng_act):
        Vpsi_G_ref[:, :, ig] = Vpsi_box_ref[:, :, g[ig, 0] % fft_grid[0], g[ig, 1] % fft_grid[1], g[ig, 2] % fft_grid[2]]
    proj = np.einsum("rg,nsg->nsr", np.conj(vnl_Z), psi_G_m)
    vnl_G_ref = np.einsum("stpq,ntq,pg->nsg", vnl_E, proj, vnl_Z)
    vnl_G_ref[:, :, ~mask] = 0.0
    H_ref = T_diag[None, None, :] * psi_G_m + Vpsi_G_ref + vnl_G_ref
    H_mn_ref = np.einsum("msG,nsG->mn", np.conj(psi_G_m), H_ref)

    T_j, V_j, Z_j, E_j = jnp.asarray(T_diag), jnp.asarray(V_scf), jnp.asarray(vnl_Z), jnp.asarray(vnl_E)
    psi_G_j = jnp.asarray(psi_G_np)

    # 1. apply_H_k_from_G (per-k compact SphereBoxPlan + zero-sentinel gather)
    got_G = apply_H_k_from_G(psi_G_j, T_j, V_j, Gx, Gy, Gz, Z_j, E_j, mask_j)
    assert _rel_err(got_G, H_ref) < 1e-13

    # 2. apply_H_k_batched
    got_bat = apply_H_k_batched(psi_G_j, T_j, V_j, Gx, Gy, Gz, Z_j, E_j, mask_j, vector_batch=2)
    assert _rel_err(got_bat, H_ref) < 1e-13

    # 3. apply_H_k (from full box, donated) & build_matrix_k
    got_box = apply_H_k(jnp.asarray(psi_box_ref), T_j, V_j, Gx, Gy, Gz, Z_j, E_j, mask_j)
    assert _rel_err(got_box, H_ref) < 1e-13
    got_mn = build_matrix_k(jnp.asarray(psi_box_ref), T_j, V_j, Gx, Gy, Gz, Z_j, E_j, mask_j)
    assert _rel_err(got_mn, H_mn_ref) < 1e-13

    # 4. psp.h_dft.make_apply_H and _apply_H_sparse (both uncontexted & under sphere_plan_context)
    H_k = HamiltonianK(
        T_diag=T_j, V_scf=V_j, Gx=Gx, Gy=Gy, Gz=Gz,
        vnl_Z=Z_j, vnl_E=E_j, h_diag=T_j, mask=mask_j, nG=ng_act, fft_grid=fft_grid,
    )
    fn_H = make_apply_H(H_k)
    assert _rel_err(fn_H(psi_G_j), H_ref) < 1e-13
    plan = SphereBoxPlan.from_gvecs(g[:, 0], g[:, 1], g[:, 2], fft_grid, mask=mask)
    with sphere_plan_context(plan):
        got_sp = _apply_H_sparse(psi_G_j, T_j, V_j, Gx, Gy, Gz, Z_j, E_j, mask_j, *fft_grid)
        assert _rel_err(got_sp, H_ref) < 1e-13


# ===========================================================================
# 8. psp.scf_potential.build_rho_val_from_wfn parity (full_bz & ibz star-wedge)
# ===========================================================================

@pytest.mark.parametrize("domain", ["full_bz", "ibz"])
def test_psp_scf_potential_build_rho_val_from_wfn_parity(domain):
    from psp.scf_potential import build_rho_val_from_wfn
    from wfn_loader import IBZRows

    rng = np.random.default_rng(808 + (1 if domain == "ibz" else 0))
    fft_grid = (10, 12, 14)
    nk = 3
    n_occ = 2
    ns = 1
    vol = 95.0
    fx = _make_sphere_fixture(rng, fft_grid=fft_grid, nk=nk, cutoff_sq=4.2)
    psi_all = (rng.standard_normal((nk, n_occ, ns, fx["ngkmax"]))
               + 1j * rng.standard_normal((nk, n_occ, ns, fx["ngkmax"])))
    psi_all *= fx["gmask"][:, None, None, :]

    class _StubWfn:
        cell_volume = vol

        def box_index(self, *, k="full_bz"):
            if k == "full_bz":
                return fx["box_index"]
            if isinstance(k, IBZRows):
                return fx["box_index"][list(k.rows)]
            return fx["box_index"][list(k)]

        def load_process_local(self, *, bands, k, **_kw):
            b0, b1 = bands
            rows = list(k.rows) if isinstance(k, IBZRows) else list(k)
            return jnp.asarray(psi_all[rows, b0:b1])

    # Identity symmetry group so star-wedge = all k with weight 1 each, exercising both arms cleanly.
    eye3 = np.eye(3, dtype=np.int64)[None, :, :]
    zero3 = np.zeros((1, 3), dtype=np.float64)

    class _StubSym:
        parent_k_domain = domain
        nk_tot = nk
        irr_idx_k = np.arange(nk, dtype=np.int64)
        sym_idx_k = np.zeros(nk, dtype=np.int32)
        sym_mats_k = np.broadcast_to(np.eye(3, dtype=np.int32), (2, 3, 3)).copy()
        active_symmetry_rows = np.array([0], dtype=np.int64)
        sym_matrices = eye3
        translations = zero3

        def fft_grid_pullback(self, rows, grid):
            del rows
            return np.arange(int(np.prod(grid)), dtype=np.int32)[None, :]

    meta = SimpleNamespace(fft_grid=fft_grid, nspinor=ns)
    got = np.asarray(build_rho_val_from_wfn(_StubWfn(), _StubSym(), meta, n_occ, verbose=False))

    box_ref = _ref_scatter_full_box(psi_all, fx["box_index"], fft_grid)
    psi_r_ref = np.fft.ifftn(box_ref, axes=(-3, -2, -1), norm="ortho")
    spin_factor = 2 if ns == 1 else 1
    rho_ref = np.sum(np.abs(psi_r_ref) ** 2, axis=(0, 1, 2)) * (spin_factor / nk) * (np.prod(fft_grid) / vol)
    assert _rel_err(got, rho_ref) < 1e-13
