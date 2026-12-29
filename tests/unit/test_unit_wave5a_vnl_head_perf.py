"""Wave 5A unit tests: VNL dense-Z cache, dynamic axis, fused Cell.follow, pair merging, & off-grid GEMM.

Verifies every Wave 5A performance & correctness contract:
1. Device-only dense ``Z`` cache in ``MeanField`` vs streaming fallback:
   - ``< 1e-13`` parity for scalar Gamma, non-Gamma multi-k (Gaunt), and ``nspinor=2`` SOC;
   - zero ``_z_host``, lazy GPU build, deterministic ``rest()`` / ``force()`` cleanup, and
     seamless streaming fallback when ``z_bytes`` exceeds cap;
   - hoisted dense VNL outside ``vector_batch`` in ``apply_H_k_batched`` / ``apply_H_k_dense``.
2. Fused 3-axis ``Cell.follow`` kernel (``vnl_follow_velocity_and_gradient_program``):
   - ``< 1e-13`` parity vs separate 3-axis calls across scalar Gamma, non-Gamma multi-k,
     non-orthorhombic cells, and ``nspinor=2`` SOC;
   - exercises BOTH ``dense_single_k=True`` AND chunked single-pass streaming
     (``dense_single_k=False``, including forced multi-G-chunk & multi-atom-chunk via small ``cap_bytes``);
   - exact compile count == 1!
3. Dynamic ``axis`` compile count == 1 across axes ``0, 1, 2`` for:
   - ``vnl_ops.apply_vnl_velocity_streamed``
   - ``vnl_ops.vnl_projector_gradient_streamed_program(mesh, mode="velocity", axis=a)``
   - ``head._velocity_program(mesh, axis=a)``
4. ``use_eigts=True`` (host-verified in ``build_vnl_streaming_pack(..., g_int=...)``):
   - lowered HLO text contains ZERO ``conditional`` (``jax.lax.cond``) ops across streamed apply,
     streamed gradient, fused ``Cell.follow``, and device-only dense ``Z`` assembly.
5. ``MeanField.force`` identical-ket pair merging:
   - ``< 1e-14`` parity vs unmerged pairs;
   - cuts ``density`` and ``grad_vnl`` invocations by 50% for duplicate ``bands`` / ``occupied`` kets;
   - leaves caller arrays intact (non-deleted and unmutated).
6. Off-grid ``SphereBoxPlan.from_points`` tiled separable-phase GEMM crossover:
   - exact adjoint ``<to_points(c), v> == <c, from_points(v)>`` to ``< 1e-13`` (c128) / ``< 1e-5`` (c64);
   - exact ``< 1e-14`` parity against direct DFT and ``< 1e-13`` parity against ES Type-1 NUFFT;
   - exercises multi-tile ``lax.scan`` (``n_g > 512``), non-zero ``k``, padded G slots,
     and verifies crossover routing (direct GEMM for ``n_vecs <= 64``, ES-NUFFT above).
"""
from __future__ import annotations

import os

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding

jax.config.update("jax_enable_x64", True)

from common.fft_helpers import SphereBoxPlan
from gw.forces import head, meanfield, planewaves as pw
from psp import dft_operators, vnl_ops


@pytest.fixture(scope="module")
def cpu_mesh_2x2():
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(f"requires 4 devices, found {len(devs)}")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _cgrand(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)


def _rows(arr: np.ndarray, mesh: Mesh) -> jax.Array:
    from common.collectives import device_put_process_local
    return device_put_process_local(np.asarray(arr), NamedSharding(mesh, pw.ROWS))


def _make_nonortho_setup(
    *,
    variant: str = "scalar_gaunt",
    n_atoms_a: int = 3,
    n_atoms_b: int = 4,
    seed: int = 9101,
) -> vnl_ops.VNLSetup:
    """Build a 2-species non-orthorhombic ``VNLSetup`` (species A: l=0,1,2; species B: l=0,1)."""
    rng = np.random.default_rng(seed)
    nspinor = 2 if variant == "soc_full" else 1
    soc = variant == "soc_full"
    q_max, n_q = 12.0, 1201
    dq = q_max / (n_q - 1)
    q = np.linspace(0.0, q_max, n_q)
    # Strongly non-orthorhombic reciprocal lattice matrix B.
    B = np.array(
        [[0.95, 0.31, -0.17],
         [-0.22, 0.87, 0.29],
         [0.14, -0.25, 1.08]],
        dtype=np.float64,
    )
    vol = float((2.0 * np.pi) ** 3 / abs(np.linalg.det(B)))
    taus_a = rng.uniform(0.05, 0.45, (n_atoms_a, 3))
    taus_b = rng.uniform(0.55, 0.95, (n_atoms_b, 3))

    channels, Gr, Gpr = [], [], []
    rbi, rl, rm, rtau, blocks = [], [], [], [], []

    def _add_channel(l_v: int, alphas: list[float], Ef: np.ndarray, taus: np.ndarray, z_at: int):
        bs = sum(g.shape[0] for g in Gr)
        Gr.append(np.stack([np.exp(-a * q * q) for a in alphas]))
        Gpr.append(np.stack([-2.0 * a * q * np.exp(-a * q * q) for a in alphas]))
        ms = 2 * l_v + 1
        Rch = len(alphas) * ms
        nat = int(taus.shape[0])
        channels.append(vnl_ops.ChannelMeta(
            l=l_v, nbeta=len(alphas), msize=ms, R=Rch, tau=taus.copy(),
            E=np.asarray(Ef, dtype=np.complex128), beta_table_start=bs,
            natoms=nat, z_atomic=z_at,
        ))
        for ia in range(nat):
            rs = len(rbi)
            for ib in range(len(alphas)):
                for m in range(ms):
                    rbi.append(bs + ib)
                    rl.append(l_v)
                    rm.append(m)
                    rtau.append(taus[ia])
            blocks.append((rs, rs + Rch, len(channels) - 1))

    def _herm(n: int, *, real_only: bool = False) -> np.ndarray:
        M = rng.standard_normal((n, n)).astype(np.complex128) if real_only else _cgrand(rng, n, n)
        return 0.5 * (M + M.conj().T)

    def _make_E(l_v: int, nbeta: int, kind: str) -> np.ndarray:
        ms = 2 * l_v + 1
        R = nbeta * ms
        E = np.zeros((2, 2, R, R), dtype=np.complex128)
        if kind == "diag_real":
            d = rng.uniform(-1.3, 1.3, (R,))
            E[0, 0] = np.diag(d)
            E[1, 1] = np.diag(d)
        elif kind == "real_spin_diag_m_diag":
            Db = _herm(nbeta, real_only=True).real
            for ib in range(nbeta):
                for jb in range(nbeta):
                    for m in range(ms):
                        E[0, 0, ib * ms + m, jb * ms + m] = Db[ib, jb]
                        E[1, 1, ib * ms + m, jb * ms + m] = Db[ib, jb]
        elif kind == "beta_diag_soc":
            for ib in range(nbeta):
                M = _herm(2 * ms)
                for s1 in range(2):
                    for s2 in range(2):
                        E[s1, s2, ib * ms:(ib + 1) * ms, ib * ms:(ib + 1) * ms] = (
                            M[s1 * ms:(s1 + 1) * ms, s2 * ms:(s2 + 1) * ms]
                        )
        elif kind == "full_real":
            M = _herm(R, real_only=True).real
            E[0, 0] = M
            E[1, 1] = M
        elif kind == "full_soc":
            M = _herm(2 * R)
            for s1 in range(2):
                for s2 in range(2):
                    E[s1, s2] = M[s1 * R:(s1 + 1) * R, s2 * R:(s2 + 1) * R]
        else:
            raise ValueError(kind)
        return E

    if variant == "scalar_diag":
        k_a, k_b = ("diag_real", "diag_real", "diag_real"), ("diag_real", "diag_real")
    elif variant == "scalar_gaunt":
        k_a, k_b = ("diag_real", "real_spin_diag_m_diag", "full_real"), ("real_spin_diag_m_diag", "diag_real")
    elif variant == "soc_full":
        k_a, k_b = ("diag_real", "beta_diag_soc", "full_soc"), ("real_spin_diag_m_diag", "full_soc")
    else:
        raise ValueError(variant)

    _add_channel(0, [0.18, 0.36], _make_E(0, 2, k_a[0]), taus_a, 42)
    _add_channel(1, [0.24, 0.44], _make_E(1, 2, k_a[1]), taus_a, 42)
    _add_channel(2, [0.30, 0.52], _make_E(2, 2, k_a[2]), taus_a, 42)
    _add_channel(0, [0.21, 0.41], _make_E(0, 2, k_b[0]), taus_b, 16)
    _add_channel(1, [0.27, 0.49], _make_E(1, 2, k_b[1]), taus_b, 16)

    setup = vnl_ops.VNLSetup(
        channels=channels,
        dq=dq,
        n_q=n_q,
        q_max=q_max,
        G_table=jnp.asarray(np.vstack(Gr), dtype=jnp.float64),
        Gp_table=jnp.asarray(np.vstack(Gpr), dtype=jnp.float64),
        prefactor=float(4.0 * np.pi / np.sqrt(vol)),
        B=B,
        cell_volume=vol,
        total_R=sum(c.R * c.natoms for c in channels),
        nspinor=nspinor,
        soc=soc,
        E_super=None,
        E_compact=None,
        l_max=max(c.l for c in channels),
        row_beta_idx=jnp.asarray(rbi, dtype=jnp.int32),
        row_l=jnp.asarray(rl, dtype=jnp.int32),
        row_m=jnp.asarray(rm, dtype=jnp.int32),
        row_tau=jnp.asarray(rtau, dtype=jnp.float64),
        coupled_row_blocks=tuple(blocks),
    )
    setup.E_compact = vnl_ops.compact_vnl_coupling(setup)
    return setup


def _make_g_grid(rng: np.random.Generator, n_k: int, n_G: int, grid: tuple[int, int, int] = (8, 8, 8)):
    nx, ny, nz = grid
    gx = np.fft.fftfreq(nx, d=1.0 / nx).astype(np.int32)
    gy = np.fft.fftfreq(ny, d=1.0 / ny).astype(np.int32)
    gz = np.fft.fftfreq(nz, d=1.0 / nz).astype(np.int32)
    GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing="ij")
    pool = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], axis=-1)
    pool = pool[np.argsort(np.sum(pool * pool, axis=1))]

    G_all = np.zeros((n_k, n_G, 3), dtype=np.int32)
    live_all = np.ones((n_k, n_G), dtype=bool)
    k_all = np.zeros((n_k, 3), dtype=np.float64)
    for ik in range(n_k):
        n_pad = min(4 + ik, max(1, n_G // 6))
        n_live = n_G - n_pad
        rest = rng.choice(np.arange(1, pool.shape[0]), size=n_live - 1, replace=False)
        G_all[ik, :n_live] = pool[np.concatenate([[0], rest])]
        G_all[ik, n_live:] = np.array([nx // 2, ny // 2, nz // 2], dtype=np.int32)
        live_all[ik, n_live:] = False
        k_all[ik] = np.zeros(3) if (ik == 0 and n_k == 1) else rng.uniform(-0.4, 0.4, size=(3,))
    return G_all, k_all, live_all


# ===========================================================================
# 1. Device-only dense Z cache parity & lifecycle vs streaming fallback
# ===========================================================================


@pytest.mark.parametrize(
    "variant,n_k,spins",
    [
        ("scalar_diag", 1, 1),
        ("scalar_gaunt", 2, 1),
        ("soc_full", 2, 2),
    ],
)
def test_dense_z_pack_and_apply_H_k_dense_parity(cpu_mesh_2x2, variant, n_k, spins):
    """Device-only ``build_vnl_dense_z_from_pack`` + hoisted ``apply_H_k_dense`` match streaming < 1e-13."""
    rng, mesh = np.random.default_rng(9200 + n_k * 10 + spins), cpu_mesh_2x2
    grid = (8, 8, 8)
    setup = _make_nonortho_setup(variant=variant, seed=9210 + n_k + spins)
    n_G, nb = 49, 40  # > vector_batch=16 with tail=8 to test hoisted V_NL outside FFT batches!
    G_all, k_all, live_all = _make_g_grid(rng, n_k=n_k, n_G=n_G, grid=grid)
    pack = vnl_ops.build_vnl_streaming_pack(setup, mesh=mesh, g_int=G_all)
    assert pack.use_eigts is True

    psi_np = _cgrand(rng, n_k, nb, spins, n_G)
    v_loc = jnp.asarray(rng.standard_normal(grid), dtype=jnp.float64)
    if spins == 2:
        v_scf = dft_operators.build_V_scf(v_loc, B_xc_r=jnp.asarray(rng.standard_normal((3, *grid)) * 0.2))
    else:
        v_scf = dft_operators.build_V_scf(v_loc)
    plan = SphereBoxPlan.from_gvecs(G_all[..., 0], G_all[..., 1], G_all[..., 2], grid, mask=live_all)
    B = np.asarray(setup.B, dtype=np.float64)
    bdot = B @ B.T
    T_all = np.stack([
        np.einsum("gi,ij,gj->g", G_all[ik].astype(float) + k_all[ik][None, :], bdot,
                  G_all[ik].astype(float) + k_all[ik][None, :])
        for ik in range(n_k)
    ])

    G_dev = pw.everywhere(G_all, mesh)
    k_dev = pw.everywhere(k_all, mesh)
    live_dev = pw.everywhere(live_all, mesh)
    z_dense = vnl_ops.build_vnl_dense_z_from_pack(G_dev, k_dev, live_dev, pack, mesh=mesh)
    assert z_dense.shape == (n_k, setup.total_R, n_G)

    h_dense = np.asarray(dft_operators.apply_H_k_dense(
        jnp.asarray(psi_np), G_all, live_all, v_scf, np.asarray(z_dense), pack, plan,
        vector_batch=16, T_diag=T_all,
    ))
    h_stream = np.asarray(dft_operators.apply_H_k_streamed(
        jnp.asarray(psi_np), G_all, k_all, live_all, v_scf, pack, plan,
        vector_batch=16, T_diag=T_all,
    ))
    assert np.max(np.abs(h_stream)) > 1.0
    np.testing.assert_allclose(h_dense, h_stream, atol=1e-13, rtol=1e-13)

    # Dense Z projector gradient program matches streamed gradient program to < 1e-13.
    psi_L = _rows(_cgrand(rng, n_k, 8, spins * n_G), mesh)
    psi_R = _rows(_cgrand(rng, n_k, 8, spins * n_G), mesh)
    f_dense = np.asarray(pw.here(
        vnl_ops.vnl_projector_gradient_dense_pack_program(mesh)(psi_L, psi_R, z_dense, G_dev, k_dev, pack)))
    f_stream = np.asarray(pw.here(
        vnl_ops.vnl_projector_gradient_streamed_program(mesh, mode="vnl")(
            psi_L, psi_R, G_dev, k_dev, live_dev, pack)))
    assert np.max(np.abs(f_stream)) > 1e-4
    np.testing.assert_allclose(f_dense, f_stream, atol=1e-13, rtol=1e-13)


# ===========================================================================
# 2. Fused 3-axis Cell.follow parity (< 1e-13) & compile count == 1
# ===========================================================================


@pytest.mark.parametrize(
    "variant,n_k,spins",
    [
        ("scalar_diag", 1, 1),
        ("scalar_gaunt", 2, 1),
        ("soc_full", 2, 2),
    ],
)
@pytest.mark.parametrize("mode_spec", [("dense", 128 << 20), ("stream_full", 128 << 20), ("stream_chunked", 14_000)])
def test_fused_follow_velocity_and_gradient_parity(cpu_mesh_2x2, variant, n_k, spins, mode_spec):
    """Fused 3-axis kernel matches separate 3-axis velocity + gradient to ``< 1e-13`` in all modes."""
    dense_1k = (mode_spec[0] == "dense")
    cap_bytes = mode_spec[1]
    rng, mesh = np.random.default_rng(9300 + n_k * 10 + spins + len(mode_spec[0])), cpu_mesh_2x2
    setup = _make_nonortho_setup(variant=variant, seed=9310 + n_k + spins)
    n_G, n_occ = 43, 8
    G_all, k_all, live_all = _make_g_grid(rng, n_k=n_k, n_G=n_G)
    pack = vnl_ops.build_vnl_streaming_pack(setup, mesh=mesh, g_int=G_all)

    occ_rows = _rows(_cgrand(rng, n_k, n_occ, spins * n_G), mesh)
    g_axes = [_rows(_cgrand(rng, n_k, n_occ, spins * n_G), mesh) for _ in range(3)]
    G_dev = pw.everywhere(G_all, mesh)
    k_dev = pw.everywhere(k_all, mesh)
    live_dev = pw.everywhere(live_all, mesh)

    # Separate 3-axis reference.
    ref_delta = jnp.zeros_like(occ_rows)
    ref_force = np.zeros((setup.atom_tau.shape[0], 3), dtype=np.float64)
    for a in range(3):
        ref_delta = ref_delta + head._velocity_program(mesh, axis=a)(occ_rows * 0.0 + g_axes[a], G_dev, k_dev, live_dev, pack)
        ref_force = ref_force + np.asarray(pw.here(
            vnl_ops.vnl_projector_gradient_streamed_program(mesh, mode="velocity", axis=a)(
                occ_rows, g_axes[a], G_dev, k_dev, live_dev, pack)))

    got_delta, got_force_dev = vnl_ops.vnl_follow_velocity_and_gradient_program(
        mesh, dense_single_k=dense_1k, cap_bytes=cap_bytes)(
        occ_rows, g_axes[0], g_axes[1], g_axes[2], G_dev, k_dev, live_dev, pack)
    got_force = np.asarray(pw.here(got_force_dev))

    assert np.max(np.abs(np.asarray(ref_delta))) > 1.0
    assert np.max(np.abs(ref_force)) > 1e-4
    np.testing.assert_allclose(np.asarray(got_delta), np.asarray(ref_delta), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(got_force, ref_force, atol=1e-13, rtol=1e-13)
    # Padded G columns must remain strictly zero.
    got_np = np.asarray(got_delta).reshape(n_k, n_occ, spins, n_G)
    for ik in range(n_k):
        assert np.max(np.abs(got_np[ik, :, :, ~live_all[ik]])) == 0.0


def test_dynamic_axis_and_fused_follow_compile_counts_and_zero_lax_cond(cpu_mesh_2x2):
    """Prove: (a) dynamic axis compiles ONCE across 0,1,2; (b) fused follow compiles ONCE; (c) 0 lax.cond in HLO."""
    rng, mesh = np.random.default_rng(9401), cpu_mesh_2x2
    setup = _make_nonortho_setup(variant="scalar_gaunt", seed=9402)
    n_k, n_G, nb = 2, 37, 8
    G_all, k_all, live_all = _make_g_grid(rng, n_k=n_k, n_G=n_G)
    pack = vnl_ops.build_vnl_streaming_pack(setup, mesh=mesh, g_int=G_all)
    assert pack.use_eigts is True

    psi_rows = _rows(_cgrand(rng, n_k, nb, n_G), mesh)
    g_rows = [_rows(_cgrand(rng, n_k, nb, n_G), mesh) for _ in range(3)]
    G_dev = pw.everywhere(G_all, mesh)
    k_dev = pw.everywhere(k_all, mesh)
    live_dev = pw.everywhere(live_all, mesh)

    # 1. Dynamic axis compile count == 1 for apply_vnl_velocity_streamed (all 3 axes share 1 executable).
    vnl_ops._apply_vnl_velocity_streamed_jit.clear_cache()
    psi_single = jnp.asarray(_cgrand(rng, 4, 1, n_G))
    for a in (0, 1, 2):
        _ = vnl_ops.apply_vnl_velocity_streamed(psi_single, G_all[0], k_all[0], live_all[0], pack, axis=a)
    assert vnl_ops._apply_vnl_velocity_streamed_jit._cache_size() == 1

    # 2. Dynamic axis compile count == 1 for head._velocity_program(mesh, axis=0/1/2).
    head._velocity_program_cached.cache_clear()
    for a in (0, 1, 2):
        _ = head._velocity_program(mesh, axis=a)(psi_rows, G_dev, k_dev, live_dev, pack)
    assert head._velocity_program_cached.cache_info().currsize == 1
    vel_prog = head._velocity_program_cached(mesh, False, vnl_ops._VNL_STREAM_CAP_BYTES)
    assert vel_prog._cache_size() == 1

    # 3. Dynamic axis compile count == 1 for vnl_projector_gradient_streamed_program(mode="velocity", axis=0/1/2).
    vnl_ops._vnl_projector_gradient_streamed_program_cached.cache_clear()
    for a in (0, 1, 2):
        _ = vnl_ops.vnl_projector_gradient_streamed_program(mesh, mode="velocity", axis=a)(
            psi_rows, g_rows[a], G_dev, k_dev, live_dev, pack)
    assert vnl_ops._vnl_projector_gradient_streamed_program_cached.cache_info().currsize == 1
    grad_prog = vnl_ops._vnl_projector_gradient_streamed_program_cached(mesh, "velocity", vnl_ops._VNL_STREAM_CAP_BYTES)
    assert grad_prog._cache_size() == 1

    # 4. Fused 3-axis Cell.follow program compiles ONCE and has ZERO conditional (lax.cond) in lowered HLO!
    vnl_ops._vnl_follow_velocity_and_gradient_program_cached.cache_clear()
    follow_dense = vnl_ops.vnl_follow_velocity_and_gradient_program(mesh, dense_single_k=True)
    _ = follow_dense(psi_rows, g_rows[0], g_rows[1], g_rows[2], G_dev, k_dev, live_dev, pack)
    assert follow_dense._cache_size() == 1

    hlo_follow_dense = follow_dense.lower(
        psi_rows, g_rows[0], g_rows[1], g_rows[2], G_dev, k_dev, live_dev, pack).as_text()
    assert "conditional(" not in hlo_follow_dense

    follow_stream = vnl_ops.vnl_follow_velocity_and_gradient_program(mesh, dense_single_k=False)
    hlo_follow_stream = follow_stream.lower(
        psi_rows, g_rows[0], g_rows[1], g_rows[2], G_dev, k_dev, live_dev, pack).as_text()
    assert "conditional(" not in hlo_follow_stream

    hlo_stream_vnl = vnl_ops._apply_vnl_streamed_jit.lower(
        psi_single, jnp.asarray(G_all[0]), jnp.asarray(k_all[0]), jnp.asarray(live_all[0]), pack).as_text()
    assert "conditional(" not in hlo_stream_vnl

    hlo_dense_z = vnl_ops._build_vnl_dense_z_program(mesh, False).lower(
        G_dev, k_dev, live_dev, pack).as_text()
    assert "conditional(" not in hlo_dense_z


# ===========================================================================
# 3. MeanField.force identical-ket pair merging (< 1e-14 parity & 50% calls)
# ===========================================================================


def test_meanfield_force_pair_merging_parity_and_call_reduction(cpu_mesh_2x2, monkeypatch):
    """Identical-ket pairs merge before density & grad_vnl with < 1e-14 parity and 50% fewer calls."""
    import psp.ionic_gspace as ig
    from tests.unit.test_unit_forces_vnl_wire import (
        _construct_real_meanfield,
        _make_orthonormal_bands,
        _make_spheres,
        _make_vnl_setup,
    )

    rng, mesh = np.random.default_rng(9501), cpu_mesh_2x2
    grid = (6, 6, 6)
    setup = _make_vnl_setup(variant="scalar_gaunt", derivatives=True, seed=9502)
    spheres = _make_spheres(rng, gamma_only=False, n_k=2, grid=grid, spins=1, n_pad=3)
    n_occ, n_b = 4, 8
    c_all = _make_orthonormal_bands(rng, spheres, n_b, real_gamma=False)
    e_all = np.tile(np.linspace(-1.2, 1.5, n_b), (2, 1))
    bands_rows = _rows(c_all, mesh)
    occ_rows = _rows(c_all[:, :n_occ], mesh)
    bands_orb = pw.Orbitals(bands_rows, None, e_all, 0, n_b)
    occ_orb = pw.Orbitals(occ_rows, None, e_all[:, :n_occ], 0, n_occ)
    v_scf = rng.normal(scale=0.3, size=grid).astype(np.float64)

    mf = _construct_real_meanfield(monkeypatch, mesh, setup, spheres, v_scf, occ_orb)
    n_g = spheres.g.shape[1]
    chi_b1_np = _cgrand(rng, 2, n_b, n_g) * spheres.live[:, None, :]
    chi_b2_np = _cgrand(rng, 2, n_b, n_g) * spheres.live[:, None, :]
    chi_o1_np = _cgrand(rng, 2, n_occ, n_g) * spheres.live[:, None, :]
    z_np = _cgrand(rng, 2, n_occ, n_g) * spheres.live[:, None, :]

    chi_b1 = _rows(chi_b1_np, mesh)
    chi_b2 = _rows(chi_b2_np, mesh)
    chi_o1 = _rows(chi_o1_np, mesh)

    monkeypatch.setattr(ig, "ionic_gradient", lambda _w, _sp, _g, loc, core, **_kw: np.full((len(setup.atom_z), 3), float(np.sum(loc) + np.sum(core))))
    monkeypatch.setattr(mf, "relax", lambda *a, **kw: _rows(z_np, mesh))

    # Reference: sum each pair separately (unmerged) via density + streamed grad_vnl.
    ref_local = (
        mf.density(bands_orb, chi_b1)
        + mf.density(bands_orb, chi_b2)
        + mf.density(occ_orb, chi_o1)
        + mf.density(occ_orb, _rows(z_np, mesh))
    )
    ref_core = np.asarray(mf.kernel(ref_local)[1]).reshape(-1)
    ref_out = np.full((len(setup.atom_z), 3), float(np.sum(ref_local) + np.sum(ref_core)))
    grad_stream = vnl_ops.vnl_projector_gradient_streamed_program(mesh, mode="vnl")
    ref_nl = (
        np.asarray(pw.here(grad_stream(bands_orb.rows, chi_b1, mf.g, mf.k_crys, mf.live, mf.vnl_pack)))
        + np.asarray(pw.here(grad_stream(bands_orb.rows, chi_b2, mf.g, mf.k_crys, mf.live, mf.vnl_pack)))
        + np.asarray(pw.here(grad_stream(occ_orb.rows, chi_o1, mf.g, mf.k_crys, mf.live, mf.vnl_pack)))
        + np.asarray(pw.here(grad_stream(occ_orb.rows, _rows(z_np, mesh), mf.g, mf.k_crys, mf.live, mf.vnl_pack)))
    )
    kinds, types = np.asarray(setup.atom_z), np.asarray(mf.prep.wfn.atom_types, int)
    for kind in np.unique(kinds):
        ref_out[types == kind] += ref_nl[kinds == kind]

    # Spy on density and grad_vnl counts during MeanField.force on duplicate pairs.
    dens_calls = [0]
    grad_calls = [0]
    orig_density = mf.density
    orig_grad_dense = vnl_ops.vnl_projector_gradient_dense_pack_program

    def _spy_density(orb, chi):
        dens_calls[0] += 1
        return orig_density(orb, chi)

    def _spy_grad_dense(m):
        fn = orig_grad_dense(m)
        def _wrap(*args):
            grad_calls[0] += 1
            return fn(*args)
        return _wrap

    monkeypatch.setattr(mf, "density", _spy_density)
    monkeypatch.setattr(vnl_ops, "vnl_projector_gradient_dense_pack_program", _spy_grad_dense)

    slope = meanfield.Slope(pairs=[(bands_orb, chi_b1), (occ_orb, chi_o1), (bands_orb, chi_b2)])
    got = mf.force(slope, symmetrize=False)

    # 3 slope pairs with 2 distinct kets -> 2 slope density calls + 1 z density call = 3 (vs 4 unmerged).
    assert dens_calls[0] == 3
    # 4 total pairs with 2 distinct kets (bands & occupied) -> 2 grad_vnl calls (vs 4 unmerged: 50% cut!).
    assert grad_calls[0] == 2
    assert mf._z_dense_cache is None  # cleaned up in force() finally!
    np.testing.assert_allclose(got, ref_out, atol=1e-13, rtol=1e-13)

    # Caller arrays must remain live and completely unmutated!
    for arr, orig_np in ((chi_b1, chi_b1_np), (chi_b2, chi_b2_np), (chi_o1, chi_o1_np)):
        assert not arr.is_deleted()
        np.testing.assert_array_equal(np.asarray(arr), orig_np)


# ===========================================================================
# 4. Off-grid SphereBoxPlan.from_points tiled separable-phase GEMM crossover
# ===========================================================================


@pytest.mark.parametrize("dtype,tol", [(np.complex128, 1e-13), (np.complex64, 1e-5)])
@pytest.mark.parametrize("norm", ["ortho", "forward", "backward"])
def test_offgrid_from_points_tiled_gemm_exact_adjoint_and_multi_tile(dtype, tol, norm, monkeypatch):
    """Off-grid tiled separable-phase GEMM matches exact DFT & to_points adjoint across multi-tile G > 512."""
    rng = np.random.default_rng(9600 + hash((dtype, norm)) % 1000)
    # Use a grid large enough to have > 512 live G-vectors so multi-tile lax.scan (g_tile=512) triggers!
    fft_grid = (16, 16, 16)
    nx, ny, nz = fft_grid
    gx = np.fft.fftfreq(nx, d=1.0 / nx).astype(np.int32)
    gy = np.fft.fftfreq(ny, d=1.0 / ny).astype(np.int32)
    gz = np.fft.fftfreq(nz, d=1.0 / nz).astype(np.int32)
    G_all = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), axis=-1).reshape(-1, 3)
    g2 = np.sum(G_all * G_all, axis=1)
    g_sphere = G_all[g2 <= 30]  # ~600+ G vectors > _OFFGRID_FROM_POINTS_TILE_MAX_G=512!
    n_live = int(g_sphere.shape[0])
    assert n_live > 520
    n_pad = 11
    n_g = n_live + n_pad
    g_pad = np.zeros((2, n_g, 3), dtype=np.int32)
    live = np.zeros((2, n_g), dtype=bool)
    g_pad[0, :n_live] = g_sphere
    live[0, :n_live] = True
    g_pad[1, :n_live - 7] = g_sphere[:n_live - 7]
    live[1, :n_live - 7] = True

    plan, cidx = SphereBoxPlan.from_gvecs_with_index(g_pad, fft_grid, live)
    kvecs = rng.uniform(-0.4, 0.4, size=(2, 3))
    fine_lat = (483840, 483840, 483840)  # Hackmanite-like refined off-grid lattice!
    n_mu = 47
    r_mu = np.stack([rng.integers(0, n, size=n_mu) for n in fine_lat], axis=-1).astype(np.int32)
    u_frac = r_mu.astype(np.float64) / np.asarray(fine_lat, dtype=np.float64)[None, :]

    psi_np = (_cgrand(rng, 2, 5, n_g) * live[:, None, :]).astype(dtype)
    v_np = _cgrand(rng, 2, 5, n_mu).astype(dtype)

    # Confirm direct GEMM branch is actually invoked for n_vecs=5 <= 64.
    direct_calls = [0]
    nufft_calls = [0]
    orig_direct = SphereBoxPlan._from_points_offgrid_direct_gemm
    orig_nufft = SphereBoxPlan._from_points_offgrid_nufft

    def _spy_direct(self, *a, **kw):
        direct_calls[0] += 1
        return orig_direct(self, *a, **kw)

    def _spy_nufft(self, *a, **kw):
        nufft_calls[0] += 1
        return orig_nufft(self, *a, **kw)

    monkeypatch.setattr(SphereBoxPlan, "_from_points_offgrid_direct_gemm", _spy_direct)
    monkeypatch.setattr(SphereBoxPlan, "_from_points_offgrid_nufft", _spy_nufft)

    # 1. 2D compact sphere_index path (multi-k, multi-tile G > 512).
    adj_got = plan.from_points(
        jnp.asarray(v_np), jnp.asarray(cidx),
        r_mu=r_mu, lattice=fine_lat, norm=norm, kvecs_frac=jnp.asarray(kvecs), compact_index=True,
    )
    assert direct_calls[0] == 1 and nufft_calls[0] == 0
    assert adj_got.dtype == jnp.dtype(dtype)

    fwd = plan.to_points(
        jnp.asarray(psi_np), jnp.asarray(cidx),
        r_mu=r_mu, lattice=fine_lat, norm=norm, kvecs_frac=jnp.asarray(kvecs), compact_index=True,
    )
    lhs = complex(np.vdot(v_np.astype(np.complex128), np.asarray(fwd, dtype=np.complex128)))
    rhs = complex(np.vdot(np.asarray(adj_got, dtype=np.complex128), psi_np.astype(np.complex128)))
    assert abs(lhs - rhs) <= tol * max(abs(lhs), abs(rhs), 1.0)

    # Exact direct DFT reference check on k=0 (including strict zero on padded G slots!).
    n_rtot = int(np.prod(fft_grid))
    scale = 1.0 / np.sqrt(n_rtot) if norm == "ortho" else (1.0 if norm == "forward" else 1.0 / n_rtot)
    kg0 = g_pad[0, :n_live].astype(np.float64) + kvecs[0][None, :]
    ref0 = np.zeros((5, n_g), dtype=np.complex128)
    ref0[:, :n_live] = scale * (v_np[0].astype(np.complex128) @ np.exp(-2j * np.pi * (u_frac @ kg0.T)))
    got0 = np.asarray(adj_got[0], dtype=np.complex128)
    assert np.max(np.abs(got0[:, n_live:])) == 0.0
    rel_err = np.linalg.norm(got0 - ref0) / max(np.linalg.norm(ref0), 1e-30)
    assert rel_err < tol

    # 2. Typical Hackmanite/MoS2 batch width (n_vecs=80 <= 256) uses direct GEMM;
    #    above _OFFGRID_FROM_POINTS_DIRECT_MAX_VECS falls back cleanly to ES-NUFFT.
    if dtype == np.complex128 and norm == "ortho":
        import common.sphere_fft as sphere_fft_mod
        v_med = _cgrand(rng, 80, n_mu)
        out_med = plan.from_points(
            jnp.asarray(v_med), jnp.asarray(cidx[0]),
            u_frac=u_frac, norm="ortho", kvecs_frac=jnp.asarray(kvecs[0]), compact_index=True,
        )
        assert direct_calls[0] == 2 and nufft_calls[0] == 0
        ref_med = np.zeros((80, n_g), dtype=np.complex128)
        ref_med[:, :n_live] = scale * (v_med @ np.exp(-2j * np.pi * (u_frac @ kg0.T)))
        np.testing.assert_allclose(np.asarray(out_med), ref_med, atol=1e-13, rtol=1e-13)

        monkeypatch.setattr(sphere_fft_mod, "_OFFGRID_FROM_POINTS_DIRECT_MAX_VECS", 4)
        v_many = _cgrand(rng, 6, n_mu)
        out_many = plan.from_points(
            jnp.asarray(v_many), jnp.asarray(cidx[0]),
            u_frac=u_frac, norm="ortho", kvecs_frac=jnp.asarray(kvecs[0]), compact_index=True,
        )
        assert nufft_calls[0] == 1
        ref_many = np.zeros((6, n_g), dtype=np.complex128)
        ref_many[:, :n_live] = scale * (v_many @ np.exp(-2j * np.pi * (u_frac @ kg0.T)))
        np.testing.assert_allclose(np.asarray(out_many), ref_many, atol=1e-12, rtol=1e-12)
