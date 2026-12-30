"""Unit parity, sharding, and scaling tests for the canonical ``VNLStreamingPack`` backend.

Verifies ``< 1e-13`` parity against dense ``build_vnl_kdata_traced(..., compute_dZ=True)``,
``apply_vnl``, ``apply_vnl_velocity_to_ket``, ``_vnl_grad_dense_chunk``, and
``apply_H_k_batched`` across:

1. Scalar Gamma (including ``q = 0``) and non-Gamma multi-k (``n_k = 2``) with ``live_mask`` padding.
2. All 4 ``CompactVNLCoupling`` sparsity kinds (``diag_real``, ``real_spin_diag_m_diag``,
   ``beta_diag_soc``, ``full``), including scalar Gaunt off-diagonal ``PP_DIJ``, collinear
   spin-dependent diagonal, and ``nspinor = 2`` full complex 2x2 SOC ``PP_DIJ``.
3. Analytic dual-path HBM crossover: Path 1 (fat-block ``Z_blk``, ``2*V >= A_blk``) AND
   Path 2 (factorized ``phase_blk @ (F_real * psi)``, ``2*V < A_blk`` / ``8*V < A_blk``).
4. Forced multi-G-chunk (``n_g_chunks > 1``) AND multi-atom-chunk (``n_a_chunks > 1``)
   via small ``cap_bytes``.
5. ``apply_vnl_velocity_streamed(axis=None)`` AND single-axis ``axis in (0, 1, 2)``.
6. ``vnl_projector_gradient_streamed_program(mesh, mode="vnl")`` AND
   ``mode="velocity", axis=0,1,2`` vs dense ``(1+a, 0) + (0, 1+a)`` on ``1x1`` and ``2x2`` meshes,
   plus moved-atom central finite-difference verification.
7. ``apply_H_k_streamed`` vs ``apply_H_k_batched`` (scalar & magnetic 2x2 ``V_scf``, multi-batch
   ``vector_batch`` with tail, single-k & multi-k).
8. Compact pack footprint (~1-5 MB at 108-500 atoms) and analytic HBM cap compliance.
"""
from __future__ import annotations

import os

# Ensure at least 4 virtual CPU devices are available when run standalone.
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _cgrand(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)


def _make_mesh(side: int) -> Mesh:
    devs = jax.devices()
    if len(devs) < side * side:
        pytest.skip(f"requires {side * side} devices, found {len(devs)}")
    return Mesh(np.array(devs[: side * side]).reshape(side, side), ("x", "y"))


def _make_multi_species_vnl_setup(
    *,
    variant: str = "scalar_gaunt",
    n_atoms_a: int = 3,
    n_atoms_b: int = 4,
    derivatives: bool = True,
    seed: int = 4101,
):
    """Build a realistic 2-species ``VNLSetup`` (species A: l=0,1,2; species B: l=0,1).

    Variants:
      - ``"scalar_diag"``: ``nspinor=1``, all channels ``diag_real`` (hits ``diag_real_all``).
      - ``"scalar_gaunt"``: ``nspinor=1``, mixes ``diag_real``, ``real_spin_diag_m_diag``, and
        m-dependent off-diagonal ``full`` Gaunt coupling.
      - ``"collinear_diag"``: ``nspinor=2``, spin-dependent diagonal ``diag_real``.
      - ``"soc_full"``: ``nspinor=2``, mixes ``diag_real``, ``beta_diag_soc``, and full
        complex 2x2 SOC ``PP_DIJ`` (``full``).
    """
    from psp import vnl_ops

    rng = np.random.default_rng(seed)
    nspinor = 2 if variant in ("collinear_diag", "soc_full") else 1
    soc = variant == "soc_full"
    q_max, n_q = 12.0, 1201
    dq = q_max / (n_q - 1)
    q = np.linspace(0.0, q_max, n_q)
    B = np.array(
        [[0.92, 0.11, -0.04],
         [0.07, 1.03, 0.05],
         [-0.03, 0.06, 0.88]],
        dtype=np.float64,
    )
    vol = float((2.0 * np.pi) ** 3 / abs(np.linalg.det(B)))

    # Distinct fractional coordinates for species A and species B.
    taus_a = rng.uniform(0.02, 0.48, (n_atoms_a, 3))
    taus_b = rng.uniform(0.52, 0.98, (n_atoms_b, 3))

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

    def _herm_block(n: int, *, real_only: bool = False) -> np.ndarray:
        M = rng.standard_normal((n, n)).astype(np.complex128) if real_only else _cgrand(rng, n, n)
        return 0.5 * (M + M.conj().T)

    def _make_E(l_v: int, nbeta: int, kind: str) -> np.ndarray:
        ms = 2 * l_v + 1
        R = nbeta * ms
        E = np.zeros((2, 2, R, R), dtype=np.complex128)
        if kind == "diag_real":
            d0 = rng.uniform(-1.5, 1.5, (R,))
            d1 = rng.uniform(-1.5, 1.5, (R,)) if variant == "collinear_diag" else d0
            E[0, 0] = np.diag(d0)
            E[1, 1] = np.diag(d1)
        elif kind == "real_spin_diag_m_diag":
            Db = _herm_block(nbeta, real_only=True).real
            for ib in range(nbeta):
                for jb in range(nbeta):
                    for m in range(ms):
                        E[0, 0, ib * ms + m, jb * ms + m] = Db[ib, jb]
                        E[1, 1, ib * ms + m, jb * ms + m] = Db[ib, jb]
        elif kind == "beta_diag_soc":
            for ib in range(nbeta):
                M = _herm_block(2 * ms)
                for s1 in range(2):
                    for s2 in range(2):
                        E[s1, s2, ib * ms:(ib + 1) * ms, ib * ms:(ib + 1) * ms] = (
                            M[s1 * ms:(s1 + 1) * ms, s2 * ms:(s2 + 1) * ms]
                        )
        elif kind == "full_real":
            M = _herm_block(R, real_only=True).real
            E[0, 0] = M
            E[1, 1] = M
        elif kind == "full_soc":
            M = _herm_block(2 * R)
            for s1 in range(2):
                for s2 in range(2):
                    E[s1, s2] = M[s1 * R:(s1 + 1) * R, s2 * R:(s2 + 1) * R]
        else:
            raise ValueError(kind)
        return E

    if variant == "scalar_diag":
        k_a = ("diag_real", "diag_real", "diag_real")
        k_b = ("diag_real", "diag_real")
    elif variant == "scalar_gaunt":
        k_a = ("diag_real", "real_spin_diag_m_diag", "full_real")
        k_b = ("real_spin_diag_m_diag", "diag_real")
    elif variant == "collinear_diag":
        k_a = ("diag_real", "diag_real", "diag_real")
        k_b = ("diag_real", "diag_real")
    elif variant == "soc_full":
        k_a = ("diag_real", "beta_diag_soc", "full_soc")
        k_b = ("real_spin_diag_m_diag", "full_soc")
    else:
        raise ValueError(f"unknown variant {variant!r}")

    # Species A (Mo-like: l=0, 1, 2; P_sp = 2 + 6 + 10 = 18)
    if n_atoms_a > 0:
        _add_channel(0, [0.18, 0.35], _make_E(0, 2, k_a[0]), taus_a, 42)
        _add_channel(1, [0.22, 0.42], _make_E(1, 2, k_a[1]), taus_a, 42)
        _add_channel(2, [0.28, 0.50], _make_E(2, 2, k_a[2]), taus_a, 42)
    # Species B (S-like: l=0, 1; P_sp = 2 + 6 = 8)
    if n_atoms_b > 0:
        _add_channel(0, [0.20, 0.45], _make_E(0, 2, k_b[0]), taus_b, 16)
        _add_channel(1, [0.25, 0.55], _make_E(1, 2, k_b[1]), taus_b, 16)

    setup = vnl_ops.VNLSetup(
        channels=channels,
        dq=dq,
        n_q=n_q,
        q_max=q_max,
        G_table=jnp.asarray(np.vstack(Gr), dtype=jnp.float64) if Gr else jnp.zeros((0, n_q)),
        Gp_table=(
            jnp.asarray(np.vstack(Gpr), dtype=jnp.float64) if (derivatives and Gpr)
            else (jnp.zeros((0, n_q)) if derivatives else None)
        ),
        prefactor=float(4.0 * np.pi / np.sqrt(vol)),
        B=B,
        cell_volume=vol,
        total_R=sum(c.R * c.natoms for c in channels),
        nspinor=nspinor,
        soc=soc,
        E_super=None,
        E_compact=None,
        l_max=max((c.l for c in channels), default=0),
        row_beta_idx=jnp.asarray(rbi, dtype=jnp.int32),
        row_l=jnp.asarray(rl, dtype=jnp.int32),
        row_m=jnp.asarray(rm, dtype=jnp.int32),
        row_tau=jnp.asarray(rtau, dtype=jnp.float64) if rtau else jnp.zeros((0, 3)),
        coupled_row_blocks=tuple(blocks),
    )
    setup.E_compact = vnl_ops.compact_vnl_coupling(setup)
    return setup


def _make_k_g_grid(
    rng: np.random.Generator,
    *,
    n_k: int = 2,
    n_G: int = 47,
    grid_shape: tuple[int, int, int] = (8, 8, 8),
    include_gamma: bool = True,
):
    """Build distinct unique G-vectors inside ``grid_shape`` with tail padding & ``live_mask``."""
    nx, ny, nz = grid_shape
    gx = np.fft.fftfreq(nx, d=1.0 / nx).astype(np.int32)
    gy = np.fft.fftfreq(ny, d=1.0 / ny).astype(np.int32)
    gz = np.fft.fftfreq(nz, d=1.0 / nz).astype(np.int32)
    GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing="ij")
    pool = np.stack([GX.ravel(), GY.ravel(), GZ.ravel()], axis=-1)
    # Put (0, 0, 0) first so q = 0 at Gamma is always exercised.
    order = np.argsort(np.sum(pool * pool, axis=1))
    pool = pool[order]
    assert pool.shape[0] >= n_G

    G_all = np.zeros((n_k, n_G, 3), dtype=np.int32)
    live_all = np.ones((n_k, n_G), dtype=np.float64)
    k_all = np.zeros((n_k, 3), dtype=np.float64)
    for ik in range(n_k):
        n_pad = min(5 + 2 * ik, max(1, n_G // 6))
        n_live = n_G - n_pad
        # Pick unique G vectors; always keep (0, 0, 0) at slot 0.
        rest = rng.choice(np.arange(1, pool.shape[0]), size=n_live - 1, replace=False)
        chosen = np.concatenate([[0], rest])
        G_all[ik, :n_live] = pool[chosen]
        # Pad with Nyquist corner sentinel (valid FFT box cell, nonzero |G|).
        G_all[ik, n_live:] = np.array([nx // 2, ny // 2, nz // 2], dtype=np.int32)
        live_all[ik, n_live:] = 0.0
        if ik == 0 and include_gamma:
            k_all[ik] = np.array([0.0, 0.0, 0.0], dtype=np.float64)
        else:
            k_all[ik] = rng.uniform(-0.45, 0.45, size=(3,))
    return G_all, k_all, live_all


# ===========================================================================
# 1. Shared per-channel coupling helper (_apply_one_channel_coupling_rns)
# ===========================================================================

@pytest.mark.parametrize("kind,nspinor", [
    ("diag_real", 1),
    ("diag_real", 2),
    ("real_spin_diag_m_diag", 1),
    ("real_spin_diag_m_diag", 2),
    ("beta_diag_soc", 2),
    ("full", 1),
    ("full", 2),
])
@pytest.mark.parametrize("lead_shape", [(), (3,), (2, 4)])
def test_apply_one_channel_coupling_rns_all_kinds(kind, nspinor, lead_shape):
    """Factorized ``_apply_one_channel_coupling_rns`` matches dense ``E`` across all 4 kinds."""
    from psp.vnl_ops import _apply_one_channel_coupling_rns, _classify_channel_coupling

    rng = np.random.default_rng(100 + hash((kind, nspinor, lead_shape)) % 10000)
    nbeta, msize = 2, 3
    R_ch = nbeta * msize
    n_vec = 5
    E_np = np.zeros((nspinor, nspinor, R_ch, R_ch), dtype=np.complex128)
    if kind == "diag_real":
        for s in range(nspinor):
            E_np[s, s] = np.diag(rng.standard_normal(R_ch))
    elif kind == "real_spin_diag_m_diag":
        D = rng.standard_normal((nbeta, nbeta))
        D = 0.5 * (D + D.T)
        for s in range(nspinor):
            for ib in range(nbeta):
                for jb in range(nbeta):
                    for m in range(msize):
                        E_np[s, s, ib * msize + m, jb * msize + m] = D[ib, jb]
    elif kind == "beta_diag_soc":
        for ib in range(nbeta):
            M = _cgrand(rng, msize * nspinor, msize * nspinor)
            M = 0.5 * (M + M.conj().T)
            for s1 in range(nspinor):
                for s2 in range(nspinor):
                    E_np[s1, s2, ib * msize:(ib + 1) * msize, ib * msize:(ib + 1) * msize] = (
                        M[s1 * msize:(s1 + 1) * msize, s2 * msize:(s2 + 1) * msize]
                    )
    else:
        M = _cgrand(rng, R_ch * nspinor, R_ch * nspinor)
        M = 0.5 * (M + M.conj().T)
        for s1 in range(nspinor):
            for s2 in range(nspinor):
                E_np[s1, s2] = M[s1 * R_ch:(s1 + 1) * R_ch, s2 * R_ch:(s2 + 1) * R_ch]

    got_kind, fast_mat = _classify_channel_coupling(E_np, nbeta, msize)
    assert got_kind == kind

    coeff = jnp.asarray(_cgrand(rng, *lead_shape, R_ch, n_vec, nspinor))
    got = np.asarray(_apply_one_channel_coupling_rns(
        coeff, jnp.asarray(fast_mat), got_kind, nbeta, msize, R_ch))
    ref = np.asarray(jnp.einsum("stRQ,...Qvt->...Rvs", jnp.asarray(E_np), coeff))
    np.testing.assert_allclose(got, ref, rtol=1e-14, atol=1e-14)


# ===========================================================================
# 2. VNLStreamingPack pytree, species grouping, grid_max, mesh, footprint
# ===========================================================================

def test_vnl_streaming_pack_pytree_grouping_grid_max_and_footprint():
    """Verify pytree contract, species grouping, ``grid_max`` fallback, mesh replication, and footprint."""
    from psp.vnl_ops import (
        VNLStreamingPack,
        apply_vnl,
        apply_vnl_streamed,
        apply_vnl_velocity_streamed,
        build_vnl_kdata_traced,
        build_vnl_streaming_pack,
        preferred_coupling,
    )

    setup = _make_multi_species_vnl_setup(variant="soc_full", n_atoms_a=3, n_atoms_b=4, seed=4102)
    pack = build_vnl_streaming_pack(setup)
    assert isinstance(pack, VNLStreamingPack)
    assert len(pack.species) == 2
    assert pack.species[0].n_atoms == 3 and pack.species[0].n_proj == 18
    assert pack.species[1].n_atoms == 4 and pack.species[1].n_proj == 8
    assert pack.n_atoms == 7 and pack.total_R == 3 * 18 + 4 * 8

    # Pytree round-trip: every leaf is a numeric jax.Array, aux is hashable under jax.jit.
    leaves, treedef = jax.tree_util.tree_flatten(pack)
    assert leaves and all(isinstance(x, jax.Array) for x in leaves)
    rebuilt = jax.tree_util.tree_unflatten(treedef, leaves)
    assert rebuilt.n_atoms == pack.n_atoms and rebuilt.eigts_half == pack.eigts_half

    # Explicit small grid_max forces _direct fallback for |G| > 2 while keeping < 1e-13 parity.
    pack_small_g = build_vnl_streaming_pack(setup, grid_max=(2, 2, 2))
    assert pack_small_g.eigts_half == (2, 2, 2)
    rng = np.random.default_rng(4103)
    G_all, k_all, live_all = _make_k_g_grid(rng, n_k=1, n_G=41, grid_shape=(10, 10, 10))
    assert int(np.max(np.abs(G_all))) > 2  # ensure fallback actually triggers
    psi = jnp.asarray(_cgrand(rng, 4, 2, 41))
    kdata = build_vnl_kdata_traced(k_all[0], G_all[0], setup, compute_dZ=False)
    Z_m = kdata.Z * live_all[0][None, :]
    ref = np.asarray(apply_vnl(psi, Z_m, preferred_coupling(setup)))
    got = np.asarray(apply_vnl_streamed(psi, G_all[0], k_all[0], live_all[0], pack_small_g))
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)

    # Mesh replication places every dynamic leaf as replicated P() on 2x2 mesh.
    mesh = _make_mesh(2)
    pack_mesh = build_vnl_streaming_pack(setup, mesh=mesh, grid_max=6)
    assert pack_mesh.eigts_half == (6, 6, 6)
    for leaf in jax.tree_util.tree_leaves(pack_mesh):
        assert isinstance(leaf.sharding, NamedSharding)
        assert leaf.sharding.mesh == mesh
        assert leaf.sharding.is_fully_replicated

    # derivatives=False builds cleanly and refuses velocity calls explicitly.
    setup_nod = _make_multi_species_vnl_setup(variant="scalar_diag", derivatives=False, seed=4104)
    pack_nod = build_vnl_streaming_pack(setup_nod)
    assert not pack_nod.has_derivs and pack_nod.Gp_table is None
    assert pack_nod.species[0].diag_real_all is not None
    with pytest.raises(ValueError, match="derivatives=True"):
        apply_vnl_velocity_streamed(
            jnp.zeros((2, 1, 10), dtype=jnp.complex128),
            jnp.zeros((10, 3), dtype=jnp.int32),
            jnp.zeros((3,), dtype=jnp.float64),
            jnp.ones((10,), dtype=jnp.float64),
            pack_nod,
        )

    # Empty setup (0 atoms / 0 channels) works cleanly without errors.
    setup_empty = _make_multi_species_vnl_setup(variant="scalar_diag", n_atoms_a=0, n_atoms_b=0, seed=4105)
    pack_empty = build_vnl_streaming_pack(setup_empty)
    assert pack_empty.n_atoms == 0 and pack_empty.total_R == 0 and pack_empty.species == ()
    z_out = np.asarray(apply_vnl_streamed(
        jnp.ones((2, 1, 8), dtype=jnp.complex128),
        jnp.zeros((8, 3), dtype=jnp.int32),
        jnp.zeros((3,), dtype=jnp.float64),
        jnp.ones((8,), dtype=jnp.float64),
        pack_empty,
    ))
    assert z_out.shape == (2, 1, 8) and np.all(z_out == 0.0)

    # 108-atom MoS2-scale pack stays compact (~1 MB vs 9.6 GB dense Z+dZ).
    setup_108 = _make_multi_species_vnl_setup(
        variant="scalar_diag", n_atoms_a=36, n_atoms_b=72, seed=4106)
    pack_108 = build_vnl_streaming_pack(setup_108, grid_max=(40, 40, 40))
    pack_bytes = sum(int(x.nbytes) for x in jax.tree_util.tree_leaves(pack_108))
    assert pack_bytes < 2 * (1 << 20), f"expected < 2 MiB at 108 atoms, got {pack_bytes / (1 << 20):.2f} MiB"


# ===========================================================================
# 3. apply_vnl_streamed parity: Gamma, multi-k, all coupling kinds, Path 1 & 2,
#    multi-G-chunk & multi-atom-chunk
# ===========================================================================

@pytest.mark.parametrize("variant", ["scalar_diag", "scalar_gaunt", "collinear_diag", "soc_full"])
@pytest.mark.parametrize("multi_k", [False, True])
def test_apply_vnl_streamed_parity_all_couplings_and_k(variant, multi_k):
    """``apply_vnl_streamed`` matches dense ``apply_vnl`` to ``< 1e-13`` across all coupling kinds."""
    from psp.vnl_ops import (
        apply_vnl,
        apply_vnl_streamed,
        build_dense_E_super,
        build_vnl_kdata_traced,
        build_vnl_streaming_pack,
    )

    rng = np.random.default_rng(4200 + hash((variant, multi_k)) % 1000)
    setup = _make_multi_species_vnl_setup(variant=variant, n_atoms_a=3, n_atoms_b=5, seed=4201)
    pack = build_vnl_streaming_pack(setup)
    E_dense = build_dense_E_super(setup)
    ns = int(setup.nspinor)
    n_k = 2 if multi_k else 1
    n_G = 53
    G_all, k_all, live_all = _make_k_g_grid(rng, n_k=n_k, n_G=n_G, include_gamma=True)
    # Deliberately put nonzero values on padded G slots to verify live_mask zeroes them.
    psi_all = jnp.asarray(_cgrand(rng, n_k, 8, ns, n_G))

    refs = []
    for ik in range(n_k):
        Z = build_vnl_kdata_traced(k_all[ik], G_all[ik], setup, compute_dZ=False).Z
        Z_m = Z * live_all[ik][None, :]
        refs.append(np.asarray(apply_vnl(psi_all[ik], Z_m, E_dense)))

    if multi_k:
        got = np.asarray(apply_vnl_streamed(psi_all, G_all, k_all, live_all, pack))
        ref = np.stack(refs, axis=0)
    else:
        got = np.asarray(apply_vnl_streamed(psi_all[0], G_all[0], k_all[0], live_all[0], pack))
        ref = refs[0]

    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)
    # Verify padded G slots are strictly zero.
    dead = (live_all == 0.0) if multi_k else (live_all[0] == 0.0)
    if multi_k:
        for ik in range(n_k):
            assert np.max(np.abs(got[ik, ..., dead[ik]])) == 0.0
    else:
        assert np.max(np.abs(got[..., dead])) == 0.0


@pytest.mark.parametrize("nb,expect_path2", [(16, False), (1, True)])
@pytest.mark.parametrize("cap_mode", ["full", "multi_atom", "multi_g_and_atom"])
def test_apply_vnl_streamed_dual_path_and_chunking_parity(nb, expect_path2, cap_mode):
    """Verify Path 1 (``2*V >= A_blk``), Path 2 (``2*V < A_blk``), multi-atom, and multi-G chunks."""
    from psp.vnl_ops import (
        _plan_species_stream,
        apply_vnl,
        apply_vnl_streamed,
        build_vnl_kdata_traced,
        build_vnl_streaming_pack,
        preferred_coupling,
    )

    rng = np.random.default_rng(4300 + 17 * nb + hash(cap_mode) % 97)
    # 6 atoms in species A, 7 in species B: at nb=1, ns=1 -> 2*V = 2 < 6 -> Path 2;
    # at nb=16, ns=1 -> 2*V = 32 >= 7 -> Path 1.
    setup = _make_multi_species_vnl_setup(variant="scalar_gaunt", n_atoms_a=6, n_atoms_b=7, seed=4301)
    pack = build_vnl_streaming_pack(setup)
    n_G = 61
    G_all, k_all, live_all = _make_k_g_grid(rng, n_k=1, n_G=n_G, include_gamma=False)
    psi = jnp.asarray(_cgrand(rng, nb, 1, n_G))

    if cap_mode == "full":
        cap_bytes = 128 << 20
    elif cap_mode == "multi_atom":
        # Fits 2 atoms of species A at full n_G (16 * 1 * 2 * 18 * 61 = 35,136 B), forces n_a_chunks > 1.
        cap_bytes = 40_000
    else:
        # Smaller than 1 atom at full n_G (16 * 1 * 18 * 61 = 17,568 B) -> forces n_g_chunks > 1!
        cap_bytes = 5_000

    use_p2, a_blk, gstep = _plan_species_stream(
        pack.species[0].n_atoms, pack.species[0].n_proj, n_G, nb, 1, cap_bytes)
    assert use_p2 is expect_path2
    if cap_mode == "multi_atom" and not expect_path2:
        assert a_blk < pack.species[0].n_atoms and gstep == n_G
    if cap_mode == "multi_g_and_atom":
        assert gstep < n_G
        if not expect_path2:
            assert a_blk < pack.species[0].n_atoms

    Z = build_vnl_kdata_traced(k_all[0], G_all[0], setup, compute_dZ=False).Z
    ref = np.asarray(apply_vnl(psi, Z * live_all[0][None, :], preferred_coupling(setup)))
    got = np.asarray(apply_vnl_streamed(
        psi, G_all[0], k_all[0], live_all[0], pack, cap_bytes=cap_bytes))
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


# ===========================================================================
# 4. apply_vnl_velocity_streamed parity: axis=None and axis in (0, 1, 2)
# ===========================================================================

@pytest.mark.parametrize("variant", ["scalar_diag", "scalar_gaunt", "soc_full"])
@pytest.mark.parametrize("nb", [1, 12])
@pytest.mark.parametrize("cap_bytes", [128 << 20, 6_000])
def test_apply_vnl_velocity_streamed_parity(variant, nb, cap_bytes):
    """``apply_vnl_velocity_streamed`` matches dense ``apply_vnl_velocity_to_ket`` to ``< 1e-13``."""
    from psp.vnl_ops import (
        _plan_species_stream,
        apply_vnl_velocity_streamed,
        apply_vnl_velocity_to_ket,
        build_dense_E_super,
        build_vnl_kdata_traced,
        build_vnl_streaming_pack,
    )

    rng = np.random.default_rng(4400 + hash((variant, nb, cap_bytes)) % 1000)
    setup = _make_multi_species_vnl_setup(variant=variant, n_atoms_a=5, n_atoms_b=6, seed=4401)
    pack = build_vnl_streaming_pack(setup)
    E_dense = build_dense_E_super(setup)
    ns = int(setup.nspinor)
    n_k, n_G = 2, 43
    G_all, k_all, live_all = _make_k_g_grid(rng, n_k=n_k, n_G=n_G, include_gamma=True)
    psi_all = jnp.asarray(_cgrand(rng, n_k, nb, ns, n_G))

    # Confirm Path 2 triggers when nb=1, ns=1 (2*V = 2 < 5) and Path 1 when nb=12.
    use_p2, _, gstep = _plan_species_stream(
        pack.species[0].n_atoms, pack.species[0].n_proj, n_G, nb * ns, 4, cap_bytes)
    if nb == 1 and ns == 1 and cap_bytes == (128 << 20):
        assert use_p2 is True
    if nb == 12:
        assert use_p2 is False
    if cap_bytes == 6_000:
        assert gstep < n_G

    # Dense reference (also confirm include_phase_deriv=True gives identical velocity!).
    refs = []
    for ik in range(n_k):
        kd = build_vnl_kdata_traced(k_all[ik], G_all[ik], setup, compute_dZ=True, include_phase_deriv=False)
        Z_m = kd.Z * live_all[ik][None, :]
        dZ_m = kd.dZ * live_all[ik][None, None, :]
        ref_k = np.asarray(apply_vnl_velocity_to_ket(psi_all[ik], Z_m, dZ_m, E_dense))
        refs.append(ref_k)
        if ik == 0 and cap_bytes == (128 << 20):
            kd_ph = build_vnl_kdata_traced(
                k_all[ik], G_all[ik], setup, compute_dZ=True, include_phase_deriv=True)
            ref_ph = np.asarray(apply_vnl_velocity_to_ket(
                psi_all[ik], kd_ph.Z * live_all[ik][None, :],
                kd_ph.dZ * live_all[ik][None, None, :], E_dense))
            np.testing.assert_allclose(ref_k, ref_ph, rtol=1e-13, atol=1e-13)

    # Single-k axis=None and axis=0,1,2
    got_all_0 = np.asarray(apply_vnl_velocity_streamed(
        psi_all[0], G_all[0], k_all[0], live_all[0], pack, axis=None, cap_bytes=cap_bytes))
    assert got_all_0.shape == (3, nb, ns, n_G)
    np.testing.assert_allclose(got_all_0, refs[0], rtol=1e-13, atol=1e-13)
    for ax in (0, 1, 2):
        got_ax = np.asarray(apply_vnl_velocity_streamed(
            psi_all[0], G_all[0], k_all[0], live_all[0], pack, axis=ax, cap_bytes=cap_bytes))
        assert got_ax.shape == (nb, ns, n_G)
        np.testing.assert_allclose(got_ax, refs[0][ax], rtol=1e-13, atol=1e-13)

    # Multi-k axis=None -> (3, n_k, nb, ns, n_G) and axis=1 -> (n_k, nb, ns, n_G)
    ref_multi = np.stack(refs, axis=1)  # (3, n_k, nb, ns, n_G)
    got_multi = np.asarray(apply_vnl_velocity_streamed(
        psi_all, G_all, k_all, live_all, pack, axis=None, cap_bytes=cap_bytes))
    assert got_multi.shape == (3, n_k, nb, ns, n_G)
    np.testing.assert_allclose(got_multi, ref_multi, rtol=1e-13, atol=1e-13)

    got_multi_ax1 = np.asarray(apply_vnl_velocity_streamed(
        psi_all, G_all, k_all, live_all, pack, axis=1, cap_bytes=cap_bytes))
    assert got_multi_ax1.shape == (n_k, nb, ns, n_G)
    np.testing.assert_allclose(got_multi_ax1, ref_multi[1], rtol=1e-13, atol=1e-13)


# ===========================================================================
# 5. apply_H_k_streamed parity vs apply_H_k_batched
# ===========================================================================

@pytest.mark.parametrize("variant,magnetic", [
    ("scalar_diag", False),
    ("scalar_gaunt", False),
    ("soc_full", False),
    ("soc_full", True),
])
@pytest.mark.parametrize("multi_k", [False, True])
def test_apply_H_k_streamed_parity_vs_batched(variant, magnetic, multi_k):
    """``apply_H_k_streamed`` matches ``apply_H_k_batched`` to ``< 1e-13`` across FFT batches."""
    from common.fft_helpers import SphereBoxPlan
    from psp.dft_operators import apply_H_k_batched, apply_H_k_streamed, build_V_scf
    from psp.vnl_ops import build_vnl_kdata_traced, build_vnl_streaming_pack, preferred_coupling

    rng = np.random.default_rng(4500 + hash((variant, magnetic, multi_k)) % 1000)
    setup = _make_multi_species_vnl_setup(variant=variant, n_atoms_a=3, n_atoms_b=4, seed=4501)
    pack = build_vnl_streaming_pack(setup)
    ns = int(setup.nspinor)
    grid = (8, 8, 8)
    n_k = 2 if multi_k else 1
    n_G = 55
    # nb = 38 with vector_batch = 16 -> 2 full batches + tail of 6; V_NL applied ONCE over all 38!
    nb = 38
    G_all, k_all, live_all = _make_k_g_grid(rng, n_k=n_k, n_G=n_G, grid_shape=grid, include_gamma=True)
    mask_bool = live_all > 0.5
    psi_all = jnp.asarray(_cgrand(rng, n_k, nb, ns, n_G))

    v_loc = jnp.asarray(rng.standard_normal(grid), dtype=jnp.float64)
    if magnetic:
        b_xc = jnp.asarray(rng.standard_normal((3, *grid)), dtype=jnp.float64) * 0.3
        v_scf = build_V_scf(v_loc, B_xc_r=b_xc)
    else:
        v_scf = build_V_scf(v_loc)

    plan = SphereBoxPlan.from_gvecs(G_all[..., 0], G_all[..., 1], G_all[..., 2], grid, mask=mask_bool)
    B = np.asarray(setup.B, dtype=np.float64)
    bdot = B @ B.T

    refs = []
    for ik in range(n_k):
        K_crys = G_all[ik].astype(np.float64) + k_all[ik][None, :]
        T_diag = jnp.asarray(np.einsum("gi,ij,gj->g", K_crys, bdot, K_crys), dtype=jnp.float64)
        Z = build_vnl_kdata_traced(k_all[ik], G_all[ik], setup, compute_dZ=False).Z
        Z_m = jnp.where(mask_bool[ik][None, :], Z, 0.0)
        ref_k = np.asarray(apply_H_k_batched(
            psi_all[ik], T_diag, v_scf,
            jnp.asarray(G_all[ik, :, 0]), jnp.asarray(G_all[ik, :, 1]), jnp.asarray(G_all[ik, :, 2]),
            Z_m, preferred_coupling(setup), jnp.asarray(mask_bool[ik]),
            vector_batch=16, sphere_tx=plan,
        ))
        refs.append(ref_k)

    # Test with both default cap_bytes AND tight cap_bytes forcing multi-G chunks.
    for cap_b in (128 << 20, 12_000):
        if multi_k:
            got = np.asarray(apply_H_k_streamed(
                psi_all, G_all, k_all, live_all, v_scf, pack, plan,
                vector_batch=16, cap_bytes=cap_b))
            ref = np.stack(refs, axis=0)
        else:
            got = np.asarray(apply_H_k_streamed(
                psi_all[0], G_all[0], k_all[0], live_all[0], v_scf, pack, plan,
                vector_batch=16, cap_bytes=cap_b))
            ref = refs[0]
        np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)


# ===========================================================================
# 6. vnl_projector_gradient_streamed_program parity on 1x1 and 2x2 meshes
# ===========================================================================

def _dense_vnl_grad_ref(left, right, z_left, z_right, momentum, coupling, atom, n_atoms: int) -> np.ndarray:
    """Host-gathered dense projector-gradient reference via ``_vnl_grad_dense_chunk``."""
    from psp.vnl_ops import _vnl_grad_dense_chunk, coupling_nspinor

    ns = coupling_nspinor(coupling)
    left_np, right_np = np.asarray(left), np.asarray(right)
    zl_np, zr_np, mom_np = np.asarray(z_left), np.asarray(z_right), np.asarray(momentum)
    coup_local = jax.tree_util.tree_map(lambda a: jnp.asarray(np.asarray(a)), coupling)
    atom_local = jnp.asarray(np.asarray(atom), dtype=jnp.int32)
    total = np.zeros((int(n_atoms), 3), dtype=np.float64)
    for ik in range(int(left_np.shape[0])):
        n_g = int(mom_np.shape[1])
        pL = jnp.asarray(left_np[ik]).reshape(-1, ns, n_g)
        pR = jnp.asarray(right_np[ik]).reshape(-1, ns, n_g)
        per_row = _vnl_grad_dense_chunk(
            pL, pR, jnp.asarray(zl_np[ik]), jnp.asarray(zr_np[ik]), jnp.asarray(mom_np[ik]), coup_local)
        total += np.asarray(jax.ops.segment_sum(per_row, atom_local, int(n_atoms)))
    return total


@pytest.mark.parametrize("mesh_side", [1, 2])
@pytest.mark.parametrize("variant", ["scalar_diag", "scalar_gaunt", "soc_full"])
@pytest.mark.parametrize("cap_bytes", [128 << 20, 16_000])
def test_vnl_projector_gradient_streamed_vnl_and_velocity_parity(mesh_side, variant, cap_bytes):
    """Sharded streamed gradient matches dense ``_vnl_grad_dense_chunk`` to ``< 1e-13``."""
    from lxkit import device_put_process_local
    from psp.vnl_ops import (
        build_vnl_kdata_traced,
        build_vnl_streaming_pack,
        preferred_coupling,
        vnl_projector_gradient_streamed_program,
    )

    mesh = _make_mesh(mesh_side)
    rng = np.random.default_rng(4600 + 31 * mesh_side + hash((variant, cap_bytes)) % 1000)
    setup = _make_multi_species_vnl_setup(variant=variant, n_atoms_a=3, n_atoms_b=4, seed=4601)
    pack = build_vnl_streaming_pack(setup, mesh=mesh)
    ns = int(setup.nspinor)
    n_k, n_G = 2, 41
    nb_total = 4 * mesh_side * mesh_side  # 4 bands/rank on 1x1 and 2x2
    G_all, k_all, live_all = _make_k_g_grid(rng, n_k=n_k, n_G=n_G, include_gamma=True)
    psi_L_np = _cgrand(rng, n_k, nb_total, ns * n_G)
    psi_R_np = _cgrand(rng, n_k, nb_total, ns * n_G)

    rows_sh = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep_sh = NamedSharding(mesh, P())

    psi_L = device_put_process_local(psi_L_np, rows_sh)
    psi_R = device_put_process_local(psi_R_np, rows_sh)
    G_dev = device_put_process_local(G_all, rep_sh)
    k_dev = device_put_process_local(k_all, rep_sh)
    live_dev = device_put_process_local(live_all, rep_sh)

    # Dense reference inputs (Z_dZ masked by live_all, momentum = (G + k) @ B).
    B_np = np.asarray(setup.B, dtype=np.float64)
    z_dz_list, mom_list = [], []
    for ik in range(n_k):
        kd = build_vnl_kdata_traced(k_all[ik], G_all[ik], setup, compute_dZ=True)
        z_dz_list.append(np.asarray(kd.Z_dZ) * live_all[ik][None, None, :])
        mom_list.append((G_all[ik].astype(np.float64) + k_all[ik][None, :]) @ B_np)
    z_dz_arr = np.stack(z_dz_list, axis=0)
    mom_arr = np.stack(mom_list, axis=0)
    coupling_ref = preferred_coupling(setup)
    atom_ref = np.asarray(setup.row_atom_idx, dtype=np.int32)
    n_atoms = int(setup.atom_tau.shape[0])

    # 1. mode="vnl"
    ref_vnl = _dense_vnl_grad_ref(
        psi_L_np, psi_R_np, z_dz_arr[:, 0], z_dz_arr[:, 0], mom_arr, coupling_ref, atom_ref, n_atoms)
    got_vnl = np.asarray(vnl_projector_gradient_streamed_program(
        mesh, mode="vnl", cap_bytes=cap_bytes)(psi_L, psi_R, G_dev, k_dev, live_dev, pack))
    assert got_vnl.shape == (n_atoms, 3) and got_vnl.dtype == np.float64
    np.testing.assert_allclose(got_vnl, ref_vnl, rtol=1e-13, atol=1e-13)

    # 2. mode="velocity", axis=0, 1, 2 — fuses (1+a, 0) + (0, 1+a) in ONE pass.
    for ax in (0, 1, 2):
        ref_vel = (
            _dense_vnl_grad_ref(
                psi_L_np, psi_R_np, z_dz_arr[:, 1 + ax], z_dz_arr[:, 0], mom_arr, coupling_ref, atom_ref, n_atoms)
            + _dense_vnl_grad_ref(
                psi_L_np, psi_R_np, z_dz_arr[:, 0], z_dz_arr[:, 1 + ax], mom_arr, coupling_ref, atom_ref, n_atoms)
        )
        got_vel = np.asarray(vnl_projector_gradient_streamed_program(
            mesh, mode="velocity", axis=ax, cap_bytes=cap_bytes)(
                psi_L, psi_R, G_dev, k_dev, live_dev, pack))
        assert got_vel.shape == (n_atoms, 3) and got_vel.dtype == np.float64
        np.testing.assert_allclose(got_vel, ref_vel, rtol=1e-13, atol=1e-13)


def test_vnl_projector_gradient_streamed_path2_and_fd_verification():
    """Verify Path 2 (``8*V < A_blk``) AND moved-atom central FD for both ``vnl`` & ``velocity``."""
    from lxkit import device_put_process_local
    from psp.vnl_ops import (
        _plan_gradient_stream,
        apply_vnl_streamed,
        apply_vnl_velocity_streamed,
        build_vnl_kdata_traced,
        build_vnl_streaming_pack,
        preferred_coupling,
        vnl_projector_gradient_streamed_program,
    )

    mesh = _make_mesh(2)
    rng = np.random.default_rng(4701)
    # 12 atoms in species A, nb_loc=1, ns=1 -> 8*V = 8 < 12 -> triggers Path 2 in gradient!
    setup = _make_multi_species_vnl_setup(variant="scalar_gaunt", n_atoms_a=12, n_atoms_b=0, seed=4702)
    pack = build_vnl_streaming_pack(setup, mesh=mesh)
    n_k, n_G, nb_total = 2, 37, 4  # nb_loc = 1 on 2x2 mesh
    use_p2_vnl, a_blk, _ = _plan_gradient_stream(12, 18, n_G, 1, 1, 128 << 20)
    use_p2_vel, _, _ = _plan_gradient_stream(12, 18, n_G, 1, 2, 128 << 20)
    assert use_p2_vnl is True and use_p2_vel is True and a_blk == 12

    G_all, k_all, live_all = _make_k_g_grid(rng, n_k=n_k, n_G=n_G, include_gamma=True)
    psi_L_np = _cgrand(rng, n_k, nb_total, 1, n_G)
    psi_R_np = _cgrand(rng, n_k, nb_total, 1, n_G)

    rows_sh = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep_sh = NamedSharding(mesh, P())
    # Pass 4D (n_k, nb, ns, n_G) to verify both 3D and 4D ROWS inputs work cleanly.
    psi_L = device_put_process_local(psi_L_np, rows_sh)
    psi_R = device_put_process_local(psi_R_np, rows_sh)
    G_dev = device_put_process_local(G_all, rep_sh)
    k_dev = device_put_process_local(k_all, rep_sh)
    live_dev = device_put_process_local(live_all, rep_sh)

    B_np = np.asarray(setup.B, dtype=np.float64)
    z_dz_arr = np.stack([
        np.asarray(build_vnl_kdata_traced(k_all[ik], G_all[ik], setup, compute_dZ=True).Z_dZ)
        * live_all[ik][None, None, :]
        for ik in range(n_k)
    ], axis=0)
    mom_arr = np.stack([(G_all[ik].astype(np.float64) + k_all[ik][None, :]) @ B_np for ik in range(n_k)], axis=0)
    coupling_ref = preferred_coupling(setup)
    atom_ref = np.asarray(setup.row_atom_idx, dtype=np.int32)
    psi_L_3d_np = psi_L_np.reshape(n_k, nb_total, n_G)
    psi_R_3d_np = psi_R_np.reshape(n_k, nb_total, n_G)

    for cap_b in (128 << 20, 20_000):
        got_vnl = np.asarray(vnl_projector_gradient_streamed_program(
            mesh, mode="vnl", cap_bytes=cap_b)(psi_L, psi_R, G_dev, k_dev, live_dev, pack))
        ref_vnl = _dense_vnl_grad_ref(
            psi_L_3d_np, psi_R_3d_np, z_dz_arr[:, 0], z_dz_arr[:, 0], mom_arr, coupling_ref, atom_ref, 12)
        np.testing.assert_allclose(got_vnl, ref_vnl, rtol=1e-13, atol=1e-13)

        got_vel = np.asarray(vnl_projector_gradient_streamed_program(
            mesh, mode="velocity", axis=2, cap_bytes=cap_b)(psi_L, psi_R, G_dev, k_dev, live_dev, pack))
        ref_vel = (
            _dense_vnl_grad_ref(
                psi_L_3d_np, psi_R_3d_np, z_dz_arr[:, 3], z_dz_arr[:, 0], mom_arr, coupling_ref, atom_ref, 12)
            + _dense_vnl_grad_ref(
                psi_L_3d_np, psi_R_3d_np, z_dz_arr[:, 0], z_dz_arr[:, 3], mom_arr, coupling_ref, atom_ref, 12)
        )
        np.testing.assert_allclose(got_vel, ref_vel, rtol=1e-13, atol=1e-13)

    # First-principles finite-difference check moving atom 0's Cartesian position by +-eps!
    # E_vnl(R) = sum_{k,n} 2 Re <psi_L | V_NL(R) | psi_R>, E_vel(R) = sum_{k,n} 2 Re <psi_L | dV_NL/dK_2(R) | psi_R>.
    Binv_np = np.linalg.inv(B_np)

    def _pack_shifted(atom_idx: int, dR_cart: np.ndarray):
        # K_cart . dR_cart = 2*pi * K_crys . dtau_crys  =>  dtau_crys = dR_cart @ B_np.T / (2*pi)
        # Check: K_crys . (dR_cart @ B^T / 2pi) = (K_crys @ B) . dR_cart / 2pi = K_cart . dR_cart / 2pi!
        dtau = (dR_cart @ B_np.T) / (2.0 * np.pi)
        assert np.allclose(dtau @ (2.0 * np.pi * Binv_np.T), dR_cart)
        tau_new = np.asarray(setup.atom_tau, dtype=np.float64).copy()
        tau_new[atom_idx] += dtau
        sp0 = pack.species[0]
        from dataclasses import replace
        from psp.radial.radial_jax import eigts_1d_tables
        half = pack.eigts_half
        axes = tuple(np.arange(-int(m), int(m) + 1, dtype=np.float64) for m in half)
        ex, ey, ez = eigts_1d_tables(tau_new, axes, xp=np)
        sp_new = replace(
            sp0,
            atom_tau=jnp.asarray(tau_new),
            eigts_x=jnp.asarray(ex),
            eigts_y=jnp.asarray(ey),
            eigts_z=jnp.asarray(ez),
        )
        return replace(pack, species=(sp_new,))

    eps = 1e-6
    psi_L_h = jnp.asarray(psi_L_np)
    psi_R_h = jnp.asarray(psi_R_np)
    for d in range(3):
        step = np.zeros(3)
        step[d] = eps
        p_plus = _pack_shifted(0, step)
        p_minus = _pack_shifted(0, -step)
        e_vnl_p = float(2.0 * jnp.sum(
            jnp.conj(psi_L_h) * apply_vnl_streamed(psi_R_h, G_all, k_all, live_all, p_plus)).real)
        e_vnl_m = float(2.0 * jnp.sum(
            jnp.conj(psi_L_h) * apply_vnl_streamed(psi_R_h, G_all, k_all, live_all, p_minus)).real)
        fd_vnl = (e_vnl_p - e_vnl_m) / (2.0 * eps)
        np.testing.assert_allclose(got_vnl[0, d], fd_vnl, rtol=1e-7, atol=1e-7)

        e_vel_p = float(2.0 * jnp.sum(
            jnp.conj(psi_L_h) * apply_vnl_velocity_streamed(
                psi_R_h, G_all, k_all, live_all, p_plus, axis=2)).real)
        e_vel_m = float(2.0 * jnp.sum(
            jnp.conj(psi_L_h) * apply_vnl_velocity_streamed(
                psi_R_h, G_all, k_all, live_all, p_minus, axis=2)).real)
        fd_vel = (e_vel_p - e_vel_m) / (2.0 * eps)
        np.testing.assert_allclose(got_vel[0, d], fd_vel, rtol=1e-7, atol=1e-7)


# ===========================================================================
# 7. Scaling & HBM-cap analytic verification (108-at and 500-at MoS2 regimes)
# ===========================================================================

def test_stream_planners_bound_hbm_at_108_and_500_atoms():
    """Verify 108-at and 500-at streaming plans strictly bound transient HBM <= ``cap_bytes``."""
    from psp.vnl_ops import _plan_gradient_stream, _plan_species_stream

    cap = 128 << 20  # 128 MiB

    # 108-at MoS2 (Mo: 36 atoms, P=18; S: 72 atoms, P=8; n_G=20k)
    # 500-at MoS2 (Mo: 167 atoms, P=18; S: 333 atoms, P=8; n_G=80k)
    for n_at, p_sp, n_G in [(36, 18, 20_000), (72, 8, 20_000), (167, 18, 80_000), (333, 8, 80_000)]:
        for D in (1, 2, 4):
            for V in (1, 4, 256, 2048):
                use_p2, a_blk, gstep = _plan_species_stream(n_at, p_sp, n_G, V, D, cap)
                assert 1 <= a_blk <= n_at and 1 <= gstep <= n_G
                if not use_p2:
                    z_bytes = 16 * D * a_blk * p_sp * gstep
                    assert z_bytes <= cap, f"Z_blk {z_bytes} > cap {cap}"
                else:
                    assert 2 * V < a_blk
                    p2_bytes = (16 * a_blk + 16 * D * p_sp * V + 8 * D * p_sp) * gstep
                    assert p2_bytes <= cap, f"Path2 {p2_bytes} > cap {cap}"

        # Gradient planner eliminates 11.2 GB moved(4, V, n_G) at 500 atoms, V=2048!
        for D in (1, 2):
            for V in (1, 4, 512, 2048):
                use_p2, a_blk, gstep = _plan_gradient_stream(n_at, p_sp, n_G, V, D, cap)
                assert 1 <= a_blk <= n_at and 1 <= gstep <= n_G
                moved_bytes = 64 * V * gstep
                assert moved_bytes <= cap, f"moved_chunk {moved_bytes} > cap {cap}"
                if not use_p2:
                    chunk_bytes = (16 * D * a_blk * p_sp + 64 * V + 8 * D * p_sp) * gstep
                    assert chunk_bytes <= cap, f"grad Path1 {chunk_bytes} > cap {cap}"
                else:
                    assert 8 * V < a_blk
                    chunk_bytes = (16 * a_blk + 64 * V + 64 * D * p_sp * V + 8 * D * p_sp) * gstep
                    assert chunk_bytes <= cap, f"grad Path2 {chunk_bytes} > cap {cap}"
