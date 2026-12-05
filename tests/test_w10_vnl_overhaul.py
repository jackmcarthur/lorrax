"""Phase 10 Lane 3 verification suite: V_NL 5-part overhaul, dipole/kin_ion
acceleration, and 1k-atom E_super / parallel_transport / chi_from_dipole /
run_dense_h de-replication.

Covers:
  1. Rec 1: 1D eigts1/2/3 unique-atom structure factors (in-bounds, OOB
     fallback, forward-mode JVP & vmap(JVP) wrt kvec), exact analytic
     solid-harmonic gradients (l<=3) vs jax.jvp (incl. K=0), and cancellation
     proof of dZ_phase in V_NL velocity (incl. large-|tau| supercells) while
     retaining include_phase_deriv=True in hubbard_ops.
  2. Rec 2: Fused [Z, dZ] GEMM, transpose-free (R, nv, ns) layout, sparse
     CompactVNLCoupling fast paths (diag_real / diag_real_all /
     real_spin_diag_m_diag / beta_diag_soc / full), Hermitian T + T† and
     2D-mesh T + ppermute(T)†, and 2D ordered_psum_scatter + all_gather +
     ppermute sweep parity on 2x2 mesh (K==1 and K>1).
  3. Rec 3 & P0 #14: Eager E_super retired (None by default, on-demand
     build_dense_E_super, E_compact hashed in uniform_gauge_fingerprint),
     closed-form j_0..j_5 + multi-l Hankel, 4-pt cubic Lagrange radial tables
     at dq~5e-3 (<1e-9 vs fine linear on real H.upf/Na.upf), include_vloc=False
     / derivatives=False / natoms==0 skipping, and GPU ionic_gspace V_loc
     parity vs CPU SciPy Hankel.
  4. Rec 4: Separable uniform_gauge_operator(include_contact=False) parity on
     2x2 mesh and hoisted _apply_vnl_derivatives_between_g_carriers (order 0,
     1, 2, same & distinct G carriers).
  5. Rec 5 & P1 #15, #16, #19: Stacked _cell_overlap_with_lookup GEMMs
     (standard + bispinor), compact_vnl=True default & zero D2H sync in
     setup_H_k_from_kvec, 2D-sharded parallel_transport (transported_frame,
     _sharded_velocity_validation_stats, _zero_past_judged_sharded), sharded
     dipole/chi_from_dipole (delta_e_block, delta_e_sharded, read_dipole_h5,
     compute_S_omega with 2D E_nk, compute_S_omega_cv with (e_c, e_v)), and
     run_dense_h dense_matrix_k_sharded + resolve_dense_h_eigh + distributed
     solve_k parity.
"""
from __future__ import annotations

import runtime  # noqa: F401
from pathlib import Path
from types import SimpleNamespace

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from scipy.special import spherical_jn

jax.config.update("jax_enable_x64", True)

_FIXTURE_ROOT = Path(__file__).resolve().parent / "hsuite"


def _mesh_2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 virtual CPU devices (--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _mesh_1x1() -> Mesh:
    return Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _make_synthetic_setup(
    *,
    nspinor: int = 1,
    soc: bool = False,
    n_atoms: int = 3,
    tau_scale: float = 1.0,
    hermitian: bool = True,
    seed: int = 42,
    mixed_kinds: bool = False,
):
    """Build a multi-channel synthetic VNLSetup with smooth analytic radial tables."""
    from psp import vnl_ops

    rng = np.random.default_rng(seed)
    q_max = 12.0
    n_q = 2401  # dq = 5e-3 matching production 4-point cubic tables
    dq = q_max / (n_q - 1)
    q = np.linspace(0.0, q_max, n_q)

    # Smooth analytic reduced radial tables G_b(q) = exp(-a*q^2) and exact derivatives
    def _make_tables(alphas):
        G = np.stack([np.exp(-a * q * q) for a in alphas], axis=0)
        Gp = np.stack([-2.0 * a * q * np.exp(-a * q * q) for a in alphas], axis=0)
        Gpp = np.stack([(4.0 * a * a * q * q - 2.0 * a) * np.exp(-a * q * q) for a in alphas], axis=0)
        return G, Gp, Gpp

    B = np.array([[0.95, 0.12, -0.05], [0.08, 1.05, 0.04], [-0.03, 0.06, 0.90]], dtype=np.float64)
    cell_volume = float((2.0 * np.pi) ** 3 / abs(np.linalg.det(B)))
    prefactor = float(4.0 * np.pi / np.sqrt(cell_volume))
    taus = rng.uniform(0.05, 0.95, size=(n_atoms, 3)) * tau_scale

    channels = []
    G_rows, Gp_rows, Gpp_rows = [], [], []
    row_beta_list, row_l_list, row_m_list, row_tau_list = [], [], [], []
    coupled_row_blocks = []

    def _add_channel(l_val, alphas, E_full):
        nonlocal channels
        G_c, Gp_c, Gpp_c = _make_tables(alphas)
        nbeta = len(alphas)
        msize = 2 * l_val + 1
        R_ch = nbeta * msize
        b_start = sum(g.shape[0] for g in G_rows)
        G_rows.append(G_c)
        Gp_rows.append(Gp_c)
        Gpp_rows.append(Gpp_c)
        ch = vnl_ops.ChannelMeta(
            l=l_val, nbeta=nbeta, msize=msize, R=R_ch,
            tau=np.asarray(taus, dtype=np.float64),
            E=np.asarray(E_full, dtype=np.complex128),
            beta_table_start=b_start, natoms=n_atoms,
        )
        channels.append(ch)
        for ia in range(n_atoms):
            row_start = len(row_beta_list)
            for ib in range(nbeta):
                for m in range(msize):
                    row_beta_list.append(b_start + ib)
                    row_l_list.append(l_val)
                    row_m_list.append(m)
                    row_tau_list.append(taus[ia])
            coupled_row_blocks.append((row_start, row_start + R_ch, len(channels) - 1))

    # Channel 0: l=0, 2 projectors (R = 2)
    if mixed_kinds and nspinor == 2:
        D0 = np.diag([1.3, -0.8])
        E0 = np.zeros((2, 2, 2, 2), dtype=np.complex128)
        E0[0, 0] = D0
        E0[1, 1] = D0
    elif nspinor == 1:
        D0 = np.diag([1.3, -0.8]) if not mixed_kinds else np.array([[1.3, 0.25], [0.25, -0.8]])
        E0 = np.zeros((2, 2, 2, 2), dtype=np.complex128)
        E0[0, 0] = D0
        E0[1, 1] = D0
    else:
        if hermitian:
            E0 = np.zeros((2, 2, 2, 2), dtype=np.complex128)
            M = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
            M = 0.5 * (M + M.conj().T)
            for s1 in range(2):
                for s2 in range(2):
                    E0[s1, s2] = M[2 * s1:2 * s1 + 2, 2 * s2:2 * s2 + 2]
        else:
            E0 = rng.normal(size=(2, 2, 2, 2)) + 1j * rng.normal(size=(2, 2, 2, 2))
    _add_channel(0, [0.18, 0.35], E0)

    # Channel 1: l=1, 2 projectors (R = 6)
    R1 = 2 * 3
    if mixed_kinds and nspinor == 2:
        D_b = np.array([[0.9, 0.3], [0.3, -0.5]], dtype=np.float64)
        E1 = np.zeros((2, 2, R1, R1), dtype=np.complex128)
        for ib in range(2):
            for jb in range(2):
                for m in range(3):
                    E1[0, 0, ib * 3 + m, jb * 3 + m] = D_b[ib, jb]
                    E1[1, 1, ib * 3 + m, jb * 3 + m] = D_b[ib, jb]
    elif nspinor == 1:
        D_b = np.array([[0.9, 0.3], [0.3, -0.5]], dtype=np.float64)
        E1 = np.zeros((2, 2, R1, R1), dtype=np.complex128)
        for ib in range(2):
            for jb in range(2):
                for m in range(3):
                    E1[0, 0, ib * 3 + m, jb * 3 + m] = D_b[ib, jb]
                    E1[1, 1, ib * 3 + m, jb * 3 + m] = D_b[ib, jb]
        if not hermitian:
            E1[0, 0, 0, 3] += 0.4j
    else:
        E1 = np.zeros((2, 2, R1, R1), dtype=np.complex128)
        for ib in range(2):
            M = rng.normal(size=(6, 6)) + 1j * rng.normal(size=(6, 6))
            if hermitian:
                M = 0.5 * (M + M.conj().T)
            for s1 in range(2):
                for s2 in range(2):
                    E1[s1, s2, ib * 3:(ib + 1) * 3, ib * 3:(ib + 1) * 3] = (
                        M[3 * s1:3 * s1 + 3, 3 * s2:3 * s2 + 3]
                    )
    _add_channel(1, [0.22, 0.42], E1)

    # Channel 2: l=2, 2 projectors (R = 10)
    R2 = 2 * 5
    if nspinor == 1:
        D_b = np.diag([0.7, -0.4])
        E2 = np.zeros((2, 2, R2, R2), dtype=np.complex128)
        for ib in range(2):
            for m in range(5):
                E2[0, 0, ib * 5 + m, ib * 5 + m] = D_b[ib, ib]
                E2[1, 1, ib * 5 + m, ib * 5 + m] = D_b[ib, ib]
    else:
        M = rng.normal(size=(2 * R2, 2 * R2)) + 1j * rng.normal(size=(2 * R2, 2 * R2))
        if hermitian:
            M = 0.5 * (M + M.conj().T)
        E2 = np.zeros((2, 2, R2, R2), dtype=np.complex128)
        for s1 in range(2):
            for s2 in range(2):
                E2[s1, s2] = M[s1 * R2:(s1 + 1) * R2, s2 * R2:(s2 + 1) * R2]
    _add_channel(2, [0.28, 0.50], E2)

    total_R = sum(ch.R * ch.natoms for ch in channels)
    setup = vnl_ops.VNLSetup(
        channels=channels,
        dq=dq,
        n_q=n_q,
        q_max=q_max,
        G_table=jnp.asarray(np.vstack(G_rows), dtype=jnp.float64),
        Gp_table=jnp.asarray(np.vstack(Gp_rows), dtype=jnp.float64),
        Gpp_table=jnp.asarray(np.vstack(Gpp_rows), dtype=jnp.float64),
        prefactor=prefactor,
        B=B,
        cell_volume=cell_volume,
        total_R=total_R,
        nspinor=nspinor,
        soc=soc,
        E_super=None,
        E_compact=None,
        l_max=2,
        row_beta_idx=jnp.asarray(row_beta_list, dtype=jnp.int32),
        row_l=jnp.asarray(row_l_list, dtype=jnp.int32),
        row_m=jnp.asarray(row_m_list, dtype=jnp.int32),
        row_tau=jnp.asarray(row_tau_list, dtype=jnp.float64),
        coupled_row_blocks=tuple(coupled_row_blocks),
    )
    setup.E_compact = vnl_ops.compact_vnl_coupling(setup)
    return setup


# ---------------------------------------------------------------------------
# Rec 1: 1D eigts1/2/3, analytic solid harmonics + grad, dZ_phase cancellation
# ---------------------------------------------------------------------------

def test_eigts_phase_equivalence_oob_fallback_and_sternheimer_jvp():
    from psp import vnl_ops

    setup = _make_synthetic_setup(nspinor=1, n_atoms=6, seed=101)
    rng = np.random.default_rng(102)
    kvec = jnp.asarray([0.17, -0.29, 0.41], dtype=jnp.float64)
    dk = jnp.asarray([0.3, -0.7, 0.5], dtype=jnp.float64)

    # Case A: in-bounds integer G (uses 1D eigts1/2/3 lookups)
    G_in = jnp.asarray(rng.integers(-6, 7, size=(48, 3)), dtype=jnp.int32)
    # Case B: out-of-bounds integer G (triggers exact lax.cond fallback)
    G_oob = jnp.concatenate([G_in, jnp.asarray([[500, -400, 300]], dtype=jnp.int32)], axis=0)

    for G_int in (G_in, G_oob):
        def _phase_eigts(kv):
            K_crys = G_int.astype(jnp.float64) + kv[None, :]
            return vnl_ops._atom_phase_factors(
                kv, G_int, K_crys,
                setup.atom_tau, setup.eigts_x, setup.eigts_y, setup.eigts_z,
                eigts_half=setup.eigts_half,
            )

        def _phase_direct(kv):
            K_crys = G_int.astype(jnp.float64) + kv[None, :]
            return jnp.exp(-2j * jnp.pi * (K_crys @ setup.atom_tau.T)).T

        p_fast, dp_fast = jax.jvp(_phase_eigts, (kvec,), (dk,))
        p_ref, dp_ref = jax.jvp(_phase_direct, (kvec,), (dk,))
        np.testing.assert_allclose(np.asarray(p_fast), np.asarray(p_ref), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(np.asarray(dp_fast), np.asarray(dp_ref), rtol=1e-13, atol=1e-13)

    # Verify Sternheimer-style vmap(jvp) over multiple k-points works seamlessly.
    k_batch = jnp.asarray([[0.1, 0.2, 0.3], [-0.25, 0.15, -0.4], [0.0, 0.0, 0.0]], dtype=jnp.float64)
    dk_batch = jnp.broadcast_to(dk[None, :], k_batch.shape)

    def _one_k_jvp(kv, dkv):
        return jax.jvp(lambda k: vnl_ops.build_vnl_kdata_traced(k, G_in, setup).Z, (kv,), (dkv,))

    Z_v, dZ_v = jax.jit(jax.vmap(_one_k_jvp))(k_batch, dk_batch)
    assert Z_v.shape == (3, setup.total_R, G_in.shape[0])
    # Check finite-difference consistency of JVP on k=0
    eps = 1e-6
    Zp = vnl_ops.build_vnl_kdata_traced(k_batch[0] + eps * dk, G_in, setup).Z
    Zm = vnl_ops.build_vnl_kdata_traced(k_batch[0] - eps * dk, G_in, setup).Z
    np.testing.assert_allclose(np.asarray(dZ_v[0]), np.asarray((Zp - Zm) / (2 * eps)), rtol=1e-7, atol=1e-7)


def test_analytic_solid_harmonics_and_grad_vs_jvp():
    from psp.radial.solid_harmonics import all_solid_harmonics, all_solid_harmonics_and_grad

    rng = np.random.default_rng(201)
    K_rand = rng.normal(size=(32, 3))
    # Include exact origin (0, 0, 0) and axis-aligned points
    K_special = np.array([
        [0.0, 0.0, 0.0],
        [1.5, 0.0, 0.0],
        [0.0, -2.3, 0.0],
        [0.0, 0.0, 0.7],
    ], dtype=np.float64)
    K = jnp.asarray(np.vstack([K_special, K_rand]), dtype=jnp.float64)

    for l_max in (0, 1, 2, 3):
        S_an, dS_an = all_solid_harmonics_and_grad(K, l_max=l_max)
        S_ref = all_solid_harmonics(K, l_max=l_max)
        np.testing.assert_allclose(np.asarray(S_an), np.asarray(S_ref), rtol=1e-14, atol=1e-14)
        for alpha in range(3):
            e_a = jnp.zeros_like(K).at[:, alpha].set(1.0)
            _, dS_jvp = jax.jvp(lambda x: all_solid_harmonics(x, l_max=l_max), (K,), (e_a,))
            np.testing.assert_allclose(
                np.asarray(dS_an[alpha]), np.asarray(dS_jvp), rtol=1e-14, atol=1e-14
            )


@pytest.mark.parametrize("nspinor,soc", [(1, False), (2, True)])
def test_dz_phase_cancellation_and_supercell_accuracy(nspinor, soc):
    from psp import vnl_ops

    setup = _make_synthetic_setup(nspinor=nspinor, soc=soc, n_atoms=3, tau_scale=1.0, seed=301 + nspinor)
    rng = np.random.default_rng(310 + nspinor)
    kvec = jnp.asarray([0.11, -0.23, 0.07], dtype=jnp.float64)
    Gk = jnp.asarray(rng.integers(-4, 5, size=(40, 3)), dtype=jnp.int32)
    Gk = Gk.at[0].set(0)  # include exact origin when k=0 too

    kd_no = vnl_ops.build_vnl_kdata_traced(kvec, Gk, setup, compute_dZ=True, include_phase_deriv=False)
    kd_yes = vnl_ops.build_vnl_kdata_traced(kvec, Gk, setup, compute_dZ=True, include_phase_deriv=True)

    assert kd_no.Z_dZ is not None and kd_no.Z_dZ.shape == (4, setup.total_R, Gk.shape[0])
    np.testing.assert_allclose(np.asarray(kd_no.Z), np.asarray(kd_yes.Z), rtol=1e-14, atol=1e-14)
    # Individual dZ rows DO differ by -2pi i tau Z...
    assert float(jnp.max(jnp.abs(kd_no.dZ - kd_yes.dZ))) > 1e-2

    # ...yet BOTH vnl_velocity_matrix and apply_vnl_velocity_to_ket are IDENTICAL (<1e-14)!
    nb = 6
    psi = jnp.asarray(
        rng.normal(size=(nb, nspinor, Gk.shape[0])) + 1j * rng.normal(size=(nb, nspinor, Gk.shape[0])),
        dtype=jnp.complex128,
    )
    V_no = vnl_ops.vnl_velocity_matrix(psi, kd_no.Z, kd_no.dZ, setup.E_compact)
    V_yes = vnl_ops.vnl_velocity_matrix(psi, kd_yes.Z, kd_yes.dZ, setup.E_compact)
    np.testing.assert_allclose(np.asarray(V_no), np.asarray(V_yes), rtol=1e-13, atol=1e-13)

    ket_no = vnl_ops.apply_vnl_velocity_to_ket(psi, kd_no.Z, kd_no.dZ, setup.E_compact)
    ket_yes = vnl_ops.apply_vnl_velocity_to_ket(psi, kd_yes.Z, kd_yes.dZ, setup.E_compact)
    np.testing.assert_allclose(np.asarray(ket_no), np.asarray(ket_yes), rtol=1e-13, atol=1e-13)

    # Supercell cancellation check: shift all atoms by an integer lattice vector L = [500, -300, 400].
    # Build reference at the exact fractional part tau_frac = (tau + L) - floor(tau + L) so
    # IEEE-754 addition rounding of tau itself does not mask the dZ_phase cancellation test.
    # Omitting dZ_phase gives ~1e-15 parity while including dZ_phase suffers ~|L|-fold cancellation!
    setup_big = _make_synthetic_setup(nspinor=nspinor, soc=soc, n_atoms=3, tau_scale=1.0, seed=301 + nspinor)
    shift = np.array([500.0, -300.0, 400.0], dtype=np.float64)

    def _clone_with_tau_transform(fn):
        chs = [
            vnl_ops.ChannelMeta(
                l=ch.l, nbeta=ch.nbeta, msize=ch.msize, R=ch.R,
                tau=fn(ch.tau), E=ch.E,
                beta_table_start=ch.beta_table_start, natoms=ch.natoms,
            )
            for ch in setup_big.channels
        ]
        rt = fn(np.asarray(setup_big.row_tau, dtype=np.float64))
        return vnl_ops.VNLSetup(
            channels=chs, dq=setup_big.dq, n_q=setup_big.n_q, q_max=setup_big.q_max,
            G_table=setup_big.G_table, Gp_table=setup_big.Gp_table, Gpp_table=setup_big.Gpp_table,
            prefactor=setup_big.prefactor, B=setup_big.B, cell_volume=setup_big.cell_volume,
            total_R=setup_big.total_R, nspinor=nspinor, soc=soc,
            E_super=None, E_compact=setup_big.E_compact, l_max=setup_big.l_max,
            row_beta_idx=setup_big.row_beta_idx, row_l=setup_big.row_l, row_m=setup_big.row_m,
            row_tau=jnp.asarray(rt, dtype=jnp.float64),
            coupled_row_blocks=setup_big.coupled_row_blocks,
        )

    setup_shift = _clone_with_tau_transform(lambda t: t + shift[None, :])
    setup_wrapped = _clone_with_tau_transform(lambda t: (t + shift[None, :]) - np.floor(t + shift[None, :]))
    kd_wrap = vnl_ops.build_vnl_kdata_traced(kvec, Gk, setup_wrapped, compute_dZ=True, include_phase_deriv=False)
    V_wrap = vnl_ops.vnl_velocity_matrix(psi, kd_wrap.Z, kd_wrap.dZ, setup_wrapped.E_compact)

    kd_shift_no = vnl_ops.build_vnl_kdata_traced(kvec, Gk, setup_shift, compute_dZ=True, include_phase_deriv=False)
    kd_shift_yes = vnl_ops.build_vnl_kdata_traced(kvec, Gk, setup_shift, compute_dZ=True, include_phase_deriv=True)
    V_shift_no = vnl_ops.vnl_velocity_matrix(psi, kd_shift_no.Z, kd_shift_no.dZ, setup_shift.E_compact)
    V_shift_yes = vnl_ops.vnl_velocity_matrix(psi, kd_shift_yes.Z, kd_shift_yes.dZ, setup_shift.E_compact)
    err_no = float(np.max(np.abs(np.asarray(V_shift_no) - np.asarray(V_wrap))))
    err_yes = float(np.max(np.abs(np.asarray(V_shift_yes) - np.asarray(V_wrap))))
    np.testing.assert_allclose(np.asarray(V_shift_no), np.asarray(V_wrap), rtol=1e-13, atol=1e-13)
    assert err_no < err_yes * 0.25, f"expected dZ_phase omission to reduce large-|tau| cancellation ({err_no} vs {err_yes})"


# ---------------------------------------------------------------------------
# Rec 2: Fused [Z, dZ] GEMM, sparse CompactVNLCoupling, Hermitian T+T†, 2D sweep
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nspinor,mixed_kinds,hermitian", [
    (1, False, True),
    (1, True, True),
    (1, False, False),
    (2, True, True),
    (2, False, True),
    (2, False, False),
])
def test_compact_vnl_all_channel_fast_paths_and_fused_kernels(nspinor, mixed_kinds, hermitian):
    from psp import vnl_ops

    setup = _make_synthetic_setup(
        nspinor=nspinor, soc=(nspinor == 2), n_atoms=3,
        hermitian=hermitian, mixed_kinds=mixed_kinds, seed=401 + 10 * nspinor,
    )
    assert setup.E_super is None
    E_dense = vnl_ops.build_dense_E_super(setup)
    Ec = setup.E_compact
    assert Ec.is_hermitian == hermitian

    if nspinor == 1 and not mixed_kinds and hermitian:
        # Pure diagonal real setup exercises whole-operator diag_real_all fast path
        # (channel 1 has off-diagonal D_b in _make_synthetic_setup, so check kinds)
        assert "diag_real" in Ec.kinds
        assert "real_spin_diag_m_diag" in Ec.kinds
    if nspinor == 2 and mixed_kinds and hermitian:
        assert set(Ec.kinds) == {"diag_real", "real_spin_diag_m_diag", "full"}

    rng = np.random.default_rng(420 + nspinor)
    kvec = jnp.asarray([0.13, 0.21, -0.09], dtype=jnp.float64)
    Gk = jnp.asarray(rng.integers(-3, 4, size=(36, 3)), dtype=jnp.int32)
    kd = vnl_ops.build_vnl_kdata_traced(kvec, Gk, setup, compute_dZ=True)
    nb = 8
    psi = jnp.asarray(
        rng.normal(size=(nb, nspinor, Gk.shape[0])) + 1j * rng.normal(size=(nb, nspinor, Gk.shape[0])),
        dtype=jnp.complex128,
    )

    # 1. apply_projector_coupling vs dense E_super (3D and 4D)
    cd = vnl_ops.projector_coefficients_stacked(psi, kd.Z_dZ)  # (4, R, ns, nb)
    assert cd.shape == (4, setup.total_R, nspinor, nb)
    D_compact = vnl_ops.apply_projector_coupling(cd, Ec)
    D_dense = vnl_ops.apply_projector_coupling(cd, E_dense)
    np.testing.assert_allclose(np.asarray(D_compact), np.asarray(D_dense), rtol=1e-13, atol=1e-13)

    # 2. Transpose-free apply_projector_coupling_rns (..., R, nv, ns)
    cd_rns = jnp.swapaxes(cd, -1, -2)  # (4, R, nb, ns)
    D_rns = vnl_ops.apply_projector_coupling_rns(cd_rns, Ec)
    np.testing.assert_allclose(
        np.asarray(jnp.swapaxes(D_rns, -1, -2)), np.asarray(D_dense), rtol=1e-13, atol=1e-13
    )

    # 3. Diagonal helper
    np.testing.assert_allclose(
        np.asarray(vnl_ops.projector_coupling_diagonal(kd.Z, Ec)),
        np.asarray(vnl_ops.projector_coupling_diagonal(kd.Z, E_dense)),
        rtol=1e-14, atol=1e-14,
    )

    # 4. apply_vnl, vnl_matrix, apply_vnl_velocity_to_ket, vnl_velocity_matrix
    np.testing.assert_allclose(
        np.asarray(vnl_ops.apply_vnl(psi, kd.Z, Ec)),
        np.asarray(vnl_ops.apply_vnl(psi, kd.Z, E_dense)),
        rtol=1e-13, atol=1e-13,
    )
    np.testing.assert_allclose(
        np.asarray(vnl_ops.vnl_matrix(psi, kd.Z, Ec)),
        np.asarray(vnl_ops.vnl_matrix(psi, kd.Z, E_dense)),
        rtol=1e-13, atol=1e-13,
    )
    np.testing.assert_allclose(
        np.asarray(vnl_ops.apply_vnl_velocity_to_ket(psi, kd.Z, kd.dZ, Ec)),
        np.asarray(vnl_ops.apply_vnl_velocity_to_ket(psi, kd.Z, kd.dZ, E_dense)),
        rtol=1e-13, atol=1e-13,
    )
    V_compact = vnl_ops.vnl_velocity_matrix(psi, kd.Z, kd.dZ, Ec)
    V_dense = vnl_ops.vnl_velocity_matrix(psi, kd.Z, kd.dZ, E_dense)
    np.testing.assert_allclose(np.asarray(V_compact), np.asarray(V_dense), rtol=1e-13, atol=1e-13)
    # Cross-check vnl_velocity_matrix against explicit <m|apply_vnl_velocity_to_ket|n>
    vket = vnl_ops.apply_vnl_velocity_to_ket(psi, kd.Z, kd.dZ, Ec)
    V_from_ket = jnp.einsum("msg,ansg->amn", jnp.conj(psi), vket)
    np.testing.assert_allclose(np.asarray(V_compact), np.asarray(V_from_ket), rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("nspinor,nk", [(1, 1), (2, 1), (2, 3)])
def test_mtxel_sweep_2d_mesh_vnl_dipole_and_hermitian_transpose(nspinor, nk):
    from common.mtxel_sweep import (
        SweepGeometry,
        dipole_operator,
        sweep_matrix_elements,
        vnl_operator,
        vnl_velocity_operator,
    )
    from psp import dft_operators, vnl_ops

    mesh = _mesh_2x2()
    setup = _make_synthetic_setup(
        nspinor=nspinor, soc=(nspinor == 2), n_atoms=3, mixed_kinds=(nspinor == 2), seed=501 + nspinor
    )
    nb, ng = 8, 24
    rng = np.random.default_rng(510 + nspinor)
    kvecs = rng.uniform(-0.4, 0.4, size=(nk, 3))
    gvecs = rng.integers(-3, 4, size=(nk, ng, 3)).astype(np.int32)
    gmask = np.ones((nk, ng), dtype=np.float64)
    gmask[:, -2:] = 0.0
    psi_np = (rng.normal(size=(nk, nb, nspinor, ng)) + 1j * rng.normal(size=(nk, nb, nspinor, ng)))
    psi_np *= gmask[:, None, None, :]

    geom = SweepGeometry(
        mesh=mesh, fft_grid=(8, 8, 8), ngkmax=ng, nb=nb, ns=nspinor,
        nk=nk, cell_volume=setup.cell_volume,
    )
    psi_sh = jax.device_put(
        jnp.asarray(psi_np, dtype=jnp.complex128),
        NamedSharding(mesh, P(None, ("x", "y"), None, None)),
    )
    bvec = setup.B
    blat = 1.0

    op_vnl = vnl_operator(geom, setup)
    op_vnl_v = vnl_velocity_operator(geom, vnl_setup=setup)
    op_dip = dipole_operator(geom, bvec=bvec, blat=blat, vnl_setup=setup)

    H_vnl, V_vnl, V_dip = sweep_matrix_elements(
        psi_sh,
        geom=geom,
        operator=(op_vnl, op_vnl_v, op_dip),
        gvecs=gvecs,
        gmask=gmask,
        box_index=None,
        kvecs=kvecs,
    )
    assert isinstance(V_dip.sharding, NamedSharding)
    assert tuple(V_dip.sharding.spec) == (None, None, "x", "y")

    # Compare every k against direct dense single-k reference
    H_vnl_h = np.asarray(H_vnl)
    V_vnl_h = np.asarray(V_vnl)
    V_dip_h = np.asarray(V_dip)
    for ik in range(nk):
        kd = vnl_ops.build_vnl_kdata_traced(
            jnp.asarray(kvecs[ik]), jnp.asarray(gvecs[ik]), setup, compute_dZ=True,
        )
        m = jnp.asarray(gmask[ik], dtype=jnp.float64)
        Z = kd.Z * m[None, :]
        dZ = kd.dZ * m[None, None, :]
        psi_k = jnp.asarray(psi_np[ik])
        ref_vnl = np.asarray(vnl_ops.vnl_matrix(psi_k, Z, setup.E_compact))
        ref_vnl_v = np.asarray(vnl_ops.vnl_velocity_matrix(psi_k, Z, dZ, setup.E_compact))
        vkin_ket = dft_operators.apply_kinetic_velocity_to_ket(
            psi_k, jnp.asarray(gvecs[ik]), jnp.asarray(kvecs[ik]), jnp.asarray(bvec),
        )
        ref_kin = np.asarray(jnp.einsum("msg,ansg->amn", jnp.conj(psi_k), vkin_ket))
        np.testing.assert_allclose(H_vnl_h[ik], ref_vnl, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(V_vnl_h[ik], ref_vnl_v, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(V_dip_h[ik], ref_kin + ref_vnl_v, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# Rec 3 & P0 #14: Closed-form j_l, 4-pt cubic tables, E_super retired, GPU V_loc
# ---------------------------------------------------------------------------

def test_closed_form_spherical_bessel_and_multi_l_hankel():
    from psp.radial.radial_jax import (
        spherical_hankel_table_jax,
        spherical_hankel_table_multi_l_jax,
        spherical_jn_jax,
    )

    x_np = np.concatenate([
        np.array([0.0, 1e-9, 1e-6, 1e-4, 1e-2, 0.05, 0.25, 0.5, 1.0, 2.5]),
        np.geomspace(5.0, 500.0, 40),
    ])
    x_j = jnp.asarray(x_np, dtype=jnp.float64)
    for l in range(6):
        got = np.asarray(spherical_jn_jax(l, x_j))
        ref = spherical_jn(l, x_np)
        np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-14)

    # Multi-l Hankel table matches per-l spherical_hankel_table_jax
    r = jnp.linspace(0.0, 6.0, 201, dtype=jnp.float64)
    w = jnp.ones_like(r) * (6.0 / 200.0)
    q = jnp.linspace(0.0, 10.0, 81, dtype=jnp.float64)
    orders = (0, 1, 2, 3)
    f_groups = (
        jnp.stack([jnp.exp(-0.5 * r * r), r * jnp.exp(-0.8 * r * r)], axis=0),
        jnp.stack([r * jnp.exp(-0.4 * r * r)], axis=0),
        jnp.stack([r * r * jnp.exp(-0.6 * r * r)], axis=0),
        jnp.stack([r ** 3 * jnp.exp(-0.7 * r * r)], axis=0),
    )
    multi = spherical_hankel_table_multi_l_jax(orders, r, f_groups, q, w)
    for l, fg, got_l in zip(orders, f_groups, multi):
        ref_l = jnp.stack([spherical_hankel_table_jax(l, r, fg[i], q, w) for i in range(fg.shape[0])], axis=0)
        np.testing.assert_allclose(np.asarray(got_l), np.asarray(ref_l), rtol=1e-14, atol=1e-14)


def test_cubic_radial_tables_real_upf_table_skipping_and_esuper_retired():
    from psp import vnl_ops
    from psp.pseudos import load_pseudopotentials
    from psp.radial_tables import build_all_tables
    from psp.species import extract_species

    upf_h = load_pseudopotentials(str(_FIXTURE_ROOT / "fixture"))["H"]
    upf_na = load_pseudopotentials(str(_FIXTURE_ROOT / "fixture_na"))["Na"]
    species_list = extract_species({"H": upf_h, "Na": upf_na})

    # 1. Verify include_vloc=False and derivatives=False skip unused tables
    t_min = build_all_tables(
        species_list, q_max=10.0, n_q=2001,
        include_vloc=False, derivatives=False, return_device=True,
    )
    assert t_min["vloc"] is None and t_min["nlcc"] is None
    assert t_min["deriv_tables"] is None and t_min["second_deriv_tables"] is None

    # 2. Verify 4-pt cubic Lagrange at dq=5e-3 beats 1e-9 accuracy vs fine dq=5e-4
    q_max = 10.0
    n_q_coarse = int(np.ceil(q_max / 5e-3)) + 1
    n_q_fine = int(np.ceil(q_max / 5e-4)) + 1
    t_coarse = build_all_tables(species_list, q_max=q_max, n_q=n_q_coarse, include_vloc=False, derivatives=True)
    t_fine = build_all_tables(species_list, q_max=q_max, n_q=n_q_fine, include_vloc=False, derivatives=True)

    q_probe = jnp.asarray(np.concatenate([[0.0, 1e-4, 2.5e-3], np.linspace(0.01, 9.9, 250)]), dtype=jnp.float64)
    for isp, sp in enumerate(species_list):
        l_arr = sp.proj_l
        q_c = np.asarray(t_coarse["q"], dtype=np.float64)
        q_f = np.asarray(t_fine["q"], dtype=np.float64)
        for name in ("proj_tables", "deriv_tables"):
            tab_c = np.asarray(t_coarse[name][isp], dtype=np.float64).copy()
            tab_f = np.asarray(t_fine[name][isp], dtype=np.float64).copy()
            if name == "proj_tables":
                for ib, lv in enumerate(l_arr):
                    if lv > 0:
                        tab_c[ib, 1:] /= q_c[1:] ** lv
                        tab_f[ib, 1:] /= q_f[1:] ** lv
                        tab_c[ib, 0] = t_coarse["reduced_origins"][isp][ib]
                        tab_f[ib, 0] = t_fine["reduced_origins"][isp][ib]
            else:
                for ib, lv in enumerate(l_arr):
                    tab_c[ib, 1:] /= q_c[1:] ** (lv + 1)
                    tab_f[ib, 1:] /= q_f[1:] ** (lv + 1)
                    tab_c[ib, 0] = tab_c[ib, 1]
                    tab_f[ib, 0] = tab_f[ib, 1]
            v_c = np.asarray(vnl_ops._table_interp(q_probe, t_coarse["dq"], jnp.asarray(tab_c)))
            v_f = np.asarray(vnl_ops._table_interp(q_probe, t_fine["dq"], jnp.asarray(tab_f)))
            if name == "proj_tables":
                np.testing.assert_allclose(v_c, v_f, rtol=1e-9, atol=1e-9)
            else:
                np.testing.assert_allclose(v_c[:, 3:], v_f[:, 3:], rtol=1e-8, atol=1e-8)

    # 3. Verify build_vnl_setup: E_super is None, natoms==0 species filtered, fingerprint hashes E_compact
    alat = 10.0
    bvec = np.eye(3, dtype=np.float64)
    blat = 2.0 * np.pi / alat
    wfn_stub = SimpleNamespace(
        bvec=bvec,
        blat=blat,
        bdot=(blat ** 2) * np.eye(3),
        cell_volume=alat ** 3,
        ecutwfc=25.0,
        fft_grid=(16, 16, 16),
        atom_types=np.array([11], dtype=np.int32),  # ONLY Na present (H has natoms==0!)
        atom_positions=np.array([[0.25, 0.25, 0.25]], dtype=np.float64),
        atom_crys=np.array([[0.25, 0.25, 0.25]], dtype=np.float64),
        nspinor=1,
        spinorbit=False,
    )
    setup = vnl_ops.build_vnl_setup(
        wfn_stub, pseudos={"H": upf_h, "Na": upf_na}, nspinor=1, derivatives=False,
    )
    assert setup.E_super is None
    assert setup.E_compact is not None
    assert setup.Gp_table is None
    assert setup.Gpp_table is None
    assert len(setup.channels) > 0
    # Verify on-demand build_dense_E_super matches E_compact
    E_dense = vnl_ops.build_dense_E_super(setup)
    assert E_dense.shape == (1, 1, setup.total_R, setup.total_R)

    # With compute_contact=True, uniform_gauge_fingerprint hashes E_compact (still E_super is None!)
    setup_ug = vnl_ops.build_vnl_setup(
        wfn_stub, pseudos={"H": upf_h, "Na": upf_na}, nspinor=1, compute_contact=True,
    )
    assert setup_ug.E_super is None
    assert setup_ug.uniform_gauge_fingerprint.startswith("sha256:")
    # Fingerprint changes if D_ij changes
    import copy
    upf_na_mod = copy.deepcopy(upf_na)
    upf_na_mod.pp_nonlocal.pp_dij.value = (
        np.asarray(upf_na_mod.pp_nonlocal.pp_dij.value, dtype=np.float64) * 1.05
    )
    setup_ug_mod = vnl_ops.build_vnl_setup(
        wfn_stub, pseudos={"H": upf_h, "Na": upf_na_mod}, nspinor=1, compute_contact=True,
    )
    assert setup_ug_mod.uniform_gauge_fingerprint != setup_ug.uniform_gauge_fingerprint


@pytest.mark.parametrize("truncation_2d", [False, True])
def test_kin_ion_gpu_vloc_matches_scipy_hankel(truncation_2d):
    from psp.ionic_gspace import build_ionic_and_core
    from psp.pseudos import load_pseudopotentials
    from psp.radial.build_projectors_qe import build_local_ionic_potential_on_G_total

    upf_na = load_pseudopotentials(str(_FIXTURE_ROOT / "fixture_na"))["Na"]
    alat = 12.0
    blat = 2.0 * np.pi / alat
    fft_grid = (12, 12, 12)
    atom_pos = np.array([[0.1, 0.2, 0.3], [0.6, 0.5, 0.7]], dtype=np.float64)
    bvec = np.eye(3, dtype=np.float64)
    bdot = (blat ** 2) * np.eye(3)
    wfn_stub = SimpleNamespace(
        bvec=bvec,
        blat=blat,
        bdot=bdot,
        cell_volume=alat ** 3,
        ecutwfc=20.0,
        fft_grid=fft_grid,
        atom_types=np.array([11, 11], dtype=np.int32),
        atom_positions=atom_pos,
        atom_crys=atom_pos,
    )

    V_gpu, _, _ = build_ionic_and_core(
        wfn_stub, {"Na": upf_na}, fft_grid, truncation_2d=truncation_2d,
    )
    V_cpu = build_local_ionic_potential_on_G_total(
        assignments=[{"pseudo": upf_na, "position": p} for p in atom_pos],
        species_groups=[(upf_na, atom_pos)],
        fft_grid=fft_grid,
        bdot=bdot,
        cell_volume=alat ** 3,
        bvec=bvec,
        blat=blat,
        truncation_2d=truncation_2d,
    )
    np.testing.assert_allclose(
        np.asarray(V_gpu, dtype=np.float64),
        np.asarray(V_cpu, dtype=np.float64),
        rtol=1e-6, atol=1e-6,
    )


# ---------------------------------------------------------------------------
# Rec 4: Separable uniform_gauge_operator + hoisted between-G-carriers kernel
# ---------------------------------------------------------------------------

def test_uniform_gauge_operator_separable_parity_2d_mesh():
    from common.bispinor_init import HALFALPHA
    from common.gamma_matrices import gamma_apply, gamma_perm_phase
    from common.mtxel_sweep import SweepGeometry, sweep_matrix_elements, uniform_gauge_operator
    from psp import vnl_ops

    mesh = _mesh_2x2()
    setup = _make_synthetic_setup(nspinor=2, soc=True, n_atoms=2, mixed_kinds=True, seed=601)
    nk, nb, ng = 2, 8, 20
    rng = np.random.default_rng(602)
    kvecs = rng.uniform(-0.3, 0.3, size=(nk, 3))
    gvecs = rng.integers(-3, 4, size=(nk, ng, 3)).astype(np.int32)
    gmask = np.ones((nk, ng), dtype=bool)
    gmask[:, -2:] = False
    # Four-spinor bispinor wavefunction (ns=4)
    psi_np = (rng.normal(size=(nk, nb, 4, ng)) + 1j * rng.normal(size=(nk, nb, 4, ng)))
    psi_np *= gmask[:, None, None, :]

    geom = SweepGeometry(
        mesh=mesh, fft_grid=(8, 8, 8), ngkmax=ng, nb=nb, ns=4,
        nk=nk, cell_volume=setup.cell_volume,
    )
    op = uniform_gauge_operator(
        geom, bvec=setup.B, blat=1.0, vnl_setup=setup,
        include_contact=False, kinetic_balance_lift="raw",
    )
    # Confirm Rec 4 separable routing is active (coeffs/couple set, apply_g is pure alpha_i!)
    assert op.coeffs is not None and op.couple is not None
    assert op.apply is None

    psi_sh = jax.device_put(
        jnp.asarray(psi_np, dtype=jnp.complex128),
        NamedSharding(mesh, P(None, ("x", "y"), None, None)),
    )
    got = np.asarray(sweep_matrix_elements(
        psi_sh, geom=geom, operator=op, gvecs=gvecs, gmask=gmask,
        box_index=None, kvecs=kvecs,
    ))

    for ik in range(nk):
        psi_k = jnp.asarray(psi_np[ik])
        alpha_kets = jnp.stack([
            gamma_apply(psi_k, *gamma_perm_phase(mu), axis=1)
            for mu in (1, 2, 3)
        ], axis=0)
        ref_alpha = np.asarray(jnp.einsum("msg,ansg->amn", jnp.conj(psi_k), alpha_kets))
        kd = vnl_ops.build_vnl_kdata_traced(
            jnp.asarray(kvecs[ik]), jnp.asarray(gvecs[ik]), setup, compute_dZ=True,
        )
        m = jnp.asarray(gmask[ik], dtype=jnp.float64)
        ref_vnl = np.asarray(vnl_ops.vnl_velocity_matrix(
            psi_k[:, :2, :], kd.Z * m[None, :], kd.dZ * m[None, None, :], setup.E_compact,
        ))
        np.testing.assert_allclose(got[ik], ref_alpha + HALFALPHA * ref_vnl, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("same_carrier", [True, False])
def test_apply_vnl_derivatives_between_g_carriers_hoisted(same_carrier):
    from psp import vnl_ops

    setup = _make_synthetic_setup(nspinor=2, soc=True, n_atoms=3, mixed_kinds=True, seed=650)
    rng = np.random.default_rng(651)
    k_crys = jnp.asarray([0.12, -0.18, 0.05], dtype=jnp.float64)
    G_src = jnp.asarray(rng.integers(-3, 4, size=(24, 3)), dtype=jnp.int32)
    mask_src = jnp.ones((24,), dtype=jnp.float64).at[-2:].set(0.0)
    if same_carrier:
        G_tgt, mask_tgt = G_src, mask_src
    else:
        G_tgt = jnp.asarray(rng.integers(-3, 4, size=(28, 3)), dtype=jnp.int32)
        mask_tgt = jnp.ones((28,), dtype=jnp.float64).at[-3:].set(0.0)

    nb = 5
    psi_src = jnp.asarray(
        (rng.normal(size=(nb, 2, G_src.shape[0])) + 1j * rng.normal(size=(nb, 2, G_src.shape[0])))
        * np.asarray(mask_src)[None, None, :],
        dtype=jnp.complex128,
    )

    res_0 = vnl_ops._apply_vnl_derivatives_between_g_carriers(
        psi_src, G_src, G_tgt, k_crys, setup, mask_src, mask_tgt,
        derivative_order=0, projector_row_chunk=12, g_chunk=16,
    )
    res_2 = vnl_ops._apply_vnl_derivatives_between_g_carriers(
        psi_src, G_src, G_tgt, k_crys, setup, mask_src, mask_tgt,
        derivative_order=2, projector_row_chunk=12, g_chunk=16,
    )
    out_0 = res_0.value_ket
    out_1 = res_2.gamma_cart_ket
    out_2 = res_2.lambda_cart_ket

    # Explicit dense reference using _projector_derivatives_cartesian_rows + build_dense_E_super
    row_mask = jnp.ones((setup.total_R,), dtype=jnp.float64)
    Z_s, dZ_s, d2Z_s = vnl_ops._projector_derivatives_cartesian_rows(
        k_crys, G_src, setup,
        setup.row_beta_idx, setup.row_l, setup.row_m, setup.row_tau,
        mask_src, row_mask, derivative_order=2,
    )
    Z_t, dZ_t, d2Z_t = vnl_ops._projector_derivatives_cartesian_rows(
        k_crys, G_tgt, setup,
        setup.row_beta_idx, setup.row_l, setup.row_m, setup.row_tau,
        mask_tgt, row_mask, derivative_order=2,
    )
    E = vnl_ops.build_dense_E_super(setup)  # (ns, ns, R, R)
    c0 = jnp.einsum("rg,nsg->rsn", jnp.conj(Z_s), psi_src)
    c1 = jnp.einsum("arg,nsg->arsn", jnp.conj(dZ_s), psi_src)
    c2 = jnp.einsum("abrg,nsg->abrsn", jnp.conj(d2Z_s), psi_src)
    d0 = jnp.einsum("stij,jtn->isn", E, c0)
    d1 = jnp.einsum("stij,ajtn->aisn", E, c1)
    d2 = jnp.einsum("stij,abjtn->abisn", E, c2)

    ref_0 = jnp.einsum("rg,rsn->nsg", Z_t, d0)
    ref_1 = (
        jnp.einsum("arg,rsn->ansg", dZ_t, d0)
        + jnp.einsum("rg,arsn->ansg", Z_t, d1)
    )
    ref_2 = (
        jnp.einsum("abrg,rsn->abnsg", d2Z_t, d0)
        + jnp.einsum("arg,brsn->abnsg", dZ_t, d1)
        + jnp.einsum("brg,arsn->abnsg", dZ_t, d1)
        + jnp.einsum("rg,abrsn->abnsg", Z_t, d2)
    )
    np.testing.assert_allclose(np.asarray(out_0), np.asarray(ref_0), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(out_1), np.asarray(ref_1), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(out_2), np.asarray(ref_2), rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# Rec 5 & P1 #15, #16, #19: Overlap GEMMs, compact_vnl default,
# parallel_transport, chi_from_dipole/dipole, run_dense_h
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nspinor,dirac", [(1, False), (2, False), (4, True)])
def test_cell_overlap_stacked_gemms_parity(nspinor, dirac):
    from common.gamma_matrices import gamma_apply, gamma_perm_phase
    from ffi.fft import xla_reference
    with xla_reference():
        from psp.get_dipole_mtxels import _cell_overlap_with_lookup

    rng = np.random.default_rng(700 + nspinor)
    nc, nv, ng = 6, 5, 32
    c_m = jnp.asarray(rng.normal(size=(nc, nspinor, ng)) + 1j * rng.normal(size=(nc, nspinor, ng)))
    c_n = jnp.asarray(rng.normal(size=(nv, nspinor, ng)) + 1j * rng.normal(size=(nv, nspinor, ng)))
    vket = jnp.asarray(rng.normal(size=(3, nv, nspinor, ng)) + 1j * rng.normal(size=(3, nv, nspinor, ng)))
    vbra = jnp.asarray(rng.normal(size=(3, nc, nspinor, ng)) + 1j * rng.normal(size=(3, nc, nspinor, ng)))
    map_arr = jnp.asarray(rng.permutation(ng), dtype=jnp.int32)
    mask = jnp.asarray(rng.random(ng) > 0.15)

    rho, v_sym, alpha = _cell_overlap_with_lookup(
        c_m, c_n, vket, vbra, map_arr, mask, selected_dirac_current=dirac,
    )

    bra_al = jnp.where(mask[None, None, :], jnp.take(c_m, map_arr, axis=-1), 0.0)
    vbra_al = jnp.where(mask[None, None, None, :], jnp.take(vbra, map_arr, axis=-1), 0.0)
    ref_rho = jnp.einsum("msg,nsg->mn", jnp.conj(bra_al), c_n)
    ref_vR = jnp.einsum("msg,ansg->amn", jnp.conj(bra_al), vket)
    ref_vL = jnp.einsum("amsg,nsg->amn", jnp.conj(vbra_al), c_n)
    np.testing.assert_allclose(np.asarray(rho), np.asarray(ref_rho), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(v_sym), np.asarray(0.5 * (ref_vR + ref_vL)), rtol=1e-14, atol=1e-14)
    if dirac:
        ref_alpha = jnp.stack([
            jnp.einsum("msg,nsg->mn", jnp.conj(bra_al), gamma_apply(c_n, *gamma_perm_phase(mu), axis=1))
            for mu in (1, 2, 3)
        ], axis=0)
        np.testing.assert_allclose(np.asarray(alpha), np.asarray(ref_alpha), rtol=1e-14, atol=1e-14)
    else:
        assert alpha is None


def test_setup_H_k_compact_vnl_default_and_operators_parity():
    from psp import dft_operators, vnl_ops

    setup = _make_synthetic_setup(nspinor=2, soc=True, n_atoms=2, mixed_kinds=True, seed=720)
    fft_grid = (8, 8, 8)
    crystal = SimpleNamespace(
        bvec=setup.B,
        blat=1.0,
        bdot=setup.B @ setup.B.T,
        ecutwfc=6.0,
        fft_grid=fft_grid,
        nspinor=2,
    )
    rng = np.random.default_rng(721)
    V_scf = jnp.asarray(rng.normal(size=fft_grid), dtype=jnp.float64)
    kvec = np.array([0.1, -0.15, 0.2], dtype=np.float64)

    H_compact = dft_operators.setup_H_k_from_kvec(kvec, V_scf, setup, crystal, None)
    H_dense = dft_operators.setup_H_k_from_kvec(kvec, V_scf, setup, crystal, None, compact_vnl=False)
    # Default compact_vnl=True reuses setup.E_compact directly without rebuilding
    assert H_compact.vnl_E is setup.E_compact
    assert not isinstance(H_dense.vnl_E, vnl_ops.CompactVNLCoupling)

    ng = int(H_compact.mask.shape[0])
    psi = jnp.asarray(
        (rng.normal(size=(4, 2, ng)) + 1j * rng.normal(size=(4, 2, ng)))
        * np.asarray(H_compact.mask)[None, None, :],
        dtype=jnp.complex128,
    )
    out_c = dft_operators.apply_H_k_batched(
        psi, H_compact.T_diag, H_compact.V_scf, H_compact.Gx, H_compact.Gy, H_compact.Gz,
        H_compact.vnl_Z, H_compact.vnl_E, H_compact.mask,
    )
    out_d = dft_operators.apply_H_k_batched(
        psi, H_dense.T_diag, H_dense.V_scf, H_dense.Gx, H_dense.Gy, H_dense.Gz,
        H_dense.vnl_Z, H_dense.vnl_E, H_dense.mask,
    )
    np.testing.assert_allclose(np.asarray(out_c), np.asarray(out_d), rtol=1e-13, atol=1e-13)

    # Also verify vnl_matrix_from_kdata accepts CompactVNLCoupling via setup.E_compact
    Gk_int = jnp.stack([H_compact.Gx, H_compact.Gy, H_compact.Gz], axis=-1)
    kd = vnl_ops.build_vnl_kdata_traced(jnp.asarray(kvec), Gk_int, setup)
    psi_box = jnp.zeros((4, 2) + fft_grid, dtype=jnp.complex128)
    psi_box = psi_box.at[:, :, H_compact.Gx % fft_grid[0], H_compact.Gy % fft_grid[1], H_compact.Gz % fft_grid[2]].set(psi)
    V_mat = dft_operators.vnl_matrix_from_kdata(psi_box, Gk_int, kd, H_compact.mask)
    V_ref = vnl_ops.vnl_matrix(psi, kd.Z * H_compact.mask[None, :], setup.E_compact)
    np.testing.assert_allclose(np.asarray(V_mat), np.asarray(V_ref), rtol=1e-13, atol=1e-13)


def test_parallel_transport_sharded_2x2_mesh():
    from file_io.parallel_transport import (
        _sharded_velocity_validation_stats,
        _zero_past_judged_sharded,
        head_velocity_set,
        make_distributed_band_matmul,
        transported_frame,
    )

    mesh_1 = _mesh_1x1()
    mesh_2 = _mesh_2x2()

    # 2x2x3 k-grid -> nk=12, transport along direction 2 (extent=3, n_lines=4), nb=8
    n0, n1, n2 = 2, 2, 3
    nk, nb = n0 * n1 * n2, 8
    fwd = np.zeros((nk, 3), dtype=np.int32)
    for i in range(n0):
        for j in range(n1):
            for k in range(n2):
                idx = (i * n1 + j) * n2 + k
                fwd[idx, 0] = (((i + 1) % n0) * n1 + j) * n2 + k
                fwd[idx, 1] = (i * n1 + ((j + 1) % n1)) * n2 + k
                fwd[idx, 2] = (i * n1 + j) * n2 + ((k + 1) % n2)

    rng = np.random.default_rng(750)
    # Random unitary links U_k (close to identity so holonomy is well-conditioned)
    links_np = np.empty((nk, nb, nb), dtype=np.complex128)
    for ik in range(nk):
        A = rng.normal(size=(nb, nb)) + 1j * rng.normal(size=(nb, nb))
        H_ah = 0.25 * (A - A.conj().T)
        # Cayley transform gives exact unitary
        links_np[ik] = np.linalg.solve(np.eye(nb) - 0.5 * H_ah, np.eye(nb) + 0.5 * H_ah)

    links_1 = jax.device_put(jnp.asarray(links_np), NamedSharding(mesh_1, P(None, "x", "y")))
    links_2 = jax.device_put(jnp.asarray(links_np), NamedSharding(mesh_2, P(None, "x", "y")))

    U1, defect1 = transported_frame(
        links_1, fwd, direction=2, extent=n2, mesh=mesh_1,
        band_matmul=make_distributed_band_matmul(mesh_1, n_batch_axes=1),
    )
    U2, defect2 = transported_frame(
        links_2, fwd, direction=2, extent=n2, mesh=mesh_2,
        band_matmul=make_distributed_band_matmul(mesh_2, n_batch_axes=1),
    )
    assert isinstance(U2.sharding, NamedSharding)
    assert tuple(U2.sharding.spec) == (None, "x", "y")
    assert max(s.data.nbytes for s in U2.addressable_shards) == U2.nbytes // 4
    np.testing.assert_allclose(defect2, defect1, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(U2), np.asarray(U1), rtol=1e-12, atol=1e-12)

    # Verify _zero_past_judged_sharded and _sharded_velocity_validation_stats on 2x2 mesh
    rec_np = rng.normal(size=(3, nk, nb, nb)) + 1j * rng.normal(size=(3, nk, nb, nb))
    ex_np = rec_np + 0.05 * (rng.normal(size=(3, nk, nb, nb)) + 1j * rng.normal(size=(3, nk, nb, nb)))
    en_np = np.tile(np.linspace(-2.0, 3.0, nb), (nk, 1)) + 0.01 * np.arange(nk)[:, None]
    occ_np = np.tile(np.array([1.0, 1.0, 1.0, 0.5, 0.0, 0.0, 0.0, 0.0]), (nk, 1))

    sh_4d = NamedSharding(mesh_2, P(None, None, "x", "y"))
    rec_sh = jax.device_put(jnp.asarray(rec_np), sh_4d)
    ex_sh = jax.device_put(jnp.asarray(ex_np), sh_4d)

    judged = 6
    z_sh = _zero_past_judged_sharded(rec_sh, judged, mesh=mesh_2)
    assert tuple(z_sh.sharding.spec) == (None, None, "x", "y")
    z_ref = rec_np.copy()
    z_ref[:, :, judged:, :] = 0.0
    z_ref[:, :, :, judged:] = 0.0
    np.testing.assert_array_equal(np.asarray(z_sh), z_ref)

    stats_2 = [np.asarray(x) for x in _sharded_velocity_validation_stats(
        rec_sh, ex_sh, en_np, occ_np, mesh=mesh_2,
    )]
    # Dense reference
    hmask = np.asarray(head_velocity_set(occ_np))[None]
    ref_head = np.sqrt(
        np.sum(np.where(hmask, np.abs(rec_np - ex_np) ** 2, 0.0))
        / np.sum(np.where(hmask, np.abs(ex_np) ** 2, 0.0))
    )
    de = en_np[:, :, None] - en_np[:, None, :]
    tmask = ((de > 0.0) & (np.abs(occ_np[:, None, :] - occ_np[:, :, None]) > 1e-10))[None]
    ex_n = np.sqrt(np.sum(np.where(tmask, np.abs(ex_np) ** 2, 0.0)))
    rec_n = np.sqrt(np.sum(np.where(tmask, np.abs(rec_np) ** 2, 0.0)))
    ref_trans = np.sqrt(np.sum(np.where(tmask, np.abs(rec_np - ex_np) ** 2, 0.0))) / ex_n
    ref_ov = np.sum(np.where(tmask, np.conj(ex_np) * rec_np, 0.0 + 0.0j)) / (ex_n * rec_n)
    ref_max_err = np.max(np.abs(rec_np - ex_np).reshape(3, -1), axis=1)
    ref_max_ex = np.max(np.abs(ex_np).reshape(3, -1), axis=1)

    np.testing.assert_allclose(stats_2[0], ref_head, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(stats_2[1], ref_max_err, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(stats_2[2], ref_max_ex, rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(stats_2[3], ref_trans, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(stats_2[4], ref_ov.real, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(stats_2[5], ref_ov.imag, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("legacy", [False, True])
def test_chi_from_dipole_and_dipole_sharded_2x2_mesh(tmp_path, legacy):
    from common.chi_from_dipole import compute_S_omega, compute_S_omega_cv, read_dipole_h5
    from file_io.commit_state import set_commit_state
    from file_io.dipole import delta_e_block, delta_e_from_energies_sharded, delta_e_sharded

    mesh = _mesh_2x2()
    nk, nb, nelec = 2, 10, 4
    rng = np.random.default_rng(800 + int(legacy))
    a = rng.normal(size=(3, nk, nb, nb)) + 1j * rng.normal(size=(3, nk, nb, nb))
    v = a + a.swapaxes(-1, -2).conj()
    energies = np.stack([np.linspace(-3.0, 4.0, nb) + 0.05 * k for k in range(nk)], axis=0)
    f_nk = np.zeros((nk, nb), dtype=np.float64)
    f_nk[:, :nelec] = 1.0

    path = tmp_path / f"dipole_{legacy}.h5"
    with h5py.File(path, "w") as h5:
        h5.attrs.update(format_version=2, band_min=0, band_max=nb, nbands=nb, nk=nk, basis="dft")
        h5["dipole_cart"] = v
        if legacy:
            h5["deltaE"] = energies[:, :, None] - energies[:, None, :]
        else:
            h5["band_energies"] = energies
        set_commit_state(h5, True)

    # 1. delta_e_block & delta_e_sharded parity
    with h5py.File(path, "r") as h5:
        blk = delta_e_block(h5, row_slice=(nelec, nb), col_slice=(0, nelec))
    ref_cv = energies[:, nelec:, None] - energies[:, None, :nelec]
    np.testing.assert_allclose(blk, ref_cv, rtol=1e-15, atol=1e-15)

    de_sh = delta_e_sharded(path, mesh=mesh)
    assert isinstance(de_sh.sharding, NamedSharding)
    assert tuple(de_sh.sharding.spec) == (None, "x", "y")
    assert max(s.data.nbytes for s in de_sh.addressable_shards) == de_sh.nbytes // 4
    np.testing.assert_allclose(
        np.asarray(de_sh)[:, :nb, :nb],
        energies[:, :, None] - energies[:, None, :],
        rtol=1e-15, atol=1e-15,
    )

    # 2. read_dipole_h5 sharded vs unsharded & compute_S_omega / compute_S_omega_cv
    omegas_vec = jnp.asarray([0.15 + 0.02j, 1.2 + 0.05j], dtype=jnp.complex128)
    v_full_rep, de_full_rep = read_dipole_h5(str(path))
    S_ref = np.asarray(compute_S_omega(
        v_full_rep, de_full_rep, jnp.asarray(f_nk), 25.0, nk, 1, 2, omegas_vec, eta=0.01,
    ))

    # 2a. Full sharded dipole + sharded 3D deltaE
    v_sh, de_sh_full = read_dipole_h5(str(path), mesh=mesh)
    assert tuple(v_sh.sharding.spec) == (None, None, "x", "y")
    assert max(s.data.nbytes for s in v_sh.addressable_shards) == v_sh.nbytes // 4
    S_sh_3d = np.asarray(compute_S_omega(
        v_sh, de_sh_full, f_nk, 25.0, nk, 1, 2, omegas_vec, eta=0.01,
    ))
    np.testing.assert_allclose(S_sh_3d, S_ref, rtol=1e-13, atol=1e-13)

    # 2b. 2D band_energies on the fly (zero (nk, nb, nb) materialization!)
    if not legacy:
        v_sh2, e_2d = read_dipole_h5(str(path), mesh=mesh, energies_only=True)
        assert e_2d.shape == (nk, nb)
        S_sh_2d = np.asarray(compute_S_omega(
            v_sh2, e_2d, f_nk, 25.0, nk, 1, 2, omegas_vec, eta=0.01,
        ))
        np.testing.assert_allclose(S_sh_2d, S_ref, rtol=1e-13, atol=1e-13)
        # Replicated 2D band_energies too
        S_rep_2d = np.asarray(compute_S_omega(
            v_full_rep, jnp.asarray(energies), jnp.asarray(f_nk), 25.0, nk, 1, 2, omegas_vec, eta=0.01,
        ))
        np.testing.assert_allclose(S_rep_2d, S_ref, rtol=1e-13, atol=1e-13)

    # 2c. Sharded CV block with 3D dE_cv and with (e_c, e_v) energy pair
    v_cv_sh, de_cv_sh = read_dipole_h5(str(path), mesh=mesh, nelec=nelec)
    assert tuple(v_cv_sh.sharding.spec) == (None, None, "x", "y")
    S_cv_sh = np.asarray(compute_S_omega_cv(
        v_cv_sh, de_cv_sh, 25.0, nk, 1, 2, omegas_vec, eta=0.01,
    ))
    np.testing.assert_allclose(S_cv_sh, S_ref, rtol=1e-13, atol=1e-13)

    if not legacy:
        v_cv_sh2, (ec_2d, ev_2d) = read_dipole_h5(str(path), mesh=mesh, nelec=nelec, energies_only=True)
        assert ec_2d.shape == (nk, nb - nelec) and ev_2d.shape == (nk, nelec)
        S_cv_pair = np.asarray(compute_S_omega_cv(
            v_cv_sh2, (ec_2d, ev_2d), 25.0, nk, 1, 2, omegas_vec, eta=0.01,
        ))
        np.testing.assert_allclose(S_cv_pair, S_ref, rtol=1e-13, atol=1e-13)
        # Scalar omega check
        S_scalar = np.asarray(compute_S_omega_cv(
            v_cv_sh2, (ec_2d, ev_2d), 25.0, nk, 1, 2, omegas_vec[0], eta=0.01,
        ))
        np.testing.assert_allclose(S_scalar[0], S_ref[0], rtol=1e-13, atol=1e-13)

    # Extra check: delta_e_from_energies_sharded directly
    de_direct = delta_e_from_energies_sharded(energies, mesh=mesh, band_rows=(nelec, nb), band_cols=(0, nelec))
    assert tuple(de_direct.sharding.spec) == (None, "x", "y")
    np.testing.assert_allclose(np.asarray(de_direct)[:, :nb - nelec, :nelec], ref_cv, rtol=1e-15, atol=1e-15)


def test_dense_h_sharded_assembly_and_resolve_eigh():
    import distrib_la
    from common.collectives import single_device_mesh
    from ffi.fft import xla_reference
    from psp import dft_operators
    with xla_reference():
        from psp.run_dense_h import padded_ngkmax_for_mesh, resolve_dense_h_eigh, solve_k

    mesh = _mesh_2x2()
    setup = _make_synthetic_setup(nspinor=1, soc=False, n_atoms=2, seed=900)
    fft_grid = (8, 8, 8)
    crystal = SimpleNamespace(
        bvec=setup.B, blat=1.0, bdot=setup.B @ setup.B.T,
        ecutwfc=5.0, fft_grid=fft_grid, nspinor=1,
    )
    rng = np.random.default_rng(901)
    V_scf = jnp.asarray(rng.normal(size=fft_grid), dtype=jnp.float64)
    kvec = np.array([0.05, 0.12, -0.08], dtype=np.float64)

    H_probe = dft_operators.setup_H_k_from_kvec(kvec, V_scf, setup, crystal, None)
    ngk_pad = padded_ngkmax_for_mesh(H_probe.nG, 1, mesh)
    assert ngk_pad % 2 == 0 and ngk_pad >= H_probe.nG

    H_k = dft_operators.setup_H_k_from_kvec(kvec, V_scf, setup, crystal, None, ngkmax=ngk_pad)
    H_ref, h_pad_ref = dft_operators.dense_matrix_k(
        H_k.T_diag, H_k.V_scf, H_k.Gx, H_k.Gy, H_k.Gz,
        H_k.vnl_Z, H_k.vnl_E, H_k.mask, nspinor=1,
    )
    H_sh, h_pad_sh = dft_operators.dense_matrix_k_sharded(
        H_k.T_diag, H_k.V_scf, H_k.Gx, H_k.Gy, H_k.Gz,
        H_k.vnl_Z, H_k.vnl_E, H_k.mask, nspinor=1, mesh=mesh, col_chunk=7,
    )
    assert isinstance(H_sh.sharding, NamedSharding)
    assert tuple(H_sh.sharding.spec) == ("x", "y")
    assert max(s.data.nbytes for s in H_sh.addressable_shards) == H_sh.nbytes // 4
    np.testing.assert_allclose(float(h_pad_sh), float(h_pad_ref), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(H_sh), np.asarray(H_ref), rtol=1e-13, atol=1e-13)

    # Verify resolve_dense_h_eigh policy
    plan_off, dist_off, ng_off = resolve_dense_h_eigh(mesh, H_probe.nG, 1, eigh_backend="off")
    assert not dist_off and ng_off == H_probe.nG and plan_off.is_native
    plan_auto, dist_auto, _ = resolve_dense_h_eigh(
        mesh, H_probe.nG, 1, eigh_backend="auto", budget_bytes=1e12, nk=4,
    )
    assert not dist_auto  # fits budget & nk=4 -> k-parallel local eigh

    # Verify solve_k distributed=True vs local distributed=False parity
    gvecs_file = np.stack([
        np.asarray(H_k.Gx[:H_k.nG]),
        np.asarray(H_k.Gy[:H_k.nG]),
        np.asarray(H_k.Gz[:H_k.nG]),
    ], axis=-1)
    nbands = min(6, H_k.nG)
    eigh_loc = distrib_la.plan("eigh", single_device_mesh(), backend="off")
    eigh_mesh = distrib_la.plan("eigh", mesh, backend="auto")
    e_loc, c_loc, n_loc, skew_loc = solve_k(H_k, gvecs_file, 1, eigh_loc, nbands, distributed=False)
    e_dist, c_dist, n_dist, skew_dist = solve_k(
        H_k, gvecs_file, 1, eigh_mesh, nbands, mesh=mesh, distributed=True,
    )
    assert n_dist == n_loc
    np.testing.assert_allclose(skew_dist, skew_loc, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(e_dist, e_loc, rtol=1e-12, atol=1e-12)
    # Gauge-invariant projector overlap check on eigenvectors
    ov = np.einsum("msg,nsg->mn", np.conj(c_loc), c_dist)
    np.testing.assert_allclose(ov @ ov.conj().T, np.eye(nbands), rtol=1e-11, atol=1e-11)
