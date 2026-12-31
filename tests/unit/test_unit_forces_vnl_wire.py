"""Unit parity and wiring tests for ``VNLStreamingPack`` in ``MeanField`` and ``Cell``.

Verifies:
1. ``MeanField.hamiltonian`` & ``MeanField.force`` streamed parity (``< 1e-13``) against dense ``Z``
   references across scalar Gamma, non-Gamma multi-k (with Gaunt off-diagonal coupling), and
   ``nspinor=2`` SOC (with magnetic 2x2 ``V_scf``).
2. ``MeanField`` lifecycle: no ``_z_host`` / ``_z`` / ``z`` attributes, ``grid_max`` sized from
   ``spheres.g`` across all ``k``, ``rest()`` no-op, and alias-safe ``release()``.
3. ``Cell.velocity(rows)`` & single-axis ``Cell.velocity(rows, axis=a)`` parity (``< 1e-13``)
   against dense ``Z_dZ`` across scalar Gamma, multi-k, and spinor SOC, and ``not hasattr(Cell, "_tables")``.
4. ``Cell.__init__`` + ``Cell.follow`` full parity (``< 1e-13``) against dense ``Z_dZ`` reference across:
   - SVD-compressed path (``0 < n_keep < int(0.75 * 3 * n_nu)``)
   - SVD-bypassed direct path (``n_keep >= int(0.75 * 3 * n_nu)``)
   - ``real_follow=True`` with 2-for-1 real ``waves(x)`` on BOTH on-grid AND off-grid centroids
     (including odd per-rank band counts)
   - ``real_follow=False`` (complex potentials, non-Gamma multi-k, and ``nspinor=2`` SOC)
5. Direct ``< 1e-14`` parity of ``head._from_points_real_gamma_program`` vs ``planewaves.from_points``
   for on-grid and off-grid centroids with even and odd local band counts and ``live=False`` G-padding.
"""
from __future__ import annotations

import os
from dataclasses import replace
from types import SimpleNamespace as NS

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding

jax.config.update("jax_enable_x64", True)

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


def _dense_vnl_grad_ref(left, right, z_left, z_right, momentum, coupling, atom, n_atoms: int) -> np.ndarray:
    """Host-gathered dense projector-gradient reference via ``_vnl_grad_dense_chunk``."""
    ns = vnl_ops.coupling_nspinor(coupling)
    left_np, right_np = np.asarray(left), np.asarray(right)
    zl_np, zr_np, mom_np = np.asarray(z_left), np.asarray(z_right), np.asarray(momentum)
    coup_local = jax.tree_util.tree_map(lambda a: jnp.asarray(np.asarray(a)), coupling)
    atom_local = jnp.asarray(np.asarray(atom), dtype=jnp.int32)
    total = np.zeros((int(n_atoms), 3), dtype=np.float64)
    for ik in range(int(left_np.shape[0])):
        n_g = int(mom_np.shape[1])
        pL = jnp.asarray(left_np[ik]).reshape(-1, ns, n_g)
        pR = jnp.asarray(right_np[ik]).reshape(-1, ns, n_g)
        per_row = vnl_ops._vnl_grad_dense_chunk(
            pL, pR, jnp.asarray(zl_np[ik]), jnp.asarray(zr_np[ik]), jnp.asarray(mom_np[ik]), coup_local)
        total += np.asarray(jax.ops.segment_sum(per_row, atom_local, int(n_atoms)))
    return total


def _make_vnl_setup(
    *,
    variant: str = "scalar_diag",
    n_atoms_a: int = 2,
    n_atoms_b: int = 2,
    derivatives: bool = True,
    seed: int = 7101,
) -> vnl_ops.VNLSetup:
    """Build a realistic 2-species ``VNLSetup`` (species A: l=0,1,2; species B: l=0,1)."""
    rng = np.random.default_rng(seed)
    nspinor = 2 if variant == "soc_full" else 1
    soc = variant == "soc_full"
    q_max, n_q = 12.0, 1201
    dq = q_max / (n_q - 1)
    q = np.linspace(0.0, q_max, n_q)
    B = np.array(
        [[0.82, 0.06, -0.02],
         [0.04, 0.91, 0.03],
         [-0.02, 0.05, 1.05]],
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
            d = rng.uniform(-1.2, 1.2, (R,))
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
        Gp_table=jnp.asarray(np.vstack(Gpr), dtype=jnp.float64) if derivatives else None,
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


def _make_spheres(
    rng: np.random.Generator,
    *,
    gamma_only: bool,
    n_k: int = 1,
    grid: tuple[int, int, int] = (6, 6, 6),
    spins: int = 1,
    n_pad: int = 3,
) -> pw.Spheres:
    """Build ``Spheres`` with inversion-symmetric live cube ``{-1,0,1}^3`` plus ``n_pad`` padded slots."""
    cube = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=np.int64)
    n_live_base = len(cube)                                         # 27
    n_g = n_live_base + n_pad
    if gamma_only:
        assert n_k == 1
        k_crys = np.zeros((1, 3), dtype=np.float64)
        kgrid = (1, 1, 1)
        place = np.array([0], dtype=np.int64)
    else:
        kgrid = (n_k, 1, 1)
        k_crys = np.stack([np.arange(n_k, dtype=np.float64) / n_k, np.zeros(n_k), np.zeros(n_k)], axis=1)
        place = np.arange(n_k, dtype=np.int64)
    g = np.zeros((n_k, n_g, 3), dtype=np.int64)
    live = np.zeros((n_k, n_g), dtype=bool)
    for ik in range(n_k):
        # Vary live count across k when multi-k to test per-k padding masks.
        live_k = n_live_base if gamma_only else max(15, n_live_base - 2 * ik)
        g[ik, :live_k] = cube[:live_k]
        live[ik, :live_k] = True
    partner = pw.partners(k_crys, g, live, grid) if (gamma_only and spins == 1) else None
    return pw.Spheres(grid, kgrid, k_crys, place, g, live, partner, spins=spins)


def _make_orthonormal_bands(
    rng: np.random.Generator,
    spheres: pw.Spheres,
    n_b: int,
    *,
    real_gamma: bool = False,
) -> np.ndarray:
    """Build orthonormal band rows ``(n_k, n_b, spins * n_g)`` zeroed on padded G slots."""
    n_k, n_g = spheres.g.shape[:2]
    spins = spheres.spins
    out = np.zeros((n_k, n_b, spins * n_g), dtype=np.complex128)
    for ik in range(n_k):
        live_idx = np.flatnonzero(spheres.live[ik])
        if real_gamma:
            assert spheres.partner is not None and spins == 1
            raw = _cgrand(rng, n_b, n_g) * spheres.live[ik][None, :]
            part = spheres.partner[ik]
            sym = 0.5 * (raw + np.conj(raw[:, part]))
            q, _ = np.linalg.qr(sym.T)
            c = q.T
            for b in range(n_b):
                c[b] = 0.5 * (c[b] + np.conj(c[b, part])) * spheres.live[ik]
                for prev in range(b):
                    c[b] -= np.vdot(c[prev], c[b]) * c[prev]
                c[b] /= np.linalg.norm(c[b])
            out[ik] = c
        else:
            n_dof = spins * len(live_idx)
            q, _ = np.linalg.qr(_cgrand(rng, n_dof, n_b))
            c_live = q.T.reshape(n_b, spins, len(live_idx))
            c_full = np.zeros((n_b, spins, n_g), dtype=np.complex128)
            c_full[:, :, live_idx] = c_live
            out[ik] = c_full.reshape(n_b, spins * n_g)
    return out


def _construct_real_meanfield(
    monkeypatch,
    mesh: Mesh,
    setup: vnl_ops.VNLSetup,
    spheres: pw.Spheres,
    v_scf: np.ndarray,
    occ_orb: pw.Orbitals,
    *,
    derivatives: bool = True,
) -> meanfield.MeanField:
    """Instantiate a real ``MeanField`` via ``MeanField.__init__`` using an in-memory ``VNLSetup``."""
    import file_io.qe_save_reader as qe_sr
    import psp.ionic_gspace as ig
    import psp.pseudos as psp_pseudos
    import psp.species as psp_species
    from gw.gw_config import HeadCorrection

    b_cart = np.asarray(setup.B, dtype=np.float64)
    bdot = b_cart @ b_cart.T
    n_k = len(spheres.k_crys)
    atom_types = np.asarray(setup.atom_z, dtype=int)
    # Shuffle atom order vs setup.atom_z to exercise species scatter in MeanField.force.
    atom_types_wfn = atom_types[::-1].copy()
    wfn = NS(
        blat=1.0,
        bvec=b_cart,
        bdot=bdot,
        ecutwfc=10.0,
        cell_volume=float(setup.cell_volume),
        atom_types=atom_types_wfn,
        ntran=1,
        nspinor=spheres.spins,
        nspin=1,
        occupation_state_capacity=2.0 / spheres.spins,
    )
    config = NS(input_dir=".", forces=NS(energy_pseudos=""), head=NS(correction=HeadCorrection.FULL if derivatives else HeadCorrection.NONE))
    crystal = NS(
        grid=spheres.grid,
        blocks=NS(k_chunk_size=lambda: 1, release_device_cache=lambda: None),
        hamiltonian=NS(v_scf=pw.everywhere(v_scf, mesh)),
    )
    prep = NS(
        wfn=wfn,
        config=config,
        crystal=crystal,
        mesh=mesh,
        meta=NS(sys_dim=3),
        levels=NS(scf_occupation=np.ones((n_k, occ_orb.count)), top_ry=0.0),
        g_s=2.0 / spheres.spins,
        sym=NS(nk_tot=n_k),
        receipt={},
    )
    stored = NS(spheres=spheres, occupied=occ_orb)

    monkeypatch.setattr(psp_pseudos, "load_pseudopotentials_agreed", lambda *a, **kw: ({}, None))
    monkeypatch.setattr(psp_species, "extract_species", lambda _p: [])
    monkeypatch.setattr(qe_sr, "dft_sys_dim", lambda *a, **kw: 3)
    monkeypatch.setattr(vnl_ops, "build_vnl_setup", lambda *a, **kw: setup)
    monkeypatch.setattr(
        meanfield,
        "_compute_density_via_qsgw",
        lambda *a, **kw: pw.everywhere(np.full(spheres.grid, 0.05, dtype=np.float64), mesh),
    )
    monkeypatch.setattr(
        ig,
        "build_ionic_and_core",
        lambda *a, **kw: (np.zeros(spheres.grid), None, None),
    )
    return meanfield.MeanField(prep, stored)


# ===========================================================================
# (a) & (c) MeanField: hamiltonian, force, no _z_host, lifecycle
# ===========================================================================


@pytest.mark.parametrize(
    "case_name,variant,gamma_only,n_k,spins",
    [
        ("scalar_gamma", "scalar_diag", True, 1, 1),
        ("non_gamma_multi_k", "scalar_gaunt", False, 3, 1),
        ("spinor_soc", "soc_full", False, 2, 2),
    ],
)
def test_meanfield_hamiltonian_and_force_streamed_parity(
    cpu_mesh_2x2, monkeypatch, case_name, variant, gamma_only, n_k, spins,
):
    """``MeanField.hamiltonian`` & ``MeanField.force`` match dense ``Z`` to ``< 1e-13``."""
    rng, mesh = np.random.default_rng(8100 + n_k * 10 + spins), cpu_mesh_2x2
    grid = (6, 6, 6)
    setup = _make_vnl_setup(variant=variant, derivatives=True, seed=8200 + n_k + spins)
    spheres = _make_spheres(rng, gamma_only=gamma_only, n_k=n_k, grid=grid, spins=spins, n_pad=3)
    n_occ, n_test = 4, 8
    c_all = _make_orthonormal_bands(rng, spheres, n_test, real_gamma=(gamma_only and spins == 1))
    e_occ = np.linspace(-1.2, -0.3, n_occ)[None, :].repeat(n_k, axis=0)
    occ_rows = _rows(c_all[:, :n_occ], mesh)
    test_rows = _rows(c_all, mesh)
    occ_orb = pw.Orbitals(occ_rows, None, e_occ, 0, n_occ, real_gamma=(gamma_only and spins == 1))

    if spins == 2:
        v_s = rng.normal(scale=0.3, size=grid)
        bx, by, bz = (rng.normal(scale=0.1, size=grid) for _ in range(3))
        v_scf = np.stack([
            np.stack([v_s + bz, bx - 1j * by]),
            np.stack([bx + 1j * by, v_s - bz]),
        ]).astype(np.complex128)
    else:
        v_scf = rng.normal(scale=0.3, size=grid).astype(np.float64)

    mf = _construct_real_meanfield(monkeypatch, mesh, setup, spheres, v_scf, occ_orb)

    # Structural assertions (c): no legacy host _z_host / _z / z, compact vnl_pack with host-verified use_eigts.
    assert not hasattr(mf, "_z_host")
    assert not hasattr(mf, "_z")
    assert not hasattr(meanfield.MeanField, "z")
    assert not hasattr(head.Cell, "_tables")
    assert isinstance(mf.vnl_pack, vnl_ops.VNLStreamingPack)
    assert mf.vnl_pack.use_eigts is True
    assert mf._z_dense_cache is None
    expected_gmax = tuple(int(m) for m in np.max(np.abs(spheres.g), axis=(0, 1)))
    assert mf.vnl_pack.eigts_half == expected_gmax

    # rest() drops transient dense Z while keeping vnl_pack resident.
    mf.rest()
    assert mf.vnl_pack is not None
    assert mf._z_dense_cache is None

    # Dense Z reference for hamiltonian.
    z_dense = np.stack([
        np.asarray(vnl_ops.build_vnl_kdata_traced(
            jnp.asarray(k_c), jnp.asarray(g_k, jnp.int32), setup).Z * lv)
        for g_k, k_c, lv in zip(spheres.g, spheres.k_crys, spheres.live)
    ])
    coupling = vnl_ops.preferred_coupling(setup)
    kin_np = np.asarray(mf.kinetic)
    h_ref = np.stack([
        np.asarray(dft_operators.apply_H_k_batched(
            jnp.asarray(c_all[ik].reshape(n_test, spins, spheres.g.shape[1])),
            jnp.asarray(kin_np[ik]),
            jnp.asarray(v_scf),
            *jnp.asarray(spheres.g[ik].T, jnp.int32),
            jnp.asarray(z_dense[ik]),
            coupling,
            jnp.asarray(spheres.live[ik]),
            sphere_tx=mf.plan,
        )).reshape(n_test, -1)
        for ik in range(n_k)
    ])
    h_got = np.asarray(mf.hamiltonian(test_rows))
    assert mf._z_dense_cache is not None
    assert np.max(np.abs(h_ref)) > 0.1
    np.testing.assert_allclose(h_got, h_ref, atol=1e-13, rtol=1e-13)
    # rest() frees transient device-only dense Z immediately while keeping vnl_pack resident.
    z_prev = mf._z_dense_cache
    mf.rest()
    assert mf._z_dense_cache is None and z_prev.is_deleted() and mf.vnl_pack is not None
    # Forced streaming fallback matches dense Z cache to < 1e-13.
    mf._dense_z_cap_bytes = 0
    h_streamed = np.asarray(mf.hamiltonian(test_rows))
    assert mf._z_dense_cache is None
    np.testing.assert_allclose(h_streamed, h_ref, atol=1e-13, rtol=1e-13)
    mf._dense_z_cap_bytes = None
    # Padded G columns must be strictly zero.
    for ik in range(n_k):
        pad_cols = ~spheres.live[ik]
        assert np.max(np.abs(h_got[ik].reshape(n_test, spins, -1)[:, :, pad_cols])) == 0.0

    # Dense Z reference for MeanField.force (nonlocal projector gradient + species scatter).
    import psp.ionic_gspace as ig
    chi_np = _cgrand(rng, n_k, n_test, spins * spheres.g.shape[1])
    z_resp_np = _cgrand(rng, n_k, n_occ, spins * spheres.g.shape[1])
    for ik in range(n_k):
        live_tile = np.tile(spheres.live[ik], spins)
        chi_np[ik] *= live_tile[None, :]
        z_resp_np[ik] *= live_tile[None, :]
    chi_rows = _rows(chi_np, mesh)
    z_resp_rows = _rows(z_resp_np, mesh)
    test_orb = pw.Orbitals(test_rows, None, np.zeros((n_k, n_test)), 0, n_test)
    slope = meanfield.Slope(pairs=[(test_orb, chi_rows)])

    monkeypatch.setattr(ig, "ionic_gradient", lambda *a, **kw: np.zeros((len(setup.atom_z), 3)))
    monkeypatch.setattr(mf, "relax", lambda *a, **kw: z_resp_rows)
    monkeypatch.setattr(mf, "density", lambda *a, **kw: np.zeros(int(np.prod(grid))))
    monkeypatch.setattr(mf, "kernel", lambda *a, **kw: (np.zeros(grid), np.zeros(grid)))

    got_force = mf.force(slope, symmetrize=False)

    # Compute dense reference via _vnl_grad_dense_chunk + identical species scatter.
    n_atoms = int(setup.atom_tau.shape[0])
    z_dev = pw.everywhere(z_dense, mesh)
    mom_dev = pw.everywhere((spheres.g + spheres.k_crys[:, None]) @ np.asarray(setup.B), mesh)
    coup_dev = jax.tree.map(lambda a: pw.everywhere(a, mesh), coupling)
    atom_dev = pw.everywhere(np.asarray(setup.row_atom_idx), mesh)
    nl_ref = (
        _dense_vnl_grad_ref(test_rows, chi_rows, z_dev, z_dev, mom_dev, coup_dev, atom_dev, n_atoms)
        + _dense_vnl_grad_ref(occ_rows, z_resp_rows, z_dev, z_dev, mom_dev, coup_dev, atom_dev, n_atoms)
    )
    ref_force = np.zeros((n_atoms, 3), dtype=np.float64)
    kinds, types = np.asarray(setup.atom_z), np.asarray(mf.prep.wfn.atom_types, int)
    for kind in np.unique(kinds):
        ref_force[types == kind] += nl_ref[kinds == kind]

    assert np.max(np.abs(ref_force)) > 1e-4
    np.testing.assert_allclose(got_force, ref_force, atol=1e-13, rtol=1e-13)

    # release() clears vnl_pack without deleting setup's own arrays.
    mf.release()
    assert mf.vnl_pack is None
    assert not setup.G_table.is_deleted()


# ===========================================================================
# (b1) Cell.velocity (axis=None and axis=0,1,2) vs dense Z_dZ reference
# ===========================================================================


@pytest.mark.parametrize(
    "variant,gamma_only,n_k,spins",
    [
        ("scalar_diag", True, 1, 1),
        ("scalar_gaunt", False, 2, 1),
        ("soc_full", False, 2, 2),
    ],
)
def test_cell_velocity_all_and_single_axis_vs_dense_z_dz(cpu_mesh_2x2, variant, gamma_only, n_k, spins):
    """``Cell.velocity(rows)`` and ``Cell.velocity(rows, axis=a)`` match dense ``Z_dZ`` to ``< 1e-13``."""
    rng, mesh = np.random.default_rng(8300 + n_k * 10 + spins), cpu_mesh_2x2
    setup = _make_vnl_setup(variant=variant, derivatives=True, seed=8350 + n_k + spins)
    spheres = _make_spheres(rng, gamma_only=gamma_only, n_k=n_k, grid=(6, 6, 6), spins=spins, n_pad=3)
    n_b = 8
    c_np = _make_orthonormal_bands(rng, spheres, n_b, real_gamma=False)
    rows = _rows(c_np, mesh)

    grid_max = tuple(int(m) for m in np.max(np.abs(spheres.g), axis=(0, 1)))
    pack = vnl_ops.build_vnl_streaming_pack(setup, mesh=mesh, grid_max=grid_max)

    cell = object.__new__(head.Cell)
    cell.prep = NS(mesh=mesh)
    cell._k_crys = pw.everywhere(spheres.k_crys, mesh)
    cell.field = NS(
        g=pw.everywhere(spheres.g.astype(np.int32), mesh),
        live=pw.everywhere(spheres.live, mesh),
        vnl_pack=pack,
    )

    # Dense Z_dZ reference.
    coupling = vnl_ops.preferred_coupling(setup)
    B_dev = jnp.asarray(setup.B, dtype=jnp.float64)
    vel_ref = []
    for ik in range(n_k):
        kd = vnl_ops.build_vnl_kdata_traced(
            jnp.asarray(spheres.k_crys[ik]), jnp.asarray(spheres.g[ik], jnp.int32), setup, compute_dZ=True,
        )
        z_dz = kd.Z_dZ * jnp.asarray(spheres.live[ik])
        psi = jnp.asarray(c_np[ik].reshape(n_b, spins, spheres.g.shape[1]))
        v_k = (
            dft_operators.apply_kinetic_velocity_to_ket(
                psi, jnp.asarray(spheres.g[ik], jnp.int32), jnp.asarray(spheres.k_crys[ik]), B_dev
            )
            + vnl_ops.apply_vnl_velocity_to_ket(psi, z_dz[0], z_dz[1:], coupling)
        ) * jnp.asarray(spheres.live[ik])
        vel_ref.append(np.asarray(v_k).reshape(3, n_b, -1))
    vel_ref = np.stack(vel_ref, axis=1)                             # (3, n_k, n_b, spins * n_g)

    got_all = cell.velocity(rows)
    assert isinstance(got_all, tuple) and len(got_all) == 3
    for a in range(3):
        got_a = cell.velocity(rows, axis=a)
        np.testing.assert_allclose(np.asarray(got_all[a]), vel_ref[a], atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(np.asarray(got_a), vel_ref[a], atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(np.asarray(got_a), np.asarray(got_all[a]), atol=1e-14, rtol=1e-14)
    assert np.max(np.abs(vel_ref)) > 1.0


# ===========================================================================
# (b2) Direct 2-for-1 real Gamma from_points parity (on-grid & off-grid)
# ===========================================================================


@pytest.mark.parametrize("off_grid", [False, True])
@pytest.mark.parametrize("n_b", [4, 8, 12, 16])  # b_loc = 1, 2, 3, 4 on 2x2 mesh (odd & even!)
def test_from_points_real_gamma_2for1_parity(cpu_mesh_2x2, off_grid, n_b):
    """``_from_points_real_gamma_program`` matches complex ``from_points`` to ``< 1e-14``."""
    rng, mesh = np.random.default_rng(8400 + n_b + int(off_grid) * 100), cpu_mesh_2x2
    grid = (6, 6, 6)
    spheres = _make_spheres(rng, gamma_only=True, n_k=1, grid=grid, spins=1, n_pad=3)
    if off_grid:
        lattice = (12, 12, 12)
        pts = np.array([
            [1, 3, 5], [7, 2, 9], [11, 5, 1], [3, 11, 7],
            [5, 7, 3], [9, 1, 11], [2, 5, 8], [10, 9, 4],
        ], dtype=np.int32)
    else:
        lattice = grid
        pts = np.array([
            [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
            [2, 1, 0], [1, 2, 0], [0, 2, 1], [3, 1, 2],
        ], dtype=np.int32)
    n_mu = len(pts)
    vals_real = rng.standard_normal((1, n_b, n_mu)).astype(np.float64)
    rows_real = _rows(vals_real, mesh)
    rows_cplx = _rows(vals_real.astype(np.complex128), mesh)

    ref = np.asarray(pw.from_points(rows_cplx, spheres, pts, lattice, mesh))

    got = np.asarray(pw.from_points(rows_real, spheres, pts, lattice, mesh, real_gamma=True))

    assert np.max(np.abs(ref)) > 0.1
    np.testing.assert_allclose(got, ref, atol=1e-14, rtol=1e-14)
    # Padded G slots must be identically zero.
    assert np.max(np.abs(got[:, :, ~spheres.live[0]])) == 0.0


# ===========================================================================
# (b3) Full Cell.__init__ + Cell.follow parity vs dense Z_dZ reference
# ===========================================================================


def test_real_functions_at_gamma_in_hamiltonian_density_and_potential(cpu_mesh_2x2, monkeypatch):
    """``H`` on the real rows of real functions, their density with the occupied ones and ``v psi_n`` are those of the
    complex coefficients.  Where the projectors of all atoms do not fit on a rank, ``H`` takes the complex way."""
    from lxkit import memory
    rng, mesh, grid = np.random.default_rng(8300), cpu_mesh_2x2, (6, 6, 6)
    spheres = _make_spheres(rng, gamma_only=True, n_k=1, grid=grid, spins=1, n_pad=3)
    c = _make_orthonormal_bands(rng, spheres, 8, real_gamma=True)
    rows, chi = _rows(c, mesh), _rows(c[:, 4:], mesh)
    occupied = pw.Orbitals(_rows(c[:, :4], mesh), None, np.linspace(-1.2, -0.3, 4)[None], 0, 4, real_gamma=True)
    mf = _construct_real_meanfield(monkeypatch, mesh, _make_vnl_setup(variant="scalar_diag", derivatives=True, seed=8301),
                                   spheres, rng.normal(scale=0.3, size=grid), occupied)
    want = np.asarray(mf.hamiltonian(rows))
    assert np.abs(want).max() > 0.1
    for room in (1 << 34, 0):
        monkeypatch.setattr(memory, "room_or_none", lambda *_a, room=room, **_kw: room)
        mf._projectors = None
        mf._real_proj_checked = False
        assert (mf.real_projectors() is None) == (room == 0)
        got = mf.hamiltonian(mf.real(rows))
        assert got.dtype == jnp.float64
        np.testing.assert_allclose(np.asarray(mf.as_complex(got)), want, atol=1e-12)
    want = mf.density(occupied, chi)
    assert np.abs(want).max() > 1e-3
    np.testing.assert_allclose(mf.density(occupied, mf.real(chi)), want, atol=1e-13)
    v = rng.normal(size=int(np.prod(grid)))
    got = meanfield._real_programs(mesh, mf.plan)[1](mf.psi, mf.put(v), mf.index, mf._partner)
    np.testing.assert_allclose(np.asarray(mf.as_complex(got)), np.asarray(mf.on(v, occupied)), atol=1e-13)


def _dense_cell_reference(work, nu, share, potentials, slopes):
    """Reference Cell forward + backward using dense ``Z_dZ`` and uncompressed complex ``from_points``."""
    from distrib_la import adjoint_face, matmul
    from vcoul import minibz_cell_nodes as cell_nodes

    prep, stored, field = work.prep, work.stored, work.field
    mesh, spheres, wfn = prep.mesh, stored.spheres, prep.wfn
    bands, occupied = stored.bands, stored.occupied
    nu, share = np.asarray(nu, float), np.asarray(share, float)
    n_k, volume = len(prep.energy), float(wfn.cell_volume)
    row = int(np.flatnonzero(prep.qids == 0)[0])
    _, _, _dyads = cell_nodes(
        float(wfn.blat) * np.asarray(wfn.bvec, float), spheres.kgrid, slab=int(prep.meta.sys_dim) == 2, volume=volume,
    )
    setup = field.setup
    coupling = vnl_ops.preferred_coupling(setup)
    B_dev = jnp.asarray(setup.B, dtype=jnp.float64)
    z_dz_all = np.stack([
        np.asarray(vnl_ops.build_vnl_kdata_traced(
            jnp.asarray(k_c), jnp.asarray(g_k, jnp.int32), setup, compute_dZ=True).Z_dZ * lv)
        for g_k, k_c, lv in zip(spheres.g, spheres.k_crys, spheres.live)
    ])
    z_dev = pw.everywhere(z_dz_all, mesh)
    mom_dev = pw.everywhere((spheres.g + spheres.k_crys[:, None]) @ np.asarray(setup.B), mesh)
    coup_dev = jax.tree.map(lambda a: pw.everywhere(a, mesh), coupling)
    atom_dev = pw.everywhere(np.asarray(setup.row_atom_idx), mesh)
    n_atoms = int(setup.atom_tau.shape[0])

    def dense_vel(rows_in):
        arr = np.asarray(rows_in)
        out = []
        for ik in range(n_k):
            psi = jnp.asarray(arr[ik].reshape(arr.shape[1], spheres.spins, spheres.g.shape[1]))
            vk = (
                dft_operators.apply_kinetic_velocity_to_ket(
                    psi, jnp.asarray(spheres.g[ik], jnp.int32), jnp.asarray(spheres.k_crys[ik]), B_dev
                )
                + vnl_ops.apply_vnl_velocity_to_ket(psi, z_dz_all[ik, 0], z_dz_all[ik, 1:], coupling)
            ) * jnp.asarray(spheres.live[ik])
            out.append(np.asarray(vk).reshape(3, arr.shape[1], -1))
        out = np.stack(out, axis=1)                                 # (3, n_k, n_b, spins * n_g)
        return tuple(_rows(out[a], mesh) for a in range(3))

    def prod(a, b, **kw):
        return matmul(a, b, mesh=mesh, batched_route="auto", **kw)

    def outside(x):
        return pw.project_out_rows(x, bands.rows, mesh)

    energy_dev = pw.everywhere(bands.energy, mesh)
    occ_energy_dev = pw.everywhere(occupied.energy, mesh)
    empty_mask_dev = pw.everywhere(np.asarray(bands.live & (bands.band_indices >= prep.n_occ), dtype=bool), mesh)
    occ_mask_dev = pw.everywhere(np.asarray(occupied.live & (occupied.band_indices < prep.n_occ), dtype=bool), mesh)
    moved = dense_vel(occupied.rows)
    v_full = tuple(pw.overlaps(bands.rows, x, mesh) for x in moved)
    far = tuple(outside(x) for x in moved)
    raised = tuple(field.shifted(x, occupied) for x in far)
    shape_m = np.array([[pw.row_products(a, b, mesh) for b in far] for a in far])
    norm = np.maximum(np.einsum("aaki->ki", shape_m), 1.0e-30)
    mean = sum(pw.row_products(a, b, mesh) for a, b in zip(far, raised)) / norm
    mean = np.where(mean > 0.0, mean, 1.0)
    far_pts = tuple(pw.at_points(x, spheres, prep.meta, mesh) for x in far)

    direct = np.zeros((len(nu), 3, 3))
    wing = np.zeros((len(nu), prep.n_mu, 3), complex)
    scale = 2.0 * prep.g_s / n_k
    b_pts = bands.points if jnp.iscomplexobj(bands.points) else bands.points.astype(jnp.complex128)
    o_pts = occupied.points if jnp.iscomplexobj(occupied.points) else occupied.points.astype(jnp.complex128)
    occ_conj = jnp.conj(o_pts)
    at_each = head._point_sum_program(mesh, spheres.spins)
    for i, x in enumerate(nu):
        d_i, f_i = head._forward_masked_program(mesh)(
            v_full, energy_dev, occ_energy_dev, empty_mask_dev, occ_mask_dev, pw.everywhere(x, mesh),
        )
        f_1, f_2 = head._weights(mean, x)[:2]
        f_2_dev = pw.everywhere(f_2[..., None], mesh)
        direct[i] = scale / volume * (np.asarray(pw.here(d_i)).real + np.einsum("abki,ki->ab", shape_m, f_1))
        for a in range(3):
            near = at_each(b_pts, prod(f_i[a], occ_conj))
            far_w = at_each(far_pts[a] * f_2_dev, occ_conj)
            wing[i, :, a] = scale / np.sqrt(volume) * np.asarray(pw.here(near + far_w))

    # Uncompressed complex backward.
    times = head._times_points_program(mesh, spheres.spins)
    root = 1.0 / np.sqrt(volume)
    v_bar, e_bar = [0.0] * 3, 0.0
    at_empty, at_occupied = jnp.zeros_like(b_pts), jnp.zeros_like(o_pts)
    at_far, energy_far, mix_far = [0.0] * 3, np.zeros(mean.shape), np.zeros(shape_m.shape)
    b_pts_conj = jnp.conj(b_pts)
    for i, x in enumerate(nu):
        u = [pw.everywhere(potentials[i][:, b] / root, mesh) for b in range(3)]
        r = tuple(prod(b_pts_conj, times(o_pts, u[b]), transb="T") for b in range(3))
        b_ab = slopes[i] * (2.0 * prep.g_s * prep.q_weight[row] / n_k / volume * share[i])
        v, r_bar, e = head._backward_masked_program(mesh)(
            v_full, r, energy_dev, occ_energy_dev, empty_mask_dev, occ_mask_dev,
            pw.everywhere(x, mesh), pw.everywhere(b_ab, mesh),
        )
        v_bar, e_bar = [a + b for a, b in zip(v_bar, v)], e_bar + e
        for b in range(3):
            at_empty = at_empty + times(prod(jnp.conj(r_bar[b]), o_pts), u[b])
            at_occupied = at_occupied + times(prod(r_bar[b], b_pts, transa="T"), jnp.conj(u[b]))
        f_1, f_2, df_1, df_2 = head._weights(mean, x)
        f_2_dev = pw.everywhere(f_2[..., None], mesh)
        mix_far += b_ab[:, :, None, None] * f_1
        energy_far += np.einsum("ab,abki->ki", b_ab, shape_m) * df_1
        for a in range(3):
            w_u = sum(b_ab[a, b] * u[b] for b in range(3))
            seen = times(o_pts, w_u)
            energy_far -= 2.0 * df_2 * np.asarray(pw.here(head._row_sum_program(mesh)(far_pts[a], seen)))
            at_far[a] = at_far[a] - seen * f_2_dev
            at_occupied = at_occupied - times(far_pts[a], jnp.conj(w_u)) * f_2_dev

    basis = prep.meta.mu_basis

    def waves(x):
        return pw.from_points(head._to_rows_program(mesh)(x), spheres, basis.packed_indices, basis.lattice, mesh)

    opened, of_occupied = waves(at_empty), waves(at_occupied)
    projector, per_norm = 0.0, energy_far / norm
    place = np.arange(bands.rows.shape[1])
    empty = pw.everywhere(((place >= prep.n_occ) & (place < bands.count))[None, :, None] * 1.0, mesh)
    mean_dev = pw.everywhere(mean[..., None], mesh)
    per_norm_dev = pw.everywhere(per_norm[..., None], mesh)
    half_per_norm_dev = pw.everywhere((0.5 * per_norm)[..., None], mesh)
    pairs = []
    for a in range(3):
        opened = opened + pw.combine(v_bar[a], moved[a], mesh, conj=True)
        far_w = waves(at_far[a])
        far_a = sum(far[b] * pw.everywhere(mix_far[a, b][..., None], mesh) for b in range(3))
        far_a = far_a + outside(far_w) + (raised[a] - far[a] * mean_dev) * per_norm_dev
        pairs.append((replace(occupied, rows=far[a]), far[a] * half_per_norm_dev))
        of_occupied = of_occupied - pw.combine(pw.overlaps(occupied.rows, moved[a], mesh), far_a, mesh, conj=True)
        of_occupied = of_occupied - pw.combine(pw.overlaps(occupied.rows, far_w, mesh), far[a], mesh, conj=True)
        opened = opened - pw.combine(v_full[a], far_a, mesh, conj=True) * empty
        opened = opened - pw.combine(pw.overlaps(bands.rows, far_w, mesh), far[a], mesh, conj=True) * empty
        g = far_a + pw.combine(head.collectives.transpose_xy(v_bar[a], mesh), bands.rows, mesh)
        of_occupied = of_occupied + dense_vel(g)[a]
        for left, right in ((1 + a, 0), (0, 1 + a)):
            projector = projector + _dense_vnl_grad_ref(
                occupied.rows, g, z_dev[:, left], z_dev[:, right], mom_dev, coup_dev, atom_dev, n_atoms)
    back_open = opened
    back_final = of_occupied
    opened = opened + pw.combine(head._select_program(
        mesh, (n_k, bands.rows.shape[1], occupied.rows.shape[1]))(), of_occupied, mesh)
    r = pw.overlaps(bands.rows, opened, mesh)
    row_s, col_s = (np.array(pw.here(a)) for a in head._band_slopes_parts_program(mesh)(e_bar))
    own = row_s
    own[:, :energy_far.shape[1]] -= (col_s + energy_far)
    back_mixing = head._energy_diff_program(mesh, "diagonal")(
        r, adjoint_face(r, mesh=mesh), energy_dev, pw.everywhere(own, mesh))
    return NS(
        direct=direct, wing=wing, open=back_open, final=back_final, mixing=back_mixing,
        projector=projector, pairs=pairs,
    )


@pytest.mark.parametrize(
    "case_name,real_gamma,prep_real,off_grid,compressed,variant,n_k,spins,n_b,n_occ",
    [
        # 1. real_follow=True, compressed (n_keep=4 < int(0.75*18)=13), on-grid
        ("real_compressed_ongrid", True, True, False, True, "scalar_diag", 1, 1, 8, 4),
        # 2. real_follow=True, bypassed (n_keep=6 >= int(0.75*6)=4), on-grid
        ("real_bypassed_ongrid", True, True, False, False, "scalar_diag", 1, 1, 8, 4),
        # 3. real_follow=True, compressed, OFF-GRID centroids + ODD local band counts (b_loc=3, 1)!
        ("real_compressed_offgrid_odd", True, True, True, True, "scalar_diag", 1, 1, 12, 4),
        # 4. real_follow=True, bypassed, OFF-GRID centroids
        ("real_bypassed_offgrid", True, True, True, False, "scalar_diag", 1, 1, 12, 4),
        # 5. real_follow=False (complex potentials), compressed, on-grid
        ("cplx_compressed_gamma", False, False, False, True, "scalar_gaunt", 1, 1, 8, 4),
        # 6. real_follow=False (complex potentials), bypassed, non-Gamma multi-k
        ("cplx_bypassed_multik", False, False, False, False, "scalar_gaunt", 2, 1, 8, 4),
        # 7. real_follow=False, compressed, spinor SOC nspinor=2
        ("cplx_compressed_soc", False, False, False, True, "soc_full", 2, 2, 8, 4),
    ],
)
def test_cell_init_and_follow_streamed_vs_dense_z_dz(
    cpu_mesh_2x2, monkeypatch,
    case_name, real_gamma, prep_real, off_grid, compressed, variant, n_k, spins, n_b, n_occ,
):
    """``Cell.__init__`` + ``Cell.follow`` match dense ``Z_dZ`` reference to ``< 1e-13`` across all regimes."""
    rng = np.random.default_rng(8500 + hash(case_name) % 1000)
    mesh = cpu_mesh_2x2
    grid = (6, 6, 6)
    gamma_only = (n_k == 1)
    setup = _make_vnl_setup(variant=variant, derivatives=True, seed=8600 + n_k * 10 + spins)
    spheres = _make_spheres(rng, gamma_only=gamma_only, n_k=n_k, grid=grid, spins=spins, n_pad=3)
    c_bands = _make_orthonormal_bands(rng, spheres, n_b, real_gamma=real_gamma)

    if off_grid:
        lattice = (12, 12, 12)
        pts = np.array([
            [1, 3, 5], [7, 2, 9], [11, 5, 1], [3, 11, 7],
            [5, 7, 3], [9, 1, 11], [2, 5, 8], [10, 9, 4],
            [4, 1, 6], [8, 10, 2], [6, 4, 10], [1, 8, 3],
        ], dtype=np.int32)
    else:
        lattice = grid
        pts = np.array([
            [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1],
            [2, 1, 0], [1, 2, 0], [0, 2, 1], [3, 1, 2],
            [1, 1, 1], [2, 2, 1], [3, 0, 2], [0, 3, 3],
        ], dtype=np.int32)
    n_mu = len(pts)

    energy = np.tile(np.linspace(-1.5, 2.2, n_b), (n_k, 1))
    if n_k > 1:
        energy[1] += 0.07
    meta = NS(sys_dim=3, mu_basis=NS(packed_indices=pts, lattice=lattice, active_mask=np.ones(n_mu)))
    wfn = NS(blat=1.0, bvec=np.asarray(setup.B, float), cell_volume=float(setup.cell_volume))

    grid_max = tuple(int(m) for m in np.max(np.abs(spheres.g), axis=(0, 1)))
    vnl_pack = vnl_ops.build_vnl_streaming_pack(setup, mesh=mesh, grid_max=grid_max)
    g_cart = (spheres.g + spheres.k_crys[:, None]) @ np.asarray(setup.B, float)
    kinetic = 0.5 * np.sum(g_cart**2, axis=-1) + 2.5                # (n_k, n_g)
    kinetic_tile = np.tile(kinetic, (1, spins))[:, None, :]         # (n_k, 1, spins * n_g)

    put = lambda a: pw.everywhere(a, mesh)
    kin_dev = put(kinetic_tile)
    rows_b = _rows(c_bands, mesh)
    rows_o = _rows(c_bands[:, :n_occ], mesh)
    pts_b = pw.at_points(rows_b, spheres, meta, mesh, real_gamma=real_gamma)
    pts_o = pw.at_points(rows_o, spheres, meta, mesh, real_gamma=real_gamma)
    orb_b = pw.Orbitals(rows_b, pts_b, energy, 0, n_b, real_gamma=real_gamma)
    orb_o = pw.Orbitals(rows_o, pts_o, energy[:, :n_occ], 0, n_occ, real_gamma=real_gamma)

    field = NS(
        put=put,
        g=put(spheres.g.astype(np.int32)),
        k_crys=put(spheres.k_crys),
        live=put(spheres.live),
        vnl_pack=vnl_pack,
        setup=setup,
        shifted=lambda x, orb: x * (kin_dev - put(orb.energy[..., None])),
    )
    prep = NS(
        qids=np.array([0]),
        energy=energy,
        n_occ=n_occ,
        n_mu=n_mu,
        g_s=2.0 / spins,
        q_weight=np.array([1.0]),
        real=np.array([prep_real]),
        mesh=mesh,
        wfn=wfn,
        meta=meta,
    )
    work = NS(prep=prep, stored=NS(spheres=spheres, bands=orb_b, occupied=orb_o), field=field)

    if compressed:
        nu = np.array([0.1, 0.3, 0.7, 1.3, 2.2, 3.8])               # 3*6 = 18 cols; rank=4 < int(0.75*18)=13
        share = np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7])
        rank_r = 4
        if real_gamma and prep_real:
            q_r = rng.normal(size=(n_mu, rank_r))
            c_r = rng.normal(size=(rank_r, len(nu), 3))
            potentials = {i: 1j * (q_r @ c_r[:, i, :]) for i in range(len(nu))}
        else:
            q_r = _cgrand(rng, n_mu, rank_r)
            c_r = _cgrand(rng, rank_r, len(nu), 3)
            potentials = {i: q_r @ c_r[:, i, :] for i in range(len(nu))}
    else:
        nu = np.array([0.15, 0.85])                                 # 3*2 = 6 cols; full rank=6 >= int(0.75*6)=4
        share = np.array([0.35, 0.65])
        if real_gamma and prep_real:
            q_full, _ = np.linalg.qr(rng.normal(size=(n_mu, 3 * len(nu))))
            potentials = {i: 1j * q_full[:, 3 * i:3 * (i + 1)] for i in range(len(nu))}
        else:
            q_full, _ = np.linalg.qr(_cgrand(rng, n_mu, 3 * len(nu)))
            potentials = {i: q_full[:, 3 * i:3 * (i + 1)] for i in range(len(nu))}

    slopes = np.array([0.5 * (m + m.T) for m in rng.normal(size=(len(nu), 3, 3))])

    # Spy on SVD basis helper, 2-for-1 real waves, and complex from_points to verify exact execution path!
    svd_combine_calls = [0]
    pair_wave_calls = [0]
    cplx_from_points_calls = [0]
    orig_combine_prog = head._combine_basis_program
    orig_from_points = head.from_points

    def _spy_combine(m):
        fn = orig_combine_prog(m)
        def _wrap(*a, **kw):
            svd_combine_calls[0] += 1
            return fn(*a, **kw)
        return _wrap

    def _spy_from_points(*a, **kw):
        if kw.get("real_gamma", False):
            pair_wave_calls[0] += 1
        else:
            cplx_from_points_calls[0] += 1
        return orig_from_points(*a, **kw)

    monkeypatch.setattr(head, "_combine_basis_program", _spy_combine)
    monkeypatch.setattr(head, "from_points", _spy_from_points)

    cell = head.Cell(work, nu, share)
    cell.potential = dict(potentials)
    cell.slope = slopes.copy()

    prod_count = [0]
    fused_follow_calls = [0]
    orig_prod = cell._product
    orig_fused_follow = head.vnl_follow_velocity_and_gradient_program

    def _spy_prod(a, b, **kw):
        prod_count[0] += 1
        return orig_prod(a, b, **kw)

    def _spy_fused_follow(*a, **kw):
        fn = orig_fused_follow(*a, **kw)
        def _wrap(*args, **kwargs):
            fused_follow_calls[0] += 1
            return fn(*args, **kwargs)
        return _wrap

    cell._product = _spy_prod
    monkeypatch.setattr(head, "vnl_follow_velocity_and_gradient_program", _spy_fused_follow)

    n_g_tot = spins * spheres.g.shape[1]
    back = NS(
        open=pw.zeros((n_k, n_b, n_g_tot), pw.ROWS, mesh),
        final=pw.zeros((n_k, n_occ, n_g_tot), pw.ROWS, mesh),
        mixing=pw.zeros((n_k, n_b, n_b), pw.FACE, mesh),
    )
    slope = NS(pairs=[], projector=np.zeros((int(setup.atom_tau.shape[0]), 3)))
    cell.follow(back, slope)

    # Verify exact execution paths!
    assert fused_follow_calls[0] == 1                               # single fused 3-axis (Z, dZ_xyz) pass!
    if compressed:
        assert svd_combine_calls[0] == len(nu)
        assert prod_count[0] == 3 * 4                               # 3 * n_keep GEMMs
    else:
        assert svd_combine_calls[0] == 0                            # SVD genuinely bypassed!
        assert prod_count[0] == 3 * 3 * len(nu)                     # direct loop (3 faces at a time)
    if real_gamma and prep_real:
        assert pair_wave_calls[0] == 5                              # at_empty, at_occupied, 3 * at_far[a]
        assert cplx_from_points_calls[0] == 0                       # zero fallback to complex from_points
    else:
        assert pair_wave_calls[0] == 0
        assert cplx_from_points_calls[0] == 5

    # Undo spies before reference run.
    monkeypatch.undo()
    ref = _dense_cell_reference(work, nu, share, potentials, slopes)

    np.testing.assert_allclose(cell.direct, ref.direct, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(cell.wing, ref.wing, atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(back.open), np.asarray(ref.open), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(back.final), np.asarray(ref.final), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(back.mixing), np.asarray(ref.mixing), atol=1e-13, rtol=1e-13)
    assert np.max(np.abs(ref.projector)) > 1e-4
    np.testing.assert_allclose(slope.projector, ref.projector, atol=1e-13, rtol=1e-13)
    for (_, got_chi), (_, ref_chi) in zip(slope.pairs, ref.pairs):
        np.testing.assert_allclose(np.asarray(got_chi), np.asarray(ref_chi), atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("real_gamma, charge", [(True, None), (False, None), (False, (1.0, 0.0))])
def test_the_cell_around_gamma_against_differences(cpu_mesh_2x2, real_gamma, charge):
    """The whole slope while ``H`` changes: energies, stored bands, and what these leave of ``v |i>``.

    The matrix of the body stays.  The stored bands are eigenstates of ``H`` at every step, so the slope is put together
    as for a crystal: mixing among the stored bands, and their response into the omitted ones.
    """
    rng, mesh, n_k = np.random.default_rng(61), cpu_mesh_2x2, 1 if real_gamma else 2
    n_b, n_occ, nu, share = 8, 4, np.array([0.2, 0.9]), np.array([0.6, 0.4])
    setup = _make_vnl_setup(variant="scalar_diag")
    spheres = _make_spheres(rng, gamma_only=real_gamma, n_k=n_k)
    points = np.array(list(np.ndindex(2, 2, 3)), dtype=np.int32)
    n_mu, n_all, put = len(points), int(spheres.live.sum(axis=1).min()), lambda a: pw.everywhere(a, mesh)
    meta = NS(sys_dim=3, mu_basis=NS(packed_indices=points, lattice=spheres.grid, active_mask=np.ones(n_mu)))
    wfn = NS(blat=1.0, bvec=np.asarray(setup.B, float), cell_volume=float(setup.cell_volume))
    pack = vnl_ops.build_vnl_streaming_pack(setup, mesh=mesh, grid_max=(1, 1, 1))

    def hermitian(*shape):
        x = rng.normal(size=shape) + (0.0 if real_gamma else 1.0j * rng.normal(size=shape))
        return 0.5 * (x + np.conj(np.swapaxes(x, -1, -2)))
    basis = _make_orthonormal_bands(rng, spheres, n_all, real_gamma=real_gamma)
    gaps = 0.2 + 0.8 * np.isin(np.arange(n_all), (n_occ, n_b))
    levels = np.cumsum(gaps + rng.uniform(0.0, 0.1, (n_k, n_all)), axis=1) - 1.5
    change, x = 0.2 * hermitian(n_k, n_all, n_all), hermitian(n_mu, n_mu)
    body = 100.0 * np.linalg.inv(np.eye(n_mu) + x @ x)              # wings that count

    def at(step):
        """Energy, cell, all levels and all states."""
        e, u = np.linalg.eigh(levels[..., None] * np.eye(n_all) + step * change)
        c = np.einsum("kqp,kqg->kpg", u, basis)
        h = np.einsum("kpg,kp,kph->kgh", c, e, np.conj(c))

        def orbitals(n):
            rows = _rows(c[:, :n], mesh)
            return pw.Orbitals(rows, pw.at_points(rows, spheres, meta, mesh, real_gamma=real_gamma), e[:, :n], 0, n,
                               real_gamma=real_gamma)
        field = NS(put=put, g=put(spheres.g.astype(np.int32)), k_crys=put(spheres.k_crys), live=put(spheres.live),
                   vnl_pack=pack, setup=setup, shifted=lambda a, orb: _rows(
                       np.einsum("kgh,knh->kng", h, np.asarray(a)) - np.asarray(a) * orb.energy[..., None], mesh))
        prep = NS(qids=np.array([0]), energy=e[:, :n_b], n_occ=n_occ, n_mu=n_mu, g_s=2.0, q_weight=np.array([0.5]),
                  real=np.array([real_gamma]), mesh=mesh, wfn=wfn, meta=meta)
        stored = NS(spheres=spheres, bands=orbitals(n_b), occupied=orbitals(n_occ))
        cell, energy = head.Cell(NS(prep=prep, stored=stored, field=field), nu, share, charge=charge), 0.0
        for i in range(len(nu)):
            wing = cell.wing[i] / cell.phase
            energy += cell.take(i, range(1), dict(
                fold=jnp.asarray(np.conj(wing.T) @ body @ wing)[None], potential=jnp.asarray(body @ wing)[None]))
        return energy, cell, e, c

    _, cell, e, c = at(0.0)
    n_g = c.shape[2]
    back = NS(open=pw.zeros((n_k, n_b, n_g), pw.ROWS, mesh), final=pw.zeros((n_k, n_occ, n_g), pw.ROWS, mesh),
              mixing=pw.zeros((n_k, n_b, n_b), pw.FACE, mesh))
    slope = NS(pairs=[], projector=np.zeros((int(setup.atom_tau.shape[0]), 3)))
    cell.follow(back, slope)
    dh = np.einsum("kqg,kqp,kph->kgh", basis, change, np.conj(basis))
    of_states = np.einsum("kpg,kgh,knh->kpn", np.conj(c), dh, c[:, :n_b])                           # <p|dH|n>
    above = np.einsum("kpg,kpn->kng", c[:, n_b:], of_states[:, n_b:] / (e[:, None, :n_b] - e[:, n_b:, None]))
    found = sum(2.0 * np.vdot(np.asarray(orb.rows), np.einsum("kgh,knh->kng", dh, np.asarray(chi))).real
                for orb, chi in slope.pairs)
    found += np.einsum("kmn,knm->", np.asarray(back.mixing), of_states[:, :n_b]).real
    found += 2.0 * np.vdot(above[:, :n_occ], np.asarray(back.final)).real
    found += 2.0 * np.vdot(above[:, n_occ:], np.asarray(back.open)[:, n_occ:]).real
    step = 1e-4
    assert found == pytest.approx((at(step)[0] - at(-step)[0]) / (2.0 * step), rel=1e-6)
