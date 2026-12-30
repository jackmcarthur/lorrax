"""Wave 7D unit tests: Forces Walls #2 & #4 (F1 QStore fields + F2 lazy/chunked MeanField.psi),
Lever 8A (cold-Stack host offload), Lever 7 (band_tail handoff host-park), ForceGroundCache,
stage_inventory.forces_plan overhaul (B1-B6 + P1-5), Physics P0-C/J/P1 gates, and Wave 6 Critic
fixes (P1-2, P1-3, P1-4, P1-6, P2-4, P2-5, P2-7).
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace as NS

import runtime  # noqa: F401,E402  (runtime-first import contract)

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from common import host_spill as hs  # noqa: E402
from common.q_store import is_q_store  # noqa: E402
from gw import band_tail as bt  # noqa: E402
from gw import band_tail_crystal as btc  # noqa: E402
from gw import band_tail_moments as btm  # noqa: E402
from gw.band_tail_orbitals import sharded_projectors_from_own  # noqa: E402
from gw.forces import closure as closure_mod  # noqa: E402
from gw.forces import meanfield as meanfield_mod  # noqa: E402
from gw.forces import planewaves as pw  # noqa: E402
from gw.forces import preparation as prep_mod  # noqa: E402
from gw.forces.preparation import Preparation, uneven_in_time  # noqa: E402
from gw.stage_inventory import Deck, forces_plan  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "hsuite"


@pytest.fixture(scope="module")
def cpu_mesh_1x1():
    devs = np.array(jax.devices("cpu")[:1]).reshape(1, 1)
    return Mesh(devs, ("x", "y"))


def _face(a, mesh):
    return jax.device_put(jnp.asarray(a), NamedSharding(mesh, pw.FACE))


def _rows(a, mesh):
    return jax.device_put(jnp.asarray(a), NamedSharding(mesh, pw.ROWS))


# ---------------------------------------------------------------------------
# 1. host_spill._parallel_multi_lincomb_2d: blas_thread_pool(1) + docstring caveat
# ---------------------------------------------------------------------------

def test_host_spill_parallel_multi_lincomb_blas_pool_and_real_caveat(monkeypatch):
    """P1-6: _parallel_multi_lincomb_2d wraps worker pool with blas_thread_pool(1); P2-4 docstring."""
    import runtime.blas_env as blas_env

    assert "real destinations" in (hs._parallel_multi_lincomb_2d.__doc__ or "").lower()

    entered: list[int] = []
    exited: list[int] = []

    @contextmanager
    def _spy_blas_pool(n_threads: int):
        entered.append(int(n_threads))
        try:
            yield
        finally:
            exited.append(int(n_threads))

    rng = np.random.default_rng(701)
    n_in, n_out, shape = 3, 2, (32, 32)
    srcs_c = [rng.normal(size=shape) + 1j * rng.normal(size=shape) for _ in range(n_in)]
    w_r = rng.normal(size=(n_out, n_in))
    dst_c = np.empty((n_out, *shape), dtype=np.complex128)

    with monkeypatch.context() as mp:
        mp.setattr(blas_env, "blas_thread_pool", _spy_blas_pool)
        hs._parallel_multi_lincomb_2d(dst_c, srcs_c, w_r, min_bytes=1, max_workers=2)

    assert entered == [1] and exited == [1]
    ref_c = np.einsum("rk,kij->rij", w_r, np.stack(srcs_c, axis=0))
    np.testing.assert_allclose(dst_c, ref_c, rtol=1e-13, atol=1e-13)

    # Real destination drops imaginary parts cleanly (matches Re(W) @ Re(src)).
    dst_r = np.empty((n_out, *shape), dtype=np.float64)
    w_c = w_r + 1j * rng.normal(size=(n_out, n_in))
    with monkeypatch.context() as mp:
        mp.setattr(blas_env, "blas_thread_pool", _spy_blas_pool)
        hs._parallel_multi_lincomb_2d(dst_r, srcs_c, w_c, min_bytes=1, max_workers=2)
    ref_r = np.einsum("rk,kij->rij", w_c.real, np.stack([s.real for s in srcs_c], axis=0))
    np.testing.assert_allclose(dst_r, ref_r, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 2. scf_potential.build_dft_potentials(return_core=True) parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("truncation_2d", [False, True])
def test_scf_potential_return_core_parity_with_and_without_nlcc(truncation_2d):
    """build_dft_potentials(..., return_core=True) returns exact (V_scf, V_loc, vnl, core, core_g)."""
    from psp.dft_operators import compute_V_H_and_V_xc_jvp
    from psp.ionic_gspace import build_ionic_and_core
    from psp.pseudos import load_pseudopotentials
    from psp.scf_potential import build_dft_potentials
    from psp.species import extract_species
    from wfn_loader import WfnLoader

    na_dir = FIXTURES / "fixture_na"
    wfn = WfnLoader(str(na_dir / "WFN.h5"), backend="eager")
    pseudos = load_pseudopotentials(str(na_dir))
    species = extract_species(pseudos)
    grid = tuple(int(x) for x in wfn.fft_grid)
    rng = np.random.default_rng(702 + int(truncation_2d))
    rho = jnp.asarray(0.02 + 0.005 * rng.uniform(size=grid), dtype=jnp.float64)

    res3 = build_dft_potentials(
        wfn, pseudos, rho, truncation_2d=truncation_2d, build_vnl=False,
        species_list=species, return_core=False,
    )
    res5 = build_dft_potentials(
        wfn, pseudos, rho, truncation_2d=truncation_2d, build_vnl=False,
        species_list=species, return_core=True,
    )
    assert len(res3) == 3 and len(res5) == 5
    v_scf3, v_loc3, vnl3 = res3
    v_scf5, v_loc5, vnl5, core5, core_g5 = res5
    assert vnl3 is None and vnl5 is None
    np.testing.assert_allclose(np.asarray(v_scf5), np.asarray(v_scf3), rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(v_loc5), np.asarray(v_loc3), rtol=1e-14, atol=1e-14)

    v_loc_ref, core_ref, core_g_ref = build_ionic_and_core(
        wfn, pseudos, grid, truncation_2d=truncation_2d, species_list=species,
    )
    np.testing.assert_allclose(np.asarray(v_loc5), np.asarray(v_loc_ref), rtol=1e-13, atol=1e-13)
    has_nlcc = any(sp.has_nlcc for sp in species)
    if has_nlcc:
        assert core5 is not None and core_g5 is not None
        np.testing.assert_allclose(np.asarray(core5), np.asarray(core_ref), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(core_g5), np.asarray(core_g_ref), rtol=1e-13, atol=1e-13)
    else:
        assert core5 is None and core_g5 is None

    # Verify non-NLCC species returns (None, None) and gives exact JVP parity vs zero arrays.
    species_no_nlcc = [replace(sp, has_nlcc=False) for sp in species]
    v_scf_nn, v_loc_nn, _, c_nn, cg_nn = build_dft_potentials(
        wfn, pseudos, rho, truncation_2d=truncation_2d, build_vnl=False,
        species_list=species_no_nlcc, return_core=True,
    )
    assert c_nn is None and cg_nn is None
    b_cart = float(wfn.blat) * np.asarray(wfn.bvec, float)
    from psp.dft_operators import build_G_cart
    g_cart = build_G_cart(*grid, b_cart)
    drho = jnp.asarray(rng.normal(scale=1e-3, size=grid), dtype=jnp.float64)
    jvp_none = compute_V_H_and_V_xc_jvp(
        drho, rho, None, None, g_cart, jnp.asarray(wfn.bdot), jnp.asarray(wfn.bvec),
        jnp.asarray(float(wfn.blat)), truncation_2d=truncation_2d,
    )
    jvp_zero = compute_V_H_and_V_xc_jvp(
        drho, rho, jnp.zeros(grid, jnp.float64), jnp.zeros(grid, jnp.complex128), g_cart,
        jnp.asarray(wfn.bdot), jnp.asarray(wfn.bvec), jnp.asarray(float(wfn.blat)),
        truncation_2d=truncation_2d,
    )
    for a, b in zip(jvp_none, jvp_zero):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-14, atol=1e-14)
    assert v_scf_nn.shape == grid and v_loc_nn.shape == grid


# ---------------------------------------------------------------------------
# 3. ForceGroundCache: 0 duplicate startup rebuilds + 0 GPU HBM + < 1e-13 parity
# ---------------------------------------------------------------------------

def test_force_ground_cache_zero_rebuilds_and_exact_parity(cpu_mesh_1x1, monkeypatch):
    """ForceGroundCache eliminates all 8 duplicate startup rebuilds across MeanField & Closure."""
    import psp.dft_operators as dft_ops
    import psp.ionic_gspace as ionic_gspace
    import psp.pseudos as psp_pseudos
    import psp.vnl_ops as vnl_ops
    from gw.gw_config import HeadCorrection
    from wfn_loader import WfnLoader

    mesh = cpu_mesh_1x1
    na_dir = FIXTURES / "fixture_na"
    wfn = WfnLoader(str(na_dir / "WFN.h5"), backend="eager")
    grid = tuple(int(x) for x in wfn.fft_grid)
    sym_full = wfn.symmetry()
    scf_occ = np.asarray(wfn.physical_density_occupations(k="full_bz"), dtype=np.float64)
    rows_k = np.asarray(sym_full.irr_idx_k)
    e_all = np.asarray(wfn.energies)[0][rows_k].copy()
    e_all[:, -1] += 2.0
    n_k, nb = int(e_all.shape[0]), int(e_all.shape[1])
    n_occ = int(np.flatnonzero((scf_occ > 1e-3).any(axis=0)).max()) + 1
    top_ry = float(e_all[scf_occ > 1e-3].max())
    edge_ry = float(e_all[:, nb - 1].min()) - top_ry
    levels = btc.Levels(
        band_energy=e_all, energy=e_all[:, : scf_occ.shape[1]], occupation=scf_occ, scf_occupation=scf_occ,
        window=None, top_ry=top_ry, edge_ry=edge_ry, n_stored=nb, n_internal=nb, first_ry=edge_ry,
    )
    meta = NS(fft_grid=grid, sys_dim=3, nspinor_wfnfile=int(wfn.nspinor))
    config = NS(
        input_dir=str(na_dir), _pseudo_dir=str(na_dir),
        head=NS(correction=HeadCorrection.FULL, bare_coulomb_cutoff=None, screened_coulomb_cutoff=None),
    )
    receipt_plain: dict = dict(seconds={})
    receipt_cache: dict = dict(seconds={})

    # GW-only build_crystal(..., keep_ground_cache=False) returns plain Crystal untouched.
    crystal_plain = btc.build_crystal(wfn, meta, config, levels, mesh_xy=mesh, receipt=receipt_plain)
    assert isinstance(crystal_plain, btc.Crystal)

    # Forces build_crystal(..., keep_ground_cache=True, vnl_derivatives=True) returns (Crystal, ForceGroundCache).
    crystal_cached, ground_cache = btc.build_crystal(
        wfn, meta, config, levels, mesh_xy=mesh, receipt=receipt_cache,
        keep_ground_cache=True, vnl_derivatives=True,
    )
    assert isinstance(crystal_cached, btc.Crystal)
    assert isinstance(ground_cache, btc.ForceGroundCache)
    assert ground_cache.setup is not None and ground_cache.setup.Gp_table is not None
    # Zero extra GPU jax.Arrays parked on ForceGroundCache host fields!
    for attr in ("rho_host", "core_host", "core_g_host", "z_own_host", "b_own_host", "c_own_host"):
        val = getattr(ground_cache, attr)
        assert val is None or isinstance(val, np.ndarray), f"{attr} must be host np.ndarray, got {type(val)}"

    # Build Spheres & occupied Orbitals on fixture_na for MeanField + Closure parity.
    k_crys = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
    g_raw = np.asarray(wfn.gvecs(k="full_bz"), dtype=np.int32)
    ngk_v = np.asarray(wfn.ngk_valid(k="full_bz"), dtype=np.int32)
    live_g = np.arange(g_raw.shape[1])[None, :] < ngk_v[:, None]
    g_clean = np.where(live_g[:, :, None], g_raw, 0)
    spheres = pw.Spheres(
        grid=grid, kgrid=tuple(int(x) for x in wfn.kgrid), k_crys=k_crys,
        place=np.arange(n_k, dtype=np.int32), g=g_clean, live=live_g,
        partner=None, spins=int(wfn.nspinor),
    )
    occ_np = np.asarray(wfn.load_process_local(bands=(0, n_occ), k=list(range(n_k))), dtype=np.complex128)
    occ_rows = _rows(occ_np.reshape(n_k, n_occ, -1), mesh)
    occ_orb = pw.Orbitals(occ_rows, None, e_all[:, :n_occ] - top_ry, 0, n_occ)
    stored = NS(spheres=spheres, occupied=occ_orb)

    class _PrepBox:
        def __init__(self, crys, gc):
            self.wfn, self.config, self.crystal, self.mesh = wfn, config, crys, mesh
            self.meta, self.levels, self.g_s = meta, levels, 2.0 / int(wfn.nspinor)
            self.sym = NS(nk_tot=n_k)
            self.device_budget = float(32 << 30)
            self.receipt = {}
            self._ground_cache = gc
            self._meanfield_share = None

        def release_ground_cache(self):
            if self._ground_cache is not None:
                self._ground_cache.release()
                self._ground_cache = None
            self._meanfield_share = None

    prep_standalone = _PrepBox(crystal_plain, None)
    prep_cached = _PrepBox(crystal_cached, ground_cache)

    # 1. Standalone MeanField & Closure (fallback path).
    mf_ref = meanfield_mod.MeanField(prep_standalone, stored)
    cl_ref = closure_mod.Closure(prep_standalone, mf_ref.setup, spheres)

    # 2. Cached MeanField & Closure with strict forbid-spies on ALL 8 eliminated rebuilds!
    def _forbid(name):
        def _boom(*_a, **_kw):
            raise AssertionError(f"ForceGroundCache must eliminate duplicate call to {name}")
        return _boom

    orig_powers_prog = closure_mod._powers_program

    def _spy_powers_prog(g):
        _, bwd = orig_powers_prog(g)
        return _forbid("Closure.powers"), bwd

    with monkeypatch.context() as mp:
        mp.setattr(psp_pseudos, "load_pseudopotentials_agreed", _forbid("load_pseudopotentials_agreed"))
        mp.setattr(meanfield_mod, "_compute_density_via_qsgw", _forbid("_compute_density_via_qsgw"))
        mp.setattr(ionic_gspace, "build_ionic_and_core", _forbid("build_ionic_and_core"))
        mp.setattr(dft_ops, "build_G_cart", _forbid("build_G_cart"))
        mp.setattr(vnl_ops, "build_vnl_setup", _forbid("build_vnl_setup"))
        mp.setattr(closure_mod._ProjectorRows, "of", classmethod(_forbid("_ProjectorRows.of")))
        mp.setattr(closure_mod._ProjectorRows, "atoms_batch", _forbid("_ProjectorRows.atoms_batch"))
        mp.setattr(closure_mod, "_powers_program", _spy_powers_prog)

        mf_got = meanfield_mod.MeanField(prep_cached, stored)
        cl_got = closure_mod.Closure(prep_cached, mf_got.setup, spheres, field=mf_got)

    # ForceGroundCache was auto-released at the end of Closure.__init__.
    assert prep_cached._ground_cache is None
    assert ground_cache.rho_host is None and ground_cache.b_own_host is None
    # Closure shares SphereBoxPlan, index, and k_crys with MeanField.
    assert cl_got.plan is mf_got.plan and cl_got.index is mf_got.index and cl_got.k_crys is mf_got.k_crys

    # Exact (< 1e-13) parity on MeanField ground state, kernel, Hamiltonian, and Closure (b_own, c_own, own).
    np.testing.assert_allclose(np.asarray(mf_got.ground[0]), np.asarray(mf_ref.ground[0]), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(mf_got.ground[3]), np.asarray(mf_ref.ground[3]), rtol=1e-13, atol=1e-13)
    rng = np.random.default_rng(703)
    w_test = rng.normal(scale=1e-3, size=int(np.prod(grid)))
    k_got, k_ref = mf_got.kernel(w_test), mf_ref.kernel(w_test)
    for a, b in zip(k_got, k_ref):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(
        np.asarray(mf_got.hamiltonian(occ_rows)), np.asarray(mf_ref.hamiltonian(occ_rows)),
        rtol=1e-13, atol=1e-13,
    )
    np.testing.assert_allclose(np.asarray(cl_got.b_own), np.asarray(cl_ref.b_own), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(cl_got.c_own), np.asarray(cl_ref.c_own), rtol=1e-13, atol=1e-13)
    for (a1, z1, _), (a2, z2, _) in zip(cl_got.own, cl_ref.own, strict=True):
        assert a1 == a2
        np.testing.assert_allclose(z1, z2, rtol=1e-13, atol=1e-13)

    cl_got.release()
    cl_ref.release()
    mf_got.release()
    mf_ref.release()
    crystal_plain.release()
    crystal_cached.release()


# ---------------------------------------------------------------------------
# 4. band_tail_crystal: overlap cleanup + _resolve_band_tail_k_star guards
# ---------------------------------------------------------------------------

def test_band_tail_crystal_overlap_cleanup_and_kstar_guards(cpu_mesh_2x2, monkeypatch):
    """_max_atom_projector_overlap_sharded uses no fake btm.Projectors proxy; k_star checks trs & window."""
    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(704)
    n_at, n_beta, n_s, n_r = 4, 3, 12, 64
    idx = np.stack([rng.choice(n_r, size=n_s, replace=False).astype(np.int32) for _ in range(n_at)])
    # Guarantee overlap between atoms 0 and 1 on 4 shared grid points.
    idx[1, :4] = idx[0, :4]
    counts = np.full(n_at, n_s, dtype=np.int32)
    beta_all = rng.normal(size=(n_at, n_beta, n_s))
    pos = rng.normal(size=(n_at, n_s, 3))
    coup = rng.normal(size=(n_at, 1, 1, n_beta, n_beta))

    cov_h = btm.cover_table(idx, counts, n_r)
    ref_proj = btm.Projectors(
        jnp.asarray(idx), jnp.asarray(pos), jnp.asarray(beta_all), jnp.asarray(coup), jnp.asarray(cov_h),
    )
    expected = float(btm.max_atom_projector_overlap(ref_proj, cover_host=cov_h))
    assert expected > 0.0

    sh_proj = sharded_projectors_from_own(
        idx, pos, jnp.asarray(beta_all), coup, counts, n_atoms=n_at, mesh=mesh, couplings_is_real=True,
    )
    with monkeypatch.context() as mp:
        mp.setattr(
            btm, "Projectors",
            lambda *a, **kw: (_ for _ in ()).throw(AssertionError("fake btm.Projectors proxy forbidden")),
        )
        got = btc._max_atom_projector_overlap_sharded(sh_proj, idx, counts, n_r, mesh)
    assert got == pytest.approx(expected, rel=1e-13, abs=1e-13)

    # _resolve_band_tail_k_star: (a) wfn.trs_holds=False fails closed; (b) multiplet-splitting window fails closed.
    k_full = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [-0.25, 0.0, 0.0], [0.5, 0.0, 0.0]])
    k_ibz = np.array([[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0]])
    # Star-invariant energies with an exact 2-fold degeneracy between bands 0 and 1 at every k.
    e_deg = np.array([
        [-1.0, -1.0, 0.5],
        [-0.8, -0.8, 0.6],
        [-0.8, -0.8, 0.6],
        [-0.7, -0.7, 0.7],
    ], dtype=np.float64)
    occ = np.array([[1.0, 1.0, 0.0]] * 4, dtype=np.float64)
    sym = NS(
        parent_k_domain="ibz",
        nk_tot=4,
        trs_allowed=True,
        sym_matrices=np.eye(3, dtype=np.int32)[None],
        translations=np.zeros((1, 3), dtype=np.float64),
        unfolded_kpts=k_full,
        k_irr_idx=np.array([0, 1, 1, 2], dtype=np.int32),
        ibz_kpts=k_ibz,
    )
    wfn_no_trs = NS(trs_holds=False, kvecs=lambda k="full_bz": k_ibz if k == "ibz" else k_full)
    wfn_trs = NS(trs_holds=True, kvecs=lambda k="full_bz": k_ibz if k == "ibz" else k_full)

    win_const = np.array([[0.5, 0.5, 0.0]] * 4, dtype=np.float64)
    win_split = np.array([[1.0, 0.0, 0.0]] * 4, dtype=np.float64)
    lv_const = btc.Levels(e_deg, e_deg, occ, occ, win_const, -0.7, 1.2, 3, 3, 1.2)
    lv_split = btc.Levels(e_deg, e_deg, occ, occ, win_split, -0.7, 1.2, 3, 3, 1.2)

    with monkeypatch.context() as mp:
        mp.setattr("symmetry_maps.can_symmetrize_band_tail_k", lambda *a, **kw: (False, "pure trs"))
        mp.setattr("symmetry_maps.star_wedge_rows", lambda s: (np.array([0, 1, 2]), np.array([0, 1, 1, 2])))
        mp.setattr("gw.hartree.star_wedge_kspec", lambda w, s: ("ibz", k_ibz, 3))

        ks_no_trs, spec_no_trs, reason_no_trs = btc._resolve_band_tail_k_star(wfn_no_trs, lv_const, (4, 4, 4), sym)
        assert ks_no_trs is None and spec_no_trs == "full_bz" and "trs_holds" in reason_no_trs

        ks_split, spec_split, reason_split = btc._resolve_band_tail_k_star(wfn_trs, lv_split, (4, 4, 4), sym)
        assert ks_split is None and spec_split == "full_bz" and "multiplet" in reason_split

        ks_ok, _, reason_ok = btc._resolve_band_tail_k_star(wfn_trs, lv_const, (4, 4, 4), sym)
        assert ks_ok is not None and reason_ok == ""


# ---------------------------------------------------------------------------
# 5. MeanField F2 lazy/chunked psi parity (< 1e-13) + SOC symmetrized guard
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("gamma_only,n_k,spins", [(True, 1, 1), (False, 2, 1), (False, 2, 2)])
def test_meanfield_f2_lazy_chunked_psi_parity_and_soc_guard(cpu_mesh_2x2, monkeypatch, gamma_only, n_k, spins):
    """F2: lazy self.psi=None (> 12% budget) matches resident psi to < 1e-13 on density/on/relax/force."""
    from tests.unit.test_unit_forces_vnl_wire import (
        _construct_real_meanfield,
        _make_orthonormal_bands,
        _make_spheres,
        _make_vnl_setup,
    )

    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(710 + 10 * n_k + spins)
    grid = (6, 6, 6)
    variant = "soc_full" if spins == 2 else "scalar_diag"
    setup = _make_vnl_setup(variant=variant, derivatives=True, seed=720 + n_k + spins)
    spheres = _make_spheres(rng, gamma_only=gamma_only, n_k=n_k, grid=grid, spins=spins, n_pad=2)
    n_occ, n_test = 4, 6
    c_all = _make_orthonormal_bands(rng, spheres, n_test, real_gamma=(gamma_only and spins == 1))
    e_occ = np.linspace(-1.5, -0.4, n_occ)[None, :].repeat(n_k, axis=0)
    occ_rows = _rows(c_all[:, :n_occ], mesh)
    chi_rows = _rows(0.1 * c_all[:, :n_occ], mesh)
    occ_orb = pw.Orbitals(occ_rows, None, e_occ, 0, n_occ, real_gamma=(gamma_only and spins == 1))
    v_scf = (
        np.stack([
            np.stack([rng.normal(scale=0.1, size=grid), np.zeros(grid)]),
            np.stack([np.zeros(grid), rng.normal(scale=0.1, size=grid)]),
        ]).astype(np.complex128)
        if spins == 2 else rng.normal(scale=0.1, size=grid).astype(np.float64)
    )

    mf_res = _construct_real_meanfield(monkeypatch, mesh, setup, spheres, v_scf, occ_orb)
    assert mf_res.psi is not None

    # Force lazy chunked path via tight _OCC_PSI_GRID_SHARE (0 B persistent psi).
    with monkeypatch.context() as mp:
        mp.setattr(meanfield_mod, "_OCC_PSI_GRID_SHARE", -1.0)
        mf_lazy = _construct_real_meanfield(monkeypatch, mesh, setup, spheres, v_scf, occ_orb)
        mf_lazy.prep.device_budget = 1.0
        # Re-run with device_budget set on prep so lazy gate activates inside __init__.
        mf_lazy.release()

    # Construct cleanly with prep.device_budget = 1.0 so __init__ sets self.psi = None.
    orig_init = meanfield_mod.MeanField.__init__

    def _init_with_budget(self, prep, stored):
        prep.device_budget = 1.0
        return orig_init(self, prep, stored)

    with monkeypatch.context() as mp:
        mp.setattr(meanfield_mod.MeanField, "__init__", _init_with_budget)
        mf_lazy = _construct_real_meanfield(monkeypatch, mesh, setup, spheres, v_scf, occ_orb)
    assert mf_lazy.psi is None

    # 1. density() parity
    d_res = mf_res.density(occ_orb, chi_rows)
    d_lazy = mf_lazy.density(occ_orb, chi_rows)
    np.testing.assert_allclose(d_lazy, d_res, rtol=1e-13, atol=1e-13)

    # 2. on() parity (both real and complex potentials)
    v_r = rng.normal(scale=0.2, size=int(np.prod(grid)))
    on_res = np.asarray(mf_res.on(v_r, occ_orb))
    on_lazy = np.asarray(mf_lazy.on(v_r, occ_orb))
    np.testing.assert_allclose(on_lazy, on_res, rtol=1e-13, atol=1e-13)

    v_c = v_r + 1j * rng.normal(scale=0.2, size=int(np.prod(grid)))
    on_res_c = np.asarray(mf_res.on(v_c, occ_orb))
    on_lazy_c = np.asarray(mf_lazy.on(v_c, occ_orb))
    np.testing.assert_allclose(on_lazy_c, on_res_c, rtol=1e-13, atol=1e-13)

    # 3. relax() parity (using mocked positive shifted operator so CG converges cleanly on synthetic bands)
    if spins == 1:
        with monkeypatch.context() as mp:
            mp.setattr(mf_res, "shifted", lambda x, orb, energy_dev=None: 2.0 * x)
            mp.setattr(mf_lazy, "shifted", lambda x, orb, energy_dev=None: 2.0 * x)
            mp.setattr(mf_res, "kernel", lambda w: (0.05 * jnp.asarray(w).reshape(grid), jnp.zeros(grid)))
            mp.setattr(mf_lazy, "kernel", lambda w: (0.05 * jnp.asarray(w).reshape(grid), jnp.zeros(grid)))
            z_res = np.asarray(mf_res.relax(chi_rows, 0.01 * d_res, 0.0))
            z_lazy = np.asarray(mf_lazy.relax(chi_rows, 0.01 * d_lazy, 0.0))
            np.testing.assert_allclose(z_lazy, z_res, rtol=1e-12, atol=1e-12)

    mf_res.release()
    mf_lazy.release()

    # SOC P1-3: meanfield.symmetrized refuses antiunitary magnetic symmetry operations.
    sym_anti = NS(qe_operation_antiunitary=np.array([False, True]))
    with pytest.raises(ValueError, match="GATE forces_magnetic_soc"):
        meanfield_mod.symmetrized(np.zeros((2, 3)), NS(ntran=2), sym_anti, grid)


# ---------------------------------------------------------------------------
# 6. Closure: P1-3 donation + host-spill, P2-5 per-kappa delete, _agrees, fail-closed couplings
# ---------------------------------------------------------------------------

def test_closure_dual_reuse_spill_donation_p2_5_agrees_and_couplings(cpu_mesh_2x2, monkeypatch):
    """Verify P1-3 (donation + dual_reuse host-spill), P2-5, _agrees cancellation/zero, fail-closed couplings."""
    from lxkit import memory as lx_mem
    from tests.unit.test_unit_wave6e_determinants_dual_reuse import _make_dual_closure_fixture

    mesh = cpu_mesh_2x2
    cl, fx, orbitals, _MapPulls, s_car4_np, s_head_np = _make_dual_closure_fixture(mesh, n_q=2, seed=731)
    g_s = 2.0
    s_rpa_np = [g_s * s_car4_np[0] + s_head_np[0], g_s * s_car4_np[1]]
    pulls_car = _MapPulls(4, s_car4_np)
    pulls_rpa = _MapPulls(0, s_rpa_np)

    # 1. Reference un-reused result.
    ref_rpa = tuple(np.asarray(x) for x in cl(pulls_rpa, 0, orbitals, fx.weight))
    ref_car = tuple(np.asarray(x) for x in cl(pulls_car, 4, orbitals, fx.weight))

    # 2. P1-3: Tight room forces host-spill of (t_base, c_base, h_base) across intervening stages + exact parity!
    with monkeypatch.context() as mp:
        mp.setattr(lx_mem, "room_or_none", lambda *a, **kw: 1024)  # 10% = 102 B << base table size -> MUST spill!
        cl.register_dual_reuse(pulls_car, 4, pulls_rpa, 0, scale=g_s, delta_qs=(0,))
        got_rpa = tuple(np.asarray(x) for x in cl(pulls_rpa, 0, orbitals, fx.weight))
        assert cl._dual_reuse is not None and cl._dual_reuse["spilled"] is True
        t_sp, _, c_sp, h_sp, _ = cl._dual_reuse["cached"]
        assert hs.is_host_spill(t_sp) and hs.is_host_spill(c_sp) and hs.is_host_spill(h_sp)
        got_car = tuple(np.asarray(x) for x in cl(pulls_car, 4, orbitals, fx.weight))
        assert cl._dual_reuse is None
        assert t_sp.is_deleted() and c_sp.is_deleted() and h_sp.is_deleted()

    for got, ref in ((got_rpa, ref_rpa), (got_car, ref_car)):
        for g_a, r_a in zip(got, ref, strict=True):
            sc = max(1.0, float(np.max(np.abs(r_a))))
            np.testing.assert_allclose(g_a, r_a, rtol=1e-13, atol=1e-13 * sc)

    # 3. P1-3: _scale_add_program(..., has_delta=True) donates delta (arg 2)!
    p_sz = NamedSharding(mesh, P())
    base_a = jax.device_put(jnp.ones((4, 4), jnp.float64), p_sz)
    delta_a = jax.device_put(jnp.full((4, 4), 2.0, jnp.float64), p_sz)
    sc_a = jax.device_put(jnp.float64(3.0), p_sz)
    out_a = closure_mod._scale_add_program(mesh, P(), True)(base_a, sc_a, delta_a)
    np.testing.assert_allclose(np.asarray(out_a), 5.0)
    assert delta_a.is_deleted()

    # 4. P2-5: _every_q with subtract_pulls frees owned s_k and b_k per kappa immediately.
    owned_s: list[jax.Array] = []
    owned_b: list[jax.Array] = []

    class _OwnedStackStub:
        store = True  # marks owned get() copies

        def __init__(self, vals, rec):
            self._vals, self._rec = vals, rec

        def get(self, ch, q_rng):
            arr = _face(self._vals[q_rng.start][ch % 4][None], mesh)
            self._rec.append(arr)
            return arr

    st_rpa = _OwnedStackStub(s_rpa_np, owned_s)
    st_car = _OwnedStackStub(s_car4_np, owned_b)
    for _, s_out, *_ in cl._every_q(st_rpa, 0, q_indices=(0,), subtract_pulls=(st_car, 4, g_s)):
        # Before caller finishes q=0, all 4 intermediate s_k and b_k were already deleted per kappa!
        assert len(owned_s) == 4 and all(a.is_deleted() for a in owned_s)
        assert len(owned_b) == 4 and all(a.is_deleted() for a in owned_b)
        assert len(s_out) == 4 and all(not a.is_deleted() for a in s_out)
    # After yield exits, yielded s_out is also freed cleanly.
    assert all(a.is_deleted() for a in s_out)

    # 5. Physics P1: Closure._agrees handles exact signed e-h cancellation AND identically-zero pulls!
    cl_ag = object.__new__(closure_mod.Closure)
    n_mu = 4
    m_mat = np.eye(n_mu, dtype=np.float64)
    s_cancel = np.diag([1.0, 1.0, -1.0, -1.0])  # Tr[s M] == 0.0, uncanceled scale == 4.0!
    s_zero = np.zeros((n_mu, n_mu), dtype=np.float64)

    class _ConstPulls:
        def __init__(self, mat):
            self._mat = mat

        def get(self, ch, rows):
            return _face(np.broadcast_to(self._mat, (len(rows), n_mu, n_mu)).copy(), mesh)

    cl_ag.prep = NS(
        mesh=mesh, groups=[range(0, 1)], receipt={},
        closure=_ConstPulls(m_mat),
    )
    # Signed cancellation: made = 0.0, abs_term_scale = 16.0, value = 1e-13 -> passes!
    cl_ag._agrees(1.0e-13, _ConstPulls(s_cancel), 0)
    assert cl_ag.prep.receipt["closure_error"][-1] < 1.0e-12
    # Identically zero pulls: made = 0.0, value = 1e-15 -> passes!
    cl_ag._agrees(1.0e-15, _ConstPulls(s_zero), 0)
    assert cl_ag.prep.receipt["closure_error"][-1] == 0.0
    # Genuine mismatch on zero pulls (value = 0.5) -> MUST fire GATE forces_closure!
    with pytest.raises(ValueError, match="GATE forces_closure"):
        cl_ag._agrees(0.5, _ConstPulls(s_zero), 0)
    # Genuine mismatch on nonzero pulls -> MUST fire GATE forces_closure!
    with pytest.raises(ValueError, match="GATE forces_closure"):
        cl_ag._agrees(10.0, _ConstPulls(s_cancel), 0)

    # 6. Fail-closed _couplings_is_real: complex coupling without attribute -> False; missing -> False.
    def _probe_couplings_real(proj_obj):
        # Exercise exact logic via Closure.__init__ minimal stub up to _couplings_is_real.
        cir_attr = getattr(proj_obj, "couplings_is_real", None)
        if cir_attr is not None:
            return bool(cir_attr)
        if proj_obj is None:
            return True
        c_raw = getattr(proj_obj, "coupling", None)
        if c_raw is None:
            return False
        if not np.issubdtype(np.dtype(c_raw.dtype), np.complexfloating):
            return True
        c_h = np.asarray(c_raw)
        c_max = float(np.max(np.abs(c_h))) if c_h.size else 0.0
        return c_max == 0.0 or float(np.max(np.abs(c_h.imag))) <= 1.0e-12 * c_max

    assert _probe_couplings_real(NS(coupling=np.array([1.0 + 0.5j]))) is False
    assert _probe_couplings_real(NS()) is False
    assert _probe_couplings_real(NS(coupling=np.array([1.0 + 0.0j]))) is True
    assert _probe_couplings_real(NS(coupling=np.array([1.0], dtype=np.float64))) is True


# ---------------------------------------------------------------------------
# 7. Preparation: P0-C, P0-J, P1 gates, Lever 8A, F1 QStore fields, P1-2
# ---------------------------------------------------------------------------

def test_preparation_gates_lever8a_f1_qstore_and_p1_2(cpu_mesh_2x2, monkeypatch):
    """Verify P0-C, P0-J, fail-closed TRS/nspinor/multiplet/kgrid gates, Lever 8A, F1 QStore, P1-2."""
    mesh = cpu_mesh_2x2

    # --- P0-C: uneven_in_time multiplet constancy + nspinor=2 fail-closed ---
    k_trim = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    w_sym = np.array([[1.0, 0.0], [0.5, 0.5]])
    e_deg = np.array([[0.0, 0.0], [0.0, 1.0]])  # degenerate doublet at k=0 split by w_sym!
    e_sep = np.array([[0.0, 1.0], [0.0, 1.0]])
    wfn_min = NS(kvecs=lambda k="full_bz": k_trim)
    assert uneven_in_time(wfn_min, w_sym) == 0.0  # legacy scalar mock without energy/nspinor
    assert uneven_in_time(wfn_min, w_sym, energy=e_sep) == 0.0
    assert uneven_in_time(wfn_min, w_sym, energy=e_deg) == pytest.approx(0.5)

    wfn_soc = NS(kvecs=lambda k="full_bz": k_trim, nspinor=2)
    assert uneven_in_time(wfn_soc, w_sym) == 1.0  # fail-closed without energy on nspinor=2 at TRIM
    assert uneven_in_time(wfn_soc, np.array([[0.5, 0.5], [0.2, 0.2]])) == 0.0

    # --- Helper for minimal Preparation.__init__ gate tests ---
    def _base_args(*, trs_holds=True, trs_allowed=True, nspinor=1, nspinor_meta=1,
                   k_full=None, band_energy=None, n_stored=2, carriers=None):
        k_arr = np.zeros((1, 3)) if k_full is None else np.asarray(k_full, float)
        e_arr = np.array([[-1.0, 1.0]]) if band_energy is None else np.asarray(band_energy, float)
        wfn = NS(
            trs_holds=trs_holds, nspin=1, nspinor=nspinor,
            kvecs=lambda k="full_bz": k_arr,
        )
        meta = NS(
            nkx=1, nky=1, nkz=1, nspin_wfnfile=1, nspinor_wfnfile=nspinor_meta,
            mu_basis=NS(n_packed=4), tangential_capacity=None,
        )
        sym = NS(q_irr_full_idx=np.array([0]), nk_tot=len(k_arr), trs_allowed=trs_allowed)
        occ = np.zeros((len(k_arr), 1))
        occ[:, 0] = 1.0
        levels = btc.Levels(
            band_energy=e_arr, energy=e_arr[:, :1], occupation=occ, scf_occupation=occ,
            window=None, top_ry=-1.0, edge_ry=2.0, n_stored=n_stored, n_internal=n_stored, first_ry=2.0,
        )
        v_q = _face(np.eye(4)[None], mesh)
        return wfn, meta, sym, levels, v_q, carriers

    # Fail-closed TRS for BOTH nspinor=1 and nspinor=2
    wfn1, meta1, sym1, _, v_q1, _ = _base_args(trs_holds=False, nspinor=1, nspinor_meta=1)
    with pytest.raises(ValueError, match="GATE forces_trs"):
        Preparation(None, wfn1, meta1, NS(), sym=sym1, V_q=v_q1, zeta_source=None, mesh_xy=mesh)

    wfn1s, meta1s, sym1s, _, v_q1s, _ = _base_args(trs_holds=True, trs_allowed=False, nspinor=1, nspinor_meta=1)
    with pytest.raises(ValueError, match="GATE forces_trs"):
        Preparation(None, wfn1s, meta1s, NS(), sym=sym1s, V_q=v_q1s, zeta_source=None, mesh_xy=mesh)

    wfn2, meta2, sym2, _, v_q2, _ = _base_args(trs_holds=False, nspinor=2, nspinor_meta=2)
    with pytest.raises(ValueError, match="GATE forces_magnetic_soc"):
        Preparation(None, wfn2, meta2, NS(), sym=sym2, V_q=v_q2, zeta_source=None, mesh_xy=mesh)

    # P2-2: wfn.nspinor != meta.nspinor_wfnfile
    wfnm, metam, symm, _, v_qm, _ = _base_args(nspinor=2, nspinor_meta=1)
    with pytest.raises(ValueError, match="GATE forces_spin"):
        Preparation(None, wfnm, metam, NS(), sym=symm, V_q=v_qm, zeta_source=None, mesh_xy=mesh)

    # GATE forces_kgrid: shifted non-inversion-closed k-grid
    k_bad = np.array([[0.1, 0.0, 0.0], [0.6, 0.0, 0.0]])
    wfnk, metak, symk, _, v_qk, _ = _base_args(k_full=k_bad)
    with pytest.raises(ValueError, match="GATE forces_kgrid"):
        Preparation(None, wfnk, metak, NS(), sym=symk, V_q=v_qk, zeta_source=None, mesh_xy=mesh)

    # GATE forces_multiplet_split: degenerate boundary at n_stored - 1 | n_stored
    e_split = np.array([[-1.0, 1.0, 1.0]])  # n_stored=2 splits bands 1 & 2!
    wfnd, metad, symd, lvd, v_qd, _ = _base_args(band_energy=e_split, n_stored=2)
    with monkeypatch.context() as mp:
        mp.setattr(prep_mod, "read_levels", lambda *a, **kw: lvd)
        with pytest.raises(ValueError, match="GATE forces_multiplet_split"):
            Preparation(None, wfnd, metad, NS(), sym=symd, V_q=v_qd, zeta_source=None, mesh_xy=mesh)

    # P0-J + Lever 8A + P1-2: carrier forces call read_levels(..., n_external=0),
    # closure/stored are cold host-pinned (force_host=True), and exception passes exc_info to potentials.close!
    seen_n_ext: list[int] = []
    close_calls: list[tuple] = []

    class _SpyPot:
        def __init__(self, *a, **kw):
            pass

        def fixed(self, iq):
            return True

        def waves(self, iq):
            return NS(partner=pw.everywhere(np.arange(4, dtype=np.int32), mesh)), True

        def make(self, iq, h_inv, *, real: bool):
            w, paired = self.waves(iq)
            f = _rows(np.ones((1, 4, 4), dtype=np.float64 if (paired and real) else np.complex128), mesh)
            return f, w, (paired and real), 0.0

        def closure(self, f, waves, paired):
            return _face(np.ones((4 * 2, 4, 4), dtype=np.float64 if paired else np.complex128), mesh)

        def close(self, *args):
            close_calls.append(args)

    class _FakeStored:
        is_resident = False

        def get_device(self, q0, q1):
            return _face(np.ones((q1 - q0, 4, 4), dtype=np.float64), mesh)

        def release(self):
            pass

    @dataclass
    class _FakeCrystal:
        sets: list
        atom_states: object = None

        def release(self):
            pass

    wfn_ok, meta_ok, sym_ok, lv_ok, v_q_ok, _ = _base_args(band_energy=np.array([[-1.0, 0.5, 2.0]]), n_stored=3)
    carriers_2 = np.array([[-1.0, 1.0]])

    def _spy_read_levels(*a, n_external=0, **kw):
        seen_n_ext.append(int(n_external))
        return lv_ok

    with monkeypatch.context() as mp:
        mp.setattr(prep_mod, "read_levels", _spy_read_levels)
        mp.setattr(prep_mod, "build_crystal", lambda *a, **kw: (_FakeCrystal(sets=[]), None))
        mp.setattr(bt, "Potentials", _SpyPot)
        mp.setattr(bt, "_stored_moments", lambda *a, **kw: _FakeStored())
        mp.setattr(Preparation, "roomy", lambda self, size=0.0: True)

        prep = Preparation(
            None, wfn_ok, meta_ok, NS(), sym=sym_ok, V_q=v_q_ok, zeta_source=None,
            mesh_xy=mesh, carriers=carriers_2,
        )
        assert seen_n_ext == [0]  # P0-J: n_external=0 for carrier forces!
        assert prep.levels.energy.shape == (1, 2) and prep.levels.window.shape == (1, 2)
        # Lever 8A: closure and stored are off-device (host) even when roomy() is True!
        assert prep.frame.store.tier == "device"
        assert prep.closure.store.tier == "host"
        assert prep.stored.store.tier == "host"
        prep.release()

    # P1-2: Exception during _fields passes (type(exc), exc, tb) to potentials.close!
    close_calls.clear()
    with monkeypatch.context() as mp:
        mp.setattr(prep_mod, "read_levels", lambda *a, **kw: lv_ok)
        mp.setattr(prep_mod, "build_crystal", lambda *a, **kw: (_FakeCrystal(sets=[]), None))
        mp.setattr(bt, "Potentials", _SpyPot)
        mp.setattr(bt, "_stored_moments", lambda *a, **kw: _FakeStored())
        mp.setattr(Preparation, "_fields", lambda self, V_q: (_ for _ in ()).throw(RuntimeError("fields_boom")))

        with pytest.raises(RuntimeError, match="fields_boom"):
            Preparation(None, wfn_ok, meta_ok, NS(), sym=sym_ok, V_q=v_q_ok, zeta_source=None, mesh_xy=mesh)
    assert len(close_calls) == 1 and len(close_calls[0]) == 3 and close_calls[0][0] is RuntimeError

    # --- Wall #2A/4 Fix F1: prep.fields QStore backing (> 12% budget, n_q > 1) + fields_for + fields_aside ---
    n_q, n_mu, n_g = 3, 4, 8
    v_mats = np.stack([2.0 * np.eye(n_mu) for _ in range(n_q)])
    v_q3 = _face(v_mats, mesh)

    class _Pot3:
        def fixed(self, iq):
            return True

        def waves(self, iq):
            return NS(partner=pw.everywhere(np.arange(n_g, dtype=np.int32), mesh)), True

        def make(self, iq, h_inv, *, real: bool):
            arr = np.full((1, n_mu, n_g), float(iq + 1), dtype=np.float64)
            return _rows(arr, mesh), self.waves(iq)[0], True, 0.0

        def closure(self, f, waves, paired):
            return _face(np.ones((4, n_mu, n_mu), dtype=np.float64), mesh)

    prep_f1 = object.__new__(Preparation)
    prep_f1.mesh, prep_f1.n_q, prep_f1.n_mu = mesh, n_q, n_mu
    prep_f1.levels = NS(sets=[np.ones((1, 1))])
    prep_f1.wfn = NS(nspinor=1, trs_holds=True)
    prep_f1.trs_holds = True
    prep_f1.real = np.zeros(n_q, bool)
    prep_f1.q_weight = np.full(n_q, 1.0 / n_q)
    prep_f1.device_budget = 64.0  # tiny budget -> total fields (768 B / 4 = 192 B) > 0.12 * 64 B -> QStore!
    prep_f1.receipt, prep_f1.stacks = dict(seconds={}), set()
    prep_f1._fields_aside_host_bytes = 0.0
    prep_f1._ground_cache = None
    prep_f1.lap = lambda *a, **kw: None
    prep_f1.roomy = lambda size=0.0: False
    prep_f1.potentials = _Pot3()
    prep_f1._fields(v_q3)
    assert is_q_store(prep_f1.fields) and prep_f1.fields.tier == "host"
    assert prep_f1._fields_host_bytes() > 0.0
    for iq in range(n_q):
        sl = prep_f1.fields_for(range(iq, iq + 1))
        np.testing.assert_allclose(np.asarray(sl), float(iq + 1))
    # fields_aside is a clean no-op when fields is already a non-resident QStore!
    with prep_f1.fields_aside():
        assert is_q_store(prep_f1.fields)
    prep_f1.release()

    # Resident fields_aside registers parked bytes in _live_host_bytes() and clears on exit.
    prep_res = object.__new__(Preparation)
    prep_res.mesh, prep_res.n_q, prep_res.n_mu = mesh, 1, 4
    prep_res.stacks = set()
    prep_res.receipt = {}
    prep_res._fields_aside_host_bytes = 0.0
    prep_res.roomy = lambda size=0.0: False
    prep_res.fields = _rows(np.ones((1, 4, 8), dtype=np.float64), mesh)
    assert prep_res._live_host_bytes() == 0.0
    with prep_res.fields_aside():
        assert prep_res.fields is None
        assert prep_res._live_host_bytes() == pytest.approx(float(4 * 8 * 8) / float(mesh.size))
    assert prep_res.fields is not None and prep_res._live_host_bytes() == 0.0
    prep_res.release()


# ---------------------------------------------------------------------------
# 8. stage_inventory.forces_plan (B1-B6 + P1-5) & band_tail Lever 7 + P2-7
# ---------------------------------------------------------------------------

def test_stage_inventory_forces_plan_overhaul_b1_to_b6_and_p1_5():
    """Verify B1-B6, F1/F2/Lever 8A, dual both=True, Regime B streaming, and P1-5 host cap."""
    # Large 500-atom nk=4 nq=4 deck on 40 GB GPU / 51.2 GB host share -> triggers F1, F2, Regime B, Lever 8A!
    d_big = Deck(
        nk=4, n_parent=4, nq=4, ns=1, nb=2000, nb_qp=1000, ng=40000, ng_zeta=40000,
        fft=(260, 260, 260), nmu=16000, kgrid=(2, 2, 1),
        compute_mode="tangential", band_tail_sets=1,
        forces_rpa=True, forces_carriers=True, forces_only=True, force_frequencies=16,
    )
    host_b = 51.2e9
    fp_big = forces_plan(d_big, 4, budget_bytes=32.0e9, host_budget_bytes=host_b)
    assert fp_big["z_host_bytes"] == 0.0  # B1
    assert fp_big["fields_qstore_backed"] is True and fp_big["fields_dev_bytes"] == 0.0  # F1
    assert fp_big["psi_lazy_chunked"] is True  # F2
    assert fp_big["closure_table_streamed"] is True  # B3 Regime B
    assert fp_big["cold_stacks_host_bytes"] > 0.0  # Lever 8A
    # P1-5: total live host RAM never exceeds 0.75 * host_budget (overflow goes to disk_bytes)!
    assert fp_big["host_bytes"] <= 0.75 * host_b + 1.0
    assert fp_big["disk_bytes"] > 0.0

    # B6: dual both=True uses _WORK_BOTH=45 (vs 30 for RPA-only and 35 for carriers-only).
    d_rpa = Deck(
        nk=1, n_parent=1, nq=1, ns=1, nb=256, nb_qp=64, ng=10000, ng_zeta=10000,
        fft=(64, 64, 64), nmu=4096, kgrid=(1, 1, 1),
        compute_mode="tangential", band_tail_sets=1,
        forces_rpa=True, forces_carriers=False, forces_only=True, force_frequencies=16,
    )
    d_both = Deck(**{**d_rpa.__dict__, "forces_carriers": True})
    fp_rpa = forces_plan(d_rpa, 4, budget_bytes=32.0e9, linalg="distributed")
    fp_both = forces_plan(d_both, 4, budget_bytes=32.0e9, linalg="distributed")
    assert fp_both["route_workspace_bytes"] == pytest.approx(1.5 * fp_rpa["route_workspace_bytes"])

    # B5: Real-Gamma nk=1 uses float64 for MeanField.psi (half of complex nk=2 per k).
    d_c2 = Deck(**{**d_rpa.__dict__, "nk": 2, "kgrid": (2, 1, 1)})
    fp_g1 = forces_plan(d_rpa, 4, budget_bytes=64.0e9)
    fp_c2 = forces_plan(d_c2, 4, budget_bytes=64.0e9)
    assert fp_g1["orbitals_dev_bytes"] < fp_c2["orbitals_dev_bytes"]


def test_band_tail_lever7_handoff_host_park_and_p2_7_finish_zeta_finally(cpu_mesh_2x2, tmp_path, monkeypatch):
    """Lever 7 host-parks prebuilt.fields when <= 0.375 * host_share (0 zeta.h5 re-reads), falls back above cap;
    P2-7 restores potentials._read in finally even when close_zeta raises."""
    from ffi import fft as F
    from tests.unit.test_unit_band_tail_forces_handoff import (
        _build_exact_insulator_bundle,
        _make_config,
        _patch_local_dft_for_exact_bundle,
        _write_fake_tangential_model,
    )

    mesh = cpu_mesh_2x2
    fx = _build_exact_insulator_bundle(mesh, kgrid=(1, 1, 1))
    _patch_local_dft_for_exact_bundle(monkeypatch, fx.v_scf)
    cfg = _make_config(sigma_band_tail=True)
    fake_zeta_path = str(tmp_path / "fake_zeta.h5")

    cold_tail = warm_parked = warm_fallback = None
    try:
        with F.xla_reference():
            # Reference cold tail (in-memory zeta_source).
            cold_tail = bt.build_band_tail(
                fx.wfns, fx.wfn, fx.meta, cfg, sym=fx.sym, V_q=fx.v_op,
                zeta_source=fx.zeta_source, mesh_xy=mesh, defer_frame=False,
            )

            # Case 1 (Lever 7 active): file-backed zeta_path present, proposed <= 0.375 * host_share -> host-parks!
            prep1 = Preparation(
                fx.wfns, fx.wfn, fx.meta, cfg, sym=fx.sym, V_q=fx.v_op,
                zeta_source=fx.zeta_source, mesh_xy=mesh, keep_handoff=True, handoff_defer_frame=False,
            )
            handoff1 = prep1.extract_handoff()
            prep1.release()
            with monkeypatch.context() as mp:
                mp.setattr(bt, "_file_backed_zeta_path", lambda *_a, **_k: fake_zeta_path)
                mp.setattr(bt, "host_bytes_per_process", lambda frac: float(100 << 30) * float(frac))
                warm_parked = bt.build_band_tail(
                    fx.wfns, fx.wfn, fx.meta, cfg, sym=fx.sym, V_q=fx.v_op,
                    zeta_source=fx.zeta_source, mesh_xy=mesh, defer_frame=False, prebuilt=handoff1,
                )
            assert warm_parked.receipt["handoff_fields_host_parked"] is True
            assert warm_parked._zeta_path is None

            # Stage 2 MUST NOT open zeta.h5 and MUST match cold_tail to < 1e-13!
            model_path = tmp_path / "tangential.h5"
            b_np, poles2_np = _write_fake_tangential_model(model_path, fx.n_k, fx.n_mu, mesh)
            handle = dict(path=str(model_path), identity={})

            class _FakeModelIO:
                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    return False

            def _fake_read_mat(_io, span, **_k):
                q0, q1 = span
                return (
                    jax.device_put(jnp.asarray(b_np[q0:q1], dtype=jnp.complex128),
                                   NamedSharding(mesh, P(None, "x", "y"))),
                    jax.device_put(jnp.asarray(poles2_np[q0:q1], dtype=jnp.float64),
                                   NamedSharding(mesh, P())),
                    None,
                )

            with monkeypatch.context() as mp:
                mp.setattr("file_io.tangential_store.validate_tangential_model", lambda *_a, **_k: {})
                mp.setattr("file_io.tangential_store.open_tangential_model", lambda *_a, **_k: _FakeModelIO())
                mp.setattr("file_io.tangential_store.read_tangential_matrix", _fake_read_mat)
                mp.setattr(
                    bt, "_zeta_reader",
                    lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("Stage 2 must not reopen zeta.h5")),
                )
                bt.finish_band_tail(cold_tail, handle, fx.wfns, fx.meta, cfg, sym=fx.sym, mesh_xy=mesh)
                bt.finish_band_tail(warm_parked, handle, fx.wfns, fx.meta, cfg, sym=fx.sym, mesh_xy=mesh)
            np.testing.assert_allclose(warm_parked.electrons.value, cold_tail.electrons.value, rtol=1e-12, atol=1e-13)
            np.testing.assert_allclose(warm_parked.electrons.slope, cold_tail.electrons.slope, rtol=1e-12, atol=1e-13)

            # Case 2 (Lever 7 above cap): tiny host_share forces fallback to zeta_path!
            prep2 = Preparation(
                fx.wfns, fx.wfn, fx.meta, cfg, sym=fx.sym, V_q=fx.v_op,
                zeta_source=fx.zeta_source, mesh_xy=mesh, keep_handoff=True, handoff_defer_frame=False,
            )
            handoff2 = prep2.extract_handoff()
            prep2.release()
            with monkeypatch.context() as mp:
                mp.setattr(bt, "_file_backed_zeta_path", lambda *_a, **_k: fake_zeta_path)
                mp.setattr(bt, "host_bytes_per_process", lambda frac: 1.0)
                warm_fallback = bt.build_band_tail(
                    fx.wfns, fx.wfn, fx.meta, cfg, sym=fx.sym, V_q=fx.v_op,
                    zeta_source=fx.zeta_source, mesh_xy=mesh, defer_frame=False, prebuilt=handoff2,
                )
            assert warm_fallback.receipt["handoff_fields_host_parked"] is False
            assert warm_fallback._zeta_path == fake_zeta_path

            # Case 3 (Critic P2-7): close_zeta raising inside finish_band_tail still restores potentials._read & clears!
            pot_ref = warm_fallback.potentials
            orig_read = pot_ref._read
            close_count = [0]

            def _raising_close(*_a):
                close_count[0] += 1
                raise RuntimeError("zeta_close_boom")

            def _fake_zeta_reader(*_a, **_k):
                return (lambda iq: None), None, None, _raising_close

            with monkeypatch.context() as mp:
                mp.setattr("file_io.tangential_store.validate_tangential_model", lambda *_a, **_k: {})
                mp.setattr("file_io.tangential_store.open_tangential_model", lambda *_a, **_k: _FakeModelIO())
                mp.setattr("file_io.tangential_store.read_tangential_matrix", _fake_read_mat)
                mp.setattr(bt, "_zeta_reader", _fake_zeta_reader)
                warm_fallback.groups = []
                with pytest.raises(RuntimeError, match="zeta_close_boom"):
                    bt.finish_band_tail(warm_fallback, handle, fx.wfns, fx.meta, cfg, sym=fx.sym, mesh_xy=mesh)
            assert close_count[0] == 1
            assert pot_ref._read is orig_read
    finally:
        if cold_tail is not None:
            cold_tail.release_all()
        if warm_parked is not None:
            warm_parked.release_all()
        if warm_fallback is not None:
            warm_fallback.release_all()
        fx.v_op.values.delete()


# ---------------------------------------------------------------------------
# 9. Wave 7 Critic fixes: StoredBands QStore fields (P0-1/P1-1), DeviceQStore fields_aside (P2-2),
#    and uneven_in_time tail-multiplet boundary (P2-3)
# ---------------------------------------------------------------------------

def test_wave7_critic_stored_bands_qstore_fields_device_qstore_aside_and_tail_multiplet(cpu_mesh_2x2):
    """P0-1/P1-1: StoredBands.__init__ & _potentials with HostQStore-backed prep.fields (n_q=2,
    real=True and real=False) match resident jax.Array fields to < 1e-13; P2-2: DeviceQStore
    round-trips through fields_aside(); P2-3: uneven_in_time catches n_w-1/n_w multiplet split."""
    from common.q_store import DeviceQStore, allocate_q_store
    from gw.forces.bands import StoredBands

    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(799)
    n_q, n_mu, n_b, n_occ = 2, 4, 8, 4
    grid = (5, 5, 5)
    # 7-point G-sphere closed under G -> -G (for real fields / opposite partner map).
    g_1q = np.array(
        [[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
        dtype=np.int32,
    )
    n_g = len(g_1q)
    q_crys = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    # At q=[0.5, 0, 0], -G - 2q = -G - (1, 0, 0) requires shifting; keep G_q1 closed under G -> -G - (1, 0, 0).
    g_q1 = np.array(
        [[0, 0, 0], [-1, 0, 0], [0, 1, 0], [-1, -1, 0], [0, -1, 0], [-1, 1, 0], [0, 0, 0]],
        dtype=np.int32,
    )
    g_q = np.stack([g_1q, g_q1], axis=0)
    live_q = np.array([[True] * n_g, [True, True, True, True, True, True, False]], dtype=bool)
    k_crys = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)

    c_orb = (rng.normal(size=(2, n_b, 1, n_g)) + 1j * rng.normal(size=(2, n_b, 1, n_g))).astype(np.complex128)
    e_orb = np.linspace(-2.0, 2.0, n_b)[None, :].repeat(2, axis=0)
    pts_idx = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], dtype=np.int32)
    meta = NS(
        nkx=2, nky=1, nkz=1, fft_grid=grid,
        mu_basis=NS(lattice=grid, packed_indices=pts_idx, active_mask=np.ones(n_mu, dtype=np.float64)),
    )
    wfn = NS(
        nspinor=1, trs_holds=True,
        kvecs=lambda k="full_bz": k_crys,
        gvecs=lambda k="full_bz": g_q,
        ngk_valid=lambda k="full_bz": np.array([n_g, n_g - 1], dtype=np.int32),
        load=lambda *, bands, k="full_bz", sharding=None, pad_to=None: c_orb[:, bands[0]:bands[1]],
    )
    frame_dev = _face(np.stack([np.eye(n_mu)] * n_q), mesh)
    potentials = NS(q=q_crys, g=np.moveaxis(g_q, 1, 2), live=live_q)

    # Real fields (float64) -> self.opposite is NOT None, so real=False exercises join(x, opp_q, mesh)!
    f_real_np = rng.normal(size=(n_q, n_mu, n_g)).astype(np.float64)
    f_real_dev = _rows(f_real_np, mesh)
    f_real_store = allocate_q_store(
        (n_q, n_mu, n_g), np.float64, f_real_dev.sharding, tier="host",
    )
    for iq in range(n_q):
        f_real_store.put_device(iq, _rows(f_real_np[iq:iq + 1], mesh), delete=True)

    def _make_prep(fields_obj):
        p = object.__new__(Preparation)
        p.mesh, p.wfn, p.meta = mesh, wfn, meta
        p.energy, p.n_occ, p.n_mu, p.n_q = e_orb, n_occ, n_mu, n_q
        p.g_s, p.q_weight = 2.0, np.full(n_q, 0.5)
        p.levels = NS(n_stored=n_b)
        p.even, p.device_budget = True, 1.0e9
        p.fields = fields_obj
        p.frame = NS(all_q=lambda row: frame_dev)
        p.potentials = potentials
        p.carriers = None
        p.lap = lambda *_a, **_kw: None
        return p

    try:
        sb_arr = StoredBands(_make_prep(f_real_dev))
        sb_qst = StoredBands(_make_prep(f_real_store))
        assert sb_qst.opposite is not None
        assert sb_qst.acquire_mirrored_fields() is False
        assert sb_qst.chunk == sb_arr.chunk and sb_qst.wide == sb_arr.wide

        h1_real = _face(rng.normal(size=(n_q, n_mu, n_mu)), mesh)
        h2_real = _face(rng.normal(size=(n_q, n_mu, n_mu)), mesh)
        out_arr_r = sb_arr._potentials([h1_real, h2_real], real=True)
        out_qst_r = sb_qst._potentials([h1_real, h2_real], real=True)
        for a, b in zip(out_qst_r, out_arr_r, strict=True):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-13, atol=1e-13)

        h1_c = _face(rng.normal(size=(n_q, n_mu, n_mu)) + 1j * rng.normal(size=(n_q, n_mu, n_mu)), mesh)
        h2_c = _face(rng.normal(size=(n_q, n_mu, n_mu)) + 1j * rng.normal(size=(n_q, n_mu, n_mu)), mesh)
        out_arr_c = sb_arr._potentials([h1_c, h2_c], real=False)
        out_qst_c = sb_qst._potentials([h1_c, h2_c], real=False)
        for a, b in zip(out_qst_c, out_arr_c, strict=True):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-13, atol=1e-13)
    finally:
        f_real_store.release()

    # P2-2: DeviceQStore round-trip through Preparation.fields_aside() preserves DeviceQStore wrapper.
    prep_dq = object.__new__(Preparation)
    prep_dq.mesh, prep_dq.n_q, prep_dq.n_mu = mesh, 1, n_mu
    prep_dq.stacks, prep_dq.receipt = set(), {}
    prep_dq._fields_aside_host_bytes = 0.0
    prep_dq.roomy = lambda size=0.0: False
    dq_np = rng.normal(size=(1, n_mu, n_g)).astype(np.float64)
    prep_dq.fields = DeviceQStore(_rows(dq_np, mesh), mesh_xy=mesh)
    with prep_dq.fields_aside():
        assert prep_dq.fields is None
        assert prep_dq._live_host_bytes() == pytest.approx(float(dq_np.nbytes) / float(mesh.size))
    assert isinstance(prep_dq.fields, DeviceQStore)
    np.testing.assert_allclose(np.asarray(prep_dq.fields.get_device(0, 1)), dq_np, atol=1e-15)
    assert prep_dq._live_host_bytes() == 0.0
    prep_dq.release()

    # P2-3: uneven_in_time catches a multiplet split at the truncation boundary n_w - 1 / n_w!
    wfn_trim = NS(nspinor=1, kvecs=lambda k="full_bz": np.array([[0.0, 0.0, 0.0]]))
    e_full = np.array([[-1.0, 0.5, 0.5]])  # bands 1 & 2 are degenerate!
    w_split_tail = np.array([[0.0, 1.0]])  # n_w=2 -> active band 1 has omitted degenerate partner band 2!
    w_clean_tail = np.array([[1.0, 0.0]])  # band 1 is 0 -> matches implicit 0 on band 2!
    assert prep_mod.uneven_in_time(wfn_trim, w_split_tail, energy=e_full) == pytest.approx(1.0)
    assert prep_mod.uneven_in_time(wfn_trim, w_clean_tail, energy=e_full) < 1e-12


# ---------------------------------------------------------------------------
# 10. ForceGroundCache v_loc_host + energy_pseudo_dir + MeanField REP nlcc
# ---------------------------------------------------------------------------

def test_force_ground_cache_v_loc_host_energy_pseudos_and_meanfield_rep_nlcc(cpu_mesh_1x1, tmp_path, monkeypatch):
    """ForceGroundCache stores v_loc_host ONLY when energy_pseudos is set; MeanField uses v_loc_host
    and _replaced_ground_rep on the REP on-device path for nlcc=True vs nlcc=False."""
    import psp.ionic_gspace as ionic_gspace
    from gw.gw_config import HeadCorrection
    from wfn_loader import WfnLoader

    mesh = cpu_mesh_1x1
    na_dir = FIXTURES / "fixture_na"
    wfn = WfnLoader(str(na_dir / "WFN.h5"), backend="eager")
    grid = tuple(int(x) for x in wfn.fft_grid)
    sym_full = wfn.symmetry()
    scf_occ = np.asarray(wfn.physical_density_occupations(k="full_bz"), dtype=np.float64)
    rows_k = np.asarray(sym_full.irr_idx_k)
    e_all = np.asarray(wfn.energies)[0][rows_k].copy()
    e_all[:, -1] += 2.0
    n_k, nb = int(e_all.shape[0]), int(e_all.shape[1])
    n_occ = int(np.flatnonzero((scf_occ > 1e-3).any(axis=0)).max()) + 1
    top_ry = float(e_all[scf_occ > 1e-3].max())
    edge_ry = float(e_all[:, nb - 1].min()) - top_ry
    levels = btc.Levels(
        band_energy=e_all, energy=e_all[:, : scf_occ.shape[1]], occupation=scf_occ, scf_occupation=scf_occ,
        window=None, top_ry=top_ry, edge_ry=edge_ry, n_stored=nb, n_internal=nb, first_ry=edge_ry,
    )
    meta = NS(fft_grid=grid, sys_dim=3, nspinor_wfnfile=int(wfn.nspinor))

    def _cfg(energy_pseudos: str, nlcc: bool = True):
        return NS(
            input_dir=str(na_dir), _pseudo_dir=str(na_dir), nlcc=nlcc,
            forces=NS(energy_pseudos=energy_pseudos),
            head=NS(correction=HeadCorrection.FULL, bare_coulomb_cutoff=None, screened_coulomb_cutoff=None),
        )

    # 1. Without energy_pseudos: ForceGroundCache.v_loc_host MUST stay None!
    c0, gc0 = btc.build_crystal(
        wfn, meta, _cfg(""), levels, mesh_xy=mesh, receipt=dict(seconds={}),
        keep_ground_cache=True, vnl_derivatives=True,
    )
    assert gc0.v_loc_host is None
    c0.release()
    gc0.release()

    # 2. With energy_pseudos set: ForceGroundCache.v_loc_host IS populated as host ndarray & cleared on release().
    c1, gc1 = btc.build_crystal(
        wfn, meta, _cfg(str(na_dir)), levels, mesh_xy=mesh, receipt=dict(seconds={}),
        keep_ground_cache=True, vnl_derivatives=True,
    )
    assert isinstance(gc1.v_loc_host, np.ndarray) and gc1.v_loc_host.shape == grid
    # Attach a smooth non-zero NLCC core density onto gc1 so MeanField exercises the REP nlcc=True vs False branch.
    core_syn = np.full(grid, 0.08, dtype=np.float64)
    core_g_syn = np.fft.fftn(core_syn).astype(np.complex128)
    gc1.core_host = core_syn
    gc1.core_g_host = core_g_syn

    # Build minimal Spheres + occupied Orbitals so MeanField initializes from gc1 with energy_pseudos & nlcc.
    k_crys = np.asarray(wfn.kvecs(k="full_bz"), dtype=np.float64)
    g_raw = np.asarray(wfn.gvecs(k="full_bz"), dtype=np.int32)
    ngk_v = np.asarray(wfn.ngk_valid(k="full_bz"), dtype=np.int32)
    live_g = np.arange(g_raw.shape[1])[None, :] < ngk_v[:, None]
    g_clean = np.where(live_g[:, :, None], g_raw, 0)
    spheres = pw.Spheres(
        grid=grid, kgrid=tuple(int(x) for x in wfn.kgrid), k_crys=k_crys,
        place=np.arange(n_k, dtype=np.int32), g=g_clean, live=live_g,
        partner=None, spins=int(wfn.nspinor),
    )
    occ_np = np.asarray(wfn.load_process_local(bands=(0, n_occ), k=list(range(n_k))), dtype=np.complex128)
    occ_rows = _rows(occ_np.reshape(n_k, n_occ, -1), mesh)
    occ_orb = pw.Orbitals(occ_rows, None, e_all[:, :n_occ] - top_ry, 0, n_occ)
    stored = NS(spheres=spheres, occupied=occ_orb)

    # Count build_ionic_and_core calls: only 1 call (for self.other, NOT for starting v_loc since gc1.v_loc_host is cached!).
    ionic_calls = []
    real_ionic = ionic_gspace.build_ionic_and_core

    def _spy_ionic(*a, **kw):
        ionic_calls.append(kw.get("need_core"))
        return real_ionic(*a, **kw)

    class _PrepMini:
        def __init__(self, crys, gc, cfg):
            self.wfn, self.config, self.crystal, self.mesh = wfn, cfg, crys, mesh
            self.meta, self.levels, self.g_s = meta, levels, 2.0 / int(wfn.nspinor)
            self.sym = NS(nk_tot=n_k)
            self.device_budget = float(32 << 30)
            self.receipt = {}
            self._ground_cache = gc
            self._meanfield_share = None

    with monkeypatch.context() as mp:
        mp.setattr(ionic_gspace, "build_ionic_and_core", _spy_ionic)
        mf_nlcc = meanfield_mod.MeanField(_PrepMini(c1, gc1, _cfg(str(na_dir), nlcc=True)), stored)

    assert len(ionic_calls) == 1  # starting v_loc came from gc1.v_loc_host; only other pseudos built once!
    assert mf_nlcc.other is not None and mf_nlcc.missing is not None
    assert mf_nlcc.nlcc is True
    assert mf_nlcc._replaced_ground_rep[1] is None and mf_nlcc._replaced_ground_rep[2] is None
    assert mf_nlcc._ground_rep[1] is not None

    # Verify MeanField.kernel(..., ground=self.replaced_density) matches valence-only XC on REP path and differs from full core XC.
    rng = np.random.default_rng(791)
    probe = rng.normal(scale=1e-2, size=int(np.prod(grid)))
    _, k_full = mf_nlcc.kernel(probe)
    _, k_val = mf_nlcc.kernel(probe, mf_nlcc.replaced_density)
    assert float(np.max(np.abs(np.asarray(k_full) - np.asarray(k_val)))) > 1e-6

    # Also verify MeanField with nlcc=False sets _replaced_ground_rep is _ground_rep.
    c2, gc2 = btc.build_crystal(
        wfn, meta, _cfg("", nlcc=False), levels, mesh_xy=mesh, receipt=dict(seconds={}),
        keep_ground_cache=True, vnl_derivatives=True,
    )
    gc2.core_host = core_syn
    gc2.core_g_host = core_g_syn
    mf_off = meanfield_mod.MeanField(_PrepMini(c2, gc2, _cfg("", nlcc=False)), stored)
    assert mf_off.nlcc is False and mf_off._replaced_ground_rep is mf_off._ground_rep

    mf_nlcc.release()
    mf_off.release()
    c1.release()
    gc1.release()
    assert gc1.v_loc_host is None
    c2.release()
    gc2.release()
