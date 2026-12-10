"""Wave 24B unit and parity test suite (P=4 CPU):
- 3-tier Route-G planner transitions (resident / host / host_passes / CPU device_passes)
  and CPU ZStore RAM guard, including the 80 Ry nb=20,032 P=16 deck.
- Multi-device load_parent_psi_G(placement='host', store_conj=...) + ParentPsiG helpers.
- make_route_g_kernel Tier 1 vs Tier 2 (io_callback) across fft_close=True/False,
  L==R / L!=R (2-phase scan), ns=1/2/4, circular current basis, n_pc<n_src, and nb_cap cap.
- Tier 1 vs Tier 3 (M=2, M=3, pass boundary inside degenerate multiplet, R_1==L,
  host & disk ZStore, host_passes & device_passes, zeta_nband < b4_full, symmetric L==R,
  1x WFN read count, and IBZ == nosym invariance).
- Bispinor dual-pass Tier 2 shared 4-spinor host tiles (ns_charge=2 and LARGE_BLOCK_LIFT).
- 1-q QHostSpill ZetaG._contract_v_face (with & without zeta_io, host & disk ZStore)
  and _factor_c_q_face parity (< 1e-13).
- Unified Hartree on_chunk retention parity vs _gslot_to_band_hartree_kernel (< 1e-14)
  with placement='host' (zero device psi_G).
"""
from __future__ import annotations

import contextlib
from types import SimpleNamespace

# Import runtime BEFORE numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(autouse=True)
def _kconv_xla_fallback_on_ffiless_cpu():
    """Use native kconv when available; fall back to xla_reference on FFI-less CPU."""
    from ffi import fft as ffi_fft
    use_xla = False
    if jax.devices()[0].platform == "cpu":
        try:
            from ffi.common import ffi_loader
            ok, _ = ffi_loader.probe_target("lorrax_mklfft_flat_k", "cpu")
            use_xla = not ok
        except Exception:
            use_xla = True
    ctx = ffi_fft.xla_reference() if use_xla else contextlib.nullcontext()
    with ctx:
        yield


def _mesh2x2() -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip(f"needs 4 devices (2x2 mesh), got {devs.size}")
    return Mesh(devs[:4].reshape(2, 2), ("x", "y"))


def _rand_c128(rng, shape):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)


# ---------------------------------------------------------------------------
# 1. Planner 3-tier transitions & CPU ZStore RAM guard
# ---------------------------------------------------------------------------


def test_planner_3tier_transitions_80ry_deck_and_cpu_zstore_guard():
    from gw.gflat_memory_model import log_mubatch_plan, plan_zeta_route_g
    from gw.gw_init import should_spill_parent_psi_during_cct

    mesh16 = SimpleNamespace(shape={"x": 4, "y": 4}, size=16)

    # 1a. Small deck stays Tier 1 ('resident')
    meta_small = SimpleNamespace(
        nk_tot=8, nspinor=1, n_rmu=128, n_rmu_padded=128, fft_grid=(16, 16, 16))
    p_t1 = plan_zeta_route_g(
        meta=meta_small, mesh_xy=mesh16, n_q_selected=4, ngkmax=400,
        psi_ngkmax=200, fit_nb=64, fit_nb_left=16, n_col=64, n_s=16,
        budget_gb=66.0, n_parent=4, factor_on_face=True,
        host_budget_bytes=51.2e9, backend="CUDA",
    )
    assert p_t1.source == "resident"
    assert p_t1.n_r_passes == 1
    assert p_t1.r_pass_bands == 0
    assert p_t1.psi_host_bytes == 0.0
    assert "conj ψ(G) slice (resident)" in p_t1.breakdown

    # 1b. Medium-large GPU deck: PsiG exceeds Tier 1 budget headroom, fits 0.85*host -> Tier 2 ('host')
    # PsiG = 7 * 9088 * 2 * ceil(200000/16) * 16 = 25.45 GB/rank
    meta_t2 = SimpleNamespace(
        nk_tot=12, nspinor=2, n_rmu=8000, n_rmu_padded=8000, fft_grid=(64, 64, 120))
    p_t2 = plan_zeta_route_g(
        meta=meta_t2, mesh_xy=mesh16, n_q_selected=7, ngkmax=40_000,
        psi_ngkmax=200_000, fit_nb=9088, fit_nb_left=300, n_col=1200, n_s=80,
        budget_gb=30.0, psi_face_bytes=2.0e9, n_parent=7, orbit_width=4,
        factor_on_face=True, host_budget_bytes=51.2e9, backend="CUDA",
    )
    p_t1_forced = plan_zeta_route_g(
        meta=meta_t2, mesh_xy=mesh16, n_q_selected=7, ngkmax=40_000,
        psi_ngkmax=200_000, fit_nb=9088, fit_nb_left=300, n_col=1200, n_s=80,
        budget_gb=30.0, psi_face_bytes=2.0e9, n_parent=7, orbit_width=4,
        factor_on_face=True, host_budget_bytes=51.2e9, backend="CUDA",
        force_source="resident",
    )
    assert p_t2.source == "host"
    assert p_t2.n_r_passes == 1
    assert p_t2.psi_host_bytes > 20e9
    assert p_t2.hwm_bytes < p_t1_forced.hwm_bytes - 15e9
    assert "psi(G) H2D stream" in p_t2.transfer
    assert "host ψ(G)" in p_t2.format()

    # 1c. Motivating 80 Ry nb=20,032 P=16 deck (Perlmutter 80 GB A100 / 256 GB node) -> Tier 3
    meta_80ry = SimpleNamespace(
        nk_tot=12, nspinor=2, n_rmu=20_000, n_rmu_padded=20_000, fft_grid=(128, 128, 160))
    p_80ry = plan_zeta_route_g(
        meta=meta_80ry, mesh_xy=mesh16, n_q_selected=7, ngkmax=70_000,
        psi_ngkmax=250_000, fit_nb=20_032, fit_nb_left=500, n_col=2800, n_s=110,
        budget_gb=66.0, psi_face_bytes=11.2e9, n_parent=7, orbit_width=6,
        factor_on_face=True, host_budget_bytes=51.2e9, backend="CUDA",
    )
    assert p_80ry.source == "host_passes"
    assert p_80ry.n_r_passes == 2
    assert p_80ry.r_pass_bands > 0
    assert p_80ry.hwm_bytes <= 66.0e9
    zstore_host_used = p_80ry.store_bytes if p_80ry.placement == "host" else 0.0
    assert p_80ry.psi_host_bytes + zstore_host_used <= 51.2e9
    assert p_80ry.placement == "host"
    assert "psi(G) H2D stream" in p_80ry.transfer
    assert "passes" in p_80ry.format()
    log_mubatch_plan(p_80ry, summary=False)
    log_mubatch_plan(p_80ry, summary=True, fit="charge")

    # Huge ZStore (> 50% host_budget) in Tier 3 moves ZStore to 'disk' automatically
    p_80ry_disk = plan_zeta_route_g(
        meta=meta_80ry, mesh_xy=mesh16, n_q_selected=7, ngkmax=250_000,
        psi_ngkmax=250_000, fit_nb=20_032, fit_nb_left=500, n_col=2800, n_s=110,
        budget_gb=66.0, psi_face_bytes=11.2e9, n_parent=7, orbit_width=6,
        factor_on_face=True, host_budget_bytes=51.2e9, backend="CUDA",
    )
    assert p_80ry_disk.source == "host_passes"
    assert p_80ry_disk.placement == "disk"
    assert p_80ry_disk.psi_host_bytes <= 51.2e9

    # 1d. CPU backend NEVER selects Tier 2 ('host'); jumps directly to Tier 3 ('device_passes')
    p_cpu_t3 = plan_zeta_route_g(
        meta=meta_80ry, mesh_xy=mesh16, n_q_selected=7, ngkmax=70_000,
        psi_ngkmax=250_000, fit_nb=20_032, fit_nb_left=500, n_col=2800, n_s=110,
        budget_gb=60.0, psi_face_bytes=8.0e9, n_parent=7, orbit_width=6,
        factor_on_face=True, host_budget_bytes=200.0e9, backend="cpu",
    )
    assert p_cpu_t3.source == "device_passes"
    assert p_cpu_t3.n_r_passes >= 2
    assert p_cpu_t3.psi_host_bytes == 0.0
    assert "conj ψ(G) slice (device_passes)" in p_cpu_t3.breakdown

    # 1e. CPU ZStore RAM guard: caps host_budget to max(0, target - hwm_without_store)
    p_cpu_guard = plan_zeta_route_g(
        meta=meta_t2, mesh_xy=mesh16, n_q_selected=7, ngkmax=250_000,
        psi_ngkmax=20_000, fit_nb=256, fit_nb_left=64, n_col=800, n_s=60,
        budget_gb=12.0, psi_face_bytes=2.0e9, n_parent=7, orbit_width=2,
        factor_on_face=True, host_budget_bytes=500.0e9, backend="cpu",
    )
    assert p_cpu_guard.host_budget_bytes <= max(0.0, p_cpu_guard.target_bytes - p_cpu_guard.hwm_bytes) + 1.0
    if p_cpu_guard.store_bytes > max(0.0, p_cpu_guard.target_bytes - p_cpu_guard.hwm_bytes):
        assert p_cpu_guard.placement == "disk"

    # 1f. CPU CCT spill guard disables spill when backend='cpu'
    assert should_spill_parent_psi_during_cct(18e9, 12e9, 4e9, 40e9, backend="cpu") is False
    assert should_spill_parent_psi_during_cct(18e9, 12e9, 4e9, 40e9, backend="CUDA") is True


# ---------------------------------------------------------------------------
# 2. Synthetic periodic WFN + SymMaps + Route-G test fixture (P=4 CPU)
# ---------------------------------------------------------------------------


def _build_periodic_route_g_fixture(
    mesh: Mesh,
    *,
    ns: int = 1,
    nb_tot: int = 12,
    nb_l: int = 4,
    with_sym: bool = True,
    fft_grid: tuple[int, int, int] = (4, 4, 4),
    kgrid: tuple[int, int, int] = (2, 2, 1),
    seed: int = 2401,
    degenerate_pair_at: int | None = None,
):
    """Build a self-consistent periodic mock WFN, SymMaps, PackedCentroidBasis,
    and CentroidKUnfoldPlan with optional inversion symmetry (nk_ibz < nk_full).
    """
    from common.centroid_basis import PackedCentroidBasis
    from common.wfn_layout import band_sphere_spec
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from runtime.padding import padded_axis, spec_divisor
    from symmetry_maps import SymMaps, bgw_integer_q_to_fractional

    rng = np.random.default_rng(seed)
    nkx, nky, nkz = kgrid
    nk_full = nkx * nky * nkz
    nx, ny, nz = fft_grid
    n_rtot = nx * ny * nz

    # Full-BZ k-points in C-order.
    k_full = np.stack(np.unravel_index(np.arange(nk_full), kgrid), axis=-1) / np.asarray(kgrid, np.float64)

    # Symmetry group: identity + inversion (S = -I) when with_sym=True on (3, 2, 1) or (2, 2, 1).
    if with_sym:
        # Use a 2-op spatial group: E and C2z (maps (kx,ky,kz)->(-kx,-ky,kz)) so
        # for kgrid=(3,2,1), nk_full=6 folds to nk_ibz=4 (strictly < nk_full!).
        S0 = np.eye(3, dtype=np.int32)
        S1 = np.diag([-1, -1, 1]).astype(np.int32)
        sym_mats = np.stack([S0, S1], axis=0)
        sym_taus = np.zeros((2, 3), dtype=np.float64)
        n_sym = 2
    else:
        sym_mats = np.eye(3, dtype=np.int32)[None]
        sym_taus = np.zeros((1, 3), dtype=np.float64)
        n_sym = 1

    # Select IBZ representatives under sym_mats (with trs_holds=False so spatial ops are exercised cleanly).
    ibz_rows = []
    seen = set()
    for ik in range(nk_full):
        if ik in seen:
            continue
        ibz_rows.append(ik)
        k_int = np.array(np.unravel_index(ik, kgrid), dtype=np.int64)
        for s in range(n_sym):
            k_img = (sym_mats[s].T @ k_int) % np.array(kgrid, dtype=np.int64)
            seen.add(int(np.ravel_multi_index(k_img, kgrid)))
    ibz_rows = np.asarray(ibz_rows, dtype=np.int32)
    k_ibz = k_full[ibz_rows]
    nk_ibz = int(k_ibz.shape[0])

    # Build a common C2z-closed G-vector sphere for the zeta q-space cylinder (|G|^2 <= 2).
    miller_q = np.stack(np.meshgrid(
        np.arange(-1, 2), np.arange(-1, 2), np.arange(-1, 2), indexing="ij"
    ), axis=-1).reshape(-1, 3).astype(np.int32)
    g_sphere = np.asarray(
        [g for g in miller_q if int(g[0] ** 2 + g[1] ** 2 + g[2] ** 2) <= 2], dtype=np.int32
    )
    ngk_q = int(g_sphere.shape[0])
    box_single = np.ravel_multi_index(np.mod(g_sphere, fft_grid).T, fft_grid).astype(np.int32)

    # Build true Euclidean kinetic-energy spheres |k + G|^2 <= 2.0 per k-point so
    # S^T(k_p + G) = k_c + G' is strictly closed under Umklapp for arbitrary kgrids!
    miller_wfn = np.stack(np.meshgrid(
        np.arange(-2, 3), np.arange(-2, 3), np.arange(-1, 2), indexing="ij"
    ), axis=-1).reshape(-1, 3).astype(np.int32)
    N_box = int(np.prod(fft_grid))
    per_k_g = []
    for k in k_full:
        kg = k[None, :] + miller_wfn.astype(np.float64)
        mask = np.sum(kg * kg, axis=1) <= 2.0 + 1e-9
        per_k_g.append(miller_wfn[mask])
    ngk_full = np.asarray([len(g) for g in per_k_g], dtype=np.int32)
    ngk = int(ngk_full.max())
    gvec_full = np.zeros((nk_full, ngk, 3), dtype=np.int32)
    box_full = np.full((nk_full, ngk), N_box, dtype=np.int32)
    for ik, gk in enumerate(per_k_g):
        n_i = len(gk)
        gvec_full[ik, :n_i] = gk
        box_full[ik, :n_i] = np.ravel_multi_index(np.mod(gk, fft_grid).T, fft_grid).astype(np.int32)
    box_ibz = box_full[ibz_rows].copy()
    gvec_ibz = gvec_full[ibz_rows].copy()
    ngk_ibz = ngk_full[ibz_rows].copy()

    wfn_stub = SimpleNamespace(
        kpoints=k_ibz,
        kgrid=kgrid,
        fft_grid=fft_grid,
        nspin=1,
        nspinor=min(ns, 2) if ns == 4 else ns,
        n_sym=n_sym,
        ntran=n_sym,
        sym_matrices=sym_mats,
        sym_translations=sym_taus,
        translations=sym_taus,
        bvec=np.eye(3, dtype=np.float64),
        blat=1.0,
        avec=np.eye(3, dtype=np.float64),
        alat=1.0,
        celvol=1.0,
        bdot=np.eye(3, dtype=np.float64),
        adot=np.eye(3, dtype=np.float64),
        nbands=nb_tot,
        nk=nk_ibz,
        nkpts=nk_ibz,
        trs_holds=False,
    )
    sym = SymMaps(wfn_stub)

    # C2z-closed set of centroids on fft_grid (orbit-closed under sym!).
    cent_set = set()
    for pt in [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0), (0, 0, 1), (1, 0, 1), (2, 1, 2), (1, 2, 1)]:
        p_arr = np.asarray(pt, dtype=np.int64) % np.asarray(fft_grid, dtype=np.int64)
        cent_set.add(tuple(int(v) for v in p_arr))
        for s in range(n_sym):
            img = (sym_mats[s] @ p_arr) % np.asarray(fft_grid, dtype=np.int64)
            cent_set.add(tuple(int(v) for v in img))
    cidx = np.asarray(sorted(cent_set), dtype=np.int32)
    n_rmu = int(cidx.shape[0])

    basis = PackedCentroidBasis.build(cidx, sym, fft_grid, mesh)
    n_rmu_padded = int(basis.n_packed)
    k_unfold_plan = build_centroid_k_unfold_plan(
        sym, cidx, fft_grid, mesh, nspinor=ns,
        parent_k_frac=k_ibz, layout=basis.layout,
    )

    # Generate parent wavefunctions psi_ibz(nk_ibz, nb_tot, ns, ngk) with exact pad zeroing.
    psi_ibz = _rand_c128(rng, (nk_ibz, nb_tot, ns, ngk)) / np.sqrt(ngk * nb_tot * ns)
    for p_idx in range(nk_ibz):
        psi_ibz[p_idx, :, :, int(ngk_ibz[p_idx]):] = 0.0
    if degenerate_pair_at is not None and 0 < degenerate_pair_at < nb_tot:
        # Mix bands (degenerate_pair_at - 1, degenerate_pair_at) with a random unitary
        # to simulate an arbitrary gauge inside a degenerate multiplet split across a pass!
        theta = 0.73
        u2 = np.array([[np.cos(theta), np.sin(theta) * np.exp(0.4j)],
                       [-np.sin(theta) * np.exp(-0.4j), np.cos(theta)]], dtype=np.complex128)
        b_a, b_b = degenerate_pair_at - 1, degenerate_pair_at
        pair = np.stack([psi_ibz[:, b_a], psi_ibz[:, b_b]], axis=1)
        rot = np.einsum('ij,kjsg->kisg', u2, pair)
        psi_ibz[:, b_a], psi_ibz[:, b_b] = rot[:, 0], rot[:, 1]

    # Build exact symmetry-unfolded full-BZ wavefunctions for IBZ == nosym testing!
    from isdf.zeta_mubatch import typed_child_G_tables
    pslot_chk, phase_chk, anti_chk = typed_child_G_tables(
        k_unfold_plan, fft_grid=fft_grid, lattice=k_unfold_plan.lattice,
        sphere_par=box_ibz, gvec_child=gvec_full, ngk_child=ngk_full, k_child=k_full,
    )
    U_full = np.asarray(k_unfold_plan.spin_action_full, dtype=np.complex128)
    psi_full = np.zeros((nk_full, nb_tot, ns, ngk), dtype=np.complex128)
    for k in range(nk_full):
        p_idx = int(k_unfold_plan.irr_idx[k])
        n_live = int(ngk_full[k])
        c_p = psi_ibz[p_idx][:, :, pslot_chk[k, :n_live]] * phase_chk[k, :n_live][None, None, :]
        if anti_chk[k]:
            c_p = np.conj(c_p)
        psi_full[k, :, :, :n_live] = np.einsum('ab,nbg->nag', U_full[k], c_p)

    # Mock WfnLoader that counts EVERY band read per call.
    class _MockWfn:
        def __init__(self, psi_data, k_data, box_data, gvec_data, ngk_data):
            self._psi = psi_data
            self._k = k_data
            self._box = box_data
            self._gvec = gvec_data
            self._ngk = ngk_data
            self.nkpts = int(psi_data.shape[0])
            self.nbands = int(psi_data.shape[1])
            self.nspinor = int(psi_data.shape[2])
            self.ngkmax = int(psi_data.shape[3])
            self.fft_grid = fft_grid
            self.kgrid = kgrid
            self.translations = sym_taus
            self.bvec = np.eye(3, dtype=np.float64)
            self.bdot = np.eye(3, dtype=np.float64)
            self._filename = "/virtual/mock_wfn.h5"
            self.read_calls = []
            self.band_read_counts = np.zeros((self.nbands,), dtype=np.int64)

        def box_index(self, *, k="ibz"):
            if k == "full_bz":
                return box_full.copy()
            return self._box.copy()

        def kvecs(self, *, k="ibz"):
            if k == "full_bz":
                return k_full.copy()
            return self._k.copy()

        def gvecs(self, *, k="full_bz"):
            if k == "full_bz":
                return gvec_full.copy()
            return self._gvec.copy()

        def ngk_valid(self, *, k="full_bz"):
            if k == "full_bz":
                return ngk_full.copy()
            return self._ngk.copy()

        def release_read_staging(self):
            return None

        def load(self, *, bands, k="ibz", sharding=None, **_kw):
            b0, b1 = int(bands[0]), int(bands[1])
            self.read_calls.append((b0, b1))
            b1_eff = min(b1, self.nbands)
            if b1_eff > b0:
                self.band_read_counts[b0:b1_eff] += 1
            src = self._psi if k == "ibz" else psi_full
            sub = src[:, b0:b1_eff]
            sp = band_sphere_spec() if sharding is None else sharding
            p_div = int(spec_divisor(mesh, sp, axis=1))
            npad = int(padded_axis(max(1, b1 - b0), p_div, name="b").carrier)
            if npad > sub.shape[1]:
                sub = np.pad(sub, ((0, 0), (0, npad - sub.shape[1]), (0, 0), (0, 0)))
            return jax.make_array_from_callback(
                sub.shape, NamedSharding(mesh, sp), lambda idx: sub[idx])

    wfn_ibz = _MockWfn(psi_ibz, k_ibz, box_ibz, gvec_ibz, ngk_ibz)
    meta = SimpleNamespace(
        nk_tot=nk_full, nspinor=ns, n_rmu=n_rmu, n_rmu_padded=n_rmu_padded,
        fft_grid=fft_grid, kgrid=kgrid, mu_basis=basis,
        b_id_0=0, b_id_3=nb_l, b_id_4=nb_tot, b_id_4_user=nb_tot,
        sys_dim=3, cell_volume=1.0,
    )

    # Per-q zeta sphere (same G-sphere on every stored q for clean exact testing).
    q_sel_ibz = np.asarray(sym.q_irr_full_idx, dtype=np.int32)
    q_frac_ibz = bgw_integer_q_to_fractional(sym.q_irr_kgrid_int, kgrid)
    Q_ibz = int(q_sel_ibz.shape[0])
    gvec_comp_ibz = np.broadcast_to(g_sphere.T[None], (Q_ibz, 3, ngk_q)).copy()
    ngk_per_q_ibz = np.full((Q_ibz,), ngk_q, dtype=np.int32)
    sphere_idx_ibz = np.broadcast_to(box_single[None], (Q_ibz, ngk_q)).copy()

    return SimpleNamespace(
        wfn=wfn_ibz, sym=sym, meta=meta, cidx=cidx, basis=basis,
        k_unfold_plan=k_unfold_plan, k_full=k_full, k_ibz=k_ibz,
        psi_ibz=psi_ibz, psi_full=psi_full, g_sphere=g_sphere, box_single=box_single,
        q_sel_ibz=q_sel_ibz, q_frac_ibz=q_frac_ibz, gvec_comp_ibz=gvec_comp_ibz,
        ngk_per_q_ibz=ngk_per_q_ibz, sphere_idx_ibz=sphere_idx_ibz,
    )


# ---------------------------------------------------------------------------
# 3. Multi-device load_parent_psi_G(placement='host', store_conj=...)
# ---------------------------------------------------------------------------


def test_load_parent_psi_G_multidevice_host_and_store_conj():
    from common.psi_G_store import load_parent_psi_G

    mesh = _mesh2x2()
    fx = _build_periodic_route_g_fixture(mesh, ns=2, nb_tot=12, nb_l=4, with_sym=True, seed=2402)

    p_dev = load_parent_psi_G(
        wfn=fx.wfn, mesh_xy=mesh, meta=fx.meta, band_range=(0, 12), band_chunk=4,
        centroid_indices=fx.cidx, placement="device", store_band_range=(2, 10),
        k_domain="ibz", print_fn=lambda *_a: None,
    )
    p_host = load_parent_psi_G(
        wfn=fx.wfn, mesh_xy=mesh, meta=fx.meta, band_range=(0, 12), band_chunk=4,
        centroid_indices=fx.cidx, placement="host", store_conj=False,
        store_band_range=(2, 10), k_domain="ibz", print_fn=lambda *_a: None,
    )
    p_conj = load_parent_psi_G(
        wfn=fx.wfn, mesh_xy=mesh, meta=fx.meta, band_range=(0, 12), band_chunk=4,
        centroid_indices=fx.cidx, placement="host", store_conj=True,
        store_band_range=(2, 10), k_domain="ibz", print_fn=lambda *_a: None,
    )

    assert p_host.psi_G is None
    assert p_host.host_tile is None  # 4 local devices -> host_tiles dict
    assert isinstance(p_host.host_tiles, dict) and len(p_host.host_tiles) == 4
    assert p_host.conjugated is False
    assert p_conj.conjugated is True
    assert p_host.global_shape(mesh) == tuple(p_dev.psi_G.shape)
    assert p_conj.global_shape(mesh) == tuple(p_dev.psi_G.shape)

    # Reassemble host_tiles in rank order p = x * py + y along G axis.
    dev_arr = np.asarray(p_dev.psi_G)
    host_cat = np.concatenate(
        [p_host.host_tiles[(x, y)] for x in range(2) for y in range(2)], axis=-1)
    conj_cat = np.concatenate(
        [p_conj.host_tiles[(x, y)] for x in range(2) for y in range(2)], axis=-1)
    np.testing.assert_array_equal(host_cat, dev_arr)
    np.testing.assert_array_equal(conj_cat, np.conj(dev_arr))
    np.testing.assert_allclose(np.asarray(p_host.faces[0]), np.asarray(p_dev.faces[0]), rtol=1e-14, atol=1e-14)

    p_host.release()
    p_conj.release()
    assert len(p_host.host_tiles) == 0
    assert len(p_conj.host_tiles) == 0


# ---------------------------------------------------------------------------
# 4. Route-G kernel Tier 1 vs Tier 2 (io_callback) & nb_cap psi_per_band cap
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", [
    dict(name="scalar_asym_fftclose", ns=1, equal_win=False, fft_close=True, vertices=(0,), circular=False, n_pc=1),
    dict(name="soc_asym_non_fftclose", ns=2, equal_win=False, fft_close=False, vertices=(0,), circular=False, n_pc=1),
    dict(name="soc_sym_eqwin", ns=2, equal_win=True, fft_close=True, vertices=(0,), circular=False, n_pc=2),
    dict(name="bispinor_circular_currents", ns=4, equal_win=False, fft_close=True, vertices=(1, 2, 3), circular=True, n_pc=1),
])
def test_route_g_kernel_tier1_vs_tier2_io_callback_parity(case):
    from common.collectives import device_put_process_local
    from common.gamma_matrices import current_fit_terms
    from common.psi_G_store import load_parent_psi_G
    from common.wfn_transforms import psi_cylinder_tables
    from gw.isdf_fitting import route_g_sample_operands
    from isdf import zeta_mubatch as zmb
    from runtime.padding import padded_axis
    from symmetry_maps import q_negation_index

    mesh = _mesh2x2()
    ns = case["ns"]
    kgrid = (3, 2, 1)
    fx = _build_periodic_route_g_fixture(
        mesh, ns=ns, nb_tot=12, nb_l=4, with_sym=True, kgrid=kgrid, seed=2410 + ns)

    p_dev = load_parent_psi_G(
        wfn=fx.wfn, mesh_xy=mesh, meta=fx.meta, band_range=(0, 12), band_chunk=4,
        centroid_indices=None, placement="device", k_domain="ibz", print_fn=lambda *_a: None,
    )
    p_host = load_parent_psi_G(
        wfn=fx.wfn, mesh_xy=mesh, meta=fx.meta, band_range=(0, 12), band_chunk=4,
        centroid_indices=None, placement="host", store_conj=True, k_domain="ibz",
        print_fn=lambda *_a: None,
    )
    assert len(zmb._HOST_PSI_REGISTRY) == 0

    P_ = 4
    rep = NamedSharding(mesh, P())
    rank_sh = NamedSharding(mesh, P(("x", "y")))
    fft_grid = fx.meta.fft_grid
    axis = int(np.argmax(fft_grid))
    Q = int(fx.q_sel_ibz.shape[0])
    ngk = int(fx.g_sphere.shape[0])
    q_axis = padded_axis(Q, P_, name="q")
    g_axis = padded_axis(ngk, P_, name="g")
    cyl = psi_cylinder_tables(fx.wfn.box_index(k="full_bz"), fft_grid, axis, ngkmax=ngk)
    zt = zmb.zeta_plane_tables(fx.gvec_comp_ibz, fx.ngk_per_q_ibz, fft_grid, axis, g_axis)
    plane_from_col = np.asarray(jax.device_get(cyl[2]))
    sphere_par = np.asarray(jax.device_get(p_dev.sphere_index), dtype=np.int64)
    g3_np, x_cent = route_g_sample_operands(sphere_par, fft_grid, fx.cidx, fx.k_unfold_plan.lattice)
    g3 = jax.make_array_from_callback(
        g3_np.shape, NamedSharding(mesh, P(None, ("x", "y"), None)), lambda idx: g3_np[idx])
    pslot, phase, anti = zmb.typed_child_G_tables(
        fx.k_unfold_plan, fft_grid=fft_grid, lattice=fx.k_unfold_plan.lattice,
        sphere_par=sphere_par, gvec_child=fx.wfn.gvecs(k="full_bz"),
        ngk_child=fx.wfn.ngk_valid(k="full_bz"), k_child=fx.k_full,
    )
    unf = tuple(device_put_process_local(np.asarray(a), rep) for a in (
        np.asarray(fx.k_unfold_plan.irr_idx, np.int32),
        np.asarray(fx.k_unfold_plan.sym_idx, np.int32), anti,
        np.asarray(fx.k_unfold_plan.spin_action_full, np.complex128), pslot, phase, fx.k_full,
    ))
    tabs = (tuple(device_put_process_local(np.asarray(a), rep) for a in cyl[:2]),
            tuple(device_put_process_local(a, rep) for a in zt))

    mb = zmb.best_owner_orbit_batches(fx.k_unfold_plan, fx.meta.n_rmu_padded, P_, c_max=4)
    canon = np.asarray(fx.k_unfold_plan.layout.axis.packed_to_canonical)
    slots = mb.mu[0]
    live = (slots >= 0).astype(np.float64)
    xmu = x_cent[canon[np.clip(slots, 0, None)]] * live[:, None]
    lt = tuple(jax.make_array_from_callback(a.shape, rank_sh, lambda i, a=a: a[i])
               for a in (mb.left_perm[0], mb.left_L[0]))

    n_par, nb_p, _, ngk_c = p_dev.global_shape(mesh)
    ngk_l = ngk_c // P_
    if case["equal_win"]:
        w_l = np.ones((nb_p,), dtype=np.float64)
        w_r = w_l.copy()
        q_neg = None
        nb_l_split = None
    else:
        w_l = np.array([1.0 if i < 4 else 0.0 for i in range(nb_p)], dtype=np.float64)
        w_r = np.ones((nb_p,), dtype=np.float64)
        if case["fft_close"]:
            q_neg = q_negation_index(kgrid)
        else:
            # Non-Fourier involutive permutation (swaps pairs 1<->2, 4<->5) to force fft_close=False.
            q_neg = np.array([0, 2, 1, 3, 5, 4], dtype=np.int32)
        nb_l_split = 4

    vertices = case["vertices"]
    if case["circular"]:
        # Circular current basis rows: (alpha_1 + i alpha_2)/sqrt(2), (alpha_1 - i alpha_2)/sqrt(2), alpha_3
        B_circ = np.array([
            [1.0 / np.sqrt(2.0), 1j / np.sqrt(2.0), 0.0],
            [1.0 / np.sqrt(2.0), -1j / np.sqrt(2.0), 0.0],
            [0.0, 0.0, 1.0],
        ], dtype=np.complex128)
        v_terms = tuple(current_fit_terms(v, B_circ) for v in vertices)
    else:
        v_terms = tuple(current_fit_terms(v, None) for v in vertices)

    n_pc = min(case["n_pc"], n_par)
    common_kw = dict(
        mesh=mesh, kgrid=kgrid, fft_grid=fft_grid, ns=ns, b=int(mb.b),
        q_sel=fx.q_sel_ibz, q_axis=q_axis, q_neg=q_neg, qvec_frac=fx.q_frac_ibz,
        n_col=int(cyl[0].shape[1]), n_s=int(cyl[0].shape[2]),
        plane_from_col=plane_from_col, n_pg=2, axis=axis, n_src=n_par,
        vertices=vertices, c_out=int(mb.c), n_blk=1, n_pc=n_pc,
        nb_chunk=3,  # forces multiple band-chunk scan steps in both Scan 1 and Scan 2!
        vertex_terms=v_terms, equal_windows=case["equal_win"], zc_static=zt[0],
    )
    # Tier 1 monolithic (no nb_l_split) vs Tier 1 2-phase vs Tier 2 host io_callback
    kern_t1_mono = zmb.make_route_g_kernel(**common_kw, psi_source="resident", nb_l_split=None)
    kern_t1_2ph = zmb.make_route_g_kernel(**common_kw, psi_source="resident", nb_l_split=nb_l_split)
    kern_t2 = zmb.make_route_g_kernel(
        **common_kw, psi_source="host", psi_local_shape=(n_par, nb_p, ns, ngk_l),
        nb_l_split=nb_l_split,
    )

    cbar = jnp.conj(p_dev.psi_G)
    tail_args = (
        device_put_process_local(w_l, rep),
        device_put_process_local(w_r, rep),
        device_put_process_local(fx.k_ibz, rep),
        g3,
        device_put_process_local(xmu, rep),
        device_put_process_local(live, rep),
        *tabs, unf, lt,
    )
    out_t1_mono = kern_t1_mono(cbar, *tail_args)
    out_t1_2ph = kern_t1_2ph(cbar, *tail_args)

    nb_c_1, nb_c_2 = zmb.route_g_band_chunk_widths(
        n_pc=n_pc, ns=ns, b=int(mb.b), ngk_l=ngk_l, nb_tot=nb_p,
        nb_l_split=nb_l_split, nb_chunk=3, equal_windows=case["equal_win"],
    )
    reader = zmb.make_host_psi_reader(
        p_host.host_tiles, n_pc=n_pc, nb_c=nb_c_1,
        nb_l_split=nb_l_split, nb_c_r=nb_c_2, ns_out=ns,
    )
    slot_id = zmb.register_host_psi_reader(reader)
    try:
        slot_dev = device_put_process_local(np.int32(slot_id), rep)
        out_t2 = kern_t2(slot_dev, *tail_args)
        jax.block_until_ready(out_t2)
    finally:
        zmb.unregister_host_psi_reader(slot_id)
        p_host.release()

    assert len(zmb._HOST_PSI_REGISTRY) == 0
    for r_mono, r_2ph, r_t2 in zip(out_t1_mono, out_t1_2ph, out_t2):
        np.testing.assert_allclose(np.asarray(r_2ph), np.asarray(r_mono), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(r_t2), np.asarray(r_mono), rtol=1e-13, atol=1e-13)


def test_nb_cap_respects_psi_per_band_ceiling():
    from isdf.zeta_mubatch import route_g_band_chunk_widths
    from runtime.tiles import TILE_BYTES

    # Small b=16, huge ngk_l=500,000 -> psi_per_band dominates xb_per_band!
    n_pc, ns, b, ngk_l = 4, 2, 16, 500_000
    w1, w2 = route_g_band_chunk_widths(
        n_pc=n_pc, ns=ns, b=b, ngk_l=ngk_l, nb_tot=10_000, nb_l_split=500,
    )
    psi_per_band = 16 * n_pc * ns * ngk_l
    assert w1 * psi_per_band <= TILE_BYTES // 4
    assert w2 * psi_per_band <= TILE_BYTES // 4
    assert w2 < (TILE_BYTES // 8) // (16 * n_pc * ns * b)


# ---------------------------------------------------------------------------
# 5. Tier 1 vs Tier 3 (M=2, M=3, R_1==L, degenerate multiplet, host & disk
#    ZStore, host_passes & device_passes, zeta_nband < b4, 1x read, IBZ==nosym)
# ---------------------------------------------------------------------------


def _read_all_zstore_tiles(store) -> np.ndarray:
    """Gather all G tiles of a ZStore into one (Q, mu_pad, n_G) host array."""
    tiles = [np.asarray(store.read_tile(t)) for t in range(store.n_Gt)]
    return np.concatenate(tiles, axis=-1)


def test_tier3_streaming_parity_host_disk_r1_eq_l_1x_read_and_ibz_nosym(tmp_path):
    from common.gamma_matrices import current_fit_terms
    from common.psi_G_store import load_parent_psi_G
    from gw.gflat_memory_model import plan_zeta_route_g
    from gw.isdf_fitting import _fit_mubatch, ZetaChannel, stream_parent_psi_and_zstores
    from isdf import zeta_mubatch as zmb
    from symmetry_maps import q_negation_index

    mesh = _mesh2x2()
    kgrid = (3, 2, 1)  # nk_full=6, nk_ibz=4 (strictly non-trivial IBZ symmetry!)
    # Place a degenerate multiplet straddling band boundary (7, 8) inside [4, 12)!
    fx = _build_periodic_route_g_fixture(
        mesh, ns=1, nb_tot=16, nb_l=4, with_sym=True, kgrid=kgrid,
        seed=2420, degenerate_pair_at=8,
    )
    q_neg = q_negation_index(kgrid)
    ngk = int(fx.g_sphere.shape[0])

    # Plan for fit window [0, 12) while read window is [0, 16) (testing zeta_nband < b4_full!)
    plan_t1 = plan_zeta_route_g(
        meta=fx.meta, mesh_xy=mesh, n_q_selected=int(fx.q_sel_ibz.shape[0]),
        ngkmax=ngk, psi_ngkmax=ngk, fit_nb=12, fit_nb_left=4, n_col=16, n_s=4,
        budget_gb=4.0, n_parent=fx.wfn.nkpts, factor_on_face=True,
        host_budget_bytes=4e9, backend="CUDA", force_source="resident",
    )
    # Force a small band_chunk=4 to exercise multi-chunk WFN reads + straddling splits.
    plan_t1 = plan_t1.__class__(**{**plan_t1.__dict__, "band_chunk": 4})

    # --- Tier 1 reference (read [0, 16), store [0, 12)) ---
    p_ref = load_parent_psi_G(
        wfn=fx.wfn, mesh_xy=mesh, meta=fx.meta, band_range=(0, 16), band_chunk=4,
        centroid_indices=fx.cidx, placement="device", store_band_range=(0, 12),
        k_domain="ibz", print_fn=lambda *_a: None,
    )
    ref_faces_y = np.asarray(p_ref.faces[0])
    ref_faces_x = np.asarray(p_ref.faces[1])

    wl_face = jnp.asarray([1.0 if i < 4 else 0.0 for i in range(16)], dtype=jnp.float64)
    wr_face = jnp.asarray([1.0 if i < 12 else 0.0 for i in range(16)], dtype=jnp.float64)
    dummy_L = jax.device_put(
        np.zeros((int(fx.q_sel_ibz.shape[0]), fx.meta.n_rmu_padded, fx.meta.n_rmu_padded), np.complex128),
        NamedSharding(mesh, P(None, "x", "y")),
    )
    ch0 = ZetaChannel(0, dummy_L, None, "rank_truncate", False, str(tmp_path / "ref.h5"))
    # Production contract: meta.b_id_4 = meta.b_id_4_user = 16 (full GW bands) while
    # zeta_nband = 12 < b4_full (band_range_right=(0, 12), band_range_read=(0, 16)).
    zetas_t1, _, _ = _fit_mubatch(
        wfn=fx.wfn, meta=fx.meta, centroid_indices=fx.cidx, mesh_xy=mesh,
        plan=plan_t1, parent_psi=p_ref._replace(faces=None),
        band_range_full=(0, 12), bispinor=False, bispinor_lift=None,
        k_unfold_plan=fx.k_unfold_plan, weight_l_face=wl_face, weight_r_face=wr_face,
        channels=[ch0], vertex_terms=(current_fit_terms(0, None),),
        distrib_la_batched_route="auto", n_rmu_solve=fx.meta.n_rmu,
        q_irr_full_idx=fx.q_sel_ibz, q_neg_idx=q_neg, q_frac=fx.q_frac_ibz,
        sphere_idx=fx.sphere_idx_ibz, ngk_per_q=fx.ngk_per_q_ibz,
        mu_basis=fx.basis, gvec_components=fx.gvec_comp_ibz,
        scratch_dir=str(tmp_path), print_fn=lambda *_a: None,
    )
    z_ref = _read_all_zstore_tiles(zetas_t1[0].store)
    zetas_t1[0].close()

    # --- Tier 3 cases: M=2 (multiplet split at 8) host & disk, M=3 with R_1==L, CPU device_passes ---
    tier3_cases = [
        ("host_passes_M2_hostZ_multiplet", "host_passes", "host", [(4, 8), (8, 12)]),
        ("host_passes_M2_diskZ_multiplet", "host_passes", "disk", [(4, 8), (8, 12)]),
        ("host_passes_M3_R1_eq_L_hostZ", "host_passes", "host", [(4, 4), (4, 8), (8, 12)]),
        ("host_passes_M3_R1_eq_L_diskZ", "host_passes", "disk", [(4, 4), (4, 8), (8, 12)]),
        ("device_passes_M2_hostZ_cpu", "device_passes", "host", [(4, 8), (8, 12)]),
    ]
    for cname, src_mode, z_place, splits in tier3_cases:
        fx.wfn.read_calls.clear()
        fx.wfn.band_read_counts[:] = 0
        p_t3 = plan_zeta_route_g(
            meta=fx.meta, mesh_xy=mesh, n_q_selected=int(fx.q_sel_ibz.shape[0]),
            ngkmax=ngk, psi_ngkmax=ngk, fit_nb=12, fit_nb_left=4, n_col=16, n_s=4,
            budget_gb=4.0, n_parent=fx.wfn.nkpts, factor_on_face=True,
            host_budget_bytes=4e9, backend=("cpu" if src_mode == "device_passes" else "CUDA"),
            force_source=src_mode,
        )
        p_t3 = p_t3.__class__(**{**p_t3.__dict__, "band_chunk": 4})
        sub_dir = tmp_path / cname
        sub_dir.mkdir()
        res = stream_parent_psi_and_zstores(
            wfn=fx.wfn, meta=fx.meta, centroid_indices=fx.cidx, mesh_xy=mesh,
            plan=p_t3, k_unfold_plan=fx.k_unfold_plan,
            band_range_read=(0, 16), band_range_left=(0, 4), band_range_right=(0, 12),
            vertices=(0,), vertex_terms=(current_fit_terms(0, None),),
            q_irr_full_idx=fx.q_sel_ibz, q_neg_idx=q_neg, q_frac=fx.q_frac_ibz,
            sphere_idx=fx.sphere_idx_ibz, ngk_per_q=fx.ngk_per_q_ibz,
            gvec_components=fx.gvec_comp_ibz, scratch_dir=str(sub_dir),
            k_domain="ibz", zstore_placement=z_place, r_pass_splits=splits,
            print_fn=lambda *_a: None,
        )
        # 1x WFN read count across the entire [0, 16) read window (zero duplicate reads!)
        np.testing.assert_array_equal(
            fx.wfn.band_read_counts, np.ones((16,), dtype=np.int64),
            err_msg=f"{cname}: expected exact 1x WFN read per band, got {fx.wfn.band_read_counts}",
        )
        # Centroid faces cover FULL [0, 16) matching Tier 1 reference!
        np.testing.assert_allclose(np.asarray(res.faces[0]), ref_faces_y, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(res.faces[1]), ref_faces_x, rtol=1e-13, atol=1e-13)
        # ZStore matches monolithic Tier 1 to < 1e-13!
        res.zstores[0]._read_layout = "face"
        z_t3 = _read_all_zstore_tiles(res.zstores[0])
        res.zstores[0].close()
        assert len(zmb._HOST_PSI_REGISTRY) == 0
        np.testing.assert_allclose(
            z_t3, z_ref, rtol=1e-13, atol=1e-13,
            err_msg=f"{cname}: Tier-3 Z mismatch vs Tier-1",
        )

    # --- IBZ == nosym invariance check for Tier 3 (M=2 cutting degenerate multiplet!) ---
    from common.centroid_basis import PackedCentroidBasis
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from symmetry_maps import SymMaps, bgw_integer_q_to_fractional

    nk_full = int(np.prod(kgrid))
    wfn_nosym_stub = SimpleNamespace(
        kpoints=fx.k_full, kgrid=kgrid, fft_grid=fx.meta.fft_grid,
        nspin=1, nspinor=1, n_sym=1, ntran=1,
        sym_matrices=np.eye(3, dtype=np.int32)[None],
        sym_translations=np.zeros((1, 3), dtype=np.float64),
        translations=np.zeros((1, 3), dtype=np.float64),
        bvec=np.eye(3), blat=1.0, avec=np.eye(3), alat=1.0, celvol=1.0,
        bdot=np.eye(3), adot=np.eye(3), nbands=16, nk=nk_full, nkpts=nk_full, trs_holds=False,
    )
    sym_nosym = SymMaps(wfn_nosym_stub)
    basis_nosym = PackedCentroidBasis.build(fx.cidx, sym_nosym, fx.meta.fft_grid, mesh)
    plan_unf_nosym = build_centroid_k_unfold_plan(
        sym_nosym, fx.cidx, fx.meta.fft_grid, mesh, nspinor=1,
        parent_k_frac=fx.k_full, layout=basis_nosym.layout,
    )
    meta_nosym = SimpleNamespace(
        nk_tot=nk_full, nspinor=1, n_rmu=fx.meta.n_rmu, n_rmu_padded=basis_nosym.n_packed,
        fft_grid=fx.meta.fft_grid, kgrid=kgrid, mu_basis=basis_nosym,
        b_id_0=0, b_id_3=4, b_id_4=12, b_id_4_user=12, sys_dim=3, cell_volume=1.0,
    )
    q_sel_full = np.arange(nk_full, dtype=np.int32)
    q_frac_full = bgw_integer_q_to_fractional(sym_nosym.kvecs_asints, kgrid)
    gvec_comp_full = np.broadcast_to(fx.g_sphere.T[None], (nk_full, 3, ngk)).copy()
    ngk_per_q_full = np.full((nk_full,), ngk, dtype=np.int32)
    sphere_idx_full = np.broadcast_to(fx.box_single[None], (nk_full, ngk)).copy()

    # Reuse fx.wfn with k_domain="full_bz" (serves exact symmetry-unfolded psi_full!).
    p_nosym = plan_zeta_route_g(
        meta=meta_nosym, mesh_xy=mesh, n_q_selected=nk_full,
        ngkmax=ngk, psi_ngkmax=ngk, fit_nb=12, fit_nb_left=4, n_col=16, n_s=4,
        budget_gb=4.0, n_parent=nk_full, factor_on_face=True,
        host_budget_bytes=4e9, backend="CUDA", force_source="host_passes",
    )
    p_nosym = p_nosym.__class__(**{**p_nosym.__dict__, "band_chunk": 4})
    res_nosym = stream_parent_psi_and_zstores(
        wfn=fx.wfn, meta=meta_nosym, centroid_indices=fx.cidx, mesh_xy=mesh,
        plan=p_nosym, k_unfold_plan=plan_unf_nosym,
        band_range_read=(0, 12), band_range_left=(0, 4), band_range_right=(0, 12),
        vertices=(0,), vertex_terms=(current_fit_terms(0, None),),
        q_irr_full_idx=q_sel_full, q_neg_idx=q_neg, q_frac=q_frac_full,
        sphere_idx=sphere_idx_full, ngk_per_q=ngk_per_q_full,
        gvec_components=gvec_comp_full, scratch_dir=str(tmp_path),
        k_domain="full_bz", zstore_placement="host", r_pass_splits=[(4, 8), (8, 12)],
        print_fn=lambda *_a: None,
    )
    res_nosym.zstores[0]._read_layout = "face"
    z_nosym_packed = _read_all_zstore_tiles(res_nosym.zstores[0])
    res_nosym.zstores[0].close()

    # Unpack both IBZ and nosym Z to canonical centroid order and compare IBZ q rows!
    from common.collectives import device_put_process_local
    rep_sh = NamedSharding(mesh, P(None, None, None))
    canon_ibz = np.asarray(fx.basis.unpack_axis(
        device_put_process_local(z_ref, rep_sh), 1))[:, :fx.meta.n_rmu, :ngk]
    canon_nosym = np.asarray(basis_nosym.unpack_axis(
        device_put_process_local(z_nosym_packed, rep_sh), 1))[:, :fx.meta.n_rmu, :ngk]
    np.testing.assert_allclose(
        canon_ibz, canon_nosym[fx.q_sel_ibz], rtol=1e-12, atol=1e-12,
    )


def test_tier3_symmetric_equal_windows_parity(tmp_path):
    """Symmetric L == R Tier-3 block decomposition matches monolithic Tier 1 to < 1e-13."""
    from common.gamma_matrices import current_fit_terms
    from common.psi_G_store import load_parent_psi_G
    from gw.gflat_memory_model import plan_zeta_route_g
    from gw.isdf_fitting import _fit_mubatch, ZetaChannel, stream_parent_psi_and_zstores

    mesh = _mesh2x2()
    fx = _build_periodic_route_g_fixture(
        mesh, ns=1, nb_tot=8, nb_l=8, with_sym=True, kgrid=(2, 2, 1), seed=2425)
    ngk = int(fx.g_sphere.shape[0])
    Q = int(fx.q_sel_ibz.shape[0])

    plan_t1 = plan_zeta_route_g(
        meta=fx.meta, mesh_xy=mesh, n_q_selected=Q, ngkmax=ngk, psi_ngkmax=ngk,
        fit_nb=8, fit_nb_left=8, equal_windows=True, n_col=16, n_s=4,
        budget_gb=4.0, n_parent=fx.wfn.nkpts, factor_on_face=True,
        host_budget_bytes=4e9, backend="CUDA", force_source="resident",
    )
    p_ref = load_parent_psi_G(
        wfn=fx.wfn, mesh_xy=mesh, meta=fx.meta, band_range=(0, 8), band_chunk=4,
        centroid_indices=fx.cidx, placement="device", k_domain="ibz",
        print_fn=lambda *_a: None,
    )
    w_all = jnp.ones((8,), dtype=jnp.float64)
    dummy_L = jax.device_put(
        np.zeros((Q, fx.meta.n_rmu_padded, fx.meta.n_rmu_padded), np.complex128),
        NamedSharding(mesh, P(None, "x", "y")),
    )
    ch0 = ZetaChannel(0, dummy_L, None, "rank_truncate", False, str(tmp_path / "sym.h5"))
    zetas_t1, _, _ = _fit_mubatch(
        wfn=fx.wfn, meta=fx.meta, centroid_indices=fx.cidx, mesh_xy=mesh,
        plan=plan_t1, parent_psi=p_ref._replace(faces=None),
        band_range_full=(0, 8), bispinor=False, bispinor_lift=None,
        k_unfold_plan=fx.k_unfold_plan, weight_l_face=w_all, weight_r_face=w_all,
        channels=[ch0], vertex_terms=(current_fit_terms(0, None),),
        distrib_la_batched_route="auto", n_rmu_solve=fx.meta.n_rmu,
        q_irr_full_idx=fx.q_sel_ibz, q_neg_idx=None, q_frac=fx.q_frac_ibz,
        sphere_idx=fx.sphere_idx_ibz, ngk_per_q=fx.ngk_per_q_ibz,
        mu_basis=fx.basis, gvec_components=fx.gvec_comp_ibz,
        scratch_dir=str(tmp_path), print_fn=lambda *_a: None,
    )
    z_ref = _read_all_zstore_tiles(zetas_t1[0].store)
    zetas_t1[0].close()

    plan_t3 = plan_zeta_route_g(
        meta=fx.meta, mesh_xy=mesh, n_q_selected=Q, ngkmax=ngk, psi_ngkmax=ngk,
        fit_nb=8, fit_nb_left=8, equal_windows=True, n_col=16, n_s=4,
        budget_gb=4.0, n_parent=fx.wfn.nkpts, factor_on_face=True,
        host_budget_bytes=4e9, backend="CUDA", force_source="host_passes",
    )
    plan_t3 = plan_t3.__class__(**{**plan_t3.__dict__, "band_chunk": 4, "n_r_passes": 2})
    res = stream_parent_psi_and_zstores(
        wfn=fx.wfn, meta=fx.meta, centroid_indices=fx.cidx, mesh_xy=mesh,
        plan=plan_t3, k_unfold_plan=fx.k_unfold_plan,
        band_range_read=(0, 8), band_range_left=(0, 8), band_range_right=(0, 8),
        vertices=(0,), vertex_terms=(current_fit_terms(0, None),),
        q_irr_full_idx=fx.q_sel_ibz, q_neg_idx=None, q_frac=fx.q_frac_ibz,
        sphere_idx=fx.sphere_idx_ibz, ngk_per_q=fx.ngk_per_q_ibz,
        gvec_components=fx.gvec_comp_ibz, scratch_dir=str(tmp_path),
        k_domain="ibz", zstore_placement="host", print_fn=lambda *_a: None,
    )
    res.zstores[0]._read_layout = "face"
    z_t3 = _read_all_zstore_tiles(res.zstores[0])
    res.zstores[0].close()
    np.testing.assert_allclose(z_t3, z_ref, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 6. Bispinor dual-pass Tier 2 shared 4-spinor host tiles (zero duplication)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ns_charge", [2, 4])
def test_bispinor_dual_pass_tier2_shared_host_tiles_parity(ns_charge, tmp_path):
    from common.bispinor_init import LARGE_BLOCK_LIFT, RAW_KINETIC_BALANCE_LIFT
    from common.gamma_matrices import current_fit_terms
    from common.wfn_layout import band_sphere_spec
    from gw.gflat_memory_model import plan_zeta_route_g
    from gw.gw_init import load_dual_centroid_parent_psi_G
    from gw.isdf_fitting import _fit_mubatch, ZetaChannel
    from isdf import zeta_mubatch as zmb
    from runtime.padding import padded_axis, spec_divisor
    from symmetry_maps import q_negation_index

    mesh = _mesh2x2()
    fx4 = _build_periodic_route_g_fixture(
        mesh, ns=4, nb_tot=8, nb_l=4, with_sym=True, kgrid=(2, 2, 1), seed=2430 + ns_charge)
    fx2 = _build_periodic_route_g_fixture(
        mesh, ns=ns_charge, nb_tot=8, nb_l=4, with_sym=True, kgrid=(2, 2, 1), seed=2430 + ns_charge)
    psi_kb = fx4.psi_ibz
    psi_2 = psi_kb[:, :, :2, :]
    psi_large = np.concatenate([psi_2, np.zeros_like(psi_2)], axis=2)
    lifts = {None: psi_2, LARGE_BLOCK_LIFT: psi_large, RAW_KINETIC_BALANCE_LIFT: psi_kb}

    class _DualMockWfn:
        nkpts = fx4.wfn.nkpts
        nbands = fx4.wfn.nbands
        nspinor = 2
        ngkmax = fx4.wfn.ngkmax
        fft_grid = fx4.meta.fft_grid
        kgrid = fx4.meta.kgrid
        translations = fx4.wfn.translations
        bvec = np.eye(3)
        bdot = np.eye(3)
        _filename = "/virtual/dual.h5"

        def __init__(self):
            self.load_calls = 0

        def box_index(self, *, k="ibz"):
            return fx4.wfn.box_index(k=k)

        def kvecs(self, *, k="ibz"):
            return fx4.wfn.kvecs(k=k)

        def gvecs(self, *, k="full_bz"):
            return fx4.wfn.gvecs(k=k)

        def ngk_valid(self, *, k="full_bz"):
            return fx4.wfn.ngk_valid(k=k)

        def release_read_staging(self):
            return None

        def load(self, *, bands, k="ibz", sharding=None, bispinor=False, bispinor_lift=None, **_kw):
            self.load_calls += 1
            b0, b1 = int(bands[0]), int(bands[1])
            src = lifts[bispinor_lift] if bispinor else psi_2
            sub = src[:, b0:b1]
            sp = band_sphere_spec() if sharding is None else sharding
            npad = int(padded_axis(b1 - b0, int(spec_divisor(mesh, sp, axis=1)), name="b").carrier)
            if npad > sub.shape[1]:
                sub = np.pad(sub, ((0, 0), (0, npad - sub.shape[1]), (0, 0), (0, 0)))
            return jax.make_array_from_callback(
                sub.shape, NamedSharding(mesh, sp), lambda idx: sub[idx])

    wfn = _DualMockWfn()
    dual_dev = load_dual_centroid_parent_psi_G(
        wfn=wfn, mesh_xy=mesh, meta_charge=fx2.meta, centroid_indices_charge=fx2.cidx,
        meta_current=fx4.meta, centroid_indices_current=fx4.cidx,
        band_range=(0, 8), band_chunk=4, need_charge_store=True, need_current_store=True,
        current_lift=RAW_KINETIC_BALANCE_LIFT, k_domain="ibz",
        placement="device", print_fn=lambda *_a: None,
    )
    assert wfn.load_calls == 2
    wfn.load_calls = 0
    dual_host = load_dual_centroid_parent_psi_G(
        wfn=wfn, mesh_xy=mesh, meta_charge=fx2.meta, centroid_indices_charge=fx2.cidx,
        meta_current=fx4.meta, centroid_indices_current=fx4.cidx,
        band_range=(0, 8), band_chunk=4, need_charge_store=True, need_current_store=True,
        current_lift=RAW_KINETIC_BALANCE_LIFT, k_domain="ibz",
        placement="host", store_conj=True, print_fn=lambda *_a: None,
    )
    # 1x WFN read AND charge/current share the EXACT SAME single 4-spinor host_tiles dict!
    assert wfn.load_calls == 2
    assert dual_host.parent_psi_charge.psi_G is None
    assert dual_host.parent_psi_current.psi_G is None
    assert dual_host.parent_psi_charge.host_tiles is dual_host.parent_psi_current.host_tiles

    q_neg = q_negation_index((2, 2, 1))
    Q = int(fx4.q_sel_ibz.shape[0])
    ngk = int(fx4.g_sphere.shape[0])
    wl = jnp.asarray([1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float64)
    wr = jnp.ones((8,), dtype=jnp.float64)
    dummy_C = jax.device_put(
        np.zeros((Q, fx2.meta.n_rmu_padded, fx2.meta.n_rmu_padded), np.complex128),
        NamedSharding(mesh, P(None, "x", "y")),
    )
    dummy_T = jax.device_put(
        np.zeros((Q, fx4.meta.n_rmu_padded, fx4.meta.n_rmu_padded), np.complex128),
        NamedSharding(mesh, P(None, "x", "y")),
    )
    plan_c = plan_zeta_route_g(
        meta=fx2.meta, mesh_xy=mesh, n_q_selected=Q, ngkmax=ngk, psi_ngkmax=ngk,
        fit_nb=8, fit_nb_left=4, n_col=16, n_s=4, budget_gb=4.0,
        n_parent=wfn.nkpts, factor_on_face=True, host_budget_bytes=4e9,
        backend="CUDA", force_source="host",
    )
    plan_t = plan_zeta_route_g(
        meta=fx4.meta, mesh_xy=mesh, n_q_selected=Q, ngkmax=ngk, psi_ngkmax=ngk,
        fit_nb=8, fit_nb_left=4, n_col=16, n_s=4, budget_gb=4.0,
        n_parent=wfn.nkpts, n_vertex=3, factor_on_face=True, host_budget_bytes=4e9,
        backend="CUDA", force_source="host",
    )
    charge_lift = LARGE_BLOCK_LIFT if ns_charge == 4 else None

    def _run_charge(p_psi, release):
        z, _, _ = _fit_mubatch(
            wfn=wfn, meta=fx2.meta, centroid_indices=fx2.cidx, mesh_xy=mesh,
            plan=plan_c, parent_psi=p_psi, band_range_full=(0, 8),
            bispinor=(ns_charge == 4), bispinor_lift=charge_lift,
            k_unfold_plan=fx2.k_unfold_plan, weight_l_face=wl, weight_r_face=wr,
            channels=[ZetaChannel(0, dummy_C, None, "rank_truncate", False, str(tmp_path / "c.h5"))],
            vertex_terms=(current_fit_terms(0, None),),
            distrib_la_batched_route="auto", n_rmu_solve=fx2.meta.n_rmu,
            q_irr_full_idx=fx4.q_sel_ibz, q_neg_idx=q_neg, q_frac=fx4.q_frac_ibz,
            sphere_idx=fx4.sphere_idx_ibz, ngk_per_q=fx4.ngk_per_q_ibz,
            mu_basis=fx2.basis, gvec_components=fx4.gvec_comp_ibz,
            scratch_dir=str(tmp_path), print_fn=lambda *_a: None,
            release_host_psi=release,
        )
        out = _read_all_zstore_tiles(z[0].store)
        z[0].close()
        return out

    def _run_current(p_psi, release):
        z, _, _ = _fit_mubatch(
            wfn=wfn, meta=fx4.meta, centroid_indices=fx4.cidx, mesh_xy=mesh,
            plan=plan_t, parent_psi=p_psi, band_range_full=(0, 8),
            bispinor=True, bispinor_lift=RAW_KINETIC_BALANCE_LIFT,
            k_unfold_plan=fx4.k_unfold_plan, weight_l_face=wl, weight_r_face=wr,
            channels=[ZetaChannel(v, dummy_T, None, "inverse", False, str(tmp_path / f"t{v}.h5"))
                      for v in (1, 2, 3)],
            vertex_terms=tuple(current_fit_terms(v, None) for v in (1, 2, 3)),
            distrib_la_batched_route="auto", n_rmu_solve=fx4.meta.n_rmu,
            q_irr_full_idx=fx4.q_sel_ibz, q_neg_idx=q_neg, q_frac=fx4.q_frac_ibz,
            sphere_idx=fx4.sphere_idx_ibz, ngk_per_q=fx4.ngk_per_q_ibz,
            mu_basis=fx4.basis, gvec_components=fx4.gvec_comp_ibz,
            scratch_dir=str(tmp_path), print_fn=lambda *_a: None,
            release_host_psi=release,
        )
        outs = {v: _read_all_zstore_tiles(z[v].store) for v in (1, 2, 3)}
        for zg in z.values():
            zg.close()
        return outs

    zc_dev = _run_charge(dual_dev.parent_psi_charge, release=False)
    zt_dev = _run_current(dual_dev.parent_psi_current.restore(), release=False)

    # Charge runs with release_host_psi=False so shared host_tiles stay live for current!
    zc_host = _run_charge(dual_host.parent_psi_charge, release=False)
    assert len(dual_host.parent_psi_current.host_tiles) == 4
    zt_host = _run_current(dual_host.parent_psi_current, release=True)
    # After current finishes with release_host_psi=True, shared host_tiles are released!
    assert len(dual_host.parent_psi_current.host_tiles) == 0
    assert len(zmb._HOST_PSI_REGISTRY) == 0

    np.testing.assert_allclose(zc_host, zc_dev, rtol=1e-13, atol=1e-13)
    for v in (1, 2, 3):
        np.testing.assert_allclose(zt_host[v], zt_dev[v], rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 7. 1-q QHostSpill ZetaG._contract_v_face (with & without zeta_io) & _factor_c_q_face
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("z_place", ["host", "disk"])
def test_1q_qhostspill_contract_v_face_with_and_without_zeta_io(z_place, tmp_path):
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import device_put_process_local
    from file_io.slab_io import SlabIO
    from isdf.zeta_mubatch import ZStore, ZetaG
    from runtime.padding import padded_axis

    mesh = _mesh2x2()
    rng = np.random.default_rng(2440 + (0 if z_place == "host" else 1))
    P_ = 4
    Q, n_rmu, mu_pad, ngkmax = 3, 12, 16, 20
    b, g_tile = 8, 8  # n_batch=2, n_Gt=3 (last G-tile padded past ngkmax=20!)
    q_axis = padded_axis(Q, P_, name="q")
    g_axis = padded_axis(ngkmax, g_tile, name="g")
    n_Gt = g_axis.carrier // g_tile
    n_batch = mu_pad // b

    # Build synthetic Z rows and PSD factor B on face P(None, 'x', 'y').
    Z_rows = [_rand_c128(rng, (Q, b, g_axis.carrier)) for _ in range(n_batch)]
    B_np = _rand_c128(rng, (Q, mu_pad, mu_pad)) / np.sqrt(mu_pad)
    v_table = (1.0 + rng.random((Q, ngkmax))).astype(np.complex128)
    ngk_per_q = np.array([ngkmax, ngkmax - 3, ngkmax - 1], dtype=np.int32)
    keep = np.array([[0, 2], [0, 5], [0, 1]], dtype=np.int32)
    gvec_comp = np.zeros((Q, 3, ngkmax), dtype=np.int32)

    def _make_zeta(tag: str):
        st = ZStore(
            mesh=mesh, q_axis=q_axis, mu_pad=mu_pad, g_axis=g_axis, b=b,
            placement=z_place, scratch_path=str(tmp_path / f"z_{z_place}_{tag}.h5"),
        )
        for beta, rows in enumerate(Z_rows):
            r_dev = device_put_process_local(rows, NamedSharding(mesh, P(None, ("x", "y"), None)))
            st.write_batch(beta, r_dev)
        st.sync()
        B_dev = device_put_process_local(B_np, NamedSharding(mesh, P(None, "x", "y")))
        return ZetaG(
            st, mesh=mesh, L_q=B_dev, lu_piv=None, solver_kind="rank_truncate",
            batched_route="auto", n_rmu_solve=n_rmu, n_rmu=n_rmu, mu_basis=None,
            ngk_per_q=ngk_per_q, gvec_components=gvec_comp,
            path=str(tmp_path / f"zeta_{tag}.h5"),
        )

    # 7a. Without zeta_io: resident vs 1-q QHostSpill (consume_fit_factor=True & False)
    z_ref = _make_zeta("ref")
    V_ref = np.asarray(z_ref.contract_v(v_table, keep=keep, consume_fit_factor=False))
    S_ref = np.asarray(z_ref.shell)
    z_ref.close()

    z_1q_keep = _make_zeta("1q_keep")
    V_1q_keep = np.asarray(z_1q_keep.contract_v(
        v_table, keep=keep, consume_fit_factor=False, _force_1q_host_v=True))
    S_1q_keep = np.asarray(z_1q_keep.shell)
    assert z_1q_keep.L_q is not None  # factor preserved when consume_fit_factor=False
    z_1q_keep.close()

    z_1q_cons = _make_zeta("1q_cons")
    V_1q_cons = np.asarray(z_1q_cons.contract_v(
        v_table, keep=keep, consume_fit_factor=True, _force_1q_host_v=True))
    S_1q_cons = np.asarray(z_1q_cons.shell)
    assert z_1q_cons.L_q is None  # factor retired immediately when consume_fit_factor=True
    z_1q_cons.close()

    np.testing.assert_allclose(V_1q_keep, V_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(S_1q_keep, S_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(V_1q_cons, V_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(S_1q_cons, S_ref, rtol=1e-13, atol=1e-13)

    # 7b. With zeta_io (SlabIO HDF5 output): V, shell, AND written zeta_q_G match resident!
    h5_ref = str(tmp_path / f"out_ref_{z_place}.h5")
    h5_1q = str(tmp_path / f"out_1q_{z_place}.h5")
    z_w_ref = _make_zeta("w_ref")
    with SlabIO(h5_ref, mode="w", mesh=mesh) as io_ref:
        io_ref.create_dataset("zeta_q_G", shape=(Q, n_rmu, ngkmax), dtype=np.complex128)
        V_w_ref = np.asarray(z_w_ref.contract_v(
            v_table, keep=keep, zeta_io=io_ref, consume_fit_factor=True))
        S_w_ref = np.asarray(z_w_ref.shell)
    z_w_ref.close()

    z_w_1q = _make_zeta("w_1q")
    with SlabIO(h5_1q, mode="w", mesh=mesh) as io_1q:
        io_1q.create_dataset("zeta_q_G", shape=(Q, n_rmu, ngkmax), dtype=np.complex128)
        V_w_1q = np.asarray(z_w_1q.contract_v(
            v_table, keep=keep, zeta_io=io_1q, consume_fit_factor=True, _force_1q_host_v=True))
        S_w_1q = np.asarray(z_w_1q.shell)
    z_w_1q.close()

    np.testing.assert_allclose(V_w_1q, V_w_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(S_w_1q, S_w_ref, rtol=1e-13, atol=1e-13)
    with h5py.File(h5_ref, "r") as f_r, h5py.File(h5_1q, "r") as f_1:
        np.testing.assert_allclose(f_1["zeta_q_G"][:], f_r["zeta_q_G"][:], rtol=1e-13, atol=1e-13)


def test_1q_qhostspill_factor_c_q_face_parity():
    from common.collectives import device_put_process_local
    from isdf import cplus
    from isdf.core import factor_c_q

    mesh = _mesh2x2()
    rng = np.random.default_rng(2450)
    nq, n, n_log = 4, 16, 14
    C_np = np.zeros((nq, n, n), dtype=np.complex128)
    for q in range(nq):
        x = _rand_c128(rng, (n_log, n_log))
        u, _ = np.linalg.qr(x)
        lam = np.geomspace(1e-3, 10.0, n_log) * (1.0 + 0.2 * q)
        lam[0] = 0.0
        lam[1] = 1e-12 * lam[-1]
        C_np[q, :n_log, :n_log] = (u * lam[None, :]) @ u.conj().T
        C_np[q, n_log:, n_log:] = 5.0 * np.eye(n - n_log)

    face = NamedSharding(mesh, P(None, "x", "y"))
    C_ref = device_put_process_local(C_np, face)
    C_1q = device_put_process_local(C_np, face)

    cplus.take_rank()
    B_ref = np.asarray(factor_c_q(C_ref, mesh, n_rmu_logical=n_log, consume=False))
    rank_ref = cplus.take_rank()

    cplus.take_rank()
    B_1q = np.asarray(factor_c_q(
        C_1q, mesh, n_rmu_logical=n_log, consume=True, _force_1q_host_spill=True))
    rank_1q = cplus.take_rank()

    # C_1q was spilled with delete=True during the 1-q QHostSpill pass.
    assert C_1q.is_deleted()
    assert rank_1q == rank_ref
    # B B^H = C^+ must match to < 1e-13 on every q!
    cplus_ref = np.einsum("qmk,qnk->qmn", B_ref, np.conj(B_ref))
    cplus_1q = np.einsum("qmk,qnk->qmn", B_1q, np.conj(B_1q))
    np.testing.assert_allclose(cplus_1q, cplus_ref, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 8. Unified Hartree on_chunk retention parity vs _gslot_to_band_hartree_kernel
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("ns", [1, 2])
def test_hartree_on_chunk_retention_parity_host_placement(ns):
    from common.psi_G_store import load_parent_psi_G
    from gw import hartree
    from gw.gw_init import _gslot_to_band_hartree_kernel, _make_hartree_retain_callback
    from runtime.padding import padded_axis

    mesh = _mesh2x2()
    # hartree_nb=5 is NOT a multiple of band_chunk=4 and NOT a multiple of P=4!
    fx = _build_periodic_route_g_fixture(
        mesh, ns=ns, nb_tot=12, nb_l=5, with_sym=True, kgrid=(2, 2, 1), seed=2460 + ns)
    hartree_nb = 5
    nb_h_pad = int(padded_axis(hartree_nb, 4, name="h_pad").carrier)
    ngk_in = int(fx.wfn.ngkmax)

    # Old path: device load + _gslot_to_band_hartree_kernel
    p_dev = load_parent_psi_G(
        wfn=fx.wfn, mesh_xy=mesh, meta=fx.meta, band_range=(0, 12), band_chunk=4,
        centroid_indices=fx.cidx, placement="device", k_domain="ibz",
        print_fn=lambda *_a: None,
    )
    h_old = np.asarray(_gslot_to_band_hartree_kernel(mesh, hartree_nb, nb_h_pad, ngk_in)(p_dev.psi_G))

    # New unified on_g_chunk_observe path with placement='host' (ZERO device psi_G, ZERO all-gather!)
    hartree.clear_retained_psi_G()
    on_g_obs, flush = _make_hartree_retain_callback(
        wfn=fx.wfn, mesh_xy=mesh, nk=fx.wfn.nkpts, band_range=(0, 12),
        hartree_nb=hartree_nb, ns=ns, k_domain="ibz", bispinor=False, bispinor_lift=None,
    )
    assert on_g_obs is not None
    p_host = load_parent_psi_G(
        wfn=fx.wfn, mesh_xy=mesh, meta=fx.meta, band_range=(0, 12), band_chunk=4,
        centroid_indices=fx.cidx, placement="host", store_conj=True,
        on_g_chunk_observe=on_g_obs, k_domain="ibz", print_fn=lambda *_a: None,
    )
    flush()
    assert p_host.psi_G is None
    p_host.release()

    h_new_dev = hartree._consume_retained_psi_G(
        wfn=fx.wfn, k_spec="ibz", nb_load=hartree_nb,
        bispinor=False, bispinor_lift=None, mesh=mesh,
    )
    assert h_new_dev is not None
    h_new = np.asarray(h_new_dev)
    hartree.clear_retained_psi_G()

    np.testing.assert_allclose(h_new, h_old, rtol=1e-14, atol=1e-14)

    # Regression for Aud1 C2: _gslot_insert_kernel must compile with ZERO all-gather!
    from common.psi_G_store import _gslot_insert_kernel
    gspec = NamedSharding(mesh, P(None, None, None, ("x", "y")))
    rep = NamedSharding(mesh, P())
    ngk_c = int(padded_axis(ngk_in, 4, name="g_c").carrier)
    hlo_txt = _gslot_insert_kernel(mesh, 4).lower(
        jax.ShapeDtypeStruct((fx.wfn.nkpts, nb_h_pad, ns, ngk_c), jnp.complex128, sharding=gspec),
        jax.ShapeDtypeStruct((fx.wfn.nkpts, 4, ns, ngk_c), jnp.complex128, sharding=gspec),
        jax.ShapeDtypeStruct((), jnp.int32, sharding=rep),
        jax.ShapeDtypeStruct((), jnp.int32, sharding=rep),
    ).compile().as_text()
    assert "all-gather" not in hlo_txt, f"Unexpected GSPMD all-gather in Hartree capture:\n{hlo_txt}"


# ---------------------------------------------------------------------------
# 9. Audit regressions: Aud1 H2 (non-identity PackedCentroidBasis 1-q V_q)
#    and Aud1 C1 (Tier 3 parity when b3 == b_id_4_user < b4 padded)
# ---------------------------------------------------------------------------


def test_1q_qhostspill_contract_v_face_non_identity_packed_basis(tmp_path):
    """Aud1 H2: 1-q QHostSpill unpacks non-identity PackedCentroidBasis inside the q loop."""
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import device_put_process_local
    from common.grouped_layout import build_square_grouped_shard_layout
    from isdf.zeta_mubatch import ZStore, ZetaG
    from runtime.padding import padded_axis

    mesh = _mesh2x2()
    rng = np.random.default_rng(2471)
    P_ = 4
    Q, n_rmu, ngkmax = 3, 12, 16
    # Non-identity orbit groups producing a nontrivial permutation + n_packed >= n_canonical.
    groups = np.array([0, 1, 2, 0, 1, 2, 3, 4, 3, 4, 5, 5], dtype=np.int32)
    layout = build_square_grouped_shard_layout(groups, (2, 2))
    mu_pad = int(layout.axis.n_padded)
    cidx = np.stack([np.arange(n_rmu) % 4, (np.arange(n_rmu) // 2) % 4, np.zeros(n_rmu)], axis=1).astype(np.int32)
    basis = PackedCentroidBasis(
        mesh_xy=mesh, layout=layout, canonical_indices=cidx,
        n_canonical=int(padded_axis(n_rmu, P_, name="canon").carrier),
        lattice=(4, 4, 4),
    )
    assert not basis.is_identity

    b = max(P_, mu_pad // 2)
    b = int(padded_axis(b, P_, name="b").carrier)
    g_tile = 8
    q_axis = padded_axis(Q, P_, name="q")
    g_axis = padded_axis(ngkmax, g_tile, name="g")
    n_batch = (mu_pad + b - 1) // b
    Z_rows = [_rand_c128(rng, (Q, b, g_axis.carrier)) for _ in range(n_batch)]
    B_np = _rand_c128(rng, (Q, mu_pad, mu_pad)) / np.sqrt(mu_pad)
    v_table = (1.0 + rng.random((Q, ngkmax))).astype(np.complex128)
    ngk_per_q = np.array([ngkmax, ngkmax - 2, ngkmax - 1], dtype=np.int32)
    keep = np.array([[0, 3], [0, 1], [0, 2]], dtype=np.int32)
    gvec_comp = np.zeros((Q, 3, ngkmax), dtype=np.int32)

    def _mk(tag):
        st = ZStore(
            mesh=mesh, q_axis=q_axis, mu_pad=mu_pad, g_axis=g_axis, b=b,
            placement="host", scratch_path=str(tmp_path / f"z_packed_{tag}.h5"),
        )
        for beta, rows in enumerate(Z_rows):
            r_dev = device_put_process_local(rows, NamedSharding(mesh, P(None, ("x", "y"), None)))
            st.write_batch(beta, r_dev)
        st.sync()
        B_dev = device_put_process_local(B_np, NamedSharding(mesh, P(None, "x", "y")))
        return ZetaG(
            st, mesh=mesh, L_q=B_dev, lu_piv=None, solver_kind="rank_truncate",
            batched_route="auto", n_rmu_solve=mu_pad, n_rmu=n_rmu, mu_basis=basis,
            ngk_per_q=ngk_per_q, gvec_components=gvec_comp,
            path=str(tmp_path / f"zeta_packed_{tag}.h5"),
        )

    z_ref = _mk("ref")
    V_ref = np.asarray(z_ref.contract_v(v_table, keep=keep, consume_fit_factor=True))
    S_ref = np.asarray(z_ref.shell)
    z_ref.close()

    z_1q = _mk("1q")
    V_1q = np.asarray(z_1q.contract_v(
        v_table, keep=keep, consume_fit_factor=True, _force_1q_host_v=True))
    S_1q = np.asarray(z_1q.shell)
    z_1q.close()

    assert V_1q.shape == (Q, basis.n_canonical, basis.n_canonical)
    np.testing.assert_allclose(V_1q, V_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(S_1q, S_ref, rtol=1e-13, atol=1e-13)


def test_tier3_padded_b4_equals_logical_b3_parity(tmp_path):
    """Aud1 C1: when b3 == b_id_4_user < b4 (P-padded), Tier 3 matches Tier 1 with no 2x/4x error."""
    from dataclasses import replace as dc_replace
    from types import SimpleNamespace as _NS
    from common.gamma_matrices import current_fit_terms
    from common.psi_G_store import load_parent_psi_G
    from gw.gflat_memory_model import plan_zeta_route_g
    from gw.isdf_fitting import (
        fit_zeta_to_h5, resolve_zeta_q_sphere, stream_parent_psi_and_zstores,
    )

    mesh = _mesh2x2()
    # Logical b3 = b_id_4_user = 6, padded b4 = 8 (6 % 4 != 0!).
    fx = _build_periodic_route_g_fixture(
        mesh, ns=1, nb_tot=6, nb_l=6, with_sym=True, kgrid=(2, 2, 1), seed=2477)
    # Give the mock WFN the reciprocal lattice + filename fields that fit_zeta_to_h5 reads.
    fx.wfn.blat = 1.0
    fx.wfn.bvec = np.eye(3, dtype=np.float64)
    fx.wfn.cell_volume = 1.0
    fx.wfn.translations = np.zeros((1, 3), dtype=np.float64)
    fx.wfn._filename = str(tmp_path / "mock_wfn.h5")
    meta_pad = _NS(**{
        **vars(fx.meta),
        "b_id_3": 6, "b_id_4": 8, "b_id_4_user": 6,
        "n_rtot": int(np.prod(fx.meta.fft_grid)),
    })
    band_range_left = (0, 6)
    band_range_right = (0, 8)
    band_range_read = (0, 8)
    q_pkg = resolve_zeta_q_sphere(
        fx.wfn, fx.sym, meta_pad, fx.cidx, write_ibz_only=True, zeta_cutoff_ry=10.0)
    plan_t1 = plan_zeta_route_g(
        meta=meta_pad, mesh_xy=mesh, n_q_selected=int(q_pkg["q_irr_full_idx"].shape[0]),
        ngkmax=int(q_pkg["ngkmax"]), psi_ngkmax=int(fx.wfn.ngkmax),
        fit_nb=8, fit_nb_left=6, equal_windows=True, n_col=16, n_s=4, budget_gb=16.0,
        n_parent=int(fx.k_unfold_plan.n_parent), force_source="resident")
    plan_t3 = dc_replace(plan_t1, source="host_passes", n_r_passes=2, r_pass_bands=3)

    # Tier 1 resident fit
    from gw.wavefunction_bundle import parent_faces
    p_dev = load_parent_psi_G(
        wfn=fx.wfn, mesh_xy=mesh, meta=meta_pad, band_range=band_range_read,
        band_chunk=4, centroid_indices=fx.cidx, placement="device",
        k_domain="ibz", print_fn=lambda *_a: None)
    psi_nmu_t1, psi_mun_t1 = parent_faces(*p_dev.faces, mesh_xy=mesh, layout="face")
    _, zetas_t1 = fit_zeta_to_h5(
        wfn=fx.wfn, sym=fx.sym, meta=meta_pad, centroid_indices=fx.cidx,
        mesh_xy=mesh, output_files={0: str(tmp_path / "z_t1.h5")},
        band_range_left=band_range_left, band_range_right=band_range_right,
        k_unfold_plan=fx.k_unfold_plan, psi_nmu_parent=psi_nmu_t1, psi_mun_parent=psi_mun_t1,
        write_ibz_only=True, zeta_cutoff_ry=10.0, mubatch_plan=plan_t1,
        parent_psi=p_dev._replace(faces=None), write_zeta_file=False,
        print_fn=lambda *_a: None)
    v_tbl = np.ones((int(q_pkg["q_irr_full_idx"].shape[0]), int(q_pkg["ngkmax"])), dtype=np.complex128)
    keep = np.zeros((int(q_pkg["q_irr_full_idx"].shape[0]), 1), dtype=np.int32)
    V_t1 = np.asarray(zetas_t1[0].contract_v(v_tbl, keep=keep, consume_fit_factor=True))
    zetas_t1[0].close()

    # Tier 3 host_passes fit (triggers symmetric_mode=True)
    t3 = stream_parent_psi_and_zstores(
        wfn=fx.wfn, meta=meta_pad, centroid_indices=fx.cidx, mesh_xy=mesh,
        plan=plan_t3, k_unfold_plan=fx.k_unfold_plan, band_range_read=band_range_read,
        band_range_left=band_range_left, band_range_right=band_range_right,
        vertices=(0,), vertex_terms=(current_fit_terms(0, None),),
        q_irr_full_idx=q_pkg["q_irr_full_idx"], q_neg_idx=None,
        q_frac=q_pkg["q_irr_frac"], sphere_idx=q_pkg["sphere_idx_padded"],
        ngk_per_q=q_pkg["ngk_per_q"], gvec_components=q_pkg["gvec_components"],
        scratch_dir=str(tmp_path), k_domain="ibz", print_fn=lambda *_a: None)
    psi_nmu_t3, psi_mun_t3 = parent_faces(*t3.faces, mesh_xy=mesh, layout="face")
    _, zetas_t3 = fit_zeta_to_h5(
        wfn=fx.wfn, sym=fx.sym, meta=meta_pad, centroid_indices=fx.cidx,
        mesh_xy=mesh, output_files={0: str(tmp_path / "z_t3.h5")},
        band_range_left=band_range_left, band_range_right=band_range_right,
        k_unfold_plan=fx.k_unfold_plan, psi_nmu_parent=psi_nmu_t3, psi_mun_parent=psi_mun_t3,
        write_ibz_only=True, zeta_cutoff_ry=10.0, mubatch_plan=t3.resolved_plan,
        parent_psi=None, precomputed_zstores=t3.zstores, write_zeta_file=False,
        print_fn=lambda *_a: None)
    V_t3 = np.asarray(zetas_t3[0].contract_v(v_tbl, keep=keep, consume_fit_factor=True))
    zetas_t3[0].close()

    assert np.linalg.norm(V_t1) > 1e-6
    np.testing.assert_allclose(V_t3, V_t1, rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 10. Wave 24H: RouteGHostPipeline (double-buffered async H2D) & B_host handoff
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", [
    "equal_windows_npc1",
    "nb_l_split_npc1",
    "nb_l_split_npc2_ring",
    "general_asym_npc2",
    "split_lr_r_zero_and_pos",
    "bispinor_ns2_and_zero_small",
])
def test_w24h_route_g_host_pipeline_vs_resident_all_modes_and_ring_buffer(mode):
    """Wave 24H: RouteGHostPipeline matches resident make_route_g_kernel to < 1e-12
    across equal_windows, nb_l_split, general asymmetric, Tier-3 split_lr_psi
    (both r_len==0 skip and r_len>0), n_pc=1 zero-copy vs n_pc>1 ring buffer,
    and bispinor spinor slicing / zero_small_spinors."""
    from common.collectives import device_put_process_local
    from common.gamma_matrices import current_fit_terms
    from common.psi_G_store import load_parent_psi_G
    from common.wfn_transforms import psi_cylinder_tables
    from gw.isdf_fitting import route_g_sample_operands
    from isdf import zeta_mubatch as zmb
    from runtime.padding import padded_axis
    from runtime.tiles import TILE_BYTES
    from symmetry_maps import q_negation_index

    # Verify host psi_source caps band-chunk width at TILE_BYTES // 8 (128 MiB).
    w_res, _ = zmb.route_g_band_chunk_widths(
        n_pc=2, ns=2, b=16, ngk_l=200_000, nb_tot=5_000, psi_source="resident")
    w_host, _ = zmb.route_g_band_chunk_widths(
        n_pc=2, ns=2, b=16, ngk_l=200_000, nb_tot=5_000, psi_source="host")
    psi_per_band = 16 * 2 * 2 * 200_000
    assert w_host * psi_per_band <= TILE_BYTES // 8
    assert w_res * psi_per_band <= TILE_BYTES // 4
    assert w_host <= w_res

    mesh = _mesh2x2()
    kgrid = (3, 2, 1)  # nk_full=6, nk_ibz=4 (so n_pc=1 and n_pc=2 both exercise multiple chunks!)
    ns_wfn = 4 if mode == "bispinor_ns2_and_zero_small" else 2
    fx = _build_periodic_route_g_fixture(
        mesh, ns=ns_wfn, nb_tot=12, nb_l=4, with_sym=True, kgrid=kgrid,
        seed=2480 + hash(mode) % 97)

    p_dev = load_parent_psi_G(
        wfn=fx.wfn, mesh_xy=mesh, meta=fx.meta, band_range=(0, 12), band_chunk=4,
        centroid_indices=None, placement="device", k_domain="ibz", print_fn=lambda *_a: None)
    p_host = load_parent_psi_G(
        wfn=fx.wfn, mesh_xy=mesh, meta=fx.meta, band_range=(0, 12), band_chunk=4,
        centroid_indices=None, placement="host", store_conj=True, k_domain="ibz",
        print_fn=lambda *_a: None)

    P_ = 4
    rep = NamedSharding(mesh, P())
    rank_sh = NamedSharding(mesh, P(("x", "y")))
    fft_grid = fx.meta.fft_grid
    axis = int(np.argmax(fft_grid))
    Q = int(fx.q_sel_ibz.shape[0])
    ngk = int(fx.g_sphere.shape[0])
    q_axis = padded_axis(Q, P_, name="q")
    g_axis = padded_axis(ngk, P_, name="g")
    cyl = psi_cylinder_tables(fx.wfn.box_index(k="full_bz"), fft_grid, axis, ngkmax=ngk)
    zt = zmb.zeta_plane_tables(fx.gvec_comp_ibz, fx.ngk_per_q_ibz, fft_grid, axis, g_axis)
    plane_from_col = np.asarray(jax.device_get(cyl[2]))
    sphere_par = np.asarray(jax.device_get(p_dev.sphere_index), dtype=np.int64)
    g3_np, x_cent = route_g_sample_operands(sphere_par, fft_grid, fx.cidx, fx.k_unfold_plan.lattice)
    g3 = jax.make_array_from_callback(
        g3_np.shape, NamedSharding(mesh, P(None, ("x", "y"), None)), lambda idx: g3_np[idx])
    pslot, phase, anti = zmb.typed_child_G_tables(
        fx.k_unfold_plan, fft_grid=fft_grid, lattice=fx.k_unfold_plan.lattice,
        sphere_par=sphere_par, gvec_child=fx.wfn.gvecs(k="full_bz"),
        ngk_child=fx.wfn.ngk_valid(k="full_bz"), k_child=fx.k_full)
    unf = tuple(device_put_process_local(np.asarray(a), rep) for a in (
        np.asarray(fx.k_unfold_plan.irr_idx, np.int32),
        np.asarray(fx.k_unfold_plan.sym_idx, np.int32), anti,
        np.asarray(fx.k_unfold_plan.spin_action_full, np.complex128), pslot, phase, fx.k_full))
    tabs = (tuple(device_put_process_local(np.asarray(a), rep) for a in cyl[:2]),
            tuple(device_put_process_local(a, rep) for a in zt))
    mb = zmb.best_owner_orbit_batches(fx.k_unfold_plan, fx.meta.n_rmu_padded, P_, c_max=4)
    canon = np.asarray(fx.k_unfold_plan.layout.axis.packed_to_canonical)
    slots = mb.mu[0]
    live = (slots >= 0).astype(np.float64)
    xmu = x_cent[canon[np.clip(slots, 0, None)]] * live[:, None]
    lt = tuple(jax.make_array_from_callback(a.shape, rank_sh, lambda i, a=a: a[i])
               for a in (mb.left_perm[0], mb.left_L[0]))
    kvecs_d = device_put_process_local(fx.k_ibz, rep)
    xmu_d = device_put_process_local(xmu, rep)
    live_d = device_put_process_local(live, rep)
    d_own_sh = NamedSharding(mesh, P(None, None, ("x", "y"), None, None))

    n_par, nb_p, _, ngk_c = p_dev.global_shape(mesh)
    ngk_l = ngk_c // P_
    cbar = jnp.conj(p_dev.psi_G)
    q_neg = q_negation_index(kgrid)
    v_terms = (current_fit_terms(0, None),)

    def _compile_planes(*, ns_use, eq_win, q_neg_use):
        n_lr_use = 1 if eq_win else 2
        pk = zmb.make_route_g_planes_kernel(
            mesh=mesh, kgrid=kgrid, fft_grid=fft_grid, ns=ns_use, b=int(mb.b),
            q_sel=fx.q_sel_ibz, q_axis=q_axis, q_neg=q_neg_use, qvec_frac=fx.q_frac_ibz,
            n_col=int(cyl[0].shape[1]), n_s=int(cyl[0].shape[2]),
            plane_from_col=plane_from_col, n_pg=2, axis=axis, n_src=n_par,
            vertices=(0,), c_out=int(mb.c), n_blk=1,
            vertex_terms=v_terms, equal_windows=eq_win, zc_static=zt[0])
        d_abs = jax.ShapeDtypeStruct(
            (n_par, ns_use, P_ * n_lr_use * int(mb.c), ns_use, ngk_c + 1),
            jnp.complex128, sharding=d_own_sh)
        unf_use = unf
        if ns_use != ns_wfn:
            unf_use = (*unf[:3], device_put_process_local(
                np.asarray(fx.k_unfold_plan.spin_action_full, np.complex128)[:, :ns_use, :ns_use],
                rep), *unf[4:])
        return pk.lower(d_abs, kvecs_d, *tabs, unf_use, lt).compile(), unf_use

    try:
        if mode == "bispinor_ns2_and_zero_small":
            # Subcase A: ns_out=2 slice from 4-spinor host tiles (ring buffer)
            wl = np.array([1.0 if i < 4 else 0.0 for i in range(nb_p)], dtype=np.float64)
            wr = np.ones((nb_p,), dtype=np.float64)
            wl_d = device_put_process_local(wl, rep)
            wr_d = device_put_process_local(wr, rep)
            planes_ex2, unf2 = _compile_planes(ns_use=2, eq_win=False, q_neg_use=q_neg)
            pipe2 = zmb.RouteGHostPipeline(
                mesh=mesh, fft_grid=fft_grid, ns=2, b=int(mb.b), n_src=n_par, n_pc=1,
                ngk_l=ngk_l, nb_l_tot=nb_p, planes_ex=planes_ex2,
                equal_windows=False, nb_l_split=4, nb_chunk=2)
            out_h2 = pipe2.run_batch(
                p_host.host_tiles, wl_d, wr_d, kvecs_d, g3, xmu_d, live_d, *tabs, unf2, lt)
            assert len(pipe2._rings) > 0  # ns_out=2 != tile.shape[2]=4 uses ring buffer
            pipe2.close()
            ref_k2 = zmb.make_route_g_kernel(
                mesh=mesh, kgrid=kgrid, fft_grid=fft_grid, ns=2, b=int(mb.b),
                q_sel=fx.q_sel_ibz, q_axis=q_axis, q_neg=q_neg, qvec_frac=fx.q_frac_ibz,
                n_col=int(cyl[0].shape[1]), n_s=int(cyl[0].shape[2]),
                plane_from_col=plane_from_col, n_pg=2, axis=axis, n_src=n_par,
                vertices=(0,), c_out=int(mb.c), n_blk=1, n_pc=1, nb_chunk=2,
                vertex_terms=v_terms, equal_windows=False, zc_static=zt[0])
            out_r2 = ref_k2(cbar[:, :, :2, :], wl_d, wr_d, kvecs_d, g3, xmu_d, live_d, *tabs, unf2, lt)
            np.testing.assert_allclose(np.asarray(out_h2[0]), np.asarray(out_r2[0]), rtol=1e-12, atol=1e-12)

            # Subcase B: ns_out=4 with zero_small_spinors=True (ring buffer zeroes spinors 2:)
            planes_ex4, unf4 = _compile_planes(ns_use=4, eq_win=False, q_neg_use=q_neg)
            pipe4 = zmb.RouteGHostPipeline(
                mesh=mesh, fft_grid=fft_grid, ns=4, b=int(mb.b), n_src=n_par, n_pc=1,
                ngk_l=ngk_l, nb_l_tot=nb_p, planes_ex=planes_ex4,
                equal_windows=False, nb_l_split=4, nb_chunk=2)
            out_h4 = pipe4.run_batch(
                p_host.host_tiles, wl_d, wr_d, kvecs_d, g3, xmu_d, live_d, *tabs, unf4, lt,
                zero_small_spinors=True)
            assert len(pipe4._rings) > 0
            pipe4.close()
            cbar_zero = cbar.at[:, :, 2:, :].set(0.0)
            ref_k4 = zmb.make_route_g_kernel(
                mesh=mesh, kgrid=kgrid, fft_grid=fft_grid, ns=4, b=int(mb.b),
                q_sel=fx.q_sel_ibz, q_axis=q_axis, q_neg=q_neg, qvec_frac=fx.q_frac_ibz,
                n_col=int(cyl[0].shape[1]), n_s=int(cyl[0].shape[2]),
                plane_from_col=plane_from_col, n_pg=2, axis=axis, n_src=n_par,
                vertices=(0,), c_out=int(mb.c), n_blk=1, n_pc=1, nb_chunk=2,
                vertex_terms=v_terms, equal_windows=False, zc_static=zt[0])
            out_r4 = ref_k4(cbar_zero, wl_d, wr_d, kvecs_d, g3, xmu_d, live_d, *tabs, unf4, lt)
            np.testing.assert_allclose(np.asarray(out_h4[0]), np.asarray(out_r4[0]), rtol=1e-12, atol=1e-12)
            return

        if mode == "split_lr_r_zero_and_pos":
            planes_ex, unf_u = _compile_planes(ns_use=ns_wfn, eq_win=False, q_neg_use=q_neg)
            # Split [0, 12) into L=[0, 4) and R_extra=[4, 12); pass 0 has r_len=0 (skip Phase 2!).
            tiles_l = {xy: np.ascontiguousarray(arr[:, :4]) for xy, arr in p_host.host_tiles.items()}
            tiles_r = {xy: np.ascontiguousarray(arr[:, 4:]) for xy, arr in p_host.host_tiles.items()}
            wl_l = device_put_process_local(np.ones((4,), dtype=np.float64), rep)
            wr_empty = device_put_process_local(np.zeros((8,), dtype=np.float64), rep)
            wr_full = device_put_process_local(np.ones((8,), dtype=np.float64), rep)
            pipe = zmb.RouteGHostPipeline(
                mesh=mesh, fft_grid=fft_grid, ns=ns_wfn, b=int(mb.b), n_src=n_par, n_pc=1,
                ngk_l=ngk_l, nb_l_tot=4, nb_r_tot=8, planes_ex=planes_ex,
                equal_windows=False, split_lr_psi=True, nb_chunk=2)
            # Pass 0: r_len=0, include_l_in_r=1.0 -> host_tiles_r=None proves Phase 2 is skipped!
            out_p0 = pipe.run_batch(
                tiles_l, wl_l, wr_empty, kvecs_d, g3, xmu_d, live_d, *tabs, unf_u, lt,
                host_tiles_r=None, include_l_in_r=1.0, l_len=4, r_len=0)
            # Pass 1: r_len=8, include_l_in_r=0.0 -> streams tiles_r in 4 chunks of 2!
            out_p1 = pipe.run_batch(
                tiles_l, wl_l, wr_full, kvecs_d, g3, xmu_d, live_d, *tabs, unf_u, lt,
                host_tiles_r=tiles_r, include_l_in_r=0.0, l_len=4, r_len=8)
            assert len(pipe._rings) == 0  # n_pc=1, exact contiguous slices -> zero ring allocation!
            pipe.close()

            wl_ref = device_put_process_local(
                np.array([1.0 if i < 4 else 0.0 for i in range(nb_p)], dtype=np.float64), rep)
            wr_ref = device_put_process_local(np.ones((nb_p,), dtype=np.float64), rep)
            ref_k = zmb.make_route_g_kernel(
                mesh=mesh, kgrid=kgrid, fft_grid=fft_grid, ns=ns_wfn, b=int(mb.b),
                q_sel=fx.q_sel_ibz, q_axis=q_axis, q_neg=q_neg, qvec_frac=fx.q_frac_ibz,
                n_col=int(cyl[0].shape[1]), n_s=int(cyl[0].shape[2]),
                plane_from_col=plane_from_col, n_pg=2, axis=axis, n_src=n_par,
                vertices=(0,), c_out=int(mb.c), n_blk=1, n_pc=1, nb_chunk=2,
                vertex_terms=v_terms, equal_windows=False, zc_static=zt[0])
            out_ref = ref_k(cbar, wl_ref, wr_ref, kvecs_d, g3, xmu_d, live_d, *tabs, unf_u, lt)
            np.testing.assert_allclose(
                np.asarray(out_p0[0]) + np.asarray(out_p1[0]), np.asarray(out_ref[0]),
                rtol=1e-12, atol=1e-12)
            return

        eq_win = (mode == "equal_windows_npc1")
        n_pc = 2 if mode in ("nb_l_split_npc2_ring", "general_asym_npc2") else 1
        nb_l_split = 4 if mode in ("nb_l_split_npc1", "nb_l_split_npc2_ring") else None
        q_neg_use = None if eq_win else q_neg
        if eq_win:
            wl = np.ones((nb_p,), dtype=np.float64)
            wr = wl.copy()
        elif mode == "general_asym_npc2":
            # Non-prefix asymmetric weights so nb_l_split is None (general asymmetric mode).
            wl = np.array([1.0 if (i % 2 == 0) else 0.0 for i in range(nb_p)], dtype=np.float64)
            wr = np.ones((nb_p,), dtype=np.float64)
        else:
            wl = np.array([1.0 if i < 4 else 0.0 for i in range(nb_p)], dtype=np.float64)
            wr = np.ones((nb_p,), dtype=np.float64)
        wl_d = device_put_process_local(wl, rep)
        wr_d = device_put_process_local(wr, rep)

        planes_ex, unf_u = _compile_planes(ns_use=ns_wfn, eq_win=eq_win, q_neg_use=q_neg_use)
        pipe = zmb.RouteGHostPipeline(
            mesh=mesh, fft_grid=fft_grid, ns=ns_wfn, b=int(mb.b), n_src=n_par, n_pc=n_pc,
            ngk_l=ngk_l, nb_l_tot=nb_p, planes_ex=planes_ex,
            equal_windows=eq_win, nb_l_split=nb_l_split, nb_chunk=3)
        out_pipe = pipe.run_batch(
            p_host.host_tiles, wl_d, wr_d, kvecs_d, g3, xmu_d, live_d, *tabs, unf_u, lt)
        if n_pc == 1:
            assert len(pipe._rings) == 0  # zero-copy contiguous view for n_pc=1!
        else:
            assert len(pipe._rings) > 0  # 2-slot reusable ring buffer for n_pc>1!
        pipe.close()

        ref_k = zmb.make_route_g_kernel(
            mesh=mesh, kgrid=kgrid, fft_grid=fft_grid, ns=ns_wfn, b=int(mb.b),
            q_sel=fx.q_sel_ibz, q_axis=q_axis, q_neg=q_neg_use, qvec_frac=fx.q_frac_ibz,
            n_col=int(cyl[0].shape[1]), n_s=int(cyl[0].shape[2]),
            plane_from_col=plane_from_col, n_pg=2, axis=axis, n_src=n_par,
            vertices=(0,), c_out=int(mb.c), n_blk=1, n_pc=n_pc, nb_chunk=3,
            vertex_terms=v_terms, equal_windows=eq_win, zc_static=zt[0],
            nb_l_split=nb_l_split)
        out_ref = ref_k(cbar, wl_d, wr_d, kvecs_d, g3, xmu_d, live_d, *tabs, unf_u, lt)
        np.testing.assert_allclose(np.asarray(out_pipe[0]), np.asarray(out_ref[0]), rtol=1e-12, atol=1e-12)
    finally:
        p_host.release()


@pytest.mark.parametrize("Q,use_packed_basis,force_1q_fac", [
    (3, False, True),
    (3, True, False),
    (1, False, False),
])
def test_w24h_b_host_handoff_factor_to_contract_v_end_to_end(Q, use_packed_basis, force_1q_fac, tmp_path):
    """Wave 24H: end-to-end factor_c_q(return_q_host_spill=True) -> ZetaG.contract_v
    and write_file across Q==1/Q>1, consume_fit_factor=True/False, with_v=True/False,
    and identity/non-identity PackedCentroidBasis to < 1e-12."""
    from common.centroid_basis import PackedCentroidBasis
    from common.collectives import QHostSpill, device_put_process_local, q_host_spill_nbytes
    from common.grouped_layout import build_square_grouped_shard_layout
    from file_io.slab_io import SlabIO
    from isdf.core import factor_c_q
    from isdf.zeta_mubatch import ZStore, ZetaG
    from runtime.padding import padded_axis

    mesh = _mesh2x2()
    rng = np.random.default_rng(2490 + Q * 10 + int(use_packed_basis) + 3 * int(force_1q_fac))
    P_ = 4
    n_rmu, ngkmax = 12, 16
    if use_packed_basis:
        groups = np.array([0, 1, 2, 0, 1, 2, 3, 4, 3, 4, 5, 5], dtype=np.int32)
        layout = build_square_grouped_shard_layout(groups, (2, 2))
        mu_pad = int(layout.axis.n_padded)
        cidx = np.stack([np.arange(n_rmu) % 4, (np.arange(n_rmu) // 2) % 4, np.zeros(n_rmu)], axis=1).astype(np.int32)
        basis = PackedCentroidBasis(
            mesh_xy=mesh, layout=layout, canonical_indices=cidx,
            n_canonical=int(padded_axis(n_rmu, P_, name="canon").carrier),
            lattice=(4, 4, 4))
        n_log = mu_pad
    else:
        basis = None
        mu_pad = 16
        n_log = n_rmu

    # Build Hermitian PSD C_q matching rank_truncate conditioning.
    C_np = np.zeros((Q, mu_pad, mu_pad), dtype=np.complex128)
    for q in range(Q):
        x = _rand_c128(rng, (n_log, n_log))
        u, _ = np.linalg.qr(x)
        lam = np.geomspace(1e-2, 10.0, n_log) * (1.0 + 0.15 * q)
        C_np[q, :n_log, :n_log] = (u * lam[None, :]) @ u.conj().T
        if n_log < mu_pad:
            C_np[q, n_log:, n_log:] = 5.0 * np.eye(mu_pad - n_log)

    face = NamedSharding(mesh, P(None, "x", "y"))
    B_ref = factor_c_q(
        device_put_process_local(C_np, face), mesh, n_rmu_logical=n_log, consume=True)
    B_host = factor_c_q(
        device_put_process_local(C_np, face), mesh, n_rmu_logical=n_log, consume=True,
        _force_1q_host_spill=force_1q_fac, return_q_host_spill=True)
    assert isinstance(B_host, QHostSpill)
    assert B_host.shape == (Q, mu_pad, mu_pad)
    assert q_host_spill_nbytes(B_host) > 0

    b = int(padded_axis(max(P_, mu_pad // 2), P_, name="b").carrier)
    g_tile = 8
    q_axis = padded_axis(Q, P_, name="q")
    g_axis = padded_axis(ngkmax, g_tile, name="g")
    n_batch = (mu_pad + b - 1) // b
    Z_rows = [_rand_c128(rng, (Q, b, g_axis.carrier)) for _ in range(n_batch)]
    v_table = (1.0 + rng.random((Q, ngkmax))).astype(np.complex128)
    ngk_per_q = np.array([ngkmax - (q % 3) for q in range(Q)], dtype=np.int32)
    keep = np.array([[0, min(2, ngk_per_q[q] - 1)] for q in range(Q)], dtype=np.int32)
    gvec_comp = np.zeros((Q, 3, ngkmax), dtype=np.int32)

    def _mk_zeta(factor_obj, tag: str):
        st = ZStore(
            mesh=mesh, q_axis=q_axis, mu_pad=mu_pad, g_axis=g_axis, b=b,
            placement="host", scratch_path=str(tmp_path / f"z_bh_{tag}.h5"))
        for beta, rows in enumerate(Z_rows):
            r_dev = device_put_process_local(rows, NamedSharding(mesh, P(None, ("x", "y"), None)))
            st.write_batch(beta, r_dev)
        st.sync()
        return ZetaG(
            st, mesh=mesh, L_q=factor_obj, lu_piv=None, solver_kind="rank_truncate",
            batched_route="auto", n_rmu_solve=n_log, n_rmu=n_rmu, mu_basis=basis,
            ngk_per_q=ngk_per_q, gvec_components=gvec_comp,
            path=str(tmp_path / f"zeta_bh_{tag}.h5"))

    # Reference resident V, shell, and zeta_q_G file
    h5_ref = str(tmp_path / f"ref_Q{Q}_{int(use_packed_basis)}.h5")
    z_ref = _mk_zeta(B_ref, "ref")
    with SlabIO(h5_ref, mode="w", mesh=mesh) as io_ref:
        io_ref.create_dataset("zeta_q_G", shape=(Q, n_rmu, ngkmax), dtype=np.complex128)
        V_ref = np.asarray(z_ref.contract_v(v_table, keep=keep, zeta_io=io_ref, consume_fit_factor=True))
        S_ref = np.asarray(z_ref.shell)
    z_ref.close()

    # B_host handoff: precompile ahead (with_v=True & False), write_file (with_v=False, preserves B_host),
    # contract_v(consume_fit_factor=False) (preserves B_host), then contract_v(consume_fit_factor=True) (frees B_host)!
    z_bh = _mk_zeta(B_host, "bh")
    for f in z_bh.precompile_contract_v_ahead(keep.shape[1], with_v=False, with_zeta_io=True):
        f.result()
    for f in z_bh.precompile_contract_v_ahead(keep.shape[1], with_v=True, with_zeta_io=False):
        f.result()

    h5_bh = str(tmp_path / f"bh_Q{Q}_{int(use_packed_basis)}.h5")
    with SlabIO(h5_bh, mode="w", mesh=mesh) as io_bh:
        io_bh.create_dataset("zeta_q_G", shape=(Q, n_rmu, ngkmax), dtype=np.complex128)
        z_bh.write_file(io_bh)
    assert isinstance(z_bh.L_q, QHostSpill) and q_host_spill_nbytes(z_bh.L_q) > 0

    V_keep = np.asarray(z_bh.contract_v(v_table, keep=keep, consume_fit_factor=False))
    S_keep = np.asarray(z_bh.shell)
    assert isinstance(z_bh.L_q, QHostSpill) and q_host_spill_nbytes(z_bh.L_q) > 0

    V_cons = np.asarray(z_bh.contract_v(v_table, keep=keep, consume_fit_factor=True))
    S_cons = np.asarray(z_bh.shell)
    assert z_bh.L_q is None
    assert q_host_spill_nbytes(B_host) == 0
    z_bh.close()

    np.testing.assert_allclose(V_keep, V_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(S_keep, S_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(V_cons, V_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(S_cons, S_ref, rtol=1e-12, atol=1e-12)
    with h5py.File(h5_ref, "r") as f_r, h5py.File(h5_bh, "r") as f_b:
        np.testing.assert_allclose(f_b["zeta_q_G"][:], f_r["zeta_q_G"][:], rtol=1e-12, atol=1e-12)

    # Verify release_fit_factor() explicitly releases all QHostSpill slots when called directly.
    B_host2 = factor_c_q(
        device_put_process_local(C_np, face), mesh, n_rmu_logical=n_log, consume=True,
        return_q_host_spill=True)
    assert q_host_spill_nbytes(B_host2) > 0
    z_rel = _mk_zeta(B_host2, "rel")
    z_rel.release_fit_factor()
    assert z_rel.L_q is None
    assert q_host_spill_nbytes(B_host2) == 0
    z_rel.close()


def test_w24h_audit_ha_pipeline_hi_mask_admit_cleanup_and_room0(tmp_path, monkeypatch):
    """Audit H-A regressions on RouteGHostPipeline & ZetaG:
    - MEDIUM-1: active_len < width masks [active_len, width) even with non-zero weights
      and NaN tail tiles; general asymmetric both=True uses max(l_len, r_len).
    - HIGH-2: _contract_v_face_1q_host includes B_1q_abs in _admit_finalize and cleans up
      B_host on admission/setup failure when consume_fit_factor=True.
    - LOW-2: precompile_contract_v_ahead returns [] early on room_hint <= 0.
    """
    from common.collectives import QHostSpill, device_put_process_local, q_host_spill_nbytes
    from common.gamma_matrices import current_fit_terms
    from common.psi_G_store import load_parent_psi_G
    from common.wfn_transforms import psi_cylinder_tables
    from gw.isdf_fitting import route_g_sample_operands
    from isdf import zeta_mubatch as zmb
    from isdf.core import factor_c_q
    from runtime.padding import padded_axis
    from symmetry_maps import q_negation_index

    mesh = _mesh2x2()
    kgrid = (3, 2, 1)
    fx = _build_periodic_route_g_fixture(
        mesh, ns=1, nb_tot=12, nb_l=4, with_sym=True, kgrid=kgrid, seed=2499)

    p_dev = load_parent_psi_G(
        wfn=fx.wfn, mesh_xy=mesh, meta=fx.meta, band_range=(0, 12), band_chunk=4,
        centroid_indices=None, placement="device", k_domain="ibz", print_fn=lambda *_a: None)
    p_host = load_parent_psi_G(
        wfn=fx.wfn, mesh_xy=mesh, meta=fx.meta, band_range=(0, 12), band_chunk=4,
        centroid_indices=None, placement="host", store_conj=True, k_domain="ibz",
        print_fn=lambda *_a: None)

    P_ = 4
    rep = NamedSharding(mesh, P())
    rank_sh = NamedSharding(mesh, P(("x", "y")))
    fft_grid = fx.meta.fft_grid
    axis = int(np.argmax(fft_grid))
    Q = int(fx.q_sel_ibz.shape[0])
    ngk = int(fx.g_sphere.shape[0])
    q_axis = padded_axis(Q, P_, name="q")
    g_axis = padded_axis(ngk, P_, name="g")
    cyl = psi_cylinder_tables(fx.wfn.box_index(k="full_bz"), fft_grid, axis, ngkmax=ngk)
    zt = zmb.zeta_plane_tables(fx.gvec_comp_ibz, fx.ngk_per_q_ibz, fft_grid, axis, g_axis)
    plane_from_col = np.asarray(jax.device_get(cyl[2]))
    sphere_par = np.asarray(jax.device_get(p_dev.sphere_index), dtype=np.int64)
    g3_np, x_cent = route_g_sample_operands(sphere_par, fft_grid, fx.cidx, fx.k_unfold_plan.lattice)
    g3 = jax.make_array_from_callback(
        g3_np.shape, NamedSharding(mesh, P(None, ("x", "y"), None)), lambda idx: g3_np[idx])
    pslot, phase, anti = zmb.typed_child_G_tables(
        fx.k_unfold_plan, fft_grid=fft_grid, lattice=fx.k_unfold_plan.lattice,
        sphere_par=sphere_par, gvec_child=fx.wfn.gvecs(k="full_bz"),
        ngk_child=fx.wfn.ngk_valid(k="full_bz"), k_child=fx.k_full)
    unf = tuple(device_put_process_local(np.asarray(a), rep) for a in (
        np.asarray(fx.k_unfold_plan.irr_idx, np.int32),
        np.asarray(fx.k_unfold_plan.sym_idx, np.int32), anti,
        np.asarray(fx.k_unfold_plan.spin_action_full, np.complex128), pslot, phase, fx.k_full))
    tabs = (tuple(device_put_process_local(np.asarray(a), rep) for a in cyl[:2]),
            tuple(device_put_process_local(a, rep) for a in zt))
    mb = zmb.best_owner_orbit_batches(fx.k_unfold_plan, fx.meta.n_rmu_padded, P_, c_max=4)
    canon = np.asarray(fx.k_unfold_plan.layout.axis.packed_to_canonical)
    slots = mb.mu[0]
    live = (slots >= 0).astype(np.float64)
    xmu = x_cent[canon[np.clip(slots, 0, None)]] * live[:, None]
    lt = tuple(jax.make_array_from_callback(a.shape, rank_sh, lambda i, a=a: a[i])
               for a in (mb.left_perm[0], mb.left_L[0]))
    kvecs_d = device_put_process_local(fx.k_ibz, rep)
    xmu_d = device_put_process_local(xmu, rep)
    live_d = device_put_process_local(live, rep)
    d_own_sh = NamedSharding(mesh, P(None, None, ("x", "y"), None, None))
    n_par, nb_p, _, ngk_c = p_dev.global_shape(mesh)
    ngk_l = ngk_c // P_
    cbar = jnp.conj(p_dev.psi_G)
    q_neg = q_negation_index(kgrid)
    v_terms = (current_fit_terms(0, None),)

    try:
        # MEDIUM-1: general asymmetric (both=True) with width=8, l_len=2, r_len=5 (< width),
        # non-zero weights and NaN entries in host_tiles[:, 5:]!
        pk = zmb.make_route_g_planes_kernel(
            mesh=mesh, kgrid=kgrid, fft_grid=fft_grid, ns=1, b=int(mb.b),
            q_sel=fx.q_sel_ibz, q_axis=q_axis, q_neg=q_neg, qvec_frac=fx.q_frac_ibz,
            n_col=int(cyl[0].shape[1]), n_s=int(cyl[0].shape[2]),
            plane_from_col=plane_from_col, n_pg=2, axis=axis, n_src=n_par,
            vertices=(0,), c_out=int(mb.c), n_blk=1,
            vertex_terms=v_terms, equal_windows=False, zc_static=zt[0])
        d_abs = jax.ShapeDtypeStruct(
            (n_par, 1, P_ * 2 * int(mb.c), 1, ngk_c + 1), jnp.complex128, sharding=d_own_sh)
        planes_ex = pk.lower(d_abs, kvecs_d, *tabs, unf, lt).compile()

        poisoned_tiles = {}
        for xy, arr in p_host.host_tiles.items():
            cp = arr.copy()
            cp[:, 5:, :, :] = np.nan + 1j * np.nan
            poisoned_tiles[xy] = cp
        # Non-zero w_r beyond active_len=5 proves kernel `hi` mask drops [5, 8)!
        wl_full = np.array([1.0 if i < 2 else 0.0 for i in range(nb_p)], dtype=np.float64)
        wr_dirty = np.ones((nb_p,), dtype=np.float64)
        wr_clean = np.array([1.0 if i < 5 else 0.0 for i in range(nb_p)], dtype=np.float64)

        pipe = zmb.RouteGHostPipeline(
            mesh=mesh, fft_grid=fft_grid, ns=1, b=int(mb.b), n_src=n_par, n_pc=1,
            ngk_l=ngk_l, nb_l_tot=nb_p, planes_ex=planes_ex,
            equal_windows=False, nb_l_split=None, nb_chunk=8)
        out_pipe = pipe.run_batch(
            poisoned_tiles,
            device_put_process_local(wl_full, rep),
            device_put_process_local(wr_dirty, rep),
            kvecs_d, g3, xmu_d, live_d, *tabs, unf, lt,
            l_len=2, r_len=5)
        pipe.close()

        ref_k = zmb.make_route_g_kernel(
            mesh=mesh, kgrid=kgrid, fft_grid=fft_grid, ns=1, b=int(mb.b),
            q_sel=fx.q_sel_ibz, q_axis=q_axis, q_neg=q_neg, qvec_frac=fx.q_frac_ibz,
            n_col=int(cyl[0].shape[1]), n_s=int(cyl[0].shape[2]),
            plane_from_col=plane_from_col, n_pg=2, axis=axis, n_src=n_par,
            vertices=(0,), c_out=int(mb.c), n_blk=1, n_pc=1, nb_chunk=8,
            vertex_terms=v_terms, equal_windows=False, zc_static=zt[0])
        out_ref = ref_k(
            cbar,
            device_put_process_local(wl_full, rep),
            device_put_process_local(wr_clean, rep),
            kvecs_d, g3, xmu_d, live_d, *tabs, unf, lt)
        assert np.all(np.isfinite(np.asarray(out_pipe[0])))
        np.testing.assert_allclose(
            np.asarray(out_pipe[0]), np.asarray(out_ref[0]), rtol=1e-12, atol=1e-12)
    finally:
        p_host.release()

    # HIGH-2 & LOW-2: _admit_finalize receives B_1q_abs, cleans up B_host on failure,
    # and precompile_contract_v_ahead returns [] early on room_hint <= 0.
    rng = np.random.default_rng(2498)
    Q_t, mu_pad, n_rmu, ngkmax, g_tile = 3, 16, 12, 16, 8
    C_np = np.zeros((Q_t, mu_pad, mu_pad), dtype=np.complex128)
    for q in range(Q_t):
        x = _rand_c128(rng, (n_rmu, n_rmu))
        u, _ = np.linalg.qr(x)
        lam = np.geomspace(1e-2, 5.0, n_rmu)
        C_np[q, :n_rmu, :n_rmu] = (u * lam[None, :]) @ u.conj().T
        C_np[q, n_rmu:, n_rmu:] = 5.0 * np.eye(mu_pad - n_rmu)
    face = NamedSharding(mesh, P(None, "x", "y"))
    B_host = factor_c_q(
        device_put_process_local(C_np, face), mesh, n_rmu_logical=n_rmu,
        consume=True, return_q_host_spill=True)
    assert isinstance(B_host, QHostSpill) and q_host_spill_nbytes(B_host) > 0

    b_s = 8
    q_ax = padded_axis(Q_t, P_, name="q")
    g_ax = padded_axis(ngkmax, g_tile, name="g")
    st = zmb.ZStore(
        mesh=mesh, q_axis=q_ax, mu_pad=mu_pad, g_axis=g_ax, b=b_s,
        placement="host", scratch_path=str(tmp_path / "z_err.h5"))
    for beta in range(mu_pad // b_s):
        st.write_batch(
            beta,
            device_put_process_local(
                _rand_c128(rng, (Q_t, b_s, g_ax.carrier)),
                NamedSharding(mesh, P(None, ("x", "y"), None))))
    st.sync()
    zg = zmb.ZetaG(
        st, mesh=mesh, L_q=B_host, lu_piv=None, solver_kind="rank_truncate",
        batched_route="auto", n_rmu_solve=n_rmu, n_rmu=n_rmu, mu_basis=None,
        ngk_per_q=np.full((Q_t,), ngkmax, np.int32),
        gvec_components=np.zeros((Q_t, 3, ngkmax), np.int32),
        path=str(tmp_path / "zeta_err.h5"))

    # LOW-2: room_hint=0 returns [] early without calling _face_step_kernel.
    assert zg.precompile_contract_v_ahead(2, room_hint=0) == []

    # HIGH-2: verify _admit_finalize gets B_1q_abs alongside carry_1q AND releases B_host on error.
    seen_carries = []

    def _boom_admit(mesh_a, carries_a, peak_a, label_a):
        seen_carries.append((zmb._local_bytes(carries_a), label_a))
        raise RuntimeError("injected admission failure")

    monkeypatch.setattr(zmb, "_admit_finalize", _boom_admit)
    v_tbl = np.ones((Q_t, ngkmax), dtype=np.complex128)
    keep = np.zeros((Q_t, 2), dtype=np.int32)
    with pytest.raises(RuntimeError, match="injected admission failure"):
        zg.contract_v(v_tbl, keep=keep, consume_fit_factor=True)
    one_q_m = (mu_pad * mu_pad * 16) // P_
    assert len(seen_carries) == 1
    assert seen_carries[0][0] >= 2 * one_q_m  # includes B_1q_abs + V_1q_abs
    assert zg.L_q is None
    assert q_host_spill_nbytes(B_host) == 0
    zg.close()
