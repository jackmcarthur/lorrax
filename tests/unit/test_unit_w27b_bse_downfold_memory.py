"""Unit tests for Wave 27B-2 BSE OOM route, memory plans, Galerkin/downfold I/O, and opt-in noeh dumps.

Covers:
1. P2 — BSE ``bse_setup.estimate_qbat_bytes`` & ``compute_wfns_fi`` WS-box / ``"face"``
   memory guards + honest fine-grid H-transform pricing in ``build_bse_memory_plan``.
2. P4-D — GW ``build_gw_memory_plan`` calibrations (Resident Screening ``jit(_prep)``,
   Staged Self-Energy early ``Sigma_x``, and tight host-budget ``disk_v + disk_w0`` credit).
3. P3-A — Fused single-pass ``galerkin.fit_galerkin_basis`` sampling (1 ``WFN.h5`` read
   instead of 2, bit-exact parity with separate node/centroid sampling).
4. P3-B — G-sharded host-RAM narrow-window ``WFN.h5`` cache ``downfold_run._cached_wfn_window``
   (1 ``WFN.h5`` read across ``metric.load`` / ``left.load`` / ``sample_psi_small`` +
   unfold parity + clean host-budget streaming fallback).
5. P3-C — Opt-in ``write_noeh_transitions = false`` default in ``gw_config`` & ``bse_jax``
   (skips GB-scale ASCII ``eigenvalues*_noeh.dat`` while keeping ``absorption*_noeh.dat``).
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

_REPO_ROOT = Path(__file__).resolve().parents[2]
_FIXTURE_NA = _REPO_ROOT / "tests" / "hsuite" / "fixture_na"


@pytest.fixture(scope="module", autouse=True)
def _xla_kconv_on_ffiless_cpu():
    """Use native FFI when built, else ``ffi.fft.xla_reference()`` on FFI-less CPU."""
    from ffi import fft as ffi_fft

    try:
        from ffi.loader import load_ffi

        load_ffi("cpu")
        has_host_ffi = True
    except Exception:
        has_host_ffi = False
    if has_host_ffi:
        yield
    else:
        with ffi_fft.xla_reference():
            yield


@pytest.fixture(scope="module")
def mesh2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip(
            f"requires 4 JAX devices (got {len(devs)}; "
            "set XLA_FLAGS=--xla_force_host_platform_device_count=4)"
        )
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _pin_in_process_solves(monkeypatch):
    """Pin ``distributed`` solves on virtual CPU 2x2 mesh to in-process routes."""
    import distrib_la
    import distrib_la.nonnegative as nonnegative

    def _pinned(orig_plan):
        def _pick(op, mesh, **kw):
            if kw.get("backend") == "distributed":
                kw["backend"] = "native2d" if op == "solve_lu" else "auto"
            return orig_plan(op, mesh, **kw)
        return _pick

    monkeypatch.setattr(distrib_la, "plan", _pinned(distrib_la.plan))
    monkeypatch.setattr(nonnegative, "plan", _pinned(nonnegative.plan))


# ===========================================================================
# P2: BSE fine-grid OOM route & honest build_bse_memory_plan
# ===========================================================================


def test_estimate_qbat_bytes_runA_mos2_8x8():
    """Run A (20x20x1 srlr, rank=20,862, wfn_fi_q_chunk=16, P=16) prices arg + temp honestly."""
    from bandstructure.bse_setup import estimate_qbat_bytes

    # Exact Run A geometry: 3x3x1 -> 20x20x1 hexagonal MoS2 8x8 -> (7, 7, 1) WS box,
    # wfn_fi_q_chunk=16 (25 k-chunks x 16 = 400 k-pts -> q_local=1 on P=16).
    total_fft, new_fft = estimate_qbat_bytes(
        rank=20864,
        t_carrier=6144,
        nb_co=608,
        bs=16,
        ndev=16,
        nk_co=9,
        use_grid_fft=True,
        n_box=49,
        fine_grid=(20, 20, 1),
        box_shape=(7, 7, 1),
    )
    # W31-E donated in-place _herm_q_local keeps <= (q_local + 1) * fH_mat live:
    # arg = 27.61 GB (box_fH + box_L) + new = 17.05 GB (2*fH_mat + L_mat + top_block_eigh)
    # = 44.66 GB (still far above the old broken 25.2 GB estimate).
    assert 42.0e9 <= total_fft <= 50.0e9, f"got {total_fft / 1e9:.2f} GB"
    assert 15.0e9 <= new_fft <= 20.0e9, f"got {new_fft / 1e9:.2f} GB"

    # Without WS-box fold (compact fH_R + L_R over nk_co=9 = 5.07 GB/rank):
    # cuts > 20 GB of live operand HBM!
    total_compact, new_compact = estimate_qbat_bytes(
        rank=20864,
        t_carrier=6144,
        nb_co=608,
        bs=16,
        ndev=16,
        nk_co=9,
        use_grid_fft=False,
    )
    assert total_compact < total_fft - 20.0e9
    assert 20.0e9 <= total_compact <= 26.0e9
    assert 15.0e9 <= new_compact <= 20.0e9


def test_build_bse_memory_plan_runA_honest_htransform_and_face_fallback():
    """build_bse_memory_plan includes fine-grid htransform and reflects face fallback."""
    from common.memory_plan import build_bse_memory_plan

    common_kw = dict(
        nk_bse=400,
        n_val=64,
        n_cond=64,
        n_mu=6144,
        nspinor=1,
        tda=True,
        n_roots=300,
        max_subspace=616,
        mesh_shape=(4, 4),
        limit_bytes=79.5e9,
        total_bytes=80.0e9,
        backend="gpu",
        include_w=True,
        densified=True,
        nk_coarse=9,
        ht_nb_fit=608,
        ht_rank=20862,
        wfn_fi_q_chunk=16,
        kgrid_coarse=(3, 3, 1),
        kgrid_fine=(20, 20, 1),
    )

    plan_66 = build_bse_memory_plan(budget_bytes=66.36e9, **common_kw)
    assert [s.name for s in plan_66.stages] == [
        "1. Inputs & W_densify",
        "2. Fine-grid htransform",
        "3. Davidson solve",
    ]
    # Old plan predicted 12.79 GB (6.2x miss!). Honest plan prices fine-grid
    # htransform (~23.1 GB after W31-E donated _herm_q_local and WS-box guard).
    ht_stage = plan_66.stages[1]
    assert 20.0e9 <= ht_stage.peak_bytes <= 30.0e9
    assert plan_66.peak_bytes == max(s.peak_bytes for s in plan_66.stages)
    assert plan_66.peak_bytes <= plan_66.budget_bytes

    # At tight 24 GB budget, q-batched exceeds 90% room -> plan routes to "face"!
    plan_24 = build_bse_memory_plan(budget_bytes=24.0e9, **common_kw)
    ht_tight = plan_24.stages[1]
    assert "face" in ht_tight.bottleneck
    assert ht_tight.peak_bytes < ht_stage.peak_bytes

    # Oversized wfn_fi_q_chunk=80 (q_local=5) at 66 GB also forces "face" instead of OOM!
    plan_big_chunk = build_bse_memory_plan(
        budget_bytes=66.36e9, **{**common_kw, "wfn_fi_q_chunk": 80}
    )
    assert "face" in plan_big_chunk.stages[1].bottleneck
    assert plan_big_chunk.stages[1].peak_bytes < 15.0e9


def test_compute_wfns_fi_tight_room_skips_ws_box_and_routes_face(mesh2x2, monkeypatch):
    """Tight room skips WS-box fold and forces 'face' route with exact parity."""
    from bandstructure import bse_setup
    from isdf import galerkin
    from lxkit import memory

    _pin_in_process_solves(monkeypatch)
    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(1 << 28)
    rng = np.random.default_rng(7)
    grid = (4, 4, 4)
    kgrid = (2, 2, 1)
    fine_grid = (4, 4, 1)
    nk = int(np.prod(kgrid))
    nb, ns, ng = 8, 1, 16
    cells = rng.choice(int(np.prod(grid)), size=ng, replace=False).astype(np.int32)
    coef = (rng.standard_normal((nk, nb, ns, ng))
            + 1j * rng.standard_normal((nk, nb, ns, ng))) / np.sqrt(ng)
    energies = np.sort(rng.uniform(-2.0, 1.5, size=(nk, nb)), axis=1)
    kfull = np.stack(
        np.meshgrid(*[np.arange(n) / n for n in kgrid], indexing="ij"), axis=-1
    ).reshape(-1, 3)

    class _Loader:
        nbands = nb
        ngkmax = ng
        nspinor = ns
        fft_grid = grid
        nkpts = nk
        avec = np.eye(3)
        alat = 8.0

        def box_index(self, *, k):
            return np.broadcast_to(cells, (nk, ng)).copy()

        def kvecs(self, *, k):
            return kfull

        def load(self, *, bands, k, sharding, **kwargs):
            lo, hi = bands
            return jax.make_array_from_callback(
                (nk, hi - lo, ns, ng),
                NamedSharding(mesh2x2, sharding),
                lambda idx: coef[:, lo:hi][idx],
            )

    sym = SimpleNamespace(
        sym_matrices=np.asarray([np.eye(3, dtype=int), -np.eye(3, dtype=int)]),
        translations=np.zeros((2, 3)),
    )
    meta = SimpleNamespace(
        nspinor=ns, mu_basis=None, fft_grid=grid, nk_tot=nk,
        kgrid=kgrid, sys_dim=3, b_id_4_user=nb,
    )
    # Build orbit-closed nodes & centroids (under inversion).
    raw_c = np.asarray(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1],
         [0, 1, 1], [1, 1, 1], [2, 0, 0], [0, 2, 0], [0, 0, 2], [2, 2, 0]],
        dtype=np.int64,
    )
    centroids = np.unique(
        np.concatenate([raw_c, (-raw_c) % np.asarray(grid)]), axis=0
    )
    basis = galerkin.fit_galerkin_basis(
        _Loader(), sym, meta, centroids, mesh2x2, (0, nb),
    )

    # Reference run: ample room (grid_fft + q-batched).
    ref_routes: list[tuple[str, ...]] = []
    orig_admit = bse_setup.admit_node_route

    def _spy_admit_ref(*args, **kwargs):
        ref_routes.append(tuple(kwargs.get("routes", ())))
        return orig_admit(*args, **kwargs)

    from common import gpu_utils
    monkeypatch.setattr(gpu_utils, "shared_device_room", lambda _tag: int(16e9))
    monkeypatch.setattr(bse_setup, "admit_node_route", _spy_admit_ref)
    ref = bse_setup.compute_wfns_fi(
        ctilde=basis.ctilde,
        B_at_mu=basis.basis_at_nodes,
        enk_sigma=energies.T,
        kgrid_co=kgrid,
        kgrid_fine=fine_grid,
        band_window_fi=(0, nb - 2),
        mesh_xy=mesh2x2,
        batch_size=8,
    )
    assert ref_routes and "q-batched" in ref_routes[0]

    # Tight run: room = 1024 bytes forces BOTH WS-box skip AND "face" route.
    # Keep build_fH_R's receipt eigh and R-image build above the tight threshold so
    # compute_wfns_fi enters its non-streamed WS-box guard & face-routing path cleanly
    # (and FFI-less CPU does not trip GATE eigh_capacity_route on the receipt eigh).
    tight_routes: list[tuple[str, ...]] = []
    tight_logs: list[str] = []

    def _spy_admit_tight(*args, **kwargs):
        tight_routes.append(tuple(kwargs.get("routes", ())))
        return orig_admit(*args, **kwargs)

    monkeypatch.setattr(
        gpu_utils,
        "shared_device_room",
        lambda tag: 1024 if str(tag).startswith("bse_setup.") else int(16e9),
    )
    monkeypatch.setattr(bse_setup, "admit_node_route", _spy_admit_tight)
    tight = bse_setup.compute_wfns_fi(
        ctilde=basis.ctilde,
        B_at_mu=basis.basis_at_nodes,
        enk_sigma=energies.T,
        kgrid_co=kgrid,
        kgrid_fine=fine_grid,
        band_window_fi=(0, nb - 2),
        mesh_xy=mesh2x2,
        batch_size=8,
        log_fn=tight_logs.append,
    )
    assert tight_routes == [("face",)]
    assert any("skipping WS-box fold" in ln for ln in tight_logs)
    np.testing.assert_allclose(
        np.asarray(tight.enk_full), np.asarray(ref.enk_full), atol=1e-11, rtol=1e-11
    )
    # Wavefunction norms per (k, band) match identically (eigenvector phases may differ).
    psi_ref = np.asarray(ref.psi_rmu_Y)
    psi_tight = np.asarray(tight.psi_rmu_Y)
    np.testing.assert_allclose(
        np.abs(psi_tight) ** 2, np.abs(psi_ref) ** 2, atol=1e-10, rtol=1e-10
    )


# ===========================================================================
# P4-D: GW MEMORY PLAN tightening (Run A Resident + Run B Staged / Host)
# ===========================================================================


def test_gw_memory_plan_runA_and_runB_calibrated():
    """GW MEMORY PLAN reflects Resident jit(_prep), Staged early Sigma_x, and disk_v+disk_w0 host credit."""
    from common.memory_plan import build_gw_memory_plan

    base_kw = dict(
        nk=9,
        nq_irr=5,
        nb_sigma=256,
        nb_chi=5057,
        n_mu=45120,
        nspinor=1,
        mesh_shape=(4, 4),
        limit_bytes=79.5e9,
        total_bytes=80.0e9,
        backend="CUDA",
        ngkmax=229000,
        ng_zeta=126784,
        compute_mode="gn_ppm",
        n_parent=5,
        fft_grid=(144, 144, 60),
    )

    # Run A: Resident 66 GB device, 54.7 GB host. With Wave 28F donated LU + Wave 31.8
    # room-aware dyson_q_chunk (qc=3/5) and dyson_a_build_q_block, Screening batches
    # deeper inside the 66 GB budget (~61.0 GB <= 66.0 GB) while staying resident.
    plan_a = build_gw_memory_plan(
        budget_bytes=66.0e9, host_budget_bytes=54.7e9, **base_kw
    )
    scr_a = next(s for s in plan_a.stages if "Screening" in s.name)
    assert 41.0e9 <= scr_a.peak_bytes <= 66.0e9, f"Run A Screening={scr_a.peak_bytes / 1e9:.2f} GB"
    assert "dist Dyson" in scr_a.bottleneck

    # Run B: Staged 19 GB device, 17.5 GB host. Wave 27D/27F streamed host V_q
    # into Sigma_x & host-direct radix tail selection, plus 2-slab host poles,
    # keep Screening ~14-19 GB, Self-Energy ~8-19 GB (strictly <= 19 GB budget),
    # and Host RSS bounded under the 17.5 GB host budget via disk_v + disk_w0.
    plan_b = build_gw_memory_plan(
        budget_bytes=19.0e9, host_budget_bytes=17.5e9, **base_kw
    )
    plan_b_unbounded_host = build_gw_memory_plan(
        budget_bytes=19.0e9, host_budget_bytes=None, **base_kw
    )
    scr_b = next(s for s in plan_b.stages if "Screening" in s.name)
    sig_b = next(s for s in plan_b.stages if "Self-energy" in s.name)
    assert 13.5e9 <= scr_b.peak_bytes <= 19.5e9, f"Run B Screening={scr_b.peak_bytes / 1e9:.2f} GB"
    assert 7.0e9 <= sig_b.peak_bytes <= 19.0e9, f"Run B Sigma={sig_b.peak_bytes / 1e9:.2f} GB"
    assert "host" in sig_b.bottleneck or "disk" in sig_b.bottleneck
    assert plan_b.host_peak_bytes is not None
    assert plan_b_unbounded_host.host_peak_bytes is not None
    assert plan_b.host_peak_bytes < 35.0e9, f"Run B Host={plan_b.host_peak_bytes / 1e9:.2f} GB"
    assert plan_b.host_peak_bytes < plan_b_unbounded_host.host_peak_bytes - 10.0e9


# ===========================================================================
# P3-A: Fused galerkin.fit_galerkin_basis single WFN read + bit-exact parity
# ===========================================================================


@pytest.mark.parametrize("scale_cent", [1, 2])
def test_galerkin_fused_sample_single_wfn_read_and_exact_parity(
    mesh2x2, monkeypatch, scale_cent
):
    """fit_galerkin_basis samples nodes & distinct centroids in ONE WFN read with 0.0 diff."""
    from common import psi_G_store
    from isdf import galerkin

    _pin_in_process_solves(monkeypatch)
    rng = np.random.default_rng(13 + scale_cent)
    grid = (5, 5, 5)
    cent_lat = tuple(int(v * scale_cent) for v in grid)
    kgrid = (2, 2, 1)
    nk = int(np.prod(kgrid))
    nb, ns, ng = 8, 1, 20
    cells = rng.choice(int(np.prod(grid)), size=ng, replace=False).astype(np.int32)
    coef = (rng.standard_normal((nk, nb, ns, ng))
            + 1j * rng.standard_normal((nk, nb, ns, ng))) / np.sqrt(ng)
    kfull = np.stack(
        np.meshgrid(*[np.arange(n) / n for n in kgrid], indexing="ij"), axis=-1
    ).reshape(-1, 3)

    load_calls: list[tuple[int, int]] = []

    class _CountingLoader:
        nbands = nb
        ngkmax = ng
        nspinor = ns
        fft_grid = grid
        nkpts = nk
        avec = np.eye(3)
        alat = 8.0

        def box_index(self, *, k):
            return np.broadcast_to(cells, (nk, ng)).copy()

        def kvecs(self, *, k):
            return kfull

        def load(self, *, bands, k, sharding, **kwargs):
            lo, hi = int(bands[0]), int(bands[1])
            load_calls.append((lo, hi))
            return jax.make_array_from_callback(
                (nk, hi - lo, ns, ng),
                NamedSharding(mesh2x2, sharding),
                lambda idx: coef[:, lo:hi][idx],
            )

    sym = SimpleNamespace(
        sym_matrices=np.asarray([np.eye(3, dtype=int), -np.eye(3, dtype=int)]),
        translations=np.zeros((2, 3)),
    )
    meta = SimpleNamespace(
        nspinor=ns, mu_basis=None, fft_grid=grid, nk_tot=nk,
        kgrid=kgrid, sys_dim=3, b_id_4_user=nb,
    )

    def _closed(seed, count):
        r = np.random.default_rng(seed)
        pts = r.integers(0, grid[0], size=(count, 3), dtype=np.int64)
        return np.unique(
            np.concatenate([pts, (-pts) % np.asarray(grid)]), axis=0
        )

    nodes = _closed(101, 12)
    centroids_base = _closed(202, 10)
    centroids = centroids_base * scale_cent

    # Count invocations of load_parent_psi_G during fit_galerkin_basis.
    psi_store_calls = [0]
    orig_load_parent = psi_G_store.load_parent_psi_G

    def _spy_load_parent(*args, **kwargs):
        psi_store_calls[0] += 1
        return orig_load_parent(*args, **kwargs)

    monkeypatch.setattr(psi_G_store, "load_parent_psi_G", _spy_load_parent)

    loader = _CountingLoader()
    basis = galerkin.fit_galerkin_basis(
        loader, sym, meta, centroids, mesh2x2, (0, nb),
        centroid_lattice=cent_lat,
        node_indices=nodes,
        node_lattice=grid,
        band_chunk_size=nb,
    )
    # Single WFN.h5 pass instead of 2!
    assert psi_store_calls[0] == 1
    assert len(load_calls) == 1

    # Bit-exact comparison against separate 2-pass _sample(nodes) + _sample(centroids).
    monkeypatch.setattr(psi_G_store, "load_parent_psi_G", orig_load_parent)
    phi_nodes_ref = galerkin._sample(
        _CountingLoader(), meta, nodes, grid, False, mesh2x2, (0, nb), nb
    )
    phi_cent_ref = galerkin._sample(
        _CountingLoader(), meta, centroids, cent_lat, False, mesh2x2, (0, nb), nb
    )
    target_face_ref = galerkin._nodal_face(
        phi_cent_ref, np.arange(len(centroids)), mesh2x2
    )
    target_ref = galerkin._compact_rows(target_face_ref, nb, mesh2x2)

    np.testing.assert_allclose(
        np.asarray(basis.basis_at_nodes.target),
        np.asarray(target_ref),
        atol=1e-14,
        rtol=0.0,
    )
    assert np.array_equal(
        np.asarray(basis.basis_at_nodes.target), np.asarray(target_ref)
    )
    # Also verify _sample with extra_indices returns bitwise identical arrays.
    phi_n2, phi_c2 = galerkin._sample(
        _CountingLoader(), meta, nodes, grid, False, mesh2x2, (0, nb), nb,
        extra_indices=centroids, extra_lattice=cent_lat,
    )
    assert np.array_equal(np.asarray(phi_n2), np.asarray(phi_nodes_ref))
    assert np.array_equal(np.asarray(phi_c2), np.asarray(phi_cent_ref))


# ===========================================================================
# P3-B: G-sharded narrow fit-window WFN.h5 host cache in downfold_run.py
# ===========================================================================


def test_downfold_cached_wfn_window_single_read_and_exact_parity(mesh2x2):
    """_cached_wfn_window reads WFN.h5 ONCE and serves IBZ, odd chunks, & full_bz bit-exact."""
    from common.wfn_transforms import band_sphere_spec
    from gw.downfold_run import _cached_wfn_window
    from wfn_loader import IBZRows, WfnLoader

    spec = band_sphere_spec()
    with WfnLoader(_FIXTURE_NA / "WFN.h5", mesh=mesh2x2) as wfn:
        b_lo, b_hi = 2, min(8, int(wfn.nbands))
        nk_ibz = int(wfn.nkpts)
        nk_full = int(wfn.symmetry().nk_tot)
        sub_k_ibz = IBZRows((0,))
        sub_k_ibz2 = IBZRows(tuple(range(min(2, nk_ibz))))
        sub_k_full = [k for k in (min(2, nk_full - 1), 0, min(1, nk_full - 1))]
        # Deduplicate while preserving order (full_k_parent_groups forbids duplicates).
        sub_k_full = list(dict.fromkeys(sub_k_full))

        # Reference uncached reads.
        ref_metric1 = np.asarray(wfn.load(bands=(b_lo, b_lo + 2), k=sub_k_ibz, sharding=spec))
        ref_metric_odd = np.asarray(wfn.load(bands=(b_lo + 1, b_lo + 4), k=sub_k_ibz2, sharding=spec))
        ref_ibz_full = np.asarray(wfn.load(bands=(b_lo, b_hi), k="ibz", sharding=spec))
        ref_full_bz = np.asarray(wfn.load(bands=(b_lo, b_lo + 4), k="full_bz", sharding=spec))
        ref_full_sub = np.asarray(wfn.load(bands=(b_lo + 1, b_lo + 4), k=sub_k_full, sharding=spec))
        ref_outside = np.asarray(wfn.load(bands=(0, 2), k="ibz", sharding=spec))

        # Wrap wfn.load with a call counter to prove disk reads happen ONLY during populate.
        orig_load = wfn.load
        disk_calls: list[tuple[tuple[int, int], object]] = []

        def _counting_load(*, bands, k="full_bz", sharding=None, bispinor=False, bispinor_lift=None):
            disk_calls.append((tuple(int(v) for v in bands), k))
            return orig_load(
                bands=bands, k=k, sharding=sharding,
                bispinor=bispinor, bispinor_lift=bispinor_lift,
            )

        wfn.load = _counting_load
        with _cached_wfn_window(wfn, mesh2x2, (b_lo, b_hi)) as active:
            assert active is True
            n_populate_calls = len(disk_calls)
            assert n_populate_calls == 1
            assert disk_calls[0] == ((b_lo, b_hi), "ibz")

            # Serve all 5 consumer patterns with ZERO extra WFN.h5 reads!
            got_metric1 = np.asarray(wfn.load(bands=(b_lo, b_lo + 2), k=sub_k_ibz, sharding=spec))
            got_metric_odd = np.asarray(wfn.load(bands=(b_lo + 1, b_lo + 4), k=sub_k_ibz2, sharding=spec))
            got_ibz_full = np.asarray(wfn.load(bands=(b_lo, b_hi), k="ibz", sharding=spec))
            got_full_bz = np.asarray(wfn.load(bands=(b_lo, b_lo + 4), k="full_bz", sharding=spec))
            got_full_sub = np.asarray(wfn.load(bands=(b_lo + 1, b_lo + 4), k=sub_k_full, sharding=spec))

            assert len(disk_calls) == n_populate_calls

            # IBZ / IBZRows: bitwise identical (0.0 diff, pure permutation).
            assert np.array_equal(got_metric1, ref_metric1)
            assert np.array_equal(got_metric_odd, ref_metric_odd)
            assert np.array_equal(got_ibz_full, ref_ibz_full)
            # Full-BZ unfolded: machine-precision identical (< 1e-14).
            np.testing.assert_allclose(got_full_bz, ref_full_bz, atol=1e-14, rtol=0.0)
            np.testing.assert_allclose(got_full_sub, ref_full_sub, atol=1e-14, rtol=0.0)

            # Out-of-window read cleanly delegates to orig_load.
            got_outside = np.asarray(wfn.load(bands=(0, 2), k="ibz", sharding=spec))
            assert len(disk_calls) == n_populate_calls + 1
            assert np.array_equal(got_outside, ref_outside)

        # Restored cleanly on exit.
        assert wfn.load is _counting_load


def test_downfold_cached_wfn_window_falls_back_when_over_budget(mesh2x2, monkeypatch):
    """When narrow window exceeds host RAM cap, _cached_wfn_window falls back seamlessly."""
    from common import gpu_utils
    from gw.downfold_run import _cached_wfn_window
    from wfn_loader import WfnLoader

    monkeypatch.setattr(gpu_utils, "host_bytes_per_process", lambda _frac=0.9: 1024.0)
    with WfnLoader(_FIXTURE_NA / "WFN.h5", mesh=mesh2x2) as wfn:
        orig_load = wfn.load
        calls = [0]

        def _spy(*args, **kwargs):
            calls[0] += 1
            return orig_load(*args, **kwargs)

        wfn.load = _spy
        with _cached_wfn_window(wfn, mesh2x2, (2, 6)) as active:
            assert active is False
            assert calls[0] == 0
            assert wfn.load is _spy


# ===========================================================================
# P3-C: Opt-in write_noeh_transitions = false
# ===========================================================================


def test_write_noeh_transitions_key_registration_and_parsing(tmp_path):
    """write_noeh_transitions is registered in BSE_DECK_KEYS + BSE_KEYS and defaults to False."""
    from bse import bse_jax
    from gw.gw_config import BSE_DECK_KEYS

    assert "write_noeh_transitions" in BSE_DECK_KEYS
    assert "write_noeh_transitions" in bse_jax.BSE_KEYS

    deck_default = tmp_path / "bse_default.in"
    deck_default.write_text(
        "[cohsex]\n"
        f"wfn_file = {_FIXTURE_NA / 'WFN.h5'}\n"
        "sys_dim = 3\n"
        "number_bands_protected = 10\n"
        "number_bands = 10\n"
        "centroids_file = centroids.txt\n"
        "number_val_bands_fine = 2\n"
        "number_cond_bands_fine = 2\n",
        encoding="utf-8",
    )
    parser = bse_jax.build_parser()
    _schema, args_def, _named = bse_jax._deck_settings(str(deck_default), parser)
    assert args_def.write_noeh_transitions is False

    deck_opt_in = tmp_path / "bse_optin.in"
    deck_opt_in.write_text(
        deck_default.read_text(encoding="utf-8") + "write_noeh_transitions = true\n",
        encoding="utf-8",
    )
    _schema, args_on, _named = bse_jax._deck_settings(str(deck_opt_in), parser)
    assert args_on.write_noeh_transitions is True


@pytest.mark.parametrize("write_noeh", [False, True])
def test_write_noeh_transitions_gates_ascii_noeh_dump(
    mesh2x2, tmp_path, monkeypatch, write_noeh
):
    """Default write_noeh_transitions=False skips eigenvalues*_noeh.dat while keeping spectra."""
    import jax.numpy as jnp
    from bse import absorption_common, bse_io, bse_jax, bse_solve

    bse_jax._load_deps()

    deck = tmp_path / f"bse_{int(write_noeh)}.in"
    deck.write_text(
        "[cohsex]\n"
        f"wfn_file = {_FIXTURE_NA / 'WFN.h5'}\n"
        "sys_dim = 3\n"
        "number_val_bands_fine = 2\n"
        "number_cond_bands_fine = 2\n",
        encoding="utf-8",
    )

    nv, nc, nk = 2, 2, 1
    data = {
        "nkx": 1, "nky": 1, "nkz": 1,
        "n_val": nv, "n_cond": nc, "n_val_pad": nv, "n_cond_pad": nc,
        "n_occ": 2,
        "psi_c_X": jnp.zeros((1, 1, 1, 1), dtype=jnp.complex128),
        "eps_v": jnp.array([[-0.5, -0.2]], dtype=jnp.float64),
        "eps_c": jnp.array([[0.3, 0.6]], dtype=jnp.float64),
        "densified": False,
        "exchange_channel": "singlet",
    }

    from file_io import restart_bundle

    monkeypatch.setattr(bse_jax, "_find_restart_file", lambda _p: str(tmp_path / "rst.h5"))
    monkeypatch.setattr(bse_jax, "create_mesh_2d", lambda: mesh2x2)
    monkeypatch.setattr(
        bse_io, "load_bse_data_from_restart_sharded", lambda *a, **kw: data
    )
    monkeypatch.setattr(
        bse_solve, "solve_bse_sharded",
        lambda *a, **kw: (
            jnp.array([0.4, 0.7], dtype=jnp.float64),
            jnp.zeros((2, nc, nv, nk), dtype=jnp.complex128),
            None,
        ),
    )
    monkeypatch.setattr(
        bse_solve, "davidson_stop_line", lambda **kw: "CONVERGED"
    )
    monkeypatch.setattr(
        restart_bundle, "read_metadata",
        lambda _p: {"energies": np.array([[-0.5, -0.2, 0.3, 0.6]])},
    )
    monkeypatch.setattr(bse_io, "resolve_n_occ", lambda *a, **kw: 2)
    monkeypatch.setattr(
        absorption_common, "window_dipoles",
        lambda *a, **kw: (
            np.ones((3, nc, nv, nk), dtype=np.complex128),
            np.ones((nc, nv, nk), dtype=np.float64),
        ),
    )
    monkeypatch.setattr(
        absorption_common, "window_transition_energies",
        lambda *a, **kw: np.ones((nc, nv, nk), dtype=np.float64),
    )
    monkeypatch.setattr(
        absorption_common, "window_band_energies",
        lambda *a, **kw: (np.array([[0.3, 0.6]]), np.array([[-0.5, -0.2]])),
    )
    monkeypatch.setattr(
        absorption_common, "build_dipole_vector_bse",
        lambda d_a, **kw: d_a,
    )
    monkeypatch.setattr(
        absorption_common, "exciton_dipoles_distributed",
        lambda *a, **kw: np.ones((2, 3), dtype=np.complex128),
    )
    monkeypatch.setattr(
        absorption_common, "polarization_directions",
        lambda *a, **kw: (np.eye(3), ("b1", "b2", "b3")),
    )

    seen_noeh_arg: list[object] = []
    seen_spectra_calls: list[int] = []

    def _fake_write_roots(input_file, energies_ev, dipoles, nk_arg, *, noeh=None, **kw):
        seen_noeh_arg.append(noeh)
        return [str(tmp_path / "eigenvalues_b1.dat")]

    def _fake_write_spectra(**kw):
        seen_spectra_calls.append(1)
        return [
            str(tmp_path / "absorption_b1_eh.dat"),
            str(tmp_path / "absorption_b1_noeh.dat"),
        ]

    monkeypatch.setattr(bse_jax, "_write_all_roots", _fake_write_roots)
    monkeypatch.setattr(absorption_common, "write_state_spectra", _fake_write_spectra)

    res = bse_jax._preview_lanczos(
        str(deck),
        n_val=nv,
        n_cond=nc,
        n_eig=2,
        write_noeh_transitions=write_noeh,
        dipole_file=str(tmp_path / "dipole.h5"),
        spectrum={
            "polarization": None,
            "width_ev": 0.1,
            "kind": "gaussian",
            "omegas_ev": np.linspace(0.0, 5.0, 11),
            "no_eps1": False,
            "prefix": str(tmp_path / "absorption"),
        },
        cell_volume=100.0,
        kgrid=(1, 1, 1),
    )

    # Broadened absorption_noeh.dat spectrum is ALWAYS written when dipole_file is given.
    assert seen_spectra_calls == [1]
    assert len(seen_noeh_arg) == 1
    if write_noeh:
        assert seen_noeh_arg[0] is not None
        assert res["noeh_files"] == (str(tmp_path / "eigenvalues_b1_noeh.dat"),)
    else:
        assert seen_noeh_arg[0] is None
        assert res["noeh_files"] == ()
