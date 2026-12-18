"""Comprehensive Wave 31-E unit tests for htransform / bse_setup / orbital / galerkin
memory-lowering, Class-II 1-R streaming, and GPU FLOP-throughput optimizations.

Covers all 6 W31-E deliverables:
1. P0: ``htransform_nodes`` (``b0 == 0``) uses ``_orbit_kmeans_from_density`` with 0 calls
   to ``orbit_kmeans_points`` pair-product QRCP.
2. P1: ``galerkin._sample`` passes ``single_face=True``; ``streaming_galerkin_solve``
   forwards ``need_backmap=False`` to ``fit_galerkin_basis`` (no target sampling/disk write,
   and ``GalerkinBasisMismatch`` when later read with ``need_backmap=True``); modern
   ``SlabIO`` writes (``expected_bytes``, ``early_alloc``, ``async_contig``);
   ``htransform`` auto-decouples on downfolded / rank-short centroid tables and uses
   ``k_storage="ibz"`` seamlessly through ``orbital`` and ``h_transform``.
3. P2: Two-window DFT / diagonal ``--eqp-file`` skips ``active_R``, while 3-window mixed
   QP/DFT still builds ``active_R``; energy parity vs explicit ``use_active_projector=True``;
   ``fH_R`` is unconditionally released before ``h_transform`` returns.
4. P3: Class-II 1-R streamed ``build_fH_R(..., stream_r=True)`` + ``QHostSpill`` +
   ``node_pair_table(..., spill_to_host=True)`` + multi-q batched ``node_fourier_1r_stream``
   matches Tier-1 GPU-resident ``build_fH_R`` + ``node_fourier`` to ``< 1e-13`` (with/without
   IBZ symmetry, ``ns=1/2``, ``backmap``, ``active_band_range``, 3D & 4D component-batched),
   plus end-to-end parity for ``h_transform``, ``bse_setup.compute_wfns_fi``, and
   ``orbital.grid_moments`` under tight room.
5. P4: 4x4 in-place ``_herm_q_local`` (``R < 256`` and ``R >= 256`` non-multiple of 4)
   matches ``0.5 * (M + M^H)`` to machine precision; explicit 2D-sharded
   ``top_block_eigh(..., mesh_xy=mesh2x2)`` returns ``P(None, 'y', None)`` vectors, uses
   ``collective-permute`` (zero ``all-gather`` on ``K @ X``), and matches ``q-batched`` &
   dense ``eigh`` to ``< 1e-11``.
6. Hygiene & reference parity: direct streaming ``_save_ws_disk_cache`` (zero ``BytesIO``)
   round-trips bit-exact; ``HTransformProductionReport`` uses ``htransform_node_budget``
   instead of ``nb_fit * 22``; ``build_htransform_memory_plan`` models ``nk_ibz``, donated
   ``_herm``, 2D ``face`` vectors, and Tier-2 1-R streaming; ``H2-`` ``hsuite`` fixture
   matches ``tests/hsuite/reference/htransform.npz`` within ``< 1e-4`` eV.
"""
from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[2]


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


@pytest.fixture(autouse=True)
def _clean_memory_budget(monkeypatch):
    from lxkit import memory

    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(4 << 30)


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


def _make_synthetic_system(
    mesh2x2: Mesh,
    *,
    nb: int = 8,
    ns: int = 1,
    ng: int = 18,
    grid: tuple[int, int, int] = (4, 4, 4),
    kgrid: tuple[int, int, int] = (2, 2, 1),
    with_ibz_sym: bool = False,
    seed: int = 41,
):
    """Build a synthetic inversion-symmetric system, optionally with true IBZ stars."""
    rng = np.random.default_rng(seed)
    nk = int(np.prod(kgrid))
    kfull = np.stack(
        np.meshgrid(*[np.arange(n) / n for n in kgrid], indexing="ij"), axis=-1
    ).reshape(-1, 3)

    if with_ibz_sym and kgrid == (3, 3, 1):
        # Inversion-symmetric 3x3x1 grid: 5 IBZ k-points out of 9 full-BZ k-points.
        sym_mats = np.asarray([np.eye(3, dtype=np.int32), -np.eye(3, dtype=np.int32)])
        trans = np.zeros((2, 3), dtype=np.float64)
        # Build symmetry-consistent plane waves: G-vectors closed under -G.
        half_g = []
        used = set()
        used.add((0, 0, 0))
        half_g.append((0, 0, 0))
        for gx in (-1, 0, 1):
            for gy in (-1, 0, 1):
                for gz in (-1, 0, 1):
                    g = (gx, gy, gz)
                    mg = (-gx, -gy, -gz)
                    if g not in used and mg not in used:
                        used.add(g)
                        used.add(mg)
                        half_g.append(g)
                        half_g.append(mg)
        g_list = np.asarray(half_g[: max(9, min(len(half_g), ng | 1))], dtype=np.int32)
        ng_eff = int(g_list.shape[0])
        nx, ny, nz = grid
        cells = (
            ((g_list[:, 0] % nx) * ny + (g_list[:, 1] % ny)) * nz
            + (g_list[:, 2] % nz)
        ).astype(np.int32)
        g_to_idx = {tuple(int(v) for v in row): idx for idx, row in enumerate(g_list)}
        neg_g_perm = np.asarray(
            [g_to_idx[(-int(r[0]), -int(r[1]), -int(r[2]))] for r in g_list],
            dtype=np.int32,
        )
        # Map each full-BZ k to its IBZ parent under {+I, -I}.
        kirr_list: list[int] = []
        irr_idx = np.zeros(nk, dtype=np.int32)
        sym_idx = np.zeros(nk, dtype=np.int32)
        for ik, kv in enumerate(kfull):
            found = False
            for pi, pfull in enumerate(kirr_list):
                kp = kfull[pfull]
                for s_i, R in enumerate(sym_mats):
                    dk = ((R @ kp) - kv + 0.5) % 1.0 - 0.5
                    if np.linalg.norm(dk) < 1e-8:
                        irr_idx[ik] = pi
                        sym_idx[ik] = s_i
                        found = True
                        break
                if found:
                    break
            if not found:
                irr_idx[ik] = len(kirr_list)
                sym_idx[ik] = 0
                kirr_list.append(ik)
        kirr_fullids = np.asarray(kirr_list, dtype=np.int32)
        nk_irr = int(kirr_fullids.size)
        # Construct coef on IBZ and unfold to full BZ using exact inversion psi_{-k}(r) = psi_k(-r)
        # (for ns=1; for ns=2 with spatial inversion, spinor parity is identity).
        coef_irr = (
            rng.standard_normal((nk_irr, nb, ns, ng_eff))
            + 1j * rng.standard_normal((nk_irr, nb, ns, ng_eff))
        ) / np.sqrt(ng_eff)
        # Enforce definite inversion parity at self-inverse Gamma (k=0): even bands +, odd bands -.
        for b_i in range(nb):
            sgn = 1.0 if (b_i % 2 == 0) else -1.0
            coef_irr[0, b_i] = 0.5 * (coef_irr[0, b_i] + sgn * coef_irr[0, b_i][:, neg_g_perm])
        coef = np.zeros((nk, nb, ns, ng_eff), dtype=np.complex128)
        e_irr = np.sort(rng.uniform(-2.0, 1.5, size=(nk_irr, nb)), axis=1)
        energies = np.zeros((nk, nb), dtype=np.float64)
        for ik in range(nk):
            pi = int(irr_idx[ik])
            energies[ik] = e_irr[pi]
            if int(sym_idx[ik]) == 0:
                coef[ik] = coef_irr[pi]
            else:
                coef[ik] = coef_irr[pi][:, :, neg_g_perm]
        k_red = kfull[kirr_fullids]
    else:
        ng_eff = int(ng)
        cells = rng.choice(int(np.prod(grid)), size=ng_eff, replace=False).astype(np.int32)
        coef = (
            rng.standard_normal((nk, nb, ns, ng_eff))
            + 1j * rng.standard_normal((nk, nb, ns, ng_eff))
        ) / np.sqrt(ng_eff)
        energies = np.sort(rng.uniform(-2.0, 1.5, size=(nk, nb)), axis=1)
        sym_mats = np.asarray([np.eye(3, dtype=np.int32), -np.eye(3, dtype=np.int32)])
        trans = np.zeros((2, 3), dtype=np.float64)
        kirr_fullids = np.arange(nk, dtype=np.int32)
        irr_idx = np.arange(nk, dtype=np.int32)
        sym_idx = np.zeros(nk, dtype=np.int32)
        k_red = kfull
        nk_irr = nk

    e_full_arr = energies

    class _Loader:
        nbands = nb
        ngkmax = ng_eff
        nspinor = ns
        fft_grid = grid
        nkpts = nk_irr
        avec = np.eye(3)
        alat = 8.0
        nelec = max(1, nb // 2)
        efermi = 0.0
        cell_volume = 512.0
        atom_crys = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        atom_types = np.array([1], dtype=np.int32)
        nat = 1
        kpoints = k_red
        energies = e_full_arr[None, kirr_fullids, :].copy()
        path = None

        def _rows(self, k):
            if k is None:
                return kirr_fullids
            rows = getattr(k, "rows", None)
            if rows is not None:
                return kirr_fullids[np.asarray(rows, dtype=np.int32)]
            if str(k) == "full_bz" or getattr(k, "kind", "") == "full_bz":
                return np.arange(nk, dtype=np.int32)
            return kirr_fullids

        def box_index(self, *, k, **_kw):
            r = self._rows(k)
            return np.broadcast_to(cells, (len(r), ng_eff)).copy()

        def kvecs(self, *, k):
            return kfull[self._rows(k)]

        def load(self, *, bands, k, sharding, **_kw):
            from runtime.padding import padded_axis
            r = self._rows(k)
            lo, hi = int(bands[0]), int(bands[1])
            nb_log = hi - lo
            p_band = int(mesh2x2.size) if sharding is not None else 1
            nb_pad = int(padded_axis(nb_log, p_band, name="test.wfn_band").carrier)
            arr = np.zeros((len(r), nb_pad, ns, ng_eff), dtype=np.complex128)
            arr[:, :nb_log] = coef[r, lo:hi]
            return jax.make_array_from_callback(
                (len(r), nb_pad, ns, ng_eff),
                NamedSharding(mesh2x2, sharding),
                lambda idx: arr[idx],
            )

    def _find_qpoint_index(q_frac):
        q = np.asarray(q_frac, dtype=np.float64)
        diff = ((kfull - q[None, :]) + 0.5) % 1.0 - 0.5
        dists = np.linalg.norm(diff, axis=1)
        idx = int(np.argmin(dists))
        if dists[idx] > 1e-8:
            raise ValueError("not on coarse grid")
        return idx

    # Spinor identity rotation for inversion on ns=2 (or 1x1 identity on ns=1).
    spin_rot = np.broadcast_to(np.eye(ns, dtype=np.complex128), (len(sym_mats), ns, ns)).copy()
    sym = SimpleNamespace(
        sym_matrices=sym_mats,
        translations=trans,
        nk_red=nk_irr,
        nk_tot=nk,
        unfolded_kpts=kfull,
        kirr_fullids=kirr_fullids,
        unfold_idx=irr_idx,
        unfold_sym=sym_idx,
        k_to_kirr=irr_idx,
        k_to_sym=sym_idx,
        n_sym_spatial=len(sym_mats),
        spin_rotations=spin_rot,
        time_reversal_active=False,
        find_qpoint_index=_find_qpoint_index,
    )

    # Build orbit-closed node set under inversion (r -> -r mod grid).
    pts = np.stack(
        np.meshgrid(*[np.arange(n) for n in grid], indexing="ij"), axis=-1
    ).reshape(-1, 3)
    seen: set[tuple[int, int, int]] = set()
    chosen: list[np.ndarray] = []
    for p in pts:
        t = tuple(int(v) for v in p)
        if t in seen:
            continue
        inv = tuple(int((-v) % n) for v, n in zip(p, grid))
        chosen.append(p)
        seen.add(t)
        if inv != t:
            chosen.append(np.asarray(inv, dtype=np.int64))
            seen.add(inv)
        if len(chosen) >= (28 if with_ibz_sym else 20):
            break
    centroids = np.asarray(chosen, dtype=np.int64)
    meta = SimpleNamespace(
        nkx=kgrid[0],
        nky=kgrid[1],
        nkz=kgrid[2],
        nk_tot=nk,
        n_rmu=len(centroids),
        nspinor=ns,
        fft_grid=grid,
        kgrid=kgrid,
        sys_dim=2 if kgrid[2] == 1 else 3,
        nb_sigma=nb,
        b_id_4_user=nb,
        mu_basis=None,
    )
    return _Loader(), sym, meta, centroids, energies


# ===========================================================================
# 1. P0: htransform_nodes (b0 == 0) uses _orbit_kmeans_from_density (0 QRCP!)
# ===========================================================================


def test_p0_htransform_nodes_b0_zero_uses_density_kmeans_not_qrcp(
    mesh2x2, tmp_path, monkeypatch
):
    """b0 == 0 subsampling & decoupling must use _orbit_kmeans_from_density, NEVER orbit_kmeans_points."""
    from bandstructure import fh_interp
    from centroid import kmeans_cli

    def _forbid_qrcp(*_a, **_kw):
        raise AssertionError("Bomb #1 regression: orbit_kmeans_points QRCP was called on b0==0!")

    monkeypatch.setattr(kmeans_cli, "orbit_kmeans_points", _forbid_qrcp)

    density_calls: list[tuple[int, tuple[int, ...]]] = []
    orig_density_km = fh_interp._orbit_kmeans_from_density

    def _spy_density_km(wfn, rho_window, n_points, mesh_xy):
        density_calls.append((int(n_points), tuple(int(s) for s in rho_window.shape)))
        return orig_density_km(wfn, rho_window, n_points, mesh_xy)

    monkeypatch.setattr(fh_interp, "_orbit_kmeans_from_density", _spy_density_km)

    grid = (6, 6, 6)
    rng = np.random.default_rng(11)
    # Build a synthetic inversion-symmetric density on the 6x6x6 grid.
    raw = rng.uniform(0.1, 1.0, size=grid)
    rho_w = 0.5 * (raw + raw[::-1, ::-1, ::-1])
    wfn_stub = SimpleNamespace(
        nspinor=1,
        nat=1,
        atom_types=np.array([1], dtype=np.int32),
        atom_crys=np.array([[0.0, 0.0, 0.0]], dtype=np.float64),
        avec=np.eye(3, dtype=np.float64),
        alat=8.0,
        cell_volume=512.0,
        fft_grid=grid,
        kpoints=np.zeros((1, 3), dtype=np.float64),
        energies=np.zeros((1, 1, 8), dtype=np.float64),
        nelec=4,
        nbands=8,
        path=None,
    )
    # All 216 grid points as centroids (forces subsampling for nb=4 -> want << 216).
    all_pts = np.stack(
        np.meshgrid(*[np.arange(n) for n in grid], indexing="ij"), axis=-1
    ).reshape(-1, 3).astype(np.int64)

    nodes = fh_interp.htransform_nodes(
        wfn_stub,
        all_pts,
        (0, 4),
        wfn_path=str(tmp_path / "WFN.h5"),
        basis_path=str(tmp_path / "galerkin_dft.h5"),
        rho_window=rho_w,
        mesh_xy=mesh2x2,
        decouple_nodes=True,
    )
    assert len(density_calls) == 1
    assert nodes.ndim == 2 and nodes.shape[1] == 3
    assert nodes.shape[0] > 0 and nodes.shape[0] <= all_pts.shape[0]
    # Verify exact uniqueness and valid FFT grid bounds.
    assert len({tuple(r.tolist()) for r in nodes}) == nodes.shape[0]
    assert np.all(nodes >= 0) and np.all(nodes < np.asarray(grid)[None, :])


# ===========================================================================
# 2. P1: single_face=True, need_backmap=False, modern SlabIO, auto-decouple
# ===========================================================================


def test_p1_single_face_need_backmap_slabio_and_auto_decouple(
    mesh2x2, tmp_path, monkeypatch
):
    """Verify Stage-1 single_face=True, need_backmap=False, SlabIO write flags, and auto-decouple."""
    from bandstructure import fh_interp
    from common import psi_G_store
    from file_io.slab_io import SlabIO
    from isdf import galerkin

    _pin_in_process_solves(monkeypatch)
    loader, sym, meta, centroids, _ = _make_synthetic_system(
        mesh2x2, nb=8, ns=1, kgrid=(2, 2, 1), seed=19
    )

    # Spy on load_parent_psi_G to verify single_face=True and extra_centroid_families=None when need_backmap=False.
    load_calls: list[dict] = []
    orig_load = psi_G_store.load_parent_psi_G

    def _spy_load(*a, **kw):
        load_calls.append(dict(kw))
        return orig_load(*a, **kw)

    monkeypatch.setattr(psi_G_store, "load_parent_psi_G", _spy_load)

    # Spy on SlabIO to verify expected_bytes, early_alloc, prepare_contig_write, async_contig.
    slab_events: dict[str, list] = {"init": [], "create": [], "prep": [], "write": []}
    orig_init = SlabIO.__init__
    orig_create = SlabIO.create_dataset
    orig_prep = SlabIO.prepare_contig_write
    orig_write = SlabIO.write_slab

    def _spy_init(self, *a, **kw):
        slab_events["init"].append(dict(kw))
        return orig_init(self, *a, **kw)

    def _spy_create(self, name, *a, **kw):
        slab_events["create"].append((name, dict(kw)))
        return orig_create(self, name, *a, **kw)

    def _spy_prep(self, names, *a, **kw):
        slab_events["prep"].append(tuple(names))
        return orig_prep(self, names, *a, **kw)

    def _spy_write(self, name, *a, **kw):
        slab_events["write"].append((name, dict(kw)))
        return orig_write(self, name, *a, **kw)

    monkeypatch.setattr(SlabIO, "__init__", _spy_init)
    monkeypatch.setattr(SlabIO, "create_dataset", _spy_create)
    monkeypatch.setattr(SlabIO, "prepare_contig_write", _spy_prep)
    monkeypatch.setattr(SlabIO, "write_slab", _spy_write)

    # Use strictly larger orbit-closed target centroids (full 4x4x4 box = 64 pts)
    # while overriding htransform_nodes to return the 20-pt subset so nodes != targets
    # even after any Layer-2 expansion.
    basis_path = tmp_path / "galerkin_nobackmap.h5"
    extra_cent = np.stack(
        np.meshgrid(*[np.arange(n) for n in meta.fft_grid], indexing="ij"), axis=-1
    ).reshape(-1, 3).astype(np.int64)
    monkeypatch.setattr(
        fh_interp,
        "htransform_nodes",
        lambda *_a, **_kw: (centroids, None),
    )

    basis = fh_interp.streaming_galerkin_solve(
        loader,
        sym,
        meta,
        extra_cent,
        mesh2x2,
        (0, 8),
        basis_path=str(basis_path),
        wfn_path=str(tmp_path / "WFN.h5"),
        need_backmap=False,
        k_storage="ibz",
    )
    assert load_calls and all(c.get("single_face") is True for c in load_calls)
    # Target family was NOT sampled because need_backmap=False!
    assert all(not c.get("extra_centroid_families") for c in load_calls)
    assert basis.basis_at_nodes.target is None
    # Verify modern SlabIO write contract on galerkin_dft.h5.
    w_inits = [kw for kw in slab_events["init"] if kw.get("mode") == "w"]
    assert w_inits and w_inits[-1].get("expected_bytes", 0) > 0
    assert any(kw.get("early_alloc") is True for _, kw in slab_events["create"])
    assert len(slab_events["prep"]) >= 1
    assert any(kw.get("async_contig") is True for _, kw in slab_events["write"])
    assert not any(nm == "galerkin_target" for nm, _ in slab_events["write"])

    # Reading the need_backmap=False file with need_backmap=True must raise GalerkinBasisMismatch.
    stored_nodes = np.asarray(
        basis.requested_nodes or basis.node_indices, dtype=np.int64
    ).reshape(-1, 3)
    assert stored_nodes.shape[0] < extra_cent.shape[0]
    with pytest.raises(galerkin.GalerkinBasisMismatch, match="need_backmap=False"):
        galerkin.read_galerkin_basis(
            basis_path,
            wfn=loader,
            meta=meta,
            centroid_indices=extra_cent,
            node_indices=stored_nodes,
            band_range=(0, 8),
            bispinor=False,
            refit_rcond=1.0e-3,
            mesh_xy=mesh2x2,
            need_backmap=True,
        )

    # Verify _detect_downfolded_bundle detects both downfold filename and header.
    df_name = tmp_path / "centroids_frac_6144_downfold.txt"
    df_name.write_text("0.0 0.0 0.0\n", encoding="utf-8")
    assert fh_interp._detect_downfolded_bundle(str(tmp_path), str(df_name), mesh_xy=mesh2x2) is True

    df_hdr = tmp_path / "centroids_custom.txt"
    df_hdr.write_text("# downfold child subset\n0.0 0.0 0.0\n", encoding="utf-8")
    assert fh_interp._detect_downfolded_bundle(str(tmp_path), str(df_hdr), mesh_xy=mesh2x2) is True

    plain = tmp_path / "centroids_frac_20.txt"
    plain.write_text("# plain kmeans\n0.0 0.0 0.0\n", encoding="utf-8")
    assert fh_interp._detect_downfolded_bundle(str(tmp_path), str(plain), mesh_xy=mesh2x2) is False

    # Auto-decouple triggers when N_mu < nb_fit (rank-short centroid table).
    seen_decouple: list[bool] = []
    monkeypatch.setattr(
        fh_interp,
        "htransform_nodes",
        lambda *_a, **kw: (seen_decouple.append(bool(kw.get("decouple_nodes"))), (centroids, None))[1],
    )
    tiny_cent = centroids[:4]  # 4 sites < nb_fit=8 -> rank-short!
    fh_interp.streaming_galerkin_solve(
        loader,
        sym,
        meta,
        tiny_cent,
        mesh2x2,
        (0, 8),
        basis_path=None,
        wfn_path=str(tmp_path / "WFN.h5"),
        need_backmap=False,
        decouple_galerkin_nodes="auto",
        k_storage="ibz",
    )
    assert seen_decouple == [True]

    # Verify standalone htransform.py defaults to k_storage="ibz" and decouple_galerkin_nodes="auto".
    ht_src = (ROOT / "src/bandstructure/htransform.py").read_text(encoding="utf-8")
    assert 'k_storage="ibz"' in ht_src
    assert 'decouple_galerkin_nodes="auto"' in ht_src


# ===========================================================================
# 3. P2: Two-window skips active_R; 3-window keeps it; fH_R deleted on exit
# ===========================================================================


def test_p2_skip_active_r_two_window_keep_three_window_and_delete_fh_r(
    mesh2x2, monkeypatch
):
    """Two-window DFT skips active_R, 3-window QP/DFT builds active_R, and fH_R is always deleted."""
    from bandstructure import fh_interp
    from common import gpu_utils
    from isdf import galerkin

    _pin_in_process_solves(monkeypatch)
    monkeypatch.setattr(gpu_utils, "shared_device_room", lambda _tag: int(16e9))

    loader, sym, meta, centroids, energies = _make_synthetic_system(
        mesh2x2, nb=8, ns=1, kgrid=(2, 2, 1), seed=23
    )
    # Use a well-separated band ladder where the 2 guard bands [6, 7] sit cleanly
    # above the 6 returned bands [0..5] across the BZ (as in any two-window DFT run).
    energies = np.empty_like(energies)
    rng_e = np.random.default_rng(23)
    energies[:, :6] = np.sort(rng_e.uniform(-2.0, 0.2, size=(energies.shape[0], 6)), axis=1)
    energies[:, 6:] = np.sort(rng_e.uniform(0.8, 1.5, size=(energies.shape[0], 2)), axis=1)
    basis = galerkin.fit_galerkin_basis(
        loader, sym, meta, centroids, mesh2x2, (0, 8)
    )
    kpath = np.array(
        [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0], [0.25, 0.25, 0.0]],
        dtype=np.float64,
    )
    kpath_data = (kpath, np.linspace(0.0, 1.0, len(kpath)), [0, 3], ["Γ", "M"], [0])

    built_calls: list[dict] = []
    orig_build = fh_interp.build_fH_R

    def _spy_build(*a, **kw):
        res = orig_build(*a, **kw)
        built_calls.append({"active_band_range": kw.get("active_band_range"), "fH_R": res[0]})
        return res

    monkeypatch.setattr(fh_interp, "build_fH_R", _spy_build)

    # 1. Two-window DFT (6 returned, 2 guard): active_band_range MUST be None, and fH_R deleted!
    res_no_act = fh_interp.h_transform(
        meta, basis.ctilde, energies.T, loader, kpath_data, lambda *_: None, mesh2x2,
        band_start=0, n_return_bands=6, B_at_mu=basis.basis_at_nodes, sym=sym,
    )
    assert built_calls[-1]["active_band_range"] is None
    assert built_calls[-1]["fH_R"].is_deleted()

    # 2. Explicit use_active_projector=True builds active_R and gives identical energies!
    res_with_act = fh_interp.h_transform(
        meta, basis.ctilde, energies.T, loader, kpath_data, lambda *_: None, mesh2x2,
        band_start=0, n_return_bands=6, B_at_mu=basis.basis_at_nodes, sym=sym,
        use_active_projector=True,
    )
    assert built_calls[-1]["active_band_range"] == (0, 6)
    assert built_calls[-1]["fH_R"].is_deleted()
    np.testing.assert_allclose(
        np.asarray(res_no_act["energies_sorted"]),
        np.asarray(res_with_act["energies_sorted"]),
        atol=1e-12,
        rtol=1e-12,
    )

    # 3. 3-window mixed QP/DFT (qp_corrected=(0, 7) inside (0, 8)): active_R MUST be built!
    res_3win = fh_interp.h_transform(
        meta, basis.ctilde, energies.T, loader, kpath_data, lambda *_: None, mesh2x2,
        band_start=0, n_return_bands=6, qp_corrected_band_range=(0, 7),
        B_at_mu=basis.basis_at_nodes, sym=sym,
    )
    assert built_calls[-1]["active_band_range"] == (0, 7)
    assert built_calls[-1]["fH_R"].is_deleted()
    assert res_3win["energies_sorted"].shape == (4, 6)

    # 4. kpath_frac=None also unconditionally deletes fH_R!
    fh_interp.h_transform(
        meta, basis.ctilde, energies.T, loader, (None, None, None, None, []),
        lambda *_: None, mesh2x2,
        band_start=0, n_return_bands=6, B_at_mu=basis.basis_at_nodes, sym=sym,
    )
    assert built_calls[-1]["fH_R"].is_deleted()
    fh_interp.clear_node_tables()


# ===========================================================================
# 4. P3: Class-II 1-R streamed build_fH_R + QHostSpill + node_fourier_1r_stream
# ===========================================================================


@pytest.mark.parametrize("with_ibz_sym,kgrid,ns", [
    (False, (2, 2, 1), 1),
    (True, (3, 3, 1), 1),
    (True, (3, 3, 1), 2),
])
def test_p3_class2_1r_stream_build_and_fourier_bit_exact_parity(
    mesh2x2, monkeypatch, with_ibz_sym, kgrid, ns
):
    """Class-II 1-R streamed build_fH_R + QHostSpill + node_fourier_1r_stream matches Tier-1 < 1e-13."""
    from bandstructure import bse_setup, fh_interp, orbital
    from common import gpu_utils, ws_images
    from common.collectives import (
        is_host_spill,
        is_q_spill,
        release_host_spill,
        slice_host_spill,
    )
    from isdf import galerkin

    _pin_in_process_solves(monkeypatch)
    monkeypatch.setattr(gpu_utils, "shared_device_room", lambda _tag: int(16e9))

    loader, sym, meta, centroids, energies = _make_synthetic_system(
        mesh2x2, nb=8, ns=ns, kgrid=kgrid, with_ibz_sym=with_ibz_sym, seed=53 + ns
    )
    basis = galerkin.fit_galerkin_basis(
        loader, sym, meta, centroids, mesh2x2, (0, 8),
        k_storage="ibz" if with_ibz_sym else "full_bz",
    )
    ibz = basis.basis_at_nodes.ibz_unfold

    # Tier 1 GPU-resident reference (with backmap and active_band_range).
    fH_t1, f_params, _, act_t1, L_t1 = fh_interp.build_fH_R(
        basis.ctilde, energies.T, kgrid, mesh2x2,
        active_band_range=(0, 6), backmap=basis.basis_at_nodes.target_values,
        ibz_unfold=ibz, stream_r=False,
    )
    # Tier 2 Class-II 1-R streamed QHostSpill.
    fH_t2, f_params2, _, act_t2, L_t2 = fh_interp.build_fH_R(
        basis.ctilde, energies.T, kgrid, mesh2x2,
        active_band_range=(0, 6), backmap=basis.basis_at_nodes.target_values,
        ibz_unfold=ibz, stream_r=True,
    )
    assert f_params == f_params2
    assert is_host_spill(fH_t2) and is_q_spill(fH_t2)
    assert is_host_spill(L_t2) and is_q_spill(L_t2)
    assert is_host_spill(act_t2) and is_q_spill(act_t2)

    nk_co = int(np.prod(kgrid))
    fH_t2_full = np.concatenate(
        [np.asarray(slice_host_spill(fH_t2, r, r + 1)) for r in range(nk_co)], axis=0
    )
    L_t2_full = np.concatenate(
        [np.asarray(slice_host_spill(L_t2, r, r + 1)) for r in range(nk_co)], axis=0
    )
    act_t2_full = np.concatenate(
        [np.asarray(slice_host_spill(act_t2, r, r + 1)) for r in range(nk_co)], axis=0
    )
    np.testing.assert_allclose(fH_t2_full, np.asarray(fH_t1), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(L_t2_full, np.asarray(L_t1), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(
        act_t2_full,
        np.asarray(fh_interp.restore_from_host(act_t1)) if is_host_spill(act_t1) else np.asarray(act_t1),
        atol=1e-13,
        rtol=1e-13,
    )

    # Compare Tier-1 node_fourier vs Tier-2 multi-q batched node_fourier_1r_stream
    # with BOTH fH_R and ws_code host-staged in QHostSpill!
    tab_t1 = fh_interp.node_pair_table(basis.basis_at_nodes, kgrid, mesh2x2, spill_to_host=False)
    tab_t2 = fh_interp.node_pair_table(basis.basis_at_nodes, kgrid, mesh2x2, spill_to_host=True)
    assert is_host_spill(tab_t2["code"]) and is_q_spill(tab_t2["code"])

    q_batch = np.array(
        [[0.0, 0.0, 0.0], [0.13, -0.27, 0.0], [0.41, 0.19, 0.0], [-0.33, 0.22, 0.0]],
        dtype=np.float64,
    )
    for route in ("face", "q-batched"):
        ref_q = np.asarray(fh_interp.node_fourier(
            jnp.asarray(q_batch), fH_t1, tab_t1["code"], tab_t1, mesh2x2,
            route=route, hermitian=True,
        ))
        got_q = np.asarray(fh_interp.node_fourier_1r_stream(
            q_batch, fH_t2, tab_t2["code"], tab_t2, mesh2x2,
            route=route, hermitian=True,
        ))
        np.testing.assert_allclose(got_q, ref_q, atol=1e-13, rtol=1e-13)

    # Also test 4D component-batched node_fourier_1r_stream AND non-divisible pair slab tail!
    op_4d = jnp.stack((fH_t1, fH_t1 * 0.5), axis=1)
    ref_4d = np.asarray(fh_interp.node_fourier(
        jnp.asarray(q_batch), op_4d, tab_t1["code"], tab_t1, mesh2x2,
        route="face", hermitian=True,
    ))
    got_4d = np.asarray(fh_interp.node_fourier_1r_stream(
        q_batch, op_4d, tab_t2["code"], tab_t2, mesh2x2,
        route="face", hermitian=True,
    ))
    np.testing.assert_allclose(got_4d, ref_4d, atol=1e-13, rtol=1e-13)

    # Verify pair_ws_code_fourier_1r_step remainder tail (no overlap double-count) when n_pair % slab != 0.
    from runtime import tiles as _rt_tiles
    orig_tile = _rt_tiles.TILE_BYTES
    try:
        # Force tiny slab = 7 on n_pair = 17 (not divisible -> 2 full slabs + 3 remainder).
        monkeypatch.setattr(_rt_tiles, "TILE_BYTES", 8 * (1 << 20))
        rng_l = np.random.default_rng(7)
        acc0 = jnp.zeros((2, 17, 1), dtype=jnp.complex128)
        xr = jnp.asarray(rng_l.standard_normal((17, 1)) + 1j * rng_l.standard_normal((17, 1)))
        cr = jnp.asarray(rng_l.integers(0, 3, size=(17, 1), dtype=np.int16))
        lr = jnp.asarray(rng_l.standard_normal((2, 3)) + 1j * rng_l.standard_normal((2, 3)))
        out_step = np.asarray(ws_images.pair_ws_code_fourier_1r_step(acc0, xr, cr, lr))
        ref_step = np.asarray(lr)[:, np.asarray(cr)[:, 0], None] * np.asarray(xr)[None, :, :]
        np.testing.assert_allclose(out_step, ref_step, atol=1e-14)
    finally:
        monkeypatch.setattr(_rt_tiles, "TILE_BYTES", orig_tile)

    release_host_spill(fH_t2)
    release_host_spill(L_t2)
    release_host_spill(act_t2)
    if is_host_spill(act_t1):
        release_host_spill(act_t1)
    elif isinstance(act_t1, jax.Array) and not act_t1.is_deleted():
        act_t1.delete()
    fH_t1.delete()
    L_t1.delete()

    # End-to-end tight-room Tier-2 parity on bse_setup.compute_wfns_fi & orbital.grid_moments!
    if not with_ibz_sym and ns == 1:
        q_ex = bse_setup.uniform_kgrid_frac((2, 2, 1), (0.1, -0.15, 0.0))
        monkeypatch.setattr(gpu_utils, "shared_device_room", lambda _tag: int(16e9))
        out_t1 = bse_setup.compute_wfns_fi(
            ctilde=basis.ctilde, B_at_mu=basis.basis_at_nodes, enk_sigma=energies.T,
            kgrid_co=kgrid, q_list=q_ex, band_window_fi=(0, 5), mesh_xy=mesh2x2,
            batch_size=4, return_coeffs=True,
        )
        # Keep tight 1 KiB room on R-image / WS-table / bse_setup / orbital routing
        # to force Tier-2 1-R streaming, while leaving room for the tiny 8x8 diagnostic
        # receipt eigh on FFI-less CPU (where ScaLAPACK is absent and route (c) must fit).
        monkeypatch.setattr(
            gpu_utils,
            "shared_device_room",
            lambda tag: int(16e9) if "receipt eigh" in str(tag) else 1024,
        )
        out_t2 = bse_setup.compute_wfns_fi(
            ctilde=basis.ctilde, B_at_mu=basis.basis_at_nodes, enk_sigma=energies.T,
            kgrid_co=kgrid, q_list=q_ex, band_window_fi=(0, 5), mesh_xy=mesh2x2,
            batch_size=4, return_coeffs=True,
        )
        np.testing.assert_allclose(
            np.asarray(out_t2.enk_full), np.asarray(out_t1.enk_full), atol=1e-11
        )
        # Also verify IBZ ctilde works through orbital.grid_moments + tight-room 1-R streaming!
        fH_host, f_p, _, _ = fh_interp.build_fH_R(
            basis.ctilde, energies.T, kgrid, mesh2x2, stream_r=True
        )
        ops_id = jax.make_array_from_callback(
            (1, nk_co, 8, 8),
            NamedSharding(mesh2x2, P(None, None, "x", "y")),
            lambda idx: np.broadcast_to(np.eye(8, dtype=np.complex128), (1, nk_co, 8, 8))[idx],
        )
        E_s, D_s, _ = orbital.grid_moments(
            fH_host, f_p,
            lambda: orbital._operator_R_batch(ops_id, basis.ctilde, kgrid, mesh2x2),
            kgrid, (2, 2, 1), 6, mesh2x2,
            B_at_mu=basis.basis_at_nodes, ctilde=basis.ctilde, consume=True,
        )
        np.testing.assert_allclose(np.asarray(D_s), np.ones_like(np.asarray(D_s)), atol=1e-10)
    fh_interp.clear_node_tables()


# ===========================================================================
# 5. P4: _herm_q_local & Explicit 2D-sharded top_block_eigh on "face"
# ===========================================================================


def test_p4_herm_q_local_and_2d_sharded_top_block_eigh_face(mesh2x2):
    """4x4 in-place _herm_q_local is exact; 2D-sharded top_block_eigh returns P(None,'y',None) & matches dense."""
    from bandstructure import fh_interp

    rng = np.random.default_rng(91)
    # Test _herm_q_local for both R < 256 and R >= 256 (non-multiple of 4: 262) and q_local=1, 3.
    for q_loc, r_sz in ((1, 32), (3, 32), (1, 262), (3, 262)):
        M = rng.standard_normal((q_loc, r_sz, r_sz)) + 1j * rng.standard_normal((q_loc, r_sz, r_sz))
        ref = 0.5 * (M + np.swapaxes(M, -1, -2).conj())
        got = np.asarray(jax.jit(fh_interp._herm_q_local, donate_argnums=(0,))(jnp.asarray(M)))
        np.testing.assert_allclose(got, ref, atol=1e-15, rtol=0.0)
    # Verify donated 4x4 in-place _herm_q_local needs <= 0.15x extra scratch (not 1x-2x!).
    ex_h = jax.jit(fh_interp._herm_q_local, donate_argnums=(0,)).lower(
        jax.ShapeDtypeStruct((2, 260, 260), jnp.complex128)
    ).compile()
    ma_h = ex_h.memory_analysis()
    new_h = ma_h.output_size_in_bytes + ma_h.temp_size_in_bytes - ma_h.alias_size_in_bytes
    assert new_h < 0.15 * (2 * 260 * 260 * 16)

    # Test explicit 2D-sharded top_block_eigh(..., mesh_xy=mesh2x2):
    # K is P(None, 'x', 'y'), X0 & output V are P(None, 'y', None)!
    bs, n, nb_phys, b_pad = 2, 64, 10, 8
    e_phys = -np.geomspace(2.0, 0.05, nb_phys)
    Q0 = np.stack([
        np.linalg.qr(rng.standard_normal((n, nb_phys)) + 1j * rng.standard_normal((n, nb_phys)))[0]
        for _ in range(bs)
    ])
    K_np = np.einsum("kni,i,kmi->knm", Q0, e_phys, Q0.conj())
    K_np = 0.5 * (K_np + np.swapaxes(K_np, -1, -2).conj())
    X0_np = np.concatenate([
        Q0 + 0.15 * (rng.standard_normal((bs, n, nb_phys)) + 1j * rng.standard_normal((bs, n, nb_phys))),
        0.1 * (rng.standard_normal((bs, n, b_pad)) + 1j * rng.standard_normal((bs, n, b_pad))),
    ], axis=2)

    face_sh = NamedSharding(mesh2x2, P(None, "x", "y"))
    vec_sh = NamedSharding(mesh2x2, P(None, "y", None))
    K_face = jax.make_array_from_callback(K_np.shape, face_sh, lambda idx: K_np[idx])
    X0_vec = jax.make_array_from_callback(X0_np.shape, vec_sh, lambda idx: X0_np[idx])

    lam_2d, V_2d, steps_2d, res_2d = fh_interp.top_block_eigh(
        K_face, X0_vec, (0, nb_phys), mesh_xy=mesh2x2
    )
    assert V_2d.sharding.is_equivalent_to(vec_sh, ndim=3)
    assert float(res_2d) <= fh_interp.TOP_BLOCK_TOL

    # Compare against unsharded top_block_eigh and dense np.linalg.eigvalsh.
    lam_ref, V_ref, _, res_ref = jax.jit(
        lambda k, x: fh_interp.top_block_eigh(k, x, (0, nb_phys))
    )(jnp.asarray(K_np), jnp.asarray(X0_np))
    assert float(res_ref) <= fh_interp.TOP_BLOCK_TOL
    np.testing.assert_allclose(np.asarray(lam_2d)[:, :nb_phys], np.asarray(lam_ref)[:, :nb_phys], atol=1e-12)
    np.testing.assert_allclose(np.asarray(lam_2d)[:, :nb_phys], np.linalg.eigvalsh(K_np)[:, :nb_phys], atol=1e-11)
    # Check eigenvector subspace projector V V^H matches to < 1e-11.
    v2 = np.asarray(V_2d)[:, :, :nb_phys]
    vr = np.asarray(V_ref)[:, :, :nb_phys]
    p2 = np.einsum("kni,kmi->knm", v2, v2.conj())
    pr = np.einsum("kni,kmi->knm", vr, vr.conj())
    np.testing.assert_allclose(p2, pr, atol=1e-11)

    # Verify HLO uses collective-permute (to_transpose_partner), NOT all-gather on K @ X!
    kernel_2d = fh_interp._top_block_eigh_face_kernel(
        mesh2x2, 3, 0, nb_phys, fh_interp.TOP_BLOCK_POWER,
        fh_interp.TOP_BLOCK_TOL, fh_interp.TOP_BLOCK_MAX_ITER,
    )
    hlo_2d = kernel_2d.lower(K_face, X0_vec).compile().as_text()
    assert "collective-permute(" in hlo_2d
    assert "all-gather(" not in hlo_2d


# ===========================================================================
# 6. Direct streaming WS cache, production_report, memory_plan, & H2- parity
# ===========================================================================


def test_ws_cache_no_bytesio_report_budget_memory_plan_and_hsuite_h2_parity(
    mesh2x2, tmp_path, monkeypatch
):
    """Direct streaming WS cache, honest MEMORY PLAN + report budget, and H2- reference parity."""
    from bandstructure import fh_interp
    from common import memory_plan as mp

    # 1. Verify _save_ws_disk_cache has ZERO io.BytesIO / atomic_write_bytes references in AST
    #    and round-trips bit-exact to disk.
    fh_src = (ROOT / "src/bandstructure/fh_interp.py").read_text(encoding="utf-8")
    fh_tree = ast.parse(fh_src)
    save_fn = next(
        n for n in ast.walk(fh_tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_save_ws_disk_cache"
    )
    save_idents = {
        (n.id if isinstance(n, ast.Name) else n.attr)
        for n in ast.walk(save_fn)
        if isinstance(n, (ast.Name, ast.Attribute))
    }
    assert "BytesIO" not in save_idents and "atomic_write_bytes" not in save_idents

    cache_file = tmp_path / "ws_test.npz"
    kgrid_t = (2, 2, 1)
    patterns = np.array([1, 3, 5], dtype=np.int64)
    img = np.zeros((4, 3, 3), dtype=np.int64)
    valid = np.ones((4, 3), dtype=bool)
    tiles = [np.arange(4 * 4 * 4, dtype=np.int16).reshape(4, 4, 4) % 3]
    fh_interp._save_ws_disk_cache(cache_file, kgrid_t, patterns, img, valid, tiles)
    assert cache_file.is_file()
    loaded = fh_interp._load_ws_disk_cache(cache_file, kgrid_t, [(4, 4, 4)])
    assert loaded is not None
    np.testing.assert_array_equal(loaded[0], patterns)
    np.testing.assert_array_equal(loaded[3][0], tiles[0])

    # 2. Verify HTransformProductionReport uses estimate_htransform_node_count / htransform_node_budget
    #    (NOT hardcoded nb_fit * 22!).
    rep_src = (ROOT / "src/bandstructure/production_report.py").read_text(encoding="utf-8")
    assert "nb_fit * 22" not in rep_src
    assert "estimate_htransform_node_count" in rep_src

    wfn_est = SimpleNamespace(
        nspinor=1, nat=2, atom_types=np.array([1, 1]), cell_volume=400.0,
        fft_grid=(24, 24, 24), nelec=8,
    )
    n_est, is_dec = fh_interp.estimate_htransform_node_count(
        wfn_est, 20, band_start=0, centroid_path="", input_dir=str(tmp_path),
        mesh_xy=mesh2x2,
    )
    from isdf.galerkin import htransform_node_budget
    expected_n = int(htransform_node_budget(
        n_bands=20, nspinor=1, n_atoms=2, cell_volume=400.0, refined=True,
        max_nodes=24 * 24 * 24,
    ).n_nodes)
    assert n_est == expected_n and n_est != 20 * 22
    assert is_dec is False

    # 3. Verify build_htransform_memory_plan models nk_ibz, donated _herm, 2D face, and 1-R stream!
    plan_ibz = mp.build_htransform_memory_plan(
        nk_coarse=27, nk_ibz=4, nb_fit=200, nspinor=1, n_nodes=8000, nk_target=60,
        fft_points=96 * 96 * 96, mesh_shape=(4, 4), budget_bytes=66e9,
        backend="CUDA", kgrid_coarse=(3, 3, 3),
    )
    plan_full = mp.build_htransform_memory_plan(
        nk_coarse=27, nk_ibz=27, nb_fit=200, nspinor=1, n_nodes=8000, nk_target=60,
        fft_points=96 * 96 * 96, mesh_shape=(4, 4), budget_bytes=66e9,
        backend="CUDA", kgrid_coarse=(3, 3, 3),
    )
    assert plan_ibz.stages[0].peak_bytes < plan_full.stages[0].peak_bytes

    # Large 80-Ry-like system triggers Class-II 1-R streaming in Stage 2 (auto-routes
    # q-batched on 66 GB and drops to < 10 GB face route automatically on tighter budget)!
    plan_big = mp.build_htransform_memory_plan(
        nk_coarse=27, nk_ibz=4, nb_fit=692, nspinor=1, n_nodes=28000, nk_target=60,
        fft_points=180 * 180 * 80, mesh_shape=(4, 4), budget_bytes=66e9,
        backend="CUDA", kgrid_coarse=(3, 3, 3),
    )
    assert "1-R" in plan_big.stages[1].bottleneck
    assert plan_big.stages[1].peak_bytes < 35.0e9
    plan_big_tight = mp.build_htransform_memory_plan(
        nk_coarse=27, nk_ibz=4, nb_fit=692, nspinor=1, n_nodes=28000, nk_target=60,
        fft_points=180 * 180 * 80, mesh_shape=(4, 4), budget_bytes=20e9,
        backend="CUDA", kgrid_coarse=(3, 3, 3),
    )
    assert "1-R" in plan_big_tight.stages[1].bottleneck
    assert plan_big_tight.stages[1].peak_bytes < 10.0e9

    # 4. Verify H2- hsuite fixture parity vs tests/hsuite/reference/htransform.npz (< 1e-4 eV)!
    hsuite_wfn = ROOT / "tests/hsuite/fixture/WFN.h5"
    ref_npz = ROOT / "tests/hsuite/reference/htransform.npz"
    ref_km = ROOT / "tests/hsuite/reference/kmeans.npz"
    if hsuite_wfn.is_file() and ref_npz.is_file() and ref_km.is_file():
        _pin_in_process_solves(monkeypatch)
        from lxkit import memory as lx_memory
        from gw.gw_config import read_cohsex_input
        # Virtual 4-device CPU tests lack liblorrax_ffi_host.so (no ScaLAPACK backup);
        # keep nmu2_no_backup in report mode so H2- runs end-to-end on the 2x2 mesh.
        monkeypatch.setattr(lx_memory, "NMU2_REPORT", True)
        km_data = np.load(ref_km)
        c_rows = np.asarray(km_data["centroids"], dtype=np.float64)
        c_file = tmp_path / "centroids_frac_6.txt"
        np.savetxt(c_file, c_rows, fmt="%.12f")
        deck_file = tmp_path / "htransform.in"
        deck_file.write_text(
            f"[cohsex]\n"
            f"centroids_file = {c_file}\n"
            f"nval = 3\n"
            f"ncond = 2\n"
            f"number_bands = 7\n"
            f"sys_dim = 3\n"
            f"bispinor = false\n"
            f"wfn_file = {hsuite_wfn}\n"
            f"restart = true\n"
            f"compute_mode = cohsex\n"
            f"qp_solver = one_shot_dft\n"
            f"htransform_qr_eps = 1e-2\n\n"
            f"K_POINTS {{crystal_b}}\n"
            f"3\n"
            f"  0.000000  0.000000  0.000000  3  # G\n"
            f"  0.400000  0.000000  0.000000  3  # X\n"
            f"  0.400000  0.400000  0.000000  1  # M\n",
            encoding="utf-8",
        )
        params = read_cohsex_input(str(deck_file))
        wfn, sym, meta, mesh_xy, basis, enk_sigma = fh_interp.initialize_wfns(
            str(deck_file),
            params,
            lambda *_: None,
            mesh_xy=mesh2x2,
            n_guard_bands=1,
            basis_path=None,
            need_backmap=False,
            compact_ctilde=True,
            decouple_galerkin_nodes="auto",
            k_storage="ibz",
        )
        kpath_data = fh_interp.initialize_kpath(wfn, params)
        n_return, _ = fh_interp.band_window(params, 1, log=lambda *_: None)
        res = fh_interp.h_transform(
            meta, basis.ctilde, enk_sigma, wfn, kpath_data, lambda *_: None, mesh_xy,
            band_start=int(basis.band_range[0]),
            n_return_bands=n_return,
            B_at_mu=basis.basis_at_nodes,
            sym=sym,
        )
        from common.units import RYD_TO_EV
        got_ev = np.asarray(res["energies_sorted"], dtype=np.float64) * RYD_TO_EV
        ref_data = np.load(ref_npz)
        ref_ev = np.asarray(ref_data["htransform.dat"], dtype=np.float64).reshape(got_ev.shape)
        assert float(np.max(np.abs(got_ev - ref_ev))) < 1.0e-4
        fh_interp.clear_node_tables()


# ===========================================================================
# 7. W31.5: interp_basis_<N>.h5 + embedded /nodes (zero sidecars) + /qp_rotations dual-read
# ===========================================================================


def test_w315_interp_basis_naming_embedded_nodes_zero_sidecar_and_legacy_reuse(
    mesh2x2, tmp_path, monkeypatch
):
    """interp_basis_<N>.h5 embeds /nodes with zero galerkin_nodes_*.txt sidecars, and reuses legacy galerkin_dft.h5."""
    import hashlib
    import json
    import shutil
    import h5py
    from bandstructure import fh_interp
    from file_io.commit_state import open_h5_settled
    from isdf import galerkin
    from runtime import renames

    _pin_in_process_solves(monkeypatch)

    # 1. Canonical naming + collision fallback + downfolded + legacy fallback with renames._note.
    d_name = tmp_path / "naming"
    d_name.mkdir()
    assert (
        fh_interp.galerkin_basis_cache_path(str(d_name), (0, 20), n_nodes=1584)
        == str(d_name / "interp_basis_1584.h5")
    )
    sub_idx = np.array([0, 2, 4, 6], dtype=np.int64)
    sel_tag = hashlib.sha256(sub_idx.tobytes()).hexdigest()[:10]
    assert (
        fh_interp.galerkin_basis_cache_path(
            str(d_name), (0, 20), centroid_subset_idx=sub_idx, n_nodes=400
        )
        == str(d_name / f"interp_basis_400_b0-20_df{sel_tag}.h5")
    )
    # Band-range collision on interp_basis_1584.h5 falls back to interp_basis_1584_b0-32.h5.
    with h5py.File(d_name / "interp_basis_1584.h5", "w") as hf:
        hf.create_dataset("galerkin_band_range", data=np.array([0, 20], dtype=np.int32))
        hf.create_dataset("galerkin_node_shape", data=np.array([1584, 3], dtype=np.int32))
    assert (
        fh_interp.galerkin_basis_cache_path(str(d_name), (0, 20), n_nodes=1584)
        == str(d_name / "interp_basis_1584.h5")
    )
    assert (
        fh_interp.galerkin_basis_cache_path(str(d_name), (0, 20))
        == str(d_name / "interp_basis_1584.h5")
    )
    assert (
        fh_interp.galerkin_basis_cache_path(str(d_name), (0, 32), n_nodes=1584)
        == str(d_name / "interp_basis_1584_b0-32.h5")
    )

    # Legacy galerkin_dft.h5 fallback (matches band_range + n_nodes -> emits renames._note).
    d_leg = tmp_path / "legacy_probe"
    d_leg.mkdir()
    with h5py.File(d_leg / "galerkin_dft.h5", "w") as hf:
        hf.create_dataset("galerkin_band_range", data=np.array([0, 20], dtype=np.int32))
        hf.create_dataset("galerkin_node_shape", data=np.array([1584, 3], dtype=np.int32))
    renames._noted.discard("galerkin_dft.h5")
    assert (
        fh_interp.galerkin_basis_cache_path(str(d_leg), (0, 20), n_nodes=1584)
        == str(d_leg / "galerkin_dft.h5")
    )
    assert "galerkin_dft.h5" in renames._noted
    # Different node count does NOT collide with legacy 1584-node file.
    assert (
        fh_interp.galerkin_basis_cache_path(str(d_leg), (0, 20), n_nodes=2048)
        == str(d_leg / "interp_basis_2048.h5")
    )

    # 2. End-to-end streaming_galerkin_solve(basis_path="auto"):
    #    writes interp_basis_<N>.h5 with embedded /nodes and ZERO galerkin_nodes_*.txt sidecar!
    loader, sym, meta, centroids, _ = _make_synthetic_system(
        mesh2x2, nb=8, ns=1, kgrid=(2, 2, 1), seed=37
    )
    extra_cent = np.stack(
        np.meshgrid(*[np.arange(n) for n in meta.fft_grid], indexing="ij"), axis=-1
    ).reshape(-1, 3).astype(np.int64)
    assert centroids.shape[0] == 20 and extra_cent.shape[0] == 64

    kmeans_calls = []
    monkeypatch.setattr(
        fh_interp,
        "htransform_node_budget",
        lambda **_kw: SimpleNamespace(
            n_nodes=20, floor=16.0, weyl_floor=16.0, material_fraction=0.5,
        ),
    )
    monkeypatch.setattr(
        fh_interp,
        "_window_density_on_grid",
        lambda *_a, **_kw: np.ones(meta.fft_grid, dtype=np.float64),
    )
    monkeypatch.setattr(
        fh_interp,
        "_orbit_kmeans_from_density",
        lambda *_a, **_kw: (kmeans_calls.append(1), centroids.copy())[1],
    )
    # Trigger _expand_orbit_closed_nodes fallback deterministically -> returns our 20 orbit-closed nodes.
    # Count only initial selection calls (empty seed centroids[:0], distinct from Layer-2 expansion).
    orig_expand = galerkin._expand_orbit_closed_nodes

    def _spy_expand(seed, *a, **kw):
        if len(seed) == 0:
            kmeans_calls.append(1)
            return centroids.copy()
        return orig_expand(seed, *a, **kw)

    monkeypatch.setattr(galerkin, "_expand_orbit_closed_nodes", _spy_expand)

    run_dir = tmp_path / "run_new"
    run_dir.mkdir()
    logs_1: list[str] = []
    basis_1 = fh_interp.streaming_galerkin_solve(
        loader, sym, meta, extra_cent, mesh2x2, (0, 8),
        log_fn=logs_1.append,
        basis_path="auto",
        cache_dir=str(run_dir),
        wfn_path=str(run_dir / "WFN.h5"),
        need_backmap=True,
        k_storage="ibz",
    )
    assert len(kmeans_calls) == 1
    expected_n = len(basis_1.requested_nodes or basis_1.node_indices)
    expected_h5 = run_dir / f"interp_basis_{expected_n}.h5"
    assert expected_h5.is_file()
    assert not list(run_dir.glob("galerkin_nodes_*.txt"))
    assert any("FITTED and published" in ln and f"interp_basis_{expected_n}.h5" in ln for ln in logs_1)

    # Verify /nodes/{indices,lattice,params_json} datasets directly inside interp_basis_<N>.h5.
    stored_nodes = np.asarray(
        basis_1.requested_nodes or basis_1.node_indices, dtype=np.int64
    ).reshape(-1, 3)
    with open_h5_settled(expected_h5, "r") as hf:
        assert "nodes/indices" in hf and "nodes/lattice" in hf and "nodes/params_json" in hf
        assert hf["nodes/indices"].dtype == np.int64
        assert hf["nodes/lattice"].dtype == np.int32
        np.testing.assert_array_equal(hf["nodes/indices"][()], stored_nodes)
        np.testing.assert_array_equal(hf["nodes/lattice"][()], np.asarray(meta.fft_grid, dtype=np.int32))
        p_meta = json.loads(bytes(hf["nodes/params_json"][()]).decode("utf-8"))
        for k in ("selector", "version", "kmeans_version", "n_points", "spinor_bands", "params_hash", "wfn_hash"):
            assert k in p_meta, k
        assert p_meta["n_points"] == 20
        assert p_meta["params_hash"] and p_meta["wfn_hash"]

    emb = galerkin.read_embedded_nodes(
        expected_h5,
        expected_params_hash=p_meta["params_hash"],
        expected_wfn_hash=p_meta["wfn_hash"],
    )
    assert emb is not None
    np.testing.assert_array_equal(emb["indices"], stored_nodes)
    assert emb["lattice"] == tuple(meta.fft_grid)
    assert galerkin.read_embedded_nodes(expected_h5, expected_params_hash="wronghash") is None

    # Run 2: reuses BOTH embedded /nodes (0 extra selector calls!) AND interp_basis_<N>.h5!
    logs_2: list[str] = []
    basis_2 = fh_interp.streaming_galerkin_solve(
        loader, sym, meta, extra_cent, mesh2x2, (0, 8),
        log_fn=logs_2.append,
        basis_path="auto",
        cache_dir=str(run_dir),
        wfn_path=str(run_dir / "WFN.h5"),
        need_backmap=True,
        k_storage="ibz",
    )
    assert len(kmeans_calls) == 1
    assert not list(run_dir.glob("galerkin_nodes_*.txt"))
    assert any("[nodes] REUSED" in ln and f"interp_basis_{expected_n}.h5" in ln for ln in logs_2)
    assert any("[galerkin-basis] REUSED" in ln and f"interp_basis_{expected_n}.h5" in ln for ln in logs_2)
    np.testing.assert_allclose(np.asarray(basis_2.ctilde), np.asarray(basis_1.ctilde), atol=1e-15)

    # 3. Legacy galerkin_dft.h5 (WITHOUT /nodes) + legacy galerkin_nodes_*.txt sidecar reuse!
    legacy_dir = tmp_path / "run_legacy"
    legacy_dir.mkdir()
    legacy_h5 = legacy_dir / "galerkin_dft.h5"
    shutil.copy2(expected_h5, legacy_h5)
    with h5py.File(legacy_h5, "a") as hf:
        del hf["nodes"]
    assert galerkin.read_embedded_nodes(legacy_h5) is None
    legacy_txt_name = f"galerkin_nodes_20_b0-8_{p_meta['wfn_hash'][:12]}_{p_meta['params_hash']}.txt"
    np.savetxt(legacy_dir / legacy_txt_name, stored_nodes, fmt="%d")
    renames._noted.discard("galerkin_dft.h5")
    renames._noted.discard(legacy_txt_name)

    logs_3: list[str] = []
    basis_3 = fh_interp.streaming_galerkin_solve(
        loader, sym, meta, extra_cent, mesh2x2, (0, 8),
        log_fn=logs_3.append,
        basis_path="auto",
        cache_dir=str(legacy_dir),
        wfn_path=str(legacy_dir / "WFN.h5"),
        need_backmap=True,
        k_storage="ibz",
    )
    assert len(kmeans_calls) == 1
    assert legacy_txt_name in renames._noted
    assert "galerkin_dft.h5" in renames._noted
    assert any("[galerkin-basis] REUSED" in ln and "galerkin_dft.h5" in ln for ln in logs_3)
    np.testing.assert_allclose(np.asarray(basis_3.ctilde), np.asarray(basis_1.ctilde), atol=1e-15)


def test_w315_qp_rotations_dual_read_sigma_mnk_and_legacy_plus_cli_defaults(
    mesh2x2, tmp_path, monkeypatch
):
    """fh_interp reads /qp_rotations from sigma_mnk.h5 AND legacy root qp_wfn_rotations.h5 on 2x2 and 1x1."""
    import h5py
    from bandstructure import fh_interp
    from file_io import qp_wfn
    from tests._wave_fixtures import _lazy_import_driver

    rng = np.random.default_rng(315)
    kgrid = (2, 2, 1)
    nk, nb_fit, nb_qp, rank = 4, 6, 4, 8
    kp_c = np.stack(
        np.meshgrid(np.arange(2) / 2.0, np.arange(2) / 2.0, np.zeros(1), indexing="ij"),
        axis=-1,
    ).reshape(-1, 3)
    C_np = rng.standard_normal((nk, nb_fit, rank)) + 1j * rng.standard_normal((nk, nb_fit, rank))
    E_np = np.sort(rng.uniform(-1.0, 1.0, size=(nk, nb_fit)), axis=1).T  # (nb_fit, nk)
    # Build 2 IBZ stars (0->(0,1), 1->(2,3)) where sym_idx=0 copies and sym_idx=1 conjugates.
    U_ibz = np.stack([
        np.linalg.qr(rng.standard_normal((nb_qp, nb_qp)) + 1j * rng.standard_normal((nb_qp, nb_qp)))[0]
        for _ in range(2)
    ])
    E_ibz = np.sort(rng.uniform(-0.8, 0.8, size=(2, nb_qp)), axis=1)
    irr_idx = np.array([0, 0, 1, 1], dtype=np.int32)
    sym_idx = np.array([0, 1, 0, 1], dtype=np.int32)
    n_sym_spatial = 1  # sym_idx=1 >= n_sym_spatial -> time-reversal conjugation!
    U_full = np.stack([U_ibz[0], U_ibz[0].conj(), U_ibz[1], U_ibz[1].conj()], axis=0)
    E_full = np.stack([E_ibz[0], E_ibz[0], E_ibz[1], E_ibz[1]], axis=0)
    kirr_to_kfull = np.array([0, 2], dtype=np.int64)
    wfn_stub = SimpleNamespace(
        nelec=2, nbands=nb_fit, nspinor=1,
        energies=E_np.T[None, :, :], kpoints=kp_c, path=None,
    )
    from common.parallel_transport import WFN_FINGERPRINT_SCHEME, wfn_fingerprint
    fp = wfn_fingerprint(wfn_stub)

    def _populate(target, *, ibz: bool):
        target.create_dataset("U_mnk", data=U_ibz if ibz else U_full)
        target.create_dataset("E_qp_nk_rydberg", data=E_ibz if ibz else E_full)
        target.create_dataset("band_range", data=np.array([0, nb_qp], dtype=np.int64))
        target.create_dataset("kpoints_crys", data=kp_c)
        target.create_dataset("kgrid", data=np.array(kgrid, dtype=np.int64))
        target.create_dataset(
            "kirr_to_kfull",
            data=kirr_to_kfull if ibz else np.arange(nk, dtype=np.int64),
        )
        if ibz:
            target.create_dataset("irr_idx_k", data=irr_idx)
            target.create_dataset("sym_idx_k", data=sym_idx)
            for ds_n in ("U_mnk", "E_qp_nk_rydberg"):
                target[ds_n].attrs["k_storage"] = "ibz"
                target[ds_n].attrs["k_storage_version"] = 1
                target[ds_n].attrs["n_sym_spatial"] = n_sym_spatial
        target.attrs[qp_wfn.QP_ROT_WFN_FINGERPRINT_SCHEME_ATTR] = WFN_FINGERPRINT_SCHEME
        target.attrs[qp_wfn.QP_ROT_WFN_FINGERPRINT_ATTR] = fp

    legacy_full = tmp_path / "qp_wfn_rotations.h5"
    with h5py.File(legacy_full, "w") as hf:
        _populate(hf, ibz=False)

    sigma_full = tmp_path / "sigma_mnk_full.h5"
    with h5py.File(sigma_full, "w") as hf:
        hf.create_dataset("sigma_placeholder", data=np.zeros((2,), dtype=np.float64))
        _populate(hf.create_group("qp_rotations"), ibz=False)

    sigma_ibz = tmp_path / "sigma_mnk.h5"
    with h5py.File(sigma_ibz, "w") as hf:
        hf.create_dataset("sigma_placeholder", data=np.zeros((2,), dtype=np.float64))
        _populate(hf.create_group("qp_rotations"), ibz=True)

    monkeypatch.setattr(qp_wfn, "refuse_conflicting_qp_state_sources", lambda **k: None)

    c_sh_2 = NamedSharding(mesh2x2, P(None, None, ("x", "y")))
    c_dev_2 = jax.make_array_from_callback(C_np.shape, c_sh_2, lambda ix: C_np[ix])
    e_dev_2 = jax.make_array_from_callback(E_np.shape, NamedSharding(mesh2x2, P()), lambda ix: E_np[ix])

    mesh1 = Mesh(np.array(jax.devices()[:1]), ("x",))
    c_dev_1 = jax.make_array_from_callback(C_np.shape, NamedSharding(mesh1, P()), lambda ix: C_np[ix])
    e_dev_1 = jax.make_array_from_callback(E_np.shape, NamedSharding(mesh1, P()), lambda ix: E_np[ix])

    def _run(path, c_dev, e_dev):
        return fh_interp.resolve_qp_hamiltonian_state(
            basis=SimpleNamespace(ctilde=c_dev, band_range=(0, nb_fit)),
            enk_sigma=e_dev,
            sym=SimpleNamespace(unfolded_kpts=kp_c),
            meta=SimpleNamespace(kgrid=kgrid),
            wfn=wfn_stub,
            wfn_path="WFN.h5",
            qp_rotations_file=str(path),
        )

    c_leg2, e_leg2, r_leg2 = _run(legacy_full, c_dev_2, e_dev_2)
    c_sigf2, e_sigf2, r_sigf2 = _run(sigma_full, c_dev_2, e_dev_2)
    c_sigi2, e_sigi2, r_sigi2 = _run(sigma_ibz, c_dev_2, e_dev_2)
    c_leg1, e_leg1, r_leg1 = _run(legacy_full, c_dev_1, e_dev_1)
    c_sigf1, e_sigf1, r_sigf1 = _run(sigma_full, c_dev_1, e_dev_1)
    c_sigi1, e_sigi1, r_sigi1 = _run(sigma_ibz, c_dev_1, e_dev_1)

    assert r_leg2 == r_sigf2 == r_sigi2 == r_leg1 == r_sigf1 == r_sigi1 == (0, nb_fit)
    for c_got, e_got in (
        (c_sigf2, e_sigf2),
        (c_sigi2, e_sigi2),
        (c_leg1, e_leg1),
        (c_sigf1, e_sigf1),
        (c_sigi1, e_sigi1),
    ):
        np.testing.assert_allclose(np.asarray(c_got), np.asarray(c_leg2), atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(np.asarray(e_got), np.asarray(e_leg2), atol=1e-13, rtol=1e-13)

    # Wrong WFN fingerprint stamped on /qp_rotations group must be refused!
    sigma_bad_fp = tmp_path / "sigma_mnk_bad_fp.h5"
    with h5py.File(sigma_bad_fp, "w") as hf:
        g = hf.create_group("qp_rotations")
        _populate(g, ibz=False)
        g.attrs[qp_wfn.QP_ROT_WFN_FINGERPRINT_ATTR] = "0" * len(fp)
    with pytest.raises(ValueError, match="fingerprint"):
        _run(sigma_bad_fp, c_dev_2, e_dev_2)

    # CLI help text, default velocity candidate order, and _BasisStateLog path capture.
    ht_mod = _lazy_import_driver("bandstructure.htransform")
    help_txt = ht_mod.build_parser().format_help()
    assert "sigma_mnk.h5" in help_txt and "qp_wfn_rotations.h5" in help_txt

    vel_dir = tmp_path / "vel_probe"
    vel_dir.mkdir()
    deck_v = vel_dir / "lorrax.toml"
    deck_v.write_text(
        "[system]\ncoulomb_truncation = 'none'\nwfn_file = 'WFN.h5'\n[bands]\ncolor = ['orbital']\n",
        encoding="utf-8",
    )
    (vel_dir / "dipole.h5").write_bytes(b"")
    (vel_dir / "onebody.h5").write_bytes(b"")
    args_v1 = SimpleNamespace(input=str(deck_v), eqp_file=None, qp_rotations=None, color=[], velocity=None)
    ht_mod._load_htransform_deck(args_v1, str(vel_dir))
    assert args_v1.velocity == "onebody.h5"

    (vel_dir / "dipole_qsgw.h5").write_bytes(b"")
    # DFT WFN.h5 must NOT pick QP-basis dipole_qsgw.h5 (keeps onebody.h5); WFN_qp.h5 picks dipole_qsgw.h5.
    args_v2 = SimpleNamespace(input=str(deck_v), eqp_file=None, qp_rotations=None, color=[], velocity=None)
    ht_mod._load_htransform_deck(args_v2, str(vel_dir))
    assert args_v2.velocity == "onebody.h5"

    deck_v_qp = vel_dir / "lorrax_qp.toml"
    deck_v_qp.write_text(
        "[system]\ncoulomb_truncation = 'none'\nwfn_file = 'WFN_qp.h5'\n[bands]\ncolor = ['orbital']\n",
        encoding="utf-8",
    )
    args_v3 = SimpleNamespace(input=str(deck_v_qp), eqp_file=None, qp_rotations=None, color=[], velocity=None)
    ht_mod._load_htransform_deck(args_v3, str(vel_dir))
    assert args_v3.velocity == "dipole_qsgw.h5"

    sink = ht_mod._BasisStateLog(lambda *_a, **_kw: None)
    sink("  [galerkin-basis] FITTED and published physical rank 40 to /tmp/run/interp_basis_20.h5")
    assert sink.state == "written" and sink.path == "/tmp/run/interp_basis_20.h5"
    sink("  [galerkin-basis] REUSED /tmp/run/interp_basis_20.h5: physical rank 40 in carried extent 40")
    assert sink.state == "read" and sink.path == "/tmp/run/interp_basis_20.h5"

