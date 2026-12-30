"""Unit tests for Wave 27C-2 htransform / galerkin / orbital / bse_densify / downfold safety.

Covers:
1. ``pair_ws_grid_plan_uses_fft`` Regime A/B/C vs Regime D gating (``20x20x1, qc=16`` -> False)
   and WS-box skipping in ``bse_setup.compute_wfns_fi`` and ``orbital.grid_moments``.
2. Globally jitted ``fh_interp.node_fold_box``, ``fh_interp.clear_node_tables()``,
   ``compact_galerkin_state`` ``P(None, None, ('x', 'y'))``, sequential donated IFFT, and
   sequential ``_kpath_q`` active scoring + ``_force_face`` pre-check + terse ``layout`` receipts.
3. ``galerkin._sample`` & ``fit_galerkin_basis`` on ``P = 4`` (``px = 2``) when ``nb % px != 0``
   (``nb = 5``, ``7``, ``nspinor = 1``, ``2``, both within and at ``wfn.nbands``), plus host
   ``phi`` axis-3 padding in ``_quadrature_metric``.
4. ``linalg = distributed`` forwarding across ``bse_densify``, ``bse_jax``, ``htransform``,
   ``fh_interp``, ``orbital``, ``galerkin``, ``downfold_cli``, and ``downfold``, plus distributed
   ``densified_dipoles`` on-grid overlap contraction (zero ``dev0`` gather).
5. Honest ``MEMORY PLAN`` pricing & scaling labels for ``build_htransform_memory_plan``,
   ``build_bse_memory_plan``, ``build_exciton_bands_memory_plan``, and ``build_gw_memory_plan``.
6. Cached JIT ``zeta_mubatch._b_bh`` and ``<= 512 MiB`` H2D strip chunking in
   ``downfold_run._cached_wfn_window``.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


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
    """Give each test a clean per-device memory budget so WSL MemAvailable doesn't hit 0."""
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


def _make_synthetic_system(
    mesh2x2: Mesh,
    *,
    nb: int = 8,
    ns: int = 1,
    ng: int = 16,
    grid: tuple[int, int, int] = (4, 4, 4),
    kgrid: tuple[int, int, int] = (2, 2, 1),
    nb_file: int | None = None,
    seed: int = 7,
):
    """Build a small inversion-symmetric WFN loader, meta, sym, and orbit-closed nodes."""
    rng = np.random.default_rng(seed)
    nk = int(np.prod(kgrid))
    nb_tot = nb if nb_file is None else int(nb_file)
    cells = rng.choice(int(np.prod(grid)), size=ng, replace=False).astype(np.int32)
    coef = (
        rng.standard_normal((nk, nb_tot, ns, ng))
        + 1j * rng.standard_normal((nk, nb_tot, ns, ng))
    ) / np.sqrt(ng)
    energies = np.sort(rng.uniform(-2.0, 1.5, size=(nk, nb_tot)), axis=1)
    kfull = np.stack(
        np.meshgrid(*[np.arange(n) / n for n in kgrid], indexing="ij"), axis=-1
    ).reshape(-1, 3)

    class _Loader:
        nbands = nb_tot
        ngkmax = ng
        nspinor = ns
        fft_grid = grid
        nkpts = nk
        avec = np.eye(3)
        alat = 8.0
        nelec = max(1, nb // 2)
        efermi = 0.0

        def box_index(self, *, k):
            return np.broadcast_to(cells, (nk, ng)).copy()

        def kvecs(self, *, k):
            return kfull

        def load(self, *, bands, k, sharding, **kwargs):
            from runtime.padding import padded_axis
            lo, hi = int(bands[0]), int(bands[1])
            nb_log = hi - lo
            p_band = int(mesh2x2.size) if sharding is not None else 1
            nb_pad = int(padded_axis(nb_log, p_band, name="test.wfn_band").carrier)
            arr = np.zeros((nk, nb_pad, ns, ng), dtype=np.complex128)
            arr[:, :nb_log] = coef[:, lo:hi]
            return jax.make_array_from_callback(
                (nk, nb_pad, ns, ng),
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

    sym = SimpleNamespace(
        sym_matrices=np.asarray([np.eye(3, dtype=int), -np.eye(3, dtype=int)]),
        translations=np.zeros((2, 3)),
        nk_red=nk,
        nk_tot=nk,
        unfolded_kpts=kfull,
        find_qpoint_index=_find_qpoint_index,
    )
    meta = SimpleNamespace(
        nspinor=ns,
        mu_basis=None,
        fft_grid=grid,
        nk_tot=nk,
        nkx=kgrid[0],
        nky=kgrid[1],
        nkz=kgrid[2],
        kgrid=kgrid,
        sys_dim=3,
        b_id_4_user=nb_tot,
    )
    raw_c = np.asarray(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1],
         [0, 1, 1], [1, 1, 1], [2, 0, 0], [0, 2, 0], [0, 0, 2], [2, 2, 0]],
        dtype=np.int64,
    )
    centroids = np.unique(
        np.concatenate([raw_c, (-raw_c) % np.asarray(grid)]), axis=0
    )
    return _Loader(), sym, meta, centroids, coef, cells, kfull, energies


# ===========================================================================
# 1. Regime D gate (pair_ws_grid_plan_uses_fft) + bse_setup & orbital guards
# ===========================================================================


def test_pair_ws_grid_plan_uses_fft_regimes():
    """Verify exact Regime A/B/C vs Regime D classification (20x20x1, qc=16 -> False)."""
    from common.ws_images import pair_ws_grid_plan_uses_fft

    plan_2d = {"fine_grid": (20, 20, 1)}
    # 20x20x1 with qc=16: plane=20, max_planes=2 -> 40 > max(32, 20) -> Regime D!
    assert pair_ws_grid_plan_uses_fft(plan_2d, 16, aligned_start=True) is False
    assert pair_ws_grid_plan_uses_fft(plan_2d, 1, aligned_start=True) is False
    # Full 3D/2D FFT (Regime A):
    assert pair_ws_grid_plan_uses_fft(plan_2d, 400, aligned_start=True) is True
    assert pair_ws_grid_plan_uses_fft(plan_2d, None, aligned_start=True) is True
    # Aligned ix-plane FFT (Regime B):
    assert pair_ws_grid_plan_uses_fft(plan_2d, 20, aligned_start=True) is True
    assert pair_ws_grid_plan_uses_fft(plan_2d, 40, aligned_start=True) is True
    # Unaligned start with qc=20 spans 2 planes = 40 <= max(40, 20): still Regime B
    assert pair_ws_grid_plan_uses_fft(plan_2d, 20, aligned_start=False) is True

    # 3D grid with pencil FFT (Regime C): 8x8x8, qc=8 -> plane=64 (not B), Nf2=8 -> C!
    plan_3d = {"fine_grid": (8, 8, 8)}
    assert pair_ws_grid_plan_uses_fft(plan_3d, 8, aligned_start=True) is True
    assert pair_ws_grid_plan_uses_fft(plan_3d, 16, aligned_start=True) is True
    assert pair_ws_grid_plan_uses_fft(plan_3d, 64, aligned_start=True) is True
    # qc=4 on 8x8x8: max_pencils=2 -> 16 > max(8, 8) -> Regime D!
    assert pair_ws_grid_plan_uses_fft(plan_3d, 4, aligned_start=True) is False
    assert pair_ws_grid_plan_uses_fft(plan_3d, 1, aligned_start=True) is False


def test_bse_setup_skips_ws_box_on_regime_d_and_emits_layout(mesh2x2, monkeypatch):
    """Regime D fine grid skips WS-box fold even with ample room and prints terse layout."""
    from bandstructure import bse_setup, fh_interp
    from common import gpu_utils
    from isdf import galerkin
    from lxkit import memory

    _pin_in_process_solves(monkeypatch)
    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(1 << 30)
    monkeypatch.setattr(gpu_utils, "shared_device_room", lambda _tag: int(16e9))

    loader, sym, meta, centroids, _, _, _, energies = _make_synthetic_system(
        mesh2x2, nb=8, ns=1, kgrid=(2, 2, 1), seed=19
    )
    basis = galerkin.fit_galerkin_basis(
        loader, sym, meta, centroids, mesh2x2, (0, 8),
    )

    fold_calls = [0]
    orig_fold = bse_setup.node_fold_box

    def _spy_fold(*a, **kw):
        fold_calls[0] += 1
        return orig_fold(*a, **kw)

    monkeypatch.setattr(bse_setup, "node_fold_box", _spy_fold)

    # 6x6x1 with batch_size=4: plane=6, qc=4 -> max_planes=2 -> 12 > max(8,6) -> Regime D!
    logs_d: list[str] = []
    out_d = bse_setup.compute_wfns_fi(
        ctilde=basis.ctilde,
        B_at_mu=basis.basis_at_nodes,
        enk_sigma=energies.T,
        kgrid_co=(2, 2, 1),
        kgrid_fine=(6, 6, 1),
        band_window_fi=(0, 6),
        mesh_xy=mesh2x2,
        batch_size=4,
        log_fn=logs_d.append,
    )
    assert fold_calls[0] == 0, "WS-box fold must NOT execute for Regime D"
    assert any("Regime D" in ln for ln in logs_d)
    assert out_d.layout == "q-batched (compact, qc=4)"
    assert any("layout  q-batched (compact, qc=4)" in ln for ln in logs_d)

    # 4x4x1 with batch_size=8: Regime B -> folds WS-box via jitted node_fold_box!
    logs_fft: list[str] = []
    out_fft = bse_setup.compute_wfns_fi(
        ctilde=basis.ctilde,
        B_at_mu=basis.basis_at_nodes,
        enk_sigma=energies.T,
        kgrid_co=(2, 2, 1),
        kgrid_fine=(4, 4, 1),
        band_window_fi=(0, 6),
        mesh_xy=mesh2x2,
        batch_size=8,
        log_fn=logs_fft.append,
    )
    assert fold_calls[0] == 2
    assert out_fft.layout.startswith("q-batched (ws-box ") and out_fft.layout.endswith(", qc=8)")
    assert any(f"layout  {out_fft.layout}" in ln for ln in logs_fft)

    # LORRAX_FORCE_DISTRIBUTED_LA=1 -> face (dist-eigh) + zero WS-box fold!
    fold_calls[0] = 0
    logs_face: list[str] = []
    monkeypatch.setenv("LORRAX_FORCE_DISTRIBUTED_LA", "1")
    out_face = bse_setup.compute_wfns_fi(
        ctilde=basis.ctilde,
        B_at_mu=basis.basis_at_nodes,
        enk_sigma=energies.T,
        kgrid_co=(2, 2, 1),
        kgrid_fine=(4, 4, 1),
        band_window_fi=(0, 6),
        mesh_xy=mesh2x2,
        batch_size=8,
        log_fn=logs_face.append,
    )
    monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
    assert fold_calls[0] == 0
    assert out_face.layout == "face (dist-eigh)"
    np.testing.assert_allclose(
        np.asarray(out_face.enk_full), np.asarray(out_fft.enk_full), atol=1e-11, rtol=1e-11
    )
    fh_interp.clear_node_tables()


def test_orbital_grid_moments_ws_box_guard_and_distributed_parity(mesh2x2, monkeypatch):
    """grid_moments respects 45% room guard and use_low_mem_eigh=True with exact parity."""
    from bandstructure import fh_interp, orbital
    from common import gpu_utils
    from isdf import galerkin
    from lxkit import memory

    _pin_in_process_solves(monkeypatch)
    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(1 << 30)

    loader, sym, meta, centroids, _, _, _, energies = _make_synthetic_system(
        mesh2x2, nb=8, ns=1, kgrid=(2, 2, 1), seed=23
    )
    basis = galerkin.fit_galerkin_basis(
        loader, sym, meta, centroids, mesh2x2, (0, 8),
    )

    # Build simple Hermitian band operators (2, nk, nb, nb) on P(None, None, 'x', 'y')
    rng = np.random.default_rng(29)
    raw = rng.standard_normal((2, 4, 8, 8)) + 1j * rng.standard_normal((2, 4, 8, 8))
    ops_np = 0.5 * (raw + np.swapaxes(raw, -1, -2).conj())
    ops = jax.make_array_from_callback(
        ops_np.shape,
        NamedSharding(mesh2x2, P(None, None, "x", "y")),
        lambda idx: ops_np[idx],
    )

    def _run_case(room_val: int, force_dist: bool):
        monkeypatch.setattr(
            gpu_utils,
            "shared_device_room",
            lambda tag: int(room_val) if str(tag).startswith("grid_moments.") else int(16e9),
        )
        if force_dist:
            monkeypatch.setenv("LORRAX_FORCE_DISTRIBUTED_LA", "1")
        else:
            monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
        fH_R, f_params, _, _ = fh_interp.build_fH_R(
            basis.ctilde, energies.T, (2, 2, 1), mesh2x2
        )
        fold_count = [0]
        orig_fold = fh_interp.node_fold_box

        def _spy_fold(*a, **kw):
            fold_count[0] += 1
            return orig_fold(*a, **kw)

        monkeypatch.setattr(fh_interp, "node_fold_box", _spy_fold)
        E, D, res = orbital.grid_moments(
            fH_R,
            f_params,
            lambda: orbital._operator_R_batch(ops, basis.ctilde, (2, 2, 1), mesh2x2),
            (2, 2, 1),
            (4, 4, 1),
            6,
            mesh2x2,
            B_at_mu=basis.basis_at_nodes,
            ctilde=basis.ctilde,
        )
        monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
        return np.asarray(E), np.asarray(D), float(res), fold_count[0]

    E_fft, D_fft, _, folds_fft = _run_case(int(16e9), False)
    assert folds_fft >= 2

    # Tight room skips WS-box fold and routes to face with exact parity!
    E_tight, D_tight, _, folds_tight = _run_case(1024, False)
    assert folds_tight == 0
    np.testing.assert_allclose(E_tight, E_fft, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(D_tight, D_fft, atol=1e-10, rtol=1e-10)

    # Explicit linalg=distributed (use_low_mem_eigh=True) skips WS-box and matches!
    E_dist, D_dist, _, folds_dist = _run_case(int(16e9), True)
    assert folds_dist == 0
    np.testing.assert_allclose(E_dist, E_fft, atol=1e-11, rtol=1e-11)
    np.testing.assert_allclose(D_dist, D_fft, atol=1e-10, rtol=1e-10)
    fh_interp.clear_node_tables()


# ===========================================================================
# 2. Globally jitted node_fold_box, clear_node_tables, compact_galerkin_state,
#    sequential h_transform active pass & _force_face pre-check
# ===========================================================================


def test_node_fold_box_jitted_and_clear_node_tables(mesh2x2, monkeypatch):
    """fh_interp.node_fold_box uses cached JIT and clear_node_tables frees _NODE_TABLES."""
    from bandstructure import fh_interp
    from common.ws_images import pair_ws_fold_box, pair_ws_grid_plan
    from isdf import galerkin
    from lxkit import memory

    _pin_in_process_solves(monkeypatch)
    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(1 << 30)

    loader, sym, meta, centroids, _, _, _, energies = _make_synthetic_system(
        mesh2x2, nb=8, ns=1, kgrid=(2, 2, 1), seed=31
    )
    basis = galerkin.fit_galerkin_basis(
        loader, sym, meta, centroids, mesh2x2, (0, 8),
    )

    fh_interp.clear_node_tables()
    assert len(fh_interp._NODE_TABLES) == 0
    table = fh_interp.node_pair_table(basis.basis_at_nodes, (2, 2, 1), mesh2x2)
    assert len(fh_interp._NODE_TABLES) == 1
    code_arr = table["code"]
    assert isinstance(code_arr, jax.Array) and not code_arr.is_deleted()

    # Check node_fold_box populates cached JIT kernel and matches pair_ws_fold_box.
    fH_R, _, _, _ = fh_interp.build_fH_R(
        basis.ctilde, energies.T, (2, 2, 1), mesh2x2
    )
    gplan = pair_ws_grid_plan(table, (4, 4, 1), (0.0, 0.0, 0.0))
    fh_interp._FOLD_BOX_KERNELS.clear()
    box = fh_interp.node_fold_box(fH_R, code_arr, gplan, mesh2x2)
    assert len(fh_interp._FOLD_BOX_KERNELS) == 1
    # Second call reuses the exact cached jitted function (no new cache entry).
    box2 = fh_interp.node_fold_box(fH_R, code_arr, gplan, mesh2x2)
    assert len(fh_interp._FOLD_BOX_KERNELS) == 1
    ref_box = pair_ws_fold_box(np.asarray(fH_R), gplan, code=np.asarray(code_arr))
    np.testing.assert_allclose(np.asarray(box), np.asarray(ref_box), atol=1e-12)
    np.testing.assert_allclose(np.asarray(box2), np.asarray(ref_box), atol=1e-12)

    # clear_node_tables deletes GPU/device arrays and empties _NODE_TABLES.
    n_cleared = fh_interp.clear_node_tables()
    assert n_cleared == 1
    assert len(fh_interp._NODE_TABLES) == 0
    assert code_arr.is_deleted()

    # Re-calling node_pair_table after clear rebuilds cleanly.
    table2 = fh_interp.node_pair_table(basis.basis_at_nodes, (2, 2, 1), mesh2x2)
    assert not table2["code"].is_deleted()
    fh_interp.clear_node_tables()


def test_compact_galerkin_state_preserves_xy_sharding(mesh2x2):
    """compact_galerkin_state keeps P(None, None, ('x', 'y')) with no raw device_put."""
    from bandstructure import fh_interp

    xy_sh = NamedSharding(mesh2x2, P(None, None, ("x", "y")))
    x_sh = NamedSharding(mesh2x2, P(None, None, "x"))
    arr_np = np.arange(4 * 4 * 8, dtype=np.complex128).reshape(4, 4, 8)
    arr_xy = jax.make_array_from_callback(arr_np.shape, xy_sh, lambda idx: arr_np[idx])
    arr_x = jax.make_array_from_callback(arr_np.shape, x_sh, lambda idx: arr_np[idx])

    # Already P(None, None, ('x', 'y')) -> exact no-op.
    out_same = fh_interp.compact_galerkin_state(arr_xy, mesh2x2, log_fn=lambda *_: None)
    assert out_same is arr_xy
    assert out_same.sharding == xy_sh

    # Resharding from P(None, None, 'x') -> P(None, None, ('x', 'y')) (not O(sqrt(P))!).
    out_from_x = fh_interp.compact_galerkin_state(arr_x, mesh2x2, log_fn=lambda *_: None)
    assert out_from_x.sharding == xy_sh
    np.testing.assert_allclose(np.asarray(out_from_x), arr_np, atol=0.0)

    # Host numpy array -> P(None, None, ('x', 'y')).
    out_from_np = fh_interp.compact_galerkin_state(arr_np, mesh2x2, log_fn=lambda *_: None)
    assert out_from_np.sharding == xy_sh
    np.testing.assert_allclose(np.asarray(out_from_np), arr_np, atol=0.0)


def test_h_transform_sequential_active_and_force_face(mesh2x2, monkeypatch):
    """h_transform active pass matches face route and _force_face skips q-batched compile."""
    from bandstructure import fh_interp
    from common import gpu_utils
    from isdf import galerkin
    from lxkit import memory

    _pin_in_process_solves(monkeypatch)
    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(1 << 30)

    loader, sym, meta, centroids, _, _, _, energies = _make_synthetic_system(
        mesh2x2, nb=8, ns=1, kgrid=(2, 2, 1), seed=37
    )
    basis = galerkin.fit_galerkin_basis(
        loader, sym, meta, centroids, mesh2x2, (0, 8),
    )
    kpath = np.array(
        [[0.0, 0.0, 0.0], [0.25, 0.0, 0.0], [0.5, 0.0, 0.0], [0.25, 0.25, 0.0]],
        dtype=np.float64,
    )
    kpath_data = (kpath, np.linspace(0.0, 1.0, len(kpath)), [0, 3], ["Γ", "M"], [0])

    # Ample room -> fused sequential q-batched active path (n_return_bands=6 < states=8).
    monkeypatch.setattr(gpu_utils, "shared_device_room", lambda _tag: int(16e9))
    logs_q: list[str] = []
    res_q = fh_interp.h_transform(
        meta, basis.ctilde, energies.T, loader, kpath_data, logs_q.append, mesh2x2,
        band_start=0, n_return_bands=6, B_at_mu=basis.basis_at_nodes, sym=sym,
    )
    assert res_q["layout"] == "q-batched (compact, qc=4)"
    assert any("layout  q-batched (compact, qc=4)" in ln for ln in logs_q)

    # Explicit LORRAX_FORCE_DISTRIBUTED_LA=1 -> routes=("face",) (never compiles q-batched).
    seen_routes: list[tuple[str, ...]] = []
    orig_admit = fh_interp.admit_node_route

    def _spy_admit(*a, **kw):
        seen_routes.append(tuple(kw.get("routes", ())))
        return orig_admit(*a, **kw)

    monkeypatch.setattr(fh_interp, "admit_node_route", _spy_admit)
    logs_f: list[str] = []
    monkeypatch.setenv("LORRAX_FORCE_DISTRIBUTED_LA", "1")
    res_f = fh_interp.h_transform(
        meta, basis.ctilde, energies.T, loader, kpath_data, logs_f.append, mesh2x2,
        band_start=0, n_return_bands=6, B_at_mu=basis.basis_at_nodes, sym=sym,
    )
    monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
    assert seen_routes == [("face",)]
    assert res_f["layout"] == "face (dist-eigh)"
    np.testing.assert_allclose(
        np.asarray(res_f["energies_sorted"]),
        np.asarray(res_q["energies_sorted"]),
        atol=1e-11,
        rtol=1e-11,
    )

    # Tight room -> _force_face pre-check forces ("face",) before compiling q-batched!
    seen_routes.clear()
    monkeypatch.setattr(
        gpu_utils,
        "shared_device_room",
        lambda tag: 1024 if "path q-batch" in str(tag) else int(16e9),
    )
    res_tight = fh_interp.h_transform(
        meta, basis.ctilde, energies.T, loader, kpath_data, lambda *_: None, mesh2x2,
        band_start=0, n_return_bands=6, B_at_mu=basis.basis_at_nodes, sym=sym,
    )
    assert seen_routes == [("face",)]
    assert res_tight["layout"] == "face (dist-eigh)"
    np.testing.assert_allclose(
        np.asarray(res_tight["energies_sorted"]),
        np.asarray(res_q["energies_sorted"]),
        atol=1e-11,
        rtol=1e-11,
    )
    fh_interp.clear_node_tables()


# ===========================================================================
# 3. galerkin._sample nb % px != 0 (Frontier 16xMI250X IndivisibleError fix)
# ===========================================================================


@pytest.mark.parametrize("nb,nb_file", [(5, 5), (5, 10), (7, 7), (7, 12)])
@pytest.mark.parametrize("ns", [1, 2])
def test_galerkin_sample_indivisible_nb_parity(mesh2x2, monkeypatch, nb, nb_file, ns):
    """galerkin._sample and fit_galerkin_basis succeed with 0.0 parity when nb % px != 0."""
    from isdf import galerkin

    _pin_in_process_solves(monkeypatch)
    grid = (4, 4, 4)
    kgrid = (2, 2, 1)
    loader, sym, meta, centroids, coef, cells, kfull, _ = _make_synthetic_system(
        mesh2x2, nb=nb, nb_file=nb_file, ns=ns, ng=18, grid=grid, kgrid=kgrid,
        seed=100 + nb * 7 + ns,
    )
    # Exact direct-DFT reference at the centroid points.
    nx, ny, nz = grid
    gx = cells // (ny * nz)
    gy = (cells // nz) % ny
    gz = cells % nz
    g_signed = np.stack([
        np.where(gx >= (nx + 1) // 2, gx - nx, gx),
        np.where(gy >= (ny + 1) // 2, gy - ny, gy),
        np.where(gz >= (nz + 1) // 2, gz - nz, gz),
    ], axis=-1).astype(np.float64)
    r_frac = centroids.astype(np.float64) / np.asarray(grid, dtype=np.float64)[None, :]
    norm = np.sqrt(float(nx * ny * nz))
    ref = np.zeros((kfull.shape[0], nb, ns, centroids.shape[0]), dtype=np.complex128)
    for ik in range(kfull.shape[0]):
        phase = np.exp(2j * np.pi * ((kfull[ik][None, :] + g_signed) @ r_frac.T)) / norm
        ref[ik] = np.einsum("bsg,gm->bsm", coef[ik, :nb], phase)

    # Single-family _sample with nb % px != 0 (px = 2, nb in {5, 7}).
    psi_y = galerkin._sample(
        loader, meta, centroids, grid, False, mesh2x2, (0, nb), band_chunk_size=4,
    )
    assert psi_y.shape[:3] == (kfull.shape[0], nb, ns)
    assert psi_y.sharding == NamedSharding(mesh2x2, P(None, None, None, "y"))
    np.testing.assert_allclose(
        np.asarray(psi_y)[:, :, :, :centroids.shape[0]], ref, atol=1e-12, rtol=1e-12
    )

    # Fused 2-family _sample with extra_indices also works cleanly.
    extra_pts = centroids[:6]
    psi_y2, extra_y = galerkin._sample(
        loader, meta, centroids, grid, False, mesh2x2, (0, nb), band_chunk_size=4,
        extra_indices=extra_pts, extra_lattice=grid,
    )
    assert psi_y2.shape[:3] == (kfull.shape[0], nb, ns)
    assert extra_y.shape[:3] == (kfull.shape[0], nb, ns)
    np.testing.assert_allclose(
        np.asarray(psi_y2)[:, :, :, :centroids.shape[0]], ref, atol=1e-12, rtol=1e-12
    )
    np.testing.assert_allclose(
        np.asarray(extra_y)[:, :, :, :extra_pts.shape[0]], ref[:, :, :, :6], atol=1e-12, rtol=1e-12
    )

    # Full fit_galerkin_basis succeeds end-to-end when nb % px != 0!
    basis = galerkin.fit_galerkin_basis(
        loader, sym, meta, centroids, mesh2x2, (0, nb), band_chunk_size=4,
    )
    assert basis.ctilde.shape[1] == nb
    assert basis.band_range == (0, nb)


def test_galerkin_quadrature_metric_pads_host_phi_axis3(mesh2x2, monkeypatch):
    """_quadrature_metric pads host phi axis 3 to a multiple of py before placing on mesh."""
    from isdf import galerkin

    _pin_in_process_solves(monkeypatch)
    rng = np.random.default_rng(41)
    # n_mu = 5 is NOT divisible by py = 2!
    phi_host = (rng.standard_normal((2, 2, 1, 5)) + 1j * rng.standard_normal((2, 2, 1, 5)))
    labels = np.array([0, 0, 1, 1, 2], dtype=np.int64)
    w, gram = galerkin._quadrature_metric(phi_host, labels, mesh_xy=mesh2x2)
    assert w.shape == (5,)
    assert np.all(np.isfinite(w)) and np.all(w >= -1e-12)
    assert gram.shape[0] == 2


# ===========================================================================
# 4. linalg = distributed forwarding & zero-dev0 bse_densify on-grid metrics
# ===========================================================================


def test_bse_densify_distributed_on_grid_metrics_parity(mesh2x2):
    """Distributed rank-sharded on-grid state & rel-dev kernels match reference with zero dev0."""
    from bse import bse_densify as BD

    rng = np.random.default_rng(53)
    nk_co, nk_fi, nb_fit, nb_fi, rank = 4, 8, 6, 4, 16
    nbp = 6
    # Build orthonormal C_k (nk_co, nb_fit, rank) and fine U_q (nk_fi, rank, nb_fi)
    C_np = np.zeros((nk_co, nb_fit, rank), dtype=np.complex128)
    for k in range(nk_co):
        q, _ = np.linalg.qr(rng.standard_normal((rank, nb_fit)) + 1j * rng.standard_normal((rank, nb_fit)))
        C_np[k] = q.T
    U_np = np.zeros((nk_fi, rank, nb_fi), dtype=np.complex128)
    for q in range(nk_fi):
        mat = rng.standard_normal((rank, nb_fi)) + 1j * rng.standard_normal((rank, nb_fi))
        U_np[q], _ = np.linalg.qr(mat)
    # Make shared points match exact subspace so singular values are 1
    co_idx = np.array([0, 2, 3], dtype=np.int32)
    fi_idx = np.array([1, 4, 6], dtype=np.int32)
    for f_i, c_i in zip(fi_idx, co_idx):
        U_np[f_i] = C_np[c_i, :nb_fi, :].conj().T

    row_mask = np.zeros((3, nb_fit), dtype=bool)
    row_mask[:, :nb_fi] = True

    W_ref, sdev_ref, defect_ref = BD._on_grid_state_metrics_jit(
        jnp.asarray(C_np[co_idx]),
        jnp.asarray(U_np[fi_idx]),
        jnp.asarray(C_np[co_idx]),
        jnp.asarray(row_mask),
        has_state_c=False,
    )
    C_sh = jax.make_array_from_callback(
        C_np.shape, NamedSharding(mesh2x2, P(None, None, ("x", "y"))), lambda idx: C_np[idx]
    )
    U_sh = jax.make_array_from_callback(
        U_np.shape, NamedSharding(mesh2x2, P(None, ("y", "x"), None)), lambda idx: U_np[idx]
    )
    rep = NamedSharding(mesh2x2, P())
    W_x, W_y, sdev_d, defect_d = BD._on_grid_state_metrics_mesh_kernel(
        mesh2x2, nb_fit, nbp, False
    )(
        C_sh, U_sh, C_sh,
        jax.make_array_from_callback(co_idx.shape, rep, lambda idx: co_idx[idx]),
        jax.make_array_from_callback(fi_idx.shape, rep, lambda idx: fi_idx[idx]),
        jax.make_array_from_callback(row_mask.shape, rep, lambda idx: row_mask[idx]),
    )
    assert W_x.sharding == NamedSharding(mesh2x2, P(None, "x", None))
    assert W_y.sharding == NamedSharding(mesh2x2, P(None, "y", None))
    np.testing.assert_allclose(np.asarray(W_x), np.asarray(W_ref), atol=1e-13)
    np.testing.assert_allclose(np.asarray(W_y), np.asarray(W_ref), atol=1e-13)
    np.testing.assert_allclose(float(sdev_d), float(sdev_ref), atol=1e-13)
    np.testing.assert_allclose(float(defect_d), float(defect_ref), atol=1e-13)

    # Also verify _on_grid_rel_mesh_kernel matches _on_grid_rel_dev_jit
    out_np = rng.standard_normal((nk_fi, 4, nb_fi, nb_fi)) + 1j * rng.standard_normal((nk_fi, 4, nb_fi, nb_fi))
    ref_np = out_np[fi_idx] + 1e-4 * rng.standard_normal((3, 4, nb_fi, nb_fi))
    out_sh = jax.make_array_from_callback(
        out_np.shape, NamedSharding(mesh2x2, P(("x", "y"), None, None, None)), lambda idx: out_np[idx]
    )
    ref_sh = jax.make_array_from_callback(ref_np.shape, rep, lambda idx: ref_np[idx])
    rel_d = float(BD._on_grid_rel_mesh_kernel(mesh2x2)(
        out_sh, jax.make_array_from_callback(fi_idx.shape, rep, lambda idx: fi_idx[idx]), ref_sh
    ))
    rel_ref = float(BD._on_grid_rel_dev_jit(jnp.asarray(out_np[fi_idx]), jnp.asarray(ref_np)))
    np.testing.assert_allclose(rel_d, rel_ref, atol=1e-13)


def test_linalg_distributed_forwarding_galerkin_downfold_orbital(mesh2x2, monkeypatch, tmp_path):
    """Auto-routing and LORRAX_FORCE_DISTRIBUTED_LA=1 across galerkin, downfold, and orbital."""
    import distrib_la
    from bandstructure import fh_interp, orbital
    from gw import downfold
    from isdf import galerkin

    # 1. Spy on distrib_la.plan for galerkin._loewdin, _node_gram_factor,
    #    downfold.build_transfer, and downfold.transform_head_wings!
    import distrib_la.nonnegative as nonnegative

    recorded: list[dict] = []
    orig_plan = distrib_la.plan

    def _spy_plan(op, mesh, **kw):
        recorded.append({"op": op, **kw})
        call_kw = dict(kw)
        if call_kw.get("backend") == "distributed":
            call_kw["backend"] = "native2d" if op == "solve_lu" else "auto"
        return orig_plan(op, mesh, **call_kw)

    monkeypatch.setattr(distrib_la, "plan", _spy_plan)
    monkeypatch.setattr(nonnegative, "plan", _spy_plan)

    eye = np.broadcast_to(np.eye(4, dtype=np.complex128), (2, 4, 4)).copy()
    eye_sh = jax.make_array_from_callback(
        eye.shape, NamedSharding(mesh2x2, P(None, "x", "y")), lambda idx: eye[idx]
    )
    # Small nb <= 64 routes locally (zero distributed eigh) unless LORRAX_FORCE_DISTRIBUTED_LA=1.
    galerkin._loewdin(eye_sh, mesh_xy=mesh2x2, n_bands=4)
    assert not recorded
    # Above _LOEWDIN_LOCAL_MAX_N (64), _loewdin routes through distrib_la.plan; one 68 x 68 matrix fits a rank.
    eye_big = np.broadcast_to(np.eye(68, dtype=np.complex128), (1, 68, 68)).copy()
    eye_big_sh = jax.make_array_from_callback(
        eye_big.shape, NamedSharding(mesh2x2, P(None, "x", "y")), lambda idx: eye_big[idx]
    )
    galerkin._loewdin(eye_big_sh, mesh_xy=mesh2x2, n_bands=68)
    assert recorded[-1]["backend"] == "auto"
    assert recorded[-1]["batched_route"] == "auto"

    # downfold.build_transfer auto-routes with budget_bytes
    s_ss = jax.make_array_from_callback(
        (1, 4, 4), NamedSharding(mesh2x2, P(None, "x", "y")), lambda idx: eye[:1][idx]
    )
    downfold.build_transfer(s_ss, s_ss, mesh2x2, rcond=1e-6, announce=False)
    assert recorded[-1]["backend"] == "auto"
    assert recorded[-1]["batched_route"] == "auto"

    # downfold.transform_head_wings auto-routes with budget_bytes
    L_w = np.ones((3, 4), dtype=np.complex128)
    R_w = L_w.conj().T.copy()
    downfold.transform_head_wings(
        L_w, R_w, s_ss, mesh2x2, mu_L_logical=4, mu_S_logical=4
    )
    assert recorded[-1]["backend"] == "auto"
    assert recorded[-1]["batched_route"] == "auto"

    # 2. orbital.interpolate_band_operator honors LORRAX_FORCE_DISTRIBUTED_LA=1 via memory.admit
    chosen_orb_routes: list[str] = []
    orig_admit = fh_interp.admit_node_route

    def _spy_orb_admit(*a, **kw):
        rt, fn = orig_admit(*a, **kw)
        chosen_orb_routes.append(rt)
        return rt, fn

    monkeypatch.setattr(fh_interp, "admit_node_route", _spy_orb_admit)
    loader, sym, meta, centroids, _, _, _, _ = _make_synthetic_system(
        mesh2x2, nb=4, ns=1, kgrid=(1, 1, 1), seed=61
    )
    monkeypatch.setenv("LORRAX_FORCE_DISTRIBUTED_LA", "1")
    basis = galerkin.fit_galerkin_basis(
        loader, sym, meta, centroids, mesh2x2, (0, 4),
    )
    assert any(
        r["op"] == "eigh" and r["backend"] == "distributed"
        for r in recorded
    )
    recorded.clear()
    galerkin._node_gram_factor(basis, nspinor=1, mesh_xy=mesh2x2)
    assert recorded[-1]["op"] == "eigh"
    assert recorded[-1]["backend"] == "distributed"
    assert recorded[-1]["batched_route"] == "auto"
    monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
    op_cart = jax.make_array_from_callback(
        (1, 1, 4, 4),
        NamedSharding(mesh2x2, P(None, None, "x", "y")),
        lambda idx: np.eye(4, dtype=np.complex128)[None, None][idx],
    )
    rank = int(basis.ctilde.shape[2])
    path_c = jax.make_array_from_callback(
        (4, rank, 4),
        NamedSharding(mesh2x2, P(("x", "y"), None, None)),
        lambda idx: np.zeros((4, rank, 4), dtype=np.complex128)[idx],
    )
    monkeypatch.setenv("LORRAX_FORCE_DISTRIBUTED_LA", "1")
    orbital.interpolate_band_operator(
        op_cart, basis.ctilde, path_c, np.zeros((4, 3)), (1, 1, 1), mesh2x2,
        B_at_mu=basis.basis_at_nodes,
    )
    monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
    assert chosen_orb_routes == ["face"]
    fh_interp.clear_node_tables()


# ===========================================================================
# 5. Honest MEMORY PLAN formulas & scaling labels
# ===========================================================================


def test_memory_plans_honest_pricing_scaling_and_distributed():
    """Verify build_htransform/bse/exciton_bands/gw_memory_plan accuracy & scaling labels."""
    from common import memory_plan as mp
    from common import report_blocks as blocks

    # 1. build_htransform_memory_plan: NO 4 GiB cap on 8x8 rank=23k!
    ht_qbat = mp.build_htransform_memory_plan(
        nk_coarse=9, nb_fit=692, nspinor=1, n_nodes=23000, nk_target=60,
        fft_points=144 * 144 * 60, mesh_shape=(4, 4),
        budget_bytes=66.0e9, limit_bytes=79.5e9, total_bytes=80.0e9,
        backend="CUDA", kgrid_coarse=(3, 3, 1),
    )
    s2_qbat = ht_qbat.stages[1]
    assert 20.0e9 <= s2_qbat.peak_bytes <= 32.0e9, f"got {s2_qbat.peak_bytes / 1e9:.2f} GB"
    assert s2_qbat.scaling == "O(P)"
    assert "q-batched" in s2_qbat.bottleneck
    assert all(len(ln) <= blocks.WIDTH for ln in mp.memory_plan_lines(ht_qbat, verbose=True))

    # Tight budget routes htransform automatically to face (O(1))!
    ht_face = mp.build_htransform_memory_plan(
        nk_coarse=9, nb_fit=692, nspinor=1, n_nodes=23000, nk_target=60,
        fft_points=144 * 144 * 60, mesh_shape=(4, 4),
        budget_bytes=20.0e9, limit_bytes=24.0e9, total_bytes=25.0e9,
        backend="CUDA", kgrid_coarse=(3, 3, 1),
    )
    s2_face = ht_face.stages[1]
    assert s2_face.scaling == "O(1)"
    assert "face" in s2_face.bottleneck
    assert s2_face.peak_bytes < 15.0e9
    assert ht_face.min_square_p is not None and ht_face.min_square_p <= 16

    # 2. build_bse_memory_plan: automatic face routing on tight budget, O(P) on q-batched,
    #    unsharded top_block_eigh in face_new, and O(sqrt(P)) on psi_legs-dominant Stage 3.
    bse_kw = dict(
        nk_bse=400, n_val=64, n_cond=64, n_mu=6144, nspinor=1,
        tda=True, n_roots=300, max_subspace=616, mesh_shape=(4, 4),
        budget_bytes=66.36e9, limit_bytes=79.5e9, total_bytes=80.0e9,
        backend="CUDA", include_w=True, densified=True,
        nk_coarse=9, ht_nb_fit=608, ht_rank=20862, wfn_fi_q_chunk=16,
        kgrid_coarse=(3, 3, 1), kgrid_fine=(20, 20, 1),
    )
    bse_auto = mp.build_bse_memory_plan(**bse_kw)
    assert bse_auto.stages[1].scaling == "O(P)"
    assert "q-batched" in bse_auto.stages[1].bottleneck

    bse_tight = mp.build_bse_memory_plan(**{**bse_kw, "budget_bytes": 24.0e9})
    assert bse_tight.stages[1].scaling == "O(1)"
    assert "face" in bse_tight.stages[1].bottleneck
    assert bse_tight.stages[1].peak_bytes < bse_auto.stages[1].peak_bytes
    # Verify unsharded 5 * 16 * r_pad * (nb + 32) (~1.07 GB) stays present even at huge P=256!
    bse_tight_bigp = mp.build_bse_memory_plan(
        **{**bse_kw, "budget_bytes": 24.0e9, "mesh_shape": (16, 16)}
    )
    unsharded_floor = 5.0 * 16.0 * 20864 * (608 + 32)
    assert bse_tight_bigp.stages[1].peak_bytes >= unsharded_floor

    # psi_legs dominant on Stage 3 (include_w=False, large nv/nc) -> O(sqrt(P))!
    bse_psi = mp.build_bse_memory_plan(
        nk_bse=400, n_val=64, n_cond=64, n_mu=6144, nspinor=1,
        tda=False, n_roots=10, max_subspace=20, mesh_shape=(4, 4),
        budget_bytes=66.0e9, include_w=False, densified=False,
    )
    assert bse_psi.stages[1].scaling == "O(sqrt(P))"

    # 3. build_exciton_bands_memory_plan: includes Stage-2 htransform peak, auto-routes to face
    #    when tight, and uses allow_smaller=True.
    exb_kw = dict(
        nk_bse=64, nk_coarse=9, n_val=16, n_cond=16, n_mu=6144, nspinor=1,
        n_q_path=20, vq_mode="interp", tda=True, n_roots=10, max_subspace=60,
        mesh_shape=(4, 4), budget_bytes=66.0e9, limit_bytes=79.5e9,
        total_bytes=80.0e9, backend="CUDA", ht_nb_fit=400, ht_rank=16000,
    )
    exb_auto = mp.build_exciton_bands_memory_plan(**exb_kw)
    exb_tight = mp.build_exciton_bands_memory_plan(**{**exb_kw, "budget_bytes": 15.0e9})
    assert "q-batched" in exb_auto.stages[1].bottleneck
    assert "face" in exb_tight.stages[1].bottleneck
    assert exb_tight.stages[1].peak_bytes < exb_auto.stages[1].peak_bytes
    assert all(len(ln) <= blocks.WIDTH for ln in mp.memory_plan_lines(exb_auto, verbose=True))

    # 4. build_gw_memory_plan: tangential Ritz auto-routes by capacity!
    gw_tang = mp.build_gw_memory_plan(
        nk=16, nq_irr=6, nb_sigma=40, nb_chi=200, n_mu=800, nspinor=1,
        mesh_shape=(2, 2), budget_bytes=66.0e9, limit_bytes=79.5e9,
        total_bytes=80.0e9, backend="CUDA",
        compute_mode="tangential",
    )
    ritz_routes = [r for r in gw_tang.routes if "Ritz" in r.op]
    assert ritz_routes and ritz_routes[0].route == "local-batch"

    # Also verify bse_jax uses open_h5_settled (no raw h5py.File) and sets device budget unconditionally.
    bse_jax_src = Path(__file__).resolve().parents[2] / "src/bse/bse_jax.py"
    bse_jax_txt = bse_jax_src.read_text(encoding="utf-8")
    assert "h5py.File(" not in bse_jax_txt
    assert "resolve_device_budget_gb(deck_mem_gb)" in bse_jax_txt


# ===========================================================================
# 6. Cached JIT _b_bh & <= 512 MiB H2D strip cap in downfold_run._cached_wfn_window
# ===========================================================================


def test_zeta_mubatch_b_bh_cached_jit_and_parity(mesh2x2):
    """_b_bh caches a compiled jax.jit executable and matches B (B^H Z) standalone & nested."""
    from isdf import zeta_mubatch as zm

    rng = np.random.default_rng(71)
    q, mu, g = 2, 8, 6
    B_np = rng.standard_normal((q, mu, mu)) + 1j * rng.standard_normal((q, mu, mu))
    Z_np = rng.standard_normal((q, mu, g)) + 1j * rng.standard_normal((q, mu, g))
    ref = np.einsum("qmn,qkn,qkg->qmg", B_np, B_np.conj(), Z_np)

    face_sh = NamedSharding(mesh2x2, P(None, "x", "y"))
    B_d = jax.make_array_from_callback(B_np.shape, face_sh, lambda idx: B_np[idx])
    Z_d = jax.make_array_from_callback(Z_np.shape, face_sh, lambda idx: Z_np[idx])

    key = ("b_bh_jit", zm._mesh_id(mesh2x2))
    zm._kernel_cache.pop(key, None)
    out1 = zm._b_bh(mesh2x2, B_d, Z_d)
    assert key in zm._kernel_cache
    cached_fn = zm._kernel_cache[key]
    out2 = zm._b_bh(mesh2x2, B_d, Z_d)
    assert zm._kernel_cache[key] is cached_fn
    np.testing.assert_allclose(np.asarray(out1), ref, atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(np.asarray(out2), ref, atol=1e-12, rtol=1e-12)

    # Also works cleanly inside an outer @jax.jit (matching _face_kernels).
    outer = jax.jit(lambda b, z: zm._b_bh(mesh2x2, b, z), out_shardings=face_sh)
    np.testing.assert_allclose(np.asarray(outer(B_d, Z_d)), ref, atol=1e-12, rtol=1e-12)


def test_downfold_cached_wfn_window_h2d_strip_cap(mesh2x2, monkeypatch):
    """_cached_wfn_window chunks put_local_device_shards H2D transfers to <= max_h2d_strip_bytes."""
    from gw import downfold_run as dr

    rng = np.random.default_rng(83)
    nk, nb, ns, ng = 3, 16, 1, 12
    data_np = rng.standard_normal((nk, nb, ns, ng)) + 1j * rng.standard_normal((nk, nb, ns, ng))

    class _FakeWfn:
        nbands = nb
        nkpts = nk
        nspinor = ns
        ngkmax = ng

        def adopt_mesh(self, mesh):
            self._mesh = mesh

        def load(self, *, bands, k, sharding, bispinor=False, bispinor_lift=None):
            lo, hi = int(bands[0]), int(bands[1])
            if k == "ibz":
                arr = data_np[:, lo:hi]
            elif hasattr(k, "rows"):
                arr = data_np[np.asarray(k.rows, dtype=np.int64), lo:hi]
            else:
                arr = data_np[np.asarray(k, dtype=np.int64), lo:hi]
            return jax.make_array_from_callback(
                arr.shape, NamedSharding(mesh2x2, sharding), lambda idx: arr[idx]
            )

    seen_shard_bytes: list[int] = []
    orig_put = dr.put_local_device_shards

    def _spy_put(shape, sharding, local_pairs):
        for _dev, buf in local_pairs:
            seen_shard_bytes.append(int(buf.nbytes))
        return orig_put(shape, sharding, local_pairs)

    monkeypatch.setattr(dr, "put_local_device_shards", _spy_put)
    # 1 device shard holds (nk=3, strip_b, ns=1, ngk_loc=3) * 16 bytes = 144 * strip_b bytes.
    # Cap at 800 bytes -> strip_b = 4 bands (576 bytes <= 800 bytes) -> 4 strips for nb=16!
    cap_bytes = 800
    wfn = _FakeWfn()
    band_spec = P(None, ("x", "y"), None, None)
    with dr._cached_wfn_window(wfn, mesh2x2, (0, nb), max_h2d_strip_bytes=cap_bytes) as active:
        assert active is True
        got = wfn.load(bands=(0, nb), k="ibz", sharding=band_spec)
        np.testing.assert_allclose(np.asarray(got), data_np, atol=0.0)

    assert len(seen_shard_bytes) >= 4 * 4  # >= 4 strips x 4 local devices
    assert all(b <= cap_bytes for b in seen_shard_bytes), f"exceeded cap: {seen_shard_bytes}"
