"""Wave 36 unit tests: BSE HLO/compile hygiene, NVRTC kconv_outer_dec prewarm & bring-up micro-wins."""
from __future__ import annotations

import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

REPO = Path(__file__).resolve().parents[2]


def _mesh2x2() -> Mesh:
    devs = jax.devices()[:4]
    if len(devs) < 4:
        pytest.skip("requires 4 virtual CPU devices")
    return Mesh(np.asarray(devs).reshape(2, 2), ("x", "y"))


# ===========================================================================
# 1. prewarm_bse_kgrid: kconv_outer_dec (conj_r=0 and conj_r=1)
# ===========================================================================


def test_prewarm_bse_kgrid_queues_kconv_outer_dec_conj0_and_conj1(monkeypatch):
    from ffi import fft as F

    fake_dev = SimpleNamespace(process_index=0, local_hardware_id=0, device_kind="NVIDIA A100-SXM4-80GB")
    fake_mesh = SimpleNamespace(devices=np.array([[fake_dev]]))
    monkeypatch.setattr(F, "kconv_backend", lambda mesh, kg=None: "mathdx")
    monkeypatch.setattr(F, "klead_outer_decode_refusal", lambda mesh, kg, nc: None)
    monkeypatch.setattr(F, "stage_nvrtc_headers", lambda: "")
    monkeypatch.setattr(F, "cubin_cache_dir", lambda: "/tmp/fake_cubin_cache")
    monkeypatch.setattr(F, "_prewarm_kv_client", lambda: None)
    monkeypatch.setattr(F, "_prepare_outer_decode_prewarm", lambda mesh, targets: {})

    # P = 4 with leader_partition=True: rank 0 -> grid 5, rank 1 -> grid 2,
    # rank 2 -> outer_dec conj_r=0, rank 3 -> outer_dec conj_r=1.
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setattr(
        F, "_cubin_cache_locality",
        lambda _c: (True, int(jax.process_index()), 4, ""),
    )

    grid_by_rank: dict[int, list] = {}
    outer_by_rank: dict[int, list] = {}
    for rank in range(4):
        g_seen: list = []
        o_seen: list = []
        monkeypatch.setattr(jax, "process_index", lambda r=rank: r)
        monkeypatch.setattr(F, "_prewarm_mathdx", lambda m, kind, *ints: g_seen.append((kind, *ints)))
        monkeypatch.setattr(
            F, "_prewarm_outer_decode",
            lambda m, *ints, compiled=None: o_seen.append(ints),
        )
        F.prewarm_bse_kgrid(
            fake_mesh, (4, 4, 4), ns=1, leader_partition=True,
            n_val=4, n_cond=12, tda=True,
        )
        grid_by_rank[rank] = g_seen
        outer_by_rank[rank] = o_seen

    assert grid_by_rank[0] == [("grid", 5, 4, 4, 4, 1)]
    assert grid_by_rank[1] == [("grid", 2, 4, 4, 4, 1)]
    assert grid_by_rank[2] == []
    assert grid_by_rank[3] == []

    # n_val=4, n_cond=12, tda=True -> kr=4 (K=4), mb=ceil(12/8)=2, v_real=1
    assert outer_by_rank[0] == []
    assert outer_by_rank[1] == []
    assert outer_by_rank[2] == [(4, 4, 4, 4, 2, 0, 1)]
    assert outer_by_rank[3] == [(4, 4, 4, 4, 2, 1, 1)]

    # Multi-node node-local cache locality: ranks >= 4 still map per-node via eff_rank/eff_world
    monkeypatch.setattr(jax, "process_count", lambda: 8)
    monkeypatch.setattr(
        F, "_cubin_cache_locality",
        lambda _c: (False, int(jax.process_index()) % 4, 4, "|nid00042"),
    )
    scopes_seen: list[tuple] = []
    monkeypatch.setattr(
        F, "_register_prewarm_coordination",
        lambda scope, leaders, **kw: scopes_seen.append((scope, leaders, kw.get("my_rank"))),
    )
    o_node1_r2: list = []
    monkeypatch.setattr(jax, "process_index", lambda: 6)  # node 1, local rank 2
    monkeypatch.setattr(F, "_prewarm_mathdx", lambda *a, **k: None)
    monkeypatch.setattr(F, "_prewarm_outer_decode", lambda m, *ints, compiled=None: o_node1_r2.append(ints))
    F.prewarm_bse_kgrid(
        fake_mesh, (4, 4, 4), ns=1, leader_partition=True,
        n_val=6, n_cond=6, tda=False, v_real=False,
    )
    # Full BSE: kr = 2 * min(6, 6) = 12 -> K=12, mb=1, conj_r=0 on local rank 2, v_real=0
    assert o_node1_r2 == [(4, 4, 4, 12, 1, 0, 0)]
    assert scopes_seen[-1][1] == (0, 1, 2, 3)
    assert scopes_seen[-1][2] == 2

    # Verify mesh-padded band counts match bse_loading / bse_stack_matvec (e.g. px=3, nc=16 -> nc_pad=18 -> mb=3)
    mesh3x3 = SimpleNamespace(devices=np.array([[fake_dev]]), shape={"x": 3, "y": 3})
    assert F._bse_outer_decode_specs(mesh3x3, (4, 4, 4), n_val=4, n_cond=16, tda=True) == (
        (8, 3, 0, 1), (8, 3, 1, 1),
    )

    # P = 1 queues both grid targets and both conj_r=0,1 outer_dec targets
    monkeypatch.setattr(jax, "process_count", lambda: 1)
    monkeypatch.setattr(jax, "process_index", lambda: 0)
    g_p1, o_p1 = [], []
    monkeypatch.setattr(F, "_prewarm_mathdx", lambda m, kind, *ints: g_p1.append((kind, *ints)))
    monkeypatch.setattr(F, "_prewarm_outer_decode", lambda m, *ints, compiled=None: o_p1.append(ints))
    F.prewarm_bse_kgrid(fake_mesh, (4, 4, 1), ns=2, n_val=4, n_cond=4, tda=True)
    assert g_p1 == [("grid", 5, 4, 4, 1, 2), ("grid", 2, 4, 4, 1, 2)]
    assert o_p1 == [(4, 4, 1, 4, 1, 0, 1), (4, 4, 1, 4, 1, 1, 1)]


# ===========================================================================
# 2. bse_densify: _unfold_lr_channels cache + scan parity & densify_w cache
# ===========================================================================


def test_bse_densify_unfold_lr_channels_cache_hit_and_parity():
    from bse import bse_densify as B
    from common.collectives import device_put_process_local
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import QirrTables, bgw_integer_q_to_fractional, unfold_isdf_one_leg
    from vcoul import lr_channels

    mesh = _mesh2x2()
    grid = (2, 2, 1)
    n_z = 1
    ints = np.stack(np.meshgrid(*[np.arange(n) for n in grid], indexing="ij"), -1).reshape(-1, 3)
    q_full = bgw_integer_q_to_fractional(ints, np.asarray(grid))
    # Build a 2-op group (identity + spatial inversion with non-zero fractional tau) + TRS -> 4 augmented rows.
    S_sp = np.stack([np.eye(3, dtype=np.int64), -np.eye(3, dtype=np.int64)], axis=0)
    S_all = np.concatenate([S_sp, -S_sp], axis=0)
    tau = np.array([[0.0, 0.0, 0.0], [0.25, 0.5, 0.375]], dtype=np.float64)
    # All 4 q-points of 2x2x1 are self-invariant under +/-I, so we can exercise
    # identity (0), non-symmorphic spatial inversion (1), TRS (2), and TRS+inversion (3)!
    irr_idx = np.arange(4, dtype=np.int32)
    sym_idx = np.array([0, 1, 2, 3], dtype=np.int32)
    logical, carrier = 6, 8
    sym_perm = np.stack([
        np.arange(logical, dtype=np.int32),
        np.arange(logical, dtype=np.int32)[::-1],
        np.roll(np.arange(logical, dtype=np.int32), 1),
        np.roll(np.arange(logical, dtype=np.int32)[::-1], 2),
    ], axis=0)
    rng = np.random.default_rng(202636)
    L_table = rng.integers(-1, 2, size=(4, logical, 3)).astype(np.int32)
    L_table[0] = 0

    ch = lr_channels(q_full, bvec=np.diag([1.0, 1.1, 0.4]), sys_dim=2, n_z=n_z)
    nq, n_L = ch.gvec.shape[:2]
    assert n_L == 3
    Ft_host = rng.normal(size=(nq, n_L, logical)) + 1j * rng.normal(size=(nq, n_L, logical))
    Ft_pad = np.pad(Ft_host, ((0, 0), (0, 0), (0, carrier - logical)))
    Pq = rng.normal(size=(nq, n_L, n_L)) + 1j * rng.normal(size=(nq, n_L, n_L))
    mu3 = NamedSharding(mesh, P(None, None, ("x", "y")))
    tables = QirrTables(
        irr_idx_q=irr_idx, sym_idx_q=sym_idx, q_irr_frac=q_full,
        sym_perm=sym_perm, L_table=L_table, n_sym_spatial=2,
    )
    sym = SimpleNamespace(
        kvecs_asints=ints, q_irr_kgrid_int=ints, irr_idx_q=irr_idx,
        sym_mats_k=S_all, sym_matrices=S_sp, translations=tau,
    )
    lr = dict(
        Ft=device_put_process_local(Ft_pad, mu3),
        P=Pq, gvec=np.asarray(ch.gvec), v=np.asarray(ch.v),
        q_frac=q_full, n_z=n_z, sys_dim=2, tables=tables,
    )

    B._unfold_lr_channels.cache_clear()
    Ft1, Pf1, vf1, K1, q1 = B._unfold_lr_channels(
        lr, sym, coarse_grid=grid, n_rmu=logical, n_rmu_pad=carrier, mesh_xy=mesh,
    )
    ci1 = B._unfold_lr_channels.cache_info()
    assert ci1.misses == 1 and ci1.hits == 0

    # Second call with same tables & different Ft data must HIT the cached scan kernel!
    Ft_host2 = rng.normal(size=(nq, n_L, logical)) + 1j * rng.normal(size=(nq, n_L, logical))
    lr2 = dict(lr, Ft=device_put_process_local(np.pad(Ft_host2, ((0, 0), (0, 0), (0, carrier - logical))), mu3))
    Ft2, *_ = B._unfold_lr_channels(
        lr2, sym, coarse_grid=grid, n_rmu=logical, n_rmu_pad=carrier, mesh_xy=mesh,
    )
    ci2 = B._unfold_lr_channels.cache_info()
    assert ci2.misses == 1 and ci2.hits == 1

    # Reference parity against per-channel unfold_isdf_one_leg (including non-zero tau & TRS!)
    tp = tables.padded(carrier)
    col_sh = NamedSharding(mesh, P(None, "x"))
    ref_rows = [
        unfold_isdf_one_leg(
            device_put_process_local(Ft_pad[:, a], col_sh),
            source_gvec_components=np.asarray(ch.gvec, dtype=np.int32)[:, a],
            sym=sym, sym_idx=tp.sym_idx_q, sym_perm=tp.sym_perm,
            L_table=tp.L_table, q_irr_frac=tp.q_irr_frac,
            kgrid=grid, mesh_xy=mesh, component_action="scalar",
        )
        for a in range(n_L)
    ]
    ref_raw = np.stack([np.asarray(r) for r in ref_rows], axis=1)
    # Apply the same G_z channel sort that _unfold_lr_channels performs
    ref_sorted = np.empty_like(ref_raw)
    for iq in range(nq):
        Kp = q_full[iq] + np.asarray(ch.gvec)[iq]
        Kt = (S_all[sym_idx[iq]] @ Kp.T).T
        order = np.argsort(Kt[:, 2], kind="stable")
        ref_sorted[iq] = ref_raw[iq, order]
    np.testing.assert_allclose(np.asarray(Ft1), ref_sorted, rtol=0, atol=1e-13)
    assert Ft1.sharding.is_equivalent_to(mu3, 3)
    assert Ft2.shape == Ft1.shape


def test_bse_densify_w_caches_compiled_executable(monkeypatch):
    from bse import bse_densify as B
    from common.collectives import device_put_process_local

    mesh = _mesh2x2()
    spec = P("x", "y", None, None, None)
    sh = NamedSharding(mesh, spec)
    coarse = (2, 2, 1)
    rng = np.random.default_rng(3602)
    W1 = device_put_process_local(
        rng.normal(size=(4, 4, *coarse)) + 1j * rng.normal(size=(4, 4, *coarse)), sh,
    )
    W2 = device_put_process_local(
        rng.normal(size=(4, 4, *coarse)) + 1j * rng.normal(size=(4, 4, *coarse)), sh,
    )

    from ffi import fft as ffi_fft

    with ffi_fft.xla_reference():
        densifier = B.make_w_densifier(mesh, spec, coarse, output="R")
        B.densify_w.cache_clear()
        out1 = B.densify_w(W1, mesh_xy=mesh, densifier=densifier)
        ci1 = B.densify_w.cache_info()
        assert ci1.misses == 1 and ci1.hits == 0

        out2 = B.densify_w(W2, mesh_xy=mesh, densifier=densifier)
        ci2 = B.densify_w.cache_info()
        assert ci2.misses == 1 and ci2.hits == 1

        # Exact parity against direct densifier call
        np.testing.assert_allclose(np.asarray(out1), np.asarray(densifier(W1)), rtol=0, atol=1e-14)
        np.testing.assert_allclose(np.asarray(out2), np.asarray(densifier(W2)), rtol=0, atol=1e-14)


# ===========================================================================
# 3. vq_interp: padded GS_j exact parity & 0 extra compiles across varying nG
# ===========================================================================


def test_vq_interp_padded_gs_parity_and_zero_extra_compiles():
    from bse import vq_interp as V
    from common.collectives import device_put_process_local
    from common.wfn_transforms import accumulate_rchunk_to_gflat
    from gw.v_q_g_flat import _gflat_gram_program, coulomb_gram_gflat

    # Verify coarse bucketing (pow2 <= 64, 256-aligned > 64)
    assert V._bucket_refit_ng(19) == 32
    assert V._bucket_refit_ng(25) == 32
    assert V._bucket_refit_ng(32) == 32
    assert V._bucket_refit_ng(33) == 64
    assert V._bucket_refit_ng(1732) == 1792
    assert V._bucket_refit_ng(1768) == 1792

    mesh = _mesh2x2()
    nx, ny, nz = 8, 8, 8
    fft_grid = (nx, ny, nz)
    n_rtot = nx * ny * nz
    zx = {
        "nx": nx, "ny": ny, "nz": nz,
        "bvec": np.eye(3, dtype=np.float64),
        "zeta_cutoff": 3.2,
    }
    q_list = [
        np.array([0.0, 0.0, 0.0], dtype=np.float64),
        np.array([0.25, 0.125, 0.0], dtype=np.float64),
        np.array([0.375, 0.375, 0.25], dtype=np.float64),
    ]
    GS_list = [V._sphere_millers(zx, q) for q in q_list]
    ngs = [int(g.shape[1]) for g in GS_list]
    assert len(set(ngs)) >= 2, f"expected distinct nG across q_list, got {ngs}"

    ng_pad = V._bucket_refit_ng(max(ngs))
    plan_3d = V._refit_sphere_plan(zx)
    n_mu_padded = 8
    n_mu_logical = 6
    r_len = 128
    gflat_sh = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(3603)

    V._refit_gflat_accum_kernel.cache_clear()
    _gflat_gram_program.cache_clear()

    from runtime import tiles as _rt_tiles
    tile_bytes = int(_rt_tiles.TILE_BYTES)

    for iq, (qw, GS_j) in enumerate(zip(q_list, GS_list)):
        sph_raw = V.flat_idx(zx, GS_j)
        c_sph, valid = V._pad_refit_sphere_idx(sph_raw, ng_pad, plan_3d)
        c_sph_dev = device_put_process_local(c_sph, rep)
        valid_dev = device_put_process_local(valid, rep)
        qw_dev = device_put_process_local(qw, rep)

        gflat_pad = jnp.zeros((1, n_mu_padded, ng_pad), jnp.complex128, device=gflat_sh)
        gflat_ref = jnp.zeros((1, n_mu_padded, int(GS_j.shape[1])), jnp.complex128, device=gflat_sh)
        for r0 in range(0, n_rtot, r_len):
            slab = rng.normal(size=(1, n_mu_padded, r_len)) + 1j * rng.normal(size=(1, n_mu_padded, r_len))
            slab_dev = device_put_process_local(slab, gflat_sh)
            accum_fn = V._refit_gflat_accum_kernel(
                mesh, fft_grid, n_mu_padded, r_len, ng_pad, plan_3d, tile_bytes,
            )
            gflat_pad = accum_fn(
                slab_dev, gflat_pad, device_put_process_local(np.int32(r0), rep),
                c_sph_dev, valid_dev, qw_dev,
            )
            gflat_ref = accumulate_rchunk_to_gflat(
                rchunk=slab_dev, gflat_acc=gflat_ref, mesh=mesh,
                fft_grid=fft_grid, r0=r0, sphere_idx=sph_raw[None, :],
                qvec_frac=qw[None, :], norm="backward",
            )

        # Verify padded G-flat matches unpadded on valid columns and is exact 0 on padded columns
        got_np = np.asarray(gflat_pad)
        ref_np = np.asarray(gflat_ref)
        ng_j = int(GS_j.shape[1])
        np.testing.assert_allclose(got_np[:, :, :ng_j], ref_np, rtol=0, atol=1e-13)
        np.testing.assert_array_equal(got_np[:, :, ng_j:], 0.0)

        # Verify padded Coulomb Gram matches unpadded to < 1e-13
        v_j = rng.uniform(0.1, 2.0, size=(ng_j,))
        v_pad = V._pad_refit_v(v_j, ng_pad)
        V_pad = coulomb_gram_gflat(gflat_pad, v_pad, mesh_xy=mesh, n_mu_logical=n_mu_logical)
        V_ref = coulomb_gram_gflat(gflat_ref, v_j, mesh_xy=mesh, n_mu_logical=n_mu_logical)
        np.testing.assert_allclose(np.asarray(V_pad), np.asarray(V_ref), rtol=1e-13, atol=1e-13)

    # All 3 distinct-nG Q points (across 4 r-chunks each = 12 calls) shared ONE accum kernel!
    ci_acc = V._refit_gflat_accum_kernel.cache_info()
    assert ci_acc.misses == 1, f"expected 1 compiled accum kernel across varying nG, got {ci_acc}"
    assert ci_acc.hits == 3 * (n_rtot // r_len) - 1


# ===========================================================================
# 4. bse_sp_davidson: fused ritz reductions & packed H2D/D2H transfers parity
# ===========================================================================


@pytest.mark.parametrize("paired", [True, False])
def test_bse_sp_davidson_fused_ritz_and_extend_parity(paired):
    from common.collectives import device_put_process_local
    from solvers import bse_sp_davidson as spd

    mesh = _mesh2x2()
    rng = np.random.default_rng(3604 + int(paired))
    n = 16
    M = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    A = 0.5 * (M + M.conj().T) * 0.05 + np.diag(np.linspace(1.0, 4.0, n))
    B_raw = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    B = 0.03 * (B_raw + B_raw.T) if paired else 0.03 * B_raw
    A_low = A.conj() if paired else (A + np.diag(np.linspace(0.05, 0.2, n)))
    K_mat = np.block([[A, B], [B.conj().T, A_low]])
    H_mat = np.block([[A, B], [-B.conj().T, -A_low]])
    evals = np.sort(np.real(np.linalg.eigvals(H_mat)))
    ref_pos = evals[evals > 0][:3]

    sh = NamedSharding(mesh, P(None, "x", "y"))
    X0_np = np.zeros((4, 4, 4), dtype=np.complex128)
    for i in range(4):
        X0_np[i, i // 4, i % 4] = 1.0
    X0 = device_put_process_local(X0_np, sh)
    D = device_put_process_local(np.real(np.diag(A)).reshape(4, 4), NamedSharding(mesh, P("x", "y")))

    if paired:
        A_d = device_put_process_local(A, NamedSharding(mesh, P()))
        B_d = device_put_process_local(B, NamedSharding(mesh, P()))

        def apply_pair(data, X, s):
            Ad, Bd, _ = data
            Xf = X.reshape(X.shape[0], -1)
            out = Xf @ Ad.T + s[:, None] * (jnp.conj(Xf) @ Bd.T)
            return out.reshape(X.shape)

        pre = spd.sp_diagonal_precond(epsilon_shift=1e-3, olsen=False)
        om, X, Y, info = spd.sp_davidson(
            apply_pair, X0, data=(A_d, B_d, D),
            precondition=lambda d, RX, RY, w: pre(d[2], RX, RY, w),
            n_converge=3, tol=1e-9, max_iter=100, verbose=False, paired=True,
        )
    else:
        K_d = device_put_process_local(K_mat, NamedSharding(mesh, P()))
        D_low = device_put_process_local(np.real(np.diag(A_low)).reshape(4, 4), NamedSharding(mesh, P("x", "y")))

        def apply_K(data, Z):
            Kd, _, _ = data
            Zf = Z.reshape(Z.shape[0], -1)
            return (Zf @ Kd.T).reshape(Z.shape)

        pre = spd.sp_diagonal_precond(epsilon_shift=1e-3, olsen=False)
        om, X, Y, info = spd.sp_davidson(
            apply_K, X0, data=(K_d, D, D_low),
            precondition=lambda d, RX, RY, w: pre((d[1], d[2]), RX, RY, w),
            n_converge=3, tol=1e-9, max_iter=100, verbose=False, paired=False,
        )

    assert info["status_name"] == "CONVERGED", info
    np.testing.assert_allclose(np.real(om[:3]), ref_pos, rtol=0, atol=1e-8)
    assert info["sigma_err"] < 1e-8

    # Verify lax.complex avoids 1j*inf -> NaN cross-channel contamination
    rz = jnp.sum(jax.lax.complex(jnp.array([jnp.inf, 1.0]), jnp.array([2.0, 3.0])))
    assert np.isinf(float(rz.real)) and float(rz.imag) == 5.0


# ===========================================================================
# 5. jax_support: prefer in-memory __version__ over metadata / scandir
# ===========================================================================


def test_jax_support_prefers_in_memory_version_over_metadata_and_scandir(monkeypatch):
    from runtime import jax_support as js

    scandir_calls = [0]
    orig_scandir = os.scandir

    def _counting_scandir(*a, **kw):
        scandir_calls[0] += 1
        return orig_scandir(*a, **kw)

    resolve_calls: list[tuple[str, ...]] = []
    orig_resolve = js._resolve_gpu_package_versions

    def _counting_resolve(names):
        resolve_calls.append(tuple(names))
        return orig_resolve(names)

    monkeypatch.setattr(os, "scandir", _counting_scandir)
    monkeypatch.setattr(js, "_resolve_gpu_package_versions", _counting_resolve)
    monkeypatch.setattr(js, "_monkeypatched_metadata_version", lambda: None)

    fake_plugin = SimpleNamespace(__version__="0.12.0.1")
    fake_pjrt = SimpleNamespace(__version__="0.12.0.1+cuda13")
    monkeypatch.setitem(sys.modules, "jax_cuda13_plugin", fake_plugin)
    monkeypatch.setitem(sys.modules, "jax_cuda13_pjrt", fake_pjrt)

    # 1. Both loaded in sys.modules with matching __version__ -> 0 scandir & 0 metadata fallback calls
    assert js.check_gpu_packages("0.12.0.1", "xla_cuda", ("xla_cuda13",)) == []
    assert scandir_calls[0] == 0
    assert resolve_calls == []

    # 2. Mismatched in-memory __version__ still refuses with exact message!
    fake_plugin.__version__ = "0.12.0"
    problems = js.check_gpu_packages("0.12.0.1", "xla_cuda", ("xla_cuda13",))
    assert len(problems) == 1
    assert "jax-cuda13-plugin" in problems[0] and "0.12.0" in problems[0]
    assert scandir_calls[0] == 0
    assert resolve_calls == []

    # 3. Missing one module falls back ONLY for the missing package
    fake_plugin.__version__ = "0.12.0.1"
    monkeypatch.delitem(sys.modules, "jax_cuda13_pjrt", raising=False)
    monkeypatch.setattr(js, "_resolve_gpu_package_versions",
                        lambda names: (resolve_calls.append(tuple(names)) or {n: "0.12.0.1" for n in names}))
    assert js.check_gpu_packages("0.12.0.1", "xla_cuda", ("xla_cuda13",)) == []
    assert resolve_calls == [("jax-cuda13-pjrt",)]


# ===========================================================================
# 6. native_provider: skip redundant /proc/self/maps re-scan on repeat verify
# ===========================================================================


def test_native_provider_skips_redundant_maps_rescan_on_repeat_verify(tmp_path, monkeypatch):
    from lxkit import native_provider as npv

    fake_so = (tmp_path / "libcufft.so.11").resolve()
    fake_so.write_bytes(b"\x7fELFfake-cuda-payload")
    fake_rccl = (tmp_path / "librccl.so.1").resolve()
    fake_rccl.write_bytes(b"\x7fELFfake-rccl-payload")
    fake_leg = (tmp_path / "libfake_leg.so").resolve()
    fake_leg.write_bytes(b"\x7fELFfake-leg-payload")

    entry_priv = npv.ClosureEntry(
        soname="libcufft.so.11", path=fake_so,
        sha256=npv._sha256(fake_so, _persist=False),
        bytes=fake_so.stat().st_size, mtime_ns=fake_so.stat().st_mtime_ns,
        role="private", family=npv.library_family("libcufft.so.11"),
    )
    entry_attest = npv.ClosureEntry(
        soname="librccl.so.1", path=fake_rccl,
        sha256=npv._sha256(fake_rccl, _persist=False),
        bytes=fake_rccl.stat().st_size, mtime_ns=fake_rccl.stat().st_mtime_ns,
        role="attest", family=npv.library_family("librccl.so.1"),
    )
    record = npv.ClosureRecord(
        origin=fake_leg.with_suffix(".closure.json"),
        platform="ROCM", leg=fake_leg,
        leg_sha256=npv._sha256(fake_leg, _persist=False),
        entries=(entry_priv, entry_attest),
        digest="b" * 64,
    )

    maps_calls = [0]
    fake_maps = {fake_so: "libcufft.so.11", fake_leg: "libfake_leg.so"}

    def _counting_mapped_sonames():
        maps_calls[0] += 1
        return dict(fake_maps)

    fake_lib = SimpleNamespace()
    monkeypatch.setattr(npv, "_mapped_sonames", _counting_mapped_sonames)
    monkeypatch.setattr(npv, "_prefer_process_hdf5", lambda **_kw: True)
    monkeypatch.setattr(npv, "_discover_manifest", lambda _p: None)
    monkeypatch.setattr(npv, "read_checkout_closure", lambda *_a, **_kw: record)
    monkeypatch.setattr(npv, "check_record_files", lambda *_a, **_kw: None)
    monkeypatch.setattr(npv, "_preload_closure", lambda *_a, **_kw: None)
    monkeypatch.setattr(npv.ctypes, "CDLL", lambda *_a, **_kw: fake_lib)
    monkeypatch.setattr(npv, "assert_one_mapped_mpi_runtime", lambda *_a, **_kw: None)
    monkeypatch.setattr(npv, "check_abi", lambda *_a, **_kw: None)

    saved_enforced = dict(npv._ENFORCED)
    saved_plat = dict(npv._PLATFORM_LEG)
    saved_reverified = list(npv._REVERIFIED)
    saved_reverify_key = list(npv._REVERIFY_KEY)
    saved_dlopen = list(npv._DLOPEN_ORDER)
    saved_handles = dict(npv._PRIVATE_HANDLES)
    try:
        npv._ENFORCED.clear()
        npv._PLATFORM_LEG.clear()
        npv._REVERIFIED[:] = [False]
        npv._REVERIFY_KEY[:] = [None]
        npv._DLOPEN_ORDER.clear()
        npv._PRIVATE_HANDLES.clear()

        # Step 5e open_and_attest scans /proc/self/maps ONCE
        npv.open_and_attest(
            fake_leg, platform="ROCM", expected_abi=1,
            abi_symbols={"ROCM": "lrx_abi_version"}, build_hint="test",
        )
        assert maps_calls[0] == 1
        assert npv._ENFORCED[fake_leg].reverified is False
        assert npv._REVERIFIED[0] is False

        # Step 6 native_closure_identity (and repeat calls) skip redundant /proc/self/maps scan!
        id1 = npv.native_closure_identity("ROCM")
        id2 = npv.native_closure_identity()
        assert len(id1) == 64 and len(id2) == 64
        assert maps_calls[0] == 1, f"Step 6 must not re-scan /proc/self/maps, got {maps_calls[0]}"

        # force=True always runs full live verification
        _ = npv.native_closure_identity("ROCM", force=True)
        assert maps_calls[0] == 2

        # Step 7 reverify_closures() (default force=True) attests late-mapped librccl
        fake_maps[fake_rccl] = "librccl.so.1"
        verified = npv.reverify_closures()
        assert maps_calls[0] == 3
        assert npv.library_family("librccl.so.1") in verified
        assert npv._ENFORCED[fake_leg].reverified is True and npv._REVERIFIED[0] is True

        # Repeat reverify_closures(force=False) skips redundant scan!
        verified_cached = npv.reverify_closures(force=False)
        assert maps_calls[0] == 3
        assert verified_cached == verified

        # Explicit reverify_closures(force=True) still scans live maps
        _ = npv.reverify_closures(force=True)
        assert maps_calls[0] == 4
    finally:
        npv._ENFORCED.clear()
        npv._ENFORCED.update(saved_enforced)
        npv._PLATFORM_LEG.clear()
        npv._PLATFORM_LEG.update(saved_plat)
        npv._REVERIFIED[:] = saved_reverified
        npv._REVERIFY_KEY[:] = saved_reverify_key
        npv._DLOPEN_ORDER[:] = saved_dlopen
        npv._PRIVATE_HANDLES.clear()
        npv._PRIVATE_HANDLES.update(saved_handles)


# ===========================================================================
# 7. bse_jax & exciton_bands: RunSession HDF5 billing & lazy matplotlib
# ===========================================================================


def test_bse_jax_and_exciton_bands_runsession_and_lazy_matplotlib():
    # 1. bse_jax.main enters RunSession BEFORE _parse_args_timed (which opens WFN.h5 via spin_kernel)
    bse_src = (REPO / "src/bse/bse_jax.py").read_text(encoding="utf-8")
    bse_tree = ast.parse(bse_src)
    bse_main = next(n for n in bse_tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    # First statement is _cli_bootstrap (zero HDF5); second statement is `with RunSession(...)`
    assert isinstance(bse_main.body[1], ast.With), "bse_jax.main must open RunSession before deck/HDF5 parse"
    with_src = ast.unparse(bse_main.body[1])
    assert "RunSession" in with_src and "_parse_args_timed" in with_src

    # 2. exciton_bands.main enters _open_session BEFORE deck_settings (which opens WFN.h5 via spin_kernel)
    exb_src = (REPO / "src/bse/exciton_bands.py").read_text(encoding="utf-8")
    exb_tree = ast.parse(exb_src)
    exb_main = next(n for n in exb_tree.body if isinstance(n, ast.FunctionDef) and n.name == "main")
    pre_with_stmts = []
    for stmt in exb_main.body:
        if isinstance(stmt, ast.With):
            break
        pre_with_stmts.append(ast.unparse(stmt))
    joined_pre = "\n".join(pre_with_stmts)
    assert "deck_settings" not in joined_pre, f"deck_settings must run inside RunSession, found before with: {joined_pre}"
    assert "spin_kernel" not in joined_pre

    # 3. Verify zero top-level matplotlib imports in exciton_bands.py
    for stmt in exb_tree.body:
        if isinstance(stmt, ast.Import):
            assert all(a.name.split(".")[0] != "matplotlib" for a in stmt.names)
        elif isinstance(stmt, ast.ImportFrom):
            assert (stmt.module or "").split(".")[0] != "matplotlib"
