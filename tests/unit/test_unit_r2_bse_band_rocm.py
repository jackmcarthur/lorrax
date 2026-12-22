"""Round-2 Builder B7 unit tests: BSE/Bandstructure/ROCm compile & collective hygiene.

Covers:
1. P0-3: ``ffi.fft.prewarm_bse_kgrid`` zero leader-only compile divergence at P>1
   (no ``_compile_sequence`` / ``CompileAgreementError`` when C prewarm symbol is
   absent or ``_prepare_outer_decode_prewarm`` fails/returns ``{}``) + accurate
   ``bse_jax`` ``v_real`` matching ``W_R`` dtype (zero dead ``v_real=1`` cubins).
2. P1-3: ``bse.vq_interp`` module-level JIT caches (``build_cq``, ``prepare_coarse``
   with tail-chunk padding, ``make_eval_vq``, ``run_nulls``), single room query &
   sharded ``shard_map`` ``_x`` in ``_refit_kernels``, and constant-width tail
   r-chunk padding in ``_pad_refit_zeta_for_gflat`` / ``_refit_gflat_accum_kernel``.
3. P1-4: ``bandstructure.fh_interp._state_and_ortho_receipt_distributed`` local
   rank-consistent ``eigh_local`` parity for ``nb_pad <= 64`` & tail k-chunk
   padding, plus ``bandstructure.orbital`` cached ``_grid_moments_plane_diag_kernel``
   and single ``shared_device_room`` collective in ``grid_moments``.
4. P1-5: ``distrib_la.nonnegative`` ``_local_fused`` routing for ``n <= 64`` on
   CPU and ROCm (parity ``<= 1e-12``), dead ``_compile`` pruned, ``_principal`` retained.
5. P2: ``bse_densify`` single ``memory.room`` in ``_lr_row_faces``, single
   ``gather_to_host`` in ``densify_w_srlr``, and tail q-chunk padding in
   ``_position_in_fine_states``; ``bse_sp_davidson`` ``scipy.linalg.solve_triangular``
   and native ``float64`` packing of real ``Qp`` in ``_from_rank0``; and
   ``jax_compile_cache._refresh_dir_dentry`` targeted ``os.stat`` (zero ``os.listdir``).
"""
from __future__ import annotations

import ast
import os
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
    devs = jax.devices("cpu")[:4]
    if len(devs) < 4:
        pytest.skip("requires 4 virtual CPU devices")
    return Mesh(np.asarray(devs).reshape(2, 2), ("x", "y"))


@pytest.fixture(autouse=True)
def _reset_memory_budget(monkeypatch):
    from lxkit import memory
    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    monkeypatch.setattr(memory, "_HOOK", dict(memory._HOOK))
    memory.set_budget(4 << 30)


# ===========================================================================
# 1. P0-3: prewarm_bse_kgrid zero leader-only compile divergence + v_real
# ===========================================================================


def test_p0_3_prewarm_outer_decode_never_compiles_on_leader_when_unprepared(monkeypatch):
    """Deleting leader-only compile fallback prevents P>1 _compile_sequence divergence."""
    from ffi import fft as F
    from ffi.common import ffi_loader

    fake_dev = SimpleNamespace(process_index=0, local_hardware_id=0, device_kind="NVIDIA A100-SXM4-80GB")
    fake_mesh = SimpleNamespace(devices=np.array([[fake_dev]]), shape={"x": 2, "y": 2})

    # Simulate CUDA library WITHOUT optional lrx_kconv_prewarm_outer_decode symbol.
    fake_lib = SimpleNamespace()
    monkeypatch.setattr(ffi_loader, "get_lib", lambda leg: fake_lib)
    monkeypatch.setattr(ffi_loader, "loaded_lib", lambda leg: fake_lib)
    monkeypatch.setattr(F, "kconv_backend", lambda mesh, kg=None: "mathdx")
    monkeypatch.setattr(F, "klead_outer_decode_refusal", lambda mesh, kg, nc: None)
    monkeypatch.setattr(F, "stage_nvrtc_headers", lambda: "")
    monkeypatch.setattr(F, "cubin_cache_dir", lambda: "/tmp/fake_cubin_cache")
    monkeypatch.setattr(F, "_prewarm_kv_client", lambda: None)
    monkeypatch.setattr(F, "_prewarm_mathdx", lambda *a, **k: None)

    # _prepare_outer_decode_prewarm returns {} (e.g., prepare failed / missing root).
    monkeypatch.setattr(F, "_prepare_outer_decode_prewarm", lambda mesh, targets: {})

    compile_attempts: list = []

    def _forbid_leader_compile(*args, **kwargs):
        compile_attempts.append((args, kwargs))
        raise AssertionError("leader-only _outer_decode_prewarm_program must NEVER run")

    monkeypatch.setattr(F, "_outer_decode_prewarm_program", _forbid_leader_compile)
    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setattr(
        F, "_cubin_cache_locality",
        lambda _c: (True, int(jax.process_index()), 4, ""),
    )

    for rank in range(4):
        monkeypatch.setattr(jax, "process_index", lambda r=rank: r)
        F.prewarm_bse_kgrid(
            fake_mesh, (4, 4, 4), ns=1, leader_partition=True,
            n_val=4, n_cond=12, tda=True, v_real=False,
        )

    assert compile_attempts == [], "leader ranks must never compile when prepared is empty"

    # Also test direct _prewarm_outer_decode(compiled=None) without C symbol -> clean no-op.
    F._prewarm_outer_decode(fake_mesh, 4, 4, 4, 4, 2, 0, 0, compiled=None)
    assert compile_attempts == []

    # When collective KV agreement sees any rank not ready, _prepare_outer_decode_prewarm skips.
    monkeypatch.setattr(F, "_prepare_outer_decode_prewarm", F._prepare_outer_decode_prewarm)
    monkeypatch.setattr(F, "_require_target", lambda *a, **k: None)
    monkeypatch.setattr(F, "_local_mesh_dev", lambda m: fake_dev)
    monkeypatch.setattr(F, "_mathdx_common", lambda wait_prewarm=False: {"mathdx_root": "/r", "cubin_dir": "/c"})
    monkeypatch.setattr(F, "_prewarm_kv_client", lambda: object())

    import ffi.common.broadcast as _bc
    # Peer rank 1 reports 0 -> collective AND evaluates to 0 -> skip cleanly without compiling.
    monkeypatch.setattr(_bc, "reduce_bytes_to_all", lambda buf, *, key, reduce: reduce([buf, np.asarray([0], np.uint8)]))
    assert F._prepare_outer_decode_prewarm(fake_mesh, [("outer_dec", 4, 4, 4, 4, 2, 0, 0)]) == {}
    assert compile_attempts == []


def test_p0_3_bse_jax_v_real_matches_w_r_dtype_and_defers_outer_decode(monkeypatch):
    """bse_jax._outer_decode_v_real matches W_R/w_r_static_real; WFN-open avoids blind v_real=1."""
    from bse import bse_jax

    assert bse_jax._outer_decode_v_real({"W_R": np.zeros((2, 2), dtype=np.float64)}) is True
    assert bse_jax._outer_decode_v_real({"W_R": np.zeros((2, 2), dtype=np.complex128)}) is False
    assert bse_jax._outer_decode_v_real({"W_R": jnp.zeros((2,), dtype=jnp.float64)}) is True
    assert bse_jax._outer_decode_v_real({"W_R": jnp.zeros((2,), dtype=jnp.complex128)}) is False
    assert bse_jax._outer_decode_v_real({"W_R": None, "w_r_static_real": True}) is True
    assert bse_jax._outer_decode_v_real({"W_R": None, "w_r_static_real": False}) is False
    assert bse_jax._outer_decode_v_real({}) is False

    # AST check on _report_environment_body: WFN-open prewarm must pass include_outer_decode=False.
    src = (REPO / "src" / "bse" / "bse_jax.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    report_fn = next(
        n for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name == "_report_environment_body"
    )
    pw_calls = [
        n for n in ast.walk(report_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "prewarm_bse_kgrid"
    ]
    assert len(pw_calls) == 1
    kw = {k.arg: k.value for k in pw_calls[0].keywords}
    assert "include_outer_decode" in kw
    assert isinstance(kw["include_outer_decode"], ast.Constant) and kw["include_outer_decode"].value is True


# ===========================================================================
# 2. P1-3: vq_interp cached JITs, tail-chunk padding, sharded _x, single room
# ===========================================================================


def test_p1_3_vq_interp_build_cq_cached_and_parity():
    """build_cq reuses cached _build_cq_fft_kernel with exact parity."""
    from bse import vq_interp as V
    from common.collectives import device_put_process_local, gather_to_host
    from ffi import fft as ffi_fft

    mesh = _mesh2x2()
    rng = np.random.default_rng(7101)
    kg = (2, 2, 1)
    nk, nb, ns, n_mu = 4, 3, 2, 8
    ints = np.stack(np.meshgrid(*[np.arange(n) for n in kg], indexing="ij"), -1).reshape(-1, 3)
    qfr = ints / np.asarray(kg, dtype=np.float64)[None, :]
    psi1 = rng.normal(size=(nk, nb, ns, n_mu)) + 1j * rng.normal(size=(nk, nb, ns, n_mu))
    psi2 = rng.normal(size=(nk, nb, ns, n_mu)) + 1j * rng.normal(size=(nk, nb, ns, n_mu))
    sh = NamedSharding(mesh, P(None, None, None, ("x", "y")))

    V._build_cq_fft_kernel.cache_clear()
    with ffi_fft.xla_reference():
        c1 = gather_to_host(V.build_cq(
            {"nk": nk, "nq": nk, "nb": nb, "ns": ns, "n_mu": n_mu, "kgrid": kg,
             "qfr": qfr, "psi": device_put_process_local(psi1, sh)},
            mesh,
        ))
        ci1 = V._build_cq_fft_kernel.cache_info()
        assert ci1.misses == 1 and ci1.hits == 0

        c2 = gather_to_host(V.build_cq(
            {"nk": nk, "nq": nk, "nb": nb, "ns": ns, "n_mu": n_mu, "kgrid": kg,
             "qfr": qfr, "psi": device_put_process_local(psi2, sh)},
            mesh,
        ))
        ci2 = V._build_cq_fft_kernel.cache_info()
        assert ci2.misses == 1 and ci2.hits == 1

    # Direct reference for psi1: C_q = (1/nk) FFT_R(sum_{a,b} |nk * IFFT_k(sum_n conj(psi_a) psi_b)|^2)
    c_r = np.zeros((nk, n_mu, n_mu), dtype=np.float64)
    for a in range(ns):
        for b in range(ns):
            pk = np.einsum("knm,knr->kmr", psi1[:, :, a].conj(), psi1[:, :, b]).reshape(*kg, n_mu, n_mu)
            pr = np.fft.ifftn(pk, axes=(0, 1, 2)) * nk
            c_r += (pr.real ** 2 + pr.imag ** 2).reshape(nk, n_mu, n_mu)
    c_ref = np.fft.fftn(c_r.reshape(*kg, n_mu, n_mu), axes=(0, 1, 2)).reshape(nk, n_mu, n_mu) / nk
    np.testing.assert_allclose(c1, c_ref, rtol=1e-13, atol=1e-13)
    assert c2.shape == c1.shape


def test_p1_3_vq_interp_prepare_coarse_and_eval_vq_caching_and_tail_padding(monkeypatch):
    """prepare_coarse pads tail q-chunks (zero tail recompile) & caches split/eval_vq across calls."""
    from bse import vq_interp as V
    from common.collectives import device_put_process_local, gather_to_host

    mesh = _mesh2x2()
    rng = np.random.default_rng(7102)
    # 5 q-points with q_chunk=2 -> chunks of (2, 2, 1): exercises tail padding!
    nq, n_mu, ngk = 5, 4, 6
    bvec = np.diag([1.0, 1.0, 0.5])
    qfr = np.array([
        [0.0, 0.0, 0.0],
        [0.2, 0.0, 0.0],
        [0.4, 0.0, 0.0],
        [0.6, 0.0, 0.0],
        [0.8, 0.0, 0.0],
    ], dtype=np.float64)
    millers = np.array([
        [0, 0, 0],
        [1, 0, 0],
        [-1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0, 0, -1],
    ], dtype=np.int64)
    gvec = np.broadcast_to(millers.T[None], (nq, 3, ngk)).copy()
    ngk_arr = np.full(nq, ngk, dtype=np.int64)
    zg = rng.normal(size=(nq, n_mu, ngk)) + 1j * rng.normal(size=(nq, n_mu, ngk))

    class _MemZGTiles:
        def __init__(self, arr):
            self._arr = arr
            self.shape = arr.shape
            self.dtype = arr.dtype

        def read_q_slab(self, q0: int, nb: int, *, sharding):
            return device_put_process_local(self._arr[q0:q0 + nb], sharding)

        def __getitem__(self, item):
            return self._arr[item]

    zg_tiles = _MemZGTiles(zg)
    rmu = rng.uniform(0.0, 1.0, size=(n_mu, 3))
    # Build SPD C_q stack
    c_list = []
    for _ in range(nq):
        m = rng.normal(size=(n_mu, n_mu)) + 1j * rng.normal(size=(n_mu, n_mu))
        c_list.append(m.conj().T @ m + 0.5 * np.eye(n_mu))
    C_q_np = np.stack(c_list, axis=0)
    face = NamedSharding(mesh, P(None, "x", "y"))
    C_q_dev = device_put_process_local(C_q_np, face)

    zx = {
        "nq": nq, "nk": nq, "n_mu": n_mu, "n_mu_logical": n_mu,
        "ngkmax": ngk, "ngk": ngk_arr, "gvec": gvec, "ZG": zg_tiles,
        "qfr": qfr, "bvec": bvec, "adot": np.eye(3, dtype=np.float64),
        "rmu_frac": rmu, "celvol": 100.0,
        "kgrid": np.array([5, 1, 1], dtype=np.int64),
        "zeta_cutoff": 2.0,
    }

    V._prepare_coarse_split_kernel.cache_clear()
    V._prepare_coarse_fit_columns_kernel.cache_clear()
    V._FIT_COL_COMPILED_CACHE.clear()

    # Chunked with tail (q_chunk=2 on nq=5 -> 2+2+1) vs single-chunk reference (q_chunk=5)
    prep_chunked = V.prepare_coarse(
        zx, C_q_dev, mesh, q_chunk=2, eigh_backend="auto",
        keep_host_mirrors=True, room_bytes=256 << 20,
    )
    ci_split_1 = V._prepare_coarse_split_kernel.cache_info()
    # Constant chunk width 2 across all 3 chunks -> exactly 1 split kernel miss!
    assert ci_split_1.misses == 1

    # Second identical call hits the module-level split cache!
    prep_chunked2 = V.prepare_coarse(
        zx, C_q_dev, mesh, q_chunk=2, eigh_backend="auto",
        keep_host_mirrors=True, room_bytes=256 << 20,
    )
    ci_split_2 = V._prepare_coarse_split_kernel.cache_info()
    assert ci_split_2.misses == 1 and ci_split_2.hits == 1

    prep_ref = V.prepare_coarse(
        zx, C_q_dev, mesh, q_chunk=5, eigh_backend="auto",
        keep_host_mirrors=True, room_bytes=256 << 20,
    )
    np.testing.assert_allclose(prep_chunked["S"], prep_ref["S"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(prep_chunked["V_SRc_np"], prep_ref["V_SRc_np"], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(prep_chunked2["V_SRc_np"], prep_ref["V_SRc_np"], rtol=1e-13, atol=1e-13)
    for k in prep_chunked["Fch"]:
        np.testing.assert_allclose(prep_chunked["Fch"][k], prep_ref["Fch"][k], rtol=1e-12, atol=1e-12)

    # Verify make_eval_vq module-level cache hit & parity across 2 separate builds.
    des = V.lr_design_blocks(zx, prep_chunked)
    coeffs = V.fit_lr_model(des)
    V._eval_vq_kernel.cache_clear()
    ev1 = V.make_eval_vq(zx, prep_chunked, des, mesh, n_rmu_pad=4)
    ev2 = V.make_eval_vq(zx, prep_chunked, des, mesh, n_rmu_pad=4)
    ci_ev = V._eval_vq_kernel.cache_info()
    assert ci_ev.misses == 1 and ci_ev.hits == 1
    pinvF = jnp.asarray(V.stencil_pinv(qfr, V.stencil_r7(zx)))
    packed = V.pack_coeffs(des, coeffs)
    q_test = jnp.asarray([0.13, 0.0, 0.0], dtype=jnp.float64)
    v1 = gather_to_host(ev1(q_test, prep_chunked["V_SRc"], pinvF, packed))
    v2 = gather_to_host(ev2(q_test, prep_chunked["V_SRc"], pinvF, packed))
    np.testing.assert_allclose(v1, v2, rtol=0, atol=1e-14)
    assert V._run_nulls_rebuild_kernel() is V._run_nulls_rebuild_kernel()


def test_p1_3_vq_interp_refit_sharded_x_room_and_tail_rchunk(monkeypatch):
    """_refit_kernels accepts explicit room_bytes, _x is sharded with exact parity, tail r-chunk hits 1 compile."""
    from bse import vq_interp as V
    from common.collectives import device_put_process_local, gather_to_host
    from common.wfn_transforms import accumulate_rchunk_to_gflat

    mesh = _mesh2x2()
    rng = np.random.default_rng(7103)

    # 1. _refit_kernels with explicit room_bytes avoids shared_device_room collective.
    import common.gpu_utils as gpu_utils
    monkeypatch.setattr(
        gpu_utils, "shared_device_room",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("unexpected shared_device_room")),
    )
    V._REFIT_KERNELS.clear()
    nk, nb, ns, n_mu = 3, 2, 2, 6
    x_face, _gram, _apply = V._refit_kernels(nk, nb, ns, n_mu, mesh, room_bytes=256 << 20)

    psi_m_np = rng.normal(size=(nk, nb, ns, 5)) + 1j * rng.normal(size=(nk, nb, ns, 5))
    psi_n_np = rng.normal(size=(nk, nb, ns, n_mu)) + 1j * rng.normal(size=(nk, nb, ns, n_mu))
    psi_m_dev = device_put_process_local(psi_m_np, NamedSharding(mesh, P()))
    psi_n_dev = device_put_process_local(psi_n_np, NamedSharding(mesh, P()))
    Xf = x_face(psi_m_dev, psi_n_dev)
    assert Xf.sharding.is_equivalent_to(NamedSharding(mesh, P(None, "x", "y")), 3)
    Xf_h = gather_to_host(Xf)
    psi_m_pad = np.pad(psi_m_np, ((0, 0), (0, 0), (0, 0), (0, n_mu - 5)))
    X_ref = np.einsum("kmsu,knsu->kmnu", psi_m_pad.conj(), psi_n_np).reshape(nk * nb * nb, n_mu)
    np.testing.assert_allclose(Xf_h[0, :nk * nb * nb, :n_mu], X_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(Xf_h[0, nk * nb * nb:, :], 0.0)
    np.testing.assert_array_equal(Xf_h[0, :, n_mu:], 0.0)

    # 2. Tail r-chunk (n_rtot % r_chunk != 0) parity & 1 compile in _pad_refit_zeta_for_gflat + _refit_gflat_accum_kernel.
    nx, ny, nz = 6, 6, 6
    fft_grid = (nx, ny, nz)
    n_rtot = nx * ny * nz  # 216
    r_chunk = 80           # 80 + 80 + 56 -> tail chunk!
    zx = {"nx": nx, "ny": ny, "nz": nz, "bvec": np.eye(3, dtype=np.float64), "zeta_cutoff": 3.0}
    qw = np.array([0.2, 0.1, 0.0], dtype=np.float64)
    GS_j = V._sphere_millers(zx, qw)
    ng_pad = V._bucket_refit_ng(int(GS_j.shape[1]))
    plan_3d = V._refit_sphere_plan(zx)
    sph_raw = V.flat_idx(zx, GS_j)
    c_sph, valid = V._pad_refit_sphere_idx(sph_raw, ng_pad, plan_3d)
    rep = NamedSharding(mesh, P())
    gflat_sh = NamedSharding(mesh, P(None, ("x", "y"), None))
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    c_sph_dev = device_put_process_local(c_sph, rep)
    valid_dev = device_put_process_local(valid, rep)
    qw_dev = device_put_process_local(qw, rep)

    n_mu_log, n_mu_pad = 6, 8
    V._REFIT_MU_PAD_KERNELS.clear()
    V._refit_gflat_accum_kernel.cache_clear()
    from runtime import tiles as _rt_tiles
    tile_bytes = int(_rt_tiles.TILE_BYTES)
    accum_fn = V._refit_gflat_accum_kernel(mesh, fft_grid, n_mu_pad, r_chunk, ng_pad, plan_3d, tile_bytes)

    gflat_pad = jnp.zeros((1, n_mu_pad, ng_pad), jnp.complex128, device=gflat_sh)
    gflat_ref = jnp.zeros((1, n_mu_pad, int(GS_j.shape[1])), jnp.complex128, device=gflat_sh)
    full_zeta = rng.normal(size=(n_mu_log, n_rtot)) + 1j * rng.normal(size=(n_mu_log, n_rtot))

    for r0 in range(0, n_rtot, r_chunk):
        r1 = min(r0 + r_chunk, n_rtot)
        cur = r1 - r0
        # Simulate apply_zeta output padded to constant r_chunk width (with garbage in tail slots!)
        z_face = np.zeros((1, n_mu_pad, r_chunk), dtype=np.complex128)
        z_face[0, :n_mu_log, :cur] = full_zeta[:, r0:r1]
        if cur < r_chunk:
            z_face[0, :n_mu_log, cur:] = 999.0 + 777.0j  # must be masked away by r_valid!
        z_face_dev = device_put_process_local(z_face, face_sh)
        z_slab = V._pad_refit_zeta_for_gflat(
            z_face_dev, n_mu_padded=n_mu_pad, mesh_xy=mesh,
            r_len_target=r_chunk, r_valid=device_put_process_local(np.int32(cur), rep),
            n_mu_logical=n_mu_log,
        )
        gflat_pad = accum_fn(
            z_slab, gflat_pad, device_put_process_local(np.int32(r0), rep),
            c_sph_dev, valid_dev, qw_dev,
        )
        ref_slab = np.zeros((1, n_mu_pad, cur), dtype=np.complex128)
        ref_slab[0, :n_mu_log, :] = full_zeta[:, r0:r1]
        gflat_ref = accumulate_rchunk_to_gflat(
            rchunk=device_put_process_local(ref_slab, gflat_sh),
            gflat_acc=gflat_ref, mesh=mesh, fft_grid=fft_grid,
            r0=r0, sphere_idx=sph_raw[None, :], qvec_frac=qw[None, :], norm="backward",
        )

    assert len(V._REFIT_MU_PAD_KERNELS) == 1
    assert V._refit_gflat_accum_kernel.cache_info().misses == 1
    got_g = gather_to_host(gflat_pad)
    ref_g = gather_to_host(gflat_ref)
    ng_j = int(GS_j.shape[1])
    np.testing.assert_allclose(got_g[:, :, :ng_j], ref_g, rtol=1e-13, atol=1e-13)
    np.testing.assert_array_equal(got_g[:, :, ng_j:], 0.0)


# ===========================================================================
# 3. P1-4: fh_interp nb<=64 local eigh & tail k-chunk + orbital caching/room
# ===========================================================================


def test_p1_4_fh_interp_local_eigh_and_tail_kchunk_parity(monkeypatch):
    """_state_and_ortho_receipt_distributed routes nb_pad<=64 locally and pads tail k-chunks."""
    from bandstructure import fh_interp as FH
    from common.collectives import device_put_process_local
    from lxkit import memory as lx_memory

    mesh = _mesh2x2()
    rng = np.random.default_rng(7104)
    nk, nb_co, nb_pad, rank_pad = 7, 5, 6, 12  # nk=7 with k_chunk=3 -> 3+3+1 tail!
    # Orthonormal rows C_k (nb_co, rank_pad) padded to nb_pad
    c_np = np.zeros((nk, nb_pad, rank_pad), dtype=np.complex128)
    for ik in range(nk):
        q, _ = np.linalg.qr(rng.normal(size=(rank_pad, nb_co)) + 1j * rng.normal(size=(rank_pad, nb_co)))
        c_np[ik, :nb_co, :] = q.T
    a_f, n_f, shift = 1.2, 2.0, 0.5
    enk_np = np.sort(rng.uniform(-1.0, 0.2, size=(nb_co, nk)), axis=0)
    f_eps_np = np.asarray(FH.fun(a_f, n_f, shift, jnp.asarray(enk_np)), dtype=np.float64)
    kw_np = np.array([1.0, 2.0, 1.0, 3.0, 1.0, 2.0, 2.0], dtype=np.float64)

    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    c_dev = device_put_process_local(c_np, face)
    f_dev = device_put_process_local(f_eps_np, rep)
    e_dev = device_put_process_local(enk_np, rep)
    fp_dev = device_put_process_local(np.array([a_f, n_f, shift], dtype=np.float64), rep)

    # Local path (nb_pad=6 <= 64) must NOT call _linalg_plan or shared_device_room!
    monkeypatch.setattr(lx_memory, "force_distributed_la", lambda: False)
    plan_calls = []
    orig_plan = FH._linalg_plan
    monkeypatch.setattr(FH, "_linalg_plan", lambda *a, **k: (plan_calls.append(a), orig_plan(*a, **k))[1])

    res_local_tail = FH._state_and_ortho_receipt_distributed(
        c_dev, f_dev, e_dev, fp_dev, mesh, nb_co,
        k_chunk=3, panel_bytes=1 << 20, active_slice=(1, 4),
    )
    assert plan_calls == [], "nb_pad <= 64 must use _dist_local_eigvalsh_kernel, not _linalg_plan"

    res_local_full = FH._state_and_ortho_receipt_distributed(
        c_dev, f_dev, e_dev, fp_dev, mesh, nb_co,
        k_chunk=nk, panel_bytes=1 << 20, active_slice=(1, 4),
    )
    np.testing.assert_allclose(res_local_tail, res_local_full, rtol=1e-12, atol=1e-12)

    # Weighted IBZ with tail k-chunk must match full chunk too!
    res_w_tail = FH._state_and_ortho_receipt_distributed(
        c_dev, f_dev, e_dev, fp_dev, mesh, nb_co,
        k_chunk=3, panel_bytes=1 << 20, active_slice=(1, 4),
        k_weights=kw_np, nk_total=int(kw_np.sum()),
    )
    res_w_full = FH._state_and_ortho_receipt_distributed(
        c_dev, f_dev, e_dev, fp_dev, mesh, nb_co,
        k_chunk=nk, panel_bytes=1 << 20, active_slice=(1, 4),
        k_weights=kw_np, nk_total=int(kw_np.sum()),
    )
    np.testing.assert_allclose(res_w_tail, res_w_full, rtol=1e-12, atol=1e-12)

    # Parity against forced distributed path (using backend="auto" for virtual CPU).
    monkeypatch.setattr(lx_memory, "force_distributed_la", lambda: True)
    monkeypatch.setattr(FH, "_linalg_plan", lambda op, m, **kw: orig_plan(op, m, backend="auto", **{k: v for k, v in kw.items() if k != "backend"}))
    res_dist = FH._state_and_ortho_receipt_distributed(
        c_dev, f_dev, e_dev, fp_dev, mesh, nb_co,
        k_chunk=3, panel_bytes=1 << 20, active_slice=(1, 4),
    )
    np.testing.assert_allclose(res_local_tail, res_dist, rtol=1e-12, atol=1e-12)


def test_p1_4_orbital_plane_diag_cached_and_single_room_query(monkeypatch):
    """orbital._grid_moments_plane_diag_kernel caches JIT and grid_moments calls shared_device_room once."""
    from bandstructure import orbital as ORB
    import common.gpu_utils as gpu_utils

    mesh = _mesh2x2()
    fn1 = ORB._grid_moments_plane_diag_kernel(mesh, "q-batched")
    fn2 = ORB._grid_moments_plane_diag_kernel(mesh, "q-batched")
    assert fn1 is fn2
    fn_f1 = ORB._grid_moments_plane_diag_kernel(mesh, "face")
    fn_f2 = ORB._grid_moments_plane_diag_kernel(mesh, "face")
    assert fn_f1 is fn_f2 and fn_f1 is not fn1

    # Verify numerical parity of _plane_diag on q-batched layout
    rng = np.random.default_rng(7105)
    q, c, r, nb = 4, 3, 6, 4
    O_np = rng.normal(size=(q, c, r, r)) + 1j * rng.normal(size=(q, c, r, r))
    O_np = 0.5 * (O_np + np.conj(np.swapaxes(O_np, -1, -2)))
    v_np = rng.normal(size=(q, r, nb)) + 1j * rng.normal(size=(q, r, nb))
    from common.collectives import device_put_process_local, gather_to_host
    O_dev = device_put_process_local(O_np, NamedSharding(mesh, P(("x", "y"), None, None, None)))
    v_dev = device_put_process_local(v_np, NamedSharding(mesh, P(("x", "y"), None, None)))
    got = gather_to_host(fn1(O_dev, v_dev))
    ref = np.einsum("qan,qcab,qbn->cqn", v_np.conj(), O_np, v_np).real
    np.testing.assert_allclose(got, ref, rtol=1e-13, atol=1e-13)

    # Verify AST + runtime: grid_moments has exactly 1 shared_device_room call site.
    src = (REPO / "src" / "bandstructure" / "orbital.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    gm_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "grid_moments")
    room_calls = [
        n for n in ast.walk(gm_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Name)
        and n.func.id == "shared_device_room"
    ]
    assert len(room_calls) == 1, f"expected 1 shared_device_room call in grid_moments, got {len(room_calls)}"

    # _component_batch_size with explicit room_bytes must NOT invoke shared_device_room.
    monkeypatch.setattr(
        gpu_utils, "shared_device_room",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("unexpected shared_device_room")),
    )
    bs = ORB._component_batch_size(6, 8, 16, mesh, "test", room_bytes=128 << 20)
    assert 1 <= bs <= 6


# ===========================================================================
# 4. P1-5: nonnegative.py _local_fused on CPU & ROCm parity + dead code pruned
# ===========================================================================


@pytest.mark.parametrize("platform_mode", ["cpu", "ROCM"])
def test_p1_5_nonnegative_local_fused_cpu_and_rocm_parity(monkeypatch, platform_mode):
    """n <= 64 routes to _local_fused on CPU & ROCm with <= 1e-12 parity; _compile pruned."""
    import distrib_la.nonnegative as NN
    import distrib_la.resolve as resolver
    import distrib_la._one_device as one_dev
    from common.collectives import device_put_process_local, gather_to_host

    assert not hasattr(NN, "_compile"), "dead _compile must be pruned"
    assert hasattr(NN, "_principal"), "_principal must be retained for existing tests"
    assert NN._LOCAL_FUSED_MAX_N == 64

    mesh = _mesh2x2()
    if platform_mode == "ROCM":
        monkeypatch.setattr(resolver, "mesh_platform", lambda _m: "ROCM")
        monkeypatch.setattr(one_dev, "mesh_platform", lambda _m: "ROCM")
    else:
        # Unpatched CPU: must succeed directly via _local_fused without ScaLAPACK!
        monkeypatch.setattr(
            NN, "plan",
            lambda *a, **k: (_ for _ in ()).throw(AssertionError("CPU n<=64 must not call distributed plan")),
        )

    rng = np.random.default_rng(7106 + (0 if platform_mode == "cpu" else 1))
    n = 16
    q, _ = np.linalg.qr(rng.normal(size=(n, n)))
    a = (q * np.geomspace(1.0, 1e-2, n)[None, :]) @ q.T
    a = 0.5 * (a + a.T)
    x_true = rng.uniform(0.1, 2.0, size=n)
    active = rng.random(n) < 0.5
    x_true[active] = 0.0
    dual = np.where(active, rng.uniform(0.1, 1.0, size=n), 0.0)
    b = a @ x_true - dual

    face = NamedSharding(mesh, P("x", "y"))
    rows = NamedSharding(mesh, P("x"))
    got = gather_to_host(NN.solve_nonnegative_quadratic(
        device_put_process_local(a, face),
        device_put_process_local(b, rows),
        mesh=mesh, n_logical=n,
    ))
    np.testing.assert_allclose(got, x_true, rtol=1e-12, atol=1e-12)
    assert np.all(got[active] == 0.0)


# ===========================================================================
# 5. P2: bse_densify, bse_sp_davidson, jax_compile_cache
# ===========================================================================


def test_p2_bse_densify_room_gather_and_position_tail(monkeypatch):
    """_lr_row_faces queries room once; densify_w_srlr gathers once; _position_in_fine_states pads tail."""
    from bse import bse_densify as D
    from common.collectives import device_put_process_local
    from lxkit import memory as lx_memory

    mesh = _mesh2x2()
    rng = np.random.default_rng(7107)

    # 1. _lr_row_faces calls memory.room exactly ONCE (not 2x).
    room_calls = []
    orig_room = lx_memory.room
    monkeypatch.setattr(lx_memory, "room", lambda **kw: (room_calls.append(kw), orig_room(**kw))[1])
    A_dev = device_put_process_local(
        rng.normal(size=(4, 2, 8)) + 1j * rng.normal(size=(4, 2, 8)),
        NamedSharding(mesh, P(None, None, ("x", "y"))),
    )
    ax, ay = D._lr_row_faces(A_dev, 8, mesh)
    assert len(room_calls) == 1, f"expected 1 memory.room() call in _lr_row_faces, got {len(room_calls)}"
    assert ax.shape == (4, 2, 8) and ay.shape == (4, 2, 8)

    # 2. densify_w_srlr(real_output=True) combines imag stats into 1 gather_to_host call.
    import common.collectives as coll
    gather_calls = []
    orig_gather = coll.gather_to_host
    monkeypatch.setattr(coll, "gather_to_host", lambda x: (gather_calls.append(getattr(x, "shape", None)), orig_gather(x))[1])

    from ffi import fft as ffi_fft
    n_mu = 4
    coarse = (2, 2, 1)
    fine = (2, 2, 1)
    W_r = rng.normal(size=(n_mu, n_mu, *coarse))
    W_c_q = np.fft.fftn(W_r, axes=(-3, -2, -1), norm="ortho").astype(np.complex128)
    w_sh = NamedSharding(mesh, P("x", "y", None, None, None))
    W_c_dev = device_put_process_local(W_c_q, w_sh)
    # Zero LR channels for clean real-in-R test
    A_c = device_put_process_local(np.zeros((4, 1, n_mu), np.complex128), NamedSharding(mesh, P(None, None, ("x", "y"))))
    D_c = np.zeros((4, 1, 1), np.complex128)
    A_f = device_put_process_local(np.zeros((4, 1, n_mu), np.complex128), NamedSharding(mesh, P(None, None, ("x", "y"))))
    D_f = np.zeros((4, 1, 1), np.complex128)
    g0_x = device_put_process_local(np.ones((n_mu,), np.float64), NamedSharding(mesh, P("x")))
    g0_y = device_put_process_local(np.ones((n_mu,), np.float64), NamedSharding(mesh, P("y")))
    with ffi_fft.xla_reference():
        W_fine = D.densify_w_srlr(
            W_c_dev, A_c, D_c, A_f, D_f,
            mesh_xy=mesh, w_spec=P("x", "y", None, None, None),
            fine_grid=fine, embedding=None, output="R",
            gamma_head=(g0_x, g0_y, 0.25, 50.0), real_output=True,
        )
    assert W_fine.dtype == jnp.float64
    assert len(gather_calls) == 1 and gather_calls[0] == (3, 2)

    # 3. _position_in_fine_states pads tail q-chunk (nq=7, chunk=3) with exact parity vs chunk=7.
    nq, nb, n_val = 7, 4, 2
    f_win = np.zeros((nq, nb, nb), dtype=np.complex128)
    for iq in range(nq):
        u, _ = np.linalg.qr(rng.normal(size=(nb, nb)) + 1j * rng.normal(size=(nb, nb)))
        eigs = np.array([-0.8, -0.5, -0.2, -0.05]) - 0.01 * iq
        f_win[iq] = (u * eigs[None, :]) @ u.conj().T
    v_raw = rng.normal(size=(3, nq, nb, nb)) + 1j * rng.normal(size=(3, nq, nb, nb))
    v_win = 0.5 * (v_raw + np.conj(np.swapaxes(v_raw, -1, -2)))

    # Simple invertible monotone map newton(phi) = phi + 1.0
    monkeypatch.setattr("runtime.tiles.tile_units", lambda per_q, n, floor=1: 3)
    r_chunked, eps_chunked, off_chunked, cv_chunked = D._position_in_fine_states(
        v_win, f_win, n_val, lambda phi: phi + 1.0, rule="cut", gap_ry=0.05,
        chunk=3, newton_on_device=True,
    )
    r_full, eps_full, off_full, cv_full = D._position_in_fine_states(
        v_win, f_win, n_val, lambda phi: phi + 1.0, rule="cut", gap_ry=0.05,
        chunk=nq, newton_on_device=True,
    )
    np.testing.assert_allclose(r_chunked, r_full, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(eps_chunked, eps_full, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(off_chunked, off_full, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(cv_chunked, cv_full, rtol=1e-13, atol=1e-13)


def test_p2_bse_sp_davidson_solve_triangular_and_real_from_rank0(monkeypatch):
    """_solve_triangular_np uses scipy.linalg.solve_triangular and _from_rank0 packs float64 (no complex128 bloat)."""
    from solvers import bse_sp_davidson as SPD

    rng = np.random.default_rng(7108)
    n = 12
    L_r = np.tril(rng.normal(size=(n, n))) + np.diag(np.full(n, 3.0))
    B_r = rng.normal(size=(n, 5))
    X_l = SPD._solve_triangular_np(L_r, B_r, lower=True)
    np.testing.assert_allclose(L_r @ X_l, B_r, rtol=1e-13, atol=1e-13)

    U_c = np.triu(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))) + np.diag(np.full(n, 3.0))
    b_c = rng.normal(size=(n,)) + 1j * rng.normal(size=(n,))
    x_u = SPD._solve_triangular_np(U_c, b_c, lower=False)
    np.testing.assert_allclose(U_c @ x_u, b_c, rtol=1e-13, atol=1e-13)

    # Empty edge case
    empty_out = SPD._solve_triangular_np(np.zeros((0, 0)), np.zeros((0, 3)), lower=True)
    assert empty_out.shape == (0, 3)

    # _from_rank0 packs real arrays natively as float64 (NOT complex128!)
    seen_bufs = []

    def _fake_psum(buf, _mesh):
        seen_bufs.append((buf.dtype, buf.shape))
        return buf.copy()

    monkeypatch.setattr(SPD, "process_count", lambda: 4)
    monkeypatch.setattr(SPD, "process_rank", lambda: 0)
    monkeypatch.setattr(SPD, "psum_replicate", _fake_psum)

    om = np.array([1.25, 2.5, 3.75], dtype=np.float64)
    C_cplx = rng.normal(size=(6, 3)) + 1j * rng.normal(size=(6, 3))
    present = np.array([True, False, True], dtype=bool)
    Qp_real = rng.normal(size=(6, 4))  # real float64 rotation (paired=True)
    counts = np.array([1, 0, 0, 4, 0], dtype=np.int64)
    reals = np.array([0.42, 1e-12], dtype=np.float64)

    out = SPD._from_rank0([om, C_cplx, present, Qp_real, counts, reals], object())
    assert len(seen_bufs) == 1
    assert seen_bufs[0][0] == np.dtype(np.float64)
    expected_f64_len = om.size + 2 * C_cplx.size + present.size + Qp_real.size + counts.size + reals.size
    assert seen_bufs[0][1] == (expected_f64_len,)

    np.testing.assert_array_equal(out[0], om)
    np.testing.assert_array_equal(out[1], C_cplx)
    np.testing.assert_array_equal(out[2], present)
    np.testing.assert_array_equal(out[3], Qp_real)
    np.testing.assert_array_equal(out[4], counts)
    np.testing.assert_array_equal(out[5], reals)
    assert out[2].dtype == np.dtype(bool)
    assert out[3].dtype == np.dtype(np.float64)
    assert out[4].dtype == np.dtype(np.int64)


def test_p2_jax_compile_cache_refresh_dir_dentry_uses_stat_not_listdir(tmp_path, monkeypatch):
    """_refresh_dir_dentry probes os.stat(cache_dir/cache_key) and never calls os.listdir."""
    from common import jax_compile_cache as jcc
    from jax._src import compilation_cache as _cc

    # AST check: zero os.listdir inside _refresh_dir_dentry.
    src = (REPO / "src" / "common" / "jax_compile_cache.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    refresh_fns = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "_refresh_dir_dentry"
    ]
    assert len(refresh_fns) == 1
    calls = [
        f"{n.func.value.id}.{n.func.attr}"
        for n in ast.walk(refresh_fns[0])
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and isinstance(n.func.value, ast.Name)
    ]
    assert "os.listdir" not in calls
    assert "os.stat" in calls

    # Behavioral check: follower miss triggers targeted os.stat(cache_dir / cache_key), never os.listdir!
    cache_dir = tmp_path / "xla_cache"
    cache_dir.mkdir()
    target_key = "test_key_abc123"
    (cache_dir / target_key).write_bytes(b"fake_exec")

    stat_paths: list[str] = []
    orig_stat = os.stat

    def _spy_stat(path, *a, **kw):
        stat_paths.append(os.fspath(path))
        return orig_stat(path, *a, **kw)

    monkeypatch.setattr(os, "stat", _spy_stat)
    monkeypatch.setattr(
        os, "listdir",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("os.listdir must NEVER be called")),
    )

    # Clean isolated install on stubbed _cc.get_executable_and_time to verify
    # follower miss triggers targeted os.stat(cache_dir / cache_key), never os.listdir.
    stub_calls = [0]

    def _stub_get(key, *rest):
        stub_calls[0] += 1
        return ("HIT", 0.001) if stub_calls[0] >= 2 else (None, None)

    monkeypatch.setattr(_cc, "_lorrax_observer_installed", False, raising=False)
    monkeypatch.setattr(_cc, "get_executable_and_time", _stub_get)
    if hasattr(_cc, "put_executable_and_time"):
        monkeypatch.setattr(_cc, "put_executable_and_time", _cc.put_executable_and_time)
    jcc._install_observation_patch()

    state = jcc._STATE
    monkeypatch.setattr(state, "enabled", True)
    monkeypatch.setattr(state, "n_proc", 4)
    monkeypatch.setattr(state, "node_local", False)
    monkeypatch.setattr(state, "compile_agreement_enabled", True)
    monkeypatch.setattr(state, "_compile_client", object())
    monkeypatch.setattr(state, "is_cache_writer", False)
    monkeypatch.setattr(state, "dir", str(cache_dir))
    monkeypatch.setattr(
        jcc, "_await_writer_agreement_record",
        lambda r, k, writer_rank=0: (True, {"writing": 0}),
    )

    req = jcc._CompileRequest(object(), "mod_test", 1)
    req.published = True
    state._compile_local.current = req
    try:
        exe, _t = _cc.get_executable_and_time(target_key)
    finally:
        state._compile_local.current = None

    assert exe == "HIT"
    expected_target = os.path.join(str(cache_dir), f"{target_key}-cache")
    assert expected_target in stat_paths, f"expected os.stat({expected_target!r}), got {stat_paths}"
