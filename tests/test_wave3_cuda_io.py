"""Wave 3 regression tests: Mode 8 occupancy/split-arm, relabeled potrf/potrs,
psi_G_store separable twiddles/pipelining, and zero jax.jit(lambda) + _run_priced cache.

Runs under P=4 GPU ``srun`` (2x2 CUDA mesh) via ``pytest tests/test_wave3_cuda_io.py``.
"""
import ast
from pathlib import Path
from types import SimpleNamespace

import runtime  # noqa: F401
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402
from jax.sharding import NamedSharding, PartitionSpec as P  # noqa: E402


@pytest.fixture(scope="module")
def mesh_2x2():
    stack = runtime.initialize_communicator_stack()
    mesh = stack.mesh
    assert tuple(mesh.axis_names) == ("x", "y")
    return mesh


def _place(mesh, arr, spec):
    sh = NamedSharding(mesh, spec)
    return jax.make_array_from_callback(arr.shape, sh, lambda idx: arr[idx])


def _gather(arr):
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _rand(rng, shape, dtype):
    x = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dtype)


# ---------------------------------------------------------------------------
# 1. Mode 8 (4-current relativistic Sigma): single-arm (4^3) & split-arm (8^3)
# ---------------------------------------------------------------------------
def test_mode8_four_current_single_and_split_arm_parity(mesh_2x2):
    from distrib_la.resolve import mesh_platform
    if mesh_platform(mesh_2x2) != "CUDA" or jax.process_count() != 4:
        pytest.skip("Needs P=4 2x2 CUDA mesh")
    from ffi import fft as F
    from symmetry_maps import UnfoldLoadTables, device_load_tables

    px, py = int(mesh_2x2.shape["x"]), int(mesh_2x2.shape["y"])
    ns = 4
    # Full 4-component Dirac-like sparse vertices (WA = WB = 4, ns = 4):
    # each vertex permutes the 4 spinor rows with unit complex phases.
    vl = (
        ((0, 1, 2, 3), (1.0, 1.0, 1.0, 1.0)),
        ((3, 2, 1, 0), (1.0, 1.0, 1.0, 1.0)),
        ((3, 2, 1, 0), (-1j, 1j, -1j, 1j)),
        ((2, 3, 0, 1), (1.0, -1.0, 1.0, -1.0)),
    )
    vr = vl

    def _mk_tables(rng, nk, n_parent, m, s_dim):
        row = rng.integers(0, n_parent, nk).astype(np.int32)
        trs = (rng.random(nk) < 0.4).astype(np.int32)
        lsrc = rng.integers(-1, m * s_dim, (nk, px * m * s_dim)).astype(np.int32)
        rsrc = rng.integers(-1, m * s_dim, (nk, py * m * s_dim)).astype(np.int32)
        mph = np.exp(2j * np.pi * rng.random(lsrc.shape))
        nph = np.exp(2j * np.pi * rng.random(rsrc.shape))
        q, _ = np.linalg.qr(
            rng.standard_normal((nk, s_dim, s_dim))
            + 1j * rng.standard_normal((nk, s_dim, s_dim))
        )
        return UnfoldLoadTables(
            row=row, trs=trs, lsrc=lsrc, rsrc=rsrc,
            mph=mph, nph=nph, spin=q.astype(np.complex128),
            n_parent=n_parent, mesh_shape=(px, py), conj_trs=0,
        )

    # 4^3 -> single arm (lor_unfold_direct + LRX_MINB); 8^3 -> split arm (bit-packed LorMember)
    for kg in ((4, 4, 4), (8, 8, 8)):
        nk = int(np.prod(kg))
        n_parent, m = 4, 2
        mu = m * px
        rng = np.random.default_rng(800 + nk)
        tg = _mk_tables(rng, nk, n_parent, m, ns)
        tw = _mk_tables(rng, nk, n_parent, m, len(vl))
        G = _place(mesh_2x2, _rand(rng, (n_parent, mu, ns, mu, ns), np.complex128),
                   P(None, "x", None, "y", None))
        Gt = _place(mesh_2x2, _rand(rng, (n_parent, mu, ns, mu, ns), np.complex128),
                    P(None, "x", None, "y", None))
        W = _place(mesh_2x2, _rand(rng, (n_parent, mu, len(vl), mu, len(vr)), np.complex128),
                   P(None, "x", None, "y", None))
        Wt = _place(mesh_2x2, _rand(rng, (n_parent, mu, len(vl), mu, len(vr)), np.complex128),
                    P(None, "x", None, "y", None))
        gl = device_load_tables(tg, mesh_2x2)
        wl = device_load_tables(tw, mesh_2x2)
        live = _place(mesh_2x2, np.asarray([1, m], np.int32), P())
        rows = [0, 3, nk // 2, nk - 1]

        fn_mdx = F.make_kconv_lorentz_unfold(
            mesh_2x2, kg, tg, w_tables=tw, left_vertices=vl, right_vertices=vr,
            store_rows=rows, norm="ortho", mult=0.7)
        with F.xla_reference():
            fn_xla = F.make_kconv_lorentz_unfold(
                mesh_2x2, kg, tg, w_tables=tw, left_vertices=vl, right_vertices=vr,
                store_rows=rows, norm="ortho", mult=0.7)

        got = _gather(fn_mdx(G, Gt, W, Wt, load=gl, w_load=wl, live=live))
        ref = _gather(fn_xla(G, Gt, W, Wt, load=gl, w_load=wl, live=live))
        rel = float(np.max(np.abs(got - ref))) / max(float(np.max(np.abs(ref))), 1e-300)
        assert np.isfinite(got).all()
        assert rel < 1e-12, f"Mode 8 mismatch on kgrid={kg}: rel={rel:.3e}"


# ---------------------------------------------------------------------------
# 2. Relabeled distributed Cholesky (potrf + potrs): O(1) workspace + wide RHS
# ---------------------------------------------------------------------------
def test_relabeled_distributed_cholesky_large_n_wide_rhs_and_errors(mesh_2x2):
    from distrib_la.resolve import mesh_platform
    if mesh_platform(mesh_2x2) != "CUDA" or jax.process_count() != 4:
        pytest.skip("Needs P=4 2x2 CUDA mesh")
    from distrib_la._cusolvermp import (
        batched_distributed_cholesky,
        batched_distributed_potrs,
        cholesky_handle_to_natural_L,
    )

    # n=640 on 2x2 -> local tile 320 > 256 -> relabeled square block-cyclic (mb=nb=160).
    # mrhs=1024 -> B_local_cols=512 > 256 -> RHS relabeled (nb_B=256).
    nq = 2
    for n, mrhs in ((640, 320), (640, 1024)):
        for dt in (np.complex128, np.float64):
            rng = np.random.default_rng(900 + n + mrhs + (1 if dt == np.complex128 else 0))
            M = _rand(rng, (nq, n, n), dt)
            H = np.matmul(M, np.conj(np.swapaxes(M, -1, -2))) + (n * 0.5) * np.eye(n, dtype=dt)[None]
            B_np = _rand(rng, (nq, n, mrhs), dt)
            scale = float(np.linalg.norm(B_np))
            # Run twice to verify ScratchAllocator & plan-cache determinism.
            for _ in range(2):
                L = batched_distributed_cholesky(_place(mesh_2x2, H, P(None, "x", "y")), mesh=mesh_2x2)
                X = _gather(batched_distributed_potrs(
                    L, _place(mesh_2x2, B_np, P(None, "x", "y")), mesh=mesh_2x2))
                res = float(np.linalg.norm(H @ X - B_np)) / scale
                assert res < 1e-12, f"Relabeled potrf/potrs mismatch ({n}x{mrhs}, {dt}): {res:.3e}"

    # Mid-batch non-PD detection when relabeled (n=640 -> local=320 > 256)
    rng = np.random.default_rng(911)
    M = _rand(rng, (3, 640, 640), np.complex128)
    H_bad = np.matmul(M, np.conj(np.swapaxes(M, -1, -2))) + 400.0 * np.eye(640, dtype=np.complex128)[None]
    H_bad[1] = -np.eye(640, dtype=np.complex128)
    with pytest.raises(Exception, match="cusolverMpPotrf.*q=1"):
        batched_distributed_cholesky(
            _place(mesh_2x2, H_bad, P(None, "x", "y")), mesh=mesh_2x2
        ).raw.block_until_ready()

    # One-tile compatibility (n=64 -> local=32 <= 256): cholesky_handle_to_natural_L intact
    M64 = _rand(rng, (2, 64, 64), np.complex128)
    H64 = np.matmul(M64, np.conj(np.swapaxes(M64, -1, -2))) + 20.0 * np.eye(64, dtype=np.complex128)[None]
    L64_handle = batched_distributed_cholesky(_place(mesh_2x2, H64, P(None, "x", "y")), mesh=mesh_2x2)
    L64 = _gather(cholesky_handle_to_natural_L(L64_handle))
    recon = np.matmul(L64, np.conj(np.swapaxes(L64, -1, -2)))
    assert float(np.linalg.norm(recon - H64)) / float(np.linalg.norm(H64)) < 1e-12


# ---------------------------------------------------------------------------
# 3. psi_G_store: separable 1-D twiddles, fused G-pad/slice, depth-1 pipeline
# ---------------------------------------------------------------------------
def test_psi_g_store_separable_twiddles_and_multichunk_pipeline(mesh_2x2, monkeypatch):
    from common import psi_G_store as G
    from lxkit import memory

    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(1 << 28)

    grid = (5, 6, 7)
    n_rtot = int(np.prod(grid))
    nk, nb_file, ng = 3, 15, 19  # ng=19 not a multiple of P=4 -> tests fused G-pad to 20
    rng = np.random.default_rng(777)
    coords = np.stack(np.unravel_index(np.arange(9) * 17 % n_rtot, grid), axis=-1).astype(np.int32)
    kvecs_arr = rng.uniform(-0.5, 0.5, size=(nk, 3))
    sidx_arr = np.stack([rng.choice(n_rtot, size=ng, replace=False) for _ in range(nk)]).astype(np.int32)

    for ns in (1, 2):
        full_vals = _rand(rng, (nk, nb_file, ns, ng), np.complex128)
        meta = SimpleNamespace(
            nspinor=ns, nk_tot=nk, fft_grid=grid,
            b_id_4_user=13, memory_per_device_gb=0.25,
        )

        class Loader:
            nbands, nkpts, nspinor, ngkmax = nb_file, nk, ns, ng

            def box_index(self, *, k):
                return sidx_arr.copy()

            def kvecs(self, *, k):
                return kvecs_arr.copy()

            def load(self, *, bands, k, sharding, **kwargs):
                lo, hi = bands
                nb_pad = 4 * ((hi - lo + 3) // 4)
                buf = np.zeros((nk, nb_pad, ns, ng), dtype=np.complex128)
                buf[:, :hi - lo] = full_vals[:, lo:hi]
                return _place(mesh_2x2, buf, sharding)

        # Multi-chunk band_chunk=4 across 12 bands (3 chunks -> exercises depth-1 pending throttle)
        prod = G.load_parent_psi_G(
            wfn=Loader(), mesh_xy=mesh_2x2, meta=meta,
            band_range=(1, 13), band_chunk=4, centroid_indices=coords,
            store_band_range=(3, 11), placement="device", print_fn=lambda *_a: None,
        )
        got_store = _gather(prod.psi_G)
        expected_store = np.zeros((nk, 8, ns, 20), dtype=np.complex128)
        expected_store[..., :ng] = full_vals[:, 3:11]
        np.testing.assert_array_equal(got_store, expected_store)

        # Direct DFT reference: sum_G psi[k,b,s,G] exp(2pi i (k+G)·r_mu) / sqrt(N_r)
        r_frac = coords.astype(np.float64) / np.asarray(grid, dtype=np.float64)[None, :]
        expected_y = np.zeros((nk, 12, ns, prod.faces[0].shape[-1]), dtype=np.complex128)
        inv_sqrt_n = 1.0 / np.sqrt(float(n_rtot))
        for k in range(nk):
            gvec = np.stack(np.unravel_index(sidx_arr[k], grid), axis=-1)
            phase = np.exp(2j * np.pi * ((gvec + kvecs_arr[k][None, :]) @ r_frac.T)) * inv_sqrt_n
            expected_y[k, :, :, :len(coords)] = np.einsum(
                "bsg,gm->bsm", full_vals[k, 1:13], phase
            )
        got_y = _gather(prod.faces[0])
        got_x = _gather(prod.faces[1])
        np.testing.assert_allclose(got_y, expected_y, rtol=2e-12, atol=2e-12)
        np.testing.assert_allclose(
            got_x, expected_y.conj().transpose(0, 3, 1, 2), rtol=2e-12, atol=2e-12
        )


# ---------------------------------------------------------------------------
# 4. Zero jax.jit(lambda) AST guard + galerkin._run_priced executable cache
# ---------------------------------------------------------------------------
def test_zero_jit_lambdas_in_wave3_files():
    root = Path(__file__).resolve().parents[1]
    targets = (
        "src/common/psi_G_store.py",
        "src/isdf/galerkin.py",
        "src/gw/downfold.py",
        "src/gw/plane_wave_pipeline.py",
        "src/gw/epsmat_export.py",
    )
    hits = []
    for rel in targets:
        tree = ast.parse((root / rel).read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            fn = node.func
            is_jit = (isinstance(fn, ast.Attribute) and fn.attr == "jit") or (
                isinstance(fn, ast.Name) and fn.id == "jit"
            )
            if is_jit and node.args and isinstance(node.args[0], ast.Lambda):
                hits.append(f"{rel}:{node.lineno}")
    assert not hits, f"Found uncached jax.jit(lambda ...): {hits}"


def test_galerkin_run_priced_caches_compiled_executable(mesh_2x2, monkeypatch):
    from isdf import galerkin
    from lxkit import memory

    monkeypatch.setattr(memory, "_RUN", dict(memory._RUN))
    memory.set_budget(1 << 28)

    compile_calls = {"n": 0}
    sh = NamedSharding(mesh_2x2, P("x", "y"))

    @jax.jit
    def _add_one(x):
        return x + 1.0

    class _CountingJit:
        def lower(self, *args):
            lowered = _add_one.lower(*args)

            class _Lowered:
                def compile(self_inner):
                    compile_calls["n"] += 1
                    return lowered.compile()

            return _Lowered()

    fn = _CountingJit()
    a = _place(mesh_2x2, np.arange(16, dtype=np.float64).reshape(4, 4), P("x", "y"))
    b = _place(mesh_2x2, np.arange(16, 32, dtype=np.float64).reshape(4, 4), P("x", "y"))
    try:
        out1 = _gather(galerkin._run_priced("test_cache", fn, (a,), mesh_2x2))
        out2 = _gather(galerkin._run_priced("test_cache", fn, (b,), mesh_2x2))
        assert compile_calls["n"] == 1
        np.testing.assert_allclose(out1, np.arange(16).reshape(4, 4) + 1.0)
        np.testing.assert_allclose(out2, np.arange(16, 32).reshape(4, 4) + 1.0)
    finally:
        for k in [k for k in galerkin._PRICED_EXECUTABLES if k[0] is fn]:
            galerkin._PRICED_EXECUTABLES.pop(k, None)
