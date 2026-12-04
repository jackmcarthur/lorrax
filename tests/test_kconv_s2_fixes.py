"""P=4 GPU regression tests for Sprint 2 Worker 1 (NVRTC parallel pre-warm, Mode 1 O(ns^2),
small-nk pair kernels, LocalFourierPlan compact hash cache, and cached probe JITs).
"""
from __future__ import annotations

import ctypes
import glob
import os
import pytest


def _rel(a, b) -> float:
    import numpy as np
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        return float("inf")
    err = float(np.max(np.abs(a - b)))
    scale = float(np.max(np.abs(b)))
    return err / max(scale, 1e-300)


@pytest.fixture(scope="module")
def p4_gpu_mesh():
    if int(os.environ.get("SLURM_NTASKS", "1")) != 4:
        pytest.skip("P=4 GPU regression suite requires 4-rank GPU launcher")
    import runtime
    stack = runtime.initialize_communicator_stack()
    from ffi import fft as F
    if F.kconv_backend(stack.mesh) != "mathdx":
        pytest.skip("requires CUDA mathdx backend")
    return stack.mesh


def _put(mesh, arr, spec):
    import numpy as np
    from jax.sharding import NamedSharding
    from lxkit import device_put_process_local
    return device_put_process_local(np.asarray(arr), NamedSharding(mesh, spec))


def _gather(x):
    import jax
    from jax.experimental import multihost_utils
    return multihost_utils.process_allgather(jax.block_until_ready(x), tiled=True)


def _parent_tables(rng, nk, n_parent, mu, nu, ns, n_ops=3):
    import numpy as np
    irr = rng.integers(0, n_parent, nk, dtype=np.int32)
    sym = rng.integers(0, n_ops, nk, dtype=np.int32)
    left = rng.integers(0, mu, (n_ops, mu), dtype=np.int32)
    right = rng.integers(0, nu, (n_ops, nu), dtype=np.int32)
    L = rng.integers(-2, 3, (n_ops, mu, 3)).astype(np.float64)
    R = rng.integers(-2, 3, (n_ops, nu, 3)).astype(np.float64)
    q = rng.uniform(-0.5, 0.5, (n_parent, 3)).astype(np.float64)
    trs = (rng.random(nk) < 0.4).astype(np.int32)
    coef_l = (rng.standard_normal((nk, ns * ns, ns * ns))
              + 1j * rng.standard_normal((nk, ns * ns, ns * ns))).astype(np.complex128)
    coef_r = (rng.standard_normal((nk, ns * ns, ns * ns))
              + 1j * rng.standard_normal((nk, ns * ns, ns * ns))).astype(np.complex128)
    return (irr, sym, left, right, L, R, q, trs, coef_l, coef_r)


def _unfold_tables(rng, nk, n_parent, m_l, m_r, ns, mesh_shape):
    import numpy as np
    from symmetry_maps import UnfoldLoadTables
    px, py = mesh_shape
    row = rng.integers(0, n_parent, nk).astype(np.int32)
    trs = (rng.random(nk) < 0.4).astype(np.int32)
    lsrc = rng.integers(-1, m_l * ns, (nk, px * m_l * ns)).astype(np.int32)
    rsrc = rng.integers(-1, m_r * ns, (nk, py * m_r * ns)).astype(np.int32)
    phase = lambda shape: np.exp(2j * np.pi * rng.random(shape))
    q, _ = np.linalg.qr(rng.standard_normal((nk, ns, ns)) + 1j * rng.standard_normal((nk, ns, ns)))
    return UnfoldLoadTables(
        row=row, trs=trs, lsrc=lsrc, rsrc=rsrc,
        mph=phase(lsrc.shape), nph=phase(rsrc.shape),
        spin=q.astype(np.complex128), n_parent=n_parent,
        mesh_shape=(px, py), conj_trs=0,
    )


def _drain_prewarm():
    from ffi.common import ffi_loader
    lib = ffi_loader.get_lib("CUDA")
    fn = getattr(lib, "lrx_kconv_prewarm_drain", None)
    if fn is not None:
        fn.argtypes = []
        fn.restype = None
        fn()


def test_mode1_hoisted_parent_load_and_small_nk(p4_gpu_mesh):
    """Mode 1 hoisted V_l/V_r (m1_stage=1), hoisted phase (m1_stage=2), and scalar (m1_stage=0),
    covering small nk (1^3, 2^3), 4^3 ns=1/2/4, 8^3 ns=2, and both centroid_major layouts."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    from ffi import fft as F

    mesh = p4_gpu_mesh
    rng = np.random.default_rng(701)
    cases = (
        ((1, 1, 1), 2, 10, 8, False),   # small-nk RB=256, m1_stage=1
        ((2, 2, 2), 2, 10, 8, True),    # small-nk RB=56, m1_stage=1, centroid_major
        ((4, 4, 4), 2, 8, 6, False),    # 4^3 ns=2 m1_stage=1
        ((4, 4, 4), 2, 8, 6, True),     # 4^3 ns=2 m1_stage=1, centroid_major
        ((4, 4, 4), 1, 8, 6, False),    # 4^3 ns=1 m1_stage=0
        ((4, 4, 4), 4, 4, 4, False),    # 4^3 ns=4 m1_stage=1 (16x D-read cut)
        ((8, 8, 8), 2, 4, 4, False),    # 8^3 ns=2 m1_stage=2 (hoisted phase)
    )
    for kg, ns, mu, nu, cm in cases:
        nk = int(np.prod(kg))
        n_parent = 3
        rnd = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)
        Dl = _put(mesh, rnd(n_parent, ns, mu, ns, nu), P())
        Dr = _put(mesh, rnd(n_parent, ns, mu, ns, nu), P())
        tabs = tuple(_put(mesh, t, P()) for t in _parent_tables(rng, nk, n_parent, mu, nu, ns))
        pl = list(reversed(range(ns)))
        pr = list(range(ns))
        phl = [1, 1j, -1, -1j][:ns]
        phr = [-1, 1, 1j, -1j][:ns]

        fn = F.make_fused_conv_kparent(mesh, kg, ns, (mu, nu), perm_l=pl, phase_l=phl,
                                       perm_r=pr, phase_r=phr, centroid_major=cm)
        with F.xla_reference():
            ref_fn = F.make_fused_conv_kparent(mesh, kg, ns, (mu, nu), perm_l=pl, phase_l=phl,
                                               perm_r=pr, phase_r=phr, centroid_major=cm)
        in_specs = (P(), P(), tuple(P() for _ in tabs))
        got = _gather(shard_map(fn, mesh=mesh, in_specs=in_specs, out_specs=P(), check_vma=False)(Dl, Dr, tabs))
        ref = _gather(shard_map(ref_fn, mesh=mesh, in_specs=in_specs, out_specs=P(), check_vma=False)(Dl, Dr, tabs))
        assert _rel(got, ref) <= 1e-12, f"mode1 {kg} ns={ns} cm={cm}: rel={_rel(got, ref)}"
    _drain_prewarm()


def test_mode0_and_mode6_small_nk_warp_utilization(p4_gpu_mesh):
    """Modes 0 and 6 with widened RB on small k-grids (1^3, 2^3, 3^3) and 4^3."""
    import numpy as np
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    from ffi import fft as F

    mesh = p4_gpu_mesh
    rng = np.random.default_rng(702)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    ns = 2
    pl, pr, phl, phr = [1, 0], [0, 1], [1, 1j], [-1, 1]
    for kg in ((1, 1, 1), (2, 2, 2), (3, 3, 3), (4, 4, 4)):
        nk = int(np.prod(kg))
        rnd = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)
        # Mode 0
        A = _put(mesh, rnd(*kg, ns, 4 * px, 5 * py, ns), P(None, None, None, None, "x", "y", None))
        B = _put(mesh, rnd(*kg, ns, 4 * px, 5 * py, ns), P(None, None, None, None, "x", "y", None))
        spec0 = P(None, None, None, None, "x", "y", None)
        f0 = F.make_fused_conv_kpair(mesh, kg, perm_l=pl, phase_l=phl, perm_r=pr, phase_r=phr)
        with F.xla_reference():
            r0 = F.make_fused_conv_kpair(mesh, kg, perm_l=pl, phase_l=phl, perm_r=pr, phase_r=phr)
        got0 = _gather(shard_map(f0, mesh=mesh, in_specs=(spec0, spec0),
                                 out_specs=P(None, None, None, "x", "y"), check_vma=False)(A, B))
        ref0 = _gather(shard_map(r0, mesh=mesh, in_specs=(spec0, spec0),
                                 out_specs=P(None, None, None, "x", "y"), check_vma=False)(A, B))
        assert _rel(got0, ref0) <= 1e-12, f"mode0 {kg} rel={_rel(got0, ref0)}"
        # Mode 6
        g_pl, c_sl, p_pt = 3, 4, 7
        D = _put(mesh, rnd(nk, g_pl, ns, 2 * c_sl, ns, p_pt), P())
        Fp = _put(mesh, rnd(nk, g_pl, p_pt), P())
        f6 = F.make_fused_conv_kplane(mesh, kg, ns, perm_l=pl, phase_l=phl, perm_r=pr, phase_r=phr)
        with F.xla_reference():
            r6 = F.make_fused_conv_kplane(mesh, kg, ns, perm_l=pl, phase_l=phl, perm_r=pr, phase_r=phr)
        got6 = _gather(shard_map(f6, mesh=mesh, in_specs=(P(), P()), out_specs=P(), check_vma=False)(D, Fp))
        ref6 = _gather(shard_map(r6, mesh=mesh, in_specs=(P(), P()), out_specs=P(), check_vma=False)(D, Fp))
        assert _rel(got6, ref6) <= 1e-12, f"mode6 {kg} rel={_rel(got6, ref6)}"
    _drain_prewarm()


def test_parallel_sibling_prewarm_populates_disk_cache(p4_gpu_mesh):
    """Cold Mode 1 triggers parallel background precompilation of sibling cubins (modes 6, 7, 9, 11)
    onto disk with zero leftover .lock files, and every sibling validates against XLA."""
    import numpy as np
    from jax.experimental import multihost_utils
    from jax.sharding import PartitionSpec as P
    from ffi import fft as F

    mesh = p4_gpu_mesh
    kg, ns = (3, 2, 3), 2
    cache_dir = F.cubin_cache_dir()
    # Trigger prewarm for a fresh grid (3, 2, 3) ns=2 via Mode 1 factory construction.
    _ = F.make_fused_conv_kparent(mesh, kg, ns, (4, 4), perm_l=[1, 0], phase_l=[1, 1j],
                                  perm_r=[0, 1], phase_r=[-1, 1])
    _drain_prewarm()
    # Barrier across all 4 ranks so peer ranks also finish draining before checking disk cache.
    multihost_utils.process_allgather(np.int32(1))
    assert not glob.glob(os.path.join(cache_dir, "*.lock")), "leftover .lock files after prewarm drain"
    for pat in (
        "kconv_m1_3x2x3_ns2_sm*.cubin",
        "kconv_m6_3x2x3_ns2_sm*.cubin",
        "kconv_m7_3x2x3_ns2_sm*.cubin",
        "kconv_m9_3x2x3_ns1_sm*.cubin",
        "kconv_m11_3x2x3_ns2_sm*.cubin",
    ):
        assert glob.glob(os.path.join(cache_dir, pat)), f"sibling cubin missing: {pat}"

    # Verify the prewarmed Mode 7 / Mode 9 / Mode 11 (live m11q) cubins load and match XLA reference.
    rng = np.random.default_rng(703)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    m, n_parent = 4, 3
    nk, mu = int(np.prod(kg)), m * px
    tg = _unfold_tables(rng, nk, n_parent, m, m, ns, (px, py))
    tw = _unfold_tables(rng, nk, n_parent, m, m, 1, (px, py))._replace(spin=np.ones((nk, 1, 1), np.complex128))
    rnd = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)
    g_spec, w_spec = P(None, "x", None, "y", None), P(None, "x", "y")
    G = _put(mesh, rnd(n_parent, mu, ns, mu, ns), g_spec)
    Gt = _put(mesh, rnd(n_parent, mu, ns, mu, ns), g_spec)
    Wp = _put(mesh, rnd(n_parent, mu, mu), w_spec)
    Wt = _put(mesh, rnd(n_parent, mu, mu), w_spec)
    f9 = F.make_kfft_klead_unfold(mesh, kg, tw, norm="ortho")
    wr = f9(Wp, Wt)
    f7 = F.make_kconv_klead_unfold(mesh, kg, tg, store_rows=[0, 3, 7], norm="ortho", mult=0.7)
    got7 = _gather(f7(G, Gt, wr))
    with F.xla_reference():
        r9 = F.make_kfft_klead_unfold(mesh, kg, tw, norm="ortho")
        r7 = F.make_kconv_klead_unfold(mesh, kg, tg, store_rows=[0, 3, 7], norm="ortho", mult=0.7)
    ref7 = _gather(r7(G, Gt, r9(Wp, Wt)))
    assert _rel(got7, ref7) <= 1e-12
    # Mode 11 with live + rows (m11q, kLiveBit) hits the prewarmed cubin.
    Gc = _put(mesh, rnd(n_parent, mu, ns, mu, ns), g_spec)
    Gct = _put(mesh, rnd(n_parent, mu, ns, mu, ns), g_spec)
    alpha = _put(mesh, rnd(1), P())
    live = _put(mesh, np.asarray([0, m], np.int32), P())
    qsel = [0, 3, nk - 1]
    f11 = F.make_kconv_chi_unfold(mesh, kg, tg, n_out=1, complete=False, norm="ortho")
    got11 = _gather(f11(None, G, Gc, alpha, Gt, Gct, live=live, rows=qsel))
    with F.xla_reference():
        r11 = F.make_kconv_chi_unfold(mesh, kg, tg, n_out=1, complete=False, norm="ortho")
        fft3 = F.make_kfft_klead(mesh, kg, P(None, None, None, "x", "y"), kind="fftn", norm="ortho")
    z11 = r11(None, G, Gc, alpha, Gt, Gct, live=live)
    ref11 = np.take(np.asarray(_gather(fft3(z11[0]))), qsel, axis=0)[None]
    assert _rel(got11, ref11) <= 1e-12


def test_mode10_prime_power_cooley_tukey_planes(p4_gpu_mesh):
    """Mode 10 supports non-coprime prime-power axes (64=8*8, 128=16*8, 81=9*9) on CUDA."""
    import numpy as np
    from jax import shard_map
    from jax.sharding import PartitionSpec as P
    from ffi import fft as F

    mesh = p4_gpu_mesh
    rng = np.random.default_rng(705)
    assert F.plane_fft_split(64) is None
    assert F.plane_fft_split(64, allow_noncoprime=True) == (8, 8)
    assert F.plane_fft_split(128, allow_noncoprime=True) == (16, 8)
    assert F.plane_fft_split(81, allow_noncoprime=True) == (9, 9)
    for nb, nc in ((64, 64), (128, 64)):
        occ = rng.random(nb * nc) < 0.45
        n_col = int(occ.sum())
        pfc = np.full(nb * nc, n_col, np.int64)
        pfc[occ] = np.arange(n_col)
        Fc = _put(mesh, rng.standard_normal((2, 3, n_col)) + 1j * rng.standard_normal((2, 3, n_col)), P())
        f10 = F.make_plane_fft_gather(mesh, pfc, n_col, (nb, nc))
        assert f10.route == "mathdx", f"({nb},{nc}) did not route to mathdx mode 10"
        with F.xla_reference():
            r10 = F.make_plane_fft_gather(mesh, pfc, n_col, (nb, nc))
        got = _gather(shard_map(f10, mesh=mesh, in_specs=(P(),), out_specs=P(), check_vma=False)(Fc))
        ref = _gather(shard_map(r10, mesh=mesh, in_specs=(P(),), out_specs=P(), check_vma=False)(Fc))
        assert _rel(got, ref) <= 1e-12, f"mode10 ({nb},{nc}) rel={_rel(got, ref)}"
    _drain_prewarm()


def test_fourier_plan_compact_hash_and_unit_fft_axis(p4_gpu_mesh):
    """LocalFourierPlan CUDA FFI zero-alloc hash cache, repeated calls, and box==1 FFT axis."""
    import jax
    import numpy as np
    from jax.sharding import PartitionSpec as P
    import common.fourier_plan as fp

    mesh = p4_gpu_mesh
    rng = np.random.default_rng(704)
    axes = tuple(mesh.axis_names)
    spec = P(axes)
    saved_rows, saved_leg = dict(fp.GEMM_CROSSOVER), fp._default_leg
    fp.GEMM_CROSSOVER["GATE unit-fft"] = (range(20, 21), range(20, 21), 1.0, range(20, 21))
    try:
        # Axis 0 has extent 1 (FFT box==1 copy path), axis 1 GEMM (20), axis 2 FFT (16).
        idx20 = np.arange(-5, 6) % 20
        plan = fp.LocalFourierPlan((1, 20, 16), (-3, -2, -1), sign=-1, norm="ortho",
                                   in_support={-2: idx20}, mesh=mesh, device_kind="GATE unit-fft")
        xg = rng.standard_normal((8, 1, 11, 16)) + 1j * rng.standard_normal((8, 1, 11, 16))
        x = _put(mesh, xg, spec)
        res = {}
        for leg in ("ffi", "xla"):
            fp._default_leg = (lambda leg=leg: leg)
            f = jax.jit(jax.shard_map(plan, mesh=mesh, in_specs=spec, out_specs=spec))
            y1 = _gather(f(x))
            y2 = _gather(f(x))  # second call exercises plan hash cache hit
            np.testing.assert_array_equal(np.asarray(y1), np.asarray(y2))
            res[leg] = y1
        assert _rel(res["ffi"], res["xla"]) <= 1e-12
    finally:
        fp._default_leg = saved_leg
        fp.GEMM_CROSSOVER.clear()
        fp.GEMM_CROSSOVER.update(saved_rows)


def test_cached_probe_jit_and_no_anonymous_jit_lambdas(p4_gpu_mesh):
    """_probe_kconv_compile uses cached module-level JIT and src/ffi/fft.py has no jax.jit(lambda ...)."""
    import inspect
    from ffi import fft as F

    src = inspect.getsource(F)
    assert "jax.jit(lambda" not in src
    # Calling _probe_kconv_compile twice succeeds cleanly using the cached JIT executable.
    F._probe_kconv_compile(p4_gpu_mesh)
    F._probe_kconv_compile(p4_gpu_mesh)
