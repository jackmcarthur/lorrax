"""P=4 GPU regression tests for Worker 1 kconv/CUDA/NVRTC fixes.

Covers:
1. Mode 3 (kfft_klead) Gamma-only (nk == 1) identity short-circuit (no FFI launch).
2. Mode 7 (kconv_klead_unfold) removal of dead klead_unfold_kf transpose on ns=4 and split paths,
   plus column-fastest coalesced zero_dead on live-window calls.
3. Mode 11 (m11f / m11q / ns=1) 4^3 A100 occupancy (0 B static SMEM -> 2 blocks/SM verified via
   cuFuncGetAttribute + cuOccupancyMaxActiveBlocksPerMultiprocessor), small-nk (1^3, 2^3, 3^3),
   multi-orbit-block tiles (m=35 spanning multiple 16x32 orbit blocks), and live windows.
4. P0 static SMEM guard (m7s column pass with dyn <= 48 KiB and dyn + static > 48 KiB) and
   multi-rank atomic cubin lockfile coordination (no leftover .lock files).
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


def _tables(rng, nk, n_parent, m_l, m_r, ns, mesh_shape):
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


def test_mode3_gamma_identity_short_circuit(p4_gpu_mesh):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import PartitionSpec as P
    from ffi import fft as F

    mesh = p4_gpu_mesh
    rng = np.random.default_rng(101)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    for dt in (np.complex128, np.complex64):
        arr = (rng.standard_normal((1, 4 * px, 4 * py)) + 1j * rng.standard_normal((1, 4 * px, 4 * py))).astype(dt)
        x = _put(mesh, arr, P(None, "x", "y"))
        for kind in ("fftn", "ifftn"):
            for norm in (None, "backward", "ortho", "forward"):
                fn = F.make_kfft_klead(mesh, (1, 1, 1), P(None, None, None, "x", "y"), kind=kind, norm=norm)
                hlo = jax.jit(fn).lower(x).as_text()
                assert F.KFFT_KLEAD_TARGET not in hlo, f"nk=1 must not launch {F.KFFT_KLEAD_TARGET}"
                y = _gather(fn(x))
                np.testing.assert_array_equal(np.asarray(y), arr)
    # Contract checks still fire for nk == 1.
    fn = F.make_kfft_klead(mesh, (1, 1, 1), P(None, None, None, "x", "y"), kind="fftn", norm="ortho")
    with pytest.raises(TypeError):
        fn(_put(mesh, np.ones((1, 4 * px, 4 * py), np.float64), P(None, "x", "y")))
    with pytest.raises(ValueError):
        fn(_put(mesh, np.ones((2, 4 * px, 4 * py), np.complex128), P(None, "x", "y")))


def test_mode7_dead_kf_removed_and_live_zero_dead(p4_gpu_mesh):
    import jax
    import numpy as np
    from jax.sharding import PartitionSpec as P
    from ffi import fft as F

    mesh = p4_gpu_mesh
    rng = np.random.default_rng(202)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    m, n_parent = 6, 4
    mu = m * px
    g_spec, w_spec = P(None, "x", None, "y", None), P(None, "x", "y")
    live = _put(mesh, np.asarray([1, m - 1], np.int32), P())

    cases = (
        ((4, 4, 4), 2, True),      # single arm m7f -> uses _kf
        ((4, 4, 4), 4, False),     # ns=4 tt arm -> must NOT use _kf
        ((14, 14, 14), 2, False),  # split arm m7s -> must NOT use _kf
    )
    for kg, ns, want_kf in cases:
        nk = int(np.prod(kg))
        tg = _tables(rng, nk, n_parent, m, m, ns, (px, py))
        G = _put(mesh, rng.standard_normal((n_parent, mu, ns, mu, ns)) + 1j * rng.standard_normal((n_parent, mu, ns, mu, ns)), g_spec)
        Gt = _put(mesh, rng.standard_normal((n_parent, mu, ns, mu, ns)) + 1j * rng.standard_normal((n_parent, mu, ns, mu, ns)), g_spec)
        Wk = _put(mesh, rng.standard_normal((nk, mu, mu)) + 1j * rng.standard_normal((nk, mu, mu)), w_spec)
        rows = [0, 3, 7, 11]
        fn = F.make_kconv_klead_unfold(mesh, kg, tg, store_rows=rows, norm="ortho", mult=0.7)
        prep = F.make_kconv_klead(mesh, kg, P(None, None, None, None, "x", None, "y"),
                                  P(None, None, None, "x", "y"), norm="ortho", mult=0.7).prep
        wp = prep(Wk)
        hlo = jax.jit(lambda g, gt, w, lv: fn(g, gt, w, live=lv)).lower(G, Gt, wp, live).as_text()
        if want_kf:
            assert F.KCONV_KLEAD_UNFOLD_TARGET in hlo
        else:
            assert F.KCONV_KLEAD_UNFOLD_TARGET not in hlo, f"dead _kf path still lowered for {kg} ns={ns}"
            assert "lorrax_mathdx_kconv_klead_unfold_xblock" in hlo
        got = _gather(fn(G, Gt, wp, live=live))
        with F.xla_reference():
            ref_fn = F.make_kconv_klead_unfold(mesh, kg, tg, store_rows=rows, norm="ortho", mult=0.7)
        ref = _gather(ref_fn(G, Gt, wp, live=live))
        assert _rel(got, ref) <= 1e-12, f"mode7 {kg} ns={ns} rel={_rel(got, ref)}"
        # Dead rows [0, 1) and [m-1, m) per x shard must be exact zeros.
        got_np = np.asarray(got)
        for rx in range(px):
            np.testing.assert_array_equal(got_np[:, :, rx * m, :, :], 0.0)
            np.testing.assert_array_equal(got_np[:, :, (rx + 1) * m - 1, :, :], 0.0)


def test_mode11_occupancy_4cube_and_small_nk_and_orbit_blocks(p4_gpu_mesh):
    import numpy as np
    from jax.sharding import PartitionSpec as P
    from ffi import fft as F

    mesh = p4_gpu_mesh
    rng = np.random.default_rng(303)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    g_spec, acc_spec = P(None, "x", None, "y", None), P(None, None, "x", "y")

    # Small nk (1^3, 2^3, 3^3), 4^3 m11f/m11q, ns=1 single arm, and m=35 multi-orbit-block coverage.
    cases = (
        ((1, 1, 1), 2, 6, False),
        ((2, 2, 2), 2, 6, True),
        ((3, 3, 3), 2, 6, True),
        ((4, 4, 4), 2, 35, True),  # spans 3 kOBX=16 stripes x 2 kOBY=32 blocks + tests 4^3 m11f/m11q
        ((4, 4, 4), 1, 8, False),  # ns=1 single arm
        ((3, 3, 2), 2, 6, False),  # fresh grid to exercise multi-rank cold lockfile coordination
    )
    for kg, ns, m, do_q in cases:
        nk = int(np.prod(kg))
        mu = m * px
        n_parent = 3
        tg = _tables(rng, nk, n_parent, m, m, ns, (px, py))
        rnd = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)
        Gv, Gvt, Gc, Gct = (_put(mesh, rnd(n_parent, mu, ns, mu, ns), g_spec) for _ in range(4))
        alpha1 = _put(mesh, rnd(1), P())
        alpha2 = _put(mesh, rnd(2), P())
        acc0 = rnd(2, nk, mu, mu)
        live = _put(mesh, np.asarray([1, m - 2], np.int32), P())

        fn2 = F.make_kconv_chi_unfold(mesh, kg, tg, n_out=2, complete=True, norm="ortho")
        with F.xla_reference():
            ref2 = F.make_kconv_chi_unfold(mesh, kg, tg, n_out=2, complete=True, norm="ortho")
        got = _gather(fn2(_put(mesh, acc0, acc_spec), Gv, Gc, alpha2, Gvt, Gct, live=live))
        ref = _gather(ref2(_put(mesh, acc0, acc_spec), Gv, Gc, alpha2, Gvt, Gct, live=live))
        assert _rel(got, ref) <= 1e-12, f"mode11 {kg} ns={ns} acc rel={_rel(got, ref)}"

        got_ov = _gather(fn2(None, Gv, Gc, alpha2, live=live))
        ref_ov = _gather(ref2(None, Gv, Gc, alpha2, live=live))
        assert _rel(got_ov, ref_ov) <= 1e-12, f"mode11 {kg} ns={ns} overwrite rel={_rel(got_ov, ref_ov)}"

        if do_q:
            fn1 = F.make_kconv_chi_unfold(mesh, kg, tg, n_out=1, complete=True, norm="ortho")
            assert fn1.q_store
            q = [0, min(3, nk - 1), nk - 1]
            got_q = _gather(fn1(None, Gv, Gc, alpha1, Gvt, Gct, live=live, rows=q))
            with F.xla_reference():
                ref1 = F.make_kconv_chi_unfold(mesh, kg, tg, n_out=1, complete=True, norm="ortho")
                fft = F.make_kfft_klead(mesh, kg, P(None, None, None, "x", "y"), kind="fftn", norm="ortho")
            z = ref1(None, Gv, Gc, alpha1, Gvt, Gct, live=live)
            ref_q = np.take(np.asarray(_gather(fft(z[0]))), q, axis=0)[None]
            assert _rel(got_q, ref_q) <= 1e-12, f"mode11q {kg} rel={_rel(got_q, ref_q)}"

    # Verify via CUDA Driver API on A100 that 4^3 m11f/m11q cubins have 0 B static SMEM and
    # achieve >= 2 active blocks/SM at 512 threads + 82,944 B dynamic SMEM.
    cache_dir = F.cubin_cache_dir()
    if cache_dir and F._optin_smem_bytes() == 166912:
        # No stale .lock files left behind after multi-rank coordinated cold builds.
        assert not glob.glob(os.path.join(cache_dir, "*.lock")), "leftover .lock files in cubin cache"
        cubins = sorted(glob.glob(os.path.join(cache_dir, "kconv_m11_4x4x4_ns2_sm80_*.cubin")),
                        key=os.path.getmtime)
        assert cubins, f"expected 4x4x4 ns=2 mode-11 cubin in {cache_dir}"
        path = cubins[-1]  # newest 4^3 ns=2 cubin built by this tree
        raw = open(path, "rb").read()
        elf_idx = raw.find(b"\x7fELF")
        assert elf_idx > 0
        elf = ctypes.create_string_buffer(raw[elf_idx:], len(raw) - elf_idx)
        cu = ctypes.CDLL("libcuda.so.1")
        for sym, args in (
            ("cuModuleLoadData", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p]),
            ("cuModuleGetFunction", [ctypes.POINTER(ctypes.c_void_p), ctypes.c_void_p, ctypes.c_char_p]),
            ("cuModuleUnload", [ctypes.c_void_p]),
            ("cuFuncGetAttribute", [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_void_p]),
            ("cuFuncSetAttribute", [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]),
            ("cuOccupancyMaxActiveBlocksPerMultiprocessor",
             [ctypes.POINTER(ctypes.c_int), ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t]),
        ):
            f = getattr(cu, sym)
            f.argtypes = args
            f.restype = ctypes.c_int
        mod, fn = ctypes.c_void_p(), ctypes.c_void_p()
        assert cu.cuModuleLoadData(ctypes.byref(mod), elf) == 0
        try:
            assert cu.cuModuleGetFunction(ctypes.byref(fn), mod, b"lrx_kconv") == 0
            stat_smem, nregs, blocks = ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
            # SHARED_SIZE_BYTES=1, NUM_REGS=4, MAX_DYNAMIC_SHARED_SIZE_BYTES=8, CARVEOUT=9
            assert cu.cuFuncGetAttribute(ctypes.byref(stat_smem), 1, fn) == 0
            assert cu.cuFuncGetAttribute(ctypes.byref(nregs), 4, fn) == 0
            assert stat_smem.value == 0, f"{path}: static SMEM={stat_smem.value} B, want 0 B"
            assert cu.cuFuncSetAttribute(fn, 8, 82944) == 0
            assert cu.cuFuncSetAttribute(fn, 9, 100) == 0
            assert cu.cuOccupancyMaxActiveBlocksPerMultiprocessor(
                ctypes.byref(blocks), fn, 512, 82944) == 0
            assert blocks.value >= 2, (
                f"{path}: active blocks/SM={blocks.value} (regs={nregs.value}, "
                f"static_smem={stat_smem.value}), want >= 2"
            )
        finally:
            cu.cuModuleUnload(mod)


def test_mode7_static_smem_boundary_over_48kib(p4_gpu_mesh):
    """Mode 7 m7s on (11,18,15) has fn2 dyn=47,536 B <= 48 KiB and static pmask=2,160 B -> total > 48 KiB."""
    import numpy as np
    from jax.sharding import PartitionSpec as P
    from ffi import fft as F

    mesh = p4_gpu_mesh
    rng = np.random.default_rng(404)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    kg, ns, m, n_parent = (11, 18, 15), 2, 4, 3
    nk, mu = int(np.prod(kg)), m * px
    g_spec, w_spec = P(None, "x", None, "y", None), P(None, "x", "y")
    tg = _tables(rng, nk, n_parent, m, m, ns, (px, py))
    rnd = lambda *s: rng.standard_normal(s) + 1j * rng.standard_normal(s)
    G = _put(mesh, rnd(n_parent, mu, ns, mu, ns), g_spec)
    Gt = _put(mesh, rnd(n_parent, mu, ns, mu, ns), g_spec)
    Wk = _put(mesh, rnd(nk, mu, mu), w_spec)
    rows = [0, 7, 19]
    fn = F.make_kconv_klead_unfold(mesh, kg, tg, store_rows=rows, norm="ortho", mult=0.7)
    prep = F.make_kconv_klead(mesh, kg, P(None, None, None, None, "x", None, "y"),
                              P(None, None, None, "x", "y"), norm="ortho", mult=0.7).prep
    wp = prep(Wk)
    got = _gather(fn(G, Gt, wp))
    with F.xla_reference():
        ref_fn = F.make_kconv_klead_unfold(mesh, kg, tg, store_rows=rows, norm="ortho", mult=0.7)
    ref = _gather(ref_fn(G, Gt, wp))
    assert _rel(got, ref) <= 1e-12
