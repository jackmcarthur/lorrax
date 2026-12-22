"""The device-bounds active-range local GEMM (``lorrax_active_gemm_device*``) and
prepared full-panel accumulation (``lorrax_cublas_local_prepared_active_range_gemm``)
against the XLA ``interval`` reference on the same device.

Device: ``python -m tests.test_active_local_native_gate [--time]`` on any mesh.
"""
import sys

# runtime before numpy (GATE blas_spin).
import runtime  # noqa: E402
import numpy as np  # noqa: E402

TOL = 1e-13
NQ, M, K, N = 5, 7, 37, 6
BOUNDS = {
    "mixed": np.array([[0, 37], [3, 20], [11, 12], [5, 5], [16, 37]], np.int32),
    "equal": np.array([[4, 29]] * NQ, np.int32),
    "full": np.array([[0, K]] * NQ, np.int32),
    "empty": np.array([[9, 9]] * NQ, np.int32),
}
# The Fe Sigma tau shapes (sigma_tau_kernel_bins.csv): W(tau) synthesis c128[64,156,156] over
# the pole axis (K 936 at the deck's cap) and the Green build c128[64,312,312] over bands.
FE_SHAPES = {"fe_w": (64, 156, 936, 156), "fe_g": (64, 312, 36, 312)}   # Fe window module

# Large & edge-case float64 shapes exercising all 3 DMMA/MFMA tiles (d128, d, d32),
# 16B cp.async.cg fast paths (including odd-hi 8B zero-fill tail), and scalar alignment/odd fallbacks.
F64_LARGE_CASES = (
    # d128 fast path (4*16*16 = 1024 blocks >= 2*SM on A100/H100/B200/MI250X):
    # full, even partial, odd-hi partial (cp.async.cg src_bytes=8 tail), and empty row.
    ("f64_d128_2048", (4, 2048, 512, 2048),
     np.array([[0, 512], [16, 480], [32, 495], [128, 128]], np.int32)),
    # d128 odd M/N/K/lo/hi fallback (5*8*8 = 320 >= 2*SM, useful(128)==useful(64)):
    # triggers !a_vec_ok, !b_vec_ok, !c_vec_ok, odd-q Wq alignment, and scalar epilogue tail.
    ("f64_d128_odd", (5, 1021, 259, 1019),
     np.array([[0, 259], [3, 250], [17, 18], [11, 11], [240, 259]], np.int32)),
    # d128 even M/N/K with odd lo/hi (tests mixed fast-B/C + scalar-A/W path).
    ("f64_d128_odd_lo", (5, 1024, 256, 1024),
     np.array([[1, 255], [3, 19], [17, 18], [0, 256], [11, 11]], np.int32)),
    # Medium f64 -> d tile (64x64x16 on sm_80, 128x64x16 on sm_90/100): even & odd K/M/N.
    ("f64_d64_even", (2, 384, 128, 384),
     np.array([[0, 128], [16, 117]], np.int32)),
    ("f64_d64_odd", (2, 381, 131, 383),
     np.array([[5, 126], [0, 131]], np.int32)),
    # Small-pad f64 -> d32 tile (32x32x16): even & odd K/M/N.
    ("f64_d32_even", (4, 156, 128, 156),
     np.array([[0, 128], [16, 93], [4, 4], [32, 128]], np.int32)),
    ("f64_d32_odd", (4, 155, 131, 157),
     np.array([[0, 131], [7, 88], [19, 20], [5, 5]], np.int32)),
)


def _draw(rng, shape, dtype):
    x = rng.standard_normal(shape)
    if np.dtype(dtype).kind == "c":
        x = x + 1j * rng.standard_normal(shape)
    return x.astype(dtype)


def _operands(rng, nq, m, k, n, dtype):
    return (_draw(rng, (nq, m, k), dtype), _draw(rng, (nq, k, n), dtype),
            _draw(rng, (nq, k), dtype), _draw(rng, (nq, m, n), dtype))


def _poison(a, b, w, bounds):
    """NaN in every inactive column of a, row of b, entry of w."""
    a, b, w = a.copy(), b.copy(), w.copy()
    k = a.shape[-1]
    for q, (lo, hi) in enumerate(bounds):
        dead = np.r_[0:lo, hi:k]
        a[q][:, dead] = np.nan
        b[q][dead] = np.nan
        w[q][dead] = np.nan
    return a, b, w


def _reference(a, b, w, bounds, c, alpha, beta):
    out = np.zeros((a.shape[0], a.shape[1], b.shape[2]), a.dtype)
    for q, (lo, hi) in enumerate(bounds):
        out[q] = (a[q][:, lo:hi] * w[q][lo:hi]) @ b[q][lo:hi]
    out = alpha * out
    return out + beta * c if beta != 0 else out


def _fe_bounds(rng, nq, k):
    """Mixed per-parent windows as the tau loop sees them: runs of equal rows, some empty."""
    lo = np.sort(rng.integers(0, k // 2, nq // 8)).repeat(8)
    hi = np.minimum(k, lo + rng.integers(0, k // 2, nq // 8).repeat(8))
    b = np.stack([lo, hi], 1).astype(np.int32)
    b[5] = (b[5, 0], b[5, 0])                                     # one empty row
    return b


def _rel(x, ref):
    x, ref = np.asarray(x), np.asarray(ref)
    if x.shape != ref.shape or not (np.isfinite(x).all() and np.isfinite(ref).all()):
        return float("inf")
    error, scale = float(np.abs(x - ref).max()), float(np.abs(ref).max())
    return error / max(scale, 1.0) if np.isfinite(error) and np.isfinite(scale) else float("inf")


def raw_cases(platform):
    """Device-bounds and prepared targets on this process's first GCD."""
    import jax
    import jax.numpy as jnp
    from distrib_la import _active_local_device as dvc
    from distrib_la._active_local import active_local_matmul
    from distrib_la._panel_matmul import _PREPARED_TARGET, _prepared_native
    from distrib_la.loader import probe_target

    dvc.require_active_local_device(platform)
    usable, reason = probe_target(_PREPARED_TARGET, platform)
    if not usable:
        raise RuntimeError("local prepared active cuBLAS GEMM is unavailable: " + reason)
    dev = jax.local_devices()[0]
    put = lambda x: jax.device_put(jnp.asarray(x), dev)
    out, conj_bitwise = {}, {}
    cases = [(name, (NQ, M, K, N), dt, bd) for name, bd in BOUNDS.items()
             for dt in (np.complex128, np.float64)]
    rng0 = np.random.default_rng(11)
    for name, shp in FE_SHAPES.items():
        cases.append((name, shp, np.complex128, _fe_bounds(rng0, shp[0], shp[2])))
    for name, (nq, m, k, n), dt, bounds in cases:
        rng = np.random.default_rng(20261016)
        a0, b0, w0, c = _operands(rng, nq, m, k, n, dt)
        a, b, w = _poison(a0, b0, w0, bounds)
        cplx = np.dtype(dt).kind == "c"
        alpha = np.complex128(1.25 + 0.5j) if cplx else np.complex128(1.25)
        for beta in (np.complex128(0.0), np.complex128(0.5 - 0.25j) if cplx else np.complex128(0.5)):
            tag = f"{name}/{np.dtype(dt).name}/beta{'0' if beta == 0 else 'c'}"
            ref = _reference(a0, b0, w0, bounds, c, alpha, beta)
            A, B, W, C, BD = (put(x) for x in (a, b, w, c, bounds))
            wa = jax.jit(lambda A, W: A * W[:, None, :])(A, W)
            got = {}
            got["device"] = jax.jit(lambda A, B, BD, W, C: dvc.active_local_device(
                A, B, BD, W, C if beta != 0 else None, alpha=alpha, beta=beta))(A, B, BD, W, C)
            if name == "mixed" and beta != 0:
                separate = jax.ffi.ffi_call(dvc._TARGET, jax.ShapeDtypeStruct(C.shape, C.dtype),
                                            vmap_method="sequential")
                got["device_separate"] = separate(
                    A, B, W, BD, C, nq=nq, m=m, k=k, n=n, weighted=1, conj_b=0,
                    alpha_re=float(alpha.real), alpha_im=float(alpha.imag),
                    beta_re=float(beta.real), beta_im=float(beta.imag),
                    cubin_dir=dvc._cache_dir()).block_until_ready()
                np.testing.assert_array_equal(np.asarray(C), c)
            Bc = put(np.conj(b))
            got["device_conj_b"] = jax.jit(lambda A, B, BD, W, C: dvc.active_local_device(
                A, B, BD, W, C if beta != 0 else None, alpha=alpha, beta=beta,
                conj_b=True))(A, Bc, BD, W, C)
            conj_bitwise[tag] = bool(np.array_equal(np.asarray(got["device_conj_b"]),
                                                    np.asarray(got["device"]), equal_nan=True))
            got["device_raw_unweighted"] = jax.jit(lambda X, B, BD, C: dvc.device_call(
                X, B, BD, None, C if beta != 0 else None, alpha=alpha, beta=beta))(wa, B, BD, C)
            if np.all(bounds == bounds[0]):
                got["device_1pair"] = jax.jit(lambda A, B, BD, W, C: dvc.device_call(
                    A, B, BD[:1], W, C if beta != 0 else None, alpha=alpha, beta=beta))(A, B, BD, W, C)
            got["interval"] = jax.jit(lambda A, B, BD, W, C: active_local_matmul(
                A, B, BD, W, C, alpha=alpha, beta=beta))(A, B, BD, W, C)
            pairs = np.asarray(bounds, np.int64).reshape(-1)
            got["prepared"] = jax.jit(lambda X, B, C: _prepared_native(
                X, B, C, active_bounds=pairs, alpha=alpha, beta=beta))(wa, B, C)
            ref_i = np.asarray(got["interval"])
            out[tag] = {k2: (_rel(v, ref), _rel(v, ref_i)) for k2, v in got.items()}
    # Dedicated large & edge-case float64 suite (d128 / d / d32, weighted/unweighted, beta=0 with
    # NaN-poisoned output buffer passed to _TARGET, beta=1 accumulate in-place & separate C_in).
    for name, (nq, m, k, n), bounds in F64_LARGE_CASES:
        rng = np.random.default_rng(20261222)
        a0, b0, w0, c = _operands(rng, nq, m, k, n, np.float64)
        a, b, w = _poison(a0, b0, w0, bounds)
        alpha = np.float64(1.25)
        A, B, W, C, BD = (put(x) for x in (a, b, w, c, bounds))
        wa = jax.jit(lambda A, W: A * W[:, None, :])(A, W)
        c_nan = put(np.full((nq, m, n), np.nan, dtype=np.float64))
        for beta in (np.float64(0.0), np.float64(1.0)):
            tag = f"{name}/float64/beta{'0' if beta == 0 else '1'}"
            ref = _reference(a0, b0, w0, bounds, c, alpha, beta)
            got = {}
            got["device"] = jax.jit(lambda A, B, BD, W, C: dvc.active_local_device(
                A, B, BD, W, C if beta != 0 else None, alpha=alpha, beta=beta))(A, B, BD, W, C)
            got["device_unweighted"] = jax.jit(lambda X, B, BD, C: dvc.device_call(
                X, B, BD, None, C if beta != 0 else None, alpha=alpha, beta=beta))(wa, B, BD, C)
            if beta == 0:
                # Pass NaN-poisoned C directly to _TARGET with beta=0 (verifies read_c==0 skips C_in).
                got["device_beta0_nan_c"] = jax.jit(lambda A, B, BD, W, C: dvc.device_call(
                    A, B, BD, W, C, alpha=alpha, beta=beta))(A, B, BD, W, c_nan)
                got["device_beta0_nan_c_unweighted"] = jax.jit(lambda X, B, BD, C: dvc.device_call(
                    X, B, BD, None, C, alpha=alpha, beta=beta))(wa, B, BD, c_nan)
            else:
                separate = jax.ffi.ffi_call(dvc._TARGET, jax.ShapeDtypeStruct(C.shape, C.dtype),
                                            vmap_method="sequential")
                got["device_separate"] = separate(
                    A, B, W, BD, C, nq=nq, m=m, k=k, n=n, weighted=1, conj_b=0,
                    alpha_re=float(alpha), alpha_im=0.0, beta_re=float(beta), beta_im=0.0,
                    cubin_dir=dvc._cache_dir()).block_until_ready()
                np.testing.assert_array_equal(np.asarray(C), c)
            got["device_conj_b"] = jax.jit(lambda A, B, BD, W, C: dvc.active_local_device(
                A, B, BD, W, C if beta != 0 else None, alpha=alpha, beta=beta,
                conj_b=True))(A, B, BD, W, C)
            conj_bitwise[tag] = bool(np.array_equal(np.asarray(got["device_conj_b"]),
                                                    np.asarray(got["device"]), equal_nan=True))
            out[tag] = {k2: (_rel(v, ref), _rel(v, ref)) for k2, v in got.items()}
    rng = np.random.default_rng(1)
    a, b, w, c = _operands(rng, NQ, M, K, N, np.complex128)
    A, B, W = (put(x) for x in (a, b, w))
    inval = {}
    for bad in ([-1, 4], [6, 3], [0, K + 1]):
        BD = np.array([bad] * NQ, np.int32)
        BD[1] = (2, 9)
        BD = put(BD)
        g = np.asarray(jax.jit(lambda A, B, BD, W: dvc.active_local_device(
            A, B, BD, W, alpha=np.complex128(1), beta=np.complex128(0)))(A, B, BD, W))
        inval[f"device{bad}"] = bool(np.all(np.isnan(g)))
        g = np.asarray(jax.jit(lambda A, B, BD, W, C: dvc.active_local_device(
            A, B, BD, W, C, alpha=np.complex128(1), beta=np.complex128(0.5)))(A, B, BD, W, put(c)))
        inval[f"device_withC{bad}"] = bool(np.all(np.isnan(g)))
    # Invalid bounds all-NaN contract on f64 d128 (5*8*8 = 320 >= 2*SM) for both beta=0 and beta=1.
    af, bf, wf, cf = _operands(rng, 5, 1024, 64, 1024, np.float64)
    Af, Bf, Wf, Cf = (put(x) for x in (af, bf, wf, cf))
    for bad in ([-1, 4], [10, 3], [0, 65]):
        BD = np.array([bad] * 5, np.int32)
        BD[0] = (0, 32)
        BD = put(BD)
        g = np.asarray(jax.jit(lambda A, B, BD, W: dvc.active_local_device(
            A, B, BD, W, alpha=np.float64(1.0), beta=np.float64(0.0)))(Af, Bf, BD, Wf))
        inval[f"device_f64_d128{bad}"] = bool(np.all(np.isnan(g)))
        g = np.asarray(jax.jit(lambda A, B, BD, W, C: dvc.active_local_device(
            A, B, BD, W, C, alpha=np.float64(1.0), beta=np.float64(1.0)))(Af, Bf, BD, Wf, Cf))
        inval[f"device_f64_d128_withC{bad}"] = bool(np.all(np.isnan(g)))
    for tag, v in conj_bitwise.items():
        inval[f"device_conj_b_bitwise {tag}"] = v
    return out, inval


def plan_cases(mesh, platform):
    """local_gemm_plan active_range / prepare_active_range: device vs interval."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from distrib_la import _active_local as al
    from distrib_la.matmul_plan import local_gemm_plan

    px, py = (mesh.shape[a] for a in ("x", "y"))
    nq, m, k, n = 16, 8 * px, 64, 8 * py
    rng = np.random.default_rng(5)
    a0, b0, w0, c = _operands(rng, nq, m, k, n, np.complex128)
    lo = rng.integers(0, 30, nq).astype(np.int32); lo[3] = 0
    hi = np.minimum(k, lo + rng.integers(0, 40, nq)).astype(np.int32); hi[3] = k; hi[7] = lo[7]
    bounds = np.stack([lo, hi], 1)
    a, b, w = _poison(a0, b0, w0, bounds)
    alpha, beta = np.complex128(0.75 - 0.5j), np.complex128(0.5 + 0.25j)
    ref = _reference(a0, b0, w0, bounds, c, alpha, beta)
    sa, sb, so = (NamedSharding(mesh, s) for s in (P(None, "x", None), P(None, None, "y"),
                                                   P(None, "x", "y")))
    glob = lambda x, s: jax.make_array_from_callback(x.shape, s, lambda idx: x[idx])
    row0 = al.ACTIVE_LOCAL_ROUTE[platform]
    res = {}
    try:
        for route in ("device", "interval"):
            al.ACTIVE_LOCAL_ROUTE[platform] = route
            plan = local_gemm_plan(mesh, m=m, k=k, n=n, nq=nq, dtype=jnp.complex128,
                                   alpha=alpha, beta=beta, enable_active_range=True)
            A, B = glob(a, sa), glob(b, sb)
            got = plan.active_range(A, B, jnp.asarray(lo), jnp.asarray(hi), glob(c, so),
                                    weights=jnp.asarray(w))
            prep = plan.prepare_active_range(lo.tolist(), hi.tolist())
            got_p = prep(A, B, glob(c, so), weights=jnp.asarray(w))
            got_cj = plan.active_range(A, glob(np.conj(b), sb), jnp.asarray(lo), jnp.asarray(hi),
                                       glob(c, so), weights=jnp.asarray(w), conj_b=True)
            for label, arr in ((route, got), (route + "_prepared", got_p),
                               (route + "_conj_b", got_cj)):
                res[label] = max(_rel(s.data, ref[s.index]) for s in arr.addressable_shards)
    finally:
        al.ACTIVE_LOCAL_ROUTE[platform] = row0
    return res


def timing(platform, reps=64, rounds=5):
    """Seconds per call of N chained calls inside ONE executable (one GCD)."""
    import time
    import jax
    import jax.numpy as jnp
    from distrib_la import _active_local_device as dvc
    from distrib_la._panel_matmul import _prepared_native

    dev = jax.local_devices()[0]
    out = {}
    one = np.complex128(1.0)
    shapes = dict(FE_SHAPES)
    shapes.update({f"{k2}_distinct": v for k2, v in FE_SHAPES.items()})
    shapes.update({f"{k2}_fullK": v for k2, v in FE_SHAPES.items()})
    for name, (nq, m, k, n) in shapes.items():
        rng = np.random.default_rng(3)
        a, b, w, c = _operands(rng, nq, m, k, n, np.complex128)
        bounds = _fe_bounds(rng, nq, k)
        if name.endswith("_distinct"):
            lo = rng.integers(0, k // 2, nq)
            bounds = np.stack([lo, np.minimum(k, lo + rng.integers(1, k // 2, nq))], 1).astype(np.int32)
        if name.endswith("_fullK"):
            bounds = np.array([[0, k]] * nq, np.int32)
        pairs = bounds.astype(np.int64).reshape(-1)
        A, B, W, C, BD = (jax.device_put(jnp.asarray(x), dev) for x in (a, b, w, c, bounds))
        small = np.complex128(1e-3)

        def chain(step, ew=0):
            def f(A, B, BD, W, C):
                for _ in range(reps):
                    A, B, BD, W, C = jax.lax.optimization_barrier((A, B, BD, W, C))
                    C = step(A, B, BD, W, C)
                    for _ in range(ew):
                        C = jax.lax.optimization_barrier(C * (1 + 1e-12) + 1e-30)
                return C
            return jax.jit(f)
        prep_step = lambda A, B, BD, W, C: _prepared_native(
            A, B, C, active_bounds=pairs, alpha=small, beta=one)
        dev_step = lambda A, B, BD, W, C: dvc.active_local_device(A, B, BD, W, C, alpha=small, beta=one)
        fns = {"prepared": chain(prep_step),
               "device": chain(dev_step),
               "device_unweighted": chain(lambda A, B, BD, W, C: dvc.device_call(
                   A, B, BD, None, C, alpha=small, beta=one)),
               "device+8ew": chain(dev_step, 8)}
        for label, f in fns.items():
            f(A, B, BD, W, C).block_until_ready()
            best = []
            for _ in range(rounds):
                t0 = time.perf_counter()
                f(A, B, BD, W, C).block_until_ready()
                best.append((time.perf_counter() - t0) / reps)
            out[f"{name}/{label}"] = (min(best), float(np.median(best)))
        live = float(np.mean(bounds[:, 1] - bounds[:, 0])) / k
        out[f"{name}/live_fraction"] = (live, live)
    return out


def main() -> int:
    stack = runtime.initialize_communicator_stack()
    import jax
    jax.config.update("jax_enable_x64", True)
    from ffi.gate import mesh_ffi_platform
    mesh = stack.mesh
    platform = mesh_ffi_platform(mesh)
    r = jax.process_index()
    if platform not in ("ROCM", "CUDA"):
        print(f"SKIP: needs a device mesh, got {platform}", flush=True)
        runtime.finalize_process(0)
        return 0
    bad = 0
    raw, inval = raw_cases(platform)
    for tag, d in raw.items():
        ok = all(np.isfinite(v) and v <= TOL for pair in d.values() for v in pair)
        bad += not ok
        print(f"r{r} {'ok  ' if ok else 'FAIL'} raw {tag}  " +
              "  ".join(f"{k2} {v[0]:.1e}/{v[1]:.1e}" for k2, v in d.items()), flush=True)
    for k2, v in inval.items():
        bad += not v
        print(f"r{r} {'ok  ' if v else 'FAIL'} invalid {k2}", flush=True)
    pl = plan_cases(mesh, platform)
    for k2, v in pl.items():
        ok = v <= TOL
        bad += not ok
        print(f"r{r} {'ok  ' if ok else 'FAIL'} plan {k2} {v:.1e}", flush=True)
    if "--time" in sys.argv:          # every rank (GATE cross_rank_compile_agreement)
        for k2, (t, med) in timing(platform).items():
            print(f"r{r} time {k2} min {t * 1e6:.1f} us  median {med * 1e6:.1f} us"
                  if not k2.endswith("live_fraction") else f"r{r} time {k2} {t:.3f}", flush=True)
    n = len(raw) + len(inval) + len(pl)
    print(f"r{r} ACTIVE_LOCAL_NATIVE_GATE {'PASS' if not bad else 'FAIL'} on {platform} "
          f"{tuple(mesh.devices.shape)}: {n - bad}/{n} (tol {TOL:g})", flush=True)
    rc = 1 if bad else 0
    runtime.finalize_process(rc)
    return rc


# ---- pytest: CPU checks -------------------------------------------------------------------

#: (target, family, family tol, legs besides ROCM whose tables also carry the target).
if __name__ == "__main__":
    sys.exit(main())
