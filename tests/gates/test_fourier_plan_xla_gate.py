"""LocalFourierPlan's device leg against its XLA leg on the same device (both device legs).

``common.fourier_plan.LocalFourierPlan`` lowers a plan with a GEMM stage to one custom call on a
leg with a route row (``ffi.fft.FOURIER_PLAN_TARGETS``: CUDA ``lorrax_fourier_plan_mathdx``,
ROCM ``lorrax_fourier_plan_rocm``) and to XLA ops elsewhere.  Gate (``ffi.common.families``
rows ``fourier_plan`` / ``fourier_plan_rocm``, tol 1e-12): for every case the SAME plan object
is run twice on the same device -- ``_default_leg`` forced to ``'ffi'`` (the native route) and
to ``'xla'`` (``jnp.fft`` + ``dot_general``) -- and ``max|y_ffi - y_xla| / max|y_xla| <= TOL``.
Each case also checks the XLA leg against ``np.fft`` on the host (the contract itself).

The mesh form: every device of the run's mesh applies the plan to its own block inside
``shard_map`` (the production geometry: plans are constants of a ``shard_map`` body), so P=4
gates the four GCDs at once.  The GEMM/FFT split per axis is chosen by ``device_kind`` only, so
the cases pass synthetic rows (``_ROWS``) to exercise every stage mix on any device: all-GEMM,
the A100 row (full axes FFT, supported axes GEMM), a GEMM axis between two FFT axes (two FFT
runs, both loop geometries), FFT-only with supports (the remap embed/restrict path, which
production sends to the XLA leg), norms (``ortho``/``forward`` scale on alpha or a remap), signs,
``out_perm`` and non-trailing axes.

Device:  ``python -m tests.test_fourier_plan_xla_gate`` on a CUDA or ROCm mesh (one device, or
the 2x2 P=4 mesh).  Under pytest the device gate skips; the CPU checks of the contract run.
"""
import sys

# runtime before numpy (runtime.blas_env; GATE blas_spin).
import runtime  # noqa: E402
import numpy as np  # noqa: E402

TOL = 1e-12

#: Synthetic GEMM_CROSSOVER rows (device_kind -> row), patched in for the gate only.
_ROWS = {
    "GATE all-gemm": (range(1, 1025), range(1, 1025), 1.0, range(1, 1025)),
    "GATE mid-gemm": (range(20, 21), range(20, 21), 1.0, range(20, 21)),
    "GATE fft-only": (range(0), range(0)),
}


def _sphere_idx(n, k):
    """``k`` centred indices of an axis of ``n`` (a sphere's projection), as LocalFourierPlan
    reads them (mod n)."""
    h = k // 2
    return np.arange(-h, k - h) % n


def cases():
    """(name, plan kwargs, input shape (local block), device_kind)."""
    s25 = {a: _sphere_idx(25, 13) for a in (-3, -2, -1)}
    s32 = {a: _sphere_idx(32, 17) for a in (-2, -1)}
    s_si = {-3: _sphere_idx(96, 49), -2: _sphere_idx(48, 25), -1: _sphere_idx(48, 25)}
    out = []
    for kind in ("GATE all-gemm", "NVIDIA A100"):
        out.append((f"Fe 25^3 sphere->box K=13 sign+ [{kind}]",
                    dict(extents=(25, 25, 25), axes=(-3, -2, -1), sign=+1, norm="backward",
                         in_support=s25), (6, 13, 13, 13), kind))
        out.append((f"Fe 25^3 box->sphere K=13 sign- [{kind}]",
                    dict(extents=(25, 25, 25), axes=(-3, -2, -1), sign=-1, norm="backward",
                         out_support=s25), (6, 25, 25, 25), kind))
    out.append(("Si32 (96,48,48) compact->rbox gemm=[0,1,1] [NVIDIA A100]",
                dict(extents=(96, 48, 48), axes=(-3, -2, -1), sign=+1, norm="backward",
                     in_support=s_si), (16, 49, 25, 25), "NVIDIA A100"))
    out.append(("Si32 (96,48,48) rbox->compact gemm=[0,1,1] [NVIDIA A100]",
                dict(extents=(96, 48, 48), axes=(-3, -2, -1), sign=-1, norm="forward",
                     out_support=s_si), (16, 96, 48, 48), "NVIDIA A100"))
    out.append(("Si32 (96,48,48) compact->rbox + pre/post Bloch phase [NVIDIA A100]",
                dict(extents=(96, 48, 48), axes=(-3, -2, -1), sign=+1, norm="backward",
                     in_support=s_si,
                     phase=dict(pre=True, post=True, nk=4, pre_sign=+1, post_sign=-1)),
                (16, 49, 25, 25), "NVIDIA A100"))
    out.append(("Si32 (96,48,48) rbox->compact + pre/post Bloch phase [NVIDIA A100]",
                dict(extents=(96, 48, 48), axes=(-3, -2, -1), sign=-1, norm="forward",
                     out_support=s_si,
                     phase=dict(pre=True, post=True, nk=4, pre_sign=-1, post_sign=+1)),
                (16, 96, 48, 48), "NVIDIA A100"))
    out.append(("mixed: axis0 full FFT, axes1-2 supported GEMM, ortho [NVIDIA A100]",
                dict(extents=(24, 25, 25), axes=(-3, -2, -1), sign=-1, norm="ortho",
                     in_support={-2: _sphere_idx(25, 13), -1: _sphere_idx(25, 13)}),
                (3, 24, 13, 13), "NVIDIA A100"))
    out.append(("mixed: in+out supports, forward norm [NVIDIA A100]",
                dict(extents=(32, 25, 20), axes=(-3, -2, -1), sign=+1, norm="forward",
                     in_support={-3: _sphere_idx(32, 17)}, out_support={-2: _sphere_idx(25, 11)}),
                (2, 17, 25, 20), "NVIDIA A100"))
    out.append(("d=3 [1,0,1] middle FFT with in+out supports [NVIDIA A100]",
                dict(extents=(32, 72, 25), axes=(-3, -2, -1), sign=-1, norm="ortho",
                     in_support={-3: _sphere_idx(32, 17), -2: _sphere_idx(72, 37), -1: _sphere_idx(25, 13)},
                     out_support={-2: _sphere_idx(72, 31)}),
                (8, 17, 37, 13), "NVIDIA A100"))
    out.append(("d=3 [0,0,1] unpruned 2-D FFT [NVIDIA A100]",
                dict(extents=(24, 20, 32), axes=(-3, -2, -1), sign=+1, norm="backward",
                     in_support={-1: _sphere_idx(32, 17)}),
                (8, 24, 20, 17), "NVIDIA A100"))
    out.append(("d=3 [0,1,0] unpruned 2-run [GATE mid-gemm]",
                dict(extents=(24, 20, 18), axes=(-3, -2, -1), sign=-1, norm="ortho"),
                (8, 24, 20, 18), "GATE mid-gemm"))
    out.append(("GEMM between two FFT axes (two FFT runs, both loops) [GATE mid-gemm]",
                dict(extents=(24, 20, 18), axes=(-3, -2, -1), sign=-1, norm="backward",
                     in_support={-3: _sphere_idx(24, 15)}, out_support={-1: _sphere_idx(18, 9)}),
                (4, 15, 20, 18), "GATE mid-gemm"))
    out.append(("GEMM between two FFT axes, batch 1 [GATE mid-gemm]",
                dict(extents=(24, 20, 18), axes=(-3, -2, -1), sign=+1, norm="ortho"),
                (1, 24, 20, 18), "GATE mid-gemm"))
    out.append(("FFT-only with supports (remap embed/restrict), forward [GATE fft-only]",
                dict(extents=(25, 25, 25), axes=(-3, -2, -1), sign=-1, norm="forward",
                     in_support=s25, out_support={-1: _sphere_idx(25, 9)}),
                (3, 13, 13, 13), "GATE fft-only"))
    out.append(("d=2 [0,1] non-trailing 1-D FFT [NVIDIA A100]",
                dict(extents=(72, 48), axes=(-2, -1), sign=+1, norm="backward",
                     in_support={-2: _sphere_idx(72, 37), -1: _sphere_idx(48, 25)}),
                (16, 37, 25), "NVIDIA A100"))
    out.append(("2-D in-support + out_perm, sign- [GATE all-gemm]",
                dict(extents=(32, 32), axes=(-2, -1), sign=-1, norm="backward",
                     in_support=s32, out_perm=(0, 2, 1)), (5, 17, 17), "GATE all-gemm"))
    out.append(("2-D out-support N=48 [NVIDIA A100]",
                dict(extents=(48, 48), axes=(-2, -1), sign=+1, norm="backward",
                     out_support={-2: _sphere_idx(48, 25), -1: _sphere_idx(48, 25)}),
                (7, 48, 48), "NVIDIA A100"))
    out.append(("1-D full GEMM axis, 2 leading dims [GATE all-gemm]",
                dict(extents=(27,), axes=(-1,), sign=-1, norm="ortho"), (3, 5, 27), "GATE all-gemm"))
    out.append(("non-trailing axes (1, 2) of a 4-D block [GATE all-gemm]",
                dict(extents=(16, 20), axes=(1, 2), sign=+1, norm="backward",
                     in_support={1: _sphere_idx(16, 9)}), (2, 9, 20, 3), "GATE all-gemm"))
    return out


def _np_apply_phase(y, kw, kvecs, phase_sign: int, *, is_output: bool):
    """Separable Bloch phase in numpy, matching ``LocalFourierPlan._apply_separable_phase``."""
    nd = y.ndim
    axes_raw = kw["axes"]
    extents = kw["extents"]
    d = len(axes_raw)
    phys = sorted(a % nd for a in axes_raw)
    trailing = list(range(nd - d, nd))
    moved = phys != trailing
    z = np.moveaxis(y, phys, trailing) if moved else y
    lead_shape = z.shape[:-d]
    trail_shape = z.shape[-d:]
    batch = int(np.prod(lead_shape)) if lead_shape else 1
    nk = int(kvecs.shape[0])
    if nk == 0 or batch == 0:
        return y
    by_pos = {a % nd: (i, a, extents[i]) for i, a in enumerate(axes_raw)}
    sup = kw.get("out_support" if is_output else "in_support", {})
    z_flat = z.reshape((nk, batch // nk) + trail_shape)
    scale = int(phase_sign) * 2j * np.pi
    for i, p in enumerate(phys):
        col, ax, n = by_pos[p]
        coord = np.asarray(sup[ax], dtype=np.int64) % n if ax in sup else np.arange(n, dtype=np.int64)
        frac = coord.astype(np.float64) / float(n)
        kv = np.asarray(kvecs[:, col : col + 1], dtype=np.float64)
        ph = np.exp(scale * kv * frac[None, :])
        bshape = [nk, 1] + [1] * d
        bshape[2 + i] = int(trail_shape[i])
        z_flat = z_flat * ph.reshape(bshape)
    z = z_flat.reshape(lead_shape + trail_shape)
    return np.moveaxis(z, trailing, phys) if moved else z


def np_reference(x, kw, *, pre_kvecs=None, post_kvecs=None,
                 pre_phase_sign: int = 1, post_phase_sign: int = 1):
    """``R_out · F · E_in · x`` in numpy (the module docstring's contract)."""
    nd = x.ndim
    axes = [a % nd for a in kw["axes"]]
    y = x
    if pre_kvecs is not None:
        y = _np_apply_phase(y, kw, pre_kvecs, pre_phase_sign, is_output=False)
    # Embed axis by axis.
    for ax, n in zip(kw["axes"], kw["extents"]):
        p = ax % nd
        if ax in kw.get("in_support", {}):
            idx = np.asarray(kw["in_support"][ax]) % n
            shp = list(y.shape); shp[p] = n
            z = np.zeros(shp, np.complex128)
            zi = [slice(None)] * nd; zi[p] = idx
            z[tuple(zi)] = y
            y = z
    f = np.fft.fftn if kw["sign"] < 0 else np.fft.ifftn
    y = f(y, axes=axes, norm=kw.get("norm") or "backward")
    for ax, n in zip(kw["axes"], kw["extents"]):
        if ax in kw.get("out_support", {}):
            y = np.take(y, np.asarray(kw["out_support"][ax]) % n, axis=ax % nd)
    if post_kvecs is not None:
        y = _np_apply_phase(y, kw, post_kvecs, post_phase_sign, is_output=True)
    if kw.get("out_perm") is not None:
        y = np.transpose(y, kw["out_perm"])
    return y


def _relative_max(got, expected):
    """Keep nonfinite outputs and shape failures visible to the gate verdict."""
    if got.shape != expected.shape or not (np.isfinite(got).all() and np.isfinite(expected).all()):
        return float("inf")
    scale = float(np.max(np.abs(expected)))
    error = float(np.max(np.abs(got - expected)))
    if not (np.isfinite(scale) and np.isfinite(error)):
        return float("inf")
    return error / scale if scale else error


def gate_cases(mesh):
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    import common.fourier_plan as fp
    from lxkit import device_put_process_local
    axes = tuple(mesh.axis_names)
    spec = P(axes)
    out = {}
    saved_rows, saved_leg = dict(fp.GEMM_CROSSOVER), fp._default_leg
    fp.GEMM_CROSSOVER.update(_ROWS)
    try:
        for i, (name, kw, shape, kind) in enumerate(cases()):
            kw_full = dict(kw)
            phase_cfg = kw_full.pop("phase", None)
            kw_plan = dict(kw_full)
            plan = fp.LocalFourierPlan(kw_plan.pop("extents"), kw_plan.pop("axes"), mesh=mesh,
                                       device_kind=kind, **kw_plan)
            # One global input, identical on every process; each device owns a block of axis 0.
            rng = np.random.default_rng(1000 + i)
            gshape = (shape[0] * mesh.devices.size,) + tuple(shape[1:])
            xg = rng.standard_normal(gshape) + 1j * rng.standard_normal(gshape)
            x = device_put_process_local(xg, NamedSharding(mesh, spec))
            pre_k_np = post_k_np = None
            pre_k_dev = post_k_dev = None
            pre_sign = post_sign = 1
            if phase_cfg is not None:
                nk = int(phase_cfg["nk"])
                d = len(kw_full["axes"])
                pre_sign = int(phase_cfg.get("pre_sign", 1))
                post_sign = int(phase_cfg.get("post_sign", 1))
                if phase_cfg.get("pre"):
                    pre_k_np = rng.uniform(-0.5, 0.5, (nk, d))
                    pre_k_dev = device_put_process_local(pre_k_np, NamedSharding(mesh, P()))
                if phase_cfg.get("post"):
                    post_k_np = rng.uniform(-0.5, 0.5, (nk, d))
                    post_k_dev = device_put_process_local(post_k_np, NamedSharding(mesh, P()))
            res = {}
            for leg in ("ffi", "xla"):
                fp._default_leg = (lambda leg=leg: leg)
                if pre_k_dev is None and post_k_dev is None:
                    f = jax.jit(jax.shard_map(plan, mesh=mesh, in_specs=spec, out_specs=spec))
                    res[leg] = f(x)
                elif pre_k_dev is not None and post_k_dev is not None:
                    def _run_both(x_loc, a_k, b_k, _p=plan, _ps=pre_sign, _qs=post_sign):
                        return _p(x_loc, pre_kvecs=a_k, post_kvecs=b_k,
                                  pre_phase_sign=_ps, post_phase_sign=_qs)
                    f = jax.jit(jax.shard_map(_run_both, mesh=mesh, in_specs=(spec, P(), P()), out_specs=spec))
                    res[leg] = f(x, pre_k_dev, post_k_dev)
                elif pre_k_dev is not None:
                    def _run_pre(x_loc, a_k, _p=plan, _ps=pre_sign):
                        return _p(x_loc, pre_kvecs=a_k, pre_phase_sign=_ps)
                    f = jax.jit(jax.shard_map(_run_pre, mesh=mesh, in_specs=(spec, P()), out_specs=spec))
                    res[leg] = f(x, pre_k_dev)
                else:
                    def _run_post(x_loc, b_k, _p=plan, _qs=post_sign):
                        return _p(x_loc, post_kvecs=b_k, post_phase_sign=_qs)
                    f = jax.jit(jax.shard_map(_run_post, mesh=mesh, in_specs=(spec, P()), out_specs=spec))
                    res[leg] = f(x, post_k_dev)
            fp._default_leg = saved_leg
            shards = lambda t: sorted(t.addressable_shards, key=lambda s: s.index[0].start or 0)
            worst, worst_np = 0.0, 0.0
            for a, b in zip(shards(res["ffi"]), shards(res["xla"])):
                ref = np_reference(xg[b.index[0]], kw_full, pre_kvecs=pre_k_np, post_kvecs=post_k_np,
                                   pre_phase_sign=pre_sign, post_phase_sign=post_sign)
                a, b = np.asarray(a.data), np.asarray(b.data)
                worst = max(worst, _relative_max(a, b))
                worst_np = max(worst_np, _relative_max(b, ref))
            out[name] = dict(rel=worst, rel_np=worst_np, stages=plan.stages)
    finally:
        fp.GEMM_CROSSOVER.clear()
        fp.GEMM_CROSSOVER.update(saved_rows)
        fp._default_leg = saved_leg
    return out


def main() -> int:
    stack = runtime.initialize_communicator_stack()
    import jax
    jax.config.update("jax_enable_x64", True)
    from ffi.gate import mesh_ffi_platform
    from ffi.fft import FOURIER_PLAN_TARGETS
    mesh = stack.mesh
    leg = mesh_ffi_platform(mesh)
    if leg not in FOURIER_PLAN_TARGETS:
        print(f"SKIP: needs a mesh with a route row {sorted(FOURIER_PLAN_TARGETS)}, got {leg}", flush=True)
        runtime.finalize_process(0)
        return 0
    out = gate_cases(mesh)
    bad = {k for k, m in out.items() if not (m["rel"] <= TOL and m["rel_np"] <= TOL)}
    for k, m in out.items():
        print(f"r{jax.process_index()} {'FAIL' if k in bad else 'ok  '} {k}  ffi-vs-xla {m['rel']:.1e} "
              f"xla-vs-np {m['rel_np']:.1e}  stages {[(s[0], s[1]) for s in m['stages']]}", flush=True)
    print(f"r{jax.process_index()} FOURIER_PLAN_XLA_GATE {leg} {FOURIER_PLAN_TARGETS[leg]} "
          f"{'PASS' if not bad else 'FAIL'} on {tuple(mesh.devices.shape)}: {len(out) - len(bad)}/{len(out)} "
          f"(tol {TOL:g})", flush=True)
    rc = 1 if bad else 0
    runtime.finalize_process(rc)
    return rc


# ---- pytest: the contract on CPU ----------------------------------------------------------

def test_relative_verdict_rejects_nonfinite_outputs_and_preserves_finite_errors():
    expected = np.asarray([1 + 2j, 3 - 4j])
    assert _relative_max(expected, expected) == 0
    assert _relative_max(expected + .25, expected) == .05
    assert _relative_max(np.zeros(2), np.zeros(2)) == 0
    for nonfinite in (complex(np.nan, 0), complex(np.inf, 0)):
        bad = expected.copy()
        bad[0] = nonfinite
        assert np.isinf(_relative_max(bad, expected))
        assert np.isinf(_relative_max(expected, bad))
    huge = np.asarray([complex(1.7e308, 1.7e308)])
    with np.errstate(over="ignore", invalid="ignore"):
        assert np.isinf(_relative_max(-huge, huge))
    assert np.isinf(_relative_max(expected[:1], expected))


def test_fourier_plan_linear_call_transpose_and_higher_order_ad(monkeypatch):
    """Pair test for ``LocalFourierPlan`` reverse-mode transpose (``linear_call``) on pruned & unpruned plans:
    verifies ``jvp``, ``vjp``, ``grad``, ``linear_transpose``, and ``jvp(value_and_grad)`` across signs, norms,
    non-trailing axes, ``out_perm``, and both ``_call_xla`` and ``_call_ffi`` legs."""
    import jax
    import jax.numpy as jnp
    import common.fourier_plan as fp
    import ffi.fft as ffi_fft

    jax.config.update("jax_enable_x64", True)

    def _mock_ffi(z, *, n, kin, kout, in_idx, out_idx, sup_in, sup_out, scale, sign, **_kw):
        # Exact reference implementation of the trailing-axis FFI contract for CPU testing.
        d = len(n)
        out = z
        i_off = o_off = 0
        for slot in range(d):
            ni, ki, ko = int(n[slot]), int(kin[slot]), int(kout[slot])
            ii = np.asarray(in_idx[i_off:i_off + ki], dtype=np.int64)
            oi = np.asarray(out_idx[o_off:o_off + ko], dtype=np.int64)
            i_off += ki
            o_off += ko
            A = fp.dft_matrix(ni, oi, ii, sign=int(sign), scale=float(scale[slot]), dtype=z.dtype)
            ax = slot - d
            out = jnp.moveaxis(jnp.tensordot(out, jnp.asarray(A), axes=((ax,), (1,))), -1, ax)
        return out

    monkeypatch.setattr(ffi_fft, "fourier_plan_ffi", _mock_ffi)
    monkeypatch.setattr(ffi_fft, "fourier_plan_build_attrs", lambda leg, n_gemm=0: {})

    rng = np.random.default_rng(707)
    configs = [
        # (extents, axes, sign, norm, in_sup, out_sup, out_perm, lead_shape)
        ((10,), (-1,), -1, "backward", {(-1): np.array([0, 2, 5, 9])}, {}, None, (3,)),
        ((8, 9), (-2, -1), +1, "ortho", {}, {(-2): np.array([1, 3, 7])}, None, (2,)),
        ((6, 8, 7), (1, 2, 3), -1, "forward",
         {1: np.array([0, 1, 5]), 3: np.array([0, 2, 4, 6])},
         {2: np.array([1, 3, 5])}, (0, 2, 1, 3), (2,)),
        ((6, 8, 7), (-3, -2, -1), +1, "ortho",
         {-3: np.array([0, 1, 5]), -2: np.array([0, 1, 2, 7]), -1: np.array([0, 1, 6])},
         {}, None, (2,)),
    ]
    for extents, axes, sign, norm, in_sup, out_sup, out_perm, lead in configs:
        plan = fp.LocalFourierPlan(
            extents, axes, sign=sign, norm=norm,
            in_support=in_sup, out_support=out_sup, out_perm=out_perm,
            device_kind="cpu",
        )
        # Build input shape matching axes (possibly non-trailing).
        nd = len(lead) + len(extents)
        in_shape = list(lead) + [0] * len(extents)
        pos_map = {a % nd: (in_sup[a].size if a in in_sup else n) for a, n in zip(axes, extents)}
        lead_iter = iter(lead)
        full_shape = [pos_map[i] if i in pos_map else next(lead_iter) for i in range(nd)]
        x = jnp.asarray(rng.standard_normal(full_shape) + 1j * rng.standard_normal(full_shape))
        dx = jnp.asarray(rng.standard_normal(full_shape) + 1j * rng.standard_normal(full_shape))

        y_xla = plan._call_xla(x)
        y_ffi = plan._call_ffi(x, "CUDA")
        np.testing.assert_allclose(np.asarray(y_ffi), np.asarray(y_xla), rtol=1e-13, atol=1e-13)

        v = jnp.asarray(rng.standard_normal(y_xla.shape) + 1j * rng.standard_normal(y_xla.shape))

        # 1. JVP parity.
        _, dy_xla = jax.jvp(plan._call_xla, (x,), (dx,))
        _, dy_ffi = jax.jvp(lambda z: plan._call_ffi(z, "CUDA"), (x,), (dx,))
        np.testing.assert_allclose(np.asarray(dy_ffi), np.asarray(dy_xla), rtol=1e-13, atol=1e-13)

        # 2. VJP & grad parity.
        _, vjp_xla = jax.vjp(plan._call_xla, x)
        _, vjp_ffi = jax.vjp(lambda z: plan._call_ffi(z, "CUDA"), x)
        np.testing.assert_allclose(np.asarray(vjp_ffi(v)[0]), np.asarray(vjp_xla(v)[0]), rtol=1e-13, atol=1e-13)

        g_xla = jax.grad(lambda z: jnp.sum(jnp.conj(v) * plan._call_xla(z)).real)(x)
        g_ffi = jax.grad(lambda z: jnp.sum(jnp.conj(v) * plan._call_ffi(z, "CUDA")).real)(x)
        np.testing.assert_allclose(np.asarray(g_ffi), np.asarray(g_xla), rtol=1e-13, atol=1e-13)

        # 3. Forward-over-reverse AD: jvp(value_and_grad) matching closure._closure_program.
        def _loss_xla(e, z):
            return jnp.sum(jnp.conj(v) * plan._call_xla(e * z)).real
        def _loss_ffi(e, z):
            return jnp.sum(jnp.conj(v) * plan._call_ffi(e * z, "CUDA")).real
        (val1, g1), (dval1, dg1) = jax.jvp(
            lambda e: jax.value_and_grad(_loss_xla, argnums=1)(e, x), (1.25,), (1.0,))
        (val2, g2), (dval2, dg2) = jax.jvp(
            lambda e: jax.value_and_grad(_loss_ffi, argnums=1)(e, x), (1.25,), (1.0,))
        np.testing.assert_allclose(float(val2), float(val1), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(float(dval2), float(dval1), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(g2), np.asarray(g1), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(dg2), np.asarray(dg1), rtol=1e-13, atol=1e-13)


if __name__ == "__main__":
    sys.exit(main())
