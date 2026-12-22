"""The BSE outer-product load with its fused decode against the XLA reference on the same device.

``ffi.fft.make_local_kconv_klead_outer_decode`` is the BSE W term's whole rank-local work
(``bse.bse_stack_matvec``, route ``fused``): A[t, k, c, b, nu] = sum_{a, mu} conj(Pc) U with
U = ifft_k( W_R . fft_k(sum_K L R) ) never stored.  Each case builds the factory twice on the
same device, once by default (the mathdx DMMA decode kernel on CUDA) and once inside
``ffi.fft.xla_reference()`` (the outer conv + an XLA einsum decode), applies both to the same
random operands and requires ``max|a - b| <= TOL * max|b|``.

The cases cover the decode kernel's three modes (``select_reg_mode``: one lane per box for
N_k <= 8, warp-shuffle registers for power-of-two axes up to 8, the shared-memory transform
otherwise), one and two spinor components on each leg, real and complex ``W_R``, and one, two
and three trials, so both the register-blocked trial pairs and the odd single trial run.  The
"wide" cases give each block several 8-wide x tiles (many y tiles keep the planner at one x
group per block), so the single-trial pair on (xb, xb + 1) runs on both thread groups: with
per-group V tiles (``LRX_VSTAGE = 2``, the small non-power-of-two grids such as 3x3x1) that
path deadlocked before 2026-12-08 (``WaitVBoth::own``).  A case that does not return within
``WATCHDOG_S`` ends the process with a traceback (``faulthandler``), so a deadlock fails the
gate instead of hanging it.

CUDA: four ranks, one GPU each, every rank runs every case on its own device (no collectives):
``srun -n 4 ... python3 tests/gates/test_kconv_outer_decode_gate.py``.  Under pytest it skips.
"""
import faulthandler
import sys

TOL = 1e-12
WATCHDOG_S = 120
#: (name, k grid, n_c, K, n_s, mx, my, trials, W dtype, conj_r)
CASES = (
    ("1lane 2x2x1",          (2, 2, 1), 64, 64, 1, 37, 21, 3, "f64", True),
    ("shfl 4x4x1",           (4, 4, 1), 16, 12, 1, 37, 21, 3, "f64", True),
    ("fusedx 3x3x1 c64",     (3, 3, 1), 64, 64, 1, 37, 21, 3, "f64", True),
    ("fusedx 3x3x1 c8",      (3, 3, 1), 8, 8, 1, 37, 21, 3, "f64", False),
    ("fusedx 3x3x1 spinor",  (3, 3, 1), 16, 16, 2, 37, 21, 2, "c128", True),
    ("fusedx 3x3x2",         (3, 3, 2), 16, 12, 1, 29, 21, 1, "f64", True),
    ("wide fusedx 3x3x1 t1", (3, 3, 1), 64, 64, 1, 37, 3600, 1, "f64", True),
    ("wide fusedx 3x3x1 t2", (3, 3, 1), 64, 64, 1, 37, 3600, 2, "f64", True),
    ("wide fusedx 3x3x1 t3", (3, 3, 1), 8, 8, 1, 37, 3600, 3, "f64", True),
    ("wide fusedx 6x6x1",    (6, 6, 1), 16, 16, 1, 37, 3600, 1, "f64", True),
    ("wide shfl 4x4x1",      (4, 4, 1), 64, 64, 1, 37, 3600, 1, "f64", True),
    # W47 dual-cluster in-kernel c_blk chunking: 4x4x4 & 8x8x1 nc >= 20, tail chunks, bt=1/4/8, conj_r=0/1.
    ("cblk 4x4x4 nc24 t1",   (4, 4, 4), 24, 12, 1, 37, 21, 1, "f64", True),
    ("cblk 4x4x4 nc32 t4",   (4, 4, 4), 32, 12, 1, 37, 21, 4, "f64", True),
    ("cblk 4x4x4 nc32 c0",   (4, 4, 4), 32, 8,  2, 29, 19, 4, "c128", False),
    ("cblk 4x4x4 nc48 t8",   (4, 4, 4), 48, 8,  1, 29, 21, 8, "f64", True),
    ("cblk 4x4x4 odd nc20",  (4, 4, 4), 20, 8,  1, 37, 21, 1, "f64", False),
    ("cblk 4x4x4 odd nc28",  (4, 4, 4), 28, 8,  1, 29, 21, 4, "f64", True),
    ("cblk 4x4x4 odd nc36",  (4, 4, 4), 36, 8,  1, 29, 21, 8, "f64", True),
    ("cblk 8x8x1 nc24 t1",   (8, 8, 1), 24, 12, 1, 37, 21, 1, "f64", True),
    ("cblk 8x8x1 nc32 t4",   (8, 8, 1), 32, 8,  1, 29, 21, 4, "f64", False),
    ("cblk 8x8x1 nc32 t8",   (8, 8, 1), 32, 8,  2, 29, 19, 8, "c128", True),
    ("wide cblk 4x4x4 nc32", (4, 4, 4), 32, 8,  1, 37, 1024, 4, "f64", True),
)


def _operands(key, kg, n_c, kr, ns, mx, my, bt, w_dtype):
    """Random legs in the matvec's layouts: L ([bt,] nk, a, mx, K), R (nk, K, b, my),
    W_R (mx, my, nk) k-minor, Pc (nk, n_c, a, mx)."""
    import jax
    import jax.numpy as jnp
    nk = kg[0] * kg[1] * kg[2]
    ks = jax.random.split(key, 5)

    def cplx(k, shape):
        a, b = jax.random.split(k)
        return (jax.random.normal(a, shape, jnp.float64)
                + 1j * jax.random.normal(b, shape, jnp.float64)).astype(jnp.complex128)

    L = cplx(ks[0], (bt, nk, ns, mx, kr))
    R = cplx(ks[1], (nk, kr, ns, my))
    W = (jax.random.normal(ks[2], (mx, my, nk), jnp.float64) if w_dtype == "f64"
         else cplx(ks[2], (mx, my, nk)))
    pc = cplx(ks[3], (nk, n_c, ns, mx))
    return L, R, W, pc


def run_cases(mesh):
    import jax
    import numpy as np
    from ffi import fft as F
    out = {}
    for name, kg, n_c, kr, ns, mx, my, bt, w_dtype, conj_r in CASES:
        why = F.klead_outer_decode_refusal(mesh, kg, n_c)
        if why is not None:
            out[name] = (float("nan"), f"refused: {why}")
            continue
        prep, apply = F.make_local_kconv_klead_outer_decode(mesh, kg, norm="ortho")
        with F.xla_reference():
            prep_x, apply_x = F.make_local_kconv_klead_outer_decode(mesh, kg, norm="ortho")
        L, R, W, pc = _operands(jax.random.PRNGKey(len(out) + 7), kg, n_c, kr, ns, mx, my, bt, w_dtype)
        faulthandler.dump_traceback_later(WATCHDOG_S, exit=True)
        got = jax.jit(lambda L, R, W, pc: apply(L, R, W, prep(pc), conj_r=conj_r))(L, R, W, pc)
        got = np.asarray(jax.device_get(got))
        faulthandler.cancel_dump_traceback_later()
        ref = jax.jit(lambda L, R, W, pc: apply_x(L, R, W, prep_x(pc), conj_r=conj_r))(L, R, W, pc)
        ref = np.asarray(jax.device_get(ref))
        if got.shape != ref.shape or not np.isfinite(got).all():
            out[name] = (float("inf"), f"shape {got.shape} vs {ref.shape} or non-finite")
            continue
        out[name] = (float(np.max(np.abs(got - ref)) / np.max(np.abs(ref))), "")
    return out


def main() -> int:
    import runtime
    stack = runtime.initialize_communicator_stack()
    import jax
    from ffi import fft as F
    mesh = stack.mesh
    backend = F.kconv_backend(mesh, (3, 3, 1))
    if backend != "mathdx":
        print(f"SKIP: the fused decode kernel is the CUDA mathdx route; backend here is {backend}",
              flush=True)
        runtime.finalize_process(0)
        return 0
    out = run_cases(mesh)
    bad = {k for k, (v, _) in out.items() if not v <= TOL}
    if jax.process_index() == 0:
        for k, (v, note) in out.items():
            print(f"{'ok  ' if k not in bad else 'FAIL'} {k:24s} rel {v:.3e} {note}", flush=True)
        print(f"KCONV_OUTER_DECODE_GATE {'PASS' if not bad else 'FAIL'} (mathdx vs xla): "
              f"{len(out) - len(bad)}/{len(out)} cases within {TOL:g}", flush=True)
    rc = 1 if bad else 0
    runtime.finalize_process(rc)
    return rc


def test_kconv_outer_decode_gate():
    import pytest
    pytest.skip("GPU gate: run as a script on four ranks (module docstring)")


if __name__ == "__main__":
    sys.exit(main())
