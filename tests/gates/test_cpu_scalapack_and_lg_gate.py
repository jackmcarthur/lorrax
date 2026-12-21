"""P=4 CPU-MPI compute-node gate for ScaLAPACK distributed LA and host OpenMP ``lg_project``.

Standalone compute-node gate matching ``tests/gates/test_kdft_*_gate.py`` and
``tests/gates/test_distrib_la_elpa_gate.py``:

    srun -N 1 -n 4 ... python3 -u -m tests.gates.test_cpu_scalapack_and_lg_gate

Checks:
1. ``liblorrax_ffi_host.so`` loads cleanly and exports all required CPU targets:
   ``lorrax_scalapack_eigh``, ``lorrax_scalapack_batched_solve_lu_factors``,
   and ``lorrax_lg_project``.
2. Live ``P=4`` (``2x2`` mesh) ScaLAPACK distributed ``eigh`` (``float64`` and
   ``complex128``, ``n=256, 512``) against NumPy ``np.linalg.eigh`` oracle:
   eigenvalue error, residual ``||A Z - Z diag(W)|| / ||A||``, and orthogonality
   ``||Z^H Z - I||`` all ``< 1e-12``.
3. Live ``P=4`` (``2x2`` mesh) ScaLAPACK distributed ``solve_lu`` (``float64``
   and ``complex128``, ``n=256``, ``nrhs=32``) against NumPy ``np.linalg.solve``
   oracle: relative solution error and residual both ``< 1e-11``.
4. Live host OpenMP ``ffi.lg_project.lg_project_local`` (``partner_transposed``
   ``False`` and ``True``, plus ``skip_wt`` bit 3 across modes ``0..5``) against
   an exact pure-Python/NumPy reference on every mesh rank (``rel_err < 1e-13``).
"""
from __future__ import annotations

import argparse
import sys

TOL_EIGH = 1e-12
TOL_SOLVE_LU = 1e-11
TOL_LG_PROJECT = 1e-13

REQUIRED_HOST_TARGETS = (
    "lorrax_scalapack_eigh",
    "lorrax_scalapack_batched_solve_lu_factors",
    "lorrax_lg_project",
)


def _herm_stack(nq: int, n: int, dtype, seed: int):
    """Deterministic Hermitian/symmetric matrix stack ``(nq, n, n)``."""
    import numpy as np

    rng = np.random.default_rng(seed)
    g = rng.standard_normal((nq, n, n))
    if np.dtype(dtype).kind == "c":
        g = g + 1j * rng.standard_normal((nq, n, n))
    gt = np.swapaxes(np.conj(g), -1, -2)
    return ((g + gt) / np.sqrt(2.0 * n)).astype(dtype)


def _nonsing_system(nq: int, n: int, nrhs: int, dtype, seed: int):
    """Well-conditioned general linear system ``A (nq, n, n)``, ``B (nq, n, nrhs)``."""
    import numpy as np

    rng = np.random.default_rng(seed)
    a = rng.standard_normal((nq, n, n))
    b = rng.standard_normal((nq, n, nrhs))
    if np.dtype(dtype).kind == "c":
        a = a + 1j * rng.standard_normal((nq, n, n))
        b = b + 1j * rng.standard_normal((nq, n, nrhs))
    eye = np.eye(n, dtype=dtype)[None, :, :]
    a = (a / np.sqrt(float(n)) + 4.0 * eye).astype(dtype)
    b = b.astype(dtype)
    return a, b


def _lg_project_reference(
    plus,
    partner,
    x_rank: int,
    y_rank: int,
    local_x,
    local_y,
    wraps,
    op_offsets,
    op_ids,
    op_anti,
    parent_mode,
    parent_scale,
    q_frac,
    q2_int,
    *,
    partner_transposed: bool = False,
):
    """Exact pure-Python/NumPy reference for ``lorrax_lg_project`` (modes 0..5 + skip_wt bit 3)."""
    import numpy as np

    b_cnt, ml, nl = plus.shape
    w_out = np.zeros_like(plus)
    wt_out = np.zeros_like(plus)
    r_base = x_rank * ml
    c_base = y_rank * nl
    diag = x_rank == y_rank

    for p in range(b_cnt):
        raw_mode = int(parent_mode[p])
        mode = raw_mode & 7
        skip_wt = (raw_mode & 8) != 0
        scale = float(parent_scale[p])
        p_plus = plus[p]
        if partner_transposed:
            p_part = p_plus.T if diag else partner[p].T
        else:
            p_part = partner[p]

        if mode == 3:
            w_out[p] = p_plus
            if not skip_wt:
                wt_out[p] = p_part
            continue
        if mode == 5:
            avg = 0.5 * (p_plus + p_part)
            w_out[p] = avg
            if not skip_wt:
                wt_out[p] = avg
            continue

        lo, hi = int(op_offsets[p]), int(op_offsets[p + 1])
        if mode in (1, 2):
            acc = np.zeros((ml, nl), dtype=plus.dtype)
            for idx in range(lo, hi):
                op = int(op_ids[idx])
                sx = local_x[op, r_base:r_base + ml]
                sy = local_y[op, c_base:c_base + nl]
                gathered = p_plus[sx[:, None], sy[None, :]] + p_part[sx[:, None], sy[None, :]]
                if mode == 1:
                    wx = wraps[op, r_base:r_base + ml]
                    wy = wraps[op, c_base:c_base + nl]
                    par = ((wx[:, None, :] - wy[None, :, :]) @ q2_int[p]) & 1
                    sign = np.where(par != 0, -1.0, 1.0)
                    acc = acc + sign * gathered
                else:
                    acc = acc + gathered
            w_out[p] = (scale * acc).astype(plus.dtype)
            if not skip_wt:
                wt_out[p] = w_out[p]
            continue

        acc_w = np.zeros((ml, nl), dtype=plus.dtype)
        acc_wt = np.zeros((ml, nl), dtype=plus.dtype)
        qf = q_frac[p]
        for idx in range(lo, hi):
            op = int(op_ids[idx])
            anti = int(op_anti[idx]) != 0
            sx = local_x[op, r_base:r_base + ml]
            sy = local_y[op, c_base:c_base + nl]
            wx = wraps[op, r_base:r_base + ml].astype(np.float64)
            wy = wraps[op, c_base:c_base + nl].astype(np.float64)
            angle = 2.0 * np.pi * np.einsum("i,mni->mn", qf, wx[:, None, :] - wy[None, :, :])
            ph = np.exp(1j * angle).astype(plus.dtype)
            ph_w = np.conj(ph) if anti else ph
            src_w = p_part if anti else p_plus
            acc_w = acc_w + ph_w * src_w[sx[:, None], sy[None, :]]
            if not (skip_wt and mode == 0):
                ph_wt = ph if anti else np.conj(ph)
                src_wt = p_plus if anti else p_part
                acc_wt = acc_wt + ph_wt * src_wt[sx[:, None], sy[None, :]]
        if mode == 4:
            avg = (0.5 * scale) * (acc_w + acc_wt)
            w_out[p] = avg.astype(plus.dtype)
            if not skip_wt:
                wt_out[p] = w_out[p]
        else:
            w_out[p] = (scale * acc_w).astype(plus.dtype)
            if not skip_wt:
                wt_out[p] = (scale * acc_wt).astype(plus.dtype)

    return w_out, wt_out


def _make_lg_inputs(*, ml: int, nl: int, px: int, py: int, seed: int):
    """Build synthetic shard-local CSR tables covering modes 0..5."""
    import numpy as np

    rng = np.random.default_rng(seed)
    b_cnt = 6
    n_ops = 5
    m_glob = max(px * ml, py * nl)
    plus = (rng.normal(size=(b_cnt, ml, nl)) + 1j * rng.normal(size=(b_cnt, ml, nl))).astype(np.complex128)
    partner = (rng.normal(size=(b_cnt, ml, nl)) + 1j * rng.normal(size=(b_cnt, ml, nl))).astype(np.complex128)
    local_x = np.zeros((n_ops, m_glob), dtype=np.int32)
    local_y = np.zeros((n_ops, m_glob), dtype=np.int32)
    for op in range(n_ops):
        for r in range(px):
            local_x[op, r * ml:(r + 1) * ml] = rng.permutation(ml)
        for c in range(py):
            local_y[op, c * nl:(c + 1) * nl] = rng.permutation(nl)
    wraps = rng.integers(-2, 3, size=(n_ops, m_glob, 3), dtype=np.int32)
    parent_mode = np.array([0, 1, 2, 3, 4, 5], dtype=np.int32)
    op_offsets = np.array([0, 3, 6, 9, 9, 12, 12], dtype=np.int32)
    op_ids = np.array([0, 1, 2, 1, 2, 3, 0, 3, 4, 1, 3, 4], dtype=np.int32)
    op_anti = np.array([0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0], dtype=np.int32)
    parent_scale = np.array([1.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0, 1.0, 1.0 / 3.0, 1.0], dtype=np.float64)
    q_frac = np.array(
        [
            [0.25, 0.125, -0.375],
            [0.5, 0.0, 0.5],
            [0.0, 0.0, 0.0],
            [0.1, 0.2, 0.3],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    q2_int = np.rint(2.0 * q_frac).astype(np.int32)
    return (
        plus, partner, local_x, local_y, wraps, op_offsets, op_ids, op_anti,
        parent_mode, parent_scale, q_frac, q2_int,
    )


def verify_host_targets() -> str:
    """Ensure ``liblorrax_ffi_host.so`` loaded cleanly with all required CPU targets."""
    from ffi.common import ffi_loader

    ffi_loader.get_lib("cpu")
    lib_path = str(ffi_loader.loaded_lib_path("cpu") or "<unknown>")
    missing = []
    for target in REQUIRED_HOST_TARGETS:
        ok, why = ffi_loader.probe_target(target, "cpu")
        if not ok:
            missing.append(f"{target} ({why})")
    if missing:
        raise RuntimeError(
            "GATE cpu-ffi-targets: got missing host FFI target(s) "
            f"{', '.join(missing)} from {lib_path}; want all of "
            f"{list(REQUIRED_HOST_TARGETS)}; fix: rebuild liblorrax_ffi_host.so "
            "with MPI/ScaLAPACK enabled (scripts/build_ffi.sh --leg host --mpi on)."
        )
    return lib_path


def gate_cases(
    mesh,
    *,
    eigh_sizes: tuple[int, ...] = (256, 512),
    lu_n: int = 256,
    lu_nrhs: int = 32,
) -> dict[str, dict[str, float]]:
    """Run all ScaLAPACK ``eigh``/``solve_lu`` and host ``lg_project_local`` checks."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import multihost_utils
    from jax.sharding import NamedSharding, PartitionSpec as P
    import numpy as np
    from distrib_la import _scalapack
    from ffi import lg_project as lg_ffi

    verify_host_targets()

    px = int(mesh.shape["x"])
    py = int(mesh.shape["y"])
    face3 = NamedSharding(mesh, P(None, "x", "y"))
    out: dict[str, dict[str, float]] = {}

    # 1. ScaLAPACK distributed eigh: f64 & c128, n in (256, 512)
    nq_eigh = 2
    for dtype in (np.float64, np.complex128):
        for n in eigh_sizes:
            a_np = _herm_stack(nq_eigh, n, dtype, seed=1000 + n + (7 if dtype is np.complex128 else 0))
            a_sharded = jax.make_array_from_callback(a_np.shape, face3, lambda idx, arr=a_np: arr[idx])
            w_sharded, z_sharded = _scalapack.batched_distributed_eigh(a_sharded, mesh=mesh)
            w_got = np.asarray(multihost_utils.process_allgather(w_sharded, tiled=True))
            z_got = np.asarray(multihost_utils.process_allgather(z_sharded, tiled=True))
            dw_max = 0.0
            res_max = 0.0
            orth_max = 0.0
            eye_n = np.eye(n, dtype=dtype)
            for q in range(nq_eigh):
                scale = float(np.max(np.abs(a_np[q])))
                w_ref = np.linalg.eigvalsh(a_np[q])
                dw_max = max(dw_max, float(np.max(np.abs(w_got[q] - w_ref))) / scale)
                res = a_np[q] @ z_got[q] - z_got[q] * w_got[q][None, :]
                res_max = max(res_max, float(np.max(np.abs(res))) / scale)
                orth = np.conj(z_got[q].T) @ z_got[q] - eye_n
                orth_max = max(orth_max, float(np.max(np.abs(orth))))
            rel_err = max(dw_max, res_max, orth_max)
            out[f"scalapack eigh {np.dtype(dtype).name} n={n}"] = {
                "rel_err": rel_err,
                "dw": dw_max,
                "res": res_max,
                "orth": orth_max,
                "tol": TOL_EIGH,
            }

    # 2. ScaLAPACK distributed solve_lu: f64 & c128, n=256, nrhs=32
    nq_lu = 2
    for dtype in (np.float64, np.complex128):
        for donate in (False, True):
            a_np, b_np = _nonsing_system(
                nq_lu, lu_n, lu_nrhs, dtype,
                seed=2000 + lu_n + (13 if dtype is np.complex128 else 0) + int(donate),
            )
            a_sharded = jax.make_array_from_callback(a_np.shape, face3, lambda idx, arr=a_np: arr[idx])
            b_sharded = jax.make_array_from_callback(b_np.shape, face3, lambda idx, arr=b_np: arr[idx])
            x_sharded = _scalapack.batched_distributed_solve_lu(
                a_sharded, b_sharded, mesh=mesh, donate=donate
            )
            x_got = np.asarray(multihost_utils.process_allgather(x_sharded, tiled=True))
            sol_max = 0.0
            res_max = 0.0
            for q in range(nq_lu):
                x_ref = np.linalg.solve(a_np[q], b_np[q])
                sol_err = float(np.max(np.abs(x_got[q] - x_ref))) / max(float(np.max(np.abs(x_ref))), 1.0)
                denom = float(np.max(np.abs(a_np[q]))) * float(np.max(np.abs(x_got[q]))) + float(np.max(np.abs(b_np[q])))
                res_err = float(np.max(np.abs(a_np[q] @ x_got[q] - b_np[q]))) / max(denom, 1.0)
                sol_max = max(sol_max, sol_err)
                res_max = max(res_max, res_err)
            out[f"scalapack solve_lu {np.dtype(dtype).name} n={lu_n} nrhs={lu_nrhs} donate={int(donate)}"] = {
                "rel_err": max(sol_max, res_max),
                "sol": sol_max,
                "res": res_max,
                "tol": TOL_SOLVE_LU,
            }

    # 3. Host OpenMP lg_project_local: partner_transposed=False/True + skip_wt bit 3
    rank = int(jax.process_index())
    x_rank = rank // py
    y_rank = rank % py
    assert lg_ffi.require_lg_project(mesh), "lorrax_lg_project host FFI unavailable on CPU mesh"

    for partner_transposed in (False, True):
        ml = 16
        nl = 16 if partner_transposed else 12
        (
            plus, partner, local_x, local_y, wraps, op_offsets, op_ids, op_anti,
            parent_mode, parent_scale, q_frac, q2_int,
        ) = _make_lg_inputs(ml=ml, nl=nl, px=px, py=py, seed=3000 + int(partner_transposed) * 17 + rank)

        w_ref, wt_ref = _lg_project_reference(
            plus, partner, x_rank, y_rank,
            local_x, local_y, wraps, op_offsets, op_ids, op_anti,
            parent_mode, parent_scale, q_frac, q2_int,
            partner_transposed=partner_transposed,
        )
        w_ffi, wt_ffi = lg_ffi.lg_project_local(
            jnp.asarray(plus), jnp.asarray(partner),
            jnp.int32(x_rank), jnp.int32(y_rank),
            jnp.asarray(local_x), jnp.asarray(local_y), jnp.asarray(wraps),
            jnp.asarray(op_offsets), jnp.asarray(op_ids), jnp.asarray(op_anti),
            jnp.asarray(parent_mode), jnp.asarray(parent_scale),
            jnp.asarray(q_frac), jnp.asarray(q2_int),
            partner_transposed=partner_transposed,
        )
        w_got = np.asarray(w_ffi)
        wt_got = np.asarray(wt_ffi)
        err_w = float(np.max(np.abs(w_got - w_ref))) / max(float(np.max(np.abs(w_ref))), 1.0)
        err_wt = float(np.max(np.abs(wt_got - wt_ref))) / max(float(np.max(np.abs(wt_ref))), 1.0)

        mode_skip = (parent_mode | np.int32(8)).astype(np.int32)
        w_skip_ffi, _ = lg_ffi.lg_project_local(
            jnp.asarray(plus), jnp.asarray(partner),
            jnp.int32(x_rank), jnp.int32(y_rank),
            jnp.asarray(local_x), jnp.asarray(local_y), jnp.asarray(wraps),
            jnp.asarray(op_offsets), jnp.asarray(op_ids), jnp.asarray(op_anti),
            jnp.asarray(mode_skip), jnp.asarray(parent_scale),
            jnp.asarray(q_frac), jnp.asarray(q2_int),
            partner_transposed=partner_transposed,
        )
        w_skip_got = np.asarray(w_skip_ffi)
        err_skip = float(np.max(np.abs(w_skip_got - w_got))) / max(float(np.max(np.abs(w_got))), 1.0)

        # Gather per-rank errors so every rank verifies all 4 mesh coordinates (x_rank, y_rank).
        local_errs = jnp.asarray([err_w, err_wt, err_skip], dtype=jnp.float64)
        all_errs = np.asarray(multihost_utils.process_allgather(local_errs, tiled=False))
        max_errs = np.max(all_errs.reshape(-1, 3), axis=0)
        out[f"host lg_project partner_transposed={int(partner_transposed)} skip_wt=0,1"] = {
            "rel_err": float(np.max(max_errs)),
            "err_w": float(max_errs[0]),
            "err_wt": float(max_errs[1]),
            "err_skip_wt": float(max_errs[2]),
            "tol": TOL_LG_PROJECT,
        }

    return out


def passes(metrics: dict[str, float]) -> bool:
    return bool(metrics["rel_err"] < metrics["tol"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="P=4 CPU-MPI compute-node gate for ScaLAPACK eigh/solve_lu and host lg_project."
    )
    ap.add_argument(
        "--eigh-sizes",
        default="256,512",
        help="Comma-separated matrix dimensions for ScaLAPACK eigh (default: 256,512).",
    )
    ap.add_argument("--lu-n", type=int, default=256, help="Matrix dimension for ScaLAPACK solve_lu.")
    ap.add_argument("--lu-nrhs", type=int, default=32, help="RHS column count for ScaLAPACK solve_lu.")
    ap.add_argument(
        "--require-p4",
        action="store_true",
        help="Fail instead of skipping if mesh is not a 2x2 (P=4) CPU mesh.",
    )
    args = ap.parse_args(argv)

    import runtime

    stack = runtime.initialize_communicator_stack()
    import jax

    jax.config.update("jax_enable_x64", True)
    from ffi.gate import mesh_ffi_platform
    from distrib_la import resolve

    mesh = stack.mesh
    plat = mesh_ffi_platform(mesh)
    shape = tuple(int(d) for d in mesh.devices.shape)
    if plat != "cpu" or shape[0] != shape[1] or (args.require_p4 and shape != (2, 2)):
        msg = f"needs a square CPU mesh (P=4 2x2), got platform={plat!r} shape={shape}"
        if args.require_p4:
            print(f"FAIL: {msg}", flush=True)
            runtime.finalize_process(1)
            return 1
        print(f"SKIP: {msg}", flush=True)
        runtime.finalize_process(0)
        return 0

    assert resolve.resolve_backend("eigh", "scalapack", mesh) == "scalapack"
    assert resolve.resolve_backend("solve_lu", "scalapack", mesh) == "scalapack"

    eigh_sizes = tuple(int(tok.strip()) for tok in args.eigh_sizes.split(",") if tok.strip())
    out = gate_cases(mesh, eigh_sizes=eigh_sizes, lu_n=args.lu_n, lu_nrhs=args.lu_nrhs)
    bad = {k for k, m in out.items() if not passes(m)}

    if jax.process_index() == 0:
        for k, m in out.items():
            tag = "FAIL" if k in bad else "ok  "
            print(f"{tag} {k:58s} rel_err={m['rel_err']:.3e} (tol={m['tol']:g})", flush=True)
        print(
            f"CPU_SCALAPACK_AND_LG_GATE {'PASS' if not bad else 'FAIL'} on "
            f"{shape}: {len(out) - len(bad)}/{len(out)} checks",
            flush=True,
        )

    rc = 1 if bad else 0
    runtime.finalize_process(rc)
    return rc


def test_cpu_scalapack_and_lg_gate():
    import pytest

    pytest.skip(
        "needs a P=4 CPU MPI compute node: "
        "srun -N 1 -n 4 ... python3 -u -m tests.gates.test_cpu_scalapack_and_lg_gate"
    )


if __name__ == "__main__":
    sys.exit(main())
