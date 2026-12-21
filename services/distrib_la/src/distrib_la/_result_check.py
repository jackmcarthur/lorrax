"""Checked dense results: no distributed library result leaves this service unchecked.

The distributed libraries fail silently. cuSOLVERMp 0.9.1's syevd returned
wrong eigenvectors with status 0 and info 0 on valid Hermitian matrices: an
exact-zero block (Fe 4^3 bispinor CT metric, n 2688), rank-deficient PSD
responses (n 432 to 18304) and a sentinel-padded H'_vv (CrI3, n 9152), all
reproduced outside LORRAX. So every eigh takes its exact-zero rows out of the
solver (:func:`deflate_zero_rows`), and every distributed eigh and LU solve is
checked on its own output against fixed-seed random probes before it is
returned (:func:`checked`), at O(n^2 k) beside the O(n^3) solve. A failed
check retries where the operands survive; a result that still fails is
NaN-poisoned on every rank, named on rank 0's stderr (GATE
distrib_la_result_check) and raised. The device returns each check's
errors with its flag (:func:`checked`) and the host prints the notices after
the call, so no program carries a host callback, and no checked program
stops at every call for a device-to-host round trip. There is no dial.

Acceptance (:func:`accept`) is on backward errors, which a backward-stable
solver keeps near n * eps whatever the condition number:
  eigh   ||(A V - V diag(w)) X|| / (||A|| ||X||) and ||(V^H V - I) X|| / ||X||
  solve  ||W^H (A X - B)|| / (sqrt(k) (||A|| ||X|| + ||B||))
with X, W fixed-seed Gaussian probes (k = :data:`PROBES` columns, identical on
every rank) and Frobenius norms, accepted at distrib_la.roundoff_tol(n, dtype)
= 64 n eps (4e-12 at n 432, 2.6e-10 at n 18304). Every correct result measured
sits at or below 1e-14; every failure at or above 8e-6.

Scope: the probes catch gross errors and missing, duplicated or
non-orthogonal eigenpairs. They are a projection, so one eigenvalue wrong by
delta passes while delta <~ accept(n) sqrt(n) ||A||_F.
"""
from __future__ import annotations

import contextvars
import functools
import os
import sys
import traceback

import jax
from lxkit import ordered_norm, ordered_psum, ordered_sum, permute_rows_local
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

#: Probe columns per check.
PROBES = 8
#: The probe seed: every rank draws the same probes, so every rank reaches
#: the same verdict from the same reduced norms.
_SEED = 20261002
#: Newton-Schulz steps the shifted retry may take (it stops at n * eps).
ORTHONORMALIZE_STEPS = 6


def accept(n, dtype=np.complex128):
    """The accepted backward error of a checked result of side ``n``: roundoff_tol(n, dtype)."""
    from distrib_la.tolerance import roundoff_tol
    return roundoff_tol(n, dtype)


def _eye_like(a):
    """Identity broadcast to ``a``'s matrix axes, built inside the caller's program."""
    n = a.shape[-1]
    return (jax.lax.broadcasted_iota(jnp.int32, (n, n), 0)
            == jax.lax.broadcasted_iota(jnp.int32, (n, n), 1)).astype(a.dtype)


def _face(nd):
    """The face tile of a (..., n, n) stack: rows on 'x', columns on 'y'."""
    return P(*((None,) * (nd - 2)), "x", "y")


def _rows(nd, axis="x"):
    """A tall (..., n, k) stack: rows on ``axis`` (k probe columns whole)."""
    return P(*((None,) * (nd - 2)), axis, None)


def _face_probe_product(a, probe, *, mesh, adjoint=False):
    """Face matrix times skinny probes, with the cross-rank sum in rank order.

    Normal: columns contract on y and output rows stay on x. Adjoint:
    rows contract on x and output rows stay on y. Only the skinny probe
    input changes between these layouts; matrix tiles never move.
    """
    if a.ndim < 2 or probe.ndim < 2:
        raise ValueError("checked face product needs matrix and probe axes")
    contracted = a.shape[-2 if adjoint else -1]
    if probe.shape[-2] != contracted:
        raise ValueError("checked face product has incompatible contracted extents")
    leading = np.broadcast_shapes(a.shape[:-2], probe.shape[:-2])
    if mesh is None:
        return (jnp.conj(jnp.swapaxes(a, -1, -2)) if adjoint else a) @ probe
    axis = "x" if adjoint else "y"
    out_axis = "y" if adjoint else "x"
    @jax.shard_map(mesh=mesh, in_specs=(_face(a.ndim), _rows(probe.ndim, axis)),
                   out_specs=_rows(len(leading) + 2, out_axis), check_vma=False)
    def local(matrix, vectors):
        if adjoint:
            matrix = jnp.conj(jnp.swapaxes(matrix, -1, -2))
        return ordered_psum(matrix @ vectors, axis)
    return local(a, probe)


def _probe_rows(probe, *, mesh, source, target):
    """Change skinny row ownership; exactly one source contributes each row.

    Matrix faces never move. The existing ordered owner bounds its transport
    and preserves every nonzero finite probe value; signed zero may canonicalize.
    """
    if mesh is None or source == target:
        return probe
    n = int(probe.shape[-2])
    parts, targets = int(mesh.shape[source]), int(mesh.shape[target])
    if n % parts or n % targets:
        raise ValueError("probe rows must divide both mesh axes")
    local_rows, output_rows = n//parts, n//targets
    @jax.shard_map(mesh=mesh, in_specs=_rows(probe.ndim, source),
                   out_specs=_rows(probe.ndim, target), check_vma=False)
    def local(vectors):
        offsets = (jax.lax.axis_index(target)*output_rows+jnp.arange(output_rows)
                   - jax.lax.axis_index(source)*local_rows)
        selected = jnp.take(vectors, jnp.clip(offsets, 0, local_rows-1), axis=-2)
        valid = ((offsets >= 0) & (offsets < local_rows)).reshape(
            (1,)*(vectors.ndim-2)+(output_rows, 1))
        return ordered_psum(jnp.where(valid, selected, 0), source)
    return local(probe)


def safe_residual_ratio(num, denom_a, denom_b=1.0, *, scale=1.0, dtype=None):
    """Compute ``num / max(scale * denom_a * denom_b, finfo(dt).tiny)`` without 0/0 NaN.

    Prevents ``max(norm_a, tiny) * max(norm_b, tiny) == tiny**2 == 0.0`` FP64
    underflow (which yielded ``0.0 / 0.0 == NaN`` on zero-padded batch slots).
    """
    dt = jnp.result_type(num, denom_a, denom_b) if dtype is None else jnp.dtype(dtype)
    tiny = jnp.finfo(dt).tiny
    return num / jnp.maximum(scale * denom_a * denom_b, tiny)


def _norm(a, mesh=None, spec=None):
    """Overflow/underflow-safe Frobenius norm of the matrix axes.

    Uses max-abs scaling before squaring so ``|x| < sqrt(tiny)`` never underflows
    to ``0.0`` and ``|x| > sqrt(max)`` never overflows to ``inf``.  With ``mesh``,
    reduces across ranks on ``spec`` via :func:`lxkit.ordered_norm`.
    """
    if mesh is not None:
        return ordered_norm(a, axis=(-2, -1), mesh=mesh, spec=spec)
    if jnp.iscomplexobj(a):
        a_max = jnp.maximum(jnp.abs(jnp.real(a)), jnp.abs(jnp.imag(a)))
    else:
        a_max = jnp.abs(a)
    max_abs = jnp.max(
        a_max, axis=(-2, -1), keepdims=True, initial=jnp.zeros((), dtype=a_max.dtype)
    )
    safe = jnp.where(
        (max_abs > 0) & jnp.isfinite(max_abs), max_abs, jnp.ones_like(max_abs)
    )
    if jnp.iscomplexobj(a):
        re, im = jnp.real(a) / safe, jnp.imag(a) / safe
        sq = re * re + im * im
    else:
        s = a / safe
        sq = s * s
    return jnp.squeeze(max_abs, axis=(-2, -1)) * jnp.sqrt(jnp.sum(sq, axis=(-2, -1)))


def _live_norm(a, mesh=None):
    """||A||_F without the rows that carry only a diagonal entry (sentinels, zero rows).

    Masks decoupled rows to zero *before* taking the scaled Frobenius norm so huge
    diagonal sentinels can never trigger ``inf - inf == NaN`` or catastrophic
    cancellation, and tiny live blocks never underflow to ``0.0``.
    """
    if mesh is not None:
        px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
        m, n = int(a.shape[-2]), int(a.shape[-1])
        if m % px == 0 and n % py == 0:
            rx, ry = m // px, n // py

            @jax.shard_map(
                mesh=mesh,
                in_specs=_face(a.ndim),
                out_specs=_face(a.ndim),
                check_vma=False,
            )
            def _mask_decoupled(mat):
                rows = jax.lax.axis_index("x") * rx + jnp.arange(rx, dtype=jnp.int32)
                cols = jax.lax.axis_index("y") * ry + jnp.arange(ry, dtype=jnp.int32)
                is_diag = rows[:, None] == cols[None, :]
                local_ok = jnp.all((mat == 0) | is_diag, axis=-1)
                decoupled = jax.lax.pmin(local_ok.astype(jnp.int32), "y") != 0
                return jnp.where(decoupled[..., :, None], jnp.zeros_like(mat), mat)

            return _norm(_mask_decoupled(a), mesh=mesh, spec=_face(a.ndim))
    decoupled = jnp.all((a == 0) | (_eye_like(a) != 0), axis=-1)
    live_a = jnp.where(decoupled[..., :, None], jnp.zeros_like(a), a)
    return _norm(live_a, mesh=mesh, spec=_face(a.ndim) if mesh is not None else None)


def _add_diagonal(a, diagonal, mesh=None):
    """Add ``diagonal`` (shape ``a.shape[:-1]``) onto ``a``'s matrix diagonal locally."""
    if mesh is None:
        return a + diagonal[..., :, None] * _eye_like(a)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    n = int(a.shape[-1])
    if n % px != 0 or n % py != 0:
        return a + diagonal[..., :, None] * _eye_like(a)
    rx, ry = n // px, n // py
    diag_spec = P(*((None,) * (a.ndim - 2)), "x")

    @jax.shard_map(mesh=mesh, in_specs=(_face(a.ndim), diag_spec),
                   out_specs=_face(a.ndim), check_vma=False)
    def _local(mat, d):
        rows = jax.lax.axis_index("x") * rx + jnp.arange(rx, dtype=jnp.int32)
        cols = jax.lax.axis_index("y") * ry + jnp.arange(ry, dtype=jnp.int32)
        return mat + jnp.where(rows[:, None] == cols[None, :], d[..., :, None], 0)

    return _local(a, diagonal)


def deflate_zero_rows(eigh, *, constrain=None, shift=False, mesh=None):
    """Wrap a Hermitian eigensolver so exact zero rows never reach it.

    Capacity padding and unselected columns reach eigensolvers as exact zero
    rows/columns, and a large zero block breaks them: the native solver
    returned nonfinite values (Na P16, 1460 of 2584 rows), cuSOLVERMp wrong
    eigenpairs with info 0. Those rows are decoupled, so they are replaced by
    distinct diagonal sentinels in [-4b, -2b], b the Gershgorin bound of the
    rest (relative to A, so a small-norm matrix keeps the gap), solved, and
    reported back as exact zero eigenvalues with their unit eigenvectors in
    ascending order: the spectrum and vectors of the zero-padded matrix,
    without a zero block inside the solver. The eigenvector columns are
    reordered only when a live eigenvalue is negative (a PSD matrix comes out
    of the solver in order already), because reordering a distributed matrix's
    columns is a cross-device permutation. A matrix with no zero row passes
    through unchanged. ``constrain`` pins a distributed result to its layout
    (values replicated, vectors on the operand's faces), so the cond's output
    is never left to propagation, which replicated it (n^2 per rank).
    ``shift`` also adds s = ||live A||_F to the live diagonal in the same
    pass (one copy of A, as without it) and takes s off the eigenvalues: the
    solver sees the live spectrum in [s - b, s + b], so a (near-)zero
    cluster sits at s, away from the origin (:func:`shifted`, without its
    re-orthonormalization). The eigenvalues come back with an absolute error
    ~ eps (||A|| + s) <= eps sqrt(n) ||A||_2.
    """
    pin = (lambda r: r) if constrain is None else constrain

    def solve(a, cut=None):     # ``cut`` is the checked routes' (checked_eigh); a bare solve ignores it
        n_side = int(a.shape[-1])
        row_max = jnp.max(jnp.abs(a), axis=-1)
        mat_max = jnp.max(row_max, axis=-1, keepdims=True)
        row_tol = (float(n_side) * float(np.finfo(a.real.dtype).eps)) * mat_max
        dead = jnp.where(
            (mat_max > 0) & jnp.isfinite(mat_max),
            row_max <= row_tol,
            jnp.all(a == 0, axis=-1),
        )
        # Reduce across the full mesh BEFORE branching so a 1-ULP per-rank
        # threshold difference can never split ranks between _deflate_and_solve
        # (distributed collectives) and _plain (compile/collective deadlock).
        has_dead = _any_rank(jnp.any(dead), mesh)

        def _deflate_and_solve(mat, dead_rows):
            n = mat.shape[-1]
            # Every live eigenvalue lies in [-b, b] (Gershgorin).
            rows = (jnp.sum(jnp.abs(mat), axis=-1) if mesh is None else
                    ordered_sum(jnp.abs(mat), axis=-1, mesh=mesh, spec=_face(mat.ndim)))
            bound = jnp.max(rows, axis=-1)
            bound = jnp.where(bound > 0, bound, 1)
            sentinel = -2 * bound[..., None] * (1 + jnp.arange(n, dtype=bound.dtype) / n)
            s = _live_norm(mat, mesh)[..., None] if shift else 0
            diagonal = jnp.where(dead_rows, sentinel, s).astype(mat.dtype)
            values, vectors = pin(eigh(_add_diagonal(mat, diagonal, mesh)))
            restored = jnp.where(values < -1.5 * bound[..., None], 0, values - s)
            # Sentinels come out first; only a genuinely negative live eigenvalue must move
            # ahead of the zeros. On a distributed mesh, ignore PSD roundoff down to
            # -100 * n * eps * bound so a -1e-18 noise eigenvalue never triggers a full
            # cross-device permute_rows_local all-to-all; agree across the mesh (one pmax).
            neg_tol = (
                100.0 * float(n) * float(np.finfo(mat.real.dtype).eps) * bound[..., None]
                if mesh is not None
                else 0.0
            )
            live_negative = _any_rank(
                jnp.any((restored < -neg_tol) & jnp.any(dead_rows, axis=-1, keepdims=True)),
                mesh,
            )

            def reorder(operands):
                w, v = operands
                if mesh is None:
                    order = jnp.argsort(w, axis=-1, stable=True)
                    v = jnp.take_along_axis(v, order[..., None, :], axis=-1)
                else:
                    axes = tuple(mesh.axis_names)

                    @jax.shard_map(mesh=mesh, in_specs=P(), out_specs=P(), check_vma=False)
                    def _agree_order(w_in):
                        ord_loc = jnp.argsort(w_in, axis=-1, stable=True).astype(jnp.int32)
                        is_r0 = jnp.bool_(True)
                        for ax in axes:
                            is_r0 = is_r0 & (jax.lax.axis_index(ax) == 0)
                        return jax.lax.psum(jnp.where(is_r0, ord_loc, jnp.int32(0)), axes)  # exact-reduce: rank-0 int32 broadcast

                    order = _agree_order(w)

                    @jax.shard_map(mesh=mesh, in_specs=(_face(v.ndim), P()),
                                   out_specs=_face(v.ndim), check_vma=False)
                    def columns(q, source):
                        shape = q.shape
                        rows_v = jnp.swapaxes(q, -1, -2).reshape(-1, shape[-1], shape[-2])
                        rows_v = permute_rows_local(
                            rows_v, source.reshape(-1, source.shape[-1]), mesh_axis='y',
                            parts=int(mesh.shape['y']), is_local=int(mesh.shape['y']) == 1)
                        return jnp.swapaxes(rows_v.reshape(
                            shape[:-2] + (shape[-1], shape[-2])), -1, -2)
                    v = columns(v, order)
                return pin((jnp.take_along_axis(w, order, axis=-1), v))
            return pin(jax.lax.cond(live_negative, reorder, pin, (restored, vectors)))

        def _plain(mat):
            w, v = eigh(mat)
            return pin((w, v))

        if not shift:
            if not isinstance(a, jax.core.Tracer):
                return _deflate_and_solve(a, dead) if bool(has_dead) else _plain(a)
            return pin(jax.lax.cond(
                has_dead,
                lambda op: _deflate_and_solve(op[0], op[1]),
                lambda op: _plain(op[0]),
                (a, dead),
            ))
        return _deflate_and_solve(a, dead)
    return solve


@functools.lru_cache(maxsize=1)
def _native_eigh_jit():
    from distrib_la.local_eigh import eigh_local
    deflated = deflate_zero_rows(eigh_local)

    def _checked(a):
        w, v = deflated(a)
        vec_fin = jnp.all(jnp.isfinite(v), axis=(-2, -1))
        return jnp.where(vec_fin[..., None], w, jnp.nan), v

    return jax.jit(_checked)


@functools.lru_cache(maxsize=1)
def _native_eigh_jacobi_jit():
    from distrib_la.local_eigh import eigh_local_jacobi
    deflated = deflate_zero_rows(eigh_local_jacobi)

    def _checked(a):
        w, v = deflated(a)
        vec_fin = jnp.all(jnp.isfinite(v), axis=(-2, -1))
        return jnp.where(vec_fin[..., None], w, jnp.nan), v

    return jax.jit(_checked)


def native_eigh(a):
    """The local (one-device) eigh of every native route: eigh_local, deflated (lazy JIT)."""
    return _native_eigh_jit()(a)


def native_eigh_jacobi(a):
    """The same deflated eigh by Jacobi (lazy JIT): re-solve of a non-finite round."""
    return _native_eigh_jacobi_jit()(a)


def checked_local_eigh(a):
    """Solve a batch of Hermitian matrices on their owning device.

    A failed GPU eigenpair is retried by Jacobi on the same matrix. A failure
    of both solvers propagates to the caller. These checks and retries require
    no exchange of distributed matrix tiles.
    """
    defect = jnp.max(jnp.abs(a - jnp.conj(jnp.swapaxes(a, -1, -2))), axis=(-2, -1))
    scale = jnp.max(jnp.abs(a), axis=(-2, -1))
    valid = jnp.all(jnp.isfinite(scale) & (defect <= accept(a.shape[-1], a.dtype) * scale))
    def solve(value):
        w, v = native_eigh(value)
        from lxkit import device_vendor
        if device_vendor(jax.devices()[0]) not in ("cuda", "rocm"):
            return w, v
        # Divide-and-conquer failed on finite GaAs moments and on a finite
        # 288-column TlBr tail. Some GPU solvers return finite values and NaN vectors.
        good = jnp.all(jnp.isfinite(w), axis=-1) & jnp.all(jnp.isfinite(v), axis=(-2, -1))
        if value.ndim == 2:
            return jax.lax.cond(
                good,
                lambda _: (w, v),
                lambda _: tuple(native_eigh_jacobi(value)),
                None,
            )
        n = int(value.shape[-1])
        batch_shape = value.shape[:-2]

        def repair(_):
            def row(args):
                matrix, values, vectors, is_good = args
                return jax.lax.cond(is_good, lambda _: (values, vectors),
                                    lambda _: tuple(native_eigh_jacobi(matrix)), None)
            w_r, v_r = jax.lax.map(
                row,
                (value.reshape((-1, n, n)), w.reshape((-1, n)),
                 v.reshape((-1, n, n)), good.reshape((-1,))),
            )
            return w_r.reshape(batch_shape + (n,)), v_r.reshape(batch_shape + (n, n))

        return jax.lax.cond(jnp.all(good), lambda _: (w, v), repair, None)
    def refuse(value):
        return (jnp.full(value.shape[:-1], jnp.nan, dtype=value.real.dtype),
                jnp.zeros_like(value))
    return jax.lax.cond(valid, solve, refuse, a)


def orthonormalize(vectors, *, matmul, mesh=None):
    """Newton-Schulz polar iteration V <- V (3I - V^H V) / 2, GEMMs only.

    Returns the vectors and the number of steps taken. A solve whose vectors
    are eigenvectors but not orthonormal inside a degenerate cluster
    (cuSOLVERMp at n 18304: residual 2e-15, orthogonality 2e-2) is repaired
    without leaving the cluster: V^H V couples only near-parallel columns,
    which share an eigenvalue. The iteration converges, quadratically, while
    the singular values of V lie in (0, sqrt 3); it stops at n * eps or after
    ORTHONORMALIZE_STEPS, and the result check decides either way (a failure
    falls through to the next attempt). n 18304, 4x4: 6 steps, 2e-2 -> 8e-15.
    """
    n = vectors.shape[-1]
    eye = _eye_like(vectors)
    target = n * float(np.finfo(vectors.real.dtype).eps)

    def gram(v):
        g = matmul(v, v, transa="C")
        return g, jnp.max(_norm(g - eye, mesh, _face(g.ndim))) / np.sqrt(n)

    def unfinished(state):
        steps, _, _, defect = state
        return (steps < ORTHONORMALIZE_STEPS) & (defect > target)

    def step(state):
        steps, v, g, _ = state
        v = matmul(v, (3 * eye - g) / 2)
        g, defect = gram(v)
        return steps + 1, v, g, defect

    g, defect = gram(vectors)
    steps, vectors, _, _ = jax.lax.while_loop(unfinished, step, (jnp.int32(0), vectors, g, defect))
    return vectors, steps


def _probe_orthogonality_error(vectors, *, mesh=None):
    """Fast O(n^2 k) (k=PROBES) orthogonality check ||(V^H V - I) X||_F / ||X||_F."""
    n = int(vectors.shape[-1])
    x = probes(n, vectors.dtype)
    vx = _face_probe_product(vectors, x, mesh=mesh)
    gram = _face_probe_product(vectors, vx, mesh=mesh, adjoint=True) - x
    norm_probes = x if mesh is None else jax.lax.with_sharding_constraint(x, NamedSharding(mesh, P()))
    norm_x = _norm(norm_probes)
    orth = safe_residual_ratio(
        _norm(gram, mesh, _rows(vectors.ndim, "y" if mesh is not None else "x")),
        norm_x,
        dtype=vectors.real.dtype,
    )
    return jnp.max(orth)


def shifted(eigh, *, matmul, mesh=None):
    """Solve A + s I, s = ||live part of A||_F, re-orthonormalize if needed, return A's eigenpairs.

    Runs a fast O(n^2 k) (k=PROBES) probe orthogonality check before invoking
    :func:`orthonormalize`, skipping the full (n,n) Newton-Schulz GEMM when the shifted
    vectors already satisfy probe orthogonality within tolerance.
    """
    def solve(a):
        s = _live_norm(a, mesh)
        values, vectors = eigh(a + s[..., None, None] * _eye_like(a))
        n = int(vectors.shape[-1])
        probe_target = 0.5 * float(accept(n, vectors.dtype))
        probe_err = _probe_orthogonality_error(vectors, mesh=mesh)
        already_ortho = _all_ranks(jnp.isfinite(probe_err) & (probe_err <= probe_target), mesh)
        if not isinstance(vectors, jax.core.Tracer):
            if not bool(already_ortho):
                vectors, _ = orthonormalize(vectors, matmul=matmul, mesh=mesh)
            return values - s[..., None], vectors
        vectors = jax.lax.cond(
            already_ortho,
            lambda v: v,
            lambda v: orthonormalize(v, matmul=matmul, mesh=mesh)[0],
            vectors,
        )
        return values - s[..., None], vectors
    return solve


def probes(n, dtype, k=PROBES, salt=0):
    """Fixed-seed Gaussian [n, k] probe columns in ``dtype``, the same on every rank."""
    key = jax.random.fold_in(jax.random.key(_SEED), salt)
    real = jax.random.normal(key, (n, k), dtype=jnp.float64)
    if jnp.issubdtype(dtype, jnp.complexfloating):
        imag = jax.random.normal(jax.random.fold_in(key, 1), (n, k), dtype=jnp.float64)
        return (real + 1j * imag).astype(dtype)
    return real.astype(dtype)


def _all_ranks(flag, mesh):
    """A boolean that is true only if it is true on every device (one pmin over the mesh).

    A library's 'replicated' output (out_specs=P(), check_vma=False) is not
    checked to agree; a rank-local NaN read locally would split the verdict
    and the ranks' retry branches (INVARIANTS 21).
    """
    if mesh is None:
        return flag
    from jax import shard_map
    axes = tuple(mesh.axis_names)
    reduce = shard_map(lambda f: jax.lax.pmin(f.astype(jnp.int32), axes), mesh=mesh,
                       in_specs=P(), out_specs=P(), check_vma=False)
    return reduce(flag) > 0


def _any_rank(flag, mesh):
    """A boolean that is true if it is true on any device (one pmax over the mesh).

    Prevents rank-divergent ``lax.cond`` branches on a distributed solver's
    unchecked ``P()`` output (e.g. a rank-local 1-ulp sign flip near zero
    splitting ``deflate_zero_rows``'s cross-device column reorder).
    """
    if mesh is None:
        return flag
    from jax import shard_map
    axes = tuple(mesh.axis_names)
    reduce = shard_map(lambda f: jax.lax.pmax(f.astype(jnp.int32), axes), mesh=mesh,
                       in_specs=P(), out_specs=P(), check_vma=False)
    return reduce(flag) != 0


def used_probes(values, dtype, cut=None):
    """The probes, restricted to the columns a caller uses: rows ``w > cut * max(w)`` (all with ``cut`` None).

    Check what you use: a caller that keeps only ``w > c max(w)`` passes ``cut <= c``, so a
    defect inside the discarded near-zero cluster (cuSOLVERMp's non-orthonormal vectors
    there) is outside the check and needs no retry. ``(X_used, mask or None)``."""
    x = probes(values.shape[-1], dtype)
    if cut is None:
        return x, None
    # A callable cut selects on its own (polar's shifted normal eigh: mu - 1 > c (max mu - 1)).
    used = cut(values) if callable(cut) else values > cut * jnp.max(values, axis=-1, keepdims=True)
    return x * used[..., :, None].astype(dtype), used[..., :, None]


def eigh_errors(a, values, vectors, *, mesh=None, cut=None):
    """Largest probe residual and orthogonality error of a (stack of) eigh result(s), on the used columns."""
    x, used = used_probes(values, vectors.dtype, cut)
    vx = _face_probe_product(vectors, x, mesh=mesh)
    nd = a.ndim
    gram = _face_probe_product(vectors, vx, mesh=mesh, adjoint=True) - x
    norm_probes = x if mesh is None else jax.lax.with_sharding_constraint(x, NamedSharding(mesh, P()))
    norm_x = _norm(norm_probes)  # replicated, per matrix
    vx_y = _probe_rows(vx, mesh=mesh, source="x", target="y")
    residual = safe_residual_ratio(
        _norm(_face_probe_product(a, vx_y, mesh=mesh) -
              _face_probe_product(vectors, values[..., :, None] * x, mesh=mesh), mesh, _rows(nd)),
        _norm(a, mesh, _face(nd)),
        norm_x,
        dtype=values.dtype,
    )
    orthogonality = safe_residual_ratio(
        _norm(gram if used is None else jnp.where(used, gram, 0), mesh, _rows(nd, "y" if mesh is not None else "x")),
        norm_x,
        dtype=values.dtype,
    )
    finite = _all_ranks(jnp.all(jnp.isfinite(values)), mesh)
    return (jnp.where(finite, jnp.max(residual), jnp.inf),
            jnp.where(finite, jnp.max(orthogonality), jnp.inf))


def call_site():
    """The first frame outside distrib_la and JAX: the role the refusal names."""
    for frame in reversed(traceback.extract_stack()[:-1]):
        path = frame.filename.replace(os.sep, "/")
        if "/distrib_la/" in path or "/jax/" in path or "/jaxlib/" in path or path.startswith("<"):
            continue
        parts = path.split("/")
        return f"{'/'.join(parts[-2:])}:{frame.lineno} {frame.name}"
    return "unknown caller"


def refusal_message(op, n, dtype, site, attempts, *errors):
    detail = ", ".join(f"{name} {float(value):.2e}" for name, value in
                       zip(("residual", "orthogonality"), errors))
    return (f"GATE distrib_la_result_check: {op} n={n} at {site}: "
            f"{detail or 'no attempt passed'} after {attempts} attempt(s) "
            f"(accept {accept(n, dtype):.1e}); the distributed solver returned a wrong result "
            f"and no retry repaired it; result set to NaN")


#: Host reads of check statuses: ``id(array) -> (array, bit)`` for a failure flag
#: (``status[0]``) and for a notice bit (keyed by its error table ``status[1]``, which
#: several tables of one program share no flag with).  The array is held so its id
#: cannot be reused while the entry lives.
_FAILED: dict = {}
_NOTICE: dict = {}


def _memo(table, array):
    hit = table.get(id(array))
    return None if hit is None or hit[0] is not array else hit[1]


def _remember(table, array, bit):
    if len(table) > 64:
        table.clear()
    table[id(array)] = (array, bit)


def _word_program(n_tables: int):
    """``[failed, notice_0, ..]`` of a status and its tables on the device: one int32 word, one host read.

    ``notice_i`` is exactly :func:`_notices`' print condition for table ``i``: some
    matrix's first attempt neither all-NaN nor within ``tols[i]`` (its loop stops at
    the first such row).  Keyed only by table count so every matrix side ``n`` shares
    one compiled executable.
    """
    @jax.jit
    def word(failed, tols, tables):
        bits = [jnp.any(failed)]
        for i, errors in enumerate(tables):
            first = errors.reshape(-1, *errors.shape[-2:])[:, 0]
            tol = tols[i]
            shown = ~jnp.all(jnp.isnan(first), axis=-1) & ~jnp.all(first <= tol, axis=-1)
            bits.append(jnp.any(shown))
        return jnp.stack(bits).astype(jnp.int32)
    return word


_WORDS: dict = {}


def _read_status(failed, tables, infos):
    """Read a replicated status's failure bit and every table's notice bit in ONE transfer.

    Every rank calls it for the same status (it gates the retry and the refusal on all of
    them), so every rank compiles and runs the same program, on its own replica
    (INVARIANTS 21: no rank-conditional compile); only the printing is rank 0's.
    ``infos`` are the tables' ``(n, dtype)``.
    """
    tols = np.asarray([float(accept(int(n), dtype)) for n, dtype in infos], dtype=np.float64)
    n_tables = len(tables)
    program = _WORDS.get(n_tables) or _WORDS.setdefault(n_tables, _word_program(n_tables))
    local_failed = failed.addressable_data(0)
    local_dev = next(iter(local_failed.devices()))
    tols_dev = jax.device_put(tols, local_dev)
    word = np.asarray(program(local_failed, tols_dev,
                              tuple(t.addressable_data(0) for t in tables)))
    for table, bit in zip(tables, word[1:]):
        _remember(_NOTICE, table, bool(bit))
    _remember(_FAILED, failed, bool(word[0]))
    return bool(word[0])


def _status(status, n=None, dtype=None):
    """``(failed, notice)`` of a replicated status, each read at most once per array.

    With ``(n, dtype)`` (and a device table) both bits come in one transfer, on
    every rank alike; without them only the failure bit is read (notice None).
    """
    failed, notice = _memo(_FAILED, status[0]), None
    want = n is not None and not isinstance(status[1], np.ndarray)
    if want:
        notice = _memo(_NOTICE, status[1])
    if (failed is not None) and (notice is not None or not want):
        return failed, notice
    if want:
        _read_status(status[0], (status[1],), ((n, dtype),))
        return _memo(_FAILED, status[0]), _memo(_NOTICE, status[1])
    failed = bool(np.any(np.asarray(jax.device_get(status[0].addressable_data(0)))))
    _remember(_FAILED, status[0], failed)
    return failed, notice


def _flag(status, n=None, dtype=None):
    """Whether a replicated check status ``(failed, errors)`` failed (every rank reads the same bytes).

    With ``(n, dtype)`` rank 0 reads the notice bit in the same transfer, so the
    :func:`_notices` that follows reads the error table only when it will print.
    """
    return _status(status, n, dtype)[0]


def _notices(status, op, n, dtype, site, *, final):
    """Print a check status's notices on rank 0: each failed attempt, then the refusal.

    ``errors`` [..., k, e] holds every attempt's errors (NaN where an attempt
    did not run); a stack (a scan) reports each matrix that failed. A failed
    last attempt is the refusal when ``final``, else the first program's
    retry notice. Only the printing depends on the rank.
    """
    if jax.process_index() != 0:
        return
    if not isinstance(status[1], np.ndarray) and _memo(_NOTICE, status[1]) is False:
        return              # read with the failure bit (_flag/_read_status): no attempt to name
    errors = status[1]
    errors = np.asarray(errors if isinstance(errors, np.ndarray) else jax.device_get(errors.addressable_data(0)))
    tol = accept(n, dtype)
    for table in errors.reshape(-1, *errors.shape[-2:]):
        for i, row in enumerate(table):
            if np.isnan(row).all() or np.all(row <= tol):
                break
            if i + 1 == len(table) and final:
                print(refusal_message(op, n, dtype, site, len(table), *row), file=sys.stderr, flush=True)
                break
            what = ("solving again in a separate program" if i + 1 == len(table) else
                    f"attempt {i + 1} of {len(table)} failed; solving again")
            detail = ", ".join(f"{name} {float(value):.2e}" for name, value in
                               zip(("residual", "orthogonality"), row))
            print(f"distrib_la: {op} n={n} at {site} failed its result check ({detail}, "
                  f"accept {tol:.1e}); {what}", file=sys.stderr, flush=True)


def checked(op, attempts, errors_of, operands, *, n=None, dtype=None, constrain=None, final=True, mesh=None):
    """Run ``attempts`` until one passes ``errors_of``: ``(result, (failed, errors))``.

    Each attempt maps ``operands`` to a result; ``errors_of(result)`` returns
    replicated (mesh-reduced) scalars, accepted at ``accept(n, dtype)``. Later
    attempts run only when the earlier ones failed (``lax.cond``). ``failed``
    is a replicated bool, ``errors`` [len(attempts), e] every attempt's
    errors (NaN where it did not run); the caller's host prints the notices
    (:func:`raise_if_failed`). A final failure poisons the result with NaN on
    every rank. ``constrain`` pins each result (and each cond's output) to its
    layout. ``final=False`` (a first program, whose retries run in a separate
    program on its flag) returns zeros, not NaN, so the rest of that program
    stays finite.
    """
    pin = (lambda r: r) if constrain is None else constrain
    n = int(operands[0].shape[-1]) if n is None else int(n)
    dtype = operands[0].dtype if dtype is None else dtype
    k = len(attempts)

    eff_mesh = mesh
    if eff_mesh is None:
        cand = getattr(constrain, "_mesh", None)
        if isinstance(cand, jax.sharding.Mesh):
            eff_mesh = cand
    if eff_mesh is None and operands:
        for op_a in operands:
            cand = getattr(getattr(op_a, "sharding", None), "mesh", None)
            if isinstance(cand, jax.sharding.Mesh):
                eff_mesh = cand
                break

    def verdict(errors):
        return jnp.all(errors <= accept(n, dtype))

    def run(index, table):
        result = pin(attempts[index](*operands))
        errors = jnp.stack(errors_of(result)).astype(jnp.float64)
        if table is None:
            table = jnp.full((k, errors.shape[0]), jnp.nan, jnp.float64)
        table = table.at[index].set(errors)

        def accepted(r):
            return pin(r), jnp.bool_(False), table
        ok = _all_ranks(verdict(errors), eff_mesh)
        if index + 1 == k:
            def refuse(r):
                return (pin(jax.tree.map(lambda a: jnp.full_like(a, jnp.nan if final else 0), r)),
                        jnp.bool_(True), table)
            out, failed, table = jax.lax.cond(ok, accepted, refuse, result)
            return pin(out), failed, table
        out, failed, table = jax.lax.cond(ok, accepted,
                                          lambda _: run(index + 1, table), result)
        return pin(out), failed, table
    out, failed, table = run(0, None)
    return out, (failed, table)


def eigh_layout(mesh, ndim):
    """Pin an eigh result to the service contract: values replicated, vectors on the faces."""
    values = NamedSharding(mesh, P())
    vectors = NamedSharding(mesh, P(*([None] * (ndim - 2)), "x", "y"))

    def _pin(r):
        return (jax.lax.with_sharding_constraint(r[0], values),
                jax.lax.with_sharding_constraint(r[1], vectors))

    _pin._mesh = mesh
    return _pin


def checked_eigh(attempts, a, *, mesh=None, final=True, cut=None):
    """A distributed eigh, checked on the columns ``w > cut * max(w)`` (all by default): ``attempts`` solve ``a``
    in order of preference; ``(result, failed)``. A caller that keeps only ``w > c max(w)`` passes ``cut <= c``."""
    constrain = None if mesh is None else eigh_layout(mesh, a.ndim)
    return checked("eigh", attempts, lambda r: eigh_errors(a, *r, mesh=mesh, cut=cut), (a,),
                   constrain=constrain, final=final, mesh=mesh)


#: Inside :func:`checked_program`'s trace: (phase, entries, trace). A checked
#: solve traced at that level holds only that phase of its chain and hands
#: its status and (op, n, dtype, site) here; elsewhere (no program, or a
#: nested scan, cond or shard_map trace) it holds the whole chain ("all").
_TRACED = contextvars.ContextVar("distrib_la_traced", default=None)


def _program_context():
    """The enclosing :func:`checked_program` when tracing at its level, else None."""
    from jax._src.core import trace_ctx
    ctx = _TRACED.get()
    return ctx if ctx is not None and ctx[2] is trace_ctx.trace else None


def traced_phase():
    """The phase a traced checked solve compiles: its program's, else "all"."""
    ctx = _program_context()
    return "all" if ctx is None else ctx[0]


def in_checked_retry():
    """Tracing a :func:`checked_program`'s whole-chain program, whose stacks run on the whole mesh."""
    return traced_phase() == "all" and _program_context() is not None


def _signature(args):
    return jax.tree.structure(args), tuple((tuple(a.shape), str(a.dtype)) for a in jax.tree.leaves(args))


def _in_phase(fn, phase):
    """``fn`` traced with its checked solves on ``phase``: ``(out, ())`` or
    ``(out, (reduced failure flag, every solve's error table))``; each trace's
    (op, n, dtype, site) per solve is kept in ``run.infos`` by signature."""
    infos = {}

    def run(*args):
        from jax._src.core import trace_ctx
        token = _TRACED.set((phase, [], trace_ctx.trace))
        try:
            out, entries = fn(*args), _TRACED.get()[1]
        finally:
            _TRACED.reset(token)
        infos[_signature(args)] = tuple(info for _, info in entries)
        if not entries:
            return out, ()
        return out, (jnp.any(jnp.stack([jnp.any(s[0]) for s, _ in entries])),
                     tuple(s[1] for s, _ in entries))
    base = fn
    while isinstance(base, functools.partial):
        base = base.func
    run.__name__ = getattr(base, "__name__", None) or getattr(fn, "__name__", "run")
    run.infos = infos
    return run


def checked_shapes(fn, *args, with_eighs=False, with_ops=False):
    """First-attempt output shapes and, on request, its checked eigensystem orders/dtypes and presence of any checked op."""
    first = _in_phase(fn, "first")
    shapes = jax.eval_shape(first, *args)[0]
    if with_eighs or with_ops:
        entries = first.infos[_signature(args)]
        eighs = tuple(dict.fromkeys((n, dtype) for op, n, dtype, _ in entries
                                    if op == "eigh"))
        if with_ops:
            return shapes, eighs, bool(entries)
        return shapes, eighs
    return shapes


def _cache_key(args):
    """Operand signature including shardings so compiled programs reuse safely."""
    leaves, treedef = jax.tree_util.tree_flatten(args)
    sig = []
    for a in leaves:
        if hasattr(a, "shape") and hasattr(a, "dtype"):
            sh = getattr(a, "sharding", None)
            sh = getattr(sh, "sharding", sh)
            sig.append((tuple(int(d) for d in a.shape), str(a.dtype), sh))
        else:
            sig.append(a)
    return treedef, tuple(sig)


class _DeferredContextCompiled:
    """Transparent ``Compiled`` proxy that lazily ensures traced distributed contexts on execution."""

    __slots__ = ("_compiled", "_contexts", "__weakref__")

    def __init__(self, compiled, contexts: tuple):
        self._compiled = compiled
        self._contexts = tuple(contexts)

    def __call__(self, *args, **kwargs):
        if self._contexts:
            from distrib_la._cusolvermp import ensure_traced_contexts
            ensure_traced_contexts(self._contexts)
        return self._compiled(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._compiled, name)

    def __repr__(self) -> str:
        return repr(self._compiled)


class _DeferredContextLowered:
    """Transparent ``Lowered`` proxy carrying traced distributed contexts into ``.compile()``."""

    __slots__ = ("_lowered", "_contexts", "__weakref__")

    def __init__(self, lowered, contexts: tuple):
        self._lowered = lowered
        self._contexts = tuple(contexts)

    def compile(self, *args, **kwargs):
        ex = self._lowered.compile(*args, **kwargs)
        if not self._contexts:
            return ex
        return _DeferredContextCompiled(ex, self._contexts)

    def __getattr__(self, name: str):
        return getattr(self._lowered, name)

    def __repr__(self) -> str:
        return repr(self._lowered)


class _DeferredContextJit:
    """Transparent ``jax.jit`` proxy whose ``.lower()`` records contexts without opening them."""

    __slots__ = ("_jitted", "__weakref__")

    def __init__(self, jitted):
        self._jitted = jitted

    def lower(self, *args, **kwargs):
        from distrib_la._cusolvermp import record_traced_contexts
        with record_traced_contexts() as ctxs:
            low = self._jitted.lower(*args, **kwargs)
        ctxs_t = tuple(ctxs)
        return _DeferredContextLowered(low, ctxs_t) if ctxs_t else low

    def __call__(self, *args, **kwargs):
        return self._jitted(*args, **kwargs)

    def __getattr__(self, name: str):
        return getattr(self._jitted, name)

    def __repr__(self) -> str:
        return repr(self._jitted)


def checked_program(fn, mesh, out_shardings, in_shardings=None, compiler_options=None, donate_argnums=()):
    """A caller's jitted program over checked solves, run as an eager eigh is.

    The first program holds each checked solve's first attempt and check and
    returns their mesh-reduced failure flag and error tables; only when the
    flag is set does the whole-chain program run: every solve's whole chain,
    every stack on the whole mesh, refused by name if a solve fails every
    attempt. The notices print on the host from the returned tables. A
    program with no checked solve returns no flag and is never synced on.
    ``call.lower`` lowers the first-attempt program (matching ``call.compiled``
    and cached per operand signature so pricing via ``lower(*args).compile()``
    and executing via ``call(*args)`` / ``call.compiled(*args)`` compile ONCE,
    reserving the whole-chain retry program strictly for failed-check retries).
    Lowering and compilation run inside ``record_traced_contexts()`` so live
    cuSOLVERMp/NCCL contexts are never opened until actual execution.
    A caller that runs ``call.lower(*args).compile()`` itself hands that
    executable's ``(out, status)`` to ``call.finish(args, result)``, which
    fast-returns ``out`` on a passing first attempt or triggers the retry chain,
    prints notices, and refuses by name if every attempt fails.
    ``call.compiled(*args)`` caches the first-phase executable per operand
    signature and shares it with direct ``call(*args)`` and ``call.lower(*args)``
    invocations.
    ``donate_argnums`` donates to the whole-chain retry program only: the first
    attempt never donates, so its retry reads the operands intact.
    """
    from distrib_la._cusolvermp import ensure_traced_contexts, record_traced_contexts
    rep = NamedSharding(mesh, P())
    phases = {phase: _in_phase(fn, phase) for phase in ("first", "all")}
    shardings = {} if in_shardings is None else dict(in_shardings=in_shardings)
    if compiler_options is not None:
        # Top-level jit only (the XLA option set, e.g. the latency-hiding scheduler).
        shardings["compiler_options"] = dict(compiler_options)
    first, again = (jax.jit(phases[phase], out_shardings=(out_shardings, rep),
                            donate_argnums=tuple(donate_argnums) if phase == "all" else (), **shardings)
                    for phase in ("first", "all"))
    _first_compiled: dict = {}
    _first_lowered: dict = {}
    _first_contexts: dict = {}
    _retry_compiled: dict = {}

    def _put(cache, key, value, limit=32):
        if len(cache) >= limit:
            cache.pop(next(iter(cache)))
        cache[key] = value
        return value

    def _lower_first(*args):
        with record_traced_contexts() as ctxs:
            low = first.lower(*args)
        ctxs_t = tuple(ctxs)
        wrapped = _DeferredContextLowered(low, ctxs_t) if ctxs_t else low
        return wrapped, ctxs_t

    def lower(*args):
        try:
            ckey = _cache_key(args)
        except TypeError:
            wrapped, _ = _lower_first(*args)
            return wrapped
        hit = _first_lowered.get(ckey)
        if hit is not None:
            return hit
        wrapped, ctxs_t = _lower_first(*args)
        _put(_first_contexts, ckey, ctxs_t)
        return _put(_first_lowered, ckey, wrapped)

    def _run_retry(args, retry=None):
        if retry is not None:
            if not isinstance(retry, _DeferredContextCompiled):
                r_ctxs = getattr(retry, "_contexts", ())
                if r_ctxs:
                    ensure_traced_contexts(r_ctxs)
            return retry(*args)
        try:
            ckey = _cache_key(args)
        except TypeError:
            ckey = None
        ex = None if ckey is None else _retry_compiled.get(ckey)
        if ex is None:
            with record_traced_contexts() as ctxs:
                low = again.lower(*args)
            ctxs_t = tuple(ctxs)
            raw_ex = low.compile()
            ex = _DeferredContextCompiled(raw_ex, ctxs_t) if ctxs_t else raw_ex
            if ckey is not None:
                _put(_retry_compiled, ckey, ex)
        if not isinstance(ex, _DeferredContextCompiled):
            r_ctxs = getattr(ex, "_contexts", ())
            if r_ctxs:
                ensure_traced_contexts(r_ctxs)
        return ex(*args)

    def report(phase, args, status, final):
        for (op, n, dtype, site), table in zip(phases[phase].infos[_signature(args)], status[1]):
            _notices((status[0], table), op, n, dtype, site, final=final)

    def finish(args, result, *, _from_retry: bool = False):
        out, status = result
        if not status:
            return out
        sig = _signature(args)
        if _from_retry or (sig in phases["all"].infos and sig not in phases["first"].infos):
            infos = phases["all"].infos[sig]
            _read_status(status[0], tuple(status[1]), [(n, dtype) for _, n, dtype, _ in infos])
            report("all", args, status, final=True)
            if _flag(status):
                raise ValueError(f"GATE distrib_la_result_check: a checked solve in the program at "
                                 f"{call_site()} failed every attempt (named above); result set to NaN")
            return out
        if not _flag(status):
            return out
        report("first", args, status, final=False)
        del out
        return finish(args, _run_retry(args), _from_retry=True)

    def call(*args):
        traced = any(isinstance(a, jax.core.Tracer) for a in jax.tree.leaves(args))
        ckey = None
        ex = None
        if not traced:
            try:
                ckey = _cache_key(args)
                ex = _first_compiled.get(ckey)
            except TypeError:
                pass
            if ex is None and ckey is not None:
                low = _first_lowered.get(ckey)
                if low is not None:
                    ex = _put(_first_compiled, ckey, low.compile())
        if ex is not None:
            if not isinstance(ex, _DeferredContextCompiled):
                ctxs_t = getattr(ex, "_contexts", ()) or (
                    _first_contexts.get(ckey, ()) if ckey is not None else ()
                )
                if ctxs_t:
                    ensure_traced_contexts(ctxs_t)
            out, status = ex(*args)
        else:
            if not traced and ckey is not None:
                ctxs_t = _first_contexts.get(ckey, ())
                if ctxs_t:
                    ensure_traced_contexts(ctxs_t)
            out, status = first(*args)
        if not status or not _flag(status):
            return out
        report("first", args, status, final=False)
        del out
        return finish(args, _run_retry(args), _from_retry=True)

    def runner(executable, retry=None):
        """Run the first program, reusing an admitted ``retry`` executable when supplied."""
        ex_ctxs = () if isinstance(executable, _DeferredContextCompiled) else getattr(executable, "_contexts", ())

        def run(*a):
            if ex_ctxs:
                ensure_traced_contexts(ex_ctxs)
            out, status = executable(*a)
            if not status or not _flag(status):
                return out
            report("first", a, status, final=False)
            del out
            return finish(a, _run_retry(a, retry=retry), _from_retry=True)
        return run

    def compiled(*args):
        """The first program compiled for ``args`` (its ``memory_analysis`` is what runs) and
        its :func:`runner`, cached per operand signature."""
        try:
            ckey = _cache_key(args)
        except TypeError:
            ckey = None
        executable = None if ckey is None else _first_compiled.get(ckey)
        if executable is None:
            low = None if ckey is None else _first_lowered.get(ckey)
            if low is None:
                low, ctxs_t = _lower_first(*args)
                if ckey is not None:
                    _put(_first_lowered, ckey, low)
                    _put(_first_contexts, ckey, ctxs_t)
            executable = low.compile()
            if ckey is not None:
                _put(_first_compiled, ckey, executable)
        return executable, runner(executable)
    call.lower, call.finish, call.compiled, call.runner = lower, finish, compiled, runner
    return call


#: Sites whose traced status took the host-callback fallback (warned once each).
_HOST_CALLBACK_SITES: set = set()


def _traced_notice_callback_safe() -> bool:
    """Standalone guard for diagnostic ``jax.debug.callback`` inside ``raise_if_failed``.

    Requires a local CPU device (otherwise JAX raises ``RuntimeError``) and skips
    diagnostic host callbacks on non-CPU, non-CUDA accelerators running JAX ``< 0.10``
    (e.g. Frontier ROCm JAX 0.9.1) so persistent compilation caching stays intact.
    """
    try:
        if not jax.local_devices(backend="cpu"):
            return False
    except Exception:                                      # noqa: BLE001
        return False
    try:
        if str(jax.default_backend()).lower() == "cpu":
            return True
        from lxkit import device_vendor
        local = jax.local_devices()
        vendor = device_vendor(local[0]) if local else "cpu"
        if vendor in ("cpu", "cuda"):
            return True
        import jax.version as jv
        vi = tuple(getattr(jv, "__version_info__", ()))
        return vi >= (0, 10)
    except Exception:                                      # noqa: BLE001
        return False


def raise_if_failed(status, op, n, dtype, site):
    """An eager call's notices and refusal: raise by name when any matrix failed every attempt.

    ``status`` is :func:`checked`'s ``(failed, errors)`` (or a stack of them,
    from a scan), replicated, so every rank reads the same values and raises
    together; only the printing depends on the rank. A traced status goes to
    the enclosing :func:`checked_program`, if any; a traced status outside
    one prints its notices through a host callback (the only program that
    keeps one, and so waits on the host at every call: it warns once per
    site, naming it).
    """
    if isinstance(status[0], jax.core.Tracer):
        if _program_context() is not None:
            _program_context()[1].append((status, (op, int(n), dtype, site)))
        else:
            if site not in _HOST_CALLBACK_SITES and jax.process_index() == 0:
                print(f"distrib_la: HOST CALLBACK: a checked {op} at {site} is traced outside "
                      f"distrib_la.checked_program, so the program holding it carries a host callback "
                      f"and waits on the host at every call; build that program with "
                      f"distrib_la.checked_program",
                      file=sys.stderr, flush=True)
            _HOST_CALLBACK_SITES.add(site)
            if _traced_notice_callback_safe():
                jax.debug.callback(lambda failed, errors: _notices((failed, errors), op, int(n), dtype, site,
                                                                   final=True), *status)
        return
    failed = _flag(status, n, dtype)          # every rank: the failure and notice bits, one read
    _notices(status, op, n, dtype, site, final=True)
    if failed:
        raise ValueError(refusal_message(op, n, dtype, site, "every"))


def matrix_sketch(a, mesh=None):
    """Before a factorization or solve that may consume ``a``: (A^H W, ||A||).  ``mesh``: ``a``
    is face-tiled there and its norm is added in rank order."""
    w = probes(a.shape[-1], a.dtype, salt=1)
    return _face_probe_product(a, w, mesh=mesh, adjoint=True), _norm(a, mesh, _face(a.ndim))


def rhs_sketch(b, mesh=None):
    """Before a solve that may consume ``b``: (W^H B, ||B||) (``b`` face-tiled on ``mesh``)."""
    w = probes(b.shape[-2], b.dtype, salt=1)
    projected = (jnp.conj(w.T) @ b if mesh is None else
                 jnp.conj(jnp.swapaxes(_face_probe_product(b, w, mesh=mesh, adjoint=True), -1, -2)))
    return projected, _norm(b, mesh, _face(b.ndim))


def solve_errors(sketch, x, mesh=None):
    """||W^H (A X - B)|| / (sqrt(k) (||A|| ||X|| + ||B||)) from the pre-solve sketches, largest over the stack.

    ``sketch`` is ``matrix_sketch(A) + rhs_sketch(B)``; W^H A X = (A^H W)^H X.
    """
    ahw, norm_a, whb, norm_b = sketch
    ahw_x = _probe_rows(ahw, mesh=mesh, source="y", target="x")
    projected = ((jnp.conj(jnp.swapaxes(ahw, -1, -2)) @ x) if mesh is None else
                 jnp.conj(jnp.swapaxes(_face_probe_product(x, ahw_x, mesh=mesh, adjoint=True), -1, -2))) - whb
    nd = x.ndim
    denom = norm_a * _norm(x, mesh, _face(nd)) + norm_b
    # W^H (A X - B): k probe rows, the right-hand-side columns on 'y' as in X
    error = safe_residual_ratio(
        _norm(projected, mesh, P(*((None,) * (nd - 1)), "y")),
        denom,
        scale=np.sqrt(PROBES),
        dtype=denom.dtype,
    )
    return (jnp.where(jnp.all(jnp.isfinite(x)), jnp.max(error), jnp.inf),)
