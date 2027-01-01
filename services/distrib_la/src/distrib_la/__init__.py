"""``distrib_la`` — distributed dense linear algebra over a JAX device mesh.

One public API for ``polar_factor``, ``eigh``, ``cholesky``, ``solve_lu`` and
``matmul`` on an ``('x','y')`` device mesh, over four backend families:
**scalapack/PBLAS** (CPU), **cusolvermp** (CUDA), **elpa** (ROCm eigh) and
**native** (pure JAX, everywhere).  A caller says what it wants computed and on which mesh;
which library runs is a resolved fact it can read but never has to
branch on.

THE PACKAGE IS THE PUBLIC API.  There is no separate facade module: everything
a consumer needs is a top-level name here, and importing
``distrib_la.<submodule>`` from outside is a layering violation the
monorepo's ``tools/lint/test_layering.py`` fails on.  That is what makes
"only distrib_la sees the provider families" checkable rather than
aspirational — ScaLAPACK, ELPA and cuSOLVERMp appear in
exactly one dependency edge in this package (:mod:`distrib_la.loader`, which
dlopens a ``.so`` by path) and in zero of its declared dependencies.

The surface
-----------
polar_factor(A, mesh, ...) -> (L, s)
    Square distributed polar/SVD through a Hermitian dilation and one planned
    Hermitian eigensolve.  The planned form separates eager resolution from
    the trace-safe operation used in streamed k-point loops.
``plan(op, mesh, *, backend='auto', n=None, batched_route=None, budget_bytes=None, price_only=False) -> Plan``
    Resolve once, then call.  ``batched_route=None`` means ``'batch_reshard'``,
    or ``'auto'`` when ``budget_bytes`` is given.  ``Plan(A)`` for one tile at ``P('x','y')``,
    ``Plan.batched(A_stack)`` for ``P(None,'x','y')``.  Eigenvalues come
    back replicated, eigenvectors as COLUMNS, on every backend.
``Plan.batched_route`` / ``BATCHED_ROUTES`` / ``BATCHED_SCAN_UNROLL``
    The batched surface is a ``lax.scan`` over the single-matrix op, and
    ``batched_route`` is the ONE place that says how a given stack will
    actually run: the scan, or the backend's own stacked entry where the
    library has one (a backend-internal optimization behind the same
    interface, never a second surface). The default third route moves the
    batch axis onto the mesh, runs the device-local native kernel, and moves
    matrix outputs back through explicit staged collectives. It is the
    shipping default; explicit ``auto`` restores provider/scan selection.
    Production selection is
    ``BATCHED_ROUTE_CHOICES = ('auto', 'batch_reshard')``.
``Plan.native_fn``
    A pure, trace-safe closure — native backends only — for a call site
    that needs the math INSIDE its own ``jit``.
``matmul(A, B, C=None, *, mesh, alpha=1, beta=0, transa='N', transb='N',
backend='auto', batched_route='batch_reshard')``
    Distributed rank-2 or batched rank-3 GEMM in the same face layout as a
    plan. The default performs x/y face-to-batch exchanges, local GEMM, then
    y/x inverse exchanges; ``batched_route='auto'`` runs :func:`panel_matmul`
    for every backend name but ``'off'``, which makes the staged route
    provider-free.
``gemm_plan(mesh, *, m, k, n, nq, dtype, backend='auto', alpha=1, beta=0,
layout='face', enable_active_range=False) -> GemmPlan``
    Resolve one N,N GEMM shape ONCE, for a caller
    that will call it many times from inside its own ``jax.jit``/
    ``lax.scan`` (G construction, per-tau Sigma projection).  ``GemmPlan(A,
    B, C=None, *, out=None)`` is trace-safe. With active ranges enabled,
    ``GemmPlan.active_range(A, B, lo, hi, C=None, *, out=None, weights=None)``
    contracts an exact dynamic interval in the fixed-size operands. Optional
    ``weights`` has shape ``(nq, k)``. When bounds are known before tracing,
    ``GemmPlan.prepare_active_range(lo, hi)`` returns a callable with the same
    operand, weighting and accumulation contract but no runtime bounds
    operands. The face layout runs :func:`panel_matmul`; the local panel
    products, like the axis layout's, use the device-bounds active-range
    kernel on CUDA and ROCm and bounded JAX dot panels on cpu
    (``ACTIVE_LOCAL_ROUTE``).
    See ``docs/services/distrib_la.md`` § Active ranges.
``project_out(Y, Q, n_valid=None, *, mesh, panel_bytes, spec, chunk=128, norms=True)``, ``column_norms(Y, *, mesh, panel_bytes, spec)``
    ``Y <- (1 - Q Q^H) Y`` IN PLACE on a column face ``(q, R, n)`` at
    ``P(None,None,flat)`` (every mesh axis flattened), ``Q`` replicated,
    ``chunk`` columns of ``Q`` at a time, each rank's columns streamed in
    panels of at most ``panel_bytes``; and the column norms, streamed the same
    way.  No program holds a second copy of ``Y``.
``replicated_gram(a, b=None, *, axes, mesh=None)``
    ``a^H b`` for row slabs split over ``axes``, on every rank, the partials
    added in rank order; inside a caller's ``shard_map`` (``mesh=None``) or in
    global view at ``P(axes, None)``.
``hermitian_part(a)``, ``adjoint_face(a)``, ``hermitian_block(block, off, corner)``, ``join_columns(a, b)``, ``diagonal_like(values, like)``, ``on_face(fn, out, *operands, **static)``
    Block glue for stacked ``[b, R, R]`` operators and ``[b, n, R]`` panels
    that keeps each result on its operand's ``('x','y')`` face. Eager
    concatenation and ``a + a^H`` of face-sharded arrays come out replicated;
    these run the same elementwise program with face output shardings, so
    values are bitwise equal. Traced or unsharded operands take the plain
    function.
``block_inverse(a, *, mesh, hermitian=True)``, ``block_inverse_local(a, *, hermitian=True)``, ``block_cholesky(a, *, mesh)``
    Inverse and ``(L, L^-1)`` Cholesky pair of positive definite stacks by
    block recursion: products only, no pivoting, no triangular solves.  The
    fast route for definite systems on several nodes; not positive definite
    comes back as NaN.
``complement_solve(pivoted, *, mesh) -> (A, 1 - A) -> A^-1 - 1``
    A Dyson solve by ``block_inverse`` where no pivots are needed, checked on
    probes; the pivoted solve runs only where the check fails.
``resolve_backend(op, requested, mesh, *, n=None) -> str``
    The raising probe.  ``n`` is decoupled from the operands on purpose:
    a caller that will pad can ask before it has built anything.
``list_backends(op, mesh) -> dict``
    The never-raising report, for startup banners.
``BACKEND_CHOICES``
    The vocabulary.  Importable with NO ``.so`` anywhere on the machine —
    a deck parser must not need the FFI layer to read a deck.
``dial_key() -> tuple``
    The factory-time cache-key aggregate.
``mesh_key(mesh) -> tuple``
    A stable, hashable mesh identity (axes, extents, platform, device ids)
    for any cache whose stored value does NOT retain the mesh.

Two phases, and they stay two
-----------------------------
``plan()`` is EAGER (it dlopens and reads ``jax.process_count()``); what it
returns is TRACE-SAFE.  Only platform and handler guards can fire at
resolve time — operand dtype, rank and extent are trace-time facts — so a
single-phase API would have to lie about when it checked.

Promise semantics
-----------------
A returned backend name means EVERY guard passed; the call cannot then
fail for an availability or geometry reason.  Explicit requests refuse
rather than downgrade; only ``auto`` demotes, and it announces on rank 0.
The worst measured defect in this tree was a silent route change that ran
to completion with rc=0 and a QP gap of −161 eV, so this is not
punctilio — it is the failure mode.
"""

from __future__ import annotations

import importlib
import sys
import types

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # blocks
    "add_face_diagonal": ("distrib_la.blocks", "add_face_diagonal"),
    "adjoint_face": ("distrib_la.blocks", "adjoint_face"),
    "all_finite_face": ("distrib_la.blocks", "all_finite_face"),
    "col_scale_face": ("distrib_la.blocks", "col_scale_face"),
    "diagonal_like": ("distrib_la.blocks", "diagonal_like"),
    "face_diagonal_mask": ("distrib_la.blocks", "face_diagonal_mask"),
    "face_sharding": ("distrib_la.blocks", "face_sharding"),
    "hermitian_block": ("distrib_la.blocks", "hermitian_block"),
    "hermitian_part": ("distrib_la.blocks", "hermitian_part"),
    "hermitian_part_checked": ("distrib_la.blocks", "hermitian_part_checked"),
    "join_columns": ("distrib_la.blocks", "join_columns"),
    "on_face": ("distrib_la.blocks", "on_face"),
    # block recursion & blocked 2D face Cholesky/TRSM
    "block_cholesky": ("distrib_la.block_inverse", "block_cholesky"),
    "block_cholesky_local": ("distrib_la.block_inverse", "block_cholesky_local"),
    "block_cholesky_factor": ("distrib_la.block_inverse", "block_cholesky_factor"),
    "block_cholesky_factor_local": ("distrib_la.block_inverse", "block_cholesky_factor_local"),
    "block_cho_solve": ("distrib_la.block_inverse", "block_cho_solve"),
    "block_cho_solve_local": ("distrib_la.block_inverse", "block_cho_solve_local"),
    "block_cho_solve_fwd": ("distrib_la.block_inverse", "block_cho_solve_fwd"),
    "block_cho_solve_fwd_local": ("distrib_la.block_inverse", "block_cho_solve_fwd_local"),
    "block_hpd_check": ("distrib_la.block_inverse", "block_hpd_check"),
    "block_hpd_check_local": ("distrib_la.block_inverse", "block_hpd_check_local"),
    "block_inverse": ("distrib_la.block_inverse", "block_inverse"),
    "complement_solve": ("distrib_la.block_inverse", "complement_solve"),
    "block_inverse_local": ("distrib_la.block_inverse", "block_inverse_local"),
    "block_potrs": ("distrib_la.block_inverse", "block_potrs"),
    "block_tri_solve": ("distrib_la.block_inverse", "block_tri_solve"),
    "block_tri_solve_local": ("distrib_la.block_inverse", "block_tri_solve_local"),
    # subspace & active_subspace
    "plan_orthogonalization": ("distrib_la.subspace", "plan_orthogonalization"),
    "plan_subspace": ("distrib_la.subspace", "plan_subspace"),
    "subspace_route": ("distrib_la.subspace", "subspace_route"),
    "SUBSPACE_ROUTE": ("distrib_la.subspace", "SUBSPACE_ROUTE"),
    "LocalSubspacePlan": ("distrib_la.active_subspace", "LocalSubspacePlan"),
    "plan_local_subspace": ("distrib_la.active_subspace", "plan_local_subspace"),
    # workspace
    "eigh_stack_bytes": ("distrib_la.workspace", "eigh_stack_bytes"),
    "eigh_stack_proposal": ("distrib_la.workspace", "eigh_stack_proposal"),
    "resharded_eigh_scratch": ("distrib_la.workspace", "resharded_eigh_scratch"),
    "local_eigh_workspace": ("distrib_la.workspace", "local_eigh_workspace"),
    "local_lu_workspace": ("distrib_la.workspace", "local_lu_workspace"),
    "lu_workspace_bytes": ("distrib_la.workspace", "lu_workspace_bytes"),
    "lu_workspace_model": ("distrib_la.workspace", "lu_workspace_model"),
    "lu_workspace_query": ("distrib_la.workspace", "lu_workspace_query"),
    "matmul_workspace_bytes_per_rank": ("distrib_la.workspace", "matmul_workspace_bytes_per_rank"),
    "provider_contexts": ("distrib_la.workspace", "provider_contexts"),
    "release_workspace": ("distrib_la.workspace", "release_workspace"),
    "supports_donated_distributed_la": ("distrib_la.workspace", "supports_donated_distributed_la"),
    "distributed_tile_multiplier": ("distrib_la.workspace", "distributed_tile_multiplier"),
    "lu_context_layouts": ("distrib_la.workspace", "lu_context_layouts"),
    # lazy distributed context lifecycle (trace/price pure key vs exec init)
    "pricing_only": ("distrib_la._cusolvermp", "pricing_only"),
    "record_traced_contexts": ("distrib_la._cusolvermp", "record_traced_contexts"),
    "ensure_traced_contexts": ("distrib_la._cusolvermp", "ensure_traced_contexts"),
    # loader
    "dial_key": ("distrib_la.loader", "dial_key"),
    "has_target": ("distrib_la.loader", "has_target"),
    "probe_target": ("distrib_la.loader", "probe_target"),
    # matmul & matmul_plan & _panel_matmul & _column_panels
    "MATMUL_BACKEND_CHOICES": ("distrib_la.matmul", "MATMUL_BACKEND_CHOICES"),
    "matmul": ("distrib_la.matmul", "matmul"),
    "resolve_matmul_backend": ("distrib_la.matmul", "resolve_matmul_backend"),
    "route_bytes": ("distrib_la.matmul", "route_bytes"),
    "staged_fits": ("distrib_la.matmul", "staged_fits"),
    "summa_panel_bytes": ("distrib_la.matmul", "summa_panel_bytes"),
    "GemmPlan": ("distrib_la.matmul_plan", "GemmPlan"),
    "gemm_plan": ("distrib_la.matmul_plan", "gemm_plan"),
    "local_gemm_plan": ("distrib_la.matmul_plan", "local_gemm_plan"),
    "batch_gram": ("distrib_la._panel_matmul", "batch_gram"),
    "cuda_lhs_compiler_options": ("distrib_la._panel_matmul", "cuda_lhs_compiler_options"),
    "cuda_lhs_jit": ("distrib_la._panel_matmul", "cuda_lhs_jit"),
    "panel_matmul": ("distrib_la._panel_matmul", "panel_matmul"),
    "column_norms": ("distrib_la._column_panels", "column_norms"),
    "project_out": ("distrib_la._column_panels", "project_out"),
    "replicated_gram": ("distrib_la._column_panels", "replicated_gram"),
    # plan
    "RoomExhausted": ("distrib_la.plan", "RoomExhausted"),
    "room_class": ("distrib_la.plan", "room_class"),
    "room_or_exhausted": ("distrib_la.plan", "room_or_exhausted"),
    "room_test": ("distrib_la.plan", "room_test"),
    "workspace_bytes_per_rank": ("distrib_la.plan", "workspace_bytes_per_rank"),
    "ANALYTIC_TILE_BYTES": ("distrib_la.plan", "ANALYTIC_TILE_BYTES"),
    "BATCH_EIGH_TILES": ("distrib_la.plan", "BATCH_EIGH_TILES"),
    "BATCHED_ROUTE_CHOICES": ("distrib_la.plan", "BATCHED_ROUTE_CHOICES"),
    "BATCHED_ROUTE_DEFAULT": ("distrib_la.plan", "BATCHED_ROUTE_DEFAULT"),
    "BATCHED_ROUTES": ("distrib_la.plan", "BATCHED_ROUTES"),
    "BATCHED_SCAN_UNROLL": ("distrib_la.plan", "BATCHED_SCAN_UNROLL"),
    "CHOLESKY_LOCAL_TILES": ("distrib_la.plan", "CHOLESKY_LOCAL_TILES"),
    "DONATES": ("distrib_la.plan", "DONATES"),
    "ONE_DEVICE_LU_TILES": ("distrib_la.plan", "ONE_DEVICE_LU_TILES"),
    "ROUTE_BACKEND_BATCHED": ("distrib_la.plan", "ROUTE_BACKEND_BATCHED"),
    "ROUTE_BATCH_RESHARD": ("distrib_la.plan", "ROUTE_BATCH_RESHARD"),
    "ROUTE_SCAN": ("distrib_la.plan", "ROUTE_SCAN"),
    "SINGLE_MATRIX_DISTRIBUTE_BYTES": ("distrib_la.plan", "SINGLE_MATRIX_DISTRIBUTE_BYTES"),
    "Plan": ("distrib_la.plan", "Plan"),
    "RouteDecision": ("distrib_la.plan", "RouteDecision"),
    "RoutingDecision": ("distrib_la.plan", "RoutingDecision"),
    "StackRoute": ("distrib_la.plan", "StackRoute"),
    "analytic_op_bytes": ("distrib_la.plan", "analytic_op_bytes"),
    "analytic_single_matrix_bytes": ("distrib_la.plan", "analytic_single_matrix_bytes"),
    "decide_route": ("distrib_la.plan", "decide_route"),
    "mesh_is_faster": ("distrib_la.plan", "mesh_is_faster"),
    "eigh_rounds": ("distrib_la.plan", "eigh_rounds"),
    "ensure_sharding": ("distrib_la.plan", "ensure_sharding"),
    "new_stack_routes": ("distrib_la.plan", "new_stack_routes"),
    "plan": ("distrib_la.plan", "plan"),
    "record_routing_decision": ("distrib_la.plan", "record_routing_decision"),
    "reset_routing_decisions": ("distrib_la.plan", "reset_routing_decisions"),
    "routing_decisions": ("distrib_la.plan", "routing_decisions"),
    # polar
    "PolarPlan": ("distrib_la.polar", "PolarPlan"),
    "plan_polar_factor": ("distrib_la.polar", "plan_polar_factor"),
    "polar_factor": ("distrib_la.polar", "polar_factor"),
    "right_singular_vectors": ("distrib_la.polar", "right_singular_vectors"),
    "leading_eigenvectors": ("distrib_la.polar", "leading_eigenvectors"),
    "leading_eigenvectors_above": ("distrib_la.polar", "leading_eigenvectors_above"),
    "retain_leading_eigenvectors": ("distrib_la.polar", "retain_leading_eigenvectors"),
    # resolve
    "BACKEND_CHOICES": ("distrib_la.resolve", "BACKEND_CHOICES"),
    "VENDOR_DISTRIBUTED_BACKENDS": ("distrib_la.resolve", "VENDOR_DISTRIBUTED_BACKENDS"),
    "DISTRIBUTED_PROVIDERS": ("distrib_la.resolve", "DISTRIBUTED_PROVIDERS"),
    "CHOLESKY_BACKENDS": ("distrib_la.resolve", "CHOLESKY_BACKENDS"),
    "EIGH_BACKENDS": ("distrib_la.resolve", "EIGH_BACKENDS"),
    "LU_BACKENDS": ("distrib_la.resolve", "LU_BACKENDS"),
    "NATIVE": ("distrib_la.resolve", "NATIVE"),
    "NATIVE2D": ("distrib_la.resolve", "NATIVE2D"),
    "ONE_DEVICE": ("distrib_la.resolve", "ONE_DEVICE"),
    "OPS": ("distrib_la.resolve", "OPS"),
    "backend_module": ("distrib_la.resolve", "backend_module"),
    "distributed_backend_available": ("distrib_la.resolve", "distributed_backend_available"),
    "list_backends": ("distrib_la.resolve", "list_backends"),
    "mesh_is_cpu": ("distrib_la.resolve", "mesh_is_cpu"),
    "mesh_key": ("distrib_la.resolve", "mesh_key"),
    "mesh_platform": ("distrib_la.resolve", "mesh_platform"),
    "one_device_max_n": ("distrib_la.resolve", "one_device_max_n"),
    "one_device_round_n": ("distrib_la.resolve", "one_device_round_n"),
    "resolve_backend": ("distrib_la.resolve", "resolve_backend"),
    "size_route_note": ("distrib_la.resolve", "size_route_note"),
    # local / batch / result_check / tolerance / nonnegative / chol_qr
    "active_weights_on_load": ("distrib_la._active_local", "active_weights_on_load"),
    "batch_layout": ("distrib_la._batch_reshard", "batch_layout"),
    "is_batch_layout": ("distrib_la._batch_reshard", "is_batch_layout"),
    "local_batch": ("distrib_la._batch_reshard", "local_batch"),
    "all_ranks_agree": ("distrib_la._result_check", "_all_ranks"),
    "checked_local_eigh": ("distrib_la._result_check", "checked_local_eigh"),
    "checked_program": ("distrib_la._result_check", "checked_program"),
    "checked_shapes": ("distrib_la._result_check", "checked_shapes"),
    "native_eigh_jacobi": ("distrib_la._result_check", "native_eigh_jacobi"),
    "eigh_local": ("distrib_la.local_eigh", "eigh_local"),
    "eigh_route": ("distrib_la.local_eigh", "eigh_route"),
    "COMPLEX_EIGH_ROUTE": ("distrib_la.local_eigh", "COMPLEX_EIGH_ROUTE"),
    "svd_local": ("distrib_la.local_svd", "svd_local"),
    "lstsq_local": ("distrib_la.local_svd", "lstsq_local"),
    "lstsq_hessenberg_local": ("distrib_la.local_svd", "lstsq_hessenberg_local"),
    "LOCAL_LU_ROUTE": ("distrib_la.local_lu", "LOCAL_LU_ROUTE"),
    "lu_solve_local": ("distrib_la.local_lu", "lu_solve_local"),
    "solve_local": ("distrib_la.local_lu", "solve_local"),
    "solve_local_hpd_or_lu": ("distrib_la.local_lu", "solve_local_hpd_or_lu"),
    "local_lu_routes": ("distrib_la.local_lu", "routes"),
    "tri_solve_local": ("distrib_la.local_lu", "tri_solve_local"),
    "ROUNDOFF_MARGIN": ("distrib_la.tolerance", "ROUNDOFF_MARGIN"),
    "roundoff_tol": ("distrib_la.tolerance", "roundoff_tol"),
    "solve_nonnegative_quadratic": ("distrib_la.nonnegative", "solve_nonnegative_quadratic"),
    "batched_chol_qr2": ("distrib_la.chol_qr", "batched_chol_qr2"),
    "batched_gram_right_svd": ("distrib_la.chol_qr", "batched_gram_right_svd"),
    "batched_hermitian_subspace_eigh": ("distrib_la.chol_qr", "batched_hermitian_subspace_eigh"),
    "chol_qr2": ("distrib_la.chol_qr", "chol_qr2"),
    "distributed_chol_qr2": ("distrib_la.chol_qr", "distributed_chol_qr2"),
    "face_chol_qr2": ("distrib_la.chol_qr", "face_chol_qr2"),
    # distributed face Cholesky factor + repeated triangular solves
    "CholeskyFacePlan": ("distrib_la._cholesky_face", "CholeskyFacePlan"),
    "plan_cholesky_face": ("distrib_la._cholesky_face", "plan_cholesky_face"),
    "cholesky_factor": ("distrib_la._cholesky_face", "cholesky_factor"),
    "cholesky_handle_raw": ("distrib_la._cholesky_face", "cholesky_handle_raw"),
    "cholesky_solve": ("distrib_la._cholesky_face", "cholesky_solve"),
    "cholesky_workspace_bytes": ("distrib_la._cholesky_face", "cholesky_workspace_bytes"),
    "potrf_effective_block": ("distrib_la._cholesky_face", "potrf_effective_block"),
    "potrf_padded_extent": ("distrib_la._cholesky_face", "potrf_padded_extent"),
    "potrf_padded_tile": ("distrib_la._cholesky_face", "potrf_padded_tile"),
    "potrf_relabel_block": ("distrib_la._cholesky_face", "potrf_relabel_block"),
    "resolve_cholesky_face_backend": ("distrib_la._cholesky_face", "resolve_cholesky_face_backend"),
    "wrap_cholesky_handle": ("distrib_la._cholesky_face", "wrap_cholesky_handle"),
}


_SHADOWING_SUBMODULES: frozenset[str] = frozenset(
    mod_name.rsplit(".", 1)[-1]
    for sym, (mod_name, _) in _LAZY_EXPORTS.items()
    if sym == mod_name.rsplit(".", 1)[-1]
)


class _LazyDistribLAModule(types.ModuleType):
    """Prevent ``import distrib_la.<submod>`` from clobbering same-named public functions
    (``distrib_la.plan``, ``distrib_la.matmul``) with the submodule object."""

    def __setattr__(self, name: str, value) -> None:
        if name in _SHADOWING_SUBMODULES and isinstance(value, types.ModuleType):
            value = getattr(value, _LAZY_EXPORTS[name][1])
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _LazyDistribLAModule


def __getattr__(name: str):
    spec = _LAZY_EXPORTS.get(name)
    if spec is not None:
        mod_name, attr_name = spec
        val = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))

__all__ = [
    "solve_nonnegative_quadratic",
    "eigh_local", "eigh_route", "COMPLEX_EIGH_ROUTE",
    "svd_local", "lstsq_local", "lstsq_hessenberg_local",
    "solve_local", "solve_local_hpd_or_lu", "lu_solve_local", "tri_solve_local", "local_lu_routes", "LOCAL_LU_ROUTE",
    "local_batch", "batch_layout", "is_batch_layout",
    "block_cholesky", "block_cholesky_local",
    "block_cholesky_factor", "block_cholesky_factor_local",
    "block_cho_solve", "block_cho_solve_local",
    "block_cho_solve_fwd", "block_cho_solve_fwd_local",
    "block_hpd_check", "block_hpd_check_local",
    "block_inverse", "block_inverse_local", "complement_solve",
    "block_potrs", "block_tri_solve", "block_tri_solve_local",
    "LocalSubspacePlan", "plan_local_subspace", "plan_subspace",
    "plan_orthogonalization", "subspace_route", "SUBSPACE_ROUTE",
    # face-pinned block glue for stacked [b, R, R] operators
    "face_sharding", "face_diagonal_mask", "on_face", "hermitian_part",
    "hermitian_part_checked", "adjoint_face", "col_scale_face",
    "add_face_diagonal", "all_finite_face", "hermitian_block",
    "join_columns", "diagonal_like",
    # plan & unified analytic byte-driven routing
    "Plan", "plan", "StackRoute", "RouteDecision", "RoutingDecision",
    "ANALYTIC_TILE_BYTES", "SINGLE_MATRIX_DISTRIBUTE_BYTES",
    "BATCH_EIGH_TILES", "ONE_DEVICE_LU_TILES", "CHOLESKY_LOCAL_TILES",
    "analytic_op_bytes", "analytic_single_matrix_bytes", "decide_route", "mesh_is_faster",
    "record_routing_decision", "routing_decisions", "reset_routing_decisions",
    "eigh_rounds", "RoomExhausted", "room_class", "room_or_exhausted", "room_test",
    "new_stack_routes", "ensure_sharding", "DONATES",
    "all_ranks_agree", "checked_local_eigh", "checked_program", "checked_shapes", "native_eigh_jacobi",
    # native dense workspace queries (no allocation)
    "workspace_bytes_per_rank", "matmul_workspace_bytes_per_rank", "local_eigh_workspace", "local_lu_workspace", "eigh_stack_bytes", "eigh_stack_proposal", "resharded_eigh_scratch", "lu_workspace_bytes", "lu_workspace_model", "lu_workspace_query", "route_bytes", "staged_fits", "provider_contexts",
    "release_workspace", "supports_donated_distributed_la", "distributed_tile_multiplier", "lu_context_layouts",
    "pricing_only", "record_traced_contexts", "ensure_traced_contexts",
    # polar / SVD
    "PolarPlan", "plan_polar_factor", "polar_factor",
    "right_singular_vectors", "leading_eigenvectors", "leading_eigenvectors_above",
    "retain_leading_eigenvectors",
    # distributed matrix multiplication
    "matmul", "resolve_matmul_backend", "MATMUL_BACKEND_CHOICES", "summa_panel_bytes",
    # planned N,N GEMM (trace-safe, for hot loops)
    "GemmPlan", "gemm_plan", "local_gemm_plan", "panel_matmul", "batch_gram",
    "cuda_lhs_compiler_options", "cuda_lhs_jit",
    # in-place column-panel projection and the replicated Gram (flattened mesh)
    "project_out", "column_norms", "replicated_gram",
    # the batched route toggle and its dial
    "BATCHED_ROUTES", "ROUTE_SCAN", "ROUTE_BACKEND_BATCHED",
    "ROUTE_BATCH_RESHARD", "BATCHED_ROUTE_CHOICES", "BATCHED_ROUTE_DEFAULT",
    "BATCHED_SCAN_UNROLL",
    # resolution
    "resolve_backend", "distributed_backend_available", "list_backends", "backend_module",
    "BACKEND_CHOICES", "VENDOR_DISTRIBUTED_BACKENDS", "DISTRIBUTED_PROVIDERS",
    "EIGH_BACKENDS", "CHOLESKY_BACKENDS", "LU_BACKENDS",
    "OPS", "NATIVE", "NATIVE2D", "ONE_DEVICE",
    "one_device_max_n", "one_device_round_n", "size_route_note",
    "mesh_platform", "mesh_is_cpu", "mesh_key",
    # whether a platform's active-range GEMM weights its operand as it loads it
    "active_weights_on_load",
    # capability
    "probe_target", "has_target", "dial_key",
    # round-off tolerance of every linear-algebra check
    "roundoff_tol", "ROUNDOFF_MARGIN",
    # backend-neutral batched and distributed 2-pass Cholesky-QR
    "chol_qr2", "batched_chol_qr2", "batched_gram_right_svd",
    "batched_hermitian_subspace_eigh", "distributed_chol_qr2", "face_chol_qr2",
    # distributed face Cholesky factor + repeated triangular solves (potrf + potrs)
    "CholeskyFacePlan", "plan_cholesky_face",
    "cholesky_factor", "cholesky_solve", "cholesky_workspace_bytes",
    "cholesky_handle_raw", "wrap_cholesky_handle", "resolve_cholesky_face_backend",
    "potrf_padded_extent", "potrf_padded_tile", "potrf_relabel_block", "potrf_effective_block",
]
