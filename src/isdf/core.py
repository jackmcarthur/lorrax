"""ISDF core primitives: ψ + centroids -> ζ interpolation vectors; see docs/architecture/zeta_fit_mubatch.md."""
import math
import os
from functools import lru_cache, partial

import numpy as np
import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from jax import shard_map

from common import rank_criterion
from common import spectral_closure
from common import timing
from common.log import get_logger, message as log_message, record
from runtime.padding import solve_at_logical
# Face-layout CCT: the (s,mu) GEMM-seam merge/split the
# two-face carrier and the face G-build already use.  ``common/`` layer,
# same as everything else this module imports -- no ``gw`` dependency.
from common.contract_bands import merge_spin_centroid
from ffi import _services      # noqa: F401  (path bootstrap; dies with the
                                 # owner's workspace fix -- see _services.py)

_services.ensure_on_path()

log = get_logger(__name__)
_WARNED_CHARGE_FACTOR_PROBE_FALLBACK: set[tuple[str, str]] = set()

# The distributed-linalg PUBLIC API: the q-local batch layout, mesh probing
# and the STABLE mesh cache key.
#
# ``mesh_key`` rather than ``id(mesh)`` for the two ANNOUNCEMENT sets below:
# id() is only safe where the cached value retains the mesh (every kernel
# cache in this file does; a set of strings does not), and the failure mode
# when it does not is a stale HIT on a recycled id.
from distrib_la import (                                            # noqa: E402
    batch_layout as linalg_batch_layout,
    is_batch_layout as linalg_is_batch_layout,
    mesh_key as _mesh_key,
)


def host_rss_gb() -> float:
    """This process's resident set size in GB, from ``/proc/self/status``; see docs/architecture/zeta_fit_mubatch.md."""
    try:
        with open("/proc/self/status", "r") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return float(line.split()[1]) / (1024.0 * 1024.0)
    except Exception:
        pass
    return -1.0


# ============================================================================
# Open-spin pair density: P_k,ab(μ, ν) = Σ_n ψ*_{n,k,a}(μ) ψ_{n,k,b}(ν)
# ============================================================================
#
# One pair-density convention for every channel (charge γ̃^0 = I_4 AND
# transverse γ̃^i = α^i).  The (αβ) spin axes stay OPEN through the
# pair-density and IFFT steps; γ̃·γ̃ contraction happens at the post-IFFT
# reduction inside :func:`c_q_from_psi_sm` and route G's Z build
# (:mod:`isdf.zeta_mubatch`).  For γ̃^i, γ̃^j = α^l, α^l' it produces
#
#     C_q^{μ_L, ν_L}(μ,ν) = Σ_{k, αβα'β'} P*_{αβ}(μ,ν;k-q)
#                              · γ̃^{μ_L}_{αα'} γ̃^{ν_L}_{ββ'}
#                              · P_{α'β'}(μ,ν;k)
#
# The hot CCT/ZCT path never materialises P_k_ab globally; everything
# happens inside the monolithic shard_map kernels below.

# Compiled-kernel cache (keyed by shape/dtype/sharding), module-level so
# repeated calls reuse one traced kernel.
_pair_pipeline_sm_cache = {}  # pair-density shard_map pipeline kernel


@partial(jax.jit, donate_argnums=(0,))
def _ordered_pair_normal_equations(normal_eq, q_neg_idx):
	"""Device kernel for the exact ``LR + RL`` normal-equation sum."""
	return normal_eq + jnp.conj(jnp.take(normal_eq, q_neg_idx, axis=0))


@lru_cache(maxsize=16)
def _ordered_pair_normal_equations_sharded_kernel(mesh, spec):
	"""Cached rank-local LR+RL completion kernel for leading-replicated q arrays."""
	def _local(c, idx):
		return c + jnp.conj(jnp.take(c, idx, axis=0))

	return jax.jit(shard_map(
		_local, mesh=mesh, in_specs=(spec, P()),
		out_specs=spec, check_vma=False), donate_argnums=(0,))


def _ordered_pair_normal_equations_sharded(normal_eq, q_neg_idx, sharding):
	"""The same sum on a carrier whose leading q axis is replicated: rank-local.

	``q_neg_idx`` permutes the replicated axis, so every rank completes its own
	``(mu_X, nu_Y)`` tile from its own rows; the elementwise conjugate keeps
	the tile in place.  No cross-rank value is formed (2026-09-21).
	"""
	return _ordered_pair_normal_equations_sharded_kernel(
		sharding.mesh, sharding.spec)(normal_eq, q_neg_idx)


def complete_ordered_pair_normal_equations(normal_eq, q_neg_idx):
	"""Complete an LR normal equation to the conjugation-closed LR+RL set; see docs/architecture/zeta_fit_mubatch.md."""
	if getattr(normal_eq, "ndim", 0) < 1:
		raise ValueError(
			"complete_ordered_pair_normal_equations: normal_eq must have a "
			"leading full-q axis.")
	nq = int(normal_eq.shape[0])
	neg = np.asarray(q_neg_idx, dtype=np.int32)
	if neg.shape != (nq,):
		raise ValueError(
			"complete_ordered_pair_normal_equations: q_neg_idx must have "
			f"shape ({nq},); got {neg.shape}.")
	if (np.any(neg < 0) or np.any(neg >= nq)
			or not np.array_equal(np.sort(neg), np.arange(nq))
			or not np.array_equal(neg[neg], np.arange(nq))):
		raise ValueError(
			"complete_ordered_pair_normal_equations: q_neg_idx must be an "
			"involutive permutation of the full q axis.")
	sharding = getattr(normal_eq, "sharding", None)
	if (isinstance(sharding, NamedSharding) and len(sharding.spec) >= 1
			and sharding.spec[0] is None
			and any(axis is not None for axis in sharding.spec[1:])):
		from common.collectives import device_put_process_local_cached
		neg_dev = device_put_process_local_cached(neg, NamedSharding(sharding.mesh, P()))
		return _ordered_pair_normal_equations_sharded(
			normal_eq, neg_dev, sharding)
	return _ordered_pair_normal_equations(normal_eq, neg)


def _conv_kpair_static_gamma(gamma, ns: int):
	"""Host-stable monomial data for the conv_kpair attribute ABI; see docs/architecture/zeta_fit_mubatch.md."""
	if gamma is None:
		return (np.arange(ns, dtype=np.int64),
		        np.ones(ns, dtype=np.complex128))
	perm, phase = gamma
	return (np.asarray(perm, dtype=np.int64).reshape(ns),
	        np.asarray(phase, dtype=np.complex128).reshape(ns))


def _conv_kpair_setup(mesh_xy, kgrid, ns, gamma_L, gamma_R):
	"""The k-convolution router's post-pair callable for this mesh, and its cache key."""
	from common.fft_helpers import make_fused_conv_kpair

	p_l, ph_l = _conv_kpair_static_gamma(gamma_L, ns)
	p_r, ph_r = _conv_kpair_static_gamma(gamma_R, ns)
	gamma_key = (
		tuple(int(v) for v in p_l), tuple(complex(v) for v in ph_l),
		tuple(int(v) for v in p_r), tuple(complex(v) for v in ph_r),
	)
	kernel = make_fused_conv_kpair(
		mesh_xy, kgrid, perm_l=p_l, phase_l=ph_l,
		perm_r=p_r, phase_r=ph_r, norm="forward")
	return kernel, gamma_key


def _parent_conv_tables_local(plan, left_perm, left_L, right_perm, right_L):
	"""The native parent-load convolution's operands from this rank's local endpoint tables."""
	from symmetry_maps import open_spin_block_coefficient
	ns = int(plan.nspinor)
	coef = jnp.stack([open_spin_block_coefficient(plan.spin_action_full, a, b)
	                 for a in range(ns) for b in range(ns)], axis=1)
	return (jnp.asarray(plan.irr_idx, jnp.int32),
	        jnp.asarray(plan.sym_idx, jnp.int32),
	        jnp.asarray(left_perm, jnp.int32),
	        jnp.asarray(right_perm, jnp.int32),
	        jnp.asarray(left_L, jnp.float64),
	        jnp.asarray(right_L, jnp.float64),
	        jnp.asarray(plan.k_parent_frac, jnp.float64),
	        jnp.asarray(np.asarray(plan.sym_idx) >= plan.n_sym_spatial, jnp.int32),
	        coef.reshape(plan.n_full, ns*ns, ns*ns),
	        coef.reshape(plan.n_full, ns*ns, ns*ns))


def _parent_local_tables(plan, right_perm, right_wraps, mu_loc, nu_loc):
	"""This rank's X slice of the plan's centroid tables and Y slice of the right tables."""
	x = jax.lax.axis_index('x') * mu_loc
	y = jax.lax.axis_index('y') * nu_loc
	def local(table, start, width, dtype):
		return jax.lax.dynamic_slice_in_dim(jnp.asarray(table, dtype), start, width, axis=1)
	return (local(plan.centroid_local_perm, x, mu_loc, jnp.int32),
	        local(plan.L_table, x, mu_loc, jnp.float64),
	        local(right_perm, y, nu_loc, jnp.int32),
	        local(right_wraps, y, nu_loc, jnp.float64))


def _parent_conv_vertices(tables, vertex_l, vertex_r):
	"""Fold the post-unfold monomial into the right coefficient before the final conjugate."""
	perm_l, phase_l = vertex_l
	perm_r, phase_r = vertex_r
	if perm_l is None and perm_r is None:
		return tables
	ns = math.isqrt(tables[-1].shape[1])
	if perm_l is None:
		perm_l, phase_l = jnp.arange(ns), jnp.ones(ns)
	if perm_r is None:
		perm_r, phase_r = jnp.arange(ns), jnp.ones(ns)
	pairs = (perm_l[:, None] * ns + perm_r[None, :]).reshape(-1)
	phase = (phase_l[:, None] * phase_r[None, :]).reshape(-1)
	return (*tables[:-1], tables[-1][:, pairs, :] * jnp.conj(phase)[None, :, None])


# Cache for ISDF pipeline jitted functions
_isdf_pipeline_cache = {}  # ISDF pipeline (c_q from psi_sm) kernels
_isdf_ahead_futures = {}   # variant_key -> (Future[Compiled], zero, meta)


# ============================================================================
# Full zeta fitting pipeline with z-chunk loop and HDF5 output
# ============================================================================


# ============================================================================
# Monolithic shard_map pair pipelines — pair density + IFFT + γ̃·γ̃ + FFT
# fused into ONE shard_map.  Take wavefunction tensors directly
# (skipping the standalone rank-5 pair-density buffer); inside the
# shard_map region everything is local-per-rank and the FFTs run via
# direct ``jnp.fft.ifftn`` / ``jnp.fft.fftn`` calls (no nested
# ``make_flat_k_*`` helper — same approach as
# ``wfn_transforms.to_rchunk``).  No nested shard_maps, no helper
# boundary that could let XLA re-globalise the pair density.
#
# Why monolithic: a decomposed chain (pair density → IFFT → γ̃-contract
# → FFT each as its own jit) lands at 5 concurrent rank-5 pair-density
# slots in XLA's BufferAssignment (~4 GiB each at MoS2 3×3 bispinor:
# ``nk · ns² · n_rmu_local · col_local · 16``), pegging the kernel
# preallocated-temp peak at 21 GiB on a 28 GiB budget.  Folding into
# one shard_map drops the slot count to 3 (saving the standalone IFFT
# outputs + the gamma-contract intermediate), bringing the kernel peak
# to 13 GiB.
# ============================================================================





def downfold_gram_col_tile(nk: int, ns: int, mu_loc: int, col_loc: int):
	"""``(width, starts)`` of the column stream in :func:`c_q_downfold`.

	One local column of the ``(μ_loc, col_loc)`` face costs, per rank, the two
	open-spin pair densities ``P_l``, ``P_r`` ``(nk, ns, ·, μ_loc, ns)``, one
	more of that size for the contraction's staging and the pair kernel's
	scratch, and the output column ``(nk, μ_loc)`` in both of its orders::

	    bytes / column = (3·ns² + 2) · nk · μ_loc · 16

	The width is :func:`runtime.tiles.tile_plan` of that, so the shapes alone
	decide it and every rank and every card runs the same program.  Measured
	reason it exists: unstreamed, the CrI3 8x8 μ_L 6000 Gram compiled to
	121 GB per device at P4 (110.6 GB of it the two all-k pair densities).
	"""
	from runtime.tiles import tile_plan
	per_col = (3 * int(ns) * int(ns) + 2) * int(nk) * int(mu_loc) * 16
	return tile_plan(per_col, int(col_loc))


def c_q_downfold(
	psi_l_X: jax.Array,
	psi_l_Y: jax.Array,
	psi_r_X: jax.Array,
	psi_r_Y: jax.Array,
	gamma_L: tuple[jax.Array, jax.Array] | None = None,
	gamma_R: tuple[jax.Array, jax.Array] | None = None,
	*,
	kgrid: tuple[int, int, int],
	mesh_xy: Mesh,
	q_order=None,
) -> jax.Array:
	"""The rectangular pair-density Gram, streamed over its local columns.

	``C[q, μ, ν] = s · FFT_k Σ_ab conj(IFFT_k P_l[k,a,ν,μ,b]) · IFFT_k P_r[k,a,ν,μ,b]``
	with ``P_x[k,a,ν,μ,b] = Σ_n ψ^X_x[k,μ,n,a] ψ^Y_x[k,n,b,ν]`` (the k-convolution
	router's pair contract, ``ffi.fft.make_fused_conv_kpair``).  The convolution
	acts on each ``(μ, ν)`` element separately, so the local column axis is
	cut into equal tiles (:func:`downfold_gram_col_tile`) and one ``lax.scan``
	inside the ``shard_map`` builds each tile's pair densities, convolves them
	and writes the tile into the output in place.  A single tile is the
	unstreamed kernel.  The output buffer is allocated once, outside the
	program, and donated to it as the scan's carry, so the program holds no
	second output-sized buffer.

	Parameters
	----------
	psi_l_X, psi_r_X : (nk, n_rmu, nb, ns) complex128, ``P(None,'x',None,None)``
	    Conjugated ψ at the row centroids, the two legs' band windows.
	psi_l_Y, psi_r_Y : (nk, nb, ns, n_col) complex128, ``P(None,None,None,'y')``
	    Plain ψ at the column centroids.
	q_order : sequence of int, optional
	    Output row ``i`` is the kernel's row ``q_order[i]``, applied to each
	    tile before it is written (``gw.downfold.pair_density_gram`` passes
	    the ``q -> -q`` relabel), so no full-size relabelled copy exists.

	Returns
	-------
	(nk, n_rmu, n_col) complex128 at ``P(None,'x','y')``, labelled by the
	kernel's own q, or by ``q_order``.  Per-rank live set: the output plus one
	column tile, at most :data:`runtime.tiles.TILE_BYTES` of pair densities.
	"""
	nkx, nky, nkz = kgrid
	nk = int(psi_l_X.shape[0])
	n_rmu = int(psi_l_X.shape[1])
	nb_l = int(psi_l_X.shape[2])
	nb_r = int(psi_r_X.shape[2])
	ns = int(psi_l_X.shape[3])
	n_col = int(psi_l_Y.shape[3])
	lhs_id = gamma_L is None
	rhs_id = gamma_R is None
	pair_kernel, pair_gamma_key = _conv_kpair_setup(
		mesh_xy, kgrid, ns, gamma_L, gamma_R)
	mu_loc = n_rmu // int(mesh_xy.shape['x'])
	col_loc = n_col // int(mesh_xy.shape['y'])
	width, starts = downfold_gram_col_tile(nk, ns, mu_loc, col_loc)

	order = (None if q_order is None
	         else tuple(int(v) for v in np.asarray(q_order).reshape(-1)))
	if order is not None and sorted(order) != list(range(nkx * nky * nkz)):
		raise ValueError(
			f"GATE c_q_downfold_q_order: got: q_order of length {len(order)} "
			f"that is not a permutation of the {nkx * nky * nkz} k-grid rows; "
			f"want: a permutation; why: each output q row must be one kernel "
			f"row exactly once.  Fix: pass gw.downfold.negate_q_index(kgrid).")
	cache_key = ('c_q_from_psi_sm', _mesh_key(mesh_xy), nk, n_rmu, n_col, ns,
	             nb_l, nb_r, nkx, nky, nkz, lhs_id, rhs_id,
	             pair_gamma_key, width, starts, order)
	if cache_key not in _pair_pipeline_sm_cache:
		_pair_kernel = pair_kernel
		L_spec = P(None, 'x', None, None)
		R_spec = P(None, None, None, 'y')
		out_spec = P(None, 'x', 'y')
		col_starts = np.asarray(starts, dtype=np.int32)

		take_q = None if order is None else np.asarray(order, dtype=np.int32)

		@partial(shard_map, mesh=mesh_xy,
		         in_specs=(L_spec, R_spec, L_spec, R_spec,
		                   P(), P(), P(), P()),
		         out_specs=out_spec,
		         check_vma=False)
		def _local(psi_l_X_, psi_l_Y_, psi_r_X_, psi_r_Y_,
		           perm_L_, phase_L_, perm_R_, phase_R_):
			# Per-rank: psi_*_X_ (nk, μ_loc, nb, ns), psi_*_Y_ (nk, nb, ns, col_loc).
			# The einsum's output order ``'karmb'`` (k, ns_l, col, μ, ns_r) is
			# what the GEMM produces, so the rank-7 reshape that feeds the pair
			# kernel is a bitcast (HLO-verified: no transpose buffer).
			def _tile(C, c0):
				yl = jax.lax.dynamic_slice_in_dim(psi_l_Y_, c0, width, axis=3)
				yr = jax.lax.dynamic_slice_in_dim(psi_r_Y_, c0, width, axis=3)
				P_l = jnp.einsum('kmna,knbr->karmb', psi_l_X_, yl, optimize=True)
				P_r = jnp.einsum('kmna,knbr->karmb', psi_r_X_, yr, optimize=True)
				U = _pair_kernel(
					P_l.reshape(nkx, nky, nkz, ns, width, mu_loc, ns),
					P_r.reshape(nkx, nky, nkz, ns, width, mu_loc, ns))
				# (nk, col, μ) -> (nk, μ, col): the transpose acts on the
				# reduced tile, never on the rank-7 pair density.
				U = jnp.transpose(U.reshape(nkx * nky * nkz, width, mu_loc), (0, 2, 1))
				if take_q is not None:
					U = jnp.take(U, jnp.asarray(take_q), axis=0)
				return jax.lax.dynamic_update_slice_in_dim(C, U, c0, axis=2), None

			C0 = jnp.zeros((nkx * nky * nkz, mu_loc, col_loc), dtype=psi_l_X_.dtype)
			C, _ = jax.lax.scan(_tile, C0, jnp.asarray(col_starts), unroll=1)
			return C

		face = NamedSharding(mesh_xy, out_spec)

		@partial(jax.jit, out_shardings=face)
		def fn(psi_l_X_, psi_l_Y_, psi_r_X_, psi_r_Y_, pL, phL, pR, phR):
			return _local(psi_l_X_, psi_l_Y_, psi_r_X_, psi_r_Y_,
			              pL, phL, pR, phR)

		_pair_pipeline_sm_cache[cache_key] = fn

	if lhs_id or rhs_id:
		from common.collectives import device_put_process_local_cached
		_rep = NamedSharding(mesh_xy, P())
		_id_perm = device_put_process_local_cached(np.arange(ns, dtype=np.int32), _rep)
		_id_phase = device_put_process_local_cached(np.ones(ns, dtype=np.complex128), _rep)
	if lhs_id:
		perm_L, phase_L = _id_perm, _id_phase
	else:
		perm_L, phase_L = gamma_L
	if rhs_id:
		perm_R, phase_R = _id_perm, _id_phase
	else:
		perm_R, phase_R = gamma_R

	fn = _pair_pipeline_sm_cache[cache_key]
	return fn(psi_l_X, psi_l_Y, psi_r_X, psi_r_Y,
	          perm_L, phase_L, perm_R, phase_R)


# ============================================================================
# Face-layout CCT — band contraction as a distributed
# SUMMA GEMM, band-WEIGHTED rather than band-WINDOWED, so the L/R sigma
# window edge (BandSlices.b3, generally NOT mesh-divisible) never needs its
# own pad: the shared plan's ``k`` is the array's own full band extent
# (``BandSlices.b4`` IS padded to the world size — an existing invariant,
# not a new one), and ``weight_l``/``weight_r`` zero out whatever the L/R
# window does not cover.  See docs/architecture/zeta_fit_mubatch.md.
# ============================================================================


@lru_cache(maxsize=32)
def _zero_face_program(out_sharding, nq: int, mu: int, dtype, mu_r: int | None = None):
    """Cached named zero-fill for a ``(nq, mu, mu_r)`` face carrier."""
    nu = int(mu if mu_r is None else mu_r)

    @partial(jax.jit, out_shardings=out_sharding)
    def _zero():
        return jnp.zeros((nq, mu, nu), dtype)
    return _zero


def _is_fft_negation(q_neg, kgrid) -> bool:
    """Whether ``q_neg`` equals the exact 3-D FFT index negation ``(-q) mod kgrid``."""
    nkx, nky, nkz = (int(v) for v in kgrid)
    kx, ky, kz = np.indices((nkx, nky, nkz))
    fft_neg = (((-kx) % nkx) * (nky * nkz) + ((-ky) % nky) * nkz + ((-kz) % nkz)).reshape(-1)
    return np.array_equal(np.asarray(q_neg, dtype=np.int32).reshape(-1), fft_neg)


def _cct_plan_host_tables(plan, width: int, ns: int, right_plan=None):
    """Build host NumPy CCT symmetry/tile tables so they pass as traced device operands."""
    r_plan = plan if right_plan is None else right_plan
    left_native, parity = plan.dirac_halves() if ns == 4 else (plan, None)
    right_native, _ = r_plan.dirac_halves() if ns == 4 else (r_plan, None)
    mu_tiles, permutations, wraps = right_native.cct_column_tiles(width)
    hs = min(ns, 2)
    U = np.asarray(left_native.spin_action_full, dtype=np.complex128)
    coef = np.stack(
        [U[:, a, :, None] * np.conj(U[:, b, None, :])
         for a in range(hs) for b in range(hs)],
        axis=1,
    ).reshape(int(left_native.n_full), hs * hs, hs * hs)
    wraps_arr = np.asarray(wraps)
    wraps_arr = (wraps_arr.astype(np.int32, copy=False)
                 if np.issubdtype(wraps_arr.dtype, np.integer)
                 else wraps_arr.astype(np.float64, copy=False))
    L_arr = np.asarray(left_native.L_table)
    L_arr = (L_arr.astype(np.int32, copy=False)
             if np.issubdtype(L_arr.dtype, np.integer)
             else L_arr.astype(np.float64, copy=False))
    return (
        np.asarray(mu_tiles, dtype=np.int32),
        np.asarray(permutations, dtype=np.int32),
        wraps_arr,
        np.asarray(left_native.centroid_local_perm, dtype=np.int32),
        L_arr,
        np.asarray(left_native.irr_idx, dtype=np.int32),
        np.asarray(left_native.sym_idx, dtype=np.int32),
        np.asarray(left_native.k_parent_frac, dtype=np.float64),
        (np.asarray(left_native.sym_idx) >= int(left_native.n_sym_spatial)).astype(np.int32),
        coef,
        (np.asarray(parity, dtype=np.float64) if ns == 4 else np.empty((0,), dtype=np.float64)),
    )


def _cct_plan_table_specs():
    return (
        P(None, 'y', None),
        P(None, 'y', None, None),
        P(None, 'y', None, None, None),
        P(None, 'x'),
        P(None, 'x', None),
        P(), P(), P(), P(), P(), P(),
    )


def _cct_plan_table_shardings(mesh):
    return tuple(NamedSharding(mesh, spec) for spec in _cct_plan_table_specs())


def _cct_plan_tables_abstract(plan, width: int, ns: int, mesh, right_plan=None):
    host = _cct_plan_host_tables(plan, width, ns, right_plan=right_plan)
    shs = _cct_plan_table_shardings(mesh)
    return tuple(jax.ShapeDtypeStruct(a.shape, a.dtype, sharding=sh)
                 for a, sh in zip(host, shs))


def _cct_plan_tables_device(plan, width: int, ns: int, mesh, right_plan=None):
    from common.collectives import device_put_process_local_cached
    host = _cct_plan_host_tables(plan, width, ns, right_plan=right_plan)
    shs = _cct_plan_table_shardings(mesh)
    return tuple(device_put_process_local_cached(a, sh)
                 for a, sh in zip(host, shs))


def _c_q_parent_program(plan, kgrid, gemm, shape, dtype, nq, complete, width,
                        *, init_zero: bool = False, fuse_pad_diag: bool = False,
                        fft_close: bool = False, equal_windows: bool = False,
                        n_terms: int = 1, flip_groups: tuple[tuple[int, ...], ...] | None = None,
                        traced_tables: bool = False, right_plan=None,
                        right_shape=None, separate_lr: bool = False,
                        r_nb: int | None = None, stream_tile: bool = False,
                        left_is_nmu: bool = False):
    """One SUMMA/typed-parent column stream; all cached closures are metadata.

    Supports both square ``(mu, mu)`` and rectangular ``(mu_left, mu_right)``
    pair-density Grams when ``right_plan`` / ``right_shape`` are supplied, plus
    optional separate left/right-window wavefunction operands (``separate_lr``).
    Both CUDA ``mathdx`` and ROCm ``kdft`` (``LRX_EQ_WIN=1``) support native
    Mode-1 ``equal_windows`` via ``kconv_parent_supports_equal_windows``
    (hoisting the duplicate SUMMA GEMM and halving LDS/HBM traffic when safe);
    CPU uses ``fftw``.
    """
    from distrib_la import gemm_plan
    from common.fft_helpers import kconv_parent_supports_equal_windows, make_fused_conv_kparent
    mesh = plan.mesh_xy
    r_plan = plan if right_plan is None else right_plan
    np_, ns, mu_l, nb_l = map(int, shape)
    mu_r = mu_l if right_shape is None else int(right_shape[3])
    nb_r = nb_l if r_nb is None else int(r_nb)
    px, py = int(mesh.shape['x']), int(mesh.shape['y'])
    ml, nl = mu_l // px, mu_r // py
    hs = min(ns, 2)
    left_native, parity = plan.dirac_halves() if ns == 4 else (plan, None)
    right_native, _ = r_plan.dirac_halves() if ns == 4 else (r_plan, None)
    requested_width = int(width)
    if traced_tables:
        nt, width = right_native.cct_column_shape(requested_width)
        mu_tiles = permutations = wraps = None
    else:
        mu_tiles, permutations, wraps = right_native.cct_column_tiles(requested_width)
        nt, _, width = mu_tiles.shape
    left_is_nmu = bool(left_is_nmu)
    layout = 'face' if gemm.in_sharding_a.spec == P(None, 'x', 'y') else 'axis'
    if left_is_nmu and (ns == 4 or px != py or layout != 'face'):
        raise ValueError(
            f"_c_q_parent_program: left_is_nmu=True requires non-bispinor square mesh "
            f"and layout='face', got ns={ns}, mesh={dict(mesh.shape)!r}, layout={layout!r}"
        )
    tiled_gemm_l = gemm_plan(mesh, m=hs*mu_l, n=hs*width*py, k=nb_l, nq=np_,
                             dtype=dtype, backend=gemm.backend,
                             alpha=gemm.alpha, beta=gemm.beta, layout=layout,
                             reduction_axis=gemm.reduction_axis, warmup=False)
    tiled_gemm_r = (
        tiled_gemm_l if (not separate_lr or nb_r == nb_l)
        else gemm_plan(mesh, m=hs*mu_l, n=hs*width*py, k=nb_r, nq=np_,
                       dtype=dtype, backend=gemm.backend,
                       alpha=gemm.alpha, beta=gemm.beta, layout=layout,
                       reduction_axis=gemm.reduction_axis, warmup=False)
    )
    nmu = NamedSharding(mesh, P(None, tiled_gemm_l.in_sharding_b.spec[1], None, tiled_gemm_l.in_sharding_b.spec[2]))
    mun = nmu if left_is_nmu else NamedSharding(mesh, P(None, None, *tiled_gemm_l.in_sharding_a.spec[1:]))
    out = NamedSharding(mesh, P(None, 'x', 'y'))
    rep = NamedSharding(mesh, P())
    pair_spec = P(None, None, 'x', None, 'y')
    # Mode 1 closes conjugate pairs in R space & prunes output to qrows when either
    # uncompleted or completed via exact Fourier negation; non-Fourier synthetic q_neg
    # falls back to full-nk Mode 1 + take(qrows) + conj(take(partners)).
    in_kernel_qsel = (not complete) or bool(fft_close)
    in_kernel_close = bool(complete) and bool(fft_close)
    # equal_windows in Mode 1 requires coef_l == coef_r (true for ns <= 2) and is
    # gated on backend capability (CUDA mathdx and ROCm kdft Mode 1 LRX_EQ_WIN=1).
    eq_hoist = bool(equal_windows) and (not separate_lr)
    m1_eq_win = eq_hoist and (ns != 4) and kconv_parent_supports_equal_windows(mesh, kgrid, ns=hs)
    pair = make_fused_conv_kparent(
        mesh, kgrid, hs, (ml, width),
        perm_l=np.arange(hs), phase_l=np.ones(hs),
        perm_r=np.arange(hs), phase_r=np.ones(hs),
        centroid_major=True, close_conj=in_kernel_close, equal_windows=m1_eq_win)
    multi_term = (int(n_terms) > 1)
    if flip_groups is None:
        flip_groups = (((0, 0), tuple(range(int(n_terms)))),)

    if traced_tables:
        tbl_specs = _cct_plan_table_specs()
        tbl_sh = _cct_plan_table_shardings(mesh)

        @partial(shard_map, mesh=mesh, in_specs=(nmu.spec, P(), tbl_specs[0]),
                 out_specs=nmu.spec, check_vma=False)
        def take_columns(pn, beta, mu_tiles_loc):
            idx = mu_tiles_loc[beta, 0]
            valid = idx >= 0
            local = jnp.maximum(idx - jax.lax.axis_index('y') * nl, 0)
            return jnp.take(pn, local, axis=3) * valid[None, None, None, :]

        @partial(shard_map, mesh=mesh,
                 in_specs=(pair_spec, pair_spec, P(), P(), P(), P(), P(), P(), tbl_specs[1:]),
                 out_specs=out.spec, check_vma=False)
        def tail(dl, dr, beta, h, g, gamma, qrows, partners, tail_tables):
            (perms_loc, wraps_loc, lp, lL,
             irr_idx, sym_idx, k_parent_frac, is_trs, coef, parity_dev) = tail_tables
            tables = (irr_idx, sym_idx, lp, perms_loc[beta, 0],
                      lL.astype(jnp.float64), wraps_loc[beta, 0].astype(jnp.float64),
                      k_parent_frac, is_trs, coef, coef)
            if ns == 4:
                perm, phase, flip = gamma
                uh, ug = h ^ flip[0], g ^ flip[1]
                tables = (*tables[:-2],
                          tables[-2] * jnp.where(h == g, 1., parity_dev)[:, None, None],
                          tables[-1] * jnp.where(uh == ug, 1., parity_dev)[:, None, None])
                vl = (perm[0], jax.lax.dynamic_slice_in_dim(phase[0], 2*h, 2))
                vr = (perm[1], jax.lax.dynamic_slice_in_dim(phase[1], 2*g, 2))
                tables = _parent_conv_vertices(tables, vl, vr)
            if in_kernel_qsel:
                return pair(dl, dr, tables, q_rows=qrows)
            result = pair(dl, dr, tables)
            selected = jnp.take(result, jnp.asarray(qrows), axis=0)
            if complete:
                selected = selected + jnp.conj(jnp.take(result, jnp.asarray(partners), axis=0))
            return selected

        @partial(shard_map, mesh=mesh, in_specs=(out.spec, out.spec, P(), tbl_specs[0]),
                 out_specs=out.spec, check_vma=False)
        def put_columns(c, u, beta, mu_tiles_loc):
            idx = mu_tiles_loc[beta, 0]
            idx = jnp.where(idx >= 0, idx - jax.lax.axis_index('y') * nl, nl)
            return c.at[:, :, idx].set(u, mode='drop', unique_indices=True)
    else:
        @partial(shard_map, mesh=mesh, in_specs=(nmu.spec, P()), out_specs=nmu.spec, check_vma=False)
        def take_columns(pn, beta):
            idx = jnp.asarray(mu_tiles)[beta, jax.lax.axis_index('y')]
            valid = idx >= 0
            local = jnp.maximum(idx - jax.lax.axis_index('y') * nl, 0)
            return jnp.take(pn, local, axis=3) * valid[None, None, None, :]

        @partial(shard_map, mesh=mesh,
                 in_specs=(pair_spec, pair_spec, P(), P(), P(), P(), P(), P()),
                 out_specs=out.spec, check_vma=False)
        def tail(dl, dr, beta, h, g, gamma, qrows, partners):
            lp, lL, _, _ = _parent_local_tables(left_native, right_native.centroid_local_perm,
                                                right_native.L_table, ml, nl)
            y = jax.lax.axis_index('y')
            tables = _parent_conv_tables_local(left_native, lp, lL,
                       jnp.asarray(permutations)[beta, y], jnp.asarray(wraps)[beta, y])
            if ns == 4:
                perm, phase, flip = gamma
                uh, ug = h ^ flip[0], g ^ flip[1]
                tables = (*tables[:-2], tables[-2] * jnp.where(h == g, 1., jnp.asarray(parity))[:, None, None],
                           tables[-1] * jnp.where(uh == ug, 1., jnp.asarray(parity))[:, None, None])
                vl = (perm[0], jax.lax.dynamic_slice_in_dim(phase[0], 2*h, 2))
                vr = (perm[1], jax.lax.dynamic_slice_in_dim(phase[1], 2*g, 2))
                tables = _parent_conv_vertices(tables, vl, vr)
            if in_kernel_qsel:
                return pair(dl, dr, tables, q_rows=qrows)
            result = pair(dl, dr, tables)
            selected = jnp.take(result, jnp.asarray(qrows), axis=0)
            if complete:
                selected = selected + jnp.conj(jnp.take(result, jnp.asarray(partners), axis=0))
            return selected

        @partial(shard_map, mesh=mesh, in_specs=(out.spec, out.spec, P()),
                 out_specs=out.spec, check_vma=False)
        def put_columns(c, u, beta):
            idx = jnp.asarray(mu_tiles)[beta, jax.lax.axis_index('y')]
            idx = jnp.where(idx >= 0, idx - jax.lax.axis_index('y') * nl, nl)
            return c.at[:, :, idx].set(u, mode='drop', unique_indices=True)

    if fuse_pad_diag:
        from lxkit import ordered_psum

        @partial(shard_map, mesh=mesh, in_specs=(out.spec, P(), P()),
                 out_specs=out.spec, check_vma=False)
        def apply_pad_diag(c, pad_rows_full, inv_n):
            rows = jax.lax.axis_index('x') * ml + jnp.arange(ml)
            cols = jax.lax.axis_index('y') * nl + jnp.arange(nl)
            on_diag = rows[:, None] == cols[None, :]
            local_trace = jnp.sum(jnp.where(on_diag[None], c, 0), axis=(-2, -1))
            trace = ordered_psum(local_trace, ('x', 'y'))
            scale = (trace.real * inv_n).astype(c.dtype)
            pad_here = jnp.take(pad_rows_full, rows)
            n_padded = max(1, int(pad_rows_full.shape[0]))
            # Strictly distinct increasing spread sentinels (> scale[q]) prevent
            # degenerate pad eigenvalue clusters from causing rocSOLVER zheevd silent
            # NaNs while staying O(n_padded) sharded and strictly linear in trace(c).
            # On trailing pad [n_logical..n_padded), pad_order[idx] == idx - n_logical + 1.
            pad_order = jnp.cumsum(pad_rows_full.astype(jnp.int32))
            spread_here = (
                jnp.asarray(1.0, dtype=trace.real.dtype)
                + jnp.take(pad_order, rows).astype(trace.real.dtype)
                / jnp.asarray(float(n_padded), dtype=trace.real.dtype)
            ).astype(c.dtype)
            mask = (on_diag & pad_here[:, None]).astype(c.dtype)
            return c + scale[:, None, None] * (mask * spread_here[:, None])[None]

    def _compute_tile_u(beta, pm_l, pn_l, wl, wr, gamma, qrows, partners,
                        mu_t_arg, tail_t_arg, pm_r=None, pn_r=None):
        pn_l_tile = take_columns(pn_l, beta, *mu_t_arg)
        pn_r_tile = take_columns(pn_r, beta, *mu_t_arg) if separate_lr else pn_l_tile

        def projector(pm_src, pn_src, t_gemm, w, h, g):
            if left_is_nmu:
                if layout != 'face':
                    raise ValueError(
                        f"_c_q_parent_program: left_is_nmu=True requires layout='face', got {layout!r}"
                    )
                from distrib_la import panel_matmul
                from gw.greens_function_kernel import green_panel_bytes
                w_2d = jnp.broadcast_to(
                    w.astype(pm_src.dtype)[None, :], (np_, int(pm_src.shape[1])),
                )
                p_bytes = green_panel_bytes(
                    n_rows=np_, m=hs * mu_l, n=hs * width * py, mesh=mesh,
                )
                d_raw = panel_matmul(
                    pm_src, pn_src, mesh=mesh, panel_bytes=p_bytes,
                    weights=w_2d, conj_b=True,
                )
                d = d_raw.reshape(np_, mu_l, hs, width * py, hs)
                return jnp.transpose(d, (0, 2, 1, 4, 3))
            else:
                left = (jax.lax.dynamic_slice_in_dim(pm_src, 2*h, 2, axis=1) if ns == 4 else pm_src)
                right = (jax.lax.dynamic_slice_in_dim(pn_src, 2*g, 2, axis=2) if ns == 4 else pn_src)
            a = merge_spin_centroid(left, 1, 2) * w[None, None, :].astype(pm_src.dtype)
            b = merge_spin_centroid(jnp.conj(right), 2, 3)
            d = t_gemm(a, b).reshape(np_, mu_l, hs, width*py, hs)
            return jnp.transpose(d, (0, 2, 1, 4, 3))

        pm_r_use = pm_r if separate_lr else pm_l
        if ns == 4:
            zero = jax.lax.with_sharding_constraint(jnp.zeros((nq, mu_l, width*py), pm_l.dtype), out)
            # Keep the tiny 4-step schedule opaque before lax.scan so XLA GPU's
            # small-loop transform never invokes HloEvaluator on the inner R82 barrier.
            hg_sched = jax.lax.optimization_barrier(
                jnp.asarray(((0, 0), (0, 1), (1, 0), (1, 1)), dtype=jnp.int32)
            )
            if multi_term:
                # gamma = (weights (T,), perms (T,2,2), phases (T,2,4), flips (T,2))
                tw_all, tp_all, tph_all, tfl_all = gamma
                u = zero
                for fl_pair, grp in flip_groups:
                    fl0 = tfl_all[grp[0]]
                    same_lr = eq_hoist and (fl_pair == (0, 0))
                    def quarter_grp(total, hg, grp=grp, fl0=fl0, same_lr=same_lr):
                        # Single R82 barrier coupling carry + indices: protects (h, g)
                        # across projector+tail and strictly serializes the 4 quarters.
                        total, h, g = jax.lax.optimization_barrier((total, hg[0], hg[1]))
                        uh, ug = h ^ fl0[0], g ^ fl0[1]
                        dl = projector(pm_l, pn_l_tile, tiled_gemm_l, wl, h, g)
                        dr = dl if same_lr else projector(pm_r_use, pn_r_tile, tiled_gemm_r, wr, uh, ug)
                        acc = total
                        for ti in grp:
                            g_ti = (tp_all[ti], tph_all[ti], tfl_all[ti])
                            acc = acc + tw_all[ti] * tail(dl, dr, beta, h, g, g_ti, qrows, partners, *tail_t_arg)
                        return acc, None
                    u = jax.lax.scan(quarter_grp, u, hg_sched, unroll=1)[0]
            else:
                def quarter(total, hg):
                    # Single R82 barrier coupling carry + indices: protects (h, g)
                    # across projector+tail and strictly serializes the 4 quarters.
                    total, h, g = jax.lax.optimization_barrier((total, hg[0], hg[1]))
                    uh, ug = h ^ gamma[2][0], g ^ gamma[2][1]
                    dl = projector(pm_l, pn_l_tile, tiled_gemm_l, wl, h, g)
                    dr = dl if eq_hoist else projector(pm_r_use, pn_r_tile, tiled_gemm_r, wr, uh, ug)
                    return total + tail(dl, dr, beta, h, g, gamma, qrows, partners, *tail_t_arg), None
                u = jax.lax.scan(quarter, zero, hg_sched, unroll=1)[0]
        else:
            dl = projector(pm_l, pn_l_tile, tiled_gemm_l, wl, 0, 0)
            dr = dl if eq_hoist else projector(pm_r_use, pn_r_tile, tiled_gemm_r, wr, 0, 0)
            u = tail(dl, dr, beta, 0, 0, gamma, qrows, partners, *tail_t_arg)
            if multi_term:
                u = jnp.sum(gamma[0]) * u
        return u

    def _run_body(c0, pm_l, pn_l, wl, wr, gamma, qrows, partners, plan_tables=None,
                  pm_r=None, pn_r=None):
        mu_t_arg = (plan_tables[0],) if traced_tables else ()
        tail_t_arg = (plan_tables[1:],) if traced_tables else ()

        def tile(c, beta):
            # Single R82 barrier coupling (c, beta) behind the opaque schedule:
            # protects beta across take_columns+projector+kconv+tail+put_columns
            # without letting XLA GPU's HloEvaluator fold the scan counter.
            c, beta = jax.lax.optimization_barrier((c, beta))
            u = _compute_tile_u(
                beta, pm_l, pn_l, wl, wr, gamma, qrows, partners,
                mu_t_arg, tail_t_arg, pm_r=pm_r, pn_r=pn_r)
            return put_columns(c, u, beta, *mu_t_arg), None
        beta_sched = jax.lax.optimization_barrier(jnp.arange(nt, dtype=jnp.int32))
        return jax.lax.scan(tile, c0, beta_sched, unroll=1)[0]

    from distrib_la import cuda_lhs_jit
    _cq_jit = (partial(cuda_lhs_jit, mesh) if layout == 'face' else jax.jit)

    def _build_cq_runner(*, with_c0: bool, with_beta: bool, with_pad: bool):
        in_sh = (
            ((out,) if with_c0 else ())
            + ((mun, nmu, mun, nmu) if separate_lr else (mun, nmu))
            + (rep, rep, rep, rep, rep)
            + ((rep,) if with_beta else ())
            + ((rep, rep) if with_pad else ())
            + ((tbl_sh,) if traced_tables else ())
        )

        def _entry(*args):
            idx = 0
            if with_c0:
                c0 = args[idx]
                idx += 1
            else:
                c0 = None
            pm_l, pn_l = args[idx], args[idx + 1]
            idx += 2
            if separate_lr:
                pm_r, pn_r = args[idx], args[idx + 1]
                idx += 2
            else:
                pm_r = pn_r = None
            wl, wr, gamma, qrows, partners = args[idx:idx + 5]
            idx += 5
            if with_beta:
                beta = args[idx]
                idx += 1
            if with_pad:
                pad_rows_full, inv_n = args[idx], args[idx + 1]
                idx += 2
            plan_tables = args[idx] if traced_tables else None
            if with_beta:
                mu_t_arg = (plan_tables[0],) if traced_tables else ()
                tail_t_arg = (plan_tables[1:],) if traced_tables else ()
                return _compute_tile_u(
                    beta, pm_l, pn_l, wl, wr, gamma, qrows, partners,
                    mu_t_arg, tail_t_arg, pm_r=pm_r, pn_r=pn_r)
            if not with_c0:
                c0 = jax.lax.with_sharding_constraint(
                    jnp.zeros((nq, mu_l, mu_r), dtype), out)
            res = _run_body(
                c0, pm_l, pn_l, wl, wr, gamma, qrows, partners,
                plan_tables, pm_r=pm_r, pn_r=pn_r)
            if with_pad:
                return apply_pad_diag(res, pad_rows_full, inv_n)
            return res

        jit_kw = dict(in_shardings=in_sh, out_shardings=out)
        if with_c0:
            jit_kw["donate_argnums"] = (0,)
        return _cq_jit(_entry, **jit_kw)

    if stream_tile:
        run_tile = _build_cq_runner(with_c0=False, with_beta=True, with_pad=False)
        return run_tile, None, dict(
            tiles=nt, width=width, requested_width=requested_width,
            output_shape=(nq, mu_l, width * py),
            full_shape=(nq, mu_l, mu_r), sharding=out,
        )

    if init_zero:
        run = _build_cq_runner(with_c0=False, with_beta=False, with_pad=bool(fuse_pad_diag))
        return run, None, dict(
            tiles=nt, width=width, requested_width=requested_width,
            output_shape=(nq, mu_l, mu_r), sharding=out,
        )

    run = _build_cq_runner(with_c0=True, with_beta=False, with_pad=False)
    zero = _zero_face_program(out, int(nq), int(mu_l), dtype, int(mu_r))
    return run, zero, dict(
        tiles=nt, width=width, requested_width=requested_width,
        output_shape=(nq, mu_l, mu_r), sharding=out,
    )


def _cct_term_spec(ns: int, gamma_L: int, gamma_R: int, equal_windows: bool, terms):
    """Resolve CCT vertex terms into ``(term_list, multi_term, flip_groups, eq_win, n_terms_prog)``."""
    if terms is not None:
        term_list = [(complex(w), int(gL), int(gR)) for w, gL, gR in terms]
        if not term_list:
            raise ValueError("CCT terms must be non-empty")
    else:
        term_list = [(1.0 + 0.0j, int(gamma_L), int(gamma_R))]
    n_terms = len(term_list)
    multi_term = (n_terms > 1) or (term_list[0][0] != 1.0)
    if not multi_term:
        _, gL0, gR0 = term_list[0]
        eq_win = bool(equal_windows) and (ns != 4 or (gL0 == 0 and gR0 == 0))
        return term_list, False, (((0, 0), (0,)),), eq_win, 1
    by_flip: dict[tuple[int, int], list[int]] = {}
    for idx_t, (_, gL, gR) in enumerate(term_list):
        fl_pair = (int(gL != 0), int(gR != 0)) if ns == 4 else (0, 0)
        by_flip.setdefault(fl_pair, []).append(idx_t)
    flip_groups = tuple((k, tuple(v)) for k, v in by_flip.items())
    return term_list, True, flip_groups, bool(equal_windows), max(2, n_terms)


def _cct_column_sizing(plan, mesh_xy, *, np_: int, ns: int, mu: int, nk: int, nq: int,
                       itemsize: int, has_partners: bool, fft_close: bool, eq_win: bool,
                       mu_r: int | None = None, right_plan=None,
                       stream_tile: bool = False,
                       room_bytes: int | None = None,
                       stage_plan=None):
    """Shared room + initial symmetry-closed column width for CCT ahead/live compiles."""
    from distrib_la import room_test
    from lxkit import memory
    from runtime.tiles import TILE_BYTES
    mu_right = mu if mu_r is None else int(mu_r)
    r_plan = plan if right_plan is None else right_plan
    room = (
        int(stage_plan.entry_room_bytes) if stage_plan is not None
        else (int(room_bytes) if room_bytes is not None else int(memory.room()))
    )
    world = int(mesh_xy.size)
    output_bytes = nq * mu * mu_right * itemsize // world
    res_output_bytes = 0 if stream_tile else output_bytes
    columns = mu_right // int(mesh_xy.shape['y'])
    out_q_tile = nq if (not has_partners or fft_close) else nk
    per_column_min = 16 * (mu // int(mesh_xy.shape['x'])) * (
        (1 if (eq_win and ns != 4) else 2) * np_ * min(ns, 2) ** 2 + out_q_tile)
    q_tile_bytes = output_bytes // max(1, int(nq))
    tile_work_cap = max(4 * int(TILE_BYTES), 2 * q_tile_bytes)
    column_plan = r_plan.dirac_halves()[0] if ns == 4 else r_plan
    room_for_tile = int(room) - int(res_output_bytes)
    if room_for_tile <= 0:
        # Fixed output floor already exceeds live room; never starve width to 1
        # (shrinking column width cannot remove res_output_bytes). Keep a modest
        # bounded working-set cap instead.
        cap_bytes = min(int(tile_work_cap), max(int(TILE_BYTES), int(per_column_min)))
        check_room = False
    else:
        cap_bytes = min(room_for_tile, int(tile_work_cap))
        check_room = True
    max_fit_cols = max(1, int(cap_bytes // max(1, int(per_column_min))))
    width = min(columns, max_fit_cols)
    previous_shape = None
    while True:
        shape = column_plan.cct_column_shape(width)
        lower = res_output_bytes + per_column_min * shape[1]
        over_cap = (per_column_min * shape[1] > cap_bytes) if not check_room else (
            per_column_min * shape[1] > tile_work_cap
            or not room_test(lambda r, minimum=lower: minimum <= r, room)
        )
        if over_cap and shape != previous_shape and width > 1:
            previous_shape = shape
            # Orbit packing can bump shape[1] slightly above width; step down by the
            # overshoot rather than halving away ~50% of available room.
            overshoot = max(1, int(shape[1]) - max_fit_cols)
            step = min(overshoot, max(1, width // 2))
            width = max(1, width - step)
            continue
        break
    return room, world, output_bytes, per_column_min, column_plan, width


def _mesh_device_coords(mesh_xy) -> dict:
    """Map each addressable device in ``mesh_xy`` to its ``(x_idx, y_idx)`` mesh coordinate."""
    coords = {}
    local_set = set(mesh_xy.local_devices)
    for (xi, yi), dev in np.ndenumerate(mesh_xy.devices):
        if dev in local_set:
            coords[dev] = (int(xi), int(yi))
    return coords


def _write_cct_tile_to_q_host_spill(
    C_host,
    u: jax.Array,
    mu_tiles_beta: np.ndarray,
    dev_coords: dict,
    nl: int,
    *,
    delete: bool = True,
) -> None:
    """Stream one CCT column tile ``u (nq, mu_l, width*py)`` into ``C_host`` in ``<= 512 MiB`` strips."""
    from common.collectives import (
        _double_buf_strip_cap,
        _dynamic_slice_1q,
        _dynamic_slice_subtile_3d,
        _is_cpu_array,
        _parallel_copy_2d,
        _pinned_burst_cap,
        write_q_host_subtile,
    )
    from common.q_store import try_wrap_q_store
    c_store = try_wrap_q_store(C_host)
    shards = u.addressable_shards
    if not shards:
        if delete and hasattr(u, "delete") and not u.is_deleted():
            u.delete()
        return

    nq = int(u.shape[0])
    ml = int(shards[0].data.shape[1])
    width = int(shards[0].data.shape[2])
    itemsize = int(np.dtype(c_store.dtype if c_store is not None else C_host.dtype).itemsize)

    # Resolve global cross-rank tile-contiguity agreement across ALL py mesh columns
    # using replicated mu_tiles_beta BEFORE touching any local shard: on multi-process
    # GPU runs u.addressable_shards only exposes this rank's yi column, so checking
    # only local shards causes ranks with different valid column counts (e.g. odd
    # mu_S = 453 -> yi=0 has 227 valid cols, yi=1 has 226) to dispatch divergent JIT
    # slice shapes into write_q_host_subtile and fail GATE cross_rank_compile_agreement.
    mu_tiles_arr = np.asarray(mu_tiles_beta, dtype=np.int32)
    common_contig: tuple[int, int] | None = None
    can_use_subtile = True
    any_global_valid = False
    by_yi: list[tuple[np.ndarray, np.ndarray, bool]] = []
    for yi_all in range(int(mu_tiles_arr.shape[0])):
        row_list = mu_tiles_arr[yi_all].tolist()
        src_list = [idx for idx, val in enumerate(row_list) if val >= 0]
        src_all = np.asarray(src_list, dtype=np.int64)
        if src_list:
            any_global_valid = True
        lcols_list = [row_list[idx] - yi_all * nl for idx in src_list]
        lcols_all = np.asarray(lcols_list, dtype=np.int64)
        if lcols_list and (min(lcols_list) < 0 or max(lcols_list) >= nl):
            raise IndexError(
                f"CCT host-stream local column indices out of bounds [0, {nl}): "
                f"min={min(lcols_list)}, max={max(lcols_list)}"
            )
        all_prefix_contig = bool(
            src_list
            and src_list[0] == 0
            and src_list[-1] == len(src_list) - 1
            and lcols_list == list(range(lcols_list[0], lcols_list[0] + len(lcols_list)))
        )
        by_yi.append((src_all, lcols_all, all_prefix_contig))
        if not all_prefix_contig:
            can_use_subtile = False
        else:
            span = (lcols_list[0], len(lcols_list))
            if common_contig is None:
                common_contig = span
            elif common_contig != span:
                can_use_subtile = False

    # Resolve per-device valid source columns and destination local columns.
    per_dev = []
    for shard in shards:
        dev = shard.device
        _, yi = dev_coords[dev]
        src_cols, lcols, is_prefix_contig = by_yi[yi]
        per_dev.append((dev, shard.data, src_cols, lcols, is_prefix_contig))

    if can_use_subtile and common_contig is not None:
        c0, valid_w = common_contig
        if c_store is not None:
            c_store.put_subtile(0, 0, c0, u, delete=delete, rlo=0, rhi=ml, clo=0, chi=valid_w)
        else:
            write_q_host_subtile(C_host, u, rs=0, rlo=0, rhi=ml, cs=c0, clo=0, chi=valid_w, q0=0, delete=delete)
        return

    if not any_global_valid:
        if delete and hasattr(u, "delete") and not u.is_deleted():
            u.delete()
        return

    disk_mode = (c_store is not None and c_store.tier == "disk")
    c_raw = c_store.raw if c_store is not None else C_host
    _get_slot_host = (
        (lambda q_idx: c_store.get_host(q_idx, agree=False))
        if c_store is not None
        else (lambda q_idx: C_host.get_slot_host(q_idx, agree=False))
    )

    def _store_cct_strip(q_idx: int, dev, r0_d: int, r1_d: int, host_s: np.ndarray,
                         src_cols, lcols, is_contig: bool, *, force_copy: bool) -> None:
        if is_contig:
            c0, w_v = int(lcols[0]), int(lcols.size)
            if disk_mode:
                if (not force_copy) and w_v == int(host_s.shape[1]) and host_s.flags.c_contiguous:
                    tile_buf = host_s
                else:
                    src_v = host_s[:, :w_v]
                    tile_buf = np.empty(src_v.shape, dtype=host_s.dtype, order="C")
                    _parallel_copy_2d(tile_buf, src_v)
                c_raw.put_subtile_async(q_idx, dev, r0_d, c0, tile_buf)
            else:
                _parallel_copy_2d(
                    _get_slot_host(q_idx)[dev][0, r0_d:r1_d, c0:c0 + w_v],
                    host_s[:, :w_v],
                )
        elif disk_mode:
            if (not force_copy) and host_s.flags.c_contiguous:
                tile_buf = host_s
            else:
                tile_buf = np.empty(host_s.shape, dtype=host_s.dtype, order="C")
                _parallel_copy_2d(tile_buf, host_s)
            c_raw.put_cols_async(q_idx, dev, r0_d, tile_buf, src_cols, lcols)
        else:
            _parallel_copy_2d(
                _get_slot_host(q_idx)[dev][0, r0_d:r1_d],
                host_s,
                src_cols=src_cols,
                dst_cols=lcols,
            )

    try:
        if _is_cpu_array(u):
            for dev, data, src_cols, lcols, is_contig in per_dev:
                if src_cols.size == 0:
                    continue
                raw = np.asarray(data)
                for q in range(nq):
                    _store_cct_strip(
                        q, dev, 0, ml, raw[q], src_cols, lcols, is_contig, force_copy=True,
                    )
        else:
            eff_cap = (
                min(_pinned_burst_cap(), int(c_raw.max_stage_bytes))
                if disk_mode else _pinned_burst_cap()
            )
            strip_cap = _double_buf_strip_cap(eff_cap)
            row_bytes = max(1, width * itemsize)
            strip_rows = max(1, min(ml, strip_cap // row_bytes))
            tasks = (
                [(q, 0, ml, True) for q in range(nq)]
                if strip_rows >= ml else
                [(q, r0, min(strip_rows, ml - r0), False)
                 for q in range(nq) for r0 in range(0, ml, strip_rows)]
            )

            def _launch_cct_strip(task):
                q_t, r0_t, h_t, whole_q = task
                subs_t = []
                try:
                    for dev, data, src_cols, lcols, is_contig in per_dev:
                        # Always invoke the identical full-width slice on every rank
                        # so XLA compile-agreement holds even when one yi column has
                        # zero valid columns; skip only the host copy when empty.
                        sub = (
                            _dynamic_slice_1q(data, q_t)
                            if whole_q else
                            _dynamic_slice_subtile_3d(data, q_t, r0_t, h_t, 0, width)
                        )
                        if src_cols.size == 0:
                            if hasattr(sub, "delete") and not sub.is_deleted():
                                sub.delete()
                            continue
                        if hasattr(sub, "copy_to_host_async"):
                            sub.copy_to_host_async()
                        subs_t.append((dev, sub, src_cols, lcols, is_contig))
                except BaseException:
                    for _, sub, _, _, _ in subs_t:
                        if hasattr(sub, "delete") and not sub.is_deleted():
                            sub.delete()
                    raise
                return (q_t, r0_t, r0_t + h_t, subs_t)

            cur_pkg = None
            nxt_pkg = None
            try:
                cur_pkg = _launch_cct_strip(tasks[0])
                for idx in range(len(tasks)):
                    nxt_pkg = _launch_cct_strip(tasks[idx + 1]) if idx + 1 < len(tasks) else None
                    q_c, r0_c, r1_c, subs_c = cur_pkg
                    for dev, sub, src_cols, lcols, is_contig in subs_c:
                        _store_cct_strip(
                            q_c, dev, r0_c, r1_c, np.asarray(sub)[0],
                            src_cols, lcols, is_contig, force_copy=False,
                        )
                    for _, sub, _, _, _ in subs_c:
                        if hasattr(sub, "delete") and not sub.is_deleted():
                            sub.delete()
                    cur_pkg = nxt_pkg
                    nxt_pkg = None
            finally:
                for pkg in (cur_pkg, nxt_pkg):
                    if pkg is not None:
                        for _, sub, _, _, _ in pkg[3]:
                            if hasattr(sub, "delete") and not sub.is_deleted():
                                sub.delete()
    finally:
        if delete and hasattr(u, "delete") and not u.is_deleted():
            u.delete()


def _apply_pad_diag_q_host_spill(
    C_host,
    pad_host: np.ndarray,
    inv_n: float,
    dev_coords: dict,
    ml: int,
    nl: int,
) -> None:
    """Apply ``apply_pad_diag`` (distinct spread sentinels on pad diagonal) on ``C_host`` (0 B GPU)."""
    from common.collectives import _parallel_copy_2d, all_gather_processes, is_disk_spill

    nq = int(C_host.shape[0])
    dt = np.dtype(C_host.dtype)
    C_host.flush(agree=True)
    n_padded = max(1, int(pad_host.shape[0]))
    pad_order_host = np.cumsum(pad_host.astype(np.int64))
    spread_full = 1.0 + pad_order_host.astype(np.float64) / float(n_padded)
    local_trace = np.zeros((nq,), dtype=np.float64)
    diag_targets = []
    for dev, (xi, yi) in dev_coords.items():
        lo = max(xi * ml, yi * nl)
        hi = min((xi + 1) * ml, (yi + 1) * nl)
        if lo >= hi:
            continue
        g_idx = np.arange(lo, hi, dtype=np.int64)
        r_idx = g_idx - xi * ml
        c_idx = g_idx - yi * nl
        for q in range(nq):
            local_trace[q] += C_host.read_diag_sum(q, dev, r_idx, c_idx)
        pad_loc = pad_host[g_idx]
        if np.any(pad_loc):
            diag_targets.append((dev, r_idx[pad_loc], c_idx[pad_loc], spread_full[g_idx[pad_loc]]))

    gathered = all_gather_processes(local_trace)
    total_trace = np.sum(np.asarray(gathered, dtype=np.float64), axis=0)
    scale = (total_trace * float(inv_n)).astype(dt)
    disk_mode = is_disk_spill(C_host)
    for dev, pr, pc, sp in diag_targets:
        sp_dt = sp.astype(dt)
        for q in range(nq):
            deltas = (scale[q] * sp_dt).astype(dt)
            if disk_mode:
                C_host.add_diag_elements(q, dev, pr, pc, deltas)
            else:
                slot = C_host.get_slot_host(q, agree=False)
                buf = slot[dev]
                if not buf.flags.writeable:
                    c_buf = np.empty(buf.shape, dtype=buf.dtype, order="C")
                    _parallel_copy_2d(c_buf, buf)
                    slot[dev] = buf = c_buf
                buf[0, pr, pc] += deltas
                C_host.put_slot_host(q, slot)


def precompile_cct_ahead(
    *, k_unfold_plan, kgrid, mesh_xy, nb: int, n_q_rows: int,
    layout: str = "face", has_partners: bool = False, fft_close: bool = True,
    fuse_pad_diag: bool = False, equal_windows: bool = False,
    gamma_L: int = 0, gamma_R: int = 0, terms=None,
    return_q_host_spill: bool = False, left_is_nmu: bool = False,
    room_bytes: int | None = None, stage_plan=None,
):
    """Overlap ``c_q_from_psi_sm`` XLA compile on a helper thread with WFN loading."""
    from common.jax_compile_cache import compile_ahead
    from common.wfn_layout import psi_specs
    from distrib_la import gemm_plan as _gemm_plan
    from common.gpu_utils import device_budget_bytes

    device_budget_bytes()
    plan = k_unfold_plan
    np_, ns, mu = int(plan.n_parent), int(plan.nspinor), int(plan.n_centroid_packed)
    nb, nk, nq = int(nb), math.prod(kgrid), int(n_q_rows)
    left_is_nmu = bool(left_is_nmu)
    hs = min(ns, 2)
    gemm = _gemm_plan(
        mesh_xy, m=hs * mu, k=nb, n=hs * mu, nq=np_,
        dtype=jnp.complex128, layout=layout, warmup=False)
    term_list, multi_term, flip_groups, eq_win, n_terms_prog = _cct_term_spec(
        ns, gamma_L, gamma_R, equal_windows, terms)
    fft_close = bool(fft_close) and bool(has_partners)
    stream_tile = bool(return_q_host_spill)
    eff_fuse_pad = bool(fuse_pad_diag) and (not stream_tile)
    mun_shape, nmu_shape = (np_, ns, mu, nb), (np_, nb, ns, mu)
    key = ('cct_parent_columns', plan, gemm, tuple(kgrid), mun_shape,
           str(jnp.dtype(jnp.complex128)), eff_fuse_pad, nq,
           bool(has_partners), fft_close, eq_win, n_terms_prog, flip_groups,
           stream_tile, left_is_nmu)
    _, _, _, _, _, width = _cct_column_sizing(
        plan, mesh_xy, np_=np_, ns=ns, mu=mu, nk=nk, nq=nq, itemsize=16,
        has_partners=bool(has_partners), fft_close=fft_close, eq_win=eq_win,
        stream_tile=stream_tile, room_bytes=room_bytes, stage_plan=stage_plan)
    variant_key = (key, width)
    if variant_key in _isdf_pipeline_cache or variant_key in _isdf_ahead_futures:
        return None
    run, zero, meta_prog = _c_q_parent_program(
        plan, tuple(kgrid), gemm, mun_shape, jnp.dtype(jnp.complex128), nq,
        bool(has_partners), width, init_zero=not stream_tile,
        fuse_pad_diag=eff_fuse_pad,
        fft_close=bool(fft_close), equal_windows=eq_win,
        n_terms=n_terms_prog, flip_groups=flip_groups, traced_tables=True,
        stream_tile=stream_tile, left_is_nmu=left_is_nmu)
    nmu_spec, mun_spec = psi_specs(layout)
    mun_sh, nmu_sh, rep_sh = NamedSharding(mesh_xy, mun_spec), NamedSharding(mesh_xy, nmu_spec), NamedSharding(mesh_xy, P())
    S = jax.ShapeDtypeStruct
    g_dim = 2 if ns == 4 else ns
    n_terms = len(term_list)
    gamma_abs = (
        (S((2, g_dim), jnp.int32, sharding=rep_sh),
         S((2, ns), jnp.complex128, sharding=rep_sh),
         S((2,), jnp.int32, sharding=rep_sh))
        if not multi_term else
        (S((n_terms,), jnp.complex128, sharding=rep_sh),
         S((n_terms, 2, g_dim), jnp.int32, sharding=rep_sh),
         S((n_terms, 2, ns), jnp.complex128, sharding=rep_sh),
         S((n_terms, 2), jnp.int32, sharding=rep_sh)))
    args = (
        S(nmu_shape, jnp.complex128, sharding=nmu_sh) if left_is_nmu else S(mun_shape, jnp.complex128, sharding=mun_sh),
        S(nmu_shape, jnp.complex128, sharding=nmu_sh),
        S((nb,), jnp.float64, sharding=rep_sh),
        S((nb,), jnp.float64, sharding=rep_sh),
        gamma_abs,
        S((nq,), jnp.int32, sharding=rep_sh),
        S((nq if has_partners else 0,), jnp.int32, sharding=rep_sh),
    )
    if stream_tile:
        args = (*args, S((), jnp.int32, sharding=rep_sh))
    elif eff_fuse_pad:
        args = (*args, S((mu,), jnp.bool_, sharding=rep_sh), S((), jnp.float64, sharding=rep_sh))
    tables_abs = _cct_plan_tables_abstract(plan, width, ns, mesh_xy)
    fut = compile_ahead(run, *args, tables_abs)
    _isdf_ahead_futures[variant_key] = (fut, zero, meta_prog)
    return fut


def c_q_from_psi_sm(
    psi_mun_parent, psi_nmu_parent=None, weight_l=None, weight_r=None, *,
    k_unfold_plan, kgrid, mesh_xy, gemm=None, gamma_L=0, gamma_R=0,
    q_rows=None, q_neg_idx=None, q_order=None,
    pad_active_mask=None, n_logical: float | None = None,
    equal_windows: bool = False, terms=None,
    psi_right_nmu_parent=None, right_plan=None,
    psi_left_mun_r=None, psi_right_nmu_r=None,
    return_q_host_spill: bool = False,
    use_disk_spill: bool = False,
    disk_spill_dir: str | None = None,
    room_bytes: int | None = None,
    stage_plan=None,
):
    """Parent Gram on ``C_q(mu_X, nu_Y)``, with bounded symmetry-closed columns.

    Supports both square ``(mu, mu)`` ISDF fits and rectangular ``(mu_left, mu_right)``
    pair-density Grams (by supplying ``psi_right_nmu_parent`` and/or ``right_plan``,
    plus optional separate right-window operands ``psi_left_mun_r`` / ``psi_right_nmu_r``
    and ``q_order`` relabelling such as ``negate_q_index(kgrid)``).
    """
    from lxkit import memory
    from distrib_la import gemm_plan as _gemm_plan, room_class, room_test
    from common.gpu_utils import device_budget_bytes
    from common.gamma_matrices import gamma_perm_phase_host
    from runtime.aot_memory import agreed_chunk, compiled_new_bytes, ModuleDoesNotFit

    from gw.subtile_stream import is_psi_nmu_sharding
    device_budget_bytes()
    plan = k_unfold_plan
    r_plan = plan if right_plan is None else right_plan
    pn_l = psi_right_nmu_parent if psi_right_nmu_parent is not None else psi_nmu_parent
    if pn_l is None:
        raise ValueError("CCT requires psi_nmu_parent or psi_right_nmu_parent")
    pm_l = (psi_nmu_parent if psi_nmu_parent is not None else pn_l) if psi_mun_parent is None else psi_mun_parent
    left_is_nmu = (psi_mun_parent is None) or is_psi_nmu_sharding(pm_l)
    if left_is_nmu:
        np_, nb_l, ns, mu_l = map(int, pm_l.shape)
    else:
        np_, ns, mu_l, nb_l = map(int, pm_l.shape)
    mun_shape_canonical = (np_, ns, mu_l, nb_l)
    nk = math.prod(kgrid)
    if (int(plan.n_parent), int(plan.n_full), int(plan.n_centroid_packed), int(plan.nspinor)) != (np_, nk, mu_l, ns):
        raise ValueError("CCT raw-parent left face differs from its typed plan")
    mu_r = int(r_plan.n_centroid_packed)
    if (int(r_plan.n_parent), int(r_plan.n_full), int(r_plan.nspinor)) != (np_, nk, ns):
        raise ValueError("CCT right typed plan disagrees with left plan k/spinor geometry")
    if r_plan is not plan and (
        not np.array_equal(r_plan.irr_idx, plan.irr_idx)
        or not np.array_equal(r_plan.sym_idx, plan.sym_idx)
        or int(r_plan.n_sym_spatial) != int(plan.n_sym_spatial)
    ):
        raise ValueError("CCT left and right typed plans must share the same k-unfold symmetry action")
    if tuple(pn_l.shape) != (np_, nb_l, ns, mu_r):
        raise ValueError(
            f"CCT right face shape {tuple(pn_l.shape)} disagrees with expected {(np_, nb_l, ns, mu_r)}")

    separate_lr = (psi_left_mun_r is not None) or (psi_right_nmu_r is not None)
    if separate_lr:
        pm_r = pm_l if psi_left_mun_r is None else psi_left_mun_r
        pn_r = pn_l if psi_right_nmu_r is None else psi_right_nmu_r
        nb_r = int(pm_r.shape[1]) if left_is_nmu else int(pm_r.shape[3])
        exp_pm_r = (np_, nb_r, ns, mu_l) if left_is_nmu else (np_, ns, mu_l, nb_r)
        if tuple(pm_r.shape) != exp_pm_r or tuple(pn_r.shape) != (np_, nb_r, ns, mu_r):
            raise ValueError(
                f"CCT right-window faces have incompatible shapes {tuple(pm_r.shape)} / {tuple(pn_r.shape)}")
    else:
        pm_r = pn_r = None
        nb_r = nb_l

    if weight_l is None:
        weight_l = np.ones((nb_l,), dtype=np.float64)
    if weight_r is None:
        weight_r = np.ones((nb_r,), dtype=np.float64)

    if gemm is None:
        sh_l = getattr(pm_l, "sharding", None)
        _band_axis = 1 if left_is_nmu else 3
        _layout = ("face" if isinstance(sh_l, NamedSharding) and len(sh_l.spec) == 4
                   and sh_l.spec[_band_axis] is not None else "axis")
        hs = min(ns, 2)
        gemm = _gemm_plan(
            mesh_xy, m=hs * mu_l, n=hs * mu_r, k=nb_l, nq=np_,
            dtype=pm_l.dtype, layout=_layout, warmup=False)

    rows = np.arange(nk, dtype=np.int32) if q_rows is None else np.asarray(q_rows, np.int32)
    if rows.ndim != 1 or len(rows) < 1 or np.any(rows < 0) or np.any(rows >= nk) or len(np.unique(rows)) != len(rows):
        raise ValueError("CCT output q rows must be unique valid full-grid indices")
    if q_order is not None:
        q_ord = np.asarray(q_order, np.int32).reshape(-1)
        if q_ord.shape != (nk,) or not np.array_equal(np.sort(q_ord), np.arange(nk, dtype=np.int32)):
            raise ValueError(f"CCT q_order must be a permutation of 0..{nk - 1}")
        rows = q_ord[rows]
    partners = None
    fft_close = False
    if q_neg_idx is not None:
        neg = np.asarray(q_neg_idx, np.int32)
        if (neg.shape != (nk,) or np.any(neg < 0) or np.any(neg >= nk)
                or not np.array_equal(neg[neg], np.arange(nk))):
            raise ValueError("CCT q-negation must be a full-grid involution")
        partners = neg[rows]
        fft_close = _is_fft_negation(neg, kgrid)

    term_list, multi_term, flip_groups, eq_win, n_terms_prog = _cct_term_spec(
        ns, gamma_L, gamma_R, bool(equal_windows) and (not separate_lr), terms)

    def _term_gamma(gL, gR):
        if ns == 4:
            (pl, fl), (pr, fr) = map(gamma_perm_phase_host, (gL, gR))
            return np.stack([pl[:2] % 2, pr[:2] % 2]), np.stack([fl, fr]), np.asarray([gL != 0, gR != 0], np.int32)
        if gL or gR:
            raise ValueError("CCT current vertices require four-spinor faces")
        return np.zeros((2, ns), np.int32), np.ones((2, ns), np.complex128), np.zeros(2, np.int32)

    if not multi_term:
        _, gL0, gR0 = term_list[0]
        gamma = _term_gamma(gL0, gR0)
    else:
        parts = [_term_gamma(gL, gR) for _, gL, gR in term_list]
        gamma = (np.asarray([wt for wt, _, _ in term_list], np.complex128),
                 np.stack([p[0] for p in parts]), np.stack([p[1] for p in parts]),
                 np.stack([p[2] for p in parts]))
    from common.collectives import device_put_process_local
    rep_sh = NamedSharding(mesh_xy, P())

    def _put_rep(val, dt):
        if isinstance(val, jax.Array) and getattr(val, "sharding", None) == rep_sh and val.dtype == dt:
            return val
        return device_put_process_local(np.asarray(jax.device_get(val), dtype=dt), rep_sh)

    wl = _put_rep(weight_l, np.float64)
    wr = _put_rep(weight_r, np.float64)
    gamma_dev = tuple(device_put_process_local(np.asarray(g), rep_sh) for g in gamma)
    rows_dev = device_put_process_local(np.asarray(rows, np.int32), rep_sh)
    partners_dev = device_put_process_local(
        np.empty((0,), np.int32) if partners is None else np.asarray(partners, np.int32),
        rep_sh)
    fuse_pad = pad_active_mask is not None
    stream_tile = bool(return_q_host_spill)
    eff_fuse_pad = fuse_pad and (not stream_tile)
    pad_host = None
    inv_n_host = 0.0
    if fuse_pad:
        if mu_l != mu_r:
            raise ValueError(
                f"c_q_from_psi_sm: pad_active_mask requires a square Gram; got ({mu_l}, {mu_r})")
        pad_host = ~np.asarray(pad_active_mask, dtype=bool)
        if pad_host.shape != (mu_l,):
            raise ValueError(
                f"c_q_from_psi_sm: pad_active_mask has shape {pad_host.shape}, want ({mu_l},)")
        if n_logical is None:
            raise ValueError("c_q_from_psi_sm: n_logical is required with pad_active_mask")
        inv_n_host = 1.0 / float(n_logical)
    if eff_fuse_pad:
        pad_dev = device_put_process_local(pad_host, rep_sh)
        inv_n_dev = device_put_process_local(np.float64(inv_n_host), rep_sh)
        if separate_lr:
            args = (pm_l, pn_l, pm_r, pn_r, wl, wr, gamma_dev, rows_dev,
                    partners_dev, pad_dev, inv_n_dev)
        else:
            args = (pm_l, pn_l, wl, wr, gamma_dev, rows_dev,
                    partners_dev, pad_dev, inv_n_dev)
    else:
        if separate_lr:
            args = (pm_l, pn_l, pm_r, pn_r, wl, wr, gamma_dev, rows_dev,
                    partners_dev)
        else:
            args = (pm_l, pn_l, wl, wr, gamma_dev, rows_dev,
                    partners_dev)
    base_key = ('cct_parent_columns', plan, gemm, tuple(kgrid), mun_shape_canonical,
                str(pm_l.dtype), eff_fuse_pad, len(rows), partners is not None,
                fft_close, eq_win, n_terms_prog, flip_groups, stream_tile, left_is_nmu)
    key = (base_key if (r_plan is plan and not separate_lr)
           else (*base_key, r_plan, tuple(pn_l.shape), separate_lr, nb_r))
    room, world, output_bytes, per_column_min, column_plan, width0 = _cct_column_sizing(
        plan, mesh_xy, np_=np_, ns=ns, mu=mu_l, nk=nk, nq=len(rows),
        itemsize=int(pm_l.dtype.itemsize),
        has_partners=(partners is not None), fft_close=fft_close, eq_win=eq_win,
        mu_r=mu_r, right_plan=r_plan, stream_tile=stream_tile,
        room_bytes=room_bytes, stage_plan=stage_plan)
    res_output_bytes = 0 if stream_tile else output_bytes
    beta_abs = (
        jax.ShapeDtypeStruct((), jnp.int32, sharding=rep_sh)
        if stream_tile else None
    )

    def decide():
        def _probe(w: int):
            variant_key = (key, int(w))
            if variant_key not in _isdf_pipeline_cache:
                ahead = _isdf_ahead_futures.pop(variant_key, None)
                if ahead is not None:
                    fut, zero, meta = ahead
                    try:
                        executable = fut.result()
                        need = -agreed_chunk(-compiled_new_bytes(executable))
                    except ModuleDoesNotFit:
                        executable, need = None, 1 << 62
                else:
                    run, zero, meta = _c_q_parent_program(
                        plan, tuple(kgrid), gemm, mun_shape_canonical,
                        pm_l.dtype, len(rows), partners is not None, int(w),
                        init_zero=not stream_tile, fuse_pad_diag=eff_fuse_pad,
                        fft_close=fft_close,
                        equal_windows=eq_win, n_terms=n_terms_prog, flip_groups=flip_groups,
                        traced_tables=True, right_plan=r_plan,
                        right_shape=tuple(pn_l.shape), separate_lr=separate_lr,
                        r_nb=nb_r, stream_tile=stream_tile, left_is_nmu=left_is_nmu)
                    tables_abs = _cct_plan_tables_abstract(plan, int(w), ns, mesh_xy, right_plan=r_plan)
                    compile_args = (*args, beta_abs, tables_abs) if stream_tile else (*args, tables_abs)
                    try:
                        executable = run.lower(*compile_args).compile()
                        need = -agreed_chunk(-compiled_new_bytes(executable))
                    except ModuleDoesNotFit:
                        executable, need = None, 1 << 62
                _isdf_pipeline_cache[variant_key] = (executable, zero, meta, need)
            return _isdf_pipeline_cache[variant_key]

        width = width0
        if room_test(lambda r, floor=res_output_bytes: r <= 0 or r <= floor, room):
            executable, zero, meta, need = _probe(width0)
            if executable is not None:
                if int(jax.process_index()) == 0:
                    log.warning(
                        "  [ISDF CCT] room=%.2f GB (<= output floor %.2f GB); skipping width-shrinkage "
                        "loop and keeping TILE_BYTES-bounded width=%d (%d tiles) instead of collapsing "
                        "to width=1",
                        float(room) / 1e9, float(res_output_bytes) / 1e9,
                        int(meta['width']), int(meta['tiles']),
                    )
                return executable, zero, meta, need
        previous_shape = None
        if room_test(lambda r, minimum=res_output_bytes + per_column_min: minimum <= r, room):
            while True:
                shape = column_plan.cct_column_shape(width)
                lower = res_output_bytes + per_column_min * shape[1]
                if (not room_test(lambda r, minimum=lower: minimum <= r, room)
                        and shape != previous_shape and width > 1):
                    previous_shape = shape
                    width = max(1, width // 2)
                    continue
                break

        best_valid = None  # (w_arg, eff_w, exe, zero, meta, need) of prior compiled probe
        previous_shape = None
        while True:
            executable, zero, meta, need = _probe(width)
            fit = room_test(lambda r, price=need: price <= r, room)
            shape = (meta['tiles'], meta['width'])
            if fit:
                if executable is None:
                    raise ValueError("CCT's smallest symmetry-closed column program exceeds device memory")
                return executable, zero, meta, need
            if shape == previous_shape or width == 1:
                if executable is not None:
                    if best_valid is not None and need > 0.95 * best_valid[5]:
                        return best_valid[2], best_valid[3], best_valid[4], best_valid[5]
                    return executable, zero, meta, need
                if best_valid is not None:
                    return best_valid[2], best_valid[3], best_valid[4], best_valid[5]
                raise ValueError("CCT's smallest symmetry-closed column program exceeds device memory")
            previous_shape = shape
            if executable is None:
                # ModuleDoesNotFit: cannot interpolate from sentinel 1<<62; halve until compilable.
                width = max(1, width // 2)
                continue
            eff_w = int(meta['width'])
            if best_valid is None:
                # Probe 1 failed fit: record (w0, need0) and probe w1 = max(1, w0 // 2).
                best_valid = (width, eff_w, executable, zero, meta, need)
                next_w = max(1, width // 2)
                if column_plan.cct_column_shape(next_w) == shape:
                    return executable, zero, meta, need
                width = next_w
                continue
            # Probe >= 2 failed fit: if fixed floor dominates (< 5% savings), stop
            # immediately and return the wider executable; else jump via linear fit.
            _, prev_eff_w, prev_exe, prev_zero, prev_meta, prev_need = best_valid
            if need > 0.95 * prev_need or eff_w >= prev_eff_w:
                return prev_exe, prev_zero, prev_meta, prev_need
            c_col = float(prev_need - need) / float(prev_eff_w - eff_w)
            c_fixed = float(need) - c_col * float(eff_w)
            best_valid = (width, eff_w, executable, zero, meta, need)
            if c_col > 0.0:
                if room_test(lambda r, floor=c_fixed: float(r) <= floor, room):
                    # Fixed XLA floor already exceeds room: no column width >= 1 can fit room.
                    # Never collapse to width=1 (O(N_mu) kernel launches / D2H syncs); cap
                    # variable column scratch at <= min(TILE_BYTES, 10% of c_fixed).
                    from runtime.tiles import TILE_BYTES
                    var_cap = min(float(TILE_BYTES), 0.10 * max(1.0, c_fixed))
                    w_floor = max(1, int(var_cap / c_col))
                    if width <= w_floor or eff_w <= w_floor:
                        return executable, zero, meta, need
                    next_w = min(max(1, width - 1), w_floor)
                else:
                    w_star = max(1, int(0.95 * (float(room) - c_fixed) / c_col))
                    next_w = min(max(1, width - 1), w_star) if w_star < width else max(1, width // 2)
            else:
                next_w = max(1, width // 2)
            if column_plan.cct_column_shape(next_w) == shape:
                return executable, zero, meta, need
            width = next_w

    executable, zero, meta, need = room_class(
        _isdf_pipeline_cache, ('cct_room', key), room, decide)
    source = (
        f"CCT host-stream {len(rows)}/{nk} q rows, {meta['tiles']} symmetry-closed column tiles"
        if stream_tile else
        f"CCT {len(rows)}/{nk} q rows, {meta['tiles']} symmetry-closed column tiles"
    )
    memory.admit(source, [(source, memory.priced(0, source, spread=need*world, ranks=world))], room)
    req_w = int(meta.get('requested_width', meta['width']))
    tables_dev = _cct_plan_tables_device(plan, req_w, ns, mesh_xy, right_plan=r_plan)
    from ffi import fft as _ffi_fft
    _ffi_fft.wait_prewarm_ready()
    if not stream_tile:
        return executable(*args, tables_dev)

    from common.collectives import device_put_process_local_cached
    from common.q_sweep import allocate_q_spill_output
    nq = len(rows)
    out_sh = meta['sharding']
    nt = int(meta['tiles'])
    px, py = int(mesh_xy.shape['x']), int(mesh_xy.shape['y'])
    ml, nl = mu_l // px, mu_r // py
    mu_tiles_host = _cct_plan_host_tables(plan, req_w, ns, right_plan=r_plan)[0]
    dev_coords = _mesh_device_coords(mesh_xy)
    _use_disk = bool(use_disk_spill)
    log.info(
        f"  [ISDF CCT {'disk' if _use_disk else 'host'}-stream] streaming C_q ({output_bytes / 1e9:.2f} GB/rank) "
        f"across {nt} column tiles (width={meta['width']}) directly into "
        f"{'QDiskSpill' if _use_disk else 'QHostSpill'} (0 B full-C_q GPU alloc)"
    )
    C_store = allocate_q_spill_output(
        (nq, mu_l, mu_r), pm_l.dtype, out_sh,
        tier=("disk" if _use_disk else "host"),
        scratch_dir=disk_spill_dir, tag="cq_bq", preallocate=True,
        as_q_store=True,
    )
    try:
        # Zero any columns not touched by active symmetry-closed column tiles (padding slots).
        # Disk store's sparse ftruncate file is already zero-filled.
        if C_store.tier == "host":
            for dev, (_, yi) in dev_coords.items():
                visited = np.zeros((nl,), dtype=bool)
                for beta in range(nt):
                    gcols = mu_tiles_host[beta, yi]
                    valid = gcols >= 0
                    if np.any(valid):
                        visited[gcols[valid] - yi * nl] = True
                unvisited = np.flatnonzero(~visited)
                if unvisited.size:
                    for q in range(nq):
                        C_store.get_host(q, agree=False)[dev][0][:, unvisited] = 0
        with timing.section("cct.host_stream"):
            for beta in range(nt):
                beta_dev = device_put_process_local_cached(np.int32(beta), rep_sh)
                u = executable(*args, beta_dev, tables_dev)
                _write_cct_tile_to_q_host_spill(
                    C_store, u, mu_tiles_host[beta], dev_coords, nl, delete=True,
                )
                del u
            if C_store.tier == "disk":
                C_store.flush(agree=True)
            if fuse_pad:
                _apply_pad_diag_q_host_spill(C_store.raw, pad_host, inv_n_host, dev_coords, ml, nl)
    except BaseException:
        C_store.release()
        raise
    return C_store.raw


def _identity_pad_block_diagonal(
    M: jax.Array,
    *,
    n_rmu_logical: int,
    mesh_xy: Mesh,
    donate: bool = False,
    scratch_dir: str | None = None,
) -> jax.Array:
    """Add identity to the pad-block diagonal of a square N_μ² matrix; see docs/architecture/zeta_fit_mubatch.md."""
    from common.q_store import is_q_store, iter_q_store_slots, try_wrap_q_store

    nq, n_rmu, n_rmu2 = M.shape
    if n_rmu != n_rmu2:
        raise ValueError(f"_identity_pad_block_diagonal expects square M; got {M.shape}")
    if n_rmu_logical > n_rmu:
        raise ValueError(f"n_rmu_logical={n_rmu_logical} > input extent {n_rmu}")
    m_store = None if isinstance(M, jax.core.Tracer) else try_wrap_q_store(M, mesh_xy=mesh_xy)
    if m_store is not None and not m_store.is_resident:
        if n_rmu_logical == n_rmu:
            return M
        from common.collectives import _parallel_copy_2d
        from common.q_sweep import allocate_q_spill_output
        px, py = int(mesh_xy.shape["x"]), int(mesh_xy.shape["y"])
        ml, nl = int(n_rmu) // px, int(n_rmu) // py
        dev_coords = _mesh_device_coords(mesh_xy)
        one = np.dtype(m_store.dtype).type(1.0)
        disk_mode = (m_store.tier == "disk")
        target_store = m_store
        if not donate:
            target_store = allocate_q_spill_output(
                m_store.shape, m_store.dtype, m_store.sharding,
                tier=m_store.tier, source_hint=m_store, scratch_dir=scratch_dir,
                tag="cq_pad", as_q_store=True,
            )
            try:
                for q, (slot,) in iter_q_store_slots(m_store, flush_in=True):
                    if disk_mode:
                        target_store.put_host(q, slot)
                    else:
                        slot_copy = {}
                        for dev, buf in slot.items():
                            c_buf = np.empty(buf.shape, dtype=buf.dtype, order="C")
                            _parallel_copy_2d(c_buf, buf)
                            slot_copy[dev] = c_buf
                        target_store.put_host(q, slot_copy)
                target_store.flush(agree=True)
            except BaseException:
                target_store.release()
                raise
        else:
            target_store.flush(agree=True)
        diag_err: BaseException | None = None
        try:
            for dev, (xi, yi) in dev_coords.items():
                lo = max(int(n_rmu_logical), xi * ml, yi * nl)
                hi = min((xi + 1) * ml, (yi + 1) * nl)
                if lo >= hi:
                    continue
                g_idx = np.arange(lo, hi, dtype=np.int64)
                r_idx = g_idx - xi * ml
                c_idx = g_idx - yi * nl
                for q in range(int(nq)):
                    target_store.raw.add_diag_elements(q, dev, r_idx, c_idx, one)
        except OSError as exc:
            if not disk_mode:
                if not donate:
                    target_store.release()
                raise
            diag_err = exc
        except BaseException:
            if not donate:
                target_store.release()
            raise
        if disk_mode:
            from common.collectives import agree_io_error
            try:
                if diag_err is not None:
                    agree_io_error(
                        diag_err, path=getattr(target_store.raw, "path", None),
                        stage="isdf.identity_pad_diag",
                    )
                else:
                    agree_io_error(
                        None, path=getattr(target_store.raw, "path", None),
                        stage="isdf.identity_pad_diag",
                    )
                target_store.flush(agree=True)
            except BaseException:
                if not donate:
                    target_store.release()
                raise
        return target_store if is_q_store(M) else target_store.raw
    sharding = NamedSharding(mesh_xy, P(None, 'x', 'y'))
    if n_rmu_logical == n_rmu:
        # Concrete no-op; traced callers retain the layout constraint.
        from distrib_la import ensure_sharding
        return ensure_sharding(M, sharding)
    # The pad-block identity [n_rmu_logical, n_rmu) is traced inside one program on M's face:
    # an eager jnp.diag built the whole (n_rmu, n_rmu) on every process's default device.
    eff_donate = bool(donate) and not isinstance(M, jax.core.Tracer)
    return _identity_pad_program(sharding, int(n_rmu), int(n_rmu_logical), donate=eff_donate)(M)


@lru_cache(maxsize=None)
def _identity_pad_program(sharding, n_rmu, n_rmu_logical, donate: bool = False):
    def add(M):
        pad = (jnp.arange(n_rmu) >= n_rmu_logical).astype(M.dtype)
        return M + jnp.diag(pad)[None, :, :]
    return jax.jit(add, out_shardings=sharding, donate_argnums=(0,) if donate else ())


def _resolve_solver_kind(vertex_mu_L: int, solver_kind: str, **_) -> str:
    """Resolve ``auto`` to the one factor each ζ channel runs; see docs/architecture/zeta_fit_mubatch.md.

    A current channel (``vertex_mu_L != 0``) runs the hoisted pivoted LU
    (``'lu'``).  The charge channel runs the rank-truncated pseudo-inverse on
    the face (``'rank_truncate'``, :func:`_factor_c_q_face`).
    """
    if solver_kind != 'auto':
        return solver_kind
    return 'lu' if int(vertex_mu_L) != 0 else 'rank_truncate'


# ---------------------------------------------------------------------------
# Boolean env reads here would go through runtime.env_flags.env_bool; none remain (the drift gate
# ``tools/lint/test_env_grammar.py`` scans it as an OWNED file).
from gw.gw_config import ZETA_RCOND_DEFAULT


def _policy_mode():
    # The DRIVER reads the dial and passes it: ``common.rank_criterion`` is
    # L2 mathematics and ``tools/lint/test_layering.py`` requires it to be a
    # function of its arguments.
    return rank_criterion.resolve_policy_mode(os.environ.get(rank_criterion.POLICY_MODE_ENV))


def _close_the_cut(spectrum, keep, *, where: str, exclude=None):
    """Move a ζ rank cut off any degenerate block it slices, by DROPPING the block; ``(keep, figures)``, the figures for :func:`_report_the_cut`; see docs/architecture/zeta_fit_mubatch.md."""
    v = jnp.asarray(spectrum)
    keep = jnp.asarray(keep, dtype=bool)
    n = v.shape[-1]
    if exclude is not None:
        excl = jnp.broadcast_to(jnp.asarray(exclude, dtype=bool), v.shape)
        keep = keep & (~excl)
        n_pre = jnp.sum(keep, axis=-1)
        if n < 2:
            return keep, {"closure": (n_pre, n_pre)}
        # Move excluded pad modes to prefix [0..n_pad) while preserving ascending
        # order of physical modes in [n_pad..n), so multiplet closure matches
        # the unpadded physical spectrum identically.
        order_p = jnp.argsort(jnp.where(excl, -jnp.inf, v), axis=-1)
        v_ord = jnp.take_along_axis(v, order_p, axis=-1)
        keep_ord = jnp.take_along_axis(keep, order_p, axis=-1)
        excl_ord = jnp.take_along_axis(excl, order_p, axis=-1)
        rtol = float(spectral_closure.DEFAULT_RTOL)
        n_pad = jnp.sum(excl_ord, axis=-1)
        c = n - n_pre
        pos = jnp.arange(n - 1)
        drop_edge = jnp.max(
            jnp.where(excl_ord | keep_ord, 0.0, jnp.abs(v_ord)), axis=-1
        )
        lo = jnp.where(
            pos == (c - 1)[..., None],
            drop_edge[..., None],
            jnp.abs(v_ord[..., :-1]),
        )
        hi = jnp.abs(v_ord[..., 1:])
        scale = jnp.maximum(hi, lo)
        linked = (scale > 0.0) & (jnp.abs(hi - lo) <= rtol * scale)
        gap_above = (~linked) & (pos >= (c - 1)[..., None])
        first_gap = jnp.min(jnp.where(gap_above, pos, n - 1), axis=-1)
        interior = (c > n_pad) & (c < n)
        c_new = jnp.where(interior, first_gap + 1, c)
        keep_ord_new = (jnp.arange(n) >= c_new[..., None]) & (~excl_ord)
        order_p_i32 = order_p.astype(jnp.int32)
        flat_b = int(np.prod(order_p.shape[:-1])) if order_p.ndim > 1 else 1
        b_idx = jnp.arange(flat_b, dtype=jnp.int32)[:, None]
        # O(n) scatter avoids jnp.argsort(order_p), which triggers XLA 0.9.1 ROCm
        # permutation_sort_simplifier HLO verification crash (s32[] vs s64[]).
        keep_new = (
            jnp.zeros((flat_b, n), dtype=jnp.bool_)
            .at[b_idx, order_p_i32.reshape(flat_b, n)]
            .set(keep_ord_new.reshape(flat_b, n))
            .reshape(order_p.shape)
        )
        n_post = jnp.sum(keep_new, axis=-1)
        return keep_new, {"closure": (n_pre, n_post)}
    n_pre = jnp.sum(keep, axis=-1)
    if n < 2:
        return keep, {"closure": (n_pre, n_pre)}
    # Ascending PSD spectrum from ``eigh`` with suffix keep mask
    # ``lam > rcond * lam_max``: walk upward from cut ``c = n - n_pre`` to the
    # first broken relative link — exact parity with
    # ``spectral_closure.close_keep_mask(..., direction='drop_block')`` without
    # compiling bitonic-sort or prefix-scan kernels into the charge factor.
    rtol = float(spectral_closure.DEFAULT_RTOL)
    c = n - n_pre
    pos = jnp.arange(n - 1)
    drop_edge = jnp.max(jnp.where(keep, 0.0, jnp.abs(v)), axis=-1)
    lo = jnp.where(
        pos == (c - 1)[..., None],
        drop_edge[..., None],
        jnp.abs(v[..., :-1]),
    )
    hi = jnp.abs(v[..., 1:])
    scale = jnp.maximum(hi, lo)
    linked = (scale > 0.0) & (jnp.abs(hi - lo) <= rtol * scale)
    gap_above = (~linked) & (pos >= (c - 1)[..., None])
    first_gap = jnp.min(jnp.where(gap_above, pos, n - 1), axis=-1)
    interior = (c > 0) & (c < n)
    c_new = jnp.where(interior, first_gap + 1, c)
    keep_new = jnp.arange(n) >= c_new[..., None]
    n_post = jnp.sum(keep_new, axis=-1)
    return keep_new, {"closure": (n_pre, n_post)}


#: Last certified ISDF Gram summary recorded by :func:`_report_the_cut`.
_LAST_GRAM_SUMMARY: dict | None = None


def last_gram_summary() -> dict | None:
    """Return the most recent certified ISDF Gram summary dict, or ``None``."""
    return None if _LAST_GRAM_SUMMARY is None else dict(_LAST_GRAM_SUMMARY)


def take_gram_summary() -> dict | None:
    """Pop and return the most recent certified ISDF Gram summary dict, or ``None``."""
    global _LAST_GRAM_SUMMARY
    out = _LAST_GRAM_SUMMARY
    _LAST_GRAM_SUMMARY = None
    return None if out is None else dict(out)


def _report_the_cut(figures, *, where: str, kappa_certified, rcond: float) -> None:
    """The host half of :func:`_close_the_cut` and :func:`_certify_the_cut`: their notices and findings.

    The figures leave the factor program as outputs, so it holds no host
    callback and JAX's persistent cache stores it (claim 3255).
    """
    global _LAST_GRAM_SUMMARY
    if "closure" in figures:
        n_pre, n_post = figures["closure"]
        # ``!=``, not ``>``: the default direction moves the rank DOWN.  A ``>``
        # here would have read every firing as silence after the flip, which is
        # the shape of a guard that reports a clean bill for the wrong reason.
        if np.any(n_post != n_pre):
            log.warning(
                f"[spectral-closure] {where}: the rank cut falls INSIDE "
                "a degenerate block of the ISDF Gram on at least one q of this "
                f"batch — retained rank/q {n_pre} closes at {n_post} (the whole straddled "
                "block is DROPPED, owner ruling 2026-08-10).  A cut through a "
                "degenerate block retains a symmetry-ARBITRARY slice of an "
                "eigenspace, so zeta's span differs between q and Sq and the "
                "k-star identity fails for W and Sigma_x alike.",
                extra=log_message(
                    "spectral_closure_cut",
                    found=("retained rank/q", f"{n_pre} closes at {n_post}")))
    if "certify" in figures:
        kappa, n_drop, dropped_w, over = figures["certify"]
        k_arr = np.asarray(kappa, dtype=np.float64)
        d_arr = np.asarray(n_drop, dtype=np.int64)
        w_arr = np.asarray(dropped_w, dtype=np.float64)
        k_max = float(np.nanmax(k_arr)) if k_arr.size else 0.0
        d_max = int(np.max(d_arr)) if d_arr.size else 0
        w_max = float(np.nanmax(w_arr)) if w_arr.size else 0.0
        status = "WARN" if np.any(over) else "PASS"
        gram_text = f"max cond = {k_max:.2e}, discarded weight = {w_max:.2e} [{status}]"
        _LAST_GRAM_SUMMARY = {
            "where": str(where),
            "kappa_max": k_max,
            "dropped_max": d_max,
            "dropped_weight": w_max,
            "rcond": float(rcond),
            "status": status,
            "text": gram_text,
        }
        log.debug(
            f"zeta Gram ({where}): max kappa_eff = {k_max:.2e}, discarded weight = {w_max:.2e}, "
            f"max dropped = {d_max}/q (rcond {float(rcond):.1e}) [{status}]",
        )
        if str(where).startswith("zeta"):
            from common.progress import set_card_detail
            set_card_detail("ISDF basis fit", "Gram matrix", gram_text)
        if np.any(over):
            kcert = ("uncertified" if kappa_certified is None
                     else f"{float(kappa_certified):.3e}")
            log.warning(
                f"[rank-policy] {where}: the rank cut BOUND and left "
                f"the certified regime on at least one q.  rcond={float(rcond):.1e} "
                f"(cap 1/rcond={1.0 / float(rcond):.3e}), certified kappa ceiling "
                f"{kcert}.  n_drop/q={n_drop} kappa/q={kappa} discarded_weight/q={dropped_w} "
                f"(ceiling {rank_criterion.DISCARDED_WEIGHT_MAX:.1e}). "
                "A cut that binds at kappa >= ~1e10 is measured wrong by "
                "electron-volts (R19 rcond ladder; Si 4x4x4 1776 centroids -> "
                f"Sigma_c MAE 54.4 eV at exit 0).  Mode={_policy_mode()}.",
                extra=log_message(
                    "rank_cut_bound",
                    found=("n_drop/q", f"{n_drop}"),
                    needs="a rank cut inside the certified regime",
                    fix="reduce the centroid budget, or raise zeta_rcond back "
                        "onto the certified plateau (1e-8 .. 1e-4)"))
            rank_criterion.note_device_finding(
                where,
                "the cut bound (max %d directions dropped on one q) at "
                "kappa_eff up to %.3e against a certified ceiling of %s, "
                "discarding up to %.3e of tr|C|.  Reduce the centroid "
                "budget, or raise zeta_rcond back onto the certified "
                "plateau (1e-8 .. 1e-4)."
                % (int(n_drop.max()), float(kappa.max()), kcert, float(dropped_w.max())))


def _certify_the_cut(spectrum, keep, *, kappa_certified, exclude=None):
    """GATE the ζ rank cut against the certified regime: the figures for :func:`_report_the_cut`; see docs/architecture/zeta_fit_mubatch.md."""
    if _policy_mode() == "off":
        return {}
    mag = jnp.abs(spectrum)
    # ``exclude`` marks positions that are not physics at all — the
    # distributed tier's identity pad.  They are removed from EVERY
    # reduction rather than being called kept or dropped, because either
    # label makes a finding a function of the device count.
    if exclude is None:
        n_drop = jnp.sum(~keep, axis=-1)
    else:
        phys = ~exclude
        mag = jnp.where(phys, mag, 0.0)
        keep = keep & phys
        n_drop = jnp.sum(phys & ~keep, axis=-1)
    mag_max = jnp.max(mag, axis=-1)
    mag_min_kept = jnp.min(jnp.where(keep, mag, jnp.inf), axis=-1)
    kappa = mag_max / mag_min_kept
    tot = jnp.sum(mag, axis=-1)
    dropped_w = jnp.sum(jnp.where(keep, 0.0, mag), axis=-1) / jnp.where(
        tot > 0.0, tot, 1.0)
    bound = n_drop > 0
    over_w = bound & (dropped_w > rank_criterion.DISCARDED_WEIGHT_MAX)
    if kappa_certified is None:
        over_k = jnp.zeros_like(bound)
    else:
        over_k = bound & (kappa > float(kappa_certified))
    return {"certify": (kappa, n_drop, dropped_w, over_k | over_w)}


def _charge_factor_math(C_log, *, n_log: int, rcond: float, rank_log: bool):
    """The per-q dense factor arithmetic of the dense refit (:func:`solve_zeta_charge_dense`): ``(F, figures)`` (``isdf.cplus.factor``, whole-tile local eigh); the face factor runs the same kernel on the checked face eigh (:func:`_factor_c_q_face`); see docs/architecture/zeta_fit_mubatch.md."""
    from isdf import cplus
    return cplus.factor(C_log, rcond=rcond, rank_log=rank_log, n_log=n_log)


#: The charge factor's face programs, one per (mesh, stack, extent, rcond).
_charge_face_cache: dict = {}


def _charge_factor_room_plan(mesh_xy, shape, dtype, *, room_bytes: int | None = None, stage_plan=None):
    """Shared room/reserve/prefer_local_batch setup for ``_factor_c_q_face`` and ahead compiles.

    Route (c) local-batch never opens a distributed vendor context (0 B
    cuSOLVERMp overhead), so evaluate ``distrib_la.decide_route`` against the
    full ``room`` FIRST before deducting ``memory.contexts()`` for the
    distributed-face fallback.  Pre-subtracting the ~3.6 GB cuSOLVERMp context
    from ``room`` on tight budgets (e.g. 4.5 GB) falsely rejects local-batch
    and triggers an unnecessary context bootstrap that wipes out ``room`` for
    every subsequent ISDF/Sigma stage.
    """
    from lxkit import memory
    from common.gpu_utils import shared_device_room
    from distrib_la import (
        ROUTE_BATCH_RESHARD, SINGLE_MATRIX_DISTRIBUTE_BYTES,
        analytic_op_bytes, decide_route, plan, room_or_exhausted,
    )
    room = (
        int(stage_plan.entry_room_bytes) if stage_plan is not None
        else (int(room_bytes) if room_bytes is not None else shared_device_room("isdf zeta charge factor"))
    )
    nq = int(shape[0]) if len(shape) == 3 else 1
    n = int(shape[-1])
    dt = np.dtype(dtype)
    ranks = int(mesh_xy.size)
    prefer_local_batch = False
    single_ws = int(analytic_op_bytes("eigh", n, dt))
    if (ranks > 1 and int(room) > 0
            and not (nq < ranks and single_ws > int(SINGLE_MATRIX_DISTRIBUTE_BYTES))):
        try:
            has_devs = hasattr(mesh_xy, "devices")
            dec = decide_route(
                "eigh",
                mesh=(mesh_xy if has_devs else None),
                ranks=ranks,
                nb=nq, n=n, dtype=dt,
                room=int(room), whole_mesh_available=True,
                record=False,
            )
            if bool(dec.local_batch):
                if has_devs:
                    eig_probe = plan("eigh", mesh_xy, n=n, budget_bytes=int(room))
                    prefer_local_batch = (
                        bool(getattr(eig_probe, "is_native", False))
                        or getattr(eig_probe, "backend", None) == "one_device"
                        or getattr(eig_probe, "batched_route", None) == ROUTE_BATCH_RESHARD
                        or eig_probe.stack_route(shape, dt, traced=False).route == ROUTE_BATCH_RESHARD
                    )
                else:
                    prefer_local_batch = True
        except (ValueError, RuntimeError, TypeError, AttributeError) as exc:
            if "GATE " in str(exc):
                raise
            _warn_key = (type(exc).__name__, str(exc))
            if _warn_key not in _WARNED_CHARGE_FACTOR_PROBE_FALLBACK:
                _WARNED_CHARGE_FACTOR_PROBE_FALLBACK.add(_warn_key)
                log.warning(
                    "isdf charge-factor local-batch route probe fell back (%s: %s)",
                    type(exc).__name__, exc,
                )
            prefer_local_batch = False
    if prefer_local_batch:
        return room, int(room), True
    reserve = memory.contexts().at(ranks) if ranks > 1 else 0
    plan_room = room_or_exhausted(
        max(0, int(room) - int(reserve)),
        stage="isdf charge factor provider contexts", priced_bytes=int(reserve),
        available_bytes=int(room)) if int(room) > 0 else room
    return room, plan_room, False


def _face_q_slice_kernels(mesh_xy: Mesh):
    """Cached rank-local 1-q slice and donated in-place insert on ``P(None,'x','y')``."""
    from common.q_sweep import _slice_face_q_program, _update_face_q_program
    return _slice_face_q_program(mesh_xy, 1, False), _update_face_q_program(mesh_xy, False)


def _choose_host_spill_eigh_batch(
    nq: int,
    n: int,
    dtype,
    mesh_xy: Mesh,
    agreed_room: int,
    *,
    force_1q: bool = False,
) -> int:
    """Return room-sized ``B_q = k * P`` chunk size for host/disk-staged ``ROUTE_BATCH_RESHARD`` eigh, else ``1``."""
    from common.q_sweep import choose_q_batch_width
    return choose_q_batch_width(
        nq, n, mesh_xy, agreed_room,
        op="eigh", dtype=dtype, matrices_per_q=2.0,
        force_1q=force_1q, max_mult=64, room_fraction=0.65, max_stage_bytes=(4 << 30),
    )


def _charge_factor_is_dist_face(eig, shape, dtype, *, whole_plan: bool) -> bool:
    """True when ``eig`` runs distributed-face (not native, one_device, or local-batch)."""
    from distrib_la import ROUTE_BATCH_RESHARD, analytic_op_bytes
    if eig.is_native or eig.backend == 'one_device':
        return False
    if whole_plan:
        return True
    if eig.batched_route == ROUTE_BATCH_RESHARD:
        return False
    if eig.requested_batched_route != "auto" or eig.budget_bytes is None:
        return True
    if eig.capacity_refusal is None:
        # When even a single whole (n x n) matrix cannot fit on one rank in
        # budget_bytes, route (c) local-batch is impossible and distributed-face
        # is mandatory — return True directly without calling stack_route() on
        # the full multi-q stack (which would compile a throwaway multi-q program
        # and log a spurious over-budget warning right before 1-q host-staged eigh).
        n = int(shape[-1])
        px, py = int(eig.mesh.shape["x"]), int(eig.mesh.shape["y"])
        tiles_mesh = (n % px == 0 and n % py == 0)
        eff_room = int(eig.budget_bytes)
        single_ws = int(analytic_op_bytes("eigh", n, np.dtype(dtype)))
        if not (tiles_mesh and eff_room > 0 and single_ws <= eff_room):
            return True
    return eig.stack_route(shape, dtype, traced=False).route != ROUTE_BATCH_RESHARD


def _is_accel_mesh(mesh_xy) -> bool:
    """True when the mesh carries any non-CPU accelerator device."""
    return any(getattr(d, "platform", "cpu") != "cpu" for d in mesh_xy.local_devices)


def _charge_factor_round_floor_bytes(
    mesh_xy, nq: int, n: int, dtype, eff_r: int, share: int,
) -> int:
    """Zero-compile analytic lower bound on resident route-(c) ``price(r, 'first')`` bytes/rank."""
    from distrib_la import local_eigh_workspace
    p_size = max(1, int(mesh_xy.size))
    item = int(np.dtype(dtype).itemsize)
    mat_bytes = int(n) * int(n) * item
    slice_bytes = mat_bytes // p_size
    qm_bytes = int(nq) * slice_bytes
    if p_size > 1:
        active_mats = (
            int(share) if int(eff_r) == 1
            else (max(1, 2 * (int(share) // 2)) if int(share) >= 2 else 1)
        )
    else:
        active_mats = 0
    local_ws = int(local_eigh_workspace(mesh_xy, int(share), int(n), dtype, batched=True))
    return qm_bytes + active_mats * mat_bytes + local_ws


def _charge_factor_batched_spill_floor_bytes(mesh_xy, try_bq: int, n: int, dtype) -> int:
    """Zero-compile analytic lower bound on batched host-spill ``try_bq`` local-batch bytes/rank."""
    from distrib_la import local_eigh_workspace
    p_size = max(1, int(mesh_xy.size))
    item = int(np.dtype(dtype).itemsize)
    mat_bytes = int(n) * int(n) * item
    slice_bytes = mat_bytes // p_size
    share_b = -(-int(try_bq) // p_size)
    ws_c = int(local_eigh_workspace(mesh_xy, share_b, int(n), dtype, batched=True))
    return 2 * int(try_bq) * slice_bytes + (share_b * mat_bytes if p_size > 1 else 0) + ws_c


def _charge_factor_whole_floor_bytes(eig_w, mesh_xy, n: int, dtype) -> int:
    """Zero-compile analytic lower bound on 1-q distributed ``price(None, 'whole')`` bytes/rank."""
    from lxkit import memory
    p_size = max(1, int(mesh_xy.size))
    item = int(np.dtype(dtype).itemsize)
    slice_bytes = (int(n) * int(n) * item) // p_size
    native_whole = int(_charge_factor_workspace(
        eig_w, (1, int(n), int(n)), dtype, first=False, force_distributed=True,
    ))
    ctx_b = int(memory.contexts().at(p_size)) if p_size > 1 else 0
    return 2 * slice_bytes + native_whole + ctx_b


def _factor_c_q_face(C_q, mesh_xy, n_rmu_logical, zeta_rcond=ZETA_RCOND_DEFAULT,
                     consume: bool = False, _force_1q_host_spill: bool = False,
                     return_q_host_spill: bool = False,
                     use_disk_spill: bool = False,
                     disk_spill_dir: str | None = None,
                     pad_mask=None,
                     room_bytes: int | None = None,
                     stage_plan=None):
    """The charge factor B (B Bᴴ = C⁺) of the padded CCT stack, ON THE FACE."""
    from dataclasses import replace
    from common.q_store import wrap_q_store
    from isdf import cplus
    from lxkit import memory
    from runtime.aot_memory import compiled_price
    from distrib_la import ROUTE_BATCH_RESHARD, eigh_rounds, plan, room_or_exhausted
    c_store = wrap_q_store(C_q, mesh_xy=mesh_xy)
    c_is_host_spill = not c_store.is_resident
    c_is_disk_spill = (c_store.tier == "disk")
    if not c_is_host_spill:
        C_q = c_store.raw
    c_shape, c_dtype = tuple(map(int, c_store.shape)), jnp.dtype(c_store.dtype)
    nq, n, _ = c_shape
    pad_mask_np = None
    if pad_mask is not None:
        pm = np.asarray(pad_mask, dtype=bool)
        if pm.ndim != 1 or int(pm.shape[0]) != n:
            raise ValueError(
                f"_factor_c_q_face: pad_mask has shape {pm.shape}, expected ({n},)"
            )
        if bool(pm.any()):
            pad_mask_np = pm
    n_log = (
        int(n) - int(np.count_nonzero(pad_mask_np))
        if pad_mask_np is not None else int(n_rmu_logical)
    )
    rcond = float(zeta_rcond)
    if room_bytes is None and stage_plan is None:
        room, plan_room, prefer_local_batch = _charge_factor_room_plan(
            mesh_xy, c_shape, c_dtype,
        )
    else:
        room, plan_room, prefer_local_batch = _charge_factor_room_plan(
            mesh_xy, c_shape, c_dtype, room_bytes=room_bytes, stage_plan=stage_plan,
        )
    face = NamedSharding(mesh_xy, P(None, 'x', 'y'))
    one_q_abs = jax.ShapeDtypeStruct((1, n, n), c_dtype, sharding=face)
    slice_bytes = n * n * int(c_dtype.itemsize) // int(mesh_xy.size)
    stream_1q_first = False
    stream_1q_whole_cache: list[bool] = []
    variants, prices = {}, {}

    def _use_1q(whole_plan: bool) -> bool:
        if c_is_host_spill:
            return stream_1q_first if not whole_plan else _charge_factor_is_dist_face(
                eig0 if not prefer_local_batch else plan("eigh", mesh_xy, n=n, budget_bytes=plan_room),
                c_shape, c_dtype, whole_plan=True)
        if not (consume and nq > 1):
            return False
        if not whole_plan:
            return stream_1q_first
        if not stream_1q_whole_cache:
            eig_w = (eig0 if not prefer_local_batch
                     else plan("eigh", mesh_xy, n=n, budget_bytes=plan_room))
            stream_1q_whole_cache.append(
                _charge_factor_is_dist_face(eig_w, c_shape, c_dtype, whole_plan=True))
        return stream_1q_whole_cache[0]

    def prepare(rounds, *, whole_plan: bool = False, donate: bool = False):
        use_1q = _use_1q(whole_plan)
        eff_donate = bool(donate and use_1q and not whole_plan)
        vkey = (rounds, bool(whole_plan), use_1q, eff_donate)
        if vkey not in variants:
            operand = one_q_abs if (use_1q or c_is_host_spill) else C_q
            variants[vkey] = _charge_factor_program(
                operand, mesh_xy, n_log, float(rcond), plan_room, rounds,
                prefer_local_batch=(prefer_local_batch and not whole_plan),
                force_distributed=use_1q,
                donate=eff_donate,
                pad_mask=pad_mask_np)
        return variants[vkey]

    def price(rounds, phase):
        key = rounds, phase
        if key not in prices:
            whole_plan = (phase == 'whole')
            use_1q = _use_1q(whole_plan)
            eff_donate = bool(use_1q and not whole_plan)
            eig, program, get_phase = prepare(rounds, whole_plan=whole_plan, donate=eff_donate)
            compiled = get_phase(phase)
            p_shape = (1, n, n) if (use_1q or c_is_host_spill) else c_shape
            route = None if (use_1q or c_is_host_spill) else eig.stack_route(c_shape, c_dtype, traced=False)
            local = (False if use_1q else
                     (eig.is_native or eig.backend == 'one_device'
                      or (phase == 'first' and route is not None and route.route == ROUTE_BATCH_RESHARD)))
            native = _charge_factor_workspace(
                eig, p_shape, c_dtype, first=phase == 'first', rounds=rounds,
                force_distributed=use_1q)
            extra = native + (slice_bytes if (use_1q or c_is_host_spill) else 0)
            src = (f"complete 1-q Cplus {phase} program plus queried native workspace"
                   if (use_1q or c_is_host_spill) else
                   f"complete Cplus {phase} program plus queried native workspace")
            priced = compiled_price(
                compiled=compiled, extra=extra,
                ranks=int(mesh_xy.size), face=True,
                contexts=(not local and int(mesh_xy.size) > 1),
                source=src)
            prices[key] = replace(priced, whole=int(n) if local else 0)
        return prices[key]

    if c_is_host_spill or (consume and nq > 1):
        eig0 = (plan("eigh", mesh_xy, backend="off", batched_route=ROUTE_BATCH_RESHARD, n=n)
                if prefer_local_batch else plan("eigh", mesh_xy, n=n, budget_bytes=plan_room))
        stream_1q_first = (
            not prefer_local_batch
            and _charge_factor_is_dist_face(eig0, c_shape, c_dtype, whole_plan=False)
        )
        route0 = (None if (stream_1q_first or c_is_host_spill)
                  else eig0.stack_route(c_shape, c_dtype, traced=False))
    else:
        eig0 = prepare(None)[0]
        route0 = eig0.stack_route(c_shape, c_dtype, traced=False)

    candidates = [None]
    if route0 is not None and route0.route == ROUTE_BATCH_RESHARD:
        candidates += [r for r, share in eigh_rounds(nq, int(mesh_xy.size))
                       if r > route0.rounds and share < route0.per_rank]
    names = {r: 'first' if r is None else f'{r} rounds' for r in candidates}
    from runtime.aot_memory import agreed_chunk
    is_accel = _is_accel_mesh(mesh_xy)
    agreed_room = int(room)
    qm_bytes = nq * slice_bytes
    batch_q = 1
    batched_spill_prog = None
    p_size = int(mesh_xy.size)

    def _try_batched_spill(eff_room_bytes: int):
        """Try room-sized B_q = k * P chunks via ROUTE_BATCH_RESHARD (0 B distributed context)."""
        cand_bq = _choose_host_spill_eigh_batch(
            nq, n, c_dtype, mesh_xy, eff_room_bytes, force_1q=bool(_force_1q_host_spill),
        )
        if not (cand_bq >= p_size and cand_bq > 1):
            return None
        tried_bqs = [cand_bq] if cand_bq == p_size else [cand_bq, p_size]
        for try_bq in tried_bqs:
            eig_b = plan("eigh", mesh_xy, n=n, budget_bytes=eff_room_bytes)
            chunk_shape = (int(try_bq), n, n)
            rt_b = eig_b.stack_route(chunk_shape, c_dtype, traced=False)
            if rt_b.route != ROUTE_BATCH_RESHARD:
                continue
            if _charge_factor_batched_spill_floor_bytes(
                mesh_xy, int(try_bq), n, c_dtype,
            ) > int(eff_room_bytes):
                continue
            chunk_abs = jax.ShapeDtypeStruct(chunk_shape, c_dtype, sharding=face)
            eig_c, prog_c, get_phase_c = _charge_factor_program(
                chunk_abs, mesh_xy, n_log, float(rcond), eff_room_bytes, None,
                prefer_local_batch=True, force_distributed=False, donate=False,
                pad_mask=pad_mask_np,
            )
            comp_c = get_phase_c('first')
            ws_c = _charge_factor_workspace(
                eig_c, chunk_shape, c_dtype, first=True, rounds=None,
                force_distributed=False,
            )
            priced_c = compiled_price(
                compiled=comp_c, extra=ws_c + int(try_bq) * slice_bytes,
                ranks=p_size, face=True, contexts=False,
                source=f"complete {try_bq}-q host-staged Cplus local-batch program plus queried workspace",
            )
            need_c = -agreed_chunk(-int(priced_c.bytes()))
            if need_c <= eff_room_bytes:
                return int(try_bq), (eig_c, prog_c, get_phase_c), int(need_c)
        return None

    if c_is_host_spill:
        hit_b = _try_batched_spill(agreed_room)
        if hit_b is not None:
            batch_q, batched_spill_prog, chosen_bytes = hit_b
            chosen = memory.admit(
                "charge Cplus factor",
                [(f'{batch_q}-q host spill', lambda nb=chosen_bytes, bq=batch_q: replace(
                    memory.priced(int(nb), f"{bq}-q host-staged Cplus local-batch"),
                    whole=0,
                ))],
                agreed_room,
            )
            rounds = None
            whole_plan = False
            use_1q = False
            use_1q_host_spill = True
        if batched_spill_prog is None:
            spill_1q_phase = (
                'first' if (prefer_local_batch or _use_1q(False))
                else ('whole' if _use_1q(True) else 'first')
            )
            def _price_prestaged_1q():
                p1 = price(None, spill_1q_phase)
                p1_bytes = -agreed_chunk(-int(p1.bytes()))
                return replace(
                    memory.priced(int(p1_bytes), f"1-q host-staged Cplus {spill_1q_phase}"),
                    whole=0)
            chosen = memory.admit("charge Cplus factor", [('1-q host spill', _price_prestaged_1q)], agreed_room)
            rounds = None
            whole_plan = (spill_1q_phase == 'whole')
            use_1q = _use_1q(whole_plan)
            chosen_bytes = -agreed_chunk(-int(price(None, spill_1q_phase).bytes()))
            use_1q_host_spill = True
    else:
        spill_1q_phase = ('first' if _use_1q(False) else ('whole' if _use_1q(True) else None))
        can_1q_spill = bool(consume and nq > 1 and is_accel and spill_1q_phase is not None)
        eff_spill_room = agreed_room + qm_bytes
        can_batched_spill = bool(
            consume and nq > 1 and is_accel and not _force_1q_host_spill
            and _choose_host_spill_eigh_batch(
                nq, n, c_dtype, mesh_xy, eff_spill_room, force_1q=False,
            ) >= max(2, p_size)
        )
        batched_hit_box: list = []
        if route0 is not None and route0.route == ROUTE_BATCH_RESHARD:
            kept_candidates = []
            for r in candidates:
                eff_r = route0.rounds if r is None else int(r)
                share = (
                    route0.per_rank if r is None
                    else eigh_rounds(nq, p_size, eff_r)[0][1]
                )
                if _charge_factor_round_floor_bytes(
                    mesh_xy, nq, n, c_dtype, eff_r, share,
                ) <= agreed_room:
                    kept_candidates.append(r)
        else:
            kept_candidates = candidates
        admit_routes = [
            (names[r], lambda r=r: price(r, 'first')) for r in kept_candidates
        ]
        # Offer P-q local-batch host spill (0 B distributed vendor context) BEFORE
        # whole-mesh cuSOLVERMp so tight-budget small/medium matrices never burn 3.6 GB
        # opening a permanent distributed context when chunked local-batch fits cleanly.
        if can_batched_spill:
            def _price_batched_spill():
                hit = _try_batched_spill(eff_spill_room)
                if hit is not None:
                    batched_hit_box.clear()
                    batched_hit_box.append(hit)
                    bq_h, _, need_h = hit
                    net_need = max(0, int(need_h) - qm_bytes)
                    return replace(
                        memory.priced(net_need, f"{bq_h}-q host-spilled Cplus local-batch"),
                        whole=0,
                    )
                # Did not fit eff_spill_room; report a genuine high sentinel so admit's
                # min-excess tie-breaker never picks an empty batched spill over 'whole'/'1-q'.
                over_sentinel = max(
                    int(agreed_room) + int(qm_bytes) + (1 << 30),
                    int(eff_spill_room) + (1 << 30),
                    int(agreed_room) + int(memory.contexts().at(p_size)) + int(qm_bytes) + (1 << 30),
                    max((int(p.bytes()) for p in prices.values()), default=0) + (1 << 30),
                )
                return replace(
                    memory.priced(over_sentinel, "batched host-spilled Cplus local-batch (over room)"),
                    whole=0,
                )
            admit_routes.append(('batched host spill', _price_batched_spill))
        include_whole = True
        if can_1q_spill and spill_1q_phase == 'first':
            eig_w = (eig0 if not prefer_local_batch
                     else plan("eigh", mesh_xy, n=n, budget_bytes=plan_room))
            if _charge_factor_whole_floor_bytes(eig_w, mesh_xy, n, c_dtype) > agreed_room:
                include_whole = False
        if include_whole:
            admit_routes.append(('whole', lambda: price(None, 'whole')))
        if can_1q_spill:
            def _price_1q_spill():
                p1 = price(None, spill_1q_phase)
                p1_bytes = -agreed_chunk(-int(p1.bytes()))
                need = max(0, int(p1_bytes) - qm_bytes)
                return replace(
                    memory.priced(need, f"1-q host-spilled Cplus {spill_1q_phase}"),
                    whole=0)
            admit_routes.append(('1-q host spill', _price_1q_spill))
        chosen = memory.admit("charge Cplus factor", admit_routes, agreed_room)
        if chosen == 'batched host spill' and not batched_hit_box:
            chosen = '1-q host spill' if can_1q_spill else 'whole'
        if chosen == 'batched host spill' and batched_hit_box:
            batch_q, batched_spill_prog, chosen_bytes = batched_hit_box[0]
            rounds = None
            whole_plan = False
            use_1q = False
            use_1q_host_spill = True
        elif chosen == '1-q host spill':
            rounds = None
            whole_plan = (spill_1q_phase == 'whole')
            use_1q = True
            chosen_bytes = -agreed_chunk(-int(price(None, spill_1q_phase).bytes()))
            use_1q_host_spill = True
        else:
            rounds = next((r for r in candidates if names[r] == chosen), None)
            whole_plan = (chosen == 'whole')
            use_1q = _use_1q(whole_plan)
            chosen_phase = 'whole' if whole_plan else 'first'
            chosen_bytes = -agreed_chunk(-int(price(rounds, chosen_phase).bytes()))
            use_1q_host_spill = bool(consume and nq > 1 and _force_1q_host_spill)
    def _make_eigh_step(eig_s, prog_s, get_phase_s, *, use_whole: bool):
        if use_whole:
            exec_whole = get_phase_s('whole')
            return lambda c_q, _retry_fn=None: prog_s.finish((c_q,), exec_whole(c_q))
        if bool(getattr(get_phase_s, "donates_first", False)):
            exec_first = get_phase_s('first')
            _report_first = getattr(get_phase_s, "report_first", None)

            def _donated_step(c_q, _retry_fn=None):
                c_sig = jax.ShapeDtypeStruct(c_q.shape, c_q.dtype)
                out_q, status_q = exec_first(c_q)
                if not eig_s.status_failed(status_q):
                    return out_q
                if _report_first is not None:
                    _report_first((c_sig,), status_q, final=False)
                del out_q
                c_retry = _retry_fn()
                try:
                    return prog_s.finish((c_retry,), get_phase_s('whole')(c_retry))
                finally:
                    if hasattr(c_retry, "delete") and not c_retry.is_deleted():
                        c_retry.delete()

            return _donated_step
        _runner = prog_s.runner(get_phase_s('first'))
        return lambda c_q, _retry_fn=None: _runner(c_q)

    def _gather_figures(fig_list):
        from common.host_read import host_tree
        host_figs = [
            host_tree(f) if all(getattr(a, "is_fully_replicated", False)
                                for a in jax.tree.leaves(f) if isinstance(a, jax.Array))
            else jax.tree.map(lambda a: np.asarray(jax.device_get(a)), f)
            for f in fig_list
        ]
        return jax.tree.map(lambda *xs: np.concatenate(xs, axis=0), *host_figs)

    if use_1q_host_spill:
        from common.collectives import (
            resolve_scratch_dir as _resolve_scratch_dir,
            spill_to_q_disk, spill_to_q_host,
        )
        from common.q_sweep import allocate_q_spill_output, staged_q_sweep
        from distrib_la import ensure_sharding

        qm_bytes = nq * slice_bytes
        eff_room_1q = agreed_room if c_is_host_spill else (agreed_room + qm_bytes)
        tail_runners: dict[int, object] = {}
        if batched_spill_prog is not None:
            eig, program, get_phase = batched_spill_prog
            _main_runner = program.runner(get_phase('first'))

            def step_fn(c_q, _retry_fn=None):
                w_cur = int(c_q.shape[0])
                if w_cur == batch_q:
                    return _main_runner(c_q)
                fn_t = tail_runners.get(w_cur)
                if fn_t is None:
                    t_abs = jax.ShapeDtypeStruct((w_cur, n, n), c_dtype, sharding=face)
                    tail_room = room_or_exhausted(
                        eff_room_1q,
                        stage="isdf charge factor batched host spill tail",
                        priced_bytes=int(chosen_bytes),
                        available_bytes=max(0, int(eff_room_1q)),
                    )
                    _, t_prog, t_get = _charge_factor_program(
                        t_abs, mesh_xy, n_log, float(rcond), tail_room, None,
                        prefer_local_batch=True, force_distributed=False, donate=False,
                        pad_mask=pad_mask_np,
                    )
                    fn_t = tail_runners[w_cur] = t_prog.runner(t_get('first'))
                return fn_t(c_q)
        elif use_1q or c_is_host_spill:
            eig, program, get_phase = prepare(
                rounds, whole_plan=whole_plan, donate=(use_1q and not whole_plan),
            )
            step_fn = _make_eigh_step(eig, program, get_phase, use_whole=whole_plan)
        else:
            eig, program, get_phase = _charge_factor_program(
                one_q_abs, mesh_xy, n_log, float(rcond), plan_room, None,
                prefer_local_batch=False, force_distributed=False,
                pad_mask=pad_mask_np)
            step_fn = _make_eigh_step(eig, program, get_phase, use_whole=False)

        overlap = bool(batch_q == 1 and eff_room_1q >= (chosen_bytes + slice_bytes))
        _disk_route = bool(c_is_disk_spill or use_disk_spill)
        _eff_spill_dir = _resolve_scratch_dir(disk_spill_dir, c_store)
        if c_is_host_spill:
            _kind_lbl = "QDiskSpill" if c_is_disk_spill else "QHostSpill"
            log.info(
                f"  [ISDF {batch_q}-q factor {'disk' if c_is_disk_spill else 'host'}] reusing pre-staged C_q {_kind_lbl} "
                f"({qm_bytes / 1e9:.2f} GB/rank, 0 B re-spill) across {nq} q-points "
                f"(batch_q={batch_q}, async_d2h={overlap}, return_q_host_spill={bool(return_q_host_spill)})"
            )
            C_q_store = c_store
            owns_c_host = bool(consume)
            B_store = (
                C_q_store if (owns_c_host and C_q_store.writable) else allocate_q_spill_output(
                    c_shape, c_dtype, face,
                    tier=("disk" if _disk_route else "host"),
                    source_hint=c_store,
                    scratch_dir=_eff_spill_dir, tag="bq",
                    as_q_store=True,
                )
            )
            del C_q, c_store, prepare, price, variants, prices
        else:
            _kind_lbl = "QDiskSpill" if _disk_route else "QHostSpill"
            log.info(
                f"  [ISDF {batch_q}-q factor spill] spilling C_q ({qm_bytes / 1e9:.2f} GB/rank) "
                f"to {_kind_lbl} across {nq} {batch_q}-q eigh solves (need {chosen_bytes / 1e9:.2f} GB "
                f"<= eff_room {eff_room_1q / 1e9:.2f} GB, async_d2h={overlap}, "
                f"return_q_host_spill={bool(return_q_host_spill)})"
            )
            C_q_face = ensure_sharding(c_store.raw, face)
            del C_q, c_store, prepare, price, variants, prices
            with timing.section("cplus.1q_spill"):
                C_q_store = wrap_q_store(
                    spill_to_q_disk(C_q_face, delete=True, scratch_dir=_eff_spill_dir, tag="cq_bq")
                    if _disk_route else spill_to_q_host(C_q_face, delete=True),
                    mesh_xy=mesh_xy,
                )
            del C_q_face
            owns_c_host = True
            B_store = C_q_store

        fig_list: list = []

        def _host_eigh_step(chunk_in, q_chunk, _pos_chunk, reload_chunk):
            with timing.section("cplus.1q_eigh"):
                b_chunk, fig_chunk = step_fn(chunk_in[0], _retry_fn=lambda: reload_chunk(0))
                b_chunk.block_until_ready()
            qn = len(q_chunk)
            if qn < int(b_chunk.shape[0]):
                fig_chunk = jax.tree.map(lambda a: a[:qn], fig_chunk)
            fig_list.append(fig_chunk)
            return b_chunk

        try:
            staged_q_sweep(
                range(nq),
                mesh_xy=mesh_xy,
                batch_q=batch_q,
                pad_mode="edge",
                inputs=(C_q_store,),
                consume_inputs=(frozenset({0}) if owns_c_host else frozenset()),
                outputs=(B_store,),
                step_fn=_host_eigh_step,
                overlap_d2h=overlap,
                progress_title=f"ISDF metric eigh C_q^+ ({batch_q}-q {'disk' if C_q_store.tier == 'disk' else 'host'}-staged)",
                timing_prefix="cplus.1q",
            )
            if return_q_host_spill:
                B = B_store.raw
            else:
                with timing.section("cplus.1q_restore"):
                    B = B_store.materialize_device(consume=True)
        except BaseException:
            B_store.release()
            if owns_c_host and C_q_store is not B_store:
                C_q_store.release()
            raise
        figures = _gather_figures(fig_list)
    elif use_1q:
        eig, program, get_phase = prepare(
            rounds, whole_plan=whole_plan, donate=(not whole_plan),
        )
        from common.q_sweep import slice_face_q, staged_q_sweep, update_face_q
        from distrib_la import ensure_sharding

        step_fn = _make_eigh_step(eig, program, get_phase, use_whole=whole_plan)
        fig_list = []
        b_box = [ensure_sharding(C_q, face)]
        del C_q, prepare, price, variants, prices

        def _dev_eigh_step(_chunk_in, q_chunk, _pos_chunk, _reload):
            q = q_chunk[0]
            c_q = slice_face_q(b_box[0], q, 1, mesh_xy)
            with timing.section("cplus.1q_eigh"):
                b_q, fig_q = step_fn(c_q, _retry_fn=(lambda _q=q: slice_face_q(b_box[0], _q, 1, mesh_xy)))
                b_q.block_until_ready()
            if hasattr(c_q, "delete") and not c_q.is_deleted():
                c_q.delete()
            b_box[0] = update_face_q(b_box[0], b_q, q, mesh_xy)
            b_box[0].block_until_ready()
            if hasattr(b_q, "delete") and not b_q.is_deleted():
                b_q.delete()
            fig_list.append(fig_q)
            return None

        staged_q_sweep(
            range(nq), mesh_xy=mesh_xy, batch_q=1, inputs=(), outputs=(),
            step_fn=_dev_eigh_step, progress_title="ISDF metric eigh C_q^+ (1-q)",
        )
        B = b_box[0]
        figures = _gather_figures(fig_list)
    elif whole_plan:
        eig, program, get_phase = prepare(rounds, whole_plan=whole_plan)
        B, figures = program.finish((C_q,), get_phase('whole')(C_q))
    else:
        eig, program, get_phase = prepare(rounds, whole_plan=whole_plan)
        # Compile the whole-mesh retry lazily only if the first attempt's check fails.
        B, figures = program.runner(get_phase('first'))(C_q)
    cplus.report(figures, rcond=rcond, n_log=n_log)
    if return_q_host_spill and not use_1q_host_spill:
        from common.collectives import spill_to_q_disk, spill_to_q_host
        with timing.section("cplus.1q_spill"):
            if use_disk_spill:
                B = spill_to_q_disk(B, delete=True, scratch_dir=disk_spill_dir, tag="bq")
            else:
                B = spill_to_q_host(B, delete=True)
    return B


def _charge_factor_workspace(eig, shape, dtype, *, first, rounds=None,
                             force_distributed: bool = False):
    """Native scratch of the existing first route or the checked whole-mesh backup."""
    from distrib_la import local_eigh_workspace, workspace_bytes_per_rank, ROUTE_BATCH_RESHARD, eigh_rounds
    if (eig.is_native and eig.capacity_refusal is None) or eig.backend == 'one_device':
        return workspace_bytes_per_rank(eig, 'eigh', (tuple(shape),), dtype)
    if not force_distributed:
        route = eig.stack_route(shape, dtype, traced=False)
        if route.route == ROUTE_BATCH_RESHARD and (first or eig.capacity_refusal is not None):
            share = (route.per_rank if rounds is None or not first else
                     eigh_rounds(shape[0], eig.mesh.size, rounds)[0][1])
            return local_eigh_workspace(eig.mesh, share, int(shape[-1]), dtype, batched=True)
    # A rank-2 query names one distributed solve, never a cached local-stack route.
    return workspace_bytes_per_rank(eig, 'eigh', (tuple(shape[-2:]),), dtype, checked=not first)


def _charge_factor_program(C_q, mesh_xy, n_log, rcond, room, rounds=None,
                           *, prefer_local_batch: bool = False,
                           force_distributed: bool = False,
                           donate: bool = False,
                           pad_mask=None):
    """The single factor equation, compiling each phase lazily once per room class."""
    from distrib_la import ROUTE_BATCH_RESHARD, checked_program, plan, room_class, RoomExhausted
    from isdf import cplus
    nq, n, _ = C_q.shape
    pad_mask_t = None
    if pad_mask is not None:
        pm_arr = np.asarray(pad_mask, dtype=bool)
        if pm_arr.ndim != 1 or int(pm_arr.shape[0]) != int(n):
            raise ValueError(
                f"_charge_factor_program: pad_mask has shape {pm_arr.shape}, expected ({n},)"
            )
        if bool(pm_arr.any()):
            pad_mask_t = tuple(bool(x) for x in pm_arr.tolist())
    n_log_phys = (
        int(n) - sum(pad_mask_t)
        if pad_mask_t is not None else int(n_log)
    )
    face, rep = NamedSharding(mesh_xy, P(None, 'x', 'y')), NamedSharding(mesh_xy, P())
    # Abstract operand so lazy compilation never retains a reference to concrete C_q.
    abstract_c = jax.ShapeDtypeStruct(C_q.shape, C_q.dtype, sharding=C_q.sharding)
    _fmt_layout = getattr(getattr(C_q, 'format', None), 'layout', None)
    if (_fmt_layout is not None
            and tuple(getattr(_fmt_layout, 'major_to_minor', ())) == tuple(range(len(C_q.shape)))
            and not getattr(_fmt_layout, 'tiling', ())):
        _fmt_layout = None
    key = (_mesh_key(mesh_xy), tuple(C_q.shape), str(C_q.dtype), str(_fmt_layout),
           C_q.sharding, int(n_log_phys), pad_mask_t, float(rcond), rounds,
           bool(prefer_local_batch), bool(force_distributed), bool(donate),
           room if isinstance(room, RoomExhausted) else None)

    def build():
        if prefer_local_batch:
            eig = plan("eigh", mesh_xy, backend="off", batched_route=ROUTE_BATCH_RESHARD, n=int(n))
        else:
            eig = plan("eigh", mesh_xy, n=int(n), budget_bytes=room)
        dist_route = (eig.batched_route
                      if (force_distributed and not eig.is_native
                          and eig.batched_route != ROUTE_BATCH_RESHARD)
                      else None)
        use_donate_first = bool(
            donate and getattr(eig, "supports_donated_first", False) and dist_route is not None
            and hasattr(eig, "make_donated_first_jit")
        )

        def _mask_and_pad_arr(C):
            if pad_mask_t is not None:
                pad_arr = jnp.asarray(pad_mask_t, dtype=bool)
                live = ~pad_arr
                return jnp.where(live[:, None] & live[None, :], C, 0), pad_arr
            if int(n_log_phys) < int(n):
                pad_arr = jnp.arange(int(n)) >= int(n_log_phys)
                live = ~pad_arr
                return jnp.where(live[:, None] & live[None, :], C, 0), pad_arr
            return C, None

        @partial(checked_program, mesh=mesh_xy, out_shardings=(face, rep), in_shardings=(face,))
        def _fn(C):
            C, pad_arr = _mask_and_pad_arr(C)
            if dist_route is not None:
                B, figures = cplus.factor(
                    C, rcond=rcond, rank_log=True, n_log=n_log_phys, pad_mask=pad_arr,
                    eigh=lambda c: eig.batched(c, cut=rcond, _rounds=rounds, _route=dist_route))
            else:
                B, figures = cplus.factor(
                    C, rcond=rcond, rank_log=True, n_log=n_log_phys, pad_mask=pad_arr,
                    eigh=lambda c: eig.batched(c, cut=rcond, _rounds=rounds))
            return B, figures

        _first_don_jit = None
        _report_first_don = None
        if use_donate_first:
            def _fn_don(C):
                C, pad_arr = _mask_and_pad_arr(C)
                B, figures = cplus.factor(
                    C, rcond=rcond, rank_log=True, n_log=n_log_phys, pad_mask=pad_arr,
                    eigh=lambda c: eig.batched(
                        c, cut=rcond, _rounds=rounds, _route=dist_route, donate=True,
                    ),
                )
                return B, figures

            _first_don_jit, _report_first_don = eig.make_donated_first_jit(
                _fn_don,
                in_shardings=(face,),
                out_shardings=(face, rep),
                donate_argnums=(0,),
                with_reporter=True,
            )

        compiled = {}
        pending = {}

        def _first_jit():
            if _first_don_jit is not None:
                return _first_don_jit
            return _fn

        def start_ahead(phase='first'):
            if phase in compiled or phase in pending:
                return pending.get(phase)
            from common.jax_compile_cache import compile_ahead
            import distrib_la
            target = _first_jit() if phase == 'first' else _fn
            if target is None or not hasattr(target, "lower"):
                return None
            with distrib_la.record_traced_contexts():
                fut = compile_ahead(target, abstract_c)
            pending[phase] = fut
            return fut

        def get_phase(phase):
            ex = compiled.get(phase)
            if ex is None:
                fut = pending.pop(phase, None)
                if fut is not None:
                    ex = fut.result()
                elif phase == 'first' and _first_don_jit is not None:
                    ex = _first_don_jit.lower(abstract_c).compile()
                else:
                    ex = _fn.compiled(abstract_c)[0] if phase == 'first' else _fn.lower(abstract_c).compile()
                compiled[phase] = ex
            return ex

        get_phase.start_ahead = start_ahead
        get_phase.donates_first = use_donate_first
        get_phase.report_first = _report_first_don
        return eig, _fn, get_phase

    return room_class(_charge_face_cache, key, int(room), build)


def precompile_charge_factor_ahead(
    *, mesh_xy, nq: int, n_pad: int, n_log: int,
    zeta_rcond: float = ZETA_RCOND_DEFAULT,
    return_q_host_spill: bool = False,
    room_bytes: int | None = None,
    stage_plan=None,
    dtype=jnp.complex128,
):
    """Overlap ``_charge_factor_program`` first-phase XLA compile with WFN loading / CCT.

    A single q may have a real C (:func:`_real_c_q`), known only once C exists: both programs.
    """
    if int(nq) == 1 and dtype == jnp.complex128 and not return_q_host_spill:
        precompile_charge_factor_ahead(
            mesh_xy=mesh_xy, nq=nq, n_pad=n_pad, n_log=n_log, zeta_rcond=zeta_rcond,
            return_q_host_spill=False, room_bytes=room_bytes, stage_plan=stage_plan, dtype=jnp.float64)
    from distrib_la import plan
    nq, n_pad, n_log, rcond = int(nq), int(n_pad), int(n_log), float(zeta_rcond)
    dtype = jnp.dtype(dtype)
    from common.stage_plan import resolve_room
    agreed_room, _ = resolve_room(
        "isdf zeta charge factor", mesh_xy=mesh_xy, stage_plan=stage_plan, room_bytes=room_bytes, shared=True,
    )
    eff_nq = _choose_host_spill_eigh_batch(nq, n_pad, dtype, mesh_xy, agreed_room) if (return_q_host_spill and nq > 1) else nq
    shape = (eff_nq, n_pad, n_pad)
    room, plan_room, prefer_local_batch = (
        _charge_factor_room_plan(mesh_xy, shape, dtype)
        if (room_bytes is None and stage_plan is None)
        else _charge_factor_room_plan(mesh_xy, shape, dtype, room_bytes=agreed_room)
    )
    stream_1q = False
    if eff_nq > 1 and not prefer_local_batch:
        eig0 = plan("eigh", mesh_xy, n=n_pad, budget_bytes=plan_room)
        stream_1q = _charge_factor_is_dist_face(eig0, shape, dtype, whole_plan=False)
    # Never speculatively open a ~3.6 GB distributed cuSOLVERMp context before WFN
    # load when the context reserve alone would wipe out the planning budget.
    if stream_1q and not prefer_local_batch and int(mesh_xy.size) > 1:
        from lxkit import memory
        if (not memory.run().get("distributed_context_open", False)
                and int(room) > 0
                and int(room) <= int(memory.contexts().at(int(mesh_xy.size)))):
            return None
    prog_shape = (1, n_pad, n_pad) if stream_1q else shape
    abstract_c = jax.ShapeDtypeStruct(
        prog_shape, dtype, sharding=NamedSharding(mesh_xy, P(None, 'x', 'y')))
    _, _, get_phase = _charge_factor_program(
        abstract_c, mesh_xy, n_log, rcond, plan_room, None,
        prefer_local_batch=prefer_local_batch, force_distributed=stream_1q,
        donate=stream_1q)
    return get_phase.start_ahead('first')


def solve_zeta_charge_dense(C, Z, *, charge_zeta_solve: str,
                            zeta_rcond: float, rank_log: bool = True):
    """THE producer's charge-ζ solve on ONE whole, unpadded (n_μ, n_μ) tile: ``(ζ, figures)``, the figures for ``isdf.cplus.report`` after the program; see docs/architecture/zeta_fit_mubatch.md."""
    mode = str(charge_zeta_solve).strip().lower()
    if mode == 'cholesky':
        raise ValueError("solve_zeta_charge_dense: charge_zeta_solve='cholesky' is retired (2026-09-25); the charge solve is 'rank_truncate' — refit this ζ.")
    if mode != 'rank_truncate':
        raise ValueError(
            f"solve_zeta_charge_dense: charge_zeta_solve={charge_zeta_solve!r} "
            f"is not a charge-channel solve.  Expected 'rank_truncate'.  The "
            f"transverse ridge family solves an INDEFINITE CCT and does not "
            f"belong on this entry point.")
    n_log = int(C.shape[-1])
    F, figures = _charge_factor_math(
        C[None, ...], n_log=n_log, rcond=float(zeta_rcond),
        rank_log=bool(rank_log))
    from isdf import cplus
    return cplus.apply(F[0], Z), figures


# =============================================================================
# Transverse factor stage (bispinor mu_L = 1, 2, 3): face inverse via distrib_la
# =============================================================================

_TRANSVERSE_LU_RIDGE = 1e-12
_TRANSVERSE_LU_BACKWARD_MAX = 1e-8
_KAPPA_STEPS = 5


def _transverse_lu_ridge(trace, n_log):
    """Preserve the shared C/Z Gram sign so (sQ+sδI)⁻¹(sZ)=(Q+δI)⁻¹Z."""
    return _TRANSVERSE_LU_RIDGE * jnp.sign(jnp.real(trace)) * jnp.abs(trace) / n_log


def _kappa_1_lower(C, solve, n_log):
    """Lower bound on kappa_1 = ||C||_1 ||C^-1||_1 via Hager-Higham (LAPACK xLACN2)."""
    n = C.shape[-1]
    live = jnp.arange(n) < n_log
    norm1 = jnp.max(jnp.sum(jnp.where(live[:, None] & live[None, :], jnp.abs(C), 0), axis=0))
    x = jnp.where(live, 1.0 / n_log, 0).astype(C.dtype)
    best = jnp.zeros((), jnp.float64)
    for _ in range(_KAPPA_STEPS):
        y = jnp.where(live, solve(x), 0)
        best = jnp.maximum(best, jnp.sum(jnp.abs(y)))
        sign = jnp.where(jnp.abs(y) > 0, y / jnp.where(jnp.abs(y) > 0, jnp.abs(y), 1), 1)
        z = jnp.where(live, solve(jnp.where(live, sign, 0).astype(C.dtype)), 0)
        x = jax.nn.one_hot(jnp.argmax(jnp.abs(z)), n, dtype=C.dtype)
    return (norm1 * best).astype(jnp.float64)


def _certify_transverse_factor(figures_q, *, where: str) -> None:
    """Gate per-q ``[eta, kappa]`` figures against the indefinite ceiling and backward error."""
    mode = rank_criterion.resolve_policy_mode(
        os.environ.get(rank_criterion.POLICY_MODE_ENV))
    if mode == "off":
        return
    figures = np.asarray(jax.device_get(figures_q), dtype=float).reshape(-1, 2)
    _refuse_kappa(figures[:, 1], where=where, estimator="||C||_1 ||C^-1||_1 (Hager-Higham)",
                  mode=mode)
    eta = figures[:, 0]
    worst = float(np.max(eta)) if eta.size else 0.0
    q_at = int(np.argmax(eta)) if eta.size else -1
    log.debug(f"  [{where}] residual: probe backward error "
              f"||Cx-b||/(||C||_F||x||+||b||) worst over q = {worst:.3e} at "
              f"q={q_at} (bound {_TRANSVERSE_LU_BACKWARD_MAX:.0e})",
              extra=record("isdf.transverse_lu_residual", where=where, worst=worst,
                           q=q_at, bound=_TRANSVERSE_LU_BACKWARD_MAX))
    if np.isfinite(worst) and worst <= _TRANSVERSE_LU_BACKWARD_MAX:
        return
    head = (f"{where}: probe backward error "
            f"{worst:.3e} at q={q_at} exceeds {_TRANSVERSE_LU_BACKWARD_MAX:.0e}; "
            f"the pivoted LU of the indefinite current Gram does not solve it.")
    msg = (f"GATE transverse_zeta_lu_residual: {head}  "
           f"Fix: reduce the transverse centroid count.  Override: "
           f"{rank_criterion.POLICY_MODE_ENV}=warn.")
    if mode == "refuse":
        raise rank_criterion.RankPolicyError(msg)
    log.warning(head, extra=log_message(
        "transverse_zeta_lu_residual",
        found=("probe backward error", f"{worst:.3e} at q={q_at}"),
        needs=f"at most {_TRANSVERSE_LU_BACKWARD_MAX:.0e}",
        fix="reduce the transverse centroid count"))


def _refuse_kappa(kap, *, where: str, estimator: str, mode: str) -> None:
    """The transverse ridge's kappa ceiling on a per-q LOWER bound ``kap``."""
    k_max = float(np.max(kap)) if kap.size else 0.0
    q_at = int(np.argmax(kap)) if kap.size else -1
    ceiling = rank_criterion.KAPPA_INDEFINITE_MAX
    log.debug(f"  [{where}] conditioning: kappa_lb = {estimator}, "
              f"worst over q = {k_max:.3e} at q={q_at} "
              f"(ridge sign(tr C)*{_TRANSVERSE_LU_RIDGE:.1e}*|tr C|/n; ceiling "
              f"{ceiling:.1e}).",
              extra=record("isdf.transverse_kappa_lb", where=where, estimator=estimator,
                           kappa_lb=k_max, q=q_at, ridge=_TRANSVERSE_LU_RIDGE,
                           ceiling=ceiling))
    if not (k_max > ceiling):
        return
    msg = (
        f"[rank-policy] {where}: kappa_lb = {k_max:.3e} at q={q_at} exceeds "
        f"the indefinite ceiling {ceiling:.1e}, and this is a LOWER bound so "
        f"the true condition number is at least that.\n"
        f"  fix   : reduce the transverse centroid count, which removes the "
        f"near-null current modes that set kappa.\n"
        f"  override: {rank_criterion.POLICY_MODE_ENV}=warn continues and "
        f"leaves a trace; =off disarms the gate.")
    if mode == "refuse":
        raise rank_criterion.RankPolicyError(msg)
    head, *detail = msg.splitlines()
    log.warning(head, extra=log_message(
        "transverse_zeta_kappa",
        found=("kappa_lb", f"{k_max:.3e} at q={q_at}"),
        needs=f"at most {ceiling:.1e}",
        lines=tuple(line.strip() for line in detail)))


@lru_cache(maxsize=16)
def _transverse_inverse_kernels(mesh_xy: Mesh, n: int, n_log: int):
    """Hoisted JIT kernels for :func:`_factor_c_q_transverse_inverse`."""
    face = NamedSharding(mesh_xy, P(None, 'x', 'y'))
    rep = NamedSharding(mesh_xy, P())
    masks = lambda: (lambda live: (live, live[:, None] & live[None, :]))(jnp.arange(n) < n_log)

    @partial(jax.jit, out_shardings=(face, face))
    def ridged(C):
        live, _ = masks()
        trace = jnp.sum(jnp.where(live, jnp.diagonal(C, axis1=-2, axis2=-1), 0), axis=-1)
        ridge = _transverse_lu_ridge(trace, n_log)
        C = C + ridge[:, None, None] * jnp.diag(live.astype(C.dtype))[None]
        return C, jnp.broadcast_to(jnp.eye(n, dtype=C.dtype), C.shape)

    from lxkit import device_copy
    copy_face = device_copy

    @partial(jax.jit, out_shardings=(face, rep))
    def figures(C, X):
        live, block = masks()
        X = jnp.where(block[None], X, 0)
        phase = jnp.arange(n, dtype=jnp.float64) * 0.6180339887498949
        x0 = jnp.where(live, jnp.exp(2j * jnp.pi * phase), 0).astype(C.dtype)
        Cl = jnp.where(block[None], C, 0)
        b = jnp.einsum('qmn,n->qm', Cl, x0)
        x = jnp.einsum('qmn,qn->qm', X, b)
        r = jnp.einsum('qmn,qn->qm', Cl, x) - b
        norm = lambda v: jnp.sqrt(jnp.sum(jnp.abs(v) ** 2, axis=tuple(range(1, v.ndim))))
        denom = norm(Cl) * norm(x) + norm(b)
        eta = norm(r) / jnp.maximum(denom, jnp.finfo(denom.dtype).tiny)
        kappa = jax.vmap(lambda c, inv: _kappa_1_lower(c, lambda v: inv @ v, n_log))(Cl, X)
        return X, jnp.stack([eta.astype(jnp.float64), kappa], axis=-1)

    return ridged, copy_face, figures


def _factor_c_q_transverse_inverse(
    C_q: jax.Array, mesh_xy: Mesh, n_rmu_logical: int,
    *, room_bytes: int | None = None, stage_plan=None,
):
    """Unified transverse factor: ridged C⁻¹ [nq, n, n] on the face via ``distrib_la`` auto LU."""
    import distrib_la
    from common.stage_plan import resolve_room
    _, n, _ = C_q.shape
    ridged, copy_face, figures = _transverse_inverse_kernels(mesh_xy, int(n), int(n_rmu_logical))
    C_reg, eye = ridged(C_q)
    budget_b, _ = resolve_room(
        "transverse zeta inverse", mesh_xy=mesh_xy, stage_plan=stage_plan, room_bytes=room_bytes, shared=True,
    )
    lu = distrib_la.plan("solve_lu", mesh_xy, backend="auto", n=int(n),
                         batched_route="auto",
                         budget_bytes=budget_b)
    if lu.is_native:
        solve = distrib_la.local_batch(
            lambda a, b: jax.vmap(distrib_la.solve_local)(a, b), mesh_xy, out_layout="face")
        inverse = solve(copy_face(C_reg), eye)
    else:
        inverse = lu.batched(copy_face(C_reg), eye)
    return figures(C_reg, inverse)


def _real_c_q(C_q, mesh_xy, *, consume: bool):
    """Re C where C is real to rounding, else C as it is.

    One q of real pair densities (real orbitals, or whole multiplets with time reversal, at
    Gamma): the eigenproblem and every product with its factor then cost a quarter to a half.
    The bound is rounding, not a tolerance: C⁺ amplifies what is dropped by up to 1/zeta_rcond.
    """
    if not isinstance(C_q, jax.Array) or not jnp.iscomplexobj(C_q):
        return C_q
    imag, size = _imag_and_size_program(mesh_xy)(C_q)
    if not float(imag) <= 16 * np.finfo(np.float64).eps * float(size):
        return C_q
    real = _real_part_program(mesh_xy)(C_q)
    if consume:
        jax.block_until_ready(real)
        C_q.delete()
    return real


@lru_cache(maxsize=8)
def _imag_and_size_program(mesh_xy):
    return jax.jit(lambda c: (jnp.max(jnp.abs(c.imag)), jnp.max(jnp.abs(c.real))),
                   out_shardings=NamedSharding(mesh_xy, P()))


@lru_cache(maxsize=8)
def _real_part_program(mesh_xy):
    return jax.jit(lambda c: c.real, out_shardings=NamedSharding(mesh_xy, P(None, 'x', 'y')))


def factor_c_q(
    C_q: jax.Array,
    mesh_xy: Mesh,
    vertex_mu_L: int = 0,
    n_rmu_logical: int | None = None,
    solver_kind: str = 'auto',
    zeta_rcond: float = ZETA_RCOND_DEFAULT,
    consume: bool = False,
    _force_1q_host_spill: bool = False,
    return_q_host_spill: bool = False,
    use_disk_spill: bool = False,
    disk_spill_dir: str | None = None,
    pad_mask=None,
    room_bytes: int | None = None,
    stage_plan=None,
    real_ok: bool = False,
) -> jax.Array:
    """Compute system-matrix L_q from CCT matrix; see docs/architecture/zeta_fit_mubatch.md.

    ``real_ok``: the caller takes a float64 charge factor where C is real (:func:`_real_c_q`).
    """
    nq, n_rmu, n_rmu2 = C_q.shape
    assert n_rmu == n_rmu2, f"C_q must be square, got {n_rmu} x {n_rmu2}"
    if n_rmu_logical is None:
        n_rmu_logical = n_rmu
    if n_rmu_logical > n_rmu:
        raise ValueError(
            f"n_rmu_logical={n_rmu_logical} exceeds input extent {n_rmu}")

    if int(vertex_mu_L) != 0:
        # Pad-block identity is needed only for transverse LU / inverse; pass
        # donate=bool(consume) so consume=False never deletes or mutates caller's C_q.
        C_q = _identity_pad_block_diagonal(
            C_q, n_rmu_logical=n_rmu_logical, mesh_xy=mesh_xy, donate=bool(consume),
            scratch_dir=disk_spill_dir)
        t_kind = _resolve_solver_kind(
            int(vertex_mu_L), solver_kind, n_rmu=n_rmu_logical)
        if t_kind not in ('lu', 'inverse'):
            raise ValueError(
                f"factor_c_q: unknown transverse solver_kind {t_kind!r}")
        # Unified face inverse (C⁻¹, None) via distrib_la solve_lu batched_route="auto".
        inverse, figures_q = _factor_c_q_transverse_inverse(
            C_q, mesh_xy, n_rmu_logical, room_bytes=room_bytes, stage_plan=stage_plan,
        )
        _certify_transverse_factor(figures_q, where="zeta transverse ridge (face inverse)")
        return inverse, None

    # Charge channel (vertex_mu_L == 0): _charge_factor_program immediately zeroes all
    # pad rows/cols (via pad_mask or >= n_rmu_logical) before eigh, so
    # _identity_pad_block_diagonal would be a dead full-matrix GPU / QDiskSpill RMW
    # pass and must be skipped.
    solver_kind = _resolve_solver_kind(0, solver_kind)
    if solver_kind != 'rank_truncate':
        raise ValueError(
            f"factor_c_q: unknown charge solver_kind {solver_kind!r}; the "
            f"charge channel runs 'rank_truncate'.")
    if real_ok:
        C_q = _real_c_q(C_q, mesh_xy, consume=consume)
    # The charge factor: the rank-truncated pseudo-inverse, its eigh on the face.
    return _factor_c_q_face(
        C_q, mesh_xy, n_rmu_logical, zeta_rcond=zeta_rcond, consume=consume,
        _force_1q_host_spill=_force_1q_host_spill,
        return_q_host_spill=return_q_host_spill,
        use_disk_spill=use_disk_spill,
        disk_spill_dir=disk_spill_dir,
        pad_mask=pad_mask,
        room_bytes=room_bytes,
        stage_plan=stage_plan)


def _lu_solve_local(LU, piv, Z):
    """``jax.scipy.linalg.lu_solve((LU, piv), Z, trans=0)``, by distrib_la.local_lu's span route."""
    from distrib_la import lu_solve_local
    return lu_solve_local(LU, piv, Z)


def _lu_apply_logical_solver(n_log: int):
    """Hoisted transverse back-solve restricted to the logical centroid extent."""
    n_log = int(n_log)

    def _lu_apply_logical(LU: jax.Array, piv: jax.Array, Z: jax.Array) -> jax.Array:
        return solve_at_logical(
            lambda LU_log, Z_log: _lu_solve_local(LU_log, piv, Z_log),
            n_log, (LU,), Z)

    return _lu_apply_logical


#: Solver kinds whose factor is a whole-tile ARRAY applied per q.
_WHOLE_TILE_KINDS = frozenset({'lu'})


def _whole_tile_solve_kind(solver_kind):
    """The whole-tile kind route G's back-solve will execute, or ``None``."""
    kind = str(solver_kind)
    return kind if kind in _WHOLE_TILE_KINDS else None


def zeta_factor_resident(L_q, lu_piv, mesh_xy, *, solver_kind):
    """Lay a whole-tile ζ factor out ONCE on its q owners, where the back-solve reads it (R4); see docs/architecture/zeta_fit_mubatch.md.

    Returns ``(L_q, lu_piv)``.  A whole-tile array factor ``(nq, μ, μ)`` at
    ``P(None,'x','y')`` moves to the batch layout ``(ceil(nq/P)·P, μ, μ)`` at
    ``P(('x','y'), None, None)`` — rank ``x·Py + y`` then holds its
    ``ceil(nq/P)`` q's as whole tiles for the whole G-tile loop — and a
    replicated pivot table ``(nq, μ_log)`` is sliced to the same rows.  Any
    other kind is returned untouched.
    """
    if _whole_tile_solve_kind(solver_kind) is None:
        return L_q, lu_piv
    if not linalg_is_batch_layout(L_q, mesh_xy):
        L_q = linalg_batch_layout(L_q, mesh_xy)
    if lu_piv is not None and not linalg_is_batch_layout(lu_piv, mesh_xy):
        lu_piv = linalg_batch_layout(lu_piv, mesh_xy)
    return L_q, lu_piv

