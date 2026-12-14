"""ρ(r) and ρ(G) from rotated orbitals with per-state occupations.

The SC map rebuilds scalar and current Hartree fields from the iteration
orbitals on raw IBZ rows. File k weights and typed symmetry projection
complete the density; full-BZ inputs remain available for numerical controls.

STRUCTURE: ONE SCAN OVER k TILES, ONE REDUCTION AFTER IT
--------------------------------------------------------
:func:`rho_from_wfns` is one ``shard_map`` around one ``lax.scan`` over
tiles of ``K`` k-points.  Every rank accumulates the density of ITS OWN
rotated bands over the whole scan, and a single ``psum`` over ``('x','y')``
after the scan makes it the crystal's density.  Per tile, three routes
produce "my rotated bands" (:func:`plan_density_scan` picks one):

``g_split`` (the default whenever U is given)::

    ψ[k]    (nb/P, s, G)   → all-to-all over the mesh → (nb, s, G/P)
    ψ̃[k]  = U[k][:, :n_rot]ᵀ ψ[k]     local GEMM, U_k gathered (small)
    ψ̃[k]  (n_rot, s, G/P) → all-to-all back       → (n_rot/P, s, G)

``band_2d`` (the fallback when one replicated U tile is not small against
the per-device budget: m on 'x', n on 'y', U never whole on a rank)::

    ψ_m^X  = all-gather ψ[k] over 'y';   partial ψ̃_n^Y = Σ_{m∈x} U ψ_m
    ψ̃     = reduce-scatter over 'x'     (nb/P, s, G)

``local`` (``U=None``): ψ[k]'s own bands, no communication at all.

then ``box → ifft → ρ_rank(r) += w_k f_spin Σ_{n∈rank} f_nk |ψ̃_nk(r)|²``.

WHY THIS SHAPE.  The previous scan moved, per k, an all-gather of
``ψ_k/p_x``, an all-reduce of ``ψ̃_k/p_y`` and an all-reduce of the whole
band-summed field into the replicated carry — three serial collectives
per k, 0.37 s/k on VI3 12x12 at P100 over OFI (``vh.rho`` 52.8 s for 144
k, ``runs/VI3/09_*/11_gnppm_sc_bispinor_ferroU6/gwjax.log``).  ``g_split``
moves ``2·ψ_k/P`` per k plus the U tile; the field reduction is paid once.

``U`` arrives at ``P(None, 'x', 'y')`` — m on 'x', n on 'y' — the NATIVE
layout of both eigenvector producers (``distrib_la``'s batched eigh and a
``jnp.linalg.eigh`` constrained to it); the whole ``(nk, nb, nb)`` is never
gathered.  ``g_split`` gathers ONE tile's ``(K, nb, nb)`` inside the scan,
admitted only while that tile is below the same budget share that lets the
SC eigh hold a whole tile on one device (:data:`BAND_TILE_BUDGET_FRACTION`);
past it ``band_2d`` keeps U distributed.

EIGENVECTORS ARE COLUMNS.  ``Z[k, m, n]`` is component m of eigenvector
n: ``A[k] @ Z[k] == Z[k] @ diag(W[k])``.  That is ScaLAPACK's convention,
``jnp.linalg.eigh``'s, and the one ``sc_iteration._rotate_to_dft_basis``
already assumes, so ψ̃_n = Σ_m Z[m,n] ψ_m.  The transpose of this is a
CONVENTION BUG THAT MOST TESTS CANNOT SEE: for a unitary Q, Qᵀ is also
unitary and also mixes only within the occupied block, so occupied-block
invariance, the electron count and the norm all survive it.  The gate
therefore pins the convention against an explicit host-side rotation
rather than relying on an invariance.

Every route leaves each rank with WHOLE bands of full G, so the FFT runs
on the whole mesh with no redundant copy and the reduction rule is the
same one line for all three.

**The rotation happens on the sphere, never in r.**  Rotating in real
space would need every band of a k in the FFT box at once — the per-k
full-band box, 1.9 GB at nb=640 bispinor, which is the wall
``common.mtxel_sweep`` exists to avoid.  The sphere is ~200× smaller and
the rotation is diagonal in G, so it costs a GEMM and no transform.

ONLY THE OCCUPIED ROTATED BANDS ARE TRANSFORMED (``g_split``)
------------------------------------------------------------
``occ`` is a per-state WEIGHT indexed by the rotated band.  The rotated
bands ``n >= n_act`` are dropped, where ``n_act`` is the smallest count
whose tail carries at most :data:`DENSITY_TAIL_ELECTRON_TOL` electrons,
``f_spin Σ_k w_k Σ_{n>=n_act} |f_nk|`` — the same bound, and the same
constant, as the SC window cut (``sc_iteration._density_window_occupations``).
Step and fixed occupations drop exactly zero; signed MP1 and FD weights
drop at most that bound, because each |ψ̃|² integrates to one.  The kept
count is padded to the mesh band divisor (``runtime.padding``), and that
padded count is the executable's only occupation-dependent shape: a metal
whose count moves between maps recompiles once per distinct padded count
it visits, never per map, and pad bands carry zero weight.

THE CHEAP CORRECTNESS GATE
--------------------------
A unitary that mixes only WITHIN the occupied manifold leaves ρ exactly
invariant — ρ is the trace of the projector onto that subspace, and a
rotation inside the subspace does not move the subspace.  So zeroing the
occupied↔unoccupied block of U must return ρ equal to the unrotated
density TO ROUND-OFF — measured 3.4e-16 relative (job 7888958), not
bit-identical: the rotation is a GEMM and reassociates the band sum, so
exact equality is not available and demanding it would be the same
mistake as demanding bit-identity across a resharding.

That single check tests the rotation indexing, the occupation lookup, the
k-weights, f_spin and the normalisation at once, needs no reference data,
and is what ``tests/multi_device/qsgw_density_gate.py`` checks.  It also states the physics: Δρ comes entirely from occ↔unocc
mixing, and is small exactly when that mixing is.
"""

from __future__ import annotations

from functools import lru_cache
from typing import NamedTuple

import numpy as np

import jax
from lxkit import ordered_psum, ordered_psum_scatter
import jax.numpy as jnp
from jax.experimental.layout import Layout, with_layout_constraint
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common import timing
from common.log import get_logger

log = get_logger(__name__)

from common.sphere_fft import SphereBoxPlan
from common.wfn_transforms import _cached_jit, _sharding_key
from runtime.padding import pad_axis, spec_divisor


__all__ = ["rho_from_wfns", "rho_from_wfns_local", "reduce_local_density",
           "rho_r_to_G", "band_rotation_spec",
           "distributed_eigh_bands", "symmetrise_density",
           "hartree_from_orbitals", "rotate_bands",
           "rotate_band_axis", "rotate_band_matrix",
           "DENSITY_TAIL_ELECTRON_TOL", "density_tail_electrons",
           "density_active_band_count", "sc_density_active_band_floor",
           "SC_DENSITY_ACTIVE_BAND_MARGIN", "SC_DENSITY_ACTIVE_BAND_FRACTION",
           "BAND_TILE_BUDGET_FRACTION",
           "DensityScanPlan", "plan_density_scan"]


def _band_spec() -> P:
    """ψ layout: (n_k, nb, nspinor, ngkmax), bands over the whole mesh.

    Imported from ``common.wfn_layout`` rather than re-spelled: a second
    literal of the same PartitionSpec is exactly the drift that
    ``runtime.padding.spec_divisor`` was introduced to remove on the band
    DIVISOR, and it would be worse here — a spec that disagreed would not
    raise, it would silently insert a reshard between the loader, the
    matrix-element sweep and this density build.
    """
    from common.wfn_layout import band_sphere_spec
    return band_sphere_spec()


def band_rotation_spec() -> P:
    """``Z`` layout: ``(n_k, nb, nb)`` with m on 'x' and n on 'y'.

    The eigenvector matrix, columns, sharded so no rank holds a full
    ``(nb, nb)``.  It is exactly ``batched_distributed_eigh``'s declared
    output layout, so the FFI path needs no reshard at all; ask
    ``_make_kshard_eigh(..., u_spec=...)`` for the same layout from the
    native path rather than resharding a replicated U after the fact.
    """
    return P(None, "x", "y")


# ---------------------------------------------------------------------------
# THE band-rotation primitive.  One operation, two uses.
# ---------------------------------------------------------------------------
#
# Every U consumer in the tree does the same thing: contract ONE index of
# ``U`` at :func:`band_rotation_spec` against ONE band axis of an operand.
#
#   (a) state rotation      psi~_n     = sum_m U[m,n] psi_m
#   (b) similarity transform A -> U A U^dagger  (and U^dagger A U)
#
# and (b) is (a) applied once per index.  :func:`rotate_band_axis` is (a);
# :func:`rotate_band_matrix` is (b) written as two calls to it.  Both are
# TRACED HELPERS, not jit boundaries -- the caller keeps its own jit and
# its own cache key, so the compiled graph is exactly the constraints and
# einsum written here, with nothing inserted between them.
#
# THE POINT IS WHERE U LIVES.  U stays at ``band_rotation_spec`` (m on
# 'x', n on 'y'); no rank ever holds a full (nb, nb).  The contracted
# index rides U's mesh axis and the free index lands on the OTHER one, so
# each application is one psum along one mesh axis.

def rotate_band_axis(X, U, *, mesh: Mesh, axis: int, to_qp: bool,
                     conj_u: bool = False):
    """Rotate ONE band axis of ``X`` through ``U``, U kept distributed.

    ``U[k, m, n] = <DFT_m | QP_n>`` -- eigenvectors are COLUMNS, the same
    convention as ``distrib_la``, ``jnp.linalg.eigh``,
    :func:`distributed_eigh_bands` and
    ``wavefunction_bundle.rotate_wavefunctions``.

    ``to_qp`` picks which index of U is contracted, i.e. which way the
    axis is carried:

    * ``True``  -- ``Y[..., n, ...] = sum_m U[k, m, n] X[..., m, ...]``.
      ``X``'s ``axis`` is a DFT band index and becomes a QP one.  The sum
      is over U's 'x' index, so the reduction is along 'x' and the free
      index lands on 'y'.
    * ``False`` -- ``Y[..., m, ...] = sum_n U[k, m, n] X[..., n, ...]``.
      ``X``'s ``axis`` is a QP band index and becomes a DFT one.  Mirror
      image: reduce along 'y', land on 'x'.

    ``conj_u`` uses ``conj(U)`` as the kernel.  A similarity transform
    needs it on EXACTLY ONE of its two applications -- the bra index
    carries the complex conjugate of the ket index's transformation.  Use
    :func:`rotate_band_matrix` rather than pairing the calls by hand.
    Of the two ways to pair them wrong, only one is loud: an unflipped
    ``conj_u`` breaks hermiticity (measured max|Y - Y^dagger| = 3.9 on a
    Hermitian operand at nk=8/nb=32, job 7889851), while the wrong
    ``to_qp`` -- ``U A U^dagger`` where ``U^dagger A U`` was meant -- is
    Hermitian, has the same trace and the same Frobenius norm, so no
    invariance check can see it.  The gate pins both against an explicit
    host rotation.

    SHARDING CONTRACT, and it is the whole reason this is one function:

    * ``U``  -> :func:`band_rotation_spec`, always.
    * ``X``  -> ``axis`` on the CONTRACTED mesh axis, every other axis
      replicated.  On an operand that arrives replicated this is a free
      slice; on one that arrives sharded elsewhere it is the reshard the
      contraction needs, emitted here instead of being inferred.
    * ``Y``  -> ``axis`` on the FREE mesh axis, every other axis
      replicated.

    Landing on U's own free axis rather than on the caller's final layout
    is deliberate and measured: constraining straight to a re-split layout
    forced XLA to finish the reduction before it could re-split, i.e. to
    all-reduce the FULL global result -- c128[16,640,2,11008], 3.36
    GiB/rank, 4.93 s at b600/P=64 (audit 2026-08-05, ``rotate_bands``).
    A caller that wants another layout constrains again afterwards; from
    the free axis that second step is local.

    ``axis`` must not be 0 -- axis 0 is k, the batch index U is indexed
    by.
    """
    axis = int(axis)
    nd = int(getattr(X, "ndim", np.ndim(X)))
    if axis <= 0 or axis >= nd:
        raise ValueError(
            f"rotate_band_axis: axis={axis} out of range for a {nd}-D "
            f"operand, and axis 0 is k (the batch index U is indexed by).")
    contract_ax, free_ax = ("x", "y") if to_qp else ("y", "x")
    in_spec = P(*[contract_ax if i == axis else None for i in range(nd)])
    out_spec = P(*[free_ax if i == axis else None for i in range(nd)])

    U = jax.lax.with_sharding_constraint(
        U, NamedSharding(mesh, band_rotation_spec()))
    X = jax.lax.with_sharding_constraint(X, NamedSharding(mesh, in_spec))

    # Subscripts: axis 0 is 'k'; the rotated axis takes U's contracted
    # letter on input and U's free letter on output.  'k', 'm', 'n' are
    # reserved for U, so the operand's other axes are lettered from 'a'.
    other = "abcdefghij"
    x_sub = ["k"] + [other[i] for i in range(1, nd)]
    j = x_sub[axis]
    u_sub = f"k{j}n" if to_qp else f"km{j}"
    o_sub = list(x_sub)
    o_sub[axis] = "n" if to_qp else "m"
    out = jnp.einsum(f"{u_sub},{''.join(x_sub)}->{''.join(o_sub)}",
                     jnp.conj(U) if conj_u else U, X, optimize=True)
    return jax.lax.with_sharding_constraint(out, NamedSharding(mesh, out_spec))


@lru_cache(maxsize=None)
def _rotate_band_face_kernel(mesh: Mesh, to_qp: bool, tile_bytes: int):
    from distrib_la import cuda_lhs_jit, panel_matmul
    face = NamedSharding(mesh, band_rotation_spec())

    @cuda_lhs_jit(mesh, out_shardings=face)
    def _run(A_f, U_f):
        if to_qp:
            mid = panel_matmul(A_f, U_f, mesh=mesh, panel_bytes=tile_bytes)
            return panel_matmul(U_f, mid, mesh=mesh, panel_bytes=tile_bytes, transa="C")
        mid = panel_matmul(A_f, U_f, mesh=mesh, panel_bytes=tile_bytes, transb="C")
        return panel_matmul(U_f, mid, mesh=mesh, panel_bytes=tile_bytes)

    return _run


def rotate_band_matrix(A, U, *, mesh: Mesh, to_qp: bool):
    """``A_QP = U^dagger A_DFT U`` (``to_qp``) or ``A_DFT = U A_QP U^dagger``.

    ``A`` is ``(n_k, nb, nb)`` with axis 1 the bra index and axis 2 the
    ket index; ``U`` is at :func:`band_rotation_spec` and stays there.

    On a square 2-D mesh whose axes divide ``nb``, uses 2-D SUMMA
    :func:`distrib_la.panel_matmul` so every input, intermediate and output
    stays 2-D tiled at ``P(None, 'x', 'y')`` (``O(1/P)`` memory per rank
    instead of ``O(1/sqrt(P))``).  Otherwise falls back to two
    :func:`rotate_band_axis` contractions (output ``P(None, free_ax, None)``).
    """
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    nd = int(getattr(A, "ndim", np.ndim(A)))
    if (nd == 3 and px == py and px > 1
            and int(A.shape[-2]) == int(A.shape[-1])
            and int(A.shape[-1]) % px == 0
            and int(U.shape[-2]) == int(A.shape[-1])
            and int(U.shape[-1]) == int(A.shape[-1])):
        from runtime.tiles import TILE_BYTES

        face = NamedSharding(mesh, band_rotation_spec())
        dtype = jnp.result_type(A.dtype, U.dtype)
        A_f = jax.lax.with_sharding_constraint(A.astype(dtype), face)
        U_f = jax.lax.with_sharding_constraint(U.astype(dtype), face)
        out = _rotate_band_face_kernel(mesh, bool(to_qp), int(TILE_BYTES))(A_f, U_f)
        return jax.lax.with_sharding_constraint(out, face)

    A = rotate_band_axis(A, U, mesh=mesh, axis=2,
                         to_qp=to_qp, conj_u=not to_qp)
    return rotate_band_axis(A, U, mesh=mesh, axis=1,
                            to_qp=to_qp, conj_u=to_qp)


def diagonal_rotated_band_matrix(A, U, *, mesh: Mesh, to_qp: bool):
    """Diagonal of a basis-rotated band matrix, without the dense result.

    ``A`` is ``(n_k, ..., nb, nb)``: any axes between k and the final two
    band axes are batches.  The convention is identical to
    :func:`rotate_band_matrix`, but after the canonical ket-first rotation
    the bra transform is contracted directly onto its diagonal.  Thus the
    only dense ``nb x nb`` temporary is the same sharded half-rotation the
    full transform requires; no completed rotated matrix is materialised.

    The result is ``(n_k, ..., nb)`` with its final band axis sharded on the
    rotation's free mesh axis.  Gathering that small diagonal, when needed,
    remains the caller's explicit cost.
    """
    nd = int(getattr(A, "ndim", np.ndim(A)))
    if nd < 3:
        raise ValueError(
            "diagonal_rotated_band_matrix requires (nk,...,nb,nb); "
            f"got {nd} dimensions")
    if int(A.shape[-2]) != int(A.shape[-1]):
        raise ValueError(
            "diagonal_rotated_band_matrix requires square trailing band "
            f"axes; got {tuple(A.shape[-2:])}")

    half = rotate_band_axis(
        A, U, mesh=mesh, axis=nd - 1,
        to_qp=to_qp, conj_u=not to_qp)
    # The half rotation is (..., bra, ket_out).  Partition its bra on the
    # contraction mesh axis while retaining the output band on the free one;
    # the einsum then needs only the corresponding one-axis psum.
    contract_ax, free_ax = ("x", "y") if to_qp else ("y", "x")
    half_spec = P(
        None, *([None] * (nd - 3)), contract_ax, free_ax)
    half = jax.lax.with_sharding_constraint(
        half, NamedSharding(mesh, half_spec))
    U = jax.lax.with_sharding_constraint(
        U, NamedSharding(mesh, band_rotation_spec()))

    if to_qp:
        # half[...,m,n] = sum_j A[...,m,j] U[j,n]
        # diag[n] = sum_m conj(U[m,n]) half[...,m,n]
        diagonal = jnp.einsum(
            "kmn,k...mn->k...n", jnp.conj(U), half, optimize=True)
    else:
        # half[...,n,m] = sum_p A[...,n,p] conj(U[m,p])
        # diag[m] = sum_n U[m,n] half[...,n,m]
        diagonal = jnp.einsum(
            "kmn,k...nm->k...m", U, half, optimize=True)
    out_spec = P(None, *([None] * (nd - 3)), free_ax)
    return jax.lax.with_sharding_constraint(
        diagonal, NamedSharding(mesh, out_spec))


def symmetrise_density(rho_r, sym_perm):
    """ρ_sym[r] = (1/n_sym) Σ_s ρ[sym_perm[s, r]] — the star average.

    ``sym_perm`` is ``symmetry_maps.fft_grid_pullback_perm``'s table,
    ``sym_perm[s, r_new] = r_old`` with ``r_{r_new} ≡ S_s·r_{r_old} + τ_s``
    on the FFT grid, so the fractional translations are already handled and
    this is a pure gather.

    IDEMPOTENT IFF THE TABLE IS A GROUP.  The star average is a projector
    onto the symmetric subspace only when the permutations are closed
    under composition, which ``fft_grid_pullback_perm`` emits and an
    ad-hoc table need not.  Not checked here: closure costs
    ``O(n_sym² · N_r)`` and the producer already guarantees it.

    WHY IT IS NOT OPTIONAL ON A REDUCED k-SET.  A k-weighted sum over the
    IBZ produces the density of the IBZ representatives, not of the
    crystal: the star members each contribute their own rotated copy and
    only their average is the true ρ.  The failure is quiet — an
    unsymmetrised IBZ ρ still integrates to the exact electron count,
    because the star average is a permutation average and preserves
    ``Σ_r`` — so the one check that guards everything else in this module
    is blind to it.  That is why :func:`rho_from_wfns` REFUSES a
    non-uniformly-weighted k-set unless it is given this table, rather
    than documenting the requirement and hoping.
    """
    rho = jnp.asarray(rho_r, dtype=jnp.float64)
    grid = rho.shape
    perm = jnp.asarray(sym_perm, dtype=jnp.int32)
    flat = rho.reshape(-1)
    n_sym = int(perm.shape[0])
    if n_sym == 0:
        return jnp.full(grid, jnp.nan, dtype=jnp.float64)

    # Accumulate via lax.scan so peak memory stays O(N_r) instead of O(n_sym * N_r).
    def _accum(acc, p_s):
        return acc + flat[p_s], None

    total, _ = jax.lax.scan(
        _accum, jnp.zeros_like(flat), perm, unroll=1)
    return (total / float(n_sym)).reshape(grid)


#: Electrons per cell the density may leave out of a band cut.  ONE budget
#: for both cuts the SC density makes: the QP window (bands at or above b3,
#: ``sc_iteration._density_window_occupations`` refuses beyond it) and the
#: occupied cut inside the window (:func:`density_active_band_count`).  The
#: bound it is compared with is exact — each |ψ|² integrates to one and the
#: star average is an average — so this is the whole numerical budget of a
#: cut: fixed/step occupations give exactly 0, and the bcc Fe FD decks ~1e-16
#: (E_25 - mu = 10.2 eV at kBT = 0.02 Ry, ``runs/Fe/19_*/qe/WFN.h5``).
DENSITY_TAIL_ELECTRON_TOL = 1.0e-12


def density_tail_electrons(occ, kweights, spin_degeneracy: float) -> np.ndarray:
    """``D[n] = f_spin Σ_k w_k Σ_{m>=n} |f_mk|`` for ``n = 0 .. nb``.

    The electrons per cell that a band cut at ``n`` leaves out, bounded by
    the absolute occupation because signed MP1 weights must not cancel in
    the bound.  ``D[nb] == 0``.  A device table is reduced over k where it
    lives and only the ``(nb,)`` per-band sum crosses to the host, through
    ``common.collectives.gather_to_host`` (any sharding, every process).
    """
    w = np.asarray(kweights, dtype=np.float64)
    if isinstance(occ, jax.Array):
        from common.collectives import gather_to_host
        per_band = np.asarray(gather_to_host(jnp.einsum(
            "k,kn->n", jnp.asarray(w), jnp.abs(occ.astype(jnp.float64)))),
            dtype=np.float64)
    else:
        a = np.abs(np.asarray(occ, dtype=np.float64))
        per_band = (a * w[:, None]).sum(axis=0)
    # Suffix sums from the top band down: the small tail values are added
    # first, so D near the cut is not rounded against the occupied mass.
    tail = np.cumsum(per_band[::-1])[::-1]
    return float(spin_degeneracy) * np.concatenate([tail, [0.0]])


def density_active_band_count(occ, kweights, spin_degeneracy: float) -> int:
    """Smallest band count whose tail carries <= the density budget.

    The rotated bands at and above it contribute at most
    :data:`DENSITY_TAIL_ELECTRON_TOL` electrons to ρ and to every current
    component (``|J| <= ρ`` state by state), so :func:`rho_from_wfns` does
    not rotate or transform them.
    """
    tail = density_tail_electrons(occ, kweights, spin_degeneracy)
    if not np.all(np.isfinite(tail)):
        raise ValueError("density occupations must be finite")
    return int(np.argmax(tail <= DENSITY_TAIL_ELECTRON_TOL))


#: Grow-only SC hold margin for :func:`sc_density_active_band_floor`.  Adds
#: ``max(SC_DENSITY_ACTIVE_BAND_MARGIN, ceil(SC_DENSITY_ACTIVE_BAND_FRACTION * live))``
#: extra bands on map 0 (or on a rare growth past the held floor) so minor
#: map-to-map QP occupation shifts near ``mu`` never change the compiled
#: density-scan static shape.  Extra bands carry exact occupations
#: (``<= DENSITY_TAIL_ELECTRON_TOL``), leaving ``rho(r)`` physically exact.
SC_DENSITY_ACTIVE_BAND_MARGIN = 4
SC_DENSITY_ACTIVE_BAND_FRACTION = 0.10


def sc_density_active_band_floor(
    occ, kweights, spin_degeneracy: float, *,
    nb_max: int, previous_floor: int = 0,
) -> int:
    """Grow-only SC floor for :func:`rho_from_wfns`'s ``min_active_bands``."""
    live = density_active_band_count(occ, kweights, spin_degeneracy)
    prev = int(previous_floor)
    cap = int(nb_max)
    if live <= prev:
        return min(cap, prev)
    margin = max(
        SC_DENSITY_ACTIVE_BAND_MARGIN,
        int(np.ceil(live * SC_DENSITY_ACTIVE_BAND_FRACTION)),
    )
    return min(cap, live + margin)


# The largest share of the per-device memory budget one (nb, nb) band tile
# may take and still be held WHOLE on one device.  Two consumers ask the
# same question and must agree: the SC eigh (``sc_iteration._resolve_sc_eigh``
# keeps its native per-device eighs below it) and the density scan (its
# ``g_split`` route gathers one U tile per scan step below it, and keeps U
# distributed on ``band_2d`` above it).
#
# The native eigh path is a k-sharded BATCH: each device runs whole per-k
# eighs, so it materialises the input tile, the eigenvector tile and
# LAPACK's workspace — call it three tiles — on ONE device, on top of ψ,
# the FFT boxes and the ω-cube.  Capping ONE tile at 1% of the budget
# therefore caps the eigh's single-device footprint near 3%.
#
# Derived from bytes and the budget rather than from a band count, so it
# tracks the device it runs on (the switch per card is in
# docs/architecture/memory-model.md#routes): robustness at 1e4+ bands over
# speed at 1e3, where the native batch solves ndev matrices at once and wins
# by roughly ndev.  Both consumers decide through
# ``lxkit.memory.admit``, which prints and records the route.
BAND_TILE_BUDGET_FRACTION = 0.01


class DensityScanPlan(NamedTuple):
    """Static shape plan of one :func:`rho_from_wfns` executable.

    route
        ``"g_split"`` (U given, U tile small), ``"band_2d"`` (U given, U
        tile large: U stays distributed) or ``"local"`` (``U=None``).
    n_rot
        Rotated bands transformed per k: the occupied count padded to the
        mesh band divisor on ``g_split``, the whole band carrier otherwise.
    k_tile
        k-points per scan step; divides ``n_k``.
    g_carrier
        G extent the ``g_split`` all-to-all splits over the mesh; the
        loader's ``ngkmax`` on the other routes.
    band_chunk
        This rank's bands per box → ifft → contraction step
        (:func:`density_band_chunk`): all of them when their boxes fit the
        fixed tile, else the fewest equal chunks that do.
    """
    route: str
    n_rot: int
    k_tile: int
    g_carrier: int
    band_chunk: int


#: Complex FFT boxes one band holds per spinor component in a density step:
#: the gathered box, ψ(r), and the contraction's product.
DENSITY_BOX_COPIES = 3


def _resolve_agreed_room_bytes(room_bytes: float | int | None = None) -> int | None:
    """Return non-negative process-agreed live device room in bytes, or ``None``."""
    if room_bytes is not None:
        if float(room_bytes) < 0.0:
            return None
        return max(0, int(room_bytes))
    from lxkit import memory
    try:
        val = int(memory.room(bucketed=False))
    except (KeyError, RuntimeError):
        return None
    except Exception:
        return None
    return max(0, int(val))


def density_band_chunk(*, n_loc: int, k_tile: int, ns: int,
                       n_grid: int,
                       room_bytes: float | int | None = None) -> int:
    """Bands per density step, bounded by ``min(TILE_BYTES, 0.25 * agreed_room)``.

    Unchunked, a step holds ``2·K·n_loc·ns·N_r·16`` bytes of boxes: 54 GB
    per rank at 208 local bands of a 128×128×250 spinor grid, which was the
    whole Σ Hartree peak of a 148-atom one-node run.  Bands are
    independent, so the fewest equal chunks whose boxes fit the budget-capped
    tile run one after another (down to 1 band/chunk under tight budgets);
    one chunk, this rank's ``n_loc``, when they fit.  Uses process-agreed
    ``lxkit.memory.room(bucketed=False)`` when available so every rank
    computes the same chunk.
    """
    from runtime.tiles import TILE_BYTES
    n_loc = max(int(n_loc), 1)
    agreed_room = _resolve_agreed_room_bytes(room_bytes)
    cap_bytes = int(TILE_BYTES)
    if agreed_room is not None:
        cap_bytes = min(cap_bytes, max(1, int(0.25 * agreed_room)))
    box = (DENSITY_BOX_COPIES * float(k_tile) * float(ns) * float(n_grid)
           * 16.0)
    fit = max(1, min(n_loc, int(cap_bytes // max(box, 1.0))))
    n_chunks = -(-n_loc // fit)
    return -(-n_loc // n_chunks)


def plan_density_scan(*, mesh: Mesh, n_k: int, nb_carrier: int,
                      n_active: int, ns: int, ngkmax: int, n_grid: int,
                      have_U: bool, budget_bytes,
                      room_bytes: float | int | None = None) -> DensityScanPlan:
    """Choose the density-scan route and its static shapes.

    ONE SIZE COMPARISON picks the rotation: the ``g_split`` route gathers a
    ``(nb, nb)`` U tile on every rank, so it is taken exactly when that tile
    is within :data:`BAND_TILE_BUDGET_FRACTION` of the per-device budget
    (the SC eigh's own threshold); above it ``band_2d`` keeps U at ``P(None,'x','y')`` and pays the
    ψ_k/p_x gather instead.  An unknown budget (``None`` or ``<= 0``)
    takes ``g_split``.

    THE k TILE IS BOUNDED BY THE SPHERE THE RANK ALREADY HOLDS.  One k of a
    ``g_split`` step costs two complex FFT boxes of this rank's rotated
    bands (the gathered box and ψ(r); measured 0.82 GiB per extra k at
    VI3 12x12 P16, exactly two 0.44 GiB boxes) plus its sphere and U tile.
    ``K`` is the largest divisor of ``n_k`` whose step fits in the resident
    ψ(G) sphere of this rank, so the scan's transient is at most one more
    copy of what the stage already holds and scales as 1/P like it.  The
    measured gain is per-step overhead amortised (VI3 P16 four-current
    2.67 s at K=1, 2.24 s at K=2, 2.24 s at K=4, slower again at K=8),
    so ``K`` is a bounded regime, never the largest tile the device budget
    would admit.  ``K = 1`` whenever one step already exceeds that sphere,
    and always for a single k-point.
    """
    from common.wfn_layout import band_sphere_spec
    from runtime.padding import bounded_partition_tile, padded_axis

    n_k, nb_carrier = int(n_k), int(nb_carrier)
    n_ranks = int(mesh.devices.size)
    nb_rank = nb_carrier // n_ranks
    agreed_room = _resolve_agreed_room_bytes(room_bytes)
    room_arg = -1 if agreed_room is None else agreed_room
    whole_rank = density_band_chunk(n_loc=nb_rank, k_tile=1, ns=ns,
                                    n_grid=n_grid, room_bytes=room_arg)
    if not have_U:
        return DensityScanPlan("local", nb_carrier, 1, int(ngkmax),
                               whole_rank)
    c128 = 16.0
    from lxkit import memory
    budget = float(budget_bytes or 0.0)
    if memory.admit(f"SC density scan U tile {nb_carrier}^2", (
            ("g_split", memory.priced(float(nb_carrier) ** 2 * c128, "U tile", term="operands"),
             BAND_TILE_BUDGET_FRACTION * budget if budget > 0 else float("inf")),
            ("band_2d", memory.Price())), budget) == "band_2d":
        return DensityScanPlan("band_2d", nb_carrier, 1, int(ngkmax),
                               whole_rank)
    n_rot = padded_axis(
        max(int(n_active), 1), mesh, name="density occupied rotated bands",
        spec=band_sphere_spec(), axis=1).carrier
    g_carrier = padded_axis(
        int(ngkmax), mesh, name="density G all-to-all",
        spec=P(None, None, None, ("x", "y")), axis=3).carrier
    n_loc = n_rot // n_ranks
    sphere = n_k * nb_rank * int(ns) * int(ngkmax) * c128
    step = (2.0 * n_loc * int(ns) * int(n_grid) * c128
            + (nb_rank + 2 * n_loc) * int(ns) * g_carrier * c128
            + float(nb_carrier) ** 2 * c128)
    k_budget = sphere
    if agreed_room is not None:
        k_budget = min(k_budget, 0.25 * float(agreed_room))
    k_cap = max(1, int(k_budget // max(step, 1.0)))
    k_tile = max(1, bounded_partition_tile(n_k, k_cap, 1))
    return DensityScanPlan("g_split", n_rot, k_tile, g_carrier,
                           density_band_chunk(n_loc=n_loc, k_tile=k_tile,
                                              ns=ns, n_grid=n_grid,
                                              room_bytes=room_arg))


def _density_components_from_psi_r(
    psi_r: jnp.ndarray,
    band_occupations: jnp.ndarray | None = None,
    *,
    include_dirac_current: bool = False,
    charge_nspinor: int | None = None,
    return_spin_density_matrix: bool = False,
) -> jnp.ndarray:
    """Contract real-space spinors ``(nb, ns, nx, ny, nz)`` into charge/current/spin density.

    Matches ``psp.get_DFT_mtxels.density_components_from_psi_r`` without
    pulling the pseudopotential/UPF ``xsdata`` import graph into live GW.
    """
    psi = jnp.asarray(psi_r)
    if psi.ndim != 5:
        raise ValueError(
            "density_components_from_psi_r requires "
            f"(nb,nspinor,nx,ny,nz); got shape={psi.shape}")
    ns = int(psi.shape[1])
    charge_ns = ns if charge_nspinor is None else int(charge_nspinor)
    if not 0 < charge_ns <= ns:
        raise ValueError(
            "charge_nspinor must select a nonempty leading spinor block; "
            f"got {charge_nspinor} for nspinor={ns}")
    if return_spin_density_matrix and include_dirac_current:
        raise ValueError(
            "return_spin_density_matrix and include_dirac_current are "
            "mutually exclusive density representations")
    if include_dirac_current and ns != 4:
        raise ValueError(
            "Dirac current requires four-component kinetic-balance "
            f"bispinors; got nspinor={ns}")
    if return_spin_density_matrix and ns not in (2, 4):
        raise ValueError(
            "spin-density matrix requires exactly two-component Pauli or "
            f"four-component bispinor spinors; got nspinor={ns}")
    if return_spin_density_matrix and charge_nspinor is not None:
        raise ValueError(
            "charge_nspinor does not apply when returning the complete "
            "two-component spin-density matrix")

    occ_band = None
    if band_occupations is not None:
        occ_band = jnp.asarray(band_occupations, dtype=jnp.float64)
        if occ_band.ndim != 1 or int(occ_band.shape[0]) != int(psi.shape[0]):
            raise ValueError(
                "band_occupations must have one entry per real-space "
                f"orbital; got {occ_band.shape}, expected ({int(psi.shape[0])},)")

    if return_spin_density_matrix:
        occ_grid = None if occ_band is None else occ_band[:, None, None, None]

        def weighted_sum(terms):
            return jnp.sum(terms if occ_grid is None else occ_grid * terms, axis=0)

        upper = {}
        for a in range(ns):
            upper[a, a] = weighted_sum(jnp.real(jnp.conj(psi[:, a]) * psi[:, a]))
            for b in range(a + 1, ns):
                upper[a, b] = weighted_sum(psi[:, a] * jnp.conj(psi[:, b]))
        return jnp.stack([
            jnp.stack([upper[a, b] if a <= b else jnp.conj(upper[b, a])
                       for b in range(ns)])
            for a in range(ns)])

    occ = None if occ_band is None else occ_band[:, None, None, None, None]
    psi_charge = psi[:, :charge_ns]
    charge_terms = jnp.real(jnp.conj(psi_charge) * psi_charge)
    rho = jnp.sum(charge_terms if occ is None else occ * charge_terms, axis=(0, 1))
    if not include_dirac_current:
        return rho

    from common.gamma_matrices import gamma_apply, gamma_perm_phase

    psi_dag = jnp.conj(psi)
    currents = []
    for mu in (1, 2, 3):
        perm, phase = gamma_perm_phase(mu)
        terms = jnp.real(psi_dag * gamma_apply(psi, perm, phase, axis=1))
        currents.append(jnp.sum(terms if occ is None else occ * terms, axis=(0, 1)))
    return jnp.stack((rho, *currents))


def _density_scan_body(mesh: Mesh, plan: DensityScanPlan, *, n_k: int,
                       nb_carrier: int, ns: int, ngkmax: int, grid, scale,
                       f_spin, include_current, charge_ns,
                       return_spin_matrix, per_k=False, sphere_tx=None,
                       local_only: bool = False):
    """The per-rank body: scan k tiles, accumulate MY bands, psum once.

    ``per_k`` (``local`` route only, where a tile is one k) emits each k's
    field as a scan output instead of adding it to the carry; the one psum
    then reduces the stacked ``(n_k, ...)`` fields.

    Local operands: ψ ``(n_k, nb/P, ns, ngkmax)``; U ``(n_k, nb/p_x,
    nb/p_y)`` (rotated routes); occ ``(n_k, nb)``, w ``(n_k,)`` and the box
    index ``(n_k, nx, ny, nz)`` replicated.  Returns the replicated field.

    Band ownership after each route (``r`` = linear rank over ('x','y'),
    the band_sphere_spec block order):

    * ``local``   : ψ's own block, bands ``r·nb/P + [0, nb/P)``.
    * ``g_split`` : rotated bands ``r·n_rot/P + [0, n_rot/P)``.
    * ``band_2d`` : rotated bands ``y·nb/p_y + x·nb/P + [0, nb/P)`` — the
      reduce-scatter over 'x' splits the 'y' block U's columns put there.
    """
    density_components_from_psi_r = _density_components_from_psi_r

    band_axes = ("x", "y")
    p_y = int(mesh.shape["y"])
    n_ranks = int(mesh.shape["x"]) * p_y
    K = int(plan.k_tile)
    n_tiles = n_k // K
    nb_rank = nb_carrier // n_ranks
    n_loc = plan.n_rot // n_ranks if plan.route == "g_split" else nb_rank
    field_shape = ((ns, ns, *grid) if return_spin_matrix else
                   ((4, *grid) if include_current else tuple(grid)))
    field_dtype = jnp.complex128 if return_spin_matrix else jnp.float64
    sphere_plan = sphere_tx if sphere_tx is not None else SphereBoxPlan.full(grid)
    use_compact = not sphere_plan.is_full

    def my_bands(psi_t, U_t):
        """This rank's rotated bands of one k tile, and the first index."""
        if plan.route == "local":
            return psi_t, jax.lax.axis_index(band_axes) * nb_rank
        if plan.route == "band_2d":
            # m on 'x': gather ψ's 'y' blocks, whose band order is x-major.
            psi_m = jax.lax.all_gather(psi_t, "y", axis=1, tiled=True)
            part = jnp.einsum("kmn,kmsg->knsg", U_t, psi_m, optimize=True)
            phi = ordered_psum_scatter(part, "x", scatter_dimension=1,
                                       tiled=True)
            n0 = (jax.lax.axis_index("y") * (nb_carrier // p_y)
                  + jax.lax.axis_index("x") * nb_rank)
            return phi, n0
        # g_split: bands whole, G split — rotate locally — bands split back.
        # PIN THE TILE ROW-MAJOR.  The all-to-all wants its split axis (G)
        # major; left free, layout assignment satisfies that on the scan's
        # LOOP OPERAND and hoists a G-major copy of the whole resident ψ
        # out of the loop (+ψ/P per rank: 4.98 GiB of an 11.61 GiB
        # executable at VI3 12x12 P16).  Pinned, the transpose is one k
        # tile wide and the executable is 6.63 GiB
        # (``runs/runtime/density_scan_20260923``, legs b02/b05).
        a = with_layout_constraint(psi_t, Layout(major_to_minor=(0, 1, 2, 3)))
        a = jnp.pad(a, ((0, 0), (0, 0), (0, 0), (0, plan.g_carrier - ngkmax)))
        a = jax.lax.all_to_all(a, band_axes, split_axis=3, concat_axis=1,
                               tiled=True)
        u = jax.lax.all_gather(U_t, "x", axis=1, tiled=True)
        u = jax.lax.all_gather(u, "y", axis=2, tiled=True)[:, :, :plan.n_rot]
        b = jnp.einsum("kmn,kmsg->knsg", u, a, optimize=True)
        b = jax.lax.all_to_all(b, band_axes, split_axis=1, concat_axis=3,
                               tiled=True)
        return b[..., :ngkmax], jax.lax.axis_index(band_axes) * n_loc

    def body(psi_l, U_l, occ, w, bidx):
        bidx_use = sphere_plan.compact_box_index(bidx) if use_compact else bidx

        def tiles(a):
            return None if a is None else a.reshape(n_tiles, K, *a.shape[1:])

        def bands_density(phi_c, f_c, bidx_t):
            """One band chunk's field: compact G-bbox → pruned ifft → weighted contraction."""
            n_c = int(phi_c.shape[1])
            psi_r = sphere_plan.to_rbox(
                phi_c, bidx_t, norm="ortho", mesh=mesh,
                compact_index=use_compact,
            ) * scale
            return density_components_from_psi_r(
                psi_r.reshape(K * n_c, ns, *grid), f_c.reshape(K * n_c),
                include_dirac_current=include_current,
                charge_nspinor=(None if return_spin_matrix else charge_ns),
                return_spin_density_matrix=return_spin_matrix)

        def step(acc, xs):
            psi_t, U_t, occ_t, w_t, bidx_t = xs
            phi, n0 = my_bands(psi_t, U_t)
            f = jax.lax.dynamic_slice_in_dim(occ_t, n0, n_loc, axis=1)
            f = f * (f_spin * w_t)[:, None]
            c = int(plan.band_chunk)
            if c >= n_loc:
                dens = bands_density(phi, f, bidx_t)
            else:
                # Band chunks, one after another: the boxes are (K, c, ns,
                # grid), never this rank's whole band set.  Pad bands carry
                # f = 0 and ψ = 0, so they add exact zeros.
                n = -(-n_loc // c)
                pad = n * c - n_loc
                if pad:
                    phi = jnp.pad(phi, ((0, 0), (0, pad), (0, 0), (0, 0)))
                    f = jnp.pad(f, ((0, 0), (0, pad)))

                def chunk(j, a):
                    lo = j * c
                    return a + bands_density(
                        jax.lax.dynamic_slice_in_dim(phi, lo, c, axis=1),
                        jax.lax.dynamic_slice_in_dim(f, lo, c, axis=1),
                        bidx_t).astype(field_dtype)

                dens = jax.lax.fori_loop(
                    0, n, chunk, jnp.zeros(field_shape, dtype=field_dtype))
            if per_k:
                return acc, dens.astype(field_dtype)
            return acc + dens, None

        acc0 = jnp.zeros(() if per_k else field_shape, dtype=field_dtype)
        acc, per_k_fields = jax.lax.scan(
            step, acc0, (tiles(psi_l), tiles(U_l), tiles(occ), tiles(w),
                         tiles(bidx_use)), unroll=1)
        # THE ONE REDUCTION.  Every rank holds the density of its own bands
        # summed over every k (or, per_k, stacked by k); nothing crossed the
        # mesh for the field before this line.
        # When ``local_only=True`` (used by multi-subchunk sweeps that defer the
        # single ordered_psum to the end of a k-chunk), keep each device's
        # partial sum on a leading device axis ``P(('x','y'))`` with zero collectives.
        out = per_k_fields if per_k else acc
        if local_only:
            return out[None]
        # Rank-order sum (lxkit.ordered_psum): the library all-reduce's order follows
        # the GCD placement (det lane 2026-10-16: the exact Hartree's rho, Fe V2).
        return jax.tree_util.tree_map(lambda v: ordered_psum(v, band_axes), out)

    return body


def reduce_local_density(partial_field, *, mesh: Mesh):
    """Reduce a ``local_only`` per-device partial density ``(n_dev, ...)`` via one ``ordered_psum``."""
    from jax import shard_map

    arr = jnp.asarray(partial_field)
    band_axes = ("x", "y")
    rep = P()
    by_dev = P(band_axes)
    rho_sharding = NamedSharding(mesh, rep)

    def build():
        per_rank = shard_map(
            lambda v: ordered_psum(v[0], band_axes),
            mesh=mesh, in_specs=by_dev, out_specs=rep, check_vma=False,
        )

        @jax.jit
        def _reduce(v_):
            return jax.lax.with_sharding_constraint(per_rank(v_), rho_sharding)

        return _reduce

    fn = _cached_jit(
        "rho_reduce_local",
        (arr.shape, str(arr.dtype), mesh, _sharding_key(arr)[1]),
        build,
    )
    return fn(arr)


def _rho_from_wfns_impl(psi_G, occ, kweights, *, mesh: Mesh, box_index,
                        fft_grid, cell_volume: float, spin_degeneracy: float,
                        U=None, sym_perm=None, sym=None, include_dirac_current: bool = False,
                        charge_nspinor: int | None = None,
                        return_spin_density_matrix: bool = False,
                        per_k: bool = False,
                        memory_budget_bytes: float | None = None,
                        min_active_bands: int = 0, print_fn=None,
                        projection_receipt_fn=None,
                        sphere_tx=None,
                        room_bytes: float | int | None = None,
                        local_only: bool = False,
                        box_index_dev=None):
    """Un-watched implementation shared by :func:`rho_from_wfns` and :func:`rho_from_wfns_local`."""
    from jax import shard_map

    grid = tuple(int(s) for s in fft_grid)
    ngrid = int(np.prod(grid))
    scale = float(np.sqrt(ngrid / float(cell_volume)))
    f_spin = float(spin_degeneracy)

    psi = jnp.asarray(psi_G, dtype=jnp.complex128)
    include_current = bool(include_dirac_current)
    return_spin_matrix = bool(return_spin_density_matrix)
    ns = int(psi.shape[2])
    charge_ns = ns if charge_nspinor is None else int(charge_nspinor)
    if not 0 < charge_ns <= ns:
        raise ValueError(
            "charge_nspinor must select a nonempty leading spinor block; "
            f"got {charge_nspinor} for nspinor={ns}")
    if include_current and ns != 4:
        raise ValueError(
            "rho_from_wfns: Dirac current requires four-component "
            f"bispinors; got nspinor={ns}")
    if include_current and sym_perm is not None and sym is None:
        raise ValueError(
            "rho_from_wfns: reduced four-current density requires SymMaps "
            "for the polar current projection as well as scalar sym_perm.")
    if return_spin_matrix and include_current:
        raise ValueError(
            "rho_from_wfns: return_spin_density_matrix and "
            "include_dirac_current are mutually exclusive")
    if return_spin_matrix and ns not in (2, 4):
        raise ValueError(
            "rho_from_wfns: spinor density matrix requires two-component "
            f"Pauli or four-component bispinors; got nspinor={ns}")
    if per_k and (U is not None or sym_perm is not None or sym is not None):
        raise ValueError(
            "rho_from_wfns: per_k is the unrotated local route and returns "
            "unsymmetrised per-k fields; pass U=None, sym_perm=None, "
            "sym=None")
    if local_only and (U is not None or sym_perm is not None or sym is not None):
        raise ValueError(
            "rho_from_wfns_local: local_only skips the band reduction and "
            "requires U=None, sym_perm=None, sym=None")
    if return_spin_matrix and charge_nspinor is not None:
        raise ValueError(
            "rho_from_wfns: charge_nspinor does not apply to the complete "
            "two-component spin-density matrix")
    if return_spin_matrix and sym_perm is not None:
        raise ValueError(
            "rho_from_wfns: sym_perm is a scalar-density projector and "
            "cannot act on rho_ab. Request the raw matrix with "
            "sym_perm=None, then apply the canonical spinor/axial/TR "
            "symmetry action.")
    p_prod = spec_divisor(mesh, _band_spec(), 1)
    psi = pad_axis(psi, p_prod, axis=1).array
    nk, nb_pad, _, ngkmax = (int(s) for s in psi.shape)

    occ_j = jnp.asarray(occ, dtype=jnp.float64)
    if int(occ_j.shape[1]) != nb_pad:
        occ_j = jnp.pad(occ_j, ((0, 0), (0, nb_pad - int(occ_j.shape[1]))))

    have_U = U is not None
    if have_U:
        U_j = jnp.asarray(U, dtype=jnp.complex128)
        if U_j.shape[1] != nb_pad or U_j.shape[2] != nb_pad:
            # ZERO pad, not identity.  A pad ROW of U would otherwise build
            # a rotated pad band out of physical ones; zeros keep ψ̃'s pad
            # bands exactly zero, matching ψ's and occ's.
            U_j = jnp.pad(U_j, ((0, 0),
                                (0, nb_pad - int(U_j.shape[1])),
                                (0, nb_pad - int(U_j.shape[2]))))

    need_w_host = have_U or (not return_spin_matrix and not per_k and sym_perm is None)
    if need_w_host:
        w_np = np.asarray(kweights, dtype=np.float64)
        if (not return_spin_matrix and not per_k and sym_perm is None
                and w_np.size > 1
                and not np.allclose(
                    w_np, w_np[0], rtol=0, atol=1e-12)):
            raise ValueError(
                f"rho_from_wfns: kweights are non-uniform "
                f"(min {w_np.min():.6g}, max {w_np.max():.6g}), so this k-set is "
                f"reduced, but sym_perm=None.  A weighted sum over a reduced set "
                f"is the density of the representatives, not of the crystal, and "
                f"it still integrates to the exact electron count — so no other "
                f"check here would catch it.  Pass "
                f"symmetry_maps.fft_grid_pullback_perm(...).")
    else:
        w_np = None
    w_j = (kweights if isinstance(kweights, jax.Array) and kweights.dtype == jnp.float64
           else jnp.asarray(kweights, dtype=jnp.float64))
    if box_index_dev is not None:
        bidx_j = (box_index_dev if box_index_dev.dtype == jnp.int32
                  else box_index_dev.astype(jnp.int32))
    else:
        bidx_j = jnp.asarray(box_index, dtype=jnp.int32)
    if sphere_tx is None:
        sphere_tx = SphereBoxPlan.from_box_index(box_index, grid)
    sphere_key = (sphere_tx.cache_key
                  if (sphere_tx is not None and not sphere_tx.is_full) else None)

    plan = plan_density_scan(
        mesh=mesh, n_k=nk, nb_carrier=nb_pad,
        n_active=(min(nb_pad, max(int(min_active_bands),
                                  density_active_band_count(occ_j, w_np, f_spin)))
                  if have_U else nb_pad),
        ns=ns, ngkmax=ngkmax, n_grid=ngrid, have_U=have_U,
        budget_bytes=memory_budget_bytes, room_bytes=room_bytes)
    out_spec = P(("x", "y")) if local_only else P()
    rho_sharding = NamedSharding(mesh, out_spec)

    def build():
        log.debug(f"    density scan: route={plan.route} rotated bands "
                  f"{plan.n_rot}/{nb_pad} k_tile={plan.k_tile} of {nk} "
                  f"(G carrier {plan.g_carrier}, local_only={bool(local_only)})")
        body = _density_scan_body(
            mesh, plan, n_k=nk, nb_carrier=nb_pad, ns=ns, ngkmax=ngkmax,
            grid=grid, scale=scale, f_spin=f_spin,
            include_current=include_current, charge_ns=charge_ns,
            return_spin_matrix=return_spin_matrix, per_k=per_k,
            sphere_tx=sphere_tx, local_only=bool(local_only))
        rep = P()
        per_rank = shard_map(
            body if have_U else (lambda p, o, w, b: body(p, None, o, w, b)),
            mesh=mesh,
            in_specs=((_band_spec(), band_rotation_spec(), rep, rep, rep)
                      if have_U else (_band_spec(), rep, rep, rep)),
            out_specs=out_spec, check_vma=False)

        @jax.jit
        def _density_scan(psi_, U_, occ_, w_, bidx_, sp_):
            rho = per_rank(psi_, U_, occ_, w_, bidx_) if have_U else \
                per_rank(psi_, occ_, w_, bidx_)
            if sym_perm is not None:
                if include_current:
                    rho = rho.at[0].set(symmetrise_density(rho[0], sp_))
                else:
                    rho = symmetrise_density(rho, sp_)
            return jax.lax.with_sharding_constraint(rho, rho_sharding)
        return _density_scan

    fn = _cached_jit(
        "rho_density_scan",
        (psi.shape, grid, float(cell_volume), f_spin, have_U,
         include_current, charge_ns, return_spin_matrix, per_k, bool(local_only),
         None if sym_perm is None else tuple(np.shape(sym_perm)),
         tuple(plan), mesh, _sharding_key(psi)[1], sphere_key),
        build)
    # sym_perm is an OPERAND, not a closure.  The cache key can only carry
    # its SHAPE, so two different permutation tables of the same
    # (n_sym, N_r) would otherwise reuse the first one's compiled kernel and
    # return a silently wrong star average -- the one failure the
    # symmetrisation refusal above cannot catch, since an unsymmetrised or
    # WRONGLY symmetrised rho still integrates to the exact electron count.
    # Same class as V_r baked in as a jit constant (audit 2026-08-05).
    sp_j = (jnp.zeros((1, 1), dtype=jnp.int32) if sym_perm is None
            else jnp.asarray(sym_perm, dtype=jnp.int32))
    result = fn(psi, U_j if have_U else None, occ_j, w_j, bidx_j, sp_j)
    if include_current and sym is not None:
        from symmetry_maps import project_polar_fft_field
        projected = project_polar_fft_field(result[1:], sym)
        result = result.at[1:].set(projected.field)
        if projection_receipt_fn is not None:
            projection_receipt_fn(projected)
    return result


def rho_from_wfns_local(psi_G, occ, kweights, *, mesh: Mesh, box_index=None,
                        box_index_dev=None, fft_grid, cell_volume: float,
                        spin_degeneracy: float,
                        include_dirac_current: bool = False,
                        charge_nspinor: int | None = None,
                        return_spin_density_matrix: bool = False,
                        per_k: bool = False,
                        memory_budget_bytes: float | None = None,
                        sphere_tx=None,
                        room_bytes: float | int | None = None):
    """Per-device unreduced density scan (no ``ordered_psum``, no ``watch=True`` host sync).

    Returns a ``P(('x','y'))``-sharded array of shape ``(n_ranks, *field_shape)``
    (or ``(n_ranks, n_k, *field_shape)`` when ``per_k=True``).  Callers accumulate
    multiple band subchunks locally with zero collectives, then invoke
    :func:`reduce_local_density` ONCE at the end of a k-chunk for bit-exact FP64 parity.
    """
    return _rho_from_wfns_impl(
        psi_G, occ, kweights, mesh=mesh, box_index=box_index,
        box_index_dev=box_index_dev, fft_grid=fft_grid,
        cell_volume=cell_volume, spin_degeneracy=spin_degeneracy,
        include_dirac_current=include_dirac_current,
        charge_nspinor=charge_nspinor,
        return_spin_density_matrix=return_spin_density_matrix,
        per_k=per_k, memory_budget_bytes=memory_budget_bytes,
        sphere_tx=sphere_tx, room_bytes=room_bytes, local_only=True,
    )


# FORCED SYNC, AND IT COSTS NOTHING HERE.  ρ(r) is ``(nx, ny, nz)`` f64 —
# 750 kB at 60×60×26 — and the very next statement in the only production
# caller (``sc_iteration.rebuild_hartree_dft_basis`` →
# ``build_hartree_potential``) is
# ``float(jnp.sum(rho_r))``, a full host synchronisation for the charge
# check.  ``watch=True`` therefore moves the block a few Python statements
# earlier and changes nothing else about the pipeline; what it buys is that
# ρ's compute is charged to this row instead of to ``vh.poisson``.
@timing.timed("vh.rho", watch=True)
def rho_from_wfns(psi_G, occ, kweights, *, mesh: Mesh, box_index,
                  fft_grid, cell_volume: float, spin_degeneracy: float,
                  U=None, sym_perm=None, sym=None, include_dirac_current: bool = False,
                  charge_nspinor: int | None = None,
                  return_spin_density_matrix: bool = False,
                  per_k: bool = False,
                  memory_budget_bytes: float | None = None,
                  min_active_bands: int = 0, print_fn=None,
                  projection_receipt_fn=None,
                  sphere_tx=None,
                  room_bytes: float | int | None = None,
                  box_index_dev=None):
    """ρ(r) = Σ_k w_k f_spin Σ_{n,s} f_nk |ψ̃_nks(r)|², scanned over k.

    Parameters
    ----------
    psi_G : (n_k, nb, ns, ngkmax) c128, band-sharded
    occ : (n_k, nb) float64
        Per-state occupations — ``gw.efermi.step_occupations`` today, a
        Fermi–Dirac factor later.  A WEIGHT, not a mask: nothing here
        assumes it is 0 or 1.  Indexed by the ROTATED band n when ``U`` is
        given, which is the band the eigenvalue E_nk belongs to.  Rotated
        bands past :func:`density_active_band_count` are not transformed.
    kweights : (n_k,) float64
        Weights of the SAME k-set as ``psi_G``.  On the IBZ these are
        ``WfnLoader.kweights`` and the result MUST be symmetrised over the
        star afterwards — a weighted IBZ sum is not the full-BZ density
        until it is.  See the SYMMETRISATION note below.
    U : (n_k, nb, nb) complex, sharded :func:`band_rotation_spec`, optional
        Eigenvectors as COLUMNS — ``U[k, m, n]`` is component m of
        rotated band n, so ψ̃_n = Σ_m U[m,n] ψ_m.  This is what
        ``distrib_la`` and ``jnp.linalg.eigh`` return and what
        ``sc_iteration`` already assumes; do not pass a transpose.
        ``None`` builds ρ from ``psi_G`` unrotated — the DFT density and
        the gate's baseline.
    min_active_bands : int
        Floor on the rotated band count: an SC map passes the largest count
        of its earlier maps, so a metal's occupation drift does not change
        the scan's static shape (the extra bands carry at most
        :data:`DENSITY_TAIL_ELECTRON_TOL` electrons).
    memory_budget_bytes : float, optional
        The run's per-device budget (``config.memory.per_device_gb``).  It
        decides one thing, :func:`plan_density_scan`'s route; unknown means
        a band tile is small, the SC eigh's reading.
    print_fn : callable, optional
        Accepted and unused: the plan receipt (route, rotated bands, k tile)
        is logged at DEBUG once per compiled executable.
    projection_receipt_fn : callable, optional
        Receives the ``PolarFFTFieldProjection`` of the Dirac current (the
        movement of the raw field and the covariance residual of the
        projected one) when ``sym`` projects it.  The current is projected
        here and nowhere else, so this is the receipt a caller reports.

    ``include_dirac_current=True`` requires four-component orbitals and
    returns ``(rho,Jx,Jy,Jz)`` from the SAME inverse FFT and the SAME signed
    per-state occupations.  ``charge_nspinor`` may restrict only ``rho`` to
    a leading carrier block (the Pauli-reference model); all three currents
    continue to use the full four-spinor. On reduced k sets, ``sym_perm``
    projects charge and the required ``sym`` applies the typed polar current
    projection; scalar pullbacks never rotate current components. The local contraction is shared
    with :func:`psp.get_DFT_mtxels.valence_density_from_kpoint`.

    ``return_spin_density_matrix=True`` returns the raw ``(ns, ns)``
    spinor density matrix
    ``rho_ab(r)=sum_kn w_k f_nk psi_kna(r) psi_knb(r)*`` from the same scan:
    the Pauli spin-density matrix for two components, the bispinor density
    matrix for four.  It refuses
    ``sym_perm`` because a scalar pullback cannot supply the spin rotation,
    axial parity, or antiunitary action.  The symmetry service can apply
    those operations to this raw matrix without duplicating the density
    build.

    ``per_k=True`` returns every k's field separately, ``(n_k, ...)``,
    each still carrying its ``w_k f_spin f_nk`` weight; the same single
    psum reduces the stacked fields.  It is the local (``U=None``) route
    only, and refuses ``sym_perm``/``sym``: a star average or polar
    projection acts on a k-summed field.  Consumers that need a product of
    two band sums at the same k (the centroid feature metric
    ``Tr(D_k Γ D_k Γ)``) read it here.

    Returns
    -------
    ``(nx,ny,nz)`` or ``(4,nx,ny,nz)`` float64, or
    ``(ns,ns,nx,ny,nz)`` complex128 in spin-matrix mode; replicated, with
    a leading ``n_k`` axis when ``per_k``.

    NORMALISATION is term-for-term ``psp.get_DFT_mtxels.
    valence_density_from_kpoint``: ψ_r = ifftn(box, 'ortho')·√(N/Ω), so
    ``ΔV · Σ_r ρ = f_spin · Σ_k w_k Σ_n f_nk``.

    THE CARRY IS EACH RANK'S PARTIAL ρ(r) — the density of its own bands,
    ``(nx, ny, nz)`` f64 (or the four-current / spin-matrix field).  The
    field is reduced ONCE, after the scan; the consumers (the star average,
    the host polar projection, ``build_hartree_potential``'s charge check
    and Poisson solve) all read the whole grid, so the result is replicated
    rather than reduce-scattered.

    SYMMETRISATION IS ENFORCED, NOT DOCUMENTED.  ``sym_perm`` (from
    ``symmetry_maps.fft_grid_pullback_perm``) makes the result the
    star average; see :func:`symmetrise_density`.  A k-set with
    NON-UNIFORM weights is by construction reduced, and this routine
    REFUSES it without ``sym_perm`` rather than returning the
    unsymmetrised sum — which would integrate to the exact electron count
    and pass every other check in this module.  Uniform weights are taken
    to be the full BZ and need no table.

    The residual hole, stated rather than papered over: a REDUCED set
    whose stars all happen to have equal size also has uniform weights and
    would not be caught.  That is exotic on a Monkhorst–Pack grid but not
    impossible; pass ``sym_perm`` whenever the k-set is reduced, uniform
    weights or not.
    """
    return _rho_from_wfns_impl(
        psi_G, occ, kweights, mesh=mesh, box_index=box_index,
        box_index_dev=box_index_dev, fft_grid=fft_grid,
        cell_volume=cell_volume, spin_degeneracy=spin_degeneracy,
        U=U, sym_perm=sym_perm, sym=sym,
        include_dirac_current=include_dirac_current,
        charge_nspinor=charge_nspinor,
        return_spin_density_matrix=return_spin_density_matrix,
        per_k=per_k, memory_budget_bytes=memory_budget_bytes,
        min_active_bands=min_active_bands, print_fn=print_fn,
        projection_receipt_fn=projection_receipt_fn,
        sphere_tx=sphere_tx, room_bytes=room_bytes, local_only=False,
    )


def rho_r_to_G(rho_r, *, mesh: Mesh):
    """ρ(r) → ρ(G) on the full FFT box.  One transform, at the end.

    Separate from :func:`rho_from_wfns` because the r-space density is
    what the symmetrisation and the ∫ρ check want, and because a caller
    building ρ for the ISDF quadrature needs r-space only.
    """
    from common.fft_helpers import make_sharded_fftn_3d

    rho = jnp.asarray(rho_r, dtype=jnp.complex128)
    spec = P(None, None, None)
    fftn = make_sharded_fftn_3d(mesh, spec, spec, norm='backward',
                                axes=(-3, -2, -1))
    return fftn(rho)


# FORCED SYNC.  ψ̃ is a jit OUTPUT — the buffer is materialised whatever
# this row does — so ``watch=True`` waits, it does not transfer and it does
# not add residency.  Nothing is donated across the boundary (the ρ scan
# takes ψ̃ as a plain argument), so the block cannot cost a donation either.
# What it gives up is the overlap between this einsum's device work and the
# handful of Python statements that follow it in
# ``rebuild_hartree_dft_basis`` (shape checks and a ``_cached_jit`` lookup,
# µs).  Without the block this row would be the dispatch alone and the
# rotation would be charged to ``vh.rho``, which is the one split the
# breakdown exists to make.
@timing.timed("vh.rotate_bands", watch=True)
def rotate_bands(psi_G, U_qp, *, mesh: Mesh):
    """ψ̃_nk(G) = Σ_m U_qp[k,m,n] ψ_mk(G) — one sharded einsum, on the sphere.

    Eigenvectors are COLUMNS (``U_qp[k, m, n]`` = component m of QP band
    n), matching ``distrib_la``, ``jnp.linalg.eigh`` and
    ``sc_iteration._rotate_to_dft_basis``.

    ``U_qp`` is :func:`band_rotation_spec` — m on 'x', n on 'y' — so the
    sum over m reduces along 'x' alone and no rank holds a full (nb, nb).

    This is :func:`rotate_band_axis` on ψ's band axis; what is local here
    is the mesh padding (ψ's band axis is padded to the mesh divisor and
    U is zero-padded to match) and the second constraint that re-splits
    the result from U's free axis 'y' onto ``_band_spec``'s ('x','y').

    WHY RETURN ψ̃ RATHER THAN FOLD THE ROTATION INTO ρ.  ψ̃ is needed
    TWICE per iteration: once to build ρ, once to contract ⟨m|V_H|n⟩ in
    the QP basis.  Rotating once and reusing it replaces an ``nk·nb³``
    matrix rotation (U†VU) with nothing, and removes a basis change from
    a ~400 Ry term.  Materialising ψ̃ is not an extra cost — the matrix
    elements need it resident anyway.
    """
    psi = jnp.asarray(psi_G, dtype=jnp.complex128)
    p_prod = spec_divisor(mesh, _band_spec(), 1)
    psi = pad_axis(psi, p_prod, axis=1).array
    nb_pad = int(psi.shape[1])
    U = jnp.asarray(U_qp, dtype=jnp.complex128)
    if U.shape[1] != nb_pad or U.shape[2] != nb_pad:
        # ZERO pad: a pad ROW of U would build a rotated pad band out of
        # physical ones; zeros keep ψ̃'s pad bands exactly zero.
        U = jnp.pad(U, ((0, 0), (0, nb_pad - int(U.shape[1])),
                        (0, nb_pad - int(U.shape[2]))))
    band_xy = NamedSharding(mesh, _band_spec())

    def build():
        @jax.jit
        def fn(psi_, U_):
            # ``rotate_band_axis`` emits psi at P(None,'x',None,None), U at
            # band_rotation_spec, the einsum, and the landing constraint
            # P(None,'y',None,None) -- U's own free axis.
            out = rotate_band_axis(psi_, U_, mesh=mesh, axis=1, to_qp=True)
            # THE SECOND CONSTRAINT, AND THE ORDER IS THE WHOLE POINT.
            # Constraining straight to ('x','y') forced XLA to finish the
            # reduction before it could re-split, i.e. to all-reduce the
            # FULL global psi_tilde across 'x' -- measured
            # c128[16,640,2,11008], 3.36 GiB/rank, 4.93 s at b600/P=64
            # (audit 2026-08-05).  From the 'y' landing this step is FREE:
            # a rank holding its whole y-block replicated over 'x' takes
            # its own x-th sub-slice with no communication at all.
            return jax.lax.with_sharding_constraint(out, band_xy)
        return fn

    fn = _cached_jit('rotate_bands',
                     (psi.shape, U.shape, _sharding_key(psi)), build)
    return fn(psi, U)


# FORCED SYNC, ALREADY IMPLIED BY THE CALLER.  ``watch=True`` blocks on
# both returned arrays (the section walks tuples).  ``gw_iteration_map``
# does ``np.asarray(E_qp_ry)`` on the next line for the Fermi level and
# ``np.asarray(U_qp)`` a few lines later for the k-star broadcast, so both
# were being synchronised immediately regardless; E and Z come out of one
# FFI call, so blocking on the pair is the same wait as blocking on either.
_HERMITISE_KERNELS: dict = {}


def _hermitise_on_band_grid(H, mesh: Mesh):
    """``0.5 (H + H^H)`` at :func:`band_rotation_spec`, one jitted program.

    The transpose is ``common.collectives.transpose_xy`` -- each rank sends
    its tile to its transpose partner.  Spelled eagerly, ``swapaxes``
    relabels the operand ``P(None,'y','x')`` and the add then all-gathers
    both into a replicated result: 36.9 GB above the resident share at
    nk 144 / nb 2000 on P4 (four whole stacks).  The values are only moved,
    so the result is bitwise the eager one.
    """
    from common.collectives import transpose_xy
    fn = _HERMITISE_KERNELS.get(mesh)
    if fn is None:
        spec = NamedSharding(mesh, band_rotation_spec())

        @jax.jit
        def fn(h):
            h = jax.lax.with_sharding_constraint(h, spec)
            return jax.lax.with_sharding_constraint(
                0.5 * (h + jnp.conj(transpose_xy(h, mesh))), spec)
        _HERMITISE_KERNELS[mesh] = fn
    return fn(H)


def _eigh_pad_sentinel(H):
    """Place an inert pad above every Hermitian k block's spectrum."""
    # The maximum absolute row sum bounds every eigenvalue in magnitude.
    # Reduce the sharded matrix to one small value per k before eigensolving.
    return jnp.max(jnp.sum(jnp.abs(H), axis=-1), axis=-1) + 1.0


@timing.timed("sc.eigh", watch=True)
def distributed_eigh_bands(H, *, mesh: Mesh,
                           distrib_la_batched_route: str = "batch_reshard",
                           distrib_la_backend: str = "distributed",
                           eigenvalues_only: bool = False):
    """(E, U_qp) for every k through the ``distrib_la`` batched surface.

    ``eigenvalues_only`` returns ``(E, None)``: the solve is the same, but a
    padded ``U`` is never sliced to the logical extent -- that eager slice
    cannot keep the band grid (``nb`` does not tile it) and replicates the
    whole ``(nk, nb, nb)`` stack.

    ``H`` is ``(n_k, nb, nb)`` Hermitian at :func:`band_rotation_spec`;
    returns ``E`` ``(n_k, nb)`` replicated ascending and ``U_qp`` at the
    same 2-D layout, eigenvectors as COLUMNS — at the **logical** ``nb``,
    whatever the mesh's band divisor.  The default distributed backend
    spreads each tile over the mesh, so no rank holds a full ``(nb,nb)``.
    The explicit ``off`` + ``batch_reshard`` route instead gives each rank
    whole fit-size matrices from the k batch, which is faster while a tile
    fits its memory budget.  A band axis that the divisor does not divide
    is padded to it with a large diagonal SENTINEL and sliced back BY COUNT
    after the solve; callers never see a padded shape.

    PARITY, and its limit.  Padding is **reduction-order gauge, not
    bit-exactness**.  The pad modes are exactly inert — the block is
    block-diagonal with zero coupling, so physical eigenpairs are
    unchanged in exact arithmetic — but a wider array changes how XLA
    *groups* the nonzeros inside full-array reductions, so ``E`` at
    ``nb_pad > nb`` can differ from ``E`` at ``nb_pad == nb`` in the last
    few ulp.  Drift scales with reduction length and with the trajectory,
    not with a fixed ULP count: measured 0.2 eps at ``nk*nb^2 = 243`` and
    39.9 eps at 29768, a contracting run staying <= 8.3 eps while a
    stalled one reached 2.9e5.  What bounds it is the RESIDUAL, not eps:
    ``|dH| <= 6.1e-8`` of the per-element residual norm.  Do not gate this
    on a ULP count — that passes on a fixture and fails at production
    shapes.

    Backend-agnostic.  The default
    ``resolve_backend('eigh', 'distributed', mesh)`` picks the platform's
    distributed eigh — ScaLAPACK ``pXheevd`` on a host mesh, cuSOLVERMp on
    CUDA — and ``backend_module`` hands out that module, which is the idiom
    every other FFI consumer uses
    (``isdf.core`` for getrf/getrs/solve_lu).  Resolving first is the point: a CPU-only backend on
    a CUDA mesh, an uncompiled handler, a rectangular mesh or an
    indivisible ``n`` are refused THERE with the guard named, instead of
    failing or deadlocking inside the call.

    ``distrib_la_backend='off'`` with
    ``distrib_la_batched_route='batch_reshard'`` is the service-owned
    small-matrix route: stage the k batch over the mesh, run local native
    eighs concurrently, and stage the eigenvectors back to the same face
    layout.  It deliberately shares this padding and column-convention seam
    with the distributed route; callers do not grow a second eigensolver.

    Batching asymmetry (only ScaLAPACK has a batched entry; cuSOLVERMp
    and ELPA do not) is the eigh plan's ``batched_route``, not here — it is
    a backend-capability question, not a physics one.

    ``pXheevd`` is the permanent CPU distributed eigh; the batched entry
    costs one collective-serialisation round for the whole k stack rather
    than one per k.  Chosen against the usual cost argument on purpose:
    the native path solves ndev matrices at once and wins by roughly ndev
    whenever a tile fits on one device, which at nb=640 (6.5 MB) it does.  At nb=10⁴ a tile is 1.6 GB
    and at 2·10⁴ it is 6.4 GB, on ONE device on top of ψ and the FFT
    boxes — the owner's ruling is robustness there over speed here
    (2026-08-04).

    GAUGE.  ``U_qp`` is not mesh-invariant (a degenerate eigenvalue leaves
    an arbitrary unitary in its subspace and the block-cyclic reduction
    picks a different representative per grid).  ρ is unaffected: it is
    ``U f(E) U†`` contracted with ψ, gauge-invariant whenever f is
    constant across a degenerate set — which a step occupation from
    :func:`gw.efermi.fermi_level_step` is, because that routine refuses to
    split a degenerate manifold.  Same guarantee, twice.
    """
    from ffi import _services
    _services.ensure_on_path()
    import distrib_la

    H_j = jnp.asarray(H)
    nb = int(H_j.shape[1])
    p_prod = spec_divisor(mesh, _band_spec(), 1)
    H_j = pad_axis(H_j, p_prod, axis=1).array
    H_j = pad_axis(H_j, p_prod, axis=2).array
    nb_pad = int(H_j.shape[1])
    # pXheevd reads ONE triangle, so a non-Hermitian input is silently
    # interpreted rather than refused.  Hermitise here.
    H_j = _hermitise_on_band_grid(H_j, mesh)
    if nb_pad != nb:
        # SENTINEL pad, then drop BY COUNT.  ``pad_axis`` zero-fills, so
        # the pad block is [H 0; 0 0] and the pad eigenvalues are exactly
        # 0.0 — which sort into the MIDDLE of a Ry spectrum whose occupied
        # states are negative.  Two things then go wrong, and only the
        # first is obvious: band order moves (so `E[:, :n_occ]` straddles
        # the wrong bands, and `_midgap_efermi`/`fermi_level_step`/
        # `step_occupations` all read a wrong number), and — the quieter
        # one — if H itself has an eigenvalue near 0 the degenerate
        # subspace MIXES physical and pad eigenvectors, so no post-hoc
        # rule can separate them.  An identity pad (λ = 1 Ry = 13.6 eV)
        # fixes neither: it still lands inside a realistic QP window.
        #
        # With a large sentinel on the pad diagonal the block stays exactly
        # block-diagonal with zero coupling, so the padded subspace
        # decouples EXACTLY: physical eigenvectors keep zero weight on pad
        # rows, physical eigenvalues are unchanged, and the sentinel
        # eigenvalues provably occupy the LAST nb_pad-nb slots of an
        # ascending spectrum.  That is what makes "drop by count" correct
        # rather than probably-correct — the slice below is exact, not a
        # threshold.  Same argument the transverse rank-truncate makes for
        # its zero pad (isdf/core.py:2699-2714): a decoupled pad block
        # deflates exactly; only the safe VALUE differs, because there the
        # pad modes are dropped by |lambda| and here by position.
        #
        # A fixed 1e10 Ry sentinel made the eigensolver's backward error
        # scale with an unphysical norm.  The row-sum bound is above this
        # k block's entire physical spectrum, with a 1 Ry margin.
        sentinel = _eigh_pad_sentinel(H_j)
        # A host mask: built with jnp it was five eager programs per band
        # count plus the shard slicer that reshards it onto H's mesh.
        i = np.arange(nb_pad)[:, None]
        j = np.arange(nb_pad)[None, :]
        on_pad_diag = ((i == j) & (i >= nb))[None]
        H_j = jnp.where(on_pad_diag, sentinel[:, None, None], H_j)
    from common.gpu_utils import shared_device_room
    plan = distrib_la.plan("eigh", mesh, backend=distrib_la_backend, n=nb_pad,
                           batched_route=distrib_la_batched_route,
                           budget_bytes=shared_device_room("sc.eigh"))
    E, U = plan.batched(H_j)
    if plan.batch_in_sharding is not None:
        U = distrib_la.ensure_sharding(U, plan.batch_in_sharding)
    if nb_pad != nb:
        # THE SEAM. Drop by COUNT, never by value — same shape contract the
        # rCROP carry restores at sc_iteration.py:1509-1514. Callers get the
        # LOGICAL extent, so no band-indexed operand beside the carry has to
        # know a pad ever existed.
        E = E[:, :nb]
        if not eigenvalues_only:
            U = U[:, :nb, :nb]
    return E, (None if eigenvalues_only else U)


def hartree_from_orbitals(psi_G, occ, kweights, wfn, *, mesh: Mesh,
                          box_index, fft_grid, truncation_2d: bool,
                          spin_degeneracy: float, sym_perm=None,
                          expected_electrons=None, print_fn=None):
    """ψ → ρ(r) → V_H(r).  ``psi_G`` must ALREADY be the rotated orbitals.

    No ``U`` argument: rotate once with :func:`rotate_bands` and pass ψ̃
    here, so the same ψ̃ also builds ⟨m|V_H|n⟩ directly in the QP basis.
    Rotating inside would force the matrix elements to be built in the DFT
    basis and rotated afterwards — an ``nk·nb³`` U†VU and a second basis
    change on a ~400 Ry term, both avoidable.

    Composes :func:`rho_from_wfns` with
    ``psp.get_DFT_mtxels.build_hartree_potential``, which takes ρ in REAL
    space and does its own transform — so V_H lands on the ψ box grid,
    which is what ``common.mtxel_sweep.local_potential_operator`` needs,
    and no ρ(G) step enters.

    ``expected_electrons`` is ``f_spin · Σ_k w_k Σ_n f_nk``.  Pass it: it
    is the only check that a rotated, re-occupied density still holds the
    right charge, and V_H is a ~400 Ry term.
    """
    from gw.hartree import hartree_potential_from_rho

    rho_r = rho_from_wfns(psi_G, occ, kweights, mesh=mesh,
                          box_index=box_index, fft_grid=fft_grid,
                          cell_volume=float(wfn.cell_volume),
                          spin_degeneracy=spin_degeneracy,
                          U=None, sym_perm=sym_perm)
    with timing.section("vh.poisson"):
        V_H_r = hartree_potential_from_rho(
            rho_r, wfn, truncation_2d=bool(truncation_2d),
            expected_electrons=expected_electrons,
            already_symmetrized=(sym_perm is not None),
            mesh=mesh,
            print_fn=print_fn)
    return rho_r, V_H_r
