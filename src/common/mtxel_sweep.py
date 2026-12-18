"""One k-tile scan serving V_H, kinetic+ion and dipole — G-split contraction.

API contract: ``docs/dev/rho_vh_2d_design.md``.  Read
``docs/architecture/decisions.md`` first: D10 (fixed-shape ``ngkmax`` G
tables) and the 2026-08-04 SlabIO padding entry are both load-bearing.

WHAT THIS REPLACES
------------------
Three sweeps with one shape between them —
``gw.kin_ion_io._vh_block``, ``._kin_ion_block`` and
``psp.get_dipole_mtxels._dipole_block`` — each calling
``collectives.gather_k_blocks``, which is k-partitioned and returns an
array **identical on every rank**.  Three walls follow:

  W1  the per-k full-band FFT box: 1.77 GB at b600 bispinor, 37 GB and
      OOM at 12×12, because the local plan takes BOTH sides of the
      matrix element out of one box.
  W2  the replicated ``(nk, nb, nb)``: 829 MB at 12×12, 9.2 GB at
      nb=2000, ×3 for dipole.
  W3  the k-partitioned plan CANNOT USE MORE THAN ``nk`` RANKS. Each rank
      takes whole k, so its wall is one full-band k no matter how large P
      is (4.02 s at nb=512/P=16 and 4.87 s at nb=600/P=64, jobs 7888868,
      7888877).  Never shard k: a molecule has ``nk = 1``.

THE STRUCTURAL FACT THAT COLLAPSES THE THREE
--------------------------------------------
All four operators are ``H[m,n] = Σ_{s,G} conj(ψ_m) · (O ∘ ψ)_n`` and
differ ONLY in ``O ∘ ψ``:

    kinetic   T_G · ψ                    diagonal in G
    dipole    2(k+G) · ψ  +  ∂V_NL/∂K    diagonal in G  +  separable
    V_NL      Z E Z† ψ                   separable, R ≪ nb·ns projectors
    V_H/V_loc F[ V(r) · F⁻¹ψ ]           FFT round trip

**The m side is never transformed.**  The output is ``nb²`` per k, the
operand ``nb·ns·N_G``: the contraction axis G is the big one.

THE PLAN (rules R1/R3 of ``reports/gwjax_scaling_levers_2026-09-23``)
--------------------------------------------------------------------
ψ is resident at ``band_sphere_spec`` (whole bands, nb/P per rank).  One
``shard_map`` scans k TILES; per tile of K k-points::

    O_band ψ      ← FFT operators, per k, on this rank's whole bands
    ψ, O_band ψ   → all-to-all → (nb, ns, G/P)       the G-split layout
    ket           = O_band ψ + O_diag ψ              diagonal terms, on the slab
    part[m,n]     = Σ_{s, G∈slab} conj ψ_m · ket_n   row-panel GEMM
    H[m_X, n_Y]   = reduce-scatter(part)             insert one row panel
    + Σ c*_m E c_n with c = psum_slab(Z_slab† ψ)     separable terms, R·ns·nb

Per rank and per k this moves ``(1 + c_band)·ψ_k/P`` plus ``c·nb²``, where
the band-split plan it replaces moved ``ψ_k/p_x + c·ψ_k/p_y`` through a
collective-permute and two all-gathers (VI3 12×12, P16: 17.7 MB permuted
and 2×55.7 MB received per k, ``runs/runtime/mtxel_sweep_20260923``
census_a01_old_p16.txt).  A diagonal or separable operator moves only ψ:
the dipole's three-component ket never crosses the mesh, and V_NL's
projectors are built per slab (``R × G/P``), where the band-split plan built
the whole ``(R, ngkmax)`` — and ``(3, R, ngkmax)`` for the dipole — on every
rank for every k.

Measured, VI3 12×12 window [0,120), 144 k, ns=2, P4 on one node, warm
medians, band-split → G-split (``runs/runtime/mtxel_sweep_20260923``
a10/a14): V_H 2.963 → 2.480 s, kinetic 0.675 → 0.144 s, dipole p
0.900 → 0.275 s; executables 12.78 → 12.78, 9.93 → 9.74, 10.27 → 9.88 GiB;
blocks equal to 1.4e-14 relative.  V_H gains least: its wall is the FFTs.
At P16 over OFI (A100-40GB, old and new on the same pool, legs a20/a21):
V_H 1.599 → 1.220 s, kinetic 0.860 → 0.232 s, dipole p 0.919 → 0.302 s;
executables 4.126 → 4.126, 2.895 → 2.739, 3.055 → 2.778 GiB.  Per k and
rank the HLO moves 212.5 → 35.4 MiB (V_H), 968.8 → 105.0 (kin_ion's
T+V_loc+V_NL), 616.3 → 63.5 (dipole).  In the drivers at 360 bands:
kin_ion "T + ionic matrix" 10.25 → 7.14 s, dipole "q=0 velocity" 13.97 →
8.12 s; written artifacts equal to 5.1e-13 relative.

WHERE THE CROSSOVER IS. The G split's communication beats the band split
while ``nb·√P < ns·N_G``. A whole ``(K,c,nb,nb)`` partial nevertheless has
a rank-independent memory floor at many bands. The contraction now streams
interleaved x-block row panels through the existing reduce-scatter. The
partial and its block-order copy fit one fixed tile (or one panel row),
while the final output retains its ``1/P`` band-block layout. This changes
neither the G partition nor the operator application. The k planner keeps
its old conservative whole-partial price, so this change does not increase
k residency or alter the outer k grouping.

k TILES.  ``K`` comes from :func:`plan_sweep`: k is packed only until each
per-peer all-to-all block is bandwidth-sized, and never past what the
resident ψ sphere bounds; ``K = 1`` at ``nk = 1``.  At VI3 12x12 every
K > 1 measured slower than K = 1, so the rule returns K = 1 there.  The FFT
box of a band operator is one k at a time inside the tile and never
scales with K.

WHO GATHERS, AND WHERE IT IS SAID
---------------------------------
The sharded block is the RETURN VALUE.  ``blocks_to_host`` at the end of
this module is the only boundary that undoes it, and it is called by
name at the sinks that cannot take a sharded operand (host
diagnostics).  Consumers that can stay sharded — the SC Hartree rebuild
and the SlabIO artifact writers — do not call it.  There is no implicit gather anywhere in this path.

WHY ψ(G) IS RESIDENT AND THE BOX NEVER IS
-----------------------------------------
The *box* is huge; the G-sphere is not.  ``nk·nb·ns·ngkmax·16`` is 1.2 GB
globally at b600 but **≈19 MB/rank sharded at P=64**, which is what makes
a genuine ``lax.scan`` over k possible at all.  Check the number for your
deck before assuming it: at 12×12 with nb=2000 it is ~10× larger.

THE FFT IS DEVICE-LOCAL, AND THAT IS WHY THE WHOLE SWEEP IS ONE PROGRAM
----------------------------------------------------------------------
A band-layout operator runs inside the sweep's ``shard_map`` on whole
bands, so its transforms are ``fft_helpers.local_{i,}fftn3`` — the inner
kernels of ``make_sharded_{i,}fftn_3d`` — and no FFT is distributed.  The
sphere→box gather is ``wfn_transforms._box_kernel`` fed a traced per-k
index, so nothing memoises a device G-index (the ``UnexpectedTracerError``
of job 7888526).  The flat-k FFT FFI is not used: its axis order suits the
Σ τ kernel's μ² tiles, and on this box it measured 2.0× slower (0.206 s
against 0.104 s, job 7889250 arm ``fftbench``).  The whole sweep is one
``jax.jit`` cached in ``_KERNEL_CACHE``, keyed on shapes, plan, mesh and
the operator's structural identity.

At MoS2 4×4 (nk=16, nb=128, ns=2, 24×24×80) the operator's wall IS the two
transforms — 5.70 s of 5.74 s at P=1 — and they scale linearly in P
(``tests/multi_device`` jobs 7889383–7889386); the sphere→box layout copy
XLA:GPU inserts before ``fft`` is ``_box_kernel``'s, not this module's.
"""

from __future__ import annotations

import math
from typing import Callable, NamedTuple, Sequence

import numpy as np

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common import timing
# PSI_MUN_SPEC / PSI_NMU_SPEC went with the two face-sharded producers
# deleted on 2026-09-02; this module now spells only the band-sphere
# layout, still through the wfn_layout owner.
from common.wfn_layout import band_sphere_spec
from common.sphere_fft import (
    SphereBoxPlan,
    _box_kernel,
    active_sphere_plan,
    sphere_plan_context,
)
from common.wfn_transforms import _cached_jit, _sharding_key
from runtime.padding import pad_axis


__all__ = [
    "SweepGeometry",
    "Operator",
    "kinetic_operator",
    "local_potential_operator",
    "four_current_potential_operator",
    "axis_function_operator",
    "collapsed_position_operator",
    "axis_window_operator",
    "vnl_operator",
    "vnl_velocity_operator",
    "vnl_and_velocity_separable",
    "dipole_operator",
    "uniform_gauge_operator",
    "sum_operators",
    "sweep_matrix_elements",
    "sweep_uniform_current_matrix_elements",
    "UniformGaugeCurrentMatrixElements",
    "slice_band_matrix",
    "slice_band_sphere",
    "lift_band_sphere_to_4spinor",
    "blocks_to_host",
]


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

class SweepGeometry:
    """The fixed shapes every operator and the scan agree on.

    Built once per sweep.  Everything here is static at trace time, which
    is what lets the scan body lower ONCE for the whole k range (D10).
    """

    __slots__ = ("mesh", "fft_grid", "ngkmax", "nb", "nb_logical", "ns",
                 "nk", "cell_volume", "ngrid", "p_prod", "band_axis")

    def __init__(self, *, mesh: Mesh, fft_grid: Sequence[int], ngkmax: int,
                 nb: int, ns: int, nk: int, cell_volume: float):
        from runtime.padding import padded_axis

        self.mesh = mesh
        self.fft_grid = tuple(int(s) for s in fft_grid)
        self.ngkmax = int(ngkmax)
        self.ns = int(ns)
        self.nk = int(nk)
        self.cell_volume = float(cell_volume)
        self.ngrid = int(np.prod(self.fft_grid))

        # ``nb`` is the LOGICAL band count.  The divisor is derived FROM THE
        # SPEC by the shared ``spec_divisor``, not assumed to be ∏ p_a — the
        # same call ``wfn_loader.WfnLoader._default_sharding`` makes for its own
        # ``p_band``.  Both default to ``P(None, ('x','y'), None, None)``, so
        # both get px·py and ψ FROM THE LOADER IS ALREADY BAND-PADDED FOR
        # THIS SWEEP: the pad below is a no-op on the production path and
        # exists for callers that build ψ themselves.  That agreement holds
        # only while both derive it here.
        #
        # Not a nicety at production shapes: nb=600 on an 8×8 mesh is
        # 64·9.375, and JAX raises IndivisibleError when the sharded array is
        # CONSTRUCTED rather than degrading (job 7888869).
        self.band_axis = padded_axis(
            int(nb), mesh, name="matrix-element sweep band carrier",
            spec=self.spec_sphere_xy, axis=1)
        self.p_prod = self.band_axis.divisor
        self.nb_logical = self.band_axis.logical
        self.nb = self.band_axis.carrier

    # ψ's resident layout: bands over the WHOLE mesh, all of G per band —
    # the loader's ``band_sphere_spec``.  A band-layout operator runs here
    # (whole bands, local FFT, no redundancy); the sweep all-to-alls to a
    # G-split layout for everything else.
    @property
    def spec_sphere_xy(self) -> P:
        return band_sphere_spec()

    # The output block: m on 'x', n on 'y', a replicated component axis
    # (dipole: 3 Cartesian directions) leading the two band axes.
    def spec_block_for(self, ncomp: int) -> P:
        return P(None, "x", "y") if not ncomp else P(None, None, "x", "y")


# ---------------------------------------------------------------------------
# The operator protocol
# ---------------------------------------------------------------------------

class Operator(NamedTuple):
    """``O ∘ ψ`` plus the normalisation that belongs to it.

    An operator is applied in whichever of the sweep's two layouts makes
    it LOCAL, and names that by which slots it fills (any combination; the
    contributions add):

    ``apply`` — BAND layout, for an operator that needs every G of a band
    at once (the FFT round trip of a local potential).  Called per k,
    inside the sweep's ``shard_map``, on this rank's whole bands:

      psi_n   (1, nb/P, ns, ngkmax) c128 — this rank's bands, all of G
      gvec    (ngkmax, 3) i32  — this k's G table (D10 fixed shape)
      gmask   (ngkmax,)   f64  — 1 on physical G, 0 on pad columns
      bidx    (1, ngkmax) i32 — per-k sphere index (flat box cell per G slot)
      kvec    (3,) f64

    and returns ``(1, nb/P, ns, ngkmax)`` — or, when ``ncomp > 0``,
    ``(1, nb/P, ns, ngkmax, ncomp)``.  The sweep all-to-alls that ket to
    the G-split layout.  Anything transforming must use the device-local
    kernels (``fft_helpers.local_{i,}fftn3``): it already runs per rank.

    ``apply_g`` — G-SPLIT layout, for an operator diagonal in G (T, p,
    Dirac α).  Called per k on this rank's G slab of EVERY band:

      psi     (nb, ns, g_slab) c128, already masked
      gvec    (g_slab, 3) i32;  gmask (g_slab,) f64;  kvec (3,) f64

    returning ``(nb, ns, g_slab[, ncomp])``.  Only ψ crosses the mesh for
    these terms; their ket never does.

    ``coeffs`` + ``couple`` — SEPARABLE, ``O = Σ |β⟩ D ⟨β|`` with a small
    projector count (V_NL and its K-derivatives).  ``coeffs(psi, gvec,
    gmask, kvec, *consts)`` returns a tuple of this slab's partial
    projections, BAND LAST, e.g. ``c[R,s,n] = Σ_{G∈slab} Z*[R,G] ψ[n,s,G]``;
    the sweep psums them over the mesh (``R·ns·nb``, never a G axis) and
    hands ``couple(coef_m, coef_n, *consts)`` the bra block's and the ket
    block's columns, which returns ``(nb_m, nb_n)`` or ``(ncomp, nb_m,
    nb_n)``.  The projectors are built on the slab, so no rank builds a
    whole-G ``Z`` for every k.

    No slot may form a ``(nb, nb)`` over G or gather over bands; the sweep
    owns every collective.

    ``ncomp`` is 0 for a scalar operator (T, V_loc, V_H, V_NL), 3 for
    a Cartesian one (dipole), and 12 for the one packed uniform
    current/contact transaction.  It is not a shape the sweep can infer:
    the sweep has to pick its einsum and its output spec at trace time,
    before it has seen the operator's output.

    ``post`` rides WITH the operator rather than being a sweep argument.
    The factor is part of the operator's own normalisation — the local
    potential's ``sqrt(1/volume)`` closes the same chain as its FFT
    constants — so a caller that picks an operator has already picked its
    normalisation and cannot pair the two up wrongly.  A ``post_scale=``
    argument on the sweep would be one more thing to get right at every
    call site, which is the mistake the SlabIO padding ruling names.
    """
    apply: Callable | None = None
    post: float = 1.0
    ncomp: int = 0
    #: Runtime operands.  The sweep threads them through its own jit and
    #: hands them to ``apply`` after ``kvec``.  Anything CLOSED OVER instead
    #: is a jaxpr CONSTANT, which ties the compiled program to that value —
    #: see :func:`_operator_key`.
    consts: tuple = ()
    #: STRUCTURAL identity for the sweep's jit cache.  See
    #: :func:`_operator_key`; an operator that leaves it empty falls back to
    #: ``id(apply)``, i.e. one lowering per factory call.
    key: tuple = ()
    #: G-split ket (diagonal-in-G terms); see the class docstring.
    apply_g: Callable | None = None
    #: Separable projector terms: slab coefficients and their coupling.
    coeffs: Callable | None = None
    couple: Callable | None = None
    #: Diagonal-in-G weight ``diag_g(gvec, gmask, kvec, *consts)`` -> ``(g_slab,)``
    #: or ``(g_slab, ncomp)``.  Fused onto the small bra panel inside the row-panel
    #: contraction loop so no full ``(K, nb, ns, g_slab, ncomp)`` ket is materialized.
    diag_g: Callable | None = None


def _operator_key(op: "Operator") -> tuple:
    """Structural identity of an operator, for the sweep's jit cache.

    ``id(op.apply)`` is not it.  Every factory call builds a fresh closure,
    so a caller that rebuilds its operator per iteration misses on every
    one and re-traces, re-lowers and re-COMPILES the whole sweep — and
    ``gw.sc_iteration.rebuild_hartree_dft_basis`` rebuilds
    ``local_potential_operator`` once per density-SC step.  The persistent
    compile cache does not cover it either, because V_H changes each step
    and was baked into the module as a ``c128[nx,ny,nz]`` literal (visible
    in the lowered HLO as ``%constant.465``).

    Measured at b600/P=64, three successive sweeps with a fresh operator
    and a perturbed V_H, CACHE-COLD: steady-state 2.394 s/iteration with
    one XLA compile and one permanent ``_KERNEL_CACHE`` entry each, against
    2.167 s with zero of both once the key is structural and V_H rides in
    as an operand (job 7889250, arms ``base:recompile:cold`` and
    ``pat:recompile:cold``).  The cache growth is the more important half:
    it is one live executable plus its baked potential per iteration, for
    the life of the process.

    ``id(vnl_setup)`` inside a key is deliberate and safe: the cache entry
    holds the jitted ``_run``, which holds the operator closure, which
    holds the setup, so the id cannot be recycled onto a different object
    while the entry lives.
    """
    return tuple(op.key) if op.key else (
        'id', id(op.apply), id(op.apply_g), id(op.diag_g),
        id(op.coeffs), id(op.couple))


def kinetic_operator(geom: SweepGeometry, bdot) -> Operator:
    """``T ∘ ψ = |k+G|² ψ`` — diagonal in G, no FFT.

    The reference is ``psp.get_DFT_mtxels._compute_kinetic_k_jit``, which
    masks ``T_G`` (not ψ) and contracts.  Masking the diagonal is
    sufficient and is reproduced exactly here, so the only difference
    between the two routes is the reassociation the band sharding forces
    on the G sum — which is why the gate is 1e-12 relative and not
    bit-identity (numerical-tolerance ruling; D10's ``RTOL_D10``).

    This operator is the skeleton's isolation test: no FFT means a
    failure here is the all-to-all, the slab GEMM or the reduce-scatter,
    never the transform.  Diagonal in G, so it acts on the G slab and its
    ket never crosses the mesh.
    """
    from psp.dft_scalars import kinetic_diagonal

    def op_g(psi, gvec, gmask, kvec, bdot_j):
        T_G = kinetic_diagonal(gvec, kvec, bdot_j, g_mask=gmask)
        return psi * T_G[None, None, :].astype(psi.dtype)

    return Operator(apply_g=op_g, post=1.0,
                    consts=(jnp.asarray(np.asarray(bdot, dtype=np.float64)),),
                    key=('kinetic', geom.ngkmax, geom.ns))


def local_potential_operator(
    geom: SweepGeometry, V_r, *, dirac_vector: bool = False,
) -> Operator:
    """Local scalar ``V`` or Dirac-vector ``sum_i alpha_i A_i`` operator.

    The default is ``V ∘ ψ = F[V(r) F⁻¹ψ]``, term-for-term the normalisation of
    ``psp.get_DFT_mtxels.compute_local_V_k``, so the two agree to
    round-off and the difference is pure reassociation from the sharding.

    ``dirac_vector=True`` consumes ``V_r.shape == (3,nx,ny,nz)`` and applies
    ``F[sum_i alpha_i V_i(r) F⁻¹ψ]`` with the canonical monomial gamma
    tables.  It is the same scatter/IFFT/FFT/gather and the same
    normalisation, not a parallel band-projection implementation.

    BAND layout (``Operator.apply``): the round trip needs every G of a
    band, and the sweep's ``shard_map`` hands this rank whole bands, so the
    transforms are the device-local kernels ``fft_helpers.local_{i,}fftn3``
    — the inner kernels of ``make_sharded_{i,}fftn_3d`` — and no FFT is
    ever distributed.  Only the scatter and the gather touch G, and both
    take their index as a traced operand.

    ``V_r`` is the potential on the FFT grid, replicated.  It rides in as
    an operand (``consts``) because it does not depend on k.
    """
    # THE SHARED NORMALISATION.  Same function the local plan's
    # ``_compute_local_V_k_jit`` calls, so the two agree by construction
    # rather than by hand.  Evaluated ONCE here, at factory-build time and
    # outside any trace, then frozen to Python floats: the constants
    # become jaxpr literals instead of riding through the scan as
    # operands, which is one fewer thing for XLA to keep live per
    # iteration.
    from psp.dft_scalars import local_potential_scalars
    _sc = local_potential_scalars(geom.cell_volume, geom.ngrid)
    scale = float(_sc.scale)
    deltaV = float(_sc.deltaV)
    fft_norm = float(_sc.fft_norm)
    vector = bool(dirac_vector)
    V_r_j = jnp.asarray(V_r, dtype=jnp.complex128)
    if vector:
        if int(geom.ns) != 4:
            raise ValueError(
                "Dirac-vector local potential requires four-component "
                f"bispinors; geom.ns={int(geom.ns)}")
        expected = (3, *tuple(int(s) for s in geom.fft_grid))
        if tuple(int(s) for s in V_r_j.shape) != expected:
            raise ValueError(
                "Dirac-vector local potential must have shape "
                f"{expected}; got {tuple(int(s) for s in V_r_j.shape)}")
        from common.gamma_matrices import gamma_apply, gamma_perm_phase
        alpha_vertices = tuple(gamma_perm_phase(i) for i in (1, 2, 3))
    elif tuple(int(s) for s in V_r_j.shape) != tuple(geom.fft_grid):
        raise ValueError(
            "scalar local potential must have shape "
            f"{tuple(geom.fft_grid)}; got "
            f"{tuple(int(s) for s in V_r_j.shape)}")

    def op(psi_n, gvec, gmask, bidx, kvec, V_r_j):
        del kvec
        plan = active_sphere_plan(geom.fft_grid) or SphereBoxPlan.full(geom.fft_grid)
        if vector:
            def _apply_v(psi_r):
                phi_r = jnp.zeros_like(psi_r)
                for i, (perm, phase) in enumerate(alpha_vertices):
                    phi_r = phi_r + V_r_j[i] * gamma_apply(
                        psi_r, perm, phase, axis=2)
                return phi_r
        else:
            def _apply_v(psi_r):
                return psi_r * V_r_j
        out = plan.apply_realspace_op(
            psi_n, _apply_v,
            sphere_index=bidx,
            Gx=gvec[:, 0], Gy=gvec[:, 1], Gz=gvec[:, 2],
            norm="ortho", mesh=geom.mesh,
            in_scale=scale, out_scale=deltaV * fft_norm,
        )
        return out * gmask[None, None, None, :].astype(out.dtype)

    # V(r) rides in as an OPERAND, not as a closed-over constant.  It is the
    # only input of this operator that moves between calls, and baking it
    # ties one compiled sweep to one V_H — a full lowering per density-SC
    # step (:func:`_operator_key`).  The scalars above stay literals: they
    # are functions of the geometry and do not move.
    key = (('local_potential', 'dirac_vector', geom.fft_grid, geom.ngkmax,
            geom.ns, scale, deltaV, fft_norm,
            tuple(int(d) for d in V_r_j.shape))
           if vector else
           # Preserve the historical scalar cache key byte-for-byte: adding
           # this feature must not invalidate every Vloc/VH executable.
           ('local_potential', geom.fft_grid, geom.ngkmax, geom.ns,
            scale, deltaV, fft_norm,
            tuple(int(d) for d in V_r_j.shape)))
    return Operator(apply=op, post=float(_sc.post), consts=(V_r_j,), key=key)


def four_current_potential_operator(
    geom: SweepGeometry, V_scalar_r, V_vector_r, *, charge_nspinor: int,
) -> Operator:
    """Pack scalar ``V_H`` and ``sum_i alpha_i A_i`` into one FFT sweep.

    The returned two components are separate matrix elements, not their sum:
    component 0 is the scalar charge Hartree and component 1 is the spatial
    Dirac-current Hartree.  They share the sphere scatter, inverse FFT, ket
    all-to-all and slab contraction.  The forward FFT is batched over the two
    outputs, preserving the decomposition required by ``sigma_mnk.h5``.

    ``charge_nspinor`` applies only to component 0.  This is load-bearing for
    the Pauli-reference model: the full four-spinor carries the current, while
    the scalar charge uses its leading source-WFN components.  Zeroing the
    scalar operator ket outside that block is algebraically identical to
    slicing both bra and ket because those output spinor rows are exact zero.
    """
    from common.gamma_matrices import gamma_apply, gamma_perm_phase
    from psp.dft_scalars import local_potential_scalars

    if int(geom.ns) != 4:
        raise ValueError(
            "four-current local potential requires four-component "
            f"bispinors; geom.ns={int(geom.ns)}")
    charge_ns = int(charge_nspinor)
    if not 0 < charge_ns <= 4:
        raise ValueError(
            "four-current charge_nspinor must be in [1,4]; got "
            f"{charge_nspinor}")
    grid = tuple(int(s) for s in geom.fft_grid)
    V0 = jnp.asarray(V_scalar_r, dtype=jnp.complex128)
    V1 = jnp.asarray(V_vector_r, dtype=jnp.complex128)
    if tuple(int(s) for s in V0.shape) != grid:
        raise ValueError(
            f"scalar four-current potential must have shape {grid}; got "
            f"{tuple(int(s) for s in V0.shape)}")
    if tuple(int(s) for s in V1.shape) != (3, *grid):
        raise ValueError(
            "spatial four-current potential must have shape "
            f"{(3, *grid)}; got {tuple(int(s) for s in V1.shape)}")

    scalars = local_potential_scalars(geom.cell_volume, geom.ngrid)
    scale = float(scalars.scale)
    fft_scale = float(scalars.deltaV * scalars.fft_norm)
    alpha_vertices = tuple(gamma_perm_phase(i) for i in (1, 2, 3))
    charge_mask = jnp.asarray(
        np.arange(4) < charge_ns, dtype=jnp.complex128).reshape(
            1, 1, 4, 1, 1, 1)

    def op(psi_n, gvec, gmask, bidx, kvec, V0, V1):
        del kvec
        plan = active_sphere_plan(geom.fft_grid) or SphereBoxPlan.full(geom.fft_grid)

        def _apply_4c(psi_r):
            phi_scalar = psi_r * charge_mask * V0
            phi_vector = jnp.zeros_like(psi_r)
            for i, (perm, phase) in enumerate(alpha_vertices):
                phi_vector = phi_vector + V1[i] * gamma_apply(
                    psi_r, perm, phase, axis=2)
            # (component, k, band, spinor, x, y, z): one batched forward FFT.
            return jnp.stack((phi_scalar, phi_vector), axis=0)

        out = plan.apply_realspace_op(
            psi_n, _apply_4c,
            sphere_index=bidx,
            Gx=gvec[:, 0], Gy=gvec[:, 1], Gz=gvec[:, 2],
            norm="ortho", mesh=geom.mesh,
            in_scale=scale, out_scale=fft_scale,
        )
        out = jnp.moveaxis(out, 0, -1)
        return out * gmask[None, None, None, :, None].astype(out.dtype)

    return Operator(
        apply=op, post=float(scalars.post), ncomp=2, consts=(V0, V1),
        key=("four_current_local_potential", grid, geom.ngkmax, geom.ns,
             charge_ns, scale, fft_scale))


def axis_function_operator(
    geom: SweepGeometry, *, axis: int, coefficients, key: tuple,
) -> Operator:
    """A function ``F(f_a)`` of ONE fractional coordinate, applied in G
    space by its Fourier coefficients.

    ``F(f) = sum_g K(g) e^{2 pi i g f}`` multiplies a wavefunction as
    ``(F psi)(G) = sum_g K(g) psi(G - g e_a)``: a Toeplitz product along the
    box's ``a`` axis on the UNWRAPPED integer ``G_a`` difference, with no FFT
    and no grid sample (a sampled ``F`` aliases a slowly decaying tail into
    the pair densities).  ``coefficients(g)`` maps an integer array to
    ``K(g)``; ``key`` is the operator's structural identity for the sweep's
    jit cache (:func:`_operator_key`).  ``post = 1``: ``psi(G)`` is
    normalised on the sphere, so the block is ``<m| F |n>``.

    BAND layout (``Operator.apply``): the Toeplitz acts along one FFT axis
    of this rank's whole bands inside the sweep's ``shard_map``, so it is
    rank-local by construction.
    """
    a = int(axis)
    if a not in (0, 1, 2):
        raise ValueError(f"axis must be 0, 1 or 2; got {axis}")
    n = int(geom.fft_grid[a])
    g_of_index = np.fft.fftfreq(n, 1.0 / n).astype(np.int64)     # box order
    diff = g_of_index[:, None] - g_of_index[None, :]             # G_a(i) - G_a(j)
    M_j = jnp.asarray(np.asarray(coefficients(diff), dtype=np.complex128))
    box_axis = 3 + a                                             # (1, nb, ns, x, y, z)

    def op(psi_n, gvec, gmask, bidx, kvec, M):
        del kvec
        box = _box_kernel(psi_n, bidx, fft_grid=geom.fft_grid)
        moved = jnp.moveaxis(box, box_axis, -1)
        phi = jnp.moveaxis(
            jnp.einsum("...j,ij->...i", moved, M, optimize=True),
            -1, box_axis)
        out = phi[..., gvec[:, 0], gvec[:, 1], gvec[:, 2]]
        return out * gmask[None, None, None, :].astype(out.dtype)

    return Operator(apply=op, post=1.0, consts=(M_j,),
                    key=(*tuple(key), geom.fft_grid, geom.ngkmax, geom.ns, a))


def collapsed_position_operator(
    geom: SweepGeometry, *, axis: int, center: float,
) -> Operator:
    """``zeta_a = 2 pi wrap(f_a - f_a^0)``, the position conjugate to a
    COLLAPSED reduced k axis, as an :func:`axis_function_operator`.

    The sawtooth has the series ``sum_{g != 0} i (-1)^g / g e^{2 pi i g x}``,
    so ``K(g) = i (-1)^g e^{-2 pi i g f_a^0} / g``.  Its branch cut sits half
    a cell from ``center`` ``f_a^0``, at the centre of the largest vacuum gap
    (``common.parallel_transport.collapsed_axis_center``).  The block is
    ``<m| zeta_a |n>``, dimensionless: the ``a`` component of the
    reduced-coordinate Berry connection.
    """
    c = float(center)

    def sawtooth(g):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(
                g != 0,
                1.0j * ((-1.0) ** g) * np.exp(-2.0j * np.pi * g * c)
                / np.where(g != 0, g, 1),
                0.0 + 0.0j)

    return axis_function_operator(
        geom, axis=axis, coefficients=sawtooth,
        key=('collapsed_position', round(c, 12)))


def axis_window_operator(
    geom: SweepGeometry, *, axis: int, center: float, width: float,
) -> Operator:
    """The indicator of ``|wrap(f_a - center)| < width / 2`` as an
    :func:`axis_function_operator`: ``<n| chi |n>`` is the fraction of band
    ``n``'s density inside that slab of the cell.  The producer's probe of
    the density at a collapsed axis's branch cut.
    """
    c, w = float(center), float(width)
    if not 0.0 < w <= 1.0:
        raise ValueError(f"window width must be in (0, 1]; got {width}")

    def window(g):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(
                g != 0,
                np.exp(-2.0j * np.pi * g * c) * np.sin(np.pi * g * w)
                / (np.pi * np.where(g != 0, g, 1)),
                w + 0.0j)

    return axis_function_operator(
        geom, axis=axis, coefficients=window,
        key=('axis_window', round(c, 12), round(w, 12)))


def _ket(psi_n, gmask):
    """The scan's ``(1, nb, ns, ngkmax)`` ket as the ``(nb, ns, nG)`` the
    ``psp`` apply-to-ket kernels take, masked on the D10 pad columns.

    The mask has to reach ψ for the projector operators, not just the
    diagonal: ``Z`` (and ``dZ``) are FINITE on a pad column — they are
    evaluated at ``K = kvec`` there, not at a zero form factor — so an
    unmasked ket adds ``ngkmax - ngk`` spurious projector overlaps.
    ``psp.dft_operators.vnl_matrix_from_kdata`` documents the same rule
    for the local plan and satisfies it the same way.

    The leading k axis is singleton, so dropping it moves the band axis
    from 1 to 0 without moving any data.  It runs on this rank's own bands
    inside the sweep's ``shard_map``; the sweep owns every collective.
    """
    psi = psi_n[0]
    return psi * gmask[None, None, :].astype(psi.dtype)


def _pad_spinor(x, ns: int):
    """Zero-fill a ``(..., nb, ns_op, nG)`` operator output back to ``ns``.

    ``E_super`` is built at the FILE's ``nspinor``; a bispinor ψ carries
    4 components, of which V_NL acts on the first 2.  The local plan
    handles this by slicing BOTH sides of the matrix element
    (``dft_operators.vnl_matrix_from_kdata``).  The sweep cannot: the m
    side is shared by every operator in a sum, so it is the ket that is
    padded back.  The two are identical because the pad rows are exact
    zeros — ``Σ_s conj(ψ_m,s)(Oψ)_{n,s}`` then runs over ``s < ns_op``
    either way.
    """
    have = int(x.shape[-2])
    if have == ns:
        return x
    pad = [(0, 0)] * x.ndim
    pad[-2] = (0, ns - have)
    return jnp.pad(x, tuple(pad))


def _make_vnl_velocity_separable(geom: SweepGeometry, vnl_setup, *, scale=None):
    """Build shared separable ``(coeffs, couple)`` slots for ``∂V_NL/∂K_cart``.

    Uses:
    - ONE fused ``[Z, dZ]`` projection ZGEMM returning a single stacked
      ``(4, R, ns_e, nb)`` leaf (1 collective per k-tile instead of 2);
    - Sparse real/spin-diagonal/m-diagonal ``CompactVNLCoupling``;
    - Hermitian ``T + ppermute(T, transpose)†`` on square meshes (``px == py``),
      halving coupling and band-pair GEMMs.
    """
    from psp import vnl_ops

    ns_e = vnl_ops.coupling_nspinor(vnl_setup)
    coupling = vnl_ops.preferred_coupling(vnl_setup)
    px, py = int(geom.mesh.shape["x"]), int(geom.mesh.shape["y"])
    is_herm = isinstance(coupling, vnl_ops.CompactVNLCoupling) and coupling.is_hermitian
    use_herm = (px == py) and is_herm
    transpose_perm = (
        [(y * px + x, x * px + y) for x in range(px) for y in range(px)]
        if (use_herm and px > 1) else None
    )

    def coeffs(psi, gvec, gmask, kvec, *_unused_consts):
        del gmask, _unused_consts          # ψ arrives masked
        return (vnl_ops.projector_coefficients_stacked_chunked(
            psi[:, :ns_e], kvec, gvec, vnl_setup),)

    def couple(bra, ket, *_unused_consts):
        del _unused_consts
        if use_herm and int(bra[0].shape[-1]) == int(ket[0].shape[-1]):
            T = vnl_ops.vnl_velocity_half_block_from_stacked(
                bra[0], ket[0], coupling)
            T_other = (T if transpose_perm is None
                       else jax.lax.ppermute(T, ("x", "y"), transpose_perm))
            out = T + jnp.conj(jnp.swapaxes(T_other, -1, -2))
        else:
            out = vnl_ops.vnl_velocity_block_from_stacked(
                bra[0], ket[0], coupling)
        if scale is not None:
            out = out * scale.astype(out.real.dtype)
        return out

    return dict(coeffs=coeffs, couple=couple)


def vnl_and_velocity_separable(geom: SweepGeometry, vnl_setup) -> Operator:
    """Packed 4-component separable operator ``[V_NL, dV_NL/dK_x, dV_NL/dK_y, dV_NL/dK_z]``.

    Shares ONE stacked ``[Z, dZ]`` projector build, ONE ``[Z, dZ]† @ psi``
    ZGEMM, and ONE collective reduction to produce both ``<m|V_NL|n>`` (slot 0)
    and ``<m|dV_NL/dK_cart|n>`` (slots 1..3) when ``nb_kin == nb_head``.
    """
    from psp import vnl_ops

    ns_e = vnl_ops.coupling_nspinor(vnl_setup)
    coupling = vnl_ops.preferred_coupling(vnl_setup)
    px, py = int(geom.mesh.shape["x"]), int(geom.mesh.shape["y"])
    is_herm = isinstance(coupling, vnl_ops.CompactVNLCoupling) and coupling.is_hermitian
    use_herm = (px == py) and is_herm
    transpose_perm = (
        [(y * px + x, x * px + y) for x in range(px) for y in range(px)]
        if (use_herm and px > 1) else None
    )

    def coeffs(psi, gvec, gmask, kvec):
        del gmask
        return (vnl_ops.projector_coefficients_stacked_chunked(
            psi[:, :ns_e], kvec, gvec, vnl_setup),)

    def couple(bra, ket):
        vnl_0 = vnl_ops.vnl_block_from_coefficients(
            bra[0][0], ket[0][0], coupling)
        if use_herm and int(bra[0].shape[-1]) == int(ket[0].shape[-1]):
            T = vnl_ops.vnl_velocity_half_block_from_stacked(
                bra[0], ket[0], coupling)
            T_other = (T if transpose_perm is None
                       else jax.lax.ppermute(T, ("x", "y"), transpose_perm))
            vel_3 = T + jnp.conj(jnp.swapaxes(T_other, -1, -2))
        else:
            vel_3 = vnl_ops.vnl_velocity_block_from_stacked(
                bra[0], ket[0], coupling)
        return jnp.concatenate((vnl_0[None, :, :], vel_3), axis=0)

    return Operator(
        coeffs=coeffs,
        couple=couple,
        post=1.0,
        ncomp=4,
        key=("vnl_and_velocity", geom.ngkmax, geom.ns, id(vnl_setup)),
    )


def vnl_operator(geom: SweepGeometry, vnl_setup) -> Operator:
    """``⟨m|V_NL|n⟩ = Σ c*_m E c_n`` with ``c = Z† ψ`` — SEPARABLE.

    V_NL is ``Z E Z†`` with a projector count ``R`` far below ``nb·ns``, so
    it never needs a G-space ket: each rank projects its G slab of every
    band onto the projectors built ON THAT SLAB (``c`` partial, ``R·ns·nb``),
    the sweep reduces the partials, and the bra and ket blocks couple through
    ``E`` (:func:`psp.vnl_ops.vnl_block_from_coefficients`).
    """
    from psp import vnl_ops

    ns_e = vnl_ops.coupling_nspinor(vnl_setup)
    coupling = vnl_ops.preferred_coupling(vnl_setup)

    def coeffs(psi, gvec, gmask, kvec):
        del gmask                      # ψ arrives masked
        c = vnl_ops.projector_coefficients_chunked(
            psi[:, :ns_e], kvec, gvec, vnl_setup)
        return (c,)

    def couple(bra, ket):
        return vnl_ops.vnl_block_from_coefficients(
            bra[0], ket[0], coupling)

    return Operator(coeffs=coeffs, couple=couple, post=1.0,
                    key=('vnl', geom.ngkmax, geom.ns, id(vnl_setup)))


def dipole_operator(geom: SweepGeometry, *, bvec, blat,
                    vnl_setup=None, hubbard=None) -> Operator:
    """``v ∘ ψ = 2(k+G)_cart ψ + (∂V_NL/∂K_cart) ψ [+ (∂V_U/∂K_cart) ψ]``.

    THREE components: the band velocity ``v = ∂H_k/∂k = i[H, r] =
    p + i[V_NL, r]`` of the DFT Hamiltonian, the one operator ``dipole.h5``
    stores.  ``hubbard`` (a ``psp.hubbard_ops.HubbardSetup``) adds
    the DFT+U commutator ``i[V_U, r]`` for a QE ortho-atomic DFT+U mean
    field, through ``hubbard_ops.apply_hubbard_velocity_to_ket`` -- the same
    band-local projector apply as V_NL (atomic rows replicated,
    ``4·N_atwfc·ngkmax·16`` B per k: 204 MB on VI3 12x12, a sixth of V_NL's
    Z/dZ), so ψ stays band-sharded and nothing ``(nb, nb)`` is formed.
    ``None`` (every non-DFT+U deck) executes the pre-Hubbard operator
    literally.

    No velocity physics is written here: ``p`` is
    ``dft_operators.apply_kinetic_velocity_to_ket`` applied on the G slab
    (diagonal in G, so only ψ crosses the mesh), and the nonlocal term is the
    SEPARABLE ``(dc)† E c + c† E dc`` of
    ``vnl_ops.vnl_velocity_block_from_coefficients`` — the bra contraction
    of ``vnl_ops.apply_vnl_velocity_to_ket`` — on projections the sweep
    reduces over the mesh (see :func:`vnl_operator`).  It is added to ``p``
    as ``∂V_NL,k/∂k`` since ``∂_k O_k = i[O, r]_k``.

    ``vnl_setup=None`` reproduces ``--skip-vnl`` (p̂ only, a different
    operator that matches BerkeleyGW's ``use_momentum``).

    The component axis of ``p``'s ket is moved to the END, where the
    sweep's contraction expects it.

    Measured on the si_bigcond_prep mean field (nval 8 / ncond 92 /
    nband 100) against BerkeleyGW's own stored q → 0 head at all 265 CD
    frequencies: eps00(0) 24.2208 vs BerkeleyGW 24.2205 and omega_p
    18.101 eV for both; ``p`` alone gives 27.8686 (+15.06 %).
    ``gw.mpa.head_dipole.head_fsum_from_transitions`` carries the f-sum
    saturations.  The per-(ψ, G-list) projector contraction reproduces
    Quantum ESPRESSO to ~10 significant figures.
    """
    B = jnp.asarray(np.asarray(bvec, dtype=np.float64) * float(blat),
                    dtype=jnp.float64)

    def diag_p(gvec, gmask, kvec, B):
        # p = 2(k+G)_cart: diagonal in G, fused onto the small bra panel inside
        # the row-panel contraction loop (zero full-band (nb, ns, g_slab, 3) ket).
        K_cart = (gvec.astype(jnp.float64) + kvec[None, :]) @ B
        return (2.0 * K_cart) * gmask[:, None]

    separable = (
        _make_vnl_velocity_separable(geom, vnl_setup)
        if vnl_setup is not None else {}
    )

    hub = {}
    if hubbard is not None:
        from psp.hubbard_ops import apply_hubbard_velocity_to_ket

        def op_u(psi_n, gvec, gmask, bidx, kvec, B):
            # i[r, V_U] on the band layout: the Loewdin rows need the whole
            # G sphere of each band, which a G slab does not hold.  Summed on
            # the two Pauli components, then one spinor pad.
            del bidx, B
            psi = _ket(psi_n, gmask)
            v_u = apply_hubbard_velocity_to_ket(
                psi[:, :2], kvec, gvec, gmask, hubbard)
            return jnp.moveaxis(_pad_spinor(v_u, int(psi.shape[1])), 0, -1)[None]

        hub = dict(apply=op_u)

    return Operator(diag_g=diag_p, post=1.0, ncomp=3, consts=(B,),
                    key=('dipole', geom.ngkmax, geom.ns, float(blat),
                         None if vnl_setup is None else id(vnl_setup))
                    + (() if hubbard is None else (('hubbard', id(hubbard)),)),
                    **separable, **hub)


def vnl_velocity_operator(geom: SweepGeometry, *,
                          vnl_setup=None, hubbard=None) -> Operator:
    """Nonlocal-only velocity ``∂V_NL/∂K_cart [+ ∂V_U/∂K_cart]`` (NO kinetic ``p``).

    Pairs with a kinetic-only ``dipole_operator(..., vnl_setup=None, hubbard=None)``
    in ONE :func:`sweep_matrix_elements` call so callers needing BOTH ``v = p + v_NL``
    and ``p`` (default ``dipole.h5`` + ``parallel_transport``) execute the kinetic
    ``p`` GEMM and reduce-scatter ONCE instead of twice.
    """
    from psp import vnl_ops

    if vnl_setup is None and hubbard is None:
        raise ValueError("vnl_velocity_operator requires at least one of vnl_setup or hubbard")

    separable = (
        _make_vnl_velocity_separable(geom, vnl_setup)
        if vnl_setup is not None else {}
    )

    hub = {}
    if hubbard is not None:
        from psp.hubbard_ops import apply_hubbard_velocity_to_ket

        def op_u(psi_n, gvec, gmask, bidx, kvec):
            del bidx
            psi = _ket(psi_n, gmask)
            v_u = apply_hubbard_velocity_to_ket(
                psi[:, :2], kvec, gvec, gmask, hubbard)
            return jnp.moveaxis(_pad_spinor(v_u, int(psi.shape[1])), 0, -1)[None]

        hub = dict(apply=op_u)

    return Operator(post=1.0, ncomp=3, consts=(),
                    key=('vnl_velocity', geom.ngkmax, geom.ns,
                         None if vnl_setup is None else id(vnl_setup))
                    + (() if hubbard is None else (('hubbard', id(hubbard)),)),
                    **separable, **hub)


class UniformGaugeCurrentMatrixElements(NamedTuple):
    r"""Band-sharded uniform current action without unrelated response jets.

    This is a component-selection view of :func:`uniform_gauge_operator`, not
    a second current implementation.  It exists for Hall consumers, which
    need only ``Gamma_raw`` and the exact Hamiltonian/operator fingerprint;
    retaining the contact for that terminal three-number
    reduction is prohibitive on a production band manifold.
    """

    gamma_raw: jax.Array
    hamiltonian_config_operator_fingerprint: str


def uniform_gauge_operator(geom: SweepGeometry, *, bvec, blat,
                           vnl_setup,
                           include_contact: bool = True,
                           kinetic_balance_lift: str) -> Operator:
    r"""One apply-to-ket owner for current and exact uniform contact.

    The first three packed components are

    ``Gamma_i = alpha_i + (alpha_FS/2) dV_NL/dK_i``

    on the kinetic-balance bispinor: the same nonlocal velocity as
    ``dipole.h5``'s :func:`dipole_operator`.  Contracting the ``alpha_i`` term with
    that bispinor is identically ``(alpha_FS/2) dT/dK_i``; no second
    sigma.p spelling is introduced here.  With ``include_contact=True``
    (the default), the final nine components are

    ``Lambda_ab = (alpha_FS/2) d2(T + V_NL)/dK_a dK_b``.

    Kinetic contact comes from :mod:`psp.dft_operators`; the exact-origin,
    row/G-bounded VNL current and contact come from :mod:`psp.vnl_ops`.
    Everything is evaluated inside one :func:`sweep_matrix_elements` scan,
    so the ψ all-to-all and projector coefficient pass are not paid by
    separate current/contact drivers.

    ``kinetic_balance_lift`` names the representation already carried by
    ``psi_n`` and must be the current carrier, the raw kinetic-balance lift
    (``common.four_current_model``); it has no default.  On that lift
    ``psi_4[:, :2]`` is exactly ``psi_L``, the ket the V_NL derivative acts
    on.  The vertex is the q = 0 (long-wavelength)
    velocity operator by design; no k/q-dependent nonlocal current vertex
    is planned.

    These are explicit vertex derivatives only.  They do not include
    eigenstate, energy, occupation, or response-weight derivatives and are
    not by themselves a generalized long-wave response.
    """
    if int(geom.ns) != 4:
        raise ValueError(
            "uniform_gauge_operator requires the canonical four-component "
            f"kinetic-balance WFN carrier; geom.ns={int(geom.ns)}")
    if vnl_setup is None:
        raise ValueError(
            "uniform_gauge_operator requires the canonical VNLSetup; a "
            "kinetic-only transaction cannot certify pseudopotential current")
    if int(vnl_setup.nspinor) != 2:
        raise ValueError(
            "uniform_gauge_operator requires a two-component Pauli VNLSetup; "
            f"got nspinor={int(vnl_setup.nspinor)}")
    contact_enabled = bool(include_contact)
    if contact_enabled and vnl_setup.Gpp_table is None:
        raise ValueError(
            "uniform_gauge_operator requires VNLSetup built with "
            "compute_contact=True")

    from common.bispinor_init import (
        HALFALPHA,
        RAW_KINETIC_BALANCE_LIFT,
        kinetic_balance_lift_provenance,
    )
    from common.gamma_matrices import gamma_apply, gamma_perm_phase
    from psp.dft_operators import apply_kinetic_contact_to_ket
    from psp import vnl_ops

    B_host = np.asarray(bvec, dtype=np.float64) * float(blat)
    if not np.array_equal(B_host, np.asarray(vnl_setup.B, dtype=np.float64)):
        raise ValueError(
            "uniform_gauge_operator reciprocal lattice differs from the "
            "VNLSetup used to differentiate the Hamiltonian")
    alpha_vertices = tuple(gamma_perm_phase(i) for i in (1, 2, 3))
    halfalpha = jnp.asarray(HALFALPHA, dtype=jnp.float64)
    lift_mode = str(kinetic_balance_lift).strip().lower()
    kinetic_balance_lift_provenance(lift_mode)
    if lift_mode != RAW_KINETIC_BALANCE_LIFT:
        raise ValueError(
            "uniform_gauge_operator is a current vertex and takes the raw "
            "kinetic-balance lift (common.four_current_model); got "
            f"kinetic_balance_lift={kinetic_balance_lift!r}")

    operator_key = (
        ("uniform_gauge_current_contact" if contact_enabled
         else "uniform_gauge_current_sep"), geom.ngkmax, geom.ns,
        float(blat), id(vnl_setup))

    if not contact_enabled:
        # Separable G-split path: alpha_i acts directly on the G-slab (zero ket
        # all-to-all), while (alpha_FS/2) dV_NL/dK_i uses the slab-local
        # separable coeffs/couple path on psi[:, :2] (zero 2->4 zero-padding,
        # zero P× full-ngkmax Z/dZ replication, Hermitian T + ppermute(T)†).
        def op_g(psi, gvec, gmask, kvec):
            del gvec, gmask, kvec
            return jnp.stack([
                gamma_apply(psi, perm, phase, axis=1)
                for perm, phase in alpha_vertices
            ], axis=-1)

        separable = _make_vnl_velocity_separable(
            geom, vnl_setup, scale=halfalpha)
        return Operator(
            apply_g=op_g, post=1.0, ncomp=3, key=operator_key,
            **separable)

    def op(psi_n, gvec, gmask, bidx, kvec):
        del bidx
        psi_4 = _ket(psi_n, gmask)
        psi_L = psi_4[:, :2, :]

        # The alpha matrices are the incumbent monomial gamma owner.  The
        # input was lifted by WfnLoader through bispinor_init.lift_to_4spinor,
        # so this contraction consumes (rather than reimplements) sigma.p.
        gamma_kin = jnp.stack([
            gamma_apply(psi_4, perm, phase, axis=1)
            for perm, phase in alpha_vertices
        ], axis=0)

        vnl = vnl_ops.apply_uniform_vnl_derivatives_to_ket(
            psi_L, gvec, kvec, vnl_setup, gmask,
            compute_contact=True)
        gamma_vnl = _pad_spinor(
            halfalpha.astype(psi_4.real.dtype)
            * vnl.gamma_cart_ket,
            int(psi_4.shape[1]))
        gamma = gamma_kin + gamma_vnl

        lambda_kin = apply_kinetic_contact_to_ket(psi_L)
        lambda_large = halfalpha.astype(psi_4.real.dtype) * (
            lambda_kin + vnl.lambda_cart_ket)
        contact = _pad_spinor(lambda_large, int(psi_4.shape[1]))
        packed = jnp.concatenate(
            (gamma, contact.reshape(9, *contact.shape[2:])), axis=0)
        return jnp.moveaxis(packed, 0, -1)[None]

    return Operator(
        apply=op, post=1.0, ncomp=12, key=operator_key)


def _gauge_hamiltonian_operator_fingerprint(
    *, wfn, vnl_setup, band_start: int, band_stop: int,
    geom: SweepGeometry,
    kinetic_balance_lift: str,
) -> str:
    """Compose the one uniform Hamiltonian operator identity.

    This is the exact grammar historically in the complete uniform-gauge
    sweep, moved without changing a byte; the one caller is
    :func:`sweep_uniform_current_matrix_elements`.
    """
    start, stop = int(band_start), int(band_stop)
    vnl_fingerprint = str(
        getattr(vnl_setup, "uniform_gauge_fingerprint", "")).strip()
    if (not vnl_fingerprint.startswith("sha256:")
            or len(vnl_fingerprint) != len("sha256:") + 64
            or any(c not in "0123456789abcdef"
                   for c in vnl_fingerprint[7:])):
        raise ValueError(
            "gauge-current transaction requires the canonical VNLSetup "
            "content fingerprint; rebuild it with build_vnl_setup(..., "
            "compute_contact=True)")

    import hashlib
    from common.bispinor_init import kinetic_balance_lift_provenance
    from common.parallel_transport import (
        WFN_FINGERPRINT_SCHEME, fingerprint_update_value, wfn_fingerprint)
    from psp import vnl_ops

    lift_mode = str(kinetic_balance_lift).strip().lower()
    lift_provenance = kinetic_balance_lift_provenance(lift_mode)

    digest = hashlib.sha256()
    digest.update(b"lorrax.uniform_gauge_operator/v1\0")
    for label, value in (
        ("wfn_scheme", WFN_FINGERPRINT_SCHEME),
        ("wfn", wfn_fingerprint(wfn)),
        ("vnl", vnl_fingerprint),
        ("vnl_gauge_path", vnl_ops.ICL_STRAIGHT_GAUGE_PATH),
        ("kinetic_balance", lift_provenance),
        ("band_interval", f"{start}:{stop}"),
        ("nk", str(int(geom.nk))),
        ("cell_volume", float(geom.cell_volume).hex()),
    ):
        fingerprint_update_value(digest, label, value)
    return "sha256:" + digest.hexdigest()


def _uniform_gauge_sweep_fingerprint(
    *, wfn, vnl_setup, band_start: int, band_stop: int,
    geom: SweepGeometry,
    kinetic_balance_lift: str,
) -> str:
    """Validate one uniform sweep manifold and return its sole identity."""
    start, stop = int(band_start), int(band_stop)
    if start < 0 or stop <= start or stop > int(wfn.nbands):
        raise ValueError(
            "uniform gauge band interval must satisfy "
            f"0 <= start < stop <= WFN.nbands; got [{start},{stop})")
    if stop - start != int(geom.nb_logical):
        raise ValueError(
            "uniform gauge band interval does not match SweepGeometry: "
            f"[{start},{stop}) vs nb_logical={int(geom.nb_logical)}")
    return _gauge_hamiltonian_operator_fingerprint(
        wfn=wfn, vnl_setup=vnl_setup, band_start=start, band_stop=stop,
        geom=geom, kinetic_balance_lift=kinetic_balance_lift)


def sweep_uniform_current_matrix_elements(
    psi_G,
    *,
    wfn,
    band_start: int,
    band_stop: int,
    geom: SweepGeometry,
    bvec,
    blat,
    vnl_setup,
    gvecs,
    gmask,
    box_index,
    kvecs,
    use_scan: bool = True,
    kinetic_balance_lift: str,
    room_bytes: float | int | None = None,
    stage_plan=None,
) -> UniformGaugeCurrentMatrixElements:
    """Select only ``Gamma_raw`` from the canonical uniform-gauge sweep.

    The operator closure, band-layout VNL action and fingerprint owner
    are :func:`_uniform_gauge_operator_identity` and its siblings; this is
    now their ONLY caller (the complete sweep that produced the contact
    was deleted on 2026-09-02, unreachable from any production path).  A Hall-only producer does not retain contact/response
    matrices that it cannot consume.
    """
    fingerprint = _uniform_gauge_sweep_fingerprint(
        wfn=wfn, vnl_setup=vnl_setup, band_start=band_start,
        band_stop=band_stop, geom=geom,
        kinetic_balance_lift=kinetic_balance_lift)
    gamma_raw = sweep_matrix_elements(
        psi_G,
        geom=geom,
        operator=uniform_gauge_operator(
            geom, bvec=bvec, blat=blat, vnl_setup=vnl_setup,
            include_contact=False,
            kinetic_balance_lift=kinetic_balance_lift),
        gvecs=gvecs,
        gmask=gmask,
        box_index=box_index,
        kvecs=kvecs,
        use_scan=use_scan,
        room_bytes=room_bytes,
        stage_plan=stage_plan,
    )
    return UniformGaugeCurrentMatrixElements(
        gamma_raw=gamma_raw,
        hamiltonian_config_operator_fingerprint=fingerprint)


def sum_operators(*ops: Operator) -> Operator:
    """``(O₁ + O₂ + …) ∘ ψ`` — one sweep, one all-to-all, one reduction.

    ``⟨m|T+V_loc+V_NL|n⟩`` is ONE matrix element, so it is one sweep.  Each
    slot sums over the terms that fill it: band-layout kets add before
    their all-to-all, G-split kets add before the slab GEMM, and separable
    terms keep their own projections (concatenated into one psum) and add
    their coupled blocks.  So T+V_loc+V_NL moves ψ and V_loc ψ once and
    runs one GEMM, where three sweeps would pay all of it three times.

    Each term's ``post`` is folded into its own contribution, which is
    what lets operators with different normalisations (the local
    potential's ``sqrt(1/Ω)``, the others 1) share one contraction.
    Algebraically identical, since the contraction is linear; numerically
    one scalar multiply moves from after the G sum to before it, ~1 ulp.
    """
    if not ops:
        raise ValueError("sum_operators: at least one operator required")
    ncomp = int(ops[0].ncomp)
    bad = [i for i, o in enumerate(ops) if int(o.ncomp) != ncomp]
    if bad:
        raise ValueError(
            f"sum_operators: operands disagree on ncomp — operand 0 has "
            f"{ncomp}, operands {bad} do not.  A scalar and a Cartesian "
            f"operator do not add.")

    # Each term keeps its OWN consts; the sum concatenates them and hands
    # every term back its own span, so one operand list serves the sweep and
    # no term learns anything about its neighbours.
    spans, off = [], 0
    for o in ops:
        spans.append((off, off + len(o.consts)))
        off += len(o.consts)
    all_consts = tuple(c for o in ops for c in o.consts)

    def _scaled(o, x):
        return x if o.post == 1.0 else x * o.post

    def _ket_sum(slot):
        terms = [(span, o) for span, o in zip(spans, ops)
                 if getattr(o, slot) is not None]
        if not terms:
            return None

        def summed(*args):
            # (layout operands..., *all_consts): split at the consts.
            cut = len(args) - len(all_consts)
            head, cs = args[:cut], args[cut:]
            acc = None
            for (a, b), o in terms:
                t = _scaled(o, getattr(o, slot)(*head, *cs[a:b]))
                acc = t if acc is None else acc + t
            return acc
        return summed

    sep = [(span, o) for span, o in zip(spans, ops) if o.coeffs is not None]
    coeffs = couple = None
    if sep:
        def coeffs(psi, gvec, gmask, kvec, *cs):
            return tuple(o.coeffs(psi, gvec, gmask, kvec, *cs[a:b])
                         for (a, b), o in sep)

        def couple(bra, ket, *cs):
            acc = None
            for i, ((a, b), o) in enumerate(sep):
                t = _scaled(o, o.couple(bra[i], ket[i], *cs[a:b]))
                acc = t if acc is None else acc + t
            return acc

    return Operator(apply=_ket_sum('apply'), apply_g=_ket_sum('apply_g'),
                    diag_g=_ket_sum('diag_g'),
                    coeffs=coeffs, couple=couple, post=1.0, ncomp=ncomp,
                    consts=all_consts,
                    key=('sum',) + tuple(_operator_key(o) for o in ops))


# ---------------------------------------------------------------------------
# The sweep
# ---------------------------------------------------------------------------

class SweepPlan(NamedTuple):
    """Static shapes of one sweep executable (:func:`plan_sweep`).

    k_tile
        k-points per scan step; divides ``geom.nk``.  One all-to-all, one
        slab GEMM and one reduce-scatter serve the whole tile.
    g_carrier
        ``ngkmax`` padded to a multiple of P: the extent the all-to-all
        splits into P slabs.  Pad columns are zero in ψ and in the mask.
    band_chunk
        bands per application of a band-layout operator: this rank's
        ``nb/P`` when its FFT boxes fit the budget, else the fewest chunks
        that do (:func:`plan_sweep`).
    """
    k_tile: int
    g_carrier: int
    band_chunk: int


_COEFFS_CAP_FLOOR_BYTES = 256 << 20
_COEFFS_CAP_CEIL_BYTES = 2 << 30


def _coeffs_cap_bytes(agreed_room: int | None) -> int:
    """Per-rank raw separable-coefficients budget quantized to ``{256 MiB, 512 MiB, 1 GiB, 2 GiB}``."""
    if agreed_room is None:
        return int(_COEFFS_CAP_FLOOR_BYTES)
    from lxkit import memory
    return memory.room_cap_bytes(
        0.15, floor=_COEFFS_CAP_FLOOR_BYTES, ceil=_COEFFS_CAP_CEIL_BYTES, room_bytes=agreed_room,
    )


def _tile_cap_bytes(agreed_room: int | None) -> int:
    """Per-rank tile byte cap: ``min(TILE_BYTES, max(1, int(0.25 * agreed_room)))`` when known."""
    from runtime.tiles import TILE_BYTES
    if agreed_room is None:
        return int(TILE_BYTES)
    if agreed_room <= 0:
        return 1
    from lxkit import memory
    return memory.room_cap_bytes(0.25, floor=1, ceil=TILE_BYTES, room_bytes=agreed_room, snap=False)


def plan_sweep(geom: SweepGeometry, operator, *,
               room_bytes: float | int | None = None,
               stage_plan=None) -> SweepPlan:
    """The G carrier and the k tile.

    THE k TILE PACKS k ONLY WHILE THE ALL-TO-ALL IS LATENCY-BOUND.  A tile
    buys fewer collective rounds and scan trips; it costs a K-times larger
    working set, and at VI3 12x12 that cost is real: at P4 every K > 1 was
    slower than K = 1 (V_H 2.48 s at K=1, 2.57–2.64 s at K=2..16; dipole-p
    0.28 s against 0.33–0.47 s) and the sphere-sized K=24 tile raised the
    executable from 9.9 to 17.4 GiB (``runs/runtime/mtxel_sweep_20260923``,
    legs a11–a13).  So ``K`` is the SMALLEST divisor of ``nk`` whose
    per-peer all-to-all block, ``K·(nb/P)·ns·g_carrier·16 / P``, reaches
    :data:`A2A_BANDWIDTH_BLOCK_BYTES`, never more than the largest divisor
    whose step fits in ``min(sphere, 0.25 * agreed_room)`` (the density
    scan's memory rule), and ``K = 1`` at ``nk = 1``.  Measured at P16 over OFI
    (legs a22/a24): at the production window (1.2 MB per-peer blocks) the
    rule picks K = 1 and K = 2 would be ~4% faster for ~2% more executable
    memory; in a 16-band window (145 KB blocks) it picks K = 8, 12–18%
    faster than K = 1.

    The conservative planning price for one k holds, per rank: ψ and its G-split copy, the operator's
    ket in band layout and in G-split layout (``c = max(ncomp, 1)``
    components each) and the ``(c, nb, nb)`` slab partial plus its
    block-ordered copy. The running kernel bounds those partials with row
    panels; keeping the old price here preserves the existing k tile.
    The FFT box of a band operator is NOT in the step:
    it runs one k at a time inside the tile and never scales with K.
    """
    c128 = 16.0
    n_ranks = int(geom.p_prod)
    nb_rank = geom.nb // n_ranks
    ops = (operator,) if isinstance(operator, Operator) else tuple(operator)
    g_carrier, step = _step_bytes(geom, ops)
    from lxkit import memory as _lx_mem
    _eff_room = (
        int(stage_plan.entry_room_bytes)
        if (room_bytes is None and stage_plan is not None) else room_bytes
    )
    agreed_room = _lx_mem.room_or_none(_eff_room, bucketed=False)
    sphere = geom.nk * nb_rank * geom.ns * geom.ngkmax * c128
    k_budget = sphere
    if agreed_room is not None:
        k_budget = min(k_budget, 0.25 * float(agreed_room))
    k_cap = max(1, int(k_budget // max(step, 1.0)))
    k_mem = min(geom.nk, max(1, -(-geom.nk // -(-geom.nk // k_cap))))
    peer_block = nb_rank * geom.ns * g_carrier * c128 / n_ranks
    if peer_block > 0.0 and k_mem * peer_block >= A2A_BANDWIDTH_BLOCK_BYTES:
        k_bw = max(1, min(k_mem, int(math.ceil(A2A_BANDWIDTH_BLOCK_BYTES / peer_block))))
        k_tile = min(geom.nk, max(1, -(-geom.nk // -(-geom.nk // k_bw))))
    else:
        k_tile = k_mem
    return SweepPlan(
        k_tile, g_carrier,
        _band_chunk(
            geom, ops, nb_rank, k_tile * step,
            room_bytes=(-1 if agreed_room is None else agreed_room),
        ),
    )


def _step_bytes(geom: SweepGeometry, ops: tuple) -> tuple[int, float]:
    """``(g_carrier, bytes)`` of one k step at :func:`plan_sweep`'s price."""
    from runtime.padding import padded_axis

    c128 = 16.0
    nb_rank = geom.nb // int(geom.p_prod)
    g_carrier = padded_axis(
        geom.ngkmax, geom.mesh, name="matrix-element sweep G all-to-all",
        spec=P(None, None, None, ("x", "y")), axis=3).carrier
    c = sum(
        max(int(o.ncomp), 1)
        for o in ops
        if o.apply is not None or o.apply_g is not None or o.diag_g is not None
    )
    c_sep = sum(
        max(int(o.ncomp), 1)
        for o in ops
        if o.apply is None and o.apply_g is None and o.diag_g is None
    )
    ket_copies = sum(
        (2 * max(int(o.ncomp), 1) if o.apply is not None else 0)
        + (max(int(o.ncomp), 1) if o.apply_g is not None else 0)
        for o in ops)
    step = ((2 + ket_copies) * nb_rank * geom.ns * g_carrier * c128
            + (2.0 * c + c_sep / max(int(geom.p_prod), 1)) * float(geom.nb) ** 2 * c128)
    return g_carrier, step


def sweep_transient_bytes(geom: SweepGeometry, operator, *,
                          room_bytes: float | int | None = None) -> float:
    """Per-rank transient of one sweep beside its resident ψ: the planned
    k tile's step and one band chunk's FFT boxes (:func:`plan_sweep`)."""
    ops = (operator,) if isinstance(operator, Operator) else tuple(operator)
    plan = plan_sweep(geom, ops, room_bytes=room_bytes)
    _, step = _step_bytes(geom, ops)
    copies = max((2 + 2 * max(int(o.ncomp), 1) for o in ops
                  if o.apply is not None), default=0)
    boxes = copies * plan.band_chunk * geom.ns * geom.ngrid * 16.0
    return plan.k_tile * step + boxes


def _band_chunk(geom, ops, nb_rank: int, step_bytes: float, *,
                room_bytes: float | int | None = None,
                stage_plan=None) -> int:
    """Bands per application of the band-layout operators, from the run's budget.

    A band operator holds FFT boxes of ``ns·N_r·16`` bytes per band: ψ(r), one
    product and one forward transform per component, ``2 + 2·max(ncomp, 1)``
    boxes (the four-current potential: six).  Its bands are independent, so
    the fewest equal chunks whose boxes fit ``min(TILE_BYTES, 0.25 * agreed_room)``
    (down to 1 band/chunk under tight budgets) are applied one after another;
    one chunk, this rank's ``nb/P``, when they fit.  Uses process-agreed
    ``lxkit.memory.room(bucketed=False)`` when available so every rank
    computes the same chunk.
    """
    copies = max((2 + 2 * max(int(o.ncomp), 1) for o in ops if o.apply is not None),
                 default=0)
    if not copies:
        return nb_rank
    from lxkit import memory as _lx_mem
    _eff_room = (
        int(stage_plan.entry_room_bytes)
        if (room_bytes is None and stage_plan is not None) else room_bytes
    )
    agreed_room = _lx_mem.room_or_none(_eff_room, bucketed=False)
    cap_bytes = _tile_cap_bytes(agreed_room)
    box = copies * float(geom.ns) * float(np.prod(geom.fft_grid)) * 16.0
    fit = max(1, min(nb_rank, int(cap_bytes // max(box, 1.0))))
    n_chunks = -(-nb_rank // fit)
    chunk = -(-nb_rank // n_chunks)
    return chunk


#: Per-peer all-to-all block (bytes) at which the collective is taken to be
#: bandwidth-bound; :func:`plan_sweep` packs k only below it.  A transport
#: property, not a knob: no deck or env var reaches it.
A2A_BANDWIDTH_BLOCK_BYTES = 1 << 20


def _sweep_body(geom: SweepGeometry, operators: tuple, spans: tuple,
                plan: SweepPlan, *, use_scan: bool,
                nb_rows_logical: int | None = None,
                nb_rows_pad: int | None = None,
                panel_cap_bytes: int | None = None,
                coeffs_cap_bytes: int | None = None):
    """The per-rank program: scan k tiles; per tile, band → G split, GEMM,
    reduce-scatter.

    Local operands (``ops`` dict): ``psi`` ``(nk, nb/P, ns, ngkmax)`` (this
    rank's bands); the replicated ``kvec`` ``(nk, 3)``, ``gvec`` ``(nk,
    ngkmax, 3)`` and ``gmask`` ``(nk, ngkmax)`` — each rank cuts its own G
    slab from them per tile, so no padded ``(nk, g_carrier)`` table ever
    exists — and, for a band-layout operator, the replicated ``bidx``.
    Returns one ``(nk, [ncomp,] nb_rows_pad/p_x, nb/p_y)`` block of
    ``P(None, [None,] 'x', 'y')`` per operator, in order.  Operators share
    the ψ all-to-all and the G slabs; each keeps its own ket, contraction
    and reduction, so its arithmetic is the same as in a sweep of its own.
    ``spans`` slices each operator's ``consts`` out of the flat operand list.

    ORDER CONVENTION, shared with ``band_sphere_spec`` and the density scan:
    the linear rank over ``('x','y')`` is ``x·p_y + y``.  The band
    all-to-all concatenates blocks in that order (so bands come back in
    global order), it hands slab ``r`` of G to rank ``r``, and the
    reduce-scatter delivers the ``r``-th of the ``(p_x, p_y)`` blocks to
    rank ``r`` — i.e. rows ``x`` and columns ``y``.
    """
    from common.contract_bands import (bands_to_contraction_slabs,
                                       reduce_scatter_to_band_block)

    axes = ("x", "y")
    px, py = int(geom.mesh.shape["x"]), int(geom.mesh.shape["y"])
    n_ranks = px * py
    nb, ngk = geom.nb, geom.ngkmax
    nr_log = geom.nb_logical if nb_rows_logical is None else int(nb_rows_logical)
    nr_pad = nb if nb_rows_pad is None else int(nb_rows_pad)
    is_rect = nr_log < geom.nb_logical
    nbx, nby = nr_pad // px, nb // py
    gc, K = plan.g_carrier, plan.k_tile
    g_slab = gc // n_ranks
    n_tiles = -(-geom.nk // K)
    pad_k = n_tiles * K - geom.nk
    need_gvec_s = any(
        o.apply_g is not None or o.diag_g is not None or o.coeffs is not None
        for o in operators)

    def to_g_split(a):
        """(K, nb/P, ns, ngkmax, …) band layout → (K, nb, ns, gc/P, …)."""
        return bands_to_contraction_slabs(a, band_axis=1, slab_axis=3,
                                          carrier=gc, axes=axes)

    def to_blocks(part):
        """A slab partial's interleaved x rows → this rank's output rows."""
        return reduce_scatter_to_band_block(part, px=px, py=py, axes=axes)

    def band_ket(operator, t, consts):
        """The band-layout operator one k at a time: its box never scales
        with K.  (K, nb/P, ns, ngkmax[, c])."""
        def one(xs):
            p, g, m, b, kv = xs
            nbr, c = int(p.shape[0]), int(plan.band_chunk)
            if c >= nbr:
                return operator.apply(p[None], g, m, b[None], kv, *consts)[0]
            # Band chunks, one after another: the boxes are (c, ns, grid).
            n = -(-nbr // c)
            chunks = jnp.pad(p, ((0, n * c - nbr),) + ((0, 0),) * (p.ndim - 1))
            _, out = jax.lax.scan(
                lambda carry, pc: (carry, operator.apply(pc[None], g, m, b[None], kv,
                                                         *consts)[0]),
                None, chunks.reshape(n, c, *p.shape[1:]), unroll=1)
            return out.reshape(n * c, *out.shape[2:])[:nbr]
        xs = (t["psi"], t["gvec"], t["gmask"], t["bidx"], t["kvec"])
        if K == 1:
            return one(jax.tree_util.tree_map(lambda a: a[0], xs))[None]
        _, out = jax.lax.scan(lambda c_, x: (c_, one(x)), None, xs,
                              unroll=1)
        return out

    def per_k(fn, consts):
        return jax.vmap(lambda *a: fn(*a, *consts))

    def per_k_seq(fn, consts):
        """Evaluate ``fn`` over the leading ``K`` tile axis without ``vmap``.

        Keeps ``lax.cond`` (e.g. 1D ``eigts`` bounds guard) as a true branch
        and bounds transient projector memory to 1× rather than K×.
        """
        def _call(*args):
            if K == 1:
                a0 = jax.tree_util.tree_map(lambda x: x[0], args)
                out0 = fn(*a0, *consts)
                return jax.tree_util.tree_map(lambda x: x[None], out0)
            return jax.lax.map(lambda xs: fn(*xs, *consts), args)
        return _call

    square_transpose_perm = (
        [(y * px + x, x * px + y) for x in range(px) for y in range(px)]
        if (px == py and px > 1) else None
    )

    def my_slab(a):
        """(K, ngkmax, …) replicated table → this rank's (K, g_slab, …)."""
        pad = [(0, 0)] * a.ndim
        pad[1] = (0, gc - ngk)
        gs = gc // n_ranks
        return jax.lax.dynamic_slice_in_dim(
            jnp.pad(a, pad), jax.lax.axis_index(axes) * gs, gs, axis=1)

    def op_block(operator, t, psi_g, gv_s, gm_s, consts):
        """One operator's (K, [c,] nb_rows_pad/p_x, nb/p_y) block of one tile."""
        contraction = ("kmsg,knsg->kmn" if not operator.ncomp
                       else "kmsg,knsgc->kcmn")
        ket = None
        if operator.apply is not None:
            ket = to_g_split(band_ket(operator, t, consts))
        if operator.apply_g is not None:
            kg = per_k(operator.apply_g, consts)(
                psi_g, gv_s, gm_s, t["kvec"])
            ket = kg if ket is None else ket + kg
        diag_w = None
        diag_w_c = None
        if operator.diag_g is not None:
            diag_w = per_k(operator.diag_g, consts)(gv_s, gm_s, t["kvec"])
            if operator.ncomp:
                # (K, g_slab, ncomp) -> (K, ncomp, g_slab) for contiguous bra weighting.
                diag_w_c = jnp.moveaxis(diag_w, -1, 1)
        blk = None
        if ket is not None or diag_w is not None:
            # A whole Nb-by-Nb G-slab partial does not shrink with P. Bound
            # it, its block-ordered reduce-scatter copy, and any bra-fused
            # diagonal panel by one fixed tile.
            # Each panel contains the SAME local rows of every x block, so
            # the existing reducer gives rank (x,y) its next contiguous rows.
            from runtime.tiles import TILE_BYTES
            components = max(int(operator.ncomp), 1)
            row_bytes = 2 * K * components * px * nb * 16
            if diag_w is not None:
                row_bytes += K * components * px * geom.ns * g_slab * 16
            panel_cap = (int(TILE_BYTES) if panel_cap_bytes is None
                         else max(1, int(panel_cap_bytes)))
            fit = max(1, min(nbx, int(panel_cap // max(float(row_bytes), 1.0))))
            n_panels = -(-nbx // fit)
            width = -(-nbx // n_panels)
            extent = n_panels * width
            psi_bra_src = psi_g if nr_pad == nb else psi_g[:, :nr_pad]
            rows = psi_bra_src.reshape(K, px, nbx, *psi_g.shape[2:])
            shape = ((K, extent, nby) if not operator.ncomp else
                     (K, int(operator.ncomp), extent, nby))
            m_pan = px * width
            sG = int(geom.ns) * g_slab
            psi_ket_2d = psi_g.reshape(K, nb, sG) if diag_w is not None else None

            def panel(j, acc):
                indices = j * width + jnp.arange(width, dtype=jnp.int32)
                # Fill only this panel's tail, not a second full G-slab WFN.
                bra = jnp.take(rows, indices, axis=2, mode='fill',
                               fill_value=0).reshape(
                                   K, m_pan, *psi_g.shape[2:])
                bra_c = jnp.conj(bra)
                part = None
                if ket is not None:
                    part = jnp.einsum(contraction, bra_c, ket, optimize=True)
                if diag_w is not None:
                    if not operator.ncomp:
                        bra_w = bra_c * diag_w[:, None, None, :]
                        part_d = jax.lax.dot_general(
                            bra_w.reshape(K, m_pan, sG),
                            psi_ket_2d,
                            (((2,), (2,)), ((0,), (0,))),
                        ).reshape(K, m_pan, nb)
                    else:
                        ncomp = int(operator.ncomp)
                        bra_w = bra_c[:, None, :, :, :] * diag_w_c[:, :, None, None, :]
                        part_d = jax.lax.dot_general(
                            bra_w.reshape(K, ncomp * m_pan, sG),
                            psi_ket_2d,
                            (((2,), (2,)), ((0,), (0,))),
                        ).reshape(K, ncomp, m_pan, nb)
                    part = part_d if part is None else part + part_d
                return jax.lax.dynamic_update_slice_in_dim(
                    acc, to_blocks(part), j * width, axis=acc.ndim - 2)

            blk = jax.lax.fori_loop(
                0, n_panels, panel, jnp.zeros(shape, psi_g.dtype))
            blk = blk[..., :nbx, :]
        if operator.coeffs is not None:
            # Separable terms: pack same-dtype leaves into ONE collective
            # (cuts multi-leaf NCCL calls by N_leaves, e.g. 4x for (c, dc_x,
            # dc_y, dc_z)) while scaling as O(R·nb / √P) on 2D square meshes.
            # When unsharded raw_co exceeds max(256 MiB, 0.15 * room) (e.g.
            # 96 GB at N_b = 50,000, R = 15,000), tile projection + scatter
            # over nb chunks so peak transient stays bounded by coeff_cap.
            from lxkit import ordered_psum, ordered_psum_scatter
            coeff_cap = (
                int(_COEFFS_CAP_FLOOR_BYTES)
                if coeffs_cap_bytes is None else max(1, int(coeffs_cap_bytes))
            )
            _probe_psi = jax.ShapeDtypeStruct((K, 1, geom.ns, g_slab), psi_g.dtype)
            _to_sds = lambda a: (
                jax.ShapeDtypeStruct(a.shape, a.dtype)
                if hasattr(a, "shape") and hasattr(a, "dtype") else a
            )
            _probe_tree = jax.eval_shape(
                lambda p, gv, gm, kv, *cs: per_k_seq(operator.coeffs, cs)(p, gv, gm, kv),
                _probe_psi, _to_sds(gv_s), _to_sds(gm_s), _to_sds(t["kvec"]),
                *(_to_sds(c) for c in consts),
            )
            _probe_leaves, _probe_treedef = jax.tree_util.tree_flatten(_probe_tree)
            per_band_bytes = sum(
                int(np.prod(v.shape[:-1], dtype=np.int64)) * int(jnp.dtype(v.dtype).itemsize)
                for v in _probe_leaves
            )
            raw_co_bytes = per_band_bytes * nb
            if raw_co_bytes > coeff_cap and _probe_leaves and (px > 1 or py > 1):
                by_dtype = {}
                for idx, v in enumerate(_probe_leaves):
                    by_dtype.setdefault(v.dtype, []).append(idx)
                dtype_groups = []
                for dt, idxs in by_dtype.items():
                    shapes = [tuple(int(d) for d in _probe_leaves[i].shape[:-1]) for i in idxs]
                    sizes = [int(np.prod(s, dtype=np.int64)) for s in shapes]
                    dtype_groups.append((dt, idxs, shapes, sizes, sum(sizes)))

                def _pack_sub(raw_sub):
                    sub_leaves = _probe_treedef.flatten_up_to(raw_sub)
                    out_pk = []
                    for _dt, idxs, _shapes, sizes, _tot in dtype_groups:
                        nb_ax = int(sub_leaves[idxs[0]].shape[-1])
                        pk = (
                            sub_leaves[idxs[0]].reshape(sizes[0], nb_ax)
                            if len(idxs) == 1 else jnp.concatenate(
                                [sub_leaves[i].reshape(sz, nb_ax)
                                 for i, sz in zip(idxs, sizes)], axis=0))
                        out_pk.append(pk)
                    return out_pk

                if nr_pad == nb and square_transpose_perm is not None:
                    sub_x = max(1, min(nbx, int(coeff_cap // max(1, per_band_bytes * px))))
                    if sub_x >= py:
                        sub_x = (sub_x // py) * py
                    n_sub = (nbx + sub_x - 1) // sub_x
                    psi_blocks = psi_g.reshape(K, px, nbx, geom.ns, g_slab)
                    bra_init = tuple(jnp.zeros((tot, nbx), dt) for dt, _, _, _, tot in dtype_groups)
                    ket_init = tuple(jnp.zeros((tot, nby), dt) for dt, _, _, _, tot in dtype_groups)

                    def _sub_sq_step(si, carry):
                        bra_accs, ket_accs = carry
                        s0 = jnp.minimum(jnp.int32(si) * jnp.int32(sub_x), jnp.int32(nbx - sub_x))
                        psi_sub = jax.lax.dynamic_slice_in_dim(
                            psi_blocks, s0, sub_x, axis=2
                        ).reshape(K, px * sub_x, geom.ns, g_slab)
                        raw_sub = per_k_seq(operator.coeffs, consts)(
                            psi_sub, gv_s, gm_s, t["kvec"])
                        pk_list = _pack_sub(raw_sub)
                        bra_next, ket_next = [], []
                        for g_i, pk_sub in enumerate(pk_list):
                            if sub_x % py == 0:
                                vc = ordered_psum_scatter(
                                    pk_sub, axes, scatter_dimension=1, tiled=True)
                                b_sub = jax.lax.all_gather(vc, "y", axis=1, tiled=True)
                            else:
                                b_y = ordered_psum(pk_sub, "y") if py > 1 else pk_sub
                                b_sub = (ordered_psum_scatter(
                                    b_y, "x", scatter_dimension=1, tiled=True)
                                    if px > 1 else b_y)
                            k_sub = jax.lax.ppermute(b_sub, axes, square_transpose_perm)
                            bra_next.append(jax.lax.dynamic_update_slice_in_dim(
                                bra_accs[g_i], b_sub, s0, axis=1))
                            ket_next.append(jax.lax.dynamic_update_slice_in_dim(
                                ket_accs[g_i], k_sub, s0, axis=1))
                        return tuple(bra_next), tuple(ket_next)

                    bra_fin, ket_fin = jax.lax.fori_loop(
                        0, n_sub, _sub_sq_step, (bra_init, ket_init))
                else:
                    sub_x = max(1, min(nbx, int(coeff_cap // max(1, per_band_bytes * px))))
                    n_sub_x = (nbx + sub_x - 1) // sub_x
                    psi_bra_blocks = (
                        psi_g if nr_pad == nb else psi_g[:, :nr_pad]
                    ).reshape(K, px, nbx, geom.ns, g_slab)
                    bra_init = tuple(jnp.zeros((tot, nbx), dt) for dt, _, _, _, tot in dtype_groups)

                    def _sub_bra_step(si, bra_accs):
                        s0 = jnp.minimum(jnp.int32(si) * jnp.int32(sub_x), jnp.int32(nbx - sub_x))
                        psi_sub = jax.lax.dynamic_slice_in_dim(
                            psi_bra_blocks, s0, sub_x, axis=2
                        ).reshape(K, px * sub_x, geom.ns, g_slab)
                        raw_sub = per_k_seq(operator.coeffs, consts)(
                            psi_sub, gv_s, gm_s, t["kvec"])
                        pk_list = _pack_sub(raw_sub)
                        bra_next = []
                        for g_i, pk_sub in enumerate(pk_list):
                            b_y = ordered_psum(pk_sub, "y") if py > 1 else pk_sub
                            b_sub = (ordered_psum_scatter(
                                b_y, "x", scatter_dimension=1, tiled=True)
                                if px > 1 else b_y)
                            bra_next.append(jax.lax.dynamic_update_slice_in_dim(
                                bra_accs[g_i], b_sub, s0, axis=1))
                        return tuple(bra_next)

                    bra_fin = jax.lax.fori_loop(0, n_sub_x, _sub_bra_step, bra_init)

                    sub_y = max(1, min(nby, int(coeff_cap // max(1, per_band_bytes * py))))
                    n_sub_y = (nby + sub_y - 1) // sub_y
                    psi_ket_blocks = psi_g.reshape(K, py, nby, geom.ns, g_slab)
                    ket_init = tuple(jnp.zeros((tot, nby), dt) for dt, _, _, _, tot in dtype_groups)

                    def _sub_ket_step(si, ket_accs):
                        s0 = jnp.minimum(jnp.int32(si) * jnp.int32(sub_y), jnp.int32(nby - sub_y))
                        psi_sub = jax.lax.dynamic_slice_in_dim(
                            psi_ket_blocks, s0, sub_y, axis=2
                        ).reshape(K, py * sub_y, geom.ns, g_slab)
                        raw_sub = per_k_seq(operator.coeffs, consts)(
                            psi_sub, gv_s, gm_s, t["kvec"])
                        pk_list = _pack_sub(raw_sub)
                        ket_next = []
                        for g_i, pk_sub in enumerate(pk_list):
                            k_x = ordered_psum(pk_sub, "x") if px > 1 else pk_sub
                            k_sub = (ordered_psum_scatter(
                                k_x, "y", scatter_dimension=1, tiled=True)
                                if py > 1 else k_x)
                            ket_next.append(jax.lax.dynamic_update_slice_in_dim(
                                ket_accs[g_i], k_sub, s0, axis=1))
                        return tuple(ket_next)

                    ket_fin = jax.lax.fori_loop(0, n_sub_y, _sub_ket_step, ket_init)

                bra_leaves = [None] * len(_probe_leaves)
                ket_leaves = [None] * len(_probe_leaves)
                for g_i, (_dt, idxs, shapes, sizes, _tot) in enumerate(dtype_groups):
                    off = 0
                    b_pk, k_pk = bra_fin[g_i], ket_fin[g_i]
                    for i, shp, sz in zip(idxs, shapes, sizes):
                        bra_leaves[i] = b_pk[off:off + sz].reshape(*shp, nbx)
                        ket_leaves[i] = k_pk[off:off + sz].reshape(*shp, nby)
                        off += sz
                bra_co = _probe_treedef.unflatten(bra_leaves)
                ket_co = _probe_treedef.unflatten(ket_leaves)
            else:
                raw_co = per_k_seq(operator.coeffs, consts)(
                    psi_g, gv_s, gm_s, t["kvec"])
                leaves, treedef = jax.tree_util.tree_flatten(raw_co)
                if not leaves or (px == 1 and py == 1):
                    if not leaves or nr_pad == nb:
                        bra_co, ket_co = raw_co, raw_co
                    else:
                        bra_co = jax.tree_util.tree_map(
                            lambda v: v[..., :nr_pad], raw_co)
                        ket_co = raw_co
                else:
                    by_dtype = {}
                    for idx, v in enumerate(leaves):
                        by_dtype.setdefault(v.dtype, []).append(idx)
                    bra_leaves = [None] * len(leaves)
                    ket_leaves = [None] * len(leaves)
                    for idxs in by_dtype.values():
                        shapes = [leaves[i].shape[:-1] for i in idxs]
                        sizes = [int(np.prod(s, dtype=np.int64)) for s in shapes]
                        nb_ax = int(leaves[idxs[0]].shape[-1])
                        packed = (
                            leaves[idxs[0]].reshape(sizes[0], nb_ax)
                            if len(idxs) == 1 else jnp.concatenate(
                                [leaves[i].reshape(sz, nb_ax)
                                 for i, sz in zip(idxs, sizes)], axis=0))
                        if nr_pad == nb:
                            if square_transpose_perm is not None:
                                vc = ordered_psum_scatter(
                                    packed, axes, scatter_dimension=1, tiled=True)
                                b_pk = jax.lax.all_gather(vc, "y", axis=1, tiled=True)
                                k_pk = jax.lax.ppermute(
                                    b_pk, axes, square_transpose_perm)
                            else:
                                co = ordered_psum(packed, axes)
                                b_pk = jax.lax.dynamic_slice_in_dim(
                                    co, jax.lax.axis_index("x") * nbx, nbx, axis=1)
                                k_pk = jax.lax.dynamic_slice_in_dim(
                                    co, jax.lax.axis_index("y") * nby, nby, axis=1)
                        else:
                            # Rectangular bra rows [0, nr_pad) on 'x', full ket [0, nb) on 'y'.
                            packed_b = packed[:, :nr_pad]
                            b_y = ordered_psum(packed_b, "y") if py > 1 else packed_b
                            b_pk = (ordered_psum_scatter(
                                b_y, "x", scatter_dimension=1, tiled=True)
                                if px > 1 else b_y)
                            if square_transpose_perm is not None:
                                vc = ordered_psum_scatter(
                                    packed, axes, scatter_dimension=1, tiled=True)
                                k_pk = jax.lax.ppermute(
                                    jax.lax.all_gather(vc, "y", axis=1, tiled=True),
                                    axes, square_transpose_perm)
                            else:
                                k_y = (ordered_psum_scatter(
                                    packed, "y", scatter_dimension=1, tiled=True)
                                    if py > 1 else packed)
                                k_pk = ordered_psum(k_y, "x") if px > 1 else k_y
                        off = 0
                        for i, shp, sz in zip(idxs, shapes, sizes):
                            bra_leaves[i] = b_pk[off:off + sz].reshape(*shp, nbx)
                            ket_leaves[i] = k_pk[off:off + sz].reshape(*shp, nby)
                            off += sz
                    bra_co = treedef.unflatten(bra_leaves)
                    ket_co = treedef.unflatten(ket_leaves)
            sb = per_k(operator.couple, consts)(bra_co, ket_co)
            blk = sb if blk is None else blk + sb
        if is_rect and nr_log < nr_pad:
            row_idx = jax.lax.axis_index("x") * nbx + jnp.arange(nbx, dtype=jnp.int32)
            row_valid = (row_idx < nr_log).reshape(
                (1,) * (blk.ndim - 2) + (nbx, 1))
            blk = jnp.where(row_valid, blk, jnp.zeros((), blk.dtype))
        return blk * operator.post

    def tile(t, consts):
        gm_s = my_slab(t["gmask"])
        gv_s = my_slab(t["gvec"]) if need_gvec_s else None
        psi_g = to_g_split(t["psi"]) * gm_s[:, None, None, :].astype(
            t["psi"].dtype)
        return tuple(op_block(o, t, psi_g, gv_s, gm_s, consts[a:b])
                     for o, (a, b) in zip(operators, spans))

    def body(ops, *consts):
        def _pad_and_tile(k, v):
            if pad_k > 0:
                pad_w = ((0, pad_k),) + ((0, 0),) * (v.ndim - 1)
                # Zero-pad psi so padded k-slots produce exact zero; edge-pad
                # geometry/index tables (gvec/gmask/kvec/bidx) so every padded
                # k-slot carries a valid physical sphere/box layout.
                v = jnp.pad(v, pad_w, mode="constant" if k == "psi" else "edge")
            return v.reshape(n_tiles, K, *v.shape[1:])

        tiles = {k: _pad_and_tile(k, v) for k, v in ops.items()}
        if use_scan:
            _, Hs = jax.lax.scan(lambda c_, t: (c_, tile(t, consts)), None,
                                 tiles, unroll=1)
        else:
            per_tile = [tile({k: v[i] for k, v in tiles.items()}, consts)
                        for i in range(n_tiles)]
            Hs = tuple(jnp.stack(col) for col in zip(*per_tile))
        return tuple(H.reshape(n_tiles * K, *H.shape[2:])[:geom.nk] for H in Hs)

    return body


# FORCED SYNC, AND WHAT IT COSTS.  ``watch=True`` makes the section
# ``block_until_ready`` the returned block before it stops its clock, so the
# row is the sweep's COMPUTE, not its dispatch.  Without it the row would be
# the ~ms it takes to enqueue and the nk·nb²·ngkmax of work would land on
# whichever unrelated stage blocked next — the failure
# ``collectives.sweep_local_k`` records, and the reason
# ``kin_ion_io`` already wraps this call in one section instead of nk.
#
# The sync is free at three of the four call sites (``kin_ion_io``'s two
# sweeps and ``get_dipole_mtxels``): each follows the call with
# ``blocks_to_host``, which gathers and therefore blocks on the next line
# anyway.  At the fourth (``sc_iteration.rebuild_hartree_dft_basis``) it is
# free only on the IBZ path, where ``KStarMap.select`` reads the block back
# to host immediately; on the full-BZ path it is a REAL change — H_vh would
# otherwise stay lazy across ``compute_screening``, so the sweep's device
# work could overlap the screening's host-side compile. That overlap is
# given up on purpose: it is the only way the row is the sweep's own time
# rather than χ₀'s.
@timing.timed("mtxel.sweep", watch=True)
def sweep_matrix_elements(
    psi_G,
    *,
    geom: SweepGeometry,
    operator,
    gvecs,
    gmask,
    box_index,
    kvecs,
    use_scan: bool = True,
    nb_rows: int | None = None,
    donate_psi: bool = False,
    sphere_tx=None,
    room_bytes: float | int | None = None,
    stage_plan=None,
    coeffs_cap_bytes: int | None = None,
):
    """``H[k, m, n] = Σ_{s,G} conj(ψ_mk) (O ∘ ψ)_nk`` for every k.

    Parameters
    ----------
    psi_G : (nk, nb, ns, ngkmax) c128
        The G-sphere ψ, resident on device, at ``band_sphere_spec`` (the
        loader's layout; any other is constrained to it once).
    geom, operator
        See above.  ``operator`` may also be a TUPLE of operators: one
        sweep then returns one block per operator, sharing the ψ read, the
        ψ all-to-all and the G slabs (e.g. ⟨m|T+V_loc+V_NL|n⟩ and ⟨m|v|n⟩
        from one pass), each block equal to its own sweep's to rounding (the
        shared program may order a block's sums differently, by an ulp).
    gvecs : (nk, ngkmax, 3) i32
        The loader's own fixed-shape table (D10) — ``PaddedGVectors.gvecs``.
    gmask : (nk, ngkmax) f64
        Its pad mask.  MANDATORY, not optional.  Pad rows carry the
        FFT-box sentinel Miller index (see ``common.gvec_fft_box``), which
        is a valid box cell, so a forgotten mask does not crash — it
        silently contracts the sentinel column into every matrix element.
        The sentinel is chosen so that no physical G of a padded row maps
        to it, which makes the omission detectable rather than harmless;
        it does not make the mask optional.
    box_index : (nk, ngkmax) i32
        Sphere→box index map (``WfnLoader.box_index``).  Only consumed —
        and only moved to the device — for an operator with a band-layout
        ``apply`` (an FFT, or the DFT+U velocity ket); every other operator
        ignores it.
    kvecs : (nk, 3) f64
    use_scan : bool
        ``True`` (default) runs ``lax.scan`` over k tiles — one lowering
        for the whole sweep.  ``False`` runs the identical tile body in a
        Python loop: same arithmetic and collectives, different control
        flow, so a disagreement isolates the scan itself.

    Returns
    -------
    (nk, nb, nb) c128 sharded ``P(None, 'x', 'y')`` — or, for an operator
    with ``ncomp > 0``, ``(nk, ncomp, nb, nb)`` sharded
    ``P(None, None, 'x', 'y')``.  Band extents are the mesh-PADDED
    ``geom.nb``; :func:`blocks_to_host` is the boundary that trims back to
    logical. The G-slab partial and its reduce-scatter reorder are bounded
    by a fixed row-panel tile, priced in :func:`_sweep_body`; no rank forms
    an unbounded ``(K,ncomp,nb,nb)`` partial.

    MASKING IS IMPLICIT AND UNCONDITIONAL
    -------------------------------------
    ψ is masked on its G slab before any G-split slot or the contraction
    sees it, and every band-layout operator masks its own output.  A corner
    sentinel makes the bra mask redundant only while BOTH operands' pad
    entries come from stored sphere coefficients — ``phi_G`` at the
    sentinel is not zero, and ``Z`` is finite there — which is a padding
    question no caller should have to reason about, so there is no flag.

    A BAND WINDOW NEEDS NO ARGUMENT
    -------------------------------
    ``⟨m|O|n⟩`` takes BOTH indices from one ψ, so restricting the sweep to a
    band window is a windowed ψ plus a geometry built at the window's
    ``nb``::

        psi_win = wfn.load(bands=(lo, hi), sharding=band_sphere_spec(), ...)
        sweep_matrix_elements(psi_win, geom=SweepGeometry(
            ..., nb=hi - lo), ...)      ->  (nk, hi-lo, hi-lo)

    and the block comes back at WINDOW indices.  A ``band_window=`` argument
    would be a second way to say the same thing (the 2026-08-04 SlabIO
    padding ruling), so there deliberately is none.

    READ THE WINDOW; DO NOT SLICE A RESIDENT ψ TO IT.  An eager
    ``psi_G[:, lo:hi]`` on the ``('x','y')``-sharded band axis lowers to a
    dynamic slice with a runtime start, and the partitioner resolves that by
    REPLICATING the result: the whole window on every rank.  That was
    124.52 GiB per rank on VI3 12x12 at P100 (``gw.sc_iteration.
    _dft_psi_sphere`` has the evidence).  The loader shards a window as it
    reads it, at exactly this sweep's carrier.
    """
    from jax import shard_map

    mesh = geom.mesh
    nk = geom.nk

    psi = jnp.asarray(psi_G, dtype=jnp.complex128)
    if psi.shape[1] not in (geom.nb_logical, geom.nb):
        raise ValueError(
            f"sweep_matrix_elements: psi_G band axis must be the logical "
            f"nb={geom.nb_logical} or the mesh-padded nb={geom.nb}; got "
            f"{tuple(psi.shape)}")
    if psi.shape[0] != nk or psi.shape[2] != geom.ns \
            or psi.shape[3] != geom.ngkmax:
        raise ValueError(
            f"sweep_matrix_elements: psi_G must be "
            f"(nk, nb, ns, ngkmax) = "
            f"({nk}, {geom.nb_logical}, {geom.ns}, {geom.ngkmax}), "
            f"got {tuple(psi.shape)}")
    single = isinstance(operator, Operator)
    operators = (operator,) if single else tuple(operator)
    for o in operators:
        if (o.apply is None and o.apply_g is None
                and o.diag_g is None and o.coeffs is None):
            raise ValueError(
                "sweep_matrix_elements: an operator fills no slot")
        if (o.coeffs is None) != (o.couple is None):
            raise ValueError(
                "sweep_matrix_elements: a separable operator needs both "
                "coeffs and couple")

    nr_log = geom.nb_logical if nb_rows is None else int(nb_rows)
    if not 1 <= nr_log <= geom.nb_logical:
        raise ValueError(
            f"sweep_matrix_elements: nb_rows={nr_log} must lie in "
            f"[1, {geom.nb_logical}]")
    if nr_log < geom.nb_logical:
        from runtime.padding import padded_axis
        nr_pad = int(padded_axis(
            nr_log, int(mesh.shape["x"]),
            name="matrix-element sweep bra row carrier").carrier)
    else:
        nr_pad = geom.nb

    # THE BAND PAD, applied here so no caller states it (SlabIO ruling,
    # decisions.md 2026-08-04: padding is the infrastructure's business).
    # Pad bands are ψ = 0, so the extra rows AND columns of ⟨m|O|n⟩ are
    # exactly zero -- the product of an exact zero, not "close to zero".
    psi = pad_axis(psi, geom.p_prod, axis=1).array

    from lxkit import memory as _lx_mem
    _eff_room = (
        int(stage_plan.entry_room_bytes)
        if (room_bytes is None and stage_plan is not None) else room_bytes
    )
    agreed_room = _lx_mem.room_or_none(_eff_room, bucketed=False)
    plan = plan_sweep(
        geom, operators,
        room_bytes=(-1 if agreed_room is None else agreed_room),
    )
    panel_cap = _tile_cap_bytes(agreed_room)
    coeffs_cap = (
        _coeffs_cap_bytes(agreed_room)
        if coeffs_cap_bytes is None else max(1, int(coeffs_cap_bytes))
    )
    band = any(o.apply is not None for o in operators)
    rep = P()

    gvecs_j = jnp.asarray(gvecs, dtype=jnp.int32)
    gmask_j = jnp.asarray(gmask, dtype=jnp.float64)
    kvecs_j = jnp.asarray(kvecs, dtype=jnp.float64)
    # The box index is the largest table here (nk·N_r int32, replicated —
    # 759 MiB at VI3 12x12) and only a transforming operator reads it.
    bidx_j = jnp.asarray(box_index, dtype=jnp.int32) if band else None
    if band and sphere_tx is None:
        tx_b = SphereBoxPlan.from_box_index(box_index, geom.fft_grid)
        tx_g = SphereBoxPlan.from_gvecs_3d(gvecs, geom.fft_grid, mask=gmask)
        sphere_tx = SphereBoxPlan.union(tx_b, tx_g)
    elif not band:
        sphere_tx = None
    if band and sphere_tx is None and int(geom.ngrid) >= 32**3:
        raise RuntimeError(
            f"GATE mtxel_sweep_unpruned_fft: sweep_matrix_elements could not build a "
            f"SphereBoxPlan on production fft_grid={geom.fft_grid} "
            f"(ngrid={int(geom.ngrid)} >= 32^3); "
            "why: entering sphere_plan_context(None) silently falls back to unpruned "
            "full-box 3D FFTs; fix: pass concrete box_index/gvecs or explicit sphere_tx."
        )
    sphere_key = (sphere_tx.cache_key
                  if (sphere_tx is not None and not sphere_tx.is_full) else None)
    # The operator's runtime operands.  They are jit ARGUMENTS, so one
    # executable serves every value of them; anything the operator closes
    # over instead is a jaxpr constant and forces a lowering per value.
    op_consts, spans = [], []
    for o in operators:
        spans.append((len(op_consts), len(op_consts) + len(o.consts)))
        op_consts.extend(jnp.asarray(c) for c in o.consts)
    op_consts = tuple(op_consts)

    out_spec = tuple(geom.spec_block_for(int(o.ncomp)) for o in operators)
    # Strip runtime ``consts`` (e.g. V_H_r, V_T_r, V_loc) from the Operator
    # descriptors closed over by ``_sweep_body``: consts enter as runtime JIT
    # arguments ``*consts_``, so pinning them inside ``_cached_jit`` closures
    # would leak device potential grids for the entire lifetime of the process.
    body_ops = tuple(
        Operator(
            apply=o.apply, apply_g=o.apply_g, diag_g=o.diag_g,
            coeffs=o.coeffs, couple=o.couple,
            post=o.post, ncomp=o.ncomp, consts=(), key=o.key,
        )
        for o in operators
    )
    body = _sweep_body(geom, body_ops, tuple(spans), plan,
                       use_scan=bool(use_scan),
                       nb_rows_logical=nr_log, nb_rows_pad=nr_pad,
                       panel_cap_bytes=panel_cap,
                       coeffs_cap_bytes=coeffs_cap)

    def _run(psi, gvecs_, gmask_, kvecs_, bidx_, *consts_):
        ops = {"psi": jax.lax.with_sharding_constraint(
                   psi, NamedSharding(mesh, geom.spec_sphere_xy)),
               "kvec": kvecs_, "gvec": gvecs_, "gmask": gmask_}
        specs = {"psi": geom.spec_sphere_xy, "kvec": rep, "gvec": rep,
                 "gmask": rep}
        if band:
            ops["bidx"] = bidx_
            specs["bidx"] = rep
        per_rank = shard_map(
            body, mesh=mesh,
            in_specs=(specs,) + (rep,) * len(consts_),
            out_specs=out_spec, check_vma=False)
        return per_rank(ops, *consts_)

    # Opt-in buffer donation: default ``donate_psi=False`` preserves caller-owned
    # ψ buffers (e.g. ``gw.sc_iteration._PSI_G_CACHE``).  Streaming callers that
    # discard ``psi_G`` immediately (e.g. ``stream_q0_dipole_to_h5``) pass
    # ``donate_psi=True`` so XLA can reclaim ψ's HBM buffer once consumed.
    from distrib_la import cuda_lhs_jit
    from runtime.tiles import TILE_BYTES
    do_donate = bool(donate_psi)
    jit_kw = {"donate_argnums": (0,)} if do_donate else {}
    row_key = None if (nr_log == geom.nb_logical and nr_pad == geom.nb) else (nr_log, nr_pad)
    panel_key = None if int(panel_cap) == int(TILE_BYTES) else int(panel_cap)
    # Only include coeffs_cap in the cache key when separable nb-chunk tiling is
    # active at a non-default cap so live room fluctuations never cause recompiles.
    px_m, py_m = int(mesh.shape["x"]), int(mesh.shape["y"])
    max_raw_co_bytes = 0
    if (px_m > 1 or py_m > 1) and any(o.coeffs is not None for o in body_ops):
        K_plan = int(plan.k_tile)
        g_slab_p = int(plan.g_carrier) // (px_m * py_m)
        _to_sds = lambda a: (
            jax.ShapeDtypeStruct(a.shape, a.dtype)
            if hasattr(a, "shape") and hasattr(a, "dtype") else a
        )
        _p_psi = jax.ShapeDtypeStruct((1, geom.ns, g_slab_p), psi.dtype)
        _p_gv = jax.ShapeDtypeStruct((g_slab_p, 3), gvecs_j.dtype)
        _p_gm = jax.ShapeDtypeStruct((g_slab_p,), gmask_j.dtype)
        _p_kv = jax.ShapeDtypeStruct((3,), kvecs_j.dtype)
        for o, (a_i, b_i) in zip(body_ops, spans):
            if o.coeffs is None:
                continue
            cs_sds = tuple(_to_sds(c) for c in op_consts[a_i:b_i])
            _p_tree = jax.eval_shape(
                lambda p, gv, gm, kv, *cs, _fn=o.coeffs: _fn(p, gv, gm, kv, *cs),
                _p_psi, _p_gv, _p_gm, _p_kv, *cs_sds,
            )
            _p_leaves = jax.tree_util.tree_leaves(_p_tree)
            if not _p_leaves:
                continue
            per_b = K_plan * sum(
                int(np.prod(v.shape[:-1], dtype=np.int64)) * int(jnp.dtype(v.dtype).itemsize)
                for v in _p_leaves
            )
            max_raw_co_bytes = max(max_raw_co_bytes, per_b * int(geom.nb))
    if max_raw_co_bytes <= int(coeffs_cap):
        # Tiling is inactive: collapse to None unless an explicit override
        # disabled tiling above the default 2 GiB ceiling.
        coeffs_key = "untiled" if max_raw_co_bytes > int(_COEFFS_CAP_CEIL_BYTES) else None
    else:
        coeffs_key = None if int(coeffs_cap) == int(_COEFFS_CAP_CEIL_BYTES) else int(coeffs_cap)
    mesh_sig = (
        tuple(mesh.axis_names),
        tuple(mesh.devices.shape),
        tuple(int(d.id) for d in mesh.devices.flat),
    )
    fn = _cached_jit(
        'sweep_matrix_elements',
        (psi.shape, geom.ngkmax, geom.ns, nk, bool(use_scan),
         tuple((_operator_key(o), float(o.post), int(o.ncomp))
               for o in operators),
         geom.fft_grid, tuple(plan), mesh_sig, _sharding_key(psi)[1],
         None if bidx_j is None else tuple(bidx_j.shape),
         tuple((tuple(int(d) for d in c.shape), str(c.dtype))
               for c in op_consts),
         sphere_key, row_key, coeffs_key, do_donate, panel_key),
        lambda: cuda_lhs_jit(mesh, _run, **jit_kw))
    with sphere_plan_context(sphere_tx):
        blocks = fn(psi, gvecs_j, gmask_j, kvecs_j, bidx_j, *op_consts)
    return blocks[0] if single else blocks


# ---------------------------------------------------------------------------
# The boundary
# ---------------------------------------------------------------------------

def _host_chunk_bytes() -> int:
    """Payload cap for one collective in :func:`blocks_to_host`.

    THE SAME KNOB AS THE ROUTINE THIS ONE MIRRORS, not a second number.
    ``LORRAX_COLLECTIVE_CHUNK_MB`` is the calibrated per-instruction
    transport cap (default 128 MB; ``docs/reference/env_vars.md``), and
    ``common.collectives._owner_gather_chunk_bytes`` is its one resolver —
    imported here rather than re-derived, so a recalibration reaches this
    path too.  A hard-coded ``1 << 28`` stood here until 2026-08-05, which
    made this the only chunked collective in the tree that ignored the dial
    it claimed to follow.

    ONE DIFFERENCE IN HOW THE CAP IS SPENT, stated because in both places it
    means PER-RANK TRANSIENT: ``gather_indexed_blocks_to_owner`` divides the
    cap by ``world`` because ``process_allgather`` stacks one copy per rank;
    the gather below is a reshard to a fully replicated spec, whose
    transient is ONE chunk however large P is.  So the chunk extent here is
    ``cap // per_k`` with no world factor, and the two are consistent, not
    divergent.
    """
    from common.collectives import _owner_gather_chunk_bytes
    return _owner_gather_chunk_bytes()


def slice_band_matrix(
    mat: jax.Array,
    nb_target: int,
    mesh: Mesh,
    *,
    nb_target_pad: int | None = None,
) -> jax.Array:
    """Slice a 2D band-sharded matrix ``(..., nr_src, nc_src)`` at ``P(..., 'x', 'y')``
    to its leading ``[0, nb_target) x [0, nb_target)`` square on device.

    Preserves ``P(*lead, 'x', 'y')`` sharding, re-pads to ``nb_target_pad``
    (defaulting to :class:`SweepGeometry`'s band carrier), and zeros all rows
    and columns in ``[nb_target, nb_pad)``.  Zero disk I/O and zero replication.
    """
    from runtime.padding import padded_axis

    nb_t = int(nb_target)
    if nb_t <= 0:
        raise ValueError(f"slice_band_matrix: nb_target must be > 0, got {nb_t}")
    if mat.ndim < 2:
        raise ValueError(f"slice_band_matrix: expected >= 2D matrix, got shape {mat.shape}")
    if nb_target_pad is None:
        nb_pad = int(padded_axis(
            nb_t, mesh, name="band matrix slice",
            spec=band_sphere_spec(), axis=1).carrier)
    else:
        nb_pad = int(nb_target_pad)
    src_nr, src_nc = int(mat.shape[-2]), int(mat.shape[-1])
    if nb_t > src_nr or nb_t > src_nc:
        raise ValueError(
            f"slice_band_matrix: requested nb_target={nb_t} > source matrix ({src_nr}, {src_nc})"
        )
    if src_nr == nb_pad and src_nc == nb_pad and nb_t == nb_pad:
        return mat
    lead = (None,) * (mat.ndim - 2)
    out_sh = NamedSharding(mesh, P(*lead, "x", "y"))

    def _build():
        def _slice(x):
            sub = x[..., :min(nb_pad, src_nr), :min(nb_pad, src_nc)]
            pr = max(0, nb_pad - src_nr)
            pc = max(0, nb_pad - src_nc)
            if pr > 0 or pc > 0:
                pad_w = ((0, 0),) * (x.ndim - 2) + ((0, pr), (0, pc))
                sub = jnp.pad(sub, pad_w)
            if nb_t < nb_pad:
                idx = jnp.arange(nb_pad, dtype=jnp.int32)
                keep = (idx < nb_t)[:, None] & (idx < nb_t)[None, :]
                keep = keep.reshape((1,) * (x.ndim - 2) + (nb_pad, nb_pad))
                sub = jnp.where(keep, sub, jnp.zeros((), dtype=sub.dtype))
            return sub
        return jax.jit(_slice, out_shardings=out_sh)

    fn = _cached_jit(
        "slice_band_matrix",
        (tuple(int(s) for s in mat.shape), str(mat.dtype),
         _sharding_key(mat), nb_t, nb_pad, tuple(mesh.shape.items())),
        _build,
    )
    return fn(mat)


def slice_band_sphere(psi_G: jax.Array, nb_target: int, mesh: Mesh) -> jax.Array:
    """Slice a band-sharded sphere ``(nk, nb_src_pad, ns, ngkmax)`` to ``[0, nb_target)`` on device.

    Preserves ``band_sphere_spec()`` = ``P(None, ('x', 'y'), None, None)``,
    re-padding to the target's mesh-divisible carrier and zeroing any pad bands
    in ``[nb_target, nb_target_pad)``.  Zero disk I/O.
    """
    from runtime.padding import padded_axis

    nb_t = int(nb_target)
    if nb_t <= 0:
        raise ValueError(f"slice_band_sphere: nb_target must be > 0, got {nb_t}")
    spec = band_sphere_spec()
    nb_pad = int(padded_axis(
        nb_t, mesh, name="band sphere slice", spec=spec, axis=1).carrier)
    src_nb = int(psi_G.shape[1])
    if nb_t > src_nb:
        raise ValueError(
            f"slice_band_sphere: requested nb_target={nb_t} > source bands {src_nb}")
    if src_nb == nb_pad and nb_t == nb_pad:
        return psi_G
    out_sh = NamedSharding(mesh, spec)

    def _build():
        def _slice(x):
            if nb_pad <= src_nb:
                sub = x[:, :nb_pad, :, :]
            else:
                sub = jnp.pad(x, ((0, 0), (0, nb_pad - src_nb), (0, 0), (0, 0)))
            if nb_t < nb_pad:
                mask = (jnp.arange(nb_pad, dtype=jnp.int32) < nb_t)[None, :, None, None]
                sub = jnp.where(mask, sub, jnp.zeros((), dtype=sub.dtype))
            return sub
        return jax.jit(_slice, out_shardings=out_sh)

    fn = _cached_jit(
        "slice_band_sphere",
        (tuple(int(s) for s in psi_G.shape), str(psi_G.dtype),
         _sharding_key(psi_G), nb_t, nb_pad, tuple(mesh.shape.items())),
        _build,
    )
    return fn(psi_G)


def lift_band_sphere_to_4spinor(
    psi_2: jax.Array,
    gvecs,
    kvecs,
    bvec_cart_bohr,
    *,
    representation: str,
    mesh: Mesh,
) -> jax.Array:
    """In-memory kinetic-balance 2→4 spinor lift on ``band_sphere_spec()`` (zero WFN reread)."""
    from common.bispinor_init import lift_to_4spinor
    from common.collectives import replicate_to_mesh

    spec = band_sphere_spec()
    out_sh = NamedSharding(mesh, spec)
    rep_mode = str(representation).strip().lower()
    g_rep = replicate_to_mesh(np.asarray(gvecs, dtype=np.float64), mesh)
    k_rep = replicate_to_mesh(np.asarray(kvecs, dtype=np.float64), mesh)
    b_rep = replicate_to_mesh(np.asarray(bvec_cart_bohr, dtype=np.float64), mesh)

    def _build():
        def _lift(p2, g, k, b):
            return jax.lax.with_sharding_constraint(
                lift_to_4spinor(p2, g, k, b, representation=rep_mode), out_sh)
        return jax.jit(_lift, out_shardings=out_sh)

    fn = _cached_jit(
        "lift_band_sphere_4spinor",
        (tuple(int(s) for s in psi_2.shape), str(psi_2.dtype),
         _sharding_key(psi_2), rep_mode, tuple(mesh.shape.items())),
        _build,
    )
    return fn(psi_2, g_rep, k_rep, b_rep)


def blocks_to_host(H, *, nb: int, nb_rows: int | None = None,
                   owner_only: bool = False):
    """Sharded ``H[k, …, m_X, n_Y]`` → a host ``numpy`` array.

    THE BOUNDARY IS EXPLICIT AND IT IS NOT FREE.  ``sweep_matrix_elements``
    returns the block SHARDED, which is the point: no rank holds a full
    ``(nb, nb)``.  Consumers that keep that layout must NOT call this: the
    live G-space Hartree (``return_sharded=True``), the SC rebuild, and both
    artifact writers, which write from the shards through SlabIO
    (``file_io.kin_ion.write_kin_ion``, ``file_io.dipole.write_dipole``).
    What is left is host diagnostics that ask for the replicated table.

    ``owner_only=True`` keeps it on rank 0 and returns ``None`` elsewhere
    — the same contract ``collectives.gather_k_blocks(owner_only=True)``
    offers.  The gather runs in leading-axis chunks so a peer's transient
    is one chunk rather than the whole table; the chunk count is derived
    from replicated shapes, so every rank enters the same number of
    collectives.

    ``nb`` is the LOGICAL band count.  The sweep's output carries the
    mesh-padded extent and the pad rows and columns are exact zeros
    (products of a zero band); trimming them here is the caller stating
    logical shapes only, per decisions.md 2026-08-04.
    """
    from common.collectives import gather_to_host, process_rank

    nk = int(H.shape[0])
    tail = tuple(int(s) for s in H.shape[1:])
    per_k = int(np.prod(tail)) * 16
    step = max(1, min(nk, _host_chunk_bytes() // max(per_k, 1)))
    keep = (not owner_only) or process_rank() == 0

    mesh = H.sharding.mesh
    rep = NamedSharding(mesh, P(*([None] * H.ndim)))
    out = None
    for a in range(0, nk, step):
        chunk = H if step >= nk else H[a:a + step]
        # XLA's own all-gather, not a host-side one: constraining to a
        # fully replicated spec inside a jit is the reshard the transport
        # is certified on, and it lands ``gather_to_host`` on its
        # ``is_fully_replicated`` arm (a local read, no second collective).
        fn = _cached_jit(
            'mtxel_replicate', (chunk.shape, _sharding_key(chunk)),
            lambda: jax.jit(
                lambda x: jax.lax.with_sharding_constraint(x, rep)))
        blk = gather_to_host(fn(chunk))[..., :(nb if nb_rows is None else int(nb_rows)), :nb]
        if keep:
            if out is None:
                out = np.empty((nk,) + blk.shape[1:], dtype=blk.dtype)
            out[a:a + blk.shape[0]] = blk
    return out
