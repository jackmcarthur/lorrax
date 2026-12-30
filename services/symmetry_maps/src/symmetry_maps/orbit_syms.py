"""Real-space symmetry helpers for orbit-aware k-means.

Bridges between LORRAX's ``SymMaps`` (which stores rotations and the
BGW-convention fractional translations) and the row-vector fractional
convention used by the kmeans kernels.

Conventions
-----------
For a row-vector fractional position ``r``:

    image_row(r, s) = r @ Rinv[s].T  +  tau[s]                 (mod 1)
    fold_back(δ, s) = δ @ R[s].T

* ``R[s]``   = ``sym.R_grid[s]``      — acts on G-vectors (col convention)
* ``Rinv[s]`` = ``sym.Rinv_grid[s]``  — acts on real-space r (col convention)
* ``tau[s]`` = ``wfn.translations[s] / (2π)`` — BGW sign already baked in.

This is the same convention used by ``sym.validate_atomic_symmetries`` and
``charge_density._symmetrise_density``; see ``symmetry_maps.py:339-345``
for the canonical example.
"""
from __future__ import annotations

import dataclasses
import functools
import hashlib
import logging
import warnings

import numpy as np
import jax
import jax.numpy as jnp

from .lattice_rows import (_action_parts, _checked_lattice, _checked_rows,
                           flat_cell_key,
                           lattice_integer_action,
                           rows_of_cells)

#: A service is independently installable and imports no ``common.log``: it logs on the
#: ``lorrax.`` namespace directly (the handlers in ``common.log`` sit on that root).
_LOG = logging.getLogger("lorrax.symmetry_maps")


# ─────────────────────────────────────────────────────────────────────────
# Lattice / decorated-crystal spatial groups
# ─────────────────────────────────────────────────────────────────────────

_METRIC_RTOL = 1.0e-4


def _metric_preserving_integer_rotations(avec: np.ndarray) -> list[np.ndarray]:
    """Enumerate the bounded integer holohedry of a row-vector lattice."""
    A = np.asarray(avec, dtype=np.float64)
    if A.shape != (3, 3) or not np.all(np.isfinite(A)):
        raise ValueError(f"avec must be a finite (3, 3) array; got {A.shape}")
    if np.linalg.matrix_rank(A) != 3:
        raise ValueError("avec must contain three linearly independent vectors")

    G = A @ A.T
    gtol = _METRIC_RTOL * float(np.max(np.abs(G)))
    lambda_min = float(np.min(np.linalg.eigvalsh(G)))
    if lambda_min <= 0.0:
        raise ValueError("avec must define a positive-definite metric")

    # For column v_j of M, metric preservation gives
    # v_j.T @ G @ v_j == G[j,j].  The smallest metric eigenvalue therefore
    # supplies a finite component bound even for a highly skew primitive
    # basis whose valid integer rotations have entries outside {-1, 0, 1}.
    import itertools
    vector_pools = []
    for axis in range(3):
        bound = int(np.ceil(np.sqrt((float(G[axis, axis]) + gtol)
                                    / lambda_min)))
        pool = []
        for values in itertools.product(range(-bound, bound + 1), repeat=3):
            vector = np.asarray(values, dtype=np.int64)
            if abs(float(vector @ G @ vector) - float(G[axis, axis])) <= gtol:
                pool.append(vector)
        vector_pools.append(pool)

    rotations = []
    for col0 in vector_pools[0]:
        for col1 in vector_pools[1]:
            if abs(float(col0 @ G @ col1) - float(G[0, 1])) > gtol:
                continue
            for col2 in vector_pools[2]:
                if (abs(float(col0 @ G @ col2) - float(G[0, 2])) > gtol
                        or abs(float(col1 @ G @ col2) - float(G[1, 2])) > gtol):
                    continue
                M = np.column_stack((col0, col1, col2))
                if abs(round(np.linalg.det(M))) == 1:
                    rotations.append(M)
    return rotations


def lattice_grid_point_group(bvec, kgrid) -> np.ndarray:
    """Reciprocal-lattice point group acting on integer grid offsets.

    ``bvec`` contains Cartesian reciprocal basis vectors as rows. A
    fractional reciprocal action M preserves B B.T; on grid offsets it is
    D M D^-1, D=diag(kgrid). Keep only its integer (grid-preserving) rows.
    This geometry-only group defines quadrature partitions. It grants no
    symmetry to a wavefunction, density or operator, and is independent of
    which operations a WFN stores.
    """
    grid = np.asarray(kgrid)
    if (grid.shape != (3,) or grid.dtype.kind not in 'iu'
            or np.any(grid <= 0)):
        raise ValueError('kgrid must contain three positive integers')
    rows = []
    for rotation in _metric_preserving_integer_rotations(bvec):
        numerator = grid[:, None] * rotation
        if np.all(numerator % grid[None, :] == 0):
            rows.append(numerator // grid[None, :])
    return np.asarray(rows, dtype=np.int32)


#: Largest ``|N_a τ_a − integer|`` in grid steps for a translation to count as
#: on the FFT grid in :func:`fft_grid_pullback_perm` (fields on the box: the
#: density, the Hartree potential, the k-means weight).  Tighter than
#: :data:`symmetry_maps.lattice_rows.LATTICE_TAU_STEP_TOL` because a box has
#: at most a few hundred points per axis, where translations read from a WFN
#: sit 1e-12 of a step from the grid.
FFT_GRID_TAU_STEP_TOL = 1.0e-8

#: Maximum denominator for rational snapping of crystallographic translations.
TAU_SNAP_DENOMINATOR = 48
#: Tolerance within which a translation component snaps to exact ``p/q``.
TAU_SNAP_TOL = 1.0e-6


def exact_translations(
    tau,
    *,
    tol: float = TAU_SNAP_TOL,
    max_denominator: int = TAU_SNAP_DENOMINATOR,
) -> np.ndarray:
    """Snap each component within ``tol`` of a fraction ``p/q`` (``q <= max_denominator``)
    to exact ``float(Fraction(p, q))``; components outside ``tol`` stay unchanged."""
    from fractions import Fraction
    t = np.asarray(tau, dtype=np.float64).copy()
    tol_f = float(tol)
    max_den = int(max_denominator)
    for idx in np.ndindex(t.shape):
        val = float(t[idx])
        frac = Fraction(val).limit_denominator(max_den)
        if abs(float(frac) - val) <= tol_f:
            t[idx] = float(frac)
    return t


def _canonical_fractional_translation(tau: np.ndarray, tol: float) -> np.ndarray:
    """Canonical representative of a translation modulo lattice vectors."""
    out = np.mod(np.asarray(tau, dtype=np.float64), 1.0)
    boundary_tol = float(tol + 64.0 * np.finfo(np.float64).eps)
    out[(out <= boundary_tol) | (1.0 - out <= boundary_tol)] = 0.0
    return out


def _periodic_max_norm(left: np.ndarray, right: np.ndarray) -> float:
    """Chebyshev distance between two fractional points modulo the lattice."""
    delta = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    delta -= np.rint(delta)
    return float(np.max(np.abs(delta)))


def _atom_position_buckets(atom_crys: np.ndarray, species_id: np.ndarray,
                           tol: float):
    """Build periodic tolerance-grid buckets for decorated atom lookup."""
    key_period = max(1, int(np.rint(1.0 / tol)))
    keys = np.rint(atom_crys * key_period).astype(np.int64) % key_period
    buckets: dict[tuple[int, int, int, int], list[int]] = {}
    for atom_idx, (kind, key) in enumerate(zip(species_id, keys)):
        bucket_key = (int(kind), *(int(v) for v in key))
        buckets.setdefault(bucket_key, []).append(atom_idx)
    return key_period, buckets


def _maps_decorated_atoms(
    atom_crys: np.ndarray,
    species_id: np.ndarray,
    Rinv: np.ndarray,
    tau: np.ndarray,
    *,
    tol: float,
    key_period: int,
    buckets: dict[tuple[int, int, int, int], list[int]],
) -> bool:
    """Whether one forward Seitz action bijects atoms within each species."""
    images = np.mod(atom_crys @ Rinv.T + tau[None, :], 1.0)
    image_keys = np.rint(images * key_period).astype(np.int64) % key_period
    used = np.zeros(atom_crys.shape[0], dtype=bool)
    match_tol = float(
        tol + 64.0 * np.finfo(np.float64).eps
        * max(1, int(np.max(np.sum(np.abs(Rinv), axis=1)))))

    # Exact quantized buckets are the ordinary path.  Adjacent buckets are
    # searched only at a tolerance-cell boundary; the final floating check,
    # not the quantization, decides whether a pair matches.
    neighbor_offsets = ((dx, dy, dz)
                        for dx in (-1, 0, 1)
                        for dy in (-1, 0, 1)
                        for dz in (-1, 0, 1))
    neighbor_offsets = tuple(neighbor_offsets)
    for kind, image, key in zip(species_id, images, image_keys):
        matches = []
        for offset in neighbor_offsets:
            near_key = tuple(
                int((key[axis] + offset[axis]) % key_period)
                for axis in range(3))
            for target_idx in buckets.get((int(kind), *near_key), ()):
                if (not used[target_idx]
                        and _periodic_max_norm(
                            image, atom_crys[target_idx]) <= match_tol):
                    matches.append(target_idx)
        if not matches:
            return False
        # A deterministic nearest match makes repeated/coincident same-species
        # sites harmless while retaining a one-to-one decorated-atom map.
        target_idx = min(
            matches,
            key=lambda idx: (_periodic_max_norm(image, atom_crys[idx]), idx))
        used[target_idx] = True
    return bool(np.all(used))


def _validate_spatial_seitz_group(
    operations: list[tuple[np.ndarray, np.ndarray]], *, tol: float
) -> None:
    """Refuse an accepted table that lacks identity, inverses, or closure."""
    identity = np.eye(3, dtype=np.int64)
    zero = np.zeros(3, dtype=np.float64)
    max_row_sum = max(
        int(np.max(np.sum(np.abs(Rinv), axis=1)))
        for Rinv, _ in operations)
    group_tol = float(8.0 * tol * max(1, max_row_sum))
    by_rotation: dict[bytes, list[np.ndarray]] = {}
    for Rinv, tau in operations:
        rows = by_rotation.setdefault(Rinv.tobytes(), [])
        if any(_periodic_max_norm(tau, old) <= tol for old in rows):
            raise RuntimeError(
                "recover_atomic_space_group: duplicate Seitz operation")
        rows.append(tau)

    def _has_operation(Rinv, tau):
        return any(
            _periodic_max_norm(tau, stored_tau) <= group_tol
            for stored_tau in by_rotation.get(
                np.asarray(Rinv, dtype=np.int64).tobytes(), ()))

    identity_count = sum(
        np.array_equal(Rinv, identity)
        and _periodic_max_norm(tau, zero) <= group_tol
        for Rinv, tau in operations)
    if identity_count != 1:
        raise RuntimeError(
            "recover_atomic_space_group: identity operation was not recovered "
            f"exactly once (found {identity_count})")

    for row, (Rinv, tau) in enumerate(operations):
        inverse_rotation = np.rint(np.linalg.inv(Rinv)).astype(np.int64)
        inverse_tau = -(inverse_rotation @ tau)
        if not _has_operation(inverse_rotation, inverse_tau):
            raise RuntimeError(
                "recover_atomic_space_group: accepted Seitz table is missing "
                f"the inverse of row {row}")

    for left, (Rinv_a, tau_a) in enumerate(operations):
        for right, (Rinv_b, tau_b) in enumerate(operations):
            composed_rotation = Rinv_a @ Rinv_b
            composed_tau = Rinv_a @ tau_b + tau_a
            if not _has_operation(composed_rotation, composed_tau):
                raise RuntimeError(
                    "recover_atomic_space_group: accepted Seitz table is not "
                    f"closed; row {left} composed with row {right} is absent")


def recover_atomic_space_group(
    avec: np.ndarray,
    atom_crys: np.ndarray,
    atom_types: np.ndarray,
    *,
    tol: float = 1.0e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Recover the full spatial Seitz group of a decorated atomic crystal.

    This is the symmetry group for closing a *sampling set* of real-space
    centroids.  It depends only on the lattice, fractional atom positions,
    and species labels.  Electronic density, magnetism, time reversal,
    occupations, and WFN operation authorization are deliberately absent
    from the interface: rows returned here must never authorize an electronic
    symmetry reduction.

    Integer metric-preserving direct-space rotations are enumerated inside a
    finite bound derived from the lattice metric's smallest eigenvalue; no
    reduced/conventional-basis assumption is made.  For each rotation,
    candidate translations are obtained by mapping one deterministic anchor
    atom to every atom of the same species.  A candidate is retained only if
    the resulting affine action bijects *every* atom onto an atom of the same
    species modulo a lattice vector.  Determinants ``+1`` and ``-1`` are both
    retained, as are nonzero nonsymmorphic translations.  The accepted table
    is certified for identity, inverses, and affine Seitz closure before it is
    returned.

    Conventions
    -----------
    The returned rows obey the service's canonical BGW convention.  In
    column notation the forward action on atoms and centroids is

    ``r' = Rinv[s] @ r + tau[s]  (mod 1)``.

    ``R[s] = inv(Rinv[s])`` is the reciprocal/BGW ``mtrx`` row expected by
    :func:`centroid_source_map_and_wrap` and
    :func:`fft_grid_pullback_perm`.  Those functions take BGW translations,
    so pass ``2*pi*tau`` to them; :func:`orbit_images` consumes ``Rinv`` and
    fractional ``tau`` directly.

    Parameters
    ----------
    avec : (3, 3) real
        Real-space lattice vectors as rows, in any consistent length unit.
    atom_crys : (n_atom, 3) real
        Atomic positions in fractional lattice coordinates.
    atom_types : (n_atom,) array-like
        Species labels.  Only equality is physically meaningful.
    tol : float, optional
        Maximum componentwise minimum-image residual for an atomic match.

    Returns
    -------
    R, Rinv : (n_op, 3, 3) int32
        Reciprocal/BGW rotations and forward direct-space rotations.
    tau : (n_op, 3) float64
        Fractional Seitz translations in ``[0, 1)``.  The identity operation
        is row zero; all remaining rows have deterministic order.
    """
    if not np.isfinite(tol) or tol <= 0.0 or tol >= 0.5:
        raise ValueError(f"tol must be finite and in (0, 0.5); got {tol!r}")

    positions = np.asarray(atom_crys, dtype=np.float64)
    labels = np.asarray(atom_types)
    if positions.ndim != 2 or positions.shape[1:] != (3,):
        raise ValueError(
            f"atom_crys must be a finite (n_atom, 3) array; got {positions.shape}")
    if positions.shape[0] == 0 or not np.all(np.isfinite(positions)):
        raise ValueError("atom_crys must contain at least one finite position")
    if labels.ndim != 1 or labels.shape[0] != positions.shape[0]:
        raise ValueError(
            "atom_types must be one-dimensional with one label per atom; "
            f"got {labels.shape} for {positions.shape[0]} atoms")

    positions = _canonical_fractional_translation(positions, tol)
    try:
        _, species_id = np.unique(labels, return_inverse=True)
    except TypeError as exc:
        raise ValueError("atom_types must contain mutually comparable labels") from exc
    species_id = np.asarray(species_id, dtype=np.int64)

    # Choose the rarest species, then its lexicographically first site.  Every
    # valid operation must map that anchor to one of these same-species sites,
    # so this enumerates every possible translation without an O(n_atom^2)
    # candidate list.
    counts = np.bincount(species_id)
    anchor_kind = int(np.flatnonzero(counts == counts.min())[0])
    anchor_pool = np.flatnonzero(species_id == anchor_kind)
    anchor_order = np.lexsort((positions[anchor_pool, 2],
                               positions[anchor_pool, 1],
                               positions[anchor_pool, 0]))
    anchor_idx = int(anchor_pool[anchor_order[0]])
    target_pool = anchor_pool[np.lexsort((positions[anchor_pool, 2],
                                          positions[anchor_pool, 1],
                                          positions[anchor_pool, 0]))]

    key_period, buckets = _atom_position_buckets(positions, species_id, tol)
    accepted: list[tuple[np.ndarray, np.ndarray]] = []
    for Rinv in _metric_preserving_integer_rotations(avec):
        anchor_image = Rinv @ positions[anchor_idx]
        candidates: list[np.ndarray] = []
        for target_idx in target_pool:
            tau = _canonical_fractional_translation(
                positions[target_idx] - anchor_image, tol)
            if any(_periodic_max_norm(tau, old) <= tol for old in candidates):
                continue
            candidates.append(tau)
        candidates.sort(key=lambda row: tuple(float(v) for v in row))
        for tau in candidates:
            if _maps_decorated_atoms(
                    positions, species_id, Rinv, tau, tol=tol,
                    key_period=key_period, buckets=buckets):
                snap_tol = min(float(tol), 1.0e-4)
                tau_snap = _canonical_fractional_translation(
                    exact_translations(tau, tol=snap_tol), tol)
                accepted.append((Rinv.copy(), tau_snap.copy()))

    _validate_spatial_seitz_group(accepted, tol=tol)

    identity = np.eye(3, dtype=np.int64)
    zero = np.zeros(3, dtype=np.float64)
    def _operation_key(operation):
        Rinv, tau = operation
        is_identity = (np.array_equal(Rinv, identity)
                       and _periodic_max_norm(tau, zero) <= tol)
        return ((0 if is_identity else 1),
                *(int(v) for v in Rinv.reshape(-1)),
                *(float(v) for v in tau))

    accepted.sort(key=_operation_key)
    Rinv_table = np.asarray([row[0] for row in accepted], dtype=np.int32)
    tau_table = np.asarray([row[1] for row in accepted], dtype=np.float64)
    R_table = np.rint(np.linalg.inv(Rinv_table)).astype(np.int32)
    return R_table, Rinv_table, tau_table


def filter_lattice_invariant_group(
    lattice,
    R,
    Rinv,
    tau,
    *,
    tau_snap_tol: float = TAU_SNAP_TOL,
    tau_step_tol: float = FFT_GRID_TAU_STEP_TOL,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Snap near-rational translations and retain the exact subgroup preserving ``lattice``.

    Every kept op satisfies both ``M_a * Rinv[s,a,b] % M_b == 0`` and
    ``|M_a * tau[s,a] - rint(M_a * tau[s,a])| <= tau_step_tol``.
    The stabilizer of a lattice in any finite space group is automatically a closed
    subgroup; closure and identity are explicitly verified before returning.
    Returns ``(R_keep, Rinv_keep, tau_keep, kept_mask)``.
    """
    from .lattice_rows import lattice_integer_action
    lat = _checked_lattice(lattice)
    R_arr = np.asarray(R, dtype=np.int32).reshape(-1, 3, 3)
    Rinv_arr = np.asarray(Rinv, dtype=np.int32).reshape(-1, 3, 3)
    tau_arr = _canonical_fractional_translation(
        exact_translations(tau, tol=tau_snap_tol), tau_snap_tol)
    # For coarse FFT boxes (M_a <= 512, step >= 2e-3 >> 1e-6), also snap shifted-origin
    # fractions k / M_a with denominator > 48 (e.g. 1/60 on a 60^3 grid) safely.
    for a in range(3):
        if int(lat[a]) <= 512:
            scaled = tau_arr[:, a] * float(lat[a])
            nearest = np.rint(scaled)
            close = np.abs(scaled - nearest) <= float(tau_snap_tol) * float(lat[a])
            tau_arr[close, a] = (nearest[close].astype(np.int64) % int(lat[a])) / float(lat[a])
    _, _, ok = lattice_integer_action(lat, Rinv_arr, tau_arr, tau_step_tol=tau_step_tol)
    if not ok.any():
        eye = np.eye(3, dtype=np.int32)[None]
        return eye, eye.copy(), np.zeros((1, 3), dtype=np.float64), np.zeros(len(ok), dtype=bool)
    R_k, Rinv_k, tau_k = R_arr[ok], Rinv_arr[ok], tau_arr[ok]
    try:
        _validate_spatial_seitz_group(
            [(ri.astype(np.int64), tk) for ri, tk in zip(Rinv_k, tau_k)],
            tol=max(float(tau_snap_tol), 1.0e-6),
        )
    except RuntimeError as exc:
        if "GATE " in str(exc):
            raise
        warnings.warn(
            "filter_lattice_invariant_group: lattice-invariant Seitz subset failed "
            f"group validation ({exc}); falling back to trivial P1 on "
            f"lattice={tuple(int(v) for v in lat)}.",
            RuntimeWarning,
            stacklevel=2,
        )
        eye = np.eye(3, dtype=np.int32)[None]
        id_mask = np.zeros(len(ok), dtype=bool)
        return eye, eye.copy(), np.zeros((1, 3), dtype=np.float64), id_mask
    return R_k, Rinv_k, tau_k, ok

def grid_point_image_perm(fft_grid, M) -> np.ndarray:
    """FFT-grid permutation of a SYMMORPHIC INTEGER point-group operation.

    ``perm[p]`` is the FLAT index of ``(M · n_p) mod N`` for every grid point
    ``n_p`` of an ``N = (Nx, Ny, Nz)`` FFT box, in C order.  Gather with it
    (``field.ravel()[perm]``) to move a grid-sampled field by ``M``.

    THIS IS S4 OF THE r-GRID CONSOLIDATION, and it is the one member of that
    family with NO ROUNDING QUESTION AT ALL: integers in, integers out, ``%``
    on integers.  That is why it is separate from
    :func:`centroid_source_map_and_wrap` and :func:`fft_grid_pullback_perm`
    rather than routed through them — those two exist to manage a
    float-to-grid snap that does not arise here, and sending this through
    either would import a hazard it does not have.

    τ = 0 BY CONSTRUCTION.  ``M`` must be a symmorphic integer operation that
    maps the grid to itself, e.g. a row of
    :func:`recover_symmorphic_density_point_group`.  There is no translation
    argument, because a non-symmorphic τ is not generally a grid vector and
    the caller would have to round it — which is the hazard above.

    Replaces two byte-identical open-codings (this module's density-invariance
    filter and ``centroid/charge_density.py``'s ``symmetrize_on_grid``), which
    also shared the radix flatten on the following line.
    """
    N = np.asarray(fft_grid, dtype=np.int64).reshape(3)
    ix, iy, iz = np.meshgrid(*(np.arange(int(n)) for n in N), indexing="ij")
    n_idx = np.stack([ix.ravel(), iy.ravel(), iz.ravel()], axis=1)   # (P, 3)
    img = (n_idx @ np.asarray(M, dtype=np.int64).T) % N[None, :]
    return (img[:, 0] * (N[1] * N[2]) + img[:, 1] * N[2] + img[:, 2])


# ─────────────────────────────────────────────────────────────────────────
# Orbit utilities
# ─────────────────────────────────────────────────────────────────────────

@jax.jit
def orbit_images(reps: jnp.ndarray,
                 Rinv: jnp.ndarray,
                 tau: jnp.ndarray) -> jnp.ndarray:
    """Apply BGW r-action ``r' = Rinv·r + τ`` (mod 1) to every rep.

    BGW's space-group action on real-space points is
    ``r' = mtrx⁻¹ · r + τ`` where ``mtrx = wfn.sym_matrices`` and
    ``τ = wfn.translations / (2π)``.  Pass ``Rinv = inv(mtrx)`` (=
    ``sym.Rinv_grid``).  Verified by ``validate_atomic_symmetries`` on
    Si Fd-3m: 96/96 atom mappings pass with this convention,
    48/96 with the wrong-direction ``mtrx · r + τ`` action.

    For symmorphic systems (CrI3, MoS2: τ=0) the choice of matrix
    direction is moot — both produce the same orbit set because the
    group is closed under inversion.  For non-symmorphic systems
    (Si Fd-3m glides), only the BGW convention closes the orbit
    properly.
    """
    def _wrap1(Ri, t):
        img = (reps @ Ri.T + t) % 1.0
        return jnp.where(img >= 1.0, 0.0, img)
    return jax.vmap(_wrap1)(Rinv, tau)


_CANON_INV = np.int64(10**12)
"""Integer precision for canonicalisation lex keys: 12 digits → 1 ppm
resolution on fractional coords ([0, 1)). Coarser than fp64 noise (1e-15)
by ~3 orders of magnitude — enough to absorb single-op drift without
collapsing distinct orbit members.

A NUMPY SCALAR, AND THE DTYPE IS THE REASON IT IS NOT A PYTHON ``int``.
This used to be ``jnp.int64(10**12)``, which is a jax Array — and building
one at module scope MEANS INITIALISING A BACKEND AT IMPORT TIME, because
``jnp.int64`` goes through ``asarray`` → ``device_put`` → "which device?".
So ``import symmetry_maps`` (the public API re-exports from
:mod:`symmetry_maps.qirr_store`, which imports this module) could not
complete in any process that had no usable backend, whatever it was going
to do with the package.  That is not hypothetical: it is what took the
whole ``test_symmetry_maps_import_isolation`` file red on Perlmutter on
2026-08-08, where ``lxkit``'s stripped ``python -S`` child inherits a
``JAX_PLATFORMS`` naming ``cuda`` and cannot reach the CUDA plugin, and it
would equally refuse an import under ``JAX_PLATFORMS=''`` on a node whose
GPUs are all taken.  A table library must be IMPORTABLE without a device;
it needs one to COMPUTE, and only then.

``np.int64`` and not ``10**12`` because the two do not promote alike:
a numpy scalar is STRONGLY typed in jax's lattice exactly as the jax
scalar was, a Python ``int`` is weak and would let the multiply below take
its dtype from ``images`` instead of pinning it.  Same bits out, no device
in.  ``tests/test_symmetry_maps_orbit_syms_import_edge`` is the twin: put
a ``jnp.`` call back at module scope and the isolation cells go red again.
"""


def _orbit_lex_winner(images: jnp.ndarray) -> jnp.ndarray:
    """For each rep, the index s* of the lex-smallest orbit image.

    images: (n_sym, n_rep, 3) fp64 in [0, 1).
    Returns: (n_rep,) int32 — index in [0, n_sym).

    Uses integer lex ordering (`jnp.lexsort` on int64 triples) instead of a
    floating composite key. Robust against fp noise; deterministic.
    """
    keys = jnp.mod(jnp.round(images * _CANON_INV).astype(jnp.int64), _CANON_INV)  # (n_sym, n_rep, 3)
    # lexsort: rightmost key is primary. We want primary = x, secondary = y,
    # tertiary = z, so pass (z, y, x). Result is sorted indices along axis 0.
    n_rep = images.shape[1]
    def winner_for_rep(i):
        order = jnp.lexsort((keys[:, i, 2], keys[:, i, 1], keys[:, i, 0]))
        return order[0].astype(jnp.int32)
    return jax.vmap(winner_for_rep)(jnp.arange(n_rep))


@jax.jit
def canonicalize_orbit(reps: jnp.ndarray,
                       Rinv: jnp.ndarray,
                       tau: jnp.ndarray) -> jnp.ndarray:
    """Map each rep to the lex-smallest member of its orbit (integer-key
    lex). Idempotent. Static shape (n_rep, 3)."""
    images = orbit_images(reps, Rinv, tau)                 # (n_sym, n_rep, 3)
    best_s = _orbit_lex_winner(images)                      # (n_rep,)
    return jnp.take_along_axis(
        images, best_s[None, :, None], axis=0
    )[0]


# ─────────────────────────────────────────────────────────────────────────
# Centroid orbit permutation π_s : r_{π_s(μ)} = S_s r_μ + τ_s  (mod 1)
# ─────────────────────────────────────────────────────────────────────────

def r_action_forward_one(points, Rinv_s, tau_s, *, wrap):
    """:func:`r_action_forward` for ONE operation, jax-traceable.

    The single-op sibling, for callers inside ``jit`` / ``lax.fori_loop``
    that index one ``Rinv[s]`` at a time (``centroid/kmeans_isdf.py``'s Lloyd
    kernels).  ``wrap`` is required here for the same reason and carries the
    same meaning; see :func:`r_action_forward`.

    Uses explicit 3-component scalar FMA instead of ``points @ Rinv_s.T`` so
    XLA fuses the rotation directly into downstream distance kernels without
    emitting a K=3 cuBLAS GEMM inside scan/fori loops.
    """
    is_jax = (isinstance(points, (jax.Array, jax.core.Tracer))
              or isinstance(Rinv_s, (jax.Array, jax.core.Tracer))
              or isinstance(tau_s, (jax.Array, jax.core.Tracer)))
    xp = jnp if is_jax else np
    p = xp.asarray(points)
    R = xp.asarray(Rinv_s)
    t = xp.asarray(tau_s)
    p0, p1, p2 = p[..., 0], p[..., 1], p[..., 2]
    i0 = p0 * R[0, 0] + p1 * R[0, 1] + p2 * R[0, 2] + t[0]
    i1 = p0 * R[1, 0] + p1 * R[1, 1] + p2 * R[1, 2] + t[1]
    i2 = p0 * R[2, 0] + p1 * R[2, 1] + p2 * R[2, 2] + t[2]
    img = xp.stack((i0, i1, i2), axis=-1)
    return img % 1.0 if wrap else img


def snap_to_grid_and_split_wrap(images_frac, fft_grid):
    """Fractional r-images → ``(grid index in [0, N), lattice wrap L)``.

    THE ONE PLACE THE SNAP/WRAP POLICY LIVES, and the reason this function
    exists at all.  Both r-grid maps in this module need it, they need it in
    OPPOSITE DIRECTIONS, and until 2026-08-16 they each carried their own
    copy — so the rule below had to be upgraded TWICE, and only one of the two
    copies actually implemented it.

    Serves both directions because it takes the images already computed:
    the SOURCE map ``y = S·(r − τ)`` (:func:`centroid_source_map_and_wrap`)
    and the FORWARD map ``r' = Rinv·r + τ``
    (:func:`fft_grid_pullback_perm`) differ in how ``images_frac`` was built
    and not at all in how it must be split.

    SNAP TO GRID INTEGERS **BEFORE** THE FLOOR — this is the load-bearing
    line, and it is evidence, not taste.  Centroids and grid points live at
    multiples of ``1/fft_grid``; ``mtrx`` and ``τ`` are commensurate (BGW
    guarantee), so ``images_frac`` is also a multiple of ``1/fft_grid`` up to
    ~1e-17 of floating-point noise.  A naive ``np.floor`` flips an ``L``
    component from 0 → −1 whenever the true integer part is 0 and a tiny
    NEGATIVE noise lands on ``floor``'s discontinuity, **which produces a
    spurious ``exp(±iπ/2)`` phase in ``unfold_isdf_operator``**.  MEASURED at
    the ISDF noise floor on Si Fd-3m (24³ FFT, non-symmorphic τ): the
    unsnapped code gave **14 of 64 q at relative error ~0.8**.  Rounding to
    the grid first removes the discontinuity entirely.

    Anyone tempted to "simplify" this to ``images - np.floor(images)``: that
    is the code that produced those 14 q.

    Returns
    -------
    idx : (..., 3) int64
        The image's FFT-grid index, already reduced into ``[0, N)``.
    L : (..., 3) int64
        The integer lattice vector the image crossed — the umklapp wrap.
        :func:`centroid_source_map_and_wrap` CONSUMES this (it drives the
        ``exp(2πi q·L)`` phase on ζ); :func:`fft_grid_pullback_perm`
        DISCARDS it, for the reason written at that call site.
    """
    g = np.asarray(fft_grid, dtype=np.int64).reshape(3)
    images_int = np.rint(np.asarray(images_frac, dtype=np.float64) * g
                         ).astype(np.int64)
    L = np.floor_divide(images_int, g)
    return images_int - L * g, L


def centroid_source_map_and_wrap(
    r_mu_rows: np.ndarray,
    sym_matrices: np.ndarray,
    translations: np.ndarray,
    lattice: np.ndarray | tuple[int, int, int],
    *,
    validate: bool = True,
    extend_trs: bool = False,
    required_rows=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build (α_s, L_s) for the BGW-convention r-action ``r' = inv(mtrx)·r + τ``.

    For each target centroid μ and sym op s, compute the **source**
    centroid α(μ) and integer real-space lattice wrap L_μ such that

        y_μ = mtrx · (x_μ − τ) = x_{α(μ)} + L_μ,     L_μ ∈ ℤ³.

    Here ``mtrx = sym_matrices[s]``, ``x_μ = centroid frac coords``,
    ``τ = translations[s] / (2π)``.  ``mtrx`` is BGW's stored matrix
    (acts on G-vectors; BGW's r-action is ``r' = mtrx⁻¹·r + τ``).
    Confirmed by ``validate_atomic_symmetries``: 96/96 Si atom mappings
    pass with this convention; the wrong direction ``mtrx·r + τ`` gives
    48/96 and breaks Si Fd-3m closure (see
    ``reports/trs_sym_audit_2026-05-14/SYMMETRY_CONVENTIONS.md``).

    The user-math formula for the V_q unfold then reads:

        V_full[q1, μ', ν'] = exp(2π i q · (L_{μ'} − L_{ν'}))
                             · V_ibz[parent, α(μ'), α(ν')]

    where q = IBZ parent q in fractional reciprocal coords.
    ``unfold_isdf_operator`` consumes ``sym_perm = α`` and
    ``L_table = L`` directly (no argsort).
    For symmorphic systems (τ=0), both α and its inverse give the same
    orbit set (group closed under inversion), so the choice of "α" vs
    "π" direction is irrelevant; for non-symmorphic systems (Si Fd-3m
    glides) the α direction is required for the orbit to close.

    Parameters
    ----------
    r_mu_rows
        (n_rmu, 3) int — centroid positions as integer rows of ``lattice``,
        ``x_μ = r_mu_rows[μ] / lattice`` with ``0 <= row_a < lattice[a]``.
    sym_matrices
        (n_sym, 3, 3) int — BGW ``mtrx``.  These act on G-vectors
        (column convention); for r-space we use the inverse.  We
        compute ``Rinv = inv(S)`` here so callers can pass either
        ``wfn.sym_matrices[:ntran]`` or a pre-sliced ``R_grid``.
    translations
        (n_sym, 3) float — BGW ``tnp``.  Fractional translation is
        ``τ_frac = translations / (2π)``.
    lattice
        (3,) int — extents ``(M1, M2, M3)`` of the lattice the rows live
        on: the FFT grid for rows that are box cells, the centroid lattice
        of the bundle otherwise (:mod:`symmetry_maps.lattice_rows`).  The
        operations must map it onto itself (``τ × lattice`` integer,
        :func:`lattice_integer_action`); otherwise the rounded image does
        not land on a row — that's the orbit-closure failure mode.
    validate
        If True, asserts every row of the result is a permutation
        ``[0, n_rmu)``.  Set False only for offline diagnostics where
        the closure failure is the thing you want to inspect.
    required_rows
        Optional canonical action rows whose centroid permutations must exist.
        Other unavailable rows are wholly -1 with zero wraps; row IDs and
        the spatial/TRS split are preserved. None requires every row.
    extend_trs
        If True, return a ``(2·n_sym, n_rmu)`` table whose rows
        ``[n_sym:]`` duplicate rows ``[:n_sym]``.  This is the
        TRS-augmented variant: under time-reversal symmetry, real-space
        centroid coordinates r_μ are unchanged (TRS acts on momenta and
        complex-conjugates ψ, but leaves r fixed), so the permutation
        for a TRS-augmented op ``K ∘ {S | τ}`` coincides with the
        permutation for the bare spatial op ``{S | τ}``.  Pass
        ``extend_trs=True`` whenever the caller's ``full_to_irr_sym``
        values may exceed ``n_sym`` (i.e. come from
        ``SymMaps.irr_idx_q / sym_idx_q`` which uses the
        TRS-augmented ``sym_mats_k``).  See Agent 1's scope report at
        ``reports/trs_sym_audit_2026-05-14/agent_1_scope_report.md``
        Site #1 for the bug this option closes.

    Returns
    -------
    sym_perm
        ``(n_sym, n_rmu)`` int32 by default; ``(2·n_sym, n_rmu)`` int32
        when ``extend_trs=True``.  ``sym_perm[s, μ] = ν`` iff
        ``r_ν ≡ S_s r_μ + τ_s`` on the FFT grid.  For
        ``s ∈ [n_sym, 2·n_sym)`` the TRS-augmented row duplicates
        ``s - n_sym`` (TRS keeps r fixed).  The ζ-leg complex
        conjugation under TRS — for V_q bilinear in ζ this becomes
        ``V_{TRS-q, μ, ν} = conj(V_{q, μ, ν}) = V_{q, ν, μ}`` (last
        equality by V_q Hermiticity) — is applied at the V_q-unfold
        level (see ``symmetry_maps.unfold_isdf_operator``), NOT in
        ``sym_perm`` itself.
    L_table
        ``(n_sym, n_rmu, 3)`` int8 by default; ``(2·n_sym, n_rmu, 3)``
        when ``extend_trs=True``.  ``L_table[s, μ] = floor(S r_μ + τ)``
        — the integer real-space lattice vector by which the image
        exits the unit cell.  TRS rows duplicate spatial rows (r is
        fixed under TRS).  Used by ``unfold_isdf_operator`` to build the
        umklapp phase ``exp(2π i q · (L_μ − L_ν))``.

    Raises
    ------
    RuntimeError
        If orbit closure fails: i.e. for some (s, μ) the image of r_μ
        under {S_s | τ_s} doesn't land on any other centroid in the
        table.  Caller should regenerate the centroid set with
        ``kmeans_cli`` in orbit-aware mode, or pass identity-only sym.
    """
    fft_grid_np = _checked_lattice(
        np.asarray(lattice, dtype=np.int64).reshape(3))
    idx = np.asarray(r_mu_rows, dtype=np.int64)
    if idx.ndim != 2 or idx.shape[1] != 3:
        raise ValueError(
            f"r_mu_rows must be (n_rmu, 3); got {idx.shape}")
    idx = _checked_rows(idx, fft_grid_np, "centroid_source_map_and_wrap")
    n_rmu = int(idx.shape[0])

    S = np.asarray(sym_matrices, dtype=np.int64)
    if S.ndim != 3 or S.shape[1:] != (3, 3):
        raise ValueError(
            f"sym_matrices must be (n_sym, 3, 3); got {S.shape}")
    n_sym = int(S.shape[0])

    tau_frac = (np.asarray(translations, dtype=np.float64)[:n_sym]
                / (2.0 * np.pi))                              # (n_sym, 3)

    # Convert centroid FFT indices to fractional coords for the
    # transformation, then back to FFT indices after wrap.
    r_frac = idx.astype(np.float64) / fft_grid_np[None, :]    # (n_rmu, 3)

    # User-spec source-centroid + lattice-wrap decomposition:
    #   y_μ = mtrx · (x_μ − τ) = x_{α(μ)} + L_μ, with L_μ ∈ ℤ³.
    # BGW r-action ``r' = mtrx⁻¹ · r + τ`` ⇒ the SOURCE of x_μ under this
    # action is mtrx·(x_μ−τ); the integer part is the lattice wrap that
    # produces the umklapp phase exp(2π i q · L_μ) on ζ; the fractional
    # part mod 1 is the centroid index α(μ) we permute by.  See
    # SYMMETRY_CONVENTIONS.md.
    r_shifted = r_frac[None, :, :] - tau_frac[:, None, :]            # (n_sym, n_rmu, 3)
    # images_raw[s, μ, i] = (mtrx[s] · r_shifted[s, μ])_i = sum_j S[s,i,j] r_shifted[s,μ,j]
    images_raw = np.einsum('sij,srj->sri', S.astype(np.float64), r_shifted)
    # THE SNAP AND THE WRAP, through the one implementation
    # (:func:`snap_to_grid_and_split_wrap`).  THIS map KEEPS ``L``: it is the
    # lattice vector the image crossed, and it drives the umklapp phase
    # ``exp(2πi q·L_μ)`` on ζ.  The reason the snap must precede the floor —
    # and the 14/64 q at rel err ~0.8 that measured it — is written there.
    img_idx, L_wrap_i = snap_to_grid_and_split_wrap(
        images_raw, fft_grid_np)
    L_wrap = L_wrap_i.astype(np.int8)

    # Lattice cell → centroid row, through the one lookup of the service
    # (a cell table for a box, a sorted search for a lattice too fine for one).
    sym_perm = rows_of_cells(
        flat_cell_key(img_idx, fft_grid_np), flat_cell_key(idx, fft_grid_np),
        int(np.prod(fft_grid_np.astype(object))))                # (n_sym, n_rmu)

    required = np.arange(n_sym, dtype=np.int32)
    if required_rows is not None:
        rows = np.asarray(required_rows)
        n_rows = n_sym * (2 if extend_trs else 1)
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not rows.size
                or np.any(rows < 0) or np.any(rows >= n_rows)):
            raise ValueError("required_rows must name canonical centroid action rows")
        required = np.unique(rows % n_sym)

    if validate or required_rows is not None:
        bad = (sym_perm < 0)
        bad[np.setdiff1d(np.arange(n_sym), required)] = False
        if bad.any():
            bad_s, bad_mu = np.where(bad)
            ex_s, ex_mu = int(bad_s[0]), int(bad_mu[0])
            ex_idx = img_idx[ex_s, ex_mu].tolist()
            raise RuntimeError(
                f"centroid_source_map_and_wrap: centroid orbit closure "
                f"failed.  sym {ex_s} maps centroid μ={ex_mu} "
                f"(at row {idx[ex_mu].tolist()} of the lattice "
                f"{fft_grid_np.tolist()}) to row "
                f"{ex_idx}, which is NOT in the centroid table.  "
                f"Total failures: {int(bad.sum())} / {n_sym * n_rmu}.  "
                f"Regenerate centroids with orbit-aware kmeans or fall "
                f"back to identity-only sym."
            )
        # Each row should be a permutation.  O(n_sym · n_rmu): a bincount,
        # not a hash-unique (the full FFT grid passes through here).
        for s in required:
            if np.bincount(sym_perm[s], minlength=n_rmu).max(initial=0) > 1:
                raise RuntimeError(
                    f"centroid_source_map_and_wrap: sym_perm[{s}] is not a "
                    f"permutation — two distinct centroids map to the "
                    f"same image under sym {s}.  Likely cause: τ × "
                    f"fft_grid is not integer, so the rounded image "
                    f"collides with a different centroid.  Check "
                    f"``validate_atomic_symmetries`` on the WFN.")

    if required_rows is not None:
        available = np.all(np.sort(sym_perm, axis=1) == np.arange(n_rmu), axis=1)
        sym_perm[~available] = -1
        L_wrap[~available] = 0
    sym_perm = sym_perm.astype(np.int32)
    if extend_trs:
        # TRS keeps r fixed; the augmented rows duplicate the spatial
        # rows for BOTH sym_perm and L_wrap.  Doubling here makes the
        # tables index-compatible with the TRS-augmented
        # ``full_to_irr_sym`` values returned by ``SymMaps.irr_idx_q /
        # sym_idx_q`` (which range over ``[0, 2·ntran)``).  Without
        # this, a downstream gather of ``inv_perm[s]`` for ``s ≥
        # ntran`` silently clips to the last spatial row under JAX
        # ``mode='promise_in_bounds'``, producing wrong V_q at every
        # TRS-folded q (the headline bug — see
        # ``reports/trs_sym_audit_2026-05-14/agent_1_scope_report.md``).
        sym_perm = np.concatenate([sym_perm, sym_perm.copy()], axis=0)
        L_wrap = np.concatenate([L_wrap, L_wrap.copy()], axis=0)
    return sym_perm, L_wrap


def permutation_orbit_labels(permutations) -> np.ndarray:
    """Dense connected-component labels for a stack of permutations.

    This is the one conversion from a group action table to orbit identity.
    It deliberately knows nothing about centroid placement or device meshes.
    Labels are ordered by their first canonical row, so renumbering or
    reordering symmetry operations cannot change them.

    Parameters
    ----------
    permutations
        Integer ``(n_operation, n_point)`` table.  Each row must be a
        permutation of ``range(n_point)``.  Either forward or source/gather
        maps produce the same connected components.
    """
    perm = np.asarray(permutations)
    if perm.ndim != 2 or perm.dtype.kind not in "iu":
        raise ValueError(
            "permutation_orbit_labels: permutations must be a two-"
            "dimensional integer table; got "
            f"shape={perm.shape}, dtype={perm.dtype}.")
    n_points = int(perm.shape[1])
    if n_points < 1:
        raise ValueError(
            "permutation_orbit_labels: permutations must act on at least "
            "one point.")
    if perm.shape[0] > 0:
        # Validate range BEFORE casting to int32 so values like 2**32 cannot wrap to 0.
        if int(perm.min()) < 0 or int(perm.max()) >= n_points:
            for operation, row in enumerate(perm):
                if int(row.min()) < 0 or int(row.max()) >= n_points:
                    raise ValueError(
                        "permutation_orbit_labels: row "
                        f"{operation} is not a permutation of [0, {n_points}).")
    idx_dtype = np.int32 if n_points < (1 << 31) else np.int64
    perm = perm.astype(idx_dtype, copy=False)
    # Vectorized zero-SciPy Shiloach-Vishkin union-find with pointer jumping:
    # lowest canonical member is always the stable component root.
    parent = np.arange(n_points, dtype=idx_dtype)
    if perm.shape[0] > 0:
        seen = np.empty(n_points, dtype=np.bool_)
        for operation, row in enumerate(perm):
            seen.fill(False)
            seen[row] = True
            if not bool(seen.all()):
                raise ValueError(
                    "permutation_orbit_labels: row "
                    f"{operation} is not a permutation of [0, {n_points}).")
            # Fuse fast-start min-root reduction into the same cache-hot pass.
            np.minimum(parent, row, out=parent)
        while True:
            nxt = parent[parent]
            if np.array_equal(nxt, parent):
                break
            parent = nxt
        while True:
            changed = False
            for row in perm:
                pv = parent[row]
                if not np.array_equal(parent, pv):
                    diff = parent != pv
                    changed = True
                    du = parent[diff]
                    dv = pv[diff]
                    hi = np.maximum(du, dv)
                    lo = np.minimum(du, dv)
                    np.minimum.at(parent, hi, lo)
            if not changed:
                break
            while True:
                nxt = parent[parent]
                if np.array_equal(nxt, parent):
                    break
                parent = nxt
    _, labels = np.unique(parent, return_inverse=True)
    return labels.astype(np.int32)


# ─────────────────────────────────────────────────────────────────────────
# Orbit closure, as a MEASUREMENT you can hold — the public diagnostic
# ─────────────────────────────────────────────────────────────────────────

#: Closure tolerance, in fractional coordinates, and why this number.
#:
#: The committed centroid files are written to SIX DECIMALS, so a set that
#: is exactly closed still measures a residual of ~1e-6 — that is the text
#: file's rounding floor, not a defect (MEASURED on
#: ``si_cohsex_debug/centroids_frac_144.txt``: worst 1.000e-06 over all 48
#: ops).  A set that is genuinely NOT closed misses by a fraction of a
#: cell: 1.318e-01 on the 960 set and 1.718e-01 on the 480 set, which on
#: the 24³ grid those centroids live on is ~3-4 grid steps.  1e-5 sits an
#: order of magnitude above the rounding floor and four orders below the
#: real failures, so no plausible file lands in the gap.
CLOSURE_TOL_DEFAULT = 1.0e-5

#: Decimals used to build the exact-match lookup key.  Matches the
#: precision the centroid files are written at; images that hit a key are
#: scored against that one centroid instead of against all of them.
_CLOSURE_KEY_DECIMALS = 6

#: Image rows scored per pairwise block.  Bounds the temporary at
#: ``_CLOSURE_BLOCK · n_centroids · 3 · 8`` bytes (~70 MB at 3000
#: centroids) instead of letting the (n_sym, n_mu, n_mu, 3) tensor exist.
_CLOSURE_BLOCK = 1024

#: How far off a grid point a coordinate may sit, IN GRID STEPS, before
#: ``fft_grid`` is called a mismatch rather than rounding.  The committed
#: centroid files carry six decimals, so ``0.083333 × 24 = 1.999992`` —
#: MEASURED 8.000e-06 of a step on ``centroids_frac_960.txt``, which is the
#: file's own precision and not a defect.  A genuine grid mismatch (τ on
#: the wrong denominator, centroids from another FFT box) misses by an
#: appreciable fraction of a step, and anything past 0.5 collides with a
#: different grid point under ``np.rint``.  1e-2 is three orders above the
#: rounding and fifty times below the collision.
_GRID_COMMENSURATE_TOL = 1.0e-2


@dataclasses.dataclass(frozen=True)
class CentroidClosureVerdict:
    """What :func:`verify_centroid_orbit_closure` measured, and its verdict.

    A record, not a wrapper: it carries numbers a caller would otherwise
    recompute, in the same spirit as :class:`DensitySymmetryReport` — the
    service's other measurement-with-a-verdict.  The point of holding the
    per-op residual vector rather than a single bool is that the failure
    mode this guards against is *partial*: 47 of 48 ops violating with the
    identity clean is a completely different diagnosis from one op
    violating, and a bool cannot tell them apart.

    Attributes
    ----------
    closed
        ``True`` iff every image of every centroid under every op lands on
        a centroid within ``tol``.  THE PREREQUISITE for IBZ storage: if
        this is False the permutation α does not exist and the tensor
        cannot be unfolded at all (spec §2).
    tol
        The fractional-coordinate tolerance the verdict was taken at.
    n_sym, n_centroids
        Table extents the measurement ran over.
    worst_residual
        Largest per-image residual over all (op, centroid) pairs, in
        fractional coordinates, under :attr:`metric`.
    worst_op
        The op index attaining :attr:`worst_residual`.
    violating_ops
        EVERY op index whose worst residual exceeds ``tol``, ascending.
    residual_by_op
        ``(n_sym,)`` float64 — each op's worst residual.  Read-only.
    centroid_hash
        Strong hash of the centroid set, prefixed ``g:`` when it was taken
        over integer FFT-grid indices and ``f:`` when over fractional
        coordinates.  The prefix exists so a hash taken under one rule can
        never compare equal to one taken under the other.
    metric
        Names the residual: the minimum-image Euclidean distance in
        fractional coordinates.  Recorded on the verdict because it is the
        thing a future reader would otherwise have to guess when comparing
        a stored number against a fresh one.
    """

    closed: bool
    tol: float
    n_sym: int
    n_centroids: int
    worst_residual: float
    worst_op: int
    violating_ops: tuple[int, ...]
    residual_by_op: np.ndarray
    centroid_hash: str
    metric: str = "min_image_euclidean_frac"

    @property
    def n_violating(self) -> int:
        return len(self.violating_ops)

    def describe(self) -> str:
        """The loud form: every violating op index with its residual.

        Spec §6 gate 1 asks the refusal to name "the offending op index and
        residual" — plural, because the production failure is 47 ops, and a
        message that named only the first would read as a single bad op.
        """
        head = (
            f"centroid orbit closure: "
            f"{'CLOSED' if self.closed else 'NOT CLOSED'} — "
            f"{self.n_violating}/{self.n_sym} ops violating at tol="
            f"{self.tol:.1e}, worst {self.worst_residual:.3e} on op "
            f"{self.worst_op} ({self.n_centroids} centroids, metric "
            f"{self.metric}, centroids {self.centroid_hash})")
        if self.closed:
            return head
        rows, cur = [], []
        for s in self.violating_ops:
            cur.append(f"s={s}:{float(self.residual_by_op[s]):.3e}")
            if len(cur) == 6:
                rows.append("  " + "  ".join(cur))
                cur = []
        if cur:
            rows.append("  " + "  ".join(cur))
        return "\n".join([head, "  offending ops (index:worst residual):"]
                         + rows)

    def as_attr(self) -> str:
        """One line, for an HDF5 attr.  Stable enough to compare on."""
        return (f"{'closed' if self.closed else 'not_closed'} "
                f"tol={self.tol:.3e} worst={self.worst_residual:.6e} "
                f"worst_op={self.worst_op} "
                f"violating={self.n_violating}/{self.n_sym} "
                f"metric={self.metric}")

    def raise_if_not_closed(self, context: str = "") -> None:
        """REFUSE on a non-closed set.  Never warn and continue.

        A q_irr file written against a non-closed centroid set is silently
        unrecoverable — there is no α to invert with — so this is the one
        place the branch is taken, and it raises.
        """
        if self.closed:
            return
        where = f"{context}: " if context else ""
        raise RuntimeError(where + self.describe())

    def __str__(self) -> str:                      # pragma: no cover - repr
        return self.describe()


def _centroid_hash(frac: np.ndarray, fft_grid: np.ndarray | None) -> str:
    """sha256 of the centroid set, canonicalised so it is reproducible.

    On the grid when a grid is given (integers — exactly reproducible from
    any float representation that snaps to the same points), on the wrapped
    fractional coordinates rounded to :data:`_CLOSURE_KEY_DECIMALS`
    otherwise.  The two rules produce differently-PREFIXED digests on
    purpose: a ``g:`` hash and an ``f:`` hash of the same point set are not
    interchangeable and must never silently compare equal.
    """
    h = hashlib.sha256()
    if fft_grid is not None:
        grid = np.asarray(fft_grid, dtype=np.int64).reshape(3)
        idx = np.rint(np.asarray(frac, dtype=np.float64) * grid[None, :])
        idx = (idx.astype(np.int64) % grid[None, :])
        h.update(np.ascontiguousarray(idx, dtype=np.int64).tobytes())
        h.update(np.ascontiguousarray(grid, dtype=np.int64).tobytes())
        return "g:" + h.hexdigest()
    can = np.round(np.asarray(frac, dtype=np.float64) % 1.0,
                   _CLOSURE_KEY_DECIMALS) % 1.0
    h.update(np.ascontiguousarray(can, dtype=np.float64).tobytes())
    return "f:" + h.hexdigest()


_NEIGHBOR_26 = tuple(
    (dx, dy, dz)
    for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)
    if (dx, dy, dz) != (0, 0, 0)
)


def _min_image_residual(images: np.ndarray, cent: np.ndarray) -> np.ndarray:
    """Per-image minimum-image Euclidean distance to the NEAREST centroid in frac.

    Exact 3-pass pure-NumPy lookup (zero false negatives up to MAX_LATTICE_EXTENT=2,097,151):
      1. Multi-hit center-cell check ([lo, hi) in sorted 10^6 keys); certifies exactness
         wherever best <= margin (distance to center cell boundary).
      2. Multi-hit 26-neighbor periodic cell check ONLY for images with best > margin;
         certifies exactness wherever best < (1 - 1e-9) / base (by triangle inequality,
         every point outside the 27-cell neighborhood has min-image norm >= 1 / base).
      3. Chunked pairwise fallback ONLY for remaining misses (true distance >= 1e-6).
    """
    n_img = int(images.shape[0])
    if n_img == 0:
        return np.zeros(0, dtype=np.float64)
    n_cent = int(cent.shape[0])
    if n_cent == 0:
        return np.full(n_img, np.inf, dtype=np.float64)

    base = 10 ** _CLOSURE_KEY_DECIMALS          # 10^6; base^3 = 10^18 < 2^63 - 1
    inv_base = 1.0 / float(base)
    img_w = np.mod(np.asarray(images, dtype=np.float64), 1.0)
    cnt_w = np.mod(np.asarray(cent, dtype=np.float64), 1.0)

    def _cell_coords(a):
        return np.rint(a * float(base)).astype(np.int64) % base

    def _pack(k):
        return (k[:, 0] * base + k[:, 1]) * base + k[:, 2]

    ck = _cell_coords(cnt_w)
    ik = _cell_coords(img_w)
    ckey = _pack(ck)
    order = np.argsort(ckey, kind="stable")
    ckey_sorted = ckey[order]

    def _check_bucket(subset_idx: np.ndarray, keys: np.ndarray, best: np.ndarray) -> None:
        lo = np.searchsorted(ckey_sorted, keys, side="left")
        hi = np.searchsorted(ckey_sorted, keys, side="right")
        counts = hi - lo
        max_c = int(counts.max(initial=0))
        for offset in range(max_c):
            active = offset < counts
            if not active.any():
                break
            sub = subset_idx[active]
            c_idx = order[lo[active] + offset]
            d = img_w[sub] - cnt_w[c_idx]
            d -= np.rint(d)
            dist = np.sqrt((d * d).sum(axis=-1))
            best[sub] = np.minimum(best[sub], dist)

    out = np.full(n_img, np.inf, dtype=np.float64)
    all_idx = np.arange(n_img, dtype=np.int64)

    # Pass 1: all centroids in each image's center cell
    _check_bucket(all_idx, _pack(ik), out)

    # Exactness margin to center-cell boundary (safe conservative fp64 slack)
    off = img_w - ik.astype(np.float64) * inv_base
    off -= np.rint(off)
    margin = np.maximum(0.0, (0.5 - 1.0e-6) * inv_base - np.max(np.abs(off), axis=-1))

    # Pass 2: 26 periodic neighbor cells for boundary-proximate or unhit images
    need_27 = np.flatnonzero(out > margin)
    if need_27.size > 0:
        ik_sub = ik[need_27]
        for dx, dy, dz in _NEIGHBOR_26:
            nk = np.empty_like(ik_sub)
            nk[:, 0] = (ik_sub[:, 0] + dx) % base
            nk[:, 1] = (ik_sub[:, 1] + dy) % base
            nk[:, 2] = (ik_sub[:, 2] + dz) % base
            _check_bucket(need_27, _pack(nk), out)

    # Pass 3: exact chunked pairwise ONLY for points not certified < 1 / base
    miss = np.flatnonzero(out >= (1.0 - 1.0e-9) * inv_base)
    for beg in range(0, miss.size, _CLOSURE_BLOCK):
        blk = miss[beg:beg + _CLOSURE_BLOCK]
        d = img_w[blk][:, None, :] - cnt_w[None, :, :]
        d -= np.rint(d)
        out[blk] = np.sqrt((d * d).sum(axis=-1)).min(axis=1)
    return out


def verify_centroid_orbit_closure(
    centroids_frac,
    sym_matrices,
    *,
    tnp=None,
    tau=None,
    fft_grid=None,
    tol: float = CLOSURE_TOL_DEFAULT,
) -> CentroidClosureVerdict:
    """Is the centroid set closed under the space group?  MEASURE and say.

    Reconstructing ``W(Sq)`` from ``W(q)`` in the ISDF basis is a
    permutation of the (μ, ν) indices, and that permutation exists only if
    every symmetry maps the centroid set into itself.  This is the public
    diagnostic for that prerequisite: it asks, for every op ``s`` and every
    centroid ``x_μ``,

        y_μ = mtrx_s · (x_μ − τ_s)   (mod 1)

    — the same source-map decomposition :func:`centroid_source_map_and_wrap`
    builds α from — and reports how far ``y_μ`` lands from the nearest
    member of the set.  :func:`centroid_source_map_and_wrap` REFUSES on the
    same condition; this function is the form you can hold, compare and
    stamp into a file without catching an exception to learn the answer.

    THE 2π.  ``tnp`` in the WFN is ``2π·τ``.  Dividing by 2π is the whole
    difference between "every set looks unclosed, including the ones that
    are fine" and the truth, and it cost the author of
    ``SPEC_qirr_restart_tensors.md`` an hour and a wrong first answer.
    **This function is the one place in the service where that division
    lives**, and the reason it cannot go wrong here is that there is no
    positional slot for the translations at all: you must name which
    convention you are holding, ``tnp=`` (BGW's stored ``2π·τ``, which is
    what ``wfn.translations`` and ``mf_header/symmetry/tnp`` are) or
    ``tau=`` (already divided).  Exactly one, and passing neither or both
    is a ``ValueError``.  A caller who guesses gets a refusal, never a
    plausible wrong verdict.

    There is one extra guard, and it is asymmetric because only one
    direction is detectable: fractional translations are in [0, 1), so a
    ``tau=`` whose components exceed 1 is a ``tnp`` wearing the wrong
    keyword and is refused by name.  The reverse — a ``tnp=`` that is
    really a τ — cannot be detected, because a symmorphic deck has
    ``tnp = 0 = τ`` and every value in between is legal.

    Parameters
    ----------
    centroids_frac
        ``(n_mu, 3)`` float — centroid positions in fractional
        coordinates.  Wrapped to [0, 1) internally; the caller's array is
        never modified.
    sym_matrices
        ``(n_sym, 3, 3)`` int — BGW ``mtrx``, the same array
        :func:`centroid_source_map_and_wrap` takes.  Only the first
        ``n_sym`` rows that ``tnp``/``tau`` covers are used, so a
        TRS-augmented ``sym_mats_k`` may be passed as long as the
        translations match it row for row.
    tnp
        ``(n_sym, 3)`` float — BGW's stored ``2π·τ``.  Mutually exclusive
        with ``tau``.
    tau
        ``(n_sym, 3)`` float — fractional translations, already divided by
        2π.  Mutually exclusive with ``tnp``.
    fft_grid
        ``(3,)`` int, optional.  Does NOT change the residual: the metric
        stays the minimum-image Euclidean distance in fractional
        coordinates so the number is comparable with or without a grid.
        What it changes is (a) the centroid hash, which becomes the exact
        integer-index digest, and (b) an extra commensurability refusal —
        centroids that do not sit on the grid, or a τ that does not, are
        the mechanism by which a set "fails closure" for a reason that has
        nothing to do with the group.
    tol
        Fractional-coordinate tolerance; see :data:`CLOSURE_TOL_DEFAULT`
        for why the default is 1e-5 and not something tighter.

    Returns
    -------
    CentroidClosureVerdict
        Carries the verdict, every violating op index, the per-op worst
        residual and the centroid hash.  It does not raise on a non-closed
        set — call :meth:`CentroidClosureVerdict.raise_if_not_closed` for
        that, which is what the q_irr writer does.

    Examples
    --------
    MEASURED 2026-08-07 on the committed fixtures (24³ FFT grid, 48 ops)::

        si_cohsex_debug/centroids_frac_960.txt  worst 1.318e-01  47/48
        si_cohsex_debug/centroids_frac_144.txt  worst 1.000e-06   0/48
        si_bse_debug/centroids_frac_480.txt     worst 1.718e-01  47/48

    reproducing the table in ``SPEC_qirr_restart_tensors.md`` §2 exactly.
    """
    if (tnp is None) == (tau is None):
        raise ValueError(
            "verify_centroid_orbit_closure: pass exactly one of tnp= or "
            "tau=.  ``tnp`` is BGW's stored 2π·τ (mf_header/symmetry/tnp, "
            "wfn.translations); ``tau`` is the fractional translation "
            "itself.  There is no positional slot for either, on purpose: "
            "dividing by 2π at the wrong moment makes every centroid set "
            "look unclosed, including the ones that are fine.")
    if tnp is not None:
        tau_frac = np.asarray(tnp, dtype=np.float64) / (2.0 * np.pi)
    else:
        tau_frac = np.asarray(tau, dtype=np.float64)
        if tau_frac.size and float(np.abs(tau_frac).max()) > 1.0 + 1e-9:
            raise ValueError(
                f"verify_centroid_orbit_closure: tau= has a component of "
                f"magnitude {float(np.abs(tau_frac).max()):.6f}, but a "
                f"fractional translation lives in [0, 1).  These look like "
                f"BGW ``tnp`` = 2π·τ — pass them as tnp= and let this "
                f"function do the division.")
    if tau_frac.ndim != 2 or tau_frac.shape[1] != 3:
        raise ValueError(
            f"verify_centroid_orbit_closure: translations must be "
            f"(n_sym, 3); got {tau_frac.shape}")

    cent = np.asarray(centroids_frac, dtype=np.float64)
    if cent.ndim != 2 or cent.shape[1] != 3:
        raise ValueError(
            f"verify_centroid_orbit_closure: centroids_frac must be "
            f"(n_mu, 3); got {cent.shape}")
    cent = cent % 1.0
    n_mu = int(cent.shape[0])
    if n_mu == 0:
        raise ValueError(
            "verify_centroid_orbit_closure: empty centroid set; there is "
            "nothing for the group to act on.")

    S = np.asarray(sym_matrices, dtype=np.float64)
    if S.ndim != 3 or S.shape[1:] != (3, 3):
        raise ValueError(
            f"verify_centroid_orbit_closure: sym_matrices must be "
            f"(n_sym, 3, 3); got {S.shape}")
    n_sym = int(tau_frac.shape[0])
    if int(S.shape[0]) < n_sym:
        raise ValueError(
            f"verify_centroid_orbit_closure: {int(S.shape[0])} sym "
            f"matrices but {n_sym} translation rows; they index the same "
            f"op list and must agree.")
    S = S[:n_sym]

    grid = None
    if fft_grid is not None:
        grid = np.asarray(fft_grid, dtype=np.int64).reshape(3)
        if np.any(grid <= 0):
            raise ValueError(
                f"verify_centroid_orbit_closure: fft_grid must be "
                f"positive; got {grid.tolist()}")
        # Commensurability.  A centroid or a τ that is off-grid produces a
        # closure failure that says nothing about the GROUP — the rounded
        # image simply cannot land on a grid point.  Separate the two
        # diagnoses here rather than letting the residual carry both.
        for label, arr in (("centroids_frac", cent),
                           ("tau (= tnp/2π)", tau_frac % 1.0)):
            scaled = arr * grid[None, :]
            off = float(np.abs(scaled - np.rint(scaled)).max())
            if off > _GRID_COMMENSURATE_TOL:
                raise ValueError(
                    f"verify_centroid_orbit_closure: {label} is not "
                    f"commensurate with fft_grid {grid.tolist()} — worst "
                    f"off-grid offset {off:.3e} of a grid step.  That is a "
                    f"grid mismatch, not a closure verdict; fix the grid "
                    f"or omit fft_grid to score in pure fractional "
                    f"coordinates.")

    # y_μ = mtrx · (x_μ − τ)  (mod 1) — the SOURCE map, matching
    # centroid_source_map_and_wrap's decomposition y_μ = x_{α(μ)} + L_μ.
    residual_by_op = np.zeros(n_sym, dtype=np.float64)
    for s in range(n_sym):
        shifted = cent - tau_frac[s][None, :]
        images = (shifted @ S[s].T) % 1.0
        residual_by_op[s] = float(_min_image_residual(images, cent).max())

    residual_by_op.setflags(write=False)
    violating = tuple(int(s) for s in np.flatnonzero(residual_by_op > tol))
    worst_op = int(np.argmax(residual_by_op))
    return CentroidClosureVerdict(
        closed=(len(violating) == 0),
        tol=float(tol),
        n_sym=n_sym,
        n_centroids=n_mu,
        worst_residual=float(residual_by_op[worst_op]),
        worst_op=worst_op,
        violating_ops=violating,
        residual_by_op=residual_by_op,
        centroid_hash=_centroid_hash(cent, grid),
    )


# ─────────────────────────────────────────────────────────────────────────
# The ONE resolution point — verdict, mode, tables, reason, in one object
# ─────────────────────────────────────────────────────────────────────────

#: The consequence sentence, written once.  Every announcement of a
#: fallback carries this exact clause so that a log grep for it finds
#: every degraded run, whatever site resolved it.
FULL_BZ_CONSEQUENCE = (
    "q-grid symmetry reduction disabled; solving on the full BZ — "
    "restart tensors stay full-BZ; see verify_centroid_orbit_closure")


@dataclasses.dataclass(frozen=True)
class QgridSymmetryResolution:
    """What the q-grid reduction RESOLVED to, and why — one object.

    Before this existed, every consumer of the centroid permutation
    tables called :func:`centroid_source_map_and_wrap` inside its own
    ``try``/``except RuntimeError`` and, on the refusal, set its own
    private flag back to full-BZ.  Four sites, four spellings, and the
    only trace of the decision on a production run was a line one of them
    printed when ``verbose`` happened to be true — which at the W solve it
    is not.  That is the silent degradation the owner named: the run is
    ~8× slower and its restart tensors are 8× larger than the design
    intends, and nothing says so.

    This record replaces the exception-as-control-flow with an answer.
    :func:`resolve_qgrid_symmetry` takes the closure verdict ONCE, decides
    the mode from it, builds the tables when the mode allows them, and
    hands back everything a caller could want to know — including the
    sentence it should print.  Callers branch on :attr:`use_ibz`; nobody
    catches anything.

    Attributes
    ----------
    mode
        ``"ibz"`` or ``"full_bz"``.  The resolved mode, not a request.
    verdict
        The :class:`CentroidClosureVerdict` the decision was made on —
        always present, including on the ``"ibz"`` path, because the
        numbers are what a stamp or a report wants and recomputing them
        is how two answers to one question get born.
    sym_perm, L_table
        The tables, or ``None`` when ``mode == "full_bz"``.  Shapes are
        exactly what :func:`centroid_source_map_and_wrap` returns for the
        ``extend_trs`` that was asked for.
    reason
        Empty on the ``"ibz"`` path.  On ``"full_bz"``, one line naming
        WHY — either the closure verdict's own summary or the table
        builder's refusal (see :func:`resolve_qgrid_symmetry` for the
        second, rarer arm).
    n_sym_spatial
        The spatial op count the tables were built over, so a consumer
        that must interpret a TRS-augmented row index does not have to
        re-derive it from a shape.
    context
        Free text naming the call site, e.g. ``"V_q / W q-grid
        reduction"``.  It appears in the announcement, because "the
        centroid set is not closed" is a different operational fact
        depending on which centroid set is meant.
    """

    mode: str
    verdict: CentroidClosureVerdict
    sym_perm: np.ndarray | None
    L_table: np.ndarray | None
    reason: str
    n_sym_spatial: int
    context: str = ""

    @property
    def use_ibz(self) -> bool:
        """The one predicate callers branch on."""
        return self.mode == "ibz"

    @property
    def announce_key(self) -> tuple:
        """Dedup key for a once-per-run announcement.

        Keyed on the centroid set, not on the call site: the V_q pass,
        the W Dyson solve and every SC iteration resolve the SAME set and
        must speak once between them.  A bispinor deck carries two
        genuinely different sets (charge and transverse) whose closure
        can differ, and those are two different facts, so they get two
        keys and two lines.
        """
        return ("qgrid_symmetry_fallback", self.verdict.centroid_hash)

    def tables(self) -> tuple[np.ndarray, np.ndarray]:
        """``(sym_perm, L_table)``, or a refusal naming the mode.

        The accessor exists so that a caller which has already branched
        wrong gets an error that says which decision it ignored, instead
        of a ``TypeError`` on ``None`` several frames downstream.
        """
        if not self.use_ibz:
            raise RuntimeError(
                f"QgridSymmetryResolution.tables(): mode is "
                f"{self.mode!r}, so there are no unfold tables — the "
                f"centroid set does not admit them.  {self.reason}")
        return self.sym_perm, self.L_table

    def announcement(self) -> str | None:
        """The loud line, or ``None`` when nothing degraded.

        Returns the text; it does NOT print.  The service has no rank and
        no once-per-run memory — both belong to the process that runs the
        deck — so the announcement is composed here (where the numbers
        are) and emitted there (where rank 0 is).  The monorepo side of
        that seam is ``gw.qgrid_symmetry.resolve_qgrid_symmetry_tables``,
        which hands this string to ``ffi.gate.announce_once`` under
        :attr:`announce_key`.
        """
        if self.use_ibz:
            missing = np.flatnonzero(np.all(self.sym_perm == -1, axis=1))
            if missing.size:
                return (f"  q-grid centroid actions [{self.context}]: required transport is closed; "
                        f"unavailable canonical rows {missing.tolist()}. "
                        "Covariance diagnostics cover available centroid actions only; "
                        f"the physical symmetry group is unchanged. {self.verdict.as_attr()}")
            return None
        where = self.context or "q-grid symmetry reduction"
        return (
            f"\n  *** LORRAX q-grid symmetry: FALLBACK at {where} — the "
            f"centroid set is not orbit-closed.\n"
            f"      why:         {self.reason}\n"
            f"      consequence: {FULL_BZ_CONSEQUENCE}.\n"
            f"      fix:         regenerate the centroid set with the "
            f"orbit-aware k-means mode (centroid.kmeans_cli); the "
            f"per-op\n"
            f"                   residuals are on the verdict this "
            f"line was taken from. ***\n")

    def __str__(self) -> str:                      # pragma: no cover - repr
        tail = "" if self.use_ibz else f" — {self.reason}"
        return (f"q-grid symmetry: mode={self.mode} "
                f"(n_sym_spatial={self.n_sym_spatial}){tail}")


def resolve_qgrid_symmetry(
    r_mu_fft_idx,
    sym_matrices,
    *,
    tnp=None,
    tau=None,
    fft_grid,
    extend_trs: bool = True,
    tol: float = CLOSURE_TOL_DEFAULT,
    context: str = "",
    required_rows=None,
) -> QgridSymmetryResolution:
    """Resolve the q-grid reduction ONCE: verdict → mode → tables.

    THE DEFECT THIS CLOSES.  ``centroid_source_map_and_wrap`` refuses on a
    non-closed centroid set, correctly — but a refusal is only as loud as
    the ``except`` that receives it, and in this tree the receivers each
    degraded the whole run to the full BZ and said nothing a production
    log would show.  The q_irr work makes that fallback expensive
    (restart tensors stay 8× larger) and the Σ star spread makes it
    inaccurate (16.9 meV against 0.7 on a closed set), so it stops being
    a quiet default and becomes an announced, single-sited decision.

    Callers do not catch anything.  They call this, read
    :attr:`~QgridSymmetryResolution.use_ibz`, and — if they are the
    process that owns rank 0 — emit
    :meth:`~QgridSymmetryResolution.announcement` once.

    TWO WAYS TO LAND ON ``full_bz``, and they are different diagnoses:

    1. The verdict says the set is not closed.  This is the production
       case on the 960- and 480-centroid decks (47 of 48 ops violating),
       and the reason carries the worst op and its residual.
    2. The verdict says CLOSED and ``centroid_source_map_and_wrap`` still
       refuses.  The closure measurement scores the minimum-image
       distance in fractional coordinates; the table builder additionally
       needs the image to land on THIS FFT grid and needs each row to be
       a bijection.  A τ that is not commensurate with the grid, or two
       centroids that collide under rounding, fail the second without
       failing the first.  That refusal is caught HERE — the one place in
       the tree that catches it — and reported as its own reason, because
       "your centroids are not closed" would be a wrong diagnosis for it.

    Anything else raises: a bad shape or a mis-keyed translation is a
    programming error, and resolving it to a slower-but-running mode is
    how a convention bug survives to production.

    Parameters
    ----------
    r_mu_fft_idx
        ``(n_rmu, 3)`` int — centroid positions as integer FFT-grid
        indices, exactly what :func:`centroid_source_map_and_wrap` takes.
    sym_matrices
        ``(n_sym, 3, 3)`` int — BGW ``mtrx``, spatial ops only.
    tnp, tau
        The translations, under :func:`verify_centroid_orbit_closure`'s
        exclusive-keyword contract: ``tnp`` is BGW's stored ``2π·τ``,
        ``tau`` is the fractional translation.  Exactly one, named.  This
        function does no dividing of its own — it forwards, so the 2π
        still lives in exactly one place.
    fft_grid
        ``(3,)`` int — the grid ``r_mu_fft_idx`` indexes.  Required: the
        centroids are integers against it and their fractional
        coordinates cannot be recovered without it.
    extend_trs
        Forwarded to :func:`centroid_source_map_and_wrap`.  Default ``True``
        — every q-axis consumer in this tree indexes the tables with the
        TRS-augmented ``sym_idx_q``, and the one historical bug from
        getting this wrong was a silent clipped gather.
    tol
        Closure tolerance; see :data:`CLOSURE_TOL_DEFAULT`.
    context
        Names the call site for the announcement.
    required_rows
        Optional canonical centroid action rows required by the consumer.
        If full closure fails, measure their spatial subset; verdict op
        indices refer to the explicit spatial_rows list in its metric.
        Returned tables always retain the original canonical row IDs.

    Returns
    -------
    QgridSymmetryResolution
    """
    idx = np.asarray(r_mu_fft_idx)
    if idx.ndim != 2 or idx.shape[1] != 3:
        raise ValueError(
            f"resolve_qgrid_symmetry: r_mu_fft_idx must be (n_rmu, 3); "
            f"got {idx.shape}")
    grid = np.asarray(fft_grid, dtype=np.int64).reshape(3)
    if np.any(grid <= 0):
        raise ValueError(
            f"resolve_qgrid_symmetry: fft_grid must be positive; got "
            f"{grid.tolist()}")

    S = np.asarray(sym_matrices)
    n_sym_spatial = int(np.asarray(S).shape[0])

    # The verdict, taken in PURE FRACTIONAL coordinates.  ``fft_grid`` is
    # deliberately not forwarded: its only effects there are the
    # integer-index hash and a commensurability REFUSAL, and a refusal at
    # this point would convert a deck that has always degraded quietly
    # into a deck that raises.  The residual metric is identical with and
    # without it (the function says so), and the grid question is asked —
    # and answered with a message about the grid — by the table builder
    # below, which is the code that actually needs commensurability.
    cent_frac = idx.astype(np.float64) / grid[None, :].astype(np.float64)
    verdict = verify_centroid_orbit_closure(
        cent_frac, S, tnp=tnp, tau=tau, tol=tol)

    if required_rows is not None:
        rows = np.asarray(required_rows)
        n_rows = n_sym_spatial * (2 if extend_trs else 1)
        if (rows.ndim != 1 or rows.dtype.kind not in "iu" or not rows.size
                or np.any(rows < 0) or np.any(rows >= n_rows)):
            raise ValueError("required_rows must name canonical centroid action rows")
        spatial_rows = np.unique(rows % n_sym_spatial)
        if not verdict.closed:
            verdict = verify_centroid_orbit_closure(
                cent_frac, S[spatial_rows],
                tnp=None if tnp is None else np.asarray(tnp)[spatial_rows],
                tau=None if tau is None else np.asarray(tau)[spatial_rows], tol=tol)
            verdict = dataclasses.replace(
                verdict, metric=verdict.metric + ";spatial_rows=" + str(spatial_rows.tolist()))

    if not verdict.closed:
        head = verdict.describe().splitlines()[0]
        return QgridSymmetryResolution(
            mode="full_bz", verdict=verdict, sym_perm=None, L_table=None,
            reason=head, n_sym_spatial=n_sym_spatial, context=context)

    # Closed.  Build the tables.  ``validate=True`` is not redundant with
    # the verdict — see arm 2 in the docstring.
    try:
        sym_perm, L_table = centroid_source_map_and_wrap(
            idx.astype(np.int32),
            sym_matrices=S,
            translations=(np.asarray(tnp) if tnp is not None
                          else np.asarray(tau) * (2.0 * np.pi)),
            lattice=grid.astype(np.int32),
            validate=True,
            extend_trs=extend_trs,
            required_rows=required_rows,
        )
    except RuntimeError as exc:
        first = (str(exc.args[0]).splitlines()[0] if exc.args else str(exc))
        return QgridSymmetryResolution(
            mode="full_bz", verdict=verdict, sym_perm=None, L_table=None,
            reason=(f"closure measured CLOSED (worst "
                    f"{verdict.worst_residual:.3e} on op "
                    f"{verdict.worst_op}) but the permutation table "
                    f"refused on this FFT grid: {first}"),
            n_sym_spatial=n_sym_spatial, context=context)

    return QgridSymmetryResolution(
        mode="ibz", verdict=verdict, sym_perm=sym_perm, L_table=L_table,
        reason="", n_sym_spatial=n_sym_spatial, context=context)


# ─────────────────────────────────────────────────────────────────────────
# Full FFT-grid orbit permutation — used by ZetaLoader's q='full_bz' unfold.
# ─────────────────────────────────────────────────────────────────────────

@dataclasses.dataclass(frozen=True)
class PolarFFTFieldProjection:
    """A polar FFT field and the measured receipt for its group projection."""

    field: np.ndarray
    relative_movement: float
    relative_residual: float
    rotation_table_closure_defect: float
    floating_point_residual_bound: float
    relative_residual_tolerance: float
    n_symmetry_rows: int
    n_antiunitary_rows: int


def project_polar_fft_field(field, sym) -> PolarFFTFieldProjection:
    r"""Project a Cartesian polar field on an FFT grid onto crystal symmetry.

    ``field`` is ``(3,nx,ny,nz)``, a host array or a ``jax.Array``; a device
    field is projected on its device (the pullback table uploaded once) and
    returned there, with only the receipt scalars read back.  Every permitted
    row acts through the
    canonical real-space pullback from :func:`fft_grid_pullback_perm` and
    the polar, time-odd :meth:`SymMaps.cartesian_action`::

        (g J)_a(r_new) = R_forward[g]_{a b} J_b(r_old).

    Its antiunitary rows contain the one time-odd minus and act antilinearly
    through complex conjugation.  Time reversal does not move ``r``, so its
    row reuses the spatial pullback.  Antiunitary rows participate only when
    the live
    ``SymMaps.active_symmetry_rows`` authorizes them.  A measured global-TRS
    verdict authorizes the complete second half; a broken-global-TRS magnetic
    schema may authorize only specific antiunitary rows.

    The receipt measures the raw-to-projected movement and the worst
    covariance residual of the projected field over those same rows, both
    relative to the raw-field L2 scale (so a symmetry-required zero field
    is not divided by its own cancellation noise).

    The covariance acceptance bar is derived from the representation table,
    not chosen independently.  For the pullback composition ``g`` after
    ``h``, the exact affine product is

    ``S_gh = S_h @ S_g`` and
    ``tau_gh = tau_g + inv(S_g) @ tau_h (mod Z)``.

    The spatial row is identified by those two exact integer certificates;
    the antiunitary bit is the XOR.  If ``R`` were an exact representation,
    reindexing the group average would give zero covariance residual.  The
    rounded canonical Cartesian table instead gives the measured bound

    ``delta_R = max_(g,h) ||R_g @ R_h - R_gh||_2``.

    Because every pullback is a permutation, its contribution relative to
    the raw-field L2 norm is at most ``delta_R``.  The remaining group
    reduction is bounded by
    ``64 eps n_rows max(1, max_g(||R_g||_2)^2)``.  Their sum is the returned
    tolerance.  A
    local ``alpha·A`` operator built from the result is therefore eligible
    for the incumbent star-wedge matrix sweep without another symmetry rule.
    """
    on_device = isinstance(field, jax.Array)
    value = field if on_device else np.asarray(field)
    if value.ndim != 4 or value.shape[0] != 3:
        raise ValueError(
            "project_polar_fft_field: field must have shape "
            f"(3,nx,ny,nz); got {value.shape}.")
    if not on_device and not bool(np.all(np.isfinite(value))):
        raise ValueError("project_polar_fft_field: field contains non-finite values.")

    spatial_raw = np.asarray(sym.sym_matrices)
    if (not np.all(np.isfinite(spatial_raw))
            or not np.array_equal(spatial_raw, np.rint(spatial_raw))):
        raise ValueError(
            "project_polar_fft_field: SymMaps.sym_matrices must contain "
            "finite exact integers.")
    spatial = np.rint(spatial_raw).astype(np.int64)
    n_spatial = int(spatial.shape[0])
    if spatial.shape != (n_spatial, 3, 3) or n_spatial < 1:
        raise ValueError(
            "project_polar_fft_field: SymMaps.sym_matrices must have shape "
            f"(n,3,3), n>=1; got {spatial.shape}.")
    rotations = np.asarray(sym.cartesian_action(
        np.arange(2 * n_spatial, dtype=np.int32),
        axial=False, time_odd=True), dtype=np.float64)
    expected_rotations = (2 * n_spatial, 3, 3)
    if rotations.shape != expected_rotations:
        raise ValueError(
            "project_polar_fft_field: Cartesian action table has shape "
            f"{rotations.shape}, expected {expected_rotations}.")
    if not np.all(np.isfinite(rotations)):
        raise ValueError(
            "project_polar_fft_field: Cartesian action table contains "
            "non-finite values.")
    translations = np.asarray(sym.translations, dtype=np.float64)
    if translations.shape[0] < n_spatial or translations.shape[1:] != (3,):
        raise ValueError(
            "project_polar_fft_field: SymMaps.translations must cover every "
            f"spatial row; got {translations.shape}, need ({n_spatial},3).")
    if not np.all(np.isfinite(translations[:n_spatial])):
        raise ValueError(
            "project_polar_fft_field: SymMaps.translations contains "
            "non-finite values.")

    fft_grid = np.asarray(value.shape[-3:], dtype=np.int64)
    active_rows = np.asarray(sym.active_symmetry_rows, dtype=np.int32)
    if (active_rows.ndim != 1 or active_rows.size < 1
            or np.unique(active_rows).size != active_rows.size
            or np.any(active_rows < 0)
            or np.any(active_rows >= 2 * n_spatial)):
        raise ValueError(
            "project_polar_fft_field: SymMaps.active_symmetry_rows must be "
            f"a unique nonempty subset of [0,{2 * n_spatial}); got "
            f"{active_rows.tolist()}.")
    n_rows = int(active_rows.size)
    flat = value.reshape(3, -1)

    # Build an exact affine-group product table without comparing the full
    # O(N_grid) permutations pairwise.  BGW translations are commensurate
    # with the FFT grid.  Lift their per-axis grid integers to one common
    # denominator so operations with the same S but different tau remain
    # distinct and every product lookup is integer-only.
    tau_frac = translations[:n_spatial] / (2.0 * np.pi)
    tau_scaled = tau_frac * fft_grid[None, :]
    tau_grid = np.rint(tau_scaled).astype(np.int64)
    tau_off_grid = float(np.max(np.abs(tau_scaled - tau_grid)))
    if tau_off_grid > _GRID_COMMENSURATE_TOL:
        raise RuntimeError(
            "project_polar_fft_field: SymMaps.translations are not "
            f"commensurate with FFT grid {fft_grid.tolist()}; worst offset "
            f"is {tau_off_grid:.6e} of a grid step.  An exact affine "
            "closure certificate cannot be constructed.")

    # The pullback/source action is p_s(r) = S_s (r - tau_s).  On an
    # anisotropic grid, an integer S does not by itself prove that this maps
    # grid points to grid points: coefficient S[a,b]/N_b must be an integer
    # multiple of 1/N_a.  Certify N_a*S[a,b] divisible by N_b exactly.  With
    # tau on-grid above, snapping in fft_grid_pullback_perm is then lossless,
    # so affine closure below proves pullback[h][pullback[g]] == pullback[k]
    # without an O(n_sym^2*N_grid) comparison.
    grid_action_numerator = (
        fft_grid[None, :, None] * spatial)
    grid_action_remainder = (
        grid_action_numerator % fft_grid[None, None, :])
    incompatible = np.argwhere(grid_action_remainder != 0)
    if incompatible.size:
        row, out_axis, in_axis = (int(x) for x in incompatible[0])
        raise RuntimeError(
            "project_polar_fft_field: spatial row "
            f"{row} does not map anisotropic FFT grid "
            f"{fft_grid.tolist()} exactly under the source pullback "
            "S(r-tau): N_a*S[a,b] must be divisible by N_b, but "
            f"N[{out_axis}]*S[{out_axis},{in_axis}]="
            f"{int(grid_action_numerator[row, out_axis, in_axis])} is not "
            f"divisible by N[{in_axis}]={int(fft_grid[in_axis])}.")

    common_denominator = int(np.lcm.reduce(fft_grid))
    tau_common = (
        (tau_grid % fft_grid[None, :])
        * (common_denominator // fft_grid)[None, :]
    ) % common_denominator

    inverse_spatial = np.rint(np.linalg.inv(spatial)).astype(np.int64)
    identity = np.eye(3, dtype=np.int64)
    for row in range(n_spatial):
        if (not np.array_equal(spatial[row] @ inverse_spatial[row], identity)
                or not np.array_equal(
                    inverse_spatial[row] @ spatial[row], identity)):
            raise RuntimeError(
                "project_polar_fft_field: SymMaps.sym_matrices row "
                f"{row} has no exact integer inverse, so its affine group "
                "product cannot be certified.")

    affine_rows = {}
    for row in range(n_spatial):
        key = (tuple(int(x) for x in spatial[row].ravel()),
               tuple(int(x) for x in tau_common[row]))
        if key in affine_rows:
            raise RuntimeError(
                "project_polar_fft_field: spatial rows "
                f"{affine_rows[key]} and {row} encode the same exact affine "
                "operation; product-row authentication would be ambiguous.")
        affine_rows[key] = row

    rotation_table_closure_defect = 0.0
    active_set = {int(row) for row in active_rows}
    for g_value in active_rows:
        g = int(g_value)
        g_spatial = g % n_spatial
        g_antiunitary = int(g >= n_spatial)
        for h_value in active_rows:
            h = int(h_value)
            h_spatial = h % n_spatial
            h_antiunitary = int(h >= n_spatial)
            product_spatial = spatial[h_spatial] @ spatial[g_spatial]
            product_tau = (
                tau_common[g_spatial]
                + inverse_spatial[g_spatial] @ tau_common[h_spatial]
            ) % common_denominator
            product_key = (
                tuple(int(x) for x in product_spatial.ravel()),
                tuple(int(x) for x in product_tau),
            )
            product_spatial_row = affine_rows.get(product_key)
            if product_spatial_row is None:
                raise RuntimeError(
                    "project_polar_fft_field: permitted symmetry rows do not "
                    "close under their exact affine action: product "
                    f"g={g}, h={h} has S={product_spatial.tolist()}, "
                    f"tau_numerator={product_tau.tolist()} modulo "
                    f"{common_denominator}, with no matching spatial row.")
            product_row = product_spatial_row + (
                (g_antiunitary ^ h_antiunitary) * n_spatial)
            if product_row not in active_set:
                raise RuntimeError(
                    "project_polar_fft_field: active typed symmetry rows do "
                    f"not form a group: g={g}, h={h} require inactive row "
                    f"{product_row}; active={active_rows.tolist()}.")
            defect = float(np.linalg.norm(
                rotations[g] @ rotations[h] - rotations[product_row], ord=2))
            rotation_table_closure_defect = max(
                rotation_table_closure_defect, defect)

    max_rotation_norm = max(
        float(np.linalg.norm(rotations[row], ord=2))
        for row in active_rows)
    floating_point_residual_bound = float(
        64.0 * np.finfo(np.float64).eps * max(n_rows, 1)
        * max(1.0, max_rotation_norm ** 2))
    residual_tolerance = float(
        rotation_table_closure_defect + floating_point_residual_bound)

    rows = tuple(int(row) for row in active_rows)
    if on_device:
        # Exact integer pullback action certified above:
        # old_a = (src_coeff[s,a,b] * new_b + src_shift[s,a]) mod N_a.
        # Compute indices on-the-fly inside lax.scan so no (n_sym, n_rtot)
        # int32 table is permanently cached on GPU and HLO stays O(1).
        src_coeff_all = grid_action_numerator // fft_grid[None, None, :]
        spatial_rows = active_rows % n_spatial
        coeffs_active = (
            src_coeff_all[spatial_rows] % fft_grid[None, :, None]
        ).astype(np.int32)
        shifts_active = (
            -np.einsum("sab,sb->sa", src_coeff_all[spatial_rows],
                       tau_grid[spatial_rows])
        ) % fft_grid[None, :]
        shifts_active = shifts_active.astype(np.int32)
        is_anti = (active_rows >= n_spatial)
        active_rotations = np.ascontiguousarray(
            rotations[active_rows], dtype=np.float64)
        grid_shape = (int(fft_grid[0]), int(fft_grid[1]), int(fft_grid[2]))
        field_sh = getattr(value, "sharding", None)
        if (not isinstance(value, jax.core.Tracer)
                and isinstance(field_sh, jax.sharding.NamedSharding)):
            from jax.sharding import NamedSharding, PartitionSpec as P
            from lxkit import device_put_process_local
            rep = NamedSharding(field_sh.mesh, P())
            flat_sh = getattr(flat, "sharding", None)
            out_flat_sh = flat_sh if isinstance(flat_sh, NamedSharding) else rep
            projected, norms = _device_group_average(grid_shape, (out_flat_sh, rep))(
                flat,
                device_put_process_local(coeffs_active, rep),
                device_put_process_local(shifts_active, rep),
                device_put_process_local(is_anti, rep),
                device_put_process_local(active_rotations, rep),
            )
        else:
            projected, norms = _device_group_average(grid_shape)(
                flat,
                jnp.asarray(coeffs_active),
                jnp.asarray(shifts_active),
                jnp.asarray(is_anti),
                jnp.asarray(active_rotations),
            )
        norms = np.asarray(norms)
        if not bool(norms[-1]):
            raise ValueError("project_polar_fft_field: field contains non-finite values.")
        norms = norms[:-1]
    else:
        pullback = fft_grid_pullback_cached(
            spatial, translations[:n_spatial], fft_grid, validate=True)
        projected, norms = _group_average(
            flat, pullback, rotations, rows, n_spatial)
    tiny = np.finfo(np.float64).tiny
    raw_norm = max(float(norms[0]), tiny)
    movement = float(norms[1] / raw_norm)
    residual = max(float(n / raw_norm) for n in norms[2:])
    if not np.isfinite(residual) or residual > residual_tolerance:
        raise RuntimeError(
            "project_polar_fft_field: the group-averaged field did not "
            "close under its own permitted symmetry rows: relative residual "
            f"{residual:.6e} exceeds the derived representation bound "
            f"{residual_tolerance:.6e} = rotation-table closure defect "
            f"{rotation_table_closure_defect:.6e} + floating reduction "
            f"{floating_point_residual_bound:.6e} for {n_rows} rows.")
    out_field = projected.reshape(value.shape)
    if (on_device and not isinstance(value, jax.core.Tracer)
            and isinstance(getattr(value, "sharding", None), jax.sharding.NamedSharding)):
        out_field = jax.lax.with_sharding_constraint(out_field, value.sharding)
    return PolarFFTFieldProjection(
        field=out_field,
        relative_movement=movement,
        relative_residual=residual,
        rotation_table_closure_defect=rotation_table_closure_defect,
        floating_point_residual_bound=floating_point_residual_bound,
        relative_residual_tolerance=residual_tolerance,
        n_symmetry_rows=n_rows,
        n_antiunitary_rows=int(np.count_nonzero(active_rows >= n_spatial)),
    )


def fft_grid_pullback_perm(
    sym_matrices: np.ndarray,
    translations: np.ndarray,
    fft_grid: np.ndarray | tuple[int, int, int],
    *,
    validate: bool = True,
) -> np.ndarray:
    """Build the per-sym r-grid permutation table over the FULL FFT grid.

    Returns ``sym_perm[s, r_new] = r_old`` such that
    ``r_{r_new} ≡ S_s · r_{r_old} + τ_s`` on the FFT grid, where ``r_*``
    indexes the flat FFT grid in C-order
    (``r_flat = i_x * ny * nz + i_y * nz + i_z``).  This is the gather
    table the caller wants when expanding an IBZ-q ζ tensor onto the
    full BZ: ``ζ_full[q, r_new, μ] = ζ_ibz[i(q), sym_perm[s(q), r_new],
    π_{s(q)}^{-1}(μ)]``.

    Math
    ----
    Same convention as :func:`centroid_source_map_and_wrap`: BGW's
    ``mtrx`` acts on G-vectors; real-space r transforms by
    ``Rinv = inv(S)``.  We compute the forward image
    ``r' = Rinv · r + τ`` for every grid point, snap back to the FFT
    grid, and invert the resulting permutation so the output is a
    pull-back (``sym_perm[s, r_new] = r_old``) suitable for
    ``take_along_axis(zeta, sym_perm[s, :], axis=r)``.

    Failure mode
    ------------
    The orbit-closure assertion is automatic for the full FFT grid IF
    ``τ × fft_grid`` is integer (i.e. the fractional translation lands
    on a discrete grid point).  An off-grid translation is refused before
    snapping: rounding a uniform half-grid shift can still produce a perfect
    permutation, but it is a permutation of the wrong affine action.  In
    practice QE outputs satisfy this commensurability; if a future workflow
    breaks it, the loader refuses rather than silently corrupting the field.

    Parameters
    ----------
    sym_matrices, translations, fft_grid
        Same meaning as :func:`centroid_source_map_and_wrap`.  ``translations``
        is BGW's ``tnp`` (``τ_frac = tnp / (2π)``).
    validate
        If True, asserts every row of the result is a permutation of
        ``[0, n_rtot)``.

    Returns
    -------
    sym_perm
        ``(n_sym, n_rtot) int32`` — gather indices along the flat-r axis.
    """
    fg = np.asarray(fft_grid, dtype=np.int64).reshape(3)
    nx, ny, nz = int(fg[0]), int(fg[1]), int(fg[2])
    n_rtot = nx * ny * nz

    S = np.asarray(sym_matrices, dtype=np.int64)
    if S.ndim != 3 or S.shape[1:] != (3, 3):
        raise ValueError(
            f"sym_matrices must be (n_sym, 3, 3); got {S.shape}")
    n_sym = int(S.shape[0])
    tau_frac = (np.asarray(translations, dtype=np.float64)[:n_sym]
                / (2.0 * np.pi))                                # (n_sym, 3)
    # Real-space transform uses Rinv = inv(S).  Whether each operation maps
    # the grid onto itself is the service's one lattice test.
    Rinv = np.rint(np.linalg.inv(S)).astype(np.int64)            # (n_sym, 3, 3)
    coeff, shift, rotation_ok, tau_grid_residual = _action_parts(
        fg, Rinv, tau_frac)
    tau_grid = tau_frac * fg[None, :]
    bad_tau = np.argwhere(tau_grid_residual > FFT_GRID_TAU_STEP_TOL)
    if bad_tau.size:
        bad_sym, bad_axis = (int(v) for v in bad_tau[0])
        raise RuntimeError(
            "fft_grid_pullback_perm: fractional translation is not "
            f"commensurate with the FFT grid for sym {bad_sym}, axis "
            f"{bad_axis}: tau_frac={tau_frac[bad_sym].tolist()}, "
            f"tau*fft_grid={tau_grid[bad_sym].tolist()}, residual="
            f"{tau_grid_residual[bad_sym, bad_axis]:.6e}. Off-grid "
            "translations cannot be represented by an FFT-grid permutation.")

    # EXACT INTEGER ROUTE.  When every coefficient Rinv[a,b]*N_a/N_b is an
    # integer (the grid maps onto itself: always true for an FFT grid chosen
    # by QE for this group) and tau is on-grid (checked above), the snapped
    # image below is the integer (sum_b C[a,b] i_b + tau_grid_a) mod N_a
    # exactly: the float route's rounding noise never reaches 0.5.  Built one
    # operation at a time from broadcast 1-D axes, it gives the same table
    # without the (n_sym, n_rtot, 3) float temporaries (0.46 GB and 2.4 s of
    # a host einsum per call on the CrI3 80x80x250 grid, P2-E 2026-09-24).
    if rotation_ok.all():
        axes = (np.arange(nx, dtype=np.int64)[:, None, None],
                np.arange(ny, dtype=np.int64)[None, :, None],
                np.arange(nz, dtype=np.int64)[None, None, :])
        base = np.arange(n_rtot, dtype=np.int64)
        sym_perm = np.empty((n_sym, n_rtot), dtype=np.int32)
        for s in range(n_sym):
            coords = []
            for a in range(3):
                acc = int(shift[s, a])
                for b in range(3):
                    if coeff[s, a, b]:
                        acc = acc + int(coeff[s, a, b]) * axes[b]
                coords.append(np.mod(acc, fg[a]))
            img_flat = np.broadcast_to(
                coords[0] * (ny * nz) + coords[1] * nz + coords[2],
                (nx, ny, nz)).reshape(-1)
            if validate and np.bincount(img_flat, minlength=n_rtot).max() != 1:
                raise RuntimeError(
                    f"fft_grid_pullback_perm: sym_perm[{s}] is not a "
                    f"permutation of [0, n_rtot={n_rtot}).")
            sym_perm[s, img_flat] = base
        return sym_perm

    # Enumerate every grid point as (i_x, i_y, i_z) in flat C-order.
    ix, iy, iz = np.meshgrid(
        np.arange(nx), np.arange(ny), np.arange(nz), indexing='ij')
    r_idx = np.stack([ix.reshape(-1), iy.reshape(-1), iz.reshape(-1)],
                       axis=1).astype(np.int64)                  # (n_rtot, 3)
    r_frac = r_idx.astype(np.float64) / fg[None, :]              # (n_rtot, 3)

    # images[s, r] = r @ Rinv[s].T + τ[s]
    images = (np.einsum('rj,sij->sri', r_frac, Rinv.astype(np.float64))
              + tau_frac[:, None, :])

    # ---- THE ``L``-DISCARDING EXEMPTION, and it is NOT an oversight -------
    # This map DISCARDS the lattice wrap, and that is what makes it safe:
    # a grid-point permutation only cares WHICH grid point the image landed
    # on, never how many cells it crossed to get there.
    #
    # This used to be its own ``images - np.floor(images)`` on UNSNAPPED
    # floats — the exact construction that gave 14/64 q at rel err ~0.8 in
    # the SOURCE map, and which was harmless here for precisely the reason
    # above: an off-by-one in ``L`` cancels out of a quantity that never
    # reads ``L``.  It now shares the snapped kernel anyway, because a
    # correctness rule with one compliant and one non-compliant copy is a
    # rule that gets upgraded once and stays broken in the other place.
    #
    # DO NOT "unify" this with ``centroid_source_map_and_wrap`` on the
    # strength of them now calling the same helper.  They are opposite
    # DIRECTIONS (forward ``Rinv·r + τ`` here, source ``S·(r − τ)`` there),
    # the module docstring cites a silent 4 eV gap on hex systems from
    # confusing them, and only that one may consume the ``L`` this returns.
    img_idx, _L_unused = snap_to_grid_and_split_wrap(images, fg)

    radix1 = ny * nz
    radix2 = nz
    img_flat = (img_idx[..., 0] * radix1
                + img_idx[..., 1] * radix2
                + img_idx[..., 2])                                # (n_sym, n_rtot)

    # ``img_flat[s, r_old]`` is the destination index ``r_new`` of
    # the forward image: ``r_{r_new} ≡ S_s · r_{r_old} + τ_s``.
    # Invert to get the gather table: ``sym_perm[s, r_new] = r_old``.
    sym_perm = np.empty_like(img_flat)
    base = np.arange(n_rtot, dtype=np.int64)
    for s in range(n_sym):
        sym_perm[s, img_flat[s]] = base

    if validate:
        for s in range(n_sym):
            # A permutation hits every grid point exactly once: an O(n)
            # count of the forward images (np.unique sorted 1.6 M entries
            # per operation, 6.4 s of the 8.7 s table on the CrI3 grid).
            if np.bincount(img_flat[s], minlength=n_rtot).max() != 1:
                raise RuntimeError(
                    f"fft_grid_pullback_perm: sym_perm[{s}] is not a "
                    f"permutation of [0, n_rtot={n_rtot}).  Likely cause: "
                    f"τ × fft_grid is not integer for sym {s} "
                    f"(τ_frac={tau_frac[s].tolist()}, "
                    f"τ×fft_grid={(tau_frac[s] * fg).tolist()}).  Off-grid "
                    f"fractional translations are not yet supported by the "
                    f"ζ full-BZ unfold path."
                )

    return sym_perm.astype(np.int32)


def _group_average(flat, table, rotations, rows, n_spatial):
    """Host (NumPy) group average of a flat polar field and its receipt norms.

    Returns the projected field and ``[|J|, |P J - J|, |g P J - P J| per row]``.
    """
    def act(row, operand):
        source = operand[:, table[row % n_spatial]]
        if row >= n_spatial:
            source = np.conj(source)
        return rotations[row] @ source

    projected = np.zeros_like(flat, dtype=np.result_type(flat.dtype, np.float64))
    for row in rows:
        projected = projected + act(row, flat)
    projected = projected / float(len(rows))
    norms = [np.linalg.norm(flat), np.linalg.norm(projected - flat)]
    norms += [np.linalg.norm(act(row, projected) - projected) for row in rows]
    return projected, np.asarray(norms)


@functools.lru_cache(maxsize=8)
def _device_group_average(grid_shape: tuple[int, int, int], out_shardings=None):
    """:func:`_group_average` as one ``lax.scan``-based jitted program.

    Computes pullback indices on the fly from the certified integer affine
    coefficients ``(coeffs, shifts)`` inside ``lax.scan``, eliminating both
    the 2x96 Python HLO unroll and permanent GPU caching of ``(n_sym, n_rtot)``
    int32 permutation tables.
    """
    nx, ny, nz = (int(v) for v in grid_shape)
    nyz = ny * nz

    def _run(flat, coeffs, shifts, is_anti, active_rotations):
        out_dtype = jnp.result_type(flat.dtype, jnp.float64)
        flat_c = flat.astype(out_dtype)
        ix = jnp.arange(nx, dtype=jnp.int32)[:, None, None]
        iy = jnp.arange(ny, dtype=jnp.int32)[None, :, None]
        iz = jnp.arange(nz, dtype=jnp.int32)[None, None, :]

        def act(op, operand):
            coeff, shift, anti, rot = op
            ox = (coeff[0, 0] * ix + coeff[0, 1] * iy + coeff[0, 2] * iz + shift[0]) % nx
            oy = (coeff[1, 0] * ix + coeff[1, 1] * iy + coeff[1, 2] * iz + shift[1]) % ny
            oz = (coeff[2, 0] * ix + coeff[2, 1] * iy + coeff[2, 2] * iz + shift[2]) % nz
            idx = (ox * nyz + oy * nz + oz).reshape(-1)
            source = operand[:, idx]
            source = jnp.where(anti, jnp.conj(source), source)
            s0, s1, s2 = source[0], source[1], source[2]
            r0 = rot[0, 0] * s0 + rot[0, 1] * s1 + rot[0, 2] * s2
            r1 = rot[1, 0] * s0 + rot[1, 1] * s1 + rot[1, 2] * s2
            r2 = rot[2, 0] * s0 + rot[2, 1] * s1 + rot[2, 2] * s2
            return jnp.stack((r0, r1, r2), axis=0)

        ops = (coeffs, shifts, is_anti, active_rotations)

        def accum_step(acc, op):
            return acc + act(op, flat_c), None

        acc, _ = jax.lax.scan(accum_step, jnp.zeros_like(flat_c), ops)
        projected = acc / jnp.asarray(coeffs.shape[0], dtype=jnp.float64)

        def resid_step(_, op):
            return None, jnp.linalg.norm(act(op, projected) - projected)

        _, row_norms = jax.lax.scan(resid_step, None, ops)
        head_norms = jnp.stack((
            jnp.linalg.norm(flat).astype(jnp.float64),
            jnp.linalg.norm(projected - flat).astype(jnp.float64),
        ))
        finite_flag = jnp.all(jnp.isfinite(flat)).astype(jnp.float64)[None]
        return projected, jnp.concatenate((head_norms, row_norms, finite_flag))

    return jax.jit(_run, out_shardings=out_shardings) if out_shardings is not None else jax.jit(_run)


@functools.lru_cache(maxsize=4)
def _fft_grid_pullback_memo(matrices, matrices_shape, translations,
                            translations_shape, grid, validate):
    table = fft_grid_pullback_perm(
        np.frombuffer(matrices, dtype=np.int64).reshape(matrices_shape),
        np.frombuffer(translations, dtype=np.float64).reshape(translations_shape),
        np.asarray(grid, dtype=np.int64), validate=validate)
    table.flags.writeable = False
    return table


def fft_grid_pullback_cached(sym_matrices, translations, fft_grid, *,
                             validate: bool = True,
                             cache: bool = True) -> np.ndarray:
    """:func:`fft_grid_pullback_perm`, memoised on its exact inputs; READ-ONLY.

    The table depends only on the operations and the grid, and every
    self-consistent map asks for it again (scalar density and the polar
    current projection).  Keyed on the int64 matrices, float64 translations
    and grid by content, so a hit returns the very table a rebuild would.
    ``cache=False`` bypasses lookup and insertion for a one-pass consumer;
    the same builder still returns a read-only table.
    """
    matrices = np.ascontiguousarray(sym_matrices, dtype=np.int64)
    taus = np.ascontiguousarray(translations, dtype=np.float64)
    grid = tuple(int(v) for v in np.asarray(fft_grid).reshape(-1))
    build = (_fft_grid_pullback_memo if cache
             else _fft_grid_pullback_memo.__wrapped__)
    return build(
        matrices.tobytes(), matrices.shape, taus.tobytes(), taus.shape,
        grid, bool(validate))


@functools.lru_cache(maxsize=16)
def _fft_grid_pullback_affine_memo(
    matrices: bytes,
    matrices_shape: tuple[int, int, int],
    translations: bytes,
    grid: tuple[int, int, int],
    validate: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Memoised integer affine pullback coefficients ``(pull_coeffs, pull_shifts)``."""
    fg = np.asarray(grid, dtype=np.int64)
    S = np.frombuffer(matrices, dtype=np.int64).reshape(matrices_shape)
    n_ops = int(S.shape[0])
    if n_ops == 0:
        c = np.empty((0, 3, 3), dtype=np.int32)
        sh = np.empty((0, 3), dtype=np.int32)
        c.setflags(write=False)
        sh.setflags(write=False)
        return c, sh

    tau_frac = (
        np.frombuffer(translations, dtype=np.float64).reshape(n_ops, 3)
        / (2.0 * np.pi)
    )
    pull_raw, tau_grid, pull_rot_ok, tau_res = _action_parts(fg, S, tau_frac)
    bad_tau = np.argwhere(tau_res > FFT_GRID_TAU_STEP_TOL)
    if bad_tau.size:
        bad_op, bad_ax = (int(v) for v in bad_tau[0])
        raise RuntimeError(
            "fft_grid_pullback_affine: fractional translation is not "
            f"commensurate with the FFT grid for op {bad_op}, axis {bad_ax}: "
            f"tau_frac={tau_frac[bad_op].tolist()}, "
            f"tau*fft_grid={(tau_frac[bad_op] * fg).tolist()}, "
            f"residual={tau_res[bad_op, bad_ax]:.6e}. Off-grid translations "
            "cannot be represented by an FFT-grid pullback."
        )
    if not bool(pull_rot_ok.all()):
        bad_op = int(np.flatnonzero(~pull_rot_ok)[0])
        raise RuntimeError(
            f"fft_grid_pullback_affine: op {bad_op} does not preserve FFT grid "
            f"{fg.tolist()} (N_a * S[a, b] must be divisible by N_b)."
        )
    if validate:
        Rinv = np.rint(np.linalg.inv(S.astype(np.float64))).astype(np.int64)
        eye3 = np.eye(3, dtype=np.int64)
        prod_r = np.einsum("sij,sjk->sik", S, Rinv)
        prod_l = np.einsum("sij,sjk->sik", Rinv, S)
        bad_inv = np.flatnonzero(
            np.any(prod_r != eye3[None], axis=(1, 2))
            | np.any(prod_l != eye3[None], axis=(1, 2))
        )
        if bad_inv.size:
            raise RuntimeError(
                f"fft_grid_pullback_affine: op {int(bad_inv[0])} has no exact integer inverse."
            )
        _, _, fwd_rot_ok, _ = _action_parts(fg, Rinv, tau_frac)
        if not bool(fwd_rot_ok.all()):
            bad_op = int(np.flatnonzero(~fwd_rot_ok)[0])
            raise RuntimeError(
                f"fft_grid_pullback_affine: inverse of op {bad_op} does not "
                f"preserve FFT grid {fg.tolist()}."
            )

    pull_coeffs = (pull_raw % fg[None, :, None]).astype(np.int32)
    pull_shifts = (
        (-np.einsum("sab,sb->sa", pull_raw, tau_grid)) % fg[None, :]
    ).astype(np.int32)
    pull_coeffs.setflags(write=False)
    pull_shifts.setflags(write=False)
    return pull_coeffs, pull_shifts


def fft_grid_pullback_affine(
    sym,
    grid,
    *,
    rows=None,
    validate: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r"""Compact exact integer affine pullback tables for an FFT grid.

    Returns ``(pull_coeffs, pull_shifts, is_anti)`` with shapes
    ``(n_ops, 3, 3) int32``, ``(n_ops, 3) int32``, and ``(n_ops,) bool``
    representing the exact same real-space pullback as
    :func:`fft_grid_pullback_perm` in :math:`O(n_{\mathrm{ops}})` memory
    (~2.3 KiB vs ~384 MiB on ``128^3``)::

        n_src = (pull_coeffs[op] @ n_dst + pull_shifts[op]) % grid

    with ``is_anti[op]`` indicating antiunitary (TRS-conjugated) rows
    ``row >= n_spatial``.  Validates translation commensurability within
    :data:`FFT_GRID_TAU_STEP_TOL`, exact grid-preserving divisibility
    ``N_a * S[a, b] % N_b == 0``, and exact unimodularity when
    ``validate=True``.
    """
    fg = _checked_band_tail_fft_grid(grid, "fft_grid_pullback_affine")
    spatial_raw = np.asarray(sym.sym_matrices)
    if (spatial_raw.ndim != 3 or spatial_raw.shape[1:] != (3, 3)
            or spatial_raw.shape[0] < 1
            or not np.all(np.isfinite(spatial_raw))
            or not np.array_equal(spatial_raw, np.rint(spatial_raw))):
        raise ValueError(
            "fft_grid_pullback_affine: sym.sym_matrices must be finite exact "
            f"integer (n_spatial, 3, 3) with n_spatial >= 1; got {spatial_raw.shape}."
        )
    spatial = np.ascontiguousarray(np.rint(spatial_raw), dtype=np.int64)
    n_spatial = int(spatial.shape[0])

    translations = np.asarray(sym.translations, dtype=np.float64)
    if (translations.ndim != 2 or translations.shape[0] < n_spatial
            or translations.shape[1] != 3):
        raise ValueError(
            "fft_grid_pullback_affine: sym.translations must cover "
            f"{n_spatial} spatial rows of length 3; got {translations.shape}."
        )
    if not np.all(np.isfinite(translations[:n_spatial])):
        raise ValueError(
            "fft_grid_pullback_affine: sym.translations contains non-finite values."
        )

    if rows is None:
        rows_raw = getattr(sym, "active_symmetry_rows", np.arange(n_spatial, dtype=np.int32))
    else:
        rows_raw = rows
    rows_arr = np.asarray(rows_raw)
    if rows_arr.ndim != 1:
        raise ValueError(
            f"fft_grid_pullback_affine: rows must be 1-D; got shape {rows_arr.shape}."
        )
    if rows_arr.size == 0:
        c = np.empty((0, 3, 3), dtype=np.int32)
        sh = np.empty((0, 3), dtype=np.int32)
        anti = np.empty((0,), dtype=np.bool_)
        c.setflags(write=False)
        sh.setflags(write=False)
        anti.setflags(write=False)
        return c, sh, anti
    if rows_arr.dtype.kind not in "iu":
        raise ValueError(
            f"fft_grid_pullback_affine: rows must be integer; got dtype {rows_arr.dtype}."
        )
    rows_i32 = rows_arr.astype(np.int32, copy=False)
    if np.any(rows_i32 < 0) or np.any(rows_i32 >= 2 * n_spatial):
        raise ValueError(
            "fft_grid_pullback_affine: rows must lie in "
            f"[0, {2 * n_spatial}); got {rows_i32.tolist()}."
        )

    spatial_rows = rows_i32 % n_spatial
    is_anti = np.ascontiguousarray(rows_i32 >= n_spatial, dtype=np.bool_)
    is_anti.setflags(write=False)

    S_sel = np.ascontiguousarray(spatial[spatial_rows], dtype=np.int64)
    tau_sel = np.ascontiguousarray(translations[spatial_rows], dtype=np.float64)
    pull_coeffs, pull_shifts = _fft_grid_pullback_affine_memo(
        S_sel.tobytes(),
        S_sel.shape,
        tau_sel.tobytes(),
        (int(fg[0]), int(fg[1]), int(fg[2])),
        bool(validate),
    )
    return pull_coeffs, pull_shifts, is_anti


@functools.lru_cache(maxsize=8)
def _device_scalar_symmetrize_affine(
    grid_shape: tuple[int, int, int],
    is_complex: bool,
    out_sharding=None,
):
    """Cached zero-table ``lax.scan`` scalar FFT-field Reynolds projector (O(1) HLO)."""
    nx, ny, nz = (int(v) for v in grid_shape)
    nyz = ny * nz

    def _run(flat, coeffs, shifts, is_anti):
        acc_dtype = jnp.complex128 if is_complex else jnp.float64
        flat_c = flat.astype(acc_dtype)
        ix = jnp.arange(nx, dtype=jnp.int32)[:, None, None]
        iy = jnp.arange(ny, dtype=jnp.int32)[None, :, None]
        iz = jnp.arange(nz, dtype=jnp.int32)[None, None, :]

        def step(acc, op):
            coeff, shift, anti = op
            ox = (coeff[0, 0] * ix + coeff[0, 1] * iy + coeff[0, 2] * iz + shift[0]) % nx
            oy = (coeff[1, 0] * ix + coeff[1, 1] * iy + coeff[1, 2] * iz + shift[1]) % ny
            oz = (coeff[2, 0] * ix + coeff[2, 1] * iy + coeff[2, 2] * iz + shift[2]) % nz
            idx = (ox * nyz + oy * nz + oz).reshape(-1)
            gathered = jnp.take(flat_c, idx, axis=-1)
            if is_complex:
                gathered = jnp.where(anti, jnp.conj(gathered), gathered)
            return acc + gathered, None

        acc, _ = jax.lax.scan(step, jnp.zeros_like(flat_c), (coeffs, shifts, is_anti))
        return (acc / jnp.asarray(coeffs.shape[0], dtype=jnp.float64)).astype(flat.dtype)

    return jax.jit(_run, out_shardings=out_sharding) if out_sharding is not None else jax.jit(_run)


def symmetrize_scalar_fft_field(field, sym):
    r"""Symmetrize a real or complex scalar field on the FFT grid over ``sym``.

    Applies the Reynolds group average over ``sym.active_symmetry_rows`` using
    the service-owned zero-table integer affine pullback
    :func:`fft_grid_pullback_affine`:

    .. math::
        \bar{\rho}(\mathbf{r}) = \frac{1}{|G|} \sum_{g \in G}
        \mathcal{C}_g\!\left(\rho\big(p_g(\mathbf{r})\big)\right).

    Accepts ``(..., nx, ny, nz)`` NumPy or JAX arrays (preserving backend,
    dtype, and ``NamedSharding``).  Real fields with full global-TRS active
    rows deduplicate the duplicate spatial half automatically (2x fewer
    gathers, bit-exact average).  Device arrays execute inside a single cached
    zero-table ``lax.scan`` JIT with O(1) HLO and ~2 KiB uploaded metadata.
    """
    on_device = isinstance(field, (jax.Array, jax.core.Tracer))
    val = field if on_device else np.asarray(field)
    if val.ndim < 3:
        raise ValueError(
            "symmetrize_scalar_fft_field: field must have shape "
            f"(..., nx, ny, nz); got {val.shape}."
        )
    grid = tuple(int(v) for v in val.shape[-3:])
    if any(n <= 0 for n in grid):
        raise ValueError(
            f"symmetrize_scalar_fft_field: FFT grid extents must be positive; got {grid}."
        )

    is_complex = bool(np.issubdtype(val.dtype, np.complexfloating))
    if getattr(sym, "sym_matrices", None) is None or getattr(sym, "translations", None) is None:
        # Minimal fallback solely for exotic test mocks lacking sym_matrices/translations.
        active_fb = np.asarray(getattr(sym, "active_symmetry_rows"), dtype=np.int32).reshape(-1)
        perm_fb = np.asarray(sym.fft_grid_pullback(active_fb, grid, validate=True), dtype=np.int32)
        flat_fb = val.reshape(val.shape[:-3] + (-1,)).astype(
            (jnp.complex128 if is_complex else jnp.float64) if on_device else (np.complex128 if is_complex else np.float64)
        )
        acc_fb = sum(flat_fb[..., p] for p in perm_fb) / float(perm_fb.shape[0])
        return acc_fb.astype(val.dtype).reshape(val.shape)

    n_spatial = int(np.asarray(sym.sym_matrices).shape[0])
    active = np.asarray(
        getattr(sym, "active_symmetry_rows", np.arange(n_spatial, dtype=np.int32)),
        dtype=np.int32,
    ).reshape(-1)
    if (active.size == 0 or np.unique(active).size != active.size
            or np.any(active < 0) or np.any(active >= 2 * n_spatial)):
        raise ValueError(
            "symmetrize_scalar_fft_field: SymMaps.active_symmetry_rows must be "
            f"a nonempty unique subset of [0, {2 * n_spatial}); got {active.tolist()}."
        )

    if (not is_complex and active.size == 2 * n_spatial
            and np.array_equal(np.sort(active), np.arange(2 * n_spatial, dtype=np.int32))):
        rows_use = np.arange(n_spatial, dtype=np.int32)
    else:
        rows_use = active

    # Identity fast-path: single spatial identity operation with zero translation.
    if rows_use.size == 1 and int(rows_use[0]) < n_spatial:
        r0 = int(rows_use[0])
        S0 = np.asarray(sym.sym_matrices[r0])
        t0 = np.asarray(sym.translations[r0], dtype=np.float64)
        if np.array_equal(S0, np.eye(3, dtype=S0.dtype)) and not np.any(np.abs(t0) > 1.0e-12):
            return val

    pull_coeffs, pull_shifts, is_anti = fft_grid_pullback_affine(
        sym, grid, rows=rows_use, validate=True,
    )

    if on_device:
        lead_shape = val.shape[:-3]
        flat = val.reshape(lead_shape + (-1,))
        field_sh = getattr(val, "sharding", None)
        if (not isinstance(val, jax.core.Tracer)
                and isinstance(field_sh, jax.sharding.NamedSharding)):
            from jax.sharding import NamedSharding, PartitionSpec as P
            from lxkit import device_put_process_local
            rep = NamedSharding(field_sh.mesh, P())
            flat_sh = getattr(flat, "sharding", None)
            out_flat_sh = flat_sh if isinstance(flat_sh, NamedSharding) else rep
            out_flat = _device_scalar_symmetrize_affine(grid, is_complex, out_flat_sh)(
                flat,
                device_put_process_local(pull_coeffs, rep),
                device_put_process_local(pull_shifts, rep),
                device_put_process_local(is_anti, rep),
            )
            return jax.lax.with_sharding_constraint(out_flat.reshape(val.shape), field_sh)
        out_flat = _device_scalar_symmetrize_affine(grid, is_complex)(
            flat,
            jnp.asarray(pull_coeffs, dtype=jnp.int32),
            jnp.asarray(pull_shifts, dtype=jnp.int32),
            jnp.asarray(is_anti, dtype=jnp.bool_),
        )
        return out_flat.reshape(val.shape)

    acc_dtype = np.complex128 if is_complex else np.float64
    val_c = val.astype(acc_dtype, copy=False)
    acc = np.zeros(val.shape, dtype=acc_dtype)
    nx, ny, nz = grid
    axes = (
        np.arange(nx, dtype=np.intp)[:, None, None],
        np.arange(ny, dtype=np.intp)[None, :, None],
        np.arange(nz, dtype=np.intp)[None, None, :],
    )
    zero3 = np.zeros((1, 1, 1), dtype=np.intp)
    c_i = pull_coeffs.astype(np.intp)
    s_i = pull_shifts.astype(np.intp)
    n_ops = int(pull_coeffs.shape[0])
    for idx_op in range(n_ops):
        coords = []
        for ax, n_ax in enumerate(grid):
            acc_ax = zero3 + s_i[idx_op, ax]
            for b in range(3):
                cb = int(c_i[idx_op, ax, b])
                if cb:
                    acc_ax = acc_ax + cb * axes[b]
            coords.append(np.mod(acc_ax, n_ax))
        term = val_c[..., coords[0], coords[1], coords[2]]
        if is_complex and bool(is_anti[idx_op]):
            term = np.conj(term)
        acc += term
    acc /= float(n_ops)
    return acc.astype(val.dtype, copy=False)


# ─────────────────────────────────────────────────────────────────────────
# Band-tail 16-component tensor symmetrizers & Wyckoff atom/sphere orbits
# ─────────────────────────────────────────────────────────────────────────

#: Symmetric rank-2 index pairs matching ``gw.band_tail_moments._PAIRS`` (unscaled).
_BAND_TAIL_PAIRS: tuple[tuple[int, int], ...] = (
    (0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2),
)


def band_tail_orbital_rep(O_s) -> np.ndarray:
    r"""Canonical 16-component Cartesian representation ``M(O_s)`` of ``ORBITAL_FUNCTIONS``.

    ``ORBITAL_FUNCTIONS`` (16 entries in ``gw.band_tail_moments`` order) decomposes as::

        [0: scalar, 1: scalar, 2..4: polar vector (O_s), 5: scalar,
         6..8: polar vector (O_s), 9..14: unscaled symmetric rank-2 D2(O_s), 15: scalar]

    with ``_PAIRS = ((0,0), (0,1), (0,2), (1,1), (1,2), (2,2))`` and

    .. math::
        D^{(2)}(O)_{(a,b),(c,d)} =
        \begin{cases}
            O_{ac} O_{bc}, & c = d, \\
            O_{ac} O_{bd} + O_{ad} O_{bc}, & c < d.
        \end{cases}

    The left 5-component block is ``M_L(O_s) = M(O_s)[..., :5, :5]``.  Because
    ``D2(O)`` uses the unscaled symmetric basis, it satisfies
    ``D2(O)^T W D2(O) = W`` with ``W = diag(1, 2, 2, 1, 2, 1)`` (non-orthogonal
    when ``O`` mixes diagonal and off-diagonal pairs, e.g. hexagonal rotations).

    Parameters
    ----------
    O_s : array_like, shape ``(..., 3, 3)``
        Forward Cartesian rotation matrix (or batch of matrices), e.g.
        ``sym.cartesian_action(np.arange(n_spatial), axial=False, time_odd=False)``.

    Returns
    -------
    M : ``np.ndarray``, shape ``(..., 16, 16)``, ``float64``
    """
    O = np.asarray(O_s, dtype=np.float64)
    if O.ndim < 2 or O.shape[-2:] != (3, 3):
        raise ValueError(
            f"band_tail_orbital_rep: O_s must have shape (..., 3, 3); got {O.shape}."
        )
    if not np.all(np.isfinite(O)):
        raise ValueError("band_tail_orbital_rep: O_s contains non-finite values.")
    lead = O.shape[:-2]
    M = np.zeros(lead + (16, 16), dtype=np.float64)
    M[..., 0, 0] = 1.0
    M[..., 1, 1] = 1.0
    M[..., 2:5, 2:5] = O
    M[..., 5, 5] = 1.0
    M[..., 6:9, 6:9] = O
    for p, (a, b) in enumerate(_BAND_TAIL_PAIRS):
        for q, (c, d) in enumerate(_BAND_TAIL_PAIRS):
            if c == d:
                M[..., 9 + p, 9 + q] = O[..., a, c] * O[..., b, c]
            else:
                M[..., 9 + p, 9 + q] = (
                    O[..., a, c] * O[..., b, d] + O[..., a, d] * O[..., b, c]
                )
    M[..., 15, 15] = 1.0
    return M


def _checked_band_tail_fft_grid(fft_grid, who: str) -> np.ndarray:
    fg = np.asarray(fft_grid)
    if fg.dtype.kind not in "iu" or fg.size != 3:
        raise ValueError(
            f"{who}: fft_grid must contain three positive integers; got {fft_grid!r}."
        )
    fg = fg.reshape(3).astype(np.int64)
    if int(fg.min()) < 1:
        raise ValueError(
            f"{who}: fft_grid extents must be positive; got {fg.tolist()}."
        )
    if int(fg[0]) * int(fg[1]) * int(fg[2]) >= (1 << 31):
        raise ValueError(
            f"{who}: fft_grid {fg.tolist()} exceeds int32 flat index capacity."
        )
    return fg


@functools.lru_cache(maxsize=16)
def _band_tail_spatial_grid_action_memo(
    matrices: bytes,
    matrices_shape: tuple[int, int, int],
    tau_frac_bytes: bytes,
    grid: tuple[int, int, int],
):
    """Content-addressed bounded cache for exact integer pullback & forward grid actions."""
    fg = np.asarray(grid, dtype=np.int64)
    spatial = np.frombuffer(matrices, dtype=np.int64).reshape(matrices_shape).copy()
    n_spatial = int(spatial.shape[0])
    tau_frac = np.frombuffer(tau_frac_bytes, dtype=np.float64).reshape(n_spatial, 3).copy()

    Rinv = np.rint(np.linalg.inv(spatial.astype(np.float64))).astype(np.int64)
    eye3 = np.eye(3, dtype=np.int64)
    prod_r = np.einsum("sij,sjk->sik", spatial, Rinv)
    prod_l = np.einsum("sij,sjk->sik", Rinv, spatial)
    bad_inv = np.flatnonzero(
        np.any(prod_r != eye3[None], axis=(1, 2))
        | np.any(prod_l != eye3[None], axis=(1, 2))
    )
    if bad_inv.size:
        raise RuntimeError(f"spatial op {int(bad_inv[0])} has no exact integer inverse.")

    pull_raw, tau_grid, pull_rot_ok, tau_res = _action_parts(fg, spatial, tau_frac)
    fwd_raw, _, fwd_rot_ok, _ = _action_parts(fg, Rinv, tau_frac)
    if not bool(pull_rot_ok.all()) or not bool(fwd_rot_ok.all()):
        bad_arr = np.flatnonzero(~(pull_rot_ok & fwd_rot_ok))
        bad_s = int(bad_arr[0])
        raise RuntimeError(
            f"spatial op {bad_s} does not preserve FFT grid {fg.tolist()} "
            "(N_a * M[s, a, b] must be divisible by N_b for both M and inv(M))."
        )
    bad_tau = np.argwhere(tau_res > FFT_GRID_TAU_STEP_TOL)
    if bad_tau.size:
        bad_s, bad_ax = (int(v) for v in bad_tau[0])
        raise RuntimeError(
            f"fractional translation for spatial op {bad_s}, axis {bad_ax} is "
            f"not commensurate with FFT grid {fg.tolist()} "
            f"(residual {tau_res[bad_s, bad_ax]:.6e} > {FFT_GRID_TAU_STEP_TOL:.1e})."
        )

    pull_coeffs = (pull_raw % fg[None, :, None]).astype(np.int32)
    pull_shifts = (
        (-np.einsum("sab,sb->sa", pull_raw, tau_grid)) % fg[None, :]
    ).astype(np.int32)
    fwd_coeffs = (fwd_raw % fg[None, :, None]).astype(np.int32)
    fwd_shifts = (tau_grid % fg[None, :]).astype(np.int32)
    result = (
        fg, spatial, Rinv, tau_frac, tau_grid,
        pull_raw, fwd_raw, pull_coeffs, pull_shifts, fwd_coeffs, fwd_shifts,
    )
    for arr in result:
        arr.setflags(write=False)
    return result


def _band_tail_spatial_grid_action(sym, fft_grid, who: str):
    """Validate spatial ops and build exact integer pullback & forward grid actions."""
    fg = _checked_band_tail_fft_grid(fft_grid, who)
    spatial_raw = np.asarray(sym.sym_matrices)
    if (spatial_raw.ndim != 3 or spatial_raw.shape[1:] != (3, 3)
            or spatial_raw.shape[0] < 1
            or not np.all(np.isfinite(spatial_raw))
            or not np.array_equal(spatial_raw, np.rint(spatial_raw))):
        raise ValueError(
            f"{who}: sym.sym_matrices must be finite exact integer (n_spatial, 3, 3) "
            f"with n_spatial >= 1; got shape {spatial_raw.shape}."
        )
    spatial = np.ascontiguousarray(np.rint(spatial_raw), dtype=np.int64)
    n_spatial = int(spatial.shape[0])

    translations = np.asarray(sym.translations, dtype=np.float64)
    if translations.ndim != 2 or translations.shape[0] < n_spatial or translations.shape[1] != 3:
        raise ValueError(
            f"{who}: sym.translations must cover {n_spatial} spatial rows of length 3; "
            f"got {translations.shape}."
        )
    if not np.all(np.isfinite(translations[:n_spatial])):
        raise ValueError(f"{who}: sym.translations contains non-finite values.")
    tau_frac = np.ascontiguousarray(
        translations[:n_spatial] / (2.0 * np.pi), dtype=np.float64
    )

    try:
        return _band_tail_spatial_grid_action_memo(
            spatial.tobytes(),
            spatial.shape,
            tau_frac.tobytes(),
            (int(fg[0]), int(fg[1]), int(fg[2])),
        )
    except RuntimeError as exc:
        raise RuntimeError(f"{who}: {exc}") from None


@functools.lru_cache(maxsize=8)
def _device_band_tail_symmetrize(grid_shape: tuple[int, int, int], out_sharding=None):
    """Cached zero-table ``lax.scan`` tensor symmetrizer on ``(B, 5, 16, n_r)`` (O(1) HLO).

    Computes integer affine grid indices on the fly inside ``lax.scan`` (zero
    ``(n_spatial, n_r)`` GPU int32 table) and applies ``left_mat @ G[..., idx] @ right_mat``
    for each spatial operation.
    """
    nx, ny, nz = (int(v) for v in grid_shape)
    nyz = ny * nz

    def _run(flat, coeffs, shifts, left_mats, right_mats):
        flat_c = flat.astype(jnp.float64)
        ix = jnp.arange(nx, dtype=jnp.int32)[:, None, None]
        iy = jnp.arange(ny, dtype=jnp.int32)[None, :, None]
        iz = jnp.arange(nz, dtype=jnp.int32)[None, None, :]

        def step(acc, op):
            coeff, shift, lmat, rmat = op
            ox = (coeff[0, 0] * ix + coeff[0, 1] * iy + coeff[0, 2] * iz + shift[0]) % nx
            oy = (coeff[1, 0] * ix + coeff[1, 1] * iy + coeff[1, 2] * iz + shift[1]) % ny
            oz = (coeff[2, 0] * ix + coeff[2, 1] * iy + coeff[2, 2] * iz + shift[2]) % nz
            idx = (ox * nyz + oy * nz + oz).reshape(-1)
            gathered = jnp.take(flat_c, idx, axis=-1)
            tmp = jnp.einsum("ik,bklr->bilr", lmat, gathered)
            term = jnp.einsum("bilr,lj->bijr", tmp, rmat)
            return acc + term, None

        acc, _ = jax.lax.scan(
            step,
            jnp.zeros_like(flat_c),
            (coeffs, shifts, left_mats, right_mats),
        )
        return (acc / jnp.asarray(coeffs.shape[0], dtype=jnp.float64)).astype(flat.dtype)

    return jax.jit(_run, out_shardings=out_sharding) if out_sharding is not None else jax.jit(_run)


def _apply_band_tail_symmetrizer(tensor, sym, fft_grid, *, dual: bool, who: str):
    """Shared primal/dual Reynolds symmetrizer over spatial symmetry rows."""
    on_device = isinstance(tensor, (jax.Array, jax.core.Tracer))
    val = tensor if on_device else np.asarray(tensor)
    if np.issubdtype(np.dtype(val.dtype), np.complexfloating):
        raise TypeError(
            f"{who}: input must be real-valued (float), not complex dtype {val.dtype}."
        )
    if val.ndim < 3 or val.shape[-3:-1] != (5, 16):
        raise ValueError(
            f"{who}: input must have shape (..., 5, 16, n_r); got {val.shape}."
        )
    fg = _checked_band_tail_fft_grid(fft_grid, who)
    nx, ny, nz = int(fg[0]), int(fg[1]), int(fg[2])
    n_r = nx * ny * nz
    if int(val.shape[-1]) != n_r:
        raise ValueError(
            f"{who}: trailing n_r={val.shape[-1]} does not match "
            f"prod(fft_grid)={n_r} for fft_grid={fg.tolist()}."
        )

    spatial_raw = np.asarray(sym.sym_matrices)
    n_spatial = int(spatial_raw.shape[0]) if spatial_raw.ndim == 3 else 0
    if n_spatial == 1:
        t0 = np.asarray(sym.translations[0], dtype=np.float64)
        if (np.array_equal(spatial_raw[0], np.eye(3, dtype=spatial_raw.dtype))
                and not np.any(np.abs(t0) > 1.0e-12)):
            return val

    (
        _, _, _, _, _, _, _,
        pull_coeffs, pull_shifts, fwd_coeffs, fwd_shifts,
    ) = _band_tail_spatial_grid_action(sym, fg, who)

    rows = np.arange(n_spatial, dtype=np.int32)
    O_s = np.asarray(
        sym.cartesian_action(rows, axial=False, time_odd=False),
        dtype=np.float64,
    )
    M = band_tail_orbital_rep(O_s)                           # (n_spatial, 16, 16)
    M_L = np.ascontiguousarray(M[:, :5, :5])                 # (n_spatial, 5, 5)

    if not dual:
        # Primal: (1/n_s) sum_s M_L(O_s) @ theta(..., p_s(r)) @ M(O_s).T
        coeffs, shifts = pull_coeffs, pull_shifts
        left_mats = M_L
        right_mats = np.ascontiguousarray(np.swapaxes(M, -1, -2))
    else:
        # Exact algebraic dual of primal:
        #   (1/n_s) sum_s M_L(O_s).T @ pull(..., p_s^{-1}(r)) @ M(O_s)
        # For any space group with t = s^{-1} (O_t = O_s^T, p_t = p_s^{-1}),
        # this equals (1/n_s) sum_t M_L(O_t) @ pull(..., p_t(r)) @ M(O_t.T)
        # AND remains the exact <1e-14 Frobenius adjoint even under R_cart rounding.
        coeffs, shifts = fwd_coeffs, fwd_shifts
        left_mats = np.ascontiguousarray(np.swapaxes(M_L, -1, -2))
        right_mats = np.ascontiguousarray(M)

    flat = val if val.ndim == 4 else val.reshape((-1, 5, 16, n_r))
    grid_shape = (nx, ny, nz)

    if on_device:
        field_sh = getattr(val, "sharding", None)
        if (not isinstance(val, jax.core.Tracer)
                and isinstance(field_sh, jax.sharding.NamedSharding)):
            from jax.sharding import NamedSharding, PartitionSpec as P
            from lxkit import device_put_process_local
            rep = NamedSharding(field_sh.mesh, P())
            flat_sh = getattr(flat, "sharding", None)
            out_flat_sh = flat_sh if isinstance(flat_sh, NamedSharding) else rep
            out_flat = _device_band_tail_symmetrize(grid_shape, out_flat_sh)(
                flat,
                device_put_process_local(coeffs, rep),
                device_put_process_local(shifts, rep),
                device_put_process_local(left_mats, rep),
                device_put_process_local(right_mats, rep),
            )
            out = out_flat.reshape(val.shape)
            return jax.lax.with_sharding_constraint(out, field_sh)
        out_flat = _device_band_tail_symmetrize(grid_shape)(
            flat,
            jnp.asarray(coeffs),
            jnp.asarray(shifts),
            jnp.asarray(left_mats),
            jnp.asarray(right_mats),
        )
        return out_flat.reshape(val.shape)

    flat_c = flat.astype(np.float64, copy=False)
    acc = np.zeros_like(flat_c, dtype=np.float64)
    nyz = ny * nz
    ix = np.arange(nx, dtype=np.int64)[:, None, None]
    iy = np.arange(ny, dtype=np.int64)[None, :, None]
    iz = np.arange(nz, dtype=np.int64)[None, None, :]
    c64 = coeffs.astype(np.int64)
    s64 = shifts.astype(np.int64)
    for s in range(n_spatial):
        ox = (c64[s, 0, 0] * ix + c64[s, 0, 1] * iy + c64[s, 0, 2] * iz + s64[s, 0]) % nx
        oy = (c64[s, 1, 0] * ix + c64[s, 1, 1] * iy + c64[s, 1, 2] * iz + s64[s, 1]) % ny
        oz = (c64[s, 2, 0] * ix + c64[s, 2, 1] * iy + c64[s, 2, 2] * iz + s64[s, 2]) % nz
        idx = (ox * nyz + oy * nz + oz).reshape(-1)
        gathered = flat_c[..., idx]
        tmp = np.einsum("ik,bklr->bilr", left_mats[s], gathered)
        acc += np.einsum("bilr,lj->bijr", tmp, right_mats[s])
    acc /= float(n_spatial)
    return acc.astype(val.dtype, copy=False).reshape(val.shape)


def symmetrize_band_tail_theta(theta_star, sym, fft_grid):
    r"""Primal band-tail ``theta`` Reynolds symmetrizer over spatial symmetry operations.

    Evaluates

    .. math::
        \bar{\Theta}(\mathbf{r}) = \frac{1}{n_{\mathrm{spatial}}}
        \sum_{s=0}^{n_{\mathrm{spatial}}-1}
        M_L(O_s)\,\Theta_{\mathrm{star}}\big(p_s(\mathbf{r})\big)\,M(O_s)^T

    on an array of shape ``(..., 5, 16, n_r)`` (NumPy host or JAX device array;
    preserves ``NamedSharding`` and short-circuits on trivial identity ``n_spatial == 1``).
    Uses on-the-fly integer affine pullbacks inside ``lax.scan`` with zero
    ``(n_spatial, n_r)`` GPU permutation tables.
    """
    return _apply_band_tail_symmetrizer(
        theta_star, sym, fft_grid, dual=False, who="symmetrize_band_tail_theta",
    )


def symmetrize_band_tail_pull(pull_table, sym, fft_grid):
    r"""Exact non-orthogonal dual band-tail ``pull`` symmetrizer.

    Exact Frobenius adjoint of :func:`symmetrize_band_tail_theta` under the
    Euclidean inner product ``<P, T> = sum_{I,J,r} P[I,J,r] T[I,J,r]``:

    .. math::
        (\mathcal{S}_{\mathrm{pull}} P)(\mathbf{r})
        = \frac{1}{n_{\mathrm{spatial}}} \sum_{t=0}^{n_{\mathrm{spatial}}-1}
        M_L(O_t)\,P\big(p_t(\mathbf{r})\big)\,M(O_t^T),

    using the **untransposed** ``M(O_t^T)`` on the right (critical because
    ``D2(O)`` is non-orthogonal on non-axis-aligned rotations such as hexagonal
    ``C_3``/``C_6``).  Accepts ``(..., 5, 16, n_r)`` NumPy or JAX arrays and
    preserves ``NamedSharding``.
    """
    return _apply_band_tail_symmetrizer(
        pull_table, sym, fft_grid, dual=True, who="symmetrize_band_tail_pull",
    )


# ─────────────────────────────────────────────────────────────────────────
# Sharded G-space S_{2z} band-tail symmetrizers (full80 / ch65 / ch42)
# ─────────────────────────────────────────────────────────────────────────

#: Default threshold (128 MiB) above which a multiplet switches from single-gather
#: ``all_gather`` to the ``O(N_{2z}/P)`` ``lax.ppermute`` ring path.
_BAND_TAIL_G_RING_THRESHOLD_BYTES: int = 128 << 20

#: Disjoint O(3) multiplet decompositions for G-space band-tail layouts.
#: Each entry is ``(kind, channel_indices)`` with ``C <= 9`` for ``ch42``
#: and ``C <= 18`` for ``ch65`` / ``full80``:
#:   - ``"scalar"``: trivial identity representation (C scalars)
#:   - ``"vec3"``:   k polar 3-vectors, ``O_s`` (primal) / ``O_s^T`` (dual)
#:   - ``"d2"``:     k unscaled sym rank-2 6-vectors, ``D2(O_s)`` / ``D2(O_s)^T``
#:   - ``"mat3x3"``: k 3x3 tensors, ``O_s V O_s^T`` / ``O_s^T V O_s``
#:   - ``"mat3x6"``: k 3x6 tensors, ``O_s W D2(O_s)^T`` / ``O_s^T W D2(O_s)``
_BT_G_MULTIPLETS: dict[str, tuple[tuple[str, tuple[int, ...]], ...]] = {
    "full80": (
        ("scalar", (0, 1, 5, 15, 16, 17, 21, 31)),
        ("vec3", (2, 3, 4, 18, 19, 20, 6, 7, 8, 22, 23, 24)),
        ("vec3", (32, 48, 64, 33, 49, 65, 37, 53, 69, 47, 63, 79)),
        ("d2", (9, 10, 11, 12, 13, 14, 25, 26, 27, 28, 29, 30)),
        ("mat3x3", (
            34, 35, 36, 50, 51, 52, 66, 67, 68,
            38, 39, 40, 54, 55, 56, 70, 71, 72,
        )),
        ("mat3x6", (
            41, 42, 43, 44, 45, 46,
            57, 58, 59, 60, 61, 62,
            73, 74, 75, 76, 77, 78,
        )),
    ),
    "ch65": (
        ("scalar", (0, 1, 5, 15, 19)),
        ("vec3", (2, 3, 4, 6, 7, 8, 16, 17, 18, 20, 21, 22, 23, 27, 31)),
        ("d2", (
            9, 10, 11, 12, 13, 14,
            35, 36, 37, 38, 39, 40,
            41, 42, 43, 44, 45, 46,
        )),
        ("mat3x3", (24, 25, 26, 28, 29, 30, 32, 33, 34)),
        ("mat3x6", (
            47, 48, 49, 50, 51, 52,
            53, 54, 55, 56, 57, 58,
            59, 60, 61, 62, 63, 64,
        )),
    ),
    "ch42": (
        ("scalar", (0, 1, 2, 12, 16, 38)),
        ("vec3", (3, 4, 5, 13, 14, 15, 17, 18, 19)),
        ("vec3", (20, 24, 28, 39, 40, 41)),
        ("d2", (6, 7, 8, 9, 10, 11)),
        ("d2", (32, 33, 34, 35, 36, 37)),
        ("mat3x3", (21, 22, 23, 25, 26, 27, 29, 30, 31)),
    ),
}


def _bt_g_inv_order(layout: str) -> np.ndarray:
    """Inverse channel permutation restoring original channel order from multiplet concat."""
    fwd = [idx for _, idxs in _BT_G_MULTIPLETS[layout] for idx in idxs]
    inv = np.empty(len(fwd), dtype=np.int32)
    inv[np.asarray(fwd, dtype=np.int32)] = np.arange(len(fwd), dtype=np.int32)
    inv.setflags(write=False)
    return inv


_BT_G_INV_ORDER: dict[str, np.ndarray] = {
    name: _bt_g_inv_order(name) for name in _BT_G_MULTIPLETS
}


def _bt_from_real_rows_axis0(row, partner_loc):
    """Reconstruct complex Hermitian modes ``(n_2z_loc, ...)`` from ``Re z - Im z`` real rows."""
    m = jnp.take(row, partner_loc, axis=0)
    return 0.5 * jax.lax.complex(row + m, m - row)


def _bt_hermitian_real_rows(z, partner_loc, valid_loc):
    """Enforce ``z(-G) = conj z(G)``, pack to ``Re z - Im z``, and zero padded slots."""
    ze = 0.5 * (z + jnp.conj(jnp.take(z, partner_loc, axis=0)))
    mask = valid_loc.reshape((int(z.shape[0]),) + (1,) * (z.ndim - 1))
    return jnp.where(mask, ze.real - ze.imag, 0.0)


def _bt_g_phase(g_mod, tau_mod_s, fg64, inv_fg, dual: bool):
    """Exact grid-commensurate Fourier phase ``exp(+-2 pi i G . (tau_grid / fg))``."""
    rem = (g_mod.astype(jnp.int64) * tau_mod_s.astype(jnp.int64)[None, :]) % fg64[None, :]
    frac = jnp.sum(rem.astype(jnp.float64) * inv_fg[None, :], axis=1)
    angle = ((2.0 * np.pi) if dual else (-2.0 * np.pi)) * frac
    return jax.lax.complex(jnp.cos(angle), jnp.sin(angle))


def _bt_g_mix_multiplet(kind: str, z, o_mat, d2_mat):
    """Apply primal/dual O(3) multiplet representation to ``z (n_loc, C)`` complex128."""
    if kind == "scalar":
        return z
    n_loc, n_ch = int(z.shape[0]), int(z.shape[1])
    if kind == "vec3":
        k = n_ch // 3
        zr, zi = z.real.reshape(n_loc, k, 3), z.imag.reshape(n_loc, k, 3)
        re = jnp.einsum("gkb,ab->gka", zr, o_mat)
        im = jnp.einsum("gkb,ab->gka", zi, o_mat)
        return jax.lax.complex(re, im).reshape(n_loc, n_ch)
    if kind == "d2":
        k = n_ch // 6
        zr, zi = z.real.reshape(n_loc, k, 6), z.imag.reshape(n_loc, k, 6)
        re = jnp.einsum("gkq,pq->gkp", zr, d2_mat)
        im = jnp.einsum("gkq,pq->gkp", zi, d2_mat)
        return jax.lax.complex(re, im).reshape(n_loc, n_ch)
    if kind == "mat3x3":
        k = n_ch // 9
        zr, zi = z.real.reshape(n_loc, k, 3, 3), z.imag.reshape(n_loc, k, 3, 3)
        re = jnp.einsum("gkad,bd->gkab", jnp.einsum("ac,gkcd->gkad", o_mat, zr), o_mat)
        im = jnp.einsum("gkad,bd->gkab", jnp.einsum("ac,gkcd->gkad", o_mat, zi), o_mat)
        return jax.lax.complex(re, im).reshape(n_loc, n_ch)
    if kind == "mat3x6":
        k = n_ch // 18
        zr, zi = z.real.reshape(n_loc, k, 3, 6), z.imag.reshape(n_loc, k, 3, 6)
        re = jnp.einsum("gkaq,pq->gkap", jnp.einsum("ac,gkcq->gkaq", o_mat, zr), d2_mat)
        im = jnp.einsum("gkaq,pq->gkap", jnp.einsum("ac,gkcq->gkaq", o_mat, zi), d2_mat)
        return jax.lax.complex(re, im).reshape(n_loc, n_ch)
    raise ValueError(f"_bt_g_mix_multiplet: unknown multiplet kind {kind!r}.")


@functools.lru_cache(maxsize=16)
def _band_tail_sym_g_program(
    mesh,
    layout: str,
    dual: bool,
    ring_flags: tuple[bool, ...],
):
    """Cached ``shard_map`` G-space band-tail symmetrizer (fast ``all_gather`` + ``ppermute`` ring)."""
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    p_sz = px * py
    ring_perm = [(r, (r + 1) % p_sz) for r in range(p_sz)]
    multiplets = _BT_G_MULTIPLETS[layout]
    inv_order_np = _BT_G_INV_ORDER[layout]
    any_ring = any(ring_flags)

    def local(flat_in, g_int_loc, partner_loc, valid_loc, fg32, rot_mats, tau_mod, o_mats, d2_mats):
        n_loc, n_sets = int(flat_in.shape[0]), int(flat_in.shape[1])
        n_2z_pad = p_sz * n_loc
        my_rank = jax.lax.axis_index("x") * jnp.int32(py) + jax.lax.axis_index("y")
        ny, nz = fg32[1], fg32[2]
        n_r = fg32[0] * ny * nz
        fg64 = fg32.astype(jnp.int64)
        inv_fg = 1.0 / fg32.astype(jnp.float64)
        g_mod_self = g_int_loc % fg32[None, :]
        flat_loc = jnp.where(
            valid_loc,
            (g_mod_self[:, 0] * ny + g_mod_self[:, 1]) * nz + g_mod_self[:, 2],
            n_r,
        )

        # Build per-op source slot lookup ONCE across all multiplets.
        if not any_ring:
            flat_all = (
                flat_loc if p_sz == 1
                else jax.lax.all_gather(flat_loc, ("x", "y"), axis=0, tiled=True)
            )
            k_all, slot_all = jax.lax.sort_key_val(
                flat_all, jnp.arange(n_2z_pad, dtype=jnp.int32),
            )

            def _lookup_fast(_, rot_s):
                g_rot = (g_int_loc @ rot_s) % fg32[None, :]
                q_key = (g_rot[:, 0] * ny + g_rot[:, 1]) * nz + g_rot[:, 2]
                pos = jnp.searchsorted(k_all, q_key)
                pos_safe = jnp.minimum(pos, jnp.int32(n_2z_pad - 1))
                hit = valid_loc & (pos < n_2z_pad) & (k_all[pos_safe] == q_key)
                return None, jnp.where(hit, slot_all[pos_safe], jnp.int32(n_2z_pad))

            _, src_slot = jax.lax.scan(_lookup_fast, None, rot_mats)
            src_rank = src_loc = None
        else:
            def _make_qkey(_, rot_s):
                g_rot = (g_int_loc @ rot_s) % fg32[None, :]
                return None, (g_rot[:, 0] * ny + g_rot[:, 1]) * nz + g_rot[:, 2]

            _, q_keys = jax.lax.scan(_make_qkey, None, rot_mats)
            k_loc, idx_loc = jax.lax.sort_key_val(
                flat_loc, jnp.arange(n_loc, dtype=jnp.int32),
            )

            def _match_shard(sr, sl, k_cur, idx_cur, src_id):
                def _s_step(_, args):
                    sr_s, sl_s, q_s = args
                    pos = jnp.searchsorted(k_cur, q_s)
                    pos_safe = jnp.minimum(pos, jnp.int32(n_loc - 1))
                    hit = valid_loc & (pos < n_loc) & (k_cur[pos_safe] == q_s)
                    return None, (
                        jnp.where(hit, src_id, sr_s),
                        jnp.where(hit, idx_cur[pos_safe], sl_s),
                    )

                _, (sr_new, sl_new) = jax.lax.scan(_s_step, None, (sr, sl, q_keys))
                return sr_new, sl_new

            sr_init = jnp.full(q_keys.shape, jnp.int32(-1), dtype=jnp.int32)
            sl_init = jnp.zeros(q_keys.shape, dtype=jnp.int32)
            src_rank, src_loc = _match_shard(sr_init, sl_init, k_loc, idx_loc, my_rank)
            if p_sz > 1:
                def _ring_key_step(carry, step):
                    sr, sl, k_c, idx_c = carry
                    k_n = jax.lax.ppermute(k_c, ("x", "y"), ring_perm)
                    idx_n = jax.lax.ppermute(idx_c, ("x", "y"), ring_perm)
                    src_id = (my_rank - step) % jnp.int32(p_sz)
                    sr_n, sl_n = _match_shard(sr, sl, k_n, idx_n, src_id)
                    return (sr_n, sl_n, k_n, idx_n), None

                (src_rank, src_loc, _, _), _ = jax.lax.scan(
                    _ring_key_step,
                    (src_rank, src_loc, k_loc, idx_loc),
                    jax.lax.optimization_barrier(jnp.arange(1, p_sz, dtype=jnp.int32)),
                )
            src_slot = (
                None if all(ring_flags)
                else jnp.where(
                    src_rank >= 0,
                    src_rank * jnp.int32(n_loc) + src_loc,
                    jnp.int32(n_2z_pad),
                )
            )

        inv_n_sp = 1.0 / jnp.asarray(rot_mats.shape[0], dtype=jnp.float64)
        flat_f64 = flat_in.astype(jnp.float64)
        out_parts = []
        for (kind, idxs), use_ring in zip(multiplets, ring_flags):
            idx_arr = jnp.asarray(idxs, dtype=jnp.int32)
            x_sets = jnp.swapaxes(jnp.take(flat_f64, idx_arr, axis=2), 0, 1)  # (n_sets, n_loc, C)

            def _sym_one_set(x_real, _kind=kind, _use_ring=use_ring):
                z_loc = _bt_from_real_rows_axis0(x_real, partner_loc)
                if not _use_ring:
                    z_all = (
                        z_loc if p_sz == 1
                        else jax.lax.all_gather(z_loc, ("x", "y"), axis=0, tiled=True)
                    )

                    def _fast_s_step(acc, op):
                        slot_s, rot_s, tau_s, o_s, d2_s = op
                        g_val = jnp.take(z_all, slot_s, axis=0, mode="fill", fill_value=0.0)
                        g_ph = ((g_int_loc @ rot_s) % fg32[None, :]) if dual else g_mod_self
                        ph = _bt_g_phase(g_ph, tau_s, fg64, inv_fg, dual)
                        mixed = _bt_g_mix_multiplet(_kind, g_val, o_s, d2_s)
                        return acc + ph[:, None] * mixed, None

                    acc, _ = jax.lax.scan(
                        _fast_s_step,
                        jnp.zeros_like(z_loc),
                        (src_slot, rot_mats, tau_mod, o_mats, d2_mats),
                    )
                else:
                    def _ring_accum_shard(acc_in, cur, src_id):
                        def _ring_s_step(acc, op):
                            sr_s, sl_s, rot_s, tau_s, o_s, d2_s = op
                            hit = sr_s == src_id
                            g_val = jnp.take(cur, sl_s, axis=0)
                            g_ph = ((g_int_loc @ rot_s) % fg32[None, :]) if dual else g_mod_self
                            ph = _bt_g_phase(g_ph, tau_s, fg64, inv_fg, dual)
                            mixed = _bt_g_mix_multiplet(_kind, g_val, o_s, d2_s)
                            return acc + jnp.where(hit[:, None], ph[:, None] * mixed, 0.0), None

                        acc_out, _ = jax.lax.scan(
                            _ring_s_step,
                            acc_in,
                            (src_rank, src_loc, rot_mats, tau_mod, o_mats, d2_mats),
                        )
                        return acc_out

                    acc = _ring_accum_shard(jnp.zeros_like(z_loc), z_loc, my_rank)
                    if p_sz > 1:
                        def _ring_val_step(carry, step):
                            acc_c, cur_c = carry
                            cur_n = jax.lax.ppermute(cur_c, ("x", "y"), ring_perm)
                            src_id = (my_rank - step) % jnp.int32(p_sz)
                            acc_n = _ring_accum_shard(acc_c, cur_n, src_id)
                            return (acc_n, cur_n), None

                        (acc, _), _ = jax.lax.scan(
                            _ring_val_step,
                            (acc, z_loc),
                            jax.lax.optimization_barrier(jnp.arange(1, p_sz, dtype=jnp.int32)),
                        )

                acc = acc * inv_n_sp
                return _bt_hermitian_real_rows(acc, partner_loc, valid_loc)

            if n_sets == 1:
                y_sets = _sym_one_set(x_sets[0])[None]
            else:
                _, y_sets = jax.lax.scan(lambda _, xr: (None, _sym_one_set(xr)), None, x_sets)
            out_parts.append(jnp.swapaxes(y_sets, 0, 1))

        cat = jnp.concatenate(out_parts, axis=2)
        out = jnp.take(cat, jnp.asarray(inv_order_np, dtype=jnp.int32), axis=2)
        return out.astype(flat_in.dtype)

    sh_3d = P(("x", "y"), None, None)
    sh_2d = P(("x", "y"), None)
    sh_1d = P(("x", "y"),)
    rep = P()
    return jax.jit(
        shard_map(
            local,
            mesh=mesh,
            in_specs=(sh_3d, sh_2d, sh_1d, sh_1d, rep, rep, rep, rep, rep),
            out_specs=sh_3d,
            check_vma=False,
        ),
        out_shardings=NamedSharding(mesh, sh_3d),
    )


def _infer_band_tail_g_layout(shape: tuple[int, ...], who: str) -> tuple[str, int, tuple[int, ...]]:
    """Classify sharded G-space band-tail shape into ``(layout, n_ch, middle_shape)``."""
    if len(shape) >= 3 and shape[-2:] == (5, 16):
        return "full80", 80, shape[1:-2]
    if len(shape) >= 2 and shape[-1] == 65:
        return "ch65", 65, shape[1:-1]
    if len(shape) >= 2 and shape[-1] == 42:
        return "ch42", 42, shape[1:-1]
    if len(shape) >= 2 and shape[-1] == 80:
        return "full80", 80, shape[1:-1]
    raise ValueError(
        f"{who}: input must have shape (n_2z_pad, ..., 5, 16), (n_2z_pad, ..., 65), "
        f"(n_2z_pad, ..., 42), or (n_2z_pad, ..., 80); got {shape}."
    )


def _ensure_g_mesh_array(arr, mesh, spec, dtype, who: str, name: str):
    """Ensure ``arr`` is placed on ``NamedSharding(mesh, spec)`` with ``dtype``."""
    from jax.sharding import NamedSharding
    from lxkit import device_put_process_local

    target = NamedSharding(mesh, spec)
    if isinstance(arr, jax.Array):
        arr_sh = getattr(arr, "sharding", None)
        if isinstance(arr_sh, NamedSharding) and arr_sh.is_equivalent_to(target, arr.ndim):
            return arr if arr.dtype == dtype else arr.astype(dtype)
        # Re-shard host-addressable single-process array (e.g. replicated test inputs).
        if not arr.is_fully_addressable:
            raise ValueError(
                f"{who}: multi-host {name} has sharding {arr_sh}, expected {target}."
            )
        return device_put_process_local(np.ascontiguousarray(np.asarray(arr), dtype=dtype), target)
    return device_put_process_local(np.ascontiguousarray(arr, dtype=dtype), target)


def _check_band_tail_sym_unitary_trs(sym, who: str) -> str | None:
    """Return refusal reason if ``sym`` carries antiunitary QE ops or explicitly disabled TRS."""
    anti = getattr(sym, "qe_operation_antiunitary", None)
    if anti is not None and bool(np.any(np.asarray(anti, dtype=bool))):
        return (
            f"GATE {who}_antiunitary: got: sym.qe_operation_antiunitary with antiunitary magnetic "
            "operations; want: unitary spatial symmetries only; why: band-tail G-space symmetrizers "
            "and Wyckoff atom-orbit maps assume unitary spatial operations without magnetic "
            "time-reversal mixing; fix: disable symmetry reduction (nosym) for magnetic SOC systems."
        )
    trs_attr = getattr(sym, "trs_allowed", None)
    if trs_attr is not None and not bool(trs_attr):
        return (
            f"GATE {who}_trs: got: sym.trs_allowed = False; want: trs_allowed = True; "
            "why: band-tail G-space symmetrizers and Wyckoff atom-orbit maps assume time-reversal-"
            "symmetric non-magnetic orbitals; fix: disable band-tail k-star symmetrization or use "
            "a time-reversal-symmetric WFN."
        )
    return None


def _apply_band_tail_symmetrizer_g(
    tensor_g,
    sym,
    fft_grid,
    g_int,
    partner_loc,
    *,
    valid=None,
    mesh=None,
    n_2z_pad: int | None = None,
    ring_threshold_bytes: int = _BAND_TAIL_G_RING_THRESHOLD_BYTES,
    dual: bool,
    who: str,
):
    """Shared sharded G-space ``S_{2z}`` primal/dual band-tail symmetrizer."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from lxkit import device_put_process_local

    sym_err = _check_band_tail_sym_unitary_trs(sym, who)
    if sym_err is not None:
        raise ValueError(sym_err)

    on_device = isinstance(tensor_g, (jax.Array, jax.core.Tracer))
    val = tensor_g if on_device else np.asarray(tensor_g)
    if np.issubdtype(np.dtype(val.dtype), np.complexfloating):
        raise TypeError(
            f"{who}: input must be real-valued Hermitian real_rows (float), not complex dtype {val.dtype}."
        )
    layout, n_ch, mid_shape = _infer_band_tail_g_layout(tuple(int(d) for d in val.shape), who)
    n_pad = int(val.shape[0])
    if n_2z_pad is not None and int(n_2z_pad) != n_pad:
        raise ValueError(
            f"{who}: n_2z_pad={int(n_2z_pad)} does not match input leading axis {n_pad}."
        )
    fg = _checked_band_tail_fft_grid(fft_grid, who)

    if mesh is None:
        for cand in (tensor_g, g_int, partner_loc, valid):
            sh = getattr(cand, "sharding", None)
            if isinstance(sh, NamedSharding):
                mesh = sh.mesh
                break
    if mesh is None:
        raise ValueError(
            f"{who}: mesh must be passed explicitly or inferable from a NamedSharding input."
        )
    if tuple(mesh.axis_names) != ("x", "y"):
        raise ValueError(
            f"{who}: mesh must have axis_names ('x', 'y'); got {tuple(mesh.axis_names)}."
        )
    p_sz = int(mesh.size)
    if n_pad < 1 or n_pad % p_sz != 0:
        raise ValueError(
            f"{who}: leading n_2z_pad={n_pad} must be a positive multiple of mesh.size={p_sz}."
        )

    thr = int(ring_threshold_bytes)
    if thr < 0:
        raise ValueError(f"{who}: ring_threshold_bytes must be >= 0; got {thr}.")

    if tuple(int(d) for d in g_int.shape) != (n_pad, 3):
        raise ValueError(f"{who}: g_int must have shape ({n_pad}, 3); got {tuple(g_int.shape)}.")
    if tuple(int(d) for d in partner_loc.shape) != (n_pad,):
        raise ValueError(
            f"{who}: partner_loc must have shape ({n_pad},); got {tuple(partner_loc.shape)}."
        )
    if valid is not None and tuple(int(d) for d in valid.shape) != (n_pad,):
        raise ValueError(f"{who}: valid must have shape ({n_pad},); got {tuple(valid.shape)}.")

    # Trivial identity short-circuit (zero collectives).
    spatial_raw = np.asarray(sym.sym_matrices)
    n_spatial = int(spatial_raw.shape[0]) if spatial_raw.ndim == 3 else 0
    if n_spatial == 1:
        t0 = np.asarray(sym.translations[0], dtype=np.float64)
        if (np.array_equal(spatial_raw[0], np.eye(3, dtype=spatial_raw.dtype))
                and not np.any(np.abs(t0) > 1.0e-12)):
            return val

    _, spatial, Rinv, _, tau_grid, *_ = _band_tail_spatial_grid_action(sym, fg, who)

    rows = np.arange(n_spatial, dtype=np.int32)
    O_s = np.asarray(
        sym.cartesian_action(rows, axial=False, time_odd=False),
        dtype=np.float64,
    )
    M = band_tail_orbital_rep(O_s)
    D2_s = np.ascontiguousarray(M[:, 9:15, 9:15])
    tau_mod = np.ascontiguousarray((tau_grid % fg[None, :]).astype(np.int32))
    fg_i32 = np.ascontiguousarray(fg.astype(np.int32))

    if not dual:
        rot_mats = np.ascontiguousarray(Rinv.astype(np.int32))
        o_mats = np.ascontiguousarray(O_s)
        d2_mats = D2_s
    else:
        rot_mats = np.ascontiguousarray(spatial.astype(np.int32))
        o_mats = np.ascontiguousarray(np.swapaxes(O_s, -1, -2))
        d2_mats = np.ascontiguousarray(np.swapaxes(D2_s, -1, -2))

    n_sets = int(np.prod(mid_shape)) if mid_shape else 1
    sh_3d, sh_2d, sh_1d = P(("x", "y"), None, None), P(("x", "y"), None), P(("x", "y"),)
    rep = NamedSharding(mesh, P())

    flat_in = _ensure_g_mesh_array(
        val.reshape((n_pad, n_sets, n_ch)), mesh, sh_3d, np.dtype(val.dtype), who, "tensor_g",
    )
    g_int_sh = _ensure_g_mesh_array(g_int, mesh, sh_2d, np.dtype(np.int32), who, "g_int")
    partner_sh = _ensure_g_mesh_array(
        partner_loc, mesh, sh_1d, np.dtype(np.int32), who, "partner_loc",
    )
    if valid is None:
        valid_sh = device_put_process_local(
            np.ones((n_pad,), dtype=np.bool_), NamedSharding(mesh, sh_1d),
        )
    else:
        valid_sh = _ensure_g_mesh_array(valid, mesh, sh_1d, np.dtype(np.bool_), who, "valid")

    ring_flags = tuple(
        (16 * n_pad * len(idxs)) > thr for _, idxs in _BT_G_MULTIPLETS[layout]
    )
    prog = _band_tail_sym_g_program(mesh, layout, bool(dual), ring_flags)
    out_flat = prog(
        flat_in,
        g_int_sh,
        partner_sh,
        valid_sh,
        device_put_process_local(fg_i32, rep),
        device_put_process_local(rot_mats, rep),
        device_put_process_local(tau_mod, rep),
        device_put_process_local(o_mats, rep),
        device_put_process_local(d2_mats, rep),
    )
    return out_flat.reshape(val.shape)


def symmetrize_band_tail_theta_g(
    theta_g,
    sym,
    fft_grid,
    g_int,
    partner_loc,
    *,
    valid=None,
    mesh=None,
    n_2z_pad: int | None = None,
    ring_threshold_bytes: int = _BAND_TAIL_G_RING_THRESHOLD_BYTES,
):
    r"""Exact sharded G-space ``S_{2z}`` primal band-tail ``theta`` symmetrizer.

    Evaluates, in Hermitian real-row packing on a 2D ``('x', 'y')`` mesh,

    .. math::
        F_s(\mathbf{G}) = e^{-2\pi i\,\mathbf{G}\cdot\boldsymbol{\tau}_s^{\mathrm{exact}}}\,
        M_L(O_s)\,F\big((\mathbf{G}\,R_{\mathrm{inv}}[s])\bmod N\big)\,M(O_s)^T

    averaged over ``s = 0..n_spatial-1`` with exact grid-commensurate
    ``tau_exact = tau_grid / fft_grid``.  Supports ``full80`` (``(..., 5, 16)``
    or ``(..., 80)``), compressed ``ch65`` (``(..., 65)``), and alias-free
    ``ch42`` (``(..., 42)``) inputs sharded along leading ``n_2z_pad`` with
    ``P(('x', 'y'), ...)``.

    Decomposes channels into disjoint ``O(3)`` multiplets (``C <= 9`` for
    ``ch42``, ``C <= 18`` for ``ch65``/``full80``): multiplets with
    ``16 * n_2z_pad * C <= ring_threshold_bytes`` (default 128 MiB) run a single
    ``all_gather`` + ``lax.scan``, while larger multiplets switch to an
    ``O(N_{2z}/P)`` ``P``-step ``lax.ppermute`` ring.
    """
    return _apply_band_tail_symmetrizer_g(
        theta_g,
        sym,
        fft_grid,
        g_int,
        partner_loc,
        valid=valid,
        mesh=mesh,
        n_2z_pad=n_2z_pad,
        ring_threshold_bytes=ring_threshold_bytes,
        dual=False,
        who="symmetrize_band_tail_theta_g",
    )


def symmetrize_band_tail_pull_g(
    pull_g,
    sym,
    fft_grid,
    g_int,
    partner_loc,
    *,
    valid=None,
    mesh=None,
    n_2z_pad: int | None = None,
    ring_threshold_bytes: int = _BAND_TAIL_G_RING_THRESHOLD_BYTES,
):
    r"""Exact sharded G-space ``S_{2z}`` dual band-tail ``pull`` symmetrizer.

    Exact Frobenius adjoint of :func:`symmetrize_band_tail_theta_g` under the
    Euclidean real-row inner product:

    .. math::
        F_s^{\mathrm{dual}}(\mathbf{G}) =
        e^{+2\pi i\,\mathbf{G}'\cdot\boldsymbol{\tau}_s^{\mathrm{exact}}}\,
        M_L(O_s)^T\,F(\mathbf{G}')\,M(O_s),
        \qquad \mathbf{G}' = (\mathbf{G}\,S_s)\bmod N

    averaged over ``s = 0..n_spatial-1`` with exact grid-commensurate
    ``tau_exact = tau_grid / fft_grid``.  Supports ``full80``, ``ch65``, and
    ``ch42`` layouts sharded along leading ``n_2z_pad`` with
    ``P(('x', 'y'), ...)``, using the same disjoint ``O(3)`` multiplet fast
    ``all_gather`` / ``O(N_{2z}/P)`` ``lax.ppermute`` ring paths as
    :func:`symmetrize_band_tail_theta_g`.
    """
    return _apply_band_tail_symmetrizer_g(
        pull_g,
        sym,
        fft_grid,
        g_int,
        partner_loc,
        valid=valid,
        mesh=mesh,
        n_2z_pad=n_2z_pad,
        ring_threshold_bytes=ring_threshold_bytes,
        dual=True,
        who="symmetrize_band_tail_pull_g",
    )


def _infer_uniform_kgrid(sym, wfn, kpts: np.ndarray) -> np.ndarray | None:
    """Resolve ``(3,) int64`` k-grid extents from ``wfn``, ``sym``, or ``kpts``."""
    candidates = []
    if wfn is not None and getattr(wfn, "kgrid", None) is not None:
        candidates.append(getattr(wfn, "kgrid"))
    for attr in ("_q_map_grid", "kgrid"):
        val = getattr(sym, attr, None)
        if val is not None:
            candidates.append(val)
    kvecs_int = getattr(sym, "kvecs_asints", None)
    if kvecs_int is not None:
        kv = np.asarray(kvecs_int)
        if kv.ndim == 2 and kv.shape == kpts.shape and kv.dtype.kind in "iu" and kv.shape[0] > 0:
            candidates.append(np.max(kv, axis=0) + 1)
    for cand in candidates:
        arr = np.asarray(cand)
        if arr.size == 3 and arr.dtype.kind in "iu":
            kg = arr.reshape(3).astype(np.int64)
            if int(kg.min()) >= 1 and int(np.prod(kg)) == int(kpts.shape[0]):
                return kg
    # Fallback: infer per-axis counts from uniform periodic gaps of unfolded_kpts.
    rel = np.mod(kpts - kpts[0:1, :], 1.0)
    rel = np.where(rel > 1.0 - 2.0e-4, 0.0, rel)
    kg = np.empty(3, dtype=np.int64)
    for ax in range(3):
        u = np.sort(rel[:, ax])
        kg[ax] = 1 + int(np.count_nonzero(np.diff(u) > 2.0e-4))
    if int(kg.min()) >= 1 and int(np.prod(kg)) == int(kpts.shape[0]):
        return kg
    return None


def can_symmetrize_band_tail_k(sym, fft_grid, wfn=None) -> tuple[bool, str]:
    """Canonical readiness gate for IBZ k-star symmetrization of band-tail tables.

    Checks:
      1. ``sym is not None``, ``n_spatial > 1``, and ``sym.parent_k_domain != "full_bz"``.
      2. ``sym.sym_mats_k[:n_spatial]`` (and ``-I`` when TRS is active) maps
         ``sym.unfolded_kpts`` onto itself via exact integer
         :func:`lattice_integer_action` (rejects shifted non-G-closed k-grids).
      3. FFT-grid commensurability (``N_a * M_{s,ab} % N_b == 0`` for both ``M``
         and ``inv(M)``, integer ``tau_s * N`` within :data:`FFT_GRID_TAU_STEP_TOL`,
         and spatial affine group closure on the FFT box).
      4. If ``wfn is not None``: ``len(sym.validate_atomic_symmetries(wfn)) == 0``.

    Returns
    -------
    ``(ok, reason)`` : ``tuple[bool, str]``
        ``(True, "")`` when ready; ``(False, <diagnostic>)`` otherwise.
    """
    if sym is None:
        return False, "sym is None"
    sym_err = _check_band_tail_sym_unitary_trs(sym, "can_symmetrize_band_tail_k")
    if sym_err is not None:
        return False, sym_err
    if getattr(sym, "parent_k_domain", None) == "full_bz":
        return False, "sym.parent_k_domain is 'full_bz'"

    sym_mats_attr = getattr(sym, "sym_matrices", None)
    if sym_mats_attr is None:
        return False, "sym has no sym_matrices"
    spatial_raw = np.asarray(sym_mats_attr)
    if (spatial_raw.ndim != 3 or spatial_raw.shape[1:] != (3, 3)
            or not np.all(np.isfinite(spatial_raw))
            or not np.array_equal(spatial_raw, np.rint(spatial_raw))):
        return False, f"sym.sym_matrices must be finite integer (n, 3, 3); got {spatial_raw.shape}"
    n_spatial_attr = getattr(sym, "n_spatial", None)
    n_spatial = int(spatial_raw.shape[0])
    if n_spatial_attr is not None and int(n_spatial_attr) != n_spatial:
        return False, f"sym.n_spatial={int(n_spatial_attr)} disagrees with len(sym_matrices)={n_spatial}"
    if n_spatial <= 1:
        return False, f"n_spatial={n_spatial} <= 1"

    # Check 2: exact integer k-grid closure under sym_mats_k[:n_spatial] (and -I under TRS).
    sym_mats_k_attr = getattr(sym, "sym_mats_k", None)
    unfolded_attr = getattr(sym, "unfolded_kpts", None)
    if sym_mats_k_attr is None or unfolded_attr is None:
        return False, "sym is missing sym_mats_k or unfolded_kpts"
    mats_k_raw = np.asarray(sym_mats_k_attr)
    if (mats_k_raw.ndim != 3 or mats_k_raw.shape[0] < n_spatial or mats_k_raw.shape[1:] != (3, 3)
            or not np.all(np.isfinite(mats_k_raw[:n_spatial]))
            or not np.array_equal(mats_k_raw[:n_spatial], np.rint(mats_k_raw[:n_spatial]))):
        return False, f"sym.sym_mats_k[:n_spatial] must be finite integer ({n_spatial}, 3, 3)"
    ops_k = np.rint(mats_k_raw[:n_spatial]).astype(np.int64)

    kpts = np.asarray(unfolded_attr, dtype=np.float64)
    if kpts.ndim != 2 or kpts.shape[0] == 0 or kpts.shape[1] != 3 or not np.all(np.isfinite(kpts)):
        return False, f"sym.unfolded_kpts must be finite nonempty (nk, 3); got {kpts.shape}"
    kgrid = _infer_uniform_kgrid(sym, wfn, kpts)
    if kgrid is None:
        return False, f"sym.unfolded_kpts (n={kpts.shape[0]}) does not form a uniform 3D k-grid"
    k0 = kpts[0]
    rel_k = (kpts - k0[None, :]) * kgrid[None, :]
    rel_k_int = np.rint(rel_k).astype(np.int64)
    if float(np.max(np.abs(rel_k - rel_k_int))) > 1.0e-5:
        return False, f"sym.unfolded_kpts deviates from uniform k-grid {kgrid.tolist()}"
    if np.unique(flat_cell_key(rel_k_int % kgrid[None, :], kgrid)).size != int(kpts.shape[0]):
        return False, f"sym.unfolded_kpts does not cover all points of k-grid {kgrid.tolist()}"

    trs_active = bool(getattr(sym, "trs_allowed", False))
    if not trs_active:
        sym_idx_k = getattr(sym, "sym_idx_k", None)
        if sym_idx_k is not None and np.any(np.asarray(sym_idx_k) >= n_spatial):
            trs_active = True
    if trs_active:
        ops_k_check = np.concatenate(
            [ops_k, (-np.eye(3, dtype=np.int64))[None, :, :]], axis=0
        )
    else:
        ops_k_check = ops_k
    tau_k_shift = np.mod(np.einsum("sab,b->sa", ops_k_check, k0) - k0[None, :], 1.0)
    try:
        _, _, ok_k = lattice_integer_action(
            kgrid, ops_k_check, tau_k_shift, tau_step_tol=1.0e-5,
        )
    except ValueError as exc:
        return False, str(exc)
    if not bool(ok_k.all()):
        bad_idx = int(np.flatnonzero(~ok_k)[0])
        if trs_active and bad_idx == n_spatial:
            return False, (
                f"k-grid {kgrid.tolist()} with shift k0={k0.tolist()} is not closed "
                "under time reversal (-I)"
            )
        return False, (
            f"k-grid {kgrid.tolist()} with shift k0={k0.tolist()} is not closed "
            f"under sym_mats_k[{bad_idx}]"
        )

    # Check 3: FFT-grid commensurability, spatial affine group closure, and Cartesian action.
    try:
        fg, spatial, Rinv, _, tau_grid, *_ = _band_tail_spatial_grid_action(
            sym, fft_grid, "can_symmetrize_band_tail_k",
        )
    except (ValueError, RuntimeError, AttributeError) as exc:
        return False, str(exc)

    common_den = int(np.lcm.reduce(fg))
    tau_common = (
        (tau_grid % fg[None, :]) * (common_den // fg)[None, :]
    ) % common_den
    affine_rows: dict[tuple[tuple[int, ...], tuple[int, ...]], int] = {}
    for row in range(n_spatial):
        key = (
            tuple(int(x) for x in spatial[row].ravel()),
            tuple(int(x) for x in tau_common[row]),
        )
        if key in affine_rows:
            return False, (
                f"duplicate spatial affine operation between rows {affine_rows[key]} and {row}"
            )
        affine_rows[key] = row
    eye_key = (tuple(int(x) for x in np.eye(3, dtype=np.int64).ravel()), (0, 0, 0))
    if eye_key not in affine_rows:
        return False, "spatial symmetry table does not contain the identity operation"
    for g in range(n_spatial):
        for h in range(n_spatial):
            prod_s = spatial[h] @ spatial[g]
            prod_t = (tau_common[g] + Rinv[g] @ tau_common[h]) % common_den
            prod_key = (
                tuple(int(x) for x in prod_s.ravel()),
                tuple(int(x) for x in prod_t),
            )
            if prod_key not in affine_rows:
                return False, (
                    f"spatial symmetry rows do not form a closed group on FFT grid "
                    f"{fg.tolist()} (product g={g}, h={h} missing)"
                )

    try:
        O_s = np.asarray(
            sym.cartesian_action(np.arange(n_spatial, dtype=np.int32), axial=False, time_odd=False),
            dtype=np.float64,
        )
    except Exception as exc:  # noqa: BLE001
        return False, f"sym.cartesian_action failed: {exc}"
    if O_s.shape != (n_spatial, 3, 3) or not np.all(np.isfinite(O_s)):
        return False, f"sym.cartesian_action returned invalid table of shape {O_s.shape}"

    # Check 4: atomic symmetry validation when wfn is provided.
    if wfn is not None:
        failures = sym.validate_atomic_symmetries(wfn)
        if len(failures) != 0:
            return False, f"validate_atomic_symmetries failed ({len(failures)}): {failures[0]}"

    return True, ""


@dataclasses.dataclass(frozen=True)
class WyckoffAtomOrbits:
    """Wyckoff orbit decomposition and exact integer spatial action for crystal atoms.

    Every spatial operation ``s`` maps atom ``b`` to ``a = atom_map[s, b] = g_s(b)``
    with exact integer lattice wrap ``wrap_L[s, b]`` satisfying::

        M_s^{-1} @ tau_b + tau_s == tau_{atom_map[s, b]} + wrap_L[s, b]

    where ``M_s = sym.sym_matrices[s]``, ``M_s^{-1} = Rinv[s]``, and
    ``tau_s = sym.translations[s] / (2 * pi)``.
    """

    rep_of_atom: np.ndarray          # (N_at,) int32 — Wyckoff representative index a0
    op_from_rep: np.ndarray          # (N_at,) int32 — spatial op t mapping a0 -> a
    L_from_rep: np.ndarray           # (N_at, 3) int32 — integer wrap wrap_L[t, a0]
    reps: tuple[int, ...]            # distinct Wyckoff representative indices (sorted)
    atom_map: np.ndarray             # (n_spatial, N_at) int32 — g_s(b)
    inv_atom_map: np.ndarray         # (n_spatial, N_at) int32 — g_s^{-1}(a)
    wrap_L: np.ndarray               # (n_spatial, N_at, 3) int32 — exact integer wrap L_{s,b}
    fft_grid: tuple[int, int, int]   # commensurate FFT grid (nx, ny, nz)
    Rinv: np.ndarray                 # (n_spatial, 3, 3) int64 — M_s^{-1}
    fwd_action: np.ndarray           # (n_spatial, 3, 3) int64 — unreduced N_a * Rinv[s,a,b] // N_b
    tau_grid: np.ndarray             # (n_spatial, 3) int64 — unreduced rint(N_a * tau_frac[s,a])

    @property
    def n_spatial(self) -> int:
        return int(self.atom_map.shape[0])

    @property
    def n_atoms(self) -> int:
        return int(self.atom_map.shape[1])


def build_wyckoff_atom_orbits(
    sym,
    atom_crys,
    atom_z,
    fft_grid,
    *,
    tol: float = 1.0e-5,
) -> WyckoffAtomOrbits:
    """Partition crystal atoms into Wyckoff orbits under ``sym`` on ``fft_grid``.

    Uses only the ``n_spatial`` spatial operations ``sym.sym_matrices[:n_spatial]``
    and ``sym.translations[:n_spatial] / (2*pi)``.  Certifies that every spatial
    operation bijects atoms within each species ``atom_z`` and records the exact
    integer lattice wrap ``wrap_L[s, b]`` obeying
    ``M_s^{-1} tau_b + tau_s = tau_{g_s(b)} + wrap_L[s, b]``.
    """
    sym_err = _check_band_tail_sym_unitary_trs(sym, "build_wyckoff_atom_orbits")
    if sym_err is not None:
        raise ValueError(sym_err)
    fg, spatial, Rinv, tau_frac, tau_grid, _, fwd_raw, *_ = (
        _band_tail_spatial_grid_action(sym, fft_grid, "build_wyckoff_atom_orbits")
    )
    n_spatial = int(spatial.shape[0])

    pos = np.asarray(atom_crys, dtype=np.float64)
    species = np.asarray(atom_z)
    if pos.ndim != 2 or pos.shape[1] != 3 or not np.all(np.isfinite(pos)):
        raise ValueError(
            f"build_wyckoff_atom_orbits: atom_crys must be finite (N_at, 3); got {pos.shape}."
        )
    n_at = int(pos.shape[0])
    if species.ndim != 1 or species.shape[0] != n_at:
        raise ValueError(
            f"build_wyckoff_atom_orbits: atom_z must have shape ({n_at},); got {species.shape}."
        )

    if n_at == 0:
        return WyckoffAtomOrbits(
            rep_of_atom=np.empty(0, dtype=np.int32),
            op_from_rep=np.empty(0, dtype=np.int32),
            L_from_rep=np.empty((0, 3), dtype=np.int32),
            reps=(),
            atom_map=np.empty((n_spatial, 0), dtype=np.int32),
            inv_atom_map=np.empty((n_spatial, 0), dtype=np.int32),
            wrap_L=np.empty((n_spatial, 0, 3), dtype=np.int32),
            fft_grid=(int(fg[0]), int(fg[1]), int(fg[2])),
            Rinv=Rinv.copy(),
            fwd_action=fwd_raw.copy(),
            tau_grid=tau_grid.copy(),
        )

    tol_f = float(tol)
    atom_map = np.empty((n_spatial, n_at), dtype=np.int32)
    inv_atom_map = np.empty((n_spatial, n_at), dtype=np.int32)
    wrap_L = np.empty((n_spatial, n_at, 3), dtype=np.int32)

    species_indices: dict[object, np.ndarray] = {}
    for sp in np.unique(species):
        species_indices[sp.item() if hasattr(sp, "item") else sp] = np.flatnonzero(species == sp)

    for s in range(n_spatial):
        images = pos @ Rinv[s].T + tau_frac[s][None, :]
        used = np.zeros(n_at, dtype=bool)
        for sp_key, idx_sp in species_indices.items():
            ref = pos[idx_sp]                                # (n_sp, 3)
            img = images[idx_sp]                             # (n_sp, 3)
            # diff[i, j] = img[i] - ref[j]; L = rint(diff), residual = |diff - L|
            diff = img[:, None, :] - ref[None, :, :]
            L_cand = np.rint(diff).astype(np.int64)
            linf = np.max(np.abs(diff - L_cand), axis=2)     # (n_sp, n_sp)
            best_j = np.argmin(linf, axis=1)
            best_err = linf[np.arange(idx_sp.size), best_j]
            if float(np.max(best_err)) > tol_f:
                bad_local = int(np.argmax(best_err))
                bad_atom = int(idx_sp[bad_local])
                raise ValueError(
                    f"build_wyckoff_atom_orbits: spatial op {s} maps atom {bad_atom} "
                    f"(species {sp_key!r}) with residual {float(best_err[bad_local]):.3e} > tol={tol_f:.1e}."
                )
            if np.unique(best_j).size != best_j.size:
                # Deterministic greedy matching fallback for nearly coincident sites.
                matched_local = np.empty(idx_sp.size, dtype=np.int64)
                taken = np.zeros(idx_sp.size, dtype=bool)
                for li in range(idx_sp.size):
                    free = np.flatnonzero(~taken)
                    j_rel = int(np.argmin(linf[li, free]))
                    j_pick = int(free[j_rel])
                    if float(linf[li, j_pick]) > tol_f:
                        raise ValueError(
                            f"build_wyckoff_atom_orbits: spatial op {s} does not biject "
                            f"species {sp_key!r} at atom {int(idx_sp[li])}."
                        )
                    taken[j_pick] = True
                    matched_local[li] = j_pick
                best_j = matched_local
            targets = idx_sp[best_j]
            atom_map[s, idx_sp] = targets.astype(np.int32)
            wrap_L[s, idx_sp] = L_cand[np.arange(idx_sp.size), best_j].astype(np.int32)
            used[targets] = True
        if not bool(np.all(used)):
            raise ValueError(
                f"build_wyckoff_atom_orbits: spatial op {s} did not produce a bijection of atoms."
            )
        inv_atom_map[s, atom_map[s]] = np.arange(n_at, dtype=np.int32)

    # Identify identity row (preferred op_from_rep for orbit representatives).
    eye3 = np.eye(3, dtype=np.int64)
    id_rows = [
        s for s in range(n_spatial)
        if np.array_equal(spatial[s], eye3) and not np.any(np.abs(tau_frac[s]) > 1.0e-12)
    ]
    id_row = int(id_rows[0]) if id_rows else -1

    # Partition atoms into Wyckoff orbits; canonical rep is lowest atom index in orbit.
    rep_of_atom = np.empty(n_at, dtype=np.int32)
    for a in range(n_at):
        rep_of_atom[a] = int(np.min(atom_map[:, a]))
    # Validate equivalence classes (consistency under symmetry action).
    for a in range(n_at):
        a0 = int(rep_of_atom[a])
        if not np.all(rep_of_atom[atom_map[:, a]] == a0):
            raise RuntimeError(
                f"build_wyckoff_atom_orbits: spatial operations do not partition atoms "
                f"into consistent Wyckoff orbits at atom {a} (non-group operation list)."
            )
    reps = tuple(int(r) for r in np.unique(rep_of_atom))

    op_from_rep = np.empty(n_at, dtype=np.int32)
    L_from_rep = np.empty((n_at, 3), dtype=np.int32)
    for a in range(n_at):
        a0 = int(rep_of_atom[a])
        if a == a0 and id_row >= 0 and int(atom_map[id_row, a0]) == a0:
            t = id_row
        else:
            hits = np.flatnonzero(atom_map[:, a0] == a)
            if hits.size == 0:
                raise RuntimeError(
                    f"build_wyckoff_atom_orbits: no spatial op maps rep {a0} to atom {a}."
                )
            t = int(hits[0])
        op_from_rep[a] = t
        L_from_rep[a] = wrap_L[t, a0]

    for arr in (rep_of_atom, op_from_rep, L_from_rep, atom_map, inv_atom_map, wrap_L, Rinv, fwd_raw, tau_grid):
        arr.setflags(write=False)

    return WyckoffAtomOrbits(
        rep_of_atom=rep_of_atom,
        op_from_rep=op_from_rep,
        L_from_rep=L_from_rep,
        reps=reps,
        atom_map=atom_map,
        inv_atom_map=inv_atom_map,
        wrap_L=wrap_L,
        fft_grid=(int(fg[0]), int(fg[1]), int(fg[2])),
        Rinv=Rinv,
        fwd_action=fwd_raw,
        tau_grid=tau_grid,
    )


@dataclasses.dataclass(frozen=True)
class SymmetrizedSpheres:
    """Symmetry-closed per-atom FFT sphere point sets and exact integer permutations.

    Attributes
    ----------
    index : ``(N_at, n_s) int32``
        Wrapped flat C-order FFT grid index of each sphere point (zero-padded for
        slots ``>= counts[a]``).
    position : ``(N_at, n_s, 3) float64``
        Unwrapped crystal coordinates ``m / fft_grid`` of each sphere point
        (zero-padded for slots ``>= counts[a]``).
    counts : ``(N_at,) int32``
        Number of live sphere points per atom (identical for all atoms in a Wyckoff orbit).
    perm : ``(n_spatial, N_at, n_s) int32``
        Pullback gather permutation: for spatial op ``s``, atom ``a``, and source
        atom ``b = orbits.inv_atom_map[s, a]``, ``j = perm[s, a, i]`` satisfies
        ``m[a, i] == fwd_action[s] @ m[b, j] + tau_grid[s] - grid * wrap_L[s, b]``
        (and ``index[b, j] == p_s(index[a, i])``) for every live slot ``i < counts[a]``,
        and ``perm[s, a, i] == i`` on padded slots ``i >= counts[a]``.
    forward_perm : ``(n_spatial, N_at, n_s) int32``
        Exact inverse forward-image permutation: for spatial op ``s``, atom ``b``,
        and target atom ``a = orbits.atom_map[s, b]``, ``i = forward_perm[s, b, j]``
        satisfies ``perm[s, a, i] == j`` for all ``j in [0, n_s)``.
    """

    index: np.ndarray
    position: np.ndarray
    counts: np.ndarray
    perm: np.ndarray
    forward_perm: np.ndarray


def symmetrized_sphere_points(
    orbits: WyckoffAtomOrbits,
    atom_crys,
    lattice_bohr,
    radii,
    fft_grid,
) -> SymmetrizedSpheres:
    """Build symmetry-closed per-atom FFT spheres and exact bijective permutations.

    For each Wyckoff representative ``a0 in orbits.reps``, enumerates all unwrapped
    integer grid points within ``radii[a0]`` (bohr) of ``atom_crys[a0]`` and closes
    the set under ``a0``'s site-symmetry group ``G_{a0}`` using exact integer grid
    arithmetic ``m' = A_s @ m + t_s - N * L_{s,a0}``.  Every other member ``a`` of
    the orbit is then defined by exact integer action from ``a0`` via
    ``orbits.op_from_rep[a]`` and ``orbits.L_from_rep[a]``.

    This guarantees identical point counts across every Wyckoff orbit and exact
    bijective integer permutations ``perm[s, a, :]`` across every spatial symmetry
    operation (immune to ``1e-16`` radius boundary ties on hex/trigonal grids).
    """
    fg = _checked_band_tail_fft_grid(fft_grid, "symmetrized_sphere_points")
    if tuple(int(x) for x in fg) != tuple(int(x) for x in orbits.fft_grid):
        raise ValueError(
            f"symmetrized_sphere_points: fft_grid {fg.tolist()} does not match "
            f"orbits.fft_grid {list(orbits.fft_grid)}."
        )
    _, ny, nz = int(fg[0]), int(fg[1]), int(fg[2])
    n_spatial = orbits.n_spatial
    n_at = orbits.n_atoms

    pos = np.asarray(atom_crys, dtype=np.float64)
    if pos.shape != (n_at, 3) or not np.all(np.isfinite(pos)):
        raise ValueError(
            f"symmetrized_sphere_points: atom_crys must have shape ({n_at}, 3); got {pos.shape}."
        )
    avec = np.asarray(lattice_bohr, dtype=np.float64)
    if avec.shape != (3, 3) or not np.all(np.isfinite(avec)):
        raise ValueError(
            f"symmetrized_sphere_points: lattice_bohr must be finite (3, 3); got {avec.shape}."
        )
    rad_arr = np.asarray(radii, dtype=np.float64)
    if rad_arr.ndim == 0:
        rad = np.full(n_at, float(rad_arr), dtype=np.float64)
    elif rad_arr.shape == (n_at,):
        rad = rad_arr.copy()
    else:
        raise ValueError(
            f"symmetrized_sphere_points: radii must be scalar or shape ({n_at},); got {rad_arr.shape}."
        )
    if n_at > 0 and (not np.all(np.isfinite(rad)) or float(np.min(rad)) < 0.0):
        raise ValueError("symmetrized_sphere_points: radii must be finite and nonnegative.")

    if n_at == 0:
        return SymmetrizedSpheres(
            index=np.empty((0, 0), dtype=np.int32),
            position=np.empty((0, 0, 3), dtype=np.float64),
            counts=np.empty(0, dtype=np.int32),
            perm=np.empty((n_spatial, 0, 0), dtype=np.int32),
            forward_perm=np.empty((n_spatial, 0, 0), dtype=np.int32),
        )

    for a in range(n_at):
        a0 = int(orbits.rep_of_atom[a])
        if abs(float(rad[a]) - float(rad[a0])) > 1.0e-9:
            raise ValueError(
                f"symmetrized_sphere_points: Wyckoff-equivalent atoms {a0} and {a} "
                f"have inconsistent radii {rad[a0]} vs {rad[a]}."
            )

    inv_avec = np.linalg.inv(avec)
    inv_col_norms = np.linalg.norm(inv_avec, axis=0)
    A = orbits.fwd_action                                    # (n_spatial, 3, 3) int64
    t_grid = orbits.tau_grid                                 # (n_spatial, 3) int64
    wrap_L = orbits.wrap_L.astype(np.int64)                  # (n_spatial, N_at, 3) int64

    def _flat_of_m(m_pts: np.ndarray) -> np.ndarray:
        if m_pts.shape[0] == 0:
            return np.empty(0, dtype=np.int64)
        w = m_pts % fg[None, :]
        return (w[:, 0] * ny + w[:, 1]) * nz + w[:, 2]

    # Step 1: build and site-group-close each Wyckoff representative's sphere.
    rep_spheres: dict[int, np.ndarray] = {}
    for a0 in orbits.reps:
        r0 = float(rad[a0])
        tau0 = pos[a0]
        reach = np.ceil(r0 * inv_col_norms * fg).astype(np.int64) + 1
        centre = np.rint(tau0 * fg).astype(np.int64)
        m_cand = np.stack(
            np.meshgrid(
                *[np.arange(int(c - r), int(c + r) + 1, dtype=np.int64)
                  for c, r in zip(centre, reach)],
                indexing="ij",
            ),
            axis=-1,
        ).reshape(-1, 3)
        d_cart = (m_cand / fg[None, :] - tau0[None, :]) @ avec
        m_raw = m_cand[np.einsum("ij,ij->i", d_cart, d_cart) <= r0 * r0]

        site_ops = np.flatnonzero(orbits.atom_map[:, a0] == a0)
        if m_raw.shape[0] == 0:
            m_closed = np.empty((0, 3), dtype=np.int64)
        else:
            shift_site = t_grid[site_ops] - fg[None, :] * wrap_L[site_ops, a0]
            m_all = (
                np.einsum("sij,nj->sni", A[site_ops], m_raw) + shift_site[:, None, :]
            ).reshape(-1, 3)
            m_min = int(m_all.min())
            m_max = int(m_all.max())
            off = -m_min
            stride = m_max - m_min + 1
            if stride < (1 << 21):
                keys = (
                    ((m_all[:, 0] + off) * stride + (m_all[:, 1] + off)) * stride
                    + (m_all[:, 2] + off)
                )
                _, uniq_idx = np.unique(keys, return_index=True)
                m_closed = np.ascontiguousarray(m_all[uniq_idx])
            else:
                m_closed = np.unique(m_all, axis=0)
        flat0 = _flat_of_m(m_closed)
        if np.unique(flat0).size != flat0.size:
            raise ValueError(
                f"GATE band_tail_sphere: got: symmetrized projector sphere of {r0:.2f} bohr "
                f"for atom {a0} overlaps its own periodic image; want: a sphere inside one cell; "
                "why: the nonlocal kernel is built per atom; fix: use a larger cell, or set "
                "w_band_tail = false."
            )
        rep_spheres[a0] = m_closed

    # Step 2: define every orbit member's sphere by exact integer action from its rep.
    m_by_atom: list[np.ndarray] = []
    flat_by_atom: list[np.ndarray] = []
    order_by_atom: list[np.ndarray] = []
    sorted_flat_by_atom: list[np.ndarray] = []
    counts = np.empty(n_at, dtype=np.int32)
    for a in range(n_at):
        a0 = int(orbits.rep_of_atom[a])
        m0 = rep_spheres[a0]
        if a == a0:
            m_a = m0
        else:
            t_op = int(orbits.op_from_rep[a])
            L_rep = orbits.L_from_rep[a].astype(np.int64)
            m_a = (
                m0 @ A[t_op].T + (t_grid[t_op] - fg * L_rep)[None, :]
                if m0.shape[0] > 0 else np.empty((0, 3), dtype=np.int64)
            )
        flat_a = _flat_of_m(m_a)
        if np.unique(flat_a).size != flat_a.size:
            raise ValueError(
                f"GATE band_tail_sphere: got: symmetrized projector sphere of {float(rad[a]):.2f} "
                f"bohr for atom {a} overlaps its own periodic image; want: a sphere inside one cell; "
                "why: the nonlocal kernel is built per atom; fix: use a larger cell, or set "
                "w_band_tail = false."
            )
        ord_a = np.argsort(flat_a)
        m_by_atom.append(m_a)
        flat_by_atom.append(flat_a)
        order_by_atom.append(ord_a)
        sorted_flat_by_atom.append(flat_a[ord_a])
        counts[a] = int(m_a.shape[0])

    n_s = int(counts.max(initial=0))
    index = np.zeros((n_at, n_s), dtype=np.int32)
    position = np.zeros((n_at, n_s, 3), dtype=np.float64)
    fg_f = fg.astype(np.float64)
    for a in range(n_at):
        c = int(counts[a])
        if c > 0:
            index[a, :c] = flat_by_atom[a].astype(np.int32)
            position[a, :c] = m_by_atom[a].astype(np.float64) / fg_f[None, :]

    # Step 3: construct and certify exact bijective forward_perm and pullback perm
    # vectorized over all spatial operations per source atom.
    base_pad = np.arange(n_s, dtype=np.int32)
    perm = np.broadcast_to(base_pad[None, None, :], (n_spatial, n_at, n_s)).copy()
    forward_perm = np.broadcast_to(base_pad[None, None, :], (n_spatial, n_at, n_s)).copy()

    for b in range(n_at):
        c = int(counts[b])
        targets_b = orbits.atom_map[:, b]
        mismatch = np.flatnonzero(counts[targets_b] != c)
        if mismatch.size:
            bad_s = int(mismatch[0])
            bad_a = int(targets_b[bad_s])
            raise RuntimeError(
                f"symmetrized_sphere_points: count mismatch between orbit members "
                f"b={b} ({c}) and a={bad_a} ({int(counts[bad_a])}) under op {bad_s}."
            )
        if c == 0:
            continue
        shifts_b = t_grid - fg[None, :] * wrap_L[:, b, :]        # (n_spatial, 3)
        m_imgs = np.einsum("sij,nj->sni", A, m_by_atom[b]) + shifts_b[:, None, :]
        w_imgs = m_imgs % fg[None, None, :]
        flat_imgs = (w_imgs[..., 0] * ny + w_imgs[..., 1]) * nz + w_imgs[..., 2]
        arange_c = np.arange(c, dtype=np.int32)

        for a_val in np.unique(targets_b):
            a = int(a_val)
            s_grp = np.flatnonzero(targets_b == a)
            sf_a = sorted_flat_by_atom[a]
            fi = flat_imgs[s_grp]
            pos_hit = np.searchsorted(sf_a, fi)
            pos_c = np.minimum(pos_hit, c - 1)
            ok = (pos_hit < c) & (sf_a[pos_c] == fi)
            if not bool(np.all(ok)):
                bad_gi, bad_ni = (int(v) for v in np.argwhere(~ok)[0])
                bad_s = int(s_grp[bad_gi])
                raise RuntimeError(
                    f"symmetrized_sphere_points: sphere closure failed for op {bad_s}, "
                    f"atom {b} -> {a} at point {m_imgs[bad_s, bad_ni].tolist()}."
                )
            slots = order_by_atom[a][pos_c]                      # (n_grp, c)
            m_a = m_by_atom[a]
            m_grp = m_imgs[s_grp]
            if not np.array_equal(m_a[slots], m_grp):
                bad_gi = int(
                    np.flatnonzero(np.any(m_a[slots] != m_grp, axis=(1, 2)))[0]
                )
                raise RuntimeError(
                    f"symmetrized_sphere_points: unwrapped integer coordinate mismatch "
                    f"for op {int(s_grp[bad_gi])}, atom {b} -> {a}."
                )
            seen = np.zeros((s_grp.size, c), dtype=np.bool_)
            seen[np.arange(s_grp.size)[:, None], slots] = True
            if not bool(seen.all()):
                bad_gi = int(np.flatnonzero(~np.all(seen, axis=1))[0])
                raise RuntimeError(
                    f"symmetrized_sphere_points: non-bijective sphere map for op "
                    f"{int(s_grp[bad_gi])}, atom {b} -> {a}."
                )
            slots_i32 = slots.astype(np.int32)
            forward_perm[s_grp, b, :c] = slots_i32
            perm[s_grp[:, None], a, slots_i32] = arange_c[None, :]

    for arr in (index, position, counts, perm, forward_perm):
        arr.setflags(write=False)

    return SymmetrizedSpheres(
        index=index,
        position=position,
        counts=counts,
        perm=perm,
        forward_perm=forward_perm,
    )
