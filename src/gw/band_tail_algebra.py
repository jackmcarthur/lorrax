"""Dense algebra of the band tail for a group of q: moments to kernels, kernels to residues.

Three stages, written once in terms of :class:`solvers.moment_tail.DenseOps`:

* :func:`frame_stage`, a frame ``h`` with ``V = h h^+``, in which the fields are orthonormal;
* :func:`static_stage`, before the W model: closure moments and stored bands to the static
  response of the tail, its change on the imaginary axis, ``V~`` and the trial functions;
* :func:`pole_stage`, after it: residues of the common poles and the matrices that
  evaluate the internal electrons.

:func:`run_stage` runs them on ``P(None, 'x', 'y')`` faces, every product distributed (few q,
large matrices), or as one program per device on whole matrices (many q).
"""
from __future__ import annotations

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

from solvers.moment_tail import (
    COMMON_NODES, COMMON_POLES, DenseOps, common_pole_residues, confine_zeroth,
    consistent_third, dynamic_sum, local_ops, ritz_vectors, shifted_sum, stationary_moments)

_FACE = P(None, "x", "y")
#: What :func:`omitted_moments` tries in turn, for each q the first that works: ``(share of
#: the remainder kept, regular part in the weight that was subtracted, isotropic regular part in
#: the largest diagonal element of that weight)``.  Fields in a vacuum hardly couple to the
#: electrons at all, and the error of the subtraction, 1e-5 to 1e-4 of the largest weight, may
#: exceed what is left.  Above nearly complete stored bands the remainder is all error; the
#: last entry leaves it out, a tail of zero.
_REGULAR_CHOICES = ((1.0, 0.01, 0.0), (1.0, 0.01, 1.0e-4), (1.0, 0.01, 1.0e-3),
                    (1.0, 0.1, 1.0e-2), (0.0, 0.01, 1.0e-4))
#: The static response of a tail is positive.  Below this negative value it is refused.
_LEAST_RESPONSE = -0.1
#: Energies (over the edge) and shares of the regular part.
_REGULAR = ((1.0, 0.85), (7.0, 0.15))
#: Eigenvalues of V below this fraction of its largest diagonal element are no potentials.
_COULOMB_FLOOR = 1.0e-10
#: Matrices one q occupies at most in a stage: compiled as one program per device, which sets
#: the width of a group, and on faces.
MATRICES_PER_Q = 80
FACES_PER_Q = 30


# ---------------------------------------------------------------------------
# The operations on mesh faces
# ---------------------------------------------------------------------------

@lru_cache(maxsize=32)
def _lin_program(mesh, count: int, with_one: bool):
    def local(weights, one, *tiles):
        out = sum(w * t for w, t in zip(weights, tiles))
        return out + one * _on_diagonal(out) if with_one else out
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(P(), P(), *([_FACE] * count)),
                             out_specs=_FACE, check_vma=False))


def _on_diagonal(tile):
    rows, cols = (lax.axis_index(s) * n + jnp.arange(n)
                  for s, n in zip(("x", "y"), tile.shape[1:]))
    return rows[:, None] == cols[None, :]


def _top(tile):
    """Largest diagonal element of each matrix."""
    return lax.pmax(jnp.max(jnp.where(_on_diagonal(tile), tile.real, -jnp.inf), axis=(1, 2)),
                    ("x", "y"))


@lru_cache(maxsize=4)
def _lift_program(mesh):
    def local(a, x):
        return a + x * _top(a)[:, None, None] * _on_diagonal(a)
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(_FACE, P()), out_specs=_FACE,
                             check_vma=False))


@lru_cache(maxsize=4)
def _herm_program(mesh):
    from common.collectives import to_transpose_partner
    p = int(mesh.shape["x"])

    def local(a):
        return 0.5 * (a + to_transpose_partner(jnp.conj(jnp.swapaxes(a, 1, 2)), p))
    return jax.jit(shard_map(local, mesh=mesh, in_specs=_FACE, out_specs=_FACE, check_vma=False))


@lru_cache(maxsize=8)
def _sound_program(mesh, count: int):
    """Which matrices of a stack are finite and not too large, the same answer on every rank."""
    def local(like, x, *tiles):
        finite = jnp.all(jnp.stack([jnp.all(jnp.isfinite(a), axis=(1, 2)) for a in tiles]), axis=0)
        return (lax.pmin(finite.astype(jnp.int32), ("x", "y"))
                * (_top(tiles[0]) <= x * _top(like)))
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(_FACE, P(), *([_FACE] * count)),
                             out_specs=P(), check_vma=False))


@lru_cache(maxsize=2)
def _pick_program(mesh):
    return jax.jit(lambda done, old, new: jnp.where(done[:, None, None], old, new),
                   out_shardings=NamedSharding(mesh, _FACE))


@lru_cache(maxsize=4)
def face_ops(mesh) -> DenseOps:
    """:class:`DenseOps` on faces; no operation replicates a matrix."""
    import distrib_la
    from common.collectives import device_put_process_local, device_put_process_local_cached
    rep = NamedSharding(mesh, P())
    product = partial(distrib_la.matmul, mesh=mesh, batched_route="auto")

    def mm(a, b, *, ta="N", tb="N", c=None, alpha=1.0):
        return product(a, b, c, transa=ta, transb=tb, alpha=alpha, beta=0.0 if c is None else 1.0)

    def lin(*terms, one=0.0):
        weights = np.asarray([x for x, _ in terms], np.float64)
        return _lin_program(mesh, len(terms), one != 0.0)(
            device_put_process_local_cached(weights, rep),
            device_put_process_local_cached(np.float64(one), rep), *(a for _, a in terms))

    def lift(a, x):
        return _lift_program(mesh)(a, device_put_process_local_cached(np.float64(x), rep))

    def first_sound(f, values, like=None, x=1.0):
        limit = device_put_process_local_cached(np.float64(x), rep)
        kept, done = None, False
        for value in values:
            out = f(value)
            leaves = jax.tree.leaves(out)
            sound = np.asarray(_sound_program(mesh, len(leaves))(
                leaves[0] if like is None else like, limit, *leaves)).astype(bool)
            if kept is not None and np.any(done):
                mask = device_put_process_local(done, rep)
                out = jax.tree.map(lambda new, old: _pick_program(mesh)(mask, old, new), out, kept)
            kept, done = out, done | sound
            if np.all(done):
                break
        return kept
    return DenseOps(mm=mm, inv=partial(distrib_la.block_inverse, mesh=mesh),
                    cholesky=partial(distrib_la.block_cholesky, mesh=mesh), lin=lin, lift=lift,
                    herm=_herm_program(mesh), first_sound=first_sound)


# ---------------------------------------------------------------------------
# Before the W model
# ---------------------------------------------------------------------------

def frame_stage(ops: DenseOps, operands) -> dict:
    """``h`` with ``h h^+ = V`` and ``h_inv``, so that ``v zeta h_inv^+`` are orthonormal fields.

    A triangular factor serves as well as the root of ``V`` and needs no eigenproblem.
    Padding and centroids in excess of the plane waves of the potential leave ``V`` singular:
    ``V`` lifted to ``l l^+`` is factorized, ``h = V l^-+`` vanishes where ``V`` does, and so does
    ``h_inv = (l^-1 h) l^-1``; there ``v zeta`` is rounding error, and ``l^-1`` would blow it up.
    """
    v, = operands
    _, l_inv = ops.cholesky(ops.lift(v, _COULOMB_FLOOR))
    h = ops.mm(v, l_inv, tb="C")
    return dict(h=h, h_inv=ops.mm(ops.mm(l_inv, h), l_inv))


def omitted_moments(ops: DenseOps, closure, stored, h, unit: float, *, factor=None,
                    invertible: bool = False) -> tuple:
    """Moments of the omitted bands, energies over ``unit``, ready to be inverted.

    ``closure[kappa]`` counts all bands, between orthonormal fields; ``stored[kappa]`` the
    stored ones, between centroids (between fields if ``h`` is None); both lists are emptied.  Where the omitted bands carry
    almost no weight (long waves) the difference is mostly error, and a resolvent built from
    it alone is arbitrary.  A small part of what was subtracted, spread over energies like the
    tail of a long wave, makes every direction definite (:data:`_REGULAR_CHOICES`).  Then
    ``M_3`` is made consistent with ``M_1`` and ``M_2``, and ``M_0``, which carries the error of the
    pairs with zero energy, is confined to the interval these allow.

    Returns the moments, that ``regular`` weight and the static response without its known
    contribution.  ``factor`` turns ``int dmu / x`` into the response; without it the moments only
    serve as a trial, which the regular part changes to second order, and none is returned.
    ``invertible``: a trial must also give a finite static sum, which noise may prevent for the
    few states of a density matrix.
    """
    bare, removed = [], None
    for kappa in range(4):
        low = stored.pop(0)
        low = low if h is None else ops.herm(ops.mm(h, ops.mm(low, h), ta="C"))
        removed = low if removed is None else removed
        scale = 1.0 / unit**kappa
        bare.append(ops.herm(ops.lin((scale, closure.pop(0)), (-scale, low))))

    def safe(choice):
        kept, weight, isotropic = (choice[i] for i in range(3))
        regular = ops.lin((weight, ops.lift(removed, isotropic / weight)))
        m = [ops.lin((kept, a), (sum(c * x**kappa for x, c in _REGULAR), regular))
             for kappa, a in enumerate(bare)]
        m[3] = consistent_third(ops, m)
        m[0] = confine_zeroth(ops, m)
        if factor is None:
            return (*m, regular, shifted_sum(ops, m)) if invertible else (*m, regular)
        response = ops.lin((factor, shifted_sum(ops, m)),
                           (-factor * sum(c / x for x, c in _REGULAR), regular))
        # Not a number unless the response is above the bound.
        return (*m, regular, response, ops.inv(ops.lin((1.0, response), one=-_LEAST_RESPONSE)))
    out = ops.first_sound(safe, _REGULAR_CHOICES)
    return list(out[:4]), out[4], None if factor is None else out[5]


def tail_kernels(ops: DenseOps, moments, regular, k0, factor: float) -> tuple:
    """``C = [1 + K_t(0)]^-1`` and ``K_t(i nu_s) - K_t(0)`` from :func:`omitted_moments`.

    ``moments[kappa]`` is ``M_kappa / edge**kappa`` between orthonormal fields and
    ``K_t(z) = factor int dmu x / (x^2 - z^2)``, ``factor = 2 g_s / edge``; ``k0`` its static value.
    """
    # The static sum of these very moments: what the dynamic one is built on.
    a0 = ops.lin((1.0 / factor, k0), (sum(c / x for x, c in _REGULAR), regular))
    change = []
    for nu in COMMON_NODES[1:]:
        a = dynamic_sum(ops, moments, a0, nu)
        change.append(ops.lin(
            (factor, a), (-factor * sum(c * x / (x * x + nu * nu) for x, c in _REGULAR), regular),
            (-1.0, k0)))
    return ops.herm(ops.inv(ops.lin((1.0, k0), one=1.0))), change


def static_stage(ops: DenseOps, operands, *, n_sets: int, g_s: float, edge: float,
                 first: float) -> dict:
    """``operands`` = closure moments, stored moments (set by set), ``h``.

    The second set, if there is one, is the average external state; its lowest excitation is
    ``first`` times the edge.
    """
    h, factor = operands[-1], 2.0 * g_s / edge
    closure, stored = ([operands[4 * (n + i):4 * (n + i + 1)] for i in range(n_sets)]
                       for n in (0, n_sets))
    operands.clear()                                                # each is used once
    moments, regular, k0 = omitted_moments(ops, closure[0], stored[0], h, edge, factor=factor)
    weak, change = tail_kernels(ops, moments, regular, k0, factor)
    del moments, regular, k0
    out = dict(weak=weak, change=change,
               v_screen=ops.herm(ops.mm(ops.mm(h, weak), h, tb="C")), trials=[], check=[])
    if n_sets == 2:
        window, _, _ = omitted_moments(ops, closure[1], stored[1], h, first * edge)
        window = [ops.lin((first**kappa, m)) for kappa, m in enumerate(window)]
        out["trials"] = [ritz_vectors(ops, window, g) for g in COMMON_POLES]
        t0, t1 = out["trials"][0]
        # The columns of the first add up to the diagonal of M_0 T_0 + M_1 T_1.
        out["check"] = [jnp.conj(window[0]) * t0 + jnp.conj(window[1]) * t1, window[0]]
    return out


# ---------------------------------------------------------------------------
# After the W model
# ---------------------------------------------------------------------------

def common_pole_samples(ops: DenseOps, weak, kernel_change, stored) -> list:
    """``T(i nu_s) = (V - V~) - (W - W_A)(i nu_s)`` at the common sample points, in the frame.

    ``stored[s-1]`` is ``C - W_A(i nu_s)``, the pole sum of the W model at ``nu_s``,
    s = 1, 2.  One inverse per point: ``W = (1 + W_A dK)^-1 W_A`` with
    ``dK = K_t(i nu) - K_t(0)``, which is small.
    """
    samples = [ops.lin((-1.0, weak), one=1.0)]
    for change, s_a in zip(kernel_change, stored):
        w_a = ops.lin((1.0, weak), (-1.0, s_a))
        inverse = ops.inv(ops.lin((1.0, ops.mm(w_a, change)), one=1.0), hermitian=False)
        samples.append(ops.herm(ops.lin((-1.0, weak), (1.0, w_a),
                                        (-1.0, ops.mm(inverse, w_a)), one=1.0)))
    return samples


def pole_stage(ops: DenseOps, operands, poles2, *, edge: float) -> dict:
    """``operands`` = ``h, h^-1, weak, change (2), b`` and the ``trials`` (6 or none).

    ``b`` ``(q, n, m)`` with ``poles2`` ``(q, m)`` (Ry^2) is the W model.  ``residues[k]`` belongs
    to ``W ~ 2 B g / (z^2 - g^2)``, ``pull[l]`` to the closure moments between orthonormal
    fields and ``low[l]`` to the stored bands between centroids.
    """
    h, h_inv, weak, change, b, trials = (*operands[:3], operands[3:5], operands[5], operands[6:])
    v = ops.mm(h_inv, b)
    stored = [ops.mm(v * (1.0 / (poles2 + (nu * edge) ** 2))[:, None, :], v, tb="C")
              for nu in COMMON_NODES[1:]]
    parts = common_pole_residues(ops, common_pole_samples(ops, weak, change, stored))

    def between_centroids(d, scale):
        return ops.lin((scale, ops.herm(ops.mm(ops.mm(h, d), h, tb="C"))))
    out = dict(residues=[between_centroids(d, 0.5 * g * edge) for d, g in zip(parts, COMMON_POLES)],
               pull=[], low=[])
    if trials:
        s = stationary_moments(
            ops, list(zip(trials[0::2], trials[1::2])), COMMON_POLES, vectors=v / edge,
            energies=jnp.sqrt(jnp.maximum(poles2, 0.0)) / edge, residues=parts)
        out["pull"] = [ops.lin((edge**-power, x)) for power, x in enumerate(s)]
        out["low"] = [between_centroids(x, 1.0) for x in out["pull"]]
    return out


# ---------------------------------------------------------------------------
# Where a stage runs
# ---------------------------------------------------------------------------

@lru_cache(maxsize=8)
def _local_program(stage, mesh, count: int, static):
    from distrib_la import local_batch

    def kernel(*operands):
        return stage(local_ops(), list(operands[:count]), *operands[count:], **dict(static))
    return local_batch(kernel, mesh, resident=(count,) if stage is pole_stage else ())


def run_stage(stage, mesh, operands, *tables, whole: bool, **static):
    """``stage`` on faces ``(q, n, m)``; ``whole`` runs each q on one device.

    ``tables`` are replicated ``(q, m)`` arrays.
    """
    if not whole:
        return stage(face_ops(mesh), operands, *tables, **static)
    from distrib_la import batch_layout
    program = _local_program(stage, mesh, len(operands), tuple(sorted(static.items())))
    return program(*operands, *(batch_layout(t, mesh) for t in tables))


def group_width(n_q: int, n: int, mesh) -> int:
    """How many q a group takes: a multiple of the ranks (whole matrices), or one (faces)."""
    from common.stage_plan import choose_q_batch_width
    from lxkit import memory
    # From the budget of the run, not from what happens to be free: the two routes differ in the
    # last bits, and a restart must find the same Coulomb matrix.
    return choose_q_batch_width(n_q, n, mesh, 0.8 * memory.run().get("budget", 32 << 30),
                                matrices_per_q=MATRICES_PER_Q)


# ---------------------------------------------------------------------------
# Small programs on faces
# ---------------------------------------------------------------------------

@lru_cache(maxsize=4)
def _diagonal_program(mesh):
    from .ppm_sigma import band_diagonal_slots
    slots = band_diagonal_slots(mesh, 3)
    return jax.jit(lambda a: jnp.sum(jnp.real(slots(a)), axis=-1),
                   out_shardings=NamedSharding(mesh, P()))


@lru_cache(maxsize=8)
def _all_finite_program(mesh, count: int):
    def local(*tiles):
        sound = jnp.all(jnp.stack([jnp.all(jnp.isfinite(t)) for t in tiles]))
        return lax.pmin(sound.astype(jnp.int32), ("x", "y"))
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(_FACE,) * count, out_specs=P(),
                             check_vma=False))


def all_finite(arrays, mesh) -> bool:
    return bool(_all_finite_program(mesh, len(arrays))(*arrays))


@lru_cache(maxsize=2)
def _column_sum_program(mesh):
    return jax.jit(lambda a: jnp.sum(jnp.real(a), axis=1), out_shardings=NamedSharding(mesh, P()))


def column_sums(a, mesh) -> np.ndarray:
    """Real parts of the column sums ``(q, n)`` of faces, on the host of every rank."""
    return np.asarray(_column_sum_program(mesh)(a))


def diagonal(a, mesh) -> np.ndarray:
    """Real diagonals ``(q, n)`` of faces, on the host of every rank."""
    return np.asarray(_diagonal_program(mesh)(a))


@lru_cache(maxsize=8)
def _by_moment_program(mesh, count: int, real: bool):
    def regroup(*parts):
        parts = [jnp.real(x) if real else x + 0j for x in parts]
        return [jnp.stack([x[k] for x in parts]) for k in range(count)]
    return jax.jit(regroup, out_shardings=NamedSharding(mesh, _FACE))


def by_moment(parts, mesh, *, real: bool) -> list:
    """``[(count, n, n) per q]`` to ``count`` stacks ``(q, n, n)``."""
    return _by_moment_program(mesh, int(parts[0].shape[0]), real)(*parts)


@lru_cache(maxsize=4)
def _in_field_program(mesh, real: bool):
    return jax.jit(jnp.real if real else lambda a: a + 0j, out_shardings=NamedSharding(mesh, _FACE))


def in_field(a, mesh, *, real: bool):
    """Faces as f64 (their real part) or as c128."""
    return a if real != jnp.iscomplexobj(a) else _in_field_program(mesh, real)(a)


@lru_cache(maxsize=2)
def _imaginary_program(mesh):
    def local(a):
        return lax.pmax(jnp.stack([jnp.max(jnp.abs(x), axis=(1, 2)) for x in (a.imag, a)]),
                        ("x", "y"))
    return jax.jit(shard_map(local, mesh=mesh, in_specs=_FACE, out_specs=P(), check_vma=False))


def real_matrices(a, mesh, tol: float) -> np.ndarray:
    """Which matrices of a stack have imaginary parts below ``tol`` times the largest element."""
    if not jnp.iscomplexobj(a):
        return np.ones(a.shape[0], bool)
    imaginary, largest = np.asarray(_imaginary_program(mesh)(a))
    return imaginary <= tol * largest


@lru_cache(maxsize=2)
def _real_columns_program(mesh):
    def local(b):
        return jnp.concatenate([b.real, b.imag], axis=2)
    return jax.jit(shard_map(local, mesh=mesh, in_specs=_FACE, out_specs=_FACE, check_vma=False))


def real_columns(b, poles2, mesh, *, tol: float = 1.0e-12):
    """Real vectors with ``sum_p Re(b_p b_p^+)`` of the complex ones, and their ``poles2``.

    Real and imaginary part of a column become two columns with the same pole, unless the
    vectors are real already.
    """
    if real_matrices(b, mesh, tol).all():
        return in_field(b, mesh, real=True), poles2
    p = int(mesh.shape["y"])
    table = np.asarray(poles2).reshape(poles2.shape[0], p, -1)
    twice = np.concatenate([table, table], axis=2).reshape(poles2.shape[0], -1)
    from common.collectives import device_put_process_local
    return (_real_columns_program(mesh)(b),
            device_put_process_local(twice, NamedSharding(mesh, P())))
