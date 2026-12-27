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
#: Regular part (:func:`omitted_moments`): this fraction of the weight that was subtracted, at
#: these energies (over the edge) and shares.
_REGULAR_WEIGHT = 0.01
_REGULAR = ((1.0, 0.85), (7.0, 0.15))
#: Eigenvalues of V below this fraction of its largest diagonal element are no potentials.
_COULOMB_FLOOR = 1.0e-10
#: Whole matrices one q occupies at most in a stage, for the width of a group.
MATRICES_PER_Q = 50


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


@lru_cache(maxsize=4)
def _sound_program(mesh):
    def local(a, like, x):
        finite = lax.pmin(jnp.all(jnp.isfinite(a)).astype(jnp.int32), ("x", "y"))
        return finite * jnp.all(_top(a) <= x * _top(like))
    return jax.jit(shard_map(local, mesh=mesh, in_specs=(_FACE, _FACE, P()), out_specs=P(),
                             check_vma=False))


@lru_cache(maxsize=4)
def face_ops(mesh) -> DenseOps:
    """:class:`DenseOps` on faces; no operation replicates a matrix."""
    import distrib_la
    from common.collectives import device_put_process_local_cached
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

    def first_sound(functions, like, x):
        limit = device_put_process_local_cached(np.float64(x), rep)
        for f in functions:
            out = f()
            if int(_sound_program(mesh)(out, like, limit)):
                break
        return out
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


def omitted_moments(ops: DenseOps, closure, stored, h, unit: float) -> tuple:
    """Moments of the omitted bands, energies over ``unit``, ready to be inverted.

    ``closure[kappa]`` counts all bands, between orthonormal fields; ``stored[kappa]`` the
    stored ones, between centroids.  Where the omitted bands carry almost no weight (long
    waves) the difference is mostly error, and a resolvent built from it alone is arbitrary.
    A small part of what was subtracted, spread over energies like the tail of a long wave,
    makes every direction definite.  Returns the moments and that ``regular`` weight, whose
    contribution :func:`tail_kernels` takes out again; as a trial it enters to second order
    only.  Then ``M_3`` is made consistent with ``M_1`` and ``M_2``, and ``M_0``, which carries
    the error of the pairs with zero energy, is confined to the interval these allow.
    """
    out, regular = [], None
    for kappa in range(4):
        low = ops.mm(h, ops.mm(stored[kappa], h), ta="C")
        if regular is None:
            regular = ops.herm(ops.lin((_REGULAR_WEIGHT, low)))
        scale = 1.0 / unit**kappa
        out.append(ops.herm(ops.lin(
            (scale, closure[kappa]), (-scale, low),
            (sum(c * x**kappa for x, c in _REGULAR), regular))))
    out[3] = consistent_third(ops, out)
    out[0] = confine_zeroth(ops, out)
    return out, regular


def tail_kernels(ops: DenseOps, moments, g_s: float, edge: float, regular=None) -> tuple:
    """``C = [1 + K_t(0)]^-1`` and ``K_t(i nu_s) - K_t(0)`` from scaled tail moments.

    ``moments[kappa]`` is ``M_kappa / edge**kappa`` between orthonormal fields and
    ``K_t(z) = 2 g_s int dmu x / (x^2 - z^2)``.  ``regular`` is the known part of the
    measure that is not the tail's (:func:`omitted_moments`).
    """
    unit = 2.0 * g_s / edge
    a0 = shifted_sum(ops, moments)

    def kernel(a, nu):
        terms = [(unit, a)]
        if regular is not None:
            terms.append((-unit * sum(c * x / (x * x + nu * nu) for x, c in _REGULAR), regular))
        return ops.lin(*terms)
    k0 = kernel(a0, 0.0)
    weak = ops.herm(ops.inv(ops.lin((1.0, k0), one=1.0)))
    change = [ops.lin((1.0, kernel(dynamic_sum(ops, moments, a0, nu), nu)), (-1.0, k0))
              for nu in COMMON_NODES[1:]]
    return weak, change


def static_stage(ops: DenseOps, operands, *, n_sets: int, g_s: float, edge: float,
                 first: float) -> dict:
    """``operands`` = closure moments, stored moments (set by set), ``h``.

    The second set, if there is one, is the average external state; its lowest excitation is
    ``first`` times the edge.
    """
    closure, stored, h = operands[:4 * n_sets], operands[4 * n_sets:-1], operands[-1]
    moments, regular = omitted_moments(ops, closure[:4], stored[:4], h, edge)
    weak, change = tail_kernels(ops, moments, g_s, edge, regular)
    out = dict(weak=weak, change=change,
               v_screen=ops.herm(ops.mm(ops.mm(h, weak), h, tb="C")), trials=[], check=[])
    if n_sets == 2:
        window, _ = omitted_moments(ops, closure[4:], stored[4:], h, first * edge)
        window = [ops.lin((first**kappa, m)) for kappa, m in enumerate(window)]
        out["trials"] = [ritz_vectors(ops, window, g) for g in COMMON_POLES]
        t0, t1 = out["trials"][0]
        out["check"] = [ops.mm(window[1], t1, c=ops.mm(window[0], t0)), window[0]]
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
    room = memory.room() if "budget" in memory.run() else 32 << 30
    return choose_q_batch_width(n_q, n, mesh, room, matrices_per_q=MATRICES_PER_Q)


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
        return lax.pmax(jnp.stack([jnp.max(jnp.abs(a.imag)), jnp.max(jnp.abs(a))]), ("x", "y"))
    return jax.jit(shard_map(local, mesh=mesh, in_specs=_FACE, out_specs=P(), check_vma=False))


def is_real(a, mesh, tol: float) -> bool:
    """Whether the imaginary parts of faces stay below ``tol`` times the largest element."""
    if not jnp.iscomplexobj(a):
        return True
    imaginary, largest = np.asarray(_imaginary_program(mesh)(a))
    return bool(imaginary <= tol * largest)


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
    if is_real(b, mesh, tol):
        return in_field(b, mesh, real=True), poles2
    p = int(mesh.shape["y"])
    table = np.asarray(poles2).reshape(poles2.shape[0], p, -1)
    twice = np.concatenate([table, table], axis=2).reshape(poles2.shape[0], -1)
    from common.collectives import device_put_process_local
    return (_real_columns_program(mesh)(b),
            device_put_process_local(twice, NamedSharding(mesh, P())))
