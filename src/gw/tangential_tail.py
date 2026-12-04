"""Positive high-frequency resolvent reduction for the reciprocal charge response."""
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from gw.tangential_pencil import _matrix_take_columns


def tail_counts(totals, low, n_mu, *, policy, fraction=.75, target=None):
    """Return per-parent total targets and [low, far, requested far] native counts."""
    high = totals - low
    if policy == 'far_fraction':
        targets = low + np.ceil(fraction*high).astype(np.int64)
    elif policy == 'total_fraction':
        targets = np.full_like(totals, int(np.ceil(fraction*n_mu)))
    elif policy == 'fixed_total' and target is not None:
        targets = np.broadcast_to(target, totals.shape)
    else:
        raise ValueError(f'unknown tail rank prescription {policy!r}')
    requested = np.where((low < targets) & (targets < totals), targets-low, 0)
    return targets, np.stack((low, high, requested), axis=1)


def balanced_tail(factor, poles2, active, counts, transfer, *, far, kept, matmul, eigens,
                  matrix_sharding=None, multiplet_tol=1.e-6):
    """Keep low poles and Galerkin-project the separated tail onto its balanced states.

    Each row of counts has the number of low, high and requested high poles. A
    zero request passes that parent's whole model through. With A_j=b_j/sqrt(2Ω_j)
    and D_j=Ω_j−L, X_ij=(A†A)_ij/(D_i+D_j) is both Gramians of the collocated
    positive resolvent. Its leading states minimize the lost integrated response
    to all spatial inputs. The 2·sum(discarded eigenvalues) bound covers the
    change to this fitted positive branch throughout Re(z) ≤ L. Frequencies use Ry.
    """
    low, high, requested = counts.T
    rank = jnp.arange(far)[None, :]
    axes = jnp.arange(factor.shape[-1])[None, :]
    tail_index = jnp.minimum(low[:, None] + rank, factor.shape[-1] - 1)
    valid = (rank < high[:, None]) & (requested[:, None] > 0)
    omega = jnp.sqrt(jnp.where(valid, jnp.take_along_axis(poles2, tail_index, axis=1), 1))
    spatial = _matrix_take_columns(factor, tail_index, matrix_sharding)
    a = spatial * jnp.where(valid, 1 / jnp.sqrt(2 * omega), 0)[:, None, :]
    delta = jnp.where(valid, omega - transfer, 1)
    gram = matmul(a, a, transa='C') / (delta[:, :, None] + delta[:, None, :])
    herm = lambda h: (h + jnp.swapaxes(h, -1, -2).conj()) * 0.5
    # Padded parents and null physical residues differ: dummy directions must
    # sort below every genuine zero before truncating the positive Gram.
    scale = jnp.maximum(1, jnp.max(jnp.abs(gram), axis=(-2, -1)))
    gram = gram - jnp.eye(far) * ((~valid) * scale[:, None])[:, None, :]
    values, directions = eigens[0](herm(gram))
    descending = values[:, ::-1]
    following = jnp.concatenate((descending[:, 1:], -scale[:, None]), axis=-1)
    tol = jnp.maximum(multiplet_tol * jnp.maximum(abs(descending), abs(following)),
                      far * jnp.finfo(values.dtype).eps * abs(descending[:, :1]))
    # An exactly tied spatial multiplet has no preferred partial basis. Close
    # the requested prefix downwards. If there is no split, keep this parent.
    boundary = (descending - following > tol) & (rank < requested[:, None])
    keep = jnp.max(jnp.where(boundary, rank + 1, 0), axis=-1)
    slots = jnp.arange(kept)[None, :]
    take = jnp.broadcast_to(far - 1 - slots, (len(low), kept))
    v = _matrix_take_columns(directions, take, matrix_sharding)
    on = slots < keep[:, None]
    v = jnp.where(on[:, None, :], v, 0)
    projected = matmul(v, omega[:, :, None] * v, transa='C')
    above = 2 * (1 + jnp.max(omega, axis=1))
    projected += jnp.eye(kept) * ((~on) * above[:, None])[:, None, :]
    xbox, rotation = eigens[1](herm(projected))
    high_factor = matmul(matmul(a, v), rotation) * jnp.sqrt(2 * xbox)[:, None, :]
    # Return the original carrier so a parent with an indivisible boundary can
    # pass through. The constructor crops after reading the small output census.
    high_index = jnp.clip(axes - low[:, None], 0, kept - 1)
    lifted = _matrix_take_columns(high_factor, high_index, matrix_sharding)
    high_poles = jnp.take_along_axis(xbox, high_index, axis=1) ** 2
    replace = (keep[:, None] > 0) & (axes >= low[:, None])
    live = jnp.where(replace, axes < (low + keep)[:, None], active)
    b = jnp.where(live[:, None, :], jnp.where(replace[:, None, :], lifted, factor), 0)
    w = jnp.where(live, jnp.where(replace, high_poles, poles2), 1)
    omitted = valid & (rank >= keep[:, None])
    bound = jnp.where(keep > 0, 2 * jnp.sum(jnp.where(omitted, jnp.maximum(descending, 0), 0), axis=1), 0.)
    return b, w, live, bound


@lru_cache(maxsize=None)
def _program(mesh, far, kept, local, plans, room_key, tolerance):
    from gw.tangential_execution import face_matmul, face_program
    from gw.tangential_local import BATCH, _mm

    sharding = None if local else NamedSharding(mesh, P(None, 'x', 'y'))
    core = partial(balanced_tail, far=far, kept=kept, matmul=_mm if local else face_matmul(mesh),
                   eigens=tuple(p.native_fn if local else p.batched for p in plans),
                   matrix_sharding=sharding, multiplet_tol=tolerance)
    if local:
        return jax.jit(jax.shard_map(core, mesh=mesh, in_specs=(P(BATCH),)*4 + (P(),),
                                      out_specs=P(BATCH), check_vma=False))
    return face_program(core, mesh, outputs='mixed')


def reduce_tail_round(model, poles, active, recipe, *, mesh, local, budget, row, column_extent):
    """Use the current constructor's q-local or distributed matrix layout; preserve it."""
    from common.units import RYD_TO_EV
    from gw.tangential_execution import compiled_for, face_compiled, plan_room, price_round
    from gw.tangential_local import BATCH

    spec = recipe['tail_compression']
    totals = np.sum(active, axis=-1)
    low = np.sum(active & (poles <= (spec['cutoff_ev'] / RYD_TO_EV) ** 2), axis=-1)
    _, counts = tail_counts(totals, low, recipe['n'], policy=spec.get('policy', 'fixed_total'),
                            fraction=spec.get('fraction', .75), target=spec.get('target'))
    _, high, requested = counts.T
    if not np.any(requested):
        return model, (poles, active), np.zeros(len(low))
    far = int(column_extent(int(np.max(np.where(requested > 0, high, 0)))))
    kept = int(column_extent(int(requested.max())))
    owned = NamedSharding(mesh, P(BATCH) if local else P())
    counts = jax.device_put(counts, owned)
    limit = jax.device_put(spec['transfer_ev'] / RYD_TO_EV, NamedSharding(mesh, P()))
    args = (*model, counts, limit)
    plans = tuple(budget.eigenplan(n) for n in (far, kept))
    program = _program(mesh, far, kept, local, plans, plan_room(plans[0]), recipe['multiplet_relative_tolerance'])
    if local:
        executable = compiled_for(program, args)
        run = executable
    else:
        key = ('positive_tail', far, kept, plan_room(plans[0]))
        executable, run = face_compiled(key, plans[0].budget_bytes, lambda _: program, args)
    price_round(executable, mesh, budget.ledger.price(row), whole=local)
    b, w, live, bound = run(*args)
    rep = NamedSharding(mesh, P())
    energy, mask, bound = jax.device_get(jax.device_put((w, live, bound), rep))
    if not np.isfinite(bound).all() or not np.isfinite(energy[mask]).all() or np.any(energy[mask] <= 0):
        raise ValueError('Nonfinite or nonpositive separated-tail eigenresult')
    return (b, w, live), (energy, mask), bound
