"""Positive high-frequency resolvent reduction for the reciprocal charge response."""
from functools import lru_cache, partial

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
import numpy as np

from gw.tangential_pencil import _matrix_take_columns


def minimum_optical_widths(parent_counts, trace_counts, parent_passed):
    """A verified original fit is available at zero compression error."""
    return np.where(parent_passed, np.minimum(parent_counts, trace_counts), trace_counts)


def projection_counts(totals, low, target):
    """Count copied and projected poles for one shared file width.

    A q already fitting in the common width retains its original poles.
    """
    requested = np.where((low < target) & (target < totals), target - low, 0)
    return np.stack((low, totals - low, requested), axis=1)


def herm(h):
    return (h + jnp.swapaxes(h, -1, -2).conj()) * 0.5


def _exterior_kernel(omega, delta, transfer, exterior):
    """Poisson-weighted retarded/advanced state amplitudes for the two resonant intervals."""
    end_plus, end_minus, eta = exterior
    t = jnp.concatenate((omega, jnp.broadcast_to(transfer, (omega.shape[0], 1))), axis=1)
    width = t[:, :, None] - t[:, None, :] + 2j * eta
    def integral(end):
        z = jnp.log1p(jnp.maximum(0., end - transfer) / (transfer - t - 1j * eta))
        return ((z[:, :, None] - z.conj()[:, None, :]) / width).real
    k = integral(end_plus) + integral(end_minus)
    weights = eta / delta
    return ((k[:, :-1, :-1] - k[:, :-1, -1:] - k[:, -1:, :-1] + k[:, -1:, -1:])
            * weights[:, :, None] * weights[:, None, :])


def _exterior_parameters(spec, eta, unit):
    if 'exterior_trace_endpoints_ev' in spec:
        return tuple(x / unit for x in (*spec['exterior_trace_endpoints_ev'], eta))
    return None


def _tail_eigenspace(factor, poles2, counts, transfer, *, far, matmul, eigen, matrix_sharding,
                       multiplet_tol, exterior=None):
    """Compute the charge covariances and eigenspace in the distributed matrix layout."""
    low, high, requested = counts.T
    rank = jnp.arange(far)[None, :]
    tail_index = jnp.minimum(low[:, None] + rank, factor.shape[-1] - 1)
    valid = (rank < high[:, None]) & (requested[:, None] > 0)
    omega = jnp.sqrt(jnp.where(valid, jnp.take_along_axis(poles2, tail_index, axis=1), 1))
    spatial = _matrix_take_columns(factor, tail_index, matrix_sharding)
    a = spatial * jnp.where(valid, 1 / jnp.sqrt(2 * omega), 0)[:, None, :]
    delta = jnp.where(valid, omega - transfer, 1)
    raw = matmul(a, a, transa='C')
    optical = raw / (delta[:, :, None] + delta[:, None, :])
    gram = optical
    if exterior is not None:
        other = raw * _exterior_kernel(omega, delta, transfer, exterior)
        otrace = jnp.trace(optical, axis1=-2, axis2=-1).real[:, None, None]
        etrace = jnp.trace(other, axis1=-2, axis2=-1).real[:, None, None]
        optical = optical / jnp.where(otrace > 0, otrace, 1.)
        normalized = other / jnp.where(etrace > 0, etrace, 1.)
        gram = jnp.where(etrace > 0, (optical + normalized) * 0.5, optical)
    # Padded parents and null physical residues differ: dummy directions must
    # sort below every genuine zero before truncating the positive Gram, using
    # distinct sentinels in [-2*scale, -scale] so rocSOLVER/ELPA/cuSOLVERMp never
    # see an exact degenerate sentinel cluster.
    scale = jnp.maximum(1, jnp.max(jnp.abs(gram), axis=(-2, -1)))
    spread = 1.0 + jnp.arange(far, dtype=scale.dtype) / float(max(far, 1))
    gram = gram - jnp.eye(far) * ((~valid) * (scale[:, None] * spread[None, :]))[:, None, :]
    values, directions = eigen(herm(gram))
    descending = values[:, ::-1]
    following = jnp.concatenate((descending[:, 1:], -scale[:, None]), axis=-1)
    tol = jnp.maximum(multiplet_tol * jnp.maximum(abs(descending), abs(following)),
                      far * jnp.finfo(values.dtype).eps * abs(descending[:, :1]))
    return a, omega, directions, descending, valid, descending - following > tol, optical


def _trace_rank(factor, poles2, counts, transfer, *, trace_fraction, **kwargs):
    """Minimum total count preserving complete eigenvalue multiplets and the requested trace."""
    _, _, directions, values, valid, gap, optical = _tail_eigenspace(factor, poles2, counts, transfer, **kwargs)
    low, high, _ = counts.T
    pos = jnp.arange(values.shape[1])[None, :] + 1
    def enough(weight):
        weight = jnp.where(valid, jnp.maximum(weight, 0), 0)
        remaining = jnp.cumsum(weight[:, ::-1], axis=1)[:, ::-1]
        after = jnp.concatenate((remaining[:, 1:], jnp.zeros_like(remaining[:, :1])), axis=1)
        return (remaining[:, :1] > 0) & (after <= trace_fraction * remaining[:, :1])
    if kwargs.get('exterior') is None:
        reached = enough(values)
    else:
        applied = kwargs['matmul'](optical, directions)
        captured = jnp.sum(directions.conj() * applied, axis=-2).real[:, ::-1]
        # The other quadratic form follows from the diagonalized average.
        reached = enough(captured) & enough(2 * values - captured)
    allowed = valid & (gap | (pos == high[:, None]))
    # A zero positive trace gives no preferred directions. Preserve the full parent.
    resolved = allowed & reached
    chosen = low + jnp.min(jnp.where(resolved, pos, high[:, None]), axis=1)
    eigh_ok = (
        jnp.all(~valid | jnp.isfinite(values), axis=1)
        & jnp.all(jnp.isfinite(directions), axis=(-2, -1))
    )
    return jnp.where(eigh_ok, chosen, -1)


def balanced_tail(factor, poles2, active, counts, transfer, *, far, kept, matmul, eigens,
                  matrix_sharding=None, multiplet_tol=1.e-6, exterior=None):
    """Keep low poles and Galerkin-project the separated tail onto its balanced states.

    Each row of counts has the number of low, high and requested high poles. A
    zero request passes that parent's whole model through. With A_j=b_j/sqrt(2Ω_j)
    and D_j=Ω_j−L, X_ij=(A†A)_ij/(D_i+D_j) is both Gramians of the collocated
    positive resolvent. Its leading states minimize the lost integrated response
    to all spatial inputs. The 2·sum(discarded eigenvalues) bound covers the
    change to this fitted positive branch throughout Re(z) ≤ L. With an exterior
    interval the joint charge covariance chooses the basis and the reported upper
    bound uses the parent static trace. Frequencies use Ry.
    """
    low, high, requested = counts.T
    rank = jnp.arange(far)[None, :]
    axes = jnp.arange(factor.shape[-1])[None, :]
    a, omega, directions, descending, valid, gap, _ = _tail_eigenspace(
        factor, poles2, counts, transfer, far=far, matmul=matmul, eigen=eigens[0],
        matrix_sharding=matrix_sharding, multiplet_tol=multiplet_tol, exterior=exterior)
    # An exactly tied spatial multiplet has no preferred partial basis. Close
    # the requested prefix downwards. If there is no split, keep this parent.
    boundary = gap & (rank < requested[:, None])
    keep = jnp.max(jnp.where(boundary, rank + 1, 0), axis=-1)
    slots = jnp.arange(kept)[None, :]
    take = jnp.broadcast_to(far - 1 - slots, (len(low), kept))
    v = _matrix_take_columns(directions, take, matrix_sharding)
    on = slots < keep[:, None]
    v = jnp.where(on[:, None, :], v, 0)
    projected = matmul(v, omega[:, :, None] * v, transa='C')
    above = 2 * (1 + jnp.max(omega, axis=1))
    spread_k = 1.0 + jnp.arange(kept, dtype=above.dtype) / float(max(kept, 1))
    projected += jnp.eye(kept) * ((~on) * (above[:, None] * spread_k[None, :]))[:, None, :]
    xbox, rotation = eigens[1](herm(projected))
    high_factor = matmul(matmul(a, v), rotation) * jnp.sqrt(2 * xbox)[:, None, :]
    # Return the original carrier so a parent with an indivisible boundary can
    # pass through. The constructor crops after reading the small output census.
    high_index = jnp.clip(axes - low[:, None], 0, kept - 1)
    lifted = _matrix_take_columns(high_factor, high_index, matrix_sharding)
    # The projected positive frequency must remain positive before it is squared.
    high_poles = jnp.take_along_axis(jnp.where(xbox > 0, xbox**2, jnp.nan), high_index, axis=1)
    replace = (keep[:, None] > 0) & (axes >= low[:, None])
    live = jnp.where(replace, axes < (low + keep)[:, None], active)
    b = jnp.where(live[:, None, :], jnp.where(replace[:, None, :], lifted, factor), 0)
    w = jnp.where(live, jnp.where(replace, high_poles, poles2), 1)
    omitted = valid & (rank >= keep[:, None])
    bound = jnp.where(keep > 0, 2 * jnp.sum(jnp.where(omitted, jnp.maximum(descending, 0), 0), axis=1), 0.)
    if exterior is not None:
        # Either passive resolvent is bounded by tr(A D^-1 A†) for Re(s)>=0;
        # the compressed static charge matrix is dominated by the original.
        # The balanced discarded-Hankel bound requires its own eigenbasis.
        d = jnp.where(valid, omega - transfer, 1)
        static_trace = jnp.sum(jnp.sum(abs(a)**2, axis=1) / d, axis=1)
        bound = jnp.where(keep > 0, 2 * static_trace, 0.)
    eigh_ok = (
        jnp.all(jnp.isfinite(descending), axis=-1)
        & jnp.all(jnp.isfinite(directions), axis=(-2, -1))
        & jnp.all(jnp.isfinite(xbox), axis=-1)
        & jnp.all(jnp.isfinite(rotation), axis=(-2, -1))
        & jnp.all(jnp.isfinite(b), axis=(-2, -1))
    )
    bound = jnp.where(eigh_ok, bound, jnp.nan)
    return b, w, live, bound


@lru_cache(maxsize=None)
def _program(mesh, far, kept, local, plans, room_key, tolerance, exterior=None):
    from distrib_la import checked_local_eigh
    from gw.tangential_execution import face_matmul, face_program
    from gw.tangential_local import BATCH, _mm

    sharding = None if local else NamedSharding(mesh, P(None, 'x', 'y'))
    eigens = (checked_local_eigh, checked_local_eigh) if local else tuple(p.batched for p in plans)
    core = partial(balanced_tail, far=far, kept=kept, matmul=_mm if local else face_matmul(mesh),
                   eigens=eigens, matrix_sharding=sharding, multiplet_tol=tolerance, exterior=exterior)
    if local:
        return jax.jit(jax.shard_map(core, mesh=mesh, in_specs=(P(BATCH),)*4 + (P(),),
                                      out_specs=P(BATCH), check_vma=False))
    return face_program(core, mesh, outputs='mixed')


def reduce_tail_round(model, poles, active, recipe, *, target, mesh, local, budget, row, column_extent):
    """Use the current constructor's q-local or distributed matrix layout; preserve it."""
    from common.units import RYD_TO_EV
    from gw.tangential_execution import compiled_for, face_compiled, plan_room, price_round
    from gw.tangential_local import BATCH

    spec = recipe['tail_compression']
    totals = np.sum(active, axis=-1)
    low = np.sum(active & (poles <= (spec['cutoff_ev'] / RYD_TO_EV) ** 2), axis=-1)
    counts = projection_counts(totals, low, target)
    _, high, requested = counts.T
    if not np.any(requested):
        return model, (poles, active), np.zeros(len(low))
    far = int(column_extent(int(np.max(np.where(requested > 0, high, 0)))))
    kept = int(column_extent(int(requested.max())))
    from common.collectives import device_put_process_local
    owned = NamedSharding(mesh, P(BATCH) if local else P())
    counts = device_put_process_local(counts, owned)
    limit = device_put_process_local(spec['transfer_ev'] / RYD_TO_EV, NamedSharding(mesh, P()))
    args = (*model, counts, limit)
    plans = tuple(budget.eigenplan(n) for n in (far, kept))
    exterior = _exterior_parameters(spec, recipe.get('eta_ev'), RYD_TO_EV)
    program = _program(mesh, far, kept, local, plans, plan_room(plans[0]), recipe['multiplet_relative_tolerance'], exterior)
    if local:
        executable = compiled_for(program, args)
        run = executable
    else:
        key = ('positive_tail', far, kept, plan_room(plans[0]), exterior)
        executable, run = face_compiled(key, plans[0].budget_bytes, lambda _: program, args)
    price_round(executable, mesh, budget.ledger.price(row), whole=local)
    b, w, live, bound = run(*args)
    rep = NamedSharding(mesh, P())
    energy, mask, bound = jax.device_get(
        tuple(device_put_process_local(a, rep) for a in (w, live, bound)))
    if not np.isfinite(bound).all() or not np.isfinite(energy[mask]).all() or np.any(energy[mask] <= 0):
        raise ValueError('Nonfinite or nonpositive separated-tail eigenresult')
    return (b, w, live), (energy, mask), bound

@lru_cache(maxsize=None)
def _trace_program(mesh, far, local, plan, room_key, tolerance, fraction, exterior=None):
    from distrib_la import checked_local_eigh
    from gw.tangential_execution import face_matmul, face_program
    from gw.tangential_local import BATCH, _mm

    sharding = None if local else NamedSharding(mesh, P(None, 'x', 'y'))
    core = partial(_trace_rank, far=far, matmul=_mm if local else face_matmul(mesh),
                   eigen=checked_local_eigh if local else plan.batched, matrix_sharding=sharding,
                   multiplet_tol=tolerance, trace_fraction=fraction, exterior=exterior)
    if local:
        return jax.jit(jax.shard_map(core, mesh=mesh, in_specs=(P(BATCH),)*3 + (P(),),
                                     out_specs=P(BATCH), check_vma=False))
    return face_program(core, mesh, outputs='scalars')


def required_tail_counts(model, poles, active, recipe, *, mesh, local, budget, row, column_extent):
    """Return one integer per q. No eigenvectors or dense matrices leave the devices."""
    from common.units import RYD_TO_EV
    from gw.tangential_execution import compiled_for, face_compiled, plan_room, price_round
    from gw.tangential_local import BATCH

    spec = recipe['tail_compression']
    total = active.sum(axis=1)
    low = np.sum(active & (poles <= (spec['cutoff_ev'] / RYD_TO_EV)**2), axis=1)
    high = total - low
    if not np.any(high):
        return total
    far = int(column_extent(int(high.max())))
    plan = budget.eigenplan(far)
    from common.collectives import device_put_process_local
    owned = NamedSharding(mesh, P(BATCH) if local else P())
    rep = NamedSharding(mesh, P())
    counts = device_put_process_local(np.stack((low, high, high), axis=1), owned)
    args = (model[0], model[1], counts, device_put_process_local(spec['transfer_ev'] / RYD_TO_EV, rep))
    tol, fraction = recipe['multiplet_relative_tolerance'], spec['trace_fraction']
    exterior = _exterior_parameters(spec, recipe.get('eta_ev'), RYD_TO_EV)
    program = _trace_program(mesh, far, local, plan, plan_room(plan), tol, fraction, exterior)
    if local:
        executable = compiled_for(program, args)
        run = executable
    else:
        key = ('far_trace_rank', far, plan_room(plan), tol, fraction, exterior)
        executable, run = face_compiled(key, plan.budget_bytes, lambda _: program, args)
    price_round(executable, mesh, budget.ledger.price(row), whole=local)
    width = np.asarray(jax.device_get(device_put_process_local(run(*args), rep)), dtype=int)
    if np.any((width < low) | (width > total)):
        raise ValueError("Far trace rank fell outside the physical pole range")
    return width


def trim_gauge(full_ids, grid, samples, measured, roots, threshold):
    """Certify the ordinary transpose only at physical TRIM, in the actual input basis."""
    samples = set(map(int, samples))
    by_q = {}
    for row in measured or ():
        by_q.setdefault((int(row['q_parent']), int(row['q_full'])), {})[int(row['sample'])] = row
    out = {}
    for q, full in enumerate(full_ids):
        cell = np.unravel_index(int(full), grid)
        if any(2*i % n != 0 for i, n in zip(cell, grid)):
            continue
        fields = by_q.get((q, int(full)), {})
        records = [fields[i] for i in sorted(samples.intersection(fields))]
        root = (roots or {}).get(str(q))
        peak = max((max(r['Wc'], r['dWc_ds']) for r in records), default=None)
        finite = all(np.isfinite(r[k]) for r in records for k in ('Wc', 'dWc_ds'))
        use = (root is not None and np.isfinite(root) and root <= threshold and
               samples == set(fields) and peak is not None and finite and peak <= threshold)
        out[q] = dict(applied=bool(use), q_full=int(full), samples=len(records),
                      expected=len(samples), coulomb_root_relative=root,
                      maximum_input_relative=peak, threshold=threshold)
    return out


@lru_cache(maxsize=None)
def _real_trim_program(mesh, local, width):
    from gw.tangential_local import BATCH
    face = NamedSharding(mesh, P(None, 'x', 'y'))
    rep = NamedSharding(mesh, P())

    def core(factor, poles, active, which):
        # b=x+iy gives (bb†+(bb†)^T)/2 = xx^T+yy^T.  Keep both real
        # directions at the original pole. The other q's complex residues pass through.
        cols = jnp.arange(width)[None, :]
        index = jnp.where(which[:, None], cols // 2, cols)
        gather = jnp.minimum(index, poles.shape[-1]-1)
        live = (index < poles.shape[-1]) & jnp.take_along_axis(active, gather, 1)
        b = _matrix_take_columns(factor, gather, None if local else face)
        pair = jnp.where((cols % 2)[:, None, :] == 0, b.real, b.imag)
        b = jnp.where(which[:, None, None], pair, b)
        p = jnp.take_along_axis(poles, gather, 1)
        return jnp.where(live[:, None, :], b, 0), jnp.where(live, p, 1), live
    if local:
        return jax.jit(jax.shard_map(core, mesh=mesh, in_specs=(P(BATCH),)*4,
                                     out_specs=P(BATCH), check_vma=False))
    return jax.jit(core, out_shardings=(face, rep, rep))


def close_trim_round(model, poles, active, which, *, mesh, local, budget, row, column_extent):
    from gw.tangential_execution import compiled_for, price_round
    from gw.tangential_local import BATCH
    if not np.any(which):
        return model, (poles, active)
    width = column_extent(int(np.max(active.sum(axis=1) * np.where(which, 2, 1))))
    from common.collectives import device_put_process_local
    flags = device_put_process_local(np.asarray(which), NamedSharding(mesh, P(BATCH) if local else P()))
    args = (*model, flags)
    exe = compiled_for(_real_trim_program(mesh, local, width), args)
    price_round(exe, mesh, budget.ledger.price(row), whole=local)
    result = exe(*args)
    rep = NamedSharding(mesh, P())
    vectors = jax.device_get(tuple(device_put_process_local(a, rep) for a in result[1:]))
    return result, vectors


@lru_cache(maxsize=None)
def _reciprocity_program(mesh, local):
    """Measure delivered W and dW/ds at one held node at a time, retaining only scalars."""
    from gw.tangential_execution import face_matmul
    from gw.tangential_gates import transpose_defect
    from gw.tangential_local import BATCH, _mm
    matmul = _mm if local else face_matmul(mesh)

    def core(factor, poles, active, nodes):
        def sample(z):
            weight = jnp.where(active, 1 / (z*z-poles), 0)
            def defect(coeff):
                return transpose_defect(
                    matmul(factor*coeff[:, None, :], factor, transb='C'),
                    mesh=None if local else mesh)
            return jnp.stack((defect(weight), defect(-weight**2)), axis=-1)
        return jnp.swapaxes(jax.lax.map(sample, nodes), 0, 1)
    if local:
        return jax.jit(jax.shard_map(core, mesh=mesh, in_specs=(P(BATCH),)*3+(P(),),
                                     out_specs=P(BATCH), check_vma=False))
    return jax.jit(core, out_shardings=NamedSharding(mesh, P()))


def tail_reciprocity_round(model, nodes, *, mesh, local, budget, row):
    """Return per-q [held sample, W or derivative] reciprocity defects of the delivered model."""
    from gw.tangential_execution import compiled_for, price_round

    from common.collectives import device_put_process_local
    replicated = NamedSharding(mesh, P())
    args = (*model, device_put_process_local(np.asarray(nodes, np.complex128), replicated))
    exe = compiled_for(_reciprocity_program(mesh, local), args)
    price_round(exe, mesh, budget.ledger.price(row), whole=local)
    return np.asarray(jax.device_get(device_put_process_local(exe(*args), replicated)))
