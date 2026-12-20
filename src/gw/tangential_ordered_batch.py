"""Project complete ordered positive branches on their q-owning devices."""

from functools import lru_cache, partial

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec as P

from common.units import RYD_TO_EV
from gw.tangential_local import BATCH, _mm
from gw.tangential_ordered_tail import (
    _optical_metric,
    _paired_exterior_metric,
    _ritz,
    _splice,
    _whole_prefix,
)


def _pow2_bucket(v: int, cap: int, column_extent=None) -> int:
    """Snap a local ordered-tail extent to a power of 2 (floor 8), clamped to ``cap`` when ``v <= cap``."""
    n = max(1, int(v))
    cap_i = max(1, int(cap))
    p2 = 8 if n <= 8 else (1 << (n - 1).bit_length())
    if n <= cap_i:
        return min(p2, cap_i)
    return int(column_extent(p2)) if column_extent is not None else p2


@lru_cache(maxsize=None)
def _program(mesh, extents, plans):
    from distrib_la import checked_local_eigh

    del plans
    far, complement, kept, width = extents
    optical, exterior, ritz = (
        partial(fn, matmul=_mm, eigh=checked_local_eigh, face=None)
        for fn in (_optical_metric, _paired_exterior_metric, _ritz)
    )

    def single(b, p2, counts, limits):
        total, low, nopt, nextra = counts
        high = total - low
        index = jnp.minimum(low + jnp.arange(far), total - 1)
        a, raw, t, opt_spectrum, v, opt_ok = optical(
            b[None], jnp.sqrt(jnp.maximum(p2, 0)), index, high, limits[0]
        )
        ci = jnp.clip(far - 1 - nopt - jnp.arange(complement), 0, far - 1)
        c, ext_spectrum, u, ext_ok = exterior(raw, t, v, ci, high - nopt, limits)
        oi = jnp.maximum(0, far - 1 - jnp.arange(kept))
        ei = jnp.clip(complement - 1 - (jnp.arange(kept) - nopt), 0, complement - 1)
        out, energies, ritz_ok = ritz(a, t, v, c, u, oi, ei, nopt, nextra)
        col = jnp.arange(width)
        active = col < low + nopt + nextra
        source = jnp.clip(col - low, 0, kept - 1)
        poles = jnp.where(
            col < low, p2[:width], jnp.where(active, energies[source] ** 2, 1.0)
        )
        (spliced,) = _splice(
            b[None, :, :width], out, low, low + nopt + nextra, face=None
        )
        ok = (
            opt_ok
            & ext_ok
            & ritz_ok
            & jnp.all(jnp.isfinite(spliced))
            & jnp.all(jnp.isfinite(poles))
        )
        return spliced[0], poles, active, opt_spectrum[0], ext_spectrum[0], energies, ok

    def local(b, p2, counts, limits):
        # Parent rounds contain one q per physical device.
        fields = single(b[0], p2[0], counts[0], limits)
        return tuple(a[None] for a in fields)

    return jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(P(BATCH),) * 3 + (P(),),
            out_specs=P(BATCH),
            check_vma=False,
        )
    )


def project_local(
    model, counts, ids, *, window, tolerance, mesh, budget, column_extent
):
    """Return the full validated common-width child round, or defer a passthrough to the face path."""
    from common.collectives import device_put_process_local
    from gw.tangential_execution import compiled_for, price_round

    rep = NamedSharding(mesh, P())
    energies = np.asarray(jax.device_get(device_put_process_local(model[1], rep)))
    nreal = len(ids)
    if (
        nreal != mesh.size
        or model[0].shape[-1] < column_extent(window.target)
        or min(counts) <= window.target
    ):
        return None
    if energies.shape[0] != mesh.size:
        raise ValueError(
            "Ordered local projection requires exactly one complete q per mesh device"
        )
    totals = np.asarray(counts)
    cols = np.arange(energies.shape[1])
    on = cols[None, :] < totals[:, None]
    if (
        np.any(~np.isfinite(energies[on]))
        or np.any(energies[on] <= 0)
        or np.any((np.diff(energies, axis=1) < 0) & on[:, 1:])
    ):
        raise ValueError("Ordered tail requires positive sorted finite physical poles")
    low = np.sum(on & (energies <= (window.cutoff_ev / RYD_TO_EV) ** 2), axis=1)
    if np.any(low > window.n_centroids):
        raise ValueError("Copied low poles exhaust the signed optical capacity")
    high = totals - low
    opt = window.n_centroids - low
    extra = np.full_like(opt, window.target - window.n_centroids)
    width = int(column_extent(window.target))
    sizes = tuple(
        _pow2_bucket(int(v.max()), width, column_extent)
        for v in (high, high - opt, opt + extra)
    )
    counts_dev = device_put_process_local(
        np.stack((totals, low, opt, extra), axis=1), NamedSharding(mesh, P(BATCH))
    )
    limits = device_put_process_local(
        np.array(
            [
                window.transfer_ev,
                window.particle_end_ev,
                window.hole_end_ev,
                window.eta_ev,
            ]
        )
        / RYD_TO_EV,
        rep,
    )
    plans = tuple(budget.eigenplan(n) for n in sizes)
    args = (*model[:2], counts_dev, limits)
    program = _program(mesh, (*sizes, width), plans)
    executable = compiled_for(program, args)
    budget.live((*model, counts_dev, limits), eigen_sides=sizes)
    price_round(
        executable, mesh, budget.ledger.price(budget.ledger.entries[-1]), whole=True
    )
    b, p, a, os, es, ritz, ok = executable(*args)
    os, es, ritz, ok = jax.device_get(
        tuple(device_put_process_local(x, rep) for x in (os, es, ritz, ok))
    )
    if (
        not bool(np.all(np.asarray(ok, dtype=bool)))
        or not np.isfinite(os).all()
        or not np.isfinite(es).all()
    ):
        raise ValueError(
            "Ordered local tail projection returned nonfinite eigenpairs or factors"
        )
    info = []
    for slot, q in enumerate(ids):
        # A smaller optical prefix changes the exterior complement. Recompute that round
        # through the original per-q projection, which resolves both whole prefixes.
        # Use the individual face carrier for the original gap convention.
        far = int(column_extent(int(high[slot])))
        nopt = _whole_prefix(
            os[slot, ::-1][: high[slot]], int(opt[slot]), tolerance=tolerance, far=far
        )
        if nopt != opt[slot]:
            return None
        n_ext = _whole_prefix(
            es[slot, ::-1][: high[slot] - opt[slot]],
            int(extra[slot]),
            tolerance=tolerance,
            far=far,
        )
        if n_ext != extra[slot]:
            return None
        physical = ritz[slot, : nopt + n_ext]
        if not np.isfinite(physical).all() or physical.min() < np.sqrt(
            energies[slot, low[slot]]
        ) * (1.0 - 1.0e-10):
            raise ValueError(
                "Ordered far Ritz frequencies left the physical positive support"
            )
        info.append(
            dict(
                parent_count=int(totals[slot]),
                copied_low=int(low[slot]),
                optical_cap=window.n_centroids,
                target=window.target,
                exterior_metric="retarded_advanced",
                projected=True,
                optical_far=nopt,
                exterior_far=n_ext,
                delivered_count=window.target,
            )
        )
    return (b, p, a), info
