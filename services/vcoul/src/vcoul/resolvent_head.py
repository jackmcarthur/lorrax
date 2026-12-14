"""Scalar macroscopic completion of a microscopic resolvent and its actions.

The response contains the q-squared Cartesian coefficients Xi(s), dXi/ds
and physical moments Xi(z)=2 M1/z**2+2 M3/z**4+..., s=z**2.
Only the omitted macroscopic Coulomb line is restored here. Geometry and
quadrature come from the existing bare-kernel sample providers.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from vcoul.minibz import iter_minibz_photon_samples, slab_minibz_photon_cubature


def _pack_sym6(a: np.ndarray) -> np.ndarray:
    """Pack ``(..., 3, 3)`` tensors into 6 quadratic-form weights ``q^T a q``."""
    return np.ascontiguousarray(np.stack([
        a[..., 0, 0], a[..., 1, 1], a[..., 2, 2],
        a[..., 0, 1] + a[..., 1, 0],
        a[..., 0, 2] + a[..., 2, 0],
        a[..., 1, 2] + a[..., 2, 1],
    ], axis=0), dtype=np.complex128)


@lru_cache(maxsize=1)
def _get_chunk_fields_jax_kernel():
    import jax
    import jax.numpy as jnp

    @jax.jit
    def _kernel(q, v, weight, t6, d6, m1_6, m3_6):
        """Device-accelerated mini-BZ chunk accumulation for arbitrary 3x3 ``Xi(z)``."""
        q6 = jnp.stack([
            q[:, 0] * q[:, 0], q[:, 1] * q[:, 1], q[:, 2] * q[:, 2],
            q[:, 0] * q[:, 1], q[:, 0] * q[:, 2], q[:, 1] * q[:, 2],
        ], axis=1)
        polar = q6 @ t6
        dpol = q6 @ d6
        inv_den = 1.0 / (1.0 - v[:, None] * polar)
        wv2 = weight * (v * v)
        vc0 = jnp.sum(weight * v)
        wc = jnp.sum(wv2[:, None] * (polar * inv_den), axis=0)
        dwc = jnp.sum(wv2[:, None] * (dpol * (inv_den * inv_den)), axis=0)
        c1 = 2.0 * (q6 @ m1_6)
        c3 = 2.0 * (q6 @ m3_6)
        m1 = 0.5 * jnp.sum(wv2 * c1)
        m3 = 0.5 * jnp.sum(weight * (v * v * c3 + (v * v * v) * c1 * c1))
        return vc0, wc, dwc, m1, m3

    return _kernel


def _use_gpu_head_kernel() -> bool:
    try:
        import jax
        return bool(jax.config.jax_enable_x64 and jax.local_devices()[0].platform != "cpu")
    except Exception:
        return False


def _prepare_jax_response(response):
    import jax.numpy as jnp
    tensors = np.asarray(response['Xi'], np.complex128)
    derivatives = np.asarray(response['dXi_ds'], np.complex128)
    moments = response['moments']
    if tensors.ndim != 3 or tensors.shape[1:] != (3, 3) or derivatives.shape != tensors.shape:
        raise ValueError('scalar resolvent head needs Xi/dXi_ds with matching (nz,3,3) shapes')
    nz = int(tensors.shape[0])
    nz_pad = max(8, 1 << (nz - 1).bit_length()) if nz > 0 else 8
    t6 = np.zeros((6, nz_pad), dtype=np.complex128)
    d6 = np.zeros((6, nz_pad), dtype=np.complex128)
    if nz > 0:
        t6[:, :nz] = _pack_sym6(tensors)
        d6[:, :nz] = _pack_sym6(derivatives)
    m1_6 = _pack_sym6(np.asarray(moments['M1'], np.complex128))
    m3_6 = _pack_sym6(np.asarray(moments['M3'], np.complex128))
    return nz, jnp.asarray(t6), jnp.asarray(d6), jnp.asarray(m1_6), jnp.asarray(m3_6)


def _chunk_fields(q, v, weight, response):
    """Weighted sums of Wc, its exact s derivative and its first two moments."""
    tensors = np.asarray(response['Xi'], np.complex128)
    derivatives = np.asarray(response['dXi_ds'], np.complex128)
    moments = response['moments']
    if tensors.ndim != 3 or tensors.shape[1:] != (3, 3) or derivatives.shape != tensors.shape:
        raise ValueError('scalar resolvent head needs Xi/dXi_ds with matching (nz,3,3) shapes')
    qform = lambda a: np.einsum('qi,ij,qj->q', q, a, q, optimize=True)
    values, slopes = [], []
    for tensor, derivative in zip(tensors, derivatives):
        polar = qform(tensor)
        denominator = 1-v*polar
        # Correlation form avoids subtracting two large bare heads at high z.
        values.append(np.sum(weight*v*v*polar/denominator))
        slopes.append(np.sum(weight*v*v*qform(derivative)/denominator**2))
    c1, c3 = 2*qform(moments['M1']), 2*qform(moments['M3'])
    return dict(vc0=np.sum(weight*v), Wc=np.asarray(values),
        dWc_ds=np.asarray(slopes),
        M1=.5*np.sum(weight*v*v*c1),
        M3=.5*np.sum(weight*(v*v*c3+v**3*c1*c1)))


def scalar_resolvent_head(kernel, geometry, kgrid, response, *, analytic_sphere=False):
    """Complete and average a microscopic scalar-head resolvent.

    Parameters
    ----------
    kernel, geometry, kgrid
        Existing dimension-specific Coulomb kernel, authenticated geometry,
        and three integer k extents. Outputs are bare head units, without
        an additional cell-volume or k-point factor.
    response : mapping
        ``Xi``/``dXi_ds`` complex arrays (nz,3,3), and ``moments`` with
        (3,3) M1/M3 tensors in the existing CH**jB/2 convention.
    analytic_sphere : bool
        The bulk analytic-sphere extension is not represented by the sampled
        integrand and refuses; it is never silently replaced by a point rule.

    Returns
    -------
    dict
        Scalar ``vc0``, (nz,) Wc/dWc_ds, high-frequency M1/M3 and quadrature
        receipt. The inverse-frequency moment used by Sigma is different.
    """
    if analytic_sphere:
        raise ValueError('GATE scalar_resolvent_head_sphere: analytic-sphere response actions unavailable')
    dimension = int(kernel.sys_dim)
    if dimension == 2:
        from vcoul.slab_2d import Slab2D
        if not isinstance(kernel, Slab2D):
            raise TypeError(
                "scalar_resolvent_head needs a Slab2D kernel for sys_dim == 2")
        base_kernel = kernel if type(kernel) is Slab2D else Slab2D()
        # The same authenticated 16/24/32 WS/Duffy ladder as q0_average.
        receipt = slab_minibz_photon_cubature(base_kernel, geometry, kgrid)
        ladder = []
        for chunk in receipt.chunks:
            count = int(chunk.physical_count)
            weight = np.asarray(chunk.sample_weight[:count])
            fields = _chunk_fields(np.asarray(chunk.q_cart[:count]),
                np.asarray(chunk.D_raw[:count,0,0]), weight, response)
            measure = float(weight.sum())
            if not np.isfinite(measure) or measure <= 0:
                raise ValueError('GATE scalar_resolvent_head_measure: positive finite quadrature required')
            ladder.append({name: value/measure for name,value in fields.items()})
        # Reuse the scalar owner's mandatory convergence rule for every
        # response action, not only its bare/value component.
        for name in ('Wc','dWc_ds','M1','M3'):
            width = np.size(ladder[-1][name])
            for slot in range(width):
                rows = [(order, row['vc0'], np.ravel(row[name])[slot])
                        for order,row in zip(receipt.orders,ladder)]
                kernel._require_q0_ladder_converged(receipt, rows)
        result = ladder[-1]
        rule = dict(method=receipt.method, orders=list(receipt.orders),
                    counts=list(receipt.physical_counts))
    elif dimension == 3:
        totals, counts = {}, {}
        if _use_gpu_head_kernel():
            chunk_kernel = _get_chunk_fields_jax_kernel()
            nz, t6, d6, m1_6, m3_6 = _prepare_jax_response(response)
            for rep, _start, _stop, q, raw, count, weight, _analytic in iter_minibz_photon_samples(
                    kernel, geometry, kgrid, method='auto', analytic_sphere=False):
                vals = chunk_kernel(
                    q, np.ascontiguousarray(raw[:, 0, 0]), weight, t6, d6, m1_6, m3_6)
                if rep not in totals:
                    totals[rep], counts[rep] = vals, count
                else:
                    totals[rep] = tuple(a + b for a, b in zip(totals[rep], vals))
                    counts[rep] += count
            reps = sorted(totals)
            names = ('vc0', 'Wc', 'dWc_ds', 'M1', 'M3')
            host_reps = {rep: tuple(np.asarray(v) for v in totals[rep]) for rep in reps}
            result = {}
            for idx, name in enumerate(names):
                arr = np.mean([host_reps[rep][idx] / counts[rep] for rep in reps], axis=0)
                result[name] = arr[:nz] if name in ('Wc', 'dWc_ds') else arr
        else:
            for rep, _start, _stop, q, raw, count, weight, _analytic in iter_minibz_photon_samples(
                    kernel, geometry, kgrid, method='auto', analytic_sphere=False):
                fields = _chunk_fields(q[:count], raw[:count,0,0], weight[:count], response)
                if rep not in totals:
                    totals[rep],counts[rep] = fields,count
                else:
                    totals[rep] = {name: totals[rep][name]+value for name,value in fields.items()}
                    counts[rep] += count
            result = {name: np.mean([row[name]/counts[rep] for rep,row in totals.items()],axis=0)
                      for name in totals[0]}
        rule = dict(method='existing bulk auto sampler; fixed rep+0 seeds', replicates=len(totals),
                    samples=[counts[rep] for rep in sorted(counts)])
    else:
        raise ValueError('GATE scalar_resolvent_head_dimension: finite-q 2D/3D head required')
    if not all(np.all(np.isfinite(value)) for value in result.values()):
        raise ValueError('GATE scalar_resolvent_head_nonfinite: all response actions must be finite')
    rule.update(kgrid=list(map(int,kgrid)),cell_volume=float(geometry.cell_volume),
                reciprocal_lattice_rows=np.asarray(geometry.bvec).tolist())
    return dict(result,quadrature=rule)
