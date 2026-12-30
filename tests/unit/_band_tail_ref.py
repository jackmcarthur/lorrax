"""Consolidated single-device pure-math reference oracles for ``gw.band_tail_fields`` unit tests.

Provides an independent, unoptimized 15-channel implementation of:
- :func:`reference_constant_field_rows`
- :func:`reference_right_factors`
- :func:`reference_pull_block` / :func:`reference_pulled_tables`
- :func:`reference_fold_constant` / :func:`reference_pull_and_fold`

Used across band-tail unit tests to validate Arch P-G distributed G-space & plane-block kernels.
"""
from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from gw import band_tail_fields as btf, band_tail_moments as btm


class RefOrbitalSet(NamedTuple):
    """Single-device reference orbital set: dense R-space tables, constant rows, atomic kernels."""

    theta: jax.Array                    # (N_LEFT, N_ORB, n_r)
    constant: jax.Array                 # (3, n_r)
    kernel: jax.Array | None            # (3, n_at, r, r)


class RefPulled(NamedTuple):
    """Single-device reference pull accumulator: 106-row R-space table and atomic kernels."""

    table: jax.Array                    # (106, n_r): [t0(1), t1(5), t2(25), t3(75)]
    kernel: jax.Array | None            # (3, n_at, r, r)


def _first_and_taper_np(grid, g_cart, long_waves: float):
    grid_t = tuple(int(n) for n in grid)
    gc = np.asarray(g_cart, dtype=np.float64).reshape(3, *grid_t)
    q2 = np.sum(gc * gc, axis=0)
    first = np.stack([q2 + 0j, np.ones(grid_t, dtype=np.complex128), *(-2j * gc[a] for a in range(3))])
    lw = max(float(long_waves), np.finfo(np.float64).tiny)
    w = np.cos(0.5 * np.pi * np.clip((np.sqrt(q2) / lw - 0.7) / 0.3, 0.0, 1.0)) ** 2
    return grid_t, first, w


def reference_constant_field_rows(theta, kernel, atoms: btf.Atoms | None, g_cart, *, grid, long_waves: float):
    """Independent pure-math constant-field residual ``c (3, n_r)`` low-passed below ``long_waves``."""
    grid_t, first, w = _first_and_taper_np(grid, g_cart, long_waves)
    n_r = int(np.prod(grid_t))
    th = np.asarray(theta, dtype=np.float64)
    t0, t1, t2 = th[0, 1].copy(), th[:, 1].copy(), th[:, 5].copy()
    if atoms is not None:
        bas = np.asarray(atoms.basis, dtype=np.float64)
        one = np.sum(bas, axis=1)
        atom_c = n_r * np.asarray(btm.spread(
            jnp.asarray(np.einsum("asr,parq,aq->pas", bas, np.asarray(kernel, dtype=np.float64), one)),
            atoms.cover,
        ))
        t0 = t0 + atom_c[0]
        t1[1] = t1[1] + atom_c[1]
        t2[1] = t2[1] + atom_c[2]
    fields_in = np.concatenate([t0[None], t1, t2], axis=0).reshape(1 + 2 * btm.N_LEFT, *grid_t)
    g_all = np.fft.fftn(fields_in, axes=(-3, -2, -1))
    cf = np.conj(first)
    g_out = w * np.stack([
        g_all[0],
        np.sum(cf * g_all[1:1 + btm.N_LEFT], axis=0),
        np.sum(cf * g_all[1 + btm.N_LEFT:], axis=0),
    ], axis=0)
    return jnp.asarray(np.fft.ifftn(g_out, axes=(-3, -2, -1)).real.reshape(3, n_r), dtype=jnp.float64)


def reference_right_factors(x, waves: btf.Waves, sets, atoms: btf.Atoms | None, plan):
    """Independent unoptimized 15-channel reference for ``M_kappa`` right factors ``(set, 4, b, n_G)``."""
    n_r = int(np.prod(plan.fft_grid))
    box = plan.scatter_to_compact(waves.second[:, None] * x[None], waves.index, compact_index=True)
    e2 = plan.compact_to_rbox(box, norm="forward").reshape(15, x.shape[0], n_r)
    e1 = [h * e2[j] for j, h in zip(btf._FIRST, btf._HALF)]
    c = None
    if atoms is not None:
        s = jnp.take(e1[1], atoms.index, axis=1)
        if waves.phase is not None:
            s = s * waves.phase[None]
        c = jnp.einsum("bas,asr->abr", jnp.concatenate([s.real, s.imag], axis=0), atoms.basis)
    left = [h * jnp.conj(waves.second[j]) for j, h in zip(btf._FIRST, btf._HALF)]
    out = []
    for theta, constant, kernel in sets:
        s0 = theta[0, 0] * e1[1]
        s1 = sum(theta[0, j] * e1[j] for j in range(btm.N_LEFT)) - constant[0] * e1[1]
        s2 = [sum(theta[i, j] * e1[j] for j in range(btm.N_LEFT)) for i in range(btm.N_LEFT)]
        s3 = [sum(theta[i, col] * e2[j] for j, col in enumerate(btm.SECOND_POWER))
              for i in range(btm.N_LEFT)]
        s2[1] = s2[1] - constant[1] * e1[1]
        s3[1] = s3[1] - constant[2] * e1[1]
        if c is not None:
            kc = jnp.einsum("tarq,abq->tabr", kernel, c)
            sp = jnp.einsum("tabr,asr->tbas", kc, atoms.basis)
            re, im = jnp.split(sp, 2, axis=1)
            sc = jax.lax.complex(re, im)
            if waves.phase is not None:
                sc = sc * jnp.conj(waves.phase)[None, None]
            u = n_r * btm.spread(sc, atoms.cover)
            s1 = s1 + u[0]
            s2[1] = s2[1] + u[1]
            s3[1] = s3[1] + u[2]
        y_all = jnp.stack([s0, s1, *s2, *s3], axis=0)
        g = btf._to_waves(y_all, waves, plan)
        out.append(jnp.stack([
            g[0], g[1],
            sum(left[i] * g[2 + i] for i in range(btm.N_LEFT)),
            sum(left[i] * g[2 + btm.N_LEFT + i] for i in range(btm.N_LEFT)),
        ], axis=0))
    return jnp.stack(out, axis=0)


def reference_pull_block(y, x, waves: btf.Waves, atoms: btf.Atoms | None, plan) -> RefPulled:
    """Independent unoptimized 15-channel reference for pull accumulation -> :class:`RefPulled`."""
    n_r, b = int(np.prod(plan.fft_grid)), int(x.shape[0])
    e2_box = plan.scatter_to_compact(waves.second[:, None] * x[None], waves.index, compact_index=True)
    e2 = plan.compact_to_rbox(e2_box, norm="forward").reshape(15, b, n_r)
    e1 = [h * e2[j] for j, h in zip(btf._FIRST, btf._HALF)]
    first = jnp.stack([h * waves.second[j] for j, h in zip(btf._FIRST, btf._HALF)])[:, None]
    t_in = jnp.concatenate([y[:2], first * y[2], first * y[3]], axis=0)
    t = plan.compact_to_rbox(
        plan.scatter_to_compact(t_in, waves.index, compact_index=True), norm="forward",
    ).reshape(12, b, n_r)
    t2, t3 = t[2:7], t[7:]

    def dot(a, b_arr):
        return jnp.sum(a.real * b_arr.real + a.imag * b_arr.imag, axis=0)

    rows = [
        dot(t[0], e1[1])[None],
        jnp.stack([dot(t[1], e1[j]) for j in range(btm.N_LEFT)], axis=0),
        jnp.stack([dot(t2[i], e1[j]) for i in range(btm.N_LEFT) for j in range(btm.N_LEFT)], axis=0),
        jnp.stack([dot(t3[i], e2[j]) for i in range(btm.N_LEFT)
                   for j in range(len(btm.SECOND_POWER))], axis=0),
    ]
    table = jnp.concatenate(rows, axis=0)
    kernel = None
    if atoms is not None:
        def _on(f_r):
            s = jnp.take(f_r, atoms.index, axis=1)
            if waves.phase is not None:
                s = s * waves.phase[None]
            return jnp.einsum("bas,asr->abr", jnp.concatenate([s.real, s.imag], axis=0), atoms.basis)

        c = _on(e1[1])
        zs = jnp.stack([_on(t[1]), _on(t2[1]), _on(t3[1])], axis=0)
        kernel = jnp.einsum("kabr,abq->karq", zs, c)
    return RefPulled(table, kernel)


def reference_pulled_tables(acc: RefPulled):
    """Unpack :class:`RefPulled` -> ``(table (2, 5, 16, n_r), constant (2, 3, n_r), kernel (2, 3, n_at, r, r))``."""
    n_r = int(acc.table.shape[1])
    half, first = jnp.asarray(btf._HALF)[:, None], np.asarray(btf._FIRST)
    base2 = 1 + btm.N_LEFT
    base3 = base2 + btm.N_LEFT * btm.N_LEFT
    t0, t1 = acc.table[0], acc.table[1:base2]
    t2 = acc.table[base2:base3].reshape(btm.N_LEFT, btm.N_LEFT, n_r)
    t3 = acc.table[base3:].reshape(btm.N_LEFT, len(btm.SECOND_POWER), n_r)
    value = jnp.zeros((btm.N_LEFT, btm.N_ORB, n_r)).at[:, btm.SECOND_POWER].set(t3)
    value = value.at[:, :btm.N_LEFT].add(t2).at[0, :btm.N_LEFT].add(t1).at[0, 0].add(t0)
    slope = jnp.zeros((btm.N_LEFT, btm.N_ORB, n_r)).at[:, :btm.N_LEFT].set(3.0 * half * t3[:, first])
    slope = slope.at[0, :btm.N_LEFT].add(2.0 * t2[1]).at[0, 0].add(t1[1])
    constant = -jnp.stack([
        jnp.stack([t1[1], t2[1, 1], t3[1, first[1]]]),
        jnp.stack([2.0 * t2[1, 1], 3.0 * t3[1, first[1]], jnp.zeros(n_r)]),
    ])
    kernel = (None if acc.kernel is None else jnp.stack([
        acc.kernel, jnp.stack([2.0 * acc.kernel[1], 3.0 * acc.kernel[2], 0.0 * acc.kernel[0]]),
    ]))
    return jnp.stack([value, slope]) / n_r, constant / n_r, kernel


def reference_fold_constant(table, constant, kernel, atoms: btf.Atoms | None, g_cart, *, grid, long_waves: float):
    """Independent unoptimized reference for constant-field folding (adjoint of :func:`reference_constant_field_rows`)."""
    grid_t, first, w = _first_and_taper_np(grid, g_cart, long_waves)
    n_r = int(np.prod(grid_t))
    c_np = np.asarray(constant, dtype=np.float64)
    n_e = int(c_np.shape[0])
    c_g = w * np.fft.fftn(c_np.reshape(n_e, 3, *grid_t), axes=(-3, -2, -1))
    c0_lp = np.fft.ifftn(c_g[:, 0], axes=(-3, -2, -1)).real.reshape(n_e, n_r)
    grad1 = np.fft.ifftn(first[None] * c_g[:, 1:2], axes=(-3, -2, -1)).real.reshape(n_e, btm.N_LEFT, n_r)
    grad2 = np.fft.ifftn(first[None] * c_g[:, 2:3], axes=(-3, -2, -1)).real.reshape(n_e, btm.N_LEFT, n_r)
    tab = np.asarray(table, dtype=np.float64).copy()
    tab[:, 0, 1] += c0_lp
    tab[:, :, 1] += grad1
    tab[:, :, 5] += grad2
    if atoms is None:
        return jnp.asarray(tab), None
    c_lp = np.stack([c0_lp, grad1[:, 1], grad2[:, 1]], axis=1)
    bas, idx = np.asarray(atoms.basis, dtype=np.float64), np.asarray(atoms.index, dtype=np.int32)
    a = n_r * np.einsum("asr,epas->epar", bas, c_lp[:, :, idx])
    one = np.einsum("epar,aq->eparq", a, np.sum(bas, axis=1))
    return jnp.asarray(tab), jnp.asarray(np.asarray(kernel, dtype=np.float64) + 0.5 * (one + np.swapaxes(one, -1, -2)))


def reference_pull_and_fold(y, x, waves: btf.Waves, atoms: btf.Atoms | None, plan, g_cart, *, grid, long_waves: float):
    """Combined :func:`reference_pull_block` -> :func:`reference_pulled_tables` -> :func:`reference_fold_constant`."""
    pb = reference_pull_block(y, x, waves, atoms, plan)
    return reference_fold_constant(*reference_pulled_tables(pb), atoms, g_cart, grid=grid, long_waves=long_waves)
