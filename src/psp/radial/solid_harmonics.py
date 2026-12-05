"""
psp/solid_harmonics.py — QE-convention solid harmonics as Cartesian polynomials.

Separated into its own module to avoid circular imports between
dft_operators and vnl_ops.
"""
from __future__ import annotations

import jax
import jax.numpy as jnp


def solid_harmonics_jax(l: int, K_cart: jax.Array) -> jax.Array:
    """Solid harmonics S_lm(x,y,z) = r^l Y_lm(r-hat) in QE convention.

    Pure polynomials in K_cart — no trig, no sqrt, no singularities.
    Perfectly smooth everywhere including K=0.  Autodiff-friendly.

    Returns (2l+1, nG) matching the QE ordering [m=0, 1c, 1s, 2c, 2s, ...].
    Supports l = 0, 1, 2, 3.
    """
    x = K_cart[:, 0]
    y = K_cart[:, 1]
    z = K_cart[:, 2]
    fpi = 4.0 * jnp.pi

    if l == 0:
        return jnp.stack([jnp.ones_like(x) / jnp.sqrt(fpi)], axis=0)

    elif l == 1:
        c = jnp.sqrt(3.0 / fpi)
        return jnp.stack([c * z, -c * x, -c * y], axis=0)

    elif l == 2:
        c2 = jnp.sqrt(5.0 / fpi)
        c2s3 = c2 * jnp.sqrt(3.0)
        return jnp.stack([
            c2 / 2.0 * (2 * z**2 - x**2 - y**2),
            -c2s3 * x * z,
            -c2s3 * y * z,
            c2s3 / 2.0 * (x**2 - y**2),
            c2s3 * x * y,
        ], axis=0)

    elif l == 3:
        c3 = jnp.sqrt(7.0 / fpi)
        s6 = jnp.sqrt(6.0)
        s10 = jnp.sqrt(10.0)
        s15 = jnp.sqrt(15.0)
        return jnp.stack([
            c3 / 2.0 * z * (2*z**2 - 3*x**2 - 3*y**2),
            -c3*s6/4.0 * x * (4*z**2 - x**2 - y**2),
            -c3*s6/4.0 * y * (4*z**2 - x**2 - y**2),
            c3*s15/2.0 * z * (x**2 - y**2),
            c3*s15 * x * y * z,
            -c3*s10/4.0 * x * (x**2 - 3*y**2),
            -c3*s10/4.0 * y * (3*x**2 - y**2),
        ], axis=0)

    else:
        raise NotImplementedError(f"solid_harmonics_jax: l={l} > 3 not implemented")


def all_solid_harmonics(K_cart: jax.Array, l_max: int = 3) -> jax.Array:
    """All solid harmonics l=0..l_max in one pass.  No Python branching.

    Returns (l_max+1, 2*l_max+1, nG) padded with zeros for m > 2l.
    Use S_all[l, :2*l+1, :] to get the harmonics for a given l.

    Pure JAX — no if/else on l, safe inside lax.scan/JIT.
    """
    if l_max > 3:
        # Same ceiling as solid_harmonics_jax; without this, l=4 rows were
        # silently all-zero and vnl_ops would have consumed a zero projector
        # for a g-channel pseudo (no such UPF exists in either staged set,
        # but a silent zero operator must not be reachable).
        raise NotImplementedError(
            f"all_solid_harmonics: l_max={l_max} > 3 not implemented")
    x = K_cart[:, 0]
    y = K_cart[:, 1]
    z = K_cart[:, 2]
    nG = K_cart.shape[0]
    dtype = K_cart.dtype
    fpi = 4.0 * jnp.pi
    mmax = 2 * l_max + 1

    S = jnp.zeros((l_max + 1, mmax, nG), dtype=dtype)

    # l=0
    S = S.at[0, 0].set(jnp.full((nG,), 1.0 / jnp.sqrt(fpi), dtype=dtype))

    if l_max >= 1:
        c1 = jnp.sqrt(3.0 / fpi)
        S = S.at[1, 0].set(c1 * z)
        S = S.at[1, 1].set(-c1 * x)
        S = S.at[1, 2].set(-c1 * y)

    if l_max >= 2:
        c2 = jnp.sqrt(5.0 / fpi)
        c2s3 = c2 * jnp.sqrt(3.0)
        x2 = x * x
        y2 = y * y
        z2 = z * z
        S = S.at[2, 0].set((0.5 * c2) * (2.0 * z2 - x2 - y2))
        S = S.at[2, 1].set(-c2s3 * x * z)
        S = S.at[2, 2].set(-c2s3 * y * z)
        S = S.at[2, 3].set((0.5 * c2s3) * (x2 - y2))
        S = S.at[2, 4].set(c2s3 * x * y)

    if l_max >= 3:
        c3 = jnp.sqrt(7.0 / fpi)
        s6 = jnp.sqrt(6.0); s10 = jnp.sqrt(10.0); s15 = jnp.sqrt(15.0)
        S = S.at[3, 0].set((0.5 * c3) * z * (2.0 * z2 - 3.0 * x2 - 3.0 * y2))
        S = S.at[3, 1].set((-0.25 * c3 * s6) * x * (4.0 * z2 - x2 - y2))
        S = S.at[3, 2].set((-0.25 * c3 * s6) * y * (4.0 * z2 - x2 - y2))
        S = S.at[3, 3].set((0.5 * c3 * s15) * z * (x2 - y2))
        S = S.at[3, 4].set((c3 * s15) * x * y * z)
        S = S.at[3, 5].set((-0.25 * c3 * s10) * x * (x2 - 3.0 * y2))
        S = S.at[3, 6].set((-0.25 * c3 * s10) * y * (3.0 * x2 - y2))

    return S


def all_solid_harmonics_and_grad(
    K_cart: jax.Array, l_max: int = 3
) -> tuple[jax.Array, jax.Array]:
    """Analytic solid harmonics ``S_lm(K)`` and Cartesian gradients ``dS_lm/dK_a``.

    Exact closed-form degree <= 3 polynomial formulas for ``l = 0..l_max``
    replacing per-channel ``jax.jvp`` loops.  Smooth everywhere including K = 0.

    Parameters
    ----------
    K_cart : (nG, 3) float
    l_max  : int <= 3

    Returns
    -------
    S  : (l_max + 1, 2*l_max + 1, nG)
    dS : (3, l_max + 1, 2*l_max + 1, nG)  with axis 0 = (dx, dy, dz)
    """
    if l_max > 3:
        raise NotImplementedError(
            f"all_solid_harmonics_and_grad: l_max={l_max} > 3 not implemented")
    x = K_cart[:, 0]
    y = K_cart[:, 1]
    z = K_cart[:, 2]
    nG = K_cart.shape[0]
    dtype = K_cart.dtype
    fpi = 4.0 * jnp.pi
    mmax = 2 * l_max + 1

    S = jnp.zeros((l_max + 1, mmax, nG), dtype=dtype)
    dS = jnp.zeros((3, l_max + 1, mmax, nG), dtype=dtype)

    # l = 0: S_00 = 1/sqrt(4pi), grad = 0
    S = S.at[0, 0].set(jnp.full((nG,), 1.0 / jnp.sqrt(fpi), dtype=dtype))

    if l_max >= 1:
        c1 = jnp.asarray(jnp.sqrt(3.0 / fpi), dtype=dtype)
        c1_vec = jnp.full((nG,), c1, dtype=dtype)
        S = S.at[1, 0].set(c1 * z)
        S = S.at[1, 1].set(-c1 * x)
        S = S.at[1, 2].set(-c1 * y)
        dS = dS.at[2, 1, 0].set(c1_vec)
        dS = dS.at[0, 1, 1].set(-c1_vec)
        dS = dS.at[1, 1, 2].set(-c1_vec)

    if l_max >= 2:
        c2 = jnp.asarray(jnp.sqrt(5.0 / fpi), dtype=dtype)
        c2s3 = c2 * jnp.sqrt(3.0)
        x2 = x * x
        y2 = y * y
        z2 = z * z
        xy = x * y
        xz = x * z
        yz = y * z

        S = S.at[2, 0].set((0.5 * c2) * (2.0 * z2 - x2 - y2))
        S = S.at[2, 1].set(-c2s3 * xz)
        S = S.at[2, 2].set(-c2s3 * yz)
        S = S.at[2, 3].set((0.5 * c2s3) * (x2 - y2))
        S = S.at[2, 4].set(c2s3 * xy)

        # m = 0: (c2/2)(2z^2 - x^2 - y^2)
        dS = dS.at[0, 2, 0].set(-c2 * x)
        dS = dS.at[1, 2, 0].set(-c2 * y)
        dS = dS.at[2, 2, 0].set((2.0 * c2) * z)
        # m = 1: -c2s3 x z
        dS = dS.at[0, 2, 1].set(-c2s3 * z)
        dS = dS.at[2, 2, 1].set(-c2s3 * x)
        # m = 2: -c2s3 y z
        dS = dS.at[1, 2, 2].set(-c2s3 * z)
        dS = dS.at[2, 2, 2].set(-c2s3 * y)
        # m = 3: (c2s3/2)(x^2 - y^2)
        dS = dS.at[0, 2, 3].set(c2s3 * x)
        dS = dS.at[1, 2, 3].set(-c2s3 * y)
        # m = 4: c2s3 x y
        dS = dS.at[0, 2, 4].set(c2s3 * y)
        dS = dS.at[1, 2, 4].set(c2s3 * x)

    if l_max >= 3:
        c3 = jnp.asarray(jnp.sqrt(7.0 / fpi), dtype=dtype)
        s6 = jnp.sqrt(6.0)
        s10 = jnp.sqrt(10.0)
        s15 = jnp.sqrt(15.0)
        a0 = 0.5 * c3
        a1 = -0.25 * c3 * s6
        a3 = 0.5 * c3 * s15
        a4 = c3 * s15
        a5 = -0.25 * c3 * s10

        S = S.at[3, 0].set(a0 * z * (2.0 * z2 - 3.0 * x2 - 3.0 * y2))
        S = S.at[3, 1].set(a1 * x * (4.0 * z2 - x2 - y2))
        S = S.at[3, 2].set(a1 * y * (4.0 * z2 - x2 - y2))
        S = S.at[3, 3].set(a3 * z * (x2 - y2))
        S = S.at[3, 4].set(a4 * xy * z)
        S = S.at[3, 5].set(a5 * x * (x2 - 3.0 * y2))
        S = S.at[3, 6].set(a5 * y * (3.0 * x2 - y2))

        # m = 0: a0 * (2z^3 - 3x^2 z - 3y^2 z)
        dS = dS.at[0, 3, 0].set((-6.0 * a0) * xz)
        dS = dS.at[1, 3, 0].set((-6.0 * a0) * yz)
        dS = dS.at[2, 3, 0].set((3.0 * a0) * (2.0 * z2 - x2 - y2))
        # m = 1: a1 * (4xz^2 - x^3 - xy^2)
        dS = dS.at[0, 3, 1].set(a1 * (4.0 * z2 - 3.0 * x2 - y2))
        dS = dS.at[1, 3, 1].set((-2.0 * a1) * xy)
        dS = dS.at[2, 3, 1].set((8.0 * a1) * xz)
        # m = 2: a1 * (4yz^2 - x^2 y - y^3)
        dS = dS.at[0, 3, 2].set((-2.0 * a1) * xy)
        dS = dS.at[1, 3, 2].set(a1 * (4.0 * z2 - x2 - 3.0 * y2))
        dS = dS.at[2, 3, 2].set((8.0 * a1) * yz)
        # m = 3: a3 * z * (x^2 - y^2)
        dS = dS.at[0, 3, 3].set((2.0 * a3) * xz)
        dS = dS.at[1, 3, 3].set((-2.0 * a3) * yz)
        dS = dS.at[2, 3, 3].set(a3 * (x2 - y2))
        # m = 4: a4 * x * y * z
        dS = dS.at[0, 3, 4].set(a4 * yz)
        dS = dS.at[1, 3, 4].set(a4 * xz)
        dS = dS.at[2, 3, 4].set(a4 * xy)
        # m = 5: a5 * (x^3 - 3 x y^2)
        dS = dS.at[0, 3, 5].set((3.0 * a5) * (x2 - y2))
        dS = dS.at[1, 3, 5].set((-6.0 * a5) * xy)
        # m = 6: a5 * (3 x^2 y - y^3)
        dS = dS.at[0, 3, 6].set((6.0 * a5) * xy)
        dS = dS.at[1, 3, 6].set((3.0 * a5) * (x2 - y2))

    return S, dS
