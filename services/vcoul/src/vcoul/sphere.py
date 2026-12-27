"""WHICH G are inside ``|q + G|² ≤ cutoff`` — the predicate, and nothing else.

One source of truth for the bare-Coulomb radius condition.  This module
answers "which G of the FFT box are in q's sphere"; it does NOT lay them
out.  That split is deliberate and it is where the service boundary falls:

* the RADIUS CONDITION is Coulomb physics — ``|q+G|²`` against a cutoff in
  Ry, computed through the same ``bvec`` every other kernel here uses.
  It belongs to vcoul.
* the PADDED SENTINEL LAYOUT (``ngkmax``, the Miller-``(nx/2, ny/2,
  nz/2)`` pad row, the flat-FFT index arithmetic) is a property of the
  FFT box, shared with ψ, and belongs to the ψ/ζ file-format contract —
  ``common.gvec_fft_box`` in lorrax.  A caller that wants the padded
  table calls this function and then pads.

So this module imports nothing but numpy, and the ``sys_dim`` parameter
the old ``compute_per_q_bare_coulomb_components`` carried simply does not
exist here: it was never read in that function's body (its docstring
described a 0-D contract the code did not implement), and a parameter
that changes nothing is worse than no parameter — every caller has to
decide what to pass.

The shared sphere is a strict superset of every per-q sphere — for any
G outside the shared sphere, ``|G| > √cutoff + |q_max|_cart`` so
``|q + G| ≥ |G| - |q_max|_cart > √cutoff`` at every q.
"""
from __future__ import annotations

import functools
import sys

import numpy as np

__all__ = [
    "fft_box_axes",
    "fft_box_g2",
    "fft_box_g_cart",
    "fft_box_miller",
    "bare_coulomb_sphere_mask",
    "bare_coulomb_sphere_indices",
]

_VALID_G_CART_LAYOUTS = ("channels_last", "channels_first", "flat_3n")


def _is_jax_tracer(x) -> bool:
    if x is None or "jax" not in sys.modules:
        return False
    import jax

    return isinstance(x, jax.core.Tracer)


def _fft_axis(n: int, *, xp):
    a = xp.arange(n, dtype=xp.float64)
    return xp.where(a < (n + 1) // 2, a, a - float(n))


def fft_box_axes(fft_grid, *, xp=np) -> tuple:
    """Signed integer FFT frequency axes in ``fftfreq`` order, float64.

    Returns a tuple of 1-D ``float64`` arrays matching ``fftfreq`` order
    (``[0, 1, ..., ceil(n/2)-1, -floor(n/2), ..., -1]``) for both even and
    odd axis sizes.  Works with both ``xp=np`` and ``xp=jnp``.
    """
    return tuple(_fft_axis(int(s), xp=xp) for s in fft_grid)


def _fft_box_g2_impl(nx: int, ny: int, nz: int, M, *, xp):
    fx, fy, fz = fft_box_axes((nx, ny, nz), xp=xp)
    g2_xy = (
        (M[0, 0] * (fx * fx))[:, None]
        + (M[1, 1] * (fy * fy))[None, :]
        + (M[0, 1] + M[1, 0]) * (fx[:, None] * fy[None, :])
    )
    g2 = (
        g2_xy[:, :, None]
        + (M[2, 2] * (fz * fz))[None, None, :]
        + ((M[0, 2] + M[2, 0]) * (fx[:, None] * fz[None, :]))[:, None, :]
        + ((M[1, 2] + M[2, 1]) * (fy[:, None] * fz[None, :]))[None, :, :]
    )
    return xp.maximum(g2, 0.0)


@functools.lru_cache(maxsize=16)
def _fft_box_g2_program(nx: int, ny: int, nz: int):
    import jax
    import jax.numpy as jnp

    def _run(M):
        return _fft_box_g2_impl(nx, ny, nz, M, xp=jnp)

    return jax.jit(_run)


def fft_box_g2(fft_grid, *, bdot=None, bvec=None, device: bool = False):
    """Compute ``|G|²`` on the ``(nx, ny, nz)`` FFT box via 1-D separable ``bdot``.

    Returns ``(nx, ny, nz)`` float64 clamped ``>= 0.0`` without materializing
    an ``(nx, ny, nz, 3)`` Cartesian buffer.  Pass either ``bdot`` ``(3, 3)``
    or ``bvec`` ``(3, 3)`` (rows = Cartesian reciprocal vectors in 1/bohr,
    from which ``bdot = bvec @ bvec.T``).  When ``device=True``, runs one
    cached JAX JIT per grid shape — or fuses directly with zero nested JIT
    when called inside ``@jax.jit`` on a JAX tracer.
    """
    if bdot is None and bvec is None:
        raise ValueError("fft_box_g2 requires either bdot or bvec")
    nx, ny, nz = (int(s) for s in fft_grid)
    src = bdot if bdot is not None else bvec
    if device or _is_jax_tracer(src):
        import jax
        import jax.numpy as jnp

        if bdot is not None:
            M = jnp.asarray(bdot, dtype=jnp.float64)
        else:
            B = jnp.asarray(bvec, dtype=jnp.float64)
            M = B @ B.T
        if isinstance(M, jax.core.Tracer):
            return _fft_box_g2_impl(nx, ny, nz, M, xp=jnp)
        return _fft_box_g2_program(nx, ny, nz)(M)
    if bdot is not None:
        M = np.asarray(bdot, dtype=np.float64)
    else:
        B = np.asarray(bvec, dtype=np.float64)
        M = B @ B.T
    return _fft_box_g2_impl(nx, ny, nz, M, xp=np)


def _fft_box_g_cart_impl(nx: int, ny: int, nz: int, B, *, layout: str, xp):
    fx, fy, fz = fft_box_axes((nx, ny, nz), xp=xp)
    if layout == "channels_last":
        return (
            fx[:, None, None, None] * B[0]
            + fy[None, :, None, None] * B[1]
            + fz[None, None, :, None] * B[2]
        )
    g = (
        B[0, :, None, None, None] * fx[None, :, None, None]
        + B[1, :, None, None, None] * fy[None, None, :, None]
        + B[2, :, None, None, None] * fz[None, None, None, :]
    )
    if layout == "flat_3n":
        return g.reshape(3, nx * ny * nz)
    return g


@functools.lru_cache(maxsize=16)
def _fft_box_g_cart_program(nx: int, ny: int, nz: int, layout: str):
    import jax
    import jax.numpy as jnp

    def _run(B):
        return _fft_box_g_cart_impl(nx, ny, nz, B, layout=layout, xp=jnp)

    return jax.jit(_run)


def fft_box_g_cart(
    fft_grid,
    bvec,
    *,
    device: bool = False,
    layout: str = "channels_last",
):
    """Build Cartesian ``G = fx*b1 + fy*b2 + fz*b3`` on the FFT box.

    ``bvec`` is ``(3, 3)`` float64 whose rows are Cartesian reciprocal
    lattice vectors in 1/bohr.  ``layout`` selects the output shape:
    ``"channels_last"`` ``(nx, ny, nz, 3)``, ``"channels_first"``
    ``(3, nx, ny, nz)``, or ``"flat_3n"`` ``(3, nx*ny*nz)``.  When
    ``device=True``, runs one cached JAX JIT per ``(nx, ny, nz, layout)``
    — or fuses directly with zero nested JIT when ``bvec`` is a JAX tracer.
    """
    if layout not in _VALID_G_CART_LAYOUTS:
        raise ValueError(
            f"fft_box_g_cart: unknown layout {layout!r}; "
            f"expected one of {_VALID_G_CART_LAYOUTS}"
        )
    nx, ny, nz = (int(s) for s in fft_grid)
    if device or _is_jax_tracer(bvec):
        import jax
        import jax.numpy as jnp

        B = jnp.asarray(bvec, dtype=jnp.float64)
        if isinstance(B, jax.core.Tracer):
            return _fft_box_g_cart_impl(nx, ny, nz, B, layout=layout, xp=jnp)
        return _fft_box_g_cart_program(nx, ny, nz, layout)(B)
    B = np.asarray(bvec, dtype=np.float64)
    return _fft_box_g_cart_impl(nx, ny, nz, B, layout=layout, xp=np)


def fft_box_miller(fft_grid):
    """Miller indices of every point of the FFT box, in fftfreq order.

    Returns ``(G_frac, G_int)`` — ``(n_rtot, 3)`` float64 and int32, where
    ``n_rtot = nx*ny*nz`` and row ``r`` is the G at flat index ``r``
    (C-order meshgrid over fftfreq axes).  The float copy exists because
    the ``|q+G|²`` arithmetic below needs it and rounding twice would be a
    second convention.
    """
    gx_f, gy_f, gz_f = fft_box_axes(fft_grid, xp=np)
    G_frac = np.stack(np.meshgrid(gx_f, gy_f, gz_f, indexing="ij"),
                      axis=-1).reshape(-1, 3)                 # (n_rtot, 3)
    G_int = np.rint(G_frac).astype(np.int32)                  # Miller ints
    return G_frac, G_int


_Q_CHUNK_SIZE = 16
_SPHERE_CHUNK_BYTES = 256 << 20


def _resolve_q_chunk_size(n_rtot: int, q_chunk_size: int = _Q_CHUNK_SIZE) -> int:
    """Cap q-chunk width so ``qG_cart`` + ``qG_norm2`` (32 B/elem) stay <= 256 MiB."""
    cap = max(1, int(q_chunk_size))
    byte_cap = max(1, int(_SPHERE_CHUNK_BYTES // max(1, 32 * max(1, int(n_rtot)))))
    return max(1, min(cap, byte_cap))


def _chunk_sphere_mask(q_cart_chunk, G_cart, cutoff: float) -> np.ndarray:
    """Evaluate ``|q + G|^2 <= cutoff`` for one q-chunk using precomputed Cartesian vectors."""
    qG_cart = q_cart_chunk[:, None, :] + G_cart[None, :, :]
    qG_norm2 = (
        qG_cart[..., 0] * qG_cart[..., 0]
        + qG_cart[..., 1] * qG_cart[..., 1]
        + qG_cart[..., 2] * qG_cart[..., 2]
    )
    return qG_norm2 <= cutoff


def bare_coulomb_sphere_mask(fft_grid, bvec, q_irr_frac, vcoul_cutoff_ry,
                             *, q_chunk_size: int = _Q_CHUNK_SIZE):
    """``(mask, G_int)`` — the predicate, evaluated for every (q, G).

    Parameters
    ----------
    fft_grid
        ``(nx, ny, nz)`` int.
    bvec
        ``(3, 3)`` Cartesian reciprocal lattice ROWS (bohr⁻¹, blat folded
        in).  A :class:`~vcoul.geometry.CoulombGeometry` caller passes
        ``geom.bvec``.
    q_irr_frac
        ``(n_q, 3)`` fractional q-vectors (BGW wrap convention — the
        writer divides BGW-wrapped integer q's by kgrid).
    vcoul_cutoff_ry
        Bare-Coulomb cutoff in Ry.

    Returns
    -------
    mask : ``(n_q, n_rtot)`` bool
        ``|q + G|² ≤ vcoul_cutoff_ry``.
    G_int : ``(n_rtot, 3)`` int32
        Miller indices, flat-FFT order, shared by every q.
    """
    bvec_f = np.asarray(bvec, dtype=np.float64)
    q_irr_frac = np.asarray(q_irr_frac, dtype=np.float64).reshape(-1, 3)
    _, G_int = fft_box_miller(fft_grid)

    n_q = int(q_irr_frac.shape[0])
    n_rtot = int(G_int.shape[0])
    mask = np.empty((n_q, n_rtot), dtype=bool)
    if n_q == 0:
        return mask, G_int

    chunk = _resolve_q_chunk_size(n_rtot, q_chunk_size)
    cutoff = float(vcoul_cutoff_ry)
    G_cart = fft_box_g_cart(fft_grid, bvec_f, device=False, layout="channels_last").reshape(-1, 3)
    q_cart = q_irr_frac @ bvec_f                                # (n_q, 3)
    for q0 in range(0, n_q, chunk):
        q1 = min(q0 + chunk, n_q)
        mask[q0:q1] = _chunk_sphere_mask(q_cart[q0:q1], G_cart, cutoff)
    return mask, G_int


def bare_coulomb_sphere_indices(fft_grid, bvec, q_irr_frac, vcoul_cutoff_ry,
                                *, q_chunk_size: int = _Q_CHUNK_SIZE):
    """Per-q sphere ENUMERATION: ascending flat-FFT indices, plus sizes.

    Returns a dict with

    ``G_int`` : ``(n_rtot, 3)`` int32
        Miller indices in flat-FFT order (index into this with the rows of
        ``idx_per_q`` to get a q's G-list).
    ``idx_per_q`` : list of ``(ngk_q,)`` int32
        Flat-FFT indices into ``[0, nx·ny·nz)``, ASCENDING.  Ascending is
        the one ordering property downstream relies on, and it is why
        ``idx_per_q[q][0] == 0`` (G=(0,0,0) is flat index 0 and is always
        inside — refused below if it is not).  ``np.nonzero`` already
        returns ascending indices, so no sort is needed.
    ``ngk_per_q`` : ``(n_q,)`` int32
    ``ngkmax`` : int
        ``max_q ngk[q]`` — what a padded layout would pad to.  Computed
        here because it is a property of the spheres; APPLIED by the
        caller, which owns the layout.

    REFUSAL.  G=(0,0,0) is flat index 0 and must be inside every q's
    sphere: ``|q+0|² = |q|² ≤ |q_max|²``, which is ≤ any sane cutoff
    (≥ ecutwfc ≫ |q_max|²).  A q where it is not means the cutoff is
    wrong, and every consumer downstream assumes ``idx[0] == 0``.
    """
    bvec_f = np.asarray(bvec, dtype=np.float64)
    q_irr_frac = np.asarray(q_irr_frac, dtype=np.float64).reshape(-1, 3)
    _, G_int = fft_box_miller(fft_grid)
    n_q_ibz = int(q_irr_frac.shape[0])
    if n_q_ibz == 0:
        return {
            "G_int": G_int,
            "idx_per_q": [],
            "ngk_per_q": np.empty((0,), dtype=np.int32),
            "ngkmax": 0,
        }

    chunk = _resolve_q_chunk_size(int(G_int.shape[0]), q_chunk_size)
    cutoff = float(vcoul_cutoff_ry)
    G_cart = fft_box_g_cart(fft_grid, bvec_f, device=False, layout="channels_last").reshape(-1, 3)
    q_cart = q_irr_frac @ bvec_f

    ngk_per_q = np.empty((n_q_ibz,), dtype=np.int32)
    idx_per_q: list[np.ndarray] = []
    bad_rows: list[int] = []
    for q0 in range(0, n_q_ibz, chunk):
        q1 = min(q0 + chunk, n_q_ibz)
        chunk_mask = _chunk_sphere_mask(q_cart[q0:q1], G_cart, cutoff)
        if not bool(np.all(chunk_mask[:, 0])):
            bad_rows.extend((q0 + np.nonzero(~chunk_mask[:, 0])[0]).tolist())
        if not bad_rows:
            ngk_per_q[q0:q1] = chunk_mask.sum(axis=1).astype(np.int32)
            for local_q in range(q1 - q0):
                idx_per_q.append(np.nonzero(chunk_mask[local_q])[0].astype(np.int32))

    if bad_rows:
        raise RuntimeError(
            f"bare_coulomb_sphere_indices: G=(0,0,0) not in "
            f"the per-q sphere at q-rows {bad_rows}.  Check "
            f"vcoul_cutoff_ry ({vcoul_cutoff_ry} Ry) vs |q_max|².")

    ngkmax = int(ngk_per_q.max())
    return {
        "G_int": G_int,
        "idx_per_q": idx_per_q,
        "ngk_per_q": ngk_per_q,
        "ngkmax": ngkmax,
    }
