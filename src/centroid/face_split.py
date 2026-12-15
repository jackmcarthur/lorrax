"""Five-q owner gradient for the scalar 3 x 3 mesh on four GPUs.

Each rank owns one full nonzero q and one of four independent Gamma probes.
For Gamma, split a complex RHS into two real columns and factor the real
Gram locally. All four ranks use the same imaginary-leakage check. If it
fails, discard the entire trial and use the original complex solver.
"""

import numpy as np


_REAL_TOL = 1.0e-13


def _split_fits(face, x, c_b, card):
    """Keep the split and its fallback inside the owners' half-card reservation.

    Per GPU, retain the face tiles for fallback, one complex and one real
    factorization (including gather buffers), and bound the two gradients,
    their reduction and the padded probe tables. Only global shapes and
    the caller's agreed byte budget enter this decision.
    """
    from . import refine_face as rf

    size = int(face.shape[-1])
    matrix = 16 * size * size
    # A single factor needs the usual solve copies plus one gather workspace.
    factors = 1.5 * (rf._owners_matrix_bytes(size, 1, 1) + matrix)
    peak = face.nbytes // 4 + factors + 8 * x.nbytes + 4 * c_b.nbytes
    return np.isfinite(card) and peak <= 0.5 * card


def try_split(problem, mesh, x, face, t, ridge, card, n):
    """Return replicated objective parts and orbital gradient, or None for ordinary owners.

    Only the measured four-probe scalar layout uses this schedule. It
    reduces the busiest owner from two complex factors to one complex
    and one real factor while preserving all four Gamma probe columns.
    """
    from . import refine_face as rf

    if (not rf.FACE_REAL_TRIM_Q or tuple(mesh.axis_names) != ("x", "y")
            or tuple(mesh.devices.shape) != (2, 2)
            or tuple(x.shape) != (9, 192, 1, n) or x.dtype != np.complex128
            or tuple(problem.left) != (0, 48) or tuple(problem.right) != (48, 192)
            or tuple(problem.couplings.shape) != (5, 4, 9, 48, 144)
            or not np.array_equal(t["kq_h"][0], np.arange(9))):
        return None
    size = rf._padded_extent(n, mesh)
    if (tuple(face.shape) != (5, size, size) or face.dtype != np.complex128
            or tuple(face.sharding.spec) != (None, "x", "y")
            or not _split_fits(face, x, t["c_b"], card)):
        return None

    left, right = tuple(problem.left), tuple(problem.right)
    key = ("split_q_gradient", mesh, left, right, int(problem.n_occ), n)
    if key not in rf._PROGRAMS:
        rf._PROGRAMS[key] = _program(mesh, left, right, int(problem.n_occ), n)
    j, gx, ok = rf._PROGRAMS[key](x, face, t["kq_b"], t["c_b"], t["wv_b"], t["wx_b"], ridge)
    accepted = False
    try:
        accepted = bool(np.asarray(ok.addressable_data(0)))
        return (j, gx) if accepted else None
    finally:
        ok.delete()
        if not accepted:
            j.delete()
            gx.delete()


def _program(mesh, left, right, n_occ, n):
    """Read the tile stack P(None, 'x', 'y') and exchange only the four non-Gamma faces."""
    import jax
    import jax.numpy as jnp
    from jax import lax, shard_map
    from jax.sharding import PartitionSpec as P
    from . import refine_face as rf

    axes = tuple(mesh.axis_names)
    occ = rf._occupied_mask(right, n_occ)

    def local(x, face, kp, cp, wvp, wxp, ridge):
        rx, ry = lax.axis_index("x"), lax.axis_index("y")
        rank = 2 * rx + ry
        occ_j = jnp.asarray(occ)
        mat = face[0]
        tile = mat.shape[0]
        # The padding identity must not set the tolerance for a small physical Gram.
        physical = mat
        if n < 2 * tile:
            i = jnp.arange(tile)
            physical = jnp.where(((rx * tile + i < n)[:, None] & (ry * tile + i < n)[None, :]), mat, 0)
        peaks = jnp.stack((jnp.max(jnp.abs(physical.imag)), jnp.max(jnp.abs(physical.real))))
        checks = lax.all_gather(peaks, axes)
        im, re = jnp.max(checks, axis=0)
        real_ok = jnp.all(jnp.isfinite(checks)) & (im < _REAL_TOL * re)

        def materialize(shards):
            return shards.reshape(2, 2, tile, tile).transpose(0, 2, 1, 3).reshape(2 * tile, 2 * tile)

        gcx = materialize(lax.all_to_all(face[1:], axes, split_axis=0, concat_axis=0, tiled=True))
        gre = materialize(lax.all_gather(mat.real, axes))

        # Padded owner tables are small for this layout (32 MB of probe coefficients).
        def gather(a):
            return lax.all_gather(a, axes, axis=0, tiled=True)

        kq, cv, wv, wx = gather(kp), gather(cp), gather(wvp), gather(wxp)
        traces = rf._trace_g(x, kq[:5], left, right)

        def one(g, q, c):
            data = kq[q], c, traces[q], wv[q], wx[q]
            a, z, ta, tz, fit, ex, aa, za = rf._solve_owner_q(
                g, x, data, occ_j, left=left, right=right, n_log=n, ridge_rel_d=ridge)
            gx = rf._analytic_grad_one_q(
                x, kq[q], c, ta, tz, a, z, wv[q], wx[q], aa, za,
                left=left, right=right, occ_j=occ_j, n_log=n, ridge_rel=ridge)
            return 2 * jnp.stack((wv[q] * fit, wx[q] * ex)), gx

        j1, g1 = one(gcx, rank + 1, cv[rank + 1])
        j0, g0 = one(gre, 0, lax.dynamic_slice_in_dim(cv[0], rank, 1, axis=0))
        j = rf._agreed_sum_small(j1 + j0, axes, 4)
        gx = rf.ordered_psum(g1 + g0, axes)
        # All ranks must agree before any of them can enter the fallback collectives.
        return j, gx, real_ok & jnp.all(jnp.isfinite(j))

    by = P(axes)
    return jax.jit(shard_map(
        local, mesh=mesh, in_specs=(P(), P(None, "x", "y"), by, by, by, by, P()),
        out_specs=(P(), P(), P()), check_vma=False))
