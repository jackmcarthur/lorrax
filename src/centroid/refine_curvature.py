"""Directional Gauss–Newton curvature of the Coulomb refinement at one q.

Use the same sketch, k+q ordering, weights and factor as the current FACE
evaluation. With Y = C† in the notation of :mod:`centroid.refine_face`,
``conj(forms(xl, xr, a))`` is Y a and ``rhs(xl, xr, r)`` is Y† r. Both
contractions stream through the existing FACE tiles. Only point-local
contributions are reduced, so the pair residual is counted once on a mesh.
"""

from jax import lax
import jax.numpy as jnp


def _spin_product(x, y):
    """Local band sum of conj(x_s) y_t, retaining both spin indices."""
    return jnp.einsum("kbsu,kbtu->kstu", jnp.conj(x), y)


def shared_uhr(xl, xr, dxl, dxr, r_v, *, card_bytes=None):
    """Compute all local U† r_v using two tiled matrix products per k.

    Arguments have the shapes in :func:`linear_rhs`. The result is complex
    (D, Nloc, P), with the point axis still sharded. The two products are
    r_v x_R and r_vᵀ conj(x_L). Contract each tile with every directional
    derivative of the other orbital before advancing to the next tile.
    ``card_bytes`` selects the same scratch budget as the FACE contractions.
    """
    from .refine_face import _m_tile_size

    p, nk, nl, nr = r_v.shape
    nd, _, _, ns, nloc = dxl.shape

    def side(acc, k, x, dx, *, left):
        nb, other = (nl, nr) if left else (nr, nl)
        # Both contractions respect the narrower band window. In particular,
        # the right leg should not allocate a full (P, R, ns, Nloc) buffer
        # simply because the point shard fits a large tile.
        cap = _m_tile_size(min(nl, nr), p, ns, nloc, card_bytes=card_bytes)
        nt = -(-nb // cap)
        width = -(-nb // nt)
        fixed = x[k].reshape(other, ns * nloc)
        if not left:
            fixed = jnp.conj(fixed)

        def tile(i, carry):
            start = i * width
            # Slide the final tile back instead of padding the large tangents.
            lo = jnp.minimum(start, nb - width)
            if left:
                c = lax.dynamic_slice(r_v, (0, k, lo, 0), (p, 1, width, other))[:, 0]
            else:
                c = lax.dynamic_slice(r_v, (0, k, 0, lo), (p, 1, other, width))[:, 0].swapaxes(1, 2)
            if nt * width != nb:
                c = jnp.where((lo + jnp.arange(width) >= start)[None, :, None], c, 0)
            z = (c.reshape(p * width, other) @ fixed).reshape(p, width, ns, nloc)
            t = lax.dynamic_slice(dx, (0, k, lo, 0, 0), (nd, 1, width, ns, nloc))[:, 0]
            return carry + jnp.einsum("dbsu,pbsu->dup", jnp.conj(t) if left else t, z)

        return lax.fori_loop(0, nt, tile, acc)

    def one_k(k, acc):
        acc = side(acc, k, xr, dxl, left=True)
        return side(acc, k, xl, dxr, left=False)

    return lax.fori_loop(0, nk, one_k, jnp.zeros((nd, nloc, p), dtype=xl.dtype))


def linear_rhs(xl, xr, dxl, dxr, a, r_v, lam_q, ridge_rel, n_log, *, reduce_sum, forms, rhs,
               card_bytes=None):
    """Differentiate the ridge normal equations along D real directions.

    For U = dY, the right hand side for the existing factor of Y† Y + λI
    is U† r_v − Y† (U a) − dλ a. The caller solves all D × P columns.

    Parameters
    ----------
    xl, xr : complex arrays (nk, L or R, ns, Nloc)
        Left and k+q right orbitals, zero on padded points.
    dxl, dxr : complex arrays (D, nk, L or R, ns, Nloc)
        Tangents per unit step in each direction, with the same padding.
    a : complex array (Nloc, P)
        Current coefficients for P probes on the local points.
    r_v : complex array (P, nk, L, R)
        Replicated c − Y a, in the units of the Coulomb probe couplings.
    lam_q, ridge_rel, n_log : scalars
        Current λ = ridge_rel tr(Y† Y) / n_log, relative ridge and global
        unpadded point count. Only the latter two enter dλ.
    reduce_sum, forms, rhs : callables
        Ordered point sum (identity on a q owner) and the two FACE kernels.
    card_bytes : float, optional
        Device budget in bytes used to tile the shared U† r_v products.

    Returns
    -------
    rhs_da : complex array (D, Nloc, P)
        Local right hand sides.
    dlam, U_a : arrays (D,), (D, P, nk, L, R)
        Replicated real ridge tangents and complex U a.
    """
    del lam_q  # λ itself is already included in the current factor.
    dl = _spin_product(xl, xl)
    dr = _spin_product(xr, xr)

    def trace_part(tangents):
        # tr G = Re <dl, dr>. Hermiticity makes the two terms within
        # each differentiated spin density equal after taking the real part.
        left, right = tangents
        return jnp.real(jnp.vdot(dr, _spin_product(xl, left))
                        + jnp.vdot(dl, _spin_product(xr, right)))

    dlam = (2.0 * ridge_rel / n_log) * reduce_sum(lax.map(trace_part, (dxl, dxr)))
    if dxl.shape[0] > 1:
        # Share both residual products across directions. This term stays
        # point-local, including when the pair-space quantities are replicated.
        uhr_all = shared_uhr(xl, xr, dxl, dxr, r_v, card_bytes=card_bytes)
    else:
        uhr_all = (rhs(dxl[0], xr, r_v) + rhs(xl, dxr[0], r_v))[None]

    def one_direction(args):
        left, right, delta, uhr = args
        ua = jnp.conj(reduce_sum(forms(left, xr, a) + forms(xl, right, a)))
        return uhr - rhs(xl, xr, ua) - delta * a, ua

    rhs_da, U_a = lax.map(one_direction, (dxl, dxr, dlam, uhr_all))
    return rhs_da, dlam, U_a


def _real_gram(rows):
    """Gram of D complex rows with the real inner product."""
    flat = rows.reshape(rows.shape[0], -1)
    return jnp.real(jnp.conj(flat) @ flat.T)


def _site_moments(x, dx, k, occ=None):
    """Gram of value and three orbital derivatives over bands, at one k."""
    from .refine_face import _m_tile_size

    _, nb, ns, n = x.shape
    # Reserve four copies of the four-channel tile for conjugation, masking
    # and the layouts of the two batched Gram contractions.
    cap = _m_tile_size(nb, 4 * 4, ns, n)
    nt = -(-nb // cap)
    width = -(-nb // nt)
    zeros = jnp.zeros((4, 4, ns, ns, n), dtype=x.dtype)

    def band_tile(i, sums):
        start = i * width
        lo = jnp.minimum(start, nb - width)
        val = lax.dynamic_slice(x, (k, lo, 0, 0), (1, width, ns, n))
        tangent = lax.dynamic_slice(dx, (0, k, lo, 0, 0), (3, 1, width, ns, n))[:, 0]
        z = jnp.concatenate((val, tangent), axis=0)
        if nt * width != nb:
            z = jnp.where((lo + jnp.arange(width) >= start)[None, :, None, None], z, 0)
        # Contract the band index first. Scratch scales with four channels
        # per orbital, never with sixteen channels per band or L times R.
        full = jnp.einsum("ibsu,jbtu->ijstu", jnp.conj(z), z)
        if occ is None:
            return sums + full
        mask = lax.dynamic_slice_in_dim(occ, lo, width).astype(z.dtype)
        occupied = jnp.einsum("ibsu,jbtu->ijstu", jnp.conj(z), z * mask[None, :, None, None])
        return sums[0] + full, sums[1] + occupied

    return lax.fori_loop(0, nt, band_tile, zeros if occ is None else (zeros, zeros))


def _site_pair_gram(left, right):
    """Pointwise Gram of [y, ∂₁y, ∂₂y, ∂₃y] by the product rule, shape (Nloc, 4, 4)."""
    r = jnp.conj(right)
    cross = jnp.einsum("istu,jstu->uij", left[:, 0], r[0])
    both = (jnp.einsum("ijstu,stu->uij", left, r[0, 0])
            + jnp.einsum("stu,ijstu->uij", left[0, 0], r)
            + cross + jnp.conj(cross.swapaxes(1, 2)))
    # Applying the two product-rule terms to channel zero gives 2 y.
    scale = jnp.array([0.5, 1., 1., 1.], dtype=both.real.dtype)
    return both * scale[None, :, None] * scale[None, None, :]


def local_metric(xl, xr, dxl, dxr, a, lam_q, occ_j, wv, wx):
    """Approximate the diagonal 3×3 Gauss–Newton blocks at a single q.

    At each point, y is its pair column and J the three fractional-coordinate
    derivatives. Freeze λ and the other columns, ignore the U†r term, and
    refit only this point's coefficient. Its derivative is −bᵀ a with
    b = y† J / (y† y + λ). The residual tangent uses J − y b in both
    channels. The all-pair channel also includes the ridge tangent.

    Parameters
    ----------
    xl, xr, a, lam_q
        Local orbitals, coefficients and scalar ridge as in :func:`linear_rhs`.
    dxl, dxr : complex arrays (3, nk, L or R, ns, Nloc)
        Orbital derivatives along unit fractional x, y and z displacements.
    occ_j, wv, wx
        Occupied mask and normalized q weights as in :func:`normal_matrix`.

    Returns
    -------
    blocks : real array (Nloc, 3, 3)
        Local residual Grams per squared fractional displacement. No mesh
        reduction is performed. Sum over q and pull back to the orbit basis.
    """
    if dxl.shape[0] != 3 or dxr.shape[0] != 3:
        raise ValueError("local_metric needs three fractional-coordinate derivatives")
    nk, _, _, n = xl.shape
    zeros = jnp.zeros((n, 4, 4), dtype=xl.dtype)

    def one_k(k, pair):
        left = _site_moments(xl, dxl, k)
        right, occ = _site_moments(xr, dxr, k, occ_j)
        return pair[0] + _site_pair_gram(left, right), pair[1] + _site_pair_gram(left, occ)

    full, occupied = lax.fori_loop(0, nk, one_k, (zeros, zeros))
    h = jnp.real(full[:, 0, 0]) + lam_q
    b = full[:, 0, 1:] / jnp.where(h == 0, 1., h)[:, None]
    weighted = wv * full + wx * occupied
    cross = weighted[:, 1:, :1] * b[:, None, :]
    bb = jnp.conj(b[:, :, None]) * b[:, None, :]
    ridge = wv * h + wx * jnp.real(occupied[:, 0, 0])
    block = jnp.real(weighted[:, 1:, 1:] - cross - jnp.conj(cross.swapaxes(1, 2))
                     + ridge[:, None, None] * bb)
    strength = jnp.sum(jnp.abs(a) ** 2, axis=1)
    return 0.5 * strength[:, None, None] * (block + block.swapaxes(1, 2))


def normal_matrix(xl, xr, a, da, U_a, dlam, lam_q, occ_j, wv, wx, *, reduce_sum, forms):
    """Return the replicated real (D, D) residual Jacobian Gram at one q.

    The objective contributes (wv + wx occ_j) |r_v|² + wv λ |a|² summed
    over the respective entries. The returned matrix is JᵀJ, half the
    Gauss–Newton Hessian for that objective. Directions have real coefficients.

    Parameters
    ----------
    xl, xr, a, U_a, dlam, lam_q, reduce_sum, forms
        Orbitals, coefficients, tangents, ridge and kernels as in
        :func:`linear_rhs`.
    da : complex array (D, Nloc, P)
        Local coefficient tangents from the current factor solve.
    occ_j : real array (R,)
        Replicated occupied right-band mask.
    wv, wx : real scalars
        FACE q weights including the half and global probe normalizations.
    """
    scale = jnp.sqrt(wv + wx * occ_j)

    def weighted_pair_tangent(args):
        b, ua = args
        # The sign of dr is common to all directions and cancels in the Gram.
        return scale * (ua + jnp.conj(reduce_sum(forms(xl, xr, b))))

    pair = _real_gram(lax.map(weighted_pair_tangent, (da, U_a)))
    # d(sqrt(λ) a) = sqrt(λ) da + dλ a / (2 sqrt(λ)).
    # A disabled ridge has both λ = 0 and dλ = 0.
    root = jnp.sqrt(lam_q)
    droot = 0.5 * dlam / jnp.where(root == 0, 1.0, root)
    ridge = _real_gram(root * da + droot[:, None, None] * a)
    return pair + wv * reduce_sum(ridge)
