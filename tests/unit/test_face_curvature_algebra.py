"""FACE reduced curvature against fresh dense refits along real perturbations."""

import numpy as np
import pytest


@pytest.mark.parametrize("limit", [3, 100])
def test_shared_uhr_against_two_rhs_per_direction(monkeypatch, limit):
    """Non-divisible left and right tiles must neither drop nor duplicate terms."""
    import jax
    from centroid import refine_curvature as rc, refine_face as rf

    rng = np.random.default_rng(7538)
    p, nk, nl, nr, ns, n, nd = 4, 3, 5, 7, 2, 11, 3

    def sample(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    xl, xr = sample(nk, nl, ns, n), sample(nk, nr, ns, n)
    dl, dr = sample(nd, *xl.shape), sample(nd, *xr.shape)
    residual = sample(p, nk, nl, nr)

    def reference(l, r, dl, dr, rv):
        return jax.lax.map(lambda t: rf._rhs(t[0], r, rv) + rf._rhs(l, t[1], rv), (dl, dr))

    direct = jax.jit(reference)
    want = direct(xl, xr, dl, dr, residual)
    monkeypatch.setattr(rf, "_CONTRACTION_TILE_BYTES", limit * 16 * p * ns * n)
    # Trace anew because only the tile budget changes between the two cases.
    def shared(l, r, dl, dr, rv):
        return rc.shared_uhr(l, r, dl, dr, rv)

    evaluate = jax.jit(shared)
    got = evaluate(xl, xr, dl, dr, residual)
    np.testing.assert_allclose(got, want, atol=2e-12, rtol=2e-13)


@pytest.mark.parametrize("nspin,complex_data,lam,nocc", [
    (1, False, 0., 2), (1, True, 2.3, 0), (2, True, 0., 3), (2, True, 9.3, 2),
])
def test_local_metric_against_projected_pair_columns(monkeypatch, nspin, complex_data, lam, nocc):
    """Compare each local block to an explicit augmented residual Jacobian."""
    import jax
    from centroid import refine_curvature as rc, refine_face as rf

    rng = np.random.default_rng(16209)
    nk, nl, nr, n, p = 3, 5, 7, 13, 4
    wv, wx = 0.023, 0.121
    occ = np.arange(nr) < nocc

    def sample(*shape):
        val = rng.normal(size=shape)
        return val + 1j * rng.normal(size=shape) if complex_data else val

    xl, xr = sample(nk, nl, nspin, n), sample(nk, nr, nspin, n)
    dl, dr = sample(3, *xl.shape), sample(3, *xr.shape)
    a = sample(n, p)
    # The first tangent is a pure column rescaling, removable at zero ridge.
    dl[0], dr[0] = xl, 0.
    for array in (xl, xr, dl, dr):
        array[..., -1] = 0.
    a[-1] = 0.
    # Exercise partial last tiles on both sides of the product.
    monkeypatch.setattr(rf, "_CONTRACTION_TILE_BYTES", 3 * 4 * 4 * 16 * nspin * n)
    evaluate = jax.jit(rc.local_metric)
    got = np.asarray(evaluate(xl, xr, dl, dr, a, lam, occ, wv, wx))

    def pairs(left, right):
        return np.einsum("kms,kns->kmn", left, right.conj()).ravel()

    want = np.zeros((n, 3, 3))
    mask = np.tile(occ, nk * nl)
    for u in range(n - 1):
        l, r = xl[..., u], xr[..., u]
        y = pairs(l, r)
        dy = np.column_stack([pairs(t, r) + pairs(l, s) for t, s in zip(dl[..., u], dr[..., u])])
        b = (y.conj() @ dy) / (np.vdot(y, y).real + lam)
        residual = dy - y[:, None] * b
        jac = np.vstack([np.sqrt(wv) * residual, np.sqrt(wx) * residual[mask], np.sqrt(wv * lam) * b])
        want[u] = np.vdot(a[u], a[u]).real * (jac.conj().T @ jac).real
    assert got.dtype.kind == "f"
    np.testing.assert_allclose(got, want, rtol=2e-12, atol=1e-10)
    np.testing.assert_array_equal(got[-1], 0.)
    np.testing.assert_array_equal(got, got.swapaxes(1, 2))
    assert np.min(np.linalg.eigvalsh(got)) >= -1e-10
    if not lam:
        np.testing.assert_allclose(got[:, 0], 0., atol=1e-10)


@pytest.mark.parametrize("nspin,ridge,sharded,directions", [
    (1, 1e-9, False, 3), (2, 0.0, False, 3), (2, 0.07, True, 3), (2, 1e-7, False, 1),
])
def test_curvature_of_complex_refit(nspin, ridge, sharded, directions, request):
    """Check U a, ridge and solution tangents and the full weighted normal matrix."""
    import jax
    from jax.sharding import PartitionSpec as P
    from centroid import refine_curvature as rc, refine_face as rf

    rng = np.random.default_rng(6101)
    nk, nl, nr, n, probes = 3, 3, 5, 11, 2
    wv, wx = 0.023, 0.121
    occ = np.arange(nr) < 2

    def sample(*shape):
        return rng.normal(size=shape) + 1j * rng.normal(size=shape)

    xl = sample(nk, nl, nspin, n)
    xr = sample(nk, nr, nspin, n)
    dxl = sample(directions, *xl.shape)
    dxr = sample(directions, *xr.shape)
    c = sample(probes, nk, nl, nr)

    def refit(left, right):
        # Dense reference only. The production path never constructs Y.
        y = np.einsum("kmsu,knsu->kmnu", left, right.conj()).reshape(-1, n)
        lam = ridge * np.vdot(y, y).real / n
        gram = y.conj().T @ y + lam * np.eye(n)
        coef = np.linalg.solve(gram, y.conj().T @ c.reshape(probes, -1).T)
        residual = c - (y @ coef).T.reshape(c.shape)
        weighted = residual * np.sqrt(wv + wx * occ)
        vec = np.concatenate([weighted.ravel(), np.sqrt(wv * lam) * coef.ravel()])
        return y, lam, coef, np.concatenate([vec.real, vec.imag]), gram, residual

    _, lam, a, _, gram, r_v = refit(xl, xr)
    h = 3e-6
    jac, da_ref, dl_ref, ua_ref = [], [], [], []
    for left, right in zip(dxl, dxr):
        plus = refit(xl + h * left, xr + h * right)
        minus = refit(xl - h * left, xr - h * right)
        dy, dl, dc, df = [(x - z) / (2 * h) for x, z in zip(plus[:4], minus[:4])]
        jac.append(df)
        da_ref.append(dc)
        dl_ref.append(dl)
        ua_ref.append((dy @ a).T.reshape(c.shape))

    # The last shard includes a zero tail. The ridge uses n, not the padded size.
    def padded(x, axis=-1):
        pads = [(0, 0)] * x.ndim
        pads[axis] = (0, 1)
        return np.pad(x, pads) if sharded else x

    def total(value):
        return rf.ordered_psum(value, ("x", "y")) if sharded else value

    def linear(l, r, dl, dr, coef, residual, shift):
        return rc.linear_rhs(l, r, dl, dr, coef, residual, shift, ridge, n,
                             reduce_sum=total, forms=rf._forms, rhs=rf._rhs)

    def normal(l, r, coef, dc, ua, delta, shift, mask):
        return rc.normal_matrix(l, r, coef, dc, ua, delta, shift, mask, wv, wx,
                                reduce_sum=total, forms=rf._forms)

    if sharded:
        mesh = request.getfixturevalue("cpu_mesh_2x2")
        xy = tuple(mesh.axis_names)
        xspec = P(None, None, None, xy)
        dspec = P(None, None, None, None, xy)
        aspec, daspec = P(xy, None), P(None, xy, None)
        linear = jax.shard_map(linear, mesh=mesh, check_vma=False,
                               in_specs=(xspec, xspec, dspec, dspec, aspec, P(), P()),
                               out_specs=(daspec, P(), P()))
        normal = jax.shard_map(normal, mesh=mesh, check_vma=False,
                               in_specs=(xspec, xspec, aspec, daspec, P(), P(), P(), P()),
                               out_specs=P())
    linear = jax.jit(linear)
    normal = jax.jit(normal)
    left, right, coef = padded(xl), padded(xr), padded(a, 0)
    rhs, dlam, ua = linear(left, right, padded(dxl), padded(dxr), coef, r_v, lam)
    np.testing.assert_allclose(dlam, dl_ref, rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(ua, ua_ref, rtol=1e-8, atol=1e-9)
    da = np.linalg.solve(gram, np.asarray(rhs)[:, :n])
    np.testing.assert_allclose(da, da_ref, rtol=1e-8, atol=1e-9)
    if sharded:
        np.testing.assert_array_equal(np.asarray(rhs)[:, n:], 0)
    got = normal(left, right, coef, padded(da, 1), ua, dlam, lam, occ)
    expected = np.asarray(jac) @ np.asarray(jac).T
    np.testing.assert_allclose(got, expected, rtol=1e-8, atol=1e-9)
