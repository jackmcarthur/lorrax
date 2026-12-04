"""Positive high-frequency channel reduction, including inactive-column padding."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from distrib_la import eigh_local
from gw.tangential_local import _mm
from gw.tangential_tail import balanced_tail


def test_checked_projection_eigh_accepts_hermitian_and_refuses_invalid_input():
    from distrib_la import checked_local_eigh

    with jax.enable_x64(True):
        h = jnp.array([[[3., 1j], [-1j, 2.]]])
        w, v = checked_local_eigh(h)
        np.testing.assert_allclose(h @ v, v * w[:, None, :], atol=1e-13)
        invalid = h.at[0, 0, 1].set(-1j)
        values, _ = checked_local_eigh(invalid)
        assert np.isnan(np.asarray(values)).all()


def test_negative_projected_frequency_cannot_be_hidden_by_squaring():
    def negative_frequency(matrix):
        values, vectors = eigh_local(matrix)
        return -values, vectors

    with jax.enable_x64(True):
        factor = jnp.diag(jnp.array([1., 2., 3., 4.], dtype=jnp.complex128))[None]
        poles = jnp.array([[4., 9., 16., 25.]])
        _, squared, active, _ = balanced_tail(
            factor, poles, jnp.ones_like(poles, dtype=bool), jnp.array([[0, 4, 2]]),
            1., far=4, kept=2, matmul=_mm, eigens=(eigh_local, negative_frequency))
        assert np.isnan(np.asarray(squared)[np.asarray(active)]).all()


def test_positive_tail_matches_independent_resolvent_and_bounds():
    rng = np.random.default_rng(51)
    w = np.array([[.3, .7, 2., 2.5, 3., 5., 7., 10., 1., 1.],
                  [.5, .8, 2., 3., 1., 1., 1., 1., 1., 1.]])
    mask = np.arange(10) < np.array([[8], [4]])
    b = (rng.normal(size=(2,6,10)) + 1j*rng.normal(size=(2,6,10))) * mask[:,None,:]
    with jax.enable_x64(True):
        new, e2, live, bounds = map(np.asarray, balanced_tail(
            jnp.asarray(b), jnp.asarray(w*w), jnp.asarray(mask), jnp.array([[2,6,3],[2,2,0]]),
            1., far=8, kept=4, matmul=_mm, eigens=(eigh_local, eigh_local)))
    np.testing.assert_array_equal(live.sum(axis=-1), [5,4])
    np.testing.assert_allclose(new[0,:,:2], b[0,:,:2], atol=1.e-13)
    np.testing.assert_allclose(new[1], b[1], atol=1.e-13)
    t = w[0,2:8]
    a = b[0,:,2:8] / np.sqrt(2*t)
    values, vectors = np.linalg.eigh(a.conj().T@a / (t[:,None]+t[None,:]-2))
    v = vectors[:,-3:]
    xt, u = np.linalg.eigh(v.conj().T @ (t[:,None]*v))
    av = a@v@u
    np.testing.assert_allclose(bounds[0],2*values[:3].sum(),rtol=3.e-12)
    np.testing.assert_allclose(np.sqrt(e2[0,2:5]),xt,rtol=2.e-12)
    from_model = new[0,:,2:5] / np.sqrt(2*np.sqrt(e2[0,2:5]))
    for z in (1+1j, -.4+2j, .9+.01j):
        model = (from_model/(z-xt)) @ from_model.conj().T
        np.testing.assert_allclose(model, (av/(z-xt))@av.conj().T, rtol=2.e-12, atol=2.e-12)
        assert np.linalg.norm((a/(z-t))@a.conj().T - model, 2) <= bounds[0]


def test_degenerate_tail_has_no_preferred_partial_spatial_subspace():
    # Four identical poles with mutually orthogonal equal residues. Selecting
    # two from the resulting scalar Gram would depend on the eigensolver gauge.
    with jax.enable_x64(True):
        b = jnp.eye(4, dtype=jnp.complex128)[None]
        p = jnp.full((1,4),4.,dtype=jnp.float64)
        active = jnp.ones((1,4),dtype=bool)
        model = balanced_tail(b, p, active, jnp.array([[0,4,2]]), .5, far=4, kept=2,
                              matmul=_mm, eigens=(eigh_local,eigh_local))
    np.testing.assert_array_equal(model[0],b)
    np.testing.assert_array_equal(model[1],p)
    np.testing.assert_array_equal(model[2],active)
    np.testing.assert_array_equal(model[3],0)


def test_face_and_q_owned_positive_tails_represent_the_same_w():
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw.tangential_capacity import _local_eigenplan
    from gw.tangential_tail import _program
    if len(jax.devices()) < 4:
        pytest.skip('requires a four-device mesh')
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ('x','y'))
    rng = np.random.default_rng(203)
    b = rng.normal(size=(4,6,10)) + 1j*rng.normal(size=(4,6,10))
    w = np.broadcast_to(np.arange(1,11)**2, (4,10)).astype(float)
    live = np.ones((4,10), bool)
    counts = np.array([[2,8,4],[3,7,3],[2,8,4],[4,6,2]])
    plans = tuple(_local_eigenplan(mesh,n) for n in (8,4))
    kernels = []
    with jax.enable_x64(True):
        for local in (True, False):
            batch = P(('x','y'))
            vec = NamedSharding(mesh, batch if local else P())
            mat = NamedSharding(mesh, batch if local else P(None,'x','y'))
            args = (jax.device_put(b,mat), *(jax.device_put(x,vec) for x in (w,live,counts)),
                    jax.device_put(.3,NamedSharding(mesh,P())))
            program = _program(mesh,8,4,local,plans,(0,'test'),1.e-6)
            bv, pv, active, bounds = map(np.asarray, program(*args))
            z = 1.1j
            kernels.append((bv * np.where(active, 1/(z*z-pv),0)[:,None,:]) @ bv.conj().swapaxes(-1,-2))
    np.testing.assert_allclose(kernels[0],kernels[1],rtol=1e-10,atol=1e-10)


def test_common_trace_uses_all_q_and_fills_whole_multiplets_in_both_layouts():
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw.tangential_capacity import _local_eigenplan
    from gw.tangential_tail import _program, _trace_program, projection_counts

    ndev = 4 if len(jax.devices()) >= 4 else 1
    mesh = Mesh(np.array(jax.devices()[:ndev]).reshape((2, 2) if ndev == 4 else (1, 1)), ('x', 'y'))
    # Four high poles at 2 Ry. Their diagonal Gram is proportional to these
    # weights. The second q must include an entire doublet to meet 0.1%.
    weights = [[1000, .3, .2, .1], [900, 40, 40, .05], [1000, .002, .001, .0001], [0, 0, 0, 0]]
    b = np.zeros((4, 6, 6), dtype=complex)
    b[:, 0, 0] = 1
    b[:, np.arange(1, 5), np.arange(1, 5)] = np.sqrt(weights)
    poles = np.tile([.1, 4., 4., 4., 4., 1.], (4, 1))
    totals = np.array([5, 5, 5, 1])
    active = np.arange(6)[None, :] < totals[:, None]
    low = np.ones(4, dtype=int)
    high = totals - low
    plans = tuple(_local_eigenplan(mesh, k) for k in (4, 4))
    with jax.enable_x64(True):
        for local in (True, False):
            batch = P(('x', 'y'))
            vec = NamedSharding(mesh, batch if local else P())
            mat = NamedSharding(mesh, batch if local else P(None, 'x', 'y'))
            ports, energy = jax.device_put(b, mat), jax.device_put(poles, vec)
            limit = jax.device_put(.5, NamedSharding(mesh, P()))
            choose = _trace_program(mesh, 4, local, plans[0], (0, 'test'), 1.e-6, .001)
            minima = np.asarray(choose(ports, energy, jax.device_put(np.stack((low, high, high), axis=1), vec), limit))
            np.testing.assert_array_equal(minima, [2, 4, 2, 1])
            counts = projection_counts(totals, low, minima.max())
            project = _program(mesh, 4, 4, local, plans, (0, 'test'), 1.e-6)
            _, _, live, _ = project(ports, energy, jax.device_put(active, vec), jax.device_put(counts, vec), limit)
            np.testing.assert_array_equal(np.asarray(live).sum(axis=1), [4, 4, 4, 1])


def test_trace_rank_preserves_null_and_indivisible_far_spectra():
    from gw.tangential_tail import _trace_rank

    with jax.enable_x64(True):
        factor = jnp.stack([jnp.diag(jnp.array([1., 0., 0., 0.])), jnp.eye(4)]).astype(jnp.complex128)
        poles = jnp.tile(jnp.array([.1, 4., 4., 4.]), (2, 1))
        counts = jnp.tile(jnp.array([1, 3, 3]), (2, 1))
        width = _trace_rank(factor, poles, counts, .5, far=4, matmul=_mm,
                            eigen=eigh_local, matrix_sharding=None, multiplet_tol=1.e-6, trace_fraction=.001)
        np.testing.assert_array_equal(width, [4, 4])


def test_delivered_held_reciprocity_compares_w_and_derivative_in_both_layouts():
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw.tangential_tail import _reciprocity_program

    ndev = 4 if len(jax.devices()) >= 4 else 1
    mesh = Mesh(np.array(jax.devices()[:ndev]).reshape((2, 2) if ndev == 4 else (1, 1)), ('x', 'y'))
    b = np.tile(np.eye(4, dtype=complex), (4, 1, 1))
    b[1, 0, 1] = .5j
    p = np.tile([.4, 1., 2., 3.], (4, 1))
    z = np.array([2+.2j, 1j])
    expected = np.empty((4, 2, 2))
    for i, node in enumerate(z):
        w = 1 / (node**2-p)
        for j, coeff in enumerate((w, -w*w)):
            val = (b*coeff[:, None, :]) @ b.conj().swapaxes(1, 2)
            expected[:, i, j] = np.linalg.norm(val-val.swapaxes(1,2),axis=(1,2)) / np.linalg.norm(val,axis=(1,2))
    with jax.enable_x64(True):
        for local in (True, False):
            mat = NamedSharding(mesh, P(('x','y')) if local else P(None,'x','y'))
            vec = NamedSharding(mesh, P(('x','y')) if local else P())
            got = _reciprocity_program(mesh,local)(jax.device_put(b,mat),jax.device_put(p,vec),
                jax.device_put(np.ones_like(p,bool),vec),jax.device_put(z,NamedSharding(mesh,P())))
            np.testing.assert_allclose(got,expected,atol=1.e-13)
    assert expected[1].min() > 1.e-3


def test_trim_gauge_requires_full_physical_q_and_every_source_field():
    from gw.tangential_tail import trim_gauge
    full = [0, 1, 21, 129]  # Gamma, (0,0,1/6), (0,1/2,1/2), (1/2,1/2,1/2)
    samples = [0, 1, 2]
    rows = [dict(q_parent=q, q_full=f, sample=j, Wc=2.e-13, dWc_ds=6.e-12)
            for q, f in enumerate(full) for j in samples]
    # An accidentally symmetric generic q; a TRIM with a non-real input gauge;
    # and a complete self-negative boundary q with moderately conditioned slopes.
    rows[0]['Wc'] = .1
    roots = {str(q): 1.e-14 for q in range(4)}
    gauges = trim_gauge(full, (6, 6, 6), samples, rows[:-1], roots, 1.e-8)
    assert 1 not in gauges
    assert [gauges[q]['applied'] for q in (0, 2, 3)] == [False, True, False]
    roots['2'] = .01
    assert not trim_gauge(full, (6, 6, 6), samples, rows, roots, 1.e-8)[2]['applied']


def test_positive_trim_factors_equal_operator_average_and_leave_generic_q_complex():
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from gw.tangential_tail import _real_trim_program
    ndev = 4 if len(jax.devices()) >= 4 else 1
    mesh = Mesh(np.array(jax.devices()[:ndev]).reshape((2, 2) if ndev == 4 else (1, 1)), ('x','y'))
    rng = np.random.default_rng(252)
    original = rng.normal(size=(4, 6, 4)) + 1j*rng.normal(size=(4, 6, 4))
    energy = np.tile([.04, .08, .08, .5], (4, 1))
    active = np.ones((4, 4), bool)
    active[1, -1] = False
    flags = np.array([True, False, True, False])
    def values(b, p, on, z, derivative):
        c = np.where(on, 1/(z*z-p), 0)
        if derivative:
            c = -c**2
        return (b*c[:, None, :]) @ b.conj().swapaxes(-2, -1)
    with jax.enable_x64(True):
        for local in (True, False):
            vec = NamedSharding(mesh, P(('x','y')) if local else P())
            mat = vec if local else NamedSharding(mesh, P(None, 'x', 'y'))
            args = (jax.device_put(original, mat), *(jax.device_put(a, vec) for a in (energy, active, flags)))
            b, p, on = map(np.asarray, _real_trim_program(mesh, local, 8)(*args))
            np.testing.assert_array_equal(on.sum(axis=1), active.sum(axis=1)*np.where(flags, 2, 1))
            np.testing.assert_array_equal(b[0].imag, 0.)
            np.testing.assert_array_equal(b[3, :, :4], original[3])
            assert np.all(p[on] > 0)
            for z in (.18j, .27+.06j):
                for derivative in (True, False):
                    raw = values(original, energy, active, z, derivative)
                    wanted = np.where(flags[:, None, None], (raw+raw.swapaxes(-2, -1))/2, raw)
                    np.testing.assert_allclose(values(b, p, on, z, derivative), wanted, rtol=2.e-14, atol=3.e-13)


def test_common_width_can_keep_only_a_verified_parent():
    from gw.tangential_tail import minimum_optical_widths, projection_counts
    parents = np.array([7, 9, 4, 3])
    # The real-factor trial at the first q needs 12 columns including 10 copied.
    # The third original fails its held symmetry test and needs the real model.
    required = minimum_optical_widths(parents, [12, 3, 6, 3], [True, True, False, True])
    np.testing.assert_array_equal(required, [7, 3, 6, 3])
    cap = required.max()
    keep_parent = (parents <= cap) & np.array([True, True, False, True])
    np.testing.assert_array_equal(keep_parent, [True, False, False, True])
    # In a shared batch both accepted parents pass through unchanged. The third
    # enters with eight real factors and retains its held-symmetry requirement.
    chosen = projection_counts(np.array([7, 9, 8, 3]), np.array([5, 1, 2, 1]), cap)
    np.testing.assert_array_equal(chosen[:, 2], [0, 6, 5, 0])


def test_equal_optical_and_exterior_charge_basis_matches_continuous_quadrature():
    from scipy.integrate import quad_vec
    from gw.tangential_tail import _trace_rank
    rng = np.random.default_rng(12)
    omega = np.linspace(1.45, 7.1, 9)
    limit, eta = 1., .23
    ends = (4.8, 10.2)
    a = rng.normal(size=(8, 9)) + 1j * rng.normal(size=(8, 9))
    residues = a * np.sqrt(2 * omega)
    raw = a.conj().T @ a
    optical = raw / (omega[:, None] + omega[None, :] - 2 * limit)
    def driven(x):
        h = 1 / (x - omega + 1j * eta)
        return np.outer(h, h.conj()).real * (eta**2 / ((x-limit)**2 + eta**2))
    exterior = raw * sum(quad_vec(driven, limit, end, epsabs=1e-11)[0] for end in ends)
    optical /= np.trace(optical).real
    exterior /= np.trace(exterior).real
    values, v = np.linalg.eigh((optical+exterior)*.5)
    v = v[:, ::-1]
    leaves = lambda g: 1.-(np.diag(v.conj().T @ g @ v).real.cumsum())
    required = int(1+np.flatnonzero(np.maximum(leaves(optical), leaves(exterior)) <= .15)[0])
    with jax.enable_x64(True):
        factors = jnp.asarray(residues[None])
        squared = jnp.asarray(omega[None]**2)
        counts = jnp.array([[0, len(omega), required]])
        args = dict(far=len(omega), matmul=_mm, matrix_sharding=None, multiplet_tol=1e-6, exterior=(*ends,eta))
        rank = _trace_rank(factors,squared,counts,limit,trace_fraction=.15,eigen=eigh_local,**args)
        assert int(rank[0])==required
        b, p, active, bound = map(np.asarray, balanced_tail(factors,squared,jnp.ones_like(squared,bool),counts,
                                  limit,kept=required,eigens=(eigh_local,eigh_local),**args))
    V=v[:,:required]
    reduced=V.conj().T @ (omega[:,None]*V)
    f=b[0,:,active[0]].T/np.sqrt(2*np.sqrt(p[0,active[0]]))
    for z in (.5+.23j, 4+.23j, 9+.23j):
        old=(a@V)@np.linalg.solve(z*np.eye(required)-reduced,(a@V).conj().T)
        new=(f/(z-np.sqrt(p[0,active[0]])))@f.conj().T
        np.testing.assert_allclose(new,old,rtol=2e-11,atol=4e-11)
        if z.real<=limit:
            assert np.linalg.norm(new-(a/(z-omega))@a.conj().T,2)<=bound[0]
