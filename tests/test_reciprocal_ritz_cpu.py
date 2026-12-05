"""A reciprocal Ritz budget that cuts across a near-degenerate Gram multiplet."""
import numpy as np


def _pencils():
    """X=diag(sqrt(gamma)) F D fixes the normalized Gram eigenspaces independently.

    F is the unitary Fourier matrix, D a positive column scaling. Omitting or
    keeping the edge multiplet selects known coordinate axes in latent space.
    """
    rng = np.random.default_rng(14831)
    physical, side = 8, 12
    fourier = np.fft.fft(np.eye(physical)) / np.sqrt(physical)
    # A budget of five begins at index 3. The first spectrum ties indices
    # 2, 3, 4 transitively. The next misses the edge tolerance of 1e-6.
    spectra = [[.2, 1, 3 * (1 - .8e-6), 3, 3 * (1 + .8e-6), 6, 7, 9],
               [.2, 1, 3 * (1 - 1.8e-6), 3, 3 * (1 + .8e-6), 6, 7, 9]]
    members, masks, references = [], [], []
    for spectrum, start in zip(spectra, (5, 3)):
        columns = np.sort(rng.choice(side, physical, replace=False))
        live = np.zeros(side, dtype=bool)
        live[columns] = True
        latent = np.zeros((physical, side), complex)
        latent[:, columns] = np.sqrt(spectrum)[:, None] * fourier * np.geomspace(.1, 10, physical)
        a = rng.normal(size=(physical, physical)) + 1j * rng.normal(size=(physical, physical))
        h = np.eye(physical) + a.conj().T @ a / physical
        c = rng.normal(size=(6, physical)) + 1j * rng.normal(size=(6, physical))
        members.append((latent.conj().T @ latent, latent.conj().T @ h @ latent, c @ latent))
        masks.append(live)
        references.append((c[:, start:], h[start:, start:]))
    return tuple(map(np.stack, zip(*members))), np.stack(masks), references


def test_budgeted_reciprocal_ritz_preserves_response_and_moments():
    import jax
    import jax.numpy as jnp
    from gw.tangential_local import _mm
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates
    from gw.tangential_reduction import reduce_tangential_pencil

    jax.config.update('jax_enable_x64', True)
    pencil, live, references = _pencils()
    (factors, poles, active), diagnostics, coefficients = reduce_tangential_pencil(
        tuple(map(jnp.asarray, pencil)), jnp.asarray(live), keep_budget=5, gates=gates,
        eigh=lambda a, **kwargs: jnp.linalg.eigh(a), matmul=_mm)
    assert factors.shape[-1] == coefficients.shape[-1] == poles.shape[-1] == 5
    assert np.all(diagnostics['gram_valid']) and np.all(diagnostics['retained_metric_positive'])
    assert np.all(diagnostics['ritz_eigh_finite'])
    np.testing.assert_array_equal(diagnostics['retained_rank'], [3, 5])
    # The production residual gate is normalized on the original Gram side.
    np.testing.assert_allclose(diagnostics['metric_inverse_root_residual_relative'],
                               diagnostics['metric_inverse_root_residual_fro'] / np.sqrt(live.shape[1]),
                               rtol=2e-15, atol=0)
    gram, _, output = pencil
    for parent, (c, h) in enumerate(references):
        keep = np.asarray(active[parent])
        b = np.asarray(factors[parent])[:, keep]
        w = np.asarray(poles[parent])[keep]
        y = np.asarray(coefficients[parent])[:, keep]
        np.testing.assert_allclose(output[parent] @ y, b, atol=2e-12)
        np.testing.assert_allclose(y.conj().T @ gram[parent] @ y, np.eye(len(w)), atol=2e-12)
        # The transfer and the first two numerator moments are independent of
        # eigenvector phases and bases within a repeated physical pole.
        np.testing.assert_allclose(b @ b.conj().T, c @ c.conj().T, atol=2e-8, rtol=2e-9)
        np.testing.assert_allclose((b * w) @ b.conj().T, c @ h @ c.conj().T,
                                   atol=2e-8, rtol=2e-9)
        z = .9 + .3j
        expected = c @ np.linalg.solve(z * np.eye(len(w)) - h, c.conj().T)
        np.testing.assert_allclose((b / (z - w)) @ b.conj().T, expected,
                                   atol=2e-8, rtol=2e-9)


def test_density_fit_is_invariant_under_rotation_inside_a_singular_multiplet():
    import jax
    import jax.numpy as jnp
    jax.config.update("jax_enable_x64", True)
    from gw.tangential_reduction import _density_gram_scale

    # Equal measured output singular values, unequal latent Gram diagonals.
    # Include a singleton at another finite site, an infinity state and padding.
    x = np.array([[2., .7, .2, 1., 0.], [1., .3, 1., -.4, 0.], [.2, 2., .4, .1, 0.]], complex)
    output = np.diag([1., 1., 3., .6, 0.]).astype(complex)
    live = jnp.array([[True, True, True, True, False]])
    z = jnp.array([[1.+1j, 1.+1j, 1.4+.25j]])
    def covariance(states, outputs):
        diag = np.sum(abs(states)**2, axis=0)
        o = np.linalg.norm(outputs,axis=0)
        # H=G puts every state in one eigenspace, so every phase preserves its charge.
        g = jnp.asarray((states.conj().T @ states)[None])
        scales = np.asarray(_density_gram_scale(g, g, jnp.asarray(diag[None]), jnp.asarray(o[None]),
                                               z, live))[0]
        assert scales[0] == scales[1] and scales[-1] == 0.
        a = states * scales
        covariance = a @ a.conj().T
        # Direct physical-space construction, independent of the Gram identity.
        norm = np.array([np.mean(diag[:2]), np.mean(diag[:2]), diag[2], diag[3]])
        state = states[:,:4] / np.sqrt(norm)
        weighted = state * (o[:4] / np.sqrt(norm))
        desired = weighted @ weighted.conj().T
        np.testing.assert_allclose(covariance, desired * 4 / desired.trace(), atol=2e-13)
        return covariance

    basis = np.eye(5, dtype=complex)
    basis[:2,:2] = np.array([[1.,1j],[1j,1.]])/np.sqrt(2.)
    np.testing.assert_allclose(covariance(x, output), covariance(x@basis, output@basis),
                               rtol=5.e-12, atol=5.e-12)


def test_sampled_charge_scale_for_an_unobservable_block_and_empty_output():
    import jax
    import jax.numpy as jnp
    from gw.tangential_reduction import _density_gram_scale

    jax.config.update("jax_enable_x64", True)
    # Four parents of independent scalar states. Cases cover one dark block,
    # all-dark output, an arbitrarily weak global output scale, and all padding.
    norm2 = jnp.tile(jnp.array([1., 9., 0.]), (4, 1))
    outputs = jnp.array([[0., 3., 0.], [0., 0., 0.], [0., 3.e-130, 0.], [0., 0., 0.]])
    z = jnp.tile(jnp.array([1.+1j, 2.+1j]), (4, 1))
    live = jnp.array([[True, True, False]] * 3 + [[False, False, False]])
    g = jax.vmap(jnp.diag)(norm2).astype(jnp.complex128)
    scales = np.asarray(_density_gram_scale(g, g, norm2, outputs, z, live))
    wanted = np.array([[0., np.sqrt(2.)/3, 0.], [1., 1./3, 0.],
                       [0., np.sqrt(2.)/3, 0.], [0., 0., 0.]])
    np.testing.assert_allclose(scales, wanted, atol=1.e-15, rtol=2.e-15)


def test_reciprocal_fit_of_independent_copies_preserves_each_transfer():
    import jax
    import jax.numpy as jnp
    from gw.tangential_local import _mm
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates
    from gw.tangential_reduction import reduce_tangential_pencil
    jax.config.update("jax_enable_x64", True)

    rng = np.random.default_rng(40231)
    energy = np.geomspace(.2, 10., 11)
    charge = rng.normal(size=(5, len(energy))) + 1j*rng.normal(size=(5, len(energy)))
    drives = rng.normal(size=(5, 8))
    drives /= np.linalg.norm(drives, axis=0)
    points = np.linspace(.3, 9., 8) + .35j
    states = (charge.conj().T @ drives) / (points[None, :] - energy[:, None])
    output = charge @ states
    deriv = -(charge @ (states / (points[None, :] - energy[:, None])))
    pencil = (states.conj().T @ states, states.conj().T @ (energy[:, None]*states), output)

    def transfer(copies):
        eye = np.eye(copies)
        repeated = tuple(jnp.asarray(np.kron(a, eye)[None]) for a in pencil)
        z = jnp.asarray(np.repeat(points, copies)[None])
        rounding = dict(points=z, rows=charge.shape[0]*copies,
                        derivative_norm=jnp.asarray(np.repeat(np.linalg.norm(deriv, axis=0), copies)[None]))
        (b, pole, keep), diag, _ = reduce_tangential_pencil(
            repeated, jnp.ones(z.shape, bool), gates=gates, keep_budget=3*copies,
            eigh=lambda a, **kwargs: jnp.linalg.eigh(a), matmul=_mm,
            density_gram=True, rounding=rounding)
        assert np.all(diag['gram_valid']) and np.sum(keep) == 3*copies
        b = np.asarray(b[0])
        return [(b / (s-np.asarray(pole[0]))) @ b.conj().T for s in (.35+.1j, 1.8j, 6+.2j)]

    one = transfer(1)
    for copies in (2, 3):
        for actual, original in zip(transfer(copies), one, strict=True):
            np.testing.assert_allclose(actual, np.kron(original, np.eye(copies)), atol=2e-11, rtol=2e-11)


def test_phase_charge_matches_resolvent_including_dark_states_and_conjugate_ports():
    """The independently evaluated output C U_a(T) X includes both conjugate port norms."""
    import jax
    import jax.numpy as jnp
    from gw.tangential_reduction import _density_gram_scale, _phase_charge_power
    jax.config.update("jax_enable_x64", True)

    rng = np.random.default_rng(903)
    base = rng.normal(size=(2, 6)) + 1j*rng.normal(size=(2, 6))
    energy = np.repeat([.4, 1., 1.5, 2.1, 3.7, 5.], 2)
    # The near-equal pairs (relative splitting below 1e-6) must have one POD scale.
    charge = np.kron(base, np.diag([1., 1.+1.e-7]))
    states, points, measured = [], [], []
    for a, width in ((1.+.7j, 4), (3.+.5j, 2)):
        w = (charge / (a-energy)) @ charge.conj().T
        left, _, right_h = np.linalg.svd(w)
        right = right_h.conj().T[:, :width]
        for s, port, orth in ((a, right, right), (a.conjugate(), w @ right, left[:, :width])):
            states.append((charge.conj().T @ port)/(s-energy[:, None]))
            points.extend([s] * width)
            measured.append((s, orth))
    # An exactly charge-dark superposition and an ordinary infinite-moment state.
    dark = np.linalg.svd(charge)[2].conj().T[:, -1]
    states.append(np.column_stack((dark, charge.conj().T[:, 0])))
    finite = len(points)
    points = np.array([*points, np.inf, np.inf])
    x = np.column_stack(states)
    o = charge @ x
    g, h = x.conj().T @ x, x.conj().T @ (energy[:, None] * x)
    real_power = 0.
    for a, orth in measured:
        phase = (energy-a)/(energy-a.conjugate())
        y = o + orth @ (orth.conj().T @ ((charge*(phase-1.)) @ x))
        real_power += np.sum(abs(y)**2, axis=0)/len(measured)
    assert np.linalg.norm(o[:, finite]) < 2.e-14 and real_power[finite] > 1.e-4

    def power(gg, hh, values, nodes, live):
        return np.asarray(_phase_charge_power(*map(jnp.asarray, (gg, hh, values, nodes, live))))
    norm = np.linalg.norm(o, axis=0)
    live = np.ones(x.shape[1], bool)
    np.testing.assert_allclose(power(g, h, norm, points, live), real_power, rtol=4e-13, atol=2e-12)
    scales = np.asarray(_density_gram_scale(jnp.asarray(g[None]), jnp.asarray(h[None]),
                        jnp.asarray(g.diagonal().real[None]), jnp.asarray(norm[None]),
                        jnp.asarray(points[None, :finite]), jnp.asarray(live[None])))[0]
    np.testing.assert_allclose(scales[:finite:2], scales[1:finite:2], atol=2e-15)
    # Rescale C, or change energy units with S and a -> k(S,a), C -> sqrt(k) C.
    # WQ on a conjugate port scales with W; the infinity block scales with C.
    # X*scale must give the same normalized latent covariance in either convention.
    for c, k in ((7., 1.), (np.sqrt(13.6), 13.6)):
        incident = np.where(points.imag < 0, c*c/k, 1.)
        col = c*incident / np.where(np.isfinite(points), k, 1.)
        many = col[:, None]*col
        g2, h2, o2 = g*many, k*h*many, c*col*norm
        changed = _density_gram_scale(jnp.asarray(g2[None]), jnp.asarray(h2[None]),
                          jnp.asarray(g2.diagonal().real[None]), jnp.asarray(o2[None]),
                          jnp.asarray(k*points[None, :finite]), jnp.asarray(live[None]))
        np.testing.assert_allclose(np.asarray(changed[0])*col, scales, rtol=2e-12, atol=2e-13)
    # Introduce gaps even inside one physical site's panel. Neither a dummy node
    # nor its matrix rows may change any live state's phase average.
    mask = np.ones(len(points)+3, bool)
    mask[[1, 7, -1]] = False
    gp, hp = (np.full((len(mask), len(mask)), 8.+13j) for _ in range(2))
    gp[np.ix_(mask, mask)], hp[np.ix_(mask, mask)] = g, h
    nodes = np.full(len(mask), 8.+31j); nodes[mask] = points
    norms = np.full(len(mask), 30.); norms[mask] = norm
    padded = power(gp, hp, norms, nodes, mask)
    np.testing.assert_allclose(padded[mask], real_power, rtol=4e-13, atol=2e-12)
    np.testing.assert_array_equal(padded[~mask], 0.)
