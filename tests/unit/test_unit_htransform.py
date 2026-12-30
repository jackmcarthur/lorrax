"""Consolidated LORRAX test suite: ``tests/unit/test_unit_htransform.py``.

Covers: test_nodal_htransform_cpu, test_htransform_band_window_cpu, test_htransform_centroid_carrier_cpu, test_htransform_qp_scissor_cpu, test_orbital_modern_route, test_pair_ws_cpu, test_ws_local_codes.
"""

# ==========================================================================
# Source: tests/test_nodal_htransform_cpu.py
# ==========================================================================
import functools
import itertools

import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from tests.conftest import host_ffi_available as _host_ffi_available  # noqa: E402


@pytest.fixture(autouse=True)
def _cpu_native_distrib_la_when_host_ffi_absent(monkeypatch):
    if jax.default_backend() == "cpu" and not _host_ffi_available():
        import distrib_la.resolve as dlr
        patched = dict(dlr._DISTRIBUTED_DEFAULT)
        patched[("solve_lu", "cpu")] = "native2d"
        patched[("eigh", "cpu")] = "auto"
        monkeypatch.setattr(dlr, "_DISTRIBUTED_DEFAULT", patched)

from bandstructure.fh_interp import (TOP_BLOCK_PAD, TOP_BLOCK_POWER,  # noqa: E402
                                     TOP_BLOCK_REFUSE, coarse_start_block,
                                     f_transform_eigs, log_top_block,
                                     newton_inv, top_block_eigh)
from common.ws_images import (pair_ws_code, pair_ws_code_fourier,  # noqa: E402
                              pair_ws_code_table, pair_ws_fourier,
                              pair_ws_images, pair_ws_weights)
from isdf.galerkin import _loewdin, _quadrature_metric  # noqa: E402

A = 0.5 * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]) * 10.0
KGRID = (4, 4, 4)
N_WINDOW, N_GUARD = 10, 5


def _oh():
    ops = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            S = np.zeros((3, 3))
            S[np.arange(3), perm] = signs
            ops.append(S)
    return ops


def _orbit(x0_cart):
    """Distinct images of one Cartesian point, folded into [0,1) crystal."""
    inv = np.linalg.inv(A)
    pts = []
    for S in _oh():
        f = np.mod((S @ x0_cart) @ inv, 1.0)
        f[np.isclose(f, 1.0)] = 0.0
        if not any(np.allclose(f, p) for p in pts):
            pts.append(f)
    return np.array(pts)


ORBIT_POINTS = (np.array([0.61, 0.23, 1.37]), np.array([1.83, 0.52, 0.29]),
                np.array([0.27, 2.41, 0.94]))
SITES = _orbit(ORBIT_POINTS[0])
RY_TO_MEV = 13605.693


def _sites(n_orbits):
    """``n_orbits`` general orbits, concatenated, and each site's orbit."""
    orbits = [_orbit(p) for p in ORBIT_POINTS[:n_orbits]]
    return (np.concatenate(orbits),
            np.repeat(np.arange(n_orbits), [len(o) for o in orbits]))


def _bloch(points, k_frac, fn, sites=None):
    """``M(k)_ij = sum_R e^{-2 pi i k.R} fn(|p_i + R - r_j|)`` for points
    ``p`` against the sites (the toy's one Bloch-sum convention)."""
    sites = SITES if sites is None else sites
    R = np.array(list(itertools.product(range(-3, 4), repeat=3)), float)
    d = points[:, None, None, :] + R[None, :, None, :] - sites[None, None, :, :]
    ph = np.exp(-2j * np.pi * (np.atleast_2d(k_frac) @ R.T))
    return np.einsum('qr,irj->qij', ph, fn(np.linalg.norm(d @ A, axis=-1)))


def _hamiltonian(k_frac, sites=None, onsite=None):
    """``H(k)_ij = sum_R e^{-2 pi i k.R} t(|r_i + R - r_j|)`` (Ry), plus an
    optional on-site term."""
    sites = SITES if sites is None else sites
    H = _bloch(sites, k_frac, lambda r: -0.4 * np.exp(-(r / 2.2) ** 2)
               * (r < 9.0), sites)
    if onsite is not None:
        H = H + np.diag(onsite)[None]
    return 0.5 * (H + np.conj(np.swapaxes(H, -1, -2)))


def _coarse_k():
    return np.stack(np.meshgrid(*[np.arange(n) / n for n in KGRID],
                                indexing='ij'), -1).reshape(-1, 3)


def _kernel(sites=None, onsite=None, nb=N_WINDOW + N_GUARD):
    """Coarse fH kernel of orthonormal nodal coefficients, class-major R."""
    E, C = np.linalg.eigh(_hamiltonian(_coarse_k(), sites, onsite))
    E, C = E[:, :nb], C[:, :, :nb]                  # C_k[nu, n]
    f_eps, a, n, shift = f_transform_eigs(E.T)
    f = np.asarray(f_eps).T
    X_k = np.einsum('kin,kn,kjn->kij', C, f, np.conj(C))
    X = np.fft.ifftn(X_k.reshape(KGRID + X_k.shape[1:]), axes=(0, 1, 2))
    return X.reshape((-1,) + X_k.shape[1:]), (a, n, shift), E, nb


@functools.lru_cache(maxsize=None)
def _ws_tables():
    images = pair_ws_images(KGRID, A, SITES, 3)
    return images, pair_ws_code_table(images)


@functools.lru_cache(maxsize=None)
def _default_kernel():
    """``_kernel()`` at its defaults, built once per process (read-only)."""
    return _kernel()


def _box(X_R, k):
    axes = [np.where(np.arange(m) >= (m + 1) // 2, np.arange(m) - m,
                     np.arange(m)) for m in KGRID]
    R = np.stack(np.meshgrid(*axes, indexing='ij'), -1).reshape(-1, 3)
    return np.einsum('qc,cij->qij', np.exp(-2j * np.pi * k @ R.T), X_R)


def _energies(fH_R, k, params, nb, fourier):
    X = np.asarray(fourier(fH_R, k))
    X = 0.5 * (X + np.conj(np.swapaxes(X, -1, -2)))
    values = np.linalg.eigvalsh(X)[:, :nb]          # f <= 0 ascending
    E, _res = newton_inv(*params, values)
    return np.asarray(E)[:, :N_WINDOW]


def _star_spread(fourier):
    fH_R, params, _, nb = _default_kernel()
    rng = np.random.default_rng(3)
    k0 = rng.random((6, 3))
    inv = np.linalg.inv(A)
    E0 = _energies(fH_R, k0, params, nb, fourier)
    worst = 0.0
    for S in _oh():
        M = A @ S.T @ inv                            # R_frac -> R_frac @ M
        kS = k0 @ np.linalg.inv(M).T
        ES = _energies(fH_R, kS, params, nb, fourier)
        worst = max(worst, float(np.abs(ES - E0).max()))
    return worst


def _check_node_set_folds_non_uniformly():
    inv = np.linalg.inv(A)
    wraps = {tuple(np.floor((S @ (SITES[0] @ A)) @ inv + 1e-9).astype(int))
             for S in _oh()}
    assert SITES.shape == (48, 3) and len(wraps) > 1


def _check_direct_eigh_is_exact_on_the_coarse_grid():
    fH_R, params, E, nb = _default_kernel()
    _, table = _ws_tables()
    got = _energies(fH_R, _coarse_k(), params, nb,
                    lambda X, k: pair_ws_code_fourier(X, table, k))
    np.testing.assert_allclose(got, E[:, :N_WINDOW], atol=1e-10)


def _check_ws_kernel_is_star_covariant_and_the_box_is_not():
    _, table = _ws_tables()
    ws = _star_spread(lambda X, k: pair_ws_code_fourier(X, table, k))
    box = _star_spread(_box)
    assert ws < 1e-10, ws                            # Ry: rounding
    assert box > 1e-4, box                           # the control fails


def _off_grid_error(fourier):
    """max |E - E_exact| (meV) of the window at random off-grid q."""
    fH_R, params, _, nb = _default_kernel()
    q = np.random.default_rng(13).random((8, 3)) - 0.5
    got = _energies(fH_R, q, params, nb, fourier)
    exact = np.linalg.eigvalsh(_hamiltonian(q))[:, :N_WINDOW]
    return RY_TO_MEV * float(np.abs(got - exact).max())


def _check_per_pair_ws_is_closer_off_the_grid_than_its_control_variants():
    """At 4^3 the per-pair images beat the sign-flipped displacement
    (d -> -d), one lattice image set per class and the box by >= 3x; every
    variant but the box is star-covariant, so only this test tells them
    apart (the audit's table: 2.16, 37.9, 10.1, 15.8 meV)."""
    images, table = _ws_tables()
    n = SITES.shape[0]

    def per_pair(img):
        return lambda X, k: pair_ws_fourier(
            np.moveaxis(X, 0, -1).reshape((n, n) + KGRID), img, k)

    err = {
        "per-pair": _off_grid_error(
            lambda X, k: pair_ws_code_fourier(X, table, k)),
        "sign-flipped": _off_grid_error(
            per_pair(dict(images, pos=-images["pos"]))),
        "lattice-only": _off_grid_error(
            per_pair(dict(images, pos=np.zeros_like(images["pos"])))),
        "box": _off_grid_error(_box),
    }
    assert err["per-pair"] < 4.0, err
    for variant in ("sign-flipped", "lattice-only", "box"):
        assert err[variant] > 3.0 * err["per-pair"], (variant, err)


def _check_quadrature_metric_and_loewdin_orthonormalize_sampled_values():
    """Phi = U / sqrt(v) with v constant on each orbit: NNLS returns w = v,
    the Gram is the identity, and C = W^{1/2} Phi G^{-1/2} is orthonormal."""
    rng = np.random.default_rng(11)
    nk, nb, n_mu = 9, 5, 12
    labels = np.repeat(np.arange(3), 4)
    v = np.array([0.5, 2.0, 1.3])[labels]
    U = np.linalg.qr(rng.standard_normal((nk, 2 * n_mu, nb))
                     + 1j * rng.standard_normal((nk, 2 * n_mu, nb)))[0]
    phi = np.moveaxis(U.reshape(nk, 2, n_mu, nb), -1, 1) / np.sqrt(v)
    w, gram = _quadrature_metric(phi, labels)        # phi (nk, nb, ns, n_mu)
    np.testing.assert_allclose(w, v, rtol=1e-10)
    inv_half, eps = _loewdin(gram)
    assert eps < 1e-10
    C = np.einsum('kmn,kmsv,v->knsv', inv_half, phi, np.sqrt(w)).reshape(
        nk, nb, -1)
    np.testing.assert_allclose(np.einsum('kna,kma->knm', np.conj(C), C),
                               np.broadcast_to(np.eye(nb), (nk, nb, nb)),
                               atol=1e-12)


def _check_quadrature_metric_weights_are_one_per_orbit():
    """On values no metric makes exactly orthonormal, ``w`` is constant on
    every orbit and is the NNLS of the orbit-folded least-squares system
    ``sum_nu w_nu Phi^H Phi = 1``; the per-node NNLS (the control: a metric
    that breaks the star) is not orbit-constant."""
    from scipy.optimize import nnls
    rng = np.random.default_rng(17)
    nk, nb, n_mu = 7, 4, 12
    labels = np.repeat(np.arange(3), 4)
    phi = (rng.standard_normal((nk, nb, 1, n_mu))
           + 1j * rng.standard_normal((nk, nb, 1, n_mu))) / np.sqrt(n_mu)
    w, gram = _quadrature_metric(phi, labels)
    rows = np.einsum('kmsv,knsv->kmnv', np.conj(phi), phi).reshape(-1, n_mu)
    lhs = np.concatenate([rows.real, rows.imag])
    rhs = np.concatenate([np.broadcast_to(np.eye(nb), (nk, nb, nb)).ravel(),
                          np.zeros(rows.shape[0])])
    fold = np.eye(3)[labels]                         # node -> orbit
    np.testing.assert_allclose(w, fold @ nnls(lhs @ fold, rhs)[0], rtol=1e-8)
    assert all(np.ptp(w[labels == o]) == 0.0 for o in range(3)), w
    free = nnls(lhs, rhs)[0]
    assert max(np.ptp(free[labels == o]) for o in range(3)) > 1e-2, free
    np.testing.assert_allclose(
        gram, np.einsum('kmsv,v,knsv->kmn', np.conj(phi), w, phi), atol=1e-12)


def _back_map_states(q, sites, labels, targets, onsite, nb, scale):
    """Exact values of the toy's lowest ``nb`` states: smeared, per-orbit
    scaled at the nodes (``Phi``, a non-unitary sampling) and smeared at the
    targets, ``(nq, nb, n)`` each, in one eigenvector gauge."""
    _, U = np.linalg.eigh(_hamiltonian(q, sites, onsite))
    U = U[:, :, :nb]
    smear = lambda r: np.exp(-(r / 1.1) ** 2) * (r < 6.0)
    nodes = scale[labels][None, :, None] * (_bloch(sites, q, smear, sites) @ U)
    at_t = _bloch(targets, q, smear, sites) @ U
    return np.swapaxes(nodes, 1, 2), np.swapaxes(at_t, 1, 2)


def _back_map_toy(scale=(1.0, 2.5)):
    """The back-map toy of the test above: two orbits (96 nodes) with a
    smeared, per-orbit-scaled sampling, 16 targets, 16 fitted / 9 returned
    bands, 4 coarse and 6 off-grid q.  One orbit per entry of ``scale``."""
    sites, labels = _sites(len(scale))
    onsite, nb = 0.05 * labels, 16
    targets = np.random.default_rng(23).random((16, 3))
    k = _coarse_k()
    E = np.linalg.eigvalsh(_hamiltonian(k, sites, onsite))[:, :nb]
    phi, at_t = _back_map_states(k, sites, labels, targets, onsite, nb,
                                 np.asarray(scale))
    q = np.concatenate([k[[0, 7, 22, 41]],
                        np.random.default_rng(31).random((6, 3)) - 0.5])
    return sites, labels, targets, E, phi, at_t, q


def _fine(ctilde, interp, E, q, n_win, **kw):
    import jax.numpy as jnp
    from jax.sharding import Mesh
    from bandstructure.bse_setup import compute_wfns_fi
    from ffi.fft import xla_reference
    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))
    with xla_reference():
        fine = compute_wfns_fi(
            ctilde=jnp.asarray(ctilde), B_at_mu=interp,
            enk_sigma=jnp.asarray(E.T), kgrid_co=KGRID, q_list=q,
            band_window_fi=(0, n_win), mesh_xy=mesh, **kw)
    psi = np.asarray(fine.psi_rmu_Y)[:, :, 0, :]
    return (np.asarray(fine.enk_full),
            np.einsum('qnt,qns->qts', psi, np.conj(psi)))


def _check_dropping_zero_weight_nodes_is_exact():
    """A node orbit with w = 0 has exactly zero rows of C = W^{1/2} Phi
    G^{-1/2}; dropping it from the rank axis, with every node kept as a
    back-map target, leaves the energies and the window projector at the
    targets unchanged up to roundoff: 4 ulp of max |E| per node on the
    rank axis (144 nodes, max |E| 18.4 Ry: 2.4e-12 Ry; measured 3.0 ulp,
    1.2e-14 Ry).  Three orbits, the middle one at w = 0: the two kept
    orbits resolve the 16 bands (min/max eigenvalue of G >= 0.046); one
    orbit alone does not (the red twin below)."""
    import jax.numpy as jnp
    import pytest
    from isdf.galerkin import NodalInterp
    if jax.device_count() < 4:
        pytest.skip("needs 4 host devices")
    sites, labels, _, E, phi, _, q = _back_map_toy((1.0, 2.5, 1.6))
    w, _ = _quadrature_metric(phi[:, :, None, :], labels)
    w = np.where(labels == 1, 0.0, w)                # orbit 2: zero weight
    inv_half, _ = _loewdin(np.einsum('kmv,v,knv->kmn', np.conj(phi), w, phi))
    ctilde = np.einsum('kmn,kmv,v->knv', inv_half, phi, np.sqrt(w))
    keep = w > 0.0
    assert keep.sum() == 96 and not np.any(ctilde[:, :, ~keep])
    e_all, p_all = _fine(ctilde, NodalInterp(jnp.asarray(phi), sites, A, 3, 1),
                         E, q, 9)
    e_kept, p_kept = _fine(
        ctilde[:, :, keep],
        NodalInterp(jnp.asarray(phi[:, :, keep]), sites[keep], A, 3, 1,
                    target=jnp.asarray(phi), target_frac=sites), E, q, 9)
    d_e = float(np.abs(e_kept - e_all).max())
    tol_e = 4 * phi.shape[-1] * np.finfo(np.float64).eps * float(np.abs(E).max())
    assert d_e <= tol_e, (RY_TO_MEV * d_e, RY_TO_MEV * tol_e)   # meV
    assert np.abs(p_kept - p_all).max() <= 1e-12 * np.abs(p_all).max()


def _check_loewdin_refuses_a_gram_singular_to_roundoff():
    """Red twin of the drop test: on the two-orbit toy one orbit alone does
    not resolve the 16 bands (rank 15 at Gamma, min/max eigenvalue ~1e-16,
    either sign run to run), so the drop leaves a singular Gram and
    ``_loewdin`` refuses it whichever side of zero roundoff puts it."""
    import pytest
    _, labels, _, _, phi, _, _ = _back_map_toy()
    w, _ = _quadrature_metric(phi[:, :, None, :], labels)
    w = np.where(labels == 1, 0.0, w)
    with pytest.raises(ValueError, match="not positive definite"):
        _loewdin(np.einsum('kmv,v,knv->kmn', np.conj(phi), w, phi))


def _check_face_route_matches_the_q_batched_route():
    """``compute_wfns_fi`` on the face route (``use_low_mem_eigh``, the
    nmu2 mesh backup) and on the q-batched route agree to 1e-12 on the
    back-map toy (2x2 host mesh): energies and window projectors."""
    import jax.numpy as jnp
    import pytest
    from isdf.galerkin import NodalInterp
    if jax.device_count() < 4:
        pytest.skip("needs 4 host devices")
    sites, labels, targets, E, phi, at_t, q = _back_map_toy()
    w, gram = _quadrature_metric(phi[:, :, None, :], labels)
    inv_half, _ = _loewdin(gram)
    ctilde = np.einsum('kmn,kmv,v->knv', inv_half, phi, np.sqrt(w))
    interp = lambda: NodalInterp(jnp.asarray(phi), sites, A, 3, 1,
                                 target=jnp.asarray(at_t), target_frac=targets)
    from unittest.mock import patch
    e_q, p_q = _fine(ctilde, interp(), E, q, 9)
    with patch.dict(os.environ, {"LORRAX_FORCE_DISTRIBUTED_LA": "1"}):
        e_f, p_f = _fine(ctilde, interp(), E, q, 9)
    assert np.abs(e_f - e_q).max() <= 1e-12 * np.abs(e_q).max()
    assert np.abs(p_f - p_q).max() <= 1e-12 * np.abs(p_q).max()


# ---------------------------------------------------------------------------
# The tests.  The ``_check_*`` helpers above are the individual properties,
# grouped by what they protect; each group is one test so a failure names the
# invariant and the first violated property.
# ---------------------------------------------------------------------------

def test_ws_kernel_is_exact_on_grid_star_covariant_and_beats_its_controls():
    """The direct eigh of the WS-continued node-pair kernel reproduces f(eps)
    exactly on the coarse grid, is star-invariant to rounding where the box
    is not, and off the grid is closer to the exact bands than the
    sign-flipped, lattice-only and box controls.  The hsuite path is on the
    grid at its corners and cannot see the last two."""
    _check_node_set_folds_non_uniformly()      # the premise: the box must fail
    _check_direct_eigh_is_exact_on_the_coarse_grid()
    _check_ws_kernel_is_star_covariant_and_the_box_is_not()
    _check_per_pair_ws_is_closer_off_the_grid_than_its_control_variants()


def test_quadrature_metric_loewdin_and_its_refusal():
    """The orbit-tied NNLS metric and the Loewdin step make sampled nodal
    values exactly orthonormal, the weights are one per orbit (and the
    per-node control is not), and a Gram singular to roundoff is refused
    either side of zero."""
    _check_quadrature_metric_and_loewdin_orthonormalize_sampled_values()
    _check_quadrature_metric_weights_are_one_per_orbit()
    _check_loewdin_refuses_a_gram_singular_to_roundoff()


def test_back_map_routes_and_zero_weight_drop():
    """On the back-map toy: dropping a zero-weight orbit from the rank axis
    leaves the energies and window projectors at the targets unchanged to
    roundoff, and the face route (``use_low_mem_eigh``) agrees with the
    q-batched route to 1e-12.  The hsuite takes the q-batched route only
    (``linalg = local``)."""
    _check_dropping_zero_weight_nodes_is_exact()
    _check_face_route_matches_the_q_batched_route()


def test_fit_refuses_non_orbit_closed_nodes():
    """A node (or ISDF centroid) set that a spatial operation maps off itself
    is refused before anything is sampled, naming the remedy; the set with its
    image is one orbit.  The hsuite's k-means always produces closed sets, so
    this refusal is reached nowhere else."""
    import types
    import pytest
    from isdf import galerkin
    sym = types.SimpleNamespace(
        sym_matrices=np.array([np.eye(3, dtype=int), np.diag([-1, 1, 1])]),
        translations=np.zeros((2, 3)))
    meta = types.SimpleNamespace(nspinor=1, mu_basis=None, fft_grid=(6, 6, 6))
    closed = np.array([[1, 2, 3], [5, 2, 3]])          # x -> -x mod 6
    labels, n_ops = galerkin._orbit_labels(closed, meta.fft_grid, sym, "nodes")
    assert n_ops == 2 and np.unique(labels).size == 1
    with pytest.raises(ValueError, match=r"not orbit-closed.*--no-symmetries"):
        galerkin._orbit_labels(closed[:1], meta.fft_grid, sym, "nodes")
    # The same points on a doubled lattice are one orbit too.
    labels2, _ = galerkin._orbit_labels(2 * closed, (12, 12, 12), sym, "nodes")
    assert np.array_equal(labels2, labels)
    from common.collectives import single_device_mesh
    fit = lambda **kw: galerkin.fit_galerkin_basis(
        None, sym, meta, kw.pop("centroids"), single_device_mesh(), (0, 2),
        centroid_lattice=meta.fft_grid, **kw)
    with pytest.raises(ValueError, match="the nodes are not orbit-closed"):
        fit(centroids=closed[:1])
    with pytest.raises(ValueError, match="ISDF centroids .targets. are not"):
        fit(centroids=closed[:1], node_indices=closed, node_lattice=meta.fft_grid)


def test_top_block_small_gap_refines_beyond_sixteen_steps():
    """A healthy exact basis can require more than sixteen power steps.

    The independent dense Hermitian reference has no sampling or nodal metric
    approximation. Its close spectral separation makes the former iteration
    cap fail the unchanged residual guard, while bounded refinement recovers
    both target eigenpairs without changing their accuracy requirement.
    """
    import pytest
    from bandstructure.fh_interp import TOP_BLOCK_TOL

    rng = np.random.default_rng(20261023)
    z = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    q = np.linalg.qr(z)[0]
    spectrum = np.array([2., 1., .99, .85, .78, .6, .4, .1])
    k = -(q * spectrum) @ q.conj().T
    x0 = rng.normal(size=(8, 4)) + 1j * rng.normal(size=(8, 4))
    short = jax.jit(lambda k, x: top_block_eigh(k, x, (0, 2), max_iter=16))(k, x0)
    with pytest.raises(RuntimeError, match="top_block_not_converged"):
        log_top_block(lambda *_: None, "exact dense control", 2, short[2], short[3])
    values, vectors, steps, residual = jax.jit(
        lambda k, x: top_block_eigh(k, x, (0, 2)))(k, x0)
    values, vectors = np.asarray(values)[:2], np.asarray(vectors)[:, :2]
    reference = np.linalg.eigvalsh(k)[:2]
    np.testing.assert_allclose(values, reference, rtol=0, atol=2e-12)
    np.testing.assert_allclose(vectors.conj().T @ vectors, np.eye(2), atol=2e-12)
    relative = np.linalg.norm(k @ vectors - vectors * values, axis=0) / abs(values)
    assert np.max(relative) <= 1.1 * TOP_BLOCK_TOL
    assert int(steps) > 16 and float(residual) <= TOP_BLOCK_TOL
    print(f"TOP_BLOCK_SMALL_GAP PASS: short={float(short[3]):.3e}, "
          f"refined={float(residual):.3e}, steps={int(steps)}")


def test_path_energy_reference_roundtrip(tmp_path):
    """The file's relative energies plus its receipt recover absolute energies."""
    from tests._wave_fixtures import _lazy_import_driver
    write_bands_to_file = _lazy_import_driver("bandstructure.htransform").write_bands_to_file
    from common.units import RYD_TO_EV

    absolute = np.array([[.25, .5], [.375, .625]])
    reference = 1.125
    path = tmp_path / "bands.dat"
    write_bands_to_file(str(path), absolute - reference,
                        np.array([[0., 0., 0.], [.5, 0., 0.]]),
                        np.array([0., .5]), energy_reference_ry=reference)
    header = next(line for line in path.read_text().splitlines()
                  if line.startswith("# energy_reference_eV="))
    offset = float(header.split("=", 1)[1])
    data = np.loadtxt(path)
    assert data.shape == (4, 7)
    np.testing.assert_allclose(offset, reference * RYD_TO_EV, rtol=0, atol=1e-14)
    np.testing.assert_allclose(data[:, 6].reshape(2, 2) + offset,
                               absolute * RYD_TO_EV, rtol=0, atol=6e-9)


# ==========================================================================
# Source: tests/test_htransform_band_window_cpu.py
# ==========================================================================
import os
from types import SimpleNamespace

import numpy as np
import pytest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SI_SOC_GW_IN = os.path.join(HERE, "..", "examples", "Si_soc", "lorrax", "lorrax.in")
quiet = lambda *a, **k: None


def _window(params, nelec, guard_bands=4):
    from bandstructure.fh_interp import band_window
    from gw.gw_config import resolve_band_request
    kgrid = params.get("_expected_kgrid") or (6, 6, 6)
    resolve_band_request(params, SimpleNamespace(nelec=nelec, kgrid=kgrid), quiet)
    lines = []
    return band_window(params, guard_bands, lines.append), lines


def test_si_soc_gw_input_file_returns_its_qp_bands():
    from gw.gw_config import read_lorrax_input
    params = read_lorrax_input(SI_SOC_GW_IN)
    (n_return, n_fit), lines = _window(params, nelec=8)
    assert (n_return, n_fit) == (28, 32)      # bands 1-28 as sigma.inp, 4 guards
    assert len(lines) == 1 and "number_cond_bands_coarse" in lines[0]
    assert params["kpoints_crystal_b"]["segments"]   # the path is in lorrax.in too


def test_number_bands_protected_sets_the_window(tmp_path):
    from gw.gw_config import read_lorrax_input
    deck = tmp_path / "gw.in"
    deck.write_text("[cohsex]\nsys_dim = 3\nnumber_bands = 60\n"
                    "number_bands_protected = 28\nnumber_cond_bands_coarse = 16\n")
    (n_return, n_fit), _lines = _window(read_lorrax_input(str(deck)), nelec=8,
                                        guard_bands=2)
    assert (n_return, n_fit) == (28, 30)


def test_qp_rotations_scissor_above_the_qp_block(tmp_path, monkeypatch, caplog):
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    import file_io.qp_wfn as qp_wfn
    import file_io.restart_bundle as restart_bundle
    from bandstructure import fh_interp

    nk, nb_fit, nb_qp, nelec, rank = 4, 8, 6, 2, 3
    rng = np.random.default_rng(20261025)
    dft = np.sort(rng.uniform(-0.5, 1.0, (nk, nb_fit)), axis=1)          # Ry
    e_qp = dft[:, :nb_qp] + rng.uniform(0.0, 0.05, (nk, nb_qp))
    u = np.broadcast_to(np.eye(nb_qp), (nk, nb_qp, nb_qp)).astype(np.complex128)
    path = tmp_path / "qp_wfn_rotations.h5"
    path.write_bytes(b"")
    monkeypatch.setattr(qp_wfn, "refuse_conflicting_qp_state_sources",
                        lambda **k: None)
    monkeypatch.setattr(qp_wfn, "authenticate_qp_rotations_source_wfn",
                        lambda *a, **k: None)
    monkeypatch.setattr(restart_bundle, "read_qp_rotations_artifact", lambda p: {})
    monkeypatch.setattr(restart_bundle, "validate_qp_rotations_frame",
                        lambda *a, **k: (u, e_qp, (0, nb_qp)))
    mesh = Mesh(np.array(jax.devices()[:1]), ("x",))
    ctilde = jax.device_put(
        jnp.asarray(rng.standard_normal((nk, nb_fit, rank)).astype(np.complex128)),
        NamedSharding(mesh, P()))
    with caplog.at_level("INFO", logger="lorrax.bandstructure.fh_interp"):
        _c, enk, corrected = fh_interp.resolve_qp_hamiltonian_state(
            basis=SimpleNamespace(ctilde=ctilde, band_range=(0, nb_fit)),
            enk_sigma=dft.T, sym=SimpleNamespace(unfolded_kpts=None),
            meta=SimpleNamespace(kgrid=None), wfn=SimpleNamespace(nelec=nelec),
            wfn_path="WFN.h5", qp_rotations_file=str(path))
    shift = float(np.mean((e_qp - dft[:, :nb_qp])[:, nelec:]))
    enk = np.asarray(enk)
    assert corrected == (0, nb_fit)    # no DFT guard boundary left to refuse
    assert np.allclose(enk[:nb_qp], e_qp.T, atol=1e-6)
    assert np.allclose(enk[nb_qp:], dft[:, nb_qp:].T + shift, atol=1e-6)
    lines = [r.getMessage() for r in caplog.records if "QP scissor" in r.getMessage()]
    assert len(lines) == 1 and f"[{nb_qp}, {nb_fit})" in lines[0]


# ==========================================================================
# Source: tests/test_htransform_centroid_carrier_cpu.py
# ==========================================================================
import re
import runtime
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh,NamedSharding,PartitionSpec as P
from bandstructure.bse_setup import _project_fine_wfns
jax.config.update('jax_enable_x64',True)


@pytest.mark.parametrize('side,ns,output',[(2,1,14),(2,2,16),(3,1,15),(3,2,18)])
def test_physical_targets_project_directly_to_distributed_carrier(side,ns,output):
    if jax.device_count()<side*side:
        pytest.skip('requires nine virtual CPU devices')
    mesh=Mesh(np.array(jax.devices()[:side*side]).reshape(side,side),('x','y'))
    logical,nq,rank,nb=13,1,side*side*2,side
    target=-(-(ns*logical)//(side*side))*(side*side)
    rng=np.random.default_rng(537+side+ns)
    L=rng.normal(size=(nq,target,rank))+1j*rng.normal(size=(nq,target,rank))
    L[:,ns*logical:]=np.nan
    U=np.eye(rank,dtype=complex)[None]
    lam=-np.arange(1,rank+1,dtype=float)[None]
    face=NamedSharding(mesh,P(None,'x','y'))
    rep=NamedSharding(mesh,P())
    y=NamedSharding(mesh,P(None,None,None,'y'))
    x=NamedSharding(mesh,P(None,'x',None,None))
    @jax.jit(in_shardings=(rep,face,face),out_shardings=(y,x))
    def project(lam,U,L):
        _,psi,_=_project_fine_wfns(lam,U,L,0,nb,ns,logical,output)
        return psi,jnp.transpose(psi,(0,3,1,2))
    args=(jax.device_put(lam,rep),jax.device_put(U,face),jax.device_put(L,face))
    exe=project.lower(*args).compile()
    py,px=exe(*args)
    exact=(L[:,:ns*logical,:nb]/(-lam[:,None,:nb])).reshape(nq,ns,logical,nb).transpose(0,3,1,2)
    wanted=np.pad(exact,((0,0),(0,0),(0,0),(0,output-logical)))
    np.testing.assert_allclose(np.asarray(py),wanted,rtol=1e-14,atol=1e-14)
    np.testing.assert_allclose(np.asarray(px),wanted.transpose(0,3,1,2),rtol=1e-14,atol=1e-14)
    assert py.sharding.is_equivalent_to(y,4)
    assert px.sharding.is_equivalent_to(x,4)
    # Reject both full-face materialization and an odd physical-mu complex
    # intermediate in the actual optimized projector (not a mock kernel).
    hlo=exe.as_text()
    assert not re.search(r'c128\[[^\]]*\b13\b[^\]]*\]',hlo)
    full_psi = nq*ns*output*nb
    for line in hlo.splitlines():
        if ' all-gather(' not in line or not any(owner in line for owner in ('jit(project)/div','jit(_take)/gather')):
            continue
        dims=re.search(r'= c128\[([^\]]+)\]',line)
        assert dims is not None
        assert np.prod([int(n) for n in dims[1].split(',')]) < full_psi,line



@pytest.mark.parametrize('side,ns', [(2,1),(2,2),(3,1),(3,2)])
def test_actual_bundle_epilogue_crops_q_on_legal_output_shardings(side,ns):
    import ast
    from functools import partial
    from pathlib import Path
    if jax.device_count()<side*side:
        pytest.skip('requires nine virtual CPU devices')
    mesh=Mesh(np.array(jax.devices()[:side*side]).reshape(side,side),('x','y'))
    nqpad,nb,rank=3*side*side,2*side+1,3*side*side
    mu=-(-13//(side*side))*(side*side)
    nq=2*side*side+1
    rep=NamedSharding(mesh,P())
    q4=NamedSharding(mesh,P(('x','y'),None,None,None))
    q3=NamedSharding(mesh,P(('x','y'),None,None))
    q2=NamedSharding(mesh,P(('x','y'),None))
    outY=NamedSharding(mesh,P(None,None,None,'y'))
    outX=NamedSharding(mesh,P(None,'x',None,None))
    cs=NamedSharding(mesh,P(None,('y','x'),None))
    source=Path(__file__).parents[2]/'src/bandstructure/bse_setup.py'
    node=next(n for n in ast.walk(ast.parse(source.read_text()))
              if isinstance(n,ast.FunctionDef) and n.name=='_build_bundle')
    from common.staged_reshard import batch_to_face_reshard
    namespace=dict(jax=jax,jnp=jnp,partial=partial,out_Y=outY,out_X=outX,
                   rep=rep,coeff_sh=cs,return_coeffs=True,nq=nq,nb_fi=nb,
                   nspinor=ns,mu_out=mu,mu_divisor=side,mesh_xy=mesh,
                   NamedSharding=NamedSharding,P=P,batch_to_face_reshard=batch_to_face_reshard)
    exec(compile(ast.fix_missing_locations(ast.Module(body=[node],type_ignores=[])),str(source),'exec'),namespace)
    program=namespace['_build_bundle']()
    psi=np.arange(nqpad*nb*ns*mu).reshape(nqpad,nb,ns,mu).astype(complex)
    c=np.arange(nqpad*rank*nb).reshape(nqpad,rank,nb).astype(complex)
    e=np.arange(nqpad*nb).reshape(nqpad,nb).astype(float)
    args=(jax.device_put(psi,q4),jax.device_put(e,q2),jax.device_put(e,q2),jax.device_put(c,q3))
    exe=program.lower(*args).compile()
    actual=exe(*args)
    for observed,wanted in zip(actual,(psi[:nq],psi[:nq].transpose(0,3,1,2),e[:nq],e[:nq],c[:nq])):
        np.testing.assert_array_equal(np.asarray(observed),wanted)
    assert actual[0].sharding.is_equivalent_to(outY,4)
    assert actual[1].sharding.is_equivalent_to(outX,4)
    assert actual[4].sharding.is_equivalent_to(cs,3)
    hlo=exe.as_text()
    # These exact full-payload local shapes are the former eager-crop defect.
    for shape in ((nq,nb,ns,mu),(nqpad,nb,ns,mu),(nq,rank,nb),(nqpad,rank,nb)):
        assert 'c128['+','.join(map(str,shape))+']' not in hlo,hlo


@pytest.mark.parametrize('side,ns', [(2,1),(2,2),(2,4),(3,1),(3,2),(3,4)])
def test_fine_wavefunction_chunks_export_only_requested_coefficients(monkeypatch,side,ns):
    """Actual public solve/projection, odd bands/targets, with a fixed-gauge oracle.

    The optional bank must disappear at the compiled chunk boundary, before
    Python drops it. Internal eigenvectors are still needed to form psi.
    """
    from bandstructure import bse_setup as B
    from ffi.fft import xla_reference
    from isdf.galerkin import NodalInterp
    if jax.device_count()<side*side:
        pytest.skip('requires nine virtual CPU devices')
    mesh=Mesh(np.array(jax.devices()[:side*side]).reshape(side,side),('x','y'))
    processes,nb,logical=side*side,5,13
    divisor=int(np.lcm(processes,ns))
    rank=-(-nb//divisor)*divisor
    target_carrier=-(-(ns*logical)//processes)*processes
    rng=np.random.default_rng(847+side+ns)
    target=rng.normal(size=(1,nb,target_carrier))+1j*rng.normal(size=(1,nb,target_carrier))
    target[:,:,ns*logical:]=0
    coeff_sh=NamedSharding(mesh,P(None,None,('x','y')))
    coeff=jax.device_put(np.eye(rank,dtype=complex)[None,:nb],coeff_sh)
    basis=NodalInterp(coeff,np.zeros((rank//ns,3)),np.eye(3),3,ns,
        target=jax.device_put(target,coeff_sh),target_frac=np.zeros((logical,3)))
    chunks=[]
    original=B.admit_node_route

    def observe(stage,program,operands,**kw):
        route,executable=original(stage,program,operands,**kw)
        chunks.append(executable)
        return route,executable

    monkeypatch.setattr(B,'admit_node_route',observe)
    outputs=[]
    with xla_reference():
        if side == 3 and ns == 4:
            monkeypatch.setenv("LORRAX_FORCE_DISTRIBUTED_LA", "1")
        for keep in (True,False):
            outputs.append(B.compute_wfns_fi(ctilde=coeff,B_at_mu=basis,
                enk_sigma=jnp.arange(-3.,2.)[:,None],kgrid_co=(1,1,1),
                q_list=np.zeros((1,3)),band_window_fi=(1,4),mesh_xy=mesh,
                return_coeffs=keep))
    kept,omitted=outputs
    assert len(chunks)==2
    assert chunks[0].out_info[2].shape==(processes,rank,3)
    assert chunks[1].out_info[2] is None,'discarded coefficients still leave the priced chunk'
    assert not hasattr(omitted,'coeffs_fi')
    for name in ('enk_full','lam_fi','psi_rmu_Y','psi_rmuT_X'):
        left,right=np.asarray(getattr(kept,name)),np.asarray(getattr(omitted,name))
        np.testing.assert_array_equal(left,right)
    np.testing.assert_allclose(np.asarray(kept.enk_full),[[-2.,-1.,0.]],atol=5e-13)
    c=np.asarray(kept.coeffs_fi)[0]
    phase=c[np.arange(1,4),np.arange(3)]
    np.testing.assert_allclose(np.abs(phase),1.,atol=3e-13)
    np.testing.assert_allclose(c,np.eye(rank)[:,1:4]*phase,atol=3e-13)
    exact=target[0,1:4,:ns*logical].reshape(3,ns,logical)*phase[:,None,None]
    padded=np.pad(exact,((0,0),(0,0),(0,kept.n_mu_carrier-logical)))[None]
    np.testing.assert_allclose(np.asarray(kept.psi_rmu_Y),padded,rtol=3e-13,atol=3e-13)
    np.testing.assert_allclose(np.asarray(kept.psi_rmuT_X),padded.transpose(0,3,1,2),rtol=3e-13,atol=3e-13)


# ==========================================================================
# Source: tests/test_htransform_qp_scissor_cpu.py
# ==========================================================================
import os

import numpy as np
import pytest

from file_io.restart_bundle import read_eqp_energies
from gw.eqp_bgw import write_bgw_eqp

HERE__htransform_qp_scissor = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WFN = os.path.join(HERE__htransform_qp_scissor, "hsuite", "fixture_na", "WFN.h5")
RY = 13.6056980659
NB_DFT, NB_EQP, NELEC = 8, 6, 2


@pytest.fixture(scope="module")
def case():
    from ffi import _services
    _services.ensure_on_path()
    from symmetry_maps import (reduce_full_bz_to_file_wedge,
                               unfold_file_wedge_to_full_bz)
    from wfn_loader import WfnLoader

    sym = WfnLoader(WFN).symmetry()
    rng = np.random.default_rng(20261024)
    e_w = np.sort(rng.uniform(-5.0, 10.0, (int(sym.nk_red), NB_DFT)), axis=1)
    q_w = e_w[:, :NB_EQP] + rng.uniform(-0.5, 0.5, (int(sym.nk_red), NB_EQP))
    k_full = np.asarray(sym.unfolded_kpts, dtype=np.float64)
    k_wedge = np.asarray(reduce_full_bz_to_file_wedge(sym, k_full))
    e_full = np.asarray(unfold_file_wedge_to_full_bz(sym, e_w))
    q_full = np.asarray(unfold_file_wedge_to_full_bz(sym, q_w))
    return sym, k_wedge, e_w, q_w, e_full, q_full


def _eqp(path, case, nb):
    _sym, k_wedge, e_w, q_w, _e, _q = case
    write_bgw_eqp(str(path), k_wedge, e_w[:, :nb], q_w[:, :nb], band_offset=0)
    return str(path)


def test_bands_above_the_eqp_file_get_the_mean_conduction_shift(
        case, tmp_path, caplog):
    from bandstructure.fh_interp import qp_window_energies
    sym, _k, _ew, _qw, e_full, q_full = case
    eqp = _eqp(tmp_path / "eqp1.dat", case, NB_EQP)
    with caplog.at_level("INFO", logger="lorrax.bandstructure.fh_interp"):
        got = np.asarray(qp_window_energies(
            eqp, sym, (0, NB_DFT), e_full.T / RY, NELEC))
    lines = [r.getMessage() for r in caplog.records if "QP scissor" in r.getMessage()]
    shift = float(np.mean((q_full - e_full[:, :NB_EQP])[:, NELEC:]))
    assert np.allclose(got[:NB_EQP], q_full.T / RY, atol=1e-12)
    assert np.allclose(got[NB_EQP:], (e_full[:, NB_EQP:].T + shift) / RY,
                       atol=1e-12)
    assert len(lines) == 1 and f"{shift:+.4f} eV" in lines[0]
    assert f"[{NB_EQP}, {NB_DFT})" in lines[0]


def test_window_inside_the_eqp_file_is_unchanged(case, tmp_path, caplog):
    from bandstructure.fh_interp import qp_window_energies
    sym, _k, _ew, _qw, e_full, _q = case
    eqp = _eqp(tmp_path / "eqp1.dat", case, NB_EQP)
    with caplog.at_level("INFO", logger="lorrax.bandstructure.fh_interp"):
        got = qp_window_energies(eqp, sym, (0, NB_EQP),
                                 e_full[:, :NB_EQP].T / RY, NELEC)
    assert np.array_equal(np.asarray(got),
                          np.asarray(read_eqp_energies(eqp, sym, (0, NB_EQP))))
    assert not any("QP scissor" in r.getMessage() for r in caplog.records)


def test_eqp_file_without_conduction_bands_refuses(case, tmp_path):
    from bandstructure.fh_interp import qp_window_energies
    sym, _k, _ew, _qw, e_full, _q = case
    eqp = _eqp(tmp_path / "eqp1.dat", case, NELEC)
    with pytest.raises(ValueError, match="below the first conduction band"):
        qp_window_energies(eqp, sym, (0, NB_DFT), e_full.T / RY, NELEC)


def _si_path(tmp_path):
    """Si's qe/04-bands path (L-G-X-U|K-G), QE's own counts."""
    from gw.gw_config import read_lorrax_input
    deck = tmp_path / "ht.in"
    deck.write_text(
        "[cohsex]\nsys_dim = 3\nnval = 8\nncond = 16\n\n"
        "K_POINTS crystal_b\n6\n"
        "0.5 0.5 0.5 50  ! L\n0.0 0.0 0.0 50  ! G\n0.0 0.5 0.5 50  ! X\n"
        "0.25 0.625 0.625 1  ! U\n0.375 0.75 0.375 50  ! K\n"
        "0.0 0.0 0.0 50  ! G\n")
    return read_lorrax_input(str(deck))


def test_crystal_b_counts_are_steps_to_the_next_corner(tmp_path):
    """The path QE writes has 202 points; read from the end corner it had 153."""
    from bandstructure.fh_interp import generate_kpath_from_qe_segments
    kpts, nodes, _labels = generate_kpath_from_qe_segments(
        _si_path(tmp_path), None)
    kpts = np.asarray(kpts)
    assert kpts.shape == (202, 3)
    assert nodes.tolist() == [0, 50, 100, 150, 151, 201]
    assert np.allclose(kpts[1], [0.49, 0.49, 0.49])
    assert np.allclose(kpts[151], [0.375, 0.75, 0.375])


def test_exciton_q_floor_reads_the_same_counts(tmp_path):
    try:
        from bse.exciton_bands import apply_q_per_segment
    except RuntimeError as exc:          # the host FFI library is not built
        pytest.skip(str(exc).splitlines()[0])
    params = _si_path(tmp_path)
    assert apply_q_per_segment(params, 1) == 202
    assert apply_q_per_segment(params, 2) == 203   # only U|K is raised


# ==========================================================================
# Source: tests/test_orbital_modern_route.py
# ==========================================================================
from types import SimpleNamespace

from bandstructure import orbital  # noqa: E402
from file_io import dipole  # noqa: E402
from psp.orbital_response import (  # noqa: E402
    orbital_magnetization, orbital_pieces_at_k)

_R = np.diag([1.0, -1.0, -1.0])          # C2 about x: polar = axial action


def _velocity(rng, nb):
    a = rng.standard_normal((3, nb, nb)) + 1j * rng.standard_normal((3, nb, nb))
    return a + np.conj(np.swapaxes(a, 1, 2))


def test_orbital_identities_sos_full_bz_and_per_parent_sum():
    # SOS pieces equal the thermodynamic moment.
    rng = np.random.default_rng(1)
    v, e = _velocity(rng, 8), np.sort(rng.standard_normal(8))
    mu = 0.5 * (e[2] + e[3])
    pa, pb = orbital_pieces_at_k(v, e, 3, 1e-8)
    sos = 0.5 * (pa - 2 * mu * pb).sum(axis=(1, 2)).imag
    lib = np.asarray(orbital_magnetization(v, e, mu_ry=mu, width_ry=0.0))
    np.testing.assert_allclose(sos, lib, atol=1e-12)

    # The star-weighted parent total with axial weights equals the full-BZ sum.
    rng = np.random.default_rng(2)
    nb, nelec = 12, 4
    v, e = _velocity(rng, nb), np.sort(rng.standard_normal(nb))
    v_image = np.einsum("ab,bnm->anm", _R, v)      # velocity at C2x k
    sym = SimpleNamespace(
        irr_idx_k=np.array([0, 0]), nk_tot=2, active_symmetry_rows=[0, 1],
        cartesian_action=lambda rows, axial, time_odd: np.stack(
            [np.eye(3), _R])[np.asarray(rows)])
    mu, E_top, m = orbital.orbital_totals(
        v[None], e[None], sym, nelec=nelec - 1e-7, width_ry=None,
        deps_tol_ry=1e-8)                           # a float count, as QE writes
    assert mu == 0.5 * (e[nelec - 1] + e[nelec]) and E_top == e[-1]
    full = 0.5 * sum(np.asarray(orbital_magnetization(
        x, e, mu_ry=mu, width_ry=0.0)) for x in (v, v_image))
    np.testing.assert_allclose(m, full, atol=1e-12)
    assert abs(m[0]) > 1e-3                         # the check sees a moment

    # Three parents, file band order, Fermi-Dirac: the traced total equals
    # the per-parent sum.
    rng = np.random.default_rng(5)
    nb, nelec, kT = 10, 4.0, 0.05
    v = np.stack([_velocity(rng, nb) for _ in range(3)])
    e = np.stack([rng.permutation(np.linspace(-1, 2, nb)) + 0.01 * rng.standard_normal(nb)
                  for _ in range(3)])
    sym = SimpleNamespace(
        irr_idx_k=np.array([0, 1, 1, 2, 2, 2]), nk_tot=6,
        active_symmetry_rows=[0],
        cartesian_action=lambda rows, axial, time_odd: np.eye(3)[None])
    mu, _, m = orbital.orbital_totals(v, e, sym, nelec=nelec, width_ry=kT,
                                      deps_tol_ry=1e-8)
    w = np.array([1, 2, 3]) / 6.0
    ref = sum(w[p] * np.asarray(orbital_magnetization(v[p], e[p], mu_ry=mu,
                                                      width_ry=kT))
              for p in range(3))
    np.testing.assert_allclose(m, ref, atol=1e-13)
    assert np.abs(ref).max() > 1e-3


# ==========================================================================
# Source: tests/test_pair_ws_cpu.py
# ==========================================================================
import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from common.ws_images import (WS_TIE_TOL_BOHR2, pair_ws_embed,  # noqa: E402
                              pair_ws_fourier, pair_ws_images, pair_ws_weights)

FCC = 10.26 * np.array([[0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
SKEW = np.array([FCC[0], FCC[0] + FCC[1], 2 * FCC[0] - FCC[1] + FCC[2]])
HEX = 5.97 * np.array([[1, 0, 0], [-.5, np.sqrt(3) / 2, 0], [0, 0, 6.0]])
CASES = [((4, 4, 4), FCC, 3), ((3, 3, 3), SKEW, 3), ((9, 9, 1), HEX, 2)]


def _pos(n, kgrid, seed):
    r = np.random.default_rng(seed).random((n, 3))
    if kgrid[2] == 1:
        r[:, 2] = 0.4 + 0.2 * r[:, 2]
    return r


def _weights(tab, c):
    return np.asarray(pair_ws_weights(tab["pos"], tab["a"][c], tab["b"][c],
                                      tab["valid"][c], tab["tol"]))


def test_ws_table_holds_every_minimal_image_and_embeds_consistently():
    """The per-pair Wigner-Seitz table holds every minimal image (brute force), a periodic vacuum axis refuses, and the embedding keeps every coarse sample, is Hermitian and equals the k-list Fourier form."""
    # --- table_holds_every_minimal_image
    for (kgrid, lat, dim) in CASES:
        r = _pos(14, kgrid, 1)
        tab = pair_ws_images(kgrid, lat, r, dim)
        G = lat @ lat.T
        T = np.stack(np.meshgrid(*[np.arange(-6, 7) if n > 1 else np.zeros(1)
                                   for n in kgrid], indexing="ij"), -1).reshape(-1, 3)
        d = (r[:, None, :] - r[None, :, :]).reshape(-1, 3)
        Ng = np.asarray(kgrid)
        for c in range(tab["img"].shape[0]):
            rep = np.mod(tab["img"][c, 0], Ng)
            rep = np.where(rep >= (Ng + 1) // 2, rep - Ng, rep)  # box representative
            allv = rep + T * Ng                                  # the class, |T| <= 6
            u = allv[None, :, :] + d[:, None, :]
            d2 = np.einsum("pti,ij,ptj->pt", u, G, u)
            best = d2 <= d2.min(axis=1, keepdims=True) + WS_TIE_TOL_BOHR2
            cand = {tuple(v) for v in tab["img"][c][tab["valid"][c]]}
            need = {tuple(np.rint(allv[t]).astype(int)) for t in np.unique(np.nonzero(best)[1])}
            assert need <= cand
            w = _weights(tab, c).reshape(-1, tab["img"].shape[1])
            np.testing.assert_allclose(w.sum(axis=1), 1.0, atol=1e-14)
            img = tab["img"][c]
            for p in range(len(d)):                               # weights = 1/N_deg on the minima
                sel = {tuple(img[t]) for t in np.flatnonzero(w[p] > 0)}
                mins = {tuple(np.rint(allv[t]).astype(int)) for t in np.flatnonzero(best[p])}
                assert sel == mins
        if lat is SKEW:                     # minimal images 3 supercells from the box
            N = np.asarray(kgrid)
            box = np.mod(tab["img"], N)
            box = np.where(box >= (N + 1) // 2, box - N, box)
            assert np.abs((tab["img"] - box) // N)[tab["valid"]].max() >= 3

    # --- refuses_a_periodic_vacuum_axis
    with pytest.raises(ValueError):
        pair_ws_images((4, 4, 2), HEX, np.full((2, 3), 0.1), 2)

    # --- embedding_keeps_every_coarse_sample_and_hermiticity
    for (cg, fg, lat, dim) in [((3, 3, 3), (6, 6, 6), FCC, 3),
                                              ((4, 4, 1), (6, 6, 1), HEX, 2)]:
        n = 6
        rng = np.random.default_rng(0)
        A = rng.standard_normal((n, n) + cg) + 1j * rng.standard_normal((n, n) + cg)
        Wq = A + np.conj(np.swapaxes(A, 0, 1))
        tab = pair_ws_images(cg, lat, _pos(n, cg, 2), dim)
        XR = np.fft.ifftn(Wq, axes=(2, 3, 4))
        Wf = np.fft.fftn(np.asarray(pair_ws_embed(jnp.asarray(XR), tab, fg)), axes=(2, 3, 4))
        sub = tuple(slice(None, None, f // c) for c, f in zip(cg, fg))
        if all(f % c == 0 for c, f in zip(cg, fg)):
            np.testing.assert_allclose(Wf[(slice(None), slice(None)) + sub], Wq, atol=1e-12)
        np.testing.assert_allclose(Wf, np.conj(np.swapaxes(Wf, 0, 1)), atol=1e-12)
        q = np.random.default_rng(5).integers(0, 6, size=(5, 3)) / np.asarray(fg)
        n_q = np.rint(q * np.asarray(fg)).astype(int) % np.asarray(fg)
        got = np.asarray(pair_ws_fourier(jnp.asarray(XR), tab, q))
        want = np.moveaxis(Wf[:, :, n_q[:, 0], n_q[:, 1], n_q[:, 2]], -1, 0)
        np.testing.assert_allclose(got, want, atol=1e-12)


# ==========================================================================
# Source: tests/test_ws_local_codes.py
# ==========================================================================
import jax
import numpy as np

from common.ws_images import pair_ws_images, pair_ws_local_codes

jax.config.update("jax_enable_x64", True)


def test_rectangular_ws_codes_match_nearest_images_with_ties_and_padding(monkeypatch):
    from runtime import tiles
    from common import ws_images as ws

    # A small tile forces several displacement chunks, including a short tail.
    monkeypatch.setattr(tiles, "TILE_BYTES", 1 << 13)
    nodes = np.array([[0., 0., 0.], [.5, 0., 0.], [0., .5, 0.],
                      [.25, .25, .5]])
    targets = np.array([[.125, .25, .2], [.5, .5, .1], [.875, .75, .9],
                        [1.e-9, 0., 0.], [1.e-8, 0., 0.]])
    pos = np.concatenate([nodes, targets])
    lattice = np.array([[6., 0., 0.], [1.2, 5., 0.], [.3, .1, 18.]])
    asarray, put = ws.jnp.asarray, jax.device_put
    common_ids, uploads = set(), []

    def rank_local_geometry(value):
        return (isinstance(value, np.ndarray) and value.ndim == 2
                and value.shape[-1] == 3 and id(value) not in common_ids)

    def no_eager_geometry(value, *args, **kw):
        if rank_local_geometry(value):
            raise AssertionError("rank-local WS displacement used eager jnp.asarray")
        return asarray(value, *args, **kw)

    def local_upload(value, device=None, **kw):
        if rank_local_geometry(value):
            assert device == jax.local_devices()[0]
            assert value.dtype == np.float64
            uploads.append(value.shape)
        return put(value, device, **kw)

    monkeypatch.setattr(ws.jnp, "asarray", no_eager_geometry)
    monkeypatch.setattr(jax, "device_put", local_upload)
    for grid, dim in [((4, 4, 1), 2), ((3, 2, 2), 3)]:
        images = pair_ws_images(grid, lattice, pos, dim)
        common_ids = {id(images[k]) for k in ("a", "b", "valid")}
        # Separate face tiles can encounter different tie dictionaries.
        blocks = [(np.array([0, 1, 2, 3, -1, 0]), np.array([0, 2, 3, 0])),
                  # Two nearly equal displacements straddle the physical
                  # tie tolerance, although an integer displacement key
                  # could quantize them to the same representative.
                  (np.array([4, 5, 6, 7, 8, -1]), np.array([0, 1, 2, 3, -1]))]
        codes, patterns = pair_ws_local_codes(images, blocks)
        bits = np.left_shift(np.int64(1), np.arange(images["img"].shape[1]))
        for (rows, cols), code in zip(blocks, codes):
            displacement = pos[np.maximum(rows, 0), None] - pos[None, np.maximum(cols, 0)]
            # Independent physical definition, with the Cartesian pair distance.
            cart = (images["img"][:, None, None] + displacement[None, :, :, None]) @ lattice
            distance = np.einsum("...a,...a->...", cart, cart)
            distance = np.where(images["valid"][:, None, None], distance, np.inf)
            tied = distance <= distance.min(axis=-1, keepdims=True) + images["tol"]
            expected = np.sum(np.where(tied, bits, 0), axis=-1)
            np.testing.assert_array_equal(patterns[code], expected)
        empty, empty_patterns = pair_ws_local_codes(
            images, [(np.array([], dtype=np.int64), np.array([0, 0]))])
        assert empty[0].shape == (int(np.prod(grid)), 0, 2)
        assert empty_patterns.size == 0
    # Actual P64 target-padding stripes: one node tile and three target
    # tiles visit widths 64, 48 and 8 after their common precompile stage.
    monkeypatch.setattr(tiles, "TILE_BYTES", 1 << 30)
    images = pair_ws_images((1, 1, 1), np.eye(3), np.zeros((64 + 13, 3)), 3)
    common_ids = {id(images[k]) for k in ("a", "b", "valid")}
    start = len(uploads)
    codes, patterns = pair_ws_local_codes(images, [
        (np.arange(8), np.arange(8)),
        (np.r_[np.arange(8, 13), -1], np.arange(8)),
        (np.array([-1]), np.arange(8))])
    assert {shape[0] for shape in uploads[start:]} == {64, 48, 8}
    for code in codes:
        np.testing.assert_array_equal(patterns[code], np.ones_like(code))
    assert len(set(uploads)) > 1, "control needs distinct local displacement widths"
