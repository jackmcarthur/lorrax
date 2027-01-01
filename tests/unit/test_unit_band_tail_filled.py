"""One exact product for the pairs of two filled orbitals: the programs against sums over all pairs."""
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from common.fft_helpers import SphereBoxPlan                     # noqa: E402
from gw import band_tail_algebra as algebra                      # noqa: E402
from gw import band_tail_filled as btf                           # noqa: E402
from gw.wave_rows import real_part_rows                          # noqa: E402

GRID = (6, 6, 5)
N_K, N_V, N_MU = 2, 3, 8
MOMENTS = (0, 2, 4)


def _mesh():
    return jax.sharding.Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _compact(plan, g):
    flat = np.ravel_multi_index(tuple((g % np.asarray(plan.fft_grid)).T), plan.fft_grid)
    return plan.compact_box_index_np(flat.astype(np.int32)).astype(np.int32)


def _toy(ns: int, q: int, seed: int = 0):
    """Random filled orbitals on two k points of a chain along x, and everything summed over their pairs."""
    rng = np.random.default_rng(seed)

    def cplx(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    g_psi = np.array([g for g in itertools.product((-1, 0, 1), repeat=3)])                  # products reach |G| = 2
    g_z = np.array([g for g in itertools.product((-2, -1, 0, 1, 2), repeat=3) if g[0] < 2 or not q])  # closed under G -> -G - 2q
    psi, at = cplx(N_K, N_V, ns, len(g_psi)), cplx(N_K, N_V, ns, N_MU)
    weights = np.stack([rng.uniform(0.5, 1.0, (N_K, N_V)) * rng.uniform(-1.0, 0.0, (N_K, N_V)) ** m
                        for m in range(max(MOMENTS) + 1)])
    target = (np.arange(N_K) + q) % N_K
    shift = np.zeros((N_K, 3))
    shift[:, 0] = (np.arange(N_K) + q) // N_K
    r = np.stack(np.meshgrid(*[np.arange(n) / n for n in GRID], indexing="ij"), axis=-1)     # (*grid, 3)
    u = np.einsum("kisg,xyzg->kisxyz", psi, np.exp(2j * np.pi * r @ g_psi.T))
    waves = np.exp(-2j * np.pi * r @ g_z.T) / np.prod(GRID)                                 # (*grid, n_G)
    terms = btf.pair_terms(MOMENTS)
    rows = np.zeros((len(MOMENTS), N_MU, len(g_z)), complex)
    points = np.zeros((len(MOMENTS), N_MU, N_MU), complex)
    pairs = []                                                                               # (k, i, a, rho(G), rho(r_mu))
    for k in range(N_K):
        turn = np.exp(-2j * np.pi * r @ shift[k])
        for i, a in itertools.product(range(N_V), repeat=2):
            rho_g = np.einsum("sxyz,sxyz,xyz,xyzg->g", u[k, i].conj(), u[target[k], a], turn, waves)
            rho_mu = np.sum(at[k, i].conj() * at[target[k], a], axis=0)
            pairs.append((k, i, a, rho_g, rho_mu))
            for o, wl, wr, c in terms:
                w = c * weights[wl, k, i] * weights[wr, target[k], a]
                rows[o] += w * rho_mu.conj()[:, None] * rho_g[None]
                points[o] += w * rho_mu[:, None] * rho_mu.conj()[None]
    return dict(psi=psi, at=at, weights=weights, target=target, shift=shift, g_psi=g_psi, g_z=g_z, terms=terms,
                rows=rows, points=points, pairs=pairs)


def _partner(toy):
    g_z = toy["g_z"]
    return np.array([int(np.flatnonzero((g_z == -g - np.array([toy["q"], 0, 0])).all(axis=1))[0]) for g in g_z]).astype(np.int32)


def _run_rows(mesh, toy, ns, b, stream):
    """The program for two q, the second one the first again: both must give the rows of the toy."""
    rep = NamedSharding(mesh, P())

    def put(x):
        return jax.device_put(jnp.asarray(x), rep)
    plan = SphereBoxPlan.from_gvecs(*toy["g_psi"].T, GRID)
    plan_z = SphereBoxPlan.from_gvecs(*toy["g_z"].T, GRID)
    n_loc, g_z = N_MU // int(mesh.size), toy["g_z"]
    run = btf._rows_program(mesh, plan, plan_z, b, n_loc, ns, toy["terms"], max(MOMENTS) + 1, len(MOMENTS), 2, stream)
    out = [jnp.zeros((len(MOMENTS), N_MU, len(g_z)), jnp.complex128, device=NamedSharding(mesh, btf._BY_ROW)) for _ in range(2)]
    for done in range(0, n_loc, b):
        first = put(np.int32(min(done, n_loc - b)))
        tiles = run(put(toy["psi"]), put(toy["at"]), put(toy["weights"]), first, put(np.stack([_compact(plan, toy["g_psi"])] * N_K)),
                    put(np.stack([_compact(plan_z, g_z)] * 2)), put(np.stack([toy["target"]] * 2).astype(np.int32)),
                    put(np.stack([toy["shift"]] * 2)))
        out = [btf._put_program(mesh)(x, tile, first) for x, tile in zip(out, tiles)]
    return [np.asarray(x) for x in out]


@pytest.mark.parametrize("mesh_name", ["1x1", "cpu_mesh_2x2"])
@pytest.mark.parametrize("ns, q", [(1, 0), (1, 1), (2, 1)])
def test_rows_and_points_equal_the_sums_over_pairs(request, mesh_name, ns, q):
    """``Pi`` on the plane waves and at the points, for every tile size and with the density matrices of two k at a time."""
    mesh = _mesh() if mesh_name == "1x1" else request.getfixturevalue(mesh_name)
    toy = dict(_toy(ns, q), q=q)
    n_loc, scale = N_MU // int(mesh.size), np.abs(toy["rows"]).max(axis=(1, 2), keepdims=True)
    for b, stream in ((n_loc, False), (n_loc, True), (max(1, n_loc - 1), False)):
        for got in _run_rows(mesh, toy, ns, b, stream):
            np.testing.assert_allclose(got / scale, toy["rows"] / scale, atol=1e-12)
    rep = NamedSharding(mesh, P())
    partner = _partner(toy)
    real = btf._real_rows_program(mesh)(jax.device_put(jnp.asarray(toy["rows"]), NamedSharding(mesh, btf._BY_ROW)),
                                        jax.device_put(jnp.asarray(partner), rep))
    assert real.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(real), np.asarray(real_part_rows(jnp.asarray(toy["rows"]), jnp.asarray(partner))), atol=1e-12)
    got = np.asarray(btf._points_program(mesh, ns, toy["terms"], max(MOMENTS) + 1, len(MOMENTS))(
        *(jax.device_put(jnp.asarray(x), rep) for x in (toy["at"], toy["weights"], toy["target"].astype(np.int32)))))
    scale = np.abs(toy["points"]).max(axis=(1, 2), keepdims=True)
    np.testing.assert_allclose(got / scale, toy["points"] / scale, atol=1e-12)


@pytest.mark.parametrize("mesh_name", ["1x1", "cpu_mesh_2x2"])
@pytest.mark.parametrize("room, rows_room", [(1.0e12, 1.0e12), (1.0, 1.0e12), (1.0e12, 1.0)])
def test_rows_of_all_points_from_tiles(request, mesh_name, room, rows_room):
    """:meth:`FilledPairs.rows` gives the same rows from one tile and from tiles of one point (no room), for all q at once and q by q."""
    mesh = _mesh() if mesh_name == "1x1" else request.getfixturevalue(mesh_name)
    toy, rep = dict(_toy(1, 1), q=1), NamedSharding(mesh, P())

    def put(x):
        return jax.device_put(jnp.asarray(x), rep)
    plan, plan_z = SphereBoxPlan.from_gvecs(*toy["g_psi"].T, GRID), SphereBoxPlan.from_gvecs(*toy["g_z"].T, GRID)
    pairs = object.__new__(btf.FilledPairs)
    pairs.__dict__.update(
        mesh=mesh, plan=plan, plan_z=plan_z, grid=GRID, ns=1, n_k=N_K, n_loc=N_MU // int(mesh.size), places=MOMENTS,
        terms=toy["terms"], n_w=max(MOMENTS) + 1, _room=room, _rows_room=rows_room, _kept={}, _put=put, psi=put(toy["psi"]), at=put(toy["at"]),
        weights=put(toy["weights"]), index_k=put(np.stack([_compact(plan, toy["g_psi"])] * N_K)),
        _index_q=np.stack([_compact(plan_z, toy["g_z"])] * 2), _target=np.stack([toy["target"]] * 2, axis=1).astype(np.int32),
        _shift=np.stack([toy["shift"]] * 2, axis=1))
    b, stream, n_q = pairs._tile()
    assert (b, stream, n_q) == ((pairs.n_loc, False, 2) if room > 1.0 and rows_room > 1.0 else (1, True, 2) if rows_room > 1.0
                                else (pairs.n_loc, False, 1))
    scale = np.abs(toy["rows"]).max(axis=(1, 2), keepdims=True)
    for iq in (0, 1):                                                   # the second q was made with the first, or is made now
        np.testing.assert_allclose(np.asarray(pairs.rows(iq, False)) / scale, toy["rows"] / scale, atol=1e-12)
    assert not pairs._kept
    partner = _partner(toy)
    real = pairs.rows(1, True, put(partner))
    np.testing.assert_allclose(np.asarray(real), np.asarray(real_part_rows(jnp.asarray(toy["rows"]), jnp.asarray(partner))), atol=1e-12 * scale.max())
    pairs.release()
    assert pairs.psi is None and not pairs._kept


@pytest.mark.parametrize("mesh_name", ["1x1", "cpu_mesh_2x2"])
def test_first_order_of_the_fitted_filled_pairs(request, mesh_name):
    """``X + X^+ - 2 M~`` from the overlaps with the fields equals ``sum w [(c - c~) c~^+ + c~ (c - c~)^+]`` over the pairs."""
    mesh = _mesh() if mesh_name == "1x1" else request.getfixturevalue(mesh_name)
    toy, rng, scale = _toy(1, 1, seed=1), np.random.default_rng(5), 1.0 / 7.0
    n_g = len(toy["g_z"])
    fields = rng.standard_normal((N_MU, n_g)) + 1j * rng.standard_normal((N_MU, n_g))
    h = rng.standard_normal((N_MU, N_MU)) + 1j * rng.standard_normal((N_MU, N_MU))
    want = np.zeros((len(MOMENTS), N_MU, N_MU), complex)
    for k, i, a, rho_g, rho_mu in toy["pairs"]:
        c, fit = fields.conj() @ rho_g, scale * (h.conj().T @ rho_mu)
        for o, wl, wr, f in toy["terms"]:
            w = f * toy["weights"][wl, k, i] * toy["weights"][wr, toy["target"][k], a]
            mixed = w * np.outer(c - fit, fit.conj())
            want[o] += mixed + mixed.conj().T
    by_row, face = NamedSharding(mesh, btf._BY_ROW), NamedSharding(mesh, btf._FACE)
    y = btf._overlap_program(mesh, False)(jax.device_put(jnp.asarray(fields[None]), by_row),
                                          jax.device_put(jnp.asarray(toy["rows"]), by_row))
    np.testing.assert_allclose(np.asarray(y), np.einsum("ng,omg->onm", fields.conj(), toy["rows"]), atol=1e-10)
    got = btf.first_order(algebra.face_ops(mesh), y, jax.device_put(jnp.asarray(toy["points"]), face),
                          jax.device_put(jnp.asarray(np.stack([h] * len(MOMENTS))), face), scale=scale)
    size = np.abs(want).max(axis=(1, 2), keepdims=True)
    np.testing.assert_allclose(np.asarray(got) / size, want / size, atol=1e-11)
    # An exact fit leaves nothing: with c = c~ for every pair, Y = h^+ S scale.
    exact = jax.device_put(jnp.asarray(scale * np.einsum("mn,omk->onk", h.conj(), toy["points"])), face)
    none = btf.first_order(algebra.face_ops(mesh), exact, jax.device_put(jnp.asarray(toy["points"]), face),
                           jax.device_put(jnp.asarray(np.stack([h] * len(MOMENTS))), face), scale=scale)
    assert float(np.abs(np.asarray(none) / size).max()) < 1e-11


@pytest.mark.parametrize("mesh_name", ["1x1", "cpu_mesh_2x2"])
def test_bands_of_all_ranks_on_every_rank(request, mesh_name):
    mesh = _mesh() if mesh_name == "1x1" else request.getfixturevalue(mesh_name)
    x = np.random.default_rng(3).standard_normal((2, 8, 2, 5))
    got = btf._everywhere_program(mesh, 5)(jax.device_put(jnp.asarray(x), NamedSharding(mesh, btf._BY_BAND)))
    np.testing.assert_array_equal(np.asarray(got), x[:, :5])


def test_pair_terms_are_the_binomial_expansion():
    e_i, e_a = 0.3, -1.1
    for o, kappa in enumerate(MOMENTS):
        total = sum(c * e_i**wl * e_a**wr for out, wl, wr, c in btf.pair_terms(MOMENTS) if out == o)
        assert total == pytest.approx((e_a - e_i) ** kappa, rel=1e-13)


def test_the_w_model_is_not_shared_between_runs_with_and_without_the_product():
    """``band_tail_exact`` changes W, so the identity of the W model names it; without the tail it names nothing."""
    from types import SimpleNamespace as NS

    from gw.gw_config import band_tail_identity

    def config(exact, w=True):
        return NS(screening=NS(w_band_tail=w), sigma=NS(band_tail=True, band_tail_moments=5, band_tail_exact=exact),
                  bands=NS(sigma=12))
    with_product, without = (band_tail_identity(config(x), sigma_sum=False) for x in (True, False))
    assert with_product == {**without, "band_tail_exact": True} and "band_tail_exact" not in without
    assert band_tail_identity(config(True))["band_tail_exact"] is True
    assert band_tail_identity(config(True, w=False), sigma_sum=False) == {}
