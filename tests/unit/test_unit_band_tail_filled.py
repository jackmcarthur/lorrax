"""One exact product for the pairs of two filled orbitals: sharded q-separated & direct programs vs brute force."""
import itertools
from types import SimpleNamespace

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
from tests.conftest import host_ffi_available as _host_ffi_available  # noqa: E402

GRID = (6, 6, 5)
N_K, N_V, N_MU = 2, 4, 8
MOMENTS = (0, 2, 4)


@pytest.fixture(scope="module", autouse=True)
def _cpu_xla_reference_when_host_ffi_absent():
    if jax.default_backend() == "cpu" and not _host_ffi_available():
        from ffi.fft import xla_reference
        with xla_reference():
            yield
    else:
        yield


def _mesh():
    return jax.sharding.Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), ("x", "y"))


def _compact(plan, g):
    flat = np.ravel_multi_index(tuple((g % np.asarray(plan.fft_grid)).T), plan.fft_grid)
    return plan.compact_box_index_np(flat.astype(np.int32)).astype(np.int32)


def _toy_grid(kgrid, k_crys, q_crys, *, ns: int, nv: int = N_V, n_mu: int = N_MU,
              moments=MOMENTS, seed: int = 0, occ=None):
    """Random filled orbitals on arbitrary k_crys/q_crys with brute-force pair sums for every q."""
    rng = np.random.default_rng(seed)
    n_k, n_q = len(k_crys), len(q_crys)

    def cplx(*shape):
        return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    g_psi = np.array([g for g in itertools.product((-1, 0, 1), repeat=3)], dtype=np.int32)
    g_z = np.array([g for g in itertools.product((-2, -1, 0, 1, 2), repeat=3)
                    if all(g[c] < 2 or abs(2.0 * q[c] - round(2.0 * q[c])) > 1e-9 or abs(q[c]) < 1e-9
                           for q in q_crys for c in range(3))], dtype=np.int32)
    psi, at = cplx(n_k, nv, ns, len(g_psi)), cplx(n_k, nv, ns, n_mu)
    if occ is None:
        occ = rng.uniform(0.3, 1.0, (n_k, nv))
    energy = rng.uniform(-1.0, 0.0, (n_k, nv))
    weights_raw, terms = btf.pair_occupation_weights(occ, energy, 0.0, moments)
    weights = np.zeros((weights_raw.shape[0], n_k, nv), dtype=np.float64)
    weights[:, :, :weights_raw.shape[2]] = weights_raw
    moved = k_crys[:, None] + q_crys[None]
    apart = moved[:, :, None] - k_crys[None, None]
    target = np.argmin(np.sum(np.abs(apart - np.rint(apart)), axis=-1), axis=-1).astype(np.int32)
    shift = np.rint(moved - k_crys[target])
    r = np.stack(np.meshgrid(*[np.arange(n) / n for n in GRID], indexing="ij"), axis=-1)
    u = np.einsum("kisg,xyzg->kisxyz", psi, np.exp(2j * np.pi * r @ g_psi.T))
    waves = np.exp(-2j * np.pi * r @ g_z.T) / np.prod(GRID)
    rows = np.zeros((n_q, len(moments), n_mu, len(g_z)), complex)
    points = np.zeros((n_q, len(moments), n_mu, n_mu), complex)
    pairs_by_q = [[] for _ in range(n_q)]
    for iq in range(n_q):
        for k in range(n_k):
            turn = np.exp(-2j * np.pi * r @ shift[k, iq])
            for i, a in itertools.product(range(nv), repeat=2):
                rho_g = np.einsum("sxyz,sxyz,xyz,xyzg->g", u[k, i].conj(), u[target[k, iq], a], turn, waves)
                rho_mu = np.sum(at[k, i].conj() * at[target[k, iq], a], axis=0)
                pairs_by_q[iq].append((k, i, a, rho_g, rho_mu))
                for o, wl, wr, c in terms:
                    w = c * weights[wl, k, i] * weights[wr, target[k, iq], a]
                    rows[iq, o] += w * rho_mu.conj()[:, None] * rho_g[None]
                    points[iq, o] += w * rho_mu[:, None] * rho_mu.conj()[None]
    return dict(psi=psi, at=at, occ=occ, energy=energy, weights=weights, terms=terms, target=target, shift=shift,
                k_crys=k_crys, q_crys=q_crys, kgrid=kgrid, g_psi=g_psi, g_z=g_z, rows=rows, points=points,
                pairs=pairs_by_q)


def _toy(ns: int, q: int, seed: int = 0):
    k_crys = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    q_crys = np.array([[0.5 * q, 0.0, 0.0]])
    t = _toy_grid((2, 1, 1), k_crys, q_crys, ns=ns, seed=seed)
    return dict(t, rows=t["rows"][0], points=t["points"][0], target=t["target"][:, 0],
                shift=t["shift"][:, 0], pairs=t["pairs"][0], q=q)


def _partner(g_z, q_vec):
    two_q = np.rint(2.0 * np.asarray(q_vec)).astype(np.int64)
    return np.array([int(np.flatnonzero((g_z == -g - two_q).all(axis=1))[0]) for g in g_z], dtype=np.int32)


def _put_sharded(mesh, toy):
    rep = NamedSharding(mesh, P())
    put = lambda x, spec=P(): jax.device_put(jnp.asarray(x), NamedSharding(mesh, spec))
    return put(toy["psi"], btf._BAND_4D), put(toy["at"], btf._BAND_4D), put(toy["weights"], btf._BAND_W), put, rep


def _run_rows(mesh, toy, ns, b, stream, *, kgrid=None, real_gamma=False, partner=None):
    psi_d, at_d, w_d, put, _ = _put_sharded(mesh, toy)
    plan = SphereBoxPlan.from_gvecs(*toy["g_psi"].T, GRID)
    plan_z = SphereBoxPlan.from_gvecs(*toy["g_z"].T, GRID)
    n_k, n_q = len(toy["k_crys"]), len(toy["q_crys"])
    n_loc, g_z = toy["at"].shape[-1] // int(mesh.size), toy["g_z"]
    n_out, n_w = len(MOMENTS), toy["weights"].shape[0]
    ksep = btf._validate_kgrid(kgrid, toy["k_crys"], toy["q_crys"], toy["target"])
    use_kfft = ksep is not None and not stream
    run = btf._rows_program(mesh, plan, plan_z, b, n_loc, ns, toy["terms"], n_w, n_out, n_q, stream,
                            ksep[0] if use_kfft else None, real_gamma)
    fixed = ((put(ksep[1]), put(ksep[2]), put(np.stack([_compact(plan_z, g_z)] * n_q)), put(ksep[3]), put(toy["q_crys"]))
             if use_kfft else
             (put(np.int32(0)), put(np.float64(0.0)), put(np.stack([_compact(plan_z, g_z)] * n_q)),
              put(np.ascontiguousarray(toy["target"].T)), put(np.ascontiguousarray(np.moveaxis(toy["shift"], 1, 0)))))
    part_arg = put(partner) if real_gamma else put(np.int32(0))
    dtype = jnp.float64 if real_gamma else jnp.complex128
    out = [jnp.zeros((n_out, n_loc * int(mesh.size), len(g_z)), dtype, device=NamedSharding(mesh, btf._BY_ROW))
           for _ in range(n_q)]
    idx_k = put(np.stack([_compact(plan, toy["g_psi"])] * n_k))
    for done in range(0, n_loc, b):
        first = put(np.int32(min(done, n_loc - b)))
        tiles = run(psi_d, at_d, w_d, first, idx_k, *fixed, part_arg)
        out = [btf._put_program(mesh)(x, tile, first) for x, tile in zip(out, tiles)]
    return [np.asarray(x) for x in out]


@pytest.mark.parametrize("mesh_name", ["1x1", "cpu_mesh_2x2"])
@pytest.mark.parametrize("ns, q", [(1, 0), (1, 1), (2, 1)])
def test_rows_and_points_equal_the_sums_over_pairs(request, mesh_name, ns, q):
    """Band-sharded ``Pi`` (q-separated and direct) and ``S`` match brute force across tile sizes and spinors."""
    mesh = _mesh() if mesh_name == "1x1" else request.getfixturevalue(mesh_name)
    k_crys = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    q_crys = np.array([[0.5 * q, 0.0, 0.0]])
    toy = _toy_grid((2, 1, 1), k_crys, q_crys, ns=ns, seed=0)
    n_loc = N_MU // int(mesh.size)
    scale = np.abs(toy["rows"][0]).max(axis=(1, 2), keepdims=True)
    for b, stream, kg in ((n_loc, False, (2, 1, 1)), (n_loc, False, None), (n_loc, True, None),
                          (max(1, n_loc - 1), False, (2, 1, 1))):
        got = _run_rows(mesh, toy, ns, b, stream, kgrid=kg)[0]
        np.testing.assert_allclose(got / scale, toy["rows"][0] / scale, atol=1e-12)
    partner = _partner(toy["g_z"], q_crys[0])
    rep = NamedSharding(mesh, P())
    real = btf._real_rows_program(mesh)(jax.device_put(jnp.asarray(toy["rows"][0]), NamedSharding(mesh, btf._BY_ROW)),
                                        jax.device_put(jnp.asarray(partner), rep))
    assert real.dtype == jnp.float64
    ref_real = np.asarray(real_part_rows(jnp.asarray(toy["rows"][0]), jnp.asarray(partner)))
    np.testing.assert_allclose(np.asarray(real), ref_real, atol=1e-12)
    if q == 0:
        # Gamma 2-for-1 real-centroid pairing matches real_part_rows to machine precision.
        got_gamma = _run_rows(mesh, toy, ns, max(1, n_loc - 1), False, kgrid=(2, 1, 1),
                              real_gamma=True, partner=partner)[0]
        assert got_gamma.dtype == np.float64
        np.testing.assert_allclose(got_gamma / scale, ref_real / scale, atol=1e-12)
    # 2-step psum_scatter S^{(q)}: both q-separated (kgrid) and direct (kgrid=None), single & multi-tile.
    _, at_d, w_d, put, _ = _put_sharded(mesh, toy)
    p_x, p_y = int(mesh.shape["x"]), int(mesh.shape["y"])
    m_x, m_y = N_MU // p_x, N_MU // p_y
    ksep = btf._validate_kgrid((2, 1, 1), k_crys, q_crys, toy["target"])
    s_scale = np.abs(toy["points"][0]).max(axis=(1, 2), keepdims=True)
    for b_x, b_y in ((m_x, m_y), (max(1, m_x - 1), max(1, m_y - 1))):
        got_k = btf._points_all_q_program(mesh, m_x, m_y, b_x, b_y, ns, toy["terms"],
                                          toy["weights"].shape[0], len(MOMENTS), ksep[0], 1)(
            at_d, w_d, put(ksep[1]), put(ksep[3]))[0]
        got_d = btf._points_all_q_program(mesh, m_x, m_y, b_x, b_y, ns, toy["terms"],
                                          toy["weights"].shape[0], len(MOMENTS), None, 1)(
            at_d, w_d, put(np.int32(0)), put(toy["target"][:, 0]))[0]
        np.testing.assert_allclose(np.asarray(got_k) / s_scale, toy["points"][0] / s_scale, atol=1e-12)
        np.testing.assert_allclose(np.asarray(got_d) / s_scale, toy["points"][0] / s_scale, atol=1e-12)


@pytest.mark.parametrize("ns", [1, 2])
def test_multi_k_2x2x1_negative_wrapped_fractional_occ_p1_vs_2x2(cpu_mesh_2x2, ns):
    """Multi-k 2x2x1 with negative-wrapped k_crys in [-0.5, 0.5), fractional occ, and spinors: P=1 vs 2x2 < 1e-12."""
    # Deliberately permuted, negative-wrapped k_crys in [-0.5, 0.5) and mixed-sign q_crys.
    k_crys = np.array([[-0.5, 0.0, 0.0], [0.0, -0.5, 0.0], [-0.5, -0.5, 0.0], [0.0, 0.0, 0.0]])
    q_crys = np.array([[0.0, 0.0, 0.0], [-0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [-0.5, 0.5, 0.0]])
    occ = np.array([[1.0, 0.75, 0.25, 0.0], [1.0, 0.50, 0.10, 0.0],
                    [1.0, 0.90, 0.00, 0.0], [1.0, 0.40, 0.60, 0.0]])
    toy = _toy_grid((2, 2, 1), k_crys, q_crys, ns=ns, occ=occ, seed=13 + ns)
    ksep = btf._validate_kgrid((2, 2, 1), k_crys, q_crys, toy["target"])
    assert ksep is not None
    # Verify exact stored vectors (NOT wrapped n_k/N_k) are preserved in k_rel.
    np.testing.assert_allclose(ksep[2], k_crys[ksep[1]] - k_crys[0], atol=1e-15)

    res = {}
    for label, mesh in (("1x1", _mesh()), ("2x2", cpu_mesh_2x2)):
        n_loc = N_MU // int(mesh.size)
        rows_q = _run_rows(mesh, toy, ns, max(1, n_loc // 2), False, kgrid=(2, 2, 1))
        _, at_d, w_d, put, _ = _put_sharded(mesh, toy)
        p_x, p_y = int(mesh.shape["x"]), int(mesh.shape["y"])
        m_x, m_y = N_MU // p_x, N_MU // p_y
        s_all = btf._points_all_q_program(mesh, m_x, m_y, max(1, m_x // 2), max(1, m_y // 2), ns,
                                          toy["terms"], toy["weights"].shape[0], len(MOMENTS), ksep[0], len(q_crys))(
            at_d, w_d, put(ksep[1]), put(ksep[3]))
        res[label] = (np.stack(rows_q), np.stack([np.asarray(x) for x in s_all]))
        for iq in range(len(q_crys)):
            r_sc = np.abs(toy["rows"][iq]).max(axis=(1, 2), keepdims=True)
            s_sc = np.abs(toy["points"][iq]).max(axis=(1, 2), keepdims=True)
            np.testing.assert_allclose(res[label][0][iq] / r_sc, toy["rows"][iq] / r_sc, atol=1e-12)
            np.testing.assert_allclose(res[label][1][iq] / s_sc, toy["points"][iq] / s_sc, atol=1e-12)
    r_sc_all = np.abs(res["1x1"][0]).max()
    s_sc_all = np.abs(res["1x1"][1]).max()
    np.testing.assert_allclose(res["2x2"][0] / r_sc_all, res["1x1"][0] / r_sc_all, atol=1e-12)
    np.testing.assert_allclose(res["2x2"][1] / s_sc_all, res["1x1"][1] / s_sc_all, atol=1e-12)


@pytest.mark.parametrize("mesh_name", ["1x1", "cpu_mesh_2x2"])
@pytest.mark.parametrize("room, rows_room", [(1.0e12, 1.0e12), (1.0, 1.0e12), (1.0e12, 1.0)])
def test_rows_of_all_points_from_tiles(request, mesh_name, room, rows_room):
    """:meth:`FilledPairs.rows` gives the same rows from one tile and from tiles of one point, for all q or q by q."""
    mesh = _mesh() if mesh_name == "1x1" else request.getfixturevalue(mesh_name)
    toy = _toy(1, 1)
    psi_d, at_d, w_d, put, _ = _put_sharded(mesh, toy)
    plan, plan_z = SphereBoxPlan.from_gvecs(*toy["g_psi"].T, GRID), SphereBoxPlan.from_gvecs(*toy["g_z"].T, GRID)
    pairs = object.__new__(btf.FilledPairs)
    pairs.__dict__.update(
        mesh=mesh, plan=plan, plan_z=plan_z, grid=GRID, ns=1, n_k=N_K, n_loc=N_MU // int(mesh.size), places=MOMENTS,
        terms=toy["terms"], n_w=max(MOMENTS) + 1, _room=room, _rows_room=rows_room, _kept={}, _kept_s={}, _put=put,
        psi=psi_d, at=at_d, weights=w_d, index_k=put(np.stack([_compact(plan, toy["g_psi"])] * N_K)),
        _index_q=np.stack([_compact(plan_z, toy["g_z"])] * 2), _target=np.stack([toy["target"]] * 2, axis=1).astype(np.int32),
        _shift=np.stack([toy["shift"]] * 2, axis=1), _q_crys=np.stack([toy["q_crys"][0]] * 2),
        _kgrid=None, _k_of_grid=None, _k_rel=None, _q_flat=None)
    b, stream, n_q = pairs._tile()
    assert (b, stream, n_q) == ((pairs.n_loc, False, 2) if room > 1.0 and rows_room > 1.0 else (1, True, 2) if rows_room > 1.0
                                else (pairs.n_loc, False, 1))
    scale = np.abs(toy["rows"]).max(axis=(1, 2), keepdims=True)
    for iq in (0, 1):
        np.testing.assert_allclose(np.asarray(pairs.rows(iq, False)) / scale, toy["rows"] / scale, atol=1e-12)
    assert not pairs._kept
    partner = _partner(toy["g_z"], toy["q_crys"][0])
    real = pairs.rows(1, True, put(partner))
    np.testing.assert_allclose(np.asarray(real), np.asarray(real_part_rows(jnp.asarray(toy["rows"]), jnp.asarray(partner))), atol=1e-12 * scale.max())
    pairs.release()
    assert pairs.psi is None and pairs.at is None and not pairs._kept and not pairs._kept_s


def test_filled_pairs_init_keeps_psi_and_at_band_sharded_not_replicated(cpu_mesh_2x2):
    """``FilledPairs.__init__`` keeps ``psi`` and ``at`` sharded on ``_BAND_4D`` (never ``P()``) and ``weights`` on ``_BAND_W``."""
    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(29)
    grid = (6, 6, 5)
    n_r = int(np.prod(grid))
    k_crys = np.array([[-0.5, 0.0, 0.0], [0.0, -0.5, 0.0], [-0.5, -0.5, 0.0], [0.0, 0.0, 0.0]])
    q_crys = np.array([[0.0, 0.0, 0.0], [-0.5, 0.0, 0.0]])
    g_psi = np.array([g for g in itertools.product((-1, 0, 1), repeat=3)], dtype=np.int32)
    g_z = np.array([g for g in itertools.product((-1, 0, 1), repeat=3)], dtype=np.int32)
    box_k = np.ravel_multi_index(tuple((g_psi % np.asarray(grid)).T), grid).astype(np.int32)
    n_k, nv, ns, n_g = len(k_crys), 3, 1, len(g_psi)
    coeffs = rng.standard_normal((n_k, nv, ns, n_g)) + 1j * rng.standard_normal((n_k, nv, ns, n_g))
    wfn = SimpleNamespace(
        fft_grid=grid, nspinor=ns,
        kvecs=lambda k="full_bz": k_crys,
        box_index=lambda k="full_bz": np.broadcast_to(box_k[None], (n_k, n_g)).copy(),
        load_process_local=lambda *, bands, k, as_numpy=True: coeffs[np.asarray(k), slice(*bands)],
    )
    fields = SimpleNamespace(
        crystal=SimpleNamespace(grid=grid),
        live=np.ones((len(q_crys), len(g_z)), dtype=bool),
        v=np.ones((len(q_crys), len(g_z)), dtype=np.float64),
        g=np.broadcast_to(g_z.T[None], (len(q_crys), 3, len(g_z))).copy(),
        q=q_crys,
    )
    mu_basis = SimpleNamespace(
        packed_indices=np.stack(np.unravel_index(np.arange(N_MU, dtype=np.int32) % n_r, grid), axis=-1).astype(np.int32),
        lattice=grid,
        active_mask=np.array([1, 1, 1, 1, 1, 1, 0, 0], dtype=np.float64),
        n_packed=N_MU,
    )
    meta = SimpleNamespace(mu_basis=mu_basis, kgrid=(2, 2, 1))
    levels = SimpleNamespace(
        band_energy=rng.uniform(-1.0, 0.0, (n_k, nv + 1)),
        occupation=np.hstack([np.array([[1.0, 0.8, 0.3]] * n_k), np.zeros((n_k, 1))]),
        top_ry=0.0,
    )
    fp = btf.FilledPairs(fields, wfn, meta, levels, mesh, n_moments=4)
    try:
        assert fp.psi.sharding.spec == btf._BAND_4D
        assert fp.at.sharding.spec == btf._BAND_4D
        assert fp.weights.sharding.spec == btf._BAND_W
        assert fp._kgrid == (2, 2, 1)
        # Inactive centroid mask applied in place on band-sharded at.
        assert float(np.abs(np.asarray(fp.at)[..., 6:]).max()) == 0.0
        # Padded band slot [nv:] has zero weight.
        assert float(np.abs(np.asarray(fp.weights)[..., nv:]).max()) == 0.0
        # Gamma real_gamma=True vs complex path agrees to machine precision.
        partner0 = jax.device_put(jnp.asarray(_partner(g_z, q_crys[0])), NamedSharding(mesh, P()))
        fp._rows_room = 1.0                                             # force n_q=1 so iq=0 hits real_gamma=True
        r_gamma = fp.rows(0, True, partner0)
        assert r_gamma.dtype == jnp.float64
        fp._rows_room = 1.0e12                                          # multi-q complex path + _real_rows_program
        r_cplx = fp.rows(0, True, partner0)
        np.testing.assert_allclose(np.asarray(r_gamma), np.asarray(r_cplx), atol=1e-12 * max(float(np.abs(np.asarray(r_cplx)).max()), 1.0))
    finally:
        fp.release()
    assert fp.psi is None and fp.at is None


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
    exact = jax.device_put(jnp.asarray(scale * np.einsum("mn,omk->onk", h.conj(), toy["points"])), face)
    none = btf.first_order(algebra.face_ops(mesh), exact, jax.device_put(jnp.asarray(toy["points"]), face),
                           jax.device_put(jnp.asarray(np.stack([h] * len(MOMENTS))), face), scale=scale)
    assert float(np.abs(np.asarray(none) / size).max()) < 1e-11


def test_pair_terms_and_occupation_weights_hook():
    e_i, e_a = 0.3, -1.1
    for o, kappa in enumerate(MOMENTS):
        total = sum(c * e_i**wl * e_a**wr for out, wl, wr, c in btf.pair_terms(MOMENTS) if out == o)
        assert total == pytest.approx((e_a - e_i) ** kappa, rel=1e-13)
    # Fractional occupations + energy shift produce exact default channel weights and terms.
    occ = np.array([[1.0, 0.4, 0.0], [0.9, 0.2, 0.0]])
    e = np.array([[-0.5, 0.1, 0.8], [-0.4, 0.2, 0.9]])
    w, terms = btf.pair_occupation_weights(occ, e, 0.1, (0, 2))
    assert w.shape == (3, 2, 2) and terms == btf.pair_terms((0, 2))
    np.testing.assert_allclose(w[0], occ[:, :2], atol=1e-15)
    np.testing.assert_allclose(w[2], occ[:, :2] * (e[:, :2] - 0.1) ** 2, atol=1e-15)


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
