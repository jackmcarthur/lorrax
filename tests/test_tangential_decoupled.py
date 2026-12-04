"""The staged face routes against the local round (CPU 2x2 mesh).

Run with ``JAX_PLATFORMS=cpu XLA_FLAGS=--xla_force_host_platform_device_count=4``.
A synthetic ordered pencil: four parents, each a full-rank positive real-pole model
W(z) = C diag(1/(z mu - 1)) C^H (k = n poles, so the half-pencil Gram is nonsingular)
with its exact moments M_k = sum_j c_j c_j^H mu_j^-(k+1), sampled at two imaginary
supports and their mirrors. The local round program (one whole parent per rank, the
numerical control of every route) and the decoupled face route (stage programs over
sub-batches, each eigh once over every parent, products by ``panel_matmul``) must
agree on the retained poles and factors to round-off.
"""
import numpy as np
import pytest
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh():
    if len(jax.devices()) < 4:
        pytest.skip("needs 4 host devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _model(rng, n, k):
    mu = np.sort(rng.uniform(0.5, 4.0, k))                       # inverse poles, Ry^-2
    c = rng.normal(size=(n, k)) + 1j * rng.normal(size=(n, k))
    return mu, c / np.sqrt(n)


def _w(mu, c, z):
    return (c * (1 / (z * mu - 1))[None, :]) @ np.conj(c.T)


def _dw(mu, c, z):
    return (c * (-mu / (z * mu - 1) ** 2)[None, :]) @ np.conj(c.T)


def _moment(mu, c, k):
    return (c * (mu ** -(k + 1))[None, :]) @ np.conj(c.T)


def _orthonormal(rng, n, w):
    q, _ = np.linalg.qr(rng.normal(size=(n, w)) + 1j * rng.normal(size=(n, w)))
    return q


def _pencil(mesh, seed=0, n=24, k=24, width=4, iw=2, q=4):
    """States, infinity panels and tables of ``q`` parents in the ordered paired layout."""
    from gw.tangential_directions import port_extent
    from gw.tangential_local import round_tables
    rng = np.random.default_rng(seed)
    extent = port_extent(mesh)
    nodes = [0.7j, 1.9j]
    models = [_model(rng, n, k) for _ in range(q)]
    directions = [[_orthonormal(rng, n, width) for _ in nodes] for _ in range(q)]
    states = []
    for sign in (1, -1):
        for a, z in enumerate(nodes):
            zz = sign * z
            qs = np.stack([directions[p][a] for p in range(q)])
            os_ = np.stack([_w(*models[p], zz) @ directions[p][a] for p in range(q)])
            ds = np.stack([_dw(*models[p], zz) @ directions[p][a] for p in range(q)])
            states.append((np.full(q, zz, np.complex128), qs, os_, ds))
    moments = [np.stack([_moment(*models[p], kk) for p in range(q)]) for kk in range(4)]
    qi = np.stack([np.linalg.eigh((moments[1][p] + np.conj(moments[1][p].T)) / 2)[1][:, -iw:] for p in range(q)])
    infinity = (qi, *(np.einsum("pij,pjk->pik", m, qi) for m in moments))
    counts = np.full((q, len(states)), width)
    widths = [extent(width)] * len(states)
    tables = round_tables(counts, widths, [s[0][0] for s in states], [iw] * q, extent(iw),
                          column_extent=extent, ordered=True, odd_moments=True)
    return states, infinity, tables, models


def _pad(a, w):
    return np.pad(a, ((0, 0), (0, 0), (0, w - a.shape[-1])))


def _placer(states, infinity, width, iw):
    """Place the pencil's states and infinity panels (zero-padded to the carrier) on a sharding."""
    def place(sharding):
        put = lambda a: jax.device_put(np.asarray(a), sharding)
        return ([(s[0], put(_pad(s[1], width)), put(_pad(s[2], width)), put(_pad(s[3], width))) for s in states],
                tuple(put(_pad(a, iw)) for a in infinity))
    return place


def test_face_routes_match_the_local_round(monkeypatch):
    """The decoupled face route (stage programs over sub-batches, eighs over every parent) and the
    scalar route's face round (one program, ``face_reduce_round``, pencil columns in the face's
    tile-interleaved order) against the local round on the synthetic pencil."""
    mesh = _mesh()
    import gw.tangential_execution as ex
    from gw.tangential_directions import port_extent
    from gw.tangential_execution import face_reduce_decoupled, face_ritz_carrier
    from gw.tangential_local import BATCH, reduce_round
    from gw.tangential_capacity import _local_eigenplan
    from gw.tangential_recipe import shared_real_pole_gates_ordered_v1
    extent = port_extent(mesh)
    states, infinity, tables, models = _pencil(mesh)
    q = len(models)
    width, iw = extent(4), extent(2)
    gram_keep = shared_real_pole_gates_ordered_v1["normalized_gram_keep"]["sector_threshold"]
    budget = 8
    side = int(tables["active"].shape[-1])
    place = _placer(states, infinity, width, iw)
    ls, li = place(NamedSharding(mesh, P(BATCH)))
    local = reduce_round(ls, li, tables, real=q, mesh_xy=mesh, native_eigh=_local_eigenplan(mesh, side).native_fn,
                         ordered=True, odd_moments=True, keep_budget=budget, retain_span=True, gram_keep=gram_keep)
    assert local[1][0].shape[-1] == side  # The CT round consumes this signed layout.
    fs, fi = place(NamedSharding(mesh, P(None, "x", "y")))
    for sub in (q, 2, 1):
        plan = _local_eigenplan(mesh, side)
        held = list(fs)
        dec = face_reduce_decoupled(held, fi, tables, mesh=mesh, eigh_plans=(plan, plan, plan), width=sub,
                                    ordered=True, odd_moments=True, keep_budget=budget, retain_span=True,
                                    gram_keep=gram_keep, carrier=face_ritz_carrier(mesh, budget))
        assert all(len(s) == 3 for s in held)          # the dW Q panels were released
        ld, dd = (jax.tree.map(np.asarray, r[3][0]) for r in (local, dec))
        assert np.all(dd["paired_metric_inverse_root_residual_relative"] < 1e-12), sub
        assert np.array_equal(ld["paired_metric_inverse_root_iterations"],
                              dd["paired_metric_inverse_root_iterations"]), sub
        for key in ("gram_spectrum_relative", "gram_min_relative", "paired_min_relative", "retained_metric_relative"):
            assert np.allclose(ld[key], dd[key], rtol=1e-8, atol=1e-12), (sub, key)
        for key in ("retained_rank", "paired_rank", "positive_count", "gram_valid", "orientation_paired"):
            assert np.array_equal(ld[key], dd[key]), (sub, key)
        lb, lp, la = (np.asarray(a) for a in local[0])
        db, dp, da = (np.asarray(a) for a in dec[0])
        assert dec[0][0].sharding.spec == P(None, "x", "y")
        assert np.array_equal(la, da)
        assert np.allclose(np.where(la, lp, 0), np.where(da, dp, 0), rtol=1e-8, atol=1e-10), sub
        for p in range(q):
            assert np.allclose(lb[p] @ np.conj(lb[p].T), db[p] @ np.conj(db[p].T), rtol=1e-7, atol=1e-9), (sub, p)
        # The face span's rows are in the face's tile-interleaved pencil order: position k of
        # the face holds row standard[k] of the whole-matrix order.
        from gw.tangential_pencil import join_vectors, split_vectors
        f = int(tables["order"].shape[-1])
        standard = join_vectors(split_vectors(np.arange(side)[None], (f // 2, f // 2, (side - f) // 2, (side - f) // 2), 1),
                                int(mesh.shape["y"]))[0]
        ly, dy = np.asarray(local[4]), np.zeros_like(np.asarray(dec[4]))
        dy[:, standard] = np.asarray(dec[4])
        for p in range(q):
            assert np.allclose(ly[p] @ np.conj(ly[p].T), dy[p] @ np.conj(dy[p].T), rtol=1e-7, atol=1e-9), (sub, p)

    # The scalar route's face round on a second pencil; its eigh stacks on route (c), as the staged
    # route's run on CPU.
    monkeypatch.setattr(ex, "face_eigh", lambda mesh_, n, room=None, backend=None: _local_eigenplan(mesh_, int(n)))
    states, infinity, tables, models = _pencil(mesh, seed=2)
    q = len(models)
    side = int(tables["active"].shape[-1])
    place = _placer(states, infinity, width, iw)
    ls, li = place(NamedSharding(mesh, P(BATCH)))
    local = reduce_round(ls, li, tables, real=q, mesh_xy=mesh, native_eigh=_local_eigenplan(mesh, side).native_fn,
                         ordered=True, odd_moments=True, keep_budget=8, gram_keep=gram_keep)
    fs, fi = place(NamedSharding(mesh, P(None, "x", "y")))
    face = ex.face_reduce_round(fs, fi, tables, mesh=mesh, budget=None, ordered=True, odd_moments=True,
                                keep_budget=8, eigh_backend="auto", room=1 << 30, admit=False, gram_keep=gram_keep,
                                carrier=ex.face_ritz_carrier(mesh, 8), consume_states=True)
    assert not fs
    for result, carrier in ((local, 8), (face, face_ritz_carrier(mesh, 8))):
        signed_factors, inverse_poles, signed_mask = result[1]
        assert signed_factors.shape[-1] == inverse_poles.shape[-1] == signed_mask.shape[-1] == 2 * carrier < side
    (lb, lp, la), (fb, fp, fa) = ([np.asarray(a) for a in r[0]] for r in (local, face))
    assert np.array_equal(la, fa)
    assert np.allclose(np.where(la, lp, 0), np.where(fa, fp, 0), rtol=1e-8, atol=1e-10)
    for p in range(q):
        assert np.allclose(lb[p] @ np.conj(lb[p].T), fb[p] @ np.conj(fb[p].T), rtol=1e-7, atol=1e-9), p

