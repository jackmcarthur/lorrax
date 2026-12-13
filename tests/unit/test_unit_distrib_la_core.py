"""Consolidated LORRAX test suite: ``tests/unit/test_unit_distrib_la_core.py``.

Covers: test_distrib_la_control_exchange, test_distrib_la_eigh_layout, test_distrib_la_flat_mesh_cpu, test_distrib_la_one_device, test_native2d_lu_cpu, test_polar_device_cut_cpu, test_lu_workspace_pricing_cpu, test_matmul_cache_ownership_cpu, test_subspace_cpu_callbacks, test_cusolvermp_release_floor, test_elpa_owned_lines_cpu, test_elpa_thread_cap_cpu.
"""

# ==========================================================================
# Source: tests/test_distrib_la_control_exchange.py
# ==========================================================================
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import importlib
import threading
import time

import pytest


@pytest.fixture
def cohort(monkeypatch):
    import jax
    from jax._src.distributed import global_state
    owner = importlib.import_module('distrib_la.plan')
    local = threading.local()
    count = 4

    class Generations(dict):
        # Threads represent distinct processes, each with its own module counter.
        def get(self, key, default=None):
            return super().get((local.rank,key), default)
        def __setitem__(self, key, value):
            super().__setitem__((local.rank,key), value)

    class Client:
        def __init__(self):
            self.data = {}
            self.calls = Counter()
            self.condition = threading.Condition()
            self.omit = False
        def key_value_set_bytes(self, key, value):
            with self.condition:
                self.calls['set'] += 1
                self.data[key] = value
                self.condition.notify_all()
        def key_value_increment(self, key, value):
            with self.condition:
                self.calls['increment'] += 1
                self.data[key] = self.data.get(key,0)+value
                return self.data[key]
        def blocking_key_value_get(self, key, _timeout):
            with self.condition:
                self.calls['wait'] += 1
                if not self.condition.wait_for(lambda: key in self.data, timeout=3):
                    raise RuntimeError('test cohort did not complete')
                return self.data[key].decode()
        def key_value_dir_get_bytes(self, prefix):
            with self.condition:
                self.calls['directory'] += 1
                # Directory order is deliberately unrelated to process order.
                return [(key,self.data[key]) for key in sorted(self.data,reverse=True)
                        if key.startswith(prefix+'/') and not (self.omit and key.endswith('/2'))]

    client = Client()
    monkeypatch.setattr(global_state, 'client', client)
    monkeypatch.setattr(jax, 'process_count', lambda: count)
    monkeypatch.setattr(jax, 'process_index', lambda: local.rank)
    monkeypatch.setattr(owner, '_AGREE_GEN', Generations())
    for name in ('devices','local_devices','default_backend'):
        monkeypatch.setattr(jax, name, lambda: pytest.fail('host exchange initialized a client'))

    def run(rank):
        local.rank = rank
        outputs = []
        for generation in range(2):
            time.sleep(.002*((rank+generation)%count))
            # An error is ordinary control data; every rank must see it unchanged.
            payload = dict(rank=rank,generation=generation)
            if rank == 2:
                payload['error'] = 'provider query unavailable'
            outputs.append(owner._exchange('workspace_fixture',payload))
        return outputs
    return count, client, run


def test_bulk_exchange_orders_ranks_and_generations_with_linear_rpcs(cohort):
    count, client, run = cohort
    with ThreadPoolExecutor(max_workers=count) as pool:
        outputs = list(pool.map(run,range(count)))
    assert all(out == outputs[0] for out in outputs)
    for generation, rows in enumerate(outputs[0]):
        assert [row['rank'] for row in rows] == list(range(count))
        assert {row['generation'] for row in rows} == {generation}
        assert rows[2]['error'] == 'provider query unavailable'
    assert client.calls == dict(set=2*(count+1),increment=2*count,wait=2*count,directory=2*count)
    assert sum(client.calls.values()) == 2*(4*count+1)


def test_completed_directory_cannot_hide_a_missing_rank(cohort):
    count, client, run = cohort
    client.omit = True
    with ThreadPoolExecutor(max_workers=count) as pool:
        futures = [pool.submit(run,rank) for rank in range(count)]
        for future in futures:
            with pytest.raises(RuntimeError, match='missing ranks'):
                future.result(timeout=5)


# ==========================================================================
# Source: tests/test_distrib_la_eigh_layout.py
# ==========================================================================
import math

import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp  # noqa: E402

from distrib_la import _cusolvermp  # noqa: E402
from distrib_la._column_panels import _panel_width  # noqa: E402
from distrib_la._cusolvermp import (  # noqa: E402
    _BLOCK_MAX, _BLOCK_MIN, _LU_BLOCK_MAX, _LU_BLOCK_MIN, _largest_block, drop_sentinels, lu_layout,
    pad_with_sentinels, retry_block, rhs_layout, solve_layout)
from distrib_la._elpa import _TILE, eigh_layout  # noqa: E402
from distrib_la._panel_matmul import _interleaved_width  # noqa: E402
from distrib_la._result_check import deflate_zero_rows  # noqa: E402
from distrib_la.resolve import _check_geometry  # noqa: E402


def _hermitian(n, rank, seed):
    rng = np.random.default_rng(seed)
    b = rng.standard_normal((rank, n)) + 1j * rng.standard_normal((rank, n))
    return b.conj().T @ b / n


def test_padded_and_shifted_eigh_numerics():
    # sentinel padding returns the unpadded eigensystem
    n, side = 61, 67
    a = _hermitian(n, 20, 1) - 0.3 * np.eye(n)      # indefinite, rank-deficient + shift
    w, q = (np.asarray(x) for x in jnp.linalg.eigh(pad_with_sentinels(jnp.asarray(a), side)))
    # the raw cuSOLVERMp buffer is V^H: rows are eigenvectors
    w, raw = drop_sentinels(w, q.conj().T, n)
    v = np.asarray(raw).conj().T
    ref = np.linalg.eigvalsh(a)
    assert np.max(np.abs(np.asarray(w) - ref)) < 1e-12 * np.max(np.abs(ref))
    assert np.linalg.norm(a @ v - v * np.asarray(w)) < 1e-12 * np.linalg.norm(a)
    assert np.linalg.norm(v.conj().T @ v - np.eye(n)) < 1e-12

    # shifted deflation keeps the spectrum and the zero rows
    n = 48
    a = np.zeros((n, n), complex)
    a[:40, :40] = _hermitian(40, 10, 2) - 0.05 * np.eye(40)   # negative live values too
    plain = jax.jit(deflate_zero_rows(jnp.linalg.eigh))(jnp.asarray(a))
    shifted = jax.jit(deflate_zero_rows(jnp.linalg.eigh, shift=True))(jnp.asarray(a))
    ref = np.linalg.eigvalsh(a)
    scale = np.linalg.norm(a)
    for w, v in (plain, shifted):
        w, v = np.asarray(w), np.asarray(v)
        assert np.all(np.diff(w) >= 0)
        assert np.max(np.abs(w - ref)) < 1e-13 * np.sqrt(n) * scale
        assert np.linalg.norm(a @ v - v * w) < 1e-12 * scale
        assert np.linalg.norm(v.conj().T @ v - np.eye(n)) < 1e-12
    assert np.sum(np.asarray(shifted[0]) == 0) >= n - 40

    # ``shift=False`` is the deflation every non-cuSOLVERMp route ran before: bitwise unchanged
    n = 40
    a = np.zeros((n, n), complex)
    a[:30, :30] = _hermitian(30, 12, 3)
    a = jnp.asarray(a)

    def before(x):
        dead = jnp.all(x == 0, axis=-1)
        bound = jnp.max(jnp.sum(jnp.abs(x), axis=-1), axis=-1)
        bound = jnp.where(bound > 0, bound, 1)
        sentinel = -2 * bound[..., None] * (1 + jnp.arange(n, dtype=bound.dtype) / n)
        diagonal = jnp.where(dead, sentinel, 0).astype(x.dtype)
        eye = jnp.eye(n, dtype=x.dtype)
        values, vectors = jnp.linalg.eigh(x + diagonal[..., :, None] * eye)
        restored = jnp.where(values < -1.5 * bound[..., None], 0, values)
        live_negative = jnp.any((restored < 0) & jnp.any(dead, axis=-1, keepdims=True))

        def reorder(operands):
            w, v = operands
            order = jnp.argsort(w, axis=-1, stable=True)
            return jnp.take_along_axis(w, order, axis=-1), jnp.take_along_axis(v, order[..., None, :], axis=-1)
        return jax.lax.cond(live_negative, reorder, lambda r: r, (restored, vectors))

    new = jax.jit(deflate_zero_rows(jnp.linalg.eigh))(a)
    old = jax.jit(before)(a)
    assert np.array_equal(np.asarray(new[0]), np.asarray(old[0]))
    assert np.array_equal(np.asarray(new[1]), np.asarray(old[1]))



# ----------------------------------------------------------------------------- layout properties
N_MAX = 200_000                          # the largest n LORRAX asks a dense layout for
_SQUARE = range(1, 9)                    # p x p meshes, P = p^2 <= 64
_MESHES = [(px, py) for px in range(1, 65) for py in range(1, 65) if px * py <= 64]


def _primes(limit):
    sieve = np.ones(limit + 1, bool)
    sieve[:2] = False
    for q in range(2, int(limit ** 0.5) + 1):
        if sieve[q]:
            sieve[q * q::q] = False
    return np.flatnonzero(sieve)


_PRIMES = _primes(N_MAX)

#: The LU one-tile rule.  With a room (``_cusolvermp.lu_one_tile``): one tile on 2x2, 3x3 and a
#: non-square mesh where its priced bytes fit the solve plan's room, checked with no room (the
#: 2 GiB getrs room) and at 40 GB.  Before it, a fixed relabel bound on the local tile.
_LU_ROOM_RULE = hasattr(_cusolvermp, "lu_one_tile")
_LU_ROOMS = (None, 40 * 10 ** 9) if _LU_ROOM_RULE else (None,)
_LU_BAND = getattr(_cusolvermp, "_LU_RELABEL_LOCAL_MIN", 8192)   # the fixed bound's tile band


def _lu_one_tile_expected(n, px, py, room):
    """Whether the LU rule allows one tile per rank for ``n`` on ``px x py`` in ``room``."""
    local = n // px
    if px == 1 or local <= _BLOCK_MAX:
        return True
    if not _LU_ROOM_RULE:
        return px != py or (px < 4 and local <= _LU_BAND)
    if px == py and px >= 4:
        return False
    from distrib_la.workspace import GETRS_DEFAULT_ROOM, lu_one_tile_bytes
    return lu_one_tile_bytes(n, px, py) <= (GETRS_DEFAULT_ROOM if room is None else room)


def _tiles(t_max, dense=4096, sample=1500):
    """Every tile up to ``dense``, the band around the former fixed LU relabel bound (8192), and
    above it a fixed sample: primes and two/three/six times a prime (the tiles with no block in
    [128, 256]), multiples of 128 and their neighbours, and uniform draws, all up to ``t_max``."""
    rng = np.random.default_rng(t_max)
    out = set(range(1, min(dense, t_max) + 1))
    out |= set(range(_LU_BAND - 200, _LU_BAND + 250))
    for mult in (1, 2, 3, 6):
        cand = mult * _PRIMES[(mult * _PRIMES > dense) & (mult * _PRIMES <= t_max)]
        if cand.size:
            out |= set(rng.choice(cand, size=min(sample // 4, cand.size), replace=False).tolist())
    m = 128 * rng.integers(dense // 128, t_max // 128 + 2, size=sample // 4)
    out |= {int(v + d) for v in m for d in (-1, 0, 1)}
    out |= set(rng.integers(dense, t_max + 1, size=sample // 4).tolist())
    out |= {3954, 7912, 8198, 10002, 15013, 2 * 4099}    # tiles that broke a layout before
    return sorted(t for t in out if 1 <= t <= t_max)


def _eigh_problems():
    """cuSOLVERMp eigh (and the polar dilation's 2n): ``solve_layout`` keeps tiles up to 256 whole
    and otherwise a block in [128, 256] that divides the solve tile, padding under 128 rows per
    rank; ``retry_block`` is None or a divisor of that tile in [8, block/2]."""
    bad = []
    for p in _SQUARE:
        for t in _tiles(N_MAX // p, dense=4096 // p, sample=1500 // p + 300):
            for n in (p * t, 2 * p * t):
                side, mb = solve_layout(n, p)
                tile, local = side // p, n // p
                ok = side % p == 0 and side >= n and tile % mb == 0
                ok &= ((side, mb) == (n, local) if local <= _BLOCK_MAX
                       else _BLOCK_MIN <= mb <= _BLOCK_MAX and tile - local < _BLOCK_MIN)
                rb = retry_block(n, p)
                ok &= rb is None or (8 <= rb <= mb // 2 and tile % rb == 0)
                if not ok:
                    bad.append(("eigh", p, n, side, mb, rb))
    return bad


def _elpa_problems():
    """ELPA eigh: a power-of-two block no larger than the dtype's preferred tile that divides
    the solve tile; padding under one block per rank."""
    bad = []
    for dtype in (np.float64, np.complex128):
        pref = _TILE[np.dtype(dtype).name]
        for p in _SQUARE:
            for t in _tiles(N_MAX // p):
                n = p * t
                side, nb = eigh_layout(n, p, dtype)
                tile = side // p
                ok = (side % p == 0 and side >= n and nb >= 1 and nb & (nb - 1) == 0
                      and nb <= pref and tile % nb == 0 and tile - t < nb)
                ok &= t < pref or nb == pref or tile == t
                if not ok:
                    bad.append(("elpa", np.dtype(dtype).name, p, n, side, nb))
    return bad


def _lu_problems():
    """cuSOLVERMp LU: one tile per rank only where the rule allows it (:func:`_lu_one_tile_expected`:
    1-D, tiles up to 256, and on 2x2, 3x3 and non-square meshes where it fits the room); otherwise
    a square block in [128, 256] that divides the padded tile, padding under 128 rows per rank.
    A refusal is valid; under the room rule only on a non-square mesh that one tile does not fit."""
    bad = []
    for px, py in _MESHES:
        step = px * py // math.gcd(px, py)
        sample = _tiles(N_MAX // step, dense=4096 // px if px == py else 256,
                        sample=1500 // px + 300 if px == py else 120)
        for s in sample:
            n = step * s
            local = n // px
            for room in _LU_ROOMS:
                one = _lu_one_tile_expected(n, px, py, room)
                try:
                    side, mb, nb = lu_layout(n, px, py) if room is None else lu_layout(n, px, py, room)
                except (ValueError, RuntimeError):
                    if _LU_ROOM_RULE and (px == py or one):
                        bad.append(("lu refused", px, py, n, room))
                    continue
                if (side, mb, nb) == (n, local, n // py):
                    if not one:
                        bad.append(("lu one tile", px, py, n, room))
                    continue
                tile = side // px
                if not (px == py and mb == nb and _LU_BLOCK_MIN <= mb <= _LU_BLOCK_MAX and side % px == 0
                        and tile % mb == 0 and 0 <= tile - local < _LU_BLOCK_MIN):
                    bad.append(("lu", px, py, n, room, side, mb, nb))
                if _LU_ROOM_RULE and one:
                    bad.append(("lu relabeled where one tile fits", px, py, n, room))
    return bad


def _rhs_problems():
    """LU right-hand sides: one block per process column unless relabeled with more than 256
    local columns; then a block in [128, 256] that divides the padded width (under 128 more)."""
    bad = []
    for py in range(1, 65):
        for s in _tiles(N_MAX // py, dense=max(256, 2048 // py), sample=400):
            nrhs = py * s
            for relabeled in (False, True):
                cols, nb_b = rhs_layout(nrhs, py, relabeled)
                if not relabeled or s <= _BLOCK_MAX:
                    ok = (cols, nb_b) == (nrhs, s)
                else:
                    width = cols // py
                    ok = (cols % py == 0 and width % nb_b == 0 and _LU_BLOCK_MIN <= nb_b <= _LU_BLOCK_MAX
                          and 0 <= width - s < _LU_BLOCK_MIN)
                if not ok:
                    bad.append(("rhs", py, nrhs, relabeled, cols, nb_b))
    return bad


def _panel_problems():
    """Panel widths: the face GEMM's interleaved panels (``panel_matmul``: at least one column,
    within the two-panel limit and K/p^2 local columns, evened out with less than one panel of
    pad) and the flattened-mesh column panels (``project_out``: the fewest panels within the
    byte cap, none empty)."""
    bad = []
    for p in _SQUARE:
        for kl in _tiles(N_MAX // p, dense=1024, sample=200):
            for limit in (1, 2, 7, 64, 1000, 10 ** 6):
                w = _interleaved_width(p * kl, p, limit)
                n_panel = -(-kl // w)
                cap = max(1, min(limit // (2 * p), kl // p if p > 1 else kl))
                if not (1 <= w <= cap and n_panel * w >= kl and n_panel * w - kl < w
                        and n_panel == -(-kl // cap)):
                    bad.append(("face gemm", p, kl, limit, w))
    for n_loc in _tiles(N_MAX, dense=1024, sample=200):
        for column, panel in ((16, 1), (16, 16), (16 * 49536, 1 << 30), (1, 7), (8, 10 ** 9)):
            w, n_panels = _panel_width(n_loc, column, panel)
            cap = max(1, min(n_loc, panel // column))
            if not (1 <= w <= cap and w * n_panels >= n_loc and w * (n_panels - 1) < n_loc
                    and n_panels == -(-n_loc // cap)):
                bad.append(("column panels", n_loc, column, panel, w, n_panels))
    return bad


def _geometry_problems():
    """Mesh-geometry refusals (resolve guard 5): exactly the meshes a library cannot run.  The
    cuSOLVERMp and ELPA eigh and the cuSOLVERMp Cholesky need a square mesh, ScaLAPACK a square or
    1-D one; nothing else is refused here (the 1-D cuSOLVERMp LU/Cholesky guard precedes it)."""
    rules = {("eigh", "cusolvermp"): lambda px, py: px != py,
             ("eigh", "elpa"): lambda px, py: px != py,
             ("cholesky", "cusolvermp"): lambda px, py: px != py,
             ("solve_lu", "cusolvermp"): lambda px, py: False,
             ("eigh", "scalapack"): lambda px, py: px > 1 and py > 1 and px != py,
             ("solve_lu", "scalapack"): lambda px, py: px > 1 and py > 1 and px != py}
    bad = []
    for (op, backend), refuse in rules.items():
        for px, py in _MESHES:
            try:
                _check_geometry(op, backend, px, py)
                refused = False
            except ValueError:
                refused = True
            if refused != refuse(px, py):
                bad.append(("geometry", op, backend, px, py, refused))
    return bad


@pytest.mark.parametrize("family", ["eigh", "elpa", "lu", "rhs", "panels", "geometry"])
def test_every_layout_is_valid_or_refused(family):
    bad = {"eigh": _eigh_problems, "elpa": _elpa_problems, "lu": _lu_problems,
           "rhs": _rhs_problems, "panels": _panel_problems, "geometry": _geometry_problems}[family]()
    assert not bad, f"{len(bad)} invalid {family} layouts, first: {bad[:10]}"


# ==========================================================================
# Source: tests/test_distrib_la_flat_mesh_cpu.py
# ==========================================================================
import numpy as np
import pytest


def _mesh(order=(0, 1, 2, 3)):
    import jax
    from jax.sharding import Mesh
    if len(jax.devices()) < 4:
        pytest.skip("needs 4 virtual CPU devices")
    return Mesh(np.asarray(jax.devices()[:4])[list(order)].reshape(2, 2), ("x", "y"))


def _complex(rng, *shape):
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


def _numpy_project(Y, Q, n_valid, chunk):
    """``Y <- (1 - Q_c Q_c^H) Y`` chunk by chunk, columns of ``Q`` past ``n_valid`` dropped."""
    Y = Y.copy()
    for b in range(Y.shape[0]):
        for c0 in range(0, n_valid, chunk):
            Qc = Q[b, :, c0:min(c0 + chunk, n_valid)]
            Y[b] = Y[b] - Qc @ (Qc.conj().T @ Y[b])
    return Y


def test_project_out_and_column_norms_match_numpy():
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    jax.config.update("jax_enable_x64", True)
    import distrib_la
    mesh = _mesh()
    rng = np.random.default_rng(2)
    R, n_loc, t, chunk = 24, 40, 12, 4
    for flat, q, n_valid in ((("y", "x"), 1, 10), (("x", "y"), 2, 12), (("y", "x"), 1, 0)):
        spec = P(None, None, flat)
        put = lambda a, s: jax.device_put(a, NamedSharding(mesh, s))  # noqa: E731
        Yh = _complex(rng, q, R, 4 * n_loc)
        Qh = _complex(rng, q, R, t) / np.sqrt(2 * R)
        ref = _numpy_project(Yh, Qh, n_valid, chunk)
        norms = (np.abs(ref) ** 2).sum(axis=1)
        panel = 16 * q * R * 3            # w = 3: 14 panels over 40 columns, the last clamped
        kw = dict(mesh=mesh, panel_bytes=panel, spec=spec, chunk=chunk)

        Y = put(Yh, spec)
        Ye, de = distrib_la.project_out(Y, put(Qh, P()), n_valid, **kw)
        assert Y.is_deleted()
        np.testing.assert_allclose(np.asarray(Ye), ref, rtol=0, atol=1e-12 * np.abs(ref).max())
        np.testing.assert_allclose(np.asarray(de), norms, rtol=1e-12)

        run = jax.jit(lambda Y, Q, k: distrib_la.project_out(Y, Q, k, **kw), donate_argnums=(0,))
        args = (put(Yh, spec), put(Qh, P()), jnp.int32(n_valid))
        temp = run.lower(*args).compile().memory_analysis().temp_size_in_bytes
        assert temp < Yh.nbytes / 4, (temp, Yh.nbytes / 4)   # less than one rank's block
        Yj, dj = run(*args)
        np.testing.assert_array_equal(np.asarray(Yj), np.asarray(Ye))
        np.testing.assert_array_equal(np.asarray(dj), np.asarray(de))

        Yn = put(np.asarray(Ye), spec)
        dn = distrib_la.column_norms(Yn, mesh=mesh, panel_bytes=panel, spec=spec)
        np.testing.assert_array_equal(np.asarray(dn), np.asarray(de))
        np.testing.assert_array_equal(np.asarray(Yn), np.asarray(Ye))

    with pytest.raises(ValueError, match="spec must be"):
        distrib_la.project_out(put(Yh, spec), put(Qh, P()), mesh=mesh, panel_bytes=panel,
                               spec=P(None, "x", "y"))


def test_replicated_gram_is_rank_ordered_and_matches_numpy():
    import jax
    from jax import shard_map
    from jax.sharding import NamedSharding, PartitionSpec as P
    jax.config.update("jax_enable_x64", True)
    import distrib_la
    rng = np.random.default_rng(4)
    a, b = _complex(rng, 4 * 6, 5), _complex(rng, 4 * 6, 3)
    flat = ("y", "x")
    rows = P(flat, None)
    results = []
    for mesh in (_mesh(), _mesh(order=(3, 1, 0, 2))):
        A, B = (jax.device_put(x, NamedSharding(mesh, rows)) for x in (a, b))
        inside = jax.jit(shard_map(lambda a, b: distrib_la.replicated_gram(a, b, axes=flat),
                                   mesh=mesh, in_specs=(rows, rows), out_specs=P(),
                                   check_vma=False))
        H_ab = np.asarray(distrib_la.replicated_gram(A, B, axes=flat, mesh=mesh))
        H_aa = np.asarray(distrib_la.replicated_gram(A, axes=flat, mesh=mesh))
        np.testing.assert_array_equal(np.asarray(inside(A, B)), H_ab)
        np.testing.assert_allclose(H_ab, a.conj().T @ b, rtol=0, atol=1e-13 * np.abs(H_ab).max())
        np.testing.assert_allclose(H_aa, a.conj().T @ a, rtol=0, atol=1e-13 * np.abs(H_aa).max())
        results.append((H_ab, H_aa))
    for x, y in zip(*results):
        np.testing.assert_array_equal(x, y)


# ==========================================================================
# Source: tests/test_distrib_la_one_device.py
# ==========================================================================
import importlib

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

import distrib_la
resolve_mod = importlib.import_module("distrib_la.resolve")
od = importlib.import_module("distrib_la._one_device")
@pytest.fixture
def mesh():
    if len(jax.devices()) < 4:
        pytest.skip("needs 4 host devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


#: The room a ROCM caller hands its LU plan: one GCD's budget (48.99 of 60.18 GB).
def _stand_in(monkeypatch, platform):
    monkeypatch.setattr(resolve_mod, "mesh_platform", lambda m: platform)
    monkeypatch.setattr(od, "mesh_platform", lambda m: platform)


def _face(mesh, a):
    spec = P(None, "x", "y") if a.ndim == 3 else P("x", "y")
    return jax.device_put(a, NamedSharding(mesh, spec))


def _hermitian__distrib_la_one_device(nb, n, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(nb, n, n)) + 1j * rng.normal(size=(nb, n, n))
    return a + np.conj(np.swapaxes(a, -1, -2))


def _eigh_ok(a, w, v):
    w, v = np.asarray(w), np.asarray(v)
    assert np.allclose(w, np.linalg.eigvalsh(a), atol=1e-11)
    r = np.linalg.norm(a @ v - v * w[..., None, :]) / np.linalg.norm(a)
    assert r < 1e-12


# ---- the router: one table (rows, GCD room, CUDA bound, room cap) ------------------------------
_LIB = (RuntimeError, ValueError)     # the library: absent here (RuntimeError) or refused later (ValueError)
#: (platform, op, requested, n, room, expected); n and room are keys of _n / _room below; the
#: expectation is ("=", backend) or ("raises", regex).
#: main 4bae15f55's ONE_DEVICE_MAX_N rows: the bound its round rule planned with.
# ---- the size route returns the right numbers --------------------------------------------------
def test_one_device_numerics_eigh_lu(mesh, monkeypatch):
    # eigh: whole matrices per rank, in rounds (8: one matrix per rank per round), face layout out
    a = _hermitian__distrib_la_one_device(5, 8)                              # ragged against P = 4
    for max_n in (8, 64):
        w, v = od.batched_distributed_eigh(_face(mesh, a), mesh=mesh, max_n=max_n)
        _eigh_ok(a, w, v)
        assert v.sharding.is_equivalent_to(NamedSharding(mesh, P(None, "x", "y")), 3)
        w1, v1 = od.distributed_eigh(_face(mesh, a[2]), mesh=mesh, max_n=max_n)
        _eigh_ok(a[2], w1, v1)
        assert v1.sharding.is_equivalent_to(NamedSharding(mesh, P("x", "y")), 2)
    # LU: one round and two rounds equal numpy
    rng = np.random.default_rng(5)
    A = rng.normal(size=(6, 8, 8)) + 1j * rng.normal(size=(6, 8, 8))
    B = rng.normal(size=(6, 8, 4)) + 1j * rng.normal(size=(6, 8, 4))
    ref = np.linalg.solve(A, B)
    one = od.batched_distributed_solve_lu(_face(mesh, A), _face(mesh, B), mesh=mesh, max_n=64)
    two = od.batched_distributed_solve_lu(_face(mesh, A), _face(mesh, B), mesh=mesh, max_n=8)
    assert od.rounds_for(6, 8, 4, 8, width=4) == 2
    for x in (one, two):
        assert np.allclose(np.asarray(x), ref, rtol=0, atol=1e-11)
        assert x.sharding.is_equivalent_to(NamedSharding(mesh, P(None, "x", "y")), 3)
    # through the plan, the room both selects one_device and bounds its rounds (one matrix a round);
    # a room one byte short of one matrix never builds the plan on one_device
    _stand_in(monkeypatch, "CUDA")
    room = od.one_device_bytes("eigh", 8)
    p = distrib_la.plan("eigh", mesh, backend="distributed", n=8, batched_route="auto", budget_bytes=room)
    assert p.backend == "one_device"
    ah = _hermitian__distrib_la_one_device(6, 8, seed=4)
    w, v = p.batched(_face(mesh, ah))
    _eigh_ok(ah, w, v)
    with pytest.raises(_LIB, match="cusolvermp"):
        distrib_la.plan("eigh", mesh, backend="distributed", n=8, batched_route="auto",
                        budget_bytes=room - 1)
    A5 = rng.normal(size=(5, 8, 8)) + 1j * rng.normal(size=(5, 8, 8))
    B5 = rng.normal(size=(5, 8, 8)) + 0j
    lu = distrib_la.plan("solve_lu", mesh, backend="distributed", n=8, batched_route="auto",
                         budget_bytes=od.one_device_bytes("solve_lu", 8))
    assert lu.backend == "one_device"
    X = lu.batched(_face(mesh, A5), _face(mesh, B5))
    assert np.allclose(np.asarray(X), np.linalg.solve(A5, B5), atol=1e-11)


# ==========================================================================
# Source: tests/test_native2d_lu_cpu.py
# ==========================================================================
import importlib
import re

import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

import distrib_la
from distrib_la import _native2d

jax.config.update("jax_enable_x64", True)


def _mesh__native2d_lu(side):
    if len(jax.devices()) < side * side:
        pytest.skip(f"requires {side * side} virtual CPU devices")
    return Mesh(np.asarray(jax.devices()[:side * side]).reshape(side, side), ("x", "y"))


def _fixture(n, nrhs, dtype, *, logical=None):
    """General indefinite A with dominant entries on cross-owner rows."""
    logical = n if logical is None else logical
    rng = np.random.default_rng(218)
    a = .025 * rng.standard_normal((2, logical, logical))
    exact = rng.standard_normal((2, logical, nrhs))
    if np.issubdtype(dtype, np.complexfloating):
        a = a + .025j * rng.standard_normal(a.shape)
        exact = exact + 1j * rng.standard_normal(exact.shape)
    diag = np.arange(logical)
    a[:, diag, diag] += np.where(diag % 2, -2., 3.)
    # Partial pivoting must move rows between process rows, not just pivot
    # the diagonal owner. Neither Hermiticity nor positive definiteness holds.
    a = a[:, np.roll(np.arange(logical), logical // 2 + 1), :].astype(dtype)
    exact = exact.astype(dtype)
    b = a @ exact
    full_a = np.broadcast_to(np.eye(n, dtype=dtype), (2, n, n)).copy()
    full_a[:, :logical, :logical] = a
    full_x = np.zeros((2, n, nrhs), dtype=dtype)
    full_x[:, :logical] = exact
    full_b = np.zeros_like(full_x)
    full_b[:, :logical] = b
    return full_a, full_b, full_x


def _put(mesh, a):
    return jax.device_put(a, NamedSharding(mesh, P(None, "x", "y")))


@pytest.mark.parametrize("side", [2, 3, 4])
def test_partial_pivot_general_and_padding(side):
    mesh = _mesh__native2d_lu(side)
    n, nrhs = side * 7, side * 3
    for dtype in (np.float32, np.complex64, np.float64, np.complex128):
        a, b, exact = _fixture(n, nrhs, dtype, logical=n - 1)
        b[:, :, -1], exact[:, :, -1] = 0, 0     # independent RHS carrier padding
        # Width five crosses owners and leaves a short final panel.
        x = _native2d.batched_distributed_solve_lu(
            _put(mesh, a), _put(mesh, b), mesh=mesh, block_size=5)
        assert x.sharding.is_equivalent_to(NamedSharding(mesh, P(None, "x", "y")), 3)
        result = np.asarray(x)
        eps = np.finfo(np.empty((), dtype=dtype).real.dtype).eps
        assert np.isfinite(result).all()
        assert np.max(np.abs(result - exact)) < 40 * n * eps
        assert np.array_equal(result[:, n - 1], np.zeros_like(result[:, n - 1]))
        assert np.array_equal(result[:, :, -1], np.zeros_like(result[:, :, -1]))
        error = np.linalg.norm(a @ result - b) / (
            np.linalg.norm(a) * np.linalg.norm(result) + np.linalg.norm(b))
        assert np.isfinite(error) and error < 20 * eps


def test_public_capacity_route_and_singular_refusal(monkeypatch):
    mesh = _mesh__native2d_lu(2)
    resolve = importlib.import_module("distrib_la.resolve")
    monkeypatch.setattr(resolve, "mesh_platform", lambda _: "ROCM")
    # A room too small for one whole matrix resolves to the existing 2-D
    # backend; no room also has a complete distributed implementation.
    for room in (None, 1):
        plan = distrib_la.plan("solve_lu", mesh, backend="distributed", n=14,
                               budget_bytes=room)
        assert plan.backend == "native2d"
        assert plan.route_for((2, 14, 14), np.complex128) == "backend_batched"
        a, b, exact = _fixture(14, 10, np.complex128, logical=13)
        result = plan.batched(_put(mesh, a), _put(mesh, b), block_size=5)
        np.testing.assert_allclose(np.asarray(result), exact, atol=1e-12, rtol=0)
    a[:, 5] = a[:, 4]
    with pytest.raises(ValueError, match="distrib_la_result_check"):
        plan.batched(_put(mesh, a), _put(mesh, b), block_size=5)
    # The old efficient local selection remains when its complete program fits.
    from distrib_la._one_device import one_device_bytes
    plan = distrib_la.plan("solve_lu", mesh, backend="distributed", n=14,
                           budget_bytes=one_device_bytes("solve_lu", 14))
    assert plan.backend == "one_device"


@pytest.mark.parametrize("side", [2, 3, 4, 12])
def test_actual_partitioned_program_has_only_faces_and_bounded_panels(side):
    mesh = _mesh__native2d_lu(side)
    # The large carrier ensures that a bounded panel cannot be mistaken for
    # a whole matrix. Abstract compilation allocates no numerical field.
    n = side * 171
    nrhs = side * 97
    a = jax.ShapeDtypeStruct((1, n, n), np.complex128,
                            sharding=NamedSharding(mesh, P(None, "x", "y")))
    b = jax.ShapeDtypeStruct((1, n, nrhs), np.complex128,
                            sharding=NamedSharding(mesh, P(None, "x", "y")))
    executable = _native2d._lu_kernel(mesh, n, nrhs, 128).lower(a, b).compile()
    assert "all-gather" not in executable.as_text(), "LU exchanges preselected rows/panels only"
    plan = distrib_la.plan("solve_lu", mesh, backend="native2d", n=n)
    checked = distrib_la.checked_program(lambda a, b: plan.batched(a, b), mesh,
                                        NamedSharding(mesh, P(None, "x", "y")),
                                        in_shardings=(a.sharding, b.sharding))
    # Include the production plan's independent pre-donation result check:
    # a bounded backend alone does not certify its enclosing caller.
    checked_executable = checked.lower(a, b).compile()
    largest = max(171 * 171, 171 * 128, 128 * 171, 128 * 128,
                  171 * 97, 2 * 128 * (171 + 97))
    for program in (executable, checked_executable):
        for dims in re.findall(r"c128\[([0-9,]+)\]", program.as_text()):
            count = int(np.prod([int(v) for v in dims.split(",")]))
            assert count <= largest, (dims, side, largest)
        assert program.memory_analysis().temp_size_in_bytes < 64 * largest * 16
    # Scalar pivot loops must not carry whole faces: otherwise XLA copies
    # both faces at every pivot instead of once for the completed panel.
    for line in executable.as_text().splitlines():
        if " while(" in line and '"known_trip_count":{"n":"128"}' in line:
            assert "c128[171,171]" not in line
            assert "c128[171,97]" not in line


def test_pivot_ties_are_ordered_and_shape_refusals():
    mesh = _mesh__native2d_lu(2)
    # Equal-magnitude alternatives on distinct row owners; lowest global
    # row is selected. The independent answer does not depend on tie choice.
    a = np.array([[0, 1, 0, 0], [2, 0, 1, 0], [-2, 0, 0, 1], [0, 1, 1, 2]], float)
    b = np.arange(8, dtype=float).reshape(1, 4, 2)
    result = _native2d.batched_distributed_solve_lu(
        _put(mesh, a[None]), _put(mesh, b), mesh=mesh, block_size=3)
    np.testing.assert_allclose(np.asarray(result), np.linalg.solve(a, b), atol=1e-12)
    with pytest.raises(ValueError, match="mesh-padded"):
        _native2d.batched_distributed_solve_lu(
            jax.numpy.zeros((1, 3, 3)), jax.numpy.zeros((1, 3, 2)), mesh=mesh)


@pytest.mark.parametrize("side", [2, 3, 4, 12])
def test_deferred_permutation_repeated_pivots_and_prior_lower_columns(side):
    """An almost full cycle repeatedly chooses the same final pivot row."""
    from scipy.linalg import lu_factor
    mesh = _mesh__native2d_lu(side)
    n, nrhs, width = side * 23, side * 3, 17
    logical = n - 1
    rng = np.random.default_rng(82)
    lower = np.eye(logical) + np.tril(
        .01 * (rng.normal(size=(logical, logical)) +
               1j * rng.normal(size=(logical, logical))), -1)
    upper = np.triu(.01 * (rng.normal(size=(logical, logical)) +
                          1j * rng.normal(size=(logical, logical))), 1)
    upper += np.diag(np.where(np.arange(logical) % 2, -2., 3.))
    physical = np.roll(lower @ upper, -1, axis=0)
    _, pivots = lu_factor(physical)
    assert np.count_nonzero(pivots[:width] == logical - 1) == width
    a = np.eye(n, dtype=np.complex128)[None]
    a[0, :logical, :logical] = physical
    exact = rng.normal(size=(1, n, nrhs)) + 1j * rng.normal(size=(1, n, nrhs))
    exact[:, logical:] = 0
    b = a @ exact
    result = _native2d.batched_distributed_solve_lu(
        _put(mesh, a), _put(mesh, b), mesh=mesh, block_size=width)
    np.testing.assert_allclose(np.asarray(result), exact, atol=5e-13, rtol=0)
    assert np.array_equal(np.asarray(result)[:, logical:], exact[:, logical:])


# ==========================================================================
# Source: tests/test_polar_device_cut_cpu.py
# ==========================================================================
import os
os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")
import numpy as np
import pytest

jax = pytest.importorskip("jax")
jax.config.update("jax_enable_x64", True)
from jax.sharding import NamedSharding, PartitionSpec as P

N = 16


def _mesh__polar_device_cut():
    if len(jax.devices()) < 4:
        pytest.skip("needs 4 host devices")
    return jax.sharding.Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _hermitian__polar_device_cut(rng, b, spectra):
    out = []
    for i in range(b):
        u, _ = np.linalg.qr(rng.standard_normal((N, N)) + 1j * rng.standard_normal((N, N)))
        out.append((u * spectra[i]) @ u.conj().T)
    a = np.asarray(out)
    return (a + np.conj(np.swapaxes(a, -1, -2))) / 2


def _stacks(layout, b):
    rng = np.random.default_rng(7)
    base = np.array([1.0, 0.6, 0.3, 0.12, 0.0901, 0.09005, 0.09, 0.05, 0.02] + [1e-3] * (N - 9))
    perp = _hermitian__polar_device_cut(rng, b, [base * (1 + 0.1 * i) for i in range(b)])
    top = _hermitian__polar_device_cut(rng, b, [np.linspace(1.0, 0.1, N) * (1 + 0.1 * i) for i in range(b)])
    mesh = _mesh__polar_device_cut()
    spec = P(None, "x", "y") if layout == "face" else P(("x", "y"), None, None)
    put = lambda a: jax.device_put(a, NamedSharding(mesh, spec))
    return mesh, put(perp), put(top)


def _plan(mesh):
    import distrib_la
    return distrib_la.plan("eigh", mesh, n=N, backend="off")


def _extent(k):
    return max(2, -(-int(k) // 2) * 2)


def _host_sequence(perp, top, cutoff, real, plan, tol, real_rows):
    """The partner cut as the rounds made it before: two selections, host counts, retain."""
    import distrib_la
    _, largest = distrib_la.leading_eigenvectors(top, 1, eigh_plan=plan, column_extent=_extent,
                                                 multiplet_tol=tol, real_rows=real_rows)
    directions, spectrum = distrib_la.leading_eigenvectors(
        perp, N, eigh_plan=plan, column_extent=_extent, multiplet_tol=tol, real_rows=real_rows)
    counts = tuple(int(np.sum(np.asarray(v) > float(cutoff) ** 2 * float(np.asarray(t)[0])))
                   if i < real else 0 for i, (v, t) in enumerate(zip(spectrum, largest)))
    if max(counts) == 0:
        return None, counts
    kept, values = distrib_la.retain_leading_eigenvectors(
        directions, spectrum, counts, mesh=plan.mesh, column_extent=_extent,
        multiplet_tol=tol, real_rows=real_rows)
    return kept, tuple(int(v.size) for v in values)


def _partner_cut_equals_the_host_sequence(layout, real_rows, cutoff, tol):
    import distrib_la
    mesh, perp, top = _stacks(layout, 4)
    plan = _plan(mesh)
    real = 3
    want_q, want = _host_sequence(perp, top, cutoff, real, plan, tol, real_rows)
    got_q, got = distrib_la.leading_eigenvectors_above(
        perp, top, cutoff, real=real, eigh_plan=plan, column_extent=_extent,
        multiplet_tol=tol, real_rows=real_rows)
    assert got == want and got[real:] == (0,) * (4 - real), (layout, real_rows, cutoff, tol)
    if want_q is None:
        assert got_q is None
    else:
        assert got_q.shape == want_q.shape and got_q.sharding.is_equivalent_to(want_q.sharding, 3)
        assert np.array_equal(np.asarray(got_q), np.asarray(want_q))


def _device_cut_equals_host_cut():
    from distrib_la import polar
    mesh = _mesh__polar_device_cut()
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(5)
    for trial in range(60):
        b, n = 4, int(rng.integers(2, 30))
        rows = np.sort(rng.random((b, n)) ** int(rng.integers(1, 6)))[:, ::-1].copy()
        for r in range(b):
            k = int(rng.integers(1, n)); rows[r, k] = rows[r, k - 1] * (1 - [1e-9, 1e-7, 1e-3][trial % 3])
        rows = np.sort(rows, axis=1)[:, ::-1].copy()
        agreed = jax.device_put(rows[:, ::-1].copy(), rep)
        tol, tau, real, mr = [1e-6, 1e-3, 0.0][trial % 3], [1e-3, 0.1, 0.5][trial % 3], 1 + trial % b, [None, 3][trial % 2]

        def cut(row):
            c = int(np.count_nonzero(row > tau * row[0]))
            return polar._close_spectral_cut(row, c if mr is None else min(c, mr), tol)
        host = polar._real_row_counts(tuple(rows), cut, real)
        dev = polar._device_cut_program(mesh, "singular", rows.shape, tau, mr, tol, real, None)(agreed)
        assert np.array_equal(np.asarray(dev), host)
        r, rc = int(rng.integers(1, n + 1)), [None, 1e-2][trial % 2]
        hostL = polar._leading_counts(tuple(rows), r, multiplet_tol=tol, real_rows=real, batched=True, rcond=rc)
        devL = polar._device_cut_program(mesh, "leading", rows.shape, r, None, tol, real, rc)(agreed)
        assert np.array_equal(np.asarray(devL), hostL)


def _singular_cut_public_path_retains_within_the_cap():
    """The public singular path on the device word retains 1..max_rank columns per row (the word's
    agreement with the host cut is _device_cut_equals_host_cut's)."""
    import distrib_la
    mesh, perp, _ = _stacks("face", 3)
    plan = _plan(mesh)
    q, spectra = distrib_la.right_singular_vectors(perp, 0.1, eigh_plan=plan, column_extent=_extent,
                                                   multiplet_tol=1e-3, max_rank=6)
    assert all(1 <= r.size <= 6 for r in spectra)


def _retained_spectra_are_read_only_on_request():
    import distrib_la
    from distrib_la.polar import RetainedSpectrum
    mesh, perp, _ = _stacks("face", 3)
    plan = _plan(mesh)
    q, spectra = distrib_la.leading_eigenvectors(perp, 4, eigh_plan=plan, column_extent=_extent,
                                                 multiplet_tol=1e-3)
    assert all(isinstance(r, RetainedSpectrum) for r in spectra)
    read = spectra[0]._read
    assert [r.size for r in spectra] == [len(r) for r in spectra] == [r.shape[-1] for r in spectra]
    assert read._host is None                      # sizes needed no transfer
    eig = np.linalg.eigvalsh(np.asarray(perp))[:, ::-1]
    for i, r in enumerate(spectra):
        np.testing.assert_allclose(np.asarray(r), eig[i, :r.size], rtol=1e-10, atol=1e-12)
        assert np.asarray(r).dtype == np.float64 and r[0] == np.asarray(r)[0]
    assert read._host is not None and read._device is None   # one read, the device copy released


def _agreed_spectrum_is_bitwise_the_replica(shape):
    from distrib_la import polar
    x = np.random.default_rng(1).standard_normal(shape)
    flat = x.reshape(-1)
    flat[0], flat[1], flat[2] = -0.0, np.nan, np.inf
    s = jax.device_put(x, NamedSharding(_mesh__polar_device_cut(), P()))
    got = polar._host_spectrum(s)
    want = x[..., ::-1].copy()
    assert got.dtype == np.float64 and got.shape == want.shape
    assert np.array_equal(got.view(np.uint64), want.view(np.uint64)), shape


def test_the_device_cut_equals_the_host_sequence():
    """The device-word cuts (partner cut on face and batch layouts, singular and leading cuts over
    random spectra) equal the host sequence, the public singular path stays within its cap, the
    retained spectra are the true eigenvalues read on request, and the agreed spectrum comes back
    as the replica's exact bits."""
    for layout, real_rows in (("face", None), ("batch", 3)):
        for cutoff, tol in ((0.3, 1e-3), (0.3, 0.0), (0.7, 1e-6), (2.0, 1e-6)):
            _partner_cut_equals_the_host_sequence(layout, real_rows, cutoff, tol)
    _device_cut_equals_host_cut()
    _singular_cut_public_path_retains_within_the_cap()
    _retained_spectra_are_read_only_on_request()
    for shape in ((312,), (4, 312), (2, 3, 17)):
        _agreed_spectrum_is_bitwise_the_replica(shape)


def test_failed_batch_normal_row_preserves_other_pairs_and_physical_scale(monkeypatch):
    """The Si Γ failure returned an entirely NaN spectrum on one finite q matrix."""
    import jax.numpy as jnp
    import distrib_la
    from distrib_la import _batch_reshard
    mesh, w, _ = _stacks("batch", 4)
    w = (w * 2.75e7).at[1, -5:, :].set(0).at[1, :, -5:].set(0)
    opts = dict(tau=0.1, eigh_plan=_plan(mesh), column_extent=_extent, real_rows=3)
    expected_q, expected_s = distrib_la.right_singular_vectors(w, **opts)
    native = _batch_reshard.batch_layout_eigh_call

    def failing_row(op, mesh, data, **kwargs):
        s, v = native(op, mesh, data, **kwargs)
        return s.at[1].set(jnp.nan), v.at[1].set(jnp.nan)

    monkeypatch.setattr(_batch_reshard, "batch_layout_eigh_call", failing_row)
    q, s = distrib_la.right_singular_vectors(w, **opts)
    assert q.sharding == expected_q.sharding
    assert len(s[-1]) == 0
    for i in (0, 2, 3):
        np.testing.assert_array_equal(s[i], expected_s[i])
        np.testing.assert_array_equal(q[i], expected_q[i])
    np.testing.assert_allclose(s[1], expected_s[1], rtol=3e-13)
    a = np.asarray(q[1])[:, :len(s[1])]
    b = np.asarray(expected_q[1])[:, :len(s[1])]
    np.testing.assert_allclose(a@a.conj().T, b@b.conj().T, atol=2e-12)
    with pytest.raises(ValueError, match="nonfinite singular spectrum"):
        distrib_la.right_singular_vectors(w.at[1, 0, 0].set(jnp.nan), **opts)


# ==========================================================================
# Source: tests/test_lu_workspace_pricing_cpu.py
# ==========================================================================
from types import SimpleNamespace

import pytest

GB = 1e9


def test_lu_layout_follows_the_room():
    from distrib_la._cusolvermp import _LU_BLOCK_MAX, lu_layout
    from distrib_la.workspace import lu_workspace_model
    big = int(40 * GB)
    # Either side of the former fixed 8192 bound on 2x2: one tile where it fits the room,
    # relabeled where it does not (no room: the 2 GiB getrs room), on both sides alike.
    for n in (16382, 16396):
        assert lu_layout(n, 2, 2, big)[1] == n // 2
        assert lu_layout(n, 2, 2)[1] <= _LU_BLOCK_MAX
    assert lu_workspace_model(16382, 2, 2, room=big).fixed / GB == pytest.approx(20.7, rel=0.05)
    assert lu_workspace_model(16382, 2, 2).fixed / GB == pytest.approx(2.147, rel=0.01)
    # 3x3 at tile 8191: one tile priced over the 27.2 GB measured, by under 25 %.
    assert 1.0 <= lu_workspace_model(3 * 8191, 3, 3, room=big).fixed / (27.2 * GB) <= 1.25
    assert lu_layout(4 * 1000, 4, 4, 1 << 62)[1] <= 256       # 4x4 and up always relabel
    # A non-square mesh has one tile only: run where it fits, refused by name where not.
    assert lu_layout(4096, 2, 4) == (4096, 2048, 1024)
    assert lu_layout(16400, 2, 4, 1 << 62) == (16400, 8200, 4100)
    with pytest.raises(ValueError, match=r"mesh 2x4 is not square.*2x2 \(4 ranks\) or 3x3 \(9 ranks\)"):
        lu_layout(16400, 2, 4)


def test_non_square_one_tile_priced_from_its_own_row():
    from distrib_la._cusolvermp import lu_layout
    from distrib_la.workspace import lu_workspace_model
    big = int(40 * GB)
    # distrib_la shape rerun 2026-11-11 (complex128, nrhs = n, mempool high-water, GB/rank).
    for (px, py, n), measured in {(2, 3, 11862): 1.49, (2, 3, 16380): 2.69, (2, 3, 24594): 5.74,
                                  (3, 2, 11862): 1.16, (3, 2, 16380): 2.07, (2, 4, 15816): 2.15,
                                  (2, 4, 16384): 2.29, (4, 2, 15816): 1.37, (4, 2, 16384): 1.45}.items():
        assert 1.0 <= lu_workspace_model(n, px, py, room=big).fixed / (measured * GB) <= 1.25
    # Ran at 4.4-11.9 GB on the earlier tree; the square row refused them in 40 GB.
    for px, py, n in ((3, 2, 24594), (2, 3, 36000), (3, 2, 36000)):
        assert lu_layout(n, px, py, big)[1] == n // px


def test_w_dyson_distributed_route_prices_lu_workspace_and_both_contexts():
    from distrib_la.workspace import GETRS_DEFAULT_ROOM
    from gw.stage_inventory import CONTEXT, SECOND_CONTEXT, Deck, stage_prices
    # 60k slab (N_mu 60000 -> 60012 on 6x6, relabeled): the planner's distributed W carries the
    # getrs-room floor and both cuSOLVERMp grids' contexts; on 2x4 only the local route is left.
    deck = Deck(nk=4, n_parent=2, nq=2, ns=2, nb=9010, nb_qp=832, ng=229376, fft=(128, 128, 250),
                nmu=60000, kgrid=(2, 2, 1), sys_dim=2)
    dist = dict(stage_prices(deck, 36)["W"])["distributed"]
    assert dist.vendor.fixed == GETRS_DEFAULT_ROOM
    assert dist.outside.fixed == pytest.approx(CONTEXT + SECOND_CONTEXT)
    assert SECOND_CONTEXT == 0.0
    assert [r for r, _ in stage_prices(deck, 8)["W"]] == ["local"]


def test_room_leg_default_route_holds_no_matrix_past_the_budget(monkeypatch):
    import importlib
    from lxkit import memory
    dla_plan = importlib.import_module("distrib_la.plan")       # the package exports plan()
    resolve = importlib.import_module("distrib_la.resolve")
    monkeypatch.setattr(resolve, "mesh_platform", lambda mesh: "CUDA")
    monkeypatch.setattr(memory, "run", lambda: {"budget": int(60 * GB)})
    mesh = SimpleNamespace(shape={"x": 2, "y": 2})
    bound = resolve.one_device_max_n("solve_lu", "CUDA", int(60 * GB))
    # Route (c) holds each matrix whole on one device: kept up to what the budget holds, the
    # library's own route past it.
    assert not dla_plan._size_routed_library("solve_lu", "distributed", mesh, bound, "cusolvermp")
    assert dla_plan._size_routed_library("solve_lu", "distributed", mesh, bound + 1, "cusolvermp")


# ==========================================================================
# Source: tests/test_matmul_cache_ownership_cpu.py
# ==========================================================================
import gc
import weakref

import runtime
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from common.collectives import device_put_process_local
from distrib_la import matmul


def _case(mesh, nb, dtype, transa, transb, accumulate):
    side = int(mesh.shape['x'])
    m, k, n = 2*side, 3*side, 4*side
    rng = np.random.default_rng(913 + nb)
    def values(shape):
        a = rng.normal(size=shape)
        if np.issubdtype(dtype, np.complexfloating):
            a = a + 1j*rng.normal(size=shape)
        return a.astype(dtype)
    a = values((nb, m, k) if transa == 'N' else (nb, k, m))
    b = values((nb, k, n) if transb == 'N' else (nb, n, k))
    c = values((nb, m, n)) if accumulate else None
    alpha, beta = 1.315313151, .217 if accumulate else 0.
    def op(a, trans):
        a = a if trans == 'N' else a.swapaxes(-1, -2)
        return a.conj() if trans == 'C' else a
    expected = alpha*(op(a, transa) @ op(b, transb))
    if c is not None:
        expected += beta*c
    face = NamedSharding(mesh, P(None, 'x', 'y'))
    inputs = [device_put_process_local(v, face) if v is not None else None
              for v in (a, b, c)]
    refs = [weakref.ref(v) for v in inputs if v is not None]
    got = matmul(*inputs, mesh=mesh, alpha=alpha, beta=beta,
                 transa=transa, transb=transb, backend='off',
                 batched_route='batch_reshard')
    jax.block_until_ready(got)
    for shard in got.addressable_shards:
        np.testing.assert_allclose(np.asarray(shard.data), expected[shard.index],
                                   rtol=3e-13, atol=3e-13)
    return refs


def cache_ownership_controls(mesh):
    """Literal ragged/transpose/accumulate identities and input lifetime, also MPI-safe."""
    records = []
    for nb, dtype, ta, tb, accumulate in (
            (4, np.float64, 'N', 'N', False),
            (3, np.complex128, 'C', 'T', True),
            (1, np.float64, 'T', 'N', True),
            (5, np.complex128, 'N', 'C', False)):
        refs = _case(mesh, nb, dtype, ta, tb, accumulate)
        gc.collect()
        assert all(ref() is None for ref in refs), 'cached GEMM retained a caller matrix'
        records.append(dict(batch=nb, dtype=np.dtype(dtype).name,
                            transa=ta, transb=tb, accumulate=accumulate))
    # Trace the factory at a fresh geometry: an escaped input tracer is a
    # separate failure even when only its dtype was read by the closure.
    face = NamedSharding(mesh, P(None, 'x', 'y'))
    width = 2*int(mesh.shape['x'])
    a = device_put_process_local(np.ones((7, width, width)), face)
    @jax.jit
    def traced(a):
        return matmul(a, a, mesh=mesh, backend='off', batched_route='batch_reshard')
    with jax.checking_leaks():
        jax.block_until_ready(traced(a))
    return records


def test_cached_matmul_does_not_retain_matrices_or_outer_tracers():
    devices = jax.devices('cpu')
    if len(devices) < 4 or jax.process_count() != 1:
        pytest.skip('requires four emulated CPU devices')
    jax.config.update('jax_enable_x64', True)
    mesh = Mesh(np.asarray(devices[:4]).reshape(2, 2), ('x', 'y'))
    cache_ownership_controls(mesh)


# ==========================================================================
# Source: tests/test_subspace_cpu_callbacks.py
# ==========================================================================
import ast
from pathlib import Path

import numpy as np
import pytest

jax = pytest.importorskip("jax")
import jax.numpy as jnp  # noqa: E402

from distrib_la import subspace  # noqa: E402

SOURCE = Path(subspace.__file__)


def test_callbacks_receive_numpy():
    seen = []

    def work(x, n):
        seen.append((type(x), type(n)))
        return x[:2].reshape(2) * int(n)

    out = jax.jit(lambda x: subspace._host_callback(
        work, jax.ShapeDtypeStruct((2,), x.dtype), x, jnp.int32(3)))(jnp.arange(4.0))
    assert np.allclose(out, [0.0, 3.0])
    assert seen and all(t is np.ndarray for pair in seen for t in pair)


def test_cpu_provider_has_no_raw_pure_callback():
    tree = ast.parse(SOURCE.read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CpuSubspacePlan")
    raw = [n.lineno for n in ast.walk(cls) if isinstance(n, ast.Attribute)
           and n.attr == "pure_callback"]
    assert not raw, f"CpuSubspacePlan calls jax.pure_callback directly at lines {raw}"


def test_cpu_provider_project_matches_numpy():
    jax.config.update("jax_enable_x64", True)
    cap = 6
    plan = subspace.CpuSubspacePlan(capacity=cap, n_eig=2)
    rng = np.random.default_rng(1)
    v = rng.normal(size=(cap, 3, 4)) + 1j * rng.normal(size=(cap, 3, 4))

    def run(v, h):
        return jax.lax.fori_loop(0, cap, lambda i, h: plan.project(
            v, v, jnp.int32(cap), h, i, jnp.int32(1)), h)

    h = jax.jit(run)(jnp.asarray(v), jnp.zeros((cap, cap), jnp.complex128))
    flat = v.reshape(cap, -1)
    np.testing.assert_allclose(np.asarray(h), flat.conj() @ flat.T, atol=1e-12)


# ==========================================================================
# Source: tests/test_cusolvermp_release_floor.py
# ==========================================================================
import ast
from pathlib import Path
import re
import shutil
import subprocess
import tomllib
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[2]


def test_native_provider_floor_requires_the_stamped_contract(tmp_path):
    """Old or unstamped libraries cannot bypass the newly required native guard."""
    from lxkit import native_provider
    from lxkit.legs import LEGS

    header = (ROOT / 'src/ffi/cpp/common/lorrax_ffi_abi.h').read_text()
    abi = int(re.search(r'^#define LORRAX_FFI_ABI_VERSION (\d+)$', header, re.MULTILINE)[1])
    assert abi >= 13
    for relative in ('src/ffi/common/ffi_loader.py',
                     'services/distrib_la/src/distrib_la/loader.py'):
        tree = ast.parse((ROOT / relative).read_text())
        mirrors = [node.value.value for node in tree.body if isinstance(node, ast.Assign)
                   and any(isinstance(name, ast.Name) and name.id == 'LORRAX_FFI_ABI_VERSION'
                           for name in node.targets)]
        assert mirrors == [abi], relative
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == 'open_and_attest']
        assert len(calls) == 1
        assert any(kw.arg == 'strict_unstamped' and isinstance(kw.value, ast.Constant)
                   and kw.value.value is True for kw in calls[0].keywords), relative

    for platform, leg in LEGS.items():
        options = dict(expected_abi=abi, abi_symbols={platform: leg.abi_symbol},
                       build_hint='rebuild from this source', strict_unstamped=True)
        path = str(tmp_path / leg.so_name)
        old = SimpleNamespace(**{leg.abi_symbol: lambda: 12})
        with pytest.raises(OSError, match='speaks abi=12'):
            native_provider.check_abi(old, platform, path, **options)
        with pytest.raises(OSError, match='no handler-ABI stamp'):
            native_provider.check_abi(SimpleNamespace(), platform, path, **options)
        current = SimpleNamespace(**{leg.abi_symbol: lambda: abi})
        native_provider.check_abi(current, platform, path, **options)


def test_loaded_cusolvermp_release_refuses_before_grid(tmp_path):
    """Compile the actual native guard alone; old releases never reach the grid."""
    compiler = shutil.which('c++')
    if compiler is None:
        pytest.skip('the metadata-only native refusal check needs a C++ compiler')
    source = (ROOT / 'src/ffi/cpp/cusolvermp/context.cc').read_text()
    start = source.index('if (mp_version < 901) {')
    stop = source.index('\n    }', start) + len('\n    }')
    guard = source[start:stop]
    assert stop < source.index('cusolverMpGridMapping_t layout')
    # Only the actual checked branch is compiled. CUDA/MPI headers, native
    # libraries and clients are deliberately absent from this host fixture.
    program = tmp_path / 'guard.cc'
    program.write_text('''#include <cstdlib>
#include <iostream>
#include <sstream>
#include <stdexcept>
void guard(int mp_version, int p, int q) {
    const int mp_major=mp_version/10000, mp_minor=(mp_version/100)%100, mp_patch=mp_version%100;
''' + guard + '''
}
int main(int argc, char** argv) {
    try { guard(std::atoi(argv[1]),std::atoi(argv[2]),std::atoi(argv[3])); }
    catch (const std::runtime_error& error) { std::cout << error.what(); return 7; }
    std::cout << "GRID_REACHED";
}
''')
    executable = tmp_path / 'guard'
    subprocess.run([compiler, '-std=c++17', str(program), '-o', str(executable)], check=True)
    for p, q in ((1, 1), (2, 2), (32, 32)):
        for version in (600, 702, 800, 900, 901, 10000):
            result = subprocess.run([str(executable), str(version), str(p), str(q)],
                                    capture_output=True, text=True)
            if version < 901:
                assert result.returncode == 7 and 'GRID_REACHED' not in result.stdout
                assert 'GATE cusolvermp_2d_grid_version' in result.stdout
                assert 'released cuSOLVERMp >= 0.9.1' in result.stdout
            else:
                assert result.returncode == 0 and result.stdout == 'GRID_REACHED'


def test_cuda12_staging_uses_the_declared_released_pair():
    """Installed-wheel and legacy-stage defaults agree with the package authority."""
    project = tomllib.loads((ROOT / 'pyproject.toml').read_text())
    extras = project['project']['optional-dependencies']
    solver = '0.9.1.9318.post1'
    blas = '0.10.0.3695'
    for cuda in ('cuda12', 'cuda13'):
        major = cuda.removeprefix('cuda')
        assert any(f'nvidia-cusolvermp-cu{major}=={solver};' in row for row in extras[cuda])
        assert any(f'nvidia-cublasmp-cu{major}=={blas};' in row for row in extras[cuda])
    stage = (ROOT / 'config/frontera/stage_ffi_deps.sh').read_text()
    assert f'LORRAX_CUSOLVERMP_PIN:=nvidia-cusolvermp-cu12=={solver}' in stage
    assert f'LORRAX_CUBLASMP_PIN:=nvidia-cublasmp-cu12=={blas}' in stage
    pypi = (ROOT / 'src/ffi/cpp/stage/cusolvermp_stage_pypi.sh').read_text()
    assert f'CUSOLVERMP_VERSION:={solver}' in pypi
    assert 'LEGACY_HEADER=' not in pypi
    redist = (ROOT / 'src/ffi/cpp/stage/cusolvermp_stage_cublasmp_redist.sh').read_text()
    assert f'CUBLASMP_VERSION:={blas}' in redist
    assert 'LORRAX_CUSOLVERMP_STAGE:=0.9.1_cuda12.9' in redist
    site = (ROOT / 'config/perlmutter/site_config.sh').read_text()
    assert re.search(r'^LORRAX_NVHPC_SUBPATH="0\.9\.1_cuda12\.9/', site, re.MULTILINE)
    launcher = (ROOT / 'src/ffi/cpp/run_shifter.sh').read_text()
    assert 'LORRAX_NVHPC_SUBPATH:=0.9.1_cuda12.9/' in launcher


# ==========================================================================
# Source: tests/test_elpa_owned_lines_cpu.py
# ==========================================================================
import math
import numpy as np
import pytest

jax = pytest.importorskip('jax')
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from distrib_la._elpa import _swap


@pytest.mark.parametrize('dtype', [np.float64, np.complex128])
@pytest.mark.parametrize('axis', [0, 1])
def test_dynamic_owned_tail_swap(dtype, axis):
    p = math.isqrt(jax.device_count())
    if p < 3 or p*p != jax.device_count():
        pytest.skip('requires a square virtual mesh with at least three ranks per axis')
    mesh = Mesh(np.asarray(jax.devices()).reshape(p, p), ('x', 'y'))
    n = 13*p
    ij = np.arange(n*n).reshape(n, n)
    value = np.sin(.17*(ij+1))
    if np.dtype(dtype).kind == 'c':
        value = value+1j*np.cos(.13*(ij+3))
    value = value.astype(dtype)
    face, rep = NamedSharding(mesh, P('x','y')), NamedSharding(mesh, P())
    operand = jax.device_put(value, face)
    fn = jax.jit(lambda a, j: _swap(a, j, axis, mesh=mesh),
                 in_shardings=(face, rep), out_shardings=face)
    # Runtime indices cross owners and include the no-op case, in one program.
    for index in (0, p+1, n-2, n-1):
        got = fn(operand, jax.device_put(np.int32(index), rep))
        want = value.copy()
        if axis == 0:
            want[[index,n-1],:] = want[[n-1,index],:]
        else:
            want[:,[index,n-1]] = want[:,[n-1,index]]
        np.testing.assert_array_equal(np.asarray(got), want)
        assert got.sharding.is_equivalent_to(face, 2)
    text = fn.lower(operand, jax.device_put(np.int32(0), rep)).compile().as_text()
    # Exact one-owner line transport has no native floating all-reduce. Integer
    # backend bookkeeping can still use its ordinary exact reduction.
    floating = [line for line in text.splitlines()
                if (' all-reduce(' in line or ' all-reduce-start(' in line)
                and ('f64[' in line or 'c128[' in line)]
    assert not floating, floating


def test_local_swap_retains_previous_contract():
    a = jnp.arange(35, dtype=jnp.float64).reshape(5, 7)
    for axis, index in ((0, 1), (1, 3)):
        want = np.asarray(a).copy()
        if axis == 0:
            want[[index,-1],:] = want[[-1,index],:]
        else:
            want[:,[index,-1]] = want[:,[-1,index]]
        np.testing.assert_array_equal(np.asarray(_swap(a, index, axis)), want)


# ==========================================================================
# Source: tests/test_elpa_thread_cap_cpu.py
# ==========================================================================
import ctypes.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


ROOT__elpa_thread_cap = Path(__file__).resolve().parents[2]
SOURCE__elpa_thread_cap = ROOT__elpa_thread_cap / 'src/ffi/cpp/elpa/eigh_ffi.cc'


def _thread_function():
    """Compile the production metadata owner, without a GPU/ELPA stand-in."""
    text = SOURCE__elpa_thread_cap.read_text()
    start = text.index('static int affinity_threads()')
    opened = text.index('{', start)
    depth = 1
    end = opened + 1
    while depth:
        depth += (text[end] == '{') - (text[end] == '}')
        end += 1
    return text[start:end]


def test_elpa_thread_request_uses_actual_openmp_runtime(tmp_path):
    compiler = shutil.which('g++')
    if compiler is None or ctypes.util.find_library('gomp') is None:
        pytest.skip('the real GNU OpenMP runtime and C++ compiler are required')
    allowed = sorted(os.sched_getaffinity(0))
    if len(allowed) < 4:
        pytest.skip('four allowed CPUs are required to separate runtime and affinity')
    header = ROOT__elpa_thread_cap / 'src/ffi/cpp/common/mkl_thread_pin.h'
    source = tmp_path / 'thread_cap.cc'
    source.write_text('#include <sched.h>\n#include <algorithm>\n'
                      f'#include "{header}"\n' + _thread_function() +
                      '\nextern "C" int requested_threads() { return affinity_threads(); }\n')
    library = tmp_path / 'thread_cap.so'
    subprocess.run([compiler, '-std=c++17', '-shared', '-fPIC', str(source),
                    '-Wl,--no-as-needed', '-lgomp', '-Wl,--as-needed', '-ldl',
                    '-o', str(library)], check=True, capture_output=True, text=True)
    # A fresh process loads a locally scoped library whose actual dependency
    # supplies OpenMP. Neither a fake vendor function nor an environment parser
    # substitutes for the production resolver/runtime call.
    child = '''import ctypes,json,os,sys
os.sched_setaffinity(0, json.loads(sys.argv[2]))
lib=ctypes.CDLL(sys.argv[1], mode=ctypes.RTLD_LOCAL)
lib.requested_threads.restype=ctypes.c_int
print(json.dumps({'requested':lib.requested_threads(),'affinity':len(os.sched_getaffinity(0))}))
'''
    for omp, cpus in ((2, allowed[:4]), (8, allowed[:2]), (6, allowed[:4]), (1, allowed[:4])):
        env = {**os.environ, 'OMP_NUM_THREADS': str(omp)}
        value = json.loads(subprocess.check_output(
            [sys.executable, '-c', child, str(library), json.dumps(cpus)], env=env, text=True))
        assert value == {'requested': min(omp, len(cpus)), 'affinity': len(cpus)}, (omp, value)
