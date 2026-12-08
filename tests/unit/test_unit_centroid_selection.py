"""Consolidated LORRAX test suite: ``tests/unit/test_unit_centroid_selection.py``.

Covers: test_centroid_orbit_pool, test_centroid_batch_price_cpu, test_centroid_face_carrier_cpu, test_centroid_sketch_select_cpu, test_centroid_staged_faces_cpu.
"""

# ==========================================================================
# Source: tests/test_centroid_orbit_pool.py
# ==========================================================================
import numpy as np

from centroid.kmeans_isdf import _restore_orbit_pool


def _numpy_group_pc(G, labels, active, budget):
    """Independent scalar recurrence using only the already-built prefix."""
    residual = G.diagonal().real.copy()
    floor = np.sqrt(np.finfo(float).eps)*residual.max()
    factor = np.zeros((len(G), budget), complex)
    selected = []
    admitted = set()
    available = active.copy()
    taken = []
    committed = 0
    while committed < budget:
        choices = []
        for group in np.unique(labels[active]):
            rows = np.flatnonzero((labels == group) & active)
            if group in admitted or len(rows) > budget-committed:
                continue
            score = np.where(residual[rows] > floor, residual[rows], 0).mean()
            choices.append((score, -group, rows))
        if not choices:
            break
        _, neg_group, rows = max(choices, key=lambda item: item[:2])
        admitted.add(-neg_group)
        committed += len(rows)
        for _ in rows:
            candidates = np.flatnonzero((labels == -neg_group) & available)
            p = candidates[np.argmax(residual[candidates])]
            j = len(selected)
            take = residual[p] > floor
            if take:
                col = (G[:, p]-factor[:, :j]@factor[p, :j].conj())/np.sqrt(residual[p])
                col[p] = np.sqrt(residual[p])
                factor[:, j] = col
                residual = np.maximum(residual-np.abs(col)**2, 0)
            selected.append(p)
            taken.append(take)
            available[p] = False
            residual[p] = 0
    return np.array(selected), np.count_nonzero(taken), factor


def test_duplicate_pool_repair_closure_density_order_and_grid_capacity():
    # A nonsymmorphic glide: (x,y,z) -> (x+1/2,-y,z). Construct the
    # independent integer-grid orbits directly, without the symmetry service.
    grid = (8, 4, 2)
    all_idx = np.array(list(np.ndindex(grid)))
    flat = np.arange(len(all_idx))
    image = all_idx.copy()
    image[:, 0] = (image[:, 0]+4) % 8
    image[:, 1] = (-image[:, 1]) % 4
    partner = np.ravel_multi_index(image.T, grid)
    canonical = np.minimum(flat, partner)
    weight = (1+canonical % 11).reshape(grid).astype(float)
    Rinv = np.stack((np.eye(3), np.diag([1, -1, 1]))).astype(int)
    tau = np.array([[0., 0., 0.], [.5, 0., 0.]])
    seed = all_idx[[0, partner[0]]]

    result = _restore_orbit_pool(seed, grid, weight, Rinv, tau, 7)
    selected = np.ravel_multi_index(result.T, grid)
    assert len(selected) == len(np.unique(selected)) == 6
    assert set(selected) == set(partner[selected])
    assert set(np.ravel_multi_index(seed.T, grid)) <= set(selected)
    available = np.unique(canonical[canonical != canonical[0]])
    order = sorted(available, key=lambda r: (-weight.flat[r], r))
    assert set(np.unique(canonical[selected])) == {canonical[0], *order[:2]}
    assert np.array_equal(result, _restore_orbit_pool(seed, grid, weight, Rinv, tau, 7))

    full = _restore_orbit_pool(seed, grid, weight, Rinv, tau, 1000)
    assert len(full) == len(all_idx)
    assert np.array_equal(np.sort(np.ravel_multi_index(full.T, grid)), flat)
    assert _restore_orbit_pool(seed, grid, weight, Rinv, tau, 2) is seed


def test_literal_complex_pc_full_rank_and_exhausted_tail():
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common.pivoted_cholesky import make_sharded_pivoted_cholesky_select

    mesh = Mesh(np.array(jax.local_devices()[:1]), ("x",))
    active = np.arange(24) < 22
    for feature_rank in (3, 22):
        rng = np.random.default_rng(901+feature_rank)
        features = rng.normal(size=(22, feature_rank))+1j*rng.normal(size=(22, feature_rank))
        G = np.zeros((24, 24), complex)
        G[:22, :22] = features@features.conj().T
        expected_piv, expected_rank, expected_L = _numpy_group_pc(
            G, np.arange(24), active, 20)
        kernel = make_sharded_pivoted_cholesky_select(
            mesh, 24, 20, mesh_axis="x")
        piv, L, rank, d_final, d_taken, trace, info = jax.device_get(kernel(
            jax.device_put(G, NamedSharding(mesh, P("x", None))), None,
            jax.device_put(active, NamedSharding(mesh, P("x")))))
        assert int(rank) == expected_rank
        assert np.array_equal(piv[:rank], expected_piv[:rank])
        assert len(np.unique(piv)) == 20 and np.all((piv >= 0) & (piv < 22))
        np.testing.assert_allclose(L, expected_L, rtol=1e-11, atol=1e-11)
        assert np.max(np.abs(L[:, d_taken == 0]), initial=0) == 0
        remainder = G-L@L.conj().T
        assert np.linalg.eigvalsh(remainder).min() > -1e-10
        assert np.all(np.isfinite(d_final)) and np.all(np.isfinite(trace))
        if feature_rank == 3:
            np.testing.assert_allclose(remainder, 0, atol=1e-11)


def test_legacy_group_pc_dependent_labels_and_independent_factor():
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common.pivoted_cholesky import make_sharded_pivoted_cholesky_select

    mesh = Mesh(np.array(jax.local_devices()[:1]), ("x",))
    labels = np.r_[np.repeat(np.arange(6), [3, 2, 3, 4, 5, 5]), -1, -1].astype(np.int32)
    active = np.arange(24) < 22
    for feature_rank in (3, 22):
        rng = np.random.default_rng(147+feature_rank)
        features = rng.normal(size=(22, feature_rank))+1j*rng.normal(size=(22, feature_rank))
        G = np.zeros((24, 24), complex)
        G[:22, :22] = features@features.conj().T
        # Independent NumPy recurrence: select the largest active residual,
        # deflate one column, then remove every row of that label.
        d = np.diag(G).real.copy()
        available = active.copy()
        factor = np.zeros((24, 5), complex)
        floor = np.sqrt(np.finfo(float).eps)*d.max()
        chosen, took = [], []
        for j in range(5):
            candidates = np.flatnonzero(available)
            p = candidates[np.argmax(d[candidates])]
            take = d[p] > floor
            if take:
                col = (G[:, p]-factor[:, :j]@factor[p, :j].conj())/np.sqrt(d[p])
                col[p] = np.sqrt(d[p])
                factor[:, j] = col
                d = np.maximum(d-np.abs(col)**2, 0)
            chosen.append(p)
            took.append(take)
            available[labels == labels[p]] = False
        expected_rank = sum(took)
        kernel = make_sharded_pivoted_cholesky_select(mesh, 24, 5, mesh_axis="x")
        piv, L, rank, _, d_taken, _, _ = jax.device_get(kernel(
            jax.device_put(G, NamedSharding(mesh, P("x", None))),
            jax.device_put(labels, NamedSharding(mesh, P("x"))),
            jax.device_put(active, NamedSharding(mesh, P("x")))))
        assert int(rank) == expected_rank
        assert np.array_equal(piv[:rank], np.asarray(chosen)[:rank])
        assert len(np.unique(labels[piv])) == len(piv) == 5
        assert np.all((piv >= 0) & (piv < 22))
        np.testing.assert_allclose(L, factor, rtol=1e-11, atol=1e-11)
        assert np.max(np.abs(L[:, d_taken == 0]), initial=0) == 0


def test_selector_rows_are_whole_orbits_on_the_lattice():
    """The selector's snap and unfold, on the host alone: positions off the
    lattice become whole orbits of rows (checked by enumeration in exact
    fractions), a repeated and a special representative are made up to the
    candidate budget, the same code serves a coarse and a fine lattice, and a
    box the group does not map onto itself refuses by name."""
    from fractions import Fraction
    import pytest
    from tests._wave_fixtures import _lazy_import_driver
    _snap_and_unfold = _lazy_import_driver("centroid.kmeans_cli")._snap_and_unfold
    from symmetry_maps import (centroid_source_map_and_wrap, lattice_orbit_structure,
                               recover_atomic_space_group)
    R, Rinv, tau = recover_atomic_space_group(              # Si, Fd-3m: 48 operations
        np.array([[0., 1, 1], [1, 0, 1], [1, 1, 0]]),
        np.array([[0., 0, 0], [.25, .25, .25]]), np.array([0, 0]))
    assert len(R) == 48
    shift = [[Fraction(float(v)).limit_denominator(8) for v in row] for row in tau]

    def orbit(row, box):
        return {tuple(int((sum(int(Rinv[s][a][b]) * Fraction(int(row[b]), box[b])
                               for b in range(3)) + shift[s][a]) % 1 * box[a])
                      for a in range(3)) for s in range(48)}

    rng = np.random.default_rng(0)
    for box in ((12, 12, 12), (24, 24, 24)):
        frac = rng.random((9, 3))
        frac[7] = frac[6]                                  # two representatives, one row
        frac[8] = 0.01 / box[0]                            # rounds to an atom: an orbit of 2
        reps = np.rint(frac * box).astype(int) % box
        first = set().union(*(orbit(row, box) for row in reps))
        target = 9 * 48
        indices, snapped, n_unique, orbit_id = _snap_and_unfold(
            frac, box, rng.random(box), True, Rinv, tau, 48, target)
        rows = set(map(tuple, indices.tolist()))
        assert indices.dtype == np.int64 and len(rows) == len(indices) == n_unique
        assert np.array_equal(snapped, indices / np.array(box))
        assert np.array_equal(indices[:8], reps[[0, 1, 2, 3, 4, 5, 6, 8]])
        assert first <= rows and len(first) < n_unique <= target      # pool made up
        assert all(orbit(row, box) <= rows for row in indices)        # whole orbits
        assert np.array_equal(orbit_id, lattice_orbit_structure(indices, box, Rinv, tau)[0])
        centroid_source_map_and_wrap(indices, R, 2*np.pi*tau, box)
    with pytest.raises(ValueError, match="GATE centroid_lattice_invariance"):
        _snap_and_unfold(frac, (36, 36, 40), None, True, Rinv, tau, 48, target)


# ==========================================================================
# Source: tests/test_centroid_batch_price_cpu.py
# ==========================================================================
from types import SimpleNamespace

import numpy as np
import pytest


def _mesh(shape):
    import jax
    from jax.sharding import Mesh
    world = int(np.prod(shape))
    if len(jax.devices()) < world:
        pytest.skip(f"needs {world} virtual CPU devices")
    return Mesh(np.asarray(jax.devices()[:world]).reshape(shape), ("x", "y"))


@pytest.mark.parametrize("shape", [(1, 1), (2, 2)])
def test_sketch_batch_price_covers_the_loader_tile(shape):
    from centroid.candidates import candidate_band_carrier
    from centroid.sketch_select import _batch_bytes_per_k
    from common.wfn_transforms import _centroid_resident_bytes
    from runtime.padding import padded_axis, padded_mu_extent
    mesh = _mesh(shape)
    p = int(mesh.size)
    for ngkmax, M, width, ns in ((30000, 3000, 790, 2), (6355, 8997, 790, 2),
                                 (284, 37, 9, 2), (555, 120, 14, 1)):
        m_pad = padded_mu_extent(M, mesh)
        left, right = (0, min(4, width)), (0, width)
        per_k = _batch_bytes_per_k(mesh, ns=ns, m_pad=m_pad, left=left, right=right,
                                   ngkmax=ngkmax)
        faces = 16.0 * ns * m_pad * candidate_band_carrier(width, mesh, 64) / p
        band_tile = padded_axis(min(width, 64), p, name="tile").carrier
        for k_batch in (1, 7, 64):
            loader = SimpleNamespace(ngkmax=ngkmax, nspinor=ns, nkpts=k_batch)
            _, _, held = _centroid_resident_bytes(
                band_tile, False, k_batch, loader, 0, mesh, M, m_pad, 45 ** 3,
                width, width, k_batch, k_batch, ns, p, False, None, False, True,
                cand_faces=True)
            assert per_k * k_batch >= held, (shape, ngkmax, M, k_batch, per_k * k_batch, held)
        assert per_k > faces, (per_k, faces)


# ==========================================================================
# Source: tests/test_centroid_face_carrier_cpu.py
# ==========================================================================
from functools import reduce
from operator import mul
import re
from types import SimpleNamespace

import numpy as np
import pytest


def _owners(side, mu, ns, nb_total, band_tile, mask=None):
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common import wfn_transforms as W
    world = side * side
    if len(jax.devices()) < world:
        pytest.skip(f"needs {world} virtual CPU devices")
    mesh = Mesh(np.asarray(jax.devices()[:world]).reshape(side, side), ('x', 'y'))
    carrier = (mu + world - 1) // world * world
    n_mu_in = mu if mask is None else carrier
    y = NamedSharding(mesh, P(None, None, None, 'y'))
    x = NamedSharding(mesh, P(None, 'x', None, None))
    by = NamedSharding(mesh, P(None, 'y', None, None))
    bx = NamedSharding(mesh, P(None, 'x', None, None))
    band = NamedSharding(mesh, W.band_sphere_spec())
    meta = SimpleNamespace(mu_basis=None, b_id_4_user=nb_total)
    face, _ = W._centroid_face_kernels(0, meta, mask, n_mu_in, carrier,
                                     nb_total, x, y, bx, by)
    zero, _, insert, _ = W._centroid_stream_kernels(face,
        np.zeros((n_mu_in, 3), np.int32), 1, SimpleNamespace(nkpts=1), mesh,
        meta, carrier, nb_total, 3, ns, x, y)
    return mesh, carrier, band, y, x, zero, insert


@pytest.mark.parametrize('side', (2, 3))
def test_streamed_faces_keep_spin_conjugation_and_terminal_updates(side):
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    world = side * side
    for mu, ns, packed in ((10, 2, False), (13, 1, False),
                           (13, 2, True), (13, 4, False)):
        carrier = (mu + world - 1) // world * world
        mask = None
        if packed:
            mask = np.ones(carrier, bool)
            mask[np.linspace(1, carrier - 2, carrier - mu, dtype=int)] = False
            assert mask.sum() == mu
        nb_total = world + 3
        mesh, carrier, band, _, _, zero, insert = _owners(
            side, mu, ns, nb_total, world, mask)
        n_mu_in = mu if mask is None else carrier
        ref = np.zeros((3, nb_total, ns, carrier), np.complex128)
        ay, ax = zero()
        # The terminal band tile must not clamp backwards over the first one.
        for call, (k0, b0, valid_b) in enumerate(((1, 0, world), (1, world, 3), (2, 0, world))):
            b, s, m = np.indices((world, ns, n_mu_in))
            host = (call + .1*b + .03*s + .007*m
                    + 1j*(.2 + .02*b - .01*s + .003*m))[None]
            if mask is not None:
                host[..., ~mask] = np.nan + 1j*np.nan
            tile = jax.make_array_from_callback(host.shape, band, lambda index: host[index])
            previous = ay, ax
            ay, ax = insert(ay, ax, tile, jnp.int32(k0), jnp.int32(b0),
                            valid_k=1, valid_b=valid_b)
            jax.block_until_ready((ay, ax))
            assert all(x.is_deleted() for x in previous), 'donated carries stayed live'
            physical = host[0, :valid_b].copy()
            if mask is not None:
                physical[..., ~mask] = 0
            ref[k0, b0:b0+valid_b, :, :n_mu_in] = physical
            np.testing.assert_array_equal(np.asarray(ay), ref)
            np.testing.assert_array_equal(np.asarray(ax), ref.conj().transpose(0, 3, 1, 2))


@pytest.mark.parametrize('side', (2, 3))
def test_abstract_insert_pads_on_band_owner_without_mu_halos_or_full_carry_copy(side):
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    jax.config.update('jax_enable_x64', True)
    mu, ns, nb_total = 2049, 4, 8191
    world = side * side
    band_tile = (8192 + world - 1) // world * world
    mesh, carrier, band, y, x, _, insert = _owners(
        side, mu, ns, nb_total, band_tile)
    scalar = jax.ShapeDtypeStruct((), jnp.int32, sharding=NamedSharding(mesh, P()))
    operands = (jax.ShapeDtypeStruct((3, nb_total, ns, carrier), jnp.complex128, sharding=y),
                jax.ShapeDtypeStruct((3, carrier, nb_total, ns), jnp.complex128, sharding=x),
                jax.ShapeDtypeStruct((1, band_tile, ns, mu), jnp.complex128, sharding=band),
                scalar, scalar)
    exe = insert.lower(*operands, valid_k=1, valid_b=nb_total).compile()
    text = exe.as_text()
    halos = [line for line in text.splitlines() if 'collective-permute' in line
             and 'source_target_pairs=' in line and '/pad' in line]
    assert not halos, halos
    stats = exe.memory_analysis()
    local_carry_bytes = 3 * nb_total * ns * (carrier // side) * 16
    assert stats.alias_size_in_bytes == 2 * local_carry_bytes
    # Exclude the carry parameters and their in-place updates, then bound
    # every remaining complex tensor by one μ-face tile (1/sqrt(P)).
    max_tile_elements = band_tile * ns * (carrier // side)
    for line in text.splitlines():
        if 'parameter(' in line or 'dynamic-update-slice(' in line or 'dynamic_update_slice' in line:
            continue
        match = re.match(r'\s*(?:ROOT )?%\S+ = c128\[([\d,]*)\]', line)
        if match:
            elements = reduce(mul, map(int, filter(None, match[1].split(','))), 1)
            assert elements <= max_tile_elements, line


def test_rectangular_bulk_faces_do_not_rematerialize_the_shared_carrier():
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common import wfn_transforms as W
    if len(jax.devices()) < 80:
        pytest.skip('needs the historical 8x10 virtual-device geometry')
    jax.config.update('jax_enable_x64', True)
    mesh = Mesh(np.asarray(jax.devices()[:80]).reshape(8, 10), ('x', 'y'))
    sy = NamedSharding(mesh, P(None, None, None, 'y'))
    sx = NamedSharding(mesh, P(None, 'x', None, None))
    sty = NamedSharding(mesh, P(None, 'y', None, None))
    stx = NamedSharding(mesh, P(None, 'x', None, None))
    band = NamedSharding(mesh, W.band_sphere_spec())
    fn, _ = W._centroid_face_kernels(0, SimpleNamespace(b_id_4_user=160),
                                    None, 1998, 2000, 160, sx, sy, stx, sty)
    value = jax.ShapeDtypeStruct((144, 160, 2, 1998), jnp.complex128, sharding=band)
    exe = fn.lower(value).compile()
    expected = ((144, 160, 2, 2000), (144, 2000, 160, 2))
    assert tuple(x.shape for x in exe.out_info) == expected
    max_face_elements = 144 * 160 * 2 * (2000 // 8)
    for line in exe.as_text().splitlines():
        match = re.match(r'\s*(?:ROOT )?%\S+ = c128\[([\d,]*)\]', line)
        if match:
            elements = reduce(mul, map(int, filter(None, match[1].split(','))), 1)
            assert elements <= max_face_elements, line
        assert not ('collective-permute' in line and 'source_target_pairs=' in line and '/pad' in line), line


# ==========================================================================
# Source: tests/test_centroid_sketch_select_cpu.py
# ==========================================================================
import numpy as np
import pytest


def _mesh__centroid_sketch_select(shape):
    import jax
    from jax.sharding import Mesh
    world = int(np.prod(shape))
    if len(jax.devices()) < world:
        pytest.skip(f"needs {world} virtual CPU devices")
    return Mesh(np.asarray(jax.devices()[:world]).reshape(shape), ("x", "y"))


def _cand_face(mesh, psi):
    """The loader's ``faces='cand'`` layout of host ``psi (nk, nb, ns, M)``."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from centroid.sketch_select import CAND
    from runtime.padding import padded_mu_extent
    nk, nb, ns, M = psi.shape
    y = np.zeros((nk, nb, ns, padded_mu_extent(M, mesh)), np.complex128)
    y[..., :M] = psi
    return jax.device_put(y, NamedSharding(mesh, P(None, None, None, CAND)))


def _random_psi(rng, nk, nb, ns, M):
    return rng.standard_normal((nk, nb, ns, M)) + 1j * rng.standard_normal((nk, nb, ns, M))


def _sketch(mesh, psi_r, psi_l, *, left, weights, n_rows, factors, seed=7,
            gamma_mode="charge"):
    import jax
    from centroid.sketch_select import _zero_kernel, sketch_from_faces, sketch_row_carrier
    from runtime.padding import padded_mu_extent
    nk = psi_r.shape[0]
    Y = _zero_kernel(mesh, sketch_row_carrier(n_rows, mesh),
                     padded_mu_extent(psi_r.shape[3], mesh))()
    Y = sketch_from_faces(
        Y, _cand_face(mesh, psi_r), None if psi_l is None else _cand_face(mesh, psi_l),
        mesh, n_rows=n_rows, sqrt_w=np.sqrt(weights), k_ids=np.arange(nk) + 3,
        k_pos=np.arange(nk), key_data=np.asarray(jax.random.key_data(
            jax.random.key(seed))), left_slice=left, factors=factors,
        gamma_mode=gamma_mode)
    Y = np.asarray(Y)
    assert not Y[0, n_rows:].any()
    return Y[0, :n_rows, :psi_r.shape[3]]


def _numpy_gram(psi_l, psi_r, weights, vertices):
    """``sum_v Z_v^H Z_v``, ``Z_v(a; k,l,b) = sqrt(w_k) sum_ab conj(psi^L_la) V_ab psi^B_bb``."""
    G = 0
    for V in vertices:
        Z = np.einsum("k,klsa,st,kbta->klba", np.sqrt(weights), psi_l.conj(), V, psi_r)
        Z = Z.reshape(-1, psi_r.shape[3])
        G = G + Z.conj().T @ Z
    return G


def test_exhaustive_sketch_reproduces_the_pair_grams():
    import jax
    jax.config.update("jax_enable_x64", True)
    from common.gamma_matrices import gammas
    mesh = _mesh__centroid_sketch_select((2, 2))
    rng = np.random.default_rng(3)
    nk, nb_r, M = 2, 6, 10
    weights = np.asarray([0.3, 0.7])
    cases = [("charge", 2, (1, 4), None), ("charge", 2, None, 3),
             ("transverse", 4, (1, 4), None), ("transverse", 4, None, 3)]
    for mode, ns, left, nb_sep in cases:
        psi_r = _random_psi(rng, nk, nb_r, ns, M)
        psi_l = None if nb_sep is None else _random_psi(rng, nk, nb_sep, ns, M)
        legs = psi_r[:, left[0]:left[1]] if psi_l is None else psi_l
        vertices = ([np.eye(ns)] if mode == "charge"
                    else [np.asarray(gammas[i]) for i in (1, 2, 3)])
        G = _numpy_gram(legs, psi_r, weights, vertices)
        n_v = len(vertices)
        Y = _sketch(mesh, psi_r, psi_l, left=left, weights=weights,
                    n_rows=n_v * nk * legs.shape[1] * nb_r, factors="exhaustive",
                    gamma_mode=mode)
        np.testing.assert_allclose(Y.conj().T @ Y, G, rtol=0,
                                   atol=1e-12 * np.abs(G).max(), err_msg=mode)
        # The Gaussian sketch is unbiased for the same Gram: a loose check
        # that the conjugation convention is the Gram's, not its transpose.
        Yg = _sketch(mesh, psi_r, psi_l, left=left, weights=weights,
                     n_rows=4000, factors="gaussian", gamma_mode=mode)
        rel = np.abs(Yg.conj().T @ Yg - G).max() / np.abs(G).max()
        assert rel < 0.15, (mode, rel)


def _orbits(rng, M):
    sizes, total = [], 0
    while total < M:
        s = int(min(rng.integers(1, 5), M - total))
        sizes.append(s)
        total += s
    gid = np.repeat(np.arange(len(sizes)), sizes)
    return gid[rng.permutation(M)].astype(np.int32), len(sizes)


def _numpy_group_order(G, gid, budget):
    """Greedy group-block pivoted Cholesky: best mean residual among groups that
    fit, every member pivoted largest residual first (the reference order)."""
    floor = np.sqrt(np.finfo(float).eps) * np.real(np.diag(G)).max()
    d = np.real(np.diag(G)).copy()
    L = np.zeros((len(G), 0), complex)
    order, used, left = [], np.zeros(len(G), bool), int(budget)
    sizes = np.bincount(gid)
    while True:
        fits = [g for g in np.unique(gid[~used]) if sizes[g] <= left]
        if not fits:
            return np.asarray(order)
        score = [np.where(d[gid == g] > floor, d[gid == g], 0).sum() / sizes[g] for g in fits]
        g = fits[int(np.argmax(score))]
        members = list(np.flatnonzero(gid == g))
        while members:
            p = max(members, key=lambda m: d[m])
            members.remove(p)
            if d[p] > floor:
                col = (G[:, p] - L @ L[p].conj()) / np.sqrt(d[p])
                col[used] = 0
                col[p] = np.sqrt(d[p])
                L = np.concatenate([L, col[:, None]], axis=1)
                d = d - np.abs(col) ** 2
            d[p] = 0
            used[p] = True
            order.append(p)
        left -= sizes[g]


def _select(mesh, Y_host, gid, n_groups, budget, n_slots, gamma):
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    from centroid.sketch_select import CAND, sketch_block_select, sketch_row_carrier
    from runtime.padding import padded_mu_extent
    r, M = Y_host.shape
    y = np.zeros((1, sketch_row_carrier(r, mesh), padded_mu_extent(M, mesh)), np.complex128)
    y[0, :r, :M] = Y_host
    Y = jax.device_put(y, NamedSharding(mesh, P(None, None, CAND)))
    return sketch_block_select(Y, mesh, group_id=gid, n_groups=n_groups,
                               point_budget=budget, n_slots=n_slots, gamma=gamma,
                               n_rows=r)


def test_sketch_select_is_mesh_independent_orbit_closed_and_greedy():
    import jax
    jax.config.update("jax_enable_x64", True)
    from centroid.sketch_select import prune_candidates_by_sketch, sketch_rows_default
    mesh4, mesh1 = _mesh__centroid_sketch_select((2, 2)), _mesh__centroid_sketch_select((1, 1))
    rng = np.random.default_rng(11)
    nk, ns, nb_r, M, budget = 2, 2, 8, 37, 20
    weights = np.asarray([0.5, 0.5])
    psi_r = _random_psi(rng, nk, nb_r, ns, M)
    n_rows = sketch_rows_default(budget)
    Y4 = _sketch(mesh4, psi_r, None, left=(0, 4), weights=weights,
                 n_rows=n_rows, factors="gaussian")
    Y1 = _sketch(mesh1, psi_r, None, left=(0, 4), weights=weights,
                 n_rows=n_rows, factors="gaussian")
    np.testing.assert_allclose(Y4, Y1, rtol=0, atol=1e-12 * np.abs(Y1).max())

    gid, n_groups = _orbits(rng, M)
    sizes = np.bincount(gid, minlength=n_groups)
    out4 = _select(mesh4, Y4, gid, n_groups, budget, 3, 0.7)
    out1 = _select(mesh1, Y4, gid, n_groups, budget, 3, 0.7)
    np.testing.assert_array_equal(out4[0], out1[0])
    assert out4[1] == out1[1]
    np.testing.assert_allclose(out4[2], out1[2], rtol=0, atol=1e-10 * out1[7])

    piv = out4[0]
    picked = np.unique(gid[piv])
    assert piv.size == np.unique(piv).size == int(sizes[picked].sum()) <= budget
    np.testing.assert_array_equal(np.sort(piv), np.flatnonzero(np.isin(gid, picked)))
    leftover = budget - piv.size
    unpicked = np.setdiff1d(np.arange(n_groups), picked)
    assert unpicked.size == 0 or sizes[unpicked].min() > leftover
    assert np.all(out4[2][piv] == 0.0)

    # One orbit per block and no cut: the greedy group-block order on Y^H Y.
    greedy = _select(mesh4, Y4, gid, n_groups, budget, 1, 1.0)[0]
    np.testing.assert_array_equal(greedy, _numpy_group_order(Y4.conj().T @ Y4, gid, budget))

    with pytest.raises(ValueError, match="four-component bispinor"):
        prune_candidates_by_sketch(
            None, None, np.zeros((4, 3), np.int64), 2, mesh4,
            band_range_left=(0, 1), band_range_right=(0, 1),
            gamma_mode="transverse")


def test_sketch_residuals_are_unbiased():
    import jax
    jax.config.update("jax_enable_x64", True)
    from centroid.sketch_select import sketch_rows_default
    mesh = _mesh__centroid_sketch_select((2, 2))
    rng = np.random.default_rng(5)
    nk, ns, nb_r, M, budget = 2, 2, 8, 96, 40
    weights = np.asarray([0.5, 0.5])
    psi_r = _random_psi(rng, nk, nb_r, ns, M)
    left = (0, 4)
    G = _numpy_gram(psi_r[:, left[0]:left[1]], psi_r, weights, [np.eye(ns)])
    n_rows = sketch_rows_default(budget)
    Y = _sketch(mesh, psi_r, None, left=left, weights=weights,
                n_rows=n_rows, factors="gaussian", seed=19)
    piv, rank, d_final, *_ = _select(mesh, Y, np.arange(M, dtype=np.int32), M,
                                     budget, 4, 0.7)
    rest = np.setdiff1d(np.arange(M), piv)
    S = np.asarray(piv)
    true = (np.real(np.diag(G))[rest] - np.real(np.einsum(
        "as,sa->a", G[np.ix_(rest, S)],
        np.linalg.solve(G[np.ix_(S, S)], G[np.ix_(S, rest)]))))
    ratio = np.median(d_final[rest] / true)
    shrink = (n_rows - rank) / n_rows
    assert rank == budget
    assert 0.75 < ratio < 1.18, (ratio, shrink)
    assert abs(np.log(ratio)) < 0.5 * abs(np.log(shrink)), (ratio, shrink)


# ==========================================================================
# Source: tests/test_centroid_staged_faces_cpu.py
# ==========================================================================
from functools import reduce
from operator import mul
import re
from types import SimpleNamespace

import numpy as np
import pytest


def _owners__centroid_staged_faces(shape, ns, mask=None, mu=13):
    import jax
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common import wfn_transforms as W
    world = int(np.prod(shape))
    if len(jax.devices()) < world:
        pytest.skip(f'needs {world} virtual CPU devices')
    mesh = Mesh(np.asarray(jax.devices()[:world]).reshape(shape), ('x', 'y'))
    carrier = (mu + world - 1) // world * world
    n_mu = mu if mask is None else carrier
    sy = NamedSharding(mesh, P(None, None, None, 'y'))
    sx = NamedSharding(mesh, P(None, 'x', None, None))
    sty = NamedSharding(mesh, P(None, 'y', None, None))
    stx = NamedSharding(mesh, P(None, 'x', None, None))
    band = NamedSharding(mesh, W.band_sphere_spec())
    meta = SimpleNamespace(mu_basis=None, b_id_4_user=world + 3)
    face, _ = W._centroid_face_kernels(0, meta, mask, n_mu, carrier,
                                      world + 3, sx, sy, stx, sty)
    zero, _, insert, _ = W._centroid_stream_kernels(
        face, np.zeros((n_mu, 3), np.int32), 1, SimpleNamespace(nkpts=1),
        mesh, meta, carrier, world + 3, 3, ns, sx, sy)
    return mesh, carrier, band, sy, sx, face, zero, insert


@pytest.mark.parametrize('shape', ((2, 2), (3, 3), (8, 10)))
@pytest.mark.parametrize('ns', (1, 2, 4))
def test_staged_faces_literal_mask_spin_and_donated_terminal_updates(shape, ns):
    import jax
    import jax.numpy as jnp
    jax.config.update('jax_enable_x64', True)
    world = int(np.prod(shape))
    carrier = (13 + world - 1) // world * world
    # Holes exercise the packed basis; the other spins exercise ordinary pads.
    mask = None
    if ns == 2:
        mask = np.zeros(carrier, bool)
        mask[np.linspace(0, carrier - 1, 13, dtype=int)] = True
        assert mask.sum() == 13
    _, carrier, band, _, _, _, zero, insert = _owners__centroid_staged_faces(shape, ns, mask)
    n_mu = 13 if mask is None else carrier
    expected = np.zeros((3, world + 3, ns, carrier), np.complex128)
    y, x = zero()
    for number, (k0, b0, valid_b) in enumerate(((1, 0, world), (1, world, 3),
                                                (2, 0, world))):
        k, b, s, m = np.indices((2, world, ns, n_mu))
        host = (10000*k + 100*b + 10*s + m + number*.125
                + 1j*(-17*k + 3*b - 7*s + .03125*m)).astype(np.complex128)
        host[1] = np.nan + 1j*np.nan
        host[0, valid_b:] = np.nan + 1j*np.nan
        if mask is not None:
            host[..., ~mask] = np.nan + 1j*np.nan
        tile = jax.make_array_from_callback(host.shape, band, lambda index: host[index])
        previous = y, x
        y, x = insert(y, x, tile, jnp.int32(k0), jnp.int32(b0),
                      valid_k=1, valid_b=valid_b)
        jax.block_until_ready((y, x))
        assert all(value.is_deleted() for value in previous)
        live = host[0, :valid_b].copy()
        if mask is not None:
            live[..., ~mask] = 0
        expected[k0, b0:b0 + valid_b, :, :n_mu] = live
        np.testing.assert_array_equal(np.asarray(y), expected)
        np.testing.assert_array_equal(np.asarray(x), expected.conj().transpose(0, 3, 1, 2))


def _assert_staged_dependency(text, shape):
    """Follow actual ENTRY operands, including fused slice dependencies."""
    entry = text.rsplit('\nENTRY ', 1)[1]
    definitions = {}
    root = None
    for line in entry.splitlines():
        match = re.match(r'\s*(ROOT )?%(\S+) = (.*)', line)
        if match:
            definitions[match[2]] = match[3]
            if match[1]:
                root = match[2]
    assert root is not None
    def ancestors(name):
        found, pending = set(), [name]
        while pending:
            current = pending.pop()
            if current not in found and current in definitions:
                found.add(current)
                pending.extend(re.findall(r'%([\w.\-]+)', definitions[current]))
        return found
    root_operands = re.search(r' tuple\(([^)]*)\)', definitions[root])
    assert root_operands, definitions[root]
    outputs = re.findall(r'%([\w.\-]+)', root_operands[1])
    assert len(outputs) == 2
    gathers = {name for name, rhs in definitions.items() if ' all-gather(' in rhs}
    permutations = {name for name, rhs in definitions.items() if ' collective-permute(' in rhs}
    a2a = {name for name, rhs in definitions.items() if ' all-to-all(' in rhs}
    assert len(gathers) == 2 and len(permutations) == 1 and len(a2a) == 2
    permute = next(iter(permutations))
    y_ancestors, x_ancestors = map(ancestors, outputs)
    # Returned Y's gather must complete before the product tile can move.
    before = gathers & y_ancestors & ancestors(permute)
    assert len(before) == 1
    after = gathers - before
    assert len(after) == 1
    assert permute in ancestors(next(iter(after)))
    assert next(iter(after)) in x_ancestors
    assert a2a <= ancestors(next(iter(before)))
    px, py = shape
    pairs = re.search(r'source_target_pairs=(\{\{.*?\}\})', definitions[permute])
    assert pairs, definitions[permute]
    actual = {(int(a), int(b)) for a, b in re.findall(r'\{(\d+),(\d+)\}', pairs[1])}
    expected = {(x*py+y, y*px+x) for x in range(px) for y in range(py)
                if x*py+y != y*px+x}
    assert actual == expected


@pytest.mark.parametrize('shape', ((2, 2), (3, 3), (8, 10)))
def test_staged_dependency_survives_face_and_terminal_insert_lowering(shape):
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    jax.config.update('jax_enable_x64', True)
    mesh, carrier, band, sy, sx, face, _, insert = _owners__centroid_staged_faces(shape, 2)
    world = int(np.prod(shape))
    tile = jax.ShapeDtypeStruct((2, world, 2, 13), jnp.complex128, sharding=band)
    face_exe = face.lower(tile).compile()
    _assert_staged_dependency(face_exe.as_text(), shape)
    max_face = 2 * world * 2 * carrier // min(shape)
    for line in face_exe.as_text().splitlines():
        match = re.match(r'\s*(?:ROOT )?%\S+ = c128\[([\d,]*)\]', line)
        if match:
            count = reduce(mul, map(int, filter(None, match[1].split(','))), 1)
            assert count <= max_face, line
    scalar = jax.ShapeDtypeStruct((), jnp.int32, sharding=NamedSharding(mesh, P()))
    operands = (jax.ShapeDtypeStruct((3, world + 3, 2, carrier), jnp.complex128, sharding=sy),
                jax.ShapeDtypeStruct((3, carrier, world + 3, 2), jnp.complex128, sharding=sx),
                tile, scalar, scalar)
    insert_exe = insert.lower(*operands, valid_k=1, valid_b=3).compile()
    _assert_staged_dependency(insert_exe.as_text(), shape)
    carry_bytes = 3 * (world + 3) * 2 * carrier * 16
    assert insert_exe.memory_analysis().alias_size_in_bytes == (
        carry_bytes // shape[0] + carry_bytes // shape[1])


def test_rectangular_bulk_chain_has_the_same_dependency_and_owned_face_bound():
    import jax
    import jax.numpy as jnp
    from common import wfn_transforms as W
    jax.config.update('jax_enable_x64', True)
    mesh, _, band, sy, sx, _, _, _ = _owners__centroid_staged_faces((8, 10), 2)
    from jax.sharding import NamedSharding, PartitionSpec as P
    face, _ = W._centroid_face_kernels(
        0, SimpleNamespace(b_id_4_user=160), None, 1998, 2000, 160,
        sx, sy, NamedSharding(mesh, P(None, 'x', None, None)),
        NamedSharding(mesh, P(None, 'y', None, None)))
    tile = jax.ShapeDtypeStruct((144, 160, 2, 1998), jnp.complex128, sharding=band)
    exe = face.lower(tile).compile()
    _assert_staged_dependency(exe.as_text(), (8, 10))
    assert tuple(info.shape for info in exe.out_info) == (
        (144, 160, 2, 2000), (144, 2000, 160, 2))
    for line in exe.as_text().splitlines():
        match = re.match(r'\s*(?:ROOT )?%\S+ = c128\[([\d,]*)\]', line)
        if match:
            count = reduce(mul, map(int, filter(None, match[1].split(','))), 1)
            assert count <= 144 * 160 * 2 * (2000 // 8), line
