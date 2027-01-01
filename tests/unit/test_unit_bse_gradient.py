"""Slopes of exciton energies (bse.bse_gradient), against the eigenvalues of small dense problems.

The dense Hamiltonian is written here from its definition; nothing of the BSE solver enters.  What the slopes
give together with a GW run is checked against BSE runs at displaced atoms in docs/theory/exciton-forces.md.
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from tests.conftest import host_ffi_available as _host_ffi_available  # noqa: E402

from bse import bse_gradient    # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _cpu_xla_reference_when_host_ffi_absent():
    if jax.default_backend() == "cpu" and not _host_ffi_available():
        from ffi.fft import xla_reference
        with xla_reference():
            yield
    else:
        yield

KGRID, N_C, N_V, N_MU, PAD = (3, 1, 2), 3, 2, 5, 2.0e3
N_K = int(np.prod(KGRID))
CELLS = np.stack(np.unravel_index(np.arange(N_K), KGRID), axis=1)
PHASE = np.exp(2j * np.pi * (CELLS / np.asarray(KGRID)) @ CELLS.T)       # [q, R]
MINUS = np.ravel_multi_index(tuple((-CELLS % np.asarray(KGRID)).T), KGRID)


def _random(rng, *shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def _model(rng, size=1.0) -> dict:
    """Energies, orbitals at the points, and two Coulomb matrices; ``W_(-q) = W_q^*``."""
    w = size * _random(rng, N_K, N_MU, N_MU)
    w = w + np.conj(np.swapaxes(w, 1, 2))
    v = size * _random(rng, N_MU, N_MU)
    return dict(eps_c=size * rng.uniform(1.0, 2.0, (N_K, N_C)), eps_v=size * rng.uniform(-2.0, -1.0, (N_K, N_V)),
                psi_c=size * _random(rng, N_K, N_C, N_MU), psi_v=size * _random(rng, N_K, N_V, N_MU),
                v=v + np.conj(v.T), w=w + np.conj(w[MINUS]))


def _solve(m, factor=2.0) -> tuple:
    """Eigenvalues and vectors ``(S, c, v, k)`` of ``eps_c - eps_v + factor V - W``."""
    pair = np.einsum("kcm,kvm->cvkm", m["psi_c"], m["psi_v"].conj())
    n = N_C * N_V * N_K
    h = factor / N_K * np.einsum("cvkm,mn,dujn->cvkduj", pair.conj(), m["v"], pair, optimize=True)
    k, j = np.indices((N_K, N_K))
    w = m["w"][np.ravel_multi_index(tuple(np.moveaxis((CELLS[k] - CELLS[j]) % np.asarray(KGRID), -1, 0)), KGRID)]
    h -= np.einsum("kcm,kvn,kjmn,jdm,jun->cvkduj", m["psi_c"].conj(), m["psi_v"], w, m["psi_c"], m["psi_v"].conj(),
                   optimize=True) / N_K
    h = h.reshape(n, n) + np.diag((m["eps_c"].T[:, None] - m["eps_v"].T[None]).reshape(n))
    e, x = np.linalg.eigh(h)
    return e, x.T.reshape(n, N_C, N_V, N_K)


def _data(m, mesh) -> dict:
    """What :mod:`bse.bse_loading` makes of it: bands and points padded to even numbers."""
    def put(x, *spec):
        return jax.device_put(jnp.asarray(x), NamedSharding(mesh, P(*spec)))

    def pad(x, *axes, value=0.0):
        return np.pad(x, [(0, x.shape[a] % 2 if a in axes else 0) for a in range(x.ndim)], constant_values=value)
    c, v = (pad(m[f"psi_{s}"], 1, 2)[:, :, None] for s in "cv")
    w_r = pad(np.einsum("qr,qmn->mnr", PHASE, m["w"]) / np.sqrt(N_K), 0, 1).reshape(N_MU + 1, N_MU + 1, *KGRID)
    return dict(
        psi_c_X=put(c, None, None, None, "x"), psi_c_Y_cX=put(c, None, "x", None, "y"),
        psi_v_Y=put(v, None, None, None, "y"), psi_v_X_vY=put(v, None, "y", None, "x"),
        V_q0=put(pad(m["v"], 0, 1), "x", "y"), W_R=put(w_r, "x", "y", None, None, None),
        eps_c=put(pad(m["eps_c"], 1, value=PAD)), eps_v=put(pad(m["eps_v"], 1, value=-PAD)),
        n_cond=N_C, n_val=N_V, n_rmu=N_MU, nkx=KGRID[0], nky=KGRID[1], nkz=KGRID[2],
        exchange_channel="singlet", densified=False, qp_rotation=None,
        q0_head="diagonal", q0_head_ry=0.0)


def _slopes(m, mesh, weights, **change) -> tuple:
    e, x = _solve(m)
    x = np.pad(x[:len(weights)], ((0, 0), (0, N_C % 2), (0, N_V % 2), (0, 0)))[:, None]
    x = jax.device_put(jnp.asarray(x), NamedSharding(mesh, P(None, None, "x", "y", None)))
    data = _data(m, mesh) | change
    return data, bse_gradient.exciton_gradient(data, mesh, x, e[:len(weights)], weights)


@pytest.mark.parametrize("weights, tile", [((1.0,), None), ((0.5, 0.0, 1.5), 2)])
def test_the_slopes_of_dense_eigenvalues(cpu_mesh_2x2, monkeypatch, weights, tile):
    """Band energies and W change at once; the amplitudes follow, which must not matter.  The orbitals are left to the forces."""
    rng = np.random.default_rng(1)
    m, d = _model(rng), _model(rng, 0.1)
    if tile:                                                        # three points per rank in tiles of two
        program = bse_gradient._direct_program
        monkeypatch.setattr(bse_gradient, "_direct_program", lambda mesh, kgrid, rows: program(mesh, kgrid, tile))
    _, out = _slopes(m, cpu_mesh_2x2, weights)
    p = np.asarray(weights) / np.sum(weights)

    def omega(x):
        return p @ _solve({k: m[k] + x * d[k] for k in m})[0][:len(p)]
    d |= {name: 0.0 * d[name] for name in ("v", "psi_c", "psi_v")}
    slope = (8.0 * (omega(1e-4) - omega(-1e-4)) - (omega(2e-4) - omega(-2e-4))) / 1.2e-3
    d_q = np.einsum("qr,rmn->qmn", PHASE, np.asarray(out["pairs"])[:, :N_MU, :N_MU])
    found = np.einsum("knn,kn->", out["density_matrix"], np.concatenate([d["eps_v"], d["eps_c"]], axis=1)).real
    found -= np.sum(d["w"] * d_q).real
    assert found == pytest.approx(slope, rel=1e-8)
    assert out["omega"] == pytest.approx(omega(0.0)) and out["direct"] == pytest.approx(-np.sum(m["w"] * d_q).real)


def test_mixing_among_electrons_is_a_one_particle_term():
    """What :meth:`gw.forces.kernel.Kernel.mixing` takes for it, against the slopes of exchange and attraction."""
    from gw.forces.kernel import Kernel
    rng, share = np.random.default_rng(2), np.array([0.4, 0.6])
    m = _model(rng)
    x = _solve(m)[1][:2]                                            # (S, c, v, k)
    k, j = np.indices((N_K, N_K))
    w = m["w"][np.ravel_multi_index(tuple(np.moveaxis((CELLS[k] - CELLS[j]) % np.asarray(KGRID), -1, 0)), KGRID)]
    rho = np.einsum("kcm,kvm,scvk->sm", m["psi_c"], m["psi_v"].conj(), x)
    u, t = 2.0 * rho @ m["v"].T, np.einsum("jdm,jun,sduj->sjmn", m["psi_c"], m["psi_v"].conj(), x)
    slope_c = np.einsum("s,scvk,kvm,sm->kcm", share, x.conj(), m["psi_v"], u) - np.einsum(
        "s,scvk,kvn,kjmn,sjmn->kcm", share, x.conj(), m["psi_v"], w, t, optimize=True)
    slope_v = np.einsum("s,scvk,kcm,sm->kvm", share, x, m["psi_c"], u.conj()) - np.einsum(
        "s,scvj,jcm,kjmn,skmn->jvn", share, x, m["psi_c"], w, t.conj(), optimize=True)
    psi, slope = (np.concatenate(both, axis=1) for both in ((m["psi_v"], m["psi_c"]), (slope_v, slope_c)))
    r = np.einsum("kmx,knx->kmn", psi.conj(), slope) / N_K
    dm = np.zeros((N_K, N_V + N_C, N_V + N_C), complex)
    dm[:, N_V:, N_V:] = np.einsum("s,scvk,sdvk->kcd", share, x, x.conj())
    dm[:, :N_V, :N_V] = -np.einsum("s,scvk,scuk->kvu", share, x.conj(), x)
    e, weights = np.sort(rng.uniform(-1.0, 1.0, (N_K, N_V + N_C)), axis=1), rng.uniform(size=(N_K, N_V + N_C))
    e[1, 3] = e[1, 2] + 1.0e-5                                      # two electrons of one DFT energy: the ratio is one
    kernel = Kernel("", 4, 0.0, 0.0, 0.0, 0.0, KGRID, dm, np.concatenate([m["eps_v"], m["eps_c"]], axis=1),
                    np.moveaxis(x, 3, 1), share, 2.0 / N_K)
    found = kernel.mixing(NS(first=4, rows=psi, energy=e), r, weights, 4 + N_V)
    d = e[:, None, :] - e[:, :, None]
    apart = np.abs(d) > 1.0e-4
    want = np.where(apart, (r - np.conj(np.swapaxes(r, 1, 2))) / np.where(apart, d, 1.0), dm)
    want -= weights[:, None] * np.eye(N_V + N_C)
    np.testing.assert_allclose(found, want, atol=1e-10)


def test_refusals(cpu_mesh_2x2):
    m = _model(np.random.default_rng(3))
    for weights, change, gate in (((0.0, 0.0), {}, "exciton_weights"), ((1.0, -1.0), {}, "exciton_weights"),
                                  ((1.0,), dict(densified=True), "exciton_gradient: got: .* kgrid_fine"),
                                  ((1.0,), dict(exchange_channel="triplet"), "exciton_gradient_energy")):
        with pytest.raises(ValueError, match=f"GATE {gate}"):
            _slopes(m, cpu_mesh_2x2, weights, **change)


def test_the_file_as_the_forces_read_it(cpu_mesh_2x2, tmp_path):
    from gw.forces import read_weights
    from gw.forces.kernel import read_kernel
    data, out = _slopes(_model(np.random.default_rng(4)), cpu_mesh_2x2, (1.0, 3.0))
    path = str(tmp_path / bse_gradient.FILE)
    bse_gradient.write_exciton_gradient(path, out, data, cpu_mesh_2x2, n_occ=4)
    order = np.random.default_rng(5).permutation(N_K)               # the WFN has its own order, and cells
    k = CELLS[order] / np.asarray(KGRID) - np.array([1.0, 0.0, 2.0])
    p, _ = read_weights(path, 1, n_occ=4, k_crys=k, energy=np.arange(8.0) * np.ones((N_K, 1)), mesh=cpu_mesh_2x2)
    diagonal = np.einsum("knn->kn", out["density_matrix"]).real[order]
    np.testing.assert_allclose(p, np.pad(diagonal, ((0, 0), (2, 0))), atol=1e-15)
    kernel = read_kernel(path, k, cpu_mesh_2x2)
    assert (kernel.first, kernel.stop, kernel.kgrid) == (2, 7, KGRID)
    assert kernel.omega == pytest.approx(kernel.bands + kernel.exchange + kernel.direct, abs=1e-9)
    np.testing.assert_array_equal(kernel.density_matrix, out["density_matrix"][order])
    np.testing.assert_array_equal(kernel.energies, out["energies"][order])
    np.testing.assert_array_equal(kernel.shares, [0.25, 0.75])
    np.testing.assert_allclose(np.einsum("s,skcv,skdv->kcd", kernel.shares, kernel.amplitudes, kernel.amplitudes.conj()),
                               kernel.density_matrix[:, N_V:, N_V:], atol=1e-14)
    assert kernel.exchange_weight == pytest.approx(2.0 / N_K)
    with h5py.File(path) as f:
        np.testing.assert_allclose(f["pair_distribution"][()], np.asarray(out["pairs"])[:, :N_MU, :N_MU])
    with h5py.File(path, "a") as f:                                 # quasiparticle states come with their rotation
        u = np.arange(9.0 * N_K).reshape(N_K, 3, 3)
        f["rotation"], f["rotation_energy"] = u, u[:, 0]
        f["pair_distribution"].attrs["rotation_first"] = 1
    turned = read_kernel(path, k, cpu_mesh_2x2)
    np.testing.assert_array_equal(turned.rotation, u[order])
    np.testing.assert_array_equal(turned.rotation_energy, u[order][:, 0])
    assert kernel.rotation is None and turned.rotation_first == 1
    with h5py.File(path, "a") as f:
        del f["pair_distribution"]
    assert read_kernel(path, k, cpu_mesh_2x2) is None               # weights alone
    # Rows of orbitals that hold more bands than the window.
    orbitals = NS(first=1, rows=np.zeros((N_K, 8, 1)))
    on = kernel.on_rows(orbitals, kernel.energies, 1)
    assert on.shape == (N_K, 8) and not on[:, [0, 6, 7]].any()
    np.testing.assert_array_equal(on[:, 1:6], kernel.energies)
    del out["amplitudes"]                                           # a file of an older version
    with h5py.File(str(tmp_path / "old.h5"), "w") as f:
        f["pair_distribution"] = np.zeros((N_K, N_MU, N_MU))
    with pytest.raises(ValueError, match="GATE exciton_gradient_amplitudes"):
        read_kernel(str(tmp_path / "old.h5"), k, None)


def test_read_exciton_gradient_roundtrip(cpu_mesh_2x2, tmp_path):
    """Pair test for ``write_exciton_gradient`` <-> ``read_exciton_gradient`` / ``read_pair_distribution``."""
    from jax.sharding import PartitionSpec as P
    data, out = _slopes(_model(np.random.default_rng(14)), cpu_mesh_2x2, (1.0, 2.0))
    path = str(tmp_path / bse_gradient.FILE)
    bse_gradient.write_exciton_gradient(path, out, data, cpu_mesh_2x2, n_occ=4)
    eg_raw = bse_gradient.read_exciton_gradient(path, mesh=cpu_mesh_2x2)
    assert eg_raw is not None
    assert (eg_raw.first, eg_raw.stop, eg_raw.kgrid) == (2, 7, KGRID)
    np.testing.assert_array_equal(eg_raw.density_matrix, out["density_matrix"])
    amplitudes = np.moveaxis(np.asarray(out["amplitudes"])[:, :N_C, :N_V], 3, 1)
    np.testing.assert_array_equal(eg_raw.amplitudes, amplitudes)
    # Scrambled k-order with periodic shifts matches reordered arrays.
    order = np.random.default_rng(15).permutation(N_K)
    k_shuf = CELLS[order] / np.asarray(KGRID) + np.array([1.0, -2.0, 0.0])
    eg_ord = bse_gradient.read_exciton_gradient(path, k_crys=k_shuf, mesh=cpu_mesh_2x2)
    np.testing.assert_array_equal(eg_ord.density_matrix, out["density_matrix"][order])
    np.testing.assert_array_equal(eg_ord.amplitudes, amplitudes[:, order])
    # Distributed pair_distribution read.
    basis = NS(n_canonical=out["pairs"].shape[1], n_logical=N_MU)
    pairs = bse_gradient.read_pair_distribution(path, KGRID, basis, cpu_mesh_2x2, partition_spec=P(None, "x", "y"))
    np.testing.assert_allclose(np.asarray(pairs)[:, :N_MU, :N_MU], np.asarray(out["pairs"])[:, :N_MU, :N_MU], atol=1e-15)
    # Weights-only file returns None.
    with h5py.File(path, "a") as f:
        del f["pair_distribution"]
    assert bse_gradient.read_exciton_gradient(path, k_crys=k_shuf, mesh=cpu_mesh_2x2) is None


def test_multi_exciton_streaming_dm_parity(cpu_mesh_2x2, monkeypatch):
    """Multi-exciton streaming builds ``dm`` on device (0 ``x`` host gathers) and matches exact reference."""
    import common.collectives as _coll

    rng = np.random.default_rng(42)
    m = _model(rng)
    weights = (0.4, 0.0, 1.2, 0.7, 0.0, 0.9)
    e, x_all = _solve(m)
    x_sel = x_all[:len(weights)]

    gathered_shapes: list[tuple[int, ...]] = []
    real_gather = _coll.gather_to_host

    def _spy_gather(arr, *args, **kwargs):
        gathered_shapes.append(tuple(int(d) for d in np.shape(arr)))
        return real_gather(arr, *args, **kwargs)

    monkeypatch.setattr(_coll, "gather_to_host", _spy_gather)

    x_pad = np.pad(x_sel, ((0, 0), (0, N_C % 2), (0, N_V % 2), (0, 0)))[:, None]
    x_dev = jax.device_put(jnp.asarray(x_pad), NamedSharding(cpu_mesh_2x2, P(None, None, "x", "y", None)))
    data = _data(m, cpu_mesh_2x2)
    out = bse_gradient.exciton_gradient(data, cpu_mesh_2x2, x_dev, e[:len(weights)], weights)

    # P1-7: No eigenvector (c_pad, v_pad, nk) is ever gathered to host!
    eigvec_shape = (int(x_pad.shape[2]), int(x_pad.shape[3]), N_K)
    assert eigvec_shape not in gathered_shapes

    # P2: explicit float64 pairs buffer
    assert out["pairs"].dtype == jnp.float64

    # Exact host reference for multi-exciton density_matrix
    p = np.asarray(weights, dtype=np.float64)
    p /= p.sum()
    active = p > 0.0
    x_act, share = x_sel[active], p[active]
    dm_ref = np.zeros((N_K, N_V + N_C, N_V + N_C), dtype=np.complex128)
    dm_ref[:, N_V:, N_V:] = np.einsum("s,scvk,sdvk->kcd", share, x_act, x_act.conj())
    dm_ref[:, :N_V, :N_V] = -np.einsum("s,scvk,scuk->kvu", share, x_act.conj(), x_act)
    np.testing.assert_allclose(out["density_matrix"], dm_ref, rtol=1e-14, atol=1e-14)

    # Also check padded band garbage in amplitudes is masked out of dm_cc / dm_vv
    x_dirty = x_pad.copy()
    x_dirty[:, :, N_C:, :, :] = 123.0 + 456.0j
    x_dirty_dev = jax.device_put(jnp.asarray(x_dirty), NamedSharding(cpu_mesh_2x2, P(None, None, "x", "y", None)))
    dm_cc_0 = jnp.zeros((N_K, int(x_pad.shape[2]), int(x_pad.shape[2])), dtype=jnp.complex128,
                        device=NamedSharding(cpu_mesh_2x2, P()))
    dm_vv_0 = jnp.zeros((N_K, int(x_pad.shape[3]), int(x_pad.shape[3])), dtype=jnp.complex128,
                        device=NamedSharding(cpu_mesh_2x2, P()))
    acc_fn = bse_gradient._dm_accum_program(cpu_mesh_2x2)
    for s in np.flatnonzero(p):
        dm_cc_0, dm_vv_0 = acc_fn(dm_cc_0, dm_vv_0, p[s], x_dirty_dev[s, 0], np.int32(N_C), np.int32(N_V))
    np.testing.assert_allclose(np.asarray(dm_cc_0)[:, :N_C, :N_C], dm_ref[:, N_V:, N_V:], rtol=1e-14, atol=1e-14)
    np.testing.assert_allclose(np.asarray(dm_vv_0)[:, :N_V, :N_V], dm_ref[:, :N_V, :N_V], rtol=1e-14, atol=1e-14)


def test_filled_and_empty_quasiparticle_states_apart(tmp_path, monkeypatch):
    """The two blocks of ``H_QP`` get their own eigenstates; with the part between them they are the same matrix."""
    from bse import qp_apart
    from file_io import restart_bundle
    rng, n_k, n, filled = np.random.default_rng(6), 2, 6, 4
    h = _random(rng, n_k, n, n)
    h = h + np.conj(np.swapaxes(h, 1, 2))
    energy, u = np.linalg.eigh(h)
    source, target = str(tmp_path / "sigma_mnk.h5"), str(tmp_path / "apart.h5")
    made = {"U_mnk": u, "E_qp_nk_rydberg": energy, "E_qp_nk_hartree": energy / 2, "band_range": np.array([3, 3 + n])}
    with h5py.File(source, "w") as f:
        for name, value in made.items():
            f[f"qp_rotations/{name}"] = value
    monkeypatch.setattr(restart_bundle, "read_qp_rotations_artifact", lambda path: made)      # needs the WFN's provenance
    gap, mixed = qp_apart.write(source, target, 3 + filled)
    with h5py.File(target) as f:
        states, levels, between = (f[f"qp_rotations/{x}"][()] for x in ("U_mnk", "E_qp_nk_rydberg", "between"))
        np.testing.assert_allclose(f["qp_rotations/E_qp_nk_hartree"][()], levels / 2)
    assert not states[:, :filled, filled:].any() and not states[:, filled:, :filled].any()
    np.testing.assert_allclose((states * levels[:, None]) @ np.conj(np.swapaxes(states, 1, 2)) + between, h, atol=1e-13)
    assert gap == pytest.approx(levels[:, filled:].min() - levels[:, :filled].max()) and 0.0 < mixed <= 1.0
    with pytest.raises(ValueError, match="GATE qp_apart"):
        qp_apart.write(source, target, 3)

    # P2-3: failed staging write / os.replace cleans up orphan .part file.
    import os
    target_fail = str(tmp_path / "apart_fail.h5")
    with monkeypatch.context() as mp:
        mp.setattr(os, "replace", lambda *_a: (_ for _ in ()).throw(OSError("injected replace failure")))
        with pytest.raises(OSError, match="injected replace failure"):
            qp_apart.write(source, target_fail, 3 + filled)
    assert not os.path.exists(f"{target_fail}.part")
    assert not os.path.exists(target_fail)


def test_write_exciton_gradient_qp_rotation_rank0_payload_and_bounds_gate(cpu_mesh_2x2, tmp_path, monkeypatch):
    """P1-2: write_exciton_gradient reads qp_rotations via rank0_read_payload and guards bounds."""
    from file_io import commit_state, restart_bundle

    rng = np.random.default_rng(77)
    m = _model(rng)
    e, x_all = _solve(m)
    x_pad = np.pad(x_all[:2], ((0, 0), (0, N_C % 2), (0, N_V % 2), (0, 0)))[:, None]
    x_dev = jax.device_put(jnp.asarray(x_pad), NamedSharding(cpu_mesh_2x2, P(None, None, "x", "y", None)))
    data = _data(m, cpu_mesh_2x2)
    out = bse_gradient.exciton_gradient(data, cpu_mesh_2x2, x_dev, e[:2], (1.0,))

    n_win = N_V + N_C + 2
    u = np.broadcast_to(np.eye(n_win, dtype=np.complex128), (N_K, n_win, n_win)).copy()
    e_rot = np.linspace(-1.0, 1.0, n_win)[None, :].repeat(N_K, axis=0)
    rot_path = str(tmp_path / "qp_rot.h5")
    with h5py.File(rot_path, "w") as f:
        f["qp_rotations/U_mnk"] = u
        f["qp_rotations/E_qp_nk_rydberg"] = e_rot

    payload_calls = []
    real_payload = commit_state.rank0_read_payload

    def _spy_payload(p, *, stage, read, mesh=None):
        payload_calls.append((str(p), stage, mesh))
        return real_payload(p, stage=stage, read=read, mesh=mesh)

    monkeypatch.setattr(commit_state, "rank0_read_payload", _spy_payload)
    monkeypatch.setattr(
        restart_bundle, "read_qp_rotations_artifact",
        lambda _p: {"U_mnk": u, "E_qp_nk_rydberg": e_rot, "band_range": np.array([1, 1 + n_win])},
    )

    # Valid window: first = n_occ - N_V = 4 - 2 = 2 inside [1, 1 + n_win)
    data_rot = data | {"qp_rotation": {"path": rot_path, "band_range": np.array([1, 1 + n_win])}}
    out_path = str(tmp_path / "grad_rot.h5")
    bse_gradient.write_exciton_gradient(out_path, out, data_rot, cpu_mesh_2x2, n_occ=4)
    assert len(payload_calls) == 1
    assert payload_calls[0] == (rot_path, "bse.exciton_gradient.qp_rotations", cpu_mesh_2x2)

    # Out-of-bounds lower edge (first < lo -> negative rel_first) MUST refuse!
    data_bad_lo = data | {"qp_rotation": {"path": rot_path, "band_range": np.array([3, 3 + n_win])}}
    with pytest.raises(ValueError, match="GATE exciton_gradient_qp_rotation"):
        bse_gradient.write_exciton_gradient(str(tmp_path / "bad_lo.h5"), out, data_bad_lo, cpu_mesh_2x2, n_occ=4)

    # Out-of-bounds upper edge (first + dm.shape[1] > lo + u.shape[2]) MUST refuse!
    u_short = u[:, :N_V + N_C - 1, :N_V + N_C - 1]
    e_short = e_rot[:, :N_V + N_C - 1]
    monkeypatch.setattr(
        restart_bundle, "read_qp_rotations_artifact",
        lambda _p: {"U_mnk": u_short, "E_qp_nk_rydberg": e_short, "band_range": np.array([2, 2 + N_V + N_C - 1])},
    )
    data_bad_hi = data | {"qp_rotation": {"path": rot_path, "band_range": np.array([2, 2 + N_V + N_C - 1])}}
    with pytest.raises(ValueError, match="GATE exciton_gradient_qp_rotation"):
        bse_gradient.write_exciton_gradient(str(tmp_path / "bad_hi.h5"), out, data_bad_hi, cpu_mesh_2x2, n_occ=4)


def test_8abd_p2_3_qp_apart_overwrites_existing_between(tmp_path, monkeypatch):
    """8ABD P2-3: qp_apart.write cleanly overwrites an existing qp_rotations/between dataset."""
    from bse import qp_apart
    from file_io import restart_bundle

    n_k, n_b = 2, 4
    rng = np.random.default_rng(123)
    h = rng.normal(size=(n_k, n_b, n_b)) + 1j * rng.normal(size=(n_k, n_b, n_b))
    h = 0.5 * (h + np.conj(np.swapaxes(h, 1, 2)))
    evals, evecs = np.linalg.eigh(h)

    src = str(tmp_path / "sigma_src.h5")
    out1 = str(tmp_path / "sigma_apart1.h5")
    out2 = str(tmp_path / "sigma_apart2.h5")
    with h5py.File(src, "w") as f:
        g = f.create_group(qp_apart.GROUP)
        g["U_mnk"] = evecs
        g["E_qp_nk_rydberg"] = evals
        g["E_qp_nk_hartree"] = 0.5 * evals
        g["between"] = np.ones_like(evecs)

    def _fake_read(path):
        with h5py.File(path, "r") as f:
            g = f[qp_apart.GROUP]
            return {
                "U_mnk": np.asarray(g["U_mnk"][()]),
                "E_qp_nk_rydberg": np.asarray(g["E_qp_nk_rydberg"][()]),
                "band_range": np.array([1, 1 + n_b], dtype=np.int64),
            }

    monkeypatch.setattr(restart_bundle, "read_qp_rotations_artifact", _fake_read)
    qp_apart.write(src, out1, occupied=3)
    # Re-running on out1 (which already has qp_rotations/between) must succeed cleanly!
    qp_apart.write(out1, out2, occupied=3)
    with h5py.File(out2, "r") as f:
        assert "between" in f[qp_apart.GROUP]
        assert f[qp_apart.GROUP]["between"].shape == (n_k, n_b, n_b)


def test_read_exciton_gradient_slab_io_chunked_and_gate(cpu_mesh_2x2, tmp_path, monkeypatch):
    """M4 Task 1: amplitudes bypass rank0_read_payload and read via chunked SlabIO; gate holds on mesh."""
    from file_io import commit_state
    from file_io.slab_io import SlabIO

    rng = np.random.default_rng(2027)
    data, out = _slopes(_model(rng), cpu_mesh_2x2, (0.3, 0.5, 0.7, 0.9, 1.1))
    path = str(tmp_path / bse_gradient.FILE)
    bse_gradient.write_exciton_gradient(path, out, data, cpu_mesh_2x2, n_occ=4)
    order = np.random.default_rng(2028).permutation(N_K)
    k_shuf = CELLS[order] / np.asarray(KGRID) + np.array([1.0, -1.0, 2.0])
    ref = bse_gradient.read_exciton_gradient(path, k_crys=k_shuf, mesh=None)

    meta_payloads = []
    real_payload = commit_state.rank0_read_payload

    def _spy_payload(p, *, stage, read, mesh=None):
        res = real_payload(p, stage=stage, read=read, mesh=mesh)
        meta_payloads.append(res)
        return res

    slab_calls = []
    real_read_slab = SlabIO.read_slab

    def _spy_read_slab(self, name, **kw):
        slab_calls.append((name, kw.get("shape"), kw.get("offset"), kw.get("valid_shape"), kw.get("as_numpy")))
        return real_read_slab(self, name, **kw)

    monkeypatch.setattr(commit_state, "rank0_read_payload", _spy_payload)
    monkeypatch.setattr(SlabIO, "read_slab", _spy_read_slab)

    # 1. Default single-chunk SlabIO read: amplitudes NOT in rank0_read_payload!
    got1 = bse_gradient.read_exciton_gradient(path, k_crys=k_shuf, mesh=cpu_mesh_2x2)
    assert len(meta_payloads) == 1
    _nums, meta_by_k, amp_shape, amps_direct = meta_payloads[0]
    assert "amplitudes" not in meta_by_k and amps_direct is None
    assert amp_shape == (5, N_C, N_V, N_K)
    assert slab_calls == [("amplitudes", (5, N_C, N_V, N_K), (0, 0, 0, 0), (5, N_C, N_V, N_K), True)]
    np.testing.assert_array_equal(got1.amplitudes, ref.amplitudes)
    assert got1.amplitudes.flags["C_CONTIGUOUS"]

    # 2. Forced chunked SlabIO path (2 excitons/slab -> 3 slabs: 2 + 2 + 1)
    slab_calls.clear()
    monkeypatch.setattr(bse_gradient, "_AMPLITUDES_SLAB_BYTES", 2 * 16 * N_C * N_V * N_K)
    got2 = bse_gradient.read_exciton_gradient(path, k_crys=k_shuf, mesh=cpu_mesh_2x2)
    assert [c[1][0] for c in slab_calls] == [2, 2, 1]
    assert [c[2][0] for c in slab_calls] == [0, 2, 4]
    np.testing.assert_array_equal(got2.amplitudes, ref.amplitudes)

    # 3. Invalid k_crys fails fast with GATE exciton_gradient_kpts BEFORE any SlabIO.read_slab call
    slab_calls.clear()
    with pytest.raises(ValueError, match="GATE exciton_gradient_kpts"):
        bse_gradient.read_exciton_gradient(path, k_crys=k_shuf + 0.123, mesh=cpu_mesh_2x2)
    assert slab_calls == []

    # 4. GATE exciton_gradient_amplitudes raises identically on cpu_mesh_2x2 and mesh=None
    old_path = str(tmp_path / "no_amps.h5")
    with h5py.File(old_path, "w") as f:
        f["pair_distribution"] = np.zeros((N_K, N_MU, N_MU))
    for m_arg in (None, cpu_mesh_2x2):
        with pytest.raises(ValueError, match="GATE exciton_gradient_amplitudes"):
            bse_gradient.read_exciton_gradient(old_path, k_crys=k_shuf, mesh=m_arg)
