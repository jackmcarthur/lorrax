"""Unit tests for Wave 4C: separable Convolution.phase, BSE SlabIO psi_slope,
analytical _direct_program backward, triplet exchange skip, shifted k-grid gate,
forces spin/magnetic-SOC gates, match_kpoints_periodic, broadcast_from_process
complex128, rank0_compute_broadcast, and wave_rows/band_tail_crystal helpers.
"""
from __future__ import annotations

from math import prod, sqrt
from types import SimpleNamespace as NS

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax, shard_map
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from tests.conftest import host_ffi_available as _host_ffi_available  # noqa: E402

from bse import bse_gradient  # noqa: E402
from common import collectives as coll  # noqa: E402
from common.kpoint_utils import match_kpoints_periodic  # noqa: E402
from gw import band_tail_crystal as btc, band_tail_orbitals as bto, wave_rows  # noqa: E402
from gw.forces import kernel as forces_kernel, planewaves as pw, preparation, quadrature  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _cpu_xla_reference_when_host_ffi_absent():
    if jax.default_backend() == "cpu" and not _host_ffi_available():
        from ffi.fft import xla_reference
        with xla_reference():
            yield
    else:
        yield


def _random(rng, *shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def _rows(a, mesh):
    return jax.device_put(jnp.asarray(a), NamedSharding(mesh, pw.ROWS))


# ---------------------------------------------------------------------------
# 1. Separable 1D Convolution.phase (non-Gamma OOM fix)
# ---------------------------------------------------------------------------

def _dense_convolution_reference(spheres, q_crys, q_g, q_live, grid, fields, inner, outer, table):
    """Exact explicit dense np.meshgrid Bloch-phase convolution reference."""
    nx, ny, nz = grid
    n_k = int(np.prod(spheres.kgrid))
    r = np.stack(np.meshgrid(np.arange(nx) / nx, np.arange(ny) / ny, np.arange(nz) / nz, indexing="ij"), -1)
    r_flat = r.reshape(-1, 3)

    def _to_supercell(coeffs_list, k_arr, g_arr, live_arr, place):
        out = []
        phase = np.exp(2j * np.pi * (k_arr @ r_flat.T))             # (n_k_in, n_r)
        for arr in coeffs_list:
            n_k_in = arr.shape[0]
            n_g = g_arr.shape[1]
            c = arr.reshape(n_k_in, -1, n_g)
            n_fn = c.shape[1]
            box = np.zeros((n_k_in, n_fn, nx, ny, nz), dtype=np.complex128)
            for ik in range(n_k_in):
                on = np.flatnonzero(live_arr[ik])
                gx, gy, gz = (g_arr[ik, on, ax] % grid[ax] for ax in range(3))
                box[ik, :, gx, gy, gz] = c[ik, :, on]
            u = np.fft.ifftn(box, axes=(-3, -2, -1), norm="forward").reshape(n_k_in, n_fn, -1)
            u = u * phase[:, None, :]
            whole = np.zeros((n_k, n_fn, nx * ny * nz), dtype=np.complex128)
            whole[place] = u
            out.append(np.fft.ifftn(whole.reshape(*spheres.kgrid, n_fn, -1),
                                    axes=(0, 1, 2), norm="forward").reshape(n_k, n_fn, -1))
        return out

    def _from_supercell(psi, k_arr, g_arr, live_arr, place, n_b, spins=1):
        u_all = np.fft.fftn(psi.reshape(*spheres.kgrid, psi.shape[1], -1),
                            axes=(0, 1, 2), norm="forward").reshape(n_k, psi.shape[1], -1)
        u = u_all[place]
        phase = np.exp(2j * np.pi * (k_arr @ r_flat.T))
        u = u * np.conj(phase)[:, None, :]
        gbox = np.fft.fftn(u.reshape(len(place), psi.shape[1], nx, ny, nz),
                           axes=(-3, -2, -1), norm="forward")
        n_g = g_arr.shape[1]
        out = np.zeros((len(place), psi.shape[1], n_g), dtype=np.complex128)
        for ik in range(len(place)):
            on = np.flatnonzero(live_arr[ik])
            gx, gy, gz = (g_arr[ik, on, ax] % grid[ax] for ax in range(3))
            out[ik, :, on] = gbox[ik, :, gx, gy, gz]
        return out.reshape(len(place), n_b * spins, -1)

    q_place = pw.grid_place(q_crys, spheres.kgrid)
    a_list = _to_supercell(fields, q_crys, q_g, q_live, q_place)
    v_list = _to_supercell(inner, spheres.k_crys, spheres.g, spheres.live, spheres.place)
    g_list = _to_supercell(outer, spheres.k_crys, spheres.g, spheres.live, spheres.place)
    n_b = fields[0].shape[1]
    pairs = spheres.spins ** 2
    t_out, y_out = [], []
    for j in range(len(outer)):
        acc = sum(
            w * (v_list[i].reshape(n_k, n_b, pairs, -1) * a_list[c][:, :, None, :]).reshape(n_k, n_b * pairs, -1)
            for c, i, to, w in table if to == j
        )
        t_out.append(_from_supercell(acc, spheres.k_crys, spheres.g, spheres.live, spheres.place, n_b, spheres.spins))
    for i in range(len(inner)):
        acc = sum(
            w * (g_list[j].reshape(n_k, n_b, pairs, -1) * np.conj(a_list[c])[:, :, None, :]).reshape(n_k, n_b * pairs, -1)
            for c, to, j, w in table if to == i
        )
        y_out.append(_from_supercell(acc, spheres.k_crys, spheres.g, spheres.live, spheres.place, n_b, spheres.spins))
    return t_out, y_out


@pytest.mark.parametrize("kgrid, spins", [((3, 2, 2), 1), ((2, 2, 1), 2)])
def test_convolution_separable_1d_phase_matches_dense_meshgrid(cpu_mesh_2x2, kgrid, spins):
    """Non-Gamma multi-k Convolution stores 1D (px, py, pz) and matches dense meshgrid < 1e-14."""
    rng, mesh = np.random.default_rng(701 + spins), cpu_mesh_2x2
    n_k = int(np.prod(kgrid))
    cells = np.stack(np.unravel_index(np.arange(n_k), kgrid), axis=1)
    k_crys = cells / np.asarray(kgrid, dtype=np.float64)
    # Scramble k order and pick subset of q points
    k_perm = rng.permutation(n_k)
    k_crys = k_crys[k_perm]
    q_crys = k_crys[:max(2, n_k // 2)]
    g_base = np.array([[i, j, l] for i in (-1, 0, 1) for j in (-1, 0, 1) for l in (-1, 0, 1)], dtype=np.int32)
    n_g = len(g_base)
    g = np.broadcast_to(g_base[None], (n_k, n_g, 3)).copy()
    live = np.ones((n_k, n_g), dtype=bool)
    live[:, -2:] = False                                            # test padded G slots too
    q_g = g[:len(q_crys)].copy()
    q_live = live[:len(q_crys)].copy()

    spheres = pw.Spheres((8, 8, 8), kgrid, k_crys, pw.grid_place(k_crys, kgrid), g, live, None, spins)
    conv = pw.Convolution(spheres, q_crys, q_g, q_live, mesh)

    # Separable 1D phase tuple (px, py, pz), never dense (n_k, nx*ny*nz)
    orb_phase = conv.spheres[1]
    assert isinstance(orb_phase, tuple) and len(orb_phase) == 3
    for ax, p_ax in enumerate(orb_phase):
        assert p_ax.shape == (n_k, conv.grid[ax])
        assert p_ax.dtype == jnp.complex128
    # Phase storage is strictly O(n_k * (nx+ny+nz)), much smaller than dense O(n_k * nx*ny*nz)
    sep_elems = sum(int(p_ax.size) for p_ax in orb_phase)
    dense_elems = n_k * int(np.prod(conv.grid))
    assert sep_elems < dense_elems // 5

    n_b = 4                                                         # divisible by mesh.size=4
    f_arr = _random(rng, len(q_crys), n_b, n_g) * q_live[:, None, :]
    v_arr = _random(rng, n_k, n_b * spins, spins * n_g)
    g_arr = _random(rng, n_k, n_b * spins, spins * n_g)
    table = ((0, 0, 0, 1.25),)

    t_got, y_got = conv([_rows(f_arr, mesh)], [_rows(v_arr, mesh)], [_rows(g_arr, mesh)], table)
    t_ref, y_ref = _dense_convolution_reference(
        spheres, q_crys, q_g, q_live, conv.grid, [f_arr], [v_arr], [g_arr], table,
    )
    np.testing.assert_allclose(np.asarray(t_got[0]), t_ref[0], atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(y_got[0]), y_ref[0], atol=1e-13, rtol=1e-13)

    # Gamma-only Convolution keeps phase = None
    k0 = np.zeros((1, 3), dtype=np.float64)
    sp0 = pw.Spheres((8, 8, 8), (1, 1, 1), k0, np.zeros(1, dtype=int), g[:1], live[:1], None, 1)
    conv0 = pw.Convolution(sp0, k0, g[:1], live[:1], mesh)
    assert conv0.spheres[1] is None and conv0.waves[1] is None


# ---------------------------------------------------------------------------
# 2. Analytical _direct_program backward vs jax.value_and_grad parity
# ---------------------------------------------------------------------------

def _direct_program_ad_ref(mesh, kgrid: tuple, rows: int):
    """Reference implementation using jax.value_and_grad + custom_derivatives.linear_call."""
    from ffi.fft import make_local_kfft_klead
    from lxkit import ordered_psum
    nk = prod(kgrid)
    transform = make_local_kfft_klead(mesh, kgrid, kind="ifftn", norm="ortho")

    def to_cells(t):
        return jax.custom_derivatives.linear_call(lambda _, x: transform(x), lambda _, x: transform(x), (), t)

    def energy(psi_c, psi_v, w, x, p):
        t = jnp.einsum("kcsm,cvk->kvsm", psi_c, x)
        t = to_cells(jnp.einsum("kvsm,kvtn->ksmtn", t, jnp.conj(psi_v)))
        return -p / sqrt(nk) * jnp.sum(w[:, None, :, None] * (t.real**2 + t.imag**2))

    def local(p, x, psi_c, psi_v, w_r, total_w):
        x = bse_gradient._all(bse_gradient._all(x, "x", 0), "y", 1)
        n, n_nu = w_r.shape[:2]

        def tile(total, start):
            first = jnp.minimum(start, n - rows)
            new = first + jnp.arange(rows) >= start
            c = lax.dynamic_slice_in_dim(psi_c, first, rows, axis=3) * new
            w = lax.dynamic_slice_in_dim(w_r, first, rows, axis=0).reshape(rows, n_nu, nk)
            e, (g_c, g_v, g_w) = jax.value_and_grad(energy, argnums=(0, 1, 2))(
                c, psi_v, jnp.moveaxis(w, -1, 0).real, x, p)

            def add(a, b, axis):
                old = lax.dynamic_slice_in_dim(a, first, rows, axis=axis)
                return lax.dynamic_update_slice_in_dim(a, old + b, first, axis=axis)
            return (total[0] + e, add(total[1], g_c * new, 3), total[2] + g_v, add(total[3], g_w, 1)), None
        start = jnp.zeros((), dtype=jnp.float64), jnp.zeros_like(psi_c), jnp.zeros_like(psi_v), total_w
        (e, g_c, g_v, g_w), _ = lax.scan(tile, start, jnp.arange(0, n, rows), unroll=1)
        return ordered_psum(e, ("x", "y")), ordered_psum(g_c, "y"), ordered_psum(g_v, "x"), g_w
    return jax.jit(
        shard_map(
            local, mesh=mesh,
            in_specs=(P(), bse_gradient._X, bse_gradient._AT_X, bse_gradient._AT_Y,
                      P("x", "y", None, None, None), bse_gradient._PAIRS),
            out_specs=(P(), bse_gradient._AT_X, bse_gradient._AT_Y, bse_gradient._PAIRS),
            check_vma=False,
        )
    )


@pytest.mark.parametrize("n_s, kgrid, tile_rows", [
    (1, (3, 1, 2), 2),
    (2, (3, 1, 2), 2),
    (2, (2, 2, 1), 3),
])
def test_direct_program_analytical_backward_matches_ad(cpu_mesh_2x2, n_s, kgrid, tile_rows):
    """Analytical backward in _direct_program matches jax.value_and_grad < 1e-13 for scalar & spinor multi-k."""
    rng, mesh = np.random.default_rng(710 + n_s * 10 + tile_rows), cpu_mesh_2x2
    nk, n_c, n_v, n_mu = prod(kgrid), 4, 2, 6                        # 3 mu per rank; tile_rows=2 tests non-divisible tail
    p = jnp.float64(0.73)
    x = jax.device_put(jnp.asarray(_random(rng, n_c, n_v, nk)), NamedSharding(mesh, bse_gradient._X))
    psi_c = jax.device_put(jnp.asarray(_random(rng, nk, n_c, n_s, n_mu)), NamedSharding(mesh, bse_gradient._AT_X))
    psi_v = jax.device_put(jnp.asarray(_random(rng, nk, n_v, n_s, n_mu)), NamedSharding(mesh, bse_gradient._AT_Y))
    w_r = jax.device_put(
        jnp.asarray(rng.normal(size=(n_mu, n_mu, *kgrid)) + 0.0j),
        NamedSharding(mesh, P("x", "y", None, None, None)),
    )
    init_pairs = rng.normal(size=(nk, n_mu, n_mu))
    pairs_a = jax.device_put(jnp.asarray(init_pairs), NamedSharding(mesh, bse_gradient._PAIRS))
    pairs_b = jax.device_put(jnp.asarray(init_pairs), NamedSharding(mesh, bse_gradient._PAIRS))

    e_a, gc_a, gv_a, gw_a = bse_gradient._direct_program(mesh, kgrid, tile_rows)(p, x, psi_c, psi_v, w_r, pairs_a)
    e_r, gc_r, gv_r, gw_r = _direct_program_ad_ref(mesh, kgrid, tile_rows)(p, x, psi_c, psi_v, w_r, pairs_b)

    assert float(e_a) == pytest.approx(float(e_r), rel=1e-14, abs=1e-14)
    np.testing.assert_allclose(np.asarray(gc_a), np.asarray(gc_r), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(gv_a), np.asarray(gv_r), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(gw_a), np.asarray(gw_r), rtol=1e-13, atol=1e-13)


# ---------------------------------------------------------------------------
# 3. Triplet exchange skip, shifted k-grid gate, & distributed SlabIO psi_slope
# ---------------------------------------------------------------------------

def _toy_bse_system(rng, mesh, *, kgrid=(3, 1, 2), n_c=3, n_v=2, n_mu=5, n_s=1, exchange_factor=2.0, channel="singlet"):
    nk = prod(kgrid)
    cells = np.stack(np.unravel_index(np.arange(nk), kgrid), axis=1)
    phase = np.exp(2j * np.pi * (cells / np.asarray(kgrid)) @ cells.T)
    minus = np.ravel_multi_index(tuple((-cells % np.asarray(kgrid)).T), kgrid)
    w = _random(rng, nk, n_mu, n_mu)
    w = w + np.conj(np.swapaxes(w, 1, 2))
    w = w + np.conj(w[minus])
    v = _random(rng, n_mu, n_mu)
    v = v + np.conj(v.T)
    m = dict(
        eps_c=rng.uniform(1.0, 2.0, (nk, n_c)),
        eps_v=rng.uniform(-2.0, -1.0, (nk, n_v)),
        psi_c=_random(rng, nk, n_c, n_s, n_mu),
        psi_v=_random(rng, nk, n_v, n_s, n_mu),
        v=v,
        w=w,
    )
    # Solve dense BSE TDA Hamiltonian
    pair_x = np.einsum("kcsm,kvsm->cvkm", m["psi_c"], m["psi_v"].conj())
    n = n_c * n_v * nk
    h = exchange_factor / nk * np.einsum("cvkm,mn,dujn->cvkduj", pair_x.conj(), v, pair_x, optimize=True)
    k_i, j_i = np.indices((nk, nk))
    w_kj = w[np.ravel_multi_index(tuple(np.moveaxis((cells[k_i] - cells[j_i]) % np.asarray(kgrid), -1, 0)), kgrid)]
    h -= np.einsum(
        "kcsm,kvtn,kjmn,jdsm,jutn->cvkduj",
        m["psi_c"].conj(), m["psi_v"], w_kj, m["psi_c"], m["psi_v"].conj(),
        optimize=True,
    ) / nk
    h = h.reshape(n, n) + np.diag((m["eps_c"].T[:, None] - m["eps_v"].T[None]).reshape(n))
    evals, evecs = np.linalg.eigh(h)
    evecs = evecs.T.reshape(n, n_c, n_v, nk)

    def put(x, *spec):
        return jax.device_put(jnp.asarray(x), NamedSharding(mesh, P(*spec)))

    def pad(x, *axes, value=0.0):
        return np.pad(x, [(0, x.shape[a] % 2 if a in axes else 0) for a in range(x.ndim)], constant_values=value)

    c_pad, v_pad = pad(m["psi_c"], 1, 3), pad(m["psi_v"], 1, 3)
    w_r = pad(np.einsum("qr,qmn->mnr", phase, w) / np.sqrt(nk), 0, 1).reshape(n_mu + n_mu % 2, n_mu + n_mu % 2, *kgrid)
    data = dict(
        psi_c_X=put(c_pad, None, None, None, "x"),
        psi_c_Y_cX=put(c_pad, None, "x", None, "y"),
        psi_v_Y=put(v_pad, None, None, None, "y"),
        psi_v_X_vY=put(v_pad, None, "y", None, "x"),
        V_q0=put(pad(v, 0, 1), "x", "y"),
        W_R=put(w_r, "x", "y", None, None, None),
        eps_c=put(pad(m["eps_c"], 1, value=2.0e3)),
        eps_v=put(pad(m["eps_v"], 1, value=-2.0e3)),
        n_cond=n_c, n_val=n_v, n_rmu=n_mu,
        nkx=kgrid[0], nky=kgrid[1], nkz=kgrid[2],
        exchange_channel=channel, densified=False, qp_rotation=None,
        k_shift=(0.0, 0.0, 0.0), q0_head="diagonal", q0_head_ry=0.0,
    )
    x_pad = np.pad(evecs[:2], ((0, 0), (0, n_c % 2), (0, n_v % 2), (0, 0)))[:, None]
    x_dev = jax.device_put(jnp.asarray(x_pad), NamedSharding(mesh, P(None, None, "x", "y", None)))
    return m, data, x_dev, evals[:2], cells


def test_triplet_exchange_skip_and_shifted_kgrid_gate(cpu_mesh_2x2, monkeypatch):
    """Triplet BSE skips _exchange_program completely; non-zero k_shift/kshift fires GATE exciton_gradient."""
    mesh = cpu_mesh_2x2
    _, data, x_dev, evals, _ = _toy_bse_system(
        np.random.default_rng(720), mesh, exchange_factor=0.0, channel="triplet",
    )

    def _forbid_exchange(*_a, **_kw):
        raise AssertionError("_exchange_program must not be called for triplet BSE (spin == 0)")

    monkeypatch.setattr(bse_gradient, "_exchange_program", _forbid_exchange)
    out = bse_gradient.exciton_gradient(data, mesh, x_dev, evals, (1.0,))
    assert out["exchange"] == 0.0
    assert out["omega"] == pytest.approx(out["bands"] + out["direct"], abs=1e-10)
    assert out["psi_c"].sharding == NamedSharding(mesh, bse_gradient._AT_X)
    assert out["psi_v"].sharding == NamedSharding(mesh, bse_gradient._AT_Y)

    # Shifted k-grid refusal (both k_shift and kshift keys)
    for bad_key in ("k_shift", "kshift"):
        bad_data = {k: v for k, v in data.items() if k not in ("k_shift", "kshift")}
        bad_data[bad_key] = (0.5, 0.0, 0.0)
        with pytest.raises(ValueError, match="GATE exciton_gradient: got: exciton_weights with shifted k-grid"):
            bse_gradient.exciton_gradient(bad_data, mesh, x_dev, evals, (1.0,))
    # Non-diagonal q0_head refusal
    with pytest.raises(ValueError, match="GATE exciton_gradient_q0_head"):
        bse_gradient.exciton_gradient(data | {"q0_head": "rank1"}, mesh, x_dev, evals, (1.0,))


@pytest.mark.parametrize("n_s, use_gauge", [(1, False), (1, True), (2, False)])
def test_psi_slope_slab_io_and_legacy_fallback(cpu_mesh_2x2, tmp_path, monkeypatch, n_s, use_gauge):
    """psi_slope writes/reads via SlabIO (0 host gather in exciton_gradient, 0 KV broadcast, legacy fallback)."""
    mesh = cpu_mesh_2x2
    kgrid = (1, 1, 1) if use_gauge else (3, 1, 2)
    n_c, n_v, n_mu = 3, 2, 5                                        # n_mu=5 not divisible by mesh.size=4!
    nk = prod(kgrid)
    rng = np.random.default_rng(730 + n_s * 10 + int(use_gauge))
    _, data, x_dev, evals, cells = _toy_bse_system(
        rng, mesh, kgrid=kgrid, n_c=n_c, n_v=n_v, n_mu=n_mu, n_s=n_s,
        exchange_factor=(1.0 if n_s == 2 else 2.0), channel="singlet",
    )

    # 1. Verify exciton_gradient NEVER gathers psi_c or psi_v to host
    gathered_ndims: list[int] = []
    orig_gather = coll.gather_to_host

    def _spy_gather(a, *args, **kwargs):
        gathered_ndims.append(int(np.ndim(a)))
        return orig_gather(a, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(coll, "gather_to_host", _spy_gather)
        out = bse_gradient.exciton_gradient(data, mesh, x_dev, evals, (0.6, 0.4))
    assert 4 not in gathered_ndims, f"4D psi_slope must stay distributed, gathered ndims={gathered_ndims}"

    # 2. Write via SlabIO and inspect on-disk HDF5 structure
    path = str(tmp_path / bse_gradient.FILE)
    bse_gradient.write_exciton_gradient(path, out, data, mesh, n_occ=4)
    expected_slope_4d = np.concatenate([np.asarray(out["psi_v"]), np.asarray(out["psi_c"])], axis=1)[..., :n_mu]
    with h5py.File(path, "r") as f:
        assert "psi_slope" in f
        assert f["psi_slope"].attrs.get("storage") == "slab"
        np.testing.assert_allclose(f["psi_slope"][()], expected_slope_4d, atol=1e-15)

    # 3. Verify read_kernel + Kernel.opened reads via SlabIO directly into ROWS with 0 KV payload for psi_slope
    import file_io.commit_state as cs
    seen_payload_slopes = []
    orig_r0_read = cs.rank0_read_payload

    def _spy_r0_read(p, *, stage, read, mesh=None):
        res = orig_r0_read(p, stage=stage, read=read, mesh=mesh)
        if stage == "bse.exciton_gradient.read" and res is not None:
            seen_payload_slopes.append(res[6])                      # slope_h slot in _read()
        return res

    order = rng.permutation(nk)
    k_crys = cells[order] / np.asarray(kgrid) + np.array([1.0, -1.0, 0.0])

    with monkeypatch.context() as mp:
        mp.setattr(cs, "rank0_read_payload", _spy_r0_read)
        kern = forces_kernel.read_kernel(path, k_crys, mesh)
    assert seen_payload_slopes == [None], "psi_slope dataset must NEVER travel through rank0_read_payload"
    assert kern._slope is None

    # Reference Kernel with explicit host slope
    expected_flat = np.swapaxes(expected_slope_4d[order], 2, 3).reshape(nk, n_v + n_c, n_mu * n_s)
    np.testing.assert_allclose(kern.slope, expected_flat, atol=1e-15)
    kern_ref = forces_kernel.Kernel(
        kern.path, kern.first, kern.omega, kern.bands, kern.exchange, kern.direct,
        kern.kgrid, kern.density_matrix, expected_flat, kern.virial,
    )

    if use_gauge:
        # Unitary block rotation across [2, 7) (n_v+n_c = 5)
        u_rand = _random(rng, 5, 5)
        q_mat, _ = np.linalg.qr(u_rand)
        gauge = pw.RealGammaGauge(count=9, blocks=((0, 2, np.eye(2, dtype=np.complex128)), (2, 7, q_mat)))
        kern = kern.rotated(gauge)
        kern_ref = kern_ref.rotated(gauge)
        assert kern._slope is None                                  # still deferred on disk!

    # Build Spheres + Orbitals with before = kern.first - orbitals.first = 1 > 0
    grid = (6, 6, 6)
    g_base = np.array([[i, j, 0] for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=np.int32)
    g_all = np.broadcast_to(g_base[None], (nk, len(g_base), 3)).copy()
    live = np.ones((nk, len(g_base)), dtype=bool)
    spheres = pw.Spheres(grid, kgrid, k_crys, pw.grid_place(k_crys, kgrid), g_all, live, None, n_s)
    pts_idx = np.array([[0, 0, 0], [1, 2, 0], [2, 1, 3], [4, 0, 2], [5, 5, 1]], dtype=np.int32)
    basis = NS(canonical_indices=pts_idx, lattice=grid)
    nb_pad = 8                                                      # first=1, kern=[2, 7) -> before=1, after=2
    orbitals = NS(first=1, rows=jnp.zeros((nk, nb_pad, n_s * len(g_base)), dtype=jnp.complex128))

    opened_slab = kern.opened(orbitals, spheres, basis, mesh)
    opened_ref = kern_ref.opened(orbitals, spheres, basis, mesh)
    assert opened_slab.sharding == NamedSharding(mesh, pw.ROWS)
    np.testing.assert_allclose(np.asarray(opened_slab), np.asarray(opened_ref), atol=1e-13, rtol=1e-13)

    # 4. Legacy format A: plain HDF5 dataset without attrs["storage"] (old io.write_attr format)
    legacy_ds_path = str(tmp_path / "legacy_ds.h5")
    with h5py.File(path, "r") as src, h5py.File(legacy_ds_path, "w") as dst:
        for k_nm in src:
            src.copy(k_nm, dst)
        if "storage" in dst["psi_slope"].attrs:
            del dst["psi_slope"].attrs["storage"]
    kern_leg_ds = forces_kernel.read_kernel(legacy_ds_path, k_crys, mesh)
    if use_gauge:
        kern_leg_ds = kern_leg_ds.rotated(gauge)
    np.testing.assert_allclose(
        np.asarray(kern_leg_ds.opened(orbitals, spheres, basis, mesh)),
        np.asarray(opened_ref),
        atol=1e-13, rtol=1e-13,
    )

    # 5. Legacy format B: psi_slope stored strictly in HDF5 attrs (no dataset)
    legacy_attr_path = str(tmp_path / "legacy_attr.h5")
    with h5py.File(path, "r") as src, h5py.File(legacy_attr_path, "w") as dst:
        for k_nm in src:
            if k_nm != "psi_slope":
                src.copy(k_nm, dst)
        dst.attrs["psi_slope"] = expected_slope_4d
    eg_attr = bse_gradient.read_exciton_gradient(legacy_attr_path, k_crys=k_crys, mesh=mesh)
    assert eg_attr is not None and eg_attr.psi_slope_is_dataset is False
    np.testing.assert_allclose(eg_attr.psi_slope, expected_slope_4d[order], atol=1e-15)
    kern_leg_attr = forces_kernel.read_kernel(legacy_attr_path, k_crys, mesh)
    assert kern_leg_attr._slope is not None
    if use_gauge:
        kern_leg_attr = kern_leg_attr.rotated(gauge)
    np.testing.assert_allclose(
        np.asarray(kern_leg_attr.opened(orbitals, spheres, basis, mesh)),
        np.asarray(opened_ref),
        atol=1e-13, rtol=1e-13,
    )


# ---------------------------------------------------------------------------
# 4. Preparation gates, dead-code removal, wave_rows, kpoint_utils, collectives
# ---------------------------------------------------------------------------

def test_preparation_spin_and_magnetic_soc_gates(cpu_mesh_2x2):
    """Preparation.__init__ refuses nspin != 1 (GATE forces_spin) and magnetic SOC (GATE forces_magnetic_soc)."""
    mesh = cpu_mesh_2x2
    v_q = jax.device_put(jnp.eye(4, dtype=jnp.complex128)[None], NamedSharding(mesh, pw.FACE))
    sym = NS(q_irr_full_idx=np.array([0]), nk_tot=1, trs_allowed=True)
    meta = NS(nkx=1, nky=1, nkz=1, nspinor_wfnfile=1, mu_basis=NS(n_packed=4))

    with pytest.raises(ValueError, match="GATE forces_spin"):
        preparation.Preparation(
            None, NS(nspin=2, nspinor=1, trs_holds=True), meta, NS(),
            sym=sym, V_q=v_q, zeta_source=None, mesh_xy=mesh,
        )

    with pytest.raises(ValueError, match="GATE forces_magnetic_soc"):
        preparation.Preparation(
            None, NS(nspin=1, nspinor=2, trs_holds=False), NS(nkx=1, nky=1, nkz=1, nspinor_wfnfile=2, mu_basis=NS(n_packed=4)),
            NS(), sym=NS(q_irr_full_idx=np.array([0]), nk_tot=1, trs_allowed=False),
            V_q=v_q, zeta_source=None, mesh_xy=mesh,
        )

    # Dead helpers and duplicate programs are gone
    for retired in ("whole_atoms", "_real_rows_program", "_spread_program", "_collect_program"):
        assert not hasattr(preparation, retired)
    assert not hasattr(pw, "_real_gauge_split_program")


def test_wave_rows_real_rows_sharded_and_pad_leading(cpu_mesh_2x2):
    """Canonical wave_rows.real_rows_sharded_program & pad_leading_to_mesh."""
    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(740)
    arr = _random(rng, 2, 8, 13)
    sh_in = _rows(arr, mesh)
    got = wave_rows.real_rows_sharded_program(mesh, pw.ROWS)(sh_in)
    assert got.sharding == NamedSharding(mesh, pw.ROWS)
    assert got.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(got), arr.real - arr.imag, atol=1e-15)

    # pad_leading_to_mesh (int and Mesh) + alias in band_tail_orbitals
    assert bto._pad_leading_np is wave_rows.pad_leading_to_mesh
    a = np.arange(15, dtype=np.int32).reshape(5, 3)
    p_int = wave_rows.pad_leading_to_mesh(a, 4, pad_val=-1)
    p_mesh = wave_rows.pad_leading_to_mesh(a, mesh, pad_val=-1)
    assert p_int.shape == (8, 3) and p_mesh.shape == (8, 3)
    np.testing.assert_array_equal(p_int[:5], a)
    np.testing.assert_array_equal(p_int[5:], -1)
    np.testing.assert_array_equal(p_int, p_mesh)
    assert hasattr(btc, "shard_atoms_and_sphere_kernels")


def test_match_kpoints_periodic():
    """L1 common.kpoint_utils.match_kpoints_periodic handles sign=-1/+1, wrapping, and bijection guards."""
    k = np.array([
        [0.0, 0.0, 0.0],
        [0.25, 0.5, 0.0],
        [0.5, 0.0, 0.0],
        [0.75, 0.5, 0.0],
    ], dtype=np.float64)
    perm = np.array([2, 0, 3, 1])
    k_shuf = k[perm] + np.array([1.0, -2.0, 3.0])

    # sign=-1 (k_dst == +k_src mod 1)
    idx, err = match_kpoints_periodic(k_shuf, k, sign=-1, tol=1e-6, require_bijection=True)
    np.testing.assert_array_equal(idx, perm)
    assert err < 1e-14

    # sign=+1 (k_dst == -k_src mod 1)
    opp, err_opp = match_kpoints_periodic(k, k, sign=+1, tol=1e-6, require_bijection=True)
    np.testing.assert_array_equal(opp, np.array([0, 3, 2, 1]))
    assert err_opp < 1e-14

    # Non-bijection subset match (require_bijection=False)
    sub_idx, sub_err = match_kpoints_periodic(k[[1, 3]], k, sign=-1, tol=1e-6, require_bijection=False)
    np.testing.assert_array_equal(sub_idx, np.array([1, 3]))
    assert sub_err < 1e-14

    # Refusals: tol exceeded and non-bijection
    with pytest.raises(ValueError, match="k-point match error"):
        match_kpoints_periodic(k + np.array([0.01, 0.0, 0.0]), k, sign=-1, tol=1e-6, require_bijection=True)
    with pytest.raises(ValueError, match="bijection"):
        match_kpoints_periodic(k[[0, 0, 1, 2]], k, sign=-1, tol=1e-6, require_bijection=True)
    with pytest.raises(ValueError, match="sign must be"):
        match_kpoints_periodic(k, k, sign=0)


@pytest.mark.parametrize("dtype", [np.complex128, np.complex64])
def test_broadcast_from_process_complex_and_rank0_compute_broadcast(monkeypatch, dtype):
    """broadcast_from_process handles complex128/complex64 natively across 0D/2D/empty; rank0_compute_broadcast works."""
    rng = np.random.default_rng(750)
    samples = [
        np.asarray(1.5 - 2.25j, dtype=dtype),
        (rng.normal(size=(3, 4)) + 1j * rng.normal(size=(3, 4))).astype(dtype),
        np.zeros((0, 3), dtype=dtype),
    ]

    # P == 1 short-circuit
    for arr in samples:
        out = coll.broadcast_from_process(arr)
        assert out.dtype == dtype and out.shape == arr.shape
        np.testing.assert_array_equal(out, arr)

    # Simulated multi-process path (local_device_count == 1 -> psum_replicate sees real (..., 2) view!)
    seen_dtypes = []

    def _fake_psum(local_np, _mesh):
        seen_dtypes.append(np.dtype(local_np.dtype))
        return np.asarray(local_np).copy()

    with monkeypatch.context() as mp:
        mp.setattr(coll, "process_rank_world", lambda: (0, 2))
        mp.setattr(jax, "local_device_count", lambda: 1)
        mp.setattr(coll, "_process_broadcast_mesh", lambda w: NS(devices=np.zeros(w)))
        mp.setattr(coll, "psum_replicate", _fake_psum)
        for arr in samples:
            out = coll.broadcast_from_process(arr, src_rank=0)
            assert out.dtype == dtype and out.shape == arr.shape
            np.testing.assert_array_equal(out, arr)
    expected_real = np.float64 if dtype == np.complex128 else np.float32
    assert all(dt == expected_real for dt in seen_dtypes)

    # rank0_compute_broadcast delegates error resolution via _resolve_rank0_read_error
    with monkeypatch.context() as mp:
        mp.setattr(coll, "process_rank_world", lambda: (0, 2))
        mp.setattr(coll, "broadcast_from_process", lambda x, *, src_rank=0, mesh=None: np.asarray(x))
        assert coll.rank0_compute_broadcast(lambda: ("ok", [1, 2, 3])) == ("ok", [1, 2, 3])
        with pytest.raises(MemoryError, match="oom test"):
            coll.rank0_compute_broadcast(lambda: (_ for _ in ()).throw(MemoryError("oom test")))
        with pytest.raises(ValueError, match="GATE test"):
            quadrature.shared(lambda: (_ for _ in ()).throw(ValueError("GATE test")))
