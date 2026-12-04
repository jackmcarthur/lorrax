"""P4 GPU / multi-device regression tests for Worker 3 screening & tangential fixes."""
from __future__ import annotations

import os
from pathlib import Path
from unittest.mock import patch

import runtime

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P


@pytest.fixture(scope="module")
def mesh():
    import runtime
    stack = runtime.initialize_communicator_stack()
    jax.config.update("jax_enable_x64", True)
    return stack.mesh


def _gather(arr):
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _shared_tmp_path(name: str) -> Path:
    """One node-local shared path visible to all ranks on this node."""
    from common.collectives import barrier
    root = Path(os.environ.get("TMPDIR", "/tmp")) / f"w3_test_{os.environ.get('SLURM_JOB_ID', 'local')}"
    if jax.process_index() == 0:
        root.mkdir(parents=True, exist_ok=True)
    barrier("w3_test_tmpdir")
    return root / name


def test_tangential_reciprocity_sharded_parity_and_no_allgather(mesh):
    from common.collectives import device_put_process_local
    from gw.tangential_gates import tangential_reciprocity
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    n = 16 * max(px, py)
    rng = np.random.default_rng(101)
    a = rng.normal(size=(2, n, n)) + 1j * rng.normal(size=(2, n, n))
    sym_ref = 0.5 * (a + np.swapaxes(a, -1, -2))
    val = sym_ref.copy()
    val[1] += 1e-3 * rng.normal(size=(n, n))

    face = NamedSharding(mesh, P(None, "x", "y"))
    v_dev = device_put_process_local(val, face)
    r_dev = device_put_process_local(sym_ref, face)

    got = tangential_reciprocity(v_dev, r_dev, gates=gates)
    for row in range(2):
        ref_rel = np.linalg.norm(sym_ref[row] - sym_ref[row].T) / np.linalg.norm(sym_ref[row])
        val_rel = np.linalg.norm(val[row] - val[row].T) / np.linalg.norm(val[row])
        np.testing.assert_allclose(float(jax.device_get(got["reference_relative"][row])), ref_rel, rtol=1e-12, atol=1e-14)
        np.testing.assert_allclose(float(jax.device_get(got["model_relative"][row])), val_rel, rtol=1e-12, atol=1e-14)

    # Verify compiled HLO inside jit has NO matrix all-gather (only collective-permute
    # for the 2D tile transpose + tiny scalar f64 reduction from ordered_psum).
    if mesh.size > 1:
        fn = jax.jit(lambda x, y: tangential_reciprocity(x, y, gates=gates, mesh=mesh))
        hlo = fn.lower(v_dev, r_dev).compile().as_text()
        matrix_ag = [line for line in hlo.splitlines()
                     if "all-gather(" in line and "c128[" in line]
        assert not matrix_ag, f"Unexpected matrix all-gather in tangential_reciprocity HLO:\n{matrix_ag}"
        assert "collective-permute(" in hlo


@pytest.mark.parametrize("placement", ["host", "disk"])
def test_zstore_gamma_only_face_read_bounded_and_exact(mesh, placement):
    from common.collectives import barrier, device_put_process_local
    from common import gpu_utils
    from isdf import zeta_mubatch as zmb
    from lxkit import memory
    from runtime.padding import padded_axis

    world = int(mesh.size)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    q = 1  # Gamma-only Q < P!
    mu = world * 4
    g_tile = py * 4
    n_g = g_tile * 2 - 1
    slots = 2 * mu
    # Non-identity orbit slot map with holes and -1 pad rows.
    pfs = np.full(mu, -1, dtype=np.int32)
    live_mu = mu - 2
    pfs[:live_mu] = (2 * np.arange(live_mu, dtype=np.int32) + 1) % slots

    rng = np.random.default_rng(202 + (1 if placement == "disk" else 0))
    raw = np.zeros((q, mu, g_tile * 2), dtype=np.complex128)
    raw[:, :live_mu, :n_g] = (rng.normal(size=(q, live_mu, n_g))
                              + 1j * rng.normal(size=(q, live_mu, n_g)))
    source = np.zeros((q, slots, g_tile * 2), dtype=np.complex128)
    source[:, pfs[:live_mu], :] = raw[:, :live_mu, :]

    scratch = _shared_tmp_path(f"zstore_gamma_{placement}.h5")
    if placement == "disk" and jax.process_index() == 0 and scratch.exists():
        scratch.unlink()
    barrier(f"zstore_clean_{placement}")

    st = zmb.ZStore(
        mesh=mesh,
        q_axis=padded_axis(q, world, name="gamma q"),
        mu_pad=mu,
        g_axis=padded_axis(n_g, g_tile, name="gamma G"),
        b=mu,
        n_batch=2,
        packed_from_slot=pfs,
        placement=placement,
        scratch_path=str(scratch) if placement == "disk" else None,
    )
    for beta in range(2):
        rows = device_put_process_local(
            source[:, beta * mu:(beta + 1) * mu, :],
            NamedSharding(mesh, P(None, ("x", "y"), None)),
        )
        st.write_batch(beta, rows)

    # Diagonal face factor B: B B^H = 1/9 * I -> zeta = (1/9) Z.
    factor = device_put_process_local(
        np.broadcast_to((1.0 / 3.0) * np.eye(mu, dtype=np.complex128), (q, mu, mu)).copy(),
        NamedSharding(mesh, P(None, "x", "y")),
    )
    zeta = zmb.ZetaG(
        st, mesh=mesh, L_q=factor, lu_piv=None, solver_kind="rank_truncate",
        batched_route="auto", n_rmu_solve=mu, n_rmu=mu, mu_basis=None,
        ngk_per_q=np.asarray([n_g], dtype=np.int32),
        gvec_components=np.zeros((q, 3, n_g), dtype=np.int32),
        path=str(scratch),
    )
    assert st._read_layout == "face"
    _, _, tile_shape, _ = zmb._read_programs(st)
    # Per-rank tile MUST be strictly 1/P of global (Q, mu, g_tile), never O(P) on rank 0.
    assert tile_shape.sharding.spec == P(None, "x", "y")
    assert zmb._local_bytes(tile_shape) == (q * mu * g_tile * 16) // world

    v_table = rng.uniform(0.5, 2.0, size=(q, n_g)).astype(np.complex128)
    keep = np.asarray([[0, n_g - 1]], dtype=np.int32)
    memory.set_budget(1 << 32)
    with patch.object(gpu_utils, "shared_device_room", return_value=1 << 30):
        V_out = zeta.contract_v(v_table, keep=keep)

    expected_zeta = raw[:, :, :n_g] / 9.0
    expected_V = np.einsum("qmg,qg,qng->qmn", expected_zeta.conj(), v_table, expected_zeta)
    expected_shell = expected_zeta[:, :, [0, n_g - 1]]
    np.testing.assert_allclose(_gather(V_out), expected_V, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(_gather(zeta.shell), expected_shell, rtol=1e-12, atol=1e-13)
    st.close()


def test_dipole_parent_window_sharded_tile_no_allgather(mesh):
    from common.collectives import barrier
    from file_io.commit_state import set_commit_state
    from file_io.restart_bundle import read_dipole_parent_window
    from gw.qsgw_head import head_storage_extent

    nk, nb = 6, 13
    b0, b1 = 2, 11
    nb_win = b1 - b0
    carrier = head_storage_extent(mesh, nb_win)
    rng = np.random.default_rng(303)
    raw = rng.normal(size=(3, nk, nb, nb)) + 1j * rng.normal(size=(3, nk, nb, nb))
    path = _shared_tmp_path("dipole_w3_test.h5")
    if jax.process_index() == 0:
        with h5py.File(path, "w") as f:
            f.attrs.update(format_version=2, band_min=0, band_max=nb, nbands=nb,
                           nk=nk, basis="dft", prov_wfn_sha256="w3_test")
            f["dipole_cart"] = raw
            f["band_energies"] = np.zeros((nk, nb), dtype=np.float64)
            set_commit_state(f, True)
    barrier("dipole_w3_written")

    # Test both unsorted parent subset and full contiguous rows.
    for parent_rows in (np.asarray([4, 1, 5, 0], dtype=np.int64), np.arange(nk, dtype=np.int64)):
        ref = read_dipole_parent_window(str(path), parent_rows, b0, b1, nk_full=nk, mesh=mesh)
        sharded = read_dipole_parent_window(
            str(path), parent_rows, b0, b1, nk_full=nk, mesh=mesh, carrier=carrier)
        assert sharded.sharding.spec == P(None, None, "x", "y")
        assert sharded.shape == (3, len(parent_rows), carrier, carrier)
        for shard in sharded.addressable_shards:
            assert shard.data.nbytes == sharded.nbytes // int(mesh.size)
        got = _gather(sharded)
        expected = np.moveaxis(ref, 1, 0)
        np.testing.assert_array_equal(got[:, :, :nb_win, :nb_win], expected)
        if carrier > nb_win:
            assert np.all(got[:, :, nb_win:, :] == 0)
            assert np.all(got[:, :, :, nb_win:] == 0)


@pytest.mark.parametrize("ordered", [False, True])
@pytest.mark.parametrize("has_sym", [False, True])
def test_factored_tangential_head_fold_exact_parity(mesh, ordered, has_sym):
    import distrib_la
    from common.collectives import device_put_process_local
    from gw.head_correction import fold_cartesian_head_wings_sharded
    from gw.tangential_head import _factored_gamma_head_fold, _realized_gamma_body
    from symmetry_maps import project_little_group_operator

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    n_mu = 8 * max(px, py)
    k_rank = 6 * max(px, py)
    n_w = 5
    volume = 137.5

    rng = np.random.default_rng(404 + int(ordered) * 10 + int(has_sym))
    b_np = rng.normal(size=(1, n_mu, k_rank)) + 1j * rng.normal(size=(1, n_mu, k_rank))
    poles_np = np.sort(rng.uniform(0.3, 4.0, size=(1, k_rank)))
    counts_np = np.asarray([k_rank - 2], dtype=np.int64)
    v_np = rng.normal(size=(n_mu, n_mu)) + 1j * rng.normal(size=(n_mu, n_mu))
    v_np = 0.5 * (v_np + v_np.conj().T)
    y_np = rng.normal(size=(n_w, 3, n_mu)) + 1j * rng.normal(size=(n_w, 3, n_mu))
    z_np = rng.normal(size=(n_w, n_mu, 3)) + 1j * rng.normal(size=(n_w, n_mu, 3))
    nodes_np = np.asarray([0.2 + 0.3j, 0.5j, 1.1 + 0.4j, 2.3j, -0.3 + 0.7j], dtype=np.complex128)

    if has_sym:
        # 2 spatial ops (identity + involution) + 2 antiunitary ops (TRS + TRS*involution)
        p0 = np.arange(n_mu, dtype=np.int32)
        p1 = np.roll(p0, n_mu // 2)
        sym_perm = np.stack([p0, p1, p0, p1], axis=0)
        rotations = np.stack([np.eye(3, dtype=int), -np.eye(3, dtype=int),
                              -np.eye(3, dtype=int), np.eye(3, dtype=int)], axis=0)
        active = np.asarray([0, 1, 2, 3], dtype=np.int32)
        nsp = 2
    else:
        p0 = np.arange(n_mu, dtype=np.int32)
        sym_perm = np.stack([p0, p0], axis=0)
        rotations = np.stack([np.eye(3, dtype=int), -np.eye(3, dtype=int)], axis=0)
        active = np.asarray([0], dtype=np.int32)
        nsp = 1
    wraps = np.zeros((2 * nsp, n_mu, 3), dtype=np.int32)

    b_dev = device_put_process_local(b_np, NamedSharding(mesh, P(None, "x", "y")))
    v_dev = device_put_process_local(v_np, NamedSharding(mesh, P("x", "y")))
    poles_dev = device_put_process_local(poles_np, NamedSharding(mesh, P()))
    counts_dev = device_put_process_local(counts_np, NamedSharding(mesh, P()))
    y_dev = device_put_process_local(y_np, NamedSharding(mesh, P(None, None, "x")))
    z_dev = device_put_process_local(z_np, NamedSharding(mesh, P(None, "y", None)))

    # Reference: materialize full W(Gamma, z) = V + Pi_G[Wc(z)] and fold Y @ W @ Z / Omega.
    def realize(plus, partner):
        return project_little_group_operator(
            plus, transposed_partner=partner,
            q_full_idx=np.asarray([0], dtype=np.int32),
            q_irr_frac=np.zeros((1, 3), dtype=np.float64),
            sym_mats_k=rotations, sym_perm=sym_perm, L_table=wraps,
            active_symmetry_rows=active, kgrid=(2, 2, 2),
            n_sym_spatial=nsp, mesh=mesh,
        )

    ev = _realized_gamma_body(mesh, realize, ("off", distrib_la.ROUTE_BATCH_RESHARD), ordered=ordered)
    ref_folds = []
    for i in range(n_w):
        w_full = ev(jnp.asarray(nodes_np[i], jnp.complex128), b_dev, poles_dev, counts_dev, v_dev[None])[0]
        s_i = fold_cartesian_head_wings_sharded(
            jnp.zeros((3, 3), jnp.complex128), y_dev[i], w_full, z_dev[i], volume, mesh_xy=mesh)
        ref_folds.append(np.asarray(jax.device_get(s_i)))
    ref_folds = np.stack(ref_folds, axis=0)

    # Factored 3x3 fold (zero N_mu x N_mu W materialization).
    perms = np.ascontiguousarray(sym_perm[active], dtype=np.int32)
    anti = np.ascontiguousarray(active >= nsp, dtype=bool)
    fold_fn = _factored_gamma_head_fold(mesh, ordered=ordered, has_sym=has_sym)
    got_folds = np.asarray(jax.device_get(fold_fn(
        jnp.asarray(nodes_np, jnp.complex128), y_dev, z_dev, v_dev, b_dev,
        poles_dev, counts_dev, jnp.asarray(perms), jnp.asarray(anti),
        jnp.asarray(volume, jnp.float64),
    )))

    rel_err = np.max(np.abs(got_folds - ref_folds)) / np.max(np.abs(ref_folds))
    assert rel_err < 1e-13, f"Factored vs materialized head fold mismatch: rel_err={rel_err:.3e}"


@pytest.mark.parametrize("layout", ["batch", "face"])
def test_randomized_line_svd_parity_and_multiplet_closure(mesh, layout):
    import distrib_la
    from common.collectives import device_put_process_local
    from gw.tangential_directions import _randomized_right_singular_vectors, port_extent

    world = int(mesh.size)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    n = 128
    cap = 12
    nb = world if layout == "batch" else 2
    real_rows = (world - 1) if (layout == "batch" and world > 1) else nb

    rng = np.random.default_rng(505)
    # Build random complex matrices with sharp spectral decay AND a 3-fold degenerate
    # multiplet straddling cap (indices 10, 11, 12 all equal -> closure MUST retain 13!).
    mats = []
    for b in range(nb):
        u, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
        v, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
        s = np.geomspace(10.0, 1e-6, n)
        if b == 0:
            s[cap - 2:cap + 1] = s[cap - 2]  # 3-fold multiplet crossing cap=12 -> 13!
        mats.append((u * s[None, :]) @ v.conj().T)
    w_np = np.stack(mats, axis=0)
    if layout == "batch":
        w_dev = device_put_process_local(w_np, NamedSharding(mesh, P(("x", "y"), None, None)))
    else:
        w_dev = device_put_process_local(w_np, NamedSharding(mesh, P(None, "x", "y")))

    eigh_plan = distrib_la.plan("eigh", mesh, n=n, budget_bytes=1 << 30)
    extent = port_extent(mesh)

    q_ref, s_ref = distrib_la.right_singular_vectors(
        w_dev, 1e-3, eigh_plan=eigh_plan, column_extent=extent,
        multiplet_tol=1e-6, real_rows=(real_rows if layout == "batch" else None),
        max_rank=cap,
    )
    q_got, s_got = _randomized_right_singular_vectors(
        w_dev, 1e-3, eigh_plan=eigh_plan, column_extent=extent,
        multiplet_tol=1e-6, real_rows=(real_rows if layout == "batch" else None),
        max_rank=cap,
    )
    q_ref_h, q_got_h = _gather(q_ref), _gather(q_got)
    assert len(s_got) == nb
    # Row 0's 3-fold boundary multiplet must close to 13!
    assert len(s_got[0]) == cap + 1 and len(s_ref[0]) == cap + 1
    for i in range(nb):
        assert len(s_got[i]) == len(s_ref[i])
        r = len(s_got[i])
        if r == 0:
            assert np.all(q_got_h[i] == 0)
            continue
        np.testing.assert_allclose(s_got[i], s_ref[i], rtol=1e-9, atol=1e-12)
        # Compare subspace projectors P = Q Q^H (invariant to phase/degenerate rotations).
        p_got = q_got_h[i, :, :r] @ q_got_h[i, :, :r].conj().T
        p_ref = q_ref_h[i, :, :r] @ q_ref_h[i, :, :r].conj().T
        proj_err = np.linalg.norm(p_got - p_ref) / np.sqrt(r)
        assert proj_err < 1e-8, f"Row {i} subspace projector error {proj_err:.3e}"
        # Zero tail past active count.
        assert np.all(q_got_h[i, :, r:] == 0)


def test_retained_moment_identity_direct_slice_parity():
    from gw.tangential_gates import retained_moment_identity
    from gw.tangential_local import _mm

    rng = np.random.default_rng(606)
    b, side, kp, r_inf = 2, 16, 10, 4
    a = rng.normal(size=(b, side, side)) + 1j * rng.normal(size=(b, side, side))
    g = jnp.asarray(a @ a.conj().swapaxes(-1, -2) + np.eye(side)[None])
    h = jnp.asarray(rng.normal(size=(b, side, side)) + 1j * rng.normal(size=(b, side, side)))
    h = 0.5 * (h + jnp.conj(jnp.swapaxes(h, -1, -2)))
    coeff = jnp.asarray(rng.normal(size=(b, side, kp)) + 1j * rng.normal(size=(b, side, kp)))
    poles = jnp.asarray(rng.uniform(0.5, 5.0, size=(b, kp)))
    active = jnp.ones((b, kp), dtype=bool)
    model = (jnp.zeros((b, 2, kp), jnp.complex128), poles, active)
    selector = (jnp.arange(side)[:, None] == jnp.arange(side - r_inf, side)[None, :])
    selector = jnp.broadcast_to(selector, (b, side, r_inf)).astype(jnp.complex128)

    ref = retained_moment_identity((g, h, None), coeff, model, selector, matmul=_mm)
    got = retained_moment_identity((g, h, None), coeff, model, r_inf, matmul=_mm)
    for key in ("M1", "M3"):
        np.testing.assert_allclose(np.asarray(got[key]), np.asarray(ref[key]), rtol=1e-13, atol=1e-14)


def test_coulomb_local_batch_reshard_and_room_quantization(mesh):
    from common.collectives import device_put_process_local
    from gw import response_bank as rb

    # Quantization collapses multi-GiB HBM jitter to 256 MiB buckets; keeps small rooms exact.
    assert rb._quantize_room(20 * (1 << 30) + 12345) == rb._quantize_room(20 * (1 << 30) + 999999)
    assert rb._quantize_room(1024) == 1024
    assert rb._quantize_room(None) is None

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    n = 16 * max(px, py)
    logical = n - 3
    nq = int(mesh.size) + 1  # ragged batch not divisible by P!
    idx = np.arange(logical, dtype=np.float64)
    u = np.exp(2j * np.pi * idx[:, None] * idx[None, :] / logical) / np.sqrt(logical)
    eigs = np.linspace(0.25, 3.0, logical)
    eigs[:3] = 0.0
    mats, exp_h, exp_hi, exp_rank = [], [], [], []
    for q in range(nq):
        lam = eigs * (1.0 + 0.1 * q)
        v = np.zeros((n, n), dtype=np.complex128)
        v[:logical, :logical] = (u * lam) @ u.conj().T
        mats.append(v)
        h = np.zeros((n, n), dtype=np.complex128)
        h[:logical, :logical] = (u * np.sqrt(lam)) @ u.conj().T
        exp_h.append(h)
        hi = np.zeros((n, n), dtype=np.complex128)
        inv = np.where(lam > 0, 1.0 / np.sqrt(np.where(lam > 0, lam, 1.0)), 0.0)
        hi[:logical, :logical] = (u * inv) @ u.conj().T
        exp_hi.append(hi)
        exp_rank.append(int(np.sum(lam > 0)))

    face = NamedSharding(mesh, P(None, "x", "y"))
    v_dev = device_put_process_local(np.stack(mats, axis=0), face)
    k1 = rb._coulomb_algebra(mesh, n, logical, "local", 20 * (1 << 30) + 111)
    k2 = rb._coulomb_algebra(mesh, n, logical, "local", 20 * (1 << 30) + 99999)
    assert k1 is k2  # quantized room cache hit!
    ex = rb._compiled(k1, (v_dev,))
    h, hi, neg, ranks = k1.finish((v_dev,), ex(v_dev))
    np.testing.assert_allclose(_gather(h), np.stack(exp_h), rtol=1e-10, atol=1e-11)
    np.testing.assert_allclose(_gather(hi), np.stack(exp_hi), rtol=1e-9, atol=1e-9)
    assert not bool(jax.device_get(neg))
    np.testing.assert_array_equal(np.asarray(jax.device_get(ranks)), exp_rank)


def test_response_pencil_small_host_zero_compile(monkeypatch):
    from jax._src import compiler
    from gw.response_pencil import DevicePencils

    zps = np.asarray([0.13 + 0.7j, 0.91 + 1.3j], dtype=np.complex128)
    columns = np.asarray([0, 2, 5, 9, 17, 31], dtype=np.int64)
    size = 64
    steps = ((0.2, 0.3), (0.4, 0.17))
    source = DevicePencils()
    compiles = []
    original = compiler.compile_or_get_cached
    monkeypatch.setattr(compiler, "compile_or_get_cached",
                        lambda *a, **kw: (compiles.append(a[1]), original(*a, **kw))[1])
    assert source.prepare([(size, len(zps), len(columns))]) == 0
    result = list(source(zps, size, columns, steps))
    assert not compiles
    assert len(result) == 2
    assert all(np.isfinite(s).all() and np.isfinite(sh).all() for s, sh in result)


def test_stream_axis_analytic_skip_before_compile(mesh, monkeypatch):
    from gw import response_bank as rb
    from lxkit import memory

    built = []
    class _FakeExec:
        def as_text(self):
            return ""
        def memory_analysis(self):
            class _M:
                temp_size_in_bytes = 64
                output_size_in_bytes = 64
                alias_size_in_bytes = 0
                argument_size_in_bytes = 0
            return _M()

    def fake_build(layout):
        built.append(layout)
        return f"kernel:{layout}"

    state = dict(
        mesh=mesh, build=fake_build, native=0,
        axis_min_bytes=10 << 30,  # 10 GiB analytic minimum for 'axis'
        force=None, variants={}, last_layout=None,
    )
    monkeypatch.setattr(rb, "_program_compiled", lambda k, a, ahead=False: _FakeExec())
    monkeypatch.setattr(memory, "room", lambda **_kw: 1 << 30)  # only 1 GiB free
    chosen = rb._resolve_stream_program(state, ())
    assert chosen == "kernel:face"
    assert built == ["face"], f"'axis' should never have been built/compiled; got {built}"
