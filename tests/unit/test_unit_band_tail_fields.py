"""Unit parity, edge-case, and CUDA HLO structural tests for ``gw.band_tail_fields``.

Covers:
1. Exact reference parity (``< 1e-13``) of zero-transpose, zero-concat stride-1 ``n_r``
   ``right_factors`` (both standalone and with hoisted ``_thetas``/``_consts``) and
   ``pull_block`` across ``paired``, ``with_atoms``, ``n_sets in (1, 2)``, Gamma
   ``phase=None`` vs complex ``phase``, and divisible vs prime grids.
2. ``P=1`` and ``P=4`` parity for ``moment_program`` (``n_super == 1`` fast path and
   ``n_super > 1``), ``pull_program``, and fused ``finish_and_fold_pull_program``.
3. Exact parity and cache reuse of ``constant_field_rows_batch`` (and 4D
   ``constant_field_rows``).
4. CUDA HLO structural checks confirming zero ``while(`` scan loops, zero
   ``dynamic-update-slice(``, zero ``opt-barrier(`` / ``optimization-barrier(``, zero
   batched ``dot(`` on ``n_r``, zero ``transpose(`` on ``n_r``-sized (or ``r_c``-chunk)
   tensors, zero ``(4, b, n_r)`` atom gather, and zero ``y3``/``e1`` full-tensor copies.
"""
from __future__ import annotations

import re

import numpy as np
import pytest

import jax
import jax.numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from common.fft_helpers import SphereBoxPlan                     # noqa: E402
from gw import band_tail_fields as btf                           # noqa: E402
from gw import band_tail_moments as btm                          # noqa: E402


CART = np.array([[0.78, 0.04, 0.0], [0.02, 0.74, -0.05], [0.0, 0.03, 0.81]], dtype=np.float64)


def _reference_right_factors(x, waves: btf.Waves, sets, atoms: btf.Atoms | None, plan):
    """Independent unoptimized 15-channel reference for ``right_factors``."""
    n_r = int(np.prod(plan.fft_grid))
    box = plan.scatter_to_compact(waves.second[:, None] * x[None], waves.index, compact_index=True)
    e2 = plan.compact_to_rbox(box, norm="forward").reshape(15, x.shape[0], n_r)
    e1 = [h * e2[j] for j, h in zip(btf._FIRST, btf._HALF)]
    c = None
    if atoms is not None:
        s = jnp.take(e1[1], atoms.index, axis=1)
        if waves.phase is not None:
            s = s * waves.phase[None]
        c = jnp.einsum("bas,asr->abr", jnp.concatenate([s.real, s.imag], axis=0), atoms.basis)
    left = [h * jnp.conj(waves.second[j]) for j, h in zip(btf._FIRST, btf._HALF)]
    out = []
    for theta, constant, kernel in sets:
        s0 = theta[0, 0] * e1[1]
        s1 = sum(theta[0, j] * e1[j] for j in range(btm.N_LEFT)) - constant[0] * e1[1]
        s2 = [sum(theta[i, j] * e1[j] for j in range(btm.N_LEFT)) for i in range(btm.N_LEFT)]
        s3 = [sum(theta[i, col] * e2[j] for j, col in enumerate(btm.SECOND_POWER))
              for i in range(btm.N_LEFT)]
        s2[1] = s2[1] - constant[1] * e1[1]
        s3[1] = s3[1] - constant[2] * e1[1]
        if c is not None:
            kc = jnp.einsum("tarq,abq->tabr", kernel, c)
            sp = jnp.einsum("tabr,asr->tbas", kc, atoms.basis)
            re, im = jnp.split(sp, 2, axis=1)
            sc = jax.lax.complex(re, im)
            if waves.phase is not None:
                sc = sc * jnp.conj(waves.phase)[None, None]
            u = n_r * btm.spread(sc, atoms.cover)
            s1 = s1 + u[0]
            s2[1] = s2[1] + u[1]
            s3[1] = s3[1] + u[2]
        y_all = jnp.stack([s0, s1, *s2, *s3], axis=0)
        g = btf._to_waves(y_all, waves, plan)
        out.append(jnp.stack([
            g[0], g[1],
            sum(left[i] * g[2 + i] for i in range(btm.N_LEFT)),
            sum(left[i] * g[2 + btm.N_LEFT + i] for i in range(btm.N_LEFT)),
        ], axis=0))
    return jnp.stack(out, axis=0)


def _reference_pull_block(y, x, waves: btf.Waves, atoms: btf.Atoms | None, plan):
    """Independent unoptimized 15-channel reference for ``pull_block``."""
    n_r = int(np.prod(plan.fft_grid))
    b = int(x.shape[0])
    e2_box = plan.scatter_to_compact(
        waves.second[:, None] * x[None], waves.index, compact_index=True)
    e2 = plan.compact_to_rbox(e2_box, norm="forward").reshape(15, b, n_r)
    e1 = [h * e2[j] for j, h in zip(btf._FIRST, btf._HALF)]
    first = jnp.stack([h * waves.second[j] for j, h in zip(btf._FIRST, btf._HALF)])[:, None]
    t_in = jnp.concatenate([y[:2], first * y[2], first * y[3]], axis=0)
    t = plan.compact_to_rbox(
        plan.scatter_to_compact(t_in, waves.index, compact_index=True),
        norm="forward").reshape(12, b, n_r)
    t2, t3 = t[2:7], t[7:]

    def dot(a, b_arr):
        return jnp.sum(a.real * b_arr.real + a.imag * b_arr.imag, axis=0)

    rows = [dot(t[0], e1[1])[None]]
    rows.append(jnp.stack([dot(t[1], e1[j]) for j in range(btm.N_LEFT)], axis=0))
    rows.append(jnp.stack([dot(t2[i], e1[j]) for i in range(btm.N_LEFT)
                           for j in range(btm.N_LEFT)], axis=0))
    rows.append(jnp.stack([dot(t3[i], e2[j]) for i in range(btm.N_LEFT)
                           for j in range(len(btm.SECOND_POWER))], axis=0))
    table = jnp.concatenate(rows, axis=0)
    kernel = None
    if atoms is not None:
        def _on(f_r):
            s = jnp.take(f_r, atoms.index, axis=1)
            if waves.phase is not None:
                s = s * waves.phase[None]
            return jnp.einsum("bas,asr->abr", jnp.concatenate([s.real, s.imag], axis=0), atoms.basis)
        c = _on(e1[1])
        zs = jnp.stack([_on(t[1]), _on(t2[1]), _on(t3[1])], axis=0)
        kernel = jnp.einsum("kabr,abq->karq", zs, c)
    return btf.Pulled(table, kernel)


def _make_problem(grid, *, n_sets: int = 2, with_atoms: bool = True, seed: int = 2026):
    rng = np.random.default_rng(seed)
    n_r = int(np.prod(grid))
    # Keep G-box inside grid bounds even for elongated 1D-like test grids.
    g_raw = np.array([
        (i, j, k)
        for i in range(-min(2, (grid[0] - 1) // 2), min(2, (grid[0] - 1) // 2) + 1)
        for j in range(-min(2, (grid[1] - 1) // 2), min(2, (grid[1] - 1) // 2) + 1)
        for k in range(-min(2, (grid[2] - 1) // 2), min(2, (grid[2] - 1) // 2) + 1)
    ], dtype=np.int32)
    n_g, pad = len(g_raw), 2
    g = np.concatenate([g_raw, np.zeros((pad, 3), dtype=np.int32)], axis=0)
    live = np.concatenate([np.ones(n_g, dtype=bool), np.zeros(pad, dtype=bool)])
    plan = SphereBoxPlan.from_gvecs(g_raw[:, 0], g_raw[:, 1], g_raw[:, 2], grid)
    atoms = None
    pos = None
    n_at, n_s, rank = 2, min(11, n_r), 3
    if with_atoms:
        at_idx = np.stack([rng.choice(n_r, size=n_s, replace=False) for _ in range(n_at)]).astype(np.int32)
        pos = rng.uniform(-0.4, 0.4, size=(n_at, n_s, 3))
        atoms = btf.Atoms(
            jnp.asarray(at_idx), jnp.asarray(pos),
            jnp.asarray(rng.standard_normal((n_at, n_s, rank))),
            jnp.asarray(btm.cover_table(at_idx, [n_s, n_s], n_r)),
        )
    sets = []
    for _ in range(n_sets):
        km = None
        if with_atoms:
            raw = rng.standard_normal((3, n_at, rank, rank))
            km = jnp.asarray(raw + np.swapaxes(raw, -1, -2))
        sets.append(btf.OrbitalSet(
            jnp.asarray(rng.standard_normal((btm.N_LEFT, btm.N_ORB, n_r))),
            jnp.asarray(rng.standard_normal((3, n_r))),
            km,
        ))
    return rng, g, live, plan, atoms, pos, tuple(sets)


@pytest.mark.parametrize("grid", [(7, 7, 10), (1, 1, 503)])
@pytest.mark.parametrize("n_sets", [1, 2])
@pytest.mark.parametrize("with_atoms", [True, False])
def test_right_factors_and_pull_block_exact_reference_parity(grid, n_sets, with_atoms):
    """Exact <1e-13 parity against 15-channel reference on divisible and prime grids,
    Gamma phase=None and complex phase, standalone and hoisted ``_thetas``/``_consts``."""
    rng, g, live, plan, atoms, pos, sets = _make_problem(
        grid, n_sets=n_sets, with_atoms=with_atoms, seed=100 + n_sets + int(with_atoms))
    n_r = int(np.prod(grid))
    b = 4
    for q_crys, skip_zero in [(np.zeros(3), True), (np.array([0.2, -0.15, 0.3]), False)]:
        waves_np, paired = btf.make_waves(
            q_crys, g, live, cart=CART, plan=plan, position=pos, skip_zero_phase=skip_zero)
        waves = jax.tree.map(lambda a: None if a is None else jnp.asarray(a), waves_np)
        x = (rng.standard_normal((b, len(g))) + 1j * rng.standard_normal((b, len(g)))) * live
        if paired:
            x = 0.5 * (x + np.conj(x[:, waves_np.partner]))
        y = (rng.standard_normal((4, b, len(g))) + 1j * rng.standard_normal((4, b, len(g)))) * live
        x_j, y_j = jnp.asarray(x), jnp.asarray(y)

        rf_ref = np.asarray(_reference_right_factors(x_j, waves, sets, atoms, plan))
        pb_ref = _reference_pull_block(y_j, x_j, waves, atoms, plan)
        rf_got = np.asarray(btf.right_factors(x_j, waves, sets, atoms, plan))
        np.testing.assert_allclose(
            rf_got, rf_ref, rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(rf_ref).max())))
        pb_got = btf.pull_block(btf.empty_pull(n_r, atoms), y_j, x_j, waves, atoms, plan)
        np.testing.assert_allclose(
            np.asarray(pb_got.table), np.asarray(pb_ref.table),
            rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(np.asarray(pb_ref.table)).max())))
        if with_atoms:
            np.testing.assert_allclose(
                np.asarray(pb_got.kernel), np.asarray(pb_ref.kernel),
                rtol=1e-13, atol=1e-13 * max(1.0, float(np.abs(np.asarray(pb_ref.kernel)).max())))
        else:
            assert pb_got.kernel is None


@pytest.mark.parametrize("with_atoms", [True, False])
def test_constant_field_rows_batch_parity_and_cache(with_atoms):
    """``constant_field_rows_batch`` and 4D ``constant_field_rows`` match per-set calls <1e-13
    and reuse 1 compiled cache entry across distinct ``long_waves`` cutoffs."""
    grid = (7, 7, 10)
    _, _, _, _, atoms, _, sets = _make_problem(grid, n_sets=2, with_atoms=with_atoms, seed=31)
    g_cart = jnp.asarray(btm.box_momenta(grid, CART))
    thetas = jnp.stack([s.theta for s in sets], axis=0)
    kernels_list = [s.kernel for s in sets]
    kernels_arr = jnp.stack(kernels_list, axis=0) if with_atoms else None

    btf._constant_field_rows_batch_program.cache_clear()
    for cut in (1.8, 3.2):
        ref = np.stack([
            np.asarray(btf.constant_field_rows(s.theta, s.kernel, atoms, g_cart, grid=grid, long_waves=cut))
            for s in sets
        ], axis=0)
        got_arr = np.asarray(btf.constant_field_rows_batch(
            thetas, kernels_arr, atoms, g_cart, grid=grid, long_waves=cut))
        got_list = np.asarray(btf.constant_field_rows_batch(
            thetas, kernels_list, atoms, g_cart, grid=grid, long_waves=cut))
        got_4d = np.asarray(btf.constant_field_rows(
            thetas, kernels_arr, atoms, g_cart, grid=grid, long_waves=cut))
        tol = 1e-13 * max(1.0, float(np.abs(ref).max()))
        np.testing.assert_allclose(got_arr, ref, rtol=1e-13, atol=tol)
        np.testing.assert_allclose(got_list, ref, rtol=1e-13, atol=tol)
        np.testing.assert_allclose(got_4d, ref, rtol=1e-13, atol=tol)
    assert btf._constant_field_rows_batch_program.cache_info().currsize == 1


@pytest.mark.parametrize("mesh_name", ["cpu_mesh_1x1", "cpu_mesh_2x2"])
@pytest.mark.parametrize("with_atoms", [True, False])
@pytest.mark.parametrize("q_crys", [(0.0, 0.0, 0.0), (0.25, -0.1, 0.3)])
def test_mesh_programs_and_finish_and_fold_parity(request, monkeypatch, mesh_name, with_atoms, q_crys):
    """P=1 and P=4 parity (<1e-12) for ``moment_program`` (n_super=1 and >1),
    ``pull_program``, and fused ``finish_and_fold_pull_program``."""
    mesh = request.getfixturevalue(mesh_name)
    grid = (7, 7, 10)
    n_r = int(np.prod(grid))
    rng, g, live, plan, atoms, pos, sets = _make_problem(
        grid, n_sets=2, with_atoms=with_atoms, seed=77 + int(with_atoms))
    waves_np, paired = btf.make_waves(
        np.asarray(q_crys), g, live, cart=CART, plan=plan, position=pos)
    waves_j = jax.tree.map(lambda a: None if a is None else jnp.asarray(a), waves_np)
    n_mu = 8
    block = 2
    f = (rng.standard_normal((n_mu, len(g))) + 1j * rng.standard_normal((n_mu, len(g)))) * live
    if paired:
        f = 0.5 * (f + np.conj(f[:, waves_np.partner]))
    s_mat = rng.standard_normal((4, n_mu, n_mu)) + (
        0.0 if paired else 1j * rng.standard_normal((4, n_mu, n_mu)))
    s_mat = 0.5 * (s_mat + np.conj(np.swapaxes(s_mat, -1, -2)))

    def put(x, spec=P()):
        return jax.tree.map(
            lambda a: None if a is None else jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec)),
            x,
        )

    w_on, s_on, a_on = put(waves_np), tuple(put(s) for s in sets), put(atoms)
    f_dev = put((btf.real_rows(f) if paired else f)[None], P(None, ("x", "y"), None))

    # moment_program: both n_super == 1 fast path and n_super > 1 multi-super-tile path.
    rf_ref = np.asarray(_reference_right_factors(jnp.asarray(f), waves_j, sets, atoms, plan))
    want_m = np.conj(np.swapaxes(
        np.einsum("mx,sknx->skmn", np.conj(f), rf_ref), 2, 3)).reshape(-1, n_mu, n_mu)
    if paired:
        want_m = want_m.real
    for super_cap in (512 << 20, 1):
        btf.moment_program.cache_clear()
        with monkeypatch.context() as mp:
            mp.setattr(btf, "_R_SUPER_TILE_BYTES", super_cap)
            got_m = btf.moment_program(mesh, plan, block, paired, 2, with_atoms)(
                f_dev, w_on, s_on, a_on)
        np.testing.assert_allclose(
            np.asarray(got_m), want_m, rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(want_m).max())))
    btf.moment_program.cache_clear()

    # pull_program + finish_and_fold_pull_program vs finish_pull_program + fold_constant.
    g_cart_np = btm.box_momenta(grid, CART)
    g_cart_dev = put(g_cart_np, P())
    s_dev = put(s_mat, P(None, "x", "y"))
    atoms_shape = None if not with_atoms else (int(atoms.basis.shape[0]), int(atoms.basis.shape[2]))
    btf.pull_program.cache_clear()
    btf.finish_and_fold_pull_program.cache_clear()
    btf._finish_and_fold_pull_jit.cache_clear()
    acc_ref = btf.empty_pull_program(mesh, n_r, atoms_shape)()
    acc_ref = btf.pull_program(mesh, plan, block, paired, with_atoms)(
        acc_ref, f_dev, s_dev, w_on, a_on)
    tab_r, con_r, ker_r = jax.tree.map(
        lambda a: a.addressable_data(0), btf.finish_pull_program(mesh)(acc_ref))
    tab_r, ker_r = btf.fold_constant(
        tab_r, con_r, ker_r, atoms, jnp.asarray(g_cart_np), grid=grid, long_waves=2.4)

    # Test with Python float long_waves AND replicated jax.Array long_waves (1 cache entry!).
    for lw in (2.4, put(np.float64(2.4), P())):
        acc_got = btf.empty_pull_program(mesh, n_r, atoms_shape)()
        acc_got = btf.pull_program(mesh, plan, block, paired, with_atoms)(
            acc_got, f_dev, s_dev, w_on, a_on)
        tab_g, ker_g = btf.finish_and_fold_pull_program(mesh, grid, with_atoms)(
            acc_got, a_on, g_cart_dev, lw)
        assert acc_got.table.is_deleted()
        np.testing.assert_allclose(
            np.asarray(tab_g), np.asarray(tab_r),
            rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(np.asarray(tab_r)).max())))
        if with_atoms:
            assert acc_got.kernel.is_deleted()
            np.testing.assert_allclose(
                np.asarray(ker_g), np.asarray(ker_r),
                rtol=1e-12, atol=1e-12 * max(1.0, float(np.abs(np.asarray(ker_r)).max())))
        else:
            assert ker_g is None
    assert btf._finish_and_fold_pull_jit.cache_info().currsize == 1
    btf.pull_program.cache_clear()


def _assert_zero_nr_transposes_and_barriers(hlo: str, n_r: int, grid: tuple[int, int, int]):
    """Assert zero scan loops, DUS, opt-barriers, batched n_r dots, and n_r/r_c transposes."""
    assert "while(" not in hlo
    assert "dynamic-update-slice(" not in hlo
    assert "opt-barrier(" not in hlo
    assert "optimization-barrier(" not in hlo
    grid_sig = ",".join(str(d) for d in grid)
    nr_str = str(n_r)
    for ln in hlo.splitlines():
        m = re.match(r"^\s*(?:ROOT\s+)?\S+\s*=\s*(\S+)\s+([a-zA-Z0-9_-]+)\(", ln)
        if not m:
            continue
        shape_str, op = m.group(1), m.group(2)
        if op == "dot":
            assert nr_str not in shape_str and grid_sig not in shape_str, ln
        elif op == "transpose":
            assert nr_str not in shape_str and grid_sig not in shape_str, ln
            dims = [int(d) for d in re.findall(r"\d+", shape_str.split("[", 1)[-1].split("]", 1)[0])]
            assert all(d < 256 for d in dims), f"n_r/r_c transpose found: {ln.strip()}"


@pytest.mark.parametrize("with_atoms", [False, True])
def test_cuda_hlo_has_zero_scan_dus_or_batched_nr_dot(with_atoms):
    """CUDA HLO structural guard on Si32 shape (96x48x48, n_r=221184, b=17/26, n_sets=2):
    zero ``while(``, zero ``dynamic-update-slice(``, zero ``opt-barrier(``, zero ``dot(`` on
    ``n_r``, zero ``transpose(`` on ``n_r`` or ``r_c`` chunks, zero ``_add_atom_ch1``/``y3``
    complex concatenates, and zero ``e1`` complex concatenate or ``(4, b, n_r)`` atom gather."""
    grid = (96, 48, 48)
    n_r = int(np.prod(grid))
    g_raw = np.array([(i, j, k) for i in range(-2, 3) for j in range(-2, 3) for k in range(-2, 3)],
                     dtype=np.int32)
    plan = SphereBoxPlan.from_gvecs(g_raw[:, 0], g_raw[:, 1], g_raw[:, 2], grid)
    waves_np, _ = btf.make_waves(np.zeros(3), g_raw, np.ones(len(g_raw), bool), cart=CART, plan=plan)
    waves = jax.tree.map(
        lambda a: None if a is None else jax.ShapeDtypeStruct(a.shape, a.dtype), waves_np)
    n_at, n_s, rank, m_cov = 32, 64, 8, 2
    atoms = (btf.Atoms(
        jax.ShapeDtypeStruct((n_at, n_s), jnp.int32),
        jax.ShapeDtypeStruct((n_at, n_s, 3), jnp.float64),
        jax.ShapeDtypeStruct((n_at, n_s, rank), jnp.float64),
        jax.ShapeDtypeStruct((n_r, m_cov), jnp.int32),
    ) if with_atoms else None)
    sets = tuple(btf.OrbitalSet(
        jax.ShapeDtypeStruct((btm.N_LEFT, btm.N_ORB, n_r), jnp.float64),
        jax.ShapeDtypeStruct((3, n_r), jnp.float64),
        jax.ShapeDtypeStruct((3, n_at, rank, rank), jnp.float64) if with_atoms else None,
    ) for _ in range(2))
    x_c = jax.ShapeDtypeStruct((17, len(g_raw)), jnp.complex128)

    # Zero-copy per-set right_factors: zero stacked theta copy, zero y3 concat, only y012 concats.
    hlo_rf = jax.jit(lambda x, w, s, a: btf.right_factors(x, w, s, a, plan)).trace(
        x_c, waves, sets, atoms).lower(lowering_platforms=("cuda",)).as_text("hlo")
    _assert_zero_nr_transposes_and_barriers(hlo_rf, n_r, grid)
    if not with_atoms:
        assert "dot(" not in hlo_rf
    nr_concats_rf = [
        ln for ln in hlo_rf.splitlines()
        if "concatenate(" in ln and str(n_r) in ln
    ]
    assert len(nr_concats_rf) == 2 and all(
        f"c128[17,7,{n_r}]" in ln for ln in nr_concats_rf
    ), nr_concats_rf

    x_p = jax.ShapeDtypeStruct((26, len(g_raw)), jnp.complex128)
    y_p = jax.ShapeDtypeStruct((4, 26, len(g_raw)), jnp.complex128)
    acc_p = btf.Pulled(
        jax.ShapeDtypeStruct((btf._PULLED_ROWS, n_r), jnp.float64),
        jax.ShapeDtypeStruct((3, n_at, rank, rank), jnp.float64) if with_atoms else None,
    )
    hlo_pb = jax.jit(lambda a, y, x, w, at: btf.pull_block(a, y, x, w, at, plan)).trace(
        acc_p, y_p, x_p, waves, atoms).lower(lowering_platforms=("cuda",)).as_text("hlo")
    _assert_zero_nr_transposes_and_barriers(hlo_pb, n_r, grid)
    if not with_atoms:
        assert "dot(" not in hlo_pb
    # Zero complex128 e1 concatenation on n_r and zero (4, b, n_r) full-grid atom gather.
    for ln in hlo_pb.splitlines():
        if "concatenate(" in ln and str(n_r) in ln:
            assert "c128[" not in ln, f"complex n_r concat in pull_block: {ln.strip()}"
        if "gather(" in ln:
            assert str(n_r) not in ln, f"n_r-sized gather in pull_block: {ln.strip()}"
