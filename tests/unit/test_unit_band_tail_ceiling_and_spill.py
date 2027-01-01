"""Unit tests for Wave B Lane B1: Dyson-ceiling streaming levers (L1, L3-bt, L4-bt, L7-bt, L8),
canonical QStore / PackedHermitianQStore parking, ExactProduct strip-read amplification fix (P1-2),
Crystal early Stage-2 & Stage-1 basis+kernel parking, and shared crystal handoff helpers.
"""
from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from common import collectives  # noqa: E402
from common.fft_helpers import SphereBoxPlan  # noqa: E402
from common.host_spill import safe_delete  # noqa: E402
from common.q_store import (  # noqa: E402
    DiskQStore,
    PackedHermitianQStore,
    allocate_q_store,
    wrap_q_store,
)
from gw import band_tail as bt  # noqa: E402
from gw import band_tail_algebra as algebra  # noqa: E402
from gw import band_tail_crystal as btc  # noqa: E402
from gw import band_tail_exact as bte  # noqa: E402
from gw import band_tail_fields as btf  # noqa: E402
from gw.band_tail_fields import ShardedAtoms  # noqa: E402
from gw.band_tail_orbitals import load_orbital_blocks  # noqa: E402
from gw.stage_inventory import (  # noqa: E402
    BAND_TAIL_TURNED_CEIL,
    FORCES_ATOMS_FRAC,
    FORCES_CLOSURE_FREE,
    FORCES_PASS_FRAC,
    Deck,
    band_tail_plan,
    forces_plan,
)
from isdf.zstore import read_rows  # noqa: E402
from symmetry_maps import QirrOperator  # noqa: E402

FIXTURES = Path(__file__).resolve().parents[1] / "hsuite"


def _make_sphere_waves(grid: tuple[int, int, int], q_crys, n_g: int, *, position=None, seed: int = 0):
    """Build deterministic valid ``(plan, g_int, live, waves, paired)`` on ``grid``."""
    rng = np.random.default_rng(seed)
    n_r = int(np.prod(grid))
    # Build inversion-closed G-vectors around 0 so paired=True works at TRIM q.
    gx = np.fft.fftfreq(grid[0], d=1.0 / grid[0]).astype(np.int32)
    gy = np.fft.fftfreq(grid[1], d=1.0 / grid[1]).astype(np.int32)
    gz = np.fft.fftfreq(grid[2], d=1.0 / grid[2]).astype(np.int32)
    ix, iy, iz = np.meshgrid(gx, gy, gz, indexing="ij")
    g_box = np.stack([ix.ravel(), iy.ravel(), iz.ravel()], axis=-1)
    q = np.asarray(q_crys, dtype=np.float64)
    twice = np.rint(2.0 * q).astype(np.int64)
    is_trim = bool(np.allclose(2.0 * q, twice, atol=1e-9))
    norm2 = np.sum((g_box + q) ** 2, axis=-1)
    order = np.argsort(norm2, kind="stable")
    if is_trim:
        chosen: list[int] = []
        seen: set[tuple[int, int, int]] = set()
        g_to_idx = {tuple(int(c) for c in g): i for i, g in enumerate(g_box)}
        for idx in order:
            gv = tuple(int(c) for c in g_box[idx])
            if gv in seen:
                continue
            pg = tuple(int(-gv[c] - twice[c]) for c in range(3))
            if pg not in g_to_idx:
                continue
            if pg == gv:
                if len(chosen) + 1 <= n_g:
                    chosen.append(idx)
                    seen.add(gv)
            elif len(chosen) + 2 <= n_g:
                chosen.extend([idx, g_to_idx[pg]])
                seen.add(gv)
                seen.add(pg)
            if len(chosen) >= n_g:
                break
        g_sel = g_box[chosen]
    else:
        g_sel = g_box[order[: min(n_g, n_r)]]
    n_live = int(g_sel.shape[0])
    g_pad = np.zeros((n_g, 3), dtype=np.int32)
    g_pad[:n_live] = g_sel
    live = np.zeros((n_g,), dtype=bool)
    live[:n_live] = True
    cart = np.eye(3, dtype=np.float64) * 1.1
    plan = SphereBoxPlan.from_gvecs(g_pad[None, :, 0], g_pad[None, :, 1], g_pad[None, :, 2], grid, mask=live[None, :])
    waves, paired = btf.make_waves(q, g_pad, live, cart=cart, plan=plan, position=position, skip_zero_phase=False)
    del rng
    return plan, g_pad, live, cart, waves, paired


# ---------------------------------------------------------------------------
# 1. Lever L1: Atom-tiled half_pull_program (< 1e-13) + FORCES_PASS_FRAC=0.70
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("count", [1, 3, 4, 5, 7])
def test_half_pull_program_atom_tiled_parity(cpu_mesh_2x2, paired, count):
    """Lever L1: atom-tiled ``half_pull_program`` (a_blk=4 + tail) matches direct einsum < 1e-13."""
    mesh = cpu_mesh_2x2
    p_sz = int(mesh.size)
    rng = np.random.default_rng(100 + count * 17 + int(paired))
    grid = (4, 4, 4)
    n_r = int(np.prod(grid))
    n_g = 24
    n_own = count + 1  # exercise non-zero ``first`` slice too
    n_at_tot = n_own * p_sz
    n_s, rank = 6, 3
    q_crys = np.array([0.0, 0.5, 0.0]) if paired else np.array([0.125, -0.25, 0.0])
    n_mu = 4 * p_sz  # 4 local rows per rank -> tests multiple blocks
    at_index_np = rng.integers(0, n_r, size=(n_at_tot, n_s), dtype=np.int32)
    at_basis_np = rng.standard_normal((n_at_tot, n_s, rank))
    # Zero out a couple of entries to test weight = any(basis != 0) mask.
    at_basis_np[0, -1, :] = 0.0

    # Physical grid coordinates (+ integer lattice shifts) so exp(2pi i q.pos) * F_r is strictly real when paired=True!
    coords = np.stack(np.unravel_index(at_index_np, grid), axis=-1).astype(np.float64) / np.asarray(grid, dtype=np.float64)
    pos = coords + rng.integers(-1, 2, size=coords.shape).astype(np.float64)
    plan, _g_pad, _live, _cart, waves_np, w_paired = _make_sphere_waves(grid, q_crys, n_g, position=pos, seed=count)
    assert (not paired) or w_paired
    assert waves_np.phase is not None

    if paired:
        # Build real-row fields (4, n_mu, n_g) float64 representing even complex functions.
        fields_np = rng.standard_normal((4, n_mu, n_g)).astype(np.float64)
        # Reconstruct exact complex rows per nu via from_real_rows for independent reference.
        from gw.wave_rows import from_real_rows
        f_full_cplx = np.asarray(from_real_rows(jnp.asarray(fields_np), jnp.asarray(waves_np.partner)))
    else:
        fields_np = (rng.standard_normal((4, n_mu, n_g)) + 1j * rng.standard_normal((4, n_mu, n_g))).astype(np.complex128)
        f_full_cplx = fields_np

    # Independent NumPy/FFT reference over ALL n_mu rows for each rank's sliced atoms [first : first+count).
    first = 1
    ref_half = np.zeros((n_at_tot, n_s, 3, rank), dtype=np.float64)
    # Transform all 4 * n_mu fields to real-space box (same norm="forward" as plan.to_rbox).
    f_r = np.asarray(plan.to_rbox(jnp.asarray(f_full_cplx.reshape(4 * n_mu, n_g)),
                                  jnp.asarray(waves_np.index), norm="forward", compact_index=True))
    f_r = f_r.reshape(4, n_mu, n_r)
    for r_id in range(p_sz):
        for loc_a in range(count):
            a_glob = r_id * n_own + first + loc_a
            idx_a = at_index_np[a_glob]
            bas_a = at_basis_np[a_glob]
            wt_a = np.any(bas_a != 0.0, axis=1) * waves_np.phase[a_glob]
            vals = f_r[:, :, idx_a] * wt_a[None, None, :]  # (4, n_mu, n_s)
            # Re sum_nu y_kappa(s)^* [basis^T F_nu](r) (real + imag stacked as real dot product)
            f0 = vals[0]  # (n_mu, n_s)
            yk = vals[1:]  # (3, n_mu, n_s)
            c_re = np.einsum("ns,sr->nr", f0.real, bas_a)
            c_im = np.einsum("ns,sr->nr", f0.imag, bas_a)
            h_a = np.einsum("kns,nr->skr", yk.real, c_re) + np.einsum("kns,nr->skr", yk.imag, c_im)
            ref_half[r_id * count + loc_a] = h_a
    ref_half = ref_half[: p_sz * count]

    waves_dev = jax.tree.map(lambda x: collectives.replicate_to_mesh(x, mesh), waves_np)
    sh_at2 = NamedSharding(mesh, P(("x", "y"), None))
    sh_at3 = NamedSharding(mesh, P(("x", "y"), None, None))
    sh_at4 = NamedSharding(mesh, P(("x", "y"), None, None, None))
    sh_row = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep = NamedSharding(mesh, P())

    half0 = jax.device_put(jnp.zeros((p_sz * count, n_s, 3, rank), dtype=jnp.float64), sh_at4)
    got = btf.half_pull_program(mesh, plan, block=1, many=2, paired=paired, count=count)(
        half0,
        jax.device_put(jnp.asarray(fields_np), sh_row),
        waves_dev,
        jax.device_put(jnp.asarray(at_index_np), sh_at2),
        jax.device_put(jnp.asarray(at_basis_np), sh_at3),
        jax.device_put(jnp.int32(first), rep),
    )
    scale = max(float(np.abs(ref_half).max()), 1.0)
    np.testing.assert_allclose(np.asarray(got), ref_half, atol=1e-13 * scale, rtol=1e-13)


def test_forces_pass_frac_and_forces_plan_l1():
    """Lever L1 + Critic P1-2: ``FORCES_PASS_FRAC == 0.55`` keeps ``pass + atoms/closure_free < 1.0``
    and keeps 368-at P=16 ``forces_plan`` within budget."""
    assert FORCES_PASS_FRAC == pytest.approx(0.55)
    assert FORCES_PASS_FRAC + FORCES_ATOMS_FRAC / FORCES_CLOSURE_FREE < 1.0
    d = Deck(
        nk=1, n_parent=1, nq=1, ns=1, nb=64, nb_qp=16, ng=20000, ng_zeta=20000,
        fft=(64, 64, 64), nmu=2000, kgrid=(1, 1, 1), compute_mode="tangential", band_tail_sets=1,
    )
    est = forces_plan(d, 4, budget_bytes=64e9, resident_bytes=0.0)
    assert est["hbm_bytes"] > 0.0 and np.isfinite(est["hbm_bytes"])
    # When pass_b + FORCES_ATOMS_FRAC * closure_room dominates (not unsharded orb_diff_1),
    # FORCES_PASS_FRAC=0.55 keeps forces.closure strictly below budget_bytes (19.81G < 20G; 0.70 overshot at 21.01G!).
    d_headroom = Deck(
        nk=1, n_parent=1, nq=1, ns=1, nb=64, nb_qp=1, ng=20000, ng_zeta=100000,
        fft=(80, 80, 80), nmu=4000, kgrid=(1, 1, 1), compute_mode="tangential",
        band_tail_sets=1, forces_carriers=True,
    )
    est_hr = forces_plan(d_headroom, 1, budget_bytes=20e9, resident_bytes=0.0)
    assert est_hr["closure_hbm_bytes"] < 20e9, est_hr["closure_hbm_bytes"]


# ---------------------------------------------------------------------------
# 2. Lever L3-bt: Streaming Potentials.make (< 1e-13 parity incl. overlapping tail strips)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("paired", [True, False])
@pytest.mark.parametrize("real_h", [True, False])
def test_streaming_potentials_make_parity_with_overlapping_parts(cpu_mesh_2x2, monkeypatch, paired, real_h):
    """Lever L3-bt: streaming ``Potentials.make`` with non-divisible ``read_rows`` parts & multi-panel G matches ``field_program`` < 1e-13."""
    if paired and not real_h:
        pytest.skip("paired=True requires real=True")
    mesh = cpu_mesh_2x2
    p_sz = int(mesh.size)
    rng = np.random.default_rng(200 + int(paired) * 7 + int(real_h))
    grid = (4, 4, 4)
    n_g = 23  # prime -> forces overlapping final G-panel when TILE_BYTES is shrunk!
    n_loc = 5  # prime -> forces overlapping final row part when m = 2!
    n_mu = n_loc * p_sz
    q_crys = np.array([0.0, 0.0, 0.0]) if paired else np.array([0.25, 0.0, 0.0])
    plan, g_pad, live, cart, waves_np, w_paired = _make_sphere_waves(grid, q_crys, n_g, seed=11)
    assert (not paired) or w_paired

    zeta_np = (rng.standard_normal((1, n_mu, n_g)) + 1j * rng.standard_normal((1, n_mu, n_g))).astype(np.complex128)
    h_np = rng.standard_normal((1, n_mu, n_mu)) + (0.0 if real_h else 1j * rng.standard_normal((1, n_mu, n_mu)))
    h_np = h_np.astype(np.float64 if real_h else np.complex128)
    v_np = np.where(live, rng.uniform(0.2, 2.0, size=(n_g,)), 0.0)

    sh_row = NamedSharding(mesh, bt._BY_MU)
    sh_face = NamedSharding(mesh, bt._FACE)
    rep = NamedSharding(mesh, P())
    zeta_dev = jax.device_put(jnp.asarray(zeta_np), sh_row)
    h_dev = jax.device_put(jnp.asarray(h_np), sh_face)
    waves_dev = jax.tree.map(lambda x: collectives.replicate_to_mesh(x, mesh), waves_np)

    # Reference via legacy whole-rows even_rows_program + field_program.
    if paired:
        partner = np.asarray(waves_np.partner)
        v_eff = 0.5 * (v_np + v_np[partner])
        rows0 = jnp.zeros((1, n_mu, n_g), jnp.float64, device=sh_row)
        odd0 = collectives.device_put_process_local_cached(np.float64(0.0), rep)
        rows_ref, odd_ref = btf.even_rows_program(mesh)(
            rows0, odd0, zeta_dev, waves_dev.partner, collectives.device_put_process_local_cached(np.int32(0), rep),
        )
        h_ref = algebra.in_field(h_dev, mesh, real=True)
        odd_ref_val = float(odd_ref)
    else:
        v_eff = v_np
        rows_ref = zeta_dev
        h_ref = h_dev
        odd_ref_val = 0.0
    f_ref = np.asarray(btf.field_program(mesh)(rows_ref, h_ref, collectives.replicate_to_mesh(v_eff, mesh)))

    # Streaming Potentials.make with read_rows(rows=2) on n_loc=5 -> parts at first=[0, 2, 3] (overlap at row 3!).
    part_calls: list[tuple[int, int]] = []
    devs = list(mesh.local_devices)

    def _fetch(first: int, m: int, bufs: dict):
        part_calls.append((int(first), int(m)))
        for r_idx, dev in enumerate(devs):
            bufs[dev.id][...] = zeta_np[0, r_idx * n_loc + first : r_idx * n_loc + first + m, :]
        return lambda: None

    def _read_stream(iq: int, take=None, *, rows=None):
        del iq, rows
        return read_rows(mesh, n_mu, n_g, _fetch, take, rows=2)

    _read_stream.takes_parts = True

    pot = bt.Potentials.__new__(bt.Potentials)
    pot.mesh = mesh
    pot.n_q = 1
    pot.q = q_crys[None, :]
    pot.g = g_pad.T[None, :, :]
    pot.live = live[None, :]
    pot.v = v_np[None, :]
    pot._cart = cart
    pot.plan = plan
    pot._position = None
    pot._skip_zero_phase = False
    pot._read = _read_stream

    # Force multi-panel G inside field_part_program (n_g=23 with overlapping final G-panel!).
    import runtime.tiles as _tiles
    with monkeypatch.context() as mp:
        mp.setattr(_tiles, "TILE_BYTES", 512)
        f_got, _w_got, paired_got, odd_got = pot.make(0, h_dev, real=real_h, sync_odd=True)
        # Also verify sync_odd=False path returns matching scalar/array.
        f_got2, _, _, odd_got2 = pot.make(0, h_dev, real=real_h, sync_odd=False)

    assert paired_got is paired
    assert part_calls[:3] == [(0, 2), (2, 2), (3, 2)]  # overlapping final part exercised!
    scale = max(float(np.abs(f_ref).max()), 1.0)
    np.testing.assert_allclose(np.asarray(f_got), f_ref, atol=1e-13 * scale, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(f_got2), f_ref, atol=1e-13 * scale, rtol=1e-13)
    assert odd_got == pytest.approx(odd_ref_val, abs=1e-13, rel=1e-13)
    assert float(odd_got2) == pytest.approx(odd_ref_val, abs=1e-13, rel=1e-13)


# ---------------------------------------------------------------------------
# 3. Lever L4-bt: Atom-chunked projection / moments / pulls + Stage-1 basis/kernel parking
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("paired", [True, False])
def test_atom_projection_moments_pulls_chunked_and_stage1_park_parity(cpu_mesh_2x2, tmp_path, monkeypatch, paired):
    """Lever L4-bt: chunked ``atom_projection/moments/pulls`` (non-divisible n_own=5, a_chunk=2, phase!=1)
    and ``Crystal.park_stage1_atoms`` match unchunked unparked results < 1e-13."""
    mesh = cpu_mesh_2x2
    p_sz = int(mesh.size)
    rng = np.random.default_rng(300 + int(paired) * 19)
    grid = (4, 4, 4)
    n_r = int(np.prod(grid))
    n_g = 20
    n_own = 5  # prime -> tests overlapping tail chunk (a_chunk=2 -> a0=0,2,3 with skip=0,0,1)
    n_at_tot = n_own * p_sz
    n_s, rank = 6, 3
    n_mu = 2 * p_sz
    n_sets = 2
    q_crys = np.array([0.0, 0.5, 0.0]) if paired else np.array([0.125, 0.25, 0.0])
    pos = rng.uniform(0.0, 1.0, size=(n_at_tot, n_s, 3))
    plan, g_pad, live, cart, waves_np, w_paired = _make_sphere_waves(grid, q_crys, n_g, position=pos, seed=21)
    assert (not paired) or w_paired

    at_index_np = rng.integers(0, n_r, size=(n_at_tot, n_s), dtype=np.int32)
    at_basis_np = rng.standard_normal((n_at_tot, n_s, rank))
    at_counts_np = np.full((n_at_tot,), n_s, dtype=np.int32)
    if paired:
        f_np = rng.standard_normal((1, n_mu, n_g)).astype(np.float64)
        mom0_np = rng.standard_normal((4 * n_sets, n_mu, n_mu)).astype(np.float64)
        s_np = rng.standard_normal((4, n_mu, n_mu)).astype(np.float64)
    else:
        f_np = (rng.standard_normal((1, n_mu, n_g)) + 1j * rng.standard_normal((1, n_mu, n_g))).astype(np.complex128)
        mom0_np = (rng.standard_normal((4 * n_sets, n_mu, n_mu)) + 1j * rng.standard_normal((4 * n_sets, n_mu, n_mu)))
        s_np = (rng.standard_normal((4, n_mu, n_mu)) + 1j * rng.standard_normal((4, n_mu, n_mu)))
    s_np = 0.5 * (s_np + np.conj(np.swapaxes(s_np, -1, -2)))

    kernels_np = []
    for _ in range(n_sets):
        k = rng.standard_normal((n_at_tot, 3, rank, rank))
        k = 0.5 * (k + np.swapaxes(k, -1, -2))
        kernels_np.append(k)

    sh_row = NamedSharding(mesh, bt._BY_MU)
    sh_face = NamedSharding(mesh, bt._FACE)
    sh_at1 = NamedSharding(mesh, P(("x", "y"),))
    sh_at2 = NamedSharding(mesh, P(("x", "y"), None))
    sh_at3 = NamedSharding(mesh, P(("x", "y"), None, None))
    sh_at4 = NamedSharding(mesh, P(("x", "y"), None, None, None))
    rep = NamedSharding(mesh, P())

    f_dev = jax.device_put(jnp.asarray(f_np), sh_row)
    waves_dev = jax.tree.map(lambda x: collectives.replicate_to_mesh(x, mesh), waves_np)
    idx_dev = jax.device_put(jnp.asarray(at_index_np), sh_at2)
    bas_dev = jax.device_put(jnp.asarray(at_basis_np), sh_at3)
    cnt_dev = jax.device_put(jnp.asarray(at_counts_np), sh_at1)
    k_devs = tuple(jax.device_put(jnp.asarray(k), sh_at4) for k in kernels_np)

    # Unchunked reference.
    c_ref = btf.atom_projection_program(mesh, plan, 1, paired)(f_dev, waves_dev, idx_dev, bas_dev)
    mom_ref = np.asarray(btf.atom_moments_program(mesh, n_sets)(
        jax.device_put(jnp.asarray(mom0_np), sh_face), c_ref, k_devs,
    ))
    pull_ref = np.asarray(btf.atom_pulls_program(mesh)(
        jax.device_put(jnp.zeros((n_at_tot, 3, rank, rank), dtype=jnp.float64), sh_at4),
        c_ref, jax.device_put(jnp.asarray(s_np[1:4]), sh_face),
    ))
    safe_delete(c_ref)

    # Chunked (a_chunk = 2 on n_own = 5 -> 3 chunks, final chunk overlaps by skip=1!).
    a_chunk = 2
    proj_ch = btf.atom_projection_chunk_program(mesh, plan, 1, paired, a_chunk)
    mom_ch = btf.atom_moments_chunk_program(mesh, n_sets, a_chunk)
    pull_ch = btf.atom_pulls_chunk_program(mesh, a_chunk)
    mom_acc = jax.device_put(jnp.asarray(mom0_np), sh_face)
    pull_acc = jax.device_put(jnp.zeros((n_at_tot, 3, rank, rank), dtype=jnp.float64), sh_at4)
    s_atoms = jax.device_put(jnp.asarray(s_np[1:4]), sh_face)
    for done in range(0, n_own, a_chunk):
        a0 = min(done, n_own - a_chunk)
        skip = done - a0
        a0_d = collectives.device_put_process_local_cached(np.int32(a0), rep)
        skip_d = collectives.device_put_process_local_cached(np.int32(skip), rep)
        c_part = proj_ch(f_dev, waves_dev, idx_dev, bas_dev, a0_d, skip_d)
        mom_acc = mom_ch(mom_acc, c_part, k_devs, a0_d)
        pull_acc = pull_ch(pull_acc, c_part, s_atoms, a0_d, skip_d)
        safe_delete(c_part)

    np.testing.assert_allclose(np.asarray(mom_acc), mom_ref, atol=1e-13 * max(float(np.abs(mom_ref).max()), 1.0), rtol=1e-13)
    np.testing.assert_allclose(np.asarray(pull_acc), pull_ref, atol=1e-13 * max(float(np.abs(pull_ref).max()), 1.0), rtol=1e-13)

    # Now exercise Potentials.closure with BOTH Crystal.park_stage1_atoms AND forced chunking via _ON_ATOMS_CAP_BYTES!
    atoms = ShardedAtoms(idx_dev, bas_dev, cnt_dev, n_at_tot, n_s, rank, grid)
    g_grid = btf.S2ZetaGrid.from_cutoff(grid, cart, 4.0, p_sz)
    g_tables = g_grid.device_tables(mesh)
    sets = [
        btf.OrbitalSetG(
            theta=jax.device_put(jnp.zeros((g_grid.n_2z_pad, 42), dtype=jnp.float64), NamedSharding(mesh, P(("x", "y"), None))),
            constant=jax.device_put(jnp.zeros((g_grid.n_2z_pad, 3), dtype=jnp.float64), NamedSharding(mesh, P(("x", "y"), None))),
            kernel=k_d, g_grid=g_grid, g_tables=g_tables, alias_free=True,
        )
        for k_d in k_devs
    ]
    crys = btc.Crystal(
        grid=grid, levels=None, blocks=None, hamiltonian=None, atoms=atoms,
        sets=sets, atom_states=None, long_waves=1.0, g_grid=g_grid, g_tables=g_tables,
    )
    pot = bt.Potentials.__new__(bt.Potentials)
    pot.crystal = crys
    pot.mesh = mesh
    pot.plan = plan
    pot._n_sets = n_sets
    pot._n_local = n_mu // p_sz
    pot._tile_budget_bytes = None

    # Park Stage-1 basis + kernels (off GPU during moment_program!)
    crys.park_stage1_atoms(mesh, scratch_dir=str(tmp_path))
    assert crys.has_parked_stage1_atoms
    assert crys.atoms.basis is None
    assert all(s.kernel is None for s in crys.sets)

    # Force a_chunk = 2 via _ON_ATOMS_CAP_BYTES (elem * n_mu * rank * 2 bytes).
    cap_2 = (8 if paired else 16) * n_mu * rank * 2
    with monkeypatch.context() as mp:
        mp.setattr(btf, "_ON_ATOMS_CAP_BYTES", cap_2)
        # Stub moment_program to return mom0_np so we isolate exact atom-chunked closure + park/restore.
        mp.setattr(
            btf, "moment_program",
            lambda *_a, **_k: (lambda _f, _w, _s: jax.device_put(jnp.asarray(mom0_np), sh_face)),
        )
        got_closure = np.asarray(pot.closure(f_dev, waves_dev, paired))

    # Basis & kernels MUST be dropped back off GPU after closure() returns!
    assert crys.atoms.basis is None
    assert all(s.kernel is None for s in crys.sets)
    np.testing.assert_allclose(got_closure, mom_ref, atol=1e-13 * max(float(np.abs(mom_ref).max()), 1.0), rtol=1e-13)
    crys.release()


# ---------------------------------------------------------------------------
# 4. Lever L8 + P1-2: ExactProduct disk strip-read ~1x bytes, batched ext_c64, single QStore
# ---------------------------------------------------------------------------

def test_exact_product_disk_strip_reads_and_ext_batch_parity(cpu_mesh_2x2, tmp_path, monkeypatch):
    """Lever L8 + Auditor 3 P1-2:
    1. Mixed real+complex q-points promote cleanly into ONE canonical complex64 QStore.
    2. Under LORRAX_DISK_Q_SPILL=1 with ceil(n_loc / b) >= 3 tiles, ExactProduct.finish reads
       ONLY ~1x store bytes via DiskQStore.get_row_strip_device (NOT ceil(n_loc/b)x via get_device!).
    3. Batched ext_c64 (ext_blk=1, 2 on odd n_ext=3) matches full ext_blk=n_ext & device tier.
    4. scratch_dir propagates to DiskQStore and release() deletes all scratch files.
    """
    mesh = cpu_mesh_2x2
    p_sz = int(mesh.size)
    rng = np.random.default_rng(404)
    grid = (6, 6, 6)
    n_k, n_b, n_ext, ns = 2, 4, 3, 1  # odd n_ext=3 exercises non-multiple ext_blk=2!
    n_q = 2
    n_loc = 3  # 3 local rows per rank -> with b=1 gives ceil(n_loc/b) = 3 tiles!
    n_mu = n_loc * p_sz
    n_g_wfn = 12
    n_g_z = 16

    # k-grid: (2, 1, 1) -> q=0 (0,0,0) TRIM real, q=1 (0.5,0,0) treated as unpaired complex to test promotion!
    k_vecs = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    q_vecs = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64)
    plan_z, g_z0, live_z0, cart, waves_q0, paired_q0 = _make_sphere_waves(grid, q_vecs[0], n_g_z, seed=31)
    assert paired_q0
    _, g_z1, live_z1, _, waves_q1, _ = _make_sphere_waves(grid, q_vecs[1], n_g_z, seed=32)

    g_z = np.stack([g_z0.T, g_z1.T], axis=0)  # (n_q, 3, n_g_z)
    live_z = np.stack([live_z0, live_z1], axis=0)
    v_z = np.where(live_z, 1.0, 0.0)

    # Synthetic WFN with consistent box indices inside grid.
    box_cells = np.broadcast_to(np.arange(n_g_wfn, dtype=np.int32)[None, :], (n_k, n_g_wfn)).copy()
    psi_np = (rng.standard_normal((n_k, n_b, ns, n_g_wfn)) + 1j * rng.standard_normal((n_k, n_b, ns, n_g_wfn)))
    psi_np = (psi_np / np.sqrt(np.sum(np.abs(psi_np) ** 2, axis=(-1, -2), keepdims=True))).astype(np.complex128)

    class _StubWfn:
        nspinor = ns
        def box_index(self, k="full_bz"):
            del k
            return box_cells
        def kvecs(self, k="full_bz"):
            del k
            return k_vecs
        def load_process_local(self, *, bands, k, as_numpy=True):
            del as_numpy
            return psi_np[np.asarray(k), slice(*bands)]

    # Energies: 2 filled, 2 empty stored bands; edge = 2.0 Ry.
    energies = np.array([[-1.0, -0.2, 1.2, 2.0], [-0.9, -0.1, 1.3, 2.1]], dtype=np.float64)
    occ = np.array([[1.0, 1.0, 0.0, 0.0], [1.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    levels = NS(band_energy=energies, occupation=occ, n_internal=n_b, top_ry=-0.1)

    # Build deterministic fields & dressed matrices for q=0 (paired real) and q=1 (unpaired complex).
    sh_row = NamedSharding(mesh, bt._BY_MU)
    sh_face = NamedSharding(mesh, bt._FACE)
    f0_np = rng.standard_normal((1, n_mu, n_g_z)).astype(np.float64)
    f1_np = (rng.standard_normal((1, n_mu, n_g_z)) + 1j * rng.standard_normal((1, n_mu, n_g_z))).astype(np.complex128)
    d0_np = rng.standard_normal((bte.N_MATRIX, n_mu, n_mu)).astype(np.float64)
    d0_np = 0.5 * (d0_np + np.swapaxes(d0_np, -1, -2))
    d1_np = rng.standard_normal((bte.N_MATRIX, n_mu, n_mu)) + 1j * rng.standard_normal((bte.N_MATRIX, n_mu, n_mu))
    d1_np = 0.5 * (d1_np + np.conj(np.swapaxes(d1_np, -1, -2)))

    # Pre-built fitted between matrices (7 stores of (n_q, n_mu, n_mu)).
    between_np = []
    for _ in range(bte.N_MATRIX):
        m = rng.standard_normal((n_q, n_mu, n_mu)) + 1j * rng.standard_normal((n_q, n_mu, n_mu))
        m = 0.5 * (m + np.conj(np.swapaxes(m, -1, -2)))
        between_np.append(m)

    # Minimal wfns / meta / sym for ExactProduct.finish.
    r_grid_idx = np.stack(np.unravel_index(np.arange(n_mu, dtype=np.int32), grid), axis=-1).astype(np.int32)
    meta = NS(
        mu_basis=NS(
            n_packed=n_mu,
            active_mask=np.ones((n_mu,), dtype=bool),
            packed_indices=r_grid_idx,
            lattice=grid,
        ),
        cell_volume=10.0,
        fft_grid=grid,
        kgrid=np.array([2, 1, 1], dtype=np.int32),
        nspinor_wfnfile=1,
    )
    wfns = NS(
        slices=NS(nb_sigma=n_ext),
        k_indices=np.arange(n_k, dtype=np.int32),
        psi_mun=jax.device_put(
            jnp.asarray(rng.standard_normal((n_k, n_mu, n_b)) + 1j * rng.standard_normal((n_k, n_mu, n_b))),
            NamedSharding(mesh, P(None, "x", "y")),
        ),
    )
    sym = NS(unfolded_kpts=k_vecs, irr_idx_k=np.arange(n_k, dtype=np.int32))
    wedge = replace(QirrOperator.whole_zone(jax.ShapeDtypeStruct((n_q, n_mu, n_mu), jnp.complex128)), values=None)
    def _fresh_waves(iq: int):
        return jax.tree.map(lambda x: collectives.replicate_to_mesh(x, mesh), waves_q0 if iq == 0 else waves_q1)

    def _run_exact(*, mode: str, ext_batch_bytes: int, force_tile_1: bool, surprise_promote: bool = False):
        sdir = tmp_path / f"exact_scratch_{mode}_{ext_batch_bytes}_{int(surprise_promote)}"
        sdir.mkdir(parents=True, exist_ok=True)
        pot = NS(
            q=q_vecs, g=g_z, live=live_z, v=v_z,
            fixed=(lambda _iq: True) if surprise_promote else (lambda iq: iq == 0),
            waves=lambda iq: (_fresh_waves(iq), iq == 0),
        )
        tail = NS(
            edge_ry=2.0, wedge=wedge, n_external=n_ext,
            crystal=NS(levels=levels, grid=grid),
            potentials=pot,
            _park_to_disk=(mode == "disk"),
            scratch_dir=str(sdir),
            _g_s=2.0,
        )
        ex = bte.ExactProduct(tail, _StubWfn(), meta, mesh, n_q=n_q, scratch_dir=str(sdir))
        for m in between_np:
            ex.stores.append(wrap_q_store(jax.device_put(jnp.asarray(m), sh_face), mesh_xy=mesh))

        strip_rows_read: list[tuple[int, int, int, int]] = []
        full_get_device_calls: list[int] = []

        orig_strip = DiskQStore.get_row_strip_device
        orig_get_dev = DiskQStore.get_device

        def _spy_strip(self, q0, r0, r1, *, q1=None, mesh_xy=None, agree=None):
            q1_eff = self.n_q if q1 is None else int(q1)
            strip_rows_read.append((int(q0), q1_eff, int(r0), int(r1)))
            return orig_strip(self, q0, r0, r1, q1=q1, mesh_xy=mesh_xy, agree=agree)

        def _spy_get_dev(self, q0, q1=None, **kw):
            full_get_device_calls.append(int(q0))
            return orig_get_dev(self, q0, q1, **kw)

        with monkeypatch.context() as mp:
            if mode == "disk":
                mp.setenv("LORRAX_DISK_Q_SPILL", "1")
                mp.setenv("LORRAX_SCRATCH_DIR", str(sdir))
            elif mode == "host":
                mp.setenv("LORRAX_DISK_Q_SPILL", "0")
                mp.setenv("LORRAX_TIER_PIN", "host")
            else:
                mp.setenv("LORRAX_DISK_Q_SPILL", "0")
                mp.setenv("LORRAX_TIER_PIN", "auto")
            mp.setattr(bte, "_EXT_BATCH_BYTES", int(ext_batch_bytes))
            # Stub cohsex_sigma.compute_sigma_x_stored_tail and symmetrized to keep test self-contained & deterministic.
            mp.setattr(
                "gw.cohsex_sigma.compute_sigma_x_stored_tail",
                lambda _wfns, _stores, _wedge, _w, lists, *_a, **_k: [
                    np.full((n_k, n_ext), 0.1 * (idx + 1), dtype=np.float64) for idx in range(len(lists))
                ],
            )
            mp.setattr("gw.band_tail_electrons.symmetrized", lambda arr, *_a: np.asarray(arr, dtype=np.float64))

            # Add q=0 (paired real), then q=1 (unpaired complex).
            w0_dev, w1_dev = _fresh_waves(0), _fresh_waves(1)
            ex.add(jax.device_put(jnp.asarray(f0_np), sh_row), jax.device_put(jnp.asarray(d0_np), sh_face), paired=True, waves=w0_dev)
            assert ex.rows_store is not None and ex.rows_store.tier == mode
            assert ex.rows_store.dtype == (np.float32 if surprise_promote else np.complex64)
            ex.add(jax.device_put(jnp.asarray(f1_np), sh_row), jax.device_put(jnp.asarray(d1_np), sh_face), paired=False, waves=w1_dev)
            safe_delete(*jax.tree.leaves((w0_dev, w1_dev)))
            assert ex.rows_store.tier == mode
            assert ex.rows_store.dtype == np.complex64
            if mode == "disk":
                assert ex.rows_store.scratch_dir == str(sdir)
                sc_path = getattr(getattr(ex.rows_store.raw, "_scratch", None), "path", None)
                assert sc_path is not None and str(sc_path).startswith(str(sdir))

            # Now attach spies AFTER add/promotion so we measure ONLY finish() disk reads!
            mp.setattr(DiskQStore, "get_row_strip_device", _spy_strip)
            mp.setattr(DiskQStore, "get_device", _spy_get_dev)
            if force_tile_1:
                mp.setattr("runtime.tiles.static_cap_bytes", lambda *_a, **_k: 1)
            room_arg = 1 if force_tile_1 else (1 << 30)
            res = ex.finish(wfns, sym, room_bytes=room_arg)
            ex.release()

        if mode == "disk":
            assert list(sdir.iterdir()) == [], f"Leaked scratch files after ExactProduct.release(): {list(sdir.iterdir())}"
        return res, strip_rows_read, full_get_device_calls

    res_dev, _, _ = _run_exact(mode="device", ext_batch_bytes=1 << 20, force_tile_1=False)
    res_host, _, _ = _run_exact(mode="host", ext_batch_bytes=1, force_tile_1=True, surprise_promote=True)  # ext_blk=1, b=1, float32->c64 promote!
    res_disk, strip_reads, full_reads = _run_exact(mode="disk", ext_batch_bytes=2 * ns * n_g_wfn * 8, force_tile_1=True)  # ext_blk=2 on n_ext=3, b=1 (3 tiles)!

    # Verify P1-2: 3 tiles read EXACTLY 1 strip each -> total rows read == n_loc (1.0x, NOT 3x!), 0 full get_device calls!
    assert res_disk["tile"] == 1
    assert full_reads == [], f"finish() must use get_row_strip_device, not get_device: {full_reads}"
    assert len(strip_reads) == n_loc
    total_local_rows_read = sum(r1 - r0 for _, _, r0, r1 in strip_reads)
    assert total_local_rows_read == n_loc, f"Expected 1.0x rows ({n_loc}), read {total_local_rows_read}!"
    assert all((q0 == 0 and q1 == n_q * bte.N_MATRIX) for q0, q1, _, _ in strip_reads)

    # Verify numerical parity across device, host (ext_blk=1, b=1), and disk (ext_blk=2, b=1).
    for other in (res_host, res_disk):
        for key in ("exchange", "correlation", "mixed_x", "fitted_x"):
            scale = max(float(np.abs(res_dev[key]).max()), 1.0)
            tol = 1e-12 if key == "fitted_x" else 1e-5
            np.testing.assert_allclose(other[key], res_dev[key], atol=tol * scale, rtol=tol)


# ---------------------------------------------------------------------------
# 5. BandTail Stage 1 & Stage 2 mixed real/complex q: compact slots, PackedHermitianQStore,
#    prefetch lookahead, scratch_dir propagation, Crystal Phase-2a/2b/2c lifecycle, parity < 1e-12
# ---------------------------------------------------------------------------

def test_band_tail_mixed_q_compact_slots_disk_spill_and_crystal_phase_split(cpu_mesh_2x2, tmp_path, monkeypatch):
    """Verify mixed real/complex q-points across host & LORRAX_DISK_Q_SPILL=1:
    - Compact slot capacity (n_real_q=1, n_cplx_q=2 -> 1.0x total slots, NOT 2x!).
    - PackedHermitianQStore on both host & disk tiers.
    - Prefetch lookahead invoked during Stage 2.
    - scratch_dir propagated & fully cleaned on release_all().
    - Crystal early Stage-2 park -> Phase 2a pull (ham/atom_states stay parked!) -> Phase 2b restore -> Phase 2c release_for_exact.
    - < 1e-12 parity between host and disk tiers!
    """
    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(505)
    n, n_q, n_g = 8, 3, 12  # q=0 TRIM real, q=1,2 non-TRIM complex (width=1 -> 3 groups)
    edge = 2.0
    g_s = 2.0
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    by_mu = NamedSharding(mesh, P(None, ("x", "y"), None))

    # Build positive-definite V_q (real for q=0, complex Hermitian for q=1,2) and valid moment sequences.
    v_all = np.zeros((n_q, n, n), dtype=np.complex128)
    for iq in range(n_q):
        a = rng.standard_normal((n, n)) + (0.0 if iq == 0 else 1j * rng.standard_normal((n, n)))
        v_all[iq] = (a @ a.conj().T) / n + 2.0 * np.eye(n)
    v_dev = jax.device_put(jnp.asarray(v_all), face)

    # Synthetic positive spectral measures for stored & omitted bands -> valid closure/stored moments.
    def _rand_moments(is_real: bool, lam_lo: float, lam_hi: float):
        # 4 moments M_k = sum_j lam_j^k u_j u_j^+
        moms = [np.zeros((n, n), dtype=np.complex128) for _ in range(4)]
        for lam in np.linspace(lam_lo, lam_hi, 6):
            u = rng.standard_normal((n, 2)) + (0.0 if is_real else 1j * rng.standard_normal((n, 2)))
            uu = (u @ u.conj().T) / n
            for k in range(4):
                moms[k] += (lam ** k) * uu
        return moms

    stored_ref = [[None] * n_q for _ in range(8)]
    closure_ref = [[None] * n_q for _ in range(8)]
    for iq in range(n_q):
        is_r = (iq == 0)
        for s_idx in range(2):
            ms = _rand_moments(is_r, 0.2, 0.9)
            mo = _rand_moments(is_r, 2.2, 4.5)
            for k in range(4):
                stored_ref[4 * s_idx + k][iq] = ms[k]
                closure_ref[4 * s_idx + k][iq] = ms[k] + mo[k]

    # Synthetic tangential W vectors & poles for Stage 2.
    n_poles_w = 2
    vectors = rng.standard_normal((n_q, n, n_poles_w)) + 1j * rng.standard_normal((n_q, n, n_poles_w))
    vectors[0] = vectors[0].real
    vectors *= 0.05
    poles2 = np.broadcast_to(np.array([[1.5, 4.0]], dtype=np.float64), (n_q, n_poles_w)).copy()

    wedge = replace(QirrOperator.whole_zone(jax.ShapeDtypeStruct((n_q, n, n), jnp.complex128)), values=None)

    f_by_q = [
        rng.standard_normal((1, n, n_g)).astype(np.float64) if iq == 0
        else (rng.standard_normal((1, n, n_g)) + 1j * rng.standard_normal((1, n, n_g))).astype(np.complex128)
        for iq in range(n_q)
    ]

    def _run_mode(use_disk: bool):
        sdir = tmp_path / f"bt_mixed_{'disk' if use_disk else 'host'}"
        sdir.mkdir(parents=True, exist_ok=True)
        # Build a real Crystal instance with tiny sharded arrays to verify full Phase-2a/2b/2c lifecycle!
        grid = (4, 4, 4)
        p_sz = int(mesh.size)
        g_grid = btf.S2ZetaGrid.from_cutoff(grid, np.eye(3, dtype=np.float64), 3.0, p_sz)
        g_tables = g_grid.device_tables(mesh)
        ham = btc.btm.Hamiltonian(
            g_cart=btc.btm.box_momenta_device(grid, np.eye(3, dtype=np.float64)),
            cart=jax.device_put(jnp.eye(3, dtype=np.float64), rep),
            v_scf=jax.device_put(jnp.ones(grid, dtype=jnp.float64), rep),
            projectors=None,
        )
        atoms = ShardedAtoms(
            index=jax.device_put(jnp.zeros((p_sz, 2), dtype=jnp.int32), NamedSharding(mesh, P(("x", "y"), None))),
            basis=jax.device_put(jnp.ones((p_sz, 2, 2), dtype=jnp.float64), NamedSharding(mesh, P(("x", "y"), None, None))),
            counts=jax.device_put(jnp.full((p_sz,), 2, dtype=jnp.int32), NamedSharding(mesh, P(("x", "y"),))),
            n_atoms=p_sz, n_s=2, rank=2, grid=grid,
        )
        ast = btc.btm.AtomStates(
            own=tuple(range(p_sz)),
            g=jax.device_put(jnp.ones((p_sz, 1, 2), dtype=jnp.complex128), NamedSharding(mesh, P(("x", "y"), None, None))),
            fold=jax.device_put(jnp.ones((p_sz, 2, 2), dtype=jnp.float64), NamedSharding(mesh, P(("x", "y"), None, None))),
            c=jax.device_put(jnp.ones((p_sz, 2, 2), dtype=jnp.complex128), NamedSharding(mesh, P(("x", "y"), None, None))),
            shift=np.zeros((p_sz,), dtype=np.float64), n_r=int(np.prod(grid)),
        )
        crys = btc.Crystal(
            grid=grid, levels=NS(window=np.ones((1, 2))), blocks=None,
            hamiltonian=ham, atoms=atoms, sets=[], atom_states=ast,
            long_waves=1.0, g_grid=g_grid, g_tables=g_tables, _cart_host=np.eye(3, dtype=np.float64),
        )
        # Early Stage-2 park right after build_crystal!
        crys.park_stage2_only(mesh, scratch_dir=str(sdir), force_disk=use_disk)
        assert crys.hamiltonian is None and crys.atom_states is None

        pulled_log: list[tuple[int, np.ndarray, np.ndarray, bool]] = []
        ham_present_during_pull: list[bool] = []

        class _FakePot:
            n_q = 3
            def __init__(self):
                self.mesh = mesh
            def fixed(self, iq: int) -> bool:
                return iq == 0
            def make(self, iq: int, h_inv, *, real: bool, sync_odd: bool = True):
                del h_inv, sync_odd
                return jax.device_put(jnp.asarray(f_by_q[iq]), by_mu), None, bool(real and iq == 0), 0.0
            def closure(self, f, waves, paired: bool, **_k):
                del waves
                # Identify iq from f[0, 0, 0]
                f00 = complex(np.asarray(f)[0, 0, 0])
                iq = min(range(n_q), key=lambda j: abs(complex(f_by_q[j][0, 0, 0]) - f00))
                mats = np.stack([np.conj(closure_ref[k][iq].T) for k in range(8)], axis=0)
                return jax.device_put(jnp.asarray(mats, dtype=(np.float64 if paired else np.complex128)), face)
            def empty_pull(self, **_k):
                return jax.device_put(jnp.zeros((1,), dtype=jnp.float64), rep)
            def pull(self, acc, iq: int, f, s, paired: bool, *, waves=None):
                del waves
                # Stage 2 Phase 2a: hamiltonian & atom_states MUST still be parked off GPU!
                ham_present_during_pull.append(crys.hamiltonian is not None or crys.atom_states is not None)
                assert crys.atoms is not None and crys.atoms.basis is not None
                pulled_log.append((int(iq), np.asarray(f).copy(), np.asarray(s).copy(), bool(paired)))
                return acc
            def close(self, *_a):
                pass

        pot = _FakePot()
        v_store = allocate_q_store((n_q, n, n), np.complex128, face, tier="device")
        tail = bt.BandTail(
            edge_ry=edge, wedge=wedge, n_external=2,
            crystal=crys, potentials=pot,
            _v_screen_store=v_store,
            _park_to_disk=use_disk,
            _defer_frame=False,
            _herm_pack_shape=bt._hermitian_pack_shape(n, mesh),
            scratch_dir=str(sdir),
            _park_caps={
                ("held", True): 1, ("held", False): 2,
                ("frame", True): 1, ("frame", False): 2,
                ("fields", True): 1, ("fields", False): 2,
            },
            _g_s=g_s,
        )
        levels = NS(edge_ry=edge, first_ry=0.8 * edge, sets=[None, None])
        meta = NS(nspinor_wfnfile=1, mu_basis=NS(n_packed=n), tangential_capacity=None)
        coulomb = wrap_q_store(v_dev, mesh_xy=mesh)
        stored_arr = np.stack([stored_ref[k][iq] for k in range(8) for iq in range(n_q)], axis=0)
        stored_st = wrap_q_store(jax.device_put(jnp.asarray(stored_arr), face), mesh_xy=mesh)
        left_out: list[int] = []

        with monkeypatch.context() as mp:
            if use_disk:
                mp.setenv("LORRAX_DISK_Q_SPILL", "1")
                mp.setenv("LORRAX_SCRATCH_DIR", str(sdir))
            else:
                mp.setenv("LORRAX_DISK_Q_SPILL", "0")
            for iq in range(n_q):
                grp = bt._first_stage(
                    range(iq, iq + 1), tail, pot, coulomb, stored_st, levels, meta, sym=None,
                    lap=bt.Laps(tail.receipt["seconds"]), whole=False, left_out_all=left_out,
                )
                tail.groups.append(grp)
            for st in tail._park_stores.values():
                if not st.is_resident:
                    st.flush(agree=True)
            crys.to_host(mesh=mesh, scratch_dir=str(sdir), force_disk=use_disk)

            # Assert compact slot allocation (1 real + 2 complex = 1.0x n_q, NOT 2x!).
            h_r, h_c = tail._park_stores[("held", True)], tail._park_stores[("held", False)]
            f_r, f_c = tail._park_stores[("fields", True)], tail._park_stores[("fields", False)]
            fr_r, fr_c = tail._park_stores[("frame", True)], tail._park_stores[("frame", False)]
            assert isinstance(h_r, PackedHermitianQStore) and isinstance(h_c, PackedHermitianQStore)
            assert h_r.n_q == 7 * 1 and h_c.n_q == 7 * 2
            assert fr_r.n_q == 2 * 1 and fr_c.n_q == 2 * 2
            assert f_r.n_q == 1 and f_c.n_q == 2
            expected_tier = "disk" if use_disk else "host"
            for st in (h_r, h_c, f_r, f_c, fr_r, fr_c):
                assert st.tier == expected_tier
                if use_disk:
                    assert st.scratch_dir == str(sdir)

            # Track prefetch calls across all park stores during Stage 2!
            prefetch_calls: list[tuple] = []
            for key_p, st_p in tail._park_stores.items():
                orig_pf = st_p.prefetch
                def _mk_pf(k, fn):
                    def _wrapped(q):
                        prefetch_calls.append((k, q))
                        return fn(q)
                    return _wrapped
                st_p.prefetch = _mk_pf(key_p, orig_pf)

            # Stage 2: finish_band_tail
            b_dev = jax.device_put(jnp.asarray(vectors, dtype=np.complex128), face)
            p2_dev = jax.device_put(jnp.asarray(poles2, dtype=np.float64), rep)
            captured_low: list[np.ndarray] = []
            ham_restored_in_phase2b: list[bool] = []

            class _FakeIO:
                def __enter__(self):
                    return self
                def __exit__(self, *_a):
                    return False

            def _fake_el(t, _acc, low, *_a, **_k):
                # Phase 2b: hamiltonian (with rebuilt g_cart) & atom_states MUST be restored now!
                ham_restored_in_phase2b.append(
                    t.crystal.hamiltonian is not None
                    and t.crystal.hamiltonian.g_cart is not None
                    and t.crystal.atom_states is not None
                )
                assert all(st.tier != "device" for st in low)  # Lever L4-bt: low is waits=True!
                for st in low:
                    captured_low.append(np.asarray(st.materialize_device(consume=True)))
                    st.release()
                return NS(tag="ok")

            mp.setattr("file_io.tangential_store.validate_tangential_model", lambda *_a, **_k: {})
            mp.setattr("file_io.tangential_store.open_tangential_model", lambda *_a, **_k: _FakeIO())
            mp.setattr(
                "file_io.tangential_store.read_tangential_matrix",
                lambda _io, span, **_k: (b_dev[span[0]:span[1]], p2_dev[span[0]:span[1]], None),
            )
            mp.setattr("gw.band_tail_electrons.internal_electron_sigma", _fake_el)

            v_scr_np = np.asarray(v_store.materialize_device(consume=False))
            bt.finish_band_tail(tail, dict(path="dummy", identity={}), None, meta, None, sym=None, mesh_xy=mesh)
            residues_np = [np.asarray(st.materialize_device(consume=True)) for st in tail.residues]
            tail.release_all()

        assert ham_present_during_pull == [False, False, False]
        assert ham_restored_in_phase2b == [True]
        assert len(prefetch_calls) > 0, "Expected prefetch lookahead calls during finish_band_tail"
        if use_disk:
            assert list(sdir.iterdir()) == [], f"Leaked scratch files after release_all(): {list(sdir.iterdir())}"
        return v_scr_np, residues_np, captured_low, pulled_log

    v_h, res_h, low_h, pull_h = _run_mode(False)
    v_d, res_d, low_d, pull_d = _run_mode(True)

    np.testing.assert_allclose(v_d, v_h, atol=1e-12, rtol=1e-12)
    for a, b in zip(res_d, res_h):
        np.testing.assert_allclose(a, b, atol=1e-12 * max(float(np.abs(b).max()), 1.0), rtol=1e-12)
    for a, b in zip(low_d, low_h):
        np.testing.assert_allclose(a, b, atol=1e-12 * max(float(np.abs(b).max()), 1.0), rtol=1e-12)
    for (iq_d, fd, sd, pd), (iq_h, fh, sh, ph) in zip(pull_d, pull_h):
        assert iq_d == iq_h and pd == ph
        np.testing.assert_allclose(fd, fh, atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(sd, sh, atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# 6. Auditor 1 Step 5: rebuild_own_atoms_from_crystal & build_orbital_set_from_crystal parity
# ---------------------------------------------------------------------------

def test_rebuild_own_atoms_and_build_orbital_set_from_crystal_parity(cpu_mesh_2x2):
    """Shared ``band_tail_crystal.rebuild_own_atoms_from_crystal`` and ``build_orbital_set_from_crystal``
    match full ``build_crystal`` on real nonlocal ``fixture_na/WFN.h5`` + ``Na.upf``."""
    from wfn_loader import WfnLoader

    mesh = cpu_mesh_2x2
    wfn = WfnLoader(str(FIXTURES / "fixture_na" / "WFN.h5"), backend="eager")
    sym_full = wfn.symmetry()
    scf = np.asarray(wfn.physical_density_occupations(k="full_bz"), dtype=np.float64)
    rows_k = np.asarray(sym_full.irr_idx_k)
    energy = np.asarray(wfn.energies)[0][rows_k].copy()
    energy[:, -1] += 2.0
    n = int(scf.shape[1])
    top = float(energy[scf > 1e-3].max())
    edge = float(energy[:, -1].min()) - top
    win = np.zeros_like(scf)
    win[:, : min(6, n)] = 1.0
    win *= float(len(scf)) / float(win.sum())

    levels_occ = btc.Levels(energy, energy[:, :n], scf, scf, None, top, edge, energy.shape[1], energy.shape[1], edge)
    levels_win = btc.Levels(energy, energy[:, :n], win, scf, None, top, edge, energy.shape[1], energy.shape[1], edge)
    meta = NS(sys_dim=3, fft_grid=tuple(int(v) for v in wfn.fft_grid))
    config = NS(
        input_dir=str(FIXTURES / "fixture_na"),
        _pseudo_dir=str(FIXTURES / "fixture_na"),
        head=NS(bare_coulomb_cutoff=None, screened_coulomb_cutoff=None),
    )

    base_crys = btc.build_crystal(wfn, meta, config, levels_occ, mesh_xy=mesh, receipt=dict(seconds={}), sym=None, kernel_tol=1e-5)
    ref_crys = btc.build_crystal(wfn, meta, config, levels_win, mesh_xy=mesh, receipt=dict(seconds={}), sym=None, kernel_tol=1e-5)
    blocks_new = None
    sets_rebuilt = atoms_rebuilt = ast_rebuilt = None
    try:
        rebuilt = btc.rebuild_own_atoms_from_crystal(
            base_crys, wfn, config, mesh_xy=mesh, e_ref=top, need_spatial_sym=False,
        )
        assert rebuilt.projectors is base_crys.hamiltonian.projectors
        blocks_new = load_orbital_blocks(
            wfn, energy[:, :n], mesh=mesh, grid=base_crys.grid,
            per_orbital_bytes=16.0 * float(np.prod(base_crys.grid)),
        )
        ham_use = btc.btm.Hamiltonian(
            base_crys.hamiltonian.g_cart, base_crys.hamiltonian.cart,
            base_crys.hamiltonian.v_scf, rebuilt.projectors,
        )
        sets_rebuilt, atoms_rebuilt, ast_rebuilt, _ = btc.build_orbital_set_from_crystal(
            blocks=blocks_new, weights_set=win, energy_use=energy[:, :n], ham=ham_use,
            g_grid=base_crys.g_grid, g_tables=base_crys.g_tables, grid=base_crys.grid,
            long_waves=base_crys.long_waves, e_ref=top, edge_ry=edge, kernel_tol=1e-5,
            mesh_xy=mesh, nk_norm=int(energy.shape[0]), alias_free=rebuilt.alias_free,
            own=rebuilt.own, share=rebuilt.share, index_host=rebuilt.index_host,
            pos_host=rebuilt.pos_host, counts_all=rebuilt.counts_all,
        )
        assert len(sets_rebuilt) == 1 and atoms_rebuilt is not None and ast_rebuilt is not None

        # Theta & constant match ref_crys closely; physical sphere operator B K B^T matches!
        ref_th = np.asarray(ref_crys.sets[0].theta)
        got_th = np.asarray(sets_rebuilt[0].theta)
        np.testing.assert_allclose(got_th, ref_th, rtol=0.0, atol=1e-9 * max(float(np.abs(ref_th).max()), 1.0))

        b_ref, k_ref = np.asarray(ref_crys.atoms.basis), np.asarray(ref_crys.sets[0].kernel)
        b_got, k_got = np.asarray(atoms_rebuilt.basis), np.asarray(sets_rebuilt[0].kernel)
        t_mat = np.swapaxes(b_ref, -1, -2) @ b_got
        k_in_ref = (t_mat[:, None] @ k_got) @ np.swapaxes(t_mat, -1, -2)[:, None]
        np.testing.assert_allclose(k_in_ref, k_ref, rtol=0.0, atol=1e-8 * max(float(np.abs(k_ref).max()), 1.0))
    finally:
        if sets_rebuilt:
            safe_delete(*(a for s in sets_rebuilt for a in (s.theta, s.constant, s.kernel)))
        if atoms_rebuilt is not None:
            safe_delete(atoms_rebuilt.index, atoms_rebuilt.basis, atoms_rebuilt.counts)
        if ast_rebuilt is not None:
            safe_delete(ast_rebuilt.g, ast_rebuilt.fold, ast_rebuilt.c)
        if blocks_new is not None and hasattr(blocks_new, "release_device_cache"):
            blocks_new.release_device_cache()
        base_crys.release()
        ref_crys.release()


# ---------------------------------------------------------------------------
# 7. Lever L7-bt: Dyson-anchored tile caps & BAND_TAIL_TURNED_CEIL >= 4 GiB guardrail
# ---------------------------------------------------------------------------

def test_dyson_anchored_tile_caps_and_turned_ceil_guardrail(monkeypatch):
    """Lever L7-bt: anchoring tile caps to ``dyson_target_bytes`` shrinks r_super/slab/kept
    on 368-at P=16 without cliffing floors, and ``BAND_TAIL_TURNED_CEIL >= 4 GiB`` holds."""
    assert BAND_TAIL_TURNED_CEIL >= (4 << 30), f"Guardrail violation: BAND_TAIL_TURNED_CEIL={BAND_TAIL_TURNED_CEIL}"

    # Simulate 64 GiB GPU budget with 7 GiB Dyson target (368-at P=16 regime).
    from lxkit import memory as _lx_mem
    with monkeypatch.context() as mp:
        mp.setattr("common.gpu_utils.device_budget_bytes", lambda: float(64 << 30))
        mp.setattr(_lx_mem, "run", lambda: {"budget": float(64 << 30)})
        r_un = btf._r_super_cap_bytes(btf._R_SUPER_TILE_BYTES, budget_bytes=None)
        r_an = btf._r_super_cap_bytes(btf._R_SUPER_TILE_BYTES, budget_bytes=btf._quantize_tile_budget_bytes(7e9))
        s_un = btf._plane_slab_cap_bytes(btf._PLANE_SLAB_BYTES, budget_bytes=None)
        s_an = btf._plane_slab_cap_bytes(btf._PLANE_SLAB_BYTES, budget_bytes=btf._quantize_tile_budget_bytes(7e9))
        k_un = btf._kept_tables_cap_bytes(budget_bytes=None)
        k_an = btf._kept_tables_cap_bytes(budget_bytes=btf._quantize_tile_budget_bytes(7e9))

    assert r_an < r_un and r_an >= btf._R_SUPER_TILE_BYTES
    assert s_an < s_un and s_an >= btf._PLANE_SLAB_BYTES
    assert k_an < k_un and k_an > 0

    d_368 = Deck(
        nk=1, n_parent=1, nq=1, ns=1, nb=2000, nb_qp=100, ng=80000, ng_zeta=300000,
        fft=(180, 180, 180), nmu=14720, kgrid=(1, 1, 1), compute_mode="tangential", band_tail_sets=1,
    )
    est_un = band_tail_plan(d_368, 16, budget_bytes=64e9, resident_bytes=0.0)
    est_an = band_tail_plan(d_368, 16, budget_bytes=64e9, resident_bytes=0.0, dyson_target_bytes=7e9)
    assert est_an["r_super_cap_bytes"] < est_un["r_super_cap_bytes"]
    assert est_an["slab_tile_bytes"] < est_un["slab_tile_bytes"]
    assert est_an["s1_hbm_bytes"] < est_un["s1_hbm_bytes"]


# ---------------------------------------------------------------------------
# 8. Critic B1 Regression Tests (P0-1, P1-1, P1-3, P1-4)
# ---------------------------------------------------------------------------

def test_critic_p0_1_host_spill_atom_states_stage2_restore_and_rollback(cpu_mesh_2x2, tmp_path, monkeypatch):
    """Critic P0-1: ``Crystal`` with ``HostSpill``-backed ``AtomStates.(g, fold, c)`` (from forces handoff)
    restores all leaves as live ``jax.Array``s through ``to_host -> to_device_for_pull -> restore_stage2_only``,
    and rolls back restored arrays cleanly if ``restore_tree_from_host`` fails."""
    from common.host_spill import is_host_spill, spill_to_host

    mesh = cpu_mesh_2x2
    p_sz = int(mesh.size)
    grid = (4, 4, 4)
    rep = NamedSharding(mesh, P())
    sh_at2 = NamedSharding(mesh, P(("x", "y"), None))
    sh_at3 = NamedSharding(mesh, P(("x", "y"), None, None))
    sh_at1 = NamedSharding(mesh, P(("x", "y"),))
    rng = np.random.default_rng(801)

    g_np = (rng.standard_normal((p_sz, 2, 3)) + 1j * rng.standard_normal((p_sz, 2, 3))).astype(np.complex128)
    fold_np = rng.standard_normal((p_sz, 3, 2)).astype(np.float64)
    c_np = (rng.standard_normal((p_sz, 3, 2)) + 1j * rng.standard_normal((p_sz, 3, 2))).astype(np.complex128)
    v_scf_np = rng.standard_normal(grid).astype(np.float64)
    idx_np = np.zeros((p_sz, 3), dtype=np.int32)
    bas_np = rng.standard_normal((p_sz, 3, 2)).astype(np.float64)

    g_grid = btf.S2ZetaGrid.from_cutoff(grid, np.eye(3, dtype=np.float64), 3.0, p_sz)
    ham = btc.btm.Hamiltonian(
        g_cart=btc.btm.box_momenta_device(grid, np.eye(3, dtype=np.float64)),
        cart=jax.device_put(jnp.eye(3, dtype=np.float64), rep),
        v_scf=jax.device_put(jnp.asarray(v_scf_np), rep),
        projectors=None,
    )
    atoms = ShardedAtoms(
        index=jax.device_put(jnp.asarray(idx_np), sh_at2),
        basis=jax.device_put(jnp.asarray(bas_np), sh_at3),
        counts=jax.device_put(jnp.full((p_sz,), 3, dtype=jnp.int32), sh_at1),
        n_atoms=p_sz, n_s=3, rank=2, grid=grid,
    )
    # Forces handoff spills AtomStates.(g, fold, c) via HostSpill BEFORE Crystal.to_host().
    ast = btc.btm.AtomStates(
        own=tuple(range(p_sz)),
        g=spill_to_host(jax.device_put(jnp.asarray(g_np), sh_at3), delete=True),
        fold=spill_to_host(jax.device_put(jnp.asarray(fold_np), sh_at3), delete=True),
        c=spill_to_host(jax.device_put(jnp.asarray(c_np), sh_at3), delete=True),
        shift=np.zeros((p_sz,), dtype=np.float64),
        n_r=int(np.prod(grid)),
    )
    assert is_host_spill(ast.g) and is_host_spill(ast.fold) and is_host_spill(ast.c)

    crys = btc.Crystal(
        grid=grid, levels=None, blocks=None, hamiltonian=ham, atoms=atoms, sets=[],
        atom_states=ast, long_waves=1.0, g_grid=g_grid, g_tables=None,
        _cart_host=np.eye(3, dtype=np.float64),
    )
    try:
        crys.to_host(mesh=mesh, scratch_dir=str(tmp_path))
        assert crys.hamiltonian is None and crys.atom_states is None and crys.atoms is None

        crys.to_device_for_pull(mesh)
        assert crys.atoms is not None and isinstance(crys.atoms.basis, jax.Array)
        assert crys.hamiltonian is None and crys.atom_states is None

        # Verify rollback deletes restored ParkedArraySet arrays if HostSpill restore raises.
        deleted_on_rollback: list[jax.Array] = []
        orig_parked_restore = crys._parked_stage2[0][0].restore

        def _spy_restore(*, consume=True):
            arrs = orig_parked_restore(consume=False)
            deleted_on_rollback.extend(arrs)
            return arrs

        with monkeypatch.context() as mp:
            mp.setattr(crys._parked_stage2[0][0], "restore", _spy_restore)
            mp.setattr("common.host_spill.restore_tree_from_host", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom")))
            with pytest.raises(RuntimeError, match="boom"):
                btc._restore_tree_from_parked_set(crys._parked_stage2[0], consume=False)
        assert deleted_on_rollback and all(a.is_deleted() for a in deleted_on_rollback)

        # Now real Stage-2 restore MUST return live jax.Arrays matching originals bit-identically!
        crys.restore_stage2_only(mesh)
        assert crys.hamiltonian is not None and isinstance(crys.hamiltonian.v_scf, jax.Array)
        assert crys.atom_states is not None
        for got, ref in ((crys.atom_states.g, g_np), (crys.atom_states.fold, fold_np), (crys.atom_states.c, c_np)):
            assert isinstance(got, jax.Array) and not is_host_spill(got) and not got.is_deleted()
            np.testing.assert_array_equal(np.asarray(got), ref)
        np.testing.assert_array_equal(np.asarray(crys.hamiltonian.v_scf), v_scf_np)
    finally:
        crys.release()


@pytest.mark.parametrize("fail_after_parts", [0, 1])
def test_critic_p1_1_potentials_make_exception_preserves_cached_odd_and_frees_waves(cpu_mesh_2x2, fail_after_parts):
    """Critic P1-1: exceptions in streaming ``Potentials.make`` MUST NOT delete the globally cached
    ``0.0`` scalar in ``lxkit.placement._cache``, MUST free ``waves``, and MUST allow subsequent calls."""
    mesh = cpu_mesh_2x2
    p_sz = int(mesh.size)
    rng = np.random.default_rng(811 + fail_after_parts)
    grid = (4, 4, 4)
    n_g, n_loc = 16, 4
    n_mu = n_loc * p_sz
    q_crys = np.array([0.0, 0.0, 0.0])
    plan, g_pad, live, cart, _waves_np, paired = _make_sphere_waves(grid, q_crys, n_g, seed=41)
    assert paired

    zeta_np = (rng.standard_normal((1, n_mu, n_g)) + 1j * rng.standard_normal((1, n_mu, n_g))).astype(np.complex128)
    h_np = rng.standard_normal((1, n_mu, n_mu)).astype(np.float64)
    v_np = np.where(live, 1.0, 0.0)
    sh_face = NamedSharding(mesh, bt._FACE)
    rep = NamedSharding(mesh, P())
    h_dev = jax.device_put(jnp.asarray(h_np), sh_face)

    cached_zero = collectives.device_put_process_local_cached(np.float64(0.0), rep)
    assert not cached_zero.is_deleted()

    devs = list(mesh.local_devices)
    should_fail = {"flag": True}
    calls = {"n": 0}
    captured_waves: list = []

    def _fetch(first: int, m: int, bufs: dict):
        if should_fail["flag"] and calls["n"] >= fail_after_parts:
            raise RuntimeError("simulated read failure")
        calls["n"] += 1
        for r_idx, dev in enumerate(devs):
            bufs[dev.id][...] = zeta_np[0, r_idx * n_loc + first : r_idx * n_loc + first + m, :]
        return lambda: None

    def _read_stream(iq: int, take=None, *, rows=None):
        del iq, rows
        return read_rows(mesh, n_mu, n_g, _fetch, take, rows=2)

    _read_stream.takes_parts = True

    pot = bt.Potentials.__new__(bt.Potentials)
    pot.mesh = mesh
    pot.n_q = 1
    pot.q = q_crys[None, :]
    pot.g = g_pad.T[None, :, :]
    pot.live = live[None, :]
    pot.v = v_np[None, :]
    pot._cart = cart
    pot.plan = plan
    pot._position = None
    pot._skip_zero_phase = False
    pot._read = _read_stream
    orig_waves = pot.waves

    def _spy_waves(iq: int):
        w, p = orig_waves(iq)
        captured_waves.append(w)
        return w, p

    pot.waves = _spy_waves

    with pytest.raises(RuntimeError, match="simulated read failure"):
        pot.make(0, h_dev, real=True, sync_odd=True)

    # 1. Global cached 0.0 MUST remain alive and usable!
    assert not cached_zero.is_deleted()
    assert float(cached_zero) == 0.0
    # 2. All waves leaves allocated during the failed make() MUST be deleted!
    assert len(captured_waves) == 1
    w_leaves = [a for a in jax.tree.leaves(captured_waves[0]) if isinstance(a, jax.Array)]
    assert w_leaves and all(a.is_deleted() for a in w_leaves)

    # 3. Subsequent Potentials.make succeeds cleanly using the intact cached 0.0!
    should_fail["flag"] = False
    f_ok, w_ok, p_ok, _odd_ok = pot.make(0, h_dev, real=True, sync_odd=True)
    assert p_ok is True and not f_ok.is_deleted() and not cached_zero.is_deleted()
    safe_delete(f_ok, *jax.tree.leaves(w_ok))


def test_critic_p1_3_uncommitted_host_bytes_no_double_subtraction(cpu_mesh_2x2, tmp_path):
    """Critic P1-3: ``Crystal.park_host_bytes(uncommitted_only=True)`` drops to 0 once arrays are parked,
    and ``ExactProduct._uncommitted_host_bytes()`` drops to 0 once host store slots are committed."""
    mesh = cpu_mesh_2x2
    p_sz = int(mesh.size)
    grid = (4, 4, 4)
    rep = NamedSharding(mesh, P())
    sh_at1 = NamedSharding(mesh, P(("x", "y"),))
    sh_at2 = NamedSharding(mesh, P(("x", "y"), None))
    sh_at3 = NamedSharding(mesh, P(("x", "y"), None, None))
    sh_face = NamedSharding(mesh, bt._FACE)

    ham = btc.btm.Hamiltonian(
        g_cart=btc.btm.box_momenta_device(grid, np.eye(3, dtype=np.float64)),
        cart=jax.device_put(jnp.eye(3, dtype=np.float64), rep),
        v_scf=jax.device_put(jnp.ones(grid, dtype=jnp.float64), rep),
        projectors=None,
    )
    atoms = ShardedAtoms(
        index=jax.device_put(jnp.zeros((p_sz, 2), dtype=jnp.int32), sh_at2),
        basis=jax.device_put(jnp.ones((p_sz, 2, 2), dtype=jnp.float64), sh_at3),
        counts=jax.device_put(jnp.full((p_sz,), 2, dtype=jnp.int32), sh_at1),
        n_atoms=p_sz, n_s=2, rank=2, grid=grid,
    )
    ast = btc.btm.AtomStates(
        own=tuple(range(p_sz)),
        g=jax.device_put(jnp.ones((p_sz, 1, 2), dtype=jnp.complex128), sh_at3),
        fold=jax.device_put(jnp.ones((p_sz, 2, 2), dtype=jnp.float64), sh_at3),
        c=jax.device_put(jnp.ones((p_sz, 2, 2), dtype=jnp.complex128), sh_at3),
        shift=np.zeros((p_sz,), dtype=np.float64), n_r=int(np.prod(grid)),
    )
    crys = btc.Crystal(
        grid=grid, levels=None, blocks=None, hamiltonian=ham, atoms=atoms, sets=[],
        atom_states=ast, long_waves=1.0, g_grid=None, g_tables=None,
        _cart_host=np.eye(3, dtype=np.float64),
    )
    try:
        before_all = crys.park_host_bytes(mesh, uncommitted_only=False)
        before_unc = crys.park_host_bytes(mesh, uncommitted_only=True)
        assert before_unc > 0.0 and before_all >= before_unc

        crys.park_stage2_only(mesh, scratch_dir=str(tmp_path), force_disk=False)
        after_s2_unc = crys.park_host_bytes(mesh, uncommitted_only=True)
        assert after_s2_unc < before_unc  # Stage-2 leaves already committed -> no longer uncommitted!

        crys.to_host(mesh=mesh, scratch_dir=str(tmp_path), force_disk=False)
        assert crys.park_host_bytes(mesh, uncommitted_only=True) == 0.0
        assert crys.park_host_bytes(mesh, uncommitted_only=False) > 0.0
    finally:
        crys.release()

    # ExactProduct._uncommitted_host_bytes: planned before write, 0 once written!
    st_host = allocate_q_store((2, 4, 4), np.complex128, sh_face, tier="host")
    ex = bte.ExactProduct.__new__(bte.ExactProduct)
    ex.mesh = mesh
    ex.stores = [st_host]
    ex.tail = NS(residues=[])
    try:
        planned = float(st_host.nbytes_total()) / float(p_sz)
        assert ex._uncommitted_host_bytes() == pytest.approx(planned)
        blk = jax.device_put(jnp.zeros((2, 4, 4), dtype=jnp.complex128), sh_face)
        st_host.put_device(0, blk, delete=True)
        assert ex._uncommitted_host_bytes() == pytest.approx(0.0)
    finally:
        st_host.release()


@pytest.mark.parametrize("dyson_target", [None, 7e9, 15.17e9, 37.09e9])
def test_critic_p1_4_band_tail_plan_vs_runtime_potentials_tile_budget_alignment(monkeypatch, dyson_target):
    """Critic P1-4: ``band_tail_plan`` and runtime ``btf`` tile caps (``r_super``, ``plane_slab``, ``kept``)
    use the exact same ``band_tail_tile_budget_bytes`` + ``snap=True`` formula with zero drift."""
    from lxkit import memory as _lx_mem
    from gw.stage_inventory import BAND_TAIL_KEPT_FRAC, band_tail_tile_budget_bytes
    from runtime.tiles import static_cap_bytes

    budget = 63.4e9
    d = Deck(
        nk=1, n_parent=1, nq=1, ns=1, nb=2000, nb_qp=100, ng=80000, ng_zeta=430000,
        fft=(180, 180, 180), nmu=14720, kgrid=(1, 1, 1), compute_mode="tangential", band_tail_sets=1,
    )
    est = band_tail_plan(d, 16, budget_bytes=budget, resident_bytes=0.0, dyson_target_bytes=dyson_target)

    with monkeypatch.context() as mp:
        mp.setattr("common.gpu_utils.device_budget_bytes", lambda: float(budget))
        mp.setattr(_lx_mem, "run", lambda: {"budget": float(budget)})
        rt_tb = btf._quantize_tile_budget_bytes(dyson_target)
        assert rt_tb == band_tail_tile_budget_bytes(budget, dyson_target_bytes=dyson_target)

        rt_r_super = btf._r_super_cap_bytes(btf._R_SUPER_TILE_BYTES, budget_bytes=rt_tb)
        rt_slab = btf._plane_slab_cap_bytes(btf._PLANE_SLAB_BYTES, budget_bytes=rt_tb)
        rt_kept = btf._kept_tables_cap_bytes(budget_bytes=rt_tb)

    assert est["r_super_cap_bytes"] == pytest.approx(float(rt_r_super))
    assert est["slab_tile_bytes"] == pytest.approx(min(8.0 * 42.0 * float(180**3), float(rt_slab)))
    eff_tb = budget if rt_tb is None else rt_tb
    plan_kept_cap = float(static_cap_bytes(BAND_TAIL_KEPT_FRAC, floor=1, ceil=1 << 40, snap=True, budget_bytes=eff_tb))
    assert float(rt_kept) == pytest.approx(plan_kept_cap)
