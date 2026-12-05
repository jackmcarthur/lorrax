"""Wave 12 Lane 1 unit tests: PR #30 ABI, P>=16 multi-GPU kills, 9k-band OOM fixes, na_sc QSGW cube."""
from __future__ import annotations

import re
import tempfile
from pathlib import Path
from types import SimpleNamespace

import h5py
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec as P


ROOT = Path(__file__).resolve().parents[1]


def _make_2x2_mesh(*, explicit: bool = False) -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires >= 4 virtual devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    arr = np.array(devs[:4]).reshape(2, 2)
    if explicit:
        return Mesh(arr, ("x", "y"), axis_types=(AxisType.Explicit, AxisType.Explicit))
    return Mesh(arr, ("x", "y"))


# ---------------------------------------------------------------------------
# 1. PR #30 active_gemm C_in != C_out ABI & cusolvermp cap-agreement cache
# ---------------------------------------------------------------------------

def test_pr30_active_gemm_abi_and_dmma_lds128():
    """Verify active_gemm_device_ffi.cc and active_gemm_kernel.h agree 100% on PR #30 16-arg ABI."""
    hdr = (ROOT / "src/ffi/cpp/active_gemm/active_gemm_kernel.h").read_text()
    ffi = (ROOT / "src/ffi/cpp/active_gemm/active_gemm_device_ffi.cc").read_text()

    # PR #30 unaliased C_in vs C_out: every kernel family takes (..., const T* C_in, T* C, ...)
    for fn_name in ("lrx_active_gemm", "lrx_active_gemm_mfma", "lrx_active_gemm_dmma"):
        m = re.search(rf"void\s+{fn_name}\s*\((.*?)\)", hdr, re.S)
        assert m is not None, f"missing {fn_name} in active_gemm_kernel.h"
        params = [p.strip() for p in m.group(1).split(",") if p.strip()]
        assert len(params) == 16, f"{fn_name}: expected 16 PR #30 args, got {len(params)}: {params}"
        assert "C_in" in params[6] and "const" in params[6], f"{fn_name} arg 6 must be const C_in"
        assert params[7].endswith("C") and "const" not in params[7], f"{fn_name} arg 7 must be mutable C"

    # Entry macro forwards all 16 args in matching order
    macro = re.search(r"#define\s+LRX_ACTIVE_GEMM_ENTRY_LB\((.*?)\).*?BODY\((.*?)\)", hdr, re.S)
    assert macro is not None
    fwd_args = [a.strip() for a in macro.group(2).split(",") if a.strip()]
    assert len(fwd_args) == 16, f"LRX_ACTIVE_GEMM_ENTRY_LB forwards {len(fwd_args)} args, want 16"
    assert fwd_args[6] == "C_in" and fwd_args[7] == "C"

    # FFI handler binds C_in as a separate Arg and forwards exact 16-arg launch tuple (&C_in, &C, ..., &read_c)
    args_m = re.search(r"void\*\s+args\[\]\s*=\s*\{(.*?)\};", ffi, re.S)
    assert args_m is not None
    launch_args = [a.strip() for a in args_m.group(1).split(",") if a.strip()]
    assert len(launch_args) == 16, f"launch args[] has {len(launch_args)} entries, want 16"
    assert launch_args[6] == "&C_in" and launch_args[7] == "&C" and launch_args[15] == "&read_c"
    assert "const void* C_in = c_in ? c_in->untyped_data() : C;" in ffi
    assert "int read_c = (c_in && (beta_re != 0.0 || beta_im != 0.0)) ? 1 : 0;" in ffi
    assert "-DLRX_DMMA_STAGES=" in ffi

    # Wave 12 DMMA improvements: non-volatile register-only lrx_dmma + LDS.128 (double2) on As and Bs
    dmma_fn = re.search(r"void\s+lrx_dmma\s*\([^\n]*\)\s*\{(.*?)\n\}", hdr, re.S)
    assert dmma_fn is not None
    assert "asm(" in dmma_fn.group(1) and "asm volatile" not in dmma_fn.group(1)
    k4_block = hdr[hdr.index("lrx_dmma_k4_aos"):hdr.index("lrx_dmma_k4_aos") + 2500]
    assert k4_block.count("reinterpret_cast<const double2*>") >= 2


def test_cusolvermp_batched_solve_lu_caches_cap_agreement():
    """Verify BatchedSolveLuImpl caches agree(cap) per (LuPlan, room_epoch) with no symbol changes."""
    src = (ROOT / "src/ffi/cpp/cusolvermp/batched_solve_lu_ffi.cc").read_text()
    assert "uint64_t agreed_cap_epoch = 0;" in src
    assert "uint64_t agreed_cap = 0;" in src
    assert "getrs_cap_and_epoch(n, nrhs, &cap, &cap_epoch);" in src
    assert "plan->agreed_cap_epoch == cap_epoch" in src
    assert "plan->agreed_cap = cap;" in src
    assert "plan->agreed_cap_epoch = cap_epoch;" in src
    assert 'extern "C" int lrx_lu_getrs_room(' in src
    assert "++lu::room_epoch;" in src


# ---------------------------------------------------------------------------
# 2. Task 2.1: lxkit ordered_psum zero trailing all-reduce + 64 MiB default
# ---------------------------------------------------------------------------

def test_lxkit_ordered_psum_zero_dummy_allreduce_and_64mib_default():
    """Slabbed ordered_psum must emit ZERO trailing all-reduce and stay bit-exact on 4 devices."""
    from lxkit.collectives import DEFAULT_SLAB_BYTES, ordered_psum

    assert DEFAULT_SLAB_BYTES == 64 << 20

    mesh = _make_2x2_mesh(explicit=True)
    # 1x4 mesh for partial-axis ("y", size 4 > 2) slabbed reduction preserving varying "x".
    mesh_1x4 = Mesh(
        np.array(jax.devices()[:4]).reshape(1, 4), ("x", "y"),
        axis_types=(AxisType.Explicit, AxisType.Explicit),
    )
    rng = np.random.default_rng(123)

    # Non-multiple of 4 length (53) forces both loop slabs and tail path with slab_bytes=128.
    raw_c = rng.standard_normal((2, 2, 53)) + 1j * rng.standard_normal((2, 2, 53))
    arr_c = jax.device_put(raw_c, NamedSharding(mesh, P("x", "y")))
    raw_1x4 = raw_c.reshape(1, 4, 53)
    arr_1x4 = jax.device_put(raw_1x4, NamedSharding(mesh_1x4, P("x", "y")))

    @jax.jit
    def full_sum(a):
        return jax.shard_map(
            lambda x: ordered_psum(x, ("x", "y"), slab_bytes=128),
            mesh=mesh, in_specs=P("x", "y"), out_specs=P(), check_vma=True,
        )(a)

    @jax.jit
    def partial_sum(a):
        return jax.shard_map(
            lambda x: ordered_psum(x, "y", slab_bytes=128),
            mesh=mesh_1x4, in_specs=P("x", "y"), out_specs=P("x"), check_vma=True,
        )(a)

    hlo_full = full_sum.lower(arr_c).as_text("hlo")
    hlo_part = partial_sum.lower(arr_1x4).as_text("hlo")
    assert "all-reduce(" not in hlo_full, f"Unexpected trailing all-reduce in full HLO:\n{hlo_full}"
    assert "all-reduce(" not in hlo_part, f"Unexpected trailing all-reduce in partial HLO:\n{hlo_part}"
    assert "all_reduce" not in full_sum.lower(arr_c).as_text()
    assert "all_reduce" not in partial_sum.lower(arr_1x4).as_text()

    got_full = np.asarray(full_sum(arr_c))[0, 0]
    flat = raw_c.reshape(4, 53)
    want_full = flat[0] + flat[1] + flat[2] + flat[3]
    assert got_full.tobytes() == want_full.tobytes()

    got_part = np.asarray(partial_sum(arr_1x4))[0, 0]
    want_part = raw_1x4[0, 0] + raw_1x4[0, 1] + raw_1x4[0, 2] + raw_1x4[0, 3]
    assert got_part.tobytes() == want_part.tobytes()


# ---------------------------------------------------------------------------
# 3. Task 2.2: zeta_mubatch x-local orbit batches & zero-'x'-all_to_all gather
# ---------------------------------------------------------------------------

def test_zeta_mubatch_x_local_eliminates_x_all_to_all_exact_parity():
    """x-local orbit assignment eliminates 2x 'x' all-to-all in _face_slots_to_packed bit-for-bit."""
    from isdf.zeta_mubatch import (
        ZStore,
        _face_slots_to_packed,
        _is_x_local_pfs,
        best_owner_orbit_batches,
        owner_orbit_batches,
    )
    from runtime.padding import padded_axis

    mesh = _make_2x2_mesh(explicit=False)
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    P_ = px * py

    # Build a 2x2 x-shard-contained orbit layout with unequal orbit sizes and per-x-shard pads.
    mu_x = 16
    mu_pad = px * mu_x
    perm = np.broadcast_to(np.arange(mu_pad), (3, mu_pad)).copy()
    active = np.zeros(mu_pad, dtype=bool)
    # x-shard 0 orbits: sizes (4, 3, 2, 1, 2) = 12 active, 4 pads
    # x-shard 1 orbits: sizes (6, 3, 2, 2) = 13 active, 3 pads
    shard_orbits = [(4, 3, 2, 1, 2), (6, 3, 2, 2)]
    for rx, sizes in enumerate(shard_orbits):
        cur = rx * mu_x
        for sz in sizes:
            grp = np.arange(cur, cur + sz)
            active[grp] = True
            perm[1, grp] = np.roll(grp, 1)
            perm[2, grp] = np.roll(grp, -1)
            cur += sz

    plan = SimpleNamespace(
        mesh_xy=mesh,
        n_centroid_packed=mu_pad,
        sym_idx=np.array([0, 1, 2]),
        sym_perm=perm,
        L_table=np.arange(9 * mu_pad).reshape(3, mu_pad, 3),
        layout=SimpleNamespace(axis=SimpleNamespace(active_mask=active)),
    )

    # Verify best_owner_orbit_batches matches exhaustive search over c_target and keeps x-locality.
    for cap in (6, 9, 13):
        best = None
        for c in range(cap, 0, -1):
            cand = owner_orbit_batches(plan, mu_pad, P_, c_target=c)
            if best is not None and cand.c > cap:
                continue
            cost = cand.n_batch * (cand.c + 1)
            if best is None or cost < best[0]:
                best = (cost, cand)
        got = best_owner_orbit_batches(plan, mu_pad, P_, c_max=cap)
        exp = best[1]
        assert (got.c, got.n_batch) == (exp.c, exp.n_batch)
        assert got.mu.tobytes() == exp.mu.tobytes()
        assert got.slot_of_packed.tobytes() == exp.slot_of_packed.tobytes()
        # Every active centroid in x-shard rx must be owned by a rank in row rx.
        for mu_i in np.flatnonzero(active):
            slot = int(got.slot_of_packed[mu_i])
            owner = (slot // got.c) % P_
            assert owner // py == int(mu_i) // mu_x

    # End-to-end host ZStore face-layout read parity vs general 2x 'x' all_to_all.
    mb = best_owner_orbit_batches(plan, mu_pad, P_, c_max=7)
    Q, g_tile, n_Gt = 3, 8, 2
    q_ax = padded_axis(Q, P_, name="q")
    g_ax = padded_axis(n_Gt * g_tile, g_tile, name="g")
    store = ZStore(
        mesh=mesh, q_axis=q_ax, mu_pad=mu_pad, g_axis=g_ax, b=mb.b,
        placement="host", packed_from_slot=mb.slot_of_packed, n_batch=mb.n_batch,
    )
    store._read_layout = "face"
    slots = mb.n_batch * mb.b
    assert _is_x_local_pfs(store._face_host_pfs, px, slots)

    rng = np.random.default_rng(77)
    # Write synthetic batches with distinct values per (q, mu, g).
    ref_full = np.zeros((Q, mu_pad, n_Gt * g_tile), dtype=np.complex128)
    for beta in range(mb.n_batch):
        batch_data = rng.standard_normal((Q, mb.b, n_Gt * g_tile)) + 1j * rng.standard_normal((Q, mb.b, n_Gt * g_tile))
        for j, mu_i in enumerate(mb.mu[beta]):
            if mu_i >= 0:
                ref_full[:, int(mu_i), :] = batch_data[:, j, :]
        rows_dev = jax.device_put(batch_data, NamedSharding(mesh, P(None, ("x", "y"), None)))
        store.write_batch(beta, rows_dev)

    # Check HLO of x_local=True has ZERO all-to-all vs x_local=False having 2 all-to-alls.
    face_in = jax.ShapeDtypeStruct((Q, slots, g_tile), jnp.complex128, sharding=NamedSharding(mesh, P(None, "x", "y")))
    pfs_in = jax.ShapeDtypeStruct((mu_pad,), jnp.int32, sharding=NamedSharding(mesh, P()))
    hlo_local = _face_slots_to_packed(mesh, Q, slots, mu_pad, g_tile, x_local=True).lower(face_in, pfs_in).as_text("hlo")
    hlo_a2a = _face_slots_to_packed(mesh, Q, slots, mu_pad, g_tile, x_local=False).lower(face_in, pfs_in).as_text("hlo")
    assert "all-to-all(" not in hlo_local
    assert hlo_a2a.count("all-to-all(") >= 2

    # Check numerical parity of ZStore.read_tile (x_local=True) against exact reference.
    for t in range(n_Gt):
        got_t = np.asarray(store.read_tile(t))
        want_t = ref_full[:, :, t * g_tile:(t + 1) * g_tile]
        assert got_t.tobytes() == want_t.tobytes()
    store.close()


# ---------------------------------------------------------------------------
# 4. Task 2.3: 2D SUMMA latency-hiding scheduler option on CUDA
# ---------------------------------------------------------------------------

def test_panel_matmul_enables_latency_hiding_scheduler_on_cuda(monkeypatch):
    """_interleaved_kernel enables xla_gpu_enable_latency_hiding_scheduler on multi-panel CUDA only."""
    import distrib_la._panel_matmul as pm

    mesh = _make_2x2_mesh(explicit=False)
    captured = []
    real_jit = pm.jax.jit

    def spy_jit(fn, *args, **kwargs):
        captured.append(kwargs.get("compiler_options"))
        return real_jit(fn, *args, **{k: v for k, v in kwargs.items() if k != "compiler_options"})

    monkeypatch.setattr(pm.jax, "jit", spy_jit)

    # CUDA + p>1 + n_panel>1 -> enables latency hiding scheduler by default
    pm._interleaved_kernel.cache_clear()
    monkeypatch.setattr(pm, "mesh_platform", lambda _m: "CUDA")
    pm._interleaved_kernel(mesh, q=1, m=16, k=16, n=16, width=4)
    assert captured[-1] == {"xla_gpu_enable_latency_hiding_scheduler": True}

    # Explicit compiler_options overrides default (passed as hashable tuple of pairs)
    pm._interleaved_kernel.cache_clear()
    pm._interleaved_kernel(mesh, q=1, m=16, k=16, n=16, width=4, compiler_options=())
    assert captured[-1] == {}

    # ROCm and CPU leave compiler_options None (no RCCL async-collective deadlock)
    for plat in ("ROCM", "CPU"):
        pm._interleaved_kernel.cache_clear()
        monkeypatch.setattr(pm, "mesh_platform", lambda _m, _p=plat: _p)
        pm._interleaved_kernel(mesh, q=1, m=16, k=16, n=16, width=4)
        assert captured[-1] is None
    pm._interleaved_kernel.cache_clear()


# ---------------------------------------------------------------------------
# 5. Task 3.1 + 148-atom live regression fix: gflat_memory_model
# ---------------------------------------------------------------------------

def test_gflat_band_chunk_cap_and_148atom_gtile_recovery():
    """Verify ISDF Fix I1 band_chunk cap at N=9,092 and 148-atom P=16 g_tile recovery."""
    from gw.gflat_memory_model import plan_zeta_route_g, route_g_load_band_chunk
    from runtime.tiles import TILE_BYTES

    # Small deck keeps band_chunk == nb (zero-copy single-chunk path).
    assert route_g_load_band_chunk(n_p=8, nb=128, ns=2, psi_ngkmax=4000, n_ranks=16) == 128

    # 9,092-band 148-atom deck caps band_chunk so chunk + g_chunk <= TILE_BYTES (and <= 2*TILE_BYTES).
    bc_9k = route_g_load_band_chunk(n_p=1, nb=9092, ns=2, psi_ngkmax=250_000, n_ranks=16)
    assert 512 <= bc_9k <= 1200
    assert bc_9k % 16 == 0
    staging_bytes = 2 * 1 * bc_9k * 2 * (250_000 / 16) * 16
    assert staging_bytes <= 2 * TILE_BYTES

    # 148-atom SOC P=16 live regression check: g_tile must stay >= 3000 (not crushed to 544 / 131 tiles!).
    mesh16 = SimpleNamespace(shape={"x": 4, "y": 4}, size=16)
    meta148 = SimpleNamespace(nk_tot=12, nspinor=2, n_rmu=20016, n_rmu_padded=20016, fft_grid=(64, 64, 144))
    plan148 = plan_zeta_route_g(
        meta=meta148, mesh_xy=mesh16, n_q_selected=7, ngkmax=70960,
        psi_ngkmax=120_000, fit_nb=600, n_col=2800, n_s=90,
        n_parent=7, orbit_width=6, factor_on_face=True, budget_gb=36.0,
    )
    assert plan148.g_tile >= 3000, f"g_tile regressed to {plan148.g_tile}"
    assert -(-70960 // plan148.g_tile) <= 24
    assert plan148.band_chunk < 600 and plan148.band_chunk % 16 == 0


# ---------------------------------------------------------------------------
# 6. Task 3.2: ISDF Fix I2 _SpilledParentPsiG trigger/roundtrip + ZStore host RAM guard
# ---------------------------------------------------------------------------

def test_isdf_fix_i2_parent_psi_spill_and_zstore_host_ram_guard():
    """Verify spill trigger at N=9,092 P=16, bit-exact spill/restore, and 0.8*MemAvailable guard."""
    from common.psi_G_store import ParentPsiG
    from gw.gw_init import (
        check_zstore_host_ram,
        should_spill_parent_psi_during_cct,
        spill_parent_psi_g,
    )

    # N=9,092, P=16, 40 GB budget: psi_G=18 GB + CCT/factor=12 GB + faces=4 GB = 34 GB > 30 GB (0.75*40)
    assert should_spill_parent_psi_during_cct(18e9, 12e9, 4e9, 40e9) is True
    # Small deck well under 75% does NOT spill
    assert should_spill_parent_psi_during_cct(1e9, 2e9, 0.5e9, 40e9) is False

    # Spill/restore bit-exact round trip on 4-device mesh
    mesh = _make_2x2_mesh(explicit=False)
    rng = np.random.default_rng(99)
    raw = rng.standard_normal((2, 8, 2, 16)) + 1j * rng.standard_normal((2, 8, 2, 16))
    psi_dev = jax.device_put(raw, NamedSharding(mesh, P(None, None, None, ("x", "y"))))
    parent = ParentPsiG(psi_dev, None, np.zeros((2, 16), np.int32), np.zeros((2, 3)), (0, 8), None)

    spilled = spill_parent_psi_g(parent)
    assert psi_dev.is_deleted()
    restored = spilled.restore()
    assert np.asarray(restored.psi_G).tobytes() == raw.tobytes()
    assert restored.band_range == (0, 8)

    # Host RAM guard at 0.8 * MemAvailable
    warn_hi, msg_hi = check_zstore_host_ram(45e9, avail_bytes_per_rank=50e9)
    assert warn_hi is True and msg_hi is not None and "0.8" in msg_hi or "80%" in msg_hi
    warn_lo, msg_lo = check_zstore_host_ram(30e9, avail_bytes_per_rank=50e9)
    assert warn_lo is False and msg_lo is None


# ---------------------------------------------------------------------------
# 7. Task 3.3: Dipole Fix D2 IBZ-k streaming parity + CLI flags
# ---------------------------------------------------------------------------

def test_dipole_fix_d2_streaming_parity_and_flags(tmp_path, monkeypatch):
    """Verify IBZ-k streamed dipole.h5 matches monolithic write (<1e-13) and CLI caps work."""
    import runtime
    mesh = _make_2x2_mesh(explicit=False)
    monkeypatch.setattr(
        runtime, "initialize_communicator_stack",
        lambda *a, **kw: SimpleNamespace(mesh=mesh),
    )
    from file_io.dipole import DipoleSlabWriter, write_dipole
    from psp.get_dipole_mtxels import (
        _contiguous_k_runs,
        _parallel_transport_outer_bands,
        dipole_ibz_k_tile,
        parse_args,
        should_stream_dipole_k,
        unfold_ibz_k_slice_polar_matrix,
    )
    from symmetry_maps import unfold_file_wedge_polar_matrix

    # Trigger and peak bound at N=9,092, P=16, ngk=250k, nk_ibz=8, nk_full=64, budget=40 GB
    assert should_stream_dipole_k(8, 64, 9092, 2, 250_000, 16, 40e9) is True
    tile_9k = dipole_ibz_k_tile(8, 9092, 2, 250_000, 16, 40e9, max_star_size=8)
    assert tile_9k == 1
    peak_9k = (9092 * 2 * 250_000 * 16 + (1 + 8) * 3 * 9092 * 9092 * 16) / 16
    assert peak_9k <= 16 * (1 << 30)
    # Small deck does NOT trigger streaming
    assert should_stream_dipole_k(4, 16, 64, 2, 2000, 4, 40e9) is False

    # Synthetic symmetry-reduced k-grid with 3 IBZ k-points, non-contiguous stars, and TRS ops.
    nk_red, nk_tot, nb = 3, 7, 6
    # Full-BZ stars deliberately interleaved: IBZ 0 -> [0, 3], IBZ 1 -> [1, 4, 6], IBZ 2 -> [2, 5]
    irr_idx_k = np.array([0, 1, 2, 0, 1, 2, 1], dtype=np.int32)
    # n_sym_spatial = 2 (ops 0,1 unitary; ops 2,3 antiunitary TRS)
    sym_idx_k = np.array([0, 0, 1, 2, 1, 3, 2], dtype=np.int32)
    rot_table = np.array([
        np.eye(3),
        np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]),
        -np.eye(3),
        np.array([[0.0, 1.0, 0.0], [-1.0, 0.0, 0.0], [0.0, 0.0, -1.0]]),
    ], dtype=np.float64)
    sym = SimpleNamespace(
        nk_red=nk_red,
        nk_tot=nk_tot,
        irr_idx_k=irr_idx_k,
        sym_idx_k=sym_idx_k,
        sym_mats_k=np.zeros((4, 3, 3), dtype=np.float64),
        cartesian_action=lambda rows, axial=False, time_odd=True: rot_table[np.asarray(rows, dtype=np.int64)],
    )

    rng = np.random.default_rng(202612)
    # Padded band extent (8 >= nb=6) sharded P(None, None, 'x', 'y')
    nb_pad = 8
    raw_ibz = rng.standard_normal((nk_red, 3, nb_pad, nb_pad)) + 1j * rng.standard_normal((nk_red, 3, nb_pad, nb_pad))
    raw_ibz_dev = jax.device_put(raw_ibz, NamedSharding(mesh, P(None, None, "x", "y")))

    energies = rng.standard_normal((nk_tot, nb))
    attrs = {"nbands": nb, "nk": nk_tot, "skip_vnl": False, "note": "test"}

    # Monolithic reference write
    ref_h5 = tmp_path / "dipole_ref.h5"
    vel_ref = unfold_file_wedge_polar_matrix(sym, raw_ibz_dev)
    write_dipole(ref_h5, vel_ref, energies, mesh=mesh, attrs=attrs)

    # Streamed IBZ k-tile (tile=1) write
    stream_h5 = tmp_path / "dipole_stream.h5"
    with DipoleSlabWriter(stream_h5, nk=nk_tot, nb=nb, mesh=mesh) as writer:
        for k0 in range(nk_red):
            full_rows, unfolded = unfold_ibz_k_slice_polar_matrix(sym, raw_ibz_dev[k0:k0 + 1], [k0])
            for s0, s1, dst_k0 in _contiguous_k_runs(full_rows):
                writer.write_k_slab(unfolded[s0:s1], k_offset=dst_k0, sync=True)
        writer.finalize(energies, attrs=attrs)

    with h5py.File(ref_h5, "r") as f_ref, h5py.File(stream_h5, "r") as f_st:
        diff = np.max(np.abs(f_ref["dipole_cart"][:] - f_st["dipole_cart"][:]))
        assert diff < 1e-13, f"streamed dipole_cart diff={diff}"
        np.testing.assert_array_equal(f_ref["band_energies"][:], f_st["band_energies"][:])
        assert dict(f_ref.attrs) == dict(f_st.attrs)

    # Optional --dipole-band-rows writes leading rows matching full matrix
    rows_h5 = tmp_path / "dipole_rows.h5"
    write_dipole(rows_h5, vel_ref, energies, mesh=mesh, attrs=attrs, nb_rows=3)
    with h5py.File(ref_h5, "r") as f_ref, h5py.File(rows_h5, "r") as f_row:
        assert f_row["dipole_cart"].shape == (3, nk_tot, 3, nb)
        assert int(f_row.attrs["dipole_band_rows"]) == 3
        np.testing.assert_allclose(f_row["dipole_cart"][:], f_ref["dipole_cart"][:, :, :3, :], atol=1e-15)

    # CLI flags: --dipole-band-rows and protected-band --parallel-transport-bands
    parser, args = parse_args([
        "-i", "dummy.in", "--dipole-band-rows", "128",
        "--parallel-transport-out", str(tmp_path / "pt.h5"),
        "--parallel-transport-bands", "256",
    ])
    assert args.dipole_band_rows == 128
    wfn_stub = SimpleNamespace(nbands=9092, kgrid=np.array([4, 4, 4]))
    nb_eff, head_nb = _parallel_transport_outer_bands(args, wfn_stub, 9092, parser)
    assert (nb_eff, head_nb) == (9092, 9092)
    assert args.parallel_transport_sweep_bands == 256
    assert args.parallel_transport_head_bands == 256


# ---------------------------------------------------------------------------
# 8. Task 3.4: na_sc sharded sigma_xc_qsgw_kij_ev collective SlabIO write
# ---------------------------------------------------------------------------

def test_na_sc_write_qsgw_sigma_cube_sharded_slabio(tmp_path):
    """write_qsgw_sigma_cube writes P(None,'x','y')-sharded sigma_xc_qsgw_kij_ev via SlabIO."""
    from file_io.kin_ion import (
        IRR_IDX_DATASET,
        K_STORAGE_ATTR,
        K_STORAGE_IBZ,
        K_STORAGE_VERSION,
        K_STORAGE_VERSION_ATTR,
        N_SYM_SPATIAL_ATTR,
        SYM_IDX_DATASET,
    )
    from file_io.sigma_output import append_qsgw_datasets_h5
    from gw.qsgw_utils import RYD_TO_EV, write_qsgw_sigma_cube

    mesh = _make_2x2_mesh(explicit=False)
    nk_full, nk_irr, nb, nb_pad = 4, 2, 6, 8
    irr_idx = np.array([0, 1, 0, 1], dtype=np.int32)
    sym_idx = np.array([0, 0, 1, 2], dtype=np.int32)  # n_sym_spatial=2: k=2 unitary, k=3 TRS

    rng = np.random.default_rng(31415)
    base_irr = rng.standard_normal((nk_irr, nb, nb)) + 1j * rng.standard_normal((nk_irr, nb, nb))
    # Build star-consistent full-BZ cube (k=0,2 share star 0; k=1,3 share star 1 with TRS conj)
    full_ry = np.zeros((nk_full, nb, nb), dtype=np.complex128)
    full_ry[0] = base_irr[0]
    full_ry[2] = base_irr[0]
    full_ry[1] = base_irr[1]
    full_ry[3] = np.conj(base_irr[1])

    padded_ry = np.zeros((nk_full, nb_pad, nb_pad), dtype=np.complex128)
    padded_ry[:, :nb, :nb] = full_ry
    sharded_ry = jax.device_put(padded_ry, NamedSharding(mesh, P(None, "x", "y")))

    def _seed_sigma_h5(path: Path):
        with h5py.File(path, "w") as h5:
            ds = h5.create_dataset("sigma_sx_kij_ev", data=np.zeros((nk_irr, nb, nb), dtype=np.complex128))
            ds.attrs[K_STORAGE_ATTR] = K_STORAGE_IBZ
            ds.attrs[K_STORAGE_VERSION_ATTR] = K_STORAGE_VERSION
            ds.attrs[N_SYM_SPATIAL_ATTR] = 2
            h5.create_dataset(IRR_IDX_DATASET, data=irr_idx)
            h5.create_dataset(SYM_IDX_DATASET, data=sym_idx)

    ref_path = tmp_path / "sigma_ref.h5"
    sh_path = tmp_path / "sigma_sharded.h5"
    _seed_sigma_h5(ref_path)
    _seed_sigma_h5(sh_path)

    append_qsgw_datasets_h5(ref_path, {"sigma_xc_qsgw_kij_ev": RYD_TO_EV * full_ry})
    cfg = SimpleNamespace(write_qsgw_datasets=True)
    wrote = write_qsgw_sigma_cube(str(sh_path), sharded_ry, config=cfg, print_fn=None)
    assert wrote is True

    with h5py.File(ref_path, "r") as f_ref, h5py.File(sh_path, "r") as f_sh:
        assert "sigma_xc_qsgw_kij_ev" in f_sh
        assert f_sh["sigma_xc_qsgw_kij_ev"].shape == (nk_irr, nb, nb)
        np.testing.assert_allclose(
            f_sh["sigma_xc_qsgw_kij_ev"][:], f_ref["sigma_xc_qsgw_kij_ev"][:], atol=1e-13
        )
        assert f_sh["sigma_xc_qsgw_kij_ev"].attrs[K_STORAGE_ATTR] == K_STORAGE_IBZ
