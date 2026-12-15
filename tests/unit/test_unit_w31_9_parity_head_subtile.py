"""Wave 31.9 Feynman Closure F2 unit tests: subtile_stream, qsgw_head, padded-band parity, ArtifactIdentity, memory_plan, MPA/QDiskSpill."""
from __future__ import annotations

import inspect
import time
from types import SimpleNamespace
import warnings

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest


def _mesh_2x2() -> Mesh:
    devs = jax.devices()
    assert len(devs) >= 4, f"Need >= 4 devices (set XLA_FLAGS=--xla_force_host_platform_device_count=4), got {len(devs)}"
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


# ===========================================================================
# 1. P0 subtile_stream: ZERO _lx_mem.room() calls inside jit / shard_map
# ===========================================================================


def test_w31_9_subtile_stream_no_room_in_trace_and_budget_buckets(monkeypatch):
    from common.collectives import device_put_process_local
    from gw import subtile_stream as ss
    from lxkit import memory as lx_mem

    # Poison lxkit.memory.room() — MUST NEVER be called by _slab_gather_temp_cap_bytes or gather programs!
    def _forbid_room(*args, **kwargs):
        raise AssertionError("lxkit.memory.room() MUST NEVER be called inside jit/shard_map!")

    monkeypatch.setattr(lx_mem, "room", _forbid_room)

    # Budget quantization buckets: {512 MiB, 1 GiB, 2 GiB} + fallback to 512 MiB when unset.
    monkeypatch.setattr(lx_mem, "run", lambda: {})
    assert ss._slab_gather_temp_cap_bytes() == (512 << 20)
    assert ss._slab_gather_temp_cap_bytes(1e9) == (512 << 20)
    assert ss._slab_gather_temp_cap_bytes(48.99e9) == (1024 << 20)
    assert ss._slab_gather_temp_cap_bytes(64e9) == (1024 << 20)
    assert ss._slab_gather_temp_cap_bytes(120e9) == (2048 << 20)

    monkeypatch.setattr(lx_mem, "run", lambda: {"budget": 66.35e9})
    assert ss._slab_gather_temp_cap_bytes() == (1024 << 20)
    monkeypatch.setattr(lx_mem, "run", lambda: {"budget": 140e9})
    assert ss._slab_gather_temp_cap_bytes() == (2048 << 20)

    # Execute band_complete, projection_complete, and green_operand_program under poisoned room().
    mesh = _mesh_2x2()
    rng = np.random.default_rng(31901)
    nk, nb, ns, n_mu = 3, 6, 2, 8
    psi_np = rng.normal(size=(nk, nb, ns, n_mu)) + 1j * rng.normal(size=(nk, nb, ns, n_mu))
    psi_nmu = device_put_process_local(psi_np, NamedSharding(mesh, P(None, "x", None, "y")))

    ss._band_complete_left_nmu_program.cache_clear()
    ss._projection_complete_1x_program.cache_clear()
    ss._green_operand_program_impl.cache_clear()
    try:
        rows, cols = ss.band_complete(None, psi_nmu, mesh, input_layout="face")
        np.testing.assert_allclose(np.asarray(rows), psi_np.transpose(0, 2, 3, 1), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(np.asarray(cols), psi_np, rtol=1e-14, atol=1e-14)

        pl, pr = ss.projection_complete(psi_nmu, None, mesh, input_layout="face")
        np.testing.assert_allclose(np.asarray(pl), psi_np, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(np.asarray(pr), psi_np.transpose(0, 2, 3, 1), rtol=1e-14, atol=1e-14)

        gl, gr = ss.green_operand_program(mesh, "axis", conj_on_load=True)(psi_nmu, psi_nmu)
        np.testing.assert_allclose(np.asarray(gl), psi_np.transpose(0, 3, 2, 1), rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(
            np.asarray(gr), psi_np.swapaxes(2, 3).reshape(nk, nb, ns * n_mu), rtol=1e-14, atol=1e-14,
        )
    finally:
        ss._band_complete_left_nmu_program.cache_clear()
        ss._projection_complete_1x_program.cache_clear()
        ss._green_operand_program_impl.cache_clear()


# ===========================================================================
# 2. P0 qsgw_head: vectorized multiplets, sparse static operands, metal
#    parents_only parity, k_block HBM scan, and latent None deref fix
# ===========================================================================


def _ref_degenerate_multiplet_groups(energies_kn, nb_storage: int, tol_ry: float):
    """Exact copy of the legacy O(N_k * N_b^2 * |g|) algorithm as reference oracle."""
    e = np.asarray(energies_kn, dtype=np.float64)
    nk, nb_l = e.shape
    nb_s = int(nb_storage)
    gid = np.empty((nk, nb_s), dtype=np.int32)
    inv_cnt = np.ones((nk, nb_s), dtype=np.float64)
    all_groups = []
    max_span = 0
    for k in range(nk):
        used = [False] * nb_l
        k_groups = []
        g_idx = 0
        for i in range(nb_l):
            if used[i]:
                continue
            grp = [i]
            used[i] = True
            changed = True
            while changed:
                changed = False
                for j in range(nb_l):
                    if not used[j] and any(abs(e[k, j] - e[k, m]) < tol_ry for m in grp):
                        grp.append(j)
                        used[j] = True
                        changed = True
            grp.sort()
            k_groups.append(grp)
            inv_d = 1.0 / float(len(grp))
            if len(grp) > 1:
                span = grp[-1] - grp[0]
                if span > max_span:
                    max_span = span
            for m in grp:
                gid[k, m] = g_idx
                inv_cnt[k, m] = inv_d
            g_idx += 1
        for b in range(nb_l, nb_s):
            gid[k, b] = g_idx
            g_idx += 1
        all_groups.append(k_groups)
    return gid, inv_cnt, all_groups, max_span


def test_w31_9_qsgw_head_vectorized_multiplets_and_sparse_surface():
    from gw import qsgw_head as qh

    tol = 1e-5
    # 2a: sorted + chain-transitive + unsorted/shuffled rows + padding
    e_sorted = np.array([
        [0.0, 0.7 * tol, 1.4 * tol, 0.2, 0.2 + 0.5 * tol, 0.5],
        [0.1, 0.3, 0.6, 0.9, 1.2, 1.5],
        [-0.5, -0.5, -0.5, 0.0, 0.0 + 0.9 * tol, 0.0 + 1.8 * tol],
    ], dtype=np.float64)
    perm = np.array([4, 0, 5, 2, 1, 3])
    e_unsorted = e_sorted[:, perm].copy()

    for label, e_in in (("sorted", e_sorted), ("unsorted", e_unsorted)):
        ref_g, ref_ic, ref_grps, ref_span = _ref_degenerate_multiplet_groups(e_in, nb_storage=8, tol_ry=tol)
        got_g, got_ic, got_grps, got_span = qh._degenerate_multiplet_groups(
            e_in, nb_storage=8, tol_ry=tol, include_singletons=True,
        )
        np.testing.assert_array_equal(got_g, ref_g, err_msg=f"{label}: gid mismatch")
        np.testing.assert_allclose(got_ic, ref_ic, rtol=0.0, atol=0.0, err_msg=f"{label}: inv_cnt mismatch")
        assert got_grps == ref_grps, f"{label}: groups mismatch"
        assert got_span == ref_span, f"{label}: max_span mismatch"

        # Default (include_singletons=False) keeps exact gid, inv_cnt, max_span and only non-trivial groups
        got_g2, got_ic2, got_multi, got_span2 = qh._degenerate_multiplet_groups(e_in, nb_storage=8, tol_ry=tol)
        np.testing.assert_array_equal(got_g2, ref_g)
        np.testing.assert_allclose(got_ic2, ref_ic, rtol=0.0, atol=0.0)
        assert got_span2 == ref_span
        assert got_multi == [[g for g in kg if len(g) > 1] for kg in ref_grps]

    # Speed check on Fe 20^3 scale (nk=8000, nb=100): must finish well under 1s (was ~25s!)
    rng = np.random.default_rng(31902)
    e_fe = np.cumsum(rng.uniform(0.005, 0.02, size=(8000, 100)), axis=1)
    e_fe[:, 10:13] = e_fe[:, 10:11]  # inject exact 3-fold degenerate multiplets
    t0 = time.perf_counter()
    gid_fe, inv_fe, _, span_fe = qh._degenerate_multiplet_groups(e_fe, nb_storage=104, tol_ry=1e-6)
    elapsed = time.perf_counter() - t0
    assert elapsed < 1.0, f"Fe 20^3 multiplet grouping too slow: {elapsed:.3f} s"
    assert span_fe >= 2
    assert gid_fe.shape == (8000, 104)
    np.testing.assert_allclose(inv_fe[:, 10:13], 1.0 / 3.0)

    # 2b: _static_surface_operands sparse np.add.at matches dense einsum("cr,pr,rn->cpn")
    n_full, n_parent, n_class, nb_full, nb_log = 64, 10, 6, 8, 6
    class_of_row = rng.integers(0, n_class, size=n_full, dtype=np.int32)
    irr_idx = rng.integers(0, n_parent, size=n_full, dtype=np.int32)
    surface = rng.uniform(0.0, 1.0, size=(n_full, nb_log))
    surface[rng.random(surface.shape) < 0.7] = 0.0

    classes_stub = SimpleNamespace(
        class_of_row=class_of_row,
        ops=np.arange(n_class, dtype=np.int32),
        local_perm=np.zeros((n_class, 4), dtype=np.int32),
    )
    plan_stub = SimpleNamespace(
        n_full=n_full,
        n_parent=n_parent,
        irr_idx=irr_idx,
        operation_classes=lambda: classes_stub,
    )
    parent_carrier = SimpleNamespace(
        layout="face",
        psi_mun=None,
        psi_nmu=np.zeros((n_parent, nb_full, 1, 4), dtype=np.complex128),
        enk=np.zeros((n_parent, nb_full), dtype=np.float64),
        occ=np.zeros((n_parent, nb_full), dtype=np.float64),
        plan=plan_stub,
    )
    wfns_stub = SimpleNamespace(
        layout="face",
        psi_mun=None,
        psi_nmu=None,
        green_parent=parent_carrier,
        slices=SimpleNamespace(b0=0, b4=nb_full),
    )
    _, got_w, _, _ = qh._static_surface_operands(wfns_stub, surface, nb_logical=nb_log)

    w_pad = np.zeros((n_full, nb_full), dtype=np.float64)
    w_pad[:, :nb_log] = surface
    m_c = (class_of_row[None, :] == np.arange(n_class)[:, None]).astype(np.float64)
    m_p = (irr_idx[None, :] == np.arange(n_parent)[:, None]).astype(np.float64)
    ref_w = np.einsum("cr,pr,rn->cpn", m_c, m_p, w_pad)
    np.testing.assert_allclose(got_w, ref_w, rtol=1e-14, atol=1e-14)


def test_w31_9_qsgw_head_metal_parents_only_parity(monkeypatch):
    """Metallic parents_only path matches full-BZ for D, FermiSurfaceIntraband, S(z), and Y/Z wings."""
    from common.collectives import device_put_process_local
    from gw import qsgw_head as qh

    mesh = _mesh_2x2()
    rng = np.random.default_rng(31903)

    # Synthetic 6-kpoint star with 2 parents, 2 unitary ops (I, C2z) and 2 antiunitary ops (TR, TR*C2z).
    # Parent 0 -> k=0 (op 0: I), k=1 (op 2: TR = antiunitary -I on polar time-odd v)
    # Parent 1 -> k=2 (op 0: I), k=3 (op 1: C2z unitary diag(-1,-1,1))
    # Plus parent 1 -> k=4 (op 3: TR*C2z antiunitary diag(1,1,-1)), k=5 (op 2: TR)
    n_parent = 2
    nk_tot = 6
    irr_idx = np.array([0, 0, 1, 1, 1, 1], dtype=np.int64)
    # nss = 2: ops 0,1 unitary; ops 2,3 antiunitary
    nss = 2
    sym_idx = np.array([0, 2, 0, 1, 3, 2], dtype=np.int64)
    parent_rows = np.array([0, 2], dtype=np.int64)

    # Polar time-odd Cartesian matrices R_op:
    # op 0 (I): +I
    # op 1 (C2z): diag(-1, -1, 1)
    # op 2 (TR): -I  (velocity is time-odd!)
    # op 3 (TR*C2z): diag(1, 1, -1)
    R_table = np.array([
        np.eye(3),
        np.diag([-1.0, -1.0, 1.0]),
        -np.eye(3),
        np.diag([1.0, 1.0, -1.0]),
    ], dtype=np.float64)

    n_mu = 4
    # Orbit-grouped centroid permutations stay within each mu-shard ([0,1] on shard 0, [2,3] on shard 1);
    # OperationClasses.local_perm stores shard-local indices in [0, mu_loc).
    global_perm_table = np.array([
        [0, 1, 2, 3],
        [1, 0, 3, 2],
        [0, 1, 2, 3],
        [1, 0, 3, 2],
    ], dtype=np.int32)
    perm_table = global_perm_table % (n_mu // 2)

    class _FakeSym:
        def __init__(self):
            self.kirr_fullids = parent_rows
            self.irrbz_k_idx = irr_idx
            self.irr_idx_k = irr_idx
            self.sym_idx = sym_idx
            self.sym_idx_k = sym_idx
            self.sym_mats_k = np.zeros((2 * nss, 3, 3), dtype=np.int32)
            self.nss = nss
            self.nk_tot = nk_tot
            self.nk_red = n_parent
            self.trs_allowed = True

        def cartesian_action(self, ops, *, axial=False, time_odd=True):
            ops_arr = np.asarray(ops, dtype=np.int64)
            return R_table[ops_arr]

    sym = _FakeSym()
    uniq_ops = np.array([0, 1, 2, 3], dtype=np.int32)
    counts = np.zeros((4, n_parent), dtype=np.int64)
    for k in range(nk_tot):
        counts[int(sym_idx[k]), int(irr_idx[k])] += 1
    classes_obj = SimpleNamespace(
        ops=uniq_ops,
        antiunitary=(uniq_ops >= nss),
        counts=counts,
        parent_rows=parent_rows,
        class_of_row=sym_idx.astype(np.int32),
        local_perm=perm_table,
    )
    plan_obj = SimpleNamespace(
        n_full=nk_tot,
        n_parent=n_parent,
        irr_idx=irr_idx,
        sym_idx=sym_idx,
        sym=sym,
        operation_classes=lambda: classes_obj,
    )

    nb = 4
    ns = 1
    # Star-invariant metallic energies (with a 2-fold degeneracy at bands 1,2!), occupations, surface weights
    e_p = np.array([
        [-0.30, 0.02, 0.02, 0.45],
        [-0.25, -0.01, 0.05, 0.50],
    ], dtype=np.float64)
    f_p = np.array([
        [1.0, 0.55, 0.55, 0.0],
        [1.0, 0.70, 0.25, 0.0],
    ], dtype=np.float64)
    s_p = np.array([
        [0.0, 1.2, 1.2, 0.0],
        [0.0, 0.9, 0.8, 0.0],
    ], dtype=np.float64)
    e_full = e_p[irr_idx]
    f_full = f_p[irr_idx]
    s_full = s_p[irr_idx]

    # Parent Hermitian velocity matrices (3, n_parent, nb, nb)
    A = rng.normal(size=(3, n_parent, nb, nb)) + 1j * rng.normal(size=(3, n_parent, nb, nb))
    v_p_np = 0.5 * (A + np.conj(np.swapaxes(A, -1, -2)))
    # Unfold velocity to full BZ via exact polar time-odd + antiunitary rule:
    # v^(k)_a = sum_c R_{k,ac} (conj(v^(p)_c) if anti[k] else v^(p)_c)
    v_full_np = np.empty((3, nk_tot, nb, nb), dtype=np.complex128)
    for k in range(nk_tot):
        p = int(irr_idx[k])
        op = int(sym_idx[k])
        R = R_table[op]
        src = np.conj(v_p_np[:, p]) if (op >= nss) else v_p_np[:, p]
        v_full_np[:, k] = np.einsum("ac,cmn->amn", R, src)

    # Parent wavefunctions psi_nmu (n_parent, nb, ns, n_mu) and exact full-BZ unfold
    psi_p_np = rng.normal(size=(n_parent, nb, ns, n_mu)) + 1j * rng.normal(size=(n_parent, nb, ns, n_mu))
    psi_full_np = np.empty((nk_tot, nb, ns, n_mu), dtype=np.complex128)
    for k in range(nk_tot):
        p = int(irr_idx[k])
        op = int(sym_idx[k])
        perm_mu = global_perm_table[op]
        val = psi_p_np[p, :, :, :][:, :, perm_mu]
        psi_full_np[k] = np.conj(val) if (op >= nss) else val

    # Cubic reciprocal lattice -> isotropic mini-BZ moment Q invariant under all R_table ops
    bvec = np.eye(3, dtype=np.float64) * 2.0 * np.pi
    kgrid = np.array([2, 2, 2], dtype=np.int32)
    Q_iso = qh._cached_minibz_coulomb_moment(bvec, kgrid, is_2d=False)

    # Verify _can_use_parent_only_dft_head accepts star-invariant metal and rejects non-invariant surface/Q
    v_p_dev = device_put_process_local(v_p_np, NamedSharding(mesh, P(None, None, "x", "y")))
    v_full_dev = device_put_process_local(v_full_np, NamedSharding(mesh, P(None, None, "x", "y")))
    psi_p_dev = device_put_process_local(psi_p_np, NamedSharding(mesh, P(None, "x", None, "y")))
    psi_full_dev = device_put_process_local(psi_full_np, NamedSharding(mesh, P(None, "x", None, "y")))

    slices = SimpleNamespace(b0=0, b4=nb)
    parent_carrier = SimpleNamespace(
        layout="face", psi_mun=None, psi_nmu=psi_p_dev,
        enk=e_p, occ=f_p, plan=plan_obj,
    )
    wfns_parents = SimpleNamespace(
        layout="face", psi_mun=None, psi_nmu=None,
        enk=e_full, occ=f_full, green_parent=parent_carrier, slices=slices,
    )
    wfns_full = SimpleNamespace(
        layout="face", psi_mun=None, psi_nmu=psi_full_dev,
        enk=e_full, occ=f_full, green_parent=None, slices=slices,
    )
    wfn_stub = SimpleNamespace(symmetry=lambda: sym)
    occ_state = SimpleNamespace(mu_ry=0.02, f_kn=f_full, occ_hash="test")

    ctx_ok = qh._can_use_parent_only_dft_head(
        wfns_parents, wfn=wfn_stub, occupation_state=occ_state,
        energies=e_full, occupations=f_full, surface=s_full, coulomb_moment=Q_iso,
    )
    assert ctx_ok is not None
    assert np.array_equal(ctx_ok[1], parent_rows)

    # Non-star-invariant surface -> rejected cleanly
    s_bad = s_full.copy()
    s_bad[1, 1] += 0.5
    assert qh._can_use_parent_only_dft_head(
        wfns_parents, wfn=wfn_stub, occupation_state=occ_state,
        energies=e_full, occupations=f_full, surface=s_bad, coulomb_moment=Q_iso,
    ) is None

    # Non-invariant Q (breaks C2z: off-diagonal x-z) -> rejected cleanly
    Q_bad = Q_iso.copy()
    Q_bad[0, 2] = Q_bad[2, 0] = 0.25
    assert qh._can_use_parent_only_dft_head(
        wfns_parents, wfn=wfn_stub, occupation_state=occ_state,
        energies=e_full, occupations=f_full, surface=s_full, coulomb_moment=Q_bad,
    ) is None

    # Compare full-BZ vs parents_only for metal_intraband_model, head_s_tensor_sharded, head_wings_sharded!
    # 1) With real Fibonacci-sphere minibz_coulomb_moment (O(2e-5) quadrature noise across rotations):
    cell_vol = 40.0
    omegas = np.array([0.0 + 0.0j, 0.1 + 0.2j, 0.0 + 0.5j], dtype=np.complex128)
    eta = 0.05

    D_full, atoms_full, split_full = qh.metal_intraband_model(
        v_full_dev, s_full, e_full, mesh=mesh, nb_logical=nb,
        cell_volume=cell_vol, nk_tot=nk_tot, nspin=1, nspinor=1,
        bvec_cart=bvec, kgrid=kgrid, is_2d=False,
    )
    D_par, atoms_par, split_par = qh.metal_intraband_model(
        v_p_dev, s_p, e_p, mesh=mesh, nb_logical=nb,
        cell_volume=cell_vol, nk_tot=nk_tot, nspin=1, nspinor=1,
        bvec_cart=bvec, kgrid=kgrid, is_2d=False,
        star_sym=sym, full_surface_weight_kn=s_full,
    )
    np.testing.assert_allclose(D_par, D_full, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(atoms_par.physical_drude, atoms_full.physical_drude, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(atoms_par.dos, atoms_full.dos, rtol=1e-13, atol=1e-13)
    assert atoms_par.moment_error < 1e-11

    S_full = qh.head_s_tensor_sharded(
        v_full_dev, e_full, f_full, omegas, mesh=mesh, nb_logical=nb,
        cell_volume=cell_vol, nk_tot=nk_tot, nspin=1, nspinor=1, eta_ry=eta,
        surface_weight_kn=s_full, pair_split=split_full, drude_tensor=D_full,
    )
    S_par = qh.head_s_tensor_sharded(
        v_p_dev, e_p, f_p, omegas, mesh=mesh, nb_logical=nb,
        cell_volume=cell_vol, nk_tot=nk_tot, nspin=1, nspinor=1, eta_ry=eta,
        surface_weight_kn=s_p, pair_split=split_par, drude_tensor=D_par,
        star_sym=sym,
    )
    np.testing.assert_allclose(np.asarray(S_par), np.asarray(S_full), rtol=1e-6, atol=1e-5)

    Y_full, Z_full = qh.head_wings_sharded(
        v_full_dev, wfns_full, e_full, f_full, omegas, mesh=mesh, nb_logical=nb,
        nk_tot=nk_tot, nspin=1, nspinor=1, eta_ry=eta,
        surface_weight_kn=s_full, pair_split=split_full,
    )
    Y_par, Z_par = qh.head_wings_sharded(
        v_p_dev, wfns_parents, e_p, f_p, omegas, mesh=mesh, nb_logical=nb,
        nk_tot=nk_tot, nspin=1, nspinor=1, eta_ry=eta,
        surface_weight_kn=s_p, pair_split=split_par,
        v_is_parent_indexed=True,
    )
    np.testing.assert_allclose(np.asarray(Y_par), np.asarray(Y_full), rtol=5e-5, atol=5e-5)
    np.testing.assert_allclose(np.asarray(Z_par), np.asarray(Z_full), rtol=5e-5, atol=5e-5)

    # 2) With exact symmetry-invariant Q: exact machine-precision (1e-12) parity across D, S, Y, Z!
    monkeypatch.setattr(qh, "_cached_minibz_coulomb_moment", lambda *a, **kw: np.eye(3, dtype=np.float64) * 0.4287)
    D_f2, atoms_f2, sp_f2 = qh.metal_intraband_model(
        v_full_dev, s_full, e_full, mesh=mesh, nb_logical=nb,
        cell_volume=cell_vol, nk_tot=nk_tot, nspin=1, nspinor=1,
        bvec_cart=bvec, kgrid=kgrid, is_2d=False,
    )
    D_p2, atoms_p2, sp_p2 = qh.metal_intraband_model(
        v_p_dev, s_p, e_p, mesh=mesh, nb_logical=nb,
        cell_volume=cell_vol, nk_tot=nk_tot, nspin=1, nspinor=1,
        bvec_cart=bvec, kgrid=kgrid, is_2d=False,
        star_sym=sym, full_surface_weight_kn=s_full,
    )
    np.testing.assert_allclose(D_p2, D_f2, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(atoms_p2.physical_drude, atoms_f2.physical_drude, rtol=1e-13, atol=1e-13)
    S_f2 = qh.head_s_tensor_sharded(
        v_full_dev, e_full, f_full, omegas, mesh=mesh, nb_logical=nb,
        cell_volume=cell_vol, nk_tot=nk_tot, nspin=1, nspinor=1, eta_ry=eta,
        surface_weight_kn=s_full, pair_split=sp_f2, drude_tensor=D_f2,
    )
    S_p2 = qh.head_s_tensor_sharded(
        v_p_dev, e_p, f_p, omegas, mesh=mesh, nb_logical=nb,
        cell_volume=cell_vol, nk_tot=nk_tot, nspin=1, nspinor=1, eta_ry=eta,
        surface_weight_kn=s_p, pair_split=sp_p2, drude_tensor=D_p2,
        star_sym=sym,
    )
    np.testing.assert_allclose(np.asarray(S_p2), np.asarray(S_f2), rtol=1e-12, atol=1e-12)
    Y_f2, Z_f2 = qh.head_wings_sharded(
        v_full_dev, wfns_full, e_full, f_full, omegas, mesh=mesh, nb_logical=nb,
        nk_tot=nk_tot, nspin=1, nspinor=1, eta_ry=eta,
        surface_weight_kn=s_full, pair_split=sp_f2,
    )
    Y_p2, Z_p2 = qh.head_wings_sharded(
        v_p_dev, wfns_parents, e_p, f_p, omegas, mesh=mesh, nb_logical=nb,
        nk_tot=nk_tot, nspin=1, nspinor=1, eta_ry=eta,
        surface_weight_kn=s_p, pair_split=sp_p2,
        v_is_parent_indexed=True,
    )
    np.testing.assert_allclose(np.asarray(Y_p2), np.asarray(Y_f2), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(Z_p2), np.asarray(Z_f2), rtol=1e-12, atol=1e-12)


def test_w31_9_qsgw_head_wing_kblock_and_none_deref_fix(monkeypatch):
    """2d: k_block < nk scan matches unchunked parity (metal + insulator), and share_yz_ring=False + anti + same_end has no None deref."""
    from common.collectives import device_put_process_local
    from gw import qsgw_head as qh

    mesh = _mesh_2x2()
    rng = np.random.default_rng(31904)
    nk, nb, ns, n_mu = 5, 4, 1, 4
    A = rng.normal(size=(3, nk, nb, nb)) + 1j * rng.normal(size=(3, nk, nb, nb))
    v_np = 0.5 * (A + np.conj(np.swapaxes(A, -1, -2)))
    v_dev = device_put_process_local(v_np, NamedSharding(mesh, P(None, None, "x", "y")))
    psi_np = rng.normal(size=(nk, nb, ns, n_mu)) + 1j * rng.normal(size=(nk, nb, ns, n_mu))
    psi_dev = device_put_process_local(psi_np, NamedSharding(mesh, P(None, "x", None, "y")))
    e_np = np.tile(np.array([-0.3, -0.02, 0.04, 0.5], dtype=np.float64), (nk, 1)) + rng.uniform(-0.01, 0.01, size=(nk, nb))
    f_np = np.tile(np.array([1.0, 0.6, 0.3, 0.0], dtype=np.float64), (nk, 1))
    s_np = np.tile(np.array([0.0, 1.0, 0.8, 0.0], dtype=np.float64), (nk, 1))
    omegas = np.array([0.1 + 0.2j, 0.3 + 0.1j], dtype=np.complex128)
    bvec = np.eye(3, dtype=np.float64) * 2.0 * np.pi
    kgrid = np.array([2, 2, 2], dtype=np.int32)
    wfns = SimpleNamespace(
        layout="face", psi_mun=None, psi_nmu=psi_dev,
        enk=e_np, occ=f_np, green_parent=None, slices=SimpleNamespace(b0=0, b4=nb),
    )
    _, _, split = qh.metal_intraband_model(
        v_dev, s_np, e_np, mesh=mesh, nb_logical=nb, cell_volume=30.0,
        nk_tot=nk, nspin=1, nspinor=1, bvec_cart=bvec, kgrid=kgrid, is_2d=False,
    )

    # Reference: k_block >= nk
    Y_ref, Z_ref = qh.head_wings_sharded(
        v_dev, wfns, e_np, f_np, omegas, mesh=mesh, nb_logical=nb,
        nk_tot=nk, nspin=1, nspinor=1, eta_ry=0.05,
        surface_weight_kn=s_np, pair_split=split,
    )
    # Chunked k_block = 2 (< nk = 5, non-divisible!) -> builds pair tables strictly inside _k_step
    orig_k_block = qh.head_wing_k_block
    monkeypatch.setattr(qh, "head_wing_k_block", lambda **kw: 2)
    qh._KERNEL_CACHE.clear()
    try:
        Y_chk, Z_chk = qh.head_wings_sharded(
            v_dev, wfns, e_np, f_np, omegas, mesh=mesh, nb_logical=nb,
            nk_tot=nk, nspin=1, nspinor=1, eta_ry=0.05,
            surface_weight_kn=s_np, pair_split=split,
        )
        np.testing.assert_allclose(np.asarray(Y_chk), np.asarray(Y_ref), rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(Z_chk), np.asarray(Z_ref), rtol=1e-13, atol=1e-13)
    finally:
        monkeypatch.setattr(qh, "head_wing_k_block", orig_k_block)
        qh._KERNEL_CACHE.clear()

    # Latent None deref test: share_yz_ring=False (calls mode="y" and mode="z" separately),
    # same_endpoints=True, anti=True, dual_rect=False.
    rep = NamedSharding(mesh, P())
    rep2 = NamedSharding(mesh, P(None, None))
    e_d = device_put_process_local(e_np, rep)
    f_d = device_put_process_local(f_np, rep)
    s_d = device_put_process_local(np.zeros_like(e_np), rep)
    om_d = device_put_process_local(omegas, NamedSharding(mesh, P(None)))
    cu = device_put_process_local(np.ones((1, nk), dtype=np.complex128), rep2)
    ca = device_put_process_local(np.ones((1, nk), dtype=np.complex128), rep2)
    k_shared = qh._head_wing_kernel_face(
        mesh, nb_logical=nb, include_surface=False, mu_block=2, layout="face",
        classes=1, anti=True, share_yz_ring=True, same_endpoints=True,
        dual_rect=False, mun_is_nmu=True,
    )
    k_split = qh._head_wing_kernel_face(
        mesh, nb_logical=nb, include_surface=False, mu_block=2, layout="face",
        classes=1, anti=True, share_yz_ring=False, same_endpoints=True,
        dual_rect=False, mun_is_nmu=True,
    )
    args = (
        v_dev, psi_dev, psi_dev, psi_dev, psi_dev,
        e_d, f_d, s_d, om_d,
        device_put_process_local(np.complex128(1.0), rep),
        device_put_process_local(np.complex128(0.5), rep),
        device_put_process_local(np.float64(0.05), rep),
        cu, ca,
    )
    Y_sh, Z_sh = k_shared(*args)
    Y_sp, Z_sp = k_split(*args)
    np.testing.assert_allclose(np.asarray(Y_sp), np.asarray(Y_sh), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(Z_sp), np.asarray(Z_sh), rtol=1e-13, atol=1e-13)


# ===========================================================================
# 3. P0 Cross-P Numerical Parity: Padded Tail Bands Zeroed in Sigma & Matsubara
# ===========================================================================


def test_w31_9_cross_p_padded_tail_band_parity():
    from gw.mpa.sigma import _branches
    from gw.ppm_sigma import _prepare_energy_only_state
    from gw.ppm_windows import branches_for_omega_grid
    from gw.wavefunction_bundle import BandSlices
    from gw.w_isdf import matsubara_rule

    nk, nb_log = 4, 10
    rng = np.random.default_rng(31905)
    e_log = np.sort(rng.uniform(-1.0, 2.0, size=(nk, nb_log)), axis=1)
    # Gapped insulator: 4 occupied (< 0), 6 conduction (> 0.5)
    e_log[:, :4] = np.linspace(-1.0, -0.2, 4)[None, :]
    e_log[:, 4:] = np.linspace(0.5, 2.5, 6)[None, :]
    occ_log = np.zeros((nk, nb_log), dtype=np.float64)
    occ_log[:, :4] = 1.0
    efermi = 0.15
    omega = np.linspace(-0.5, 0.5, 5)

    def _make_wfns(nb_pad: int, tail_e: float):
        e_pad = np.full((nk, nb_pad), tail_e, dtype=np.float64)
        e_pad[:, :nb_log] = e_log
        occ_pad = np.zeros((nk, nb_pad), dtype=np.float64)
        occ_pad[:, :nb_log] = occ_log
        sl = BandSlices.from_band_edges(
            0, 0, 4, 6, nb_pad, b4_chi=nb_pad, b4_sigma=nb_pad, b4_logical=nb_log,
        )
        return SimpleNamespace(enk=e_pad, occ=occ_pad, slices=sl)

    # Compare P=2x2 (nb_pad=12, tail=+50 Ry!) vs P=6x6 (nb_pad=18, tail=0.0 Ry!) vs unpadded (10)
    w10 = _make_wfns(10, 0.0)
    w12 = _make_wfns(12, 50.0)
    w18 = _make_wfns(18, 0.0)

    # (a) mpa/sigma._branches insulator parity
    br10 = _branches(w10, omega, efermi)
    br12 = _branches(w12, omega, efermi)
    br18 = _branches(w18, omega, efermi)
    assert len(br10) == len(br12) == len(br18)
    for b10, b12, b18 in zip(br10, br12, br18):
        assert b12.base_mask_A.shape == (nk, 12)
        assert b18.base_mask_A.shape == (nk, 18)
        assert not np.any(np.asarray(b12.base_mask_A)[:, nb_log:])
        assert not np.any(np.asarray(b18.base_mask_A)[:, nb_log:])
        assert float(np.max(np.asarray(b12.E_A)[np.asarray(b12.base_mask_A)])) == pytest.approx(
            float(np.max(np.asarray(b10.E_A)[np.asarray(b10.base_mask_A)]))
        )
        assert float(np.max(np.asarray(b18.E_A)[np.asarray(b18.base_mask_A)])) == pytest.approx(
            float(np.max(np.asarray(b10.E_A)[np.asarray(b10.base_mask_A)]))
        )

    # (b) mpa/sigma._branches metal parity (fractional Fermi-Dirac occupations)
    beta = 100.0
    mu = 0.2
    for w, nb_pad in ((w10, 10), (w12, 12), (w18, 18)):
        f_fd = 1.0 / (1.0 + np.exp(np.clip(beta * (w.enk - mu), -200.0, 200.0)))
        st = SimpleNamespace(f_kn=f_fd, mu_ry=mu, smearing_family="fd", smearing_width_ry=1.0 / beta)
        brm = _branches(w, omega, mu, occupation_state=st)
        for b in brm:
            assert b.base_mask_A.shape == (nk, nb_pad)
            if nb_pad > nb_log:
                assert not np.any(np.asarray(b.base_mask_A)[:, nb_log:])
                assert np.all(np.asarray(b.band_weight)[:, nb_log:] == 0.0)

    # (c) w_isdf.matsubara_rule: live_stop and rule identical across padded extents even with bogus tail energies!
    rules = []
    for w in (w10, w12, w18):
        f_fd = np.zeros_like(w.enk)
        f_fd[:, :nb_log] = np.exp(-np.logaddexp(0.0, beta * (w.enk[:, :nb_log] - mu)))
        # Even bogus non-FD values in padded tail [nb_log:] must be ignored!
        if w.enk.shape[1] > nb_log:
            f_fd[:, nb_log:] = 0.5
        st = SimpleNamespace(f_kn=f_fd, mu_ry=mu, smearing_family="fd", smearing_width_ry=1.0 / beta)
        _, _, live_stop, rule = matsubara_rule(w, st, (0, 1), rel_tol=1e-6)
        assert live_stop == nb_log
        rules.append(rule)
    np.testing.assert_allclose(rules[1]["t"], rules[0]["t"], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(rules[2]["t"], rules[0]["t"], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(rules[1]["weights"], rules[0]["weights"], rtol=0.0, atol=0.0)
    np.testing.assert_allclose(rules[2]["weights"], rules[0]["weights"], rtol=0.0, atol=0.0)

    # (d) ppm_sigma: padded tail bands (both +50 Ry and 0.0 Ry) do not change efermi or masked E_max
    ef_vals = []
    emax_vals = []
    for w in (w10, w12, w18):
        s = w.slices
        enk_full = jnp.asarray(w.enk[:, s.full])
        occ_full = jnp.asarray(w.occ[:, s.full])
        b4_sig_i = int(getattr(s, "b4_sigma", 0) or s.b4)
        b4_log_i = int(getattr(s, "b4_logical", 0) or 0)
        nb_sig_log = max(0, min(b4_sig_i, b4_log_i) - int(s.b0)) if (b4_log_i > 0 and b4_log_i < b4_sig_i) else None
        enk_state = enk_full.at[:, nb_sig_log:].set(jnp.max(enk_full[:, :nb_sig_log])) if (nb_sig_log is not None and nb_sig_log < int(enk_full.shape[1])) else enk_full
        ef, ec, hv, cm, vm = _prepare_energy_only_state(enk_state, occ_full)
        if nb_sig_log is not None and nb_sig_log < int(cm.shape[1]):
            cm = cm.at[:, nb_sig_log:].set(False)
            vm = vm.at[:, nb_sig_log:].set(False)
        br = branches_for_omega_grid(omega, E_cond=ec, H_val=hv, cond_mask=cm, val_mask=vm)
        ef_vals.append(float(ef))
        emax_vals.append(float(np.max(np.asarray(br[0].E_A)[np.asarray(br[0].base_mask_A)])))
    assert ef_vals[1] == pytest.approx(ef_vals[0])
    assert ef_vals[2] == pytest.approx(ef_vals[0])
    assert emax_vals[1] == pytest.approx(emax_vals[0])
    assert emax_vals[2] == pytest.approx(emax_vals[0])


# ===========================================================================
# 4. P0 ArtifactIdentity & [centroid_window_short] Splash Radius on Padded 6x6
# ===========================================================================


def test_w31_9_artifact_identity_logical_edges_and_centroid_window_check(tmp_path, monkeypatch):
    from file_io.tagged_arrays import build_artifact_identity, verify_artifact_identity
    from gw import gw_init
    from gw.mpa.model import _mpa_expected_artifact_identity
    from gw.wavefunction_bundle import BandSlices

    def _meta_for_p(b4_padded: int, b4_user: int = 20032):
        return SimpleNamespace(
            kgrid=(4, 4, 4),
            nspinor=2,
            n_rmu=4000,
            sys_dim=3,
            b_id_0=0,
            b_id_1=0,
            b_id_2=100,
            b_id_3=200,
            b_id_4=b4_padded,
            b_id_4_user=b4_user,
            b_id_4_chi=b4_padded,
            b_id_4_sigma=b4_padded,
            b_id_4_chi_user=min(b4_padded, b4_user),
            b_id_4_sigma_user=min(b4_padded, b4_user),
        )

    wfn = SimpleNamespace(kgrid=(4, 4, 4), nspinor=2, ecutwfc=50.0, ecutrho=200.0)
    cfg = SimpleNamespace(
        sys_dim=3,
        bispinor=False,
        head=SimpleNamespace(
            correction="full",
            zeta_cutoff=50.0,
            bare_coulomb_cutoff=50.0,
            wcoul0_source="s_tensor",
            use_bgw_vcoul=False,
            bgw_vcoul_file="",
        ),
        screening=SimpleNamespace(diagrams="w_rpa"),
        mpa=SimpleNamespace(n_poles=8, sampling_alpha=1.0, sampling_schedule="nested"),
    )

    m_2x2 = _meta_for_p(20032, b4_user=20032)
    m_6x6 = _meta_for_p(20034, b4_user=20032)
    m_24x24 = _meta_for_p(20040, b4_user=20032)

    id_2 = build_artifact_identity(wfn=wfn, cfg=cfg, meta=m_2x2, sections=("window",))
    id_6 = build_artifact_identity(wfn=wfn, cfg=cfg, meta=m_6x6, sections=("window",))
    id_24 = build_artifact_identity(wfn=wfn, cfg=cfg, meta=m_24x24, sections=("window",))
    assert id_2 == id_6 == id_24
    assert id_6["sections"]["window"]["b4"] == 20032
    assert id_6["sections"]["window"]["b4_chi"] == 20032
    assert id_6["sections"]["window"]["b4_sigma"] == 20032

    # Even if raw padded extras are supplied alongside b4=20032, _extract_window_section clamps to logical!
    id_6_ex = build_artifact_identity(
        wfn=wfn, cfg=cfg, meta=m_6x6, sections=("window",),
        extras={"window": {"b4": 20032, "b4_chi": 20034, "b4_sigma": 20034}},
    )
    verify_artifact_identity(
        id_2, id_6_ex, required_sections=("window",),
        gate_name="cross_p_window", artifact_path=str(tmp_path / "restart.h5"),
    )

    # Backward compatibility when b_id_4_user is 0 / absent
    m_legacy = SimpleNamespace(b_id_0=0, b_id_1=0, b_id_2=10, b_id_3=20, b_id_4_user=0, b_id_4_chi=100, b_id_4_sigma=100)
    id_leg = build_artifact_identity(meta=m_legacy, sections=("window",))
    assert id_leg["sections"]["window"]["b4_chi"] == 100
    assert id_leg["sections"]["window"]["b4_sigma"] == 100

    # MPA expected artifact identity matches across 2x2 and 6x6!
    mpa_2 = _mpa_expected_artifact_identity(wfn=wfn, config=cfg, meta=m_2x2, material_class="insulator")
    mpa_6 = _mpa_expected_artifact_identity(wfn=wfn, config=cfg, meta=m_6x6, material_class="insulator")
    assert mpa_2 == mpa_6

    # Centroid selection window check receives logical stop (20032), NOT padded 20034!
    seen_ranges = []

    def _spy_check(path, b2, left_range, right_range):
        seen_ranges.append((left_range, right_range))
        if right_range[1] > 20032:
            return "[centroid_window_short] bogus warning"
        return None

    import file_io.centroids as fic
    monkeypatch.setattr(fic, "check_centroid_pair_windows", _spy_check)
    gw_init._CENTROID_WINDOW_WARNED.clear()
    bs_6x6 = BandSlices.from_band_edges(
        0, 0, 100, 200, 20034, b4_chi=20034, b4_sigma=20034, b4_logical=20032,
    )
    # Verify gw_init._resolve_zeta_fit_contract computes logical_band_stop BEFORE _check_centroid_selection_windows
    src_contract = inspect.getsource(gw_init._resolve_zeta_fit_contract)
    assert src_contract.index("logical_band_stop =") < src_contract.index("_check_centroid_selection_windows(")
    assert "centroid_right_range" in src_contract
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gw_init._check_centroid_selection_windows(
            SimpleNamespace(bispinor=False, paths=SimpleNamespace(centroids_file=str(tmp_path / "c.h5"))),
            bs_6x6, (0, 200), (0, 20032),
        )
    assert not caught
    assert seen_ranges == [((0, 200), (0, 20032))]


# ===========================================================================
# 5. P1 Planner/Runtime Sync & Realistic Disk Estimates
# ===========================================================================


def test_w31_9_memory_plan_peer_outside_dyson_sync_and_disk_estimates():
    from common import memory_plan as mp
    from gw import stage_inventory as inv
    from lxkit import leg_for_platform, memory as lx_mem

    # 5a: default_budget_for_platform & _platform_contexts account for _peer_outside_bytes at P > 4
    assert inv.default_budget_for_platform("CUDA", "distributed", ranks=4) == pytest.approx(63.4e9)
    assert inv.default_budget_for_platform("CUDA", "local", ranks=4) == pytest.approx(66.35e9)
    assert inv.default_budget_for_platform("ROCM", "auto", ranks=4) == pytest.approx(48.99e9)

    leg_cuda = leg_for_platform("CUDA")
    peer_dist_576 = lx_mem._peer_outside_bytes(leg_cuda, "distributed", ranks=576)
    peer_loc_576 = lx_mem._peer_outside_bytes(leg_cuda, "local", ranks=576)
    reserve_cuda = float(getattr(leg_cuda, "memory_reserve", 0.0) or 0.0)
    assert peer_dist_576 > 4.5e9  # ~5.17 GB/rank at P=576!
    b576 = inv.default_budget_for_platform("CUDA", "distributed", ranks=576)
    assert b576 == pytest.approx(63.4e9 - peer_dist_576 * (1.0 - reserve_cuda))

    c4, _ = inv._platform_contexts("CUDA", ranks=4)
    c576, _ = inv._platform_contexts("CUDA", ranks=576)
    assert (c576 - c4) == pytest.approx(peer_dist_576 - peer_loc_576)

    # 5b & 5c: source-level contract verification in memory_plan._evaluate_gw_stage_model
    src_eval = inspect.getsource(mp._evaluate_gw_stage_model)
    assert "donate_lu=is_cuda_plat" in src_eval
    assert "room_bytes=dyson_room_res" in src_eval
    assert "dyson_a_build_q_block(" in src_eval
    assert "dyson_panel_cap_bytes(" in src_eval
    assert "(res_bytes + face_new) > budget" not in src_eval

    # 5d: accuracy-tier sample count + line-panel compression (relaxed 13 -> 14.5 vs old 48.0!)
    eq_relaxed_trs = mp.tangential_bank_equiv_matrices(n_samples=13, w_accuracy="relaxed", trs_allowed=True)
    assert eq_relaxed_trs == pytest.approx(2 * 5 + 2 + 8 * 5 * 0.0625)  # 14.5
    eq_prod_trs = mp.tangential_bank_equiv_matrices(n_samples=24, w_accuracy="production", trs_allowed=True)
    assert eq_prod_trs == pytest.approx(2 * 6 + 2 + 18 * 5 * 0.0625)  # 19.625
    assert eq_relaxed_trs < 0.35 * 48.0

    # Fe 20^3 relaxed tangential disk estimate drops from 708.89 GB to ~214 GB!
    plan_fe = mp.build_gw_memory_plan(
        nk=8000, nq_irr=286, nb_sigma=100, nb_chi=100, n_mu=1800, nspinor=2,
        mesh_shape=(2, 2), budget_bytes=66.35e9, compute_mode="tangential",
        streamed_bank_samples=13, w_accuracy="relaxed", trs_allowed=True,
    )
    expected_fe_bank = 14.5 * 286 * 16 * 1800 * 1800
    assert plan_fe.scratch_disk_bytes is not None
    assert plan_fe.scratch_disk_bytes >= expected_fe_bank
    assert plan_fe.scratch_disk_bytes < 300e9  # far below old misleading 708.89 GB!

    # Non-tangential large GN-PPM deck triggering ZDiskSpill/QDiskSpill/DiskPoleStore reports scratch_disk_bytes > 0
    plan_ppm_big = mp.build_gw_memory_plan(
        nk=64, nq_irr=32, nb_sigma=64, nb_chi=400, n_mu=48000, nspinor=2,
        mesh_shape=(4, 4), budget_bytes=63.4e9, compute_mode="gn_ppm",
        fft_grid=(96, 96, 96), kgrid=(4, 4, 4), ngkmax=40000,
    )
    assert plan_ppm_big.scratch_disk_bytes is not None and plan_ppm_big.scratch_disk_bytes > 0.0


# ===========================================================================
# 6. P1 MPA/Minimax Cache, Bucket Padding, Histogram Allreduce, QDiskSpill CPU
# ===========================================================================


def test_w31_9_mpa_padding_hoist_timing_and_w_isdf_cache():
    from gw.mpa import model as mpa_model
    from gw import w_isdf

    # 6b: power-of-2 node buckets
    assert mpa_model._pad_node_bucket(1) == 16
    assert mpa_model._pad_node_bucket(16) == 16
    assert mpa_model._pad_node_bucket(17) == 32
    assert mpa_model._pad_node_bucket(32) == 32
    assert mpa_model._pad_node_bucket(33) == 64
    assert mpa_model._pad_node_bucket(65) == 128

    t = np.array([0.05, 0.2, 1.0, 4.0, 12.0], dtype=np.float64)
    h = np.array([0.1, 0.3, 0.5, 0.2, 0.05], dtype=np.float64)
    tp, hp = mpa_model._pad_rule_t_h(t, h)
    assert tp.shape == (16,) and hp.shape == (16,)
    assert np.all(tp > 0.0) and np.all(np.isfinite(tp))
    assert np.all(hp[5:] == 0.0)
    # Exact numerical invariance of integral sum_l h_l * exp(-t_l * x)
    x = np.linspace(0.1, 5.0, 20)[:, None]
    np.testing.assert_allclose(np.sum(hp[None, :] * np.exp(-x * tp[None, :]), axis=1),
                               np.sum(h[None, :] * np.exp(-x * t[None, :]), axis=1), rtol=1e-15, atol=1e-15)

    q_stub = SimpleNamespace(tau=t, alpha=h, alpha_odd=0.5 * h, x_max=10.0)
    qp = mpa_model._pad_quad_for_compile(q_stub)
    assert qp.tau.shape == (16,) and qp.alpha.shape == (16,) and qp.alpha_odd.shape == (16,)
    assert np.all(qp.tau > 0.0) and np.all(qp.alpha[5:] == 0.0) and np.all(qp.alpha_odd[5:] == 0.0)

    # Hoisted _fitted_gamma_body_program returns exact same cached JIT object!
    p1 = mpa_model._fitted_gamma_body_program(False)
    p2 = mpa_model._fitted_gamma_body_program(False)
    assert p1 is p2
    assert mpa_model._fitted_gamma_body_program(True) is not p1

    # timing.section("mpa.chi0" / "mpa.dyson" / "mpa.fit") and LoopProgress present
    src_build = inspect.getsource(mpa_model.build_mpa_fit)
    for sec in ('timing.section("mpa.chi0")', 'timing.section("mpa.dyson")', 'timing.section("mpa.fit")'):
        assert sec in src_build
    assert "LoopProgress(" in inspect.getsource(mpa_model._evaluate_samples)
    assert "LoopProgress(" in inspect.getsource(mpa_model._solve_wc)

    # 6a: _MINIMAX_CHI_EXEC_CACHE present and cleared by clear_chi_precompile_cache
    src_run = inspect.getsource(w_isdf._run_minimax_chi)
    assert "_MINIMAX_CHI_EXEC_CACHE" in src_run
    w_isdf._MINIMAX_CHI_EXEC_CACHE[("probe",)] = (None, None)
    w_isdf.clear_chi_precompile_cache()
    assert ("probe",) not in w_isdf._MINIMAX_CHI_EXEC_CACHE


def test_w31_9_mpa_poles_histogram_allreduce_parity(monkeypatch):
    """6c: _disk_radix_tail_boundaries uses psum_replicate (NEVER 65536 all_gather!) and matches exact order statistics."""
    from common import collectives as _coll
    from gw.mpa import poles

    rng = np.random.default_rng(31906)
    nq = 3
    star_np = np.array([1, 2, 1], dtype=np.int64)
    # 4 simulated ranks each owning a disjoint 2D (rows, cols) shard of Omega values
    rank_omegas = [
        [rng.uniform(0.05, 5.0, size=(8, 8)).astype(np.float64) for _ in range(nq)]
        for _ in range(4)
    ]
    # Simulate rank 0 locally while mocking process_count=4, local_device_count=1, psum_replicate, all_gather_processes
    mesh_mock = SimpleNamespace(devices=np.empty(4, dtype=object))

    # Build reference sorted keys across all 4 ranks with star weights
    all_keys_weighted = []
    per_rank_h16 = []
    per_rank_meta = []
    for r in range(4):
        h16 = np.zeros(65536, dtype=np.int64)
        nv, mn, mx = 0, np.iinfo(np.int64).max, 0
        for q in range(nq):
            om = np.ascontiguousarray(rank_omegas[r][q], dtype=np.float64)
            kv = om.view(np.int64)
            w = int(star_np[q])
            nv += kv.size * w
            mn = min(mn, int(kv.min()))
            mx = max(mx, int(kv.max()))
            h16 += np.bincount((kv.ravel() >> 48), minlength=65536).astype(np.int64) * w
            for k_val in kv.ravel():
                all_keys_weighted.extend([int(k_val)] * w)
        per_rank_h16.append(h16)
        per_rank_meta.append(np.array([nv, mn, mx], dtype=np.int64))

    psum_calls = []
    gather_sizes = []

    class _FakeStore:
        def __init__(self, om_list):
            self.n_q = nq
            self.has_valid = False
            self.mesh_xy = mesh_mock
            self._om = om_list

        def iter_q_row_strips(self, q, *, fields, p_idx=0):
            yield 0, 8, {"Omega": {"dev0": self._om[q]}}

        def _is_io_err(self, exc):
            return False

        def _agree_error(self, err, *, stage):
            if err is not None:
                raise err

    # Single-rank exact parity check (all data on rank 0 -> compare directly with np.sort!)
    merged_om = [np.concatenate([rank_omegas[r][q] for r in range(4)], axis=0) for q in range(nq)]
    store_1r = _FakeStore(merged_om)
    binfo_1r = poles._disk_radix_tail_boundaries(store_1r, star_np, tail_divisor=10, workers=1, chunk_bytes=1 << 20)
    sorted_keys = np.sort(np.asarray(all_keys_weighted, dtype=np.int64))
    n_tot = sorted_keys.size
    bud = n_tot // 10
    assert binfo_1r["n_valid_global"] == n_tot
    assert binfo_1r["budget"] == bud
    assert binfo_1r["lower_key"] == int(sorted_keys[bud - 1])
    assert binfo_1r["upper_key"] == int(sorted_keys[n_tot - bud])

    # Multi-rank collective check: simulate 4 ranks each owning rank_omegas[0] so every collective
    # (65536 psum_replicate, 2-scalar bucket max, 3-scalar meta, 512-entry radix refinement) is 100% consistent!
    rank0_keys = []
    for q in range(nq):
        kv = np.ascontiguousarray(rank_omegas[0][q], dtype=np.float64).view(np.int64)
        w = int(star_np[q])
        for k_val in kv.ravel():
            rank0_keys.extend([int(k_val)] * (w * 4))
    sorted_4r = np.sort(np.asarray(rank0_keys, dtype=np.int64))
    n_tot_4r = sorted_4r.size
    bud_4r = n_tot_4r // 10

    def _fake_psum_4r(arr, mesh):
        arr_np = np.asarray(arr, dtype=np.int64)
        psum_calls.append(arr_np.shape)
        assert arr_np.shape == (65536,)
        return arr_np * np.int64(4)

    def _fake_gather_4r(arr, *, tiled=False):
        a = np.asarray(arr, dtype=np.int64)
        gather_sizes.append(a.size)
        # MUST NEVER all-gather the 65536-entry histogram!
        assert a.size <= 512, f"Unexpected large all_gather_processes of size {a.size}!"
        return np.stack([a, a, a, a], axis=0)

    store_mr = _FakeStore(rank_omegas[0])
    monkeypatch.setattr(_coll, "process_count", lambda: 4)
    monkeypatch.setattr(jax, "local_device_count", lambda: 1)
    monkeypatch.setattr(_coll, "psum_replicate", _fake_psum_4r)
    monkeypatch.setattr(_coll, "all_gather_processes", _fake_gather_4r)
    # Test both precomputed hist16_loc and hist16_loc=None paths -> bit-exact match with np.sort!
    binfo_mr_pre = poles._disk_radix_tail_boundaries(
        store_mr, star_np, tail_divisor=10, workers=1, chunk_bytes=1 << 20,
        hist16_loc=per_rank_h16[0], min_key_global=int(sorted_4r[0]), max_key_global=int(sorted_4r[-1]),
    )
    binfo_mr_scan = poles._disk_radix_tail_boundaries(
        store_mr, star_np, tail_divisor=10, workers=1, chunk_bytes=1 << 20,
    )
    for binfo_mr in (binfo_mr_pre, binfo_mr_scan):
        assert binfo_mr["n_valid_global"] == n_tot_4r
        assert binfo_mr["budget"] == bud_4r
        assert binfo_mr["lower_key"] == int(sorted_4r[bud_4r - 1])
        assert binfo_mr["upper_key"] == int(sorted_4r[n_tot_4r - bud_4r])
    assert psum_calls == [(65536,), (65536,)]
    assert all(sz <= 512 for sz in gather_sizes)
    assert 2 in gather_sizes


def test_w31_9_ppm_sigma_qdisk_streaming_and_scratch_dir(tmp_path):
    """6d: QDiskSpill CPU count & live-pole mask stream with 1-slot prefetch, zero GPU round-trips, and explicit scratch_dir."""
    from common import collectives as _coll
    from gw import ppm_sigma as ps

    mesh = _mesh_2x2()
    sh = NamedSharding(mesh, P(None, "x", "y"))
    nq, nmu = 3, 8
    rng = np.random.default_rng(31907)
    om_np = rng.uniform(0.0, 2.0, size=(nq, nmu, nmu)).astype(np.float64)
    om_np[0, 0, 0] = 0.0  # dead mode
    om_np[1, 2, 3] = 1e-16  # below 1e-14 cutoff
    b_np = (rng.normal(size=(nq, nmu, nmu)) + 1j * rng.normal(size=(nq, nmu, nmu))).astype(np.complex128)
    d_np = (rng.normal(size=(nq, nmu, nmu)) + 1j * rng.normal(size=(nq, nmu, nmu))).astype(np.complex128)
    val_np = rng.random(size=(nq, nmu, nmu)) > 0.25

    om_arr = _coll.device_put_process_local(om_np, sh)
    b_arr = _coll.device_put_process_local(b_np, sh)
    d_arr = _coll.device_put_process_local(d_np, sh)
    val_arr = _coll.device_put_process_local(val_np, sh)

    scratch_sub = tmp_path / "rank_scratch"
    scratch_sub.mkdir()
    om_disk = _coll.spill_to_q_disk(om_arr, delete=False, scratch_dir=str(scratch_sub), tag="t_om")
    b_disk = _coll.spill_to_q_disk(b_arr, delete=False, scratch_dir=str(scratch_sub), tag="t_b")
    d_disk = _coll.spill_to_q_disk(d_arr, delete=False, scratch_dir=str(scratch_sub), tag="t_d")
    val_disk = _coll.spill_to_q_disk(val_arr, delete=False, scratch_dir=str(scratch_sub), tag="t_val")
    om_out = _coll.allocate_q_disk_spill(om_disk.shape, np.float64, sh, scratch_dir=str(scratch_sub), tag="t_om_out")
    b_out = _coll.allocate_q_disk_spill(b_disk.shape, np.complex128, sh, scratch_dir=str(scratch_sub), tag="t_b_out")
    d_out = _coll.allocate_q_disk_spill(d_disk.shape, np.complex128, sh, scratch_dir=str(scratch_sub), tag="t_d_out")
    try:
        for sp in (om_disk, b_disk, d_disk, val_disk):
            sp.flush(agree=True)
        # Verify scratch_dir propagated cleanly on source spill (used by _resolve_live_pole_dst -> allocate_q_spill_output)
        assert om_disk.scratch_dir == str(scratch_sub)
        src_ppm = inspect.getsource(ps.compute_sigma_c_ppm_omega_grid)
        assert "source_hint=(src," in src_ppm and "allocate_q_spill_output(" in src_ppm

        # Track prefetch calls during count + mask
        prefetched = []
        orig_pf = om_disk.prefetch

        def _spy_pf(qi):
            prefetched.append(int(qi))
            return orig_pf(qi)

        om_disk.prefetch = _spy_pf

        nt_q, ni_q = ps._count_invalid_qdisk_spills(om_disk, val_disk)
        raw = om_np > 1e-14
        np.testing.assert_array_equal(nt_q, np.sum(raw, axis=(1, 2)))
        np.testing.assert_array_equal(ni_q, np.sum(raw & (~val_np), axis=(1, 2)))
        assert prefetched == [0, 1, 2]

        prefetched.clear()
        ps._mask_live_poles_qdisk_spills(
            om_disk, b_disk, d_disk, val_disk,
            om_out, b_out, d_out,
            keep_invalid=False, consume_ppm=False,
        )
        assert prefetched == [0, 1, 2]

        # Compare reconstructed masked arrays against exact numpy oracle
        live = (om_np > 1e-14) & val_np
        got_om = np.asarray(_coll.restore_any_host_spill(om_out))
        got_b = np.asarray(_coll.restore_any_host_spill(b_out))
        got_d = np.asarray(_coll.restore_any_host_spill(d_out))
        np.testing.assert_allclose(got_om, np.where(live, om_np, 0.0), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(got_b, np.where(live, b_np, 0.0 + 0.0j), rtol=0.0, atol=0.0)
        np.testing.assert_allclose(got_d, np.where(live, d_np, 0.0 + 0.0j), rtol=0.0, atol=0.0)
    finally:
        for sp in (om_disk, b_disk, d_disk, val_disk, om_out, b_out, d_out):
            _coll.release_host_spill(sp)
