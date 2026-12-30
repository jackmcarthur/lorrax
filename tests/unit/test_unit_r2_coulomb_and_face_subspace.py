"""Unit tests for staged Coulomb V^(-1/2) cache reuse and 2D-face Hermitian subspace-eigh.

Covers:
1. Optimization A (``_bank_coulomb.py`` / ``_bank_moments.py``):
   - ``_CoulombRootHolder.ensure_for_dyson`` populates BOTH ``V^(1/2)`` and
     ``V^(-1/2)`` in a single staged ``eigh`` pass (for both host and disk tiers)
     so Stage 4 ``response_coulomb_powers(..., need_sqrt=False)`` gets a 0-``eigh``
     cache hit with ``< 1e-12`` parity and clean ``release_coulomb_cache()`` cleanup.
   - Resident-then-spilled SC Map 2 (``cache_inv=True, need_inv=False``) hits the
     cache WITHOUT restoring ``V^(-1/2)`` onto device.
   - Bank-restart moments path (``cache_inv=True``) also populates ``V^(-1/2)``
     alongside ``V^(1/2)`` in a single ``eigh``.
2. Optimization B (``tangential_directions.py``):
   - ``_subspace_face_bucket`` sizing across L6 (11.3k), 8x8 (56k), and small-budget guards.
   - ``_leading_subspace_face_kernel`` & ``leading_response_directions`` on 3D and 4D
     2D-face stacks (``herm_sign = +1, -1, 0``), ``real_rows`` tail slicing, TRIM realness,
     boundary degenerate multiplet closure, rank-deficient (CholQR2 -> eigh fallback),
     exact-zero and purely anti-Hermitian inputs, indefinite / flat-spectrum fallback,
     and non-Hermitian ``herm_sign=0`` refusal.
   - Compiled HLO verification: zero ``n x n`` ``eigh`` custom-calls, fast ``ell x ell``
     Cholesky path present, zero replicated ``(n, ell)`` probe.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace as NS

import numpy as np
import pytest

import runtime as _runtime
import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

assert _runtime is not None
jax.config.update("jax_enable_x64", True)


def _mesh2x2() -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires >= 4 virtual CPU devices")
    return Mesh(devs[:4].reshape(2, 2), ("x", "y"))


def _make_psd_v(nq: int, n: int, seed: int = 4101, *, null_mode: bool = True) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.zeros((nq, n, n), dtype=np.complex128)
    for q in range(nq):
        a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        h = (a @ a.conj().T) / float(n)
        _, u = np.linalg.eigh(h)
        w = np.linspace(0.3, 3.2, n) + 0.1 * q
        if null_mode and n >= 4:
            w[0] = 0.0
        out[q] = (u * w[None, :]) @ u.conj().T
        out[q] = 0.5 * (out[q] + out[q].conj().T)
    return out


def _make_decay_herm(
    n: int, *, seed: int, sign: float = 1.0, real_only: bool = False,
    multiplet_at: int | None = None, multiplet_deg: int = 3,
    rank: int | None = None, indefinite: bool = False, flat: bool = False,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    if real_only:
        a = rng.standard_normal((n, n))
        q, _ = np.linalg.qr(a)
        q = q.astype(np.complex128)
    else:
        a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        q, _ = np.linalg.qr(a)
    if flat:
        w = np.linspace(1.0, 0.99, n)
    else:
        # Rapid physical decay (geometric) so subspace iteration converges in a few steps
        w = 4.0 * np.exp(-0.18 * np.arange(n, dtype=np.float64))
    if multiplet_at is not None:
        val = float(w[multiplet_at - 1])
        for j in range(multiplet_at - 1, min(n, multiplet_at - 1 + multiplet_deg)):
            w[j] = val
    if rank is not None:
        w[rank:] = 0.0
    if indefinite:
        w[-1] = -5.0
    h = (q * w[None, :]) @ q.conj().T
    h = 0.5 * (h + h.conj().T)
    return sign * h


@dataclass(frozen=True)
class _BasisStub:
    n_packed: int
    n_logical: int
    n_canonical: int


def test_fewer_parents_than_ranks_take_the_whole_mesh(monkeypatch):
    """One large parent on four ranks is spread over them although it fits one; four are not, nor a small one."""
    import distrib_la.resolve as dla_res
    from distrib_la import mesh_is_faster
    from gw import tangential_execution as ex
    from gw.response_bank import dense_layout
    from gw.tangential_recipe import CapacityLedger

    mesh = _mesh2x2()
    # On an emulated CPU mesh without ScaLAPACK, pure-JAX matmul can use the whole mesh,
    # while FFI solve_lu/eigh must stay local instead of crashing resolve_backend.
    assert mesh_is_faster("matmul", 1, 12800, mesh)
    assert not mesh_is_faster("solve_lu", 1, 12800, mesh)
    assert not mesh_is_faster("eigh", 1, 12800, mesh)

    # With a runnable distributed backend (e.g. CUDA cuSOLVERMp or multi-rank CPU ScaLAPACK):
    monkeypatch.setattr(dla_res, "distributed_backend_available", lambda *_a, **_kw: True)
    for op in ("matmul", "solve_lu", "eigh"):
        assert mesh_is_faster(op, 1, 12800, mesh)
        assert not mesh_is_faster(op, 4, 12800, mesh)
        assert not mesh_is_faster(op, 1, 2048, mesh)
    # One float64 eigenproblem on 16 A100 (4 nodes): seconds over the mesh and on one of them, measured.
    from distrib_la.plan import _speed_prefers_distributed
    for n, spread, alone in ((7168, 3.16, 0.81), (10240, 2.41, 1.96), (12800, 3.15, 3.47), (15360, 3.95, 5.61),
                             (17920, 4.97, 8.55)):
        faster, _, efficiency = _speed_prefers_distributed(1, n, 16, np.float64, backend="cusolvermp", per_node=4)
        assert faster == (spread < alone), n
        assert n < 10000 or 16 * efficiency == pytest.approx(alone / spread, rel=0.1)
    # Many ranks and few small matrices: spreading them is slower, however many ranks stand idle.
    wide = NS(shape={"x": 8, "y": 8}, devices=mesh.devices)
    assert mesh_is_faster("solve_lu", 1, 60000, wide)
    assert not mesh_is_faster("solve_lu", 10, 3000, wide) and not mesh_is_faster("eigh", 10, 9000, wide)

    ledger = CapacityLedger(NS(nk_tot=1, nspinor=1, n_rmu=12800), mesh_xy=mesh,
                            device_budget_bytes=60 * 10**9)
    ledger.live_stages = ()
    meta = NS(tangential_capacity=ledger)
    assert dense_layout(meta, None, mesh, 12800, 1) == "distributed"
    assert dense_layout(meta, None, mesh, 12800, 4) == "local"
    assert dense_layout(meta, None, mesh, 12800) == "local"
    price = lambda execution: (0, 10**9 if execution == "local" else 10**12)
    assert ex.whole_parent_execution(price, ledger=ledger, whole=12800, mesh_first=True)[0] == "local"


# ===========================================================================
# 1. Optimization A: Staged Coulomb V^(-1/2) cache reuse (1 eigh, 0 extra GPU)
# ===========================================================================


@pytest.mark.parametrize("tier_mode", ("host", "disk"))
def test_opt_a_ensure_for_dyson_caches_inv_sqrt_in_single_eigh(tmp_path, monkeypatch, tier_mode):
    """_CoulombRootHolder.ensure_for_dyson populates V^(1/2) AND V^(-1/2) in 1 eigh pass."""
    from common import collectives
    from gw import response_bank as rb
    from gw import _bank_coulomb as bc
    from gw.tangential_recipe import CapacityLedger
    from gw.tangential_screening import _coulomb_resource
    from gw.v_source import is_v_source
    from gw.w_dyson import response_coulomb_powers
    from symmetry_maps import QirrOperator

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    nq, n = 4, 8
    v_np = _make_psd_v(nq, n, seed=4101, null_mode=True)
    v_dev = collectives.device_put_process_local(v_np, face)
    v_host = collectives.spill_to_q_host(v_dev, delete=False)

    # Exact numpy reference for V^(1/2) and V^(-1/2)
    h_ref = np.zeros_like(v_np)
    hi_ref = np.zeros_like(v_np)
    tol = n * np.finfo(np.float64).eps
    for q in range(nq):
        w, u = np.linalg.eigh(v_np[q])
        sup = w > tol * float(np.max(np.abs(w)))
        rt = np.sqrt(np.where(sup, w, 0.0))
        irt = np.where(sup, 1.0 / np.where(sup, rt, 1.0), 0.0)
        h_ref[q] = (u * rt[None, :]) @ u.conj().T
        hi_ref[q] = (u * irt[None, :]) @ u.conj().T

    basis = _BasisStub(n_packed=n, n_logical=n, n_canonical=n)
    meta = NS(nk_tot=nq, nspinor=1, n_rmu=n, mu_basis=basis)
    meta.tangential_capacity = CapacityLedger(meta, mesh_xy=mesh, device_budget_bytes=1 << 36)
    meta.tangential_capacity.live_stages = ()
    sym = NS(q_irr_full_idx=np.arange(nq, dtype=np.int64))
    cfg = NS(backend=NS(linalg="off"), debug=NS(sigma_freq_debug_output=False))

    rb.release_coulomb_cache()
    staged_calls: list[tuple[bool, bool]] = []
    orig_staged = bc._coulomb_roots_staged_1q

    def _spy_staged(*args, **kwargs):
        staged_calls.append((bool(kwargs.get("need_sqrt", True)), bool(kwargs.get("need_inv", True))))
        return orig_staged(*args, **kwargs)

    try:
        coul = _coulomb_resource(QirrOperator.whole_zone(v_host), meta, sym, mesh)
        bank_st = dict(
            coulomb=coul,
            identity={"test": f"opt_a_{tier_mode}"},
            root=str(tmp_path),
            _force_staged_roots=tier_mode,
        )
        rcpt = rb._receipt("coulomb", {}, bank_st)
        exe = rb._bank_execution(meta, mesh, rcpt, cfg)
        dyson = NS(pair=lambda _layout: None, place=lambda x: x)

        with monkeypatch.context() as mp:
            mp.setattr(rb, "_coulomb_roots_staged_1q", _spy_staged)
            mp.setattr(bc, "_coulomb_roots_staged_1q", _spy_staged)

            holder = rb._CoulombRootHolder(
                meta=meta, config=cfg, bank_io=bank_st, mesh_xy=mesh,
                n_q=nq, n=n, dyson=dyson, dyson_is_local=False, execute=exe,
            )
            assert holder.roots_staged is True

            # Stage 1: ensure_for_dyson computes BOTH H and H_pinv in 1 staged eigh call
            holder.ensure_for_dyson()
            assert staged_calls == [(True, True)], f"Expected 1 staged call with need_inv=True, got {staged_calls}"
            assert is_v_source(holder.roots) and holder.roots.tier == tier_mode
            np.testing.assert_allclose(
                np.asarray(holder.roots.read_q_span(0, nq, mesh)), h_ref, rtol=1e-12, atol=1e-12
            )

            # Stage 4: response_coulomb_powers(..., need_sqrt=False) MUST be a 0-eigh cache hit!
            h_none, hi_all, rcpt_all = response_coulomb_powers(
                meta, cfg, mesh_xy=mesh, bank_io=bank_st, q_span=(0, nq), need_sqrt=False,
            )
            assert h_none is None
            assert len(staged_calls) == 1, f"Stage 4 re-ran eigh! calls={staged_calls}"
            assert rcpt_all["support_ranks"] == [n - 1] * nq
            np.testing.assert_allclose(np.asarray(hi_all), hi_ref, rtol=1e-12, atol=1e-12)

            # Partial span cache hit too (e.g. multi-round Stage 4)
            h_none2, hi_sub, rcpt_sub = response_coulomb_powers(
                meta, cfg, mesh_xy=mesh, bank_io=bank_st, q_span=(1, 3), need_sqrt=False,
            )
            assert h_none2 is None
            assert len(staged_calls) == 1
            assert rcpt_sub["support_ranks"] == [n - 1, n - 1]
            np.testing.assert_allclose(np.asarray(hi_sub), hi_ref[1:3], rtol=1e-12, atol=1e-12)

            # Capture underlying stores before release to assert cleanup
            cached_entries = list(rb._COULOMB_ROOTS.values())
            assert len(cached_entries) == 1
            h_cached, hi_cached, _ = cached_entries[0]
            holder.release_held_spans()
            rb.release_coulomb_cache()
            assert h_cached.is_deleted()
            assert hi_cached.is_deleted()
    finally:
        rb.release_coulomb_cache()
        collectives.release_host_spill(v_host)
        if not v_dev.is_deleted():
            v_dev.delete()


def test_opt_a_resident_sc_map2_cache_inv_no_unwanted_hi_restore(monkeypatch):
    """On resident SC Map 2 (already spilled), need_inv=False, cache_inv=True never restores hi."""
    from common import collectives
    from gw import response_bank as rb

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    nq, n = 4, 4
    h_np = _make_psd_v(nq, n, seed=4102, null_mode=False)
    hi_np = _make_psd_v(nq, n, seed=4103, null_mode=False)
    h_dev = collectives.device_put_process_local(h_np, face)
    hi_dev = collectives.device_put_process_local(hi_np, face)

    basis = _BasisStub(n_packed=n, n_logical=n, n_canonical=n)
    meta = NS(mu_basis=basis)
    token = "opt_a_map2_tok"
    bank_io = {"coulomb": {"operator": token, "path": None}}
    cache_key = (token, (0, nq), n, n, basis, mesh)

    restored_ids: list[int] = []
    orig_restore = collectives.restore_from_host

    def _spy_restore(sp, *, consume=False):
        restored_ids.append(id(sp))
        return orig_restore(sp, consume=consume)

    rb.release_coulomb_cache()
    try:
        with monkeypatch.context() as mp:
            mp.setattr(collectives, "_is_cpu_array", lambda _a: False)
            h_sp = collectives.spill_to_host(h_dev, delete=True)
            hi_sp = collectives.spill_to_host(hi_dev, delete=True)
            rb._COULOMB_ROOTS[cache_key] = (h_sp, hi_sp, [n] * nq)
            mp.setattr(collectives, "restore_from_host", _spy_restore)
            mp.setattr(rb, "dense_layout", lambda *_a, **_kw: "local")

            h_out, hi_out, ranks = rb._coulomb_batch(
                meta, None, bank_io, mesh, (0, nq), None,
                allow_staged=True, need_sqrt=True, need_inv=False, cache_inv=True,
            )
            assert hi_out is None
            assert ranks == [n] * nq
            assert id(h_sp) in restored_ids
            assert id(hi_sp) not in restored_ids, "SC Map 2 unnecessarily restored V^(-1/2) to GPU!"
            if isinstance(h_out, jax.Array) and not h_out.is_deleted():
                h_out.delete()
    finally:
        rb.release_coulomb_cache()


# ===========================================================================
# 2. Optimization B: 2D-face Hermitian subspace-eigh
# ===========================================================================


def test_opt_b_subspace_face_bucket_sizing():
    """_subspace_face_bucket admits L6 (11.3k) and 8x8 (56k) and rejects small n / tiny budgets."""
    from gw import tangential_directions as td

    mesh = _mesh2x2()
    # Production L6-scale widths on 40 GB GPU: infinity (w=705, 6.25% <= 10%) admitted;
    # wide imaginary (w=1410, 12.5% > 10%) rejected cleanly so no power rounds are wasted.
    assert td._subspace_face_bucket(mesh, 11280, 705, room_bytes=34e9) == (705, 1058)
    assert td._subspace_face_bucket(mesh, 11280, 1410, room_bytes=34e9) is None
    # 8x8 supercell scale (n=56000, w=3000 -> ell=3384; n=60000, w=3750 -> ell=4134/4136 <= 4608)
    assert td._subspace_face_bucket(mesh, 56000, 3000, room_bytes=34e9) == (3000, 3384)
    assert td._subspace_face_bucket(mesh, 60000, 3750, room_bytes=34e9) == (3750, 4134)
    # Below minimum N_mu -> None
    assert td._subspace_face_bucket(mesh, 512, 32, room_bytes=34e9) is None
    # ell >= n // 2 -> None
    assert td._subspace_face_bucket(mesh, 1024, 400, room_bytes=34e9) is None
    # Tiny budget rejects large ell=3384 (183 MB > max(64 MiB, 5% of 100 MB))
    assert td._subspace_face_bucket(mesh, 56000, 3000, room_bytes=100e6) is None
    # Rectangular mesh (px != py) must return None (panel_matmul requires square mesh)
    devs = np.asarray(jax.devices())
    if devs.size >= 2:
        rect_mesh = Mesh(devs[:2].reshape(2, 1), ("x", "y"))
        assert td._subspace_face_bucket(rect_mesh, 2048, 64, room_bytes=34e9) is None


def test_opt_b_face_subspace_3d_4d_parity_trim_and_multiplet(monkeypatch):
    """2D-face subspace-eigh matches exact eigh (<1e-12) on 3D, 4D, real_rows, TRIM, and multiplets."""
    from common.collectives import device_put_process_local
    import distrib_la
    from gw import tangential_directions as td

    mesh = _mesh2x2()
    n, width = 160, 16
    face3 = NamedSharding(mesh, P(None, "x", "y"))
    face4 = NamedSharding(mesh, P(None, None, "x", "y"))
    eigh_plan = distrib_la.plan("eigh", mesh, n=n, backend="off")
    extent = lambda w: max(2, -(-int(w) // 4) * 4)

    # Construct 3D stack: row 0 = general complex PSD with 3-fold multiplet straddling width=16,
    # row 1 = real-symmetric TRIM PSD, row 2 = synthetic (ignored via real_rows=2)
    m0 = _make_decay_herm(n, seed=4201, sign=1.0, multiplet_at=width, multiplet_deg=3)
    m1 = _make_decay_herm(n, seed=4202, sign=1.0, real_only=True)
    m2 = _make_decay_herm(n, seed=4203, sign=1.0)
    # Add exact anti-Hermitian noise (noise^H == -noise) to verify herm_sign=+1.0 cancels it cleanly
    noise = 1e-4 * 1j * (m0 + m0.conj().T)
    m3_np = np.stack([m0 + noise, m1, m2], axis=0)
    m3_dev = device_put_process_local(m3_np, face3)

    # Construct 4D stack (b=2, s=2) for negative-Hermitian imaginary selection (herm_sign=-1.0)
    w4_np = np.zeros((2, 2, n, n), dtype=np.complex128)
    for b in range(2):
        for s in range(2):
            w4_np[b, s] = _make_decay_herm(n, seed=4300 + 10 * b + s, sign=-1.0)
    w4_dev = device_put_process_local(w4_np, face4)

    fb_calls: list[int] = []
    orig_le = distrib_la.leading_eigenvectors

    def _spy_le(*args, **kwargs):
        fb_calls.append(1)
        return orig_le(*args, **kwargs)

    td._leading_subspace_face_kernel.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(td, "_SUBSPACE_EIGH_MIN_N", 96)
        mp.setattr(td, "_SUBSPACE_FACE_BATCH_MIN_N", 96)
        mp.setattr(distrib_la, "leading_eigenvectors", _spy_le)

        # (a) 3D face stack with real_rows=2 and herm_sign=+1.0
        q3, s3 = td.leading_response_directions(
            m3_dev, width, herm_sign=1.0, eigh_plan=eigh_plan,
            column_extent=extent, multiplet_tol=1e-6, real_rows=2,
        )
        assert fb_calls == [], "3D face subspace-eigh unexpectedly fell back to dense eigh!"
        assert q3.sharding.is_equivalent_to(face3, 3)
        q3_np = np.asarray(jax.device_get(q3))
        # Row 0: 3-fold multiplet at index 15,16,17 -> closed count = 18
        assert len(s3[0]) == width + 2
        assert len(s3[1]) == width
        assert len(s3[2]) == 0
        assert float(np.max(np.abs(q3_np[2]))) == 0.0
        for idx, mat_raw in ((0, 0.5 * (m3_np[0] + m3_np[0].conj().T)), (1, m1)):
            c = len(s3[idx])
            w_ref, v_ref = np.linalg.eigh(mat_raw)
            w_ref, v_ref = w_ref[::-1][:c], v_ref[:, ::-1][:, :c]
            q_c = q3_np[idx, :, :c]
            np.testing.assert_allclose(s3[idx], w_ref, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(q_c.conj().T @ q_c, np.eye(c), atol=1e-12)
            proj_err = np.linalg.norm(q_c @ q_c.conj().T - v_ref @ v_ref.conj().T)
            assert proj_err < 1e-11, f"Row {idx} subspace projector error {proj_err}"
        # Row 1 TRIM realness preserved (subspace projector P = Q Q^H is real; ROCm-safe)
        q_trim = q3_np[1, :, :len(s3[1])]
        assert float(np.max(np.abs((q_trim @ q_trim.conj().T).imag))) < 1e-12

        # (b) 4D face stack with herm_sign=-1.0 (imaginary samples)
        q4, s4 = td.leading_response_directions(
            w4_dev, width, herm_sign=-1.0, eigh_plan=eigh_plan,
            column_extent=extent, multiplet_tol=1e-6,
        )
        assert fb_calls == [], "4D face subspace-eigh unexpectedly fell back to dense eigh!"
        assert q4.sharding.is_equivalent_to(face4, 4)
        q4_np = np.asarray(jax.device_get(q4))
        for b in range(2):
            for s in range(2):
                c = len(s4[b][s])
                assert c == width
                target = -0.5 * (w4_np[b, s] + w4_np[b, s].conj().T)
                w_ref, v_ref = np.linalg.eigh(target)
                w_ref, v_ref = w_ref[::-1][:c], v_ref[:, ::-1][:, :c]
                q_c = q4_np[b, s, :, :c]
                np.testing.assert_allclose(s4[b][s], w_ref, rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(q_c.conj().T @ q_c, np.eye(c), atol=1e-12)
                proj_err = np.linalg.norm(q_c @ q_c.conj().T - v_ref @ v_ref.conj().T)
                assert proj_err < 1e-11

        # (c) Real compiled XLA HLO + zero-pinned-device-array closure check
        kern = td._leading_subspace_face_kernel(mesh, n, width, 48, n * np.finfo(np.float64).eps, 1e-6)
        # Recursively verify closure pins zero concrete jax.Arrays (prevents 71-268 MiB HBM leak)
        seen_ids: set[int] = set()
        pinned_arrays: list[tuple[int, ...]] = []

        def _scan_closure(obj):
            oid = id(obj)
            if oid in seen_ids:
                return
            seen_ids.add(oid)
            if isinstance(obj, jax.Array):
                pinned_arrays.append(tuple(int(d) for d in obj.shape))
                return
            if hasattr(obj, "__closure__") and obj.__closure__:
                for cell in obj.__closure__:
                    try:
                        _scan_closure(cell.cell_contents)
                    except ValueError:
                        pass
            if hasattr(obj, "__wrapped__"):
                _scan_closure(obj.__wrapped__)

        _scan_closure(kern)
        assert pinned_arrays == [], f"_leading_subspace_face_kernel closure pinned jax.Arrays: {pinned_arrays}"

        a_one = device_put_process_local(m1[None], face3)
        rep_sh = NamedSharding(mesh, P())
        hlo = kern.lower(a_one, device_put_process_local(np.float64(1.0), rep_sh)).compile().as_text()
        assert "cholesky" in hlo.lower()
        assert f"c128[1,{n // 2},24]" in hlo, "Expected sharded face panel c128[1,n/2,ell/2] in XLA HLO"
        assert f"c128[1,{n},48]" not in hlo, "Replicated (1, n, ell) probe leaked into XLA HLO"
        assert f"c128[1,{n},{n}]" not in hlo, "Replicated (1, n, n) matrix leaked into XLA HLO"
        assert "c128[1,48,48]" in hlo and "c128[1,48,48]{2,1,0} constant(" not in hlo


def test_opt_b_face_subspace_rank_deficient_zero_and_exact_fallbacks(monkeypatch):
    """Rank-deficient/zero/anti-Hermitian succeed cleanly; indefinite/flat/non-Hermitian fall back."""
    from common.collectives import device_put_process_local
    import distrib_la
    from gw import tangential_directions as td

    mesh = _mesh2x2()
    n, width = 160, 16
    face3 = NamedSharding(mesh, P(None, "x", "y"))
    eigh_plan = distrib_la.plan("eigh", mesh, n=n, backend="off")
    extent = lambda w: max(2, -(-int(w) // 4) * 4)

    fb_calls: list[int] = []
    orig_le = distrib_la.leading_eigenvectors

    def _spy_le(*args, **kwargs):
        fb_calls.append(1)
        return orig_le(*args, **kwargs)

    td._leading_subspace_face_kernel.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(td, "_SUBSPACE_EIGH_MIN_N", 96)
        mp.setattr(td, "_SUBSPACE_FACE_BATCH_MIN_N", 96)
        mp.setattr(distrib_la, "leading_eigenvectors", _spy_le)

        # (a) Rank-deficient (rank=10 < width=16 < ell=48) triggers CholQR2 -> eigh fallback inside kernel
        m_low = _make_decay_herm(n, seed=4401, rank=10)
        q_low, s_low = td.leading_response_directions(
            device_put_process_local(m_low[None], face3), width,
            herm_sign=1.0, eigh_plan=eigh_plan, column_extent=extent, multiplet_tol=1e-6,
        )
        assert fb_calls == [], "Rank-deficient PSD should certify without dense eigh fallback"
        assert len(s_low[0]) == 10
        w_ref, v_ref = np.linalg.eigh(m_low)
        w_ref, v_ref = w_ref[::-1][:10], v_ref[:, ::-1][:, :10]
        q_c = np.asarray(jax.device_get(q_low))[0, :, :10]
        np.testing.assert_allclose(s_low[0], w_ref, rtol=1e-11, atol=1e-11)
        assert np.linalg.norm(q_c @ q_c.conj().T - v_ref @ v_ref.conj().T) < 1e-11

        # (b) Exact-zero matrix & purely anti-Hermitian matrix with herm_sign=+1.0 -> c=0, zero NaNs
        z_mat = np.zeros((1, n, n), dtype=np.complex128)
        q_z, s_z = td.leading_response_directions(
            device_put_process_local(z_mat, face3), width,
            herm_sign=1.0, eigh_plan=eigh_plan, column_extent=extent, multiplet_tol=1e-6,
        )
        assert fb_calls == []
        assert len(s_z[0]) == 0 and float(np.max(np.abs(jax.device_get(q_z)))) == 0.0

        ah_mat = (1j * np.eye(n, dtype=np.complex128))[None]
        q_ah, s_ah = td.leading_response_directions(
            device_put_process_local(ah_mat, face3), width,
            herm_sign=1.0, eigh_plan=eigh_plan, column_extent=extent, multiplet_tol=1e-6,
        )
        assert fb_calls == []
        assert len(s_ah[0]) == 0 and float(np.max(np.abs(jax.device_get(q_ah)))) == 0.0

        # (c) Indefinite matrix -> cleanly returns ok=False and falls back to exact eigh
        m_indef = _make_decay_herm(n, seed=4402, indefinite=True)
        q_ind, s_ind = td.leading_response_directions(
            device_put_process_local(m_indef[None], face3), width,
            herm_sign=0.0, eigh_plan=eigh_plan, column_extent=extent, multiplet_tol=1e-6,
        )
        assert len(fb_calls) == 1, "Indefinite matrix must fall back to exact eigh"
        w_ref, _ = np.linalg.eigh(m_indef)
        np.testing.assert_allclose(s_ind[0], w_ref[::-1][:width], rtol=1e-12, atol=1e-12)

        # (d) Flat stalling spectrum -> bails out early and falls back to exact eigh
        m_flat = _make_decay_herm(n, seed=4403, flat=True)
        q_fl, s_fl = td.leading_response_directions(
            device_put_process_local(m_flat[None], face3), width,
            herm_sign=1.0, eigh_plan=eigh_plan, column_extent=extent, multiplet_tol=1e-6,
        )
        assert len(fb_calls) == 2, "Flat stalling spectrum must fall back cleanly to exact eigh"
        w_ref, _ = np.linalg.eigh(m_flat)
        np.testing.assert_allclose(s_fl[0], w_ref[::-1][:width], rtol=1e-12, atol=1e-12)

        # (e) Non-Hermitian matrix with herm_sign=0.0 -> falls back and triggers exact GATE refusal
        rng = np.random.default_rng(4404)
        m_nonherm = rng.standard_normal((1, n, n)) + 1j * rng.standard_normal((1, n, n))
        with pytest.raises(ValueError, match="Hermitian|GATE"):
            td.leading_response_directions(
                device_put_process_local(m_nonherm, face3), width,
                herm_sign=0.0, eigh_plan=eigh_plan, column_extent=extent, multiplet_tol=1e-6,
            )
        assert len(fb_calls) == 3

        # (f) Multi-scale / q=Gamma head-body spectra (kappa > 1e6) MUST NOT silently drop modes!
        for case_idx, w_spec in enumerate((
            np.concatenate([[1e4], np.geomspace(1e-3, 1e-5, 31), np.zeros(n - 32)]),
            np.concatenate([np.geomspace(1.0, 0.1, 10), np.geomspace(1e-8, 1e-9, 22), np.zeros(n - 32)]),
        )):
            rng_g = np.random.default_rng(4500 + case_idx)
            a_g = rng_g.standard_normal((n, n)) + 1j * rng_g.standard_normal((n, n))
            u_g, _ = np.linalg.qr(a_g)
            m_gamma = (u_g * w_spec[None, :]) @ u_g.conj().T
            m_gamma = 0.5 * (m_gamma + m_gamma.conj().T)
            q_g, s_g = td.leading_response_directions(
                device_put_process_local(m_gamma[None], face3), width,
                herm_sign=1.0, eigh_plan=eigh_plan, column_extent=extent, multiplet_tol=1e-6,
            )
            w_ref = np.linalg.eigh(m_gamma)[0][::-1][:width]
            assert len(s_g[0]) == width, (
                f"Multi-scale/q=Gamma case {case_idx} silently dropped modes: got {len(s_g[0])}, want {width}"
            )
            np.testing.assert_allclose(s_g[0], w_ref, rtol=1e-11, atol=1e-11)
            q_c = np.asarray(jax.device_get(q_g))[0, :, :width]
            np.testing.assert_allclose(q_c.conj().T @ q_c, np.eye(width), atol=1e-11)


def test_opt_a_partial_cover_cache_inv_populates_hi_once(tmp_path, monkeypatch):
    """When _COULOMB_ROOTS has a partial cover with only H_inv or cold moments runs with cache_inv=True."""
    from common import collectives
    from gw import response_bank as rb
    from gw import _bank_coulomb as bc
    from gw.tangential_recipe import CapacityLedger
    from gw.tangential_screening import _coulomb_resource
    from gw.w_dyson import response_coulomb_powers
    from symmetry_maps import QirrOperator

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    nq, n = 4, 8
    v_np = _make_psd_v(nq, n, seed=4601, null_mode=True)
    v_dev = collectives.device_put_process_local(v_np, face)
    v_host = collectives.spill_to_q_host(v_dev, delete=False)

    basis = _BasisStub(n_packed=n, n_logical=n, n_canonical=n)
    meta = NS(nk_tot=nq, nspinor=1, n_rmu=n, mu_basis=basis)
    meta.tangential_capacity = CapacityLedger(meta, mesh_xy=mesh, device_budget_bytes=1 << 36)
    meta.tangential_capacity.live_stages = ()
    sym = NS(q_irr_full_idx=np.arange(nq, dtype=np.int64))
    cfg = NS(backend=NS(linalg="off"), debug=NS(sigma_freq_debug_output=False))

    rb.release_coulomb_cache()
    calls: list[tuple[bool, bool]] = []
    orig_staged = bc._coulomb_roots_staged_1q

    def _spy(*args, **kwargs):
        calls.append((bool(kwargs.get("need_sqrt", True)), bool(kwargs.get("need_inv", True))))
        return orig_staged(*args, **kwargs)

    try:
        coul = _coulomb_resource(QirrOperator.whole_zone(v_host), meta, sym, mesh)
        bank_st = dict(
            coulomb=coul, identity={"test": "opt_a_partial"}, root=str(tmp_path), _force_staged_roots="host"
        )
        rcpt = rb._receipt("coulomb", {}, bank_st)
        exe = rb._bank_execution(meta, mesh, rcpt, cfg)
        with monkeypatch.context() as mp:
            mp.setattr(rb, "_coulomb_roots_staged_1q", _spy)
            mp.setattr(bc, "_coulomb_roots_staged_1q", _spy)
            # Cold bank-restart moments call: need_inv=False, cache_inv=True on full (0, nq)
            h_m, hi_m, _ = rb._coulomb_batch(
                meta, cfg, bank_st, mesh, (0, nq), exe, need_inv=False, cache_inv=True
            )
            assert h_m is not None and hi_m is None
            assert calls == [(True, True)]
            # Stage 4 follow-up gets 0-eigh cache hit!
            h_none, hi_s4, _ = response_coulomb_powers(
                meta, cfg, mesh_xy=mesh, bank_io=bank_st, q_span=(0, nq), need_sqrt=False
            )
            assert h_none is None and hi_s4 is not None
            assert len(calls) == 1
    finally:
        rb.release_coulomb_cache()
        collectives.release_host_spill(v_host)
        if not v_dev.is_deleted():
            v_dev.delete()


def test_opt_c_face_chol_qr2_scholqr3_and_rsvd_distributed_zero_ortho_eigh(monkeypatch):
    """face_chol_qr2 handles well-conditioned (CholQR2), kappa=1e9 (sCholQR3), and rank-deficient;
    _rsvd_face_distributed calls eigh_plan.batched ONLY for 2*ell dilation (0 ortho eighs)."""
    from common.collectives import device_put_process_local
    import distrib_la
    from gw import tangential_directions as td

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    n, ell = 64, 16

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=(face, rep))
    def _qr_no_fb(y):
        return distrib_la.face_chol_qr2(y, mesh, fallback_eigh=False, return_ok=True, shifted=True)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=face)
    def _qr_with_fb(y):
        return distrib_la.face_chol_qr2(y, mesh, fallback_eigh=True, shifted=True)

    rng = np.random.default_rng(4701)
    u_base, _ = np.linalg.qr(rng.standard_normal((n, ell)) + 1j * rng.standard_normal((n, ell)))
    v_base, _ = np.linalg.qr(rng.standard_normal((ell, ell)) + 1j * rng.standard_normal((ell, ell)))

    # (a) Well-conditioned (kappa=10) AND ill-conditioned (kappa=1e9 -> sCholQR3) succeed with 0 eigh!
    for kappa in (10.0, 1e9):
        sv = np.geomspace(1.0, 1.0 / kappa, ell)
        y_np = ((u_base * sv[None, :]) @ v_base.conj().T)[None]
        q_dev, ok_dev = _qr_no_fb(device_put_process_local(y_np, face))
        assert bool(jax.device_get(ok_dev)) is True, f"sCholQR3 failed at kappa={kappa}"
        q_h = np.asarray(jax.device_get(q_dev))[0]
        np.testing.assert_allclose(q_h.conj().T @ q_h, np.eye(ell), atol=1e-12)
        # Span preservation: Q Q^H Y == Y
        np.testing.assert_allclose(q_h @ (q_h.conj().T @ y_np[0]), y_np[0], rtol=1e-11, atol=1e-11)

    # (b) Rank-deficient (rank=8 < ell=16) returns ok=False without fallback, and exact rank-8 with fallback
    sv_rd = np.concatenate([np.geomspace(1.0, 0.1, 8), np.zeros(ell - 8)])
    y_rd = ((u_base * sv_rd[None, :]) @ v_base.conj().T)[None]
    _, ok_rd = _qr_no_fb(device_put_process_local(y_rd, face))
    assert bool(jax.device_get(ok_rd)) is False
    q_rd = np.asarray(jax.device_get(_qr_with_fb(device_put_process_local(y_rd, face))))[0]
    gram_rd = q_rd.conj().T @ q_rd
    eig_rd = np.sort(np.linalg.eigvalsh(gram_rd))
    np.testing.assert_allclose(eig_rd[:ell - 8], 0.0, atol=1e-12)
    np.testing.assert_allclose(eig_rd[ell - 8:], 1.0, atol=1e-12)

    # (c) _rsvd_face_distributed runs ZERO ell x ell ortho eighs (only 2*ell dilation eigh)!
    w_full = _make_decay_herm(n, seed=4702)
    eigh_plan = distrib_la.plan("eigh", mesh, n=n, backend="auto")
    eigh_sizes: list[int] = []
    plan_cls = type(eigh_plan)
    orig_batched_fn = plan_cls.batched

    def _spy_batched(self, a, *args, **kwargs):
        eigh_sizes.append(int(a.shape[-1]))
        return orig_batched_fn(self, a, *args, **kwargs)

    with monkeypatch.context() as mp:
        mp.setattr(plan_cls, "batched", _spy_batched)
        s_d, v_d = td._rsvd_face_distributed(
            device_put_process_local(w_full[None], face), mesh, n, ell, eigh_plan=eigh_plan, k_cert=8
        )
    assert all(sz == 2 * ell for sz in eigh_sizes) and len(eigh_sizes) >= 1, (
        f"Expected ONLY 2*ell={2*ell} dilation eighs (0 ell={ell} ortho eighs), got {eigh_sizes}"
    )
    s_ref = np.linalg.svd(w_full, compute_uv=False)
    np.testing.assert_allclose(np.asarray(jax.device_get(s_d))[0, :8], s_ref[:8], rtol=1e-11, atol=1e-11)


def test_opt_c_face_per_row_fallback_and_thin_partner_dedupe(monkeypatch):
    """Per-row face fallback preserves converged rows; thin partner dedupe matches dense (<1e-12)."""
    from common.collectives import device_put_process_local
    import distrib_la
    from gw import tangential_directions as td

    mesh = _mesh2x2()
    n, width = 160, 16
    face3 = NamedSharding(mesh, P(None, "x", "y"))
    face4 = NamedSharding(mesh, P(None, None, "x", "y"))
    batch3 = NamedSharding(mesh, P(("x", "y"), None, None))
    eigh_plan = distrib_la.plan("eigh", mesh, n=n, backend="off")
    extent = lambda w: max(4, -(-int(w) // 4) * 4)

    # (a) Per-row face fallback: 4D (1, 2, n, n) where sample 0 converges and sample 1 is indefinite
    m_good = _make_decay_herm(n, seed=4801, sign=1.0)
    m_bad = _make_decay_herm(n, seed=4802, sign=1.0, indefinite=True)
    w4 = np.stack([m_good, m_bad], axis=0)[None]
    fb_shapes: list[tuple[int, ...]] = []
    orig_le = distrib_la.leading_eigenvectors

    def _spy_le(mat, *args, **kwargs):
        fb_shapes.append(tuple(int(d) for d in mat.shape))
        return orig_le(mat, *args, **kwargs)

    td._leading_subspace_face_kernel.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(td, "_SUBSPACE_EIGH_MIN_N", 96)
        mp.setattr(td, "_SUBSPACE_FACE_BATCH_MIN_N", 96)
        mp.setattr(distrib_la, "leading_eigenvectors", _spy_le)
        q4, s4 = td.leading_response_directions(
            device_put_process_local(w4, face4), width, herm_sign=0.0,
            eigh_plan=eigh_plan, column_extent=extent, multiplet_tol=1e-6,
        )
    # ONLY the single bad row (1, n, n) fell back (NOT the whole (1, 2, n, n) stack)!
    assert fb_shapes == [(1, n, n)], f"Expected per-row (1,n,n) fallback only, got {fb_shapes}"
    for s_idx, mat in enumerate((m_good, m_bad)):
        w_ref = np.linalg.eigh(mat)[0][::-1][:width]
        np.testing.assert_allclose(s4[0][s_idx], w_ref, rtol=1e-12, atol=1e-12)

    # (b) Thin partner dedupe parity vs dense leading_eigenvectors_above on BOTH batch and face!
    n_p, r_p, b_p = 64, 8, 4
    rng = np.random.default_rng(4810)
    q_np = np.zeros((b_p, n_p, r_p), dtype=np.complex128)
    o_np = np.zeros((b_p, n_p, r_p), dtype=np.complex128)
    for i in range(b_p):
        u_q, _ = np.linalg.qr(rng.standard_normal((n_p, r_p)) + 1j * rng.standard_normal((n_p, r_p)))
        q_np[i] = u_q
        if i == 0:
            # TRS row: O lies strictly in span(Q) -> partner count == 0
            o_np[i] = u_q @ (rng.standard_normal((r_p, r_p)) + 1j * rng.standard_normal((r_p, r_p)))
        else:
            # Magnetic / non-TRS row: orthogonal component with distinct + degenerate modes
            u_perp, _ = np.linalg.qr(
                (np.eye(n_p) - u_q @ u_q.conj().T)
                @ (rng.standard_normal((n_p, 4)) + 1j * rng.standard_normal((n_p, 4)))
            )
            c_in = rng.standard_normal((r_p, r_p)) + 1j * rng.standard_normal((r_p, r_p))
            o_np[i] = u_q @ c_in + u_perp @ np.diag([2.0, 0.8, 0.8, 1e-5]) @ rng.standard_normal((4, r_p))

    eigh_p = distrib_la.plan("eigh", mesh, n=n_p, backend="off")
    for layout_name, sh in (("batch", batch3), ("face", face3)):
        k_ops = td._round_kernels(mesh, layout_name)
        q_dev = device_put_process_local(q_np, sh)
        o_dev = device_put_process_local(o_np, sh)
        real_arg = 3 if layout_name == "batch" else 4
        # Dense reference via kernels.dedupe + distrib_la.leading_eigenvectors_above
        top_ref, perp_ref = k_ops.dedupe(q_dev, o_dev)
        q_ref, c_ref = distrib_la.leading_eigenvectors_above(
            perp_ref, top_ref, 1e-2, real=real_arg, eigh_plan=eigh_p,
            column_extent=extent, multiplet_tol=1e-6,
            real_rows=(None if layout_name == "face" else real_arg),
        )
        dense_calls: list[int] = []
        orig_above = distrib_la.leading_eigenvectors_above

        def _spy_above(*a, **kw):
            dense_calls.append(1)
            return orig_above(*a, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(distrib_la, "leading_eigenvectors_above", _spy_above)
            q_thin, c_thin = td._round_partner_directions(
                q_dev, o_dev, 1e-2, real=real_arg, kernels=k_ops,
                eigh_plan=eigh_p, column_extent=extent, tol=1e-6,
            )
        assert dense_calls == [], f"{layout_name} thin partner dedupe fell back to dense O(n^3) eigh!"
        assert c_thin == c_ref, f"{layout_name} counts mismatch: {c_thin} vs {c_ref}"
        assert c_thin[0] == 0
        if layout_name == "batch":
            assert c_thin[3] == 0  # synthetic row masked
        q_thin_h = np.asarray(jax.device_get(q_thin))
        q_ref_h = np.asarray(jax.device_get(q_ref))
        for i, ci in enumerate(c_thin):
            if ci > 0:
                qt = q_thin_h[i, :, :ci]
                qr = q_ref_h[i, :, :ci]
                np.testing.assert_allclose(qt.conj().T @ qt, np.eye(ci), atol=1e-12)
                assert np.linalg.norm(qt @ qt.conj().T - qr @ qr.conj().T) < 1e-11
            else:
                assert float(np.max(np.abs(q_thin_h[i]))) == 0.0


def test_w3_adaptive_rsvd_doubling_and_batch_reshard_bypass(monkeypatch):
    """Wave 3/4: adaptive 4x rSVD ladder certifies low-rank on ell=128, steps cleanly on high-rank, batches small face subspace stacks, and bypasses large stacks to batch_reshard."""
    from types import SimpleNamespace
    from common.collectives import device_put_process_local
    import distrib_la
    from gw import tangential_directions as td

    mesh = _mesh2x2()
    # 1. Adaptive 4x ladder sizing at L6 and 8x8 supercell scales
    assert td._rsvd_adaptive_ladder(11280, 705, 1412, mesh=mesh, face_mode=True) == (128, 512, 1412)
    assert td._rsvd_adaptive_ladder(60000, 3750, 7500, mesh=mesh, face_mode=True) == (128, 512, 2048, 7500)
    assert td._rsvd_adaptive_ladder(256, 40, 80, mesh=mesh, face_mode=True) == (80,)
    # The first rung worth trying for a known number of directions (it certifies three quarters of its columns).
    assert [td._first_rung((128, 512, 1600), r) for r in (0, 96, 97, 384, 385, 800)] == [0, 0, 1, 1, 2, 2]
    assert [td._first_rung((128, 512, 2048, 3200), r) for r in (1536, 1537)] == [2, 3] and td._first_rung((80,), 40) == 0

    # 2. Adaptive stepping runtime: rank=20 stops at ell=128; rank=105 steps 128 -> 200 (both < 1e-12 parity)
    n, cap = 512, 100
    face3 = NamedSharding(mesh, P(None, "x", "y"))
    eigh_p = distrib_la.plan("eigh", mesh, n=n, backend="off")
    extent = lambda w: max(4, -(-int(w) // 4) * 4)
    rng = np.random.default_rng(20261220)
    u_full, _ = np.linalg.qr(rng.standard_normal((n, 140)) + 1j * rng.standard_normal((n, 140)))
    v_full, _ = np.linalg.qr(rng.standard_normal((n, 140)) + 1j * rng.standard_normal((n, 140)))

    probed_ells: list[int] = []
    orig_fk = td._rsvd_face_kernel

    def _spy_fk(m, n_arg, ell_arg, *a, **kw):
        probed_ells.append(int(ell_arg))
        return orig_fk(m, n_arg, ell_arg, *a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(td, "_rsvd_face_kernel", _spy_fk)
        # (a) Low-rank (20 active modes > tau=1e-2): certifies on rung 1 (ell=128) only!
        s20 = np.concatenate([np.geomspace(1.0, 0.05, 20), np.geomspace(1e-4, 1e-8, 120)])
        w_low = ((u_full * s20[None, :]) @ v_full.conj().T)[None]
        probed_ells.clear()
        q_low, s_low = td._randomized_right_singular_vectors(
            device_put_process_local(w_low, face3), 1e-2,
            eigh_plan=eigh_p, column_extent=extent, multiplet_tol=1e-6, max_rank=cap,
        )
        assert probed_ells == [128], f"Rank-20 matrix should stop at ell=128, probed {probed_ells}"
        np.testing.assert_allclose(s_low[0], s20[:20], rtol=1e-11, atol=1e-11)

        # (b) High-rank (105 active modes > tau=1e-2, capped at 100): steps 128 -> 200 cleanly!
        s105 = np.concatenate([np.geomspace(1.0, 0.05, 105), np.geomspace(1e-4, 1e-8, 35)])
        w_hi = ((u_full * s105[None, :]) @ v_full.conj().T)[None]
        probed_ells.clear()
        q_hi, s_hi = td._randomized_right_singular_vectors(
            device_put_process_local(w_hi, face3), 1e-2,
            eigh_plan=eigh_p, column_extent=extent, multiplet_tol=1e-6, max_rank=cap,
        )
        assert probed_ells == [128, 200], f"Rank-105 matrix should step 128->200, probed {probed_ells}"
        np.testing.assert_allclose(s_hi[0], s105[:cap], rtol=1e-11, atol=1e-11)

    # 3. Small multi-matrix face stack (n_flat=2):
    #    - Under distributed-only eigh plan (_sr_parallel=False), runs ONE batched face subspace kernel.
    #    - Under parallel batch_reshard plan (_sr_parallel=True) at small n < 4096 or n_flat=6 > 4,
    #      bypasses face subspace cleanly to batch_reshard (even when is_native=True).
    n_b, w_b = 160, 12
    m_pair = np.stack([_make_decay_herm(n_b, seed=4901), _make_decay_herm(n_b, seed=4902)], axis=0)
    m_six = np.stack([_make_decay_herm(n_b, seed=4910 + i) for i in range(6)], axis=0)
    eigh_off = distrib_la.plan("eigh", mesh, n=n_b, backend="off")

    class _FakeParallelPlan:
        def __init__(self, inner, *, is_native: bool = True, route=distrib_la.ROUTE_BATCH_RESHARD, rounds: int = 2):
            self._inner = inner
            self.mesh = inner.mesh
            self.is_native = is_native
            self.budget_bytes = 32 << 30
            self._route = route
            self._rounds = rounds

        def stack_route(self, shape, dtype, op="eigh", traced=True):
            assert traced is False
            return SimpleNamespace(route=self._route, rounds=self._rounds)

        def __getattr__(self, name):
            return getattr(self._inner, name)

    batched_shapes: list[tuple[int, ...]] = []
    orig_sub_factory = td._leading_subspace_face_kernel

    def _spy_sub_batched(*a, **kw):
        inner_fn = orig_sub_factory(*a, **kw)

        def _wrapped(mat_in, herm_dev):
            batched_shapes.append(tuple(int(d) for d in mat_in.shape))
            return inner_fn(mat_in, herm_dev)

        return _wrapped

    td._leading_subspace_face_kernel.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(td, "_SUBSPACE_EIGH_MIN_N", 96)
        mp.setattr(td, "_leading_subspace_face_kernel", _spy_sub_batched)
        q_pair, s_pair = td.leading_response_directions(
            device_put_process_local(m_pair, face3), w_b,
            herm_sign=1.0,
            eigh_plan=_FakeParallelPlan(eigh_off, is_native=True, route=distrib_la.ROUTE_SCAN, rounds=2),
            column_extent=extent, multiplet_tol=1e-6,
        )
    assert batched_shapes == [(1, n_b, n_b), (1, n_b, n_b)], (
        f"Expected strictly b=1 (1,n,n) subspace calls, got {batched_shapes}"
    )
    for i in range(2):
        w_ref = np.linalg.eigh(m_pair[i])[0][::-1][:w_b]
        np.testing.assert_allclose(s_pair[i], w_ref, rtol=1e-12, atol=1e-12)

    sub_calls: list[int] = []
    le_shapes: list[tuple[int, ...]] = []
    orig_le = distrib_la.leading_eigenvectors

    def _spy_sub_forbid(*a, **kw):
        sub_calls.append(1)
        raise AssertionError("Should not enter face subspace when batch_reshard runs >=2 in parallel")

    def _spy_le(mat, *a, **kw):
        le_shapes.append(tuple(int(d) for d in mat.shape))
        kw["eigh_plan"] = eigh_off
        return orig_le(mat, *a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(td, "_SUBSPACE_EIGH_MIN_N", 96)
        mp.setattr(td, "_leading_subspace_face_kernel", _spy_sub_forbid)
        mp.setattr(distrib_la, "leading_eigenvectors", _spy_le)
        td.leading_response_directions(
            device_put_process_local(m_pair, face3), w_b,
            herm_sign=1.0, eigh_plan=_FakeParallelPlan(eigh_off, is_native=True, rounds=1),
            column_extent=extent, multiplet_tol=1e-6,
        )
        td.leading_response_directions(
            device_put_process_local(m_six, face3), w_b,
            herm_sign=1.0, eigh_plan=_FakeParallelPlan(eigh_off, is_native=True, rounds=2),
            column_extent=extent, multiplet_tol=1e-6,
        )
    assert sub_calls == [] and le_shapes == [(2, n_b, n_b), (6, n_b, n_b)]


def test_w4_rsvd_algebraic_tail_cert_floor_4d_and_act_body(monkeypatch):
    """Wave 4: algebraic-tail tau=1e-2 certifies at ell=128, strict tau=1e-6 certifies accurately,
    krylov=False uses true power contraction, 4D rSVD matches distrib_la (<1e-12), and face _act_body matches."""
    from common.collectives import device_put_process_local
    import distrib_la
    from gw import tangential_directions as td

    mesh = _mesh2x2()
    face3 = NamedSharding(mesh, P(None, "x", "y"))
    face4 = NamedSharding(mesh, P(None, None, "x", "y"))
    batch4 = NamedSharding(mesh, P(("x", "y"), None, None, None))
    extent = lambda w: max(4, -(-int(w) // 4) * 4)

    # (a) _rsvd_cert_floor_for_tau scales as 0.5 * tau clamped to [1e-12, 0.25] (1e-4 for None)
    assert td._rsvd_cert_floor_for_tau(None) == pytest.approx(1e-4)
    assert td._rsvd_cert_floor_for_tau(1e-2) == pytest.approx(5e-3)
    assert td._rsvd_cert_floor_for_tau(1e-6) == pytest.approx(5e-7)
    assert td._rsvd_cert_floor_for_tau(1e-15) == pytest.approx(1e-12)
    assert td._rsvd_cert_floor_for_tau(1.0) == pytest.approx(0.25)

    # (b) _rsvd_need_more krylov=False uses true power contraction (bails early vs Chebyshev)
    ok_f = np.array([False])
    ratio_f = np.array([1e4])
    rho_f = np.array([0.90])
    assert bool(jax.device_get(td._rsvd_need_more(ok_f, ratio_f, rho_f, np.int32(0), 4, krylov=True))) is True
    assert bool(jax.device_get(td._rsvd_need_more(ok_f, ratio_f, rho_f, np.int32(0), 4, krylov=False))) is False

    # (c) Realistic algebraic-tail s_j = (1 + 0.44 * j)^{-2} certifies at ell=128 under tau=1e-2,
    #     and strict tau=1e-6 certifies modes down to 2e-6 without falling back.
    n, cap = 512, 100
    eigh_p = distrib_la.plan("eigh", mesh, n=n, backend="off")
    rng = np.random.default_rng(20261221)
    u_full, _ = np.linalg.qr(rng.standard_normal((n, 200)) + 1j * rng.standard_normal((n, 200)))
    v_full, _ = np.linalg.qr(rng.standard_normal((n, 200)) + 1j * rng.standard_normal((n, 200)))

    s_alg = (1.0 + 0.44 * np.arange(200, dtype=np.float64)) ** (-2.0)
    w_alg = ((u_full * s_alg[None, :]) @ v_full.conj().T)[None]
    k_alg = int(np.count_nonzero(s_alg > 1e-2 * s_alg[0]))
    assert 15 <= k_alg <= 25

    probed_ells: list[int] = []
    orig_fk = td._rsvd_face_kernel

    def _spy_fk(m, n_arg, ell_arg, *a, **kw):
        probed_ells.append(int(ell_arg))
        return orig_fk(m, n_arg, ell_arg, *a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(td, "_rsvd_face_kernel", _spy_fk)
        q_alg, s_got_alg = td._randomized_right_singular_vectors(
            device_put_process_local(w_alg, face3), 1e-2,
            eigh_plan=eigh_p, column_extent=extent, multiplet_tol=1e-6, max_rank=cap,
        )
        assert probed_ells == [128], f"Algebraic tail under tau=1e-2 should certify at ell=128, probed {probed_ells}"
        assert len(s_got_alg[0]) == k_alg
        np.testing.assert_allclose(s_got_alg[0], s_alg[:k_alg], rtol=1e-11, atol=1e-11)
        q_alg_h = np.asarray(jax.device_get(q_alg))[0, :, :k_alg]
        v_ref_alg = v_full[:, :k_alg]
        assert np.linalg.norm(q_alg_h @ q_alg_h.conj().T - v_ref_alg @ v_ref_alg.conj().T) < 1e-11

        # Strict tau=1e-6 (cert_floor=5e-7): certifies all 36 modes down to 2e-6 on ell=128!
        s_strict = np.concatenate([
            np.geomspace(1.0, 2e-6, 36),
            np.geomspace(4e-7, 1e-12, 164),
        ])
        w_strict = ((u_full * s_strict[None, :]) @ v_full.conj().T)[None]
        probed_ells.clear()
        q_st, s_got_st = td._randomized_right_singular_vectors(
            device_put_process_local(w_strict, face3), 1e-6,
            eigh_plan=eigh_p, column_extent=extent, multiplet_tol=1e-6, max_rank=cap,
        )
        assert probed_ells == [128], f"Strict tau=1e-6 should certify at ell=128, probed {probed_ells}"
        assert len(s_got_st[0]) == 36
        np.testing.assert_allclose(s_got_st[0], s_strict[:36], rtol=1e-10, atol=1e-12)
        q_st_h = np.asarray(jax.device_get(q_st))[0, :, :36]
        v_ref_st = v_full[:, :36]
        assert np.linalg.norm(q_st_h @ q_st_h.conj().T - v_ref_st @ v_ref_st.conj().T) < 1e-10

    # (d) 4D W (line:0 path) runs rSVD directly (0 fallback calls) on both face and batch layouts,
    #     matching distrib_la.right_singular_vectors to < 1e-12 with exact 4D sharding & nested spectra.
    n4, cap4 = 160, 16
    eigh_p4 = distrib_la.plan("eigh", mesh, n=n4, backend="off")
    rng4 = np.random.default_rng(20261222)
    w4_np = np.zeros((4, 2, n4, n4), dtype=np.complex128)
    for bi in range(4):
        for si in range(2):
            u4, _ = np.linalg.qr(rng4.standard_normal((n4, 32)) + 1j * rng4.standard_normal((n4, 32)))
            v4, _ = np.linalg.qr(rng4.standard_normal((n4, 32)) + 1j * rng4.standard_normal((n4, 32)))
            sv4 = np.concatenate([np.geomspace(1.0, 0.05, 8 + si), np.geomspace(1e-4, 1e-7, 24 - si)])
            w4_np[bi, si] = (u4 * sv4[None, :]) @ v4.conj().T

    for layout_name, arr_np, sh, real_r in (
        ("face_s1", w4_np[:2, :1], face4, None),
        ("face_ragged", w4_np[:3, :2], face4, 2),
        ("batch_ragged", w4_np, batch4, 3),
    ):
        w_dev = device_put_process_local(arr_np, sh)
        q_ref, s_ref = distrib_la.right_singular_vectors(
            w_dev[:real_r] if (layout_name.startswith("face") and real_r is not None) else w_dev,
            1e-2, eigh_plan=eigh_p4, column_extent=extent, multiplet_tol=1e-6,
            real_rows=None if layout_name.startswith("face") else real_r, max_rank=cap4,
        )
        fb_calls: list[int] = []
        orig_rsv = distrib_la.right_singular_vectors

        def _spy_rsv(*a, **kw):
            fb_calls.append(1)
            return orig_rsv(*a, **kw)

        with monkeypatch.context() as mp:
            mp.setattr(distrib_la, "right_singular_vectors", _spy_rsv)
            q_got, s_got = td._randomized_right_singular_vectors(
                w_dev, 1e-2, eigh_plan=eigh_p4, column_extent=extent,
                multiplet_tol=1e-6, real_rows=real_r, max_rank=cap4,
            )
        assert fb_calls == [], f"{layout_name}: 4D rSVD unexpectedly fell back to dense SVD"
        assert q_got.sharding.is_equivalent_to(sh, 4)
        assert len(s_got) == arr_np.shape[0] and all(len(row) == arr_np.shape[1] for row in s_got)
        q_got_h = np.asarray(jax.device_get(q_got))
        q_ref_h = np.asarray(jax.device_get(q_ref))
        n_live = arr_np.shape[0] if real_r is None else real_r
        for bi in range(arr_np.shape[0]):
            for si in range(arr_np.shape[1]):
                if bi >= n_live:
                    assert len(s_got[bi][si]) == 0
                    assert float(np.max(np.abs(q_got_h[bi, si]))) == 0.0
                    continue
                c = len(s_got[bi][si])
                assert c == len(s_ref[bi][si])
                np.testing.assert_allclose(s_got[bi][si], s_ref[bi][si], rtol=1e-12, atol=1e-12)
                qg = q_got_h[bi, si, :, :c]
                qr = q_ref_h[bi, si, :, :c]
                assert np.linalg.norm(qg @ qg.conj().T - qr @ qr.conj().T) < 1e-11

    # (e) Face _act_body with lax.cond + transa="C" matches exact W @ x and W^H @ x
    k_face = td._round_kernels(mesh, "face")
    n_act, r_act = 16, 4
    w_a = (rng4.standard_normal((2, 1, n_act, n_act)) + 1j * rng4.standard_normal((2, 1, n_act, n_act)))
    dw_a = (rng4.standard_normal((2, 1, n_act, n_act)) + 1j * rng4.standard_normal((2, 1, n_act, n_act)))
    x_a = (rng4.standard_normal((2, n_act, r_act)) + 1j * rng4.standard_normal((2, n_act, r_act)))
    pts = td.device_points(mesh, [0.7 + 0.3j])
    j0 = td.device_index(mesh, 0)
    w_ad = device_put_process_local(w_a, face4)
    dw_ad = device_put_process_local(dw_a, face4)
    x_ad = device_put_process_local(x_a, face3)
    for do_conj in (False, True):
        out_d, act_d = k_face.act(do_conj, (2.0, do_conj))(w_ad, dw_ad, j0, x_ad, pts, j0)
        z_sc = 2.0 * (np.conj(0.7 + 0.3j) if do_conj else (0.7 + 0.3j))
        op_w = np.conj(np.swapaxes(w_a[:, 0], -1, -2)) if do_conj else w_a[:, 0]
        op_dw = np.conj(np.swapaxes(dw_a[:, 0], -1, -2)) if do_conj else dw_a[:, 0]
        np.testing.assert_allclose(np.asarray(jax.device_get(out_d)), op_w @ x_a, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(np.asarray(jax.device_get(act_d)), (op_dw @ x_a) * z_sc, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("batch_b", [1, 2])
def test_w4_face_chol_qr2_local_row_fast_path_parity(dtype, batch_b):
    """Wave 4: face_chol_qr2 local-row fast path matches SUMMA path (<1e-13) across b=1,2,
    float64/complex128, sCholQR3 (kappa=1e9), extreme scale 1e+-200, rank-deficient, and zero."""
    from common.collectives import device_put_process_local
    import distrib_la

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    n, ell = 48, 12
    is_cpx = np.dtype(dtype) == np.dtype(np.complex128)
    rng = np.random.default_rng(20261223 + (100 if is_cpx else 0) + batch_b)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=(face, rep))
    def _qr_local(y):
        return distrib_la.face_chol_qr2(y, mesh, fallback_eigh=True, return_ok=True, shifted=True)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=(face, rep))
    def _qr_summa(y):
        return distrib_la.face_chol_qr2(
            y, mesh, fallback_eigh=True, return_ok=True, shifted=True, row_gather_cap_bytes=0,
        )

    def _rand_panel(sv_list):
        mats = []
        for sv in sv_list:
            a = rng.standard_normal((n, ell)) + (1j * rng.standard_normal((n, ell)) if is_cpx else 0.0)
            b = rng.standard_normal((ell, ell)) + (1j * rng.standard_normal((ell, ell)) if is_cpx else 0.0)
            u, _ = np.linalg.qr(a)
            v, _ = np.linalg.qr(b)
            mats.append(((u * sv[None, :]) @ v.conj().T).astype(dtype))
        return np.stack(mats, axis=0)

    # (a) Well-conditioned (CholQR2 fast path) & extreme scale (1e+-200): elementwise < 1e-13
    y_well = _rand_panel([np.geomspace(1.0, 0.1, ell) for _ in range(batch_b)])
    if batch_b == 2:
        y_well[0] *= 1e200
        y_well[1] *= 1e-200
    y_well_d = device_put_process_local(y_well, face)
    ql, okl = _qr_local(y_well_d)
    qs, oks = _qr_summa(y_well_d)
    assert bool(jax.device_get(okl)) is True and bool(jax.device_get(oks)) is True
    assert ql.sharding.is_equivalent_to(face, 3) and ql.dtype == np.dtype(dtype)
    ql_h, qs_h = np.asarray(jax.device_get(ql)), np.asarray(jax.device_get(qs))
    np.testing.assert_allclose(ql_h, qs_h, rtol=1e-13, atol=1e-13)
    for i in range(batch_b):
        np.testing.assert_allclose(ql_h[i].conj().T @ ql_h[i], np.eye(ell), atol=1e-13)

    # (b) Ill-conditioned kappa=1e9 (sCholQR3): orthonormal (<1e-13), exact span preservation
    #     Q Q^H Y == Y (<1e-13), and projector matches SUMMA within FP64 conditioning bound O(kappa * u).
    y_ill = _rand_panel([np.geomspace(1.0, 1e-9, ell) for _ in range(batch_b)])
    y_ill_d = device_put_process_local(y_ill, face)
    ql_i, okl_i = _qr_local(y_ill_d)
    qs_i, oks_i = _qr_summa(y_ill_d)
    assert bool(jax.device_get(okl_i)) is True and bool(jax.device_get(oks_i)) is True
    ql_ih, qs_ih = np.asarray(jax.device_get(ql_i)), np.asarray(jax.device_get(qs_i))
    for i in range(batch_b):
        np.testing.assert_allclose(ql_ih[i].conj().T @ ql_ih[i], np.eye(ell), atol=1e-13)
        np.testing.assert_allclose(ql_ih[i] @ (ql_ih[i].conj().T @ y_ill[i]), y_ill[i], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            ql_ih[i] @ ql_ih[i].conj().T, qs_ih[i] @ qs_ih[i].conj().T, rtol=1e-6, atol=1e-7,
        )

    # (c) Rank-deficient (rank = 6 < ell) & exact zero: ok=False, fallback projector matches SUMMA (<1e-12)
    sv_rd = np.concatenate([np.geomspace(1.0, 0.1, 6), np.zeros(ell - 6)])
    y_rd = _rand_panel([sv_rd for _ in range(batch_b)])
    if batch_b == 2:
        y_rd[1] = 0.0
    y_rd_d = device_put_process_local(y_rd, face)
    ql_r, okl_r = _qr_local(y_rd_d)
    qs_r, oks_r = _qr_summa(y_rd_d)
    assert bool(jax.device_get(okl_r)) is False and bool(jax.device_get(oks_r)) is False
    ql_rh, qs_rh = np.asarray(jax.device_get(ql_r)), np.asarray(jax.device_get(qs_r))
    np.testing.assert_allclose(ql_rh[0] @ ql_rh[0].conj().T, qs_rh[0] @ qs_rh[0].conj().T, atol=1e-12)
    if batch_b == 2:
        assert float(np.max(np.abs(ql_rh[1]))) == 0.0


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("batch_b", [1, 2])
def test_p0_3_face_chol_qr2_row_panel_scan_parity_and_hlo(dtype, batch_b):
    """P0-3: O(1) row-panel face_chol_qr2 matches SUMMA (<1e-13) for BOTH n_panel=1 and n_panel=3
    with non-divisible m_loc % h_row != 0, and emits zero (b, m_loc, ell) buffer in HLO when n_panel > 1."""
    from common.collectives import device_put_process_local
    import distrib_la

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    # n=50 on 2x2 (py=2) -> m_loc=25; disjoint all_to_all("y") row slabs use cap_slab_rows=5 ->
    # cap_rows=10, n_panel=3, h_row=9 (25 % 9 == 7 != 0), h_slab=ceil(9/2)=5.
    n, ell = 50, 12
    m_loc = n // 2
    cap_slab_expect = 5
    h_row_expect = 9
    assert m_loc % h_row_expect != 0
    is_cpx = np.dtype(dtype) == np.dtype(np.complex128)
    itemsize = int(np.dtype(dtype).itemsize)
    panel_bytes_3 = 2 * itemsize * batch_b * ell * cap_slab_expect
    rng = np.random.default_rng(20261224 + (100 if is_cpx else 0) + batch_b)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=(face, rep))
    def _qr_single(y):
        return distrib_la.face_chol_qr2(y, mesh, fallback_eigh=True, return_ok=True, shifted=True)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=(face, rep))
    def _qr_multi(y):
        return distrib_la.face_chol_qr2(
            y, mesh, fallback_eigh=True, return_ok=True, shifted=True,
            panel_bytes=panel_bytes_3,
        )

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=(face, rep))
    def _qr_multi_nofb(y):
        return distrib_la.face_chol_qr2(
            y, mesh, fallback_eigh=False, return_ok=True, shifted=True,
            panel_bytes=panel_bytes_3,
        )

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=(face, rep))
    def _qr_summa(y):
        return distrib_la.face_chol_qr2(
            y, mesh, fallback_eigh=True, return_ok=True, shifted=True, row_gather_cap_bytes=0,
        )

    def _rand_panel(sv_list):
        mats = []
        for sv in sv_list:
            a = rng.standard_normal((n, ell)) + (1j * rng.standard_normal((n, ell)) if is_cpx else 0.0)
            b = rng.standard_normal((ell, ell)) + (1j * rng.standard_normal((ell, ell)) if is_cpx else 0.0)
            u, _ = np.linalg.qr(a)
            v, _ = np.linalg.qr(b)
            mats.append(((u * sv[None, :]) @ v.conj().T).astype(dtype))
        return np.stack(mats, axis=0)

    # (a) Well-conditioned + extreme scale 1e+-200: elementwise < 1e-13 parity vs SUMMA
    y_well = _rand_panel([np.geomspace(1.0, 0.1, ell) for _ in range(batch_b)])
    if batch_b == 2:
        y_well[0] *= 1e200
        y_well[1] *= 1e-200
    y_well_d = device_put_process_local(y_well, face)
    q1, ok1 = _qr_single(y_well_d)
    qm, okm = _qr_multi(y_well_d)
    qmn, okmn = _qr_multi_nofb(y_well_d)
    qs, oks = _qr_summa(y_well_d)
    assert all(bool(jax.device_get(x)) for x in (ok1, okm, okmn, oks))
    q1_h, qm_h, qmn_h, qs_h = (np.asarray(jax.device_get(x)) for x in (q1, qm, qmn, qs))
    np.testing.assert_allclose(q1_h, qs_h, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(qm_h, qs_h, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(qmn_h, qs_h, rtol=1e-13, atol=1e-13)
    for i in range(batch_b):
        np.testing.assert_allclose(qm_h[i].conj().T @ qm_h[i], np.eye(ell), atol=1e-13)

    # (b) Compiled XLA HLO check: ZERO (b, m_loc, ell) buffer in HLO when n_panel > 1!
    dtype_tok = "c128" if is_cpx else "f64"
    for kern_name, kern in (("multi", _qr_multi), ("multi_nofb", _qr_multi_nofb)):
        hlo = kern.lower(y_well_d).compile().as_text()
        assert f"{dtype_tok}[{batch_b},{m_loc},{ell}]" not in hlo, (
            f"{kern_name}: O(sqrt(P)) buffer {dtype_tok}[{batch_b},{m_loc},{ell}] leaked into XLA HLO!"
        )
        assert f"{dtype_tok}[{batch_b},{cap_slab_expect},{ell}]" in hlo, (
            f"{kern_name}: expected bounded row-slab {dtype_tok}[{batch_b},{cap_slab_expect},{ell}] in XLA HLO"
        )
        assert "conditional" in hlo.lower(), f"{kern_name}: expected rank-(0,0) lax.cond guard in HLO"

    # (c) Ill-conditioned kappa=1e9 (sCholQR3): orthonormal (<1e-13) and exact span preservation
    y_ill = _rand_panel([np.geomspace(1.0, 1e-9, ell) for _ in range(batch_b)])
    y_ill_d = device_put_process_local(y_ill, face)
    qm_i, okm_i = _qr_multi(y_ill_d)
    qs_i, oks_i = _qr_summa(y_ill_d)
    assert bool(jax.device_get(okm_i)) is True and bool(jax.device_get(oks_i)) is True
    qm_ih, qs_ih = np.asarray(jax.device_get(qm_i)), np.asarray(jax.device_get(qs_i))
    for i in range(batch_b):
        np.testing.assert_allclose(qm_ih[i].conj().T @ qm_ih[i], np.eye(ell), atol=1e-13)
        np.testing.assert_allclose(qm_ih[i] @ (qm_ih[i].conj().T @ y_ill[i]), y_ill[i], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            qm_ih[i] @ qm_ih[i].conj().T, qs_ih[i] @ qs_ih[i].conj().T, rtol=1e-6, atol=1e-7,
        )

    # (d) Rank-deficient (rank = 6 < ell) & exact zero: ok=False, fallback projector matches SUMMA (<1e-12)
    sv_rd = np.concatenate([np.geomspace(1.0, 0.1, 6), np.zeros(ell - 6)])
    y_rd = _rand_panel([sv_rd for _ in range(batch_b)])
    if batch_b == 2:
        y_rd[1] = 0.0
    y_rd_d = device_put_process_local(y_rd, face)
    qm_r, okm_r = _qr_multi(y_rd_d)
    qs_r, oks_r = _qr_summa(y_rd_d)
    assert bool(jax.device_get(okm_r)) is False and bool(jax.device_get(oks_r)) is False
    qm_rh, qs_rh = np.asarray(jax.device_get(qm_r)), np.asarray(jax.device_get(qs_r))
    np.testing.assert_allclose(qm_rh[0] @ qm_rh[0].conj().T, qs_rh[0] @ qs_rh[0].conj().T, atol=1e-12)
    if batch_b == 2:
        assert float(np.max(np.abs(qm_rh[1]))) == 0.0


def test_p0_2_polar_batch_reshard_split_executables_and_traced_safety():
    """P0-2: polar on ROUTE_BATCH_RESHARD and eager PolarPlan.batched compiles ONLY polar_gram on
    well-conditioned inputs (zero 2n x 2n dilation lowered), falls back lazily on ill-conditioned
    inputs, and stays trace-safe inside outer jax.jit."""
    import jax.numpy as jnp
    import distrib_la
    from common.collectives import device_put_process_local, gather_to_host
    from distrib_la import _batch_reshard as br
    from distrib_la import polar

    mesh = _mesh2x2()
    face3 = NamedSharding(mesh, P(None, "x", "y"))
    n = 8
    rng = np.random.default_rng(20261225)

    def _mat_sv(sv, dim=n):
        u, _ = np.linalg.qr(rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim)))
        v, _ = np.linalg.qr(rng.standard_normal((dim, dim)) + 1j * rng.standard_normal((dim, dim)))
        return ((u * sv[None, :]) @ v.conj().T).astype(np.complex128)

    well_stack = np.stack([
        _mat_sv(np.linspace(1.0, 0.45, n)),
        _mat_sv(np.linspace(0.95, 0.5, n)),
        np.pad(_mat_sv(np.linspace(1.0, 0.6, 5), dim=5), ((0, 3), (0, 3))),
        _mat_sv(np.linspace(0.9, 0.55, n)),
        _mat_sv(np.linspace(1.0, 0.4, n)),
    ], axis=0)
    mixed_stack = well_stack.copy()
    mixed_stack[3] = _mat_sv(np.geomspace(1.0, 1e-6, n))

    well_sh = device_put_process_local(well_stack, face3)
    mixed_sh = device_put_process_local(mixed_stack, face3)

    # 1. ROUTE_BATCH_RESHARD with unique rcond: well-conditioned compiles ONLY polar_gram!
    rcond_br = 1.2345e-10
    p_br = distrib_la.plan_polar_factor(
        mesh, n=n, backend="native", rcond=rcond_br, batched_route=distrib_la.ROUTE_BATCH_RESHARD,
    )
    keys_before = set(br._JIT_CACHE)
    l_w, s_w = p_br.batched(well_sh)
    keys_after_well = set(br._JIT_CACHE) - keys_before
    assert any(k[0] == "polar_gram" for k in keys_after_well), f"Expected polar_gram cache entry, got {keys_after_well}"
    assert not any(k[0] == "polar_dilation" for k in keys_after_well), (
        f"polar_dilation must NOT be compiled on well-conditioned inputs! got {keys_after_well}"
    )
    sig = ((tuple(well_stack.shape), str(well_stack.dtype)),)
    hlo_gram = br.reshard_program("polar_gram", mesh, sig, rcond_br).lower(well_sh).compile().as_text()
    assert f"c128[2,{2 * n},{2 * n}]" not in hlo_gram, "2n x 2n dilation buffer leaked into polar_gram HLO!"
    lw_h, sw_h = np.asarray(gather_to_host(l_w)), np.asarray(s_w)
    for q in range(well_stack.shape[0]):
        lr, sr = polar._polar_from_dilation(jnp.asarray(well_stack[q]), jnp.linalg.eigh, rcond_br)
        np.testing.assert_allclose(lw_h[q], np.asarray(lr), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sw_h[q], np.asarray(sr), rtol=1e-12, atol=1e-12)

    # Ill-conditioned mixed stack lazily compiles polar_dilation and matches < 1e-12
    l_m, s_m = p_br.batched(mixed_sh)
    keys_after_ill = set(br._JIT_CACHE) - keys_before
    assert any(k[0] == "polar_dilation" for k in keys_after_ill)
    lm_h, sm_h = np.asarray(gather_to_host(l_m)), np.asarray(s_m)
    for q in range(mixed_stack.shape[0]):
        lr, sr = polar._polar_from_dilation(jnp.asarray(mixed_stack[q]), jnp.linalg.eigh, rcond_br)
        np.testing.assert_allclose(lm_h[q], np.asarray(lr), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(sm_h[q], np.asarray(sr), rtol=1e-12, atol=1e-12)

    # 2. Eager non-checked PolarPlan.batched (batched_route="auto"): compiles ONLY polar_batch_gram first!
    rcond_auto = 1.2346e-10
    p_auto = distrib_la.plan_polar_factor(
        mesh, n=n, backend="native", rcond=rcond_auto, batched_route="auto",
    )
    pk_before = set(polar._KERNEL_CACHE)
    l_aw, s_aw = p_auto.batched(well_sh)
    pk_well = set(polar._KERNEL_CACHE) - pk_before
    assert any(k[0] == "polar_batch_gram" for k in pk_well)
    assert not any(k[0] == "polar_batch_dilation" for k in pk_well)
    l_am, s_am = p_auto.batched(mixed_sh)
    pk_ill = set(polar._KERNEL_CACHE) - pk_before
    assert any(k[0] == "polar_batch_dilation" for k in pk_ill)
    np.testing.assert_allclose(np.asarray(gather_to_host(l_am)), lm_h, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(s_am), sm_h, rtol=1e-12, atol=1e-12)

    # 3. Traced mode inside outer jax.jit stays trace-safe with exact parity
    for plan_t in (p_br, p_auto):
        lt, st = jax.jit(plan_t.batched)(mixed_sh)
        np.testing.assert_allclose(np.asarray(gather_to_host(lt)), lm_h, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(st), sm_h, rtol=1e-12, atol=1e-12)


def test_p1_4_vq_interp_batch_reshard_respects_room_guard():
    """P1-4: vq_interp._prepare_coarse_split_kernel enforces 0.84*room guard for batch_reshard too."""
    from bse import vq_interp as V
    from distrib_la import room_or_exhausted

    mesh = _mesh2x2()
    nb, n_mu = 2, 64
    V._prepare_coarse_split_kernel.cache_clear()
    try:
        # Tight 64 KiB room with explicit batch_reshard MUST fall through to distributed solve_lu (native2d)
        compute_S_tight, _, _ = V._prepare_coarse_split_kernel(
            mesh, nb, n_mu, n_mu, 8, 8, False, float(V.EPS_TIK),
            "auto", "batch_reshard", 64 << 10, 256 << 20,
        )
        assert compute_S_tight.lu_plan is not None
        assert compute_S_tight.lu_plan.backend == "native2d", (
            f"Tight room with batch_reshard must fall through to native2d, got "
            f"{compute_S_tight.lu_plan.backend}/{compute_S_tight.lu_plan.batched_route}"
        )

        # Exhausted room (0) with explicit batch_reshard MUST fall through to native2d too
        exhausted = room_or_exhausted(0, stage="test vq batch_reshard", priced_bytes=1 << 30, available_bytes=1 << 30)
        compute_S_zero, _, _ = V._prepare_coarse_split_kernel(
            mesh, nb, n_mu, n_mu, 8, 8, False, float(V.EPS_TIK),
            "auto", "batch_reshard", exhausted, 0,
        )
        assert compute_S_zero.lu_plan is not None
        assert compute_S_zero.lu_plan.backend == "native2d"

        # Generous 256 MiB room with batch_reshard stays on fast batch_reshard
        compute_S_ok, _, _ = V._prepare_coarse_split_kernel(
            mesh, nb, n_mu, n_mu, 8, 8, False, float(V.EPS_TIK),
            "auto", "batch_reshard", 256 << 20, 256 << 20,
        )
        assert compute_S_ok.lu_plan is not None
        assert compute_S_ok.lu_plan.batched_route == "batch_reshard"
    finally:
        V._prepare_coarse_split_kernel.cache_clear()


def test_chunk1_law_face_subspace_always_runs_b1(monkeypatch):
    """Chunking Law: 2D-face subspace iteration always walks b=1 slabs (1x HBM, zero b>1 cliffs)."""
    from common.collectives import device_put_process_local
    import distrib_la
    from gw import tangential_directions as td

    mesh = _mesh2x2()
    n, width = 160, 16
    face4 = NamedSharding(mesh, P(None, None, "x", "y"))
    eigh_plan = distrib_la.plan("eigh", mesh, n=n, backend="off")
    extent = lambda w: max(4, -(-int(w) // 4) * 4)

    w4_np = np.stack([
        [_make_decay_herm(n, seed=5100 + 2 * i + j, sign=1.0) for j in range(2)]
        for i in range(2)
    ], axis=0)
    w4_dev = device_put_process_local(w4_np, face4)

    seen_batch_sizes: list[int] = []
    orig_factory = td._leading_subspace_face_kernel

    def _spy_factory(*args, **kwargs):
        kern = orig_factory(*args, **kwargs)
        def _wrapped(slab, herm_dev):
            seen_batch_sizes.append(int(slab.shape[0]))
            return kern(slab, herm_dev)
        return _wrapped

    orig_factory.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(td, "_SUBSPACE_EIGH_MIN_N", 96)
        mp.setattr(td, "_SUBSPACE_FACE_BATCH_MIN_N", 96)
        mp.setattr(td, "_leading_subspace_face_kernel", _spy_factory)
        q4, s4 = td.leading_response_directions(
            w4_dev, width, herm_sign=1.0, eigh_plan=eigh_plan,
            column_extent=extent, multiplet_tol=1e-6,
        )
    assert seen_batch_sizes == [1, 1, 1, 1], f"Expected strictly b=1 face slabs, got {seen_batch_sizes}"
    assert q4.shape[:2] == (2, 2)
    for i in range(2):
        for j in range(2):
            assert len(s4[i][j]) == width




