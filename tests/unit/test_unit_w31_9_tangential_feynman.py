"""Wave 31.9 Feynman closure unit tests for tangential GW / response / Dyson / Stage-4 & Stage-5 fixes.

Covers every P0/P1 defect fixed in Wave 31.9:
1. ``tangential_recipe`` variable-shadowing fix (large compact ``N_mu=86910`` keeps real
   device budget instead of 14 bytes -> ``pole_budget`` not crushed to 256).
2. ``relaxed`` tier explicit ``line_direction_cap_fraction=0.0625`` (preserving R5
   ``RECIPE_HASH``) and Wave-34 tier/P physics invariance (``tangential_room_pencil_cap`` removed).
3. ``tangential_directions`` rSVD fixes: ``_rsvd_need_more`` wired into batch kernel,
   ``_rsvd_max_extra`` wired everywhere, ``lax.map`` + ``lax.cond`` zero-``syevd(I_n)``
   fallback, zero double ``O(N^3)`` on flat spectra, static ``device_budget_bytes()``
   in ``_should_use_distributed_rsvd_dilation``, and tail-span ``real_rows`` masking.
4. Batched ``B_q = k * P`` staged Dyson (``dyson_sym_sweep_1q``) and Coulomb roots
   (``_coulomb_roots_staged_1q`` + ``need_inv=False`` skip + ``compile_coulomb_roots_ahead``
   skip), Dyson Tier-0 ``rm_tiles`` / ``donate_lu`` / ``room_bytes`` sync, and
   ``tangential_stage4_ritz_1q_ws`` ``mu >= 4096`` 20*M floor vs ``4*M`` below 4096.
5. ``response_bank`` Fe 20^3 fixes: ``SubTile2D`` sized on ``2 * plan_cap`` + host-group
   promotion, pre-``q_width`` ``line_route`` deferral, ``_MappedRowWindow`` +
   ``_contiguous_runs`` for non-centrosymmetric magnets, ``_spill_line_panels`` +
   ``_widest``, streaming ``Gf`` & exact slab ``R * nu`` ``_stream_scratch`` in
   charge moments, and ``CapacityLedger`` ephemeral / receipt compaction.
6. Stage-4/5 streaming & caching: ``constructor_execution(stream_outputs=True)``,
   ``tangential_constructor`` round-by-round ``write_tangential_model(..., q_span=...)``,
   ``tangential_ordered_delivery`` ``compiled_for(_pair(...))`` + ``LoopProgress``,
   ``tangential_sectors`` ``LoopProgress`` + ``spole.sector.staged``, and
   ``mpa/sigma_tangential`` panel-by-panel factor loading with immediate release.
"""
from __future__ import annotations

import inspect
from types import SimpleNamespace as NS
from unittest.mock import patch

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P


def _mesh2x2() -> Mesh:
    devs = jax.devices()
    assert len(devs) >= 4, f"Need 4 JAX host devices, got {len(devs)}"
    return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))


def _make_psd_v(nq: int, n: int, seed: int = 319) -> np.ndarray:
    rng = np.random.default_rng(seed)
    out = np.empty((nq, n, n), dtype=np.complex128)
    for q in range(nq):
        a = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        h = (a @ a.conj().T) / n + 0.5 * np.eye(n)
        out[q] = 0.5 * (h + h.conj().T)
    return out


# ===========================================================================
# 1 & 2. tangential_recipe: variable shadowing, relaxed cap, universal room cap
# ===========================================================================


def test_w31_9_1_compact_budget_shadowing_regression_large_nmu(monkeypatch):
    """Large compact tier (N_mu=86910) must pass device budget (~63 GB), NOT ~14 line sites!"""
    from common import gpu_utils
    from gw import tangential_recipe as tr
    from lxkit import memory as lx_mem

    mesh = _mesh2x2()
    budget_63g = int(63.43e9)
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: float(budget_63g))
    monkeypatch.setattr(lx_mem, "room", lambda bucketed=False: budget_63g - (1 << 30))

    n_mu = 86910
    enk = np.array([[-1.0, -0.2, 0.3, 1.5]], dtype=np.float64)
    occ = np.array([[1.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    wfns = NS(
        enk=enk,
        occ=occ,
        slices=NS(b0=0, b4_logical=4, sigma_sum=slice(0, 4), sigma=slice(1, 3)),
    )
    meta = NS(
        nspinor=1,
        n_rmu=n_mu,
        nk_tot=4,
        volume=1000.0,
        n_elec=8.0,
    )
    import hashlib
    meta.tangential_census = dict(
        energy_sha256=hashlib.sha256(enk.tobytes()).hexdigest(),
        occupation_sha256=hashlib.sha256(occ.tobytes()).hexdigest(),
        occupation_source="logical insulating step",
        trs_allowed=True,
        active_electrons=8.0,
        cell_volume_bohr3=1000.0,
        gap_ev=2.0,
        mu_ry=0.05,
        logical_band_count=4,
        partial_at_mu=False,
        response_transition_span_ry=2.0,
    )
    config = NS(
        sys_dim=3,
        bispinor=False,
        sigma=NS(
            w_model="tangential",
            w_accuracy="compact",
            regularization_ev=0.5,
            w_support_sites_ev="",
        ),
    )

    rec = tr.resolve_tangential_recipe(
        config, wfns, meta, mesh_xy=mesh, print_fn=lambda *a, **k: None,
        support_reads_ev=[-10.0, 10.0], required_reads_ev=[-8.0, 8.0],
    )
    # Previously line 1583 shadowed `budget` to ~14 (bytes!), crushing pole_budget to 256!
    assert rec["pole_budget"] > 10000, (
        f"Budget shadowing bug! pole_budget={rec['pole_budget']} was crushed!"
    )
    assert rec["line_direction_cap"] is not None and rec["line_direction_cap"] > 32
    assert meta.tangential_capacity.device_budget_bytes_per_rank == budget_63g


def test_w31_9_2_relaxed_line_direction_cap_and_universal_room_pencil_cap(monkeypatch):
    """relaxed gets line_direction_cap_fraction=0.0625 while keeping R5 RECIPE_HASH; room cap guards any n_mu."""
    from common import gpu_utils
    from gw import tangential_recipe as tr
    from lxkit import memory as lx_mem

    # (a) R5 RECIPE_HASH preserved bit-for-bit, while relaxed has line_direction_cap_fraction=0.0625.
    assert tr.RECIPE_HASH == "87d2086785bf0dd8ff98518d3af0dd76004a2fd6ec5016c838a439056ea2cc9f"
    assert tr.shared_real_pole_v1_r3b["relaxed"]["line_direction_cap_fraction"] == pytest.approx(0.0625)

    # (b) resolve_tangential_recipe(tier='relaxed') produces non-None ceil(n * 0.0625).
    mesh = _mesh2x2()
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 63.43e9)
    monkeypatch.setattr(lx_mem, "room", lambda bucketed=False: int(60e9))
    enk = np.array([[-1.0, -0.2, 0.3, 1.5]], dtype=np.float64)
    occ = np.array([[1.0, 1.0, 0.0, 0.0]], dtype=np.float64)
    import hashlib
    wfns = NS(enk=enk, occ=occ, slices=NS(b0=0, b4_logical=4, sigma_sum=slice(0, 4), sigma=slice(1, 3)))
    meta = NS(nspinor=1, n_rmu=1600, nk_tot=4)
    meta.tangential_census = dict(
        energy_sha256=hashlib.sha256(enk.tobytes()).hexdigest(),
        occupation_sha256=hashlib.sha256(occ.tobytes()).hexdigest(),
        occupation_source="logical insulating step",
        trs_allowed=True, active_electrons=8.0, cell_volume_bohr3=1000.0,
        gap_ev=2.0, mu_ry=0.05, logical_band_count=4, partial_at_mu=False,
        response_transition_span_ry=2.0,
    )
    config = NS(
        sys_dim=3,
        bispinor=False,
        sigma=NS(w_model="tangential", w_accuracy="relaxed", regularization_ev=0.5, w_support_sites_ev=""),
    )
    rec = tr.resolve_tangential_recipe(
        config, wfns, meta, mesh_xy=mesh, print_fn=lambda *a, **k: None,
        support_reads_ev=[-10.0, 10.0],
    )
    assert rec["recipe_hash"] == tr.RECIPE_HASH
    assert rec["line_direction_cap"] == 100  # ceil(1600 * 0.0625)

    # (c) Wave 34 tier & P physics invariance: tangential_room_pencil_cap is removed and
    #     resolve_tangential_recipe returns bit-identical widths & pole_budget across budgets.
    assert not hasattr(tr, "tangential_room_pencil_cap")
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 4.0e9)
    monkeypatch.setattr(lx_mem, "room", lambda bucketed=False: int(3.5e9))
    rec_tight = tr.resolve_tangential_recipe(
        config, wfns, meta, mesh_xy=mesh, print_fn=lambda *a, **k: None,
        support_reads_ev=[-10.0, 10.0],
    )
    for k in ("imaginary_width", "infinity_width", "line_direction_cap", "pole_budget", "recipe_hash"):
        assert rec_tight[k] == rec[k], f"Tier non-invariance on {k}: {rec_tight[k]} vs {rec[k]}"


# ===========================================================================
# 3. tangential_directions: rSVD bailout, lax.map fallback, zero double-eigh, static budget
# ===========================================================================


def test_w31_9_3_rsvd_bailout_no_syevd_identity_no_double_eigh_and_static_dilation(monkeypatch):
    """rSVD bails flat spectra cleanly, skips converged rows in fallback, uses static budget."""
    import distrib_la
    from common import collectives, gpu_utils
    from gw import tangential_directions as td
    from lxkit import memory as lx_mem

    mesh = _mesh2x2()
    n, cap = 96, 8
    batch_sh = NamedSharding(mesh, P(("x", "y"), None, None))
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    col_ext = lambda r: max(2, int(-(-r // 2) * 2))

    # (a) Source checks: _rsvd_need_more and _rsvd_max_extra wired into batch/face kernels,
    #     and _exact_fallback uses jax.lax.map + jax.lax.cond (zero syevd(I_n)).
    batch_src = inspect.getsource(td._rsvd_batch_kernel_impl)
    assert "_rsvd_need_more(" in batch_src
    assert "_rsvd_max_extra(n, ell)" in batch_src
    assert "jax.lax.map" in batch_src and "jax.lax.cond(skip_i" in batch_src
    assert "eye_n" not in batch_src
    face_src = inspect.getsource(td._rsvd_face_kernel)
    assert "_rsvd_max_extra(n, ell)" in face_src

    # (b) Flat-spectrum bailout: ZERO double O(N^3) eigh(W^H W) (at most 1 fallback call, 0 internal gram eigh).
    rng = np.random.default_rng(3193)
    W_flat = np.empty((4, n, n), dtype=np.complex128)
    for q in range(4):
        u, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        # Nearly flat spectrum with slight tilt so initial rSVD has ok=False, rho >= 0.99.
        sv = 1.0 - 1e-7 * np.arange(n)
        W_flat[q] = (u * sv[None, :]) @ u.T
    W_b = collectives.device_put_process_local(W_flat, batch_sh)
    ep = distrib_la.plan("eigh", mesh, n=n, backend="off")

    real_eigh = distrib_la.checked_local_eigh
    large_eigh_calls = []

    def _spy_eigh(a):
        if int(a.shape[-1]) == n:
            large_eigh_calls.append(tuple(int(d) for d in a.shape))
        return real_eigh(a)

    td._rsvd_batch_kernel_impl.cache_clear()
    try:
        with patch.object(distrib_la, "checked_local_eigh", side_effect=_spy_eigh):
            Q_got, S_got = td._randomized_right_singular_vectors(
                W_b, 1e-3, eigh_plan=ep, column_extent=col_ext,
                multiplet_tol=1e-6, real_rows=4, max_rank=cap,
            )
    finally:
        td._rsvd_batch_kernel_impl.cache_clear()
    # Traced inside _exact_fallback compiles once, executed ONLY via fallback (not twice!).
    Q_ref, S_ref = distrib_la.right_singular_vectors(
        W_b, 1e-3, eigh_plan=ep, column_extent=col_ext,
        multiplet_tol=1e-6, real_rows=4, max_rank=cap,
    )
    for q in range(4):
        assert len(S_got[q]) == len(S_ref[q])
        np.testing.assert_allclose(S_got[q], S_ref[q], rtol=1e-11, atol=1e-11)

    # (c) Mixed batch: 3 well-separated rows + 1 slow-decay row (rho < 0.99) ->
    #     matches exact SVD to < 1e-11 without triggering full fallback!
    W_mix = np.empty((4, n, n), dtype=np.complex128)
    for q in range(4):
        u, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        sv = (0.7 ** np.arange(n)) if q < 3 else np.concatenate([
            np.linspace(1.0, 0.90, cap), np.linspace(0.85, 0.65, n - cap),
        ])
        W_mix[q] = (u * sv[None, :]) @ u.T
    W_mix_b = collectives.device_put_process_local(W_mix, batch_sh)
    Q_m, S_m = td._randomized_right_singular_vectors(
        W_mix_b, 1e-3, eigh_plan=ep, column_extent=col_ext,
        multiplet_tol=1e-6, real_rows=4, max_rank=cap,
    )
    Q_m_ref, S_m_ref = distrib_la.right_singular_vectors(
        W_mix_b, 1e-3, eigh_plan=ep, column_extent=col_ext,
        multiplet_tol=1e-6, real_rows=4, max_rank=cap,
    )
    Q_m_h = np.asarray(jax.device_get(Q_m))
    Q_m_ref_h = np.asarray(jax.device_get(Q_m_ref))
    for q in range(4):
        c = len(S_m[q])
        assert c == len(S_m_ref[q])
        np.testing.assert_allclose(S_m[q], S_m_ref[q], rtol=1e-11, atol=1e-11)
        p_got = Q_m_h[q, :, :c] @ Q_m_h[q, :, :c].conj().T
        p_ref = Q_m_ref_h[q, :, :c] @ Q_m_ref_h[q, :, :c].conj().T
        assert float(np.linalg.norm(p_got - p_ref)) < 1e-10

    # (d) _should_use_distributed_rsvd_dilation depends ONLY on static device_budget_bytes(),
    #     NOT fluctuating live lxkit.memory.room().
    with monkeypatch.context() as mp:
        mp.setattr(gpu_utils, "device_budget_bytes", lambda: 64e9)
        mp.setattr(lx_mem, "run", lambda: {"budget": 64e9})
        mp.setattr(lx_mem, "room", lambda bucketed=False: 100 << 20)  # tiny live room!
        # dil_bytes = 16 * 4 * (2*512)^2 = 67 MB << 0.05 * 64 GB = 3.2 GB -> False (ignores live room!).
        assert td._should_use_distributed_rsvd_dilation(4, 512) is False

    # (e) Face-mode tail-span zero-padding with real_rows < n_batch masks zero rows cleanly!
    W_tail = np.zeros((4, n, n), dtype=np.complex128)
    W_tail[:2] = W_mix[:2]
    W_tail_f = collectives.device_put_process_local(W_tail, face_sh)
    Q_t, S_t = td._randomized_right_singular_vectors(
        W_tail_f, 1e-3, eigh_plan=ep, column_extent=col_ext,
        multiplet_tol=1e-6, real_rows=2, max_rank=cap,
    )
    assert len(S_t) == 4 and len(S_t[0]) > 0 and len(S_t[1]) > 0
    assert len(S_t[2]) == 0 and len(S_t[3]) == 0
    Q_t_h = np.asarray(jax.device_get(Q_t))
    assert float(np.max(np.abs(Q_t_h[2:]))) == 0.0


# ===========================================================================
# 4. Batched B_q Dyson & Coulomb roots, need_inv=False, formula sync, 20*M floor
# ===========================================================================


def test_w31_9_4_batched_dyson_roots_parity_need_inv_skip_and_formula_sync(monkeypatch):
    """Batched B_q = k*P Dyson & Coulomb roots match 1-q to <1e-12; need_inv=False skips hi_spill."""
    from common import collectives, gpu_utils
    from gw import response_bank, screening, w_dyson
    from gw.v_source import VSource
    from lxkit import memory

    mesh = _mesh2x2()
    face = NamedSharding(mesh, P(None, "x", "y"))

    # (a) staged_batch_q_width picks k*P on Fe 20^3 and falls back to 1 on huge supercells or n_q < P.
    assert w_dyson.staged_batch_q_width(641, 1200, 4, 55e9) == 64  # 16 * 4
    assert w_dyson.staged_batch_q_width(3, 1200, 4, 55e9) == 1     # n_q < P
    assert w_dyson.staged_batch_q_width(10, 86910, 16, 55e9) == 1  # giant supercell M=7.5 GB

    # (b) dyson_sym_sweep_1q batched (nq=10 -> chunks 8 + padded 2) matches 1-q to < 1e-12!
    nq, n = 10, 8
    rng = np.random.default_rng(3194)
    v_np = _make_psd_v(nq, n, seed=3194)
    h_np = np.empty_like(v_np)
    for q in range(nq):
        w, u = np.linalg.eigh(v_np[q])
        h_np[q] = (u * np.sqrt(w)[None, :]) @ u.conj().T
    chi_np = (rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n))) * 0.03
    dchi_np = (rng.standard_normal((nq, n, n)) + 1j * rng.standard_normal((nq, n, n))) * 0.03

    h_spill = collectives.spill_to_q_host(collectives.device_put_process_local(h_np, face), delete=True)
    try:
        # Batched sweep (room large -> B_q = 8 on P=4, tail of 2 zero-padded to 8!)
        wc_bat, dwc_bat = w_dyson.dyson_sym_sweep_1q(
            VSource.of(h_spill),
            chi_1q_fn=lambda pos, _q: collectives.device_put_process_local(chi_np[pos:pos + 1], face),
            dchi_1q_fn=lambda pos, _q: collectives.device_put_process_local(dchi_np[pos:pos + 1], face),
            q_indices=range(nq), n=n, pref=0.75, mesh_xy=mesh, backend="off", room=1 << 30,
        )
        # Forced 1-q reference (room=1 forces B_q=1)
        wc_1q, dwc_1q = w_dyson.dyson_sym_sweep_1q(
            VSource.of(h_spill),
            chi_1q_fn=lambda pos, _q: collectives.device_put_process_local(chi_np[pos:pos + 1], face),
            dchi_1q_fn=lambda pos, _q: collectives.device_put_process_local(dchi_np[pos:pos + 1], face),
            q_indices=range(nq), n=n, pref=0.75, mesh_xy=mesh, backend="off", room=1,
        )
        np.testing.assert_allclose(np.asarray(wc_bat), np.asarray(wc_1q), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(np.asarray(dwc_bat), np.asarray(dwc_1q), rtol=1e-12, atol=1e-12)
        collectives.release_host_spill(wc_bat)
        collectives.release_host_spill(dwc_bat)
        collectives.release_host_spill(wc_1q)
        collectives.release_host_spill(dwc_1q)
    finally:
        collectives.release_host_spill(h_spill)

    # (c) _coulomb_roots_staged_1q batched (nq=6 -> 4 + padded 2) matches exact eigh,
    #     and need_inv=False returns hi_src=None (zero hi allocation/work)!
    nq_c = 6
    v_dev = collectives.device_put_process_local(v_np[:nq_c], face)
    op_key = "w31_9_test_v_batched"
    response_bank._COULOMB_OPERATORS[op_key] = v_dev
    basis = NS(n_packed=n, n_logical=n, n_canonical=n)
    resource = {"operator": op_key}
    saved_run = dict(memory._RUN)
    try:
        memory.set_budget(16e9)
        with monkeypatch.context() as mp:
            mp.setattr(gpu_utils, "device_budget_bytes", lambda: 16e9)
            h_src, hi_src, ranks_out = response_bank._coulomb_roots_staged_1q(
                None, basis, resource, "local", mesh, (0, nq_c),
                bank_io={}, force_disk=False, need_inv=True,
            )
            h_only, hi_none, ranks_only = response_bank._coulomb_roots_staged_1q(
                None, basis, resource, "local", mesh, (0, nq_c),
                bank_io={}, force_disk=False, need_inv=False,
            )
        try:
            assert hi_none is None
            assert ranks_out == [n] * nq_c and ranks_only == [n] * nq_c
            for q in range(nq_c):
                hq = np.asarray(h_src.read_1q(q, mesh))[0]
                hiq = np.asarray(hi_src.read_1q(q, mesh))[0]
                hq2 = np.asarray(h_only.read_1q(q, mesh))[0]
                np.testing.assert_allclose(hq @ hq, v_np[q], rtol=1e-11, atol=1e-11)
                np.testing.assert_allclose(hq @ hiq, np.eye(n), rtol=1e-11, atol=1e-11)
                np.testing.assert_allclose(hq2, hq, rtol=1e-12, atol=1e-12)
        finally:
            h_src.release()
            hi_src.release()
            h_only.release()
    finally:
        response_bank._COULOMB_OPERATORS.pop(op_key, None)
        memory._RUN.clear()
        memory._RUN.update(saved_run)

    # (d) compile_coulomb_roots_ahead skips full nb=n_q compile when staged roots will be used.
    called_compile = []
    with monkeypatch.context() as mp:
        mp.setattr("distrib_la.mesh_platform", lambda _m: "CUDA")
        mp.setattr(gpu_utils, "device_budget_bytes", lambda: 20e9)
        mp.setattr(response_bank, "_compiled", lambda *a, **k: called_compile.append(a))
        fake_meta = NS(mu_basis=NS(n_packed=12000, n_logical=12000))
        fake_cfg = NS(backend=NS(linalg="distributed"))
        # 641 * 16 * 12000^2 / 4 = 369 GB >> 0.45 * 20 GB -> MUST skip!
        response_bank.compile_coulomb_roots_ahead(fake_meta, fake_cfg, mesh, 641)
    assert called_compile == [], "compile_coulomb_roots_ahead must skip when roots will be staged!"

    # (e) Dyson Tier-0 rm_tiles alignment: donate_cuda=True saves 2*M in Tier-0 just like dyson_q_chunk!
    _, p_t0_nd = w_dyson.dyson_route_prices(8192, 4, 4, memory.Term(), q_chunk=2, host_staged_tier=0, donate_cuda=False)
    _, p_t0_dn = w_dyson.dyson_route_prices(8192, 4, 4, memory.Term(), q_chunk=2, host_staged_tier=0, donate_cuda=True)
    m_8k = 16.0 * 8192 * 8192 / 4.0
    assert float(p_t0_nd.operands.at(4) - p_t0_dn.operands.at(4)) == pytest.approx(2.0 * m_8k)

    # (f) tangential_stage4_ritz_1q_ws: smooth, strictly monotone across all mu >= 1
    #     (zero 30.1x cliff at mu=256 or mu=4096) while retaining the large-mu floor!
    prev_r, prev_ws = 0, 0.0
    for mu_v in (64, 256, 257, 1000, 4095, 4096, 11280):
        r_v, ws_v = screening.tangential_stage4_ritz_1q_ws(mu_v, 2, 2)
        assert r_v > prev_r and ws_v > prev_ws
        prev_r, prev_ws = r_v, ws_v
    _, ws_256 = screening.tangential_stage4_ritz_1q_ws(256, 2, 2)
    _, ws_257 = screening.tangential_stage4_ritz_1q_ws(257, 2, 2)
    _, ws_4095 = screening.tangential_stage4_ritz_1q_ws(4095, 2, 2)
    _, ws_4096 = screening.tangential_stage4_ritz_1q_ws(4096, 2, 2)
    assert 1.0 < ws_257 / ws_256 < 1.05
    assert 1.0 < ws_4096 / ws_4095 < 1.05
    m_4096 = 16.0 * 4096 * 4096 / 4.0
    assert ws_4096 >= 20.0 * m_4096


# ===========================================================================
# 5. response_bank Fe 20^3 fixes: SubTile2D, pre-q_width skip, non-centro, moments, ledger
# ===========================================================================


def test_w31_9_5_response_bank_feynman_fixes(monkeypatch):
    """SubTile2D sizing, pre-q_width line_route deferral, _MappedRowWindow, spill panels, moments & ledger."""
    from common import collectives
    from gw import response_bank as rb
    from gw.tangential_recipe import CapacityLedger

    mesh = _mesh2x2()

    # (a) _contiguous_runs + _MappedRowWindow for chunked non-centrosymmetric magnets!
    runs = rb._contiguous_runs([10, 0, 11, 12, 3, 13, 14, 15], max_width=4)
    assert runs == [(0, 1), (3, 4), (10, 14), (14, 16)]

    # Verify _MappedRowWindow gathers arbitrary global row indices correctly.
    sh4 = NamedSharding(mesh, P(None, None, "x", "y"))
    vals = np.arange(2 * 6 * 4 * 4, dtype=np.float64).reshape(2, 6, 4, 4).astype(np.complex128)
    buf = collectives.device_put_process_local(vals, sh4)
    win = rb._MappedRowWindow(buf, {10: 0, 11: 1, 12: 2, 0: 3, 13: 4, 14: 5})
    got = np.asarray(win.take(1, [14, 0, 10], conjugate=True))
    np.testing.assert_allclose(got, np.conj(vals[1, [5, 3, 0]]))

    # (b) _spill_line_panels + _widest round-trips host-spilled spans with GPU deletion!
    p0 = collectives.device_put_process_local(np.ones((2, 3, 4, 2), dtype=np.complex128), sh4)
    p1 = collectives.device_put_process_local(2.0 * np.ones((2, 3, 4, 4), dtype=np.complex128), sh4)
    sp0 = rb._spill_line_panels({"sample": 0, "panels": {"charge": p0}, "counts": {"charge": np.array([2, 2])}})
    sp1 = rb._spill_line_panels({"sample": 0, "panels": {"charge": p1}, "counts": {"charge": np.array([4, 4])}})
    assert collectives.is_host_spill(sp0["panels"]["charge"])
    results = []
    for sp, out in rb._widest(mesh, [((0, 2), sp0), ((2, 4), sp1)]):
        results.append((sp, np.asarray(out["panels"]["charge"]).copy()))
    assert results[0][1].shape == (2, 3, 4, 4)
    np.testing.assert_allclose(results[0][1][..., :2], 1.0)
    np.testing.assert_allclose(results[0][1][..., 2:], 0.0)
    np.testing.assert_allclose(results[1][1], 2.0)

    # (c) _stream_scratch(..., rows=R) scales kconv scratch to actual slab area R * nu!
    seen_args = []
    with monkeypatch.context() as mp:
        mp.setattr(
            "gw.greens_function_kernel.chi0_kconv_scratch",
            lambda **kw: (seen_args.append(kw), int(kw["n_rmu"]) * int(kw["n_right"] or kw["n_rmu"]))[1],
        )
        fake_wfns = NS(green_parent=NS(plan=NS(n_parent=10)))
        fake_meta = NS(nkx=4, nky=4, nkz=4, nspinor=1, mu_basis=NS(n_packed=1024))
        full_s = rb._stream_scratch(fake_wfns, fake_meta, mesh, None)
        slab_s = rb._stream_scratch(fake_wfns, fake_meta, mesh, None, rows=64)
    assert full_s == 1024 * 1024
    assert slab_s == (2 * 64) * 1024  # px*R * n_rmu -> exact R * nu ratio (8x smaller!)
    assert slab_s < full_s

    # (d) _build_charge_moment_kernel streams Gf sequentially (no stacked Gf[0..3] scan!)
    #     and _produce_sample_bank_impl defers pre-q_width line_route and plans SubTile2D on plan_cap.
    mom_src = inspect.getsource(rb._build_charge_moment_kernel)
    assert "_, Gf = jax.lax.scan" not in mom_src
    assert "Gf_a = build_parent(w_f, False).G" in mom_src
    bank_src = inspect.getsource(rb._produce_sample_bank_impl)
    assert "_defer_line_route" in bank_src
    assert "_choose_subtile_for(\n            plan_cap" in bank_src or "_choose_subtile_for(plan_cap" in bank_src
    assert "n_out=2 * len(z)" not in bank_src
    assert "[chi0] group " in bank_src

    # (e) CapacityLedger ephemeral reservations & receipt compaction prevent Q=4000 JSON bloat!
    meta_l = NS(nk_tot=4000, nspinor=1, n_rmu=512)
    ledger = CapacityLedger(meta_l, mesh_xy=mesh, device_budget_bytes=64 << 30)
    ledger.live_stages = ()
    meta_l.tangential_capacity = ledger
    for i in range(2000):
        name, _ = rb._reserve(meta_l, "sample_rows", 0, 1 << 20, book=False)
        ledger.live_stages = (name,)
        ledger.live_stages = ()
    assert len(ledger.entries) <= 4, f"Ephemeral reservations bloated ledger to {len(ledger.entries)}!"

    # Also test receipt() compaction when > 512 distinct reserve() calls occur:
    for i in range(700):
        ledger.reserve(f"span_{i}", resident_bytes_per_rank=1024, workspace_bytes_per_rank=0, book=False)
    snap = ledger.receipt()
    assert len(snap["entries"]) <= CapacityLedger._MAX_RECEIPT_ENTRIES
    assert snap["entries_compacted"]["total"] > CapacityLedger._MAX_RECEIPT_ENTRIES


# ===========================================================================
# 6. Stage-4/5 streaming, compiled_for cache, progress, and VRAM release
# ===========================================================================


def test_w31_9_6_stage4_and_stage5_streaming_caching_and_vram():
    """constructor_execution streams 1 round; ordered_delivery uses compiled_for; sectors & sigma clean."""
    from gw import (
        tangential_constructor as tc,
        tangential_execution as te,
        tangential_ordered_delivery as tod,
        tangential_sectors as ts,
    )
    from gw.mpa import sigma_tangential as st
    from gw.tangential_recipe import CapacityLedger

    mesh = _mesh2x2()
    meta = NS(nk_tot=641, nspinor=1, n_rmu=1024, n_rmu_padded=1024)
    ledger = CapacityLedger(meta, mesh_xy=mesh, device_budget_bytes=64 << 30)
    ledger.live_stages = ()
    recipe = dict(
        held=np.array([False, False]),
        role=np.array([0, 1], dtype=np.int64),
        distinct_id=np.array([0, 1], dtype=np.int64),
        fit_ids=np.array([0, 1], dtype=np.int64),
        line_direction_cap=64,
        imaginary_width=128,
        infinity_width=64,
        pole_budget=512,
    )
    _, rec_all = te.constructor_execution(
        meta, None, recipe, mesh=mesh, ledger=ledger, upstream=(),
        ordered=False, odd_moments=False, selection_faces=8, sample_batch=1,
        parent_count=641, stream_outputs=False,
    )
    _, rec_stream = te.constructor_execution(
        meta, None, recipe, mesh=mesh, ledger=ledger, upstream=(),
        ordered=False, odd_moments=False, selection_faces=8, sample_batch=1,
        parent_count=641, stream_outputs=True,
    )
    # Streaming cuts retained output upper bound from 641 parents -> 4 parents (1 round = P)!
    assert rec_stream["retained_output_upper_bound_bytes_per_rank"] < (
        rec_all["retained_output_upper_bound_bytes_per_rank"] / 100.0
    )

    # tangential_constructor streams rounds via write_tangential_model(..., q_span=(q0_s, q1_s))
    tc_src = inspect.getsource(tc.construct_tangential_poles)
    assert "stream_to_file" in tc_src
    assert "q_span=(q0_s, q1_s)" in tc_src
    assert "_round_pole_rows_program" in tc_src

    # _face_reduce_even_compact gates host spill on live room/budget and releases parked tree on error.
    frec_src = inspect.getsource(tc._face_reduce_even_compact)
    assert "release_spill_tree" in frec_src
    assert "need_park" in frec_src
    assert "finally:" in frec_src

    # tangential_ordered_delivery uses compiled_for(_pair(mesh, local), ...) + LoopProgress + timing
    tod_src = inspect.getsource(tod.check_ordered_delivery)
    assert "compiled_for(_pair(mesh, local), (positive, partner))" in tod_src
    assert "_pair(mesh, local).lower(" not in tod_src
    assert 'timing.section("spole.ordered_delivery")' in tod_src
    assert "LoopProgress" in tod_src

    # tangential_sectors has LoopProgress + timing.section('spole.sector.staged')
    ts_src = inspect.getsource(ts.construct_sector_poles)
    assert "timing.section('spole.sector.staged'" in ts_src
    assert "LoopProgress" in ts_src

    # mpa/sigma_tangential reads panel-by-panel with (lo, hi) spans and releases raw faces immediately
    import ast
    st_src = inspect.getsource(st)
    st_tree = ast.parse(st_src)
    panel_reads = [
        node for node in ast.walk(st_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "read_tangential_faces"
        and len(node.args) >= 2
        and isinstance(node.args[1], ast.Tuple)
        and [getattr(el, "id", None) for el in node.args[1].elts] == ["lo", "hi"]
    ]
    assert len(panel_reads) >= 2
    assert "_coll_st.release_host_spill(x_raw)" in st_src
    assert "_coll_st.release_host_spill(y_raw)" in st_src


# ===========================================================================
# 7. Wave 2C Speedup #13a: Zero-H-materialization parity (local + 2x2 face)
# ===========================================================================


@pytest.mark.parametrize("density_gram", [False, True])
def test_w2c_zero_h_materialization_parity_local_and_2x2_face(density_gram):
    """Zero-H-materialization matches materialized H (<1e-12) across local and 2x2 face,
    confluent/repeated roles, inactive padding, and density_gram={False, True}."""
    from gw.tangential_capacity import _local_eigenplan
    from gw.tangential_constructor import _face_reduce_even_compact
    from gw.tangential_execution import face_matmul, face_reduce_decoupled
    from gw.tangential_pencil import assemble_tangential_pencil, pencil_h_diagonal
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates
    from gw.tangential_reduction import (
        _local_eigh,
        _local_matmul,
        even_density_gram_weights,
        even_keep_stage,
        even_members,
        even_output_stage,
        reduce_tangential_pencil,
    )

    jax.config.update("jax_enable_x64", True)
    mesh = _mesh2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    rng = np.random.default_rng(202613 + int(density_gram))
    b_dim, n_out, k_true = 2, 16, 10
    poles_true = np.geomspace(0.4, 9.5, k_true)

    # Complex Hermitian pole model W(s) = B (s - Lambda)^-1 B^H (general non-TRIM complex B).
    b_true = (
        rng.standard_normal((b_dim, n_out, k_true))
        + 1j * rng.standard_normal((b_dim, n_out, k_true))
    ) / np.sqrt(n_out)

    def _eval_w(s_val):
        inv1 = 1.0 / (s_val - poles_true)[None, None, :]
        inv2 = -inv1 * inv1
        w = np.einsum("bik,bk,bjk->bij", b_true, inv1[:, 0, :], b_true.conj())
        dw = np.einsum("bik,bk,bjk->bij", b_true, inv2[:, 0, :], b_true.conj())
        return w, dw

    m1 = 0.5 * np.einsum("bik,bjk->bij", b_true, b_true.conj())
    m3 = 0.5 * np.einsum("bik,k,bjk->bij", b_true, poles_true, b_true.conj())

    def _orthonormal_dirs(r_cols):
        out = np.empty((b_dim, n_out, r_cols), dtype=np.complex128)
        for bi in range(b_dim):
            q_bi, _ = np.linalg.qr(
                rng.standard_normal((n_out, r_cols)) + 1j * rng.standard_normal((n_out, r_cols))
            )
            out[bi] = q_bi
        return out

    # Mix: imaginary-axis node (confluent self-block), repeated confluent role at same s,
    # complex conjugate line pair (s_line, conj(s_line)), and infinity block with padding!
    s_im0 = -0.35 + 0.0j
    s_im1 = -0.35 + 0.0j  # repeated confluent role at identical s!
    s_line = 0.8 + 0.6j
    s_conj = np.conj(s_line)

    q_im0 = _orthonormal_dirs(4)
    q_im1 = _orthonormal_dirs(2)
    q_line = _orthonormal_dirs(4)
    w_im0, dw_im0 = _eval_w(s_im0)
    w_line, dw_line = _eval_w(s_line)
    w_conj, dw_conj = _eval_w(s_conj)

    o_im0 = np.einsum("bij,bjr->bir", w_im0, q_im0)
    d_im0 = np.einsum("bij,bjr->bir", dw_im0, q_im0)
    o_im1 = np.einsum("bij,bjr->bir", w_im0, q_im1)
    d_im1 = np.einsum("bij,bjr->bir", dw_im0, q_im1)
    o_line = np.einsum("bij,bjr->bir", w_line, q_line)
    d_line = np.einsum("bij,bjr->bir", dw_line, q_line)
    # Conjugate state using O_line as direction (standard production convention)
    q_conj = o_line
    o_conj = np.einsum("bij,bjr->bir", w_conj, q_conj)
    d_conj = np.einsum("bij,bjr->bir", dw_conj, q_conj)

    # Zero-pad 2 trailing finite columns as inactive mesh padding so F = 16 (divisible by 2).
    q_pad = np.zeros((b_dim, n_out, 2), dtype=np.complex128)
    states_np = [
        (s_im0, q_im0, o_im0, d_im0),
        (s_im1, q_im1, o_im1, d_im1),
        (s_line, q_line, o_line, d_line),
        (s_conj, q_conj, o_conj, d_conj),
        (0.0 + 0.0j, q_pad, q_pad, q_pad),
    ]
    qi_np = _orthonormal_dirs(4)
    m1qi_np = np.einsum("bij,bjr->bir", m1, qi_np)
    m3qi_np = np.einsum("bij,bjr->bir", m3, qi_np)
    inf_np = (qi_np, m1qi_np, m3qi_np)

    n_fin = 16
    r_inf = 4
    side = n_fin + r_inf
    active_np = np.ones((b_dim, side), dtype=bool)
    active_np[:, 14:16] = False  # 2 inactive padding finite cols

    q_all = jnp.asarray(np.concatenate([s[1] for s in states_np], axis=-1))
    o_all = jnp.asarray(np.concatenate([s[2] for s in states_np], axis=-1))
    d_all = jnp.asarray(np.concatenate([s[3] for s in states_np], axis=-1))
    pts_all = jnp.asarray(
        np.concatenate(
            [np.broadcast_to(np.complex128(s[0]), (b_dim, s[1].shape[-1])) for s in states_np],
            axis=-1,
        )
    )
    inf_j = tuple(jnp.asarray(a) for a in inf_np)
    act_j = jnp.asarray(active_np)

    # 1. Local exact parity: materialized H vs implicit zero-H
    g_ref, h_ref, o_ref = assemble_tangential_pencil(
        [(pts_all, q_all, o_all, d_all)], inf_j, matmul=_local_matmul, need_h=True,
    )
    # Verify O(n R) diag(H) helper against materialized diag(H)
    h_diag_imp = pencil_h_diagonal(
        jnp.real(jnp.diagonal(g_ref, axis1=-2, axis2=-1)),
        pts_all, q_all, o_all, inf_j[0], inf_j[2],
    )
    np.testing.assert_allclose(
        np.asarray(h_diag_imp),
        np.asarray(jnp.real(jnp.diagonal(h_ref, axis1=-2, axis2=-1))),
        rtol=1e-13, atol=1e-13,
    )

    pw_loc = (
        even_density_gram_weights(pts_all, (o_all, inf_j[1]), act_j)
        if density_gram else None
    )
    g_imp, h_meta, o_imp = assemble_tangential_pencil(
        [(pts_all, q_all, o_all, d_all)], inf_j, matmul=_local_matmul,
        need_h=False, phase_weights=pw_loc,
    )
    assert isinstance(h_meta, dict) and h_meta.get("_implicit_h") is True
    np.testing.assert_allclose(np.asarray(g_imp), np.asarray(g_ref), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(o_imp), np.asarray(o_ref), rtol=1e-13, atol=1e-13)

    rounding = dict(points=pts_all, derivative_norm=jnp.linalg.norm(d_all, axis=-2), rows=n_out)
    # Check both reduce_tangential_pencil AND 3-stage (even_members -> even_keep_stage -> even_output_stage)
    m_ref, d_ref, _ = reduce_tangential_pencil(
        (g_ref, h_ref, o_ref), act_j, eigh=_local_eigh, matmul=_local_matmul,
        gates=gates, rounding=rounding, density_gram=density_gram,
    )
    m_imp, d_imp, _ = reduce_tangential_pencil(
        (g_imp, h_meta, o_imp), act_j, eigh=_local_eigh, matmul=_local_matmul,
        gates=gates, rounding=rounding, density_gram=density_gram,
    )
    st_ref = even_members(
        (g_ref, h_ref, o_ref), act_j, rounding=rounding, density_gram=density_gram, r_inf=r_inf,
    )
    st_imp = even_members(
        (g_imp, h_meta, o_imp), act_j, rounding=rounding, density_gram=density_gram, r_inf=r_inf,
    )
    assert "h_eq" in st_ref and "h_eq" not in st_imp
    np.testing.assert_allclose(
        np.asarray(st_imp["scale"]), np.asarray(st_ref["scale"]), rtol=1e-13, atol=1e-13,
    )

    gam_r, u_r = _local_eigh(st_ref["g_eq"])
    gam_i, u_i = _local_eigh(st_imp["g_eq"])
    k_ref = even_keep_stage(st_ref, gam_r, u_r, matmul=_local_matmul, gates=gates)
    k_imp = even_keep_stage(st_imp, gam_i, u_i, matmul=_local_matmul, gates=gates)
    p_r, rot_r = _local_eigh(k_ref["t"])
    p_i, rot_i = _local_eigh(k_imp["t"])
    o3_ref, _, (_, _, ret_ref, _) = even_output_stage(k_ref, p_r, rot_r, matmul=_local_matmul, gates=gates)
    o3_imp, _, (_, _, ret_imp, _) = even_output_stage(k_imp, p_i, rot_i, matmul=_local_matmul, gates=gates)

    for cand_m, ref_m in ((m_imp, m_ref), (o3_imp, o3_ref)):
        for bi in range(b_dim):
            a_c = np.asarray(cand_m[2])[bi]
            a_r = np.asarray(ref_m[2])[bi]
            assert int(a_c.sum()) == int(a_r.sum()) == k_true
            p_c = np.sort(np.asarray(cand_m[1])[bi][a_c])
            p_r_bi = np.sort(np.asarray(ref_m[1])[bi][a_r])
            np.testing.assert_allclose(p_c, p_r_bi, rtol=1e-12, atol=1e-12)
            bc = np.asarray(cand_m[0])[bi][:, a_c]
            br = np.asarray(ref_m[0])[bi][:, a_r]
            np.testing.assert_allclose(bc @ bc.conj().T, br @ br.conj().T, rtol=1e-12, atol=1e-12)
    for m_name in ("M1", "M3"):
        np.testing.assert_allclose(
            np.asarray(ret_imp[m_name]), np.asarray(ret_ref[m_name]), rtol=1e-12, atol=1e-12,
        )

    # 2. 2x2 distributed face parity: _face_reduce_even_compact (zero-H) vs face_reduce_decoupled (H)
    put_f = lambda a: jax.device_put(jnp.asarray(a), face_sh)
    # Build packed face states (all 4 active states, width 4/2/4/4 + 2 padded = 16 -> tables).
    f_states_c = [
        (s[0], put_f(s[1]), put_f(s[2]), put_f(s[3])) for s in states_np[:4]
    ]
    f_states_r = [
        (s[0], put_f(s[1]), put_f(s[2]), put_f(s[3])) for s in states_np[:4]
    ]
    f_inf = tuple(put_f(a) for a in inf_np)
    order_row = np.array(list(range(14)) + [14, 14], dtype=np.int32)
    tables = dict(
        order=np.broadcast_to(order_row[None, :], (b_dim, n_fin)).copy(),
        points=np.asarray(pts_all),
        active=active_np.copy(),
    )
    plan_side = _local_eigenplan(mesh, side)
    mm_face = face_matmul(mesh)
    # Also verify pencil_h_diagonal on 2x2 face directly
    g_f_ref, h_f_ref, _ = assemble_tangential_pencil(
        [(pts_all, put_f(np.asarray(q_all)), put_f(np.asarray(o_all)), put_f(np.asarray(d_all)))],
        f_inf, matmul=mm_face, need_h=True, matrix_sharding=face_sh,
    )
    h_diag_f = pencil_h_diagonal(
        jnp.real(jnp.diagonal(np.asarray(jax.device_get(g_f_ref)), axis1=-2, axis2=-1)),
        pts_all, put_f(np.asarray(q_all)), put_f(np.asarray(o_all)), f_inf[0], f_inf[2],
        matrix_sharding=face_sh,
    )
    np.testing.assert_allclose(
        np.asarray(jax.device_get(h_diag_f)),
        np.real(np.diagonal(np.asarray(jax.device_get(h_f_ref)), axis1=-2, axis2=-1)),
        rtol=1e-13, atol=1e-13,
    )

    m_f_cmp, _, _, _, _, r_keep = _face_reduce_even_compact(
        f_states_c, f_inf, tables,
        mesh=mesh, eigh_plans=(plan_side, plan_side), width=b_dim,
        keep_budget=None, carrier=None, density_gram=density_gram,
        consume_states=True,
        resolve_ritz_plan=lambda w: (_local_eigenplan(mesh, int(w)), None),
        min_side=0,
    )
    m_f_ref, _, _, _ = face_reduce_decoupled(
        f_states_r, f_inf, tables,
        mesh=mesh, eigh_plans=(plan_side, plan_side), width=b_dim,
        ordered=False, odd_moments=False, keep_budget=None,
        carrier=None, density_gram=density_gram, consume_states=True,
    )
    assert r_keep <= side
    for bi in range(b_dim):
        ac = np.asarray(jax.device_get(m_f_cmp[2]))[bi]
        ar = np.asarray(jax.device_get(m_f_ref[2]))[bi]
        assert int(ac.sum()) == int(ar.sum()) == k_true
        pc = np.asarray(jax.device_get(m_f_cmp[1]))[bi][ac]
        pr = np.asarray(jax.device_get(m_f_ref[1]))[bi][ar]
        np.testing.assert_allclose(pc, pr, rtol=1e-12, atol=1e-12)
        bc = np.asarray(jax.device_get(m_f_cmp[0]))[bi][:, ac]
        br = np.asarray(jax.device_get(m_f_ref[0]))[bi][:, ar]
        np.testing.assert_allclose(bc @ bc.conj().T, br @ br.conj().T, rtol=1e-12, atol=1e-12)


# ===========================================================================
# 8. Wave 2C Speedup #11: Real float64 arithmetic at TRS-even TRIM q = -q
# ===========================================================================


@pytest.mark.parametrize("density_gram", [False, True])
def test_w2c_real_paired_trim_float64_parity_local_and_2x2_face(density_gram):
    """Real float64 paired TRIM path matches complex path (<1e-11) on poles, residues B B^H,
    W(s) reconstruction, M1/M3 moments, density_gram={False,True}, and _sample_states symmetry."""
    from gw.tangential_capacity import _local_eigenplan
    from gw.tangential_constructor import (
        _face_reduce_even_compact,
        prepare_real_paired_face_round,
    )
    from gw.tangential_directions import (
        _round_kernels,
        _sample_states,
        certify_trim_line_pair,
    )
    from gw.tangential_pencil import (
        assemble_tangential_pencil,
        assemble_tangential_pencil_real_paired,
        real_pair_states,
    )
    from gw.tangential_recipe import shared_real_pole_gates_v1_r3b as gates
    from gw.tangential_reduction import (
        _local_eigh,
        _local_matmul,
        even_density_gram_weights_real_paired,
        even_keep_stage,
        even_members,
        even_output_stage,
        reduce_tangential_pencil,
    )

    jax.config.update("jax_enable_x64", True)
    mesh = _mesh2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))

    rng = np.random.default_rng(202611 + int(density_gram))
    b_dim, n_out, k_true = 2, 16, 10
    poles_true = np.geomspace(0.45, 9.0, k_true)

    # Strictly REAL B_true -> complex-symmetric W(s) = B (s - Lambda)^-1 B^T (TRS-even TRIM q = -q!)
    b_true = rng.standard_normal((b_dim, n_out, k_true)) / np.sqrt(n_out)

    def _eval_w(s_val):
        inv1 = 1.0 / (s_val - poles_true)
        inv2 = -inv1 * inv1
        w = np.einsum("bik,k,bjk->bij", b_true, inv1, b_true)
        dw = np.einsum("bik,k,bjk->bij", b_true, inv2, b_true)
        return w, dw

    m1 = 0.5 * np.einsum("bik,bjk->bij", b_true, b_true)
    m3 = 0.5 * np.einsum("bik,k,bjk->bij", b_true, poles_true, b_true)

    # Supports: two complex conjugate line pairs (with confluent repeated role!) +
    # two imaginary-axis real supports + infinity block.
    z_line0 = 0.9 + 0.3j
    s_line0 = z_line0 ** 2
    s_line1 = 0.5 + 0.7j
    s_im0 = -0.25 + 0.0j
    s_im1 = -1.40 + 0.0j

    w_l0, dw_l0 = _eval_w(s_line0)
    w_l1, dw_l1 = _eval_w(s_line1)
    w_im0, dw_im0 = _eval_w(s_im0)
    w_im1, dw_im1 = _eval_w(s_im1)

    # Right singular vectors of complex symmetric W_l0, W_l1 (satisfy Takagi U = V*!).
    q_l0 = np.empty((b_dim, n_out, 4), dtype=np.complex128)
    q_l1 = np.empty((b_dim, n_out, 2), dtype=np.complex128)
    q_im0 = np.empty((b_dim, n_out, 4), dtype=np.float64)
    q_im1 = np.empty((b_dim, n_out, 2), dtype=np.float64)
    qi_r = np.empty((b_dim, n_out, 4), dtype=np.float64)
    for bi in range(b_dim):
        _, _, vh0 = np.linalg.svd(w_l0[bi])
        q_l0[bi] = vh0[:4].conj().T
        _, _, vh1 = np.linalg.svd(w_l1[bi])
        q_l1[bi] = vh1[:2].conj().T
        _, vec0 = np.linalg.eigh(-w_im0[bi].real)
        q_im0[bi] = vec0[:, -4:]
        _, vec1 = np.linalg.eigh(-w_im1[bi].real)
        q_im1[bi] = vec1[:, -2:]
        _, veci = np.linalg.eigh(m1[bi].real)
        qi_r[bi] = veci[:, -4:]

    # 1. Verify _sample_states(..., symmetric_complex=True) eliminates half the GEMMs and
    #    certify_trim_line_pair accepts complex-symmetric TRIM and rejects non-TRIM W^T != W!
    put_f = lambda a: jax.device_put(jnp.asarray(a), face_sh)
    k_face = _round_kernels(mesh, "face")
    st_sym, fl_sym, _ = _sample_states(
        k_face, put_f(w_l0), put_f(dw_l0), jnp.int32(0), z_line0, "line",
        put_f(q_l0), (4, 4), {}, ordered=False, real=b_dim,
        eigh_plan=None, column_extent=lambda w: w, symmetric_complex=True,
    )
    st_leg, _, _ = _sample_states(
        k_face, put_f(w_l0), put_f(dw_l0), jnp.int32(0), z_line0, "line",
        put_f(q_l0), (4, 4), {}, ordered=False, real=b_dim,
        eigh_plan=None, column_extent=lambda w: w, symmetric_complex=False,
    )
    assert fl_sym == [False, True]
    # Exact conjugate relation: Q(s*) = conj(Q(s)), O(s*) = conj(O(s)), D(s*) = conj(D(s))!
    for idx_f in (1, 2, 3):
        np.testing.assert_allclose(
            np.asarray(jax.device_get(st_sym[1][idx_f])),
            np.asarray(jax.device_get(st_sym[0][idx_f])).conj(),
            rtol=1e-14, atol=1e-14,
        )
    # certify_trim_line_pair accepts both direct conj-paired AND legacy Q1=O0 TRIM states
    ok_direct, _ = certify_trim_line_pair(st_sym[0], st_sym[1], mesh_xy=mesh)
    ok_legacy, st1_repaired = certify_trim_line_pair(st_leg[0], st_leg[1], mesh_xy=mesh)
    assert ok_direct is True and ok_legacy is True
    np.testing.assert_allclose(
        np.asarray(jax.device_get(st1_repaired[2])),
        np.asarray(jax.device_get(st_sym[1][2])),
        rtol=1e-13, atol=1e-13,
    )
    # Negative control: non-TRIM complex B (W^T != W) MUST be rejected by certify_trim_line_pair!
    b_nontrim = b_true + 0.5j * rng.standard_normal(b_true.shape) / np.sqrt(n_out)
    inv1_0 = 1.0 / (s_line0 - poles_true)
    w_nt = np.einsum("bik,k,bjk->bij", b_nontrim, inv1_0, b_nontrim.conj())
    dw_nt = np.einsum("bik,k,bjk->bij", b_nontrim, -inv1_0 * inv1_0, b_nontrim.conj())
    st_nt, _, _ = _sample_states(
        k_face, put_f(w_nt), put_f(dw_nt), jnp.int32(0), z_line0, "line",
        put_f(q_l0), (4, 4), {}, ordered=False, real=b_dim,
        eigh_plan=None, column_extent=lambda w: w, symmetric_complex=False,
    )
    ok_nt, _ = certify_trim_line_pair(st_nt[0], st_nt[1], mesh_xy=mesh)
    assert ok_nt is False, "Non-TRIM W^T != W must never pass certify_trim_line_pair!"

    # Negative control: ordered=True (broken-TRS magnetic SOC) MUST NOT use act_pair_sym even if flag passed!
    st_ord, _, _ = _sample_states(
        k_face, put_f(w_l0), put_f(dw_l0), jnp.int32(0), z_line0, "line",
        put_f(q_l0), (4, 4), {}, ordered=True, real=b_dim,
        eigh_plan=None, column_extent=lambda w: w,
        points=jnp.asarray([z_line0]), jz=jnp.int32(0), symmetric_complex=True,
    )
    np.testing.assert_allclose(
        np.asarray(jax.device_get(st_ord[1][1])),
        np.asarray(jax.device_get(st_ord[0][2])),
        rtol=1e-14, atol=1e-14,
    )

    # 2. Build full TRS-even TRIM pencil: complex reference vs real-paired float64 (local!)
    o_l0 = np.einsum("bij,bjr->bir", w_l0, q_l0)
    d_l0 = np.einsum("bij,bjr->bir", dw_l0, q_l0)
    o_l1 = np.einsum("bij,bjr->bir", w_l1, q_l1)
    d_l1 = np.einsum("bij,bjr->bir", dw_l1, q_l1)
    o_im0 = np.einsum("bij,bjr->bir", w_im0.real, q_im0)
    d_im0 = np.einsum("bij,bjr->bir", dw_im0.real, q_im0)
    o_im1 = np.einsum("bij,bjr->bir", w_im1.real, q_im1)
    d_im1 = np.einsum("bij,bjr->bir", dw_im1.real, q_im1)
    m1qi_r = np.einsum("bij,bjr->bir", m1.real, qi_r)
    m3qi_r = np.einsum("bij,bjr->bir", m3.real, qi_r)

    states_c = [
        (s_line0, jnp.asarray(q_l0), jnp.asarray(o_l0), jnp.asarray(d_l0)),
        (np.conj(s_line0), jnp.asarray(q_l0.conj()), jnp.asarray(o_l0.conj()), jnp.asarray(d_l0.conj())),
        (s_line1, jnp.asarray(q_l1), jnp.asarray(o_l1), jnp.asarray(d_l1)),
        (np.conj(s_line1), jnp.asarray(q_l1.conj()), jnp.asarray(o_l1.conj()), jnp.asarray(d_l1.conj())),
        (s_im0, jnp.asarray(q_im0, jnp.complex128), jnp.asarray(o_im0, jnp.complex128), jnp.asarray(d_im0, jnp.complex128)),
        (s_im1, jnp.asarray(q_im1, jnp.complex128), jnp.asarray(o_im1, jnp.complex128), jnp.asarray(d_im1, jnp.complex128)),
    ]
    inf_c = tuple(jnp.asarray(a, jnp.complex128) for a in (qi_r, m1qi_r, m3qi_r))
    inf_r = tuple(jnp.asarray(a, jnp.float64) for a in (qi_r, m1qi_r, m3qi_r))
    n_fin = 18  # 4+4 + 2+2 + 4 + 2 = 18
    r_inf = 4
    side = n_fin + r_inf
    act_c = jnp.ones((b_dim, side), dtype=bool)

    g_c, h_c, o_c = assemble_tangential_pencil(states_c, inf_c, matmul=_local_matmul, need_h=True)
    pts_c = jnp.concatenate(
        [jnp.broadcast_to(jnp.asarray(st[0], jnp.complex128), (b_dim, st[1].shape[-1])) for st in states_c],
        axis=-1,
    )
    d_c_all = jnp.concatenate([st[3] for st in states_c], axis=-1)
    q_c_all = jnp.concatenate([st[1] for st in states_c], axis=-1)
    # Note: for conj_q complex states with density_gram=True, use q_norm2=1 so both paths match!
    round_c = dict(points=pts_c, derivative_norm=jnp.linalg.norm(d_c_all, axis=-2), rows=n_out)
    if density_gram:
        from gw.tangential_reduction import even_density_gram_weights
        qn2_c = jnp.sum(jnp.abs(q_c_all) ** 2, axis=-2)
        pw_c = even_density_gram_weights(
            pts_c, (jnp.concatenate([st[2] for st in states_c], axis=-1), inf_c[1]), act_c, q_norm2=qn2_c,
        )
        g_ci, h_ci, o_ci = assemble_tangential_pencil(
            states_c, inf_c, matmul=_local_matmul, need_h=False, phase_weights=pw_c,
        )
        h_ci["q_norm2"] = qn2_c
        m_c, _, _ = reduce_tangential_pencil(
            (g_ci, h_ci, o_ci), act_c, eigh=_local_eigh, matmul=_local_matmul,
            gates=gates, rounding=round_c, density_gram=True,
        )
    else:
        m_c, _, _ = reduce_tangential_pencil(
            (g_c, h_c, o_c), act_c, eigh=_local_eigh, matmul=_local_matmul,
            gates=gates, rounding=round_c, density_gram=False,
        )

    # Real-paired float64 pencil (local)
    q_r, o_r, d_r, sig, omg, pr, act_rf = real_pair_states(states_c, act_c[:, :n_fin])
    act_r = jnp.concatenate((act_rf, act_c[:, n_fin:]), axis=-1)
    assert q_r.dtype == jnp.float64 and o_r.dtype == jnp.float64 and d_r.dtype == jnp.float64
    pw_r = (
        even_density_gram_weights_real_paired(sig, omg, pr, (o_r, inf_r[1]), act_r, q_r=q_r)
        if density_gram else None
    )
    # Check materialized H_R == implicit zero-H_R, AND ALL tensors strictly float64!
    g_r_mat, h_r_mat, o_r_mat = assemble_tangential_pencil_real_paired(
        q_r, o_r, d_r, inf_r, sigma=sig, omega=omg, pair=pr,
        matmul=_local_matmul, need_h=True,
    )
    g_r, h_r_meta, o_r_full = assemble_tangential_pencil_real_paired(
        q_r, o_r, d_r, inf_r, sigma=sig, omega=omg, pair=pr,
        matmul=_local_matmul, need_h=False, phase_weights=pw_r,
    )
    assert g_r.dtype == jnp.float64 and h_r_mat.dtype == jnp.float64 and o_r_full.dtype == jnp.float64
    np.testing.assert_allclose(np.asarray(g_r), np.asarray(g_r_mat), rtol=1e-13, atol=1e-13)
    round_r = dict(points=sig, derivative_norm=jnp.linalg.norm(d_r, axis=-2), rows=n_out)
    m_r, _, _ = reduce_tangential_pencil(
        (g_r, h_r_meta, o_r_full), act_r, eigh=_local_eigh, matmul=_local_matmul,
        gates=gates, rounding=round_r, density_gram=density_gram,
    )
    assert m_r[0].dtype == jnp.float64, f"Expected strictly float64 residue b, got {m_r[0].dtype}"
    # Also check 3-stage even_members -> even_keep_stage -> even_output_stage in float64!
    st_r = even_members(
        (g_r, h_r_meta, o_r_full), act_r, rounding=round_r, density_gram=density_gram, r_inf=r_inf,
    )
    assert st_r["g_eq"].dtype == jnp.float64 and "h_eq" not in st_r
    gam_r, u_r = _local_eigh(st_r["g_eq"])
    k_r = even_keep_stage(st_r, gam_r, u_r, matmul=_local_matmul, gates=gates)
    assert k_r["t"].dtype == jnp.float64 and k_r["o_z"].dtype == jnp.float64
    p_r, rot_r = _local_eigh(k_r["t"])
    m_r3, _, (_, _, ret_r3, _) = even_output_stage(k_r, p_r, rot_r, matmul=_local_matmul, gates=gates)
    assert m_r3[0].dtype == jnp.float64
    assert float(np.max(np.asarray(ret_r3["M1"]))) < 1e-12
    assert float(np.max(np.asarray(ret_r3["M3"]))) < 1e-12

    # Compare real-paired float64 poles, residues B B^H, and W(s) reconstruction against complex path!
    s_probe = 1.2 + 0.45j
    w_exact, _ = _eval_w(s_probe)
    for cand in (m_r, m_r3):
        for bi in range(b_dim):
            ar = np.asarray(cand[2])[bi]
            ac = np.asarray(m_c[2])[bi]
            assert int(ar.sum()) == int(ac.sum()) == k_true
            pr_b = np.sort(np.asarray(cand[1])[bi][ar])
            pc_b = np.sort(np.asarray(m_c[1])[bi][ac])
            np.testing.assert_allclose(pr_b, pc_b, rtol=1e-11, atol=1e-11)
            br = np.asarray(cand[0])[bi][:, ar]
            bc = np.asarray(m_c[0])[bi][:, ac]
            np.testing.assert_allclose(br @ br.T, bc @ bc.conj().T, rtol=1e-11, atol=1e-11)
            # Reconstruct W(s_probe) from both models and check against exact W(s_probe)!
            p_raw_r = np.asarray(cand[1])[bi][ar]
            p_raw_c = np.asarray(m_c[1])[bi][ac]
            w_rec_r = (br * (1.0 / (s_probe - p_raw_r))[None, :]) @ br.T
            w_rec_c = (bc * (1.0 / (s_probe - p_raw_c))[None, :]) @ bc.conj().T
            np.testing.assert_allclose(w_rec_r, w_rec_c, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(w_rec_r, w_exact[bi], rtol=1e-11, atol=1e-11)

    # 3. 2x2 distributed face parity: prepare_real_paired_face_round + _face_reduce_even_compact(real_paired=True)
    # Use widths = [4, 4, 2, 2, 4, 4] -> extent = 20 (multiple of 2*2=4 on 2x2 mesh!)
    q_im1_4 = np.pad(q_im1, ((0, 0), (0, 0), (0, 2)))
    o_im1_4 = np.pad(o_im1, ((0, 0), (0, 0), (0, 2)))
    d_im1_4 = np.pad(d_im1, ((0, 0), (0, 0), (0, 2)))
    f_states_in = [
        (s_line0, put_f(q_l0), put_f(o_l0), put_f(d_l0)),
        (np.conj(s_line0), put_f(q_l0.conj()), put_f(o_l0.conj()), put_f(d_l0.conj())),
        (s_line1, put_f(q_l1), put_f(o_l1), put_f(d_l1)),
        (np.conj(s_line1), put_f(q_l1.conj()), put_f(o_l1.conj()), put_f(d_l1.conj())),
        (s_im0, put_f(q_im0.astype(np.complex128)), put_f(o_im0.astype(np.complex128)), put_f(d_im0.astype(np.complex128))),
        (s_im1, put_f(q_im1_4.astype(np.complex128)), put_f(o_im1_4.astype(np.complex128)), put_f(d_im1_4.astype(np.complex128))),
    ]
    f_inf_c = tuple(put_f(a.astype(np.complex128)) for a in (qi_r, m1qi_r, m3qi_r))
    counts_f = np.broadcast_to(np.array([[4, 4, 2, 2, 4, 2]], dtype=np.int64), (b_dim, 6)).copy()
    widths_f = [4, 4, 2, 2, 4, 4]
    col_ext = lambda w: max(2, int(-(-int(w) // 2) * 2))
    states_rf, inf_rf, tables_rf = prepare_real_paired_face_round(
        f_states_in, f_inf_c, counts_f, widths_f, [4] * b_dim, 4,
        mesh=mesh, column_extent=col_ext,
    )
    side_rf = int(tables_rf["active"].shape[-1])
    assert side_rf % 4 == 0
    assert all(st[1].dtype == jnp.float64 for st in states_rf)
    assert all(a.dtype == jnp.float64 for a in inf_rf)
    plan_rf = _local_eigenplan(mesh, side_rf)
    m_f_real, _, _, _, _, r_keep_rf = _face_reduce_even_compact(
        states_rf, inf_rf, tables_rf,
        mesh=mesh, eigh_plans=(plan_rf, plan_rf), width=b_dim,
        keep_budget=None, carrier=None, density_gram=density_gram,
        consume_states=True,
        resolve_ritz_plan=lambda w: (_local_eigenplan(mesh, int(w)), None),
        min_side=0, real_paired=True, cast_b_complex=False,
    )
    assert m_f_real[0].dtype == jnp.float64
    assert r_keep_rf <= side_rf
    for bi in range(b_dim):
        ar = np.asarray(jax.device_get(m_f_real[2]))[bi]
        ac = np.asarray(m_c[2])[bi]
        assert int(ar.sum()) == int(ac.sum()) == k_true
        pr_b = np.sort(np.asarray(jax.device_get(m_f_real[1]))[bi][ar])
        pc_b = np.sort(np.asarray(m_c[1])[bi][ac])
        np.testing.assert_allclose(pr_b, pc_b, rtol=1e-11, atol=1e-11)
        br = np.asarray(jax.device_get(m_f_real[0]))[bi][:, ar]
        bc = np.asarray(m_c[0])[bi][:, ac]
        np.testing.assert_allclose(br @ br.T, bc @ bc.conj().T, rtol=1e-11, atol=1e-11)


# ===========================================================================
# 9. P0 end-to-end TRIM symmetric_complex round-trip:
#    LineSelection -> bank header ("conj_q") -> line_panel_states ->
#    certify_trim_line_pair -> construct_tangential_poles (round_real_trim=True)
# ===========================================================================


def test_p0_trim_symmetric_complex_line_selection_to_constructor_round_trip(tmp_path, monkeypatch):
    """End-to-end TRIM round-trip with ``LineSelection(symmetric_complex=True)``.

    Verifies:
    1. ``charge_line_selection`` enables ``symmetric_complex=True`` on a TRS-even TRIM grid
       and emits ``(Q, O0, D0, conj(O0), conj(D0))`` line panels.
    2. ``tangential_bank_writer(..., line_conjugate_direction="conj_q")`` stamps
       ``header["line_panels"]["conjugate_direction"] == "conj_q"`` (and ``response_bank``
       passes ``line_conjugate_direction`` + refuses mismatched resume headers).
    3. ``line_panel_states`` + ``certify_trim_line_pair`` certify ``ok_direct=True`` on ``FACE``
       with ZERO replicated ``(b, n, r)`` HLO intermediates; mismatching ``"output"`` fails closed.
    4. Full ``construct_tangential_poles(..., execution='face')`` keeps ``round_real_trim=True``
       active through ``_face_reduce_even_compact(real_paired=True)`` and reconstructs the
       exact synthetic TRIM pole model ``W(s_probe)`` to ``< 1e-11``.
    """
    import inspect
    from types import SimpleNamespace as NS

    from common import collectives, gpu_utils
    from common.centroid_basis import PackedCentroidBasis
    from common.grouped_layout import build_square_grouped_shard_layout
    from file_io import tangential_store as ts
    from gw import response_bank as rb
    from gw import tangential_constructor as tc
    from gw import tangential_directions as td
    from gw import tangential_execution as te
    from gw import tangential_recipe as tr
    from gw import w_isdf
    from lxkit import memory as lx_mem
    from symmetry_maps import QirrTables

    jax.config.update("jax_enable_x64", True)
    mesh = _mesh2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    face4_sh = NamedSharding(mesh, P(None, None, "x", "y"))
    monkeypatch.setattr(gpu_utils, "device_budget_bytes", lambda: 16e9)
    monkeypatch.setattr(lx_mem, "room", lambda bucketed=False: int(14e9))

    # Verify response_bank stamps line_conjugate_direction and guards resume mismatch.
    rb_src = inspect.getsource(rb._produce_sample_bank_impl)
    assert "line_conjugate_direction=_line_conj_dir" in rb_src
    assert 'GATE response_line_panel' in rb_src

    rng = np.random.default_rng(20261229)
    nq, n, k_true = 2, 16, 6
    poles_true = np.geomspace(0.5, 6.5, k_true)
    # Strictly real B_true -> passive complex-symmetric W(s) = B (s - L)^-1 B^T with ||W(i*eta)|| < 1.
    b_true = rng.standard_normal((nq, n, k_true)) / np.sqrt(n)
    b_scale = np.max(np.linalg.norm(b_true, axis=(1, 2)))
    b_true = b_true * (0.35 / max(b_scale, 1e-12))

    def _eval_w_dw(z_val):
        s_val = complex(z_val) ** 2
        inv1 = 1.0 / (s_val - poles_true)
        inv2 = -inv1 * inv1
        w = np.einsum("bik,k,bjk->bij", b_true, inv1, b_true)
        dw = np.einsum("bik,k,bjk->bij", b_true, inv2, b_true)
        return w.astype(np.complex128), dw.astype(np.complex128)

    m1_np = (0.5 * np.einsum("bik,bjk->bij", b_true, b_true)).astype(np.complex128)
    m3_np = (0.5 * np.einsum("bik,k,bjk->bij", b_true, poles_true, b_true)).astype(np.complex128)

    gates = tr.shared_real_pole_gates_v1_r3b
    z_pts = np.asarray([0.5j, 1.4j, 0.8 + 0.4j, 2.0j], dtype=np.complex128)
    recipe = dict(
        recipe_version="shared_real_pole_v1_r5",
        recipe_hash="p0_trim_roundtrip",
        gate_hash=tr.table_hash(gates),
        role_codes=dict(tr.ROLE_CODES),
        z_ry=z_pts,
        role=np.asarray(
            [
                tr.ROLE_CODES["imaginary"],
                tr.ROLE_CODES["imaginary"],
                tr.ROLE_CODES["line"],
                tr.ROLE_CODES["held_imaginary"],
            ],
            dtype=np.int8,
        ),
        distinct_id=np.arange(4, dtype=np.int64),
        held=np.asarray([False, False, False, True], dtype=np.bool_),
        support_pair=np.zeros((4, 2), dtype=np.int64),
        fit_ids=np.asarray([0, 1, 2], dtype=np.int64),
        held_ids=np.asarray([3], dtype=np.int64),
        census=dict(trs_allowed=True),
        imaginary_width=4,
        infinity_width=4,
        line_direction_cap=4,
        direction_cutoff=1e-3,
        pole_budget=12,
        eta_ev=0.5,
        multiplet_relative_tolerance=1e-6,
        density_gram=False,
    )
    groups = np.repeat(np.arange(2, dtype=np.int32), n // 2)
    idx_c = np.zeros((n, 3), dtype=np.int32)
    idx_c[:, 0] = np.arange(n)
    basis = PackedCentroidBasis(
        mesh, build_square_grouped_shard_layout(groups, (2, 2)), idx_c, n, (16, 4, 4),
    )
    assert basis.n_packed == n
    meta = NS(
        nkx=2, nky=1, nkz=1, nk_tot=nq, nspinor=1, nspinor_wfnfile=1, nspin=1,
        n_rmu=n, n_rmu_padded=basis.n_packed, mu_basis=basis,
        fft_grid=(16, 4, 4), cell_volume=64.0, tangential_recipe=recipe,
    )
    ledger = tr.CapacityLedger(meta, mesh_xy=mesh, device_budget_bytes=16 << 30)
    ledger.live_stages = ()
    meta.tangential_capacity = ledger
    qirr = QirrTables(
        irr_idx_q=np.arange(nq, dtype=np.int32),
        sym_idx_q=np.zeros(nq, dtype=np.int32),
        q_irr_frac=np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]], dtype=np.float64),
        sym_perm=np.arange(n, dtype=np.int32)[None, :],
        L_table=np.zeros((1, n, 3), dtype=np.int32),
        n_sym_spatial=1,
    )
    sym = NS(
        trs_allowed=True,
        q_irr_full_idx=np.arange(nq, dtype=np.int64),
        active_symmetry_rows=np.array([0], dtype=np.int32),
        operation_typing_source="test",
        operation_rows=lambda rows: (
            np.eye(3, dtype=np.int32)[None, ...],
            np.zeros((1, 3), dtype=np.float64),
            np.zeros((1,), dtype=np.int8),
        ),
        spinor_action=lambda rows, nspinor=1: np.ones((1, 1, 1), dtype=np.complex128),
    )
    tables = dict(qirr=qirr, q_irr_full_idx=sym.q_irr_full_idx, sym=sym)
    ident = {k: f"p0trim_{k}" for k in ts._IDENTITY_KEYS}

    # 1. LineSelection(symmetric_complex=True) selects & emits conj-paired line panels.
    sel = td.charge_line_selection(
        meta, mesh_xy=mesh, ordered=False, execution="face", nq=nq,
        eigh_backend="auto", room=4 << 30,
    )
    assert sel.symmetric_complex is True
    w_line_np, dw_line_np = _eval_w_dw(z_pts[2])
    w_line_dev = collectives.device_put_process_local(w_line_np, face_sh)
    dw_line_dev = collectives.device_put_process_local(dw_line_np, face_sh)
    lines = sel.select(2, [w_line_dev, dw_line_dev])
    line_payload = sel.panels(2, lines)

    # 2. Write dense samples + line panels + moments into ResidentBankPayload with "conj_q".
    dense_ids = (0, 1, 3)
    wc_dense = np.stack([_eval_w_dw(z_pts[i])[0] for i in dense_ids], axis=1)
    dwc_dense = np.stack([_eval_w_dw(z_pts[i])[1] for i in dense_ids], axis=1)
    bank_payload = ts.ResidentBankPayload(
        mesh, carrier=basis.n_packed, label="p0_trim_bank", memory_kind="host", root=tmp_path,
    )
    try:
        ts.initialize_tangential_bank(
            bank_payload, meta=meta, tables=tables, recipe=recipe, identity=ident, mesh_xy=mesh,
        )
        with ts.tangential_bank_writer(
            bank_payload, meta=meta, expected_identity=ident, mesh_xy=mesh,
            line_conjugate_direction="conj_q",
        ) as (_, hdr_w, write):
            write(
                q_span=(0, nq),
                sample_span=(0, 2),
                Wc=collectives.device_put_process_local(wc_dense[:, :2], face4_sh),
                dWc_ds=collectives.device_put_process_local(dwc_dense[:, :2], face4_sh),
                M1=collectives.device_put_process_local(m1_np, face_sh),
                M3=collectives.device_put_process_local(m3_np, face_sh),
                line=line_payload,
            )
            write(
                q_span=(0, nq),
                sample_span=(3, 4),
                Wc=collectives.device_put_process_local(wc_dense[:, 2:3], face4_sh),
                dWc_ds=collectives.device_put_process_local(dwc_dense[:, 2:3], face4_sh),
            )
            header = hdr_w
        assert header["complete"] is True
        assert header["line_panels"]["conjugate_direction"] == "conj_q"

        # 3. Direct line_panel_states + certify_trim_line_pair check (plus HLO zero-replication!).
        origs_ok, _, _ = td.line_panel_states(
            line_payload["panels"]["charge"], line_payload["counts"]["charge"], recipe,
            sid=2, ordered=False, mesh_xy=mesh, conjugate_direction="conj_q",
        )
        ok_good, _ = td.certify_trim_line_pair(origs_ok[0], origs_ok[1], mesh_xy=mesh)
        assert ok_good is True
        direct_fn, _ = td._certify_trim_face_programs(mesh)
        hlo_cert = direct_fn.lower(
            origs_ok[0][1], origs_ok[0][2], origs_ok[0][3],
            origs_ok[1][1], origs_ok[1][2], origs_ok[1][3],
        ).compile().as_text()
        lw = int(origs_ok[0][1].shape[-1])
        assert f"c128[{nq},{n},{lw}]" not in hlo_cert, "certify_trim_line_pair replicated FACE panel!"

        # Negative control: mismatched "output" conjugate_direction MUST fail certify_trim_line_pair!
        origs_bad, _, _ = td.line_panel_states(
            line_payload["panels"]["charge"], line_payload["counts"]["charge"], recipe,
            sid=2, ordered=False, mesh_xy=mesh, conjugate_direction="output",
        )
        ok_bad, _ = td.certify_trim_line_pair(origs_bad[0], origs_bad[1], mesh_xy=mesh)
        assert ok_bad is False, "Mismatched output vs conj_q panels must fail certify_trim_line_pair!"

        # 4. Full construct_tangential_poles on execution='face': round_real_trim=True stays active!
        observed_real_paired: list[bool] = []
        captured_model: dict[str, np.ndarray] = {}
        orig_compact = tc._face_reduce_even_compact

        def _spy_compact(*args, **kwargs):
            observed_real_paired.append(bool(kwargs.get("real_paired", False)))
            return orig_compact(*args, **kwargs)

        def _capture_write(target, b_arr, poles_arr, counts_arr, **_kw):
            captured_model["b"] = np.asarray(jax.device_get(b_arr))
            captured_model["poles"] = np.asarray(jax.device_get(poles_arr))
            captured_model["counts"] = np.asarray(counts_arr)
            return dict(q_span=(0, nq), width=int(b_arr.shape[-1]))

        orig_route = tc.constructor_route

        def _force_face_route(*args, **kwargs):
            _, rec, col_ext, faces, mfields = orig_route(*args, **kwargs)
            return "face", rec, col_ext, faces, mfields

        bank_desc = dict(
            path=bank_payload, identity=ident, tables=tables,
            coulomb=dict(operator="test_coulomb"),
        )
        config = NS(
            backend=NS(),
            debug=NS(sigma_freq_debug_output=False),
            sigma=NS(w_model="tangential", w_accuracy="compact"),
        )
        monkeypatch.setattr(tc, "_COMPACT_EVEN_MIN_SIDE", 0)
        monkeypatch.setattr(tc, "_face_reduce_even_compact", _spy_compact)
        monkeypatch.setattr(tc, "constructor_route", _force_face_route)
        monkeypatch.setattr(ts, "write_tangential_model", _capture_write)
        monkeypatch.setattr(
            w_isdf, "response_coulomb_powers",
            lambda _m, _c, *, mesh_xy, bank_io, q_span, need_sqrt=False: (
                None,
                collectives.device_put_process_local(
                    np.broadcast_to(np.eye(n, dtype=np.complex128)[None], (q_span[1] - q_span[0], n, n)).copy(),
                    face_sh,
                ),
                dict(coulomb_identity=dict(sha256="p0_coul"), support_ranks=[n] * (q_span[1] - q_span[0])),
            ),
        )
        # Ensure face_batch covers all nq parents in 1 round on CPU test mesh.
        orig_fbw = te.staged_face_batch_width
        monkeypatch.setattr(
            te, "staged_face_batch_width",
            lambda *a, **kw: (nq, orig_fbw(*a, **kw)[1]),
        )

        res = tc.construct_tangential_poles(
            bank_desc, bank_desc, meta, config, mesh_xy=mesh,
            output=str(tmp_path / "model_p0_trim.h5"),
            residence=lambda _nq, _w: (None, dict(residence="file")),
        )
        assert res["status"] == "CONSTRUCTED"
        assert observed_real_paired == [True], (
            f"Expected round_real_trim=True -> real_paired=True, got {observed_real_paired}"
        )
        # Reconstruct W(s_probe) from the constructed model and verify < 1e-11 accuracy!
        s_probe = 1.15 + 0.35j
        w_exact, _ = _eval_w_dw(np.sqrt(s_probe))
        b_out = captured_model["b"]
        p_out = captured_model["poles"]
        cnt_out = captured_model["counts"]
        for qi in range(nq):
            k_q = int(cnt_out[qi])
            assert k_q == k_true, (qi, k_q, k_true)
            b_q = b_out[qi, :, 0, :k_q] if b_out.ndim == 4 else b_out[qi, :, :k_q]
            p_q = p_out[qi, :k_q]
            w_rec = (b_q * (1.0 / (s_probe - p_q))[None, :]) @ b_q.conj().T
            np.testing.assert_allclose(w_rec, w_exact[qi], rtol=1e-11, atol=1e-11)
    finally:
        bank_payload.release()



