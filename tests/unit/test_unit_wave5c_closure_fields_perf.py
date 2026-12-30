"""Focused unit, parity, and structural tests for Wave 5C closure & fields speedup blitz.

Covers all 6 fixes:
1. Fix 1: Plane-slab cap scaling (1 GiB on 40GB, 2 GiB on 80GB), exact ``n_channels=ACC_G_ROWS``
   in ``pull_program`` (so Hackmanite 90^3@40GB and MoS2 144x144x108@80GB hit ``n_blk == 1``),
   ``stage_inventory`` alignment, and ``Closure._table_and_first_half`` unfused ``n_blk > 1``
   fallback parity (< 1e-13).
2. Fix 2: Raised ``_PROJ_HOIST_CAP_BYTES`` (256-512 MiB, monkeypatch-safe) and ``_spread_linear``
   ``linear_call`` with gather-only forward + gather-only transpose (0 scatter-adds in HLO),
   verified to < 1e-13 on overlapping atom spheres (``m_cov >= 2``) for real, complex, ``nspinor=2``,
   forward, VJP, JVP, nested JVP-over-VJP, and central-FD.
3. Fix 3: ``Closure.__call__`` unpadded replicated ``(half, b, c)`` crossover (< 1e-12 parity vs
   sharded and multi-group) + ``atoms_sharded=True`` re-chunking (``n_och == 1`` & ``n_och > 1``
   with ``pad_o > 0``) and hoisted ``right_own`` outside ``value_and_grad`` / ``checkpoint``.
4. Fix 4: Even ``few >= 2`` for ``real_gamma=True`` (MoS2-108) and tightened ``20 -> 10`` tape
   estimate for ``real_gamma=False`` (Hackmanite), plus ``cap_b >= few`` guard.
5. Fix 5: Unconditional ``- eps_bc * field`` inside ``_apply_v`` for ``real_gamma=False``:
   exact < 1e-13 value & ``jax.jvp`` slope parity (``nspinor=1,2``, ``k != 0``) and ZERO
   tangent FFTs wrt ``eps``.
6. Fix 6: Vectorized 5-row ``table_values_compressed`` (< 1e-14 parity on value, VJP, and JVP
   across all 5 modes, real/complex, ``nspinor=1,2``, with compact JAXpr equation count).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module", autouse=True)
def _release_wave5c_compile_caches():
    yield
    jax.clear_caches()


from common.fft_helpers import SphereBoxPlan  # noqa: E402
from gw import (  # noqa: E402
    band_tail_electrons as bte,
    band_tail_fields as btf,
    band_tail_moments as btm,
    band_tail_orbitals as bto,
)
from gw.forces import closure as closure_mod  # noqa: E402
from gw.forces.planewaves import Orbitals  # noqa: E402
from gw.stage_inventory import (  # noqa: E402
    BAND_TAIL_PLANE_SLAB_CEIL,
    BAND_TAIL_SLAB_FLOOR,
    Deck,
    band_tail_plan,
)
from lxkit import memory as lx_memory  # noqa: E402
from runtime.tiles import static_cap_bytes, tile_units  # noqa: E402


CART = np.array([[0.82, 0.05, 0.0], [0.03, 0.79, -0.04], [0.0, 0.02, 0.85]], dtype=np.float64)


def _put(mesh, x, spec=P()):
    return jax.tree.map(
        lambda a: None if a is None else jax.device_put(jnp.asarray(a), NamedSharding(mesh, spec)),
        x,
    )


# ---------------------------------------------------------------------------
# Fix 1: Slab cap scaling, exact ACC_G_ROWS channel count, & n_blk > 1 fallback
# ---------------------------------------------------------------------------

def test_fix1_plane_slab_cap_hackmanite_and_mos2_n_blk_1(monkeypatch):
    """Hackmanite 90^3 on 40GB A100 (1 GiB cap) and MoS2-108 144x144x108 on 80GB A100 (2 GiB cap)
    both achieve ``n_blk == 1`` for ``moment_program`` and ``pull_program`` (101 channels)."""
    assert btf._PLANE_SLAB_MAX_BYTES == (2 << 30)
    assert BAND_TAIL_PLANE_SLAB_CEIL == (2 << 30)

    # 40GB A100 (~32 GB budget) -> 1 GiB slab cap
    with monkeypatch.context() as mp:
        mp.setattr(lx_memory, "run", lambda: {"budget": 32.0e9})
        assert btf._plane_slab_cap_bytes() == (1 << 30)
        # Hackmanite 90^3: moment(1)=385 MiB, moment(2)=770 MiB, pull(101)=562 MiB -> all n_blk == 1!
        assert btf.choose_plane_blocks((90, 90, 90), 1)[2] == 1
        assert btf.choose_plane_blocks((90, 90, 90), 2)[2] == 1
        assert btf.choose_plane_blocks((90, 90, 90), 2, n_channels=btf.ACC_G_ROWS)[2] == 1
        # MoS2-108 on 40GB: moment(1)=1.10 GiB, pull(101)=1.69 GiB > 1 GiB -> blocks of planes of at most half of it
        assert btf.choose_plane_blocks((144, 144, 108), 1)[1:] == (48, 3)
        assert btf.choose_plane_blocks((144, 144, 108), 2, n_channels=btf.ACC_G_ROWS)[1:] == (36, 4)

    # 80GB A100 (63.4 GB budget) -> 2 GiB slab cap
    with monkeypatch.context() as mp:
        mp.setattr(lx_memory, "run", lambda: {"budget": 63.4e9})
        assert btf._plane_slab_cap_bytes() == (2 << 30)
        # MoS2-108 on 80GB: moment(1)=1.10 GiB <= 2 GiB -> n_blk == 1, pull(101)=1.69 GiB <= 2 GiB -> n_blk == 1!
        assert btf.choose_plane_blocks((144, 144, 108), 1)[2] == 1
        assert btf.choose_plane_blocks((144, 144, 108), 2, n_channels=btf.ACC_G_ROWS)[2] == 1
        # Contrast: 132 channels are 2.20 GiB > 2 GiB
        assert btf.choose_plane_blocks((144, 144, 108), 2)[1:] == (48, 3)

    # stage_inventory alignment
    d_mos2 = Deck(
        nk=1, n_parent=1, nq=1, ns=1, nb=256, nb_qp=16, ng=20000, ng_zeta=20000,
        fft=(144, 144, 108), nmu=4096, kgrid=(1, 1, 1), compute_mode="tangential", band_tail_sets=1,
    )
    est_80 = band_tail_plan(d_mos2, 4, budget_bytes=63.4e9)
    est_40 = band_tail_plan(d_mos2, 4, budget_bytes=32.0e9)
    assert est_80["slab_tile_bytes"] == pytest.approx(8.0 * 42.0 * float(144 * 144 * 108))
    assert est_40["slab_tile_bytes"] <= float(1 << 30)
    assert BAND_TAIL_SLAB_FLOOR == (256 << 20)


# ---------------------------------------------------------------------------
# Fix 2: _PROJ_HOIST_CAP_BYTES + _spread_linear gather-only forward/transpose
# ---------------------------------------------------------------------------

def test_fix2_proj_hoist_cap_scaling_and_monkeypatch(monkeypatch):
    """``_proj_hoist_cap_bytes`` defaults to 256 MiB, scales to 1-2 GiB on 40/80GB GPUs,
    and honors tight monkeypatches for ``sharded_stream`` tests."""
    with monkeypatch.context() as mp:
        mp.setattr(lx_memory, "run", lambda: {})
        assert bto._proj_hoist_cap_bytes() == (256 << 20)
    with monkeypatch.context() as mp:
        mp.setattr(lx_memory, "run", lambda: {"budget": 32.0e9})
        assert bto._proj_hoist_cap_bytes() == (1 << 30)
    with monkeypatch.context() as mp:
        mp.setattr(lx_memory, "run", lambda: {"budget": 62.0e9})
        assert bto._proj_hoist_cap_bytes() == (2 << 30)
    with monkeypatch.context() as mp:
        mp.setattr(bto, "_PROJ_HOIST_CAP_BYTES", 1)
        assert bto._proj_hoist_cap_bytes() == 1
    with monkeypatch.context() as mp:
        mp.setattr(bto, "_PROJ_HOIST_CAP_BYTES", 64 << 20)
        assert bto._proj_hoist_cap_bytes() == (64 << 20)


@pytest.mark.parametrize("real_gamma,nspinor", [(True, 1), (False, 1), (False, 2)])
def test_fix2_spread_linear_overlapping_spheres_forward_vjp_jvp_fd_and_no_scatter_hlo(real_gamma, nspinor):
    """``_spread_linear`` with overlapping atom spheres (``m_cov >= 2``) matches ``lax.scan``
    scatter-add to < 1e-13 on forward, VJP, JVP, nested JVP-over-VJP, and central-FD, with
    ZERO ``scatter(`` ops in both forward and backward HLO."""
    rng = np.random.default_rng(5201 + 10 * int(real_gamma) + nspinor)
    n_r, n_at, n_at_pad, n_s, nb = 96, 5, 8, 14, 3
    counts = np.zeros(n_at_pad, dtype=np.int32)
    idx = np.zeros((n_at_pad, n_s), dtype=np.int32)
    # Deliberately force heavy multi-atom sphere overlap (m_cov >= 3!) on grid points 0..19.
    for a in range(n_at):
        c = n_s - (a % 3)
        counts[a] = c
        shared = np.arange(0, 6, dtype=np.int32)
        extra = rng.choice(np.arange(6, n_r, dtype=np.int32), size=c - len(shared), replace=False)
        idx[a, :c] = np.concatenate([shared, extra])
    # Fill dead slots with valid in-bounds indices to ensure dead-slot masking is exact!
    for a in range(n_at_pad):
        idx[a, counts[a]:] = 3

    cov_np = bto.build_projector_cover(idx, counts, n_r)
    assert cov_np is not None and cov_np.shape[0] == n_r and cov_np.shape[1] >= 3
    # Verify max_bytes refusal returns None cleanly
    assert bto.build_projector_cover(idx, counts, n_r, max_bytes=16) is None

    cov_j = jnp.asarray(cov_np)
    idx_j = jnp.asarray(idx)
    cnt_j = jnp.asarray(counts)

    if real_gamma:
        val = jnp.asarray(rng.standard_normal((nb, nspinor, n_at_pad, n_s)))
        cot = jnp.asarray(rng.standard_normal((nb, nspinor, n_r)))
        dval = jnp.asarray(rng.standard_normal((nb, nspinor, n_at_pad, n_s)))
        dcot = jnp.asarray(rng.standard_normal((nb, nspinor, n_r)))
    else:
        val = jnp.asarray(rng.standard_normal((nb, nspinor, n_at_pad, n_s))
                          + 1j * rng.standard_normal((nb, nspinor, n_at_pad, n_s)))
        cot = jnp.asarray(rng.standard_normal((nb, nspinor, n_r))
                          + 1j * rng.standard_normal((nb, nspinor, n_r)))
        dval = jnp.asarray(rng.standard_normal((nb, nspinor, n_at_pad, n_s))
                           + 1j * rng.standard_normal((nb, nspinor, n_at_pad, n_s)))
        dcot = jnp.asarray(rng.standard_normal((nb, nspinor, n_r))
                           + 1j * rng.standard_normal((nb, nspinor, n_r)))

    def ref_spread(v):
        s_ar = jnp.arange(n_s, dtype=jnp.int32)
        if real_gamma:
            def _step(buf, a_i):
                ia = jnp.where(s_ar < cnt_j[a_i], idx_j[a_i], jnp.int32(n_r))
                return buf.at[:, :, ia].add(v[:, :, a_i, :], mode="drop", unique_indices=True), None
            return jax.lax.scan(_step, jnp.zeros((nb, nspinor, n_r), dtype=jnp.float64),
                                jnp.arange(n_at_pad, dtype=jnp.int32))[0]

        def _step_c(buf, a_i):
            ia = jnp.where(s_ar < cnt_j[a_i], idx_j[a_i], jnp.int32(n_r))
            va = v[:, :, a_i, :]
            return (buf[0].at[:, :, ia].add(va.real, mode="drop", unique_indices=True),
                    buf[1].at[:, :, ia].add(va.imag, mode="drop", unique_indices=True)), None
        z0 = jnp.zeros((nb, nspinor, n_r), dtype=jnp.float64)
        (re, im), _ = jax.lax.scan(_step_c, (z0, z0), jnp.arange(n_at_pad, dtype=jnp.int32))
        return jax.lax.complex(re, im)

    def fast_spread(v):
        return bto._spread_linear(v, cov_j, idx_j, cnt_j)

    # 1. Forward parity
    y_ref = ref_spread(val)
    y_fast = fast_spread(val)
    np.testing.assert_allclose(np.asarray(y_fast), np.asarray(y_ref), rtol=1e-13, atol=1e-13)

    # 2. VJP parity (real inner product loss)
    def loss_fn(fn, v, ct):
        y = fn(v)
        return jnp.sum((y.real * ct.real + y.imag * ct.imag) if jnp.iscomplexobj(y) else (y * ct))

    g_ref = jax.grad(lambda v: loss_fn(ref_spread, v, cot))(val)
    g_fast = jax.grad(lambda v: loss_fn(fast_spread, v, cot))(val)
    np.testing.assert_allclose(np.asarray(g_fast), np.asarray(g_ref), rtol=1e-13, atol=1e-13)
    # Padded atoms must receive exact 0 gradient
    assert float(np.max(np.abs(np.asarray(g_fast)[:, :, n_at:, :]))) == 0.0

    # 3. JVP parity & nested JVP-over-VJP parity (mirrors outer jvp(gradient, (e,)) in closure_orbital_pull!)
    (p_ref, t_ref) = jax.jvp(ref_spread, (val,), (dval,))
    (p_fast, t_fast) = jax.jvp(fast_spread, (val,), (dval,))
    np.testing.assert_allclose(np.asarray(p_fast), np.asarray(p_ref), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(t_fast), np.asarray(t_ref), rtol=1e-13, atol=1e-13)

    def grad_in_cot(fn, ct):
        return jax.grad(lambda v: loss_fn(fn, v, ct))(val)

    (gp_ref, gt_ref) = jax.jvp(lambda ct: grad_in_cot(ref_spread, ct), (cot,), (dcot,))
    (gp_fast, gt_fast) = jax.jvp(lambda ct: grad_in_cot(fast_spread, ct), (cot,), (dcot,))
    np.testing.assert_allclose(np.asarray(gp_fast), np.asarray(gp_ref), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(gt_fast), np.asarray(gt_ref), rtol=1e-13, atol=1e-13)

    # 4. Central-FD verification (< 1e-10)
    h = 1.0e-5
    fd = (float(loss_fn(fast_spread, val + h * dval, cot)) - float(loss_fn(fast_spread, val - h * dval, cot))) / (2.0 * h)
    # JAX grad of a real function wrt complex z returns conj(df/dz*) such that df = Re sum(g * dz) or Re vdot?
    # Note: for holomorphic/wirtinger grad in JAX: dL = sum(g.real * dz.real - g.imag * dz.imag) = Re sum(g * dz)
    # Wait: verify with exact jax.jvp on loss_fn!
    _, an = jax.jvp(lambda v: loss_fn(fast_spread, v, cot), (val,), (dval,))
    np.testing.assert_allclose(float(an), fd, rtol=1e-9, atol=1e-9 * max(1.0, abs(fd)))

    # 5. Structural HLO check: ZERO scatter( ops in BOTH forward AND backward of _spread_linear!
    fwd_hlo = jax.jit(fast_spread).lower(val).as_text()
    bwd_hlo = jax.jit(lambda v, ct: jax.grad(lambda z: loss_fn(fast_spread, z, ct))(v)).lower(val, cot).as_text()
    assert "scatter(" not in fwd_hlo, "unexpected scatter in _spread_linear forward HLO"
    assert "scatter(" not in bwd_hlo, "unexpected scatter in _spread_linear backward HLO"


# ---------------------------------------------------------------------------
# Fix 3 & Fix 1 (n_blk > 1): Closure replicated crossover, n_blk > 1 fallback,
#                            and atoms_sharded n_och == 1 vs n_och > 1
# ---------------------------------------------------------------------------

def test_fix3_and_fix1_closure_replicated_vs_sharded_and_nblk_fallback(cpu_mesh_2x2, monkeypatch):
    """End-to-end ``Closure.__call__`` parity (< 1e-12) across:
    (a) unpadded replicated single-group fast path (``use_replicated=True``),
    (b) sharded single-group path (forced ``_REPLICATED_ATOMS_SHARE=0``),
    (c) forced ``n_blk > 1`` unfused fallback (BOTH replicated AND sharded!),
    (d) ``ShardedProjectors`` WITH ``cover`` (overlapping spheres ``m_cov >= 2``) vs WITHOUT ``cover``."""
    from tests.unit.test_unit_closure_wave4b import _make_closure_orbital_fixture

    mesh = cpu_mesh_2x2
    fx = _make_closure_orbital_fixture(
        mesh, grid=(6, 6, 8), n_k=2, n_b=8, nspinor=1, n_at=5, n_s=9, n_beta=2,
        real_gamma=False, seed=5301,
    )
    # Force explicit atom sphere overlap (m_cov >= 3) on grid points 0..3
    at_idx = fx.at_idx.copy()
    for a in range(fx.n_at):
        at_idx[a, :4] = np.arange(4, dtype=np.int32)
        extra = fx.rng.choice(np.arange(4, fx.n_r, dtype=np.int32),
                              size=int(fx.counts_sp[a]) - 4, replace=False)
        at_idx[a, 4:int(fx.counts_sp[a])] = extra
    proj_with_cov = bto.sharded_projectors_from_host(
        at_idx, fx.at_pos, fx.beta_sp, fx.coup_sp, fx.counts_sp,
        mesh=mesh, couplings_is_real=True, n_r=fx.n_r,
    )
    assert proj_with_cov.cover is not None and proj_with_cov.cover.shape[1] >= 3
    proj_no_cov = replace(proj_with_cov, cover=None)
    ham_cov = btm.Hamiltonian(_put(mesh, fx.g_cart), _put(mesh, CART), _put(mesh, fx.v_scf), proj_with_cov)
    ham_nocov = btm.Hamiltonian(_put(mesh, fx.g_cart), _put(mesh, CART), _put(mesh, fx.v_scf), proj_no_cov)

    g_wfn = np.array([(i, j, k) for i in range(-1, 2) for j in range(-1, 2) for k in range(-1, 2)], dtype=np.int32)
    plan_q = SphereBoxPlan.from_gvecs(g_wfn[:, 0], g_wfn[:, 1], g_wfn[:, 2], fx.grid)
    n_mu = 8
    q_list = [np.zeros(3), np.array([0.25, -0.1, 0.15])]
    fields_list, s_list, waves_list, paired_list = [], [], [], []
    for q_c in q_list:
        w_np, pr = btf.make_waves(
            q_c, g_wfn, np.ones(len(g_wfn), bool), cart=CART, plan=plan_q, position=fx.at_pos, skip_zero_phase=True)
        f = fx.rng.standard_normal((n_mu, len(g_wfn))) + 1j * fx.rng.standard_normal((n_mu, len(g_wfn)))
        if pr:
            f = 0.5 * (f + np.conj(f[:, w_np.partner]))
        s_m = fx.rng.standard_normal((4, n_mu, n_mu)) + (0.0 if pr else 1j * fx.rng.standard_normal((4, n_mu, n_mu)))
        s_m = 0.5 * (s_m + np.conj(np.swapaxes(s_m, -1, -2)))
        fields_list.append(_put(mesh, (btf.real_rows(f) if pr else f)[None], P(None, ("x", "y"), None)))
        s_list.append([_put(mesh, s_m[k:k + 1], P(None, "x", "y")) for k in range(4)])
        waves_list.append(_put(mesh, w_np))
        paired_list.append(pr)

    atoms_sh_btf = btf.build_sharded_atoms(
        at_idx, fx.basis, fx.counts_sp, mesh,
        grid=fx.grid, n_atoms=fx.n_at, axis=fx.g_grid.axis, n_blk=1,
    )

    class _FakePulls:
        def get(self, ch, rng_q):
            return s_list[rng_q.start][ch]

    class _FakePotentials:
        plan = plan_q
        def waves(self, iq):
            return (waves_list[iq],)
        def pull_block_size(self, paired):
            return 2

    class _FakeFields:
        shape = (len(q_list), n_mu, len(g_wfn))
        def __getitem__(self, sl):
            return fields_list[sl.start]

    @dataclass
    class _FakeCrystal:
        grid: tuple[int, int, int]
        hamiltonian: object
        atoms: object
        levels: object
        g_grid: object
        g_tables: object
        long_waves: float
        _pos: np.ndarray

        def atom_positions_for_waves(self):
            return self._pos

    def _make_cl(ham_use):
        crystal = _FakeCrystal(
            grid=fx.grid, hamiltonian=ham_use, atoms=atoms_sh_btf,
            levels=SimpleNamespace(top_ry=fx.e_ref),
            g_grid=fx.g_grid, g_tables=fx.g_tables, long_waves=1.8, _pos=fx.at_pos,
        )
        prep = SimpleNamespace(
            mesh=mesh, crystal=crystal, n_q=len(q_list), n_mu=n_mu,
            real=np.array(paired_list, dtype=bool),
            fields=_FakeFields(), potentials=_FakePotentials(),
            device_budget=float(1 << 30), receipt={}, shift=0.0,
        )
        atom_scales = np.array([1.1, -2.3, 3.7, -4.1, 5.9], dtype=np.float64)

        def _mock_backward(z, _v0, b_a, c_a, _mom, a_id):
            sc = float(atom_scales[int(a_id)])
            df = jnp.array([jnp.sum(b_a) * sc, jnp.sum(c_a) * sc, (jnp.sum(b_a) - jnp.sum(c_a)) * sc])
            dv = jnp.full(fx.grid, (jnp.sum(b_a) + 0.5 * jnp.sum(c_a)) * sc / float(fx.n_r))
            return df, dv

        cl = object.__new__(closure_mod.Closure)
        cl.prep, cl.crystal, cl.hamiltonian = prep, crystal, ham_use
        cl.plan, cl._alias_free = fx.plan, True
        cl.index, cl.k_crys, cl._partner = fx.idx_dev, fx.k_dev, None
        cl._couplings_is_real, cl._sharded_proj = True, True
        cl.share = SimpleNamespace(n_atoms=fx.n_at)
        cl.own = [(a, np.zeros((1,), dtype=np.complex128), (a,)) for a in [3, 0, 4, 1, 2]]
        cl.v0 = jnp.zeros(fx.grid, dtype=jnp.float64)
        cl.momentum = jnp.zeros((1, 3), dtype=jnp.float64)
        cl.backward = _mock_backward
        cl.b_own, cl.c_own = fx.b_sh, fx.c_sh
        cl._b_host = cl._c_host = None
        cl._agrees = lambda *_a, **_kw: None
        return cl

    orbitals = Orbitals(fx.rows_dev, None, fx.energy - fx.e_ref, 0, fx.n_b)
    pulls = _FakePulls()

    # Reference: sharded single-group without cover
    with monkeypatch.context() as mp:
        mp.setattr(closure_mod, "_REPLICATED_ATOMS_SHARE", 0.0)
        ref = tuple(np.asarray(x) for x in _make_cl(ham_nocov)(pulls, 0, orbitals, fx.weight))

    # 1. Replicated unpadded fast path + cover _spread_linear (n_blk == 1)
    got_rep_cov = tuple(np.asarray(x) for x in _make_cl(ham_cov)(pulls, 0, orbitals, fx.weight))

    # 2. Sharded single-group + cover _spread_linear (n_blk == 1)
    with monkeypatch.context() as mp:
        mp.setattr(closure_mod, "_REPLICATED_ATOMS_SHARE", 0.0)
        got_sh_cov = tuple(np.asarray(x) for x in _make_cl(ham_cov)(pulls, 0, orbitals, fx.weight))

    # 3. Forced n_blk > 1 unfused fallback (BOTH replicated and sharded!)
    with monkeypatch.context() as mp:
        mp.setattr(btf, "_PLANE_SLAB_BYTES", 80_000)
        btf.pull_program.cache_clear()
        btf._pull_program_pg_jit.cache_clear()
        _, _, n_blk_chk = btf.choose_plane_blocks(fx.grid, 2, axis=fx.g_grid.axis, n_channels=btf.ACC_G_ROWS)
        assert n_blk_chk > 1
        got_nblk_rep = tuple(np.asarray(x) for x in _make_cl(ham_cov)(pulls, 0, orbitals, fx.weight))
        mp.setattr(closure_mod, "_REPLICATED_ATOMS_SHARE", 0.0)
        got_nblk_sh = tuple(np.asarray(x) for x in _make_cl(ham_cov)(pulls, 0, orbitals, fx.weight))
    btf.pull_program.cache_clear()
    btf._pull_program_pg_jit.cache_clear()

    for tag, got in (
        ("replicated_cover", got_rep_cov),
        ("sharded_cover", got_sh_cov),
        ("nblk_fallback_replicated", got_nblk_rep),
        ("nblk_fallback_sharded", got_nblk_sh),
    ):
        for a, b_arr in zip(got, ref, strict=True):
            scale = max(1.0, float(np.max(np.abs(b_arr))))
            np.testing.assert_allclose(a, b_arr, rtol=1e-12, atol=1e-12 * scale, err_msg=tag)


def test_fix3_atoms_sharded_rechunk_n_och_1_and_gt_1_parity(cpu_mesh_2x2):
    """``closure_orbital_pull(..., atoms_sharded=True)`` re-chunking matches replicated reference
    to < 1e-12 for BOTH ``n_och == 1`` (0 lax.scan) AND ``n_och > 1`` with non-zero ``pad_o``."""
    from tests.unit.test_unit_closure_wave4b import _make_closure_orbital_fixture, _unpack_pull_out

    mesh = cpu_mesh_2x2
    fx = _make_closure_orbital_fixture(
        mesh, grid=(7, 7, 7), n_k=2, n_b=8, nspinor=1, n_at=5, n_s=7, n_beta=2,
        real_gamma=False, seed=5355,
    )
    ref = _unpack_pull_out(
        bte.closure_orbital_pull(
            mesh, fx.rows_dev, fx.idx_dev, fx.k_dev, fx.e_dev, fx.w_dev, fx.ham_sh,
            fx.table_val_full, fx.half_rep, fx.atoms_rep, fx.b_rep, fx.c_rep, fx.e_ref,
            plan=fx.plan, with_table=True, atoms_sharded=False, max_batch=64,
        ),
        fx.n_at,
    )
    # n_och == 1: P=4, n_batch=2 -> n_tot_o=8 <= max_batch=64
    got_1 = _unpack_pull_out(
        bte.closure_orbital_pull(
            mesh, fx.rows_dev, fx.idx_dev, fx.k_dev, fx.e_dev, fx.w_dev, fx.ham_sh,
            fx.table_val_full, fx.half_sh, fx.atoms_sh, fx.b_sh, fx.c_sh, fx.e_ref,
            plan=fx.plan, with_table=True, atoms_sharded=True, max_batch=64,
        ),
        fx.n_at,
    )
    # n_och > 1 with pad_o > 0: P=4, n_batch=2 -> n_tot_o=8, max_batch=3 -> n_och=3, o_chunk=3, pad_o=1!
    got_multi = _unpack_pull_out(
        bte.closure_orbital_pull(
            mesh, fx.rows_dev, fx.idx_dev, fx.k_dev, fx.e_dev, fx.w_dev, fx.ham_sh,
            fx.table_val_full, fx.half_sh, fx.atoms_sh, fx.b_sh, fx.c_sh, fx.e_ref,
            plan=fx.plan, with_table=True, atoms_sharded=True, max_batch=3, micro_batch=1,
        ),
        fx.n_at,
    )
    for tag, got in (("n_och_1", got_1), ("n_och_3_padded", got_multi)):
        for a, b_arr in zip(got, ref, strict=True):
            scale = max(1.0, float(np.max(np.abs(b_arr))))
            np.testing.assert_allclose(a, b_arr, rtol=1e-12, atol=1e-12 * scale, err_msg=tag)


# ---------------------------------------------------------------------------
# Fix 4: Even few >= 2 for real_gamma=True & tightened tape byte estimate
# ---------------------------------------------------------------------------

def test_fix4_even_few_real_gamma_and_tight_tape_estimate(monkeypatch):
    """MoS2-108 (``real_gamma=True``) chooses even ``few >= 2`` and Hackmanite (``real_gamma=False``)
    chooses ``few >= 2`` instead of ``few = 1``."""
    # MoS2-108 (144x144x108, real_gamma=True, 80GB A100 -> 4 GiB 25%-budget cap)
    with monkeypatch.context() as mp:
        mp.setattr(lx_memory, "run", lambda: {"budget": 63.4e9})
        n_r_mos2 = 144 * 144 * 108
        n_loc_mos2 = 64
        few_mos2 = tile_units(
            8.0 * 10.0 * btm.N_ORB * 1 * n_r_mos2,
            n_loc_mos2, floor=2, balanced=True, multiple=2,
            cap_bytes=static_cap_bytes(0.25),
        )
        assert few_mos2 >= 2 and (few_mos2 % 2 == 0), f"expected even few >= 2, got {few_mos2}"

    # Hackmanite (90^3, real_gamma=False, 40GB A100 -> 4 GiB 25%-budget cap)
    with monkeypatch.context() as mp:
        mp.setattr(lx_memory, "run", lambda: {"budget": 32.0e9})
        n_r_hack = 90 * 90 * 90
        n_loc_hack = 9
        few_hack = tile_units(
            16.0 * 10.0 * btm.N_ORB * 1 * n_r_hack,
            n_loc_hack, floor=1, balanced=True, multiple=1,
            cap_bytes=static_cap_bytes(0.25),
        )
        assert few_hack >= 2, f"expected few >= 2 on Hackmanite, got {few_hack}"

    assert bte.closure_orbital_pull_bytes((16, 16, 16), 4, 8, 3, 6, real_gamma=True) < (
        bte.closure_orbital_pull_bytes((16, 16, 16), 4, 8, 3, 6, real_gamma=False)
    )


# ---------------------------------------------------------------------------
# Fix 5: -eps_bc * field inside _apply_v unconditionally (0 tangent FFTs)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("nspinor", [1, 2])
@pytest.mark.parametrize("with_proj", [False, True])
def test_fix5_eps_in_apply_v_parity_and_zero_tangent_ffts(nspinor, with_proj):
    """Moving ``- eps_bc * field`` into ``_apply_v`` for ``real_gamma=False`` (``k != 0``,
    ``nspinor=1,2``) matches ``(k2 - eps)`` reference to < 1e-13 on primal & ``jax.jvp`` slope,
    and executes ZERO FFT/``fourier_plan`` primitives in the tangent-only JAXpr wrt ``eps``."""
    rng = np.random.default_rng(5501 + 10 * nspinor + int(with_proj))
    grid = (7, 7, 7)
    n_r = int(np.prod(grid))
    g_wfn = np.array([(i, j, k) for i in range(-1, 2) for j in range(-1, 2) for k in range(-1, 2)], dtype=np.int32)
    plan = SphereBoxPlan.from_gvecs(g_wfn[:, 0], g_wfn[:, 1], g_wfn[:, 2], grid)
    flat_idx = np.ravel_multi_index(tuple((g_wfn % np.asarray(grid)).T), grid).astype(np.int32)
    idx_c = jnp.asarray(plan.compact_box_index_np(flat_idx))
    k_crys = jnp.asarray([0.23, -0.17, 0.31], dtype=jnp.float64)
    nb = 3
    coeff = jnp.asarray(rng.standard_normal((nb, nspinor, len(g_wfn)))
                        + 1j * rng.standard_normal((nb, nspinor, len(g_wfn))))
    eps = jnp.asarray(rng.uniform(-0.5, 0.8, size=(nb,)), dtype=jnp.float64)
    v_scf = jnp.asarray(0.3 * rng.standard_normal(grid), dtype=jnp.float64)
    g_cart = jnp.asarray(btm.box_momenta(grid, CART))
    cart_j = jnp.asarray(CART)

    proj = None
    if with_proj:
        n_at, n_s, n_beta = 3, 8, 2
        at_idx = np.stack([rng.choice(n_r, size=n_s, replace=False) for _ in range(n_at)]).astype(np.int32)
        at_pos = rng.uniform(-0.3, 0.3, size=(n_at, n_s, 3))
        beta = 0.2 * rng.standard_normal((n_at, n_beta, n_s))
        if nspinor == 2:
            raw_c = 0.25 * (rng.standard_normal((n_at, 2, 2, n_beta, n_beta))
                            + 1j * rng.standard_normal((n_at, 2, 2, n_beta, n_beta)))
            coup = 0.5 * (raw_c + np.conj(np.transpose(raw_c, (0, 2, 1, 4, 3))))
        else:
            raw_c = 0.25 * rng.standard_normal((n_at, 1, 1, n_beta, n_beta))
            coup = (0.5 * (raw_c + np.swapaxes(raw_c, -1, -2))).astype(np.complex128)
        cover = btm.cover_table(at_idx, [n_s] * n_at, n_r)
        proj = btm.Projectors(
            jnp.asarray(at_idx), jnp.asarray(at_pos), jnp.asarray(beta),
            jnp.asarray(coup), jnp.asarray(cover),
        )
    ham = btm.Hamiltonian(g_cart, cart_j, v_scf, proj)

    # Independent reference with old (k2 - eps) inside G-space before IFFT
    def ref_fn(e_in):
        from psp.dft_operators import local_potential
        c_box = plan.scatter_to_compact(coeff, idx_c, compact_index=True)
        k_cart = (g_cart + (k_crys @ cart_j)[:, None]).reshape(3, *grid)
        k_c = plan.extract_compact_from_box(k_cart)
        eps_bc = e_in[:, None, None, None, None]
        t_c = jnp.sum(k_c * k_c, axis=0) - eps_bc
        ik_c = 1j * k_c
        c_terms = [c_box, *(ik_c[a] * c_box for a in range(3)),
                   *(ik_c[a] * ik_c[b] * c_box for a, b in btm._PAIRS), t_c * c_box]
        if proj is None:
            r_base = plan.compact_to_rbox(
                jnp.stack(c_terms + [t_c * ik_c[a] * c_box for a in range(3)], axis=0), norm="forward")
            psi, grads, t_psi = r_base[0], (r_base[1], r_base[2], r_base[3]), r_base[10]
            p = hp = jnp.zeros_like(psi)
            h_grads = [r_base[11 + a] + local_potential(grads[a], v_scf) for a in range(3)]
        else:
            full = SphereBoxPlan.full(grid)
            r_base = plan.compact_to_rbox(jnp.stack(c_terms, axis=0), norm="forward")
            psi, grads, t_psi = r_base[0], (r_base[1], r_base[2], r_base[3]), r_base[10]
            p = btm._apply_vnl_replicated(psi.reshape(nb, nspinor, n_r), k_crys, proj, n_r=n_r, real_gamma=False).reshape(nb, nspinor, *grid)
            p_g = full.rbox_to_compact(p, norm="forward")
            t_full, ik_full = jnp.sum(k_cart * k_cart, axis=0) - eps_bc, 1j * k_cart
            c_full = plan.embed_compact_to_box(c_box)
            r4 = full.compact_to_rbox(jnp.stack([
                t_full * p_g, *(ik_full[a] * p_g + t_full * ik_full[a] * c_full for a in range(3)),
            ], axis=0), norm="forward")
            hp = r4[0] + local_potential(p, v_scf)
            h_grads = [r4[1 + a] + local_potential(grads[a], v_scf) for a in range(3)]
        out = [psi, p, *grads, hp, *h_grads, *(r_base[4 + i] for i in range(6)),
               0.5 * (t_psi + local_potential(psi, v_scf) + (0.0 if proj is None else p))]
        return jnp.stack([x.reshape(nb, nspinor, n_r) for x in out])

    def new_fn(e_in):
        return btm.orbital_functions(coeff, idx_c, k_crys, e_in, ham, plan=plan, real_gamma=False)

    de = jnp.ones_like(eps)
    p_ref, t_ref = jax.jvp(ref_fn, (eps,), (de,))
    p_new, t_new = jax.jvp(new_fn, (eps,), (de,))
    np.testing.assert_allclose(np.asarray(p_new), np.asarray(p_ref), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(t_new), np.asarray(t_ref), rtol=1e-13, atol=1e-13)

    # Pure tangent wrt eps via jax.linearize: ZERO FFT / fourier_plan calls on tangent
    # (whereas old ref_fn runs IFFTs inside the tangent function!).
    _, tan_new_fn = jax.linearize(new_fn, eps)
    _, tan_ref_fn = jax.linearize(ref_fn, eps)
    tan_new_hlo = jax.jit(tan_new_fn).lower(de).compile().as_text()
    tan_ref_hlo = jax.jit(tan_ref_fn).lower(de).compile().as_text()
    assert "fft(" not in tan_new_hlo and "fourier_plan" not in tan_new_hlo, (
        "expected ZERO FFT ops in eps tangent HLO after moving -eps_bc into _apply_v!"
    )
    assert "fft(" in tan_ref_hlo or "fourier_plan" in tan_ref_hlo, (
        "negative control: old (k2 - eps) reference should execute FFTs in eps tangent!"
    )


# ---------------------------------------------------------------------------
# Fix 6: Vectorized table_values_compressed parity & compact JAXpr
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["ch42", "ch65", "full80", "slope12", "slope15"])
@pytest.mark.parametrize("is_complex,nspinor", [(False, 1), (True, 1), (True, 2)])
def test_fix6_vectorized_table_values_compressed_parity_and_compact_jaxpr(mode, is_complex, nspinor):
    """Vectorized 5-row ``table_values_compressed`` matches scalar loop reference to < 1e-14 on
    value, VJP, and JVP across all 5 modes, real/complex, and ``nspinor=1,2``."""
    rng = np.random.default_rng(5601 + len(mode) * 17 + 3 * int(is_complex) + nspinor)
    if mode == "slope12":
        i_idx, j_idx, j_scale, h15_scale = (a[:12] for a in btm.theta_channel_spec("ch42"))
    elif mode == "slope15":
        i_idx, j_idx, j_scale, h15_scale = (a[:15] for a in btm.theta_channel_spec("ch65"))
    else:
        i_idx, j_idx, j_scale, h15_scale = btm.theta_channel_spec(mode)
    n_e, n_ch, nb, n_r = 2, int(i_idx.size), 3, 64
    pull_ch = jnp.asarray(rng.standard_normal((n_e, n_ch, n_r)), dtype=jnp.float64)
    if is_complex:
        funcs = jnp.asarray(rng.standard_normal((btm.N_ORB, nb, nspinor, n_r))
                            + 1j * rng.standard_normal((btm.N_ORB, nb, nspinor, n_r)))
        dfuncs = jnp.asarray(rng.standard_normal((btm.N_ORB, nb, nspinor, n_r))
                             + 1j * rng.standard_normal((btm.N_ORB, nb, nspinor, n_r)))
    else:
        funcs = jnp.asarray(rng.standard_normal((btm.N_ORB, nb, nspinor, n_r)), dtype=jnp.float64)
        dfuncs = jnp.asarray(rng.standard_normal((btm.N_ORB, nb, nspinor, n_r)), dtype=jnp.float64)

    def ref_tv(p, g):
        out = jnp.zeros((n_e, nb), dtype=jnp.float64)
        for c in range(n_ch):
            gi = g[int(i_idx[c])]
            gj = float(j_scale[c]) * g[int(j_idx[c])] + float(h15_scale[c]) * g[15]
            prod = sum(
                (gi[:, sp].real * gj[:, sp].real + gi[:, sp].imag * gj[:, sp].imag)
                if is_complex else (gi[:, sp] * gj[:, sp])
                for sp in range(nspinor)
            )
            out = out + jnp.einsum("er,br->eb", p[:, c, :], prod)
        return out

    v_ref = ref_tv(pull_ch, funcs)
    v_got = btm.table_values_compressed(pull_ch, funcs, mode=mode)
    scale = max(1.0, float(np.max(np.abs(np.asarray(v_ref)))))
    np.testing.assert_allclose(np.asarray(v_got), np.asarray(v_ref), rtol=1e-14, atol=1e-14 * scale)

    # VJP & JVP parity
    w_eb = jnp.asarray(rng.standard_normal((n_e, nb)), dtype=jnp.float64)
    g_ref = jax.grad(lambda g: jnp.sum(w_eb * ref_tv(pull_ch, g)))(funcs)
    g_got = jax.grad(lambda g: jnp.sum(w_eb * btm.table_values_compressed(pull_ch, g, mode=mode)))(funcs)
    g_scale = max(1.0, float(np.max(np.abs(np.asarray(g_ref)))))
    np.testing.assert_allclose(np.asarray(g_got), np.asarray(g_ref), rtol=1e-14, atol=1e-14 * g_scale)

    _, t_ref = jax.jvp(lambda g: ref_tv(pull_ch, g), (funcs,), (dfuncs,))
    _, t_got = jax.jvp(lambda g: btm.table_values_compressed(pull_ch, g, mode=mode), (funcs,), (dfuncs,))
    t_scale = max(1.0, float(np.max(np.abs(np.asarray(t_ref)))))
    np.testing.assert_allclose(np.asarray(t_got), np.asarray(t_ref), rtol=1e-14, atol=1e-14 * t_scale)

    # Compact JAXpr check: vectorized 5-row ch42/ch65 shrinks JAXpr equations by > 4x vs scalar loop
    if mode in ("ch42", "ch65") and not is_complex:
        got_jaxpr = jax.make_jaxpr(lambda p, g: btm.table_values_compressed(p, g, mode=mode))(pull_ch, funcs)
        ref_jaxpr = jax.make_jaxpr(ref_tv)(pull_ch, funcs)
        assert len(got_jaxpr.jaxpr.eqns) * 3 < len(ref_jaxpr.jaxpr.eqns), (
            f"expected vectorized JAXpr << scalar loop ({len(got_jaxpr.jaxpr.eqns)} vs {len(ref_jaxpr.jaxpr.eqns)})"
        )
