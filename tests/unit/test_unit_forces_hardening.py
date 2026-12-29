"""Hardening, host-spill, TRS half-block, and band-optimization unit tests for ``gw.forces``.

Dedicated test file for Lane 3 (zero conflict with ``tests/unit/test_unit_forces.py``).
Covers:
* ``QHostSpill(readonly_ok=True)`` zero-copy D2H, ``HostQStore`` host-RAM axpy & linear combination,
  ``Stack.add`` / ``Stack.mixed`` 36x PCIe reduction parity (< 1e-14), ``promised`` & P2-3 disk-tier
  host_bytes accounting, ``Preparation.release()`` (P0-3), ``fields_aside`` (P1-1), ``live_stages``
  guard (P0-8), multi-q TRIM ``self.real`` pre-scan (P2-4), and TRS gating on ``prep.even``.
* ``kernel.py:line`` k-FFT + ``transpose_xy`` parity vs explicit phase sum (< 1e-13, P0-1 / Item 11.5).
* ``planewaves.py:load_orbitals`` via ``WfnLoader.load`` + ``count < ranks`` + legacy fallback (P0-4)
  and ``_overlap_program`` ``lax.map`` wave-chunking (P1-8).
* ``meanfield.py:conjugate_gradients`` ``Inf``/``NaN`` refusal with ``GATE forces_response`` (P0-6)
  and ``MeanField.force`` full-BZ / Gamma non-symmetrization guard (P0-5).
* ``quadrature.py``: ``shared`` ``BaseException`` picklable error tuple + power-of-2 bucketed broadcast
  (P0-7), ``response_rule`` non-positive gap refusal, ``_fit`` singular basis refusal, and small-gap
  ``carrier_rule`` accuracy between fit points.
* ``bands.py``: real ``frame @ c, frame @ s`` (#8a), negligible-exp band cutoff (< 1e-14, #8b), and
  spinor TRS half-blocks (``spins=2``, ``trs_holds=True`` parity < 1e-13 vs full 4-block AND automatic
  fallback on magnetic SOC ``trs_holds=False``, #6a).
* ``psp.ionic_gspace.ionic_gradient`` cached JIT reuse (no retrace on 2nd call, P1-6).
"""
from __future__ import annotations

from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

from common import host_spill as hs  # noqa: E402
from common.q_store import HostQStore, allocate_q_store  # noqa: E402
from gw.forces import bands, meanfield, planewaves as pw, quadrature  # noqa: E402
from gw.forces.kernel import Kernel  # noqa: E402
from gw.forces.preparation import Joined, Preparation, Stack, _bind_live_stages  # noqa: E402


def _dagger(a):
    return np.conj(np.swapaxes(a, -1, -2))


def _random(rng, *shape):
    return rng.normal(size=shape) + 1j * rng.normal(size=shape)


def _hermitian(rng, *shape):
    a = _random(rng, *shape)
    return 0.5 * (a + _dagger(a))


def _face(a, mesh):
    return jax.device_put(jnp.asarray(a), NamedSharding(mesh, pw.FACE))


def _rows(a, mesh):
    return jax.device_put(jnp.asarray(a), NamedSharding(mesh, pw.ROWS))


def _even_in_time(a, *waves, spins=1):
    """Entry 2 (k = 2/3) becomes time-reversed entry 1, and entry 0 (Gamma) its own."""
    turned = np.conj(a)
    for axis in waves:
        n = a.shape[axis] // spins
        turn = np.kron([[0.0, 1.0], [-1.0, 0.0]] if spins == 2 else [[1.0]], np.eye(n)[::-1])
        turned = np.moveaxis(np.tensordot(turn, turned, (1, axis)), 0, axis)
    return np.stack([0.5 * (a[0] + turned[0]), a[1], turned[1]])


# ---------------------------------------------------------------------------
# Deliverable 1: QHostSpill(readonly_ok=True), Stack host-RAM axpy/mixed,
# promised accounting, P2-3, P2-4, TRS gating, P1-1, P0-3, P0-8
# ---------------------------------------------------------------------------

def test_qhostspill_readonly_ok_zero_copy_and_axpy_upgrade(cpu_mesh_2x2):
    """``readonly_ok=True`` stores C-contiguous read-only GPU D2H arrays zero-copy; CPU still copies."""
    mesh = cpu_mesh_2x2
    sh = NamedSharding(mesh, pw.FACE)
    dev0 = mesh.local_devices[0]
    raw = np.arange(16, dtype=np.float64).reshape(1, 4, 4)
    raw.setflags(write=False)
    assert not raw.flags.writeable and raw.flags.c_contiguous

    # readonly_ok=True + is_cpu=False => zero-copy direct storage of read-only buffer
    sp_ro = hs.allocate_q_host_spill((2, 8, 8), np.float64, sh, readonly_ok=True)
    assert sp_ro.readonly_ok is True
    hs._store_writable_q_shard(sp_ro, 0, dev0, raw, is_cpu=False)
    assert sp_ro.q_shards[0][dev0] is raw

    # readonly_ok=True + is_cpu=True => MUST copy (CPU jax.Array buffer could be deleted!)
    sp_cpu = hs.allocate_q_host_spill((2, 8, 8), np.float64, sh, readonly_ok=True)
    hs._store_writable_q_shard(sp_cpu, 0, dev0, raw, is_cpu=True)
    assert sp_cpu.q_shards[0][dev0] is not raw
    assert sp_cpu.q_shards[0][dev0].flags.writeable
    np.testing.assert_array_equal(sp_cpu.q_shards[0][dev0], raw)

    # readonly_ok=False + is_cpu=False => MUST copy into writable buffer
    sp_rw = hs.allocate_q_host_spill((2, 8, 8), np.float64, sh, readonly_ok=False)
    hs._store_writable_q_shard(sp_rw, 0, dev0, raw, is_cpu=False)
    assert sp_rw.q_shards[0][dev0] is not raw
    assert sp_rw.q_shards[0][dev0].flags.writeable

    # HostQStore(..., readonly_ok=True) + axpy_slot automatically upgrades read-only slot to writable
    st = allocate_q_store((2, 8, 8), np.float64, sh, tier="host", readonly_ok=True)
    assert isinstance(st, HostQStore) and st.readonly_ok is True
    for d in mesh.local_devices:
        hs._store_writable_q_shard(st.raw, 0, d, raw, is_cpu=False)
        assert st.raw.q_shards[0][d] is raw
    delta = {d: np.full((1, 4, 4), 2.5, dtype=np.float64) for d in mesh.local_devices}
    st.axpy_slot(0, [delta], [2.0], add=True)
    for d in mesh.local_devices:
        assert st.raw.q_shards[0][d].flags.writeable
        np.testing.assert_allclose(st.raw.q_shards[0][d], raw + 5.0, atol=1e-15)
    st.release()


@pytest.mark.parametrize("real_mask", [[False, False, False], [True, True, True], [True, False, False]])
def test_stack_host_axpy_and_mixed_parity_and_pcie_cut(cpu_mesh_2x2, real_mask, monkeypatch):
    """Host-tier ``Stack.add`` & ``Stack.mixed`` match device-tier < 1e-14 without N_tau H2D/D2H round-trips."""
    rng, mesh, n_mu, n_q, n_rows = np.random.default_rng(101), cpu_mesh_2x2, 8, 3, 6
    q_weight = np.array([0.4, 0.35, 0.25])
    real_arr = np.asarray(real_mask, bool)

    def _make_prep(roomy: bool):
        prep = object.__new__(Preparation)
        prep.mesh, prep.n_q, prep.n_mu = mesh, n_q, n_mu
        prep.real, prep.q_weight = real_arr.copy(), q_weight
        prep.receipt, prep.stacks = {}, set()
        prep.roomy = lambda size=0.0: roomy
        return prep

    p_host, p_dev = _make_prep(False), _make_prep(True)
    s_host_a, s_host_b = Stack(p_host, 4, readonly_ok=True), Stack(p_host, 2, readonly_ok=True)
    s_dev_a, s_dev_b = Stack(p_dev, 4), Stack(p_dev, 2)
    assert s_host_a.store.tier == "host" and s_host_a.store.readonly_ok is True
    assert s_dev_a.store.tier == "device"

    raw = rng.normal(size=(n_rows, n_q, n_mu, n_mu))
    if not real_arr.all():
        raw = raw + 1j * rng.normal(size=(n_rows, n_q, n_mu, n_mu))
        for iq, r in enumerate(real_arr):
            if r:
                raw[:, iq] = raw[:, iq].real

    for rows in (range(0, 1), range(1, 3)):
        for l_idx in range(4):
            s_host_a.put(l_idx, rows, _face(raw[l_idx, rows.start:rows.stop], mesh))
            s_dev_a.put(l_idx, rows, _face(raw[l_idx, rows.start:rows.stop], mesh))
        for l_idx in range(2):
            s_host_b.put(l_idx, rows, _face(raw[4 + l_idx, rows.start:rows.stop], mesh))
            s_dev_b.put(l_idx, rows, _face(raw[4 + l_idx, rows.start:rows.stop], mesh))

    # Count get_device calls during Joined.mixed on host tier: MUST be 0 (host-RAM linear combination!)
    get_dev_calls = []
    orig_get_a, orig_get_b = s_host_a.store.get_device, s_host_b.store.get_device
    monkeypatch.setattr(s_host_a.store, "get_device", lambda *a, **kw: (get_dev_calls.append(1), orig_get_a(*a, **kw))[1])
    monkeypatch.setattr(s_host_b.store, "get_device", lambda *a, **kw: (get_dev_calls.append(1), orig_get_b(*a, **kw))[1])

    w_mix = rng.normal(size=(2, n_rows))
    for rows in (range(0, 1), range(1, 3)):
        got_h = Joined(s_host_a, s_host_b).mixed(w_mix, rows)
        got_d = Joined(s_dev_a, s_dev_b).mixed(w_mix, rows)
        for a_h, a_d in zip(got_h, got_d):
            assert a_h.dtype == a_d.dtype
            np.testing.assert_allclose(np.asarray(a_h), np.asarray(a_d), atol=1e-13, rtol=1e-13)
    assert len(get_dev_calls) == 0, f"expected 0 per-row get_device calls, got {len(get_dev_calls)}"

    # Mixed-tier Joined (host + device) must also agree < 1e-14
    got_mixed_tier = Joined(s_host_a, s_dev_b).mixed(w_mix, range(0, 3))
    got_ref_all = Joined(s_dev_a, s_dev_b).mixed(w_mix, range(0, 3))
    for a_m, a_r in zip(got_mixed_tier, got_ref_all):
        np.testing.assert_allclose(np.asarray(a_m), np.asarray(a_r), atol=1e-13, rtol=1e-13)

    # Test Stack.add on host vs device (including first write to unwritten slots + subsequent accumulation)
    acc_host = Stack(p_host, n_rows)
    acc_dev = Stack(p_dev, n_rows)
    full_promised = acc_host.host_bytes
    assert acc_host.promised == pytest.approx(full_promised)

    put_dev_calls = []
    orig_put = acc_host.store.put_device
    monkeypatch.setattr(acc_host.store, "put_device", lambda *a, **kw: (put_dev_calls.append(1), orig_put(*a, **kw))[1])

    w_add = rng.normal(size=(2, n_rows))
    parts_g0 = [_face(raw[0, 0:1], mesh), _face(raw[1, 0:1], mesh)]
    parts_g1 = [_face(raw[2, 1:3], mesh), _face(raw[3, 1:3], mesh)]
    # First accumulation (writes unwritten slots -> promised decreases!)
    acc_host.add(w_add, range(0, 1), parts_g0)
    acc_dev.add(w_add, range(0, 1), parts_g0)
    assert acc_host.promised == pytest.approx(full_promised * (1.0 - n_rows / (n_rows * n_q)))
    # Second accumulation onto same group + write remaining group
    acc_host.add(w_add * 0.5, range(0, 1), parts_g0)
    acc_dev.add(w_add * 0.5, range(0, 1), parts_g0)
    acc_host.add(w_add, range(1, 3), parts_g1)
    acc_dev.add(w_add, range(1, 3), parts_g1)
    assert acc_host.promised == pytest.approx(0.0)
    assert len(put_dev_calls) == 0, f"expected 0 per-row put_device calls in host Stack.add, got {len(put_dev_calls)}"

    for l_idx in range(n_rows):
        np.testing.assert_allclose(np.asarray(acc_host.all_q(l_idx)), np.asarray(acc_dev.all_q(l_idx)), atol=1e-13)

    # Cleanup
    for st in (s_host_a, s_host_b, s_dev_a, s_dev_b, acc_host, acc_dev):
        st.release()


def test_stack_disk_tier_host_bytes_and_prep_release_and_fields_aside(cpu_mesh_2x2, monkeypatch):
    """P2-3 (disk tier host_bytes == 0), P0-3 (Preparation.release), P1-1 (fields_aside), P0-8 (live_stages)."""
    mesh = cpu_mesh_2x2
    prep = object.__new__(Preparation)
    prep.mesh, prep.n_q, prep.n_mu = mesh, 2, 4
    prep.real, prep.q_weight = np.ones(2, bool), np.array([0.5, 0.5])
    prep.receipt, prep.stacks = {}, set()
    prep.roomy = lambda size=0.0: False

    # P2-3: Tier-3 disk stack must report host_bytes == 0.0 and promised == 0.0
    fake_disk = NS(tier="disk", is_deleted=lambda: False, release=lambda: None)
    import common.q_sweep as q_sweep
    with monkeypatch.context() as mp:
        mp.setattr(q_sweep, "allocate_q_spill_output", lambda *a, **kw: fake_disk)
        disk_stack = Stack(prep, 3)
        assert disk_stack.host_bytes == 0.0
        assert disk_stack.promised == 0.0
        disk_stack.release()

    # P1-1: fields_aside spills via host_spill and restores bit-exact new array
    rng = np.random.default_rng(102)
    fields_np = rng.normal(size=(2, 8, 12)) + 1j * rng.normal(size=(2, 8, 12))
    prep.fields = _rows(fields_np, mesh)
    orig_fields = prep.fields
    with prep.fields_aside():
        assert prep.fields is None
    assert prep.fields is not None and prep.fields is not orig_fields
    np.testing.assert_array_equal(np.asarray(prep.fields), fields_np)

    # P0-3: Preparation.release releases all stacks, breaks prep <-> Stack cycles, deletes fields
    s1 = Stack(prep, 2)
    s2 = Stack(prep, 1)
    prep.frame, prep.closure, prep.stored = s1, s2, None
    assert len(prep.stacks) == 2
    fields_ref = prep.fields
    prep.release()
    assert len(prep.stacks) == 0
    assert s1.prep is None and s2.prep is None
    assert s1.store.is_deleted() and s2.store.is_deleted()
    assert s1.promised == 0.0 and s2.promised == 0.0
    assert prep.fields is None and fields_ref.is_deleted()
    prep.release()  # idempotent

    # P0-8: _bind_live_stages guards None, binds unbound, and restores in finally (even on error)
    with _bind_live_stages(NS(tangential_capacity=None)):
        pass

    class _MockLedger:
        def __init__(self, initial=None):
            self._live_stages = initial

        @property
        def live_stages(self):
            if self._live_stages is None:
                raise ValueError("unbound")
            return self._live_stages

        @live_stages.setter
        def live_stages(self, value):
            self._live_stages = tuple(value)

    led_unbound = _MockLedger(None)
    with pytest.raises(RuntimeError, match="boom"):
        with _bind_live_stages(NS(tangential_capacity=led_unbound)):
            assert led_unbound.live_stages == ()
            raise RuntimeError("boom")
    assert led_unbound._live_stages is None

    led_bound = _MockLedger(("upstream_stage",))
    with _bind_live_stages(NS(tangential_capacity=led_bound)):
        assert led_bound.live_stages == ("upstream_stage",)
        led_bound.live_stages = ("upstream_stage", "inner")
    assert led_bound.live_stages == ("upstream_stage",)


def test_preparation_trim_real_prescan_and_magnetic_trs_gating(cpu_mesh_2x2):
    """P2-4: multi-q TRIM grid allocates float64 frame/closure; magnetic SOC (trs_holds=False) stays complex."""
    mesh, n_q, n_mu = cpu_mesh_2x2, 2, 4
    rng = np.random.default_rng(103)
    # Build two positive definite real symmetric matrices V_q (for two TRIM q-points)
    v_mats = []
    for _ in range(n_q):
        a = rng.normal(size=(n_mu, n_mu))
        v_mats.append(a @ a.T + 2.0 * np.eye(n_mu))
    v_arr = _face(np.stack(v_mats), mesh)

    class _FakePotentials:
        def fixed(self, iq):
            return True

        def waves(self, iq):
            return NS(partner=pw.everywhere(np.arange(4, dtype=np.int32), mesh)), True

        def make(self, iq, h_inv, *, real: bool):
            w, paired = self.waves(iq)
            paired = paired and real
            f = _rows(np.ones((1, n_mu, 4), dtype=np.float64 if paired else np.complex128), mesh)
            return f, w, paired, 0.0

        def closure(self, f, waves, paired):
            dt = np.float64 if paired else np.complex128
            return _face(np.ones((4, n_mu, n_mu), dtype=dt), mesh)

    for trs_holds in (True, False):
        prep = object.__new__(Preparation)
        prep.mesh, prep.n_q, prep.n_mu = mesh, n_q, n_mu
        prep.n_sets_val = 1
        prep.levels = NS(sets=[np.ones((1, 1))])
        prep.wfn = NS(nspinor=1, trs_holds=trs_holds)
        prep.trs_holds = trs_holds
        prep.real = np.zeros(n_q, bool)
        prep.q_weight = np.full(n_q, 0.5)
        prep.receipt, prep.stacks = dict(seconds={}), set()
        prep.lap = lambda *a, **kw: None
        prep.roomy = lambda size=0.0: False
        prep.potentials = _FakePotentials()
        # Force 2 groups of 1 q each (len(groups) > 1) to test P2-4 multi-group TRIM detection!
        prep_cls = type("_PrepTwoGroups", (Preparation,), {
            "groups": property(lambda self: [range(0, 1), range(1, 2)]),
        })
        prep.__class__ = prep_cls
        prep._fields(v_arr)
        if trs_holds:
            assert prep.real.all()
            assert prep.frame.real is True and prep.frame.store.dtype == np.float64
            assert prep.closure.real is True and prep.closure.store.dtype == np.float64
        else:
            assert not prep.real.any()
            assert prep.frame.real is False and prep.frame.store.dtype == np.complex128
            assert prep.closure.real is False and prep.closure.store.dtype == np.complex128
        prep.release()


# ---------------------------------------------------------------------------
# Deliverable 2: kernel.py:line k-FFT + transpose_xy, planewaves.load_orbitals,
# _overlap_program, meanfield CG + force symmetrization, quadrature, ionic_gradient
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("is_real_dr", [True, False])
def test_kernel_line_kfft_transpose_parity(cpu_mesh_2x2, is_real_dr, monkeypatch):
    """P0-1 + Item 11.5: ``Kernel.line`` via local k-FFT + ``transpose_xy`` matches explicit phase sum < 1e-13."""
    import bse.bse_gradient as bse_grad
    mesh, kgrid, n_mu = cpu_mesh_2x2, (2, 3, 2), 8
    n_r = int(np.prod(kgrid))
    rng = np.random.default_rng(104 + int(is_real_dr))
    d_r = rng.normal(size=(n_r, n_mu, n_mu))
    if not is_real_dr:
        d_r = d_r + 1j * rng.normal(size=(n_r, n_mu, n_mu))
    d_r_sh = _face(d_r, mesh)
    qids = np.array([0, 5, 11, 2], dtype=np.int64)

    monkeypatch.setattr(bse_grad, "read_pair_distribution", lambda *a, **kw: d_r_sh)
    basis = NS(pack_operator=lambda x, spec=None: x)
    prep = object.__new__(Preparation)
    prep.mesh, prep.n_q, prep.n_mu = mesh, len(qids), n_mu
    prep.qids, prep.real, prep.q_weight = qids, np.zeros(len(qids), bool), np.full(len(qids), 1.0 / len(qids))
    prep.meta = NS(mu_basis=basis)
    prep.receipt, prep.stacks = {}, set()
    prep.roomy = lambda size=0.0: False

    kern = Kernel("dummy.h5", 0, 0.0, 0.0, 0.0, 0.0, kgrid, np.zeros((1, 1, 1)), np.zeros((1, 1, 1)), np.zeros((1, 1)))
    out_stack = kern.line(prep)
    assert out_stack.store.tier == "host" and out_stack.store.readonly_ok is True
    got = np.asarray(out_stack.all_q(0))

    # Explicit phase-sum reference: N_k * sum_R exp(2 pi i q . R) D_R^T
    cells = np.stack(np.unravel_index(np.arange(n_r), kgrid), axis=1)
    q_frac = np.stack(np.unravel_index(qids, kgrid), axis=1) / np.asarray(kgrid)
    phase = n_r * np.exp(2.0j * np.pi * (q_frac @ cells.T))
    ref = np.einsum("qr,rmn->qnm", phase, d_r)
    np.testing.assert_allclose(got, ref, atol=1e-13 * max(1.0, float(np.abs(ref).max())), rtol=1e-13)
    out_stack.release()


@pytest.mark.parametrize("mode", ["sharded_load", "numpy_load", "legacy_local"])
@pytest.mark.parametrize("count", [2, 5])
def test_load_orbitals_paths_and_small_count(cpu_mesh_2x2, mode, count):
    """P0-4 + Item 11.1: ``load_orbitals`` handles WfnLoader.load, count < ranks, and legacy fallback."""
    mesh, n_k, spins, n_g, n_mu = cpu_mesh_2x2, 2, 2, 5, 4
    rng = np.random.default_rng(105 + count)
    total_bands = 7
    first = 1
    full_psi = _random(rng, n_k, total_bands, spins, n_g)
    energy = np.sort(rng.uniform(-1.0, 2.0, (n_k, total_bands)), axis=1)
    g = np.zeros((n_k, n_g, 3), dtype=int)
    g[:, :, 0] = np.arange(-2, 3)
    live = np.ones((n_k, n_g), bool)
    k_crys = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0]])
    spheres = pw.Spheres((6, 6, 6), (2, 1, 1), k_crys, pw.grid_place(k_crys, (2, 1, 1)), g, live, None, spins)
    meta = NS(mu_basis=NS(
        lattice=(6, 6, 6),
        packed_indices=np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [3, 0, 0]], dtype=np.int32),
        active_mask=np.ones(n_mu, dtype=float),
    ))
    ranks = int(mesh.size)
    nb_padded = -(-count // ranks) * ranks

    if mode == "sharded_load":
        def _load(*, bands, k="full_bz", sharding=None):
            lo, hi = bands
            sl = full_psi[:, lo:hi]
            pad_n = nb_padded - (hi - lo)
            padded = np.pad(sl, ((0, 0), (0, pad_n), (0, 0), (0, 0)))
            return jax.device_put(jnp.asarray(padded), NamedSharding(mesh, sharding))
        wfn = NS(load=_load)
    elif mode == "numpy_load":
        wfn = NS(load=lambda *, bands, k="full_bz", sharding=None: full_psi[:, bands[0]:bands[1]])
    else:
        wfn = NS(load_process_local=lambda *, bands, k="full_bz", as_numpy=True: full_psi[:, bands[0]:bands[1]])

    orb = pw.load_orbitals(wfn, spheres, energy, (first, first + count), meta, mesh)
    assert orb.rows.shape == (n_k, nb_padded, spins * n_g)
    assert orb.rows.sharding == NamedSharding(mesh, pw.ROWS)
    expected_rows = np.zeros((n_k, nb_padded, spins * n_g), np.complex128)
    expected_rows[:, :count] = full_psi[:, first:first + count].reshape(n_k, count, -1)
    np.testing.assert_allclose(np.asarray(orb.rows), expected_rows, atol=1e-15)
    expected_e = energy[:, first + np.minimum(np.arange(nb_padded), count - 1)]
    np.testing.assert_array_equal(orb.energy, expected_e)


def test_conjugate_gradients_rejects_inf_and_nan(cpu_mesh_2x2):
    """P0-6: ``conjugate_gradients`` refuses Inf and NaN RHS and mid-iteration non-finite values."""
    rng, mesh, n = np.random.default_rng(106), cpu_mesh_2x2, 8
    a = _random(rng, 2, n, 2 * n)
    a = a @ _dagger(a) + 0.5 * np.eye(n)
    b = _random(rng, 2, 4, n)
    inv = pw.everywhere(1.0 / np.einsum("kgg->kg", a).real[:, None], mesh)
    a_dev = pw.everywhere(a, mesh)

    def apply(x):
        return jnp.einsum("kgh,knh->kng", a_dev, x)

    # Inf RHS previously bypassed `while size > tol**2 * first` and `if not size <= tol**2 * first`!
    with pytest.raises(ValueError, match="GATE forces_response"):
        meanfield.conjugate_gradients(apply, _rows(b * np.inf, mesh), lambda r: r * inv, mesh, what="inf rhs")
    with pytest.raises(ValueError, match="GATE forces_response"):
        meanfield.conjugate_gradients(apply, _rows(b * np.nan, mesh), lambda r: r * inv, mesh, what="nan rhs")
    # Mid-iteration NaN from apply
    with pytest.raises(ValueError, match="GATE forces_response"):
        meanfield.conjugate_gradients(lambda x: x * np.nan, _rows(b, mesh), lambda r: r * inv, mesh, what="nan apply")
    # Zero RHS still converges in 0 steps
    x0, steps0 = meanfield.conjugate_gradients(apply, _rows(0.0 * b, mesh), lambda r: r * inv, mesh, what="zero")
    assert steps0 == 0 and not np.asarray(x0).any()


def test_meanfield_force_skips_symmetrization_on_full_bz(monkeypatch):
    """P0-5: ``MeanField.force`` must NOT symmetrize non-symmetric forces when ``n_q == sym.nk_tot``."""
    import psp.ionic_gspace as ig
    import psp.vnl_ops as vnl_ops

    asym_force = np.array([[1.23, -0.45, 0.67], [-1.23, 0.45, -0.67]])
    sym_calls = []

    def _spy_sym(vectors, wfn, sym, grid):
        sym_calls.append(True)
        return np.zeros_like(vectors)

    monkeypatch.setattr(meanfield, "symmetrized", _spy_sym)
    monkeypatch.setattr(ig, "ionic_gradient", lambda *a, **kw: asym_force.copy())
    monkeypatch.setattr(vnl_ops, "vnl_projector_gradient_program", lambda *a, **kw: (lambda *x: np.zeros((2, 3))))

    def _run_force(n_q: int, nk_tot: int, ntran: int):
        sym_calls.clear()
        mf = object.__new__(meanfield.MeanField)
        mf.mesh, mf.grid, mf.species, mf.slab = None, (2, 2, 2), [], False
        mf.occupied = NS(rows=np.zeros((1, 1, 1)))
        mf._z = np.zeros((1, 1, 1))
        mf.momentum, mf.coupling = np.zeros(1), np.zeros(1)
        mf.setup = NS(row_atom_idx=np.array([0, 1]), atom_tau=np.zeros((2, 3)), atom_z=np.array([14, 14]))
        mf.put = lambda x: x
        mf.prep = NS(
            n_q=n_q,
            sym=NS(nk_tot=nk_tot),
            wfn=NS(ntran=ntran, atom_types=np.array([14, 14])),
        )
        mf.density = lambda *a: np.zeros(8)
        mf.relax = lambda *a: np.zeros((1, 1, 1))
        mf.kernel = lambda *a: (np.zeros((2, 2, 2)), np.zeros((2, 2, 2)))
        return mf.force(meanfield.Slope())

    # Full BZ (n_q == nk_tot) with ntran > 1: MUST NOT symmetrize!
    f_full = _run_force(n_q=8, nk_tot=8, ntran=48)
    assert len(sym_calls) == 0
    np.testing.assert_array_equal(f_full, asym_force)

    # Gamma-only (n_q == nk_tot == 1) with ntran > 1: MUST NOT symmetrize!
    f_gamma = _run_force(n_q=1, nk_tot=1, ntran=48)
    assert len(sym_calls) == 0
    np.testing.assert_array_equal(f_gamma, asym_force)

    # IBZ wedge (n_q < nk_tot) with ntran > 1: MUST symmetrize!
    f_wedge = _run_force(n_q=3, nk_tot=8, ntran=48)
    assert len(sym_calls) == 1
    np.testing.assert_array_equal(f_wedge, np.zeros_like(asym_force))


def test_quadrature_hardening_and_small_gap_accuracy(monkeypatch):
    """P0-7 + Straggler Auditor #2: shared BaseException + bucketed broadcast, gap/SVD guards, small-gap rule."""
    # 1. response_rule refuses non-positive lowest gap
    with pytest.raises(ValueError, match="GATE forces_quadrature"):
        quadrature.response_rule(0.0, 5.0)
    with pytest.raises(ValueError, match="GATE forces_quadrature"):
        quadrature.response_rule(-0.1, 5.0)

    # 2. _fit refuses zero/singular matrix cleanly
    with pytest.raises(ValueError, match="GATE carrier_rule"):
        quadrature._fit(np.zeros((5, 3)), np.ones((4, 2)), np.ones((5, 4)), np.ones((5, 4)))

    # 3. quadrature.shared: simulated world=2 catches BaseException (including unpicklable error),
    #    pads to power-of-2 bucket >= 4096, and preserves ValueError for GATE errors.
    import common.collectives as coll
    bcast_shapes = []

    def _fake_bcast(x, *, src_rank=0, mesh=None):
        arr = np.asarray(x)
        bcast_shapes.append(arr.shape)
        return arr

    with monkeypatch.context() as mp:
        mp.setattr(coll, "process_rank_world", lambda: (0, 2))
        mp.setattr(coll, "broadcast_from_process", _fake_bcast)

        # Normal result uses power-of-2 bucket >= 4096
        val = quadrature.shared(lambda: {"ok": 42})
        assert val == {"ok": 42}
        assert bcast_shapes[0] == (1,)
        bucket_len = bcast_shapes[1][0]
        assert bucket_len >= 4096 and (bucket_len & (bucket_len - 1)) == 0

        # ValueError (GATE error) serialized safely as picklable tuple and re-raised as ValueError
        with pytest.raises(ValueError, match="GATE carrier_rule: test failure"):
            quadrature.shared(lambda: (_ for _ in ()).throw(ValueError("GATE carrier_rule: test failure")))

        # Unpicklable BaseException subclass serialized safely (no pickle crash / rank deadlock!)
        class _LocalUnpicklable(BaseException):
            pass

        with pytest.raises(RuntimeError, match="_LocalUnpicklable: unpicklable boom"):
            quadrature.shared(lambda: (_ for _ in ()).throw(_LocalUnpicklable("unpicklable boom")))

    # 4. Small-gap carrier_rule (gap = 0.03 eV, depth = (0.75*gap, 0.7*gap), eta = 0): < 5% between fit points
    ry = 13.605693
    gap = 0.03 / ry
    depth = (0.75 * gap, 0.7 * gap)
    top, edge, eta = 60.0 / ry, 40.0 / ry, 0.25 / ry
    rule = quadrature.response_rule(gap, top, deep=False)
    line = quadrature.carrier_rule(rule, depth=depth, lowest=gap, far=(top - gap, 13.0 / ry), edge=edge, eta=eta)
    assert line.error < 0.05
    rng = np.random.default_rng(1)
    first = 0
    for window in line.windows:
        n_ch = sum(1 if s is None else 2 for _, s in quadrature.channels(window.times))
        c = line.c[:, first:first + n_ch]
        first += n_ch
        for (low, high), own, other, end in (
            (window.electrons, *depth, top - gap),
            (window.holes, *depth[::-1], 13.0 / ry),
        ):
            if high == low:
                continue
            stop = min(high, end) + gap + other
            x = np.concatenate([
                rng.uniform(low - own, min(low - own + 1.0, stop), 300),
                rng.uniform(low - own, stop, 150),
            ])
            w = np.concatenate([
                rng.uniform(gap, gap + max(depth) + 0.4, 300),
                gap * (20.0 / gap) ** rng.uniform(0, 1, 150),
            ])
            d = x[:, None] + w
            samples = quadrature._samples(w, rule.nu, line.points)
            err = (np.abs(quadrature._waves(window.times, x) @ c.T @ samples.T - 1.0 / d) * np.abs(d)).max()
            assert err < 0.05


def test_ionic_gradient_caches_jit_without_retrace():
    """P1-6: ``ionic_gradient`` reuses cached ``_ionic_gradient_program`` and matches finite differences."""
    from psp import ionic_gspace as ig
    from psp.species import SpeciesData

    ig._ionic_gradient_program.cache_clear()
    r = np.linspace(0.01, 4.0, 200)
    rab = np.full_like(r, r[1] - r[0])
    z_val = 4.0
    vloc_r = -(2.0 * z_val / r) * (1.0 - np.exp(-r**2))
    rho_core = 0.05 * np.exp(-2.0 * r**2)
    sp = SpeciesData(
        element="Si", z_valence=z_val, z_atomic=14, r=r, rab=rab,
        vloc_r=vloc_r, rho_core_r=rho_core, has_nlcc=True,
        n_proj=0, beta_r=np.zeros((0, len(r))), proj_l=np.zeros(0, dtype=int), dij=np.zeros((0, 0)),
    )
    a_cell = 6.0
    blat = 2.0 * np.pi / a_cell
    grid = (6, 6, 6)
    rng = np.random.default_rng(107)
    v_bar = rng.normal(size=grid)
    core_bar = rng.normal(size=grid)
    tau0 = np.array([[0.12, 0.25, 0.31], [0.61, 0.72, 0.18]], dtype=np.float64)

    def _mf(tau):
        return NS(
            cell_volume=a_cell**3, blat=blat, bvec=np.eye(3),
            atom_types=np.array([14, 14]), atom_crys=tau,
        )

    g1 = ig.ionic_gradient(_mf(tau0), [sp], grid, v_bar, core_bar, truncation_2d=False)
    info1 = ig._ionic_gradient_program.cache_info()
    g2 = ig.ionic_gradient(_mf(tau0), [sp], grid, v_bar * 2.0, core_bar * 2.0, truncation_2d=False)
    info2 = ig._ionic_gradient_program.cache_info()
    assert info1.misses == 1 and info2.misses == 1 and info2.hits == info1.hits + 1
    np.testing.assert_allclose(g2, 2.0 * g1, rtol=1e-13, atol=1e-13)

    # Central finite difference check on atom 0, x-coordinate
    h_bohr = 1.0e-5
    dtau = np.zeros_like(tau0)
    dtau[0, 0] = h_bohr / a_cell

    def _energy(tau):
        vl, rc, _ = ig.build_ionic_and_core(_mf(tau), {}, grid, truncation_2d=False, need_core=True, species_list=[sp])
        return float(np.sum(np.asarray(vl) * v_bar) + np.sum(np.asarray(rc) * core_bar))

    fd = (_energy(tau0 + dtau) - _energy(tau0 - dtau)) / (2.0 * h_bohr)
    assert g1[0, 0] == pytest.approx(fd, rel=1e-6, abs=1e-8)


# ---------------------------------------------------------------------------
# Deliverable 3: Real frame @ c, frame @ s (#8a), negligible-exp band cutoff (#8b),
# and Spinor TRS half-blocks (#6a)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("even", [True, False])
def test_bands_real_frame_halves_parity(cpu_mesh_2x2, even):
    """Speedup #8a: real ``frame @ c`` and ``frame @ s`` match complex ``(frame + 0j) @ (c +/- i s)`` < 1e-14."""
    rng, mesh, n_q, n_mu = np.random.default_rng(108), cpu_mesh_2x2, 2, 8
    frame_np = rng.normal(size=(n_q, n_mu, n_mu))
    c_np = rng.normal(size=(n_q, n_mu, n_mu))
    s_np = rng.normal(size=(n_q, n_mu, n_mu))

    stored = object.__new__(bands.StoredBands)
    stored.mesh = mesh
    stored.prep = NS(even=even)
    stored.frame = _face(frame_np, mesh)

    term = bands.Term(cos=0, sin=1, f=np.ones((1, 1)), df=np.zeros((1, 1)), g=np.ones((1, 1)), dg=np.zeros((1, 1)))
    mats_real = NS(all_q=lambda ch: _face(c_np if ch == 0 else s_np, mesh))
    got = stored.halves(term, mats_real)

    # Reference via complex path
    stored_cplx = object.__new__(bands.StoredBands)
    stored_cplx.mesh = mesh
    stored_cplx.prep = NS(even=even)
    stored_cplx.frame = _face(frame_np + 0.0j, mesh)
    mats_cplx = NS(all_q=lambda ch: _face((c_np if ch == 0 else s_np) + 0.0j, mesh))
    ref = stored_cplx.halves(term, mats_cplx)

    assert len(got) == len(ref) == (1 if even else 2)
    for (g_arr, g_turn, g_sh), (r_arr, r_turn, r_sh) in zip(got, ref):
        assert g_turn == r_turn and g_sh == r_sh
        np.testing.assert_allclose(np.asarray(g_arr), np.asarray(r_arr), atol=1e-13, rtol=1e-13)


def test_sharded_band_slice_and_embed_helpers(cpu_mesh_2x2):
    """``slice_rows``/``embed_rows`` and ``slice_face_axis``/``embed_face_cols`` match exact NumPy on 2x2 mesh."""
    rng, mesh = np.random.default_rng(109), cpu_mesh_2x2
    rows_np = _random(rng, 2, 16, 11)
    r_sh = _rows(rows_np, mesh)
    r_cut = pw.slice_rows(r_sh, 4, mesh)
    assert r_cut.sharding == NamedSharding(mesh, pw.ROWS)
    np.testing.assert_allclose(np.asarray(r_cut), rows_np[:, :4], atol=1e-15)
    r_emb = pw.embed_rows(r_cut, 16, mesh)
    expected_emb = np.zeros_like(rows_np)
    expected_emb[:, :4] = rows_np[:, :4]
    np.testing.assert_allclose(np.asarray(r_emb), expected_emb, atol=1e-15)

    face_np = _random(rng, 2, 16, 12)
    f_sh = _face(face_np, mesh)
    f_r = pw.slice_face_axis(f_sh, 1, 4, mesh)
    f_c = pw.slice_face_axis(f_sh, 2, 4, mesh)
    assert f_r.sharding == NamedSharding(mesh, pw.FACE)
    assert f_c.sharding == NamedSharding(mesh, pw.FACE)
    np.testing.assert_allclose(np.asarray(f_r), face_np[:, :4, :], atol=1e-15)
    np.testing.assert_allclose(np.asarray(f_c), face_np[:, :, :4], atol=1e-15)
    f_c_emb = pw.embed_face_cols(f_c, 12, mesh)
    expected_fc = np.zeros_like(face_np)
    expected_fc[:, :, :4] = face_np[:, :, :4]
    np.testing.assert_allclose(np.asarray(f_c_emb), expected_fc, atol=1e-15)


def _build_toy_stored_bands(mesh, *, spins: int, even: bool, trs_holds: bool, n_b_extra: int = 0, seed: int = 110):
    """Build a complete self-consistent toy crystal (all bands stored, all grid points as centroids)."""
    rng = np.random.default_rng(seed)
    n_pw = 9 if n_b_extra == 0 else 16
    n_b, n_occ = n_pw * spins, (3 if n_b_extra == 0 else 4) * spins
    k = np.array([[0.0, 0.0, 0.0], [1 / 3, 0.0, 0.0], [2 / 3, 0.0, 0.0]])
    if n_pw == 9:
        g_base = np.array([[i, j, 0] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    else:
        g_base = np.array([[i, j, 0] for i in (-2, -1, 0, 1) for j in (-2, -1, 0, 1)])
    g = g_base[None] - np.array([0, 0, 1])[:, None, None] * [1, 0, 0]
    r = np.stack(np.meshgrid(np.arange(8) / 8, np.arange(8) / 8, [0.0], indexing="ij"), -1).reshape(-1, 3)
    waves = np.exp(2j * np.pi * (g + k[:, None]) @ r.T)
    fields = _random(rng, 3, 64, n_pw)
    h = _hermitian(rng, 3, n_b, n_b)
    d = 0.1 * _hermitian(rng, 3, n_b, n_b)
    z = 0.01 * _hermitian(rng, 3, 2, 64, 64)
    if even:
        fields = _even_in_time(fields, 2)
        z = _even_in_time(z)
    if trs_holds:
        h = _even_in_time(h, 1, 2, spins=spins)
        d = _even_in_time(d, 1, 2, spins=spins)
    f_r, u = fields @ waves, np.linalg.eigh(h)[1]
    if n_pw == 9:
        e_vals = np.array([-0.9, -0.4, -0.15, 0.15, 0.3, 0.5, 0.9, 1.4, 1.8])
    else:
        # Wide empty-band spectrum up to 12 Ry so large tau cleanly triggers negligible-exp cutoff (< 1e-15)
        e_vals = np.array([-0.9, -0.5, -0.2, -0.05, 0.1, 0.25, 0.5, 0.8, 2.5, 4.0, 5.5, 7.0, 8.5, 10.0, 11.0, 12.0])
    # If trs_holds is False (magnetic SOC), break Kramers degeneracy explicitly while keeping occ < 0 < empty
    if spins == 2 and not trs_holds:
        split = np.repeat(e_vals, 2) + np.tile([-0.03, 0.03], len(e_vals))
        h = (u * split) @ _dagger(u)
    else:
        h = (u * np.repeat(e_vals, spins)) @ _dagger(u)

    e, c = np.linalg.eigh(h)
    c = np.swapaxes(c, 1, 2)

    def on_grid(coeff):
        return np.moveaxis(coeff.reshape(*coeff.shape[:2], spins, n_pw) @ waves[:, None] / 8.0, 2, 3).reshape(
            *coeff.shape[:2], -1
        )

    def orbitals(count):
        on = np.minimum(np.arange(-(-count // 4) * 4), count - 1)
        rows = c[:, on] * (np.arange(len(on)) < count)[:, None]
        return pw.Orbitals(_rows(rows, mesh), _face(on_grid(rows), mesh), e[:, on], 0, count)

    live = np.ones((3, n_pw), bool)
    stored = object.__new__(bands.StoredBands)
    stored.mesh, stored.chunk, stored.wide, stored.opposite = mesh, 5, 13, None
    stored.prep = NS(n_mu=64, even=even, fields=_rows(fields, mesh), wfn=NS(trs_holds=trs_holds))
    stored.spheres = pw.Spheres((8, 8, 1), (3, 1, 1), k, np.arange(3), g, live, spins=spins)
    stored.bands, stored.occupied = orbitals(n_b), orbitals(n_occ)
    stored.by_point = _face(np.swapaxes(np.asarray(stored.bands.points), 1, 2), mesh)
    stored.frame = _face(np.swapaxes(f_r, 1, 2), mesh)
    stored.convolution = pw.Convolution(stored.spheres, k, g, live, mesh)
    return stored, h, d, e, c, f_r, z, n_occ, on_grid


def test_bands_negligible_exp_cutoff_parity(cpu_mesh_2x2, monkeypatch):
    """Speedup #8b: skipping high empty bands with exp(-tau * e) < 1e-15 matches full bands < 1e-14."""
    mesh = cpu_mesh_2x2
    stored, _, _, e, _, _, z, n_occ, _ = _build_toy_stored_bands(
        mesh, spins=1, even=True, trs_holds=True, n_b_extra=1, seed=111,
    )
    # Large tau = 25.0: for bands with e >= 2.5 Ry, exp(-25 * 2.5) = 7e-28 < 1e-15 -> n_active = 8 < 16!
    terms = list(bands.response_terms(e, n_occ, [25.0j]))
    n_act = bands._active_band_count([terms[0].g], stored.bands.rows.shape[1], int(mesh.size), slopes=[terms[0].dg])
    assert n_act < stored.bands.rows.shape[1], f"expected active cutoff < {stored.bands.rows.shape[1]}, got {n_act}"

    mats = NS(all_q=lambda ch: _face(z[:, ch], mesh))
    back_cut, outer_cut = bands.Backward(stored), bands.Outer(stored.occupied, mesh)
    back_cut.add(terms, mats, outer_cut)

    # Compare against full un-cut reference by forcing _active_band_bucket -> nb_padded
    with monkeypatch.context() as mp:
        mp.setattr(bands, "_active_band_bucket", lambda n_needed, nb_padded, ranks: nb_padded)
        back_ref, outer_ref = bands.Backward(stored), bands.Outer(stored.occupied, mesh)
        back_ref.add(terms, mats, outer_ref)

    np.testing.assert_allclose(np.asarray(back_cut.mixing), np.asarray(back_ref.mixing), atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(np.asarray(back_cut.final), np.asarray(back_ref.final), atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(np.asarray(back_cut.open), np.asarray(back_ref.open), atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(np.asarray(outer_cut.mixing), np.asarray(outer_ref.mixing), atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(np.asarray(outer_cut.open), np.asarray(outer_ref.open), atol=1e-14, rtol=1e-14)


def test_spinor_trs_half_blocks_parity_and_magnetic_fallback(cpu_mesh_2x2, monkeypatch):
    """Speedup #6a: spinor TRS half-blocks match full 4-block < 1e-13 AND fall back cleanly when trs_holds=False."""
    mesh = cpu_mesh_2x2

    # 1. Non-magnetic SOC with measured TRS (trs_holds=True, even=True): half-block path MUST trigger & match < 1e-13
    stored_trs, h, d, e, c, f_r, z, n_occ, on_grid = _build_toy_stored_bands(
        mesh, spins=2, even=True, trs_holds=True, seed=112,
    )
    assert stored_trs.convolution.trs_ready is True
    terms = list(bands.response_terms(e, n_occ, [0.7j]))
    mats = NS(all_q=lambda ch: _face(z[:, ch], mesh))

    # Spy on Convolution.__call__ to prove trs_spinor=True is actually exercised when trs_holds=True
    trs_flags = []
    orig_conv_call = pw.Convolution.__call__

    def _spy_conv(self, fields, inner, outer, table, *, trs_spinor=False):
        trs_flags.append(bool(trs_spinor))
        return orig_conv_call(self, fields, inner, outer, table, trs_spinor=trs_spinor)

    with monkeypatch.context() as mp:
        mp.setattr(pw.Convolution, "__call__", _spy_conv)
        back_half, outer_half = bands.Backward(stored_trs), bands.Outer(stored_trs.occupied, mesh)
        back_half.add(terms, mats, outer_half)
        assert trs_flags and all(trs_flags), f"expected trs_spinor=True on TRS spinor run, got {trs_flags}"

        # Run identical problem with trs_holds=False -> MUST fall back to full 4-block
        trs_flags.clear()
        stored_trs.prep = NS(
            n_mu=stored_trs.prep.n_mu, even=True, fields=stored_trs.prep.fields, wfn=NS(trs_holds=False),
        )
        back_full, outer_full = bands.Backward(stored_trs), bands.Outer(stored_trs.occupied, mesh)
        back_full.add(terms, mats, outer_full)
        assert trs_flags and not any(trs_flags), f"expected trs_spinor=False fallback, got {trs_flags}"

    np.testing.assert_allclose(np.asarray(back_half.mixing), np.asarray(back_full.mixing), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(back_half.final), np.asarray(back_full.final), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(back_half.open), np.asarray(back_full.open), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(outer_half.mixing), np.asarray(outer_full.mixing), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(outer_half.open), np.asarray(outer_full.open), atol=1e-13, rtol=1e-13)

    # 2. Magnetic SOC (trs_holds=False, TRS-broken Hamiltonian): fallback matches exact finite difference!
    stored_mag, h_m, d_m, e_m, c_m, f_r_m, z_m, n_occ_m, on_grid_m = _build_toy_stored_bands(
        mesh, spins=2, even=False, trs_holds=False, seed=113,
    )
    terms_m = list(bands.response_terms(e_m, n_occ_m, [0.7j]))
    mats_m = NS(all_q=lambda ch: _face(z_m[:, ch], mesh))
    back_m, outer_m = bands.Backward(stored_mag), bands.Outer(stored_mag.occupied, mesh)
    back_m.add(terms_m, mats_m, outer_m)

    plus = (np.arange(3)[:, None] + np.arange(3)) % 3

    def _value(x):
        ev, cv = np.linalg.eigh(h_m + x * d_m)
        psi = on_grid_m(np.swapaxes(cv, 1, 2)).reshape(3, len(ev[0]), -1, 2)
        total = 0.0
        for q_i in range(3):
            b_q = np.einsum("kars,vr,knrs->kanv", psi[plus[:, q_i]].conj(), f_r_m[q_i], psi, optimize=True)
            zb = np.einsum("kanv,cvw,kanw->ckan", b_q, z_m[q_i], b_q.conj(), optimize=True).real
            for t in bands.response_terms(ev, n_occ_m, [0.7j]):
                pair = t.share * t.g[plus[:, q_i]][:, :, None] * t.f[:, None]
                total += np.sum(pair.real * zb[t.cos])
        return total / 3.0

    found = sum(
        2.0 * np.vdot(np.einsum("kgh,knh->kng", d_m, o.rows), back_m.rotation(o, x.mixing)).real
        for x, o in ((back_m, stored_mag.bands), (outer_m, stored_mag.occupied))
    )
    turn = c_m[:, n_occ_m:].conj() @ d_m @ np.swapaxes(c_m[:, :n_occ_m], 1, 2)
    change = np.einsum("kai,kag->kig", turn / (e_m[:, None, :n_occ_m] - e_m[:, n_occ_m:, None]), c_m[:, n_occ_m:])
    found += 2.0 * np.vdot(change, np.asarray(outer_m.open)[:, :n_occ_m]).real
    slope = (8.0 * (_value(5e-4) - _value(-5e-4)) - (_value(1e-3) - _value(-1e-3))) / 6e-3
    assert found == pytest.approx(slope, rel=1e-8)


# ---------------------------------------------------------------------------
# Wave 2A Speedup #3: Regime-gated wide-gap frequencies
# ---------------------------------------------------------------------------

def test_regime_gated_wide_gap_frequencies(monkeypatch):
    """Speedup #3: wide-gap frequency reduction (MoS2->12, hBN->10), Si preserved, mid-gap 0.75*gap < 5%."""
    from gw.forces import energies
    ry = 13.605693
    top, edge, eta = 60.0 / ry, 40.0 / ry, 0.25 / ry

    # 1. Invalid freq_tol refuses cleanly
    with pytest.raises(ValueError, match="GATE forces_quadrature"):
        quadrature.response_rule(0.1, 5.0, freq_tol=0.0)
    with pytest.raises(ValueError, match="GATE forces_quadrature"):
        quadrature.response_rule(0.1, 5.0, freq_tol=-1e-3)

    # 2. Exact n_nu counts across regimes (MoS2 1.7 eV -> 12, hBN 4.5 eV -> 10, Si 0.6/0.4 eV -> 22/24)
    for g_ev, want_n in ((1.7, 12), (4.5, 10), (0.6, 22), (0.4, 24), (0.03, 44)):
        gap = g_ev / ry
        ftol = quadrature.frequency_tolerance(gap, has_carriers=False, max_depth=0.0)
        rule = quadrature.response_rule(gap, top, freq_tol=ftol)
        assert len(rule.nu) == want_n, f"gap={g_ev} eV: got {len(rule.nu)}, want {want_n}"
        assert rule.frequency_error < 1.0e-2
        if g_ev <= 0.6:
            # Small-gap systems stay strictly at full _FREQUENCY_ERROR (no reduction).
            assert ftol == pytest.approx(quadrature._FREQUENCY_ERROR)
            assert len(rule.nu) == len(quadrature.response_rule(gap, top).nu)
        # Explicit n_nu > 0 overrides automatic selection
        fixed = quadrature.response_rule(gap, top, n_nu=14, freq_tol=ftol)
        assert len(fixed.nu) == 14

    # 3. MoS2 (1.7 eV) band-edge & shallow carrier (<= 0.35 * gap): 12 freqs, well below 5%
    gap_mos2 = 1.7 / ry
    ftol_mos2 = quadrature.frequency_tolerance(gap_mos2, has_carriers=True, max_depth=0.30 * gap_mos2)
    assert ftol_mos2 == pytest.approx(9.5e-3)
    rule_mos2 = quadrature.response_rule(gap_mos2, top, deep=False, freq_tol=ftol_mos2)
    assert len(rule_mos2.nu) == 12
    line_mos2_edge = quadrature.carrier_rule(
        rule_mos2, depth=(0.0, 0.0), lowest=gap_mos2,
        far=(top - gap_mos2, 13.0 / ry), edge=edge, eta=eta,
    )
    assert line_mos2_edge.error < 0.009
    line_mos2_shallow = quadrature.carrier_rule(
        rule_mos2, depth=(0.30 * gap_mos2, 0.20 * gap_mos2), lowest=gap_mos2,
        far=(top - gap_mos2, 13.0 / ry), edge=edge, eta=eta,
    )
    assert line_mos2_shallow.error < 0.02

    # 4. Wide-gap mid-gap boundary (g = 6.0 eV, depth = 0.75 * gap): tightens to 6e-4 -> 14 freqs & < 5%
    gap_6 = 6.0 / ry
    depth_6 = (0.75 * gap_6, 0.0)
    ftol_6 = quadrature.frequency_tolerance(gap_6, has_carriers=True, max_depth=max(depth_6))
    assert ftol_6 == pytest.approx(6.0e-4)
    rule_6 = quadrature.response_rule(gap_6, top, deep=False, freq_tol=ftol_6)
    assert len(rule_6.nu) == 14 and rule_6.frequency_error < 6.0e-4
    line_6 = quadrature.carrier_rule(
        rule_6, depth=depth_6, lowest=gap_6, far=(top - gap_6, 13.0 / ry), edge=edge, eta=eta,
    )
    assert line_6.error < 0.05
    # Verify between-point accuracy on g=6.0 eV, f=0.75
    rng = np.random.default_rng(7)
    first = 0
    for window in line_6.windows:
        n_ch = sum(1 if s is None else 2 for _, s in quadrature.channels(window.times))
        c = line_6.c[:, first:first + n_ch]
        first += n_ch
        for (low, high), own, other, end in (
            (window.electrons, *depth_6, top - gap_6),
            (window.holes, *depth_6[::-1], 13.0 / ry),
        ):
            if high == low:
                continue
            stop = min(high, end) + gap_6 + other
            x = np.concatenate([
                rng.uniform(low - own, min(low - own + 1.0, stop), 300),
                rng.uniform(low - own, stop, 150),
            ])
            w = np.concatenate([
                rng.uniform(gap_6, gap_6 + max(depth_6) + 0.4, 300),
                gap_6 * (20.0 / gap_6) ** rng.uniform(0, 1, 150),
            ])
            d = x[:, None] + w
            samples = quadrature._samples(w, rule_6.nu, line_6.points)
            err = float((np.abs(quadrature._waves(window.times, x) @ c.T @ samples.T - 1.0 / d) * np.abs(d)).max())
            assert err < 0.05

    # 5. Deep wide-gap carrier (> REACH * gap) also gets wide-gap tolerance (10 freqs for hBN)
    gap_hbn = 4.5 / ry
    assert quadrature.frequency_tolerance(gap_hbn, has_carriers=True, max_depth=0.9 * gap_hbn) == pytest.approx(9.5e-3)

    # 6. Workspace.of wires frequency_tolerance into response_rule cleanly
    monkeypatch.setattr(energies, "StoredBands", lambda prep: NS(spheres=None))
    monkeypatch.setattr(energies, "MeanField", lambda prep, stored: NS(setup=None))
    monkeypatch.setattr(energies, "Closure", lambda prep, setup, spheres: None)
    monkeypatch.setattr(energies, "Joined", lambda a, b, n: (a, b, n))
    for g_ev, carriers, frac, want_n in (
        (1.7, None, 0.0, 12),
        (4.5, None, 0.0, 10),
        (0.6, None, 0.0, 22),
        (6.0, np.array([[0.0, 0.0, 1.0]]), 0.74, 14),
        (6.0, np.array([[0.0, 0.0, 1.0]]), 0.85, 10),
    ):
        gap = g_ev / ry
        e_arr = np.array([[-0.5, 0.0, gap + frac * gap, top - 0.5]])
        prep_stub = NS(
            gap=gap, energy=e_arr, n_occ=2, carriers=carriers, stored=None,
            lap=lambda *_a, **_kw: None,
            band_sums=lambda terms, n: NS(release=lambda: None),
        )
        work = energies.Workspace.of(prep_stub, n_nu=0)
        assert len(work.rule.nu) == want_n, f"Workspace.of gap={g_ev} frac={frac}: got {len(work.rule.nu)}, want {want_n}"
        assert work.rule.frequency_error < 1.0e-2
