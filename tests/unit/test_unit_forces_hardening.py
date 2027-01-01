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

import contextlib
from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding

jax.config.update("jax_enable_x64", True)

from tests.conftest import host_ffi_available as _host_ffi_available  # noqa: E402
from common import host_spill as hs  # noqa: E402
from common.q_store import HostQStore, allocate_q_store  # noqa: E402
from common.units import RYD_TO_EV  # noqa: E402
from gw.forces import bands, meanfield, planewaves as pw, quadrature  # noqa: E402
from gw.forces.kernel import Kernel  # noqa: E402
from gw.forces.preparation import Joined, Preparation, Stack, _bind_live_stages  # noqa: E402
from tests._closure_tools import assert_same, atom_slopes, table_slopes  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _cpu_xla_reference_when_host_ffi_absent():
    if jax.default_backend() == "cpu" and not _host_ffi_available():
        from ffi.fft import xla_reference
        with xla_reference():
            yield
    else:
        yield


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

def test_qhostspill_readonly_ok_zero_copy(cpu_mesh_2x2):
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

    st = allocate_q_store((2, 8, 8), np.float64, sh, tier="host", readonly_ok=True)
    assert isinstance(st, HostQStore) and st.readonly_ok is True
    st.release()


@pytest.mark.parametrize("real_mask", [[False, False, False], [True, True, True], [True, False, False]])
def test_stack_on_the_host_adds_and_mixes_like_one_on_the_devices(cpu_mesh_2x2, real_mask, monkeypatch):
    """Host-tier ``Stack.add`` & ``Stack.mixed`` match device-tier < 1e-14; a mixture is made where its rows are, and every
    row that is added to crosses once, whatever the number of additions."""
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
    raw = 0.5 * (raw + np.conj(np.swapaxes(raw, -1, -2)))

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

    w_mix = rng.normal(size=(1, n_rows))
    for rows in (range(0, 1), range(1, 3)):
        got_h = Joined(s_host_a, s_host_b).mixed(w_mix, rows)
        got_d = Joined(s_dev_a, s_dev_b).mixed(w_mix, rows)
        for a_h, a_d in zip(got_h, got_d):
            assert a_h.dtype == a_d.dtype
            np.testing.assert_allclose(np.asarray(a_h), np.asarray(a_d), atol=1e-13, rtol=1e-13)
    assert len(get_dev_calls) == 0, f"expected 0 per-row get_device calls, got {len(get_dev_calls)}"

    # Mixed-tier Joined (host + device) must also agree < 1e-14, and so must several mixtures, made on the devices
    w_mix = rng.normal(size=(2, n_rows))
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
    # First accumulation: the two parts wait, and nothing is written yet
    acc_host.add(w_add, range(0, 1), parts_g0)
    acc_dev.add(w_add, range(0, 1), parts_g0)
    held = acc_host.waiting[0][2]
    assert acc_host.promised == pytest.approx(full_promised) and held.promised == 0.0
    assert held.host_bytes == pytest.approx(full_promised * 2 / (n_rows * n_q))
    # Second accumulation onto same group + write remaining group
    acc_host.add(w_add * 0.5, range(0, 1), parts_g0)
    acc_dev.add(w_add * 0.5, range(0, 1), parts_g0)
    acc_host.add(w_add, range(1, 3), parts_g1)
    acc_dev.add(w_add, range(1, 3), parts_g1)
    assert len(put_dev_calls) == 0 and len(p_host.stacks) == 6
    acc_host.settle()
    assert acc_host.promised == pytest.approx(0.0) and len(p_host.stacks) == 3
    assert len(put_dev_calls) == 2 * n_rows, f"every row of the two groups of q is written once, got {len(put_dev_calls)}"

    for l_idx in range(n_rows):
        np.testing.assert_allclose(np.asarray(acc_host.all_q(l_idx)), np.asarray(acc_dev.all_q(l_idx)), atol=1e-13)

    # Cleanup
    for st in (s_host_a, s_host_b, s_dev_a, s_dev_b, acc_host, acc_dev):
        st.release()


def test_prime_band_counts_stream_without_pad_copy_or_collapse(cpu_mesh_2x2, monkeypatch):
    """Clamped dynamic_slice_in_dim handles prime n cleanly at width few=4 instead of collapsing to 1."""
    import runtime.tiles as tiles
    mesh, rng = cpu_mesh_2x2, np.random.default_rng(29)
    grid = (5, 5, 5)
    g = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], dtype=np.int32)
    n_g = len(g)
    k_crys = np.zeros((1, 3), dtype=np.float64)
    live = np.ones((1, n_g), bool)
    partner = pw.partners(k_crys, g[None], live, grid)
    spheres = pw.Spheres(grid, (1, 1, 1), k_crys, np.array([0]), g[None], live, partner, spins=1)
    conv_ref = pw.Convolution(spheres, k_crys, g[None], live, mesh)
    n_r = int(np.prod(conv_ref.grid))
    fields_d = _rows(rng.normal(size=(1, 4 * 7, n_g)), mesh)         # 7 (prime) local rows per rank
    one_d = pw.everywhere(rng.normal(size=(1, 1, n_g)), mesh)
    theta_d = _rows(rng.normal(size=(1, 4 * 7, n_g)), mesh)
    # Reference (uncapped, single chunk) vs tight cap forcing few=4 across prime n=7 local rows.
    ws_ref = conv_ref.with_state(fields_d, one_d)
    add_ref = conv_ref.added_up(fields_d, theta_d)
    pw._one_state_program.cache_clear()
    with monkeypatch.context() as mp:
        mp.setattr(tiles, "static_cap_bytes", lambda *_a, **_kw: int(16.0 * 6 * n_r * 2))
        ws_tile = conv_ref.with_state(fields_d, one_d)
        add_tile = conv_ref.added_up(fields_d, theta_d)
    pw._one_state_program.cache_clear()
    np.testing.assert_allclose(np.asarray(ws_tile), np.asarray(ws_ref), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.asarray(add_tile), np.asarray(add_ref), rtol=1e-12, atol=1e-12)


def test_rows_in_parts_are_all_rows_once(cpu_mesh_2x2, monkeypatch):
    import runtime.tiles as tiles
    mesh, rng = cpu_mesh_2x2, np.random.default_rng(31)
    a, b = (rng.normal(size=(2, 4 * 7, 5)) for _ in range(2))
    for most, sizes in ((7, [7]), (4, [4, 3]), (2, [2, 2, 2, 1])):
        monkeypatch.setattr(tiles, "static_cap_bytes", lambda *_a, **_kw: int(160.0 * 2 * 5 * most))
        made = list(meanfield._rows_in_parts(mesh, _rows(a, mesh), _rows(b, mesh)))
        assert [int(x.shape[1]) // 4 for x, _ in made] == sizes
        for whole, parts in ((a, [x for x, _ in made]), (b, [y for _, y in made])):
            by_rank = np.concatenate([np.asarray(x).reshape(2, 4, -1, 5) for x in parts], axis=2)
            np.testing.assert_array_equal(by_rank.reshape(whole.shape), whole)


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
    prep.device_budget = 4.0 * orig_fields.nbytes / mesh.size       # they take a quarter of it
    with prep.fields_aside(least=0.3):
        assert prep.fields is orig_fields
    with prep.fields_aside(least=0.2):
        assert prep.fields is None
    assert prep.fields is not None and prep.fields is not orig_fields
    np.testing.assert_array_equal(np.asarray(prep.fields), fields_np)

    # The stored bands wait while the closure needs the room, unless they are the occupied ones, which it works on.
    waves, slopes, real = fields_np[:1, :4], fields_np[1:, :4], fields_np[:1, 4:].real
    those = pw.Orbitals(_rows(waves, mesh), None, np.zeros((1, 4)), 0, 4, split=_rows(real, mesh))
    back = object.__new__(bands.Backward)
    back.open = _rows(slopes, mesh)
    for waits in (True, False):
        back.stored = NS(prep=prep, bands=those, occupied=None if waits else those)
        before = those.rows
        with back.aside():
            pass
        assert back.stored.bands is those and (those.rows is not before) == waits
        for found, want in ((those.rows, waves), (those.split, real), (back.open, slopes)):
            np.testing.assert_array_equal(np.asarray(found), want)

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
    qids = np.array([0, 5, 11, 2], dtype=np.int64)

    monkeypatch.setattr(bse_grad, "read_pair_distribution", lambda *a, **kw: _face(d_r, mesh))
    basis = NS(pack_operator=lambda x, spec=None: x)
    prep = object.__new__(Preparation)
    prep.mesh, prep.n_q, prep.n_mu = mesh, len(qids), n_mu
    prep.qids, prep.real, prep.q_weight = qids, np.zeros(len(qids), bool), np.full(len(qids), 1.0 / len(qids))
    prep.meta = NS(mu_basis=basis)
    prep.receipt, prep.stacks = {}, set()
    prep.roomy = lambda size=0.0: False

    kern = Kernel("dummy.h5", 0, 0.0, 0.0, 0.0, 0.0, kgrid, np.zeros((1, 1, 1)), np.zeros((1, 1)),
                  np.zeros((1, 1, 1, 1)), np.ones(1), 0.0)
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

    # Exception inside loop must deterministically release out_stack (no Stack/host leak)
    from common import collectives as _coll
    with monkeypatch.context() as mp:
        mp.setattr(_coll, "transpose_xy", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")))
        with pytest.raises(RuntimeError, match="boom"):
            kern.line(prep)
    assert len(prep.stacks) == 0


@pytest.mark.parametrize("mode", ["sharded_load", "numpy_load"])
@pytest.mark.parametrize("count", [2, 5])
def test_load_orbitals_paths_and_small_count(cpu_mesh_2x2, mode, count):
    """P0-4 + Item 11.1: ``load_orbitals`` handles WfnLoader.load (sharded & numpy) and count < ranks."""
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

    seen_pad_to = []
    if mode == "sharded_load":
        def _load(*, bands, k="full_bz", sharding=None, pad_to=None):
            seen_pad_to.append(pad_to)
            lo, hi = bands
            sl = full_psi[:, lo:hi]
            target = nb_padded if pad_to is None else int(pad_to)
            pad_n = target - (hi - lo)
            padded = np.pad(sl, ((0, 0), (0, pad_n), (0, 0), (0, 0)))
            return jax.device_put(jnp.asarray(padded), NamedSharding(mesh, sharding))
        wfn = NS(load=_load)
    else:
        def _np_load(*, bands, k="full_bz", sharding=None, pad_to=None):
            seen_pad_to.append(pad_to)
            return full_psi[:, bands[0]:bands[1]]
        wfn = NS(load=_np_load)

    orb = pw.load_orbitals(wfn, spheres, energy, (first, first + count), meta, mesh)
    assert seen_pad_to == [nb_padded]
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


def test_meanfield_force_applies_space_group_symmetrization(tmp_path, monkeypatch):
    """P1-1: ``MeanField.force(..., symmetrize=True)`` symmetrizes ground-state forces whenever
    ``ntran > 1`` (including Gamma), while ``symmetrize=False`` preserves broken-symmetry
    carrier/exciton forces at Gamma even when ``ntran > 1``; ``driver.run_forces`` passes
    ``symmetrize=True`` for RPA and ``symmetrize=False`` for carriers."""
    import psp.ionic_gspace as ig
    import psp.vnl_ops as vnl_ops
    from gw.forces import driver, energies, preparation as forces_prep

    asym_force = np.array([[1.23, -0.45, 0.67], [-1.23, 0.45, -0.67]])
    sym_calls = []

    def _spy_sym(vectors, wfn, sym, grid):
        sym_calls.append(int(wfn.ntran))
        return vectors if int(wfn.ntran) == 1 else np.zeros_like(vectors)

    monkeypatch.setattr(meanfield, "symmetrized", _spy_sym)
    monkeypatch.setattr(ig, "ionic_gradient", lambda *a, **kw: asym_force.copy())
    monkeypatch.setattr(vnl_ops, "vnl_projector_gradient_streamed_program",
                        lambda *a, **kw: (lambda *x: np.zeros((2, 3))))

    def _run_force(n_q: int, nk_tot: int, ntran: int, **kw):
        sym_calls.clear()
        mf = object.__new__(meanfield.MeanField)
        mf.mesh, mf.grid, mf.species, mf.slab = NS(size=1), (2, 2, 2), [], False
        mf.occupied = NS(rows=np.zeros((1, 1, 1)))
        mf.vnl_pack = NS(n_atoms=2)
        mf.g, mf.k_crys, mf.live = np.zeros((1, 1, 3), np.int32), np.zeros((1, 3)), np.ones((1, 1), bool)
        mf.setup = NS(atom_tau=np.zeros((2, 3)), atom_z=np.array([14, 14]))
        mf.put = lambda x: x
        mf.prep = NS(
            n_q=n_q,
            sym=NS(nk_tot=nk_tot),
            wfn=NS(ntran=ntran, atom_types=np.array([14, 14])),
        )
        mf.density = lambda *a: np.zeros(8)
        mf.relax = lambda *a: np.zeros((1, 1, 1))
        mf.kernel = lambda *a: (np.zeros((2, 2, 2)), np.zeros((2, 2, 2)))
        return mf.force(meanfield.Slope(), **kw)

    # Ground-state default (symmetrize=True): symmetrizes for Full BZ, Gamma-only, and IBZ with ntran > 1.
    for n_q, nk_tot in ((8, 8), (1, 1), (3, 8)):
        f_sym = _run_force(n_q=n_q, nk_tot=nk_tot, ntran=48)
        assert sym_calls == [48]
        np.testing.assert_array_equal(f_sym, np.zeros_like(asym_force))

    # P1 (ntran == 1): skips symmetrized() and returns raw forces unchanged.
    f_p1 = _run_force(n_q=1, nk_tot=1, ntran=1)
    assert sym_calls == []
    np.testing.assert_array_equal(f_p1, asym_force)

    # Broken-symmetry carrier/exciton slope at Gamma with ntran > 1: symmetrize=False preserves raw force!
    f_car = _run_force(n_q=1, nk_tot=1, ntran=48, symmetrize=False)
    assert sym_calls == []
    np.testing.assert_array_equal(f_car, asym_force)

    # End-to-end driver.run_forces: RPA uses symmetrize=True, carriers uses symmetrize=False!
    force_calls: list[tuple[str, bool]] = []
    order: list[str] = []

    class _StubPrep:
        def __init__(self, *_a, **_kw):
            self.levels = NS(n_stored=4)
            self.n_mu = 4
            self.energy = np.array([[-0.5, 4.0]])
            self.receipt = {"seconds": {}}

        fields_aside = staticmethod(contextlib.nullcontext)

        def lap(self, *_a, **_kw):
            pass

        def release(self):
            pass

    class _StubField:
        other, nlcc = None, True

        def e_xc(self):
            return -1.0

        def force(self, slope, *, symmetrize: bool = True):
            force_calls.append((slope, bool(symmetrize)))
            order.append(slope)
            return np.zeros_like(asym_force) if symmetrize else asym_force.copy()

    class _StubWork:
        rule = NS(nu=[1.0], tau=[1.0])
        field, closure = _StubField(), NS(aside=contextlib.nullcontext)

        @classmethod
        def of(cls, *_a, **_kw):
            return cls()

        def release(self):
            pass

    wfn_stub = NS(
        ntran=48,
        atom_types=np.array([14, 14]),
        kvecs=lambda k="full_bz": np.zeros((1, 3)),
    )
    sym_stub = NS(nk_tot=1, q_irr_full_idx=np.array([0]))
    meta_stub = NS(b_id_3=4)
    cfg = NS(
        input_dir=str(tmp_path),
        forces=NS(rpa=True, density_file="exc.h5", density_state=1, frequencies=4),
        sigma=NS(regularization_ev=0.1),
    )
    with monkeypatch.context() as mp:
        mp.setattr("gw._bank_quadrature.response_weights",
                   lambda *_a, **_kw: (np.array([[-0.5, 0.5]]), np.array([[1.0, 0.0]])))
        mp.setattr(driver, "read_weights",
                   lambda *_a, **_kw: (np.array([[-1.0, 1.0]]), "exciton 1"))
        mp.setattr("gw.forces.kernel.read_kernel", lambda *_a, **_kw: None)
        mp.setattr(forces_prep, "Preparation", _StubPrep)
        mp.setattr(energies, "Workspace", _StubWork)
        mp.setattr(energies, "rpa_correlation", lambda *_a: order.append("E_c") or (0.1, "rpa_corr_slope"))
        mp.setattr(energies, "carrier_energy", lambda *_a, **_kw: order.append("carriers") or ({"e_DFT": 0.2}, "carrier_slope"))
        mp.setattr(energies, "exchange_minus_xc", lambda *_a, **_kw: (0.05, "rpa_exch_slope"))
        heads = []
        mp.setattr(driver, "write_forces", lambda _path, _wfn, _columns, head: heads.append(" ".join(head)))
        res = driver.run_forces(None, wfn_stub, meta_stub, cfg, sym=sym_stub, V_q=None,
                                zeta_source=None, mesh_xy=None)

    assert force_calls == [
        ("rpa_corr_slope", True),
        ("rpa_exch_slope", True),
        ("carrier_slope", False),
    ]
    assert order == ["E_c", "rpa_corr_slope", "rpa_exch_slope", "carriers", "carrier_slope"]     # one is done before the next starts
    # The file says which energy its forces belong to: 0.05 + 0.1 - (-1) Ry, without the core charge in E_xc.
    assert f"E_x - E_xc + E_c = {1.15 * RYD_TO_EV:.8f} eV" in heads[0] and "valence density alone" in heads[0]
    np.testing.assert_array_equal(res["rpa"], np.zeros_like(asym_force))
    np.testing.assert_array_equal(res["carriers"], asym_force)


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
    rule = quadrature.response_rule(gap, top, deep=False, closest=gap - max(depth))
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

    # 5. Narrow definite window (r < 10) in _box_times keeps <= 0.1 * _DEFINITE_ERROR (no 10x loosening)
    times_narrow = quadrature._box_times(1.0, 2.0, 0.0, False)
    d_grid = np.linspace(1.0, 2.0, 400)
    w_exp = np.exp(-np.abs(times_narrow.imag)[None, :] * d_grid[:, None])
    # Fit weights to 1/d on [1, 2]; minimax tolerance must allow <= 1e-4 max relative error
    coef, *_ = np.linalg.lstsq(w_exp, 1.0 / d_grid, rcond=None)
    assert float(np.max(np.abs(w_exp @ coef - 1.0 / d_grid) * d_grid)) <= 1.0e-4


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
    stored.prep = NS(n_mu=64, n_q=len(fields), even=even, trs_holds=trs_holds, fields=_rows(fields, mesh),
                     wfn=NS(trs_holds=trs_holds))
    stored.spheres = pw.Spheres((8, 8, 1), (3, 1, 1), k, np.arange(3), g, live, spins=spins)
    stored.bands, stored.occupied = orbitals(n_b), orbitals(n_occ)
    stored.by_point = _face(np.swapaxes(np.asarray(stored.bands.points), 1, 2), mesh)
    stored.frame = _face(np.swapaxes(f_r, 1, 2), mesh)
    stored.convolution = pw.Convolution(stored.spheres, k, g, live, mesh)
    return stored, h, d, e, c, f_r, z, n_occ, on_grid


def test_bands_non_hermitian_isdf_overlap_exact_at_large_tau(cpu_mesh_2x2):
    """Regression guard: T is non-Hermitian (exact grid left, ISDF points right); Backward.add must
    never approximate columns >= n_active by adjoint(ov) when exp(-tau * e) < 1e-15 on high bands."""
    mesh = cpu_mesh_2x2
    stored, _, _, e, c, f_r, z, n_occ, on_grid = _build_toy_stored_bands(
        mesh, spins=1, even=True, trs_holds=True, n_b_extra=1, seed=111,
    )
    # Deliberately perturb points on high empty bands so T = F Z h^+ is strongly non-Hermitian in band space
    # (just like vacuum/continuum bands on a 2D slab with slab-localized ISDF centroids).
    rng = np.random.default_rng(11101)
    pts_np = np.asarray(stored.bands.points).copy()
    pts_np[:, n_occ + 2 :, :] += 0.35 * (
        rng.standard_normal(pts_np[:, n_occ + 2 :, :].shape)
        + 1j * rng.standard_normal(pts_np[:, n_occ + 2 :, :].shape)
    )
    stored.bands = pw.Orbitals(
        stored.bands.rows, _face(pts_np, mesh), stored.bands.energy, 0, stored.bands.count,
    )
    stored.by_point = _face(np.swapaxes(pts_np, 1, 2), mesh)

    terms = list(bands.response_terms(e, n_occ, [25.0j]))
    mats = NS(all_q=lambda ch: _face(z[:, ch], mesh))
    back, outer = bands.Backward(stored), bands.Outer(stored.occupied, mesh)
    back.add(terms, mats, outer)

    # Compare directly against explicit un-cut act() + full overlaps(bands.rows, t_bands)
    t0 = terms[0]
    half0 = stored.halves(t0, mats)[0][0]
    inner, _ = stored.act([half0], bands.Outer(stored.occupied, mesh), [t0.f], [t0.g], ((0, 0, 0, 1.0),))
    ov_full = pw.overlaps(stored.bands.rows, next(inner)[0], mesh)
    # Verify ov_full IS strongly non-Hermitian and Backward.add preserved the full asymmetric overlap!
    ov_np = np.asarray(ov_full)
    asym = float(np.max(np.abs(ov_np - np.conj(np.swapaxes(ov_np, 1, 2)))))
    assert asym > 1e-2, f"expected non-Hermitian overlap in test fixture, got asym={asym}"
    scale = 1.0 / len(stored.spheres.k_crys)
    ref_mix = bands.add_mixing(
        pw.zeros((*stored.bands.energy.shape, stored.bands.energy.shape[1]), pw.FACE, mesh),
        ov_full, stored.bands.energy, scale * stored.bands.pad(t0.g), scale * stored.bands.pad(t0.dg), mesh,
    )
    np.testing.assert_allclose(np.asarray(back.mixing), np.asarray(ref_mix), atol=1e-13, rtol=1e-13)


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

        # Direct act() call without trs_spinor_ok must fail-closed (default False)
        trs_flags.clear()
        t0 = terms[0]
        half0 = stored_trs.halves(t0, mats)[0][0]
        stored_trs.act([half0], bands.Outer(stored_trs.occupied, mesh), [t0.f], [t0.g], ((0, 0, 0, 1.0),))
        assert trs_flags and not any(trs_flags), f"expected fail-closed default trs_spinor_ok=False, got {trs_flags}"

        # Mismatched prep.trs_holds=False (even if wfn.trs_holds=True) must also fail-closed!
        trs_flags.clear()
        stored_trs.prep = NS(
            n_mu=stored_trs.prep.n_mu, n_q=stored_trs.prep.n_q, even=True, trs_holds=False,
            fields=stored_trs.prep.fields, wfn=NS(trs_holds=True),
        )
        stored_trs.act(
            [half0], bands.Outer(stored_trs.occupied, mesh), [t0.f], [t0.g], ((0, 0, 0, 1.0),), trs_spinor_ok=True,
        )
        assert trs_flags and not any(trs_flags), f"expected trs_spinor=False when prep.trs_holds=False, got {trs_flags}"

        # Run identical problem with trs_holds=False on wfn (even if prep.trs_holds=True) -> MUST fall back to full 4-block
        trs_flags.clear()
        stored_trs.prep = NS(
            n_mu=stored_trs.prep.n_mu, n_q=stored_trs.prep.n_q, even=True, trs_holds=True,
            fields=stored_trs.prep.fields, wfn=NS(trs_holds=False),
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
# The frequencies: Zolotarev's points
# ---------------------------------------------------------------------------

_RY = 13.605693


def _pair_error(nu, weight, a, b):
    """Largest relative error of ``int dnu/2pi 4ab / [(a^2+nu^2)(b^2+nu^2)] = 1/(a+b)`` over all pairs."""
    line = [2.0 * x[:, None] / (x[:, None] ** 2 + nu[None] ** 2) for x in (a, b)]
    return np.abs((line[0] * weight) @ line[1].T * (a[:, None] + b[None]) - 1.0).max()


def test_frequencies_integrate_every_pair_of_transitions_as_well_as_they_say():
    """``frequency_rule`` keeps its error between the points it was measured at, loses nothing up to the highest transition,
    and is better than as many mapped Gauss-Legendre points, which the forces took before."""
    rng, top = np.random.default_rng(3), quadrature._HIGHEST_TRANSITION
    for gap in np.array([0.03, 0.4, 1.23, 1.7, 4.5]) / _RY:
        a, b = (gap * (top / gap) ** rng.uniform(0.0, 1.0, 400) for _ in range(2))
        errors = []
        for n in (8, 12, 16):
            nu, weight, error = quadrature.frequency_rule(n, gap)
            assert nu.shape == weight.shape == (n,) and (nu > 0.0).all() and (weight > 0.0).all()
            assert _pair_error(nu, weight, a, b) < 1.05 * error
            t, w = np.polynomial.legendre.leggauss(n)
            c = np.sqrt(gap * top)
            assert error < 0.5 * _pair_error(c * (1 + t) / (1 - t), w * c / (1 - t) ** 2 / np.pi, a, b)
            errors.append(error)
        # Every point more divides the error of the best rational function by exp(pi^2 / ln(4 top / gap)).
        rate = np.exp(4.0 * np.pi**2 / np.log(4.0 * top / gap))
        assert errors[1] / errors[2] > 0.5 * rate


def test_automatic_frequencies_are_as_few_as_the_tolerance_allows(monkeypatch):
    from gw.forces import energies
    monkeypatch.setattr(energies, "StoredBands", lambda prep, **_kw: NS(spheres=None))
    monkeypatch.setattr(energies, "MeanField", lambda prep, stored: NS(setup=None))
    monkeypatch.setattr(energies, "Closure", lambda prep, setup, spheres, **_kw: None)
    monkeypatch.setattr(energies, "Joined", lambda a, b, n: (a, b, n))
    top, counts = 60.0 / _RY, []
    for g_ev in (0.4, 0.6, 1.7, 4.5):
        gap = g_ev / _RY
        rule = quadrature.response_rule(gap, top)
        n = len(rule.nu)
        counts.append(n)
        assert rule.frequency_error < quadrature._FREQUENCY_ERROR
        assert n == 8 or quadrature.frequency_rule(n - 2, gap)[2] >= quadrature._FREQUENCY_ERROR
        assert len(quadrature.response_rule(gap, top, n_nu=11).nu) == 11
        for asked, want in ((0, n), (11, 11)):
            prep = NS(gap=gap, energy=np.array([[-0.5, 0.0, gap, top - 0.5]]), n_occ=2, carriers=None, stored=None,
                      lap=lambda *_a, **_kw: None, states=None, receipt={},
                      band_sums=lambda terms, n, states=None: NS(release=lambda: None))
            assert len(energies.Workspace.of(prep, n_nu=asked).rule.nu) == want
            assert prep.receipt["time_error"] <= quadrature._TIME_ERROR
    assert counts == sorted(counts, reverse=True) and counts[0] <= 16


def test_times_of_chi0_give_values_and_slopes():
    """The sums of :func:`response_rule` against ``x/(x^2 + nu^2)`` and its slope, relative to the value at every ``x`` between the
    points of the fit; a fit to the values with as many of LorraX's times for ``1/x`` misses the slope ten times more."""
    rng = np.random.default_rng(11)
    for g_ev, top_ev in ((0.32, 55.0), (1.23, 84.0), (6.0, 80.0)):
        gap, top = g_ev / _RY, top_ev / _RY
        rule = quadrature.response_rule(gap, top)
        x, n = gap * (top / gap) ** rng.uniform(0.0, 1.0, 500), len(rule.tau)
        points, c = np.append(rule.nu, 0.0), np.vstack([rule.c, rule.static])
        value, step = x[:, None] / (x[:, None] ** 2 + points**2), 1.0e-6
        exact = (points**2 - x[:, None] ** 2) / (x[:, None] ** 2 + points**2)

        def made(x):
            return np.concatenate([np.exp(-x[:, None] * rule.tau), x[:, None] ** np.arange(4)], axis=1) @ c.T
        slope = x[:, None] * (made(x + step) - made(x - step)) / (2.0 * step) / value
        assert np.abs(made(x) / value - 1.0).max() < rule.error < quadrature._TIME_ERROR
        assert np.abs(slope - exact).max() < 1.05 * rule.error
        tau = next(t for t in (quadrature._decays(top / gap, 10.0**-k) / gap for k in np.arange(3.0, 11.0, 0.5)) if len(t) >= n)
        grid = gap * (top / gap) ** np.linspace(0.0, 1.0, 400)
        waves = np.concatenate([np.exp(-grid[:, None] * tau), grid[:, None], grid[:, None] ** 3], axis=1)
        fit = np.linalg.lstsq(waves, grid[:, None] / (grid[:, None] ** 2 + points**2), rcond=1e-13)[0]
        moved = np.concatenate([-x[:, None] * tau * np.exp(-x[:, None] * tau), x[:, None], 3.0 * x[:, None] ** 3], axis=1)
        assert np.abs(moved @ fit / value - exact).max() > 10.0 * rule.error


def test_carriers_are_read_well_from_the_automatic_frequencies():
    """``1/(X + w)`` of electrons and holes at the edge and inside the bands, also between the points of the fit."""
    top, edge, eta, far = 60.0 / _RY, 40.0 / _RY, 0.25 / _RY, 13.0 / _RY
    for g_ev, share in ((1.7, (0.0, 0.0)), (1.7, (0.30, 0.20)), (6.0, (0.75, 0.0))):
        gap = g_ev / _RY
        depth = tuple(x * gap for x in share)
        rule = quadrature.response_rule(gap, top, closest=gap - max(depth))
        assert rule.nu.min() < quadrature.response_rule(gap, top).nu.min()
        line = quadrature.carrier_rule(rule, depth=depth, lowest=gap, far=(top - gap, far), edge=edge, eta=eta)
        assert line.error < 5.0e-3
        rng, first = np.random.default_rng(7), 0
        for window in line.windows:
            n_ch = sum(1 if s is None else 2 for _, s in quadrature.channels(window.times))
            c = line.c[:, first:first + n_ch]
            first += n_ch
            for (low, high), own, other, end in (
                (window.electrons, *depth, top - gap),
                (window.holes, *depth[::-1], far),
            ):
                if high == low:
                    continue
                stop = min(high, end) + gap + other
                x = np.concatenate([rng.uniform(low - own, min(low - own + 1.0, stop), 300),
                                    rng.uniform(low - own, stop, 150)])
                w = np.concatenate([rng.uniform(gap, gap + max(depth) + 0.4, 300),
                                    gap * (20.0 / gap) ** rng.uniform(0, 1, 150)])
                d = x[:, None] + w
                samples = quadrature._samples(w, rule.nu, line.points)
                err = float((np.abs(quadrature._waves(window.times, x) @ c.T @ samples.T - 1.0 / d) * np.abs(d)).max())
                assert err < 5.0e-3


# ---------------------------------------------------------------------------
# Wave 2A Speedup #6: Real gauge at Gamma for scalar orbitals
# ---------------------------------------------------------------------------

def test_real_gamma_gauge_3fold_multiplet_bse_and_closure_invariance(cpu_mesh_2x2):
    """Speedup #6: real Gamma gauge (3-fold complex multiplet + BSE Kernel + MeanField + Closure) invariant < 1e-11."""
    from common.fft_helpers import SphereBoxPlan
    from gw import band_tail_moments as btm
    from gw.forces import energies

    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(206)
    grid = (7, 7, 7)
    n_r = int(np.prod(grid))
    # 9-point 2D plane-wave sphere (closed under G -> -G)
    g_base = np.array([[i, j, 0] for i in (-1, 0, 1) for j in (-1, 0, 1)], dtype=np.int32)
    n_g = len(g_base)
    g = g_base[None]
    live = np.ones((1, n_g), bool)
    k_crys = np.zeros((1, 3), dtype=np.float64)
    partner = pw.partners(k_crys, g, live, grid)
    assert partner is not None

    # Build a real symmetric Hamiltonian in the real-space (even-in-G) basis with:
    # - 1 non-degenerate band (0)
    # - 3-fold degenerate occupied multiplet (bands 1, 2, 3) -- crosses rank 0/1 boundary on 2x2 mesh!
    # - 3-fold degenerate conduction multiplet (bands 4, 5, 6) -- crosses rank 1/2 boundary!
    # - 2-fold degenerate upper multiplet (bands 7, 8)
    # Construct orthonormal real-space plane-wave basis (9 x 9 unitary transform from real -> G-even)
    basis_real = np.zeros((n_g, n_g), dtype=np.complex128)
    used = np.zeros(n_g, dtype=bool)
    col = 0
    for idx_g in range(n_g):
        if used[idx_g]:
            continue
        p_g = int(partner[0, idx_g])
        if p_g == idx_g:
            basis_real[col, idx_g] = 1.0
            used[idx_g] = True
            col += 1
        else:
            basis_real[col, idx_g] = 1.0 / np.sqrt(2.0)
            basis_real[col, p_g] = 1.0 / np.sqrt(2.0)
            basis_real[col + 1, idx_g] = 1.0j / np.sqrt(2.0)
            basis_real[col + 1, p_g] = -1.0j / np.sqrt(2.0)
            used[idx_g] = used[p_g] = True
            col += 2
    assert col == n_g
    q_orth, _ = np.linalg.qr(rng.normal(size=(n_g, n_g)))
    c_real_ref = q_orth @ basis_real                                # rows satisfy c(-G) = conj(c(G))
    np.testing.assert_allclose(c_real_ref, np.conj(c_real_ref[:, partner[0]]), atol=1e-14)
    np.testing.assert_allclose(c_real_ref @ c_real_ref.conj().T, np.eye(n_g), atol=1e-14)

    n_b, n_occ = n_g, 4
    evals = np.array([[-0.9, -0.35, -0.35, -0.35, 0.25, 0.25, 0.25, 1.1, 1.1]], dtype=np.float64)

    # Scramble every degenerate multiplet by a random COMPLEX unitary matrix (simulating arbitrary WFN gauge)
    u_scr = np.eye(n_b, dtype=np.complex128)
    for lo, hi in ((0, 1), (1, 4), (4, 7), (7, 9)):
        u_blk, _ = np.linalg.qr(_random(rng, hi - lo, hi - lo))
        u_scr[lo:hi, lo:hi] = u_blk
    c_complex = (u_scr @ c_real_ref)[None]                          # (1, 9, 9) complex WFN gauge
    # Confirm raw WFN orbitals are genuinely NOT real in r-space
    assert float(np.max(np.abs(c_complex - np.conj(c_complex[:, :, partner[0]])))) > 0.2

    # 1. Negative gating controls: spinors, non-Gamma, trs_holds=False, broken TRS -> None
    spheres_gamma = pw.Spheres(grid, (1, 1, 1), k_crys, np.array([0]), g, live, partner, spins=1)
    rows_pad = np.pad(c_complex, ((0, 0), (0, 3), (0, 0)))          # pad 9 -> 12 (multiple of 4 ranks)
    rows_dev = _rows(rows_pad, mesh)
    assert pw.build_real_gamma_gauge(rows_dev, evals, n_b, spheres_gamma, NS(trs_holds=False), mesh) is None
    sp_spinor = pw.Spheres(grid, (1, 1, 1), k_crys, np.array([0]), g, live, None, spins=2)
    assert pw.build_real_gamma_gauge(rows_dev, evals, n_b, sp_spinor, NS(trs_holds=True), mesh) is None
    sp_non_g = pw.Spheres(grid, (1, 1, 1), np.array([[0.5, 0.0, 0.0]]), np.array([0]), g, live, partner, spins=1)
    assert pw.build_real_gamma_gauge(rows_dev, evals, n_b, sp_non_g, NS(trs_holds=True), mesh) is None
    # Truncated multiplet (count=6 splits the 3-fold multiplet [4, 7)): fails realness -> clean None fallback
    assert pw.build_real_gamma_gauge(rows_dev, evals, 6, spheres_gamma, NS(trs_holds=True), mesh, n_occ=n_occ) is None

    # 2. Positive real-gauge construction on full multiplet-closed spectrum
    built = pw.build_real_gamma_gauge(rows_dev, evals, n_b, spheres_gamma, NS(trs_holds=True), mesh, n_occ=n_occ)
    assert built is not None
    rows_rot_dev, gauge = built
    rows_rot_np = np.asarray(rows_rot_dev)[:, :n_b]
    # Verify exact realness psi(-G) = psi*(G) < 1e-11 and unitarity
    assert float(np.max(np.abs(rows_rot_np - np.conj(rows_rot_np[:, :, partner[0]])))) < 1e-12
    np.testing.assert_allclose(rows_rot_np[0] @ rows_rot_np[0].conj().T, np.eye(n_b), atol=1e-13)

    # 3. Verify StoredBands real-gauge vs complex-gauge invariance on stored-bands backward pass
    n_mu = 16
    r_idx = np.stack(np.meshgrid(np.arange(4), np.arange(4), [0], indexing="ij"), -1).reshape(-1, 3).astype(np.int32)
    meta = NS(
        nkx=1, nky=1, nkz=1, fft_grid=grid,
        mu_basis=NS(
            lattice=grid, packed_indices=r_idx, canonical_indices=r_idx,
            active_mask=np.ones(n_mu, dtype=np.float64),
        ),
    )
    wfn_rg = NS(
        trs_holds=True, nspinor=1,
        kvecs=lambda k="full_bz": k_crys,
        gvecs=lambda k="full_bz": g,
        ngk_valid=lambda k="full_bz": np.array([n_g]),
        load=lambda *, bands, k="full_bz", sharding=None, pad_to=None: c_complex[:, bands[0]:bands[1], None, :],
    )
    wfn_cplx = NS(**{**wfn_rg.__dict__, "trs_holds": False})

    # Real fields at Gamma satisfying F(-G) = conj(F(G))
    f_raw = _random(rng, 1, n_mu, n_g)
    f_even = 0.5 * (f_raw + np.conj(f_raw[:, :, partner[0]]))
    fields_real_rows = _rows(f_even.real - f_even.imag, mesh)
    frame_real = _face(rng.normal(size=(1, n_mu, n_mu)), mesh)
    z_mat = _hermitian(rng, 1, 7, n_mu, n_mu).real

    def _make_stored(wfn_obj):
        prep = NS(
            mesh=mesh, wfn=wfn_obj, meta=meta, energy=evals, n_occ=n_occ, n_mu=n_mu, n_q=1,
            levels=NS(n_stored=n_b), even=True, device_budget=1e9, fields=fields_real_rows,
            frame=NS(all_q=lambda row: frame_real),
            potentials=NS(q=k_crys, g=np.moveaxis(g, 1, 2), live=live),
        )
        return bands.StoredBands(prep)

    sb_rg = _make_stored(wfn_rg)
    sb_cx = _make_stored(wfn_cplx)
    assert sb_rg.real_gamma is True and sb_cx.real_gamma is False
    assert sb_rg.bands.points.dtype == jnp.float64 and sb_rg.by_point.dtype == jnp.float64
    assert sb_rg.occupied.points.dtype == jnp.float64
    # split has n real rows instead of 2*n!
    assert sb_rg.bands.split.shape == (1, 12, n_g) and sb_cx.bands.split.shape == (1, 24, n_g)
    assert sb_rg.occupied.split.shape == (1, 4, n_g) and sb_cx.occupied.split.shape == (1, 8, n_g)

    # Test real-time AND complex-time terms in Backward.add; compare basis-invariant <n|dH|chi_n> + 2 Re <dn|open_n>
    d_real_op = 0.5 * (rng.normal(size=(n_g, n_g)) + rng.normal(size=(n_g, n_g)).T)
    d_ham = (basis_real.conj().T @ d_real_op @ basis_real)[None]    # Hermitian perturbation in G-space
    mats = NS(all_q=lambda ch: _face(z_mat[:, ch], mesh))
    terms = [*bands.response_terms(evals, n_occ, [0.7j, 1.1 + 0.4j]),
             *bands.power_terms(evals, (np.arange(n_b) < n_occ) + 0.0 * evals, 3)]

    def _eval_stored_slope(sb):
        bk, out = bands.Backward(sb), bands.Outer(sb.occupied, mesh)
        bk.add(terms, mats, out)
        # Invariant 1: sum_n 2 Re <n|dH|chi_n> for bands and occupied
        val = 0.0
        for x, o in ((bk, sb.bands), (out, sb.occupied)):
            chi = np.asarray(bk.rotation(o, x.mixing))[:, o.live]
            rows_o = np.asarray(o.rows)[:, o.live]
            val += 2.0 * np.vdot(np.einsum("kgh,knh->kng", d_ham, rows_o), chi).real
        # Invariant 2: outer.open projection onto empty space (gauge-invariant across occupied multiplets)
        c_o = np.asarray(sb.occupied.rows)[:, :n_occ]
        b_idx = sb.bands.band_indices
        c_e = np.asarray(sb.bands.rows)[:, [int(np.flatnonzero(b_idx == b)[0]) for b in range(n_occ, n_b)]]
        turn = c_e.conj() @ d_ham @ np.swapaxes(c_o, 1, 2)
        dpsi = np.einsum("kai,kag->kig", turn / (evals[:, None, :n_occ] - evals[:, n_occ:, None]), c_e)
        val += 2.0 * np.vdot(dpsi, np.asarray(out.open)[:, :n_occ]).real
        return val

    slope_rg = _eval_stored_slope(sb_rg)
    slope_cx = _eval_stored_slope(sb_cx)
    assert abs(slope_cx) > 1e-4
    assert slope_rg == pytest.approx(slope_cx, rel=1e-11, abs=1e-12)

    # 4. BSE Kernel invariance on the 3-fold degenerate valence [1..3] & conduction [4..6] multiplets
    k_first, k_stop = 1, 7
    n_win = k_stop - k_first
    x_exc = _random(rng, 3, 3)                                      # complex exciton amplitudes (c in 0..2, v in 0..2)
    x_exc /= np.linalg.norm(x_exc)
    # Build P = [[P_vv, 0], [0, P_cc]] matching bse_gradient.py conventions
    dm = np.zeros((1, n_win, n_win), dtype=np.complex128)
    dm[0, :3, :3] = -(x_exc.conj().T @ x_exc)
    dm[0, 3:, 3:] = x_exc @ x_exc.conj().T
    e_gw = np.array([[-0.8, -0.8, -0.8, 0.6, 0.6, 0.6]])
    orb_cx = sb_cx.load(k_first, k_stop)
    orb_rg = sb_rg.load(k_first, k_stop)
    kern_cx = Kernel("eg.h5", k_first, 0.5, 0.4, 0.0, 1.0, (1, 1, 1), dm, e_gw, x_exc[None, None], np.ones(1), 0.7)
    kern_rg = kern_cx.rotated(sb_rg.gauge)

    # Degenerate-averaged weights own_w (matching driver.read_weights -> energies._finish_carriers)
    own_w = np.zeros((1, orb_cx.rows.shape[1]), dtype=np.float64)
    own_w[0, 0:3] = np.mean(np.diag(dm[0, 0:3, 0:3]).real)
    own_w[0, 3:6] = np.mean(np.diag(dm[0, 3:6, 3:6]).real)

    out_k_cx, out_k_rg = bands.Outer(orb_cx, mesh), bands.Outer(orb_rg, mesh)
    plan = SphereBoxPlan.from_gvecs_3d(g, grid, mask=live)
    flat = np.ravel_multi_index(tuple(np.moveaxis(g % np.asarray(grid), -1, 0)), grid)
    idx_dev = pw.everywhere(plan.compact_box_index_np(flat).astype(np.int32), mesh)
    to_grid, times, dens_fn = meanfield._grid_programs(mesh, plan)
    field = object.__new__(meanfield.MeanField)
    field.mesh, field.plan, field.index, field.occupied, field.grid = mesh, plan, idx_dev, None, grid
    field.to_grid, field.times, field._density, field.put = to_grid, times, dens_fn, lambda x: pw.everywhere(x, mesh)
    field.prep = NS(device_budget=None)
    for sb, orb, kern, out_k in ((sb_cx, orb_cx, kern_cx, out_k_cx), (sb_rg, orb_rg, kern_rg, out_k_rg)):
        sb.prep.potentials.v, sb.prep.lap = 1.0 / (1.0 + np.sum(g**2, axis=2)), lambda *_a: None
        opened = kern.opened(orb, sb, field, NS(all_q=lambda row: _face(z_mat[:, 0], mesh)), 0)
        r = np.asarray(pw.overlaps(orb.rows, opened, mesh))         # the few points here are no good interpolation: no check
        out_k.mixing = out_k.mixing + pw.device_face(kern.mixing(orb, r, own_w, n_occ), mesh)
        out_k.open = out_k.open + opened

    def _eval_kernel_force(sb, orb, out_k):
        bk = bands.Backward(sb)
        half = np.asarray(orb.rows)[:, :orb.count] * (0.5 * own_w[:, :orb.count, None])
        chi = half + np.asarray(bk.rotation(orb, out_k.mixing))[:, :orb.count]
        rows_o = np.asarray(orb.rows)[:, :orb.count]
        # Contribution 1: diagonal + mixing within [k_first, k_stop)
        val = 2.0 * np.vdot(np.einsum("kgh,knh->kng", d_ham, rows_o), chi).real
        # Contribution 2: open_n projected onto bands outside [k_first, k_stop) (bands 0, 7, 8)
        b_idx = sb.bands.band_indices
        out_idx = [0, 7, 8]
        c_out = np.asarray(sb.bands.rows)[:, [int(np.flatnonzero(b_idx == b)[0]) for b in out_idx]]
        turn = c_out.conj() @ d_ham @ np.swapaxes(rows_o, 1, 2)
        e_win = evals[:, k_first:k_stop]
        e_out = evals[:, out_idx]
        dpsi = np.einsum("kai,kag->kig", turn / (e_win[:, None, :] - e_out[:, :, None]), c_out)
        val += 2.0 * np.vdot(dpsi, np.asarray(out_k.open)[:, :orb.count]).real
        return val

    kf_cx = _eval_kernel_force(sb_cx, orb_cx, out_k_cx)
    kf_rg = _eval_kernel_force(sb_rg, orb_rg, out_k_rg)
    assert abs(kf_cx) > 1e-4
    assert kf_rg == pytest.approx(kf_cx, rel=1e-11, abs=1e-12)

    # 5. MeanField.psi (float64) + MeanField.on + MeanField.density invariance
    v_loc = rng.normal(size=n_r)
    mf_rg = object.__new__(meanfield.MeanField)
    mf_rg.mesh, mf_rg.plan, mf_rg.index, mf_rg.occupied = mesh, plan, idx_dev, sb_rg.occupied
    mf_rg.to_grid, mf_rg.times, mf_rg._density = to_grid, times, dens_fn
    mf_rg.put = lambda x: pw.everywhere(x, mesh)
    mf_rg._partner = pw.everywhere(partner, mesh)
    mf_rg._psi = meanfield._to_grid_real_gamma_program(mesh, plan)(sb_rg.occupied.rows, idx_dev)
    assert mf_rg.psi.dtype == jnp.float64

    mf_cx = object.__new__(meanfield.MeanField)
    mf_cx.mesh, mf_cx.plan, mf_cx.index, mf_cx.occupied = mesh, plan, idx_dev, sb_cx.occupied
    mf_cx.to_grid, mf_cx.times, mf_cx._density = to_grid, times, dens_fn
    mf_cx.put = lambda x: pw.everywhere(x, mesh)
    mf_cx._partner = None
    mf_cx._psi = to_grid(sb_cx.occupied.rows, idx_dev)
    assert mf_cx.psi.dtype == jnp.complex128

    # Occupied density and <occ|v_loc|occ> are strictly gauge-invariant!
    rho_rg = mf_rg.density(sb_rg.occupied, sb_rg.occupied.rows)
    rho_cx = mf_cx.density(sb_cx.occupied, sb_cx.occupied.rows)
    np.testing.assert_allclose(rho_rg, rho_cx, atol=1e-13)
    vpsi_rg = mf_rg.on(v_loc, sb_rg.occupied)
    vpsi_cx = mf_cx.on(v_loc, sb_cx.occupied)
    # Rotating vpsi_cx by M_occ must match vpsi_rg to 1e-13!
    m_occ = sb_rg.gauge.submatrix(0, n_occ)
    np.testing.assert_allclose(np.asarray(vpsi_rg)[:, :n_occ], np.einsum("mn,kng->kmg", m_occ, np.asarray(vpsi_cx)[:, :n_occ]), atol=1e-13)

    # 6. The closure run backwards: slopes in potential, projectors, their powers and couplings do not depend on the
    #    gauge of the multiplet, those in the orbitals turn with it.
    n_at, n_s, n_beta = 2, 5, 2
    coupling = rng.normal(size=(n_at, 1, 1, n_beta, n_beta)) + 0.0j
    c = rng.normal(size=(n_at, 3, 1, 1, 3 * n_beta, 3 * n_beta))
    cart = np.eye(3) * 1.1
    pb = dict(
        mesh=mesh, grid=grid, n_r=n_r, n_k=1, n_b=int(sb_rg.occupied.rows.shape[1]), nspinor=1, n_at=n_at, n_s=n_s,
        index=np.stack([rng.choice(n_r, size=n_s, replace=False) for _ in range(n_at)]).astype(np.int32),
        position=rng.uniform(0.0, 1.0, size=(n_at, n_s, 3)), count=np.full(n_at, n_s, np.int32),
        beta=rng.normal(size=(n_at, n_beta, n_s)), coupling=0.5 * (coupling + np.swapaxes(coupling, -1, -2)),
        b=rng.normal(size=(n_at, 3 * n_beta, n_s)), c=0.5 * (c + np.swapaxes(c, -1, -2)),
        basis=rng.normal(size=(n_at, n_s, 3)), half=rng.normal(size=(n_at, n_s, 3, 3)), constant=np.zeros((3, n_r)),
        tilde=np.tile(np.eye(n_s), (n_at, 1, 1)), v=rng.normal(size=grid), cart=cart, g_cart=btm.box_momenta(grid, cart),
        plan=plan, compact=np.asarray(idx_dev), k_crys=np.asarray(k_crys), e_ref=0.0,
        energy=np.asarray(sb_rg.occupied.energy), weight=np.array([[0.3, 0.25, 0.25, 0.25]]))      # equal in the multiplet
    in_rg = NS(**pb, coeff=np.asarray(sb_rg.occupied.rows), real_gamma=True, partner=np.asarray(partner))
    in_cx = NS(**pb, coeff=np.asarray(sb_cx.occupied.rows), real_gamma=False, partner=None)
    table = pw.everywhere(rng.normal(size=(btm.N_LEFT, btm.N_ORB, n_r)), mesh)
    for slopes in (lambda x: table_slopes(x, table), atom_slopes):
        rg, cx = slopes(in_rg), slopes(in_cx)
        for name in ("opened", "slope"):
            cx[name] = np.einsum("mn,kng->kmg", m_occ, cx[name][:, :n_occ])
            rg[name] = rg[name][:, :n_occ]
        assert_same(rg, cx, 1e-11)


# ---------------------------------------------------------------------------
# Wave 2A Speedup #8b: Batched h Z for power_terms & cached y-mirrored fields
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("is_complex", [False, True])
def test_stored_bands_batched_hz_and_mirrored_fields_cache(cpu_mesh_2x2, monkeypatch, is_complex):
    """Speedup #8b: wide batched h Z (k=0..3) and y-mirrored fields cache match < 1e-13 and release cleanly."""
    import distrib_la
    from lxkit import memory as lx_mem

    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(288 + int(is_complex))
    n_q, n_mu, n_g = 2, 8, 17

    # 1. Batched h Z for power_terms (k=0..3): 1 wide matmul call vs 4 serial calls, parity < 1e-13
    frame_np = _random(rng, n_q, n_mu, n_mu) if is_complex else rng.normal(size=(n_q, n_mu, n_mu))
    zs_np = [_random(rng, n_q, n_mu, n_mu) if is_complex else rng.normal(size=(n_q, n_mu, n_mu)) for _ in range(4)]
    frame_sh = _face(frame_np, mesh)
    zs_sh = [_face(z, mesh) for z in zs_np]

    matmul_calls = []
    orig_matmul = distrib_la.matmul

    def _spy_matmul(a, b, **kw):
        matmul_calls.append((tuple(a.shape), tuple(b.shape)))
        return orig_matmul(a, b, **kw)

    stored_stub = object.__new__(bands.StoredBands)
    stored_stub.mesh = mesh
    stored_stub.frame = frame_sh
    stored_stub.prep = NS(even=True, device_budget=1e9)
    e_dummy = np.array([[-0.5, 0.5]])
    p_terms = list(bands.power_terms(e_dummy, np.ones_like(e_dummy), 0))
    of_mat = list({t.cos: t for t in p_terms}.values())
    assert len(of_mat) == 4
    mats_stub = NS(all_q=lambda ch: zs_sh[ch])

    with monkeypatch.context() as mp:
        mp.setattr(distrib_la, "matmul", _spy_matmul)
        got_batched = stored_stub.halves_batch(of_mat, mats_stub)
        assert len(matmul_calls) == 1, f"expected 1 wide matmul for k=0..3, got {len(matmul_calls)}: {matmul_calls}"
        assert matmul_calls[0] == ((n_q, n_mu, n_mu), (n_q, n_mu, 4 * n_mu))

        # Tight budget -> clean fallback to 4 serial matmuls
        matmul_calls.clear()
        stored_stub.prep = NS(even=True, device_budget=1.0)
        got_serial = stored_stub.halves_batch(of_mat, mats_stub)
        assert len(matmul_calls) == 4

    assert len(got_batched) == len(got_serial) == 1
    for (b_arr, b_t, b_s), (s_arr, s_t, s_s), z_np in zip(got_batched[0], got_serial[0], zs_np, strict=True):
        assert b_t == s_t and b_s == s_s
        np.testing.assert_allclose(np.asarray(b_arr), np.asarray(s_arr), atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(np.asarray(b_arr), frame_np @ z_np, atol=1e-13, rtol=1e-13)

    # 2. mirror_rows + combine_all(..., mirrored_rows=...) parity < 1e-13 (both conj=False and conj=True)
    rows_np = _random(rng, n_q, n_mu, n_g) if is_complex else rng.normal(size=(n_q, n_mu, n_g))
    rows_sh = _rows(rows_np, mesh)
    mir_sh = pw.mirror_rows(rows_sh, mesh)
    assert mir_sh.sharding == NamedSharding(mesh, pw.MIRRORED_ROWS)
    for conj in (False, True):
        for mats_in in ([zs_sh[0]], zs_sh[:3]):
            ref_out = pw.combine_all(mats_in, rows_sh, mesh, conj=conj)
            mir_out = pw.combine_all(mats_in, rows_sh, mesh, conj=conj, mirrored_rows=mir_sh)
            for a, b in zip(ref_out, mir_out, strict=True):
                assert a.sharding == b.sharding
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-13, rtol=1e-13)
    mir_sh.delete()

    # 3. Full Backward.add with cached mirrored fields: parity < 1e-13, Invariant #9 refresh, deterministic release
    stored_b, _, _, e_b, _, _, z_b, n_occ_b, _ = _build_toy_stored_bands(
        mesh, spins=1, even=True, trs_holds=True, seed=289 + int(is_complex),
    )
    stored_b._mirrored_fields = None
    stored_b._mirrored_fields_src = None
    stored_b.prep = NS(**{**stored_b.prep.__dict__, "device_budget": 1e9})
    terms_b = [*bands.response_terms(e_b, n_occ_b, [0.7j]),
               *bands.power_terms(e_b, (np.arange(e_b.shape[1]) < n_occ_b) + 0.0 * e_b, 1)]
    z_full = _hermitian(rng, 3, 5, 64, 64)
    z_full = _even_in_time(z_full)
    mats_b = NS(all_q=lambda ch: _face(z_full[:, ch], mesh))

    # Small room -> cache skipped
    with monkeypatch.context() as mp:
        mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: 1024)
        assert stored_b.acquire_mirrored_fields() is False
        assert stored_b._mirrored_fields is None
        bk_nocache, out_nocache = bands.Backward(stored_b), bands.Outer(stored_b.occupied, mesh)
        bk_nocache.add(terms_b, mats_b, out_nocache)

    # Large room -> cache acquired inside Backward.add, used, and deterministically deleted in finally!
    mir_calls = []
    orig_mir = bands.mirror_rows

    def _spy_mir(r, m):
        mir_calls.append(r.shape)
        return orig_mir(r, m)

    with monkeypatch.context() as mp:
        mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: 1 << 34)
        mp.setattr(bands, "mirror_rows", _spy_mir)
        bk_cache, out_cache = bands.Backward(stored_b), bands.Outer(stored_b.occupied, mesh)
        bk_cache.add(terms_b, mats_b, out_cache)
        assert len(mir_calls) == 1
        assert stored_b._mirrored_fields is None and stored_b._mirrored_fields_src is None

        # Explicit acquire + Invariant #9 replacement of prep.fields invalidates stale cache cleanly
        assert stored_b.acquire_mirrored_fields() is True
        buf_ref = stored_b._mirrored_fields
        assert buf_ref is not None and not buf_ref.is_deleted()
        stored_b.prep = NS(**{**stored_b.prep.__dict__, "fields": _rows(np.asarray(stored_b.prep.fields), mesh)})
        _ = stored_b._potentials([_face(z_full[:, 0], mesh)], False)
        assert buf_ref.is_deleted() and stored_b._mirrored_fields is None

        # Explicit acquire + StoredBands.release() deletes deterministically
        assert stored_b.acquire_mirrored_fields() is True
        buf2 = stored_b._mirrored_fields
        stored_b.release()
        assert buf2.is_deleted() and stored_b._mirrored_fields is None

    np.testing.assert_allclose(np.asarray(bk_cache.mixing), np.asarray(bk_nocache.mixing), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(bk_cache.final), np.asarray(bk_nocache.final), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(bk_cache.open), np.asarray(bk_nocache.open), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(out_cache.mixing), np.asarray(out_nocache.mixing), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(out_cache.open), np.asarray(out_nocache.open), atol=1e-13, rtol=1e-13)


def test_backward_add_mirror_exception_cleanup_and_complex_terms_skip_split_mirror(cpu_mesh_2x2, monkeypatch):
    """P1-4 + P2-4: ``Backward.add`` frees earlier mirrored buffers if the 2nd or 3rd mirror
    allocation raises ``MemoryError``, and skips mirroring ``bands.split`` / ``outer.orbitals.split``
    when every term has ``sin is not None`` (including generator inputs)."""
    from lxkit import memory as lx_mem

    rng, mesh = np.random.default_rng(311), cpu_mesh_2x2
    grid, n_b, n_occ, n_mu = (8, 8, 1), 8, 4, 12
    k = np.array([[0.0, 0.0, 0.0]])
    g = np.array([[[i, j, 0] for i in (-1, 0, 1) for j in (-1, 0, 1)]])
    live = np.ones((1, 9), dtype=bool)
    partner = pw.partners(k, g, live, grid)
    spheres = pw.Spheres(grid, (1, 1, 1), k, np.array([0]), g, live, partner, spins=1)
    places = pw.everywhere(partner, mesh)

    def _real_in_r(x):
        return 0.5 * (x + np.conj(np.take_along_axis(x, partner[:, None], 2)))

    r_pts = rng.integers(0, 8, (n_mu, 3)) * [1, 1, 0] / 8.0
    waves = np.exp(2j * np.pi * g @ r_pts.T)
    c_b = _real_in_r(_random(rng, 1, n_b, 9))
    c_o = c_b[:, :n_occ]
    e_b = np.array([[-1.2, -0.8, -0.5, -0.2, 0.4, 0.8, 1.3, 1.9]])
    e_o = e_b[:, :n_occ]

    def _orb(c_arr, e_arr, count):
        r_sh = _rows(c_arr, mesh)
        pts_sh = _face(c_arr @ waves, mesh)
        sp = pw.split(r_sh, places, mesh)
        return pw.Orbitals(r_sh, pts_sh, e_arr, 0, count, sp)

    orb_b, orb_o = _orb(c_b, e_b, n_b), _orb(c_o, e_o, n_occ)
    fields_real = _real_in_r(_random(rng, 1, n_mu, 9))
    fields_rows = _rows(fields_real.real - fields_real.imag, mesh)
    frame = _face(rng.normal(size=(1, n_mu, n_mu)), mesh)
    z_sym = rng.normal(size=(1, 2, n_mu, n_mu))
    z_sym = 0.5 * (z_sym + np.swapaxes(z_sym, -1, -2))
    mats = NS(all_q=lambda ch: _face(z_sym[:, ch], mesh))

    def _make_stored():
        st = object.__new__(bands.StoredBands)
        st.mesh, st.spheres = mesh, spheres
        st.prep = NS(n_mu=n_mu, n_q=1, even=True, fields=fields_rows, device_budget=1e9)
        st.chunk, st.wide = 2, 4
        st.bands, st.occupied = orb_b, orb_o
        st.by_point = _face(np.swapaxes(np.asarray(orb_b.points), 1, 2), mesh)
        st.frame = frame
        st.convolution = pw.Convolution(spheres, k, g, live, mesh)
        st.opposite = (places, places)
        st._mirrored_fields = st._mirrored_fields_src = None
        return st

    orig_mirror = bands.mirror_rows

    # 1. P1-4: OOM on 2nd and 3rd mirror allocations MUST release all previously allocated buffers!
    real_terms = [
        bands.Term(0, None, rng.normal(size=(1, n_b)), rng.normal(size=(1, n_b)),
                   rng.normal(size=(1, n_b)), rng.normal(size=(1, n_b)), share=1.0),
    ]
    for fail_on in (2, 3):
        stored = _make_stored()
        allocated = []

        def _failing_mirror(rows_in, m, _fail=fail_on):
            if len(allocated) + 1 == _fail:
                raise MemoryError(f"injected OOM on mirror #{_fail}")
            buf = orig_mirror(rows_in, m)
            allocated.append(buf)
            return buf

        with monkeypatch.context() as mp:
            mp.setattr(lx_mem, "room_or_none", lambda **_kw: 1 << 34)
            mp.setattr(bands, "mirror_rows", _failing_mirror)
            back = bands.Backward(stored)
            outer = bands.Outer(orb_o, mesh)
            with pytest.raises(MemoryError, match=f"mirror #{fail_on}"):
                back.add(real_terms, mats, outer)
        assert len(allocated) == fail_on - 1
        assert all(buf.is_deleted() for buf in allocated), f"leaked mirrored buffer on fail_on={fail_on}"
        assert stored._mirrored_fields is None and stored._mirrored_fields_src is None

    # 2. P2-4: Terms where every term has sin is not None skip mirroring bands.split & outer.orbitals.split
    #    (while still mirroring fields), work on generator inputs, and match unmirrored reference < 1e-13!
    cplx_terms = [
        bands.Term(0, 1, _random(rng, 1, n_b), _random(rng, 1, n_b),
                   _random(rng, 1, n_b), _random(rng, 1, n_b), share=1.0),
    ]
    stored_mir, stored_ref = _make_stored(), _make_stored()
    mir_calls = []

    def _spy_mirror(rows_in, m):
        buf = orig_mirror(rows_in, m)
        mir_calls.append(buf)
        return buf

    with monkeypatch.context() as mp:
        mp.setattr(lx_mem, "room_or_none", lambda **_kw: 1 << 34)
        mp.setattr(bands, "mirror_rows", _spy_mirror)
        bk_mir, out_mir = bands.Backward(stored_mir), bands.Outer(orb_o, mesh)
        bk_mir.add((t for t in cplx_terms), mats, out_mir)          # generator input!
    assert len(mir_calls) == 1, f"expected ONLY fields mirrored for sin!=None terms, got {len(mir_calls)}"
    assert mir_calls[0].is_deleted() and stored_mir._mirrored_fields is None

    with monkeypatch.context() as mp:
        mp.setattr(lx_mem, "room_or_none", lambda **_kw: 0.0)
        bk_ref, out_ref = bands.Backward(stored_ref), bands.Outer(orb_o, mesh)
        bk_ref.add(cplx_terms, mats, out_ref)

    for a, b in ((bk_mir.mixing, bk_ref.mixing), (bk_mir.final, bk_ref.final),
                 (bk_mir.open, bk_ref.open), (out_mir.mixing, out_ref.mixing),
                 (out_mir.open, out_ref.open)):
        assert float(np.max(np.abs(np.asarray(b)))) > 1e-4
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("layout", ("face", "axis"))
@pytest.mark.parametrize("both", (True, False))
@pytest.mark.parametrize("nb,first,n_win,n_a", [
    (8, 2, 5, 3),   # normal single-hop: window spans ranks, more=4 <= nb_loc
    (8, 1, 6, 5),   # multi-hop edge case: more=8 > nb_loc=4 (for face)
])
def test_with_states_p4_shard_map_parity_zero_replication_and_cleanup(
    cpu_mesh_2x2, monkeypatch, layout, both, nb, first, n_win, n_a,
):
    """P0-3: _with_states/_behind_program runs via explicit shard_map with zero all-gather replication
    on P=4 (face & axis layouts, single- and multi-hop) and band_sums cleans up temp buffers on exit/error."""
    from dataclasses import dataclass
    from gw.forces import active, preparation as prep_mod
    from gw.wavefunction_bundle import psi_specs

    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(901 + 7 * nb + 3 * first + n_a)
    n_k, n_s, n_mu = 2, 1, 8
    by_band, by_point = psi_specs(layout)

    psi_nmu_np = _random(rng, n_k, nb, n_s, n_mu)
    psi_mun_np = np.moveaxis(psi_nmu_np, 1, 3).copy()
    psi_nmu_dev = jax.device_put(jnp.asarray(psi_nmu_np), NamedSharding(mesh, by_band))
    psi_mun_dev = (
        jax.device_put(jnp.asarray(psi_mun_np), NamedSharding(mesh, by_point))
        if both else None
    )

    mix_np = _random(rng, n_k, n_win, n_a)
    weight_np = rng.normal(size=(n_k, n_a))
    e_np = rng.normal(size=(n_k, n_a))
    states = active.States(first=first, mix=mix_np, weight=weight_np, energy=e_np)

    @dataclass(frozen=True)
    class _Slices:
        b4: int
        full: slice
        nb_full: int

    @dataclass(frozen=True)
    class _Parent:
        layout: str
        psi_nmu: object
        psi_mun: object
        enk: object
        occ: object

    @dataclass(frozen=True)
    class _Wfns:
        slices: _Slices
        green_parent: _Parent
        enk: object
        occ: object

    enk0 = jnp.zeros((n_k, nb), dtype=jnp.float64)
    occ0 = jnp.zeros((n_k, nb), dtype=jnp.float64)
    wfns0 = _Wfns(
        slices=_Slices(b4=nb, full=slice(0, nb), nb_full=nb),
        green_parent=_Parent(layout=layout, psi_nmu=psi_nmu_dev, psi_mun=psi_mun_dev, enk=enk0, occ=occ0),
        enk=enk0,
        occ=occ0,
    )

    prep = object.__new__(Preparation)
    prep.mesh = mesh
    prep.energy = np.zeros((n_k, nb), dtype=np.float64)
    prep.wfns = wfns0

    wfns_out, behind = prep._with_states(states)
    assert behind == nb
    more = -(-n_a // int(mesh.size)) * int(mesh.size)
    mix_pad = np.zeros((n_k, n_win, more), dtype=np.complex128)
    mix_pad[:, :, :n_a] = mix_np
    new_nmu_ref = np.einsum("kisn,kia->kasn", psi_nmu_np[:, first:first + n_win], mix_pad)
    ref_nmu = np.concatenate([psi_nmu_np, new_nmu_ref], axis=1)
    np.testing.assert_allclose(np.asarray(wfns_out.green_parent.psi_nmu), ref_nmu, atol=1e-12, rtol=1e-12)
    assert wfns_out.green_parent.psi_nmu.sharding.spec == by_band
    if both:
        ref_mun = np.moveaxis(ref_nmu, 1, 3)
        np.testing.assert_allclose(np.asarray(wfns_out.green_parent.psi_mun), ref_mun, atol=1e-12, rtol=1e-12)
        assert wfns_out.green_parent.psi_mun.sharding.spec == by_point
    else:
        assert wfns_out.green_parent.psi_mun is None

    # Verify compiled HLO has ZERO full-band all-gather (no Trap-1 P-fold replication).
    if layout == "face" and both:
        prog = prep_mod._behind_program(mesh, by_band, by_point, True, first, n_win)
        mix_dev = pw.everywhere(mix_pad, mesh)
        hlo = prog.lower(psi_nmu_dev, psi_mun_dev, mix_dev).compile().as_text()
        assert "all-gather" not in hlo, "Trap-1 regression: _behind_program must not emit all-gather"
        mix_dev.delete()

    # Verify band_sums deletes temporary wfns buffers in try/finally even when body raises.
    if layout == "face" and both and n_a == 3:
        captured = {}
        orig_with = prep._with_states

        def _spy_with(st):
            res, bh = orig_with(st)
            captured["wfns"] = res
            return res, bh

        prep._with_states = _spy_with
        prep.meta = NS()
        prep.config = NS()
        with monkeypatch.context() as mp:
            mp.setattr("gw.response_bank._bank_execution", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("boom")))
            with pytest.raises(RuntimeError, match="boom"):
                prep.band_sums([], 1, states=states)
        tmp_w = captured["wfns"]
        assert tmp_w.green_parent.psi_nmu.is_deleted()
        assert tmp_w.green_parent.psi_mun.is_deleted()
        assert tmp_w.enk.is_deleted() and tmp_w.occ.is_deleted()

    wfns_out.green_parent.psi_nmu.delete()
    if wfns_out.green_parent.psi_mun is not None:
        wfns_out.green_parent.psi_mun.delete()


def test_states_of_broadcasts_from_rank0_and_across_gap_guard(cpu_mesh_2x2, monkeypatch):
    """P0-4 + P2-2: States.of broadcasts (n_a, mix, weight, energy) from rank 0 when mesh is passed,
    and across_the_gap avoids 0/0 / inf on near-degenerate cross-gap eigenvalues."""
    from common import collectives
    from gw.forces import active

    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(912)
    n_k, n_w = 2, 4
    dm = np.zeros((n_k, n_w, n_w), dtype=np.complex128)
    for ik in range(n_k):
        dm[ik] = np.diag([-0.5, -0.5, 0.5, 0.5])
    u = np.broadcast_to(np.eye(n_w, dtype=np.complex128), (n_k, n_w, n_w)).copy()
    energy = np.array([[-1.0, -0.8, 0.6, 0.9], [-0.9, -0.7, 0.5, 1.0]])
    kernel = NS(first=0, rotation_first=0, rotation=u, density_matrix=dm)

    bcast_shapes = []
    real_bcast = collectives.broadcast_from_process

    def _spy_bcast(arr, *, mesh=None, **kw):
        bcast_shapes.append(tuple(np.shape(arr)))
        return real_bcast(arr, mesh=mesh, **kw)

    monkeypatch.setattr(collectives, "broadcast_from_process", _spy_bcast)
    st_mesh = active.States.of(kernel, energy, mesh=mesh)
    st_plain = active.States.of(kernel, energy)
    assert len(bcast_shapes) == 4  # n_a, mix, weight, state_e
    np.testing.assert_allclose(st_mesh.mix, st_plain.mix, atol=1e-14)
    np.testing.assert_allclose(st_mesh.weight, st_plain.weight, atol=1e-14)
    np.testing.assert_allclose(st_mesh.energy, st_plain.energy, atol=1e-14)

    e_cross = np.array([[-0.5, 0.0, 1.0e-6, 0.8]])  # band 1 (filled) & band 2 (empty) within _SAME_ENERGY=1e-4
    filled = np.array([True, True, False, False])
    between = _hermitian(rng, 1, 4, 4)
    rho = _hermitian(rng, 1, 4, 4)
    slope = _hermitian(rng, 1, 4, 4)
    u1 = np.eye(4, dtype=np.complex128)[None]
    mix_gap = active.across_the_gap(between, rho, slope, u1, e_cross, filled)
    assert np.all(np.isfinite(mix_gap))
    assert mix_gap[0, 1, 2] == 0.0 and mix_gap[0, 2, 1] == 0.0
    assert abs(mix_gap[0, 0, 3]) > 0.0


def test_m4_envelope_handoff_gate_release_and_swap_local(cpu_mesh_2x2, monkeypatch):
    """M4 Task 3.1: Preparation envelope cleanup, Closure envelope gate + duck-check, and _outer_slope swap."""
    from jax.sharding import Mesh
    from gw import band_tail_moments as btm
    from gw.forces import closure as clos_mod, energies, preparation as prep_mod

    mesh = cpu_mesh_2x2
    # 1. Preparation.release() frees distinct _envelope_set1 / _envelope_set0 / envelope cleanly without aliasing errors.
    p_rel = object.__new__(prep_mod.Preparation)
    p_rel.stacks, p_rel.local_functions = set(), None
    e0 = jnp.ones((2, 4), dtype=jnp.float64)
    e1 = jnp.full((2, 4), 2.0, dtype=jnp.float64)
    p_rel.envelope = p_rel._envelope_set0 = e0
    p_rel._envelope_set1 = e1
    p_rel.release()
    assert e0.is_deleted() and e1.is_deleted()
    assert p_rel.envelope is None and p_rel._envelope_set0 is None and p_rel._envelope_set1 is None

    # 2. Closure._resolve_envelope verifies agreement, avoids P=1 alias double-free, and fires GATE on mismatch.
    assert not clos_mod._accepts_kwarg(lambda a, b: None, "with_envelope")
    assert clos_mod._accepts_kwarg(lambda a, b, with_envelope=False: None, "with_envelope")
    p1_mesh = Mesh(np.array(jax.devices()[:1]).reshape(1, 1), ("x", "y"))
    b_sample = jnp.asarray([[[1.0, 2.0], [3.0, 4.0], [0.5, 1.5]]], dtype=jnp.float64)
    env_exact = btm._envelope_weights(b_sample)
    clos_p1 = object.__new__(clos_mod.Closure)
    clos_p1.prep = NS(mesh=p1_mesh, envelope=env_exact)
    clos_p1.b = clos_p1.c = clos_p1.local = None
    env_used = clos_p1._resolve_envelope(b_sample)
    np.testing.assert_allclose(np.asarray(env_used), np.asarray(env_exact))
    np.testing.assert_allclose(np.asarray(clos_p1.envelope), np.asarray(env_exact))
    clos_p1.release()
    assert not env_exact.is_deleted(), "P=1 Closure.release() must not free aliased prep.envelope"
    assert clos_p1.envelope is None

    # Negative controls: value mismatch and shape mismatch fire GATE forces_closure_envelope.
    clos_p1.prep = NS(mesh=p1_mesh, envelope=env_exact + 1.0e-5)
    with pytest.raises(ValueError, match="GATE forces_closure_envelope"):
        clos_p1._resolve_envelope(b_sample)
    clos_p1.prep = NS(mesh=p1_mesh, envelope=jnp.ones((2, 2), dtype=jnp.float64))
    with pytest.raises(ValueError, match="GATE forces_closure_envelope"):
        clos_p1._resolve_envelope(b_sample)

    # Also test 2x2 mesh Closure._resolve_envelope + release.
    clos = object.__new__(clos_mod.Closure)
    b_4 = jnp.tile(b_sample, (4, 1, 1))
    env_4 = btm._envelope_weights(b_4)
    clos.prep = NS(mesh=mesh, envelope=env_4)
    clos.b = clos._by_atom(b_4)
    clos.c = clos._by_atom(jnp.ones((4, 3, 1, 1, 3, 3), dtype=jnp.float64))
    clos.local = clos._by_atom(jnp.ones((4, 2, 2), dtype=jnp.float64))
    clos._resolve_envelope(b_4)
    clos.release()
    assert not env_4.is_deleted()
    assert clos.envelope is None and clos.local is None

    # 3. _outer_slope swap_local swaps BOTH clos.local and clos.envelope without deleting prep._envelope_set1.
    env_s0 = jnp.ones((4, 2), dtype=jnp.float64)
    env_s1 = jnp.full((4, 2), 3.0, dtype=jnp.float64)
    loc_s1 = jnp.full((4, 2, 2), 5.0, dtype=jnp.float64)
    orig_local = clos._by_atom(jnp.ones((4, 2, 2), dtype=jnp.float64))
    orig_env = clos._by_atom(jnp.copy(env_s0))
    seen_in_clos = {}

    class _StubClos:
        def __init__(self):
            self.prep = NS(mesh=mesh)
            self.crystal = NS(atoms=NS(tag="a0"))
            self.local = orig_local
            self.envelope = orig_env
            self.b = clos._by_atom(jnp.ones((4, 3, 2), dtype=jnp.float64))

        def _by_atom(self, own):
            return clos._by_atom(own)

        def __call__(self, pulls, row, orbitals, weight, **kw):
            seen_in_clos["local"] = np.asarray(self.local).copy()
            seen_in_clos["envelope"] = np.asarray(self.envelope).copy()
            z_r = jnp.zeros_like(orbitals.rows)
            return z_r, z_r, np.zeros(1), np.zeros((1, 3))

    stub_clos = _StubClos()
    orb = pw.Orbitals(
        _rows(np.ones((1, 4, 2), complex), mesh),
        _face(np.ones((1, 4, 4), complex), mesh),
        np.zeros((1, 4)), 0, 4,
    )
    outer = bands.Outer(orb, mesh)
    prep_stub = NS(
        mesh=mesh, lap=lambda *_a: None,
        _atoms_set1=stub_clos.crystal.atoms,
        _local_functions_set0=None, _local_functions_set1=loc_s1, local_functions=None,
        _envelope_set1=env_s1,
    )
    work_stub = NS(prep=prep_stub, field=NS(rest=lambda: None), closure=stub_clos)
    back_stub = NS(add=lambda *_a, **_kw: None, mixing=jnp.zeros((1, 1)))
    energies._outer_slope(work_stub, [], None, None, 4, outer, np.ones((1, 4)), back_stub, release_z=False)
    np.testing.assert_allclose(seen_in_clos["envelope"], np.full((4, 2), 3.0))
    np.testing.assert_allclose(seen_in_clos["local"], np.full((4, 2, 2), 15.0))
    assert stub_clos.local is orig_local and stub_clos.envelope is orig_env
    assert not env_s1.is_deleted() and not orig_env.is_deleted() and not orig_local.is_deleted()


def test_m4_tail_moments_gate_picks_and_early_release(cpu_mesh_2x2, monkeypatch, caplog):
    """M4 Tasks 3.2 & 3.4: GATE forces_tail_moments on NaN, sequence_picks logging, and pre-closing release."""
    import logging
    from gw.forces import energies, matrices, preparation as prep_mod

    mesh = cpu_mesh_2x2
    n_mu = 4

    def _make_prep_and_work():
        eye_f = _face(np.eye(n_mu, dtype=np.complex128)[None], mesh)
        prep = object.__new__(prep_mod.Preparation)
        prep.mesh = mesh
        prep.n_q, prep.n_mu, prep.g_s = 1, n_mu, 2.0
        prep.real = np.array([False])
        prep.q_weight = np.array([1.0])
        prep.levels = NS(edge_ry=1.0, top_ry=0.0, n_stored=2)
        prep.energy = np.array([[-0.5, 0.5]])
        prep.n_occ = 1
        prep.carriers = None
        prep.device_budget = 1e10
        prep.stacks = set()
        prep.receipt = {}
        prep.roomy = lambda *_a, **_kw: True
        prep.short = lambda *_a, **_kw: False
        prep.blocks = lambda n, _r, _h: [np.arange(n)] if n else []
        prep.frame = NS(get=lambda _r, _rows: eye_f)
        prep.closure = NS(get=lambda _r, _rows: eye_f)
        prep.stored = NS(get=lambda _r, _rows: eye_f)
        prep.run = lambda stage, ops, *tbls, **kw: stage(None, ops, *tbls, **kw)
        rule = NS(nu=np.array([0.5]), weight=np.array([0.2]), tau=np.array([0.1]), static=np.array([1.0]))
        return prep, NS(prep=prep, rule=rule), eye_f

    # 1. Non-finite tail_stage output raises GATE forces_tail_moments.
    prep1, work1, eye1 = _make_prep_and_work()
    nan_f = _face(np.full((1, n_mu, n_mu), np.nan + 0j), mesh)
    chi_stub1 = NS(mixed=lambda c, rows: [eye1] * len(c))
    with monkeypatch.context() as mp:
        mp.setattr(matrices, "tail_stage", lambda _ops, _in, **_kw: {
            "trial": [nan_f, eye1, eye1, eye1, eye1],
            "t": [eye1, eye1],
            "occupied": [eye1] * 5,
            "choice": (np.array([1.0]), np.array([1.0]), np.array([0.0])),
        })
        with pytest.raises(ValueError, match="GATE forces_tail_moments"):
            energies._screen(work1, chi_stub1, np.ones((1, 5)))

    # 2. Sequence picks recorded + warning logged when >0 or -1, and trial/occupied freed BEFORE closing_stage!
    prep2, work2, eye2 = _make_prep_and_work()
    chi_stub2 = NS(mixed=lambda c, rows: [eye2] * len(c))
    owned_trial = [_face(np.eye(n_mu, dtype=np.complex128)[None] * (k + 1), mesh) for k in range(5)]
    owned_occ = [_face(np.eye(n_mu, dtype=np.complex128)[None] * (k + 6), mesh) for k in range(5)]
    owned_t0 = [_face(np.eye(n_mu, dtype=np.complex128)[None] * (k + 11), mesh) for k in range(2)]
    closing_saw = {}

    def _spy_closing(_ops, operands, **_kw):
        closing_saw["trial_deleted"] = all(x.is_deleted() for x in owned_trial)
        closing_saw["occ_deleted"] = all(x.is_deleted() for x in owned_occ)
        closing_saw["t0_alive"] = all(not x.is_deleted() for x in owned_t0)
        return [_face(np.eye(n_mu, dtype=np.complex128)[None], mesh) for _ in range(4)]

    with monkeypatch.context() as mp:
        mp.setattr(matrices, "FOLLOW_TRIAL", False)
        mp.setattr(matrices, "tail_stage", lambda _ops, _in, **_kw: {
            "trial": list(owned_trial), "t": list(owned_t0), "occupied": list(owned_occ),
            "choice": (np.array([1.0]), np.array([1.0]), np.array([0.0])),
            "picks": {"clip": np.array([0]), "regular": np.array([2])},
        })
        mp.setattr(matrices, "frequency_stage", lambda _ops, _in, **_kw: {
            "value": _face(np.eye(n_mu, dtype=np.complex128)[None], mesh),
            "k_bar": _face(np.eye(n_mu, dtype=np.complex128)[None], mesh),
            "pull": [_face(np.eye(n_mu, dtype=np.complex128)[None], mesh) for _ in range(5)],
        })
        mp.setattr(matrices, "closing_stage", _spy_closing)
        with caplog.at_level(logging.WARNING):
            _, z, _, pulls = energies._screen(work2, chi_stub2, np.ones((1, 5)))
        z.release()
        pulls.release()

    assert prep2.receipt["sequence_picks"] == {"clip": [0], "regular": [2]}
    assert any("sequence fallback regular" in rec.message for rec in caplog.records)
    assert closing_saw == {"trial_deleted": True, "occ_deleted": True, "t0_alive": True}
    assert all(x.is_deleted() for x in owned_t0)


def test_m4_convolution_and_band_tail_samples_compile_hygiene(cpu_mesh_2x2):
    """M4 Task 3.5: _convolution_program weight changes and band_tail_samples traced tables reuse compiles."""
    from jax.sharding import NamedSharding, PartitionSpec as P
    from gw import band_tail_algebra as algebra, band_tail_samples as bts
    from solvers.moment_tail import local_ops

    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(404)
    # 1. _convolution_program shares ONE cache entry across distinct float weights/signs.
    k = np.array([[0.0, 0.0, 0.0]])
    g = np.array([[i, j, 0] for i in (-1, 0, 1) for j in (-1, 0, 1)])[None]
    live = np.ones((1, 9), bool)
    spheres = pw.Spheres((9, 9, 1), (1, 1, 1), k, np.arange(1), g, live, spins=1)
    conv = pw.Convolution(spheres, k, g, live, mesh)
    a = _rows(_random(rng, 1, 4, 9), mesh)
    v = _rows(_random(rng, 1, 4, 9), mesh)
    pw._convolution_program.cache_clear()
    t1, y1 = conv([a], [v], [v], ((0, 0, 0, 1.0),))
    hits0 = pw._convolution_program.cache_info()
    t2, y2 = conv([a], [v], [v], ((0, 0, 0, -2.5),))
    hits1 = pw._convolution_program.cache_info()
    assert hits1.misses == hits0.misses and hits1.hits == hits0.hits + 1
    np.testing.assert_allclose(np.asarray(t2[0]), -2.5 * np.asarray(t1[0]), rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(np.asarray(y2[0]), -2.5 * np.asarray(y1[0]), rtol=1e-13, atol=1e-13)

    # 2. band_tail_samples: traced tables match legacy tuples & avoid _local_program recompiles on cutoff/window shifts.
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    b, n_mat = 2, 8
    edge = 2.5
    draw = lambda *sh: rng.standard_normal(sh) + 1j * rng.standard_normal(sh)
    dag = lambda x: np.conj(np.swapaxes(x, 1, 2))
    a_m = draw(b, n_mat, 2 * n_mat)
    h = np.linalg.cholesky(a_m @ dag(a_m) / n_mat)
    x_e, low_m = 1.0 + rng.gamma(2.0, 0.5, 100), draw(b, n_mat, 20)
    f_m = draw(b, n_mat, 100) * np.exp(-0.3 * x_e) / 8.0
    closure = [((f_m * (edge * x_e) ** p) @ dag(f_m) + dag(h) @ (low_m @ dag(low_m)) * 0.02**p @ h) for p in range(5)]
    stored = [(low_m @ dag(low_m)) * 0.02**p for p in range(5)]
    v_mat = h @ dag(h)

    rule1, rule2 = bts.sample_rule(60.0, 2.5), bts.sample_rule(90.0, 3.5)
    for five in (False, True):
        algebra._local_program.cache_clear()
        nodes1 = tuple(float(u) / edge for u in rule1.nodes)
        nodes2 = tuple(float(u) / edge for u in rule2.nodes)
        between = [(low_m / (0.02 + 0.5 * u**2)) @ dag(low_m) * 0.01 for u in nodes1]
        ops_raw = [*closure[:4], *stored[:4], h, v_mat, *((closure[4], stored[4]) if five else ()), *between]
        ops_dev = [jax.device_put(jnp.asarray(x), face) for x in ops_raw]
        want = bts.samples_stage(
            local_ops(), [jnp.asarray(x) for x in ops_raw], n_sets=1, g_s=2.0, edge=edge, first=0.8,
            nodes=nodes1, weights=tuple(tuple(float(c) for c in r) for r in rule1.weights), with_v=True,
        )
        t1 = bts.samples_tables(nodes1, rule1.weights, b, mesh)
        got1 = algebra.run_stage(
            bts.samples_stage, mesh, list(ops_dev), *t1,
            whole=True, n_sets=1, g_s=2.0, edge=edge, first=0.8, with_v=True,
        )
        for x, y in zip(jax.tree.leaves(want), jax.tree.leaves(got1)):
            np.testing.assert_allclose(np.asarray(y), np.asarray(x), atol=1e-9 * max(np.abs(np.asarray(x)).max(), 1e-30))
        ci1 = algebra._local_program.cache_info()
        t2 = bts.samples_tables(nodes2, rule2.weights, b, mesh)
        algebra.run_stage(
            bts.samples_stage, mesh, list(ops_dev), *t2,
            whole=True, n_sets=1, g_s=2.0, edge=edge + 0.4, first=0.9, with_v=True,
        )
        ci2 = algebra._local_program.cache_info()
        assert ci2.misses == ci1.misses and ci2.hits == ci1.hits + 1

    # 3. linear_stage with poles2 (n_low=2) & 5 moments: traced tables match legacy tuples with 0 extra compiles.
    algebra._local_program.cache_clear()
    y_hi = 0.2 * draw(15, n_mat)
    w_hi = (6.0 / 13.605693) * 50.0 ** rng.random(15)
    y_lo = 0.2 * draw(2, n_mat)
    w_lo = np.array([1.5, 3.0]) / 13.605693

    def _samp(rule, u):
        return (np.einsum("jm,j,jn->mn", y_hi, w_hi**2 / (w_hi**2 + u**2), y_hi.conj())
                + np.einsum("jm,j,jn->mn", y_lo, w_lo**2 / (w_lo**2 + u**2), y_lo.conj()))

    parts1 = np.einsum("pa,amn->pmn", rule1.weights, np.stack([_samp(rule1, u) for u in rule1.nodes]))
    c_win = draw(30, n_mat)
    x_win = 1.2 * edge * (1.0 + 2.0 * rng.random(30))
    win_m = [np.einsum("im,i,in->mn", c_win, (x_win / edge) ** p, c_win.conj()) for p in range(5)]
    b_mod = np.concatenate([y_lo, y_hi[:2]]).T * np.concatenate([w_lo, w_hi[:2]])[None]
    p2_arr = np.broadcast_to((np.concatenate([w_lo, w_hi[:2]]) ** 2)[None], (b, 4))
    lin_ops = [h, np.broadcast_to(np.eye(n_mat, dtype=np.complex128)[None], (b, n_mat, n_mat)),
               np.broadcast_to(b_mod[None], (b, n_mat, 4)),
               *(np.broadcast_to(d[None], (b, n_mat, n_mat)) for d in parts1),
               *(np.broadcast_to(m[None], (b, n_mat, n_mat)) for m in win_m)]
    poles1 = tuple(float(g_p) / edge for g_p in rule1.energies)
    poles2_t = tuple(float(g_p) / (edge + 0.3) for g_p in rule2.energies)
    nodes1 = tuple(float(u) / edge for u in rule1.nodes)
    nodes2 = tuple(float(u) / (edge + 0.3) for u in rule2.nodes)
    ceil1 = 5.0 / 13.605693
    want_lin = bts.linear_stage(
        local_ops(), [jnp.asarray(x) for x in lin_ops], jnp.asarray(p2_arr),
        edge=edge, first=1.2, poles=poles1,
        weights=tuple(tuple(float(c) for c in r) for r in rule1.weights), nodes=nodes1, ceiling=ceil1,
    )
    lin_dev = [jax.device_put(jnp.asarray(x), face) for x in lin_ops]
    p2_dev = jax.device_put(jnp.asarray(p2_arr), rep)
    lt1 = bts.linear_tables(poles1, poles2=p2_dev, weights=rule1.weights, nodes=nodes1, n_q=b, mesh=mesh)
    got_lin1 = algebra.run_stage(
        bts.linear_stage, mesh, list(lin_dev), *lt1, whole=True, edge=edge, first=1.2, ceiling=ceil1,
    )
    for x, y in zip(jax.tree.leaves(want_lin), jax.tree.leaves(got_lin1)):
        np.testing.assert_allclose(np.asarray(y), np.asarray(x), atol=1e-8 * max(np.abs(np.asarray(x)).max(), 1e-30))
    lci1 = algebra._local_program.cache_info()
    lt2 = bts.linear_tables(poles2_t, poles2=p2_dev, weights=rule2.weights, nodes=nodes2, n_q=b, mesh=mesh)
    algebra.run_stage(
        bts.linear_stage, mesh, list(lin_dev), *lt2, whole=True, edge=edge + 0.3, first=1.3, ceiling=ceil1 + 0.05,
    )
    lci2 = algebra._local_program.cache_info()
    assert lci2.misses == lci1.misses and lci2.hits == lci1.hits + 1
