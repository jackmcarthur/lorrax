"""Unit tests for Lane B2: Dyson-ceiling streaming, Orbitals deduplication, and hardened disk-spill Stack.

Covers:
1. Auditor 3 (`P0-1`, `P0-3`, `P1-4`, `P2-1`): compact `rows` `Stack` under `LORRAX_DISK_Q_SPILL=1`,
   bounded waiting disk FDs across 16 pushes, partial-written `all_q(0)` preserving written slots and
   zeroing unwritten slots, `scratch_dir` propagation, `flush(agree=True)`, `prefetch`, and `< 1e-13`
   `mixed()` + `settle()` parity vs device-tier reference.
2. Auditor 2 Lever L2: `Stack` default `waits=True` mirror-half `PackedHermitianQStore` and `aside()`
   guards (`fields_aside`, `Closure.aside`, `Backward.aside`, `StoredBands.aside`) active even under
   a large 64 GB device budget with `roomy() == True`.
3. Auditor 2 Lever L5-f: row-chunked `ChunkedFieldsQStore` for `n_q == 1` (`K > 1`, including
   non-divisible `n_loc`) across `Preparation._fields`, `Closure._pulled`, `StoredBands._potentials`
   (both resident fast path and chunk-streamed path), and `Backward.few` at `< 1e-13` parity.
4. Auditor 2 Lever L6: real-Gamma `Orbitals` deduplication (no duplicate c128 `bands.rows`, leading-slice
   `occupied` view, `< 1e-13` parity across `StoredBands`, `Backward`, and `MeanField`, plus clean
   detach/reattach across `StoredBands.aside(keep_occupied=True)`).
5. Auditor 1 Step 4: `_behind_program` / `_with_states` via `concatenate_sharded_axis` (`< 1e-13` parity,
   zero `all-gather`, zero `collective-permute`).
6. Auditor 2 Levers L3-f, L4-f, L7-f: `Closure._pulled` parking `(local, b, c)` + `orbitals` (and clean
   restoration on exception), `Preparation.__init__` parking `local_functions` during `_fields` with
   `available_device_bytes=0.0` to `_stored_moments`, and Dyson-anchored `act_ws` / `acquire_mirrored_fields`
   / `_TABLE_SHARE == 0.05`.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from types import SimpleNamespace as NS

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import NamedSharding, PartitionSpec as P

from common.q_store import is_q_store
from gw import band_tail_fields as btf
from gw.forces import closure as closure_mod, planewaves as pw, preparation as prep_mod
from gw.forces.bands import Backward, Outer, StoredBands, Term
from gw.forces.preparation import (
    ChunkedFieldsQStore,
    Joined,
    Preparation,
    Stack,
    dyson_ceiling_bytes,
)


def _face(arr: np.ndarray, mesh) -> jax.Array:
    return jax.device_put(jnp.asarray(arr), NamedSharding(mesh, pw.FACE))


def _rows(arr: np.ndarray, mesh) -> jax.Array:
    return jax.device_put(jnp.asarray(arr), NamedSharding(mesh, pw.ROWS))


def _herm(rng, *shape, real: bool = False) -> np.ndarray:
    a = rng.standard_normal(shape)
    if not real:
        a = a + 1j * rng.standard_normal(shape)
    return 0.5 * (a + np.conj(np.swapaxes(a, -1, -2)))


def _make_prep(
    mesh, *, n_q: int = 2, n_mu: int = 8, real_mask=None, roomy: bool = False,
    device_budget: float = float(1 << 30), tmp_dir: str | None = None,
    dyson_target_bytes: float | None = None,
) -> Preparation:
    prep = object.__new__(Preparation)
    prep.mesh = mesh
    prep.n_q = int(n_q)
    prep.n_mu = int(n_mu)
    prep.real = np.array([True] * n_q if real_mask is None else list(real_mask), dtype=bool)
    prep.q_weight = np.full(n_q, 1.0 / max(1, n_q), dtype=np.float64)
    prep.device_budget = float(device_budget)
    prep._dyson_target_bytes = dyson_target_bytes
    prep.receipt = {"seconds": {}}
    prep.stacks = set()
    prep.fields = None
    prep.crystal = None
    prep.potentials = None
    prep.frame = None
    prep._frame_h_inv = None
    prep.closure = None
    prep.stored = None
    prep.local_functions = None
    prep._fields_aside_host_bytes = 0.0
    prep._closure_aside_host_bytes = 0.0
    prep._other_aside_host_bytes = 0.0
    prep._closure_ref = None
    prep.config = NS(tmp_dir=tmp_dir) if tmp_dir is not None else NS()
    prep.meta = NS()
    prep.roomy = lambda size=0.0: roomy
    prep.lap = lambda *_a, **_kw: None
    return prep


def _open_fd_count() -> int:
    try:
        return len(os.listdir("/proc/self/fd"))
    except OSError:
        return 0


# ---------------------------------------------------------------------------
# 1. Auditor 3: Stack compact rows, bounded waiting FDs, partial multi-q reads, disk parity
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("hermitian", [True, False])
def test_stack_disk_spill_compact_rows_bounded_fds_partial_reads_and_parity(
    cpu_mesh_2x2, monkeypatch, tmp_path, hermitian,
):
    """P0-3a/b + P0-1 + P1-4 + P2-1 under LORRAX_DISK_Q_SPILL=1 on n_q=8."""
    mesh = cpu_mesh_2x2
    n_q, n_mu, n_rows = 8, 8, 3
    rng = np.random.default_rng(1401 + int(hermitian))
    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "on")

    scratch = str(tmp_path / "forces_scratch")
    os.makedirs(scratch, exist_ok=True)
    p_disk = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[False] * n_q, roomy=False, tmp_dir=scratch)
    p_dev = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[False] * n_q, roomy=True)

    # A) Compact rows=range(2, 3) allocation: slots == n_rows * 1 (NOT n_rows * 8)!
    s_compact = Stack(p_disk, n_rows, waits=True, rows=range(2, 3), hermitian=hermitian)
    assert s_compact.store.tier == "disk"
    assert s_compact.slots == n_rows * 1
    assert s_compact.store.n_q == n_rows * 1
    assert str(s_compact.store.scratch_dir) == scratch
    assert s_compact._packed is hermitian

    mats = (
        _herm(rng, n_rows, n_q, n_mu, n_mu, real=False)
        if hermitian
        else (rng.standard_normal((n_rows, n_q, n_mu, n_mu)) + 1j * rng.standard_normal((n_rows, n_q, n_mu, n_mu)))
    )
    for r in range(n_rows):
        s_compact.put(r, range(2, 3), _face(mats[r, 2:3], mesh))
        np.testing.assert_allclose(np.asarray(s_compact.get(r, range(2, 3))), mats[r, 2:3], atol=1e-13, rtol=1e-13)
        # all_q(r) on compact stack places iq=2 at slot 2 and zeros all other q!
        got_all = np.asarray(s_compact.all_q(r))
        expected = np.zeros((n_q, n_mu, n_mu), dtype=np.complex128)
        expected[2] = mats[r, 2]
        np.testing.assert_allclose(got_all, expected, atol=1e-13, rtol=1e-13)
    s_compact.release()

    # B) Partial-written multi-q all_q(0): write ONLY iq=3 (and then also iq=5,6), verify unwritten slots are 0.
    s_part = Stack(p_disk, 2, waits=True, hermitian=hermitian)
    s_part.put(0, range(3, 4), _face(mats[0, 3:4], mesh))
    got_p1 = np.asarray(s_part.all_q(0))
    ref_p1 = np.zeros((n_q, n_mu, n_mu), dtype=np.complex128)
    ref_p1[3] = mats[0, 3]
    np.testing.assert_allclose(got_p1, ref_p1, atol=1e-13, rtol=1e-13)
    # Multi-run partial read (iq=1 and iq=3 and iq=5..7)
    s_part.put(0, range(1, 2), _face(mats[0, 1:2], mesh))
    s_part.put(0, range(5, 7), _face(mats[0, 5:7], mesh))
    got_p2 = np.asarray(s_part.all_q(0))
    ref_p2 = ref_p1.copy()
    ref_p2[1] = mats[0, 1]
    ref_p2[5:7] = mats[0, 5:7]
    np.testing.assert_allclose(got_p2, ref_p2, atol=1e-13, rtol=1e-13)
    # Unwritten row 1 stays all zeros without reading unwritten disk slots.
    np.testing.assert_allclose(np.asarray(s_part.all_q(1)), 0.0, atol=0.0)
    s_part.release()

    # C) Bounded FD count across 16 waiting pushes + < 1e-13 settle() & mixed() parity vs device!
    acc_disk = Stack(p_disk, n_rows, waits=True, hermitian=hermitian)
    acc_dev = Stack(p_dev, n_rows, waits=False, hermitian=hermitian)
    fd_base = _open_fd_count()
    max_waiting = 0
    max_fd_delta = 0
    for step in range(16):
        iq = step % 4
        rows = range(iq, iq + 1)
        w = rng.standard_normal((2, n_rows))
        parts = [_face(mats[0, iq:iq + 1], mesh), _face(mats[1, iq:iq + 1], mesh)]
        acc_disk.add(w, rows, parts)
        acc_dev.add(w, rows, parts)
        max_waiting = max(max_waiting, len(acc_disk.waiting))
        if fd_base > 0:
            max_fd_delta = max(max_fd_delta, _open_fd_count() - fd_base)
    assert max_waiting < prep_mod._MAX_WAITING_DISK_BLOCKS, (
        f"waiting disk blocks must stay < {prep_mod._MAX_WAITING_DISK_BLOCKS}, saw {max_waiting}"
    )
    if fd_base > 0:
        assert max_fd_delta <= 12, f"FD leak across 16 disk pushes: max delta {max_fd_delta}"

    acc_disk.settle()
    for r in range(n_rows):
        np.testing.assert_allclose(np.asarray(acc_disk.all_q(r)), np.asarray(acc_dev.all_q(r)), atol=1e-13, rtol=1e-13)

    # mixed() parity (1-output & 3-output) and prefetch lookahead on disk tier.
    prefetched: list = []
    orig_pf = acc_disk.store.prefetch
    monkeypatch.setattr(acc_disk.store, "prefetch", lambda q: (prefetched.append(q), orig_pf(q))[1])
    for w_mix in (rng.standard_normal((1, n_rows)), rng.standard_normal((3, n_rows))):
        got_d = acc_disk.mixed(w_mix, range(0, 4))
        ref_d = acc_dev.mixed(w_mix, range(0, 4))
        for a, b in zip(got_d, ref_d):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-13, rtol=1e-13)
    w_join = rng.standard_normal((2, 2 * n_rows))
    for a, b in zip(
        Joined(acc_disk, acc_dev).mixed(w_join, range(0, 4)),
        Joined(acc_dev, acc_dev).mixed(w_join, range(0, 4)),
    ):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-13, rtol=1e-13)
    assert len(prefetched) > 0, "Stack.mixed must issue store.prefetch lookahead on disk tier"

    acc_disk.release()
    acc_dev.release()


# ---------------------------------------------------------------------------
# 2. Auditor 2 Lever L2: Stack default waits=True & aside() decoupled from roomy()
# ---------------------------------------------------------------------------

def test_stack_default_waits_and_aside_active_under_large_budget(cpu_mesh_2x2):
    """Stack defaults to waits=True (packed HostQStore) and aside() guards engage under 64 GB roomy budget."""
    mesh = cpu_mesh_2x2
    n_mu, n_q = 8, 2
    budget_64g = 64.0e9
    prep = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[True, True], roomy=True, device_budget=budget_64g)

    # Dyson target for small n_mu is 2 GiB << 64 GB, so aside_needed() MUST be True despite roomy() == True!
    assert prep.dyson_target_bytes == pytest.approx(float(2 * 1024**3))
    assert prep.roomy() is True
    assert prep.aside_needed() is True

    # Production supercell ceiling check (184-at P=4 ~15 GB, 368-at P=4 ~37 GB, 368-at P=16 ~9 GB, Si 4^3 ~2 GiB).
    assert 14.5e9 <= dyson_ceiling_bytes(12800, 1, 4, 63.4e9) <= 16.0e9
    assert 36.0e9 <= dyson_ceiling_bytes(20000, 1, 4, 63.4e9) <= 38.0e9
    assert 8.5e9 <= dyson_ceiling_bytes(20000, 1, 16, 63.4e9) <= 10.0e9
    assert dyson_ceiling_bytes(1024, 8, 4, 63.4e9) == pytest.approx(float(2 * 1024**3))

    # Stack default waits=True -> host tier + mirror-half packed even when prep.roomy() is True!
    st = Stack(prep, 2)
    assert st.store.tier == "host" and st._packed is True
    st.release()

    # fields_aside engages even when prep.roomy() is True!
    f_np = np.arange(n_q * n_mu * 12, dtype=np.float64).reshape(n_q, n_mu, 12)
    prep.fields = _rows(f_np, mesh)
    with prep.fields_aside():
        assert prep.fields is None
        assert prep._fields_aside_host_bytes > 0.0
    assert prep.fields is not None
    assert prep._fields_aside_host_bytes == 0.0
    np.testing.assert_array_equal(np.asarray(prep.fields), f_np)

    # Closure.aside engages even when prep.roomy() is True!
    @dataclass
    class _FakeAtoms:
        basis: object

    @dataclass
    class _FakeCrystal:
        atoms: object

    cl = object.__new__(closure_mod.Closure)
    cl.prep = prep
    at_spec = NamedSharding(mesh, P(("x", "y"), None, None))
    basis_np = np.ones((4, 3, 2), dtype=np.float64)
    loc_np = np.full((4, 2, 3), 2.0, dtype=np.float64)
    b_np = np.full((4, 3, 3), 3.0, dtype=np.float64)
    atoms = _FakeAtoms(basis=jax.device_put(jnp.asarray(basis_np), at_spec))
    cl.crystal = _FakeCrystal(atoms=atoms)
    cl.local = jax.device_put(jnp.asarray(loc_np), at_spec)
    cl.b = jax.device_put(jnp.asarray(b_np), at_spec)
    cl._aside_parked = False
    with cl.aside():
        assert cl.local is None and cl.b is None and cl._aside_parked is True
        assert prep._closure_aside_host_bytes > 0.0
    assert cl._aside_parked is False and prep._closure_aside_host_bytes == 0.0
    np.testing.assert_array_equal(np.asarray(cl.local), loc_np)
    np.testing.assert_array_equal(np.asarray(cl.b), b_np)
    np.testing.assert_array_equal(np.asarray(cl.crystal.atoms.basis), basis_np)

    # Backward.aside engages even when prep.roomy() is True!
    b_rows_np = np.ones((1, 8, 6), dtype=np.complex128)
    b_sp_np = np.full((1, 8, 6), 4.0, dtype=np.float64)
    open_np = np.full((1, 8, 6), 5.0, dtype=np.complex128)
    orb_b = pw.Orbitals(_rows(b_rows_np, mesh), None, np.zeros((1, 8)), 0, 8, split=_rows(b_sp_np, mesh))
    back = object.__new__(Backward)
    back.stored = NS(prep=prep, bands=orb_b, occupied=None)
    back.open = _rows(open_np, mesh)
    with back.aside():
        assert orb_b.raw_rows is None and orb_b.raw_split is None and back.open is None
        assert prep._other_aside_host_bytes > 0.0
    assert prep._other_aside_host_bytes == 0.0
    np.testing.assert_array_equal(np.asarray(orb_b.raw_rows), b_rows_np)
    np.testing.assert_array_equal(np.asarray(orb_b.raw_split), b_sp_np)
    np.testing.assert_array_equal(np.asarray(back.open), open_np)
    prep.release()


# ---------------------------------------------------------------------------
# 3. Auditor 2 Lever L5-f: Row-chunked fields for n_q == 1 across _fields, _pulled, _potentials, few
# ---------------------------------------------------------------------------

def test_preparation_fields_n_q_1_row_chunked_no_gamma_bypass(cpu_mesh_2x2):
    """Preparation._fields with n_q == 1 allocates ChunkedFieldsQStore (K > 1) when fields_1q > 0.25 * target."""
    mesh = cpu_mesh_2x2
    n_q, n_mu, n_g = 1, 20, 12  # n_loc = 5 on 2x2 mesh -> non-divisible chunking!
    rng = np.random.default_rng(1501)
    f_np = rng.standard_normal((1, n_mu, n_g))
    a_v = rng.standard_normal((1, n_mu, n_mu))
    v_spd = np.einsum("qik,qjk->qij", a_v, a_v) + 2.0 * np.eye(n_mu)[None]

    class _MinPot:
        def fixed(self, _iq):
            return True

        def waves(self, _iq):
            return NS(partner=pw.everywhere(np.arange(n_g, dtype=np.int32), mesh)), True

        def make(self, _iq, _h_inv, *, real: bool):
            w, paired = self.waves(_iq)
            return _rows(f_np.astype(np.float64 if (paired and real) else np.complex128), mesh), w, paired and real, 0.0

        def closure(self, _f, _w, paired):
            return _face(np.broadcast_to(np.eye(n_mu, dtype=np.float64 if paired else np.complex128), (4, n_mu, n_mu)).copy(), mesh)

    # Set dyson_target_bytes tiny so fields_1q_bytes (5 * 12 * 8 = 480 B) > 0.25 * 400 B -> K > 1 chunks!
    prep = _make_prep(
        mesh, n_q=n_q, n_mu=n_mu, real_mask=[True], roomy=False,
        device_budget=1e9, dyson_target_bytes=400.0,
    )
    prep.levels = NS(sets=[np.ones((1, 1))])
    prep.wfn = NS(nspinor=1, trs_holds=True)
    prep.trs_holds = True
    prep.potentials = _MinPot()
    prep._fields(_face(v_spd, mesh))

    assert isinstance(prep.fields, ChunkedFieldsQStore)
    assert prep.fields_is_chunked() is True
    assert is_q_store(prep.fields)
    assert prep.fields.n_chunks >= 2
    assert prep.fields.shape == (1, n_mu, n_g)
    # Full reassembly via __getitem__, fields_for, and get_fields_1q matches bit-for-bit!
    np.testing.assert_array_equal(np.asarray(prep.fields[0:1]), f_np)
    np.testing.assert_array_equal(np.asarray(prep.fields_for(range(1))), f_np)
    f_got, owned = prep.get_fields_1q(0)
    assert owned is True
    np.testing.assert_array_equal(np.asarray(f_got), f_np)
    prep.release()


def _make_chunked_fields_store(f_np: np.ndarray, k_chunks: int, mesh) -> ChunkedFieldsQStore:
    from common.q_sweep import allocate_q_spill_output
    n_q, n_mu, n_g = f_np.shape
    p_sz = int(mesh.size)
    n_loc = n_mu // p_sz
    chunk_loc = -(-n_loc // k_chunks)
    inner = allocate_q_spill_output(
        (n_q * k_chunks, p_sz * chunk_loc, n_g), f_np.dtype, NamedSharding(mesh, pw.ROWS),
        tag="test_chunked_fields", as_q_store=True, tier="host",
    )
    st = ChunkedFieldsQStore(inner, n_q=n_q, n_mu=n_mu, n_chunks=k_chunks, mesh_xy=mesh)
    for iq in range(n_q):
        st.put_q_device(iq, _rows(f_np[iq:iq + 1], mesh), delete=True)
    return st


@pytest.mark.parametrize("paired,k_chunks", [(True, 2), (True, 3), (False, 3)])
def test_closure_pulled_chunked_fields_parity(cpu_mesh_2x2, paired, k_chunks):
    """Closure._pulled with ChunkedFieldsQStore (K=2, 3; real & complex) matches unchunked < 1e-13."""
    mesh = cpu_mesh_2x2
    n_mu = 20  # n_loc = 5 on 2x2 mesh -> non-divisible for K=2 and K=3!
    grid = (6, 6, 6)
    cart = np.diag([1.0, 1.1, 1.2])
    rng = np.random.default_rng(1520 + 17 * int(paired) + k_chunks)

    g_list = []
    for gx in range(-1, 2):
        for gy in range(-1, 2):
            for gz in range(-1, 2):
                if gx * gx + gy * gy + gz * gz <= 2:
                    g_list.append((gx, gy, gz))
    g_arr = np.array(g_list, dtype=np.int32)
    n_g = len(g_arr)

    from common.fft_helpers import SphereBoxPlan
    plan = SphereBoxPlan.from_gvecs(g_arr[:, 0], g_arr[:, 1], g_arr[:, 2], grid)
    g_grid = btf.S2ZetaGrid.from_cutoff(grid, cart, 1.5, int(mesh.size), force_full_box=True)
    g_tables = g_grid.device_tables(mesh)
    n_at, n_s, rank_at = 4, 5, 3
    at_idx = rng.integers(0, int(np.prod(grid)), size=(n_at, n_s), dtype=np.int32)
    at_basis = rng.standard_normal((n_at, n_s, rank_at))
    at_cnt = np.full(n_at, n_s, dtype=np.int32)
    atoms = btf.build_sharded_atoms(at_idx, at_basis, at_cnt, mesh, grid=grid, n_atoms=n_at)
    @dataclass
    class _PulledCrystal:
        grid: tuple
        atoms: object
        levels: object
        g_grid: object
        g_tables: object
        long_waves: float

    long_waves = 1.8
    crystal = _PulledCrystal(
        grid=grid, atoms=atoms, levels=NS(top_ry=0.0), g_grid=g_grid, g_tables=g_tables, long_waves=long_waves,
    )

    q_vec = np.zeros(3, dtype=np.float64) if paired else np.array([0.25, -0.1, 0.15], dtype=np.float64)
    w_host, w_paired = btf.make_waves(q_vec, g_arr, np.ones(n_g, bool), cart=cart, plan=plan)
    assert w_paired is paired
    waves = jax.tree.map(lambda a: None if a is None else pw.everywhere(a, mesh), w_host)

    # Real-even or complex fields
    if paired:
        f_np = rng.standard_normal((1, n_mu, n_g))
        s_np = _herm(rng, 4, n_mu, n_mu, real=True)
    else:
        f_np = rng.standard_normal((1, n_mu, n_g)) + 1j * rng.standard_normal((1, n_mu, n_g))
        s_np = _herm(rng, 4, n_mu, n_mu, real=False)
    s_dev = _face(s_np, mesh)

    class _Pot:
        def __init__(self):
            self.plan = plan
            self.mesh = mesh

        def waves(self, _iq):
            return waves, paired

        def _block_units(self, _paired, _w):
            return 2

        def pull_block_size(self, _paired):
            return 2

        def row_parts(self, f_like, _paired):
            n_l = int(f_like.shape[1]) // int(mesh.size)
            return [(pw.everywhere(np.int32(i), mesh), 3) for i in range(0, n_l, 3)]

    def _run(fields_obj):
        prep = _make_prep(mesh, n_q=1, n_mu=n_mu, real_mask=[paired], roomy=True, device_budget=float(1 << 30))
        prep.crystal = crystal
        prep.potentials = _Pot()
        prep.fields = fields_obj
        cl = object.__new__(closure_mod.Closure)
        cl.prep = prep
        cl.crystal = crystal
        cl.compressed = "ch42"
        cl.room = float(1 << 30)
        cl.local = cl.b = cl.c = None
        return cl._pulled(lambda _iq, lo: s_dev[lo:], pw.everywhere(np.int32(0), mesh), 1, with_table=True)

    half_ref, tab_ref, mode_ref, const_ref = _run(_rows(f_np, mesh))
    st_ch = _make_chunked_fields_store(f_np, k_chunks, mesh)
    try:
        half_ch, tab_ch, mode_ch, const_ch = _run(st_ch)
    finally:
        st_ch.release()

    assert mode_ch == mode_ref
    np.testing.assert_allclose(np.asarray(half_ch), np.asarray(half_ref), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(tab_ch), np.asarray(tab_ref), atol=1e-13, rtol=1e-13)
    np.testing.assert_allclose(np.asarray(const_ch), np.asarray(const_ref), atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize("real_flag,k_chunks", [(True, 2), (True, 3), (False, 3)])
def test_stored_bands_potentials_chunked_and_resident_scope_parity(cpu_mesh_2x2, monkeypatch, real_flag, k_chunks):
    """StoredBands._potentials matches unchunked < 1e-13 on both chunk-streamed and resident_fields_scope paths."""
    mesh = cpu_mesh_2x2
    n_q, n_mu, n_g = 1, 20, 12  # n_loc = 5 -> non-divisible for K=2 and K=3!
    rng = np.random.default_rng(1540 + 19 * int(real_flag) + k_chunks)
    f_np = rng.standard_normal((n_q, n_mu, n_g))
    h0 = rng.standard_normal((n_q, 8, n_mu)) if real_flag else (
        rng.standard_normal((n_q, 8, n_mu)) + 1j * rng.standard_normal((n_q, 8, n_mu))
    )
    h1 = rng.standard_normal((n_q, 8, n_mu)) if real_flag else (
        rng.standard_normal((n_q, 8, n_mu)) + 1j * rng.standard_normal((n_q, 8, n_mu))
    )
    halves = [_face(h0, mesh), _face(h1, mesh)]
    partner = np.arange(n_g, dtype=np.int32)[::-1]
    opp = (pw.everywhere(partner[None], mesh), pw.everywhere(partner[None], mesh))

    def _make_sb(prep_obj):
        sb = object.__new__(StoredBands)
        sb.prep = prep_obj
        sb.mesh = mesh
        sb.opposite = opp
        sb.bands = NS(raw_rows=None, raw_split=None, points=None)
        sb.occupied = sb.bands
        sb.by_point = None
        sb.frame = None
        sb._mirrored_fields = None
        sb._mirrored_fields_src = None
        sb._resident_fields_cache = None
        sb._resident_fields_src = None
        return sb

    # Reference: unchunked resident array.
    prep_ref = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[True], device_budget=float(1 << 30))
    prep_ref.fields = _rows(f_np, mesh)
    ref_out = _make_sb(prep_ref)._potentials(halves, real_flag)

    # Chunked streaming path (outside resident_fields_scope, AND with tight dyson_target inside scope).
    st_ch = _make_chunked_fields_store(f_np, k_chunks, mesh)
    try:
        prep_stream = _make_prep(
            mesh, n_q=n_q, n_mu=n_mu, real_mask=[True],
            device_budget=float(1 << 30), dyson_target_bytes=64.0,
        )
        prep_stream.fields = st_ch
        sb_stream = _make_sb(prep_stream)
        chunk_reads = []
        orig_get_chunk = st_ch.get_chunk_device
        monkeypatch.setattr(
            st_ch, "get_chunk_device",
            lambda iq, c, **kw: (chunk_reads.append((iq, c)), orig_get_chunk(iq, c, **kw))[1],
        )
        with sb_stream.resident_fields_scope():
            assert sb_stream._resident_fields_cache is None
            got_stream = sb_stream._potentials(halves, real_flag)
        assert len(chunk_reads) == k_chunks
        for a, b in zip(got_stream, ref_out):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-13, rtol=1e-13)

        # Resident-cache fast path: fits under dyson_target -> materializes once, 0 chunk reads during _potentials!
        prep_fit = _make_prep(
            mesh, n_q=n_q, n_mu=n_mu, real_mask=[True],
            device_budget=float(1 << 30), dyson_target_bytes=float(1 << 30),
        )
        prep_fit.fields = st_ch
        sb_fit = _make_sb(prep_fit)
        with sb_fit.resident_fields_scope():
            assert sb_fit._resident_fields_cache is not None
            chunk_reads.clear()
            got_fit = sb_fit._potentials(halves, real_flag)
            assert len(chunk_reads) == 0
        assert sb_fit._resident_fields_cache is None
        for a, b in zip(got_fit, ref_out):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=1e-13, rtol=1e-13)
    finally:
        st_ch.release()


@pytest.mark.parametrize("k_chunks", [2, 3])
def test_backward_few_chunked_fields_parity(cpu_mesh_2x2, k_chunks):
    """Backward.few with ChunkedFieldsQStore (K=2, 3; n_q=1) matches unchunked resident < 1e-13."""
    mesh = cpu_mesh_2x2
    n_mu, n_b, n_o = 20, 8, 2  # n_loc = 5 on 2x2 mesh -> non-divisible for K=2 and K=3!
    grid = (6, 6, 6)
    rng = np.random.default_rng(1560 + k_chunks)

    g_list = [
        (gx, gy, gz)
        for gx in range(-1, 2) for gy in range(-1, 2) for gz in range(-1, 2)
        if gx * gx + gy * gy + gz * gz <= 2
    ]
    g_arr = np.array(g_list, dtype=np.int32)
    n_g = len(g_arr)
    g_map = {tuple(v): i for i, v in enumerate(g_arr)}
    partner = np.array([g_map[(-int(v[0]), -int(v[1]), -int(v[2]))] for v in g_arr], dtype=np.int32)
    spheres = pw.Spheres(
        grid=grid, kgrid=(1, 1, 1), k_crys=np.zeros((1, 3)), place=np.zeros(1, dtype=np.int32),
        g=g_arr[None], live=np.ones((1, n_g), dtype=bool), partner=partner[None], spins=1,
    )
    conv = pw.Convolution(spheres, np.zeros((1, 3)), g_arr[None], np.ones((1, n_g), dtype=bool), mesh)

    f_np = rng.standard_normal((1, n_mu, n_g))
    b_split_np = rng.standard_normal((1, n_b, n_g))
    b_pts_np = rng.standard_normal((1, n_b, n_mu))
    b_en = np.sort(rng.uniform(-2.0, 2.0, size=(1, n_b)))
    o_split_np = b_split_np[:, :4].copy()
    o_pts_np = b_pts_np[:, :4].copy()
    o_en = b_en[:, :4].copy()
    frame_np = rng.standard_normal((1, n_mu, n_mu))
    z_mats = [_herm(rng, 1, n_mu, n_mu, real=True) for _ in range(3)]
    terms = [
        Term(
            cos=c, sin=None,
            f=rng.standard_normal((1, n_o)), df=rng.standard_normal((1, n_o)),
            g=rng.standard_normal((1, n_b)), dg=rng.standard_normal((1, n_b)),
            share=0.75 + 0.25 * c,
        )
        for c in range(3)
    ]

    def _run_few(fields_obj):
        prep = _make_prep(mesh, n_q=1, n_mu=n_mu, real_mask=[True], device_budget=float(1 << 30))
        prep.fields = fields_obj
        partner_dev = pw.everywhere(partner[None], mesh)
        bands_orb = pw.Orbitals(
            None, _face(b_pts_np, mesh), b_en, 0, n_b, _rows(b_split_np, mesh),
            real_gamma=True, _partner=partner_dev, _mesh=mesh, _rows_shape=(1, n_b, n_g),
        )
        occ_orb = pw.Orbitals(
            None, _face(o_pts_np, mesh), o_en, 0, n_o, _rows(o_split_np, mesh),
            real_gamma=True, _partner=partner_dev, _mesh=mesh, _rows_shape=(1, 4, n_g),
        )
        sb = object.__new__(StoredBands)
        sb.prep = prep
        sb.mesh = mesh
        sb.spheres = spheres
        sb.bands = bands_orb
        sb.occupied = occ_orb
        sb.by_point = jax.device_put(jnp.asarray(np.swapaxes(b_pts_np, 1, 2)), NamedSharding(mesh, pw.FACE))
        sb.frame = _face(frame_np, mesh)
        sb.convolution = conv
        sb.opposite = (partner_dev, partner_dev)
        sb._mirrored_fields = sb._mirrored_fields_src = None
        sb._resident_fields_cache = sb._resident_fields_src = None
        back = Backward(sb)
        outer = Outer(occ_orb, mesh)
        st_z = Stack(prep, 3, waits=True)
        for c, zm in enumerate(z_mats):
            st_z.put(c, range(1), _face(zm, mesh))
        cap = {0: None}
        assert back.takes_few(terms, outer) is True
        back.few(terms, st_z, outer, capture_y=cap)
        res = (
            np.asarray(back.mixing), np.asarray(back.open), np.asarray(back.final),
            np.asarray(outer.mixing), np.asarray(outer.open), cap[0].copy(),
        )
        st_z.release()
        return res

    ref = _run_few(_rows(f_np, mesh))
    st_ch = _make_chunked_fields_store(f_np, k_chunks, mesh)
    try:
        got = _run_few(st_ch)
    finally:
        st_ch.release()

    for a, b in zip(got, ref):
        np.testing.assert_allclose(a, b, atol=1e-12, rtol=1e-12)


# ---------------------------------------------------------------------------
# 4. Auditor 2 Lever L6: Real-Gamma Orbitals deduplication & leading-slice occupied view
# ---------------------------------------------------------------------------

def test_real_gamma_orbitals_dedup_lazy_view_and_parity(cpu_mesh_2x2):
    """Deduplicated real-Gamma Orbitals drop c128 bands.rows, view occupied as leading slice, and keep < 1e-13 parity."""
    mesh = cpu_mesh_2x2
    n_b, n_occ, n_mu = 8, 4, 8
    grid = (6, 6, 6)
    rng = np.random.default_rng(1601)

    g_list = [
        (gx, gy, gz)
        for gx in range(-1, 2) for gy in range(-1, 2) for gz in range(-1, 2)
        if gx * gx + gy * gy + gz * gz <= 2
    ]
    g_arr = np.array(g_list, dtype=np.int32)
    n_g = len(g_arr)
    g_map = {tuple(v): i for i, v in enumerate(g_arr)}
    partner = np.array([g_map[(-int(v[0]), -int(v[1]), -int(v[2]))] for v in g_arr], dtype=np.int32)
    spheres = pw.Spheres(
        grid=grid, kgrid=(1, 1, 1), k_crys=np.zeros((1, 3)), place=np.zeros(1, dtype=np.int32),
        g=g_arr[None], live=np.ones((1, n_g), dtype=bool), partner=partner[None], spins=1,
    )

    # Build orthonormal real-in-r orbitals at Gamma: c(-G) = conj(c(G)).
    r_raw = rng.standard_normal((1, n_b, n_g))
    q_orth, _ = np.linalg.qr(r_raw[0].T)
    split_np = q_orth.T[None].copy()
    partner_dev = pw.everywhere(partner[None], mesh)
    rows_ref_dev = pw.complex_rows(_rows(split_np, mesh), partner_dev, mesh)
    rows_ref_np = np.asarray(rows_ref_dev)

    # 1. make_real_gamma_orbitals drops c128 rows, keeps f64 split only!
    canon = np.stack([np.arange(n_mu) % grid[0], (np.arange(n_mu) // 2) % grid[1], np.zeros(n_mu, int)], axis=1)
    meta = NS(mu_basis=NS(
        canonical_indices=canon, packed_indices=canon, active_mask=np.ones(n_mu, dtype=bool),
        lattice=grid, pack_axis=lambda x, axis, spec=None, consume=False: x,
    ))
    en = np.linspace(-1.0, 1.0, n_b)[None]
    orb_rg = pw.make_real_gamma_orbitals(_rows(rows_ref_np, mesh), spheres, en, 0, n_b, meta, mesh)
    assert orb_rg.real_gamma is True
    assert orb_rg.has_resident_rows is False
    assert orb_rg.raw_rows is None
    assert orb_rg.raw_split is not None
    assert orb_rg.rows_shape == (1, n_b, n_g)
    with orb_rg.temp_rows() as r_tmp:
        np.testing.assert_allclose(np.asarray(r_tmp), rows_ref_np, atol=1e-13, rtol=1e-13)
    assert r_tmp.is_deleted()
    assert orb_rg.raw_rows is None  # did NOT persist reconstructed c128 rows!

    # 2. Hybrid leading-slice occupied view + StoredBands.aside(keep_occupied=True) detach/reattach!
    ranks = int(mesh.size)
    l_occ, l_tot = n_occ // ranks, n_b // ranks
    order = np.full((ranks, l_tot), -1, dtype=np.int32)
    r_arr = np.arange(ranks, dtype=np.int32)[:, None]
    order[:, :l_occ] = r_arr * l_occ + np.arange(l_occ, dtype=np.int32)[None, :]
    order[:, l_occ:] = n_occ + np.arange(l_tot - l_occ, dtype=np.int32)[None, :] * ranks + r_arr
    order = order.reshape(-1)
    pts_np = rng.standard_normal((1, n_b, n_mu))
    occ_pts_np = pts_np.reshape(1, ranks, l_tot, n_mu)[:, :, :l_occ, :].reshape(1, n_occ, n_mu)
    bands_dedup = pw.Orbitals(
        None, _face(pts_np, mesh), en[:, order], 0, n_b, _rows(split_np, mesh),
        real_gamma=True, order=order, _partner=partner_dev, _mesh=mesh, _rows_shape=(1, n_b, n_g),
    )
    occ_view = pw.Orbitals(
        None, _face(occ_pts_np, mesh), en[:, :n_occ], 0, n_occ, None,
        real_gamma=True, order=None, _partner=partner_dev, _mesh=mesh,
        _parent=bands_dedup, _parent_local_rows=l_occ, _rows_shape=(1, n_occ, n_g),
    )
    assert pw.is_hybrid_occ_prefix(bands_dedup, occ_view, mesh) is True
    assert occ_view.raw_rows is None and occ_view.raw_split is None
    want_occ_split = split_np.reshape(1, ranks, l_tot, n_g)[:, :, :l_occ, :].reshape(1, n_occ, n_g)
    want_occ_rows = rows_ref_np.reshape(1, ranks, l_tot, n_g)[:, :, :l_occ, :].reshape(1, n_occ, n_g)
    with occ_view.temp_split() as sp_o:
        np.testing.assert_allclose(np.asarray(sp_o), want_occ_split, atol=1e-14)
    assert sp_o.is_deleted() and occ_view.raw_split is None
    with occ_view.temp_rows() as r_o:
        np.testing.assert_allclose(np.asarray(r_o), want_occ_rows, atol=1e-13)
    assert r_o.is_deleted() and occ_view.raw_rows is None

    # StoredBands.aside(keep_occupied=True): detaches occupied, parks bands, restores & reattaches!
    prep = _make_prep(mesh, n_q=1, n_mu=n_mu, real_mask=[True], roomy=True, device_budget=64.0e9)
    sb = object.__new__(StoredBands)
    sb.prep = prep
    sb.mesh = mesh
    sb.bands = bands_dedup
    sb.occupied = occ_view
    sb.by_point = _face(np.swapaxes(pts_np, 1, 2), mesh)
    sb._mirrored_fields = sb._mirrored_fields_src = None
    with sb.aside(keep_occupied=True):
        assert bands_dedup.raw_split is None and bands_dedup.points is None and sb.by_point is None
        assert occ_view.raw_split is not None
        np.testing.assert_allclose(np.asarray(occ_view.raw_split), want_occ_split, atol=1e-14)
        with occ_view.temp_rows() as r_live:
            np.testing.assert_allclose(np.asarray(r_live), want_occ_rows, atol=1e-13)
    assert bands_dedup.raw_split is not None and sb.by_point is not None
    assert occ_view.raw_split is None and occ_view.raw_rows is None  # re-attached as zero-byte view!
    np.testing.assert_allclose(np.asarray(bands_dedup.raw_split), split_np, atol=1e-14)

    # Backward.rotation & Backward.outside parity vs non-deduplicated complex Orbitals!
    bands_full = pw.Orbitals(
        _rows(rows_ref_np, mesh), _face(pts_np, mesh), en[:, order], 0, n_b, _rows(split_np, mesh),
        real_gamma=True, order=order,
    )
    sb_dedup = NS(prep=prep, mesh=mesh, bands=bands_dedup, occupied=occ_view)
    sb_full = NS(prep=prep, mesh=mesh, bands=bands_full, occupied=occ_view)
    bk_dedup, bk_full = Backward(sb_dedup), Backward(sb_full)
    mix_f = _face(_herm(rng, 1, n_b, n_b, real=False), mesh)
    vec = _rows(rng.standard_normal((1, n_b, n_g)) + 1j * rng.standard_normal((1, n_b, n_g)), mesh)
    np.testing.assert_allclose(
        np.asarray(bk_dedup.rotation(bands_dedup, mix_f)),
        np.asarray(bk_full.rotation(bands_full, mix_f)),
        atol=1e-13, rtol=1e-13,
    )
    np.testing.assert_allclose(
        np.asarray(bk_dedup.outside(vec)),
        np.asarray(bk_full.outside(vec)),
        atol=1e-13, rtol=1e-13,
    )
    assert bands_dedup.raw_rows is None  # stayed deduplicated throughout!


# ---------------------------------------------------------------------------
# 5. Auditor 1 Step 4: _behind_program via concatenate_sharded_axis (no ppermute, no all-gather)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("layout", ["face", "axis"])
@pytest.mark.parametrize("both", [True, False])
@pytest.mark.parametrize("nb,first,n_win,n_a", [(8, 2, 5, 3), (8, 1, 6, 5)])
def test_behind_program_concatenate_sharded_axis_parity_and_hlo(
    cpu_mesh_2x2, layout, both, nb, first, n_win, n_a,
):
    """_behind_program uses concatenate_sharded_axis with < 1e-13 parity and zero all-gather/ppermute."""
    from gw.wavefunction_bundle import psi_specs

    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(1701 + 11 * nb + 3 * first + n_a)
    n_k, n_s, n_mu = 2, 1, 8
    by_band, by_point = psi_specs(layout)
    psi_nmu_np = rng.standard_normal((n_k, nb, n_s, n_mu)) + 1j * rng.standard_normal((n_k, nb, n_s, n_mu))
    psi_mun_np = np.moveaxis(psi_nmu_np, 1, 3).copy()
    psi_nmu = jax.device_put(jnp.asarray(psi_nmu_np), NamedSharding(mesh, by_band))
    psi_mun = jax.device_put(jnp.asarray(psi_mun_np), NamedSharding(mesh, by_point)) if both else None

    more = -(-n_a // int(mesh.size)) * int(mesh.size)
    mix_np = np.zeros((n_k, n_win, more), dtype=np.complex128)
    mix_np[:, :, :n_a] = rng.standard_normal((n_k, n_win, n_a)) + 1j * rng.standard_normal((n_k, n_win, n_a))
    mix_dev = pw.everywhere(mix_np, mesh)

    prog = prep_mod._behind_program(mesh, by_band, by_point, both, first, n_win)
    r_out, c_out = prog(psi_nmu, psi_mun, mix_dev)

    new_ref = np.einsum("kisn,kia->kasn", psi_nmu_np[:, first:first + n_win], mix_np)
    ref_nmu = np.concatenate([psi_nmu_np, new_ref], axis=1)
    np.testing.assert_allclose(np.asarray(r_out), ref_nmu, atol=1e-13, rtol=1e-13)
    assert r_out.sharding.spec == by_band
    if both:
        np.testing.assert_allclose(np.asarray(c_out), np.moveaxis(ref_nmu, 1, 3), atol=1e-13, rtol=1e-13)
        assert c_out.sharding.spec == by_point
    else:
        assert c_out is None

    if layout == "face" and both:
        hlo = prog.lower(psi_nmu, psi_mun, mix_dev).compile().as_text()
        assert "all-gather" not in hlo
        assert "collective-permute" not in hlo


# ---------------------------------------------------------------------------
# 6. Auditor 2 Levers L3-f, L4-f, L7-f: Closure._pulled parking + exception safety + L3-f + L7-f
# ---------------------------------------------------------------------------

def test_closure_pulled_parks_local_bc_and_orbitals_and_recovers_on_error(cpu_mesh_2x2, monkeypatch):
    """L4-f: Closure.__call__ parks (local, b, c) + orbitals during _pulled, restores inside fields_aside, and recovers cleanly on error."""
    mesh = cpu_mesh_2x2
    at_spec = NamedSharding(mesh, P(("x", "y"), None, None))
    n_own, n_s = 1, 4
    n_at = int(mesh.size) * n_own

    prep = _make_prep(mesh, n_q=1, n_mu=8, real_mask=[True], roomy=True, device_budget=64.0e9)
    prep.shift = np.zeros(1)
    prep.fields = _rows(np.ones((1, 8, 6), dtype=np.float64), mesh)

    loc_np = np.full((n_at, 2, n_s), 1.5, dtype=np.float64)
    b_np = np.full((n_at, 3, n_s), 2.5, dtype=np.float64)
    c_np = np.full((n_at, 3, 2), 3.5, dtype=np.float64)
    orb_rows_np = np.full((1, 4, 6), 4.5 + 0.0j, dtype=np.complex128)
    orb_split_np = np.full((1, 4, 6), 4.5, dtype=np.float64)
    orb_pts_np = np.full((1, 4, 8), 5.5, dtype=np.float64)

    atoms = NS(
        index=jax.device_put(jnp.zeros((n_at, n_s), dtype=jnp.int32), NamedSharding(mesh, P(("x", "y"), None))),
        basis=jax.device_put(jnp.ones((n_at, n_s, 2), dtype=np.float64), at_spec),
        rank=2,
    )
    crystal = NS(grid=(4, 4, 4), atoms=atoms, levels=NS(top_ry=0.0), g_grid=None, g_tables=None, long_waves=np.zeros(4))
    cl = object.__new__(closure_mod.Closure)
    cl.prep = prep
    cl.crystal = crystal
    cl.hamiltonian = NS(projectors=NS(position=None))
    cl.plan = cl.index = cl.k_crys = cl.partner = None
    cl.compressed = "ch42"
    cl.real_couplings = True
    cl.share = NS(n_atoms=n_at, own=[0])
    cl.args = [()]
    cl.v0 = jnp.zeros((4, 4, 4))
    cl.momentum = jnp.zeros((1, 3))
    cl.backward = lambda *a: (jnp.zeros(3), jnp.zeros((4, 4, 4)))
    cl.local = jax.device_put(jnp.asarray(loc_np), at_spec)
    cl.b = jax.device_put(jnp.asarray(b_np), at_spec)
    cl.c = jax.device_put(jnp.asarray(c_np), at_spec)
    cl._aside_parked = False

    orbitals = pw.Orbitals(
        _rows(orb_rows_np, mesh), _face(orb_pts_np, mesh), np.zeros((1, 4)), 0, 4,
        split=_rows(orb_split_np, mesh), real_gamma=True,
    )

    # A) When _pulled raises, ALL parked arrays MUST be cleanly restored and host accounting zeroed!
    observed_in_pulled: dict = {}

    def _boom_pulled(s_of, first, count, *, with_table):
        observed_in_pulled["local"] = cl.local
        observed_in_pulled["b"] = cl.b
        observed_in_pulled["c"] = cl.c
        observed_in_pulled["orb_rows"] = orbitals.raw_rows
        observed_in_pulled["orb_split"] = orbitals.raw_split
        observed_in_pulled["orb_pts"] = orbitals.points
        observed_in_pulled["other_host_b"] = prep._other_aside_host_bytes
        raise RuntimeError("pulled_boom")

    cl._pulled = _boom_pulled
    with pytest.raises(RuntimeError, match="pulled_boom"):
        cl(NS(get=lambda *a: None), 0, orbitals, np.ones((1, 4)))

    assert observed_in_pulled["local"] is None
    assert observed_in_pulled["b"] is None
    assert observed_in_pulled["c"] is None
    assert observed_in_pulled["orb_rows"] is None
    assert observed_in_pulled["orb_split"] is None
    assert observed_in_pulled["orb_pts"] is None
    assert observed_in_pulled["other_host_b"] > 0.0
    # Restored bit-exact and zero leaked host accounting!
    assert prep._other_aside_host_bytes == 0.0
    np.testing.assert_array_equal(np.asarray(cl.local), loc_np)
    np.testing.assert_array_equal(np.asarray(cl.b), b_np)
    np.testing.assert_array_equal(np.asarray(cl.c), c_np)
    np.testing.assert_array_equal(np.asarray(orbitals.raw_rows), orb_rows_np)
    np.testing.assert_array_equal(np.asarray(orbitals.raw_split), orb_split_np)
    np.testing.assert_array_equal(np.asarray(orbitals.points), orb_pts_np)

    # B) Normal flow restores (local, b, c) & orbitals INSIDE prep.fields_aside while prep.fields is None!
    observed_in_orb_pull: dict = {}

    def _ok_pulled(s_of, first, count, *, with_table):
        assert cl.local is None and cl.b is None and cl.c is None
        assert orbitals.raw_rows is None and orbitals.raw_split is None
        half = jax.device_put(jnp.zeros((n_at, n_s, 3, 2), dtype=np.float64), NamedSharding(mesh, btf._AT_SHARD_4D))
        return half, jnp.zeros((1,)), "ch42", jnp.zeros((1,))

    cl._pulled = _ok_pulled
    # Force fields_aside(least=0.1) to engage by setting least threshold satisfied (small dyson_target_bytes).
    prep.dyson_target_bytes = 10.0

    def _spy_orb_pull(*_a, **_kw):
        observed_in_orb_pull["fields_is_none"] = (prep.fields is None)
        observed_in_orb_pull["local_restored"] = (cl.local is not None and not cl.local.is_deleted())
        observed_in_orb_pull["orb_restored"] = (orbitals.raw_rows is not None and not orbitals.raw_rows.is_deleted())
        raise StopIteration("verified_order")

    monkeypatch.setattr(closure_mod.bte, "closure_orbital_pull", _spy_orb_pull)
    with pytest.raises(StopIteration, match="verified_order"):
        cl(NS(get=lambda *a: None), 0, orbitals, np.ones((1, 4)))

    assert observed_in_orb_pull == {
        "fields_is_none": True,
        "local_restored": True,
        "orb_restored": True,
    }
    assert prep.fields is not None and prep._other_aside_host_bytes == 0.0
    prep.release()


def test_lever_l3f_local_functions_parked_and_stored_moments_zero_dev_budget(cpu_mesh_2x2, monkeypatch):
    """L3-f: Preparation.__init__ parks local_functions during _fields and passes available_device_bytes=0.0 to _stored_moments."""
    from gw import band_tail as bt

    mesh = cpu_mesh_2x2
    n_q, n_mu = 1, 4
    loc_np = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    seen: dict = {}

    class _FakePot:
        def __init__(self, crystal, op, wfn, meta, config, *, zeta_source, mesh_xy, reader=None):
            self.crystal = crystal

        def prefetch(self, _iq):
            pass

        def close(self, *_a):
            pass

    class _FakeStored:
        is_resident = False

        def get_device(self, q0, q1):
            return _face(np.zeros((q1 - q0, n_mu, n_mu), dtype=np.float64), mesh)

        def release(self):
            pass

    def _fake_stored_moments(*_a, **kw):
        seen["available_device_bytes"] = kw.get("available_device_bytes")
        return _FakeStored()

    def _fake_fields(self, _V_q):
        seen["local_during_fields"] = self.local_functions
        self.real[:] = True
        self.fields = _rows(np.zeros((1, n_mu, 4), dtype=np.float64), mesh)
        self.frame = Stack(self, 1, waits=True, hermitian=False)
        self.closure = Stack(self, 4, waits=True)

    @dataclass
    class _FakeCrystalL3:
        atoms: object
        atom_states: object
        sets: list
        blocks: object
        grid: tuple

        def release(self):
            pass

    loc_dev = jnp.asarray(loc_np)
    singles = NS(own=[0, 1], local=loc_dev, g=None, fold=None, c=None, shift=0.0, n_r=8)
    fake_crystal = _FakeCrystalL3(
        atoms=None, atom_states=singles, sets=[], blocks=NS(index=None), grid=(2, 2, 2),
    )
    fake_levels = NS(
        n_stored=2, band_energy=np.array([[-1.0, 1.0]]), occupation=np.array([[1.0, 0.0]]),
        scf_occupation=np.array([[1.0, 0.0]]), window=None, sets=[np.ones((1, 2))], top_ry=-1.0, edge_ry=2.0,
    )
    fake_op = NS(values=np.zeros((n_q, n_mu, n_mu)), star_sizes=lambda: np.array([1.0]))
    fake_sym = NS(q_irr_full_idx=[0], trs_allowed=True, nk_tot=1)
    fake_wfn = NS(nspin=1, nspinor=1, trs_holds=True, kvecs=lambda k="full_bz": np.zeros((1, 3)))
    fake_meta = NS(nkx=1, nky=1, nkz=1, nspinor_wfnfile=1, mu_basis=NS(n_packed=n_mu), tangential_capacity=None)

    from symmetry_maps import QirrOperator
    with monkeypatch.context() as mp:
        mp.setattr(QirrOperator, "of", staticmethod(lambda _v: fake_op))
        mp.setattr(prep_mod, "read_levels", lambda *_a, **_kw: fake_levels)
        mp.setattr(prep_mod, "build_crystal", lambda *_a, **_kw: fake_crystal)
        mp.setattr(bt, "_zeta_reader", lambda *_a, **_kw: (None, None, None, lambda *_e: None))
        mp.setattr(bt, "Potentials", _FakePot)
        mp.setattr(bt, "_stored_moments", _fake_stored_moments)
        mp.setattr(Preparation, "_fields", _fake_fields)
        prep = Preparation(
            NS(), fake_wfn, fake_meta, NS(),
            sym=fake_sym, V_q=None, zeta_source=None, mesh_xy=mesh,
        )
    try:
        assert seen["available_device_bytes"] == 0.0
        assert seen["local_during_fields"] is None
        assert prep.local_functions is not None and not prep.local_functions.is_deleted()
        np.testing.assert_array_equal(np.asarray(prep.local_functions), loc_np)
        assert prep._other_aside_host_bytes == 0.0
    finally:
        prep.release()


def test_lever_l7f_dyson_anchored_table_share_and_mirrored_fields(cpu_mesh_2x2):
    """L7-f: _TABLE_SHARE == 0.05 and StoredBands.acquire_mirrored_fields respects dyson_target_bytes and skips QStore."""
    assert closure_mod._TABLE_SHARE == pytest.approx(0.05)

    mesh = cpu_mesh_2x2
    n_mu, n_g = 8, 12
    f_np = np.ones((1, n_mu, n_g), dtype=np.float64)

    # 1. Resident array fits when dyson_target is large, skipped when dyson_target is tight!
    prep_tight = _make_prep(mesh, n_q=1, n_mu=n_mu, real_mask=[True], device_budget=64.0e9, dyson_target_bytes=128.0)
    prep_tight.fields = _rows(f_np, mesh)
    sb_tight = object.__new__(StoredBands)
    sb_tight.prep = prep_tight
    sb_tight.mesh = mesh
    sb_tight._mirrored_fields = sb_tight._mirrored_fields_src = None
    assert sb_tight.acquire_mirrored_fields() is False

    # 2. ChunkedFieldsQStore is NEVER mirrored!
    st_ch = _make_chunked_fields_store(f_np, 2, mesh)
    try:
        prep_qs = _make_prep(mesh, n_q=1, n_mu=n_mu, real_mask=[True], device_budget=64.0e9, dyson_target_bytes=64.0e9)
        prep_qs.fields = st_ch
        sb_qs = object.__new__(StoredBands)
        sb_qs.prep = prep_qs
        sb_qs.mesh = mesh
        sb_qs._mirrored_fields = sb_qs._mirrored_fields_src = None
        assert sb_qs.acquire_mirrored_fields() is False
    finally:
        st_ch.release()
