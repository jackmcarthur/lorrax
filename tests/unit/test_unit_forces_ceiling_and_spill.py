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
        def __init__(self, crystal, op, wfn, meta, config, *, zeta_source, mesh_xy, reader=None,
                     dyson_target_bytes=None):
            self.crystal = crystal
            seen["dyson_target_bytes"] = dyson_target_bytes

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

    from lxkit import memory as _mem
    from symmetry_maps import QirrOperator
    # A) Under tight HBM (live_used > 0.60 * eff -> aside_needed() is True):
    # parks local_functions, forwards dyson_target_bytes, and passes available_device_bytes=0.0.
    with monkeypatch.context() as mp:
        mp.setattr(_mem, "room_or_none", lambda **_kw: 0)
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
        assert seen["dyson_target_bytes"] == pytest.approx(prep.dyson_target_bytes)
        assert seen["local_during_fields"] is None
        assert prep.local_functions is not None and not prep.local_functions.is_deleted()
        np.testing.assert_array_equal(np.asarray(prep.local_functions), loc_np)
        assert prep._other_aside_host_bytes == 0.0
    finally:
        prep.release()

    # B) With ample HBM headroom (live_used <= 0.60 * eff -> aside_needed() is False):
    # keeps local_functions resident on GPU (zero needless PCIe stall) and avoids shrinking kept tables.
    seen.clear()
    loc_dev2 = jnp.asarray(loc_np)
    fake_crystal2 = _FakeCrystalL3(
        atoms=None,
        atom_states=NS(own=[0, 1], local=loc_dev2, g=None, fold=None, c=None, shift=0.0, n_r=8),
        sets=[], blocks=NS(index=None), grid=(2, 2, 2),
    )
    with monkeypatch.context() as mp:
        mp.setattr(_mem, "room_or_none", lambda **_kw: int(1e12))
        mp.setattr(QirrOperator, "of", staticmethod(lambda _v: fake_op))
        mp.setattr(prep_mod, "read_levels", lambda *_a, **_kw: fake_levels)
        mp.setattr(prep_mod, "build_crystal", lambda *_a, **_kw: fake_crystal2)
        mp.setattr(bt, "_zeta_reader", lambda *_a, **_kw: (None, None, None, lambda *_e: None))
        mp.setattr(bt, "Potentials", _FakePot)
        mp.setattr(bt, "_stored_moments", _fake_stored_moments)
        mp.setattr(Preparation, "_fields", _fake_fields)
        prep2 = Preparation(
            NS(), fake_wfn, fake_meta, NS(),
            sym=fake_sym, V_q=None, zeta_source=None, mesh_xy=mesh,
        )
    try:
        assert seen["available_device_bytes"] is None
        assert seen["dyson_target_bytes"] is None
        assert seen["local_during_fields"] is not None
        assert prep2._other_aside_host_bytes == 0.0
    finally:
        prep2.release()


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

    # 3. 184-atom ratio: mirrored fields fit under 24.77 GB Dyson ceiling when real room is 52 GB!
    from lxkit import memory as _mem
    from unittest.mock import patch as _patch
    prep_184 = _make_prep(
        mesh, n_q=1, n_mu=n_mu, real_mask=[True],
        device_budget=52.0e9, dyson_target_bytes=24.77e9,
    )
    prep_184.fields = _rows(f_np, mesh)
    sb_184 = object.__new__(StoredBands)
    sb_184.prep = prep_184
    sb_184.mesh = mesh
    sb_184._mirrored_fields = sb_184._mirrored_fields_src = None
    with _patch.object(_mem, "room_or_none", return_value=int(46.0e9)):
        assert sb_184.acquire_mirrored_fields() is True
    sb_184.release_mirrored_fields()
    # When actual allocator live usage (budget - raw_room = 21 GB) + act_ws (4.95 GB) > 24.77 GB, skip mirroring!
    with _patch.object(_mem, "room_or_none", return_value=int(31.0e9)):
        assert sb_184.acquire_mirrored_fields() is False


def test_dyson_ceiling_prior_peak_and_blocks_short_caps(cpu_mesh_2x2):
    """dyson_ceiling_bytes uses ISDF prior_peak floor (capped at 0.48*budget); blocks/short honor dyson_target."""
    from lxkit import memory as _mem
    from unittest.mock import patch as _patch

    # 184-at P=4 (n_mu=12800, budget=52 GB, ISDF prior=17.08 GB): lifts 15.07 GB -> 24.77 GB (<= 0.48*52).
    c_184 = prep_mod.dyson_ceiling_bytes(12800, 1, 4, 52.0e9, prior_peak_bytes=17.08e9)
    assert c_184 == pytest.approx(1.45 * 17.08e9, rel=1e-4)
    assert c_184 <= 0.48 * 52.0e9

    # Extreme prior_peak is capped at 0.48 * budget so Dyson ceiling never creeps up to full budget.
    c_cap = prep_mod.dyson_ceiling_bytes(12800, 1, 4, 52.0e9, prior_peak_bytes=40.0e9)
    assert c_cap == pytest.approx(0.48 * 52.0e9)

    # 368-at P=4 (n_mu=20000, budget=63.4 GB, prior=29.6 GB): 23*M_c128 = 36.8 GB dominates 0.48*budget.
    c_368 = prep_mod.dyson_ceiling_bytes(20000, 1, 4, 63.4e9, prior_peak_bytes=29.6e9)
    assert c_368 == pytest.approx(23.0 * 16.0 * (20000**2) / 4.0)

    # Tiny cell keeps 2 GiB floor.
    c_tiny = prep_mod.dyson_ceiling_bytes(64, 1, 4, 52.0e9, prior_peak_bytes=0.0)
    assert c_tiny == pytest.approx(float(2 << 30))

    # _FIELDS_CHUNK_TRIGGER_FRAC == 0.40: unchunked at 5.5/24.8, chunked at 17.2/36.8.
    assert prep_mod._FIELDS_CHUNK_TRIGGER_FRAC == pytest.approx(0.40)
    assert 5.5e9 <= prep_mod._FIELDS_CHUNK_TRIGGER_FRAC * c_184
    assert 17.2e9 > prep_mod._FIELDS_CHUNK_TRIGGER_FRAC * c_368

    # Preparation.blocks() and Preparation.short() cap against dyson_target_bytes, not full 52 GB budget.
    prep = _make_prep(
        cpu_mesh_2x2, n_q=1, n_mu=12800, real_mask=[True],
        device_budget=52.0e9, dyson_target_bytes=24.0e9,
    )
    # matrix = 0.32768 GB; at live_used=16 GB (free=36 GB), full budget has plenty of room
    # (36 GB >= 30*0.328=9.8 GB), while dyson_target only has 8 GB left (< 9.8 GB)!
    # Dynamic aside_needed(): 16 + 0.4*24 = 25.6 > 24 -> True; at live_used=8 GB: 8 + 9.6 = 17.6 <= 24 -> False!
    with _patch.object(_mem, "room", return_value=int(36.0e9)), \
         _patch.object(_mem, "room_or_none", return_value=int(36.0e9)):
        assert prep.aside_needed() is True
        assert prep.short(range(0, 1), held=0) is True
        # blocks() caps to min(0.2*52, 0.35*24) = 8.4 GB -> size=8 (NOT 0.2*52 = 10.4 GB -> size=10).
        blks = prep.blocks(12, range(0, 1), held=3)
        assert [len(b) for b in blks] == [8, 4]
    # With live_used=4 GB (free=48 GB), eff headroom is 20 GB >= 9.8 GB -> aside_needed & short are False.
    with _patch.object(_mem, "room", return_value=int(48.0e9)), \
         _patch.object(_mem, "room_or_none", return_value=int(48.0e9)):
        assert prep.aside_needed() is False
        assert prep.short(range(0, 1), held=0) is False
        blks_ok = prep.blocks(12, range(0, 1), held=3)
        assert [len(b) for b in blks_ok] == [8, 4]
    prep.release()


# ---------------------------------------------------------------------------
# 7. Critic B2 Audit Regression Tests (P0-1..P0-4, P1-1..P1-6, P2-11..P2-14)
# ---------------------------------------------------------------------------

def _make_rg_fixture(mesh, *, n_b: int = 8, n_occ: int = 4, n_mu: int = 8, seed: int = 2101):
    """Build real-Gamma deduplicated ``bands`` + hybrid lazy-view ``occupied`` + ``spheres`` + ``meta``."""
    grid = (6, 6, 6)
    rng = np.random.default_rng(seed)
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
    r_raw = rng.standard_normal((1, n_b, n_g))
    q_orth, _ = np.linalg.qr(r_raw[0].T)
    split_np = q_orth.T[None].copy()
    partner_dev = pw.everywhere(partner[None], mesh)
    rows_ref_dev = pw.complex_rows(_rows(split_np, mesh), partner_dev, mesh)
    rows_ref_np = np.asarray(rows_ref_dev)
    rows_ref_dev.delete()

    ranks = int(mesh.size)
    l_occ, l_tot = n_occ // ranks, n_b // ranks
    order = np.full((ranks, l_tot), -1, dtype=np.int32)
    r_arr = np.arange(ranks, dtype=np.int32)[:, None]
    order[:, :l_occ] = r_arr * l_occ + np.arange(l_occ, dtype=np.int32)[None, :]
    order[:, l_occ:] = n_occ + np.arange(l_tot - l_occ, dtype=np.int32)[None, :] * ranks + r_arr
    order = order.reshape(-1)
    en = np.linspace(-1.5, 2.5, n_b)[None]
    pts_np = rng.standard_normal((1, n_b, n_mu))
    occ_pts_np = pts_np.reshape(1, ranks, l_tot, n_mu)[:, :, :l_occ, :].reshape(1, n_occ, n_mu)
    canon = np.stack([np.arange(n_mu) % grid[0], (np.arange(n_mu) // 2) % grid[1], np.zeros(n_mu, int)], axis=1)
    meta = NS(mu_basis=NS(
        canonical_indices=canon, packed_indices=canon, active_mask=np.ones(n_mu, dtype=bool),
        lattice=grid, pack_axis=lambda x, axis, spec=None, consume=False: x,
    ))
    bands_dedup = pw.Orbitals(
        None, _face(pts_np, mesh), en[:, order], 0, n_b, _rows(split_np, mesh),
        real_gamma=True, order=order, _partner=partner_dev, _mesh=mesh, _rows_shape=(1, n_b, n_g),
    )
    occ_view = pw.Orbitals(
        None, _face(occ_pts_np, mesh), en[:, :n_occ], 0, n_occ, None,
        real_gamma=True, order=None, _partner=partner_dev, _mesh=mesh,
        _parent=bands_dedup, _parent_local_rows=l_occ, _rows_shape=(1, n_occ, n_g),
    )
    return NS(
        rng=rng, grid=grid, n_b=n_b, n_occ=n_occ, n_mu=n_mu, n_g=n_g,
        spheres=spheres, meta=meta, partner=partner, partner_dev=partner_dev,
        split_np=split_np, rows_ref_np=rows_ref_np, order=order, en=en, pts_np=pts_np,
        bands=bands_dedup, occupied=occ_view,
    )


def test_critic_p0_1_orbitals_replace_zero_materialization_and_consume_flag(cpu_mesh_2x2, monkeypatch):
    """P0-1 + P2-13: Orbitals.replace never invokes lazy rows/split descriptors, clears stale split/parent,
    energies._internal_bands active-slicing works with 0 complex_rows calls, and make_real_gamma_orbitals
    honors consume=False."""
    from gw.forces import energies
    from lxkit import memory as lx_mem

    mesh = cpu_mesh_2x2
    fx = _make_rg_fixture(mesh, n_b=12, n_occ=4, seed=2101)
    cplx_calls = [0]
    orig_cplx = pw.complex_rows

    def _spy_cplx(*a, **kw):
        cplx_calls[0] += 1
        return orig_cplx(*a, **kw)

    with monkeypatch.context() as mp:
        mp.setattr(pw, "complex_rows", _spy_cplx)

        # 1. win.replace(points=None) preserves deduplicated backing with 0 complex_rows calls!
        win_ret = fx.bands.replace(points=None)
        assert cplx_calls[0] == 0
        assert win_ret.raw_rows is None
        assert win_ret.raw_split is fx.bands.raw_split
        assert win_ret.points is None
        assert win_ret._partner is fx.bands._partner
        assert win_ret.rows_shape == (1, fx.n_b, fx.n_g)

        # 2. head.Cell.follow occupied.replace(rows=far, ...) clears split/parent with 0 complex_rows calls!
        far_arr = _rows(fx.rng.standard_normal((1, fx.n_occ, fx.n_g)) + 0j, mesh)
        far_orb = fx.occupied.replace(
            rows=far_arr, split=None, points=None, _parent=None, _parent_local_rows=0,
            _rows_shape=tuple(int(d) for d in far_arr.shape),
        )
        assert cplx_calls[0] == 0
        assert far_orb.raw_rows is far_arr
        assert far_orb.raw_split is None
        assert far_orb._parent is None
        assert far_orb.rows_shape == (1, fx.n_occ, fx.n_g)

        # 3. Replacing rows without explicit split= automatically clears stale split & _parent!
        auto_orb = fx.bands.replace(rows=far_arr)
        assert cplx_calls[0] == 0
        assert auto_orb.raw_rows is far_arr
        assert auto_orb.raw_split is None
        assert auto_orb._parent is None
        assert auto_orb.rows_shape == (1, fx.n_occ, fx.n_g)

        # 4. energies._internal_bands active-CG slicing uses bands.replace() with 0 complex_rows calls!
        en_border = np.array([[-1.5, -1.0, -0.6, -0.2, 0.3, 0.6, 0.9, 1.2, 1.6, 3.2, 3.8, 4.2]])
        bands_b = fx.bands.replace(energy=en_border[:, fx.order])
        occ_b = fx.occupied.replace(energy=en_border[:, :fx.n_occ], _parent=bands_b)
        h_diag = np.linspace(5.0, 12.0, fx.n_g)
        field_rg = NS(
            _real_gamma=True,
            real=lambda x: pw._real_rows_sharded_program(mesh, pw.ROWS)(x) if jnp.iscomplexobj(x) else x,
            as_complex=lambda x: x if jnp.iscomplexobj(x) else orig_cplx(x, fx.partner_dev, mesh),
            short_waves=pw.everywhere((1.0 / h_diag)[None, None, :], mesh),
            shifted=lambda x, orb: x * pw.everywhere(h_diag[None, None, :] - orb.energy[..., None], mesh),
        )
        sb = NS(mesh=mesh, bands=bands_b, occupied=occ_b)
        prep = NS(mesh=mesh, n_occ=fx.n_occ, device_budget=1e9, dyson_target_bytes=1e9, receipt={})
        work = NS(prep=prep, stored=sb, field=field_rg)
        back = Backward(sb)
        back.open = orig_cplx(_rows(fx.rng.standard_normal((1, fx.n_b, fx.n_g)), mesh), fx.partner_dev, mesh)
        back.final = orig_cplx(_rows(fx.rng.standard_normal((1, fx.n_occ, fx.n_g)), mesh), fx.partner_dev, mesh)
        back.mixing = _face(_herm(fx.rng, 1, fx.n_b, fx.n_b, real=True), mesh)
        # Track complex_rows calls strictly AFTER back.rotation (i.e. inside bands.replace + CG)!
        orig_rot = back.rotation
        def _wrap_rot(*a, **kw):
            out = orig_rot(*a, **kw)
            cplx_calls[0] = 0
            return out
        mp.setattr(back, "rotation", _wrap_rot)
        mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: 1 << 30)
        mp.setattr(energies, "_ACTIVE_CG_MIN_SAVED_ELEMS", 0)
        sl_sliced = energies.Slope(rhs=jnp.zeros((1, fx.n_occ, fx.n_g), jnp.complex128, device=NamedSharding(mesh, pw.ROWS)))
        energies._internal_bands(work, back, sl_sliced)
        assert cplx_calls[0] == 0

        # Parity vs unsliced
        mp.setattr(energies, "_ACTIVE_CG_MIN_SAVED_ELEMS", 10**12)
        sl_full = energies.Slope(rhs=jnp.zeros((1, fx.n_occ, fx.n_g), jnp.complex128, device=NamedSharding(mesh, pw.ROWS)))
        energies._internal_bands(work, back, sl_full)
        np.testing.assert_allclose(np.asarray(sl_sliced.rhs), np.asarray(sl_full.rhs), atol=1e-13)
        np.testing.assert_allclose(np.asarray(sl_sliced.pairs[-1][1]), np.asarray(sl_full.pairs[-1][1]), atol=1e-13)

    # 5. P2-13: make_real_gamma_orbitals(consume=False) keeps caller rows_rot live!
    r_in = _rows(fx.rows_ref_np, mesh)
    orb_keep = pw.make_real_gamma_orbitals(r_in, fx.spheres, fx.en, 0, fx.n_b, fx.meta, mesh, consume=False)
    assert not r_in.is_deleted()
    assert orb_keep.raw_rows is None and orb_keep.raw_split is not None
    r_in.delete()


def test_critic_p0_2_active_follow_cleanup_never_materializes_rows(cpu_mesh_2x2, monkeypatch):
    """P0-2: active.follow finally: deletes _raw_rows/_raw_split/points without EVER calling complex_rows."""
    from gw.forces import active, energies

    mesh = cpu_mesh_2x2
    fx = _make_rg_fixture(mesh, n_b=8, n_occ=4, seed=2102)
    n_k, n_w, n_a = 1, 4, 2
    # Deduplicated real-Gamma window & outer (both raw_rows is None)
    win_rows = _rows(fx.rows_ref_np[:, :n_w], mesh)
    window = pw.make_real_gamma_orbitals(win_rows, fx.spheres, fx.en, 0, n_w, fx.meta, mesh)
    assert window.raw_rows is None and window.raw_split is not None

    mix_real = np.zeros((n_k, n_w, n_a), dtype=np.float64)
    mix_real[0, 0, 0] = 1.0
    mix_real[0, 1, 1] = 1.0
    u_real = np.eye(n_w, dtype=np.float64)[None]
    states = active.States(first=0, mix=mix_real.astype(np.complex128), weight=np.array([[-1.0, 1.0]]),
                           energy=np.array([[-1.0, 1.0]]))
    stored = NS(mesh=mesh, spheres=fx.spheres, prep=NS(meta=fx.meta), bands=fx.bands, occupied=fx.occupied)
    orb_a = active.rotated(stored, window, mix_real, states.energy)
    assert orb_a.raw_rows is None
    outer = Outer(orb_a, mesh)

    # Track qp created by active.rotated inside follow, and spy on complex_rows during cleanup!
    created_qp = []
    orig_rotated = active.rotated
    in_finally_phase = [False]
    cplx_in_finally = [0]
    orig_cplx = pw.complex_rows

    def _spy_cplx(*a, **kw):
        if in_finally_phase[0]:
            cplx_in_finally[0] += 1
        return orig_cplx(*a, **kw)

    def _wrap_rotated(*a, **kw):
        q = orig_rotated(*a, **kw)
        created_qp.append(q)
        return q

    def _boom_opened(*_a, **_kw):
        in_finally_phase[0] = True
        raise RuntimeError("opened_boom")

    prep = NS(
        mesh=mesh, energy=fx.en, shift=np.zeros_like(fx.en), n_occ=fx.n_occ,
        meta=fx.meta, receipt={}, carriers=np.zeros_like(fx.en),
    )
    work = NS(prep=prep, stored=stored, closure=NS(aside=lambda: __import__("contextlib").nullcontext()))
    back = NS(add=lambda *_a, **_kw: None)
    kernel = NS(
        path="fake.h5", first=0, stop=n_w, rotation=u_real.astype(np.complex128),
        rotation_energy=fx.en[:, :n_w], rotation_between=None, virial=np.ones((n_k, n_w)),
        opened=_boom_opened,
    )
    with monkeypatch.context() as mp:
        mp.setattr(pw, "complex_rows", _spy_cplx)
        mp.setattr(active, "rotated", _wrap_rotated)
        mp.setattr(energies, "_weights", lambda _p: (np.zeros_like(fx.en), (0.0, 0.0)))
        mp.setattr(energies, "_outer_slope", lambda *_a, **_kw: NS(local=0.0, projector=0.0))
        with pytest.raises(RuntimeError, match="opened_boom"):
            active.follow(work, kernel, states, window, np.ones((n_k, n_w)), outer, [], None, None, 0, 0, back, 1e-4, {})
    assert len(created_qp) == 1
    qp = created_qp[0]
    assert qp.raw_rows is None
    assert cplx_in_finally[0] == 0
    assert qp.raw_split.is_deleted() and qp.points.is_deleted()


def test_critic_p0_3_cg_projectors_zero_complex_rows_with_mirrored_basis(cpu_mesh_2x2, monkeypatch):
    """P0-3: Backward.outside, MeanField.empty, and energies._following NEVER call complex_rows during CG
    when mirrored_basis is provided, and _following frees temporary b_rows BEFORE entering CG."""
    from gw.forces import energies, meanfield
    from lxkit import memory as lx_mem

    mesh = cpu_mesh_2x2
    fx = _make_rg_fixture(mesh, n_b=8, n_occ=4, seed=2103)
    bands_full_rows = _rows(fx.rows_ref_np, mesh)
    occ_full_rows = _rows(
        fx.rows_ref_np.reshape(1, int(mesh.size), fx.n_b // int(mesh.size), fx.n_g)[:, :, :fx.n_occ // int(mesh.size), :]
        .reshape(1, fx.n_occ, fx.n_g),
        mesh,
    )
    mir_b = pw.mirror_rows(bands_full_rows, mesh)
    mir_o = pw.mirror_rows(occ_full_rows, mesh)
    x_test = _rows(fx.rng.standard_normal((1, fx.n_occ, fx.n_g)) + 1j * fx.rng.standard_normal((1, fx.n_occ, fx.n_g)), mesh)

    cplx_calls = [0]
    orig_cplx = pw.complex_rows

    def _spy_cplx(*a, **kw):
        cplx_calls[0] += 1
        return orig_cplx(*a, **kw)

    sb = NS(mesh=mesh, bands=fx.bands, occupied=fx.occupied)
    back = Backward(sb)
    mf = object.__new__(meanfield.MeanField)
    mf.mesh = mesh
    mf.occupied = fx.occupied

    try:
        with monkeypatch.context() as mp:
            mp.setattr(pw, "complex_rows", _spy_cplx)

            # 1. Backward.outside with mirrored_basis: 0 complex_rows calls + < 1e-13 parity!
            out_b = back.outside(x_test, mirrored_basis=mir_b)
            assert cplx_calls[0] == 0
            ref_b = pw.project_out_rows(x_test, bands_full_rows, mesh)
            np.testing.assert_allclose(np.asarray(out_b), np.asarray(ref_b), atol=1e-13)

            # 2. MeanField.empty with mirrored_basis: 0 complex_rows calls + < 1e-13 parity!
            out_m = mf.empty(x_test, mirrored_basis=mir_o)
            assert cplx_calls[0] == 0
            ref_m = pw.project_out_rows(x_test, occ_full_rows, mesh)
            np.testing.assert_allclose(np.asarray(out_m), np.asarray(ref_m), atol=1e-13)

        # 3. energies._following with deduplicated bands + ample room:
        #    - complex_rows called ONCE total (0 calls during CG iterations!)
        #    - temporary b_rows is ALREADY deleted before CG iteration 1!
        #    - < 1e-13 parity vs resident complex bands!
        own = pw.Orbitals(_rows(fx.rows_ref_np[:, 2:6], mesh), None, fx.en[:, 2:6], 2, 4)
        outer_stub = NS(orbitals=own, open=_rows(fx.rng.standard_normal((1, 4, fx.n_g)) + 1j * fx.rng.standard_normal((1, 4, fx.n_g)), mesh))
        h_diag = np.linspace(5.0, 12.0, fx.n_g)
        cg_iter_cplx_deltas = []
        temp_rows_created = []
        orig_cg = energies.conjugate_gradients

        def _spy_cplx_track(*a, **kw):
            cplx_calls[0] += 1
            res = orig_cplx(*a, **kw)
            temp_rows_created.append(res)
            return res

        def _spy_cg(apply_fn, rhs, precond, m, **kw):
            # Temporary b_rows MUST already be deleted before CG starts!
            assert len(temp_rows_created) == 1 and temp_rows_created[0].is_deleted()
            before = cplx_calls[0]
            out = orig_cg(apply_fn, rhs, precond, m, **kw)
            cg_iter_cplx_deltas.append(cplx_calls[0] - before)
            return out

        field_stub = NS(
            short_waves=pw.everywhere((1.0 / h_diag)[None, None, :], mesh),
            shifted=lambda x, orb: x * pw.everywhere(h_diag[None, None, :] - orb.energy[..., None], mesh),
        )
        prep = NS(mesh=mesh, device_budget=1e9, dyson_target_bytes=1e9, receipt={})
        work_dedup = NS(prep=prep, stored=sb, field=field_stub)

        cplx_calls[0] = 0
        with monkeypatch.context() as mp:
            mp.setattr(pw, "complex_rows", _spy_cplx_track)
            mp.setattr(energies, "conjugate_gradients", _spy_cg)
            mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: 1 << 30)
            chi_dedup = energies._following(work_dedup, outer_stub, back)
        assert cplx_calls[0] == 1
        assert cg_iter_cplx_deltas == [0]

        # Parity vs resident complex bands
        bands_res = fx.bands.replace(rows=bands_full_rows)
        sb_res = NS(mesh=mesh, bands=bands_res, occupied=fx.occupied)
        work_res = NS(prep=NS(mesh=mesh, device_budget=1e9, dyson_target_bytes=1e9, receipt={}), stored=sb_res, field=field_stub)
        with monkeypatch.context() as mp:
            mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: 64)
            chi_ref = energies._following(work_res, outer_stub, Backward(sb_res))
        np.testing.assert_allclose(np.asarray(chi_dedup), np.asarray(chi_ref), atol=1e-13)
    finally:
        mir_b.delete()
        mir_o.delete()


def test_critic_p0_4_head_cell_and_kernel_zero_unguarded_materializations(cpu_mesh_2x2, monkeypatch):
    """P0-4: Kernel helpers use rows_shape (0 complex_rows calls), head.Cell.outside projects real-Gamma
    via bands.split (0 complex_rows calls, < 1e-13 parity for arbitrary complex x), and Cell.follow uses
    occupied.replace cleanly without leaking temp rows."""
    from gw.forces import head as head_mod, kernel as kernel_mod

    mesh = cpu_mesh_2x2
    fx = _make_rg_fixture(mesh, n_b=8, n_occ=4, seed=2104)
    cplx_calls = [0]
    orig_cplx = pw.complex_rows

    def _spy_cplx(*a, **kw):
        cplx_calls[0] += 1
        return orig_cplx(*a, **kw)

    # 1. Kernel.on_rows & virial_from_overlaps on deduplicated Orbitals: 0 complex_rows calls!
    kern = kernel_mod.Kernel(
        path="fake.h5", first=0, omega=0.1, bands=4, exchange=0.0, direct=0.0, kgrid=(1, 1, 1),
        density_matrix=np.zeros((1, 4, 4)), slope=np.zeros((1, 4, fx.n_mu)),
        virial=np.ones((1, 4)), gauge_m=np.eye(4, dtype=np.complex128),
    )
    r_face = _face(np.eye(fx.n_b, dtype=np.complex128)[None], mesh)
    with monkeypatch.context() as mp:
        mp.setattr(pw, "complex_rows", _spy_cplx)
        padded = kern.on_rows(fx.bands, np.ones((1, 4)), 1)
        assert padded.shape == (1, fx.n_b)
        vir = kern.virial_from_overlaps(fx.bands, r_face, mesh)
        assert vir.shape == (1, fx.n_b)
        assert cplx_calls[0] == 0

    # 2. head.Cell.outside on real-Gamma deduplicated bands: 0 complex_rows calls + < 1e-13 parity!
    cell = object.__new__(head_mod.Cell)
    cell.prep = NS(mesh=mesh)
    cell.stored = NS(bands=fx.bands)
    cell._real_gamma = True
    x_any = _rows(fx.rng.standard_normal((1, fx.n_occ, fx.n_g)) + 1j * fx.rng.standard_normal((1, fx.n_occ, fx.n_g)), mesh)
    x_imag = _rows(1.0j * np.asarray(orig_cplx(_rows(fx.rng.standard_normal((1, fx.n_occ, fx.n_g)), mesh), fx.partner_dev, mesh)), mesh)
    bands_full = _rows(fx.rows_ref_np, mesh)

    with monkeypatch.context() as mp:
        mp.setattr(pw, "complex_rows", _spy_cplx)
        for x_vec in (x_imag, x_any):
            got = cell.outside(x_vec)
            ref = pw.project_out_rows(x_vec, bands_full, mesh)
            np.testing.assert_allclose(np.asarray(got), np.asarray(ref), atol=1e-13, rtol=1e-13)
        assert cplx_calls[0] == 0


def test_critic_p1_1_meanfield_force_ordering_and_dyson_anchored_caps(cpu_mesh_2x2, monkeypatch):
    """P1-1 + P2-14: MeanField.__init__ caps psi at 0.35*eff_target (not 0.12*dev_budget),
    MeanField.force runs non-occupied densities -> parks bands -> materializes self._psi for
    occupied densities & CG -> deletes self._psi BEFORE restoring bands, and P2-14 anchors caps."""
    from contextlib import contextmanager
    from gw.forces import meanfield
    from psp import ionic_gspace, vnl_ops

    mesh = cpu_mesh_2x2
    fx = _make_rg_fixture(mesh, n_b=8, n_occ=4, seed=2105)

    # 1. Verify _eff_budget and psi_cap = _OCC_PSI_CG_SHARE * eff_target (NOT max(0.12*dev, 0.35*eff))!
    prep_cap = NS(device_budget=64.0e9, dyson_target_bytes=2.0e9)
    assert meanfield._eff_budget(prep_cap) == pytest.approx(2.0e9)
    # 1.0 GiB occupied grid psi > 0.35 * 2 GiB (0.7 GiB), even though < 0.12 * 64 GiB (7.68 GiB)!
    assert 1.0e9 > meanfield._OCC_PSI_CG_SHARE * meanfield._eff_budget(prep_cap)

    # 2. Verify exact MeanField.force() lifecycle ordering!
    events: list[str] = []
    psi_created: list[jax.Array] = []

    mf = object.__new__(meanfield.MeanField)
    mf.mesh = mesh
    mf.grid = fx.grid
    mf.slab = False
    mf.nlcc = False
    mf.other = None
    mf.species = []
    mf.occupied = fx.occupied
    mf._psi_resident = True
    mf._psi = None
    mf._real_gamma = True
    mf._partner = fx.partner_dev
    mf.setup = NS(atom_tau=np.zeros((1, 3)), atom_z=np.array([1], dtype=np.int32))
    mf.prep = NS(
        mesh=mesh, device_budget=64.0e9, dyson_target_bytes=2.0e9,
        wfn=NS(atom_types=np.array([1], dtype=np.int32)),
        levels=NS(top_ry=0.0), receipt={},
    )
    mf.vnl_pack = NS(total_R=0)
    mf.g = jnp.zeros((1, fx.n_g, 3))
    mf.k_crys = jnp.zeros((1, 3))
    mf.live = jnp.ones((1, fx.n_g), dtype=bool)
    mf._z_dense_cache = None
    mf._projectors = None
    mf._real_proj_checked = False
    mf._vnl_stage_plan = None

    bands_parked = [False]

    @contextmanager
    def _fake_aside(*, keep_occupied: bool = False):
        assert keep_occupied is True
        events.append("aside_enter")
        bands_parked[0] = True
        try:
            yield
        finally:
            # P1-1 invariant: self._psi MUST already be None and deleted BEFORE bands restore!
            assert mf._psi is None
            assert len(psi_created) == 1 and psi_created[0].is_deleted()
            events.append("aside_exit")
            bands_parked[0] = False

    mf.stored = NS(bands=fx.bands, occupied=fx.occupied, aside=_fake_aside)
    n_r = int(np.prod(fx.grid))

    def _fake_density(orb, chi):
        if orb is fx.occupied:
            assert bands_parked[0] is True
            if mf._psi is None:
                arr = jnp.ones((1, 2, 2), dtype=jnp.float64)
                mf._psi = arr
                psi_created.append(arr)
            events.append("density_occ")
        else:
            assert bands_parked[0] is False
            assert mf._psi is None
            events.append("density_bands")
        return np.zeros(n_r, dtype=np.float64)

    def _fake_relax(rhs, local, xc, **_kw):
        assert bands_parked[0] is True
        assert mf._psi is not None and not mf._psi.is_deleted()
        events.append("relax")
        return _rows(np.zeros((1, fx.n_occ, fx.n_g), dtype=np.complex128), mesh)

    mf.density = _fake_density
    mf.relax = _fake_relax
    mf.kernel = lambda seen: (np.zeros(fx.grid), np.zeros(fx.grid))

    chi_b = _rows(np.zeros((1, fx.n_b, fx.n_g), dtype=np.complex128), mesh)
    chi_o = _rows(np.zeros((1, fx.n_occ, fx.n_g), dtype=np.complex128), mesh)
    slope = meanfield.Slope(pairs=[(fx.bands, chi_b), (fx.occupied, chi_o)])
    with monkeypatch.context() as mp:
        mp.setattr(ionic_gspace, "ionic_gradient", lambda *_a, **_kw: np.zeros((1, 3)))
        mp.setattr(
            vnl_ops, "vnl_projector_gradient_streamed_program",
            lambda *_a, **_kw: (lambda *_args: jnp.zeros((1, 3))),
        )
        grad = mf.force(slope, symmetrize=False)
    assert grad.shape == (1, 3)
    assert events == ["density_bands", "aside_enter", "density_occ", "relax", "density_occ", "aside_exit"]

    # 3. P2-14: real_projectors() anchors to min(device_budget, dyson_target_bytes)!
    mf.vnl_pack = NS(total_R=1000)
    mf.prep = NS(device_budget=64.0e9, dyson_target_bytes=1024.0)  # 8*1000*n_g >> 0.25 * 1024
    mf._real_proj_checked = False
    mf._projectors = None
    from lxkit import memory as lx_mem
    with monkeypatch.context() as mp:
        mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: 64.0e9)
        assert mf.real_projectors() is None


def test_critic_p1_2_nonchunked_host_qstore_does_not_stream_chunks(cpu_mesh_2x2, monkeypatch):
    """P1-2: Non-chunked HostQStore fields must NOT trigger stream_chunks=True in Closure._pulled or Backward.few."""
    from common.q_store import allocate_q_store
    from gw.forces.closure import Closure

    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(2106)
    n_mu, n_g = 8, 12
    f_np = rng.standard_normal((1, n_mu, n_g))
    hstore = allocate_q_store((1, n_mu, n_g), np.float64, NamedSharding(mesh, pw.ROWS), tier="host")
    hstore.put_device(0, _rows(f_np, mesh), delete=True)

    try:
        prep = _make_prep(mesh, n_q=1, n_mu=n_mu, real_mask=[True], device_budget=64.0e9, dyson_target_bytes=64.0e9)
        prep.fields = hstore
        assert prep.fields_is_chunked() is False

        # Spy on prep.fields_chunks and hstore.get_device
        chunks_calls = [0]
        get_dev_calls = [0]
        orig_chunks = prep.fields_chunks
        orig_get = hstore.get_device

        def _spy_chunks(*a, **kw):
            chunks_calls[0] += 1
            return orig_chunks(*a, **kw)

        def _spy_get(*a, **kw):
            get_dev_calls[0] += 1
            return orig_get(*a, **kw)

        monkeypatch.setattr(prep, "fields_chunks", _spy_chunks)
        monkeypatch.setattr(hstore, "get_device", _spy_get)

        # 1. Closure._pulled on non-chunked HostQStore: 0 fields_chunks calls, 1 get_device call (for 2 row_parts)!
        clos = object.__new__(Closure)
        clos.prep = prep
        clos.room = 1e9
        clos.local = clos.b = clos.c = None
        atoms = NS(
            index=jnp.zeros((4, 2), dtype=jnp.int32),
            basis=jnp.zeros((4, 2, 2), dtype=jnp.float64),
        )
        clos.crystal = NS(atoms=atoms, grid=(2, 2, 2))
        prep.potentials = NS(
            waves=lambda iq: (NS(),),
            _block_units=lambda paired, w: 1,
            row_parts=lambda f, paired: [(0, 1), (1, 1)],  # 2 row parts!
            plan=None,
            pull_block_size=lambda paired: 1,
        )
        s_dummy = _face(np.zeros((3, n_mu, n_mu), dtype=np.float64), mesh)
        with monkeypatch.context() as mp:
            mp.setattr(btf, "turned_rows_program", lambda *_a, **_kw: (lambda f, s, st: jnp.zeros((4, 4, n_g))))
            mp.setattr(btf, "half_pull_program", lambda *_a, **_kw: (lambda h, *_rest: h))
            half_out, = clos._pulled(lambda iq, lo: s_dummy, pw.everywhere(np.int32(0), mesh), 1, with_table=False)
            half_out.delete()
        assert chunks_calls[0] == 0
        assert get_dev_calls[0] == 1

        # 2. Backward.few on non-chunked HostQStore: 0 fields_chunks calls, 1 fields_for call!
        chunks_calls[0] = 0
        get_dev_calls[0] = 0
        fx = _make_rg_fixture(mesh, n_b=8, n_occ=4, n_mu=n_mu, seed=2107)
        sb = object.__new__(StoredBands)
        sb.prep = prep
        sb.mesh = mesh
        sb.bands = fx.bands
        sb.occupied = fx.occupied
        sb.by_point = _face(np.swapaxes(fx.pts_np, 1, 2), mesh)
        sb.frame = _face(np.eye(n_mu, dtype=np.float64)[None], mesh)
        sb.opposite = (fx.partner_dev, fx.partner_dev)
        sb.convolution = NS(
            with_state=lambda f, st: jnp.zeros((1, n_mu, fx.n_g), dtype=np.float64, device=NamedSharding(mesh, pw.ROWS)),
            added_up=lambda f, th: pw.everywhere(np.zeros((1, 1, fx.n_g), dtype=np.float64), mesh),
        )
        f_np_g = rng.standard_normal((1, n_mu, fx.n_g))
        hstore2 = allocate_q_store((1, n_mu, fx.n_g), np.float64, NamedSharding(mesh, pw.ROWS), tier="host")
        hstore2.put_device(0, _rows(f_np_g, mesh), delete=True)
        try:
            prep.fields = hstore2
            get_dev2 = [0]
            orig_get2 = hstore2.get_device
            monkeypatch.setattr(hstore2, "get_device", lambda *a, **kw: (get_dev2.__setitem__(0, get_dev2[0] + 1), orig_get2(*a, **kw))[1])
            bk = Backward(sb)
            outer = Outer(fx.occupied, mesh)
            terms = [Term(cos=0, sin=None, f=np.ones((1, fx.n_b)), df=np.zeros((1, fx.n_b)),
                          g=np.ones((1, fx.n_b)), dg=np.zeros((1, fx.n_b)))]
            mats = NS(all_q=lambda _c: _face(np.eye(n_mu, dtype=np.float64)[None], mesh))
            bk.few(terms, mats, outer)
            assert chunks_calls[0] == 0
            assert get_dev2[0] == 1  # fetched ONCE for all n_o=4 states, not 2*n_o times!
        finally:
            hstore2.release()
    finally:
        hstore.release()


def test_critic_p1_3_acquire_mirrored_fields_checks_live_and_resident_cache(cpu_mesh_2x2, monkeypatch):
    """P1-3: acquire_mirrored_fields resolves _resident_fields_cache and enforces live+fields+need+act_ws <= eff_budget."""
    from common.q_store import allocate_q_store
    from lxkit import memory as lx_mem

    mesh = cpu_mesh_2x2
    n_mu, n_g = 8, 12
    f_np = np.ones((1, n_mu, n_g), dtype=np.float64)
    p_sz = int(mesh.size)
    p_x = int(mesh.shape["x"])
    shard_b = float(f_np.nbytes) / float(p_sz)
    need_b = float(p_x) * shard_b

    # 1. Even when room is huge (need <= 0.25*room), live_orbitals + fields + need + 0.2*eff > eff -> False!
    fx = _make_rg_fixture(mesh, n_b=8, n_occ=4, n_mu=n_mu, seed=2108)
    sb = object.__new__(StoredBands)
    sb.mesh = mesh
    sb.bands = fx.bands
    sb.occupied = fx.occupied
    sb.by_point = _face(np.swapaxes(fx.pts_np, 1, 2), mesh)
    sb.frame = _face(np.eye(n_mu, dtype=np.float64)[None], mesh)
    sb._mirrored_fields = sb._mirrored_fields_src = None
    sb._resident_fields_cache = sb._resident_fields_src = None
    live_b = sb._live_orbitals_bytes()
    assert live_b > 0.0

    # Pick eff_budget so need <= 0.25*eff and eff-need >= 0.1*eff, BUT live_b + shard_b + need_b + 0.2*eff > eff!
    tight_eff = (live_b + shard_b + need_b) / 0.85  # live + shard + need = 0.85*eff -> + 0.20*eff = 1.05*eff > eff!
    prep_t = _make_prep(mesh, n_q=1, n_mu=n_mu, real_mask=[True], device_budget=64.0e9, dyson_target_bytes=tight_eff)
    prep_t.fields = _rows(f_np, mesh)
    sb.prep = prep_t
    with monkeypatch.context() as mp:
        mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: 64.0e9)
        assert sb.acquire_mirrored_fields() is False

    # 2. Inside resident_fields_scope on HostQStore with ample eff_budget: resolves cache & mirrors it!
    hstore = allocate_q_store((1, n_mu, n_g), np.float64, NamedSharding(mesh, pw.ROWS), tier="host")
    hstore.put_device(0, _rows(f_np, mesh), delete=True)
    try:
        prep_ok = _make_prep(mesh, n_q=1, n_mu=n_mu, real_mask=[True], device_budget=64.0e9, dyson_target_bytes=16.0e9)
        prep_ok.fields = hstore
        sb.prep = prep_ok
        with monkeypatch.context() as mp:
            mp.setattr(lx_mem, "room_or_none", lambda *_a, **_kw: 64.0e9)
            assert sb.acquire_mirrored_fields() is False  # outside scope: HostQStore skipped
            with sb.resident_fields_scope():
                assert sb._resident_fields_cache is not None
                assert sb.acquire_mirrored_fields() is True
                mir_ref = sb._mirrored_fields
                assert mir_ref is not None and not mir_ref.is_deleted()
                assert sb._mirrored_fields_src is sb._resident_fields_cache
            # Exiting resident_fields_scope deterministically deletes mirrored cache tied to mat!
            assert mir_ref.is_deleted()
            assert sb._mirrored_fields is None and sb._resident_fields_cache is None
    finally:
        hstore.release()


def test_critic_p1_5_stack_add_now_single_async_writer_flush_on_disk(cpu_mesh_2x2, monkeypatch, tmp_path):
    """P1-5: Stack._add_now batches all l_active puts through one AsyncQStoreWriter (0 per-row store.flush calls)."""
    monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "1")
    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(2109)
    n_q, n_mu, n_rows = 2, 8, 6
    prep = _make_prep(mesh, n_q=n_q, n_mu=n_mu, real_mask=[True, False], tmp_dir=tmp_path)
    st = Stack(prep, n_rows, waits=True)
    assert st.store.tier == "disk"
    try:
        init = [_herm(rng, n_q, n_mu, n_mu) for _ in range(n_rows)]
        for l_i in range(n_rows):
            init[l_i][0] = init[l_i][0].real
            st.put(l_i, range(n_q), _face(init[l_i], mesh))

        parts_np = [_herm(rng, n_q, n_mu, n_mu) for _ in range(2)]
        for p in parts_np:
            p[0] = p[0].real
        w_np = rng.standard_normal((2, n_rows))
        parts_dev = [_face(p, mesh) for p in parts_np]

        direct_flushes = [0]
        orig_flush = st.store.flush

        def _spy_flush(*a, **kw):
            direct_flushes[0] += 1
            return orig_flush(*a, **kw)

        monkeypatch.setattr(st.store, "flush", _spy_flush)
        st._add_now(w_np, range(n_q), parts_dev)
        # Batched via AsyncQStoreWriter: zero per-row store.flush() calls inside the l_active loop!
        assert direct_flushes[0] == 0

        for l_i in range(n_rows):
            want = init[l_i] + sum(
                w_np[r, l_i] * prep.q_weight[:, None, None] * parts_np[r] for r in range(2)
            )
            np.testing.assert_allclose(np.asarray(st.all_q(l_i)), want, atol=1e-13, rtol=1e-13)
    finally:
        st.release()


def test_critic_p1_6_rollback_and_chunked_aside_and_p2_11_tight_chunks(cpu_mesh_2x2, monkeypatch):
    """P1-6 + P2-11: fields_aside preserves ChunkedFieldsQStore wrapping DeviceQStore, fields_aside &
    Closure.aside roll back cleanly on _park_arrays error, and ChunkedFieldsQStore clamps valid_loc &
    forwards consume=True in materialize_device."""
    from common.q_store import DeviceQStore
    from gw.forces.closure import Closure

    mesh = cpu_mesh_2x2
    rng = np.random.default_rng(2110)
    n_mu, n_g = 20, 6  # n_loc = 5 on P=4 -> non-divisible for chunk_loc=2!
    f_np = rng.standard_normal((1, n_mu, n_g))

    # 1. P2-11: tight k_chunks = -(-5 // 2) = 3, valid_loc non-negative, materialize_device(consume=True)!
    n_loc = n_mu // int(mesh.size)  # 5
    chunk_loc = 2
    k_tight = -(-n_loc // chunk_loc)  # 3
    inner_dev = DeviceQStore(
        jnp.zeros((k_tight, int(mesh.size) * chunk_loc, n_g), np.float64, device=NamedSharding(mesh, pw.ROWS)),
        mesh_xy=mesh,
    )
    ch_dev = ChunkedFieldsQStore(inner_dev, n_q=1, n_mu=n_mu, n_chunks=k_tight, mesh_xy=mesh)
    ch_dev.put_q_device(0, _rows(f_np, mesh), delete=True)
    valid_locs = []
    for _c_lo, v_loc, _cl, ch, in ch_dev.iter_chunks(0):
        valid_locs.append(v_loc)
        ch.delete()
    assert valid_locs == [2, 2, 1] and all(v >= 0 for v in valid_locs)

    # 2. P1-6: fields_aside preserves ChunkedFieldsQStore wrapping DeviceQStore!
    prep = _make_prep(mesh, n_q=1, n_mu=n_mu, real_mask=[True], roomy=True, device_budget=64.0e9, dyson_target_bytes=2.0e9)
    prep.fields = ch_dev
    with prep.fields_aside():
        assert prep.fields is None
    assert isinstance(prep.fields, ChunkedFieldsQStore)
    assert prep.fields.tier == "device"
    np.testing.assert_allclose(np.asarray(prep.fields.get_device(0, 1)), f_np, atol=1e-14)

    # 3. P1-6: fields_aside rolls back cleanly if _park_arrays raises before deletion!
    orig_fields = prep.fields
    with monkeypatch.context() as mp:
        mp.setattr(prep, "_park_arrays", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("disk_full")))
        with pytest.raises(OSError, match="disk_full"):
            with prep.fields_aside():
                pass
    assert prep.fields is orig_fields
    assert not prep.fields.is_deleted()

    # P2-11: materialize_device(consume=True) returns exact data AND releases backing store!
    mat = prep.fields.materialize_device(consume=True)
    try:
        np.testing.assert_allclose(np.asarray(mat), f_np, atol=1e-14)
        assert prep.fields.is_deleted()
    finally:
        mat.delete()

    # 4. P1-6: Closure.aside rolls back local, b, and _aside_parked on _park_arrays error!
    clos = object.__new__(Closure)
    clos.prep = prep
    clos._aside_parked = False
    basis_arr = jnp.ones((2, 2), dtype=jnp.float64)
    local_arr = jnp.ones((2, 2), dtype=jnp.float64)
    b_arr = jnp.ones((2, 2), dtype=jnp.float64)
    clos.local = local_arr
    clos.b = b_arr
    clos.crystal = NS(atoms=NS(basis=basis_arr))
    with monkeypatch.context() as mp:
        mp.setattr(prep, "_park_arrays", lambda *_a, **_kw: (_ for _ in ()).throw(OSError("quota_boom")))
        with pytest.raises(OSError, match="quota_boom"):
            with clos.aside():
                pass
    assert clos._aside_parked is False
    assert clos.local is local_arr and not clos.local.is_deleted()
    assert clos.b is b_arr and not clos.b.is_deleted()
