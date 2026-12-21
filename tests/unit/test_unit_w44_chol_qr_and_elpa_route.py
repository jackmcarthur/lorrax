"""Wave 44 unit tests (Builder W44-C): O(1/P) ``face_chol_qr2`` (all_to_all row-slab,
distributed Cholesky, unset-budget cap fix), ELPA ROCm routing crossover & ``nb >= P``
exemption, ``_elpa._last_row_coupled`` ``lax.cond`` fast path, and Frontier ELPA/suite hygiene.
"""
from __future__ import annotations

import importlib
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]
_GIB = 1 << 30
_GB = 1e9


def _fake_mesh(px: int, py: int, platform: str):
    """Lightweight synthetic ('x', 'y') mesh requiring zero JAX compilation."""
    kind = {
        "CUDA": "NVIDIA A100-SXM4-80GB",
        "ROCM": "AMD Instinct MI250X",
        "cpu": "cpu",
        "CPU": "cpu",
    }.get(platform, platform)
    plat = "cpu" if platform.lower() == "cpu" else "gpu"
    devs = np.array(
        [SimpleNamespace(platform=plat, device_kind=kind, id=i) for i in range(px * py)],
        dtype=object,
    ).reshape(px, py)
    return SimpleNamespace(
        shape={"x": px, "y": py},
        size=px * py,
        devices=devs,
        axis_names=("x", "y"),
    )


def _mesh_cpu(px: int, py: int):
    import runtime as _runtime
    import jax
    from jax.sharding import Mesh

    assert _runtime is not None
    jax.config.update("jax_enable_x64", True)
    devs = np.asarray(jax.devices())
    need = px * py
    if devs.size < need:
        pytest.skip(f"requires >= {need} virtual CPU devices (got {devs.size})")
    return Mesh(devs[:need].reshape(px, py), ("x", "y"))


def _rand_panel(rng, n: int, ell: int, sv_list, dtype):
    is_cpx = np.dtype(dtype) == np.dtype(np.complex128)
    mats = []
    for sv in sv_list:
        a = rng.standard_normal((n, ell)) + (1j * rng.standard_normal((n, ell)) if is_cpx else 0.0)
        b = rng.standard_normal((ell, ell)) + (1j * rng.standard_normal((ell, ell)) if is_cpx else 0.0)
        u, _ = np.linalg.qr(a)
        v, _ = np.linalg.qr(b)
        mats.append(((u * sv[None, :]) @ v.conj().T).astype(dtype))
    return np.stack(mats, axis=0)


# ---------------------------------------------------------------------------
# 1. face_chol_qr2: O(1/P) all_to_all row-slab, padding/tail, b=1,2,4,6
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
@pytest.mark.parametrize("batch_b", [1, 2, 4, 6])
@pytest.mark.parametrize("n,ell", [(48, 12), (50, 12)])
def test_w44_face_chol_qr2_all_to_all_exactness_padding_and_batches(dtype, batch_b, n, ell):
    """face_chol_qr2 matches SUMMA (<1e-13) across b=1,2,4,6, float64/complex128,
    and both divisible (m_loc=24) and ragged-tail (m_loc=25, pad_rows=1) row slabs."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    import distrib_la
    from common.collectives import device_put_process_local

    mesh = _mesh_cpu(2, 2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    is_cpx = np.dtype(dtype) == np.dtype(np.complex128)
    rng = np.random.default_rng(4401 + 100 * int(is_cpx) + 13 * batch_b + n)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=(face, rep))
    def _qr_fast(y):
        return distrib_la.face_chol_qr2(y, mesh, fallback_eigh=True, return_ok=True, shifted=True)

    @distrib_la.cuda_lhs_jit(mesh, out_shardings=(face, rep))
    def _qr_summa(y):
        return distrib_la.face_chol_qr2(
            y, mesh, fallback_eigh=True, return_ok=True, shifted=True, row_gather_cap_bytes=0,
        )

    y_np = _rand_panel(rng, n, ell, [np.geomspace(1.0, 0.1, ell) for _ in range(batch_b)], dtype)
    if batch_b >= 2:
        y_np[0] *= 1e200
        y_np[1] *= 1e-200
    y_d = device_put_process_local(y_np, face)

    qf, okf = _qr_fast(y_d)
    qs, oks = _qr_summa(y_d)
    assert bool(jax.device_get(okf)) is True and bool(jax.device_get(oks)) is True
    assert qf.sharding.is_equivalent_to(face, 3) and qf.dtype == np.dtype(dtype)

    qf_h = np.asarray(jax.device_get(qf))
    qs_h = np.asarray(jax.device_get(qs))
    np.testing.assert_allclose(qf_h, qs_h, rtol=1e-13, atol=1e-13)
    for bi in range(batch_b):
        np.testing.assert_allclose(qf_h[bi].conj().T @ qf_h[bi], np.eye(ell), atol=1e-13)
        y_unit = y_np[bi] / max(float(np.max(np.abs(y_np[bi]))), 1e-300)
        np.testing.assert_allclose(qf_h[bi] @ (qf_h[bi].conj().T @ y_unit), y_unit, rtol=1e-12, atol=1e-12)

    # Verify O(1/P) slab HLO on ragged n=50, b=4, c128: zero (b, m_loc, ell) replication!
    if is_cpx and batch_b == 4 and n == 50:
        hlo = _qr_fast.lower(y_d).compile().as_text()
        assert f"c128[{batch_b},{n // 2},{ell}]" not in hlo, (
            f"O(1/sqrt(P)) buffer c128[{batch_b},{n // 2},{ell}] leaked into HLO"
        )
        assert "all-to-all" in hlo, "Expected lax.all_to_all('y') row-slab exchange in HLO"


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_w44_face_chol_qr2_multipanel_p1_scholqr3_and_rank_deficient(dtype):
    """Covers P=1 (b=1,4), multi-panel scan with overlap+pad (n=50, py=2),
    ill-conditioned sCholQR3 (kappa=1e9), and rank-deficient/zero fallback across b=1,4,6."""
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    import distrib_la
    from common.collectives import device_put_process_local

    is_cpx = np.dtype(dtype) == np.dtype(np.complex128)
    itemsize = int(np.dtype(dtype).itemsize)
    rng = np.random.default_rng(4409 + 50 * int(is_cpx))

    # (a) P=1 mesh (1x1) with b=1 and b=4
    mesh1 = _mesh_cpu(1, 1)
    face1 = NamedSharding(mesh1, P(None, "x", "y"))
    rep1 = NamedSharding(mesh1, P())
    for b1 in (1, 4):
        y1 = _rand_panel(rng, 24, 8, [np.geomspace(1.0, 0.2, 8) for _ in range(b1)], dtype)
        y1_d = device_put_process_local(y1, face1)

        @distrib_la.cuda_lhs_jit(mesh1, out_shardings=(face1, rep1))
        def _qr1(y):
            return distrib_la.face_chol_qr2(y, mesh1, fallback_eigh=True, return_ok=True, shifted=True)

        q1, ok1 = _qr1(y1_d)
        assert bool(jax.device_get(ok1)) is True
        q1_h = np.asarray(jax.device_get(q1))
        for bi in range(b1):
            np.testing.assert_allclose(q1_h[bi].conj().T @ q1_h[bi], np.eye(8), atol=1e-13)

    # (b) 2x2 mesh: multi-panel scan with BOTH overlap (25 % h_row != 0) AND pad_panel_rows > 0
    mesh2 = _mesh_cpu(2, 2)
    face2 = NamedSharding(mesh2, P(None, "x", "y"))
    rep2 = NamedSharding(mesh2, P())
    n, ell = 50, 12  # m_loc = 25; panel_bytes for 7 slab rows -> cap_rows=14 -> n_panel=2, h_row=13 (pad=1, overlap=1)
    b_mp = 4
    panel_bytes_mp = 2 * itemsize * b_mp * ell * 7

    @distrib_la.cuda_lhs_jit(mesh2, out_shardings=(face2, rep2))
    def _qr_mp(y):
        return distrib_la.face_chol_qr2(
            y, mesh2, fallback_eigh=True, return_ok=True, shifted=True, panel_bytes=panel_bytes_mp,
        )

    @distrib_la.cuda_lhs_jit(mesh2, out_shardings=(face2, rep2))
    def _qr_summa(y):
        return distrib_la.face_chol_qr2(
            y, mesh2, fallback_eigh=True, return_ok=True, shifted=True, row_gather_cap_bytes=0,
        )

    y_mp = _rand_panel(rng, n, ell, [np.geomspace(1.0, 0.1, ell) for _ in range(b_mp)], dtype)
    y_mp_d = device_put_process_local(y_mp, face2)
    q_mp, ok_mp = _qr_mp(y_mp_d)
    q_sm, ok_sm = _qr_summa(y_mp_d)
    assert bool(jax.device_get(ok_mp)) is True and bool(jax.device_get(ok_sm)) is True
    np.testing.assert_allclose(
        np.asarray(jax.device_get(q_mp)), np.asarray(jax.device_get(q_sm)), rtol=1e-13, atol=1e-13,
    )

    # (c) Ill-conditioned (kappa=1e9 sCholQR3) and rank-deficient / zero across b=1, 4, 6
    for batch_b in (1, 4, 6):
        @distrib_la.cuda_lhs_jit(mesh2, out_shardings=(face2, rep2))
        def _qr_fb(y):
            return distrib_la.face_chol_qr2(y, mesh2, fallback_eigh=True, return_ok=True, shifted=True)

        @distrib_la.cuda_lhs_jit(mesh2, out_shardings=(face2, rep2))
        def _qr_nofb(y):
            return distrib_la.face_chol_qr2(y, mesh2, fallback_eigh=False, return_ok=True, shifted=True)

        # sCholQR3: kappa=1e9
        y_ill = _rand_panel(rng, n, ell, [np.geomspace(1.0, 1e-9, ell) for _ in range(batch_b)], dtype)
        y_ill_d = device_put_process_local(y_ill, face2)
        qi, oki = _qr_fb(y_ill_d)
        assert bool(jax.device_get(oki)) is True
        qi_h = np.asarray(jax.device_get(qi))
        for bi in range(batch_b):
            np.testing.assert_allclose(qi_h[bi].conj().T @ qi_h[bi], np.eye(ell), atol=1e-13)
            np.testing.assert_allclose(qi_h[bi] @ (qi_h[bi].conj().T @ y_ill[bi]), y_ill[bi], rtol=1e-12, atol=1e-12)

        # Rank-deficient + zero slice
        sv_rd = np.concatenate([np.geomspace(1.0, 0.1, 6), np.zeros(ell - 6)])
        y_rd = _rand_panel(rng, n, ell, [sv_rd for _ in range(batch_b)], dtype)
        if batch_b >= 2:
            y_rd[-1] = 0.0
        y_rd_d = device_put_process_local(y_rd, face2)
        qr_f, okr_f = _qr_fb(y_rd_d)
        qr_n, okr_n = _qr_nofb(y_rd_d)
        qr_s, okr_s = _qr_summa(y_rd_d)
        assert bool(jax.device_get(okr_f)) is False
        assert bool(jax.device_get(okr_n)) is False
        assert bool(jax.device_get(okr_s)) is False
        assert np.all(np.isfinite(np.asarray(jax.device_get(qr_n))))
        qf_h = np.asarray(jax.device_get(qr_f))
        qs_h = np.asarray(jax.device_get(qr_s))
        np.testing.assert_allclose(qf_h[0] @ qf_h[0].conj().T, qs_h[0] @ qs_h[0].conj().T, atol=1e-12)
        if batch_b >= 2:
            assert float(np.max(np.abs(qf_h[-1]))) == 0.0


def test_w44_face_chol_qr2_unset_budget_avoids_64mib_summa_collapse(monkeypatch):
    """When lxkit.memory.run() has no budget (or room_bytes=nan), face_chol_qr2 uses
    _FACE_CHOL_QR_GRAM_MAX_BYTES (4 GiB) instead of collapsing to the 64 MiB floor,
    while exhausted room_bytes=0 still respects the floor."""
    import importlib
    import jax
    from jax.sharding import NamedSharding, PartitionSpec as P
    import distrib_la
    from distrib_la import chol_qr
    dla_matmul = importlib.import_module("distrib_la.matmul")
    from lxkit import memory as lx_memory
    from common.collectives import device_put_process_local

    mesh = _mesh_cpu(2, 2)
    face = NamedSharding(mesh, P(None, "x", "y"))
    rep = NamedSharding(mesh, P())
    rng = np.random.default_rng(4415)

    # Simulate an unset budget (like standalone benchmark runners before resolve_device_budget_gb)
    # and a tiny floor (< gram_bytes for b=2, ell=12 c128 = 5*16*2*144 = 23040 B).
    monkeypatch.setattr(lx_memory, "run", lambda: {})
    monkeypatch.setattr(chol_qr, "_FACE_CHOL_QR_GRAM_MIN_BYTES", 1024)

    summa_calls = []
    orig_matmul = dla_matmul.matmul

    def _spy_matmul(*args, **kwargs):
        summa_calls.append(1)
        return orig_matmul(*args, **kwargs)

    monkeypatch.setattr(dla_matmul, "matmul", _spy_matmul)

    y_np = _rand_panel(rng, 24, 12, [np.geomspace(1.0, 0.2, 12) for _ in range(2)], np.complex128)
    y_d = device_put_process_local(y_np, face)

    # Unset budget (room_bytes=None -> nan) MUST stay on the row-slab fast path (0 SUMMA calls)
    @distrib_la.cuda_lhs_jit(mesh, out_shardings=(face, rep))
    def _qr_unset(y):
        return distrib_la.face_chol_qr2(y, mesh, fallback_eigh=False, return_ok=True)

    q_u, ok_u = _qr_unset(y_d)
    assert bool(jax.device_get(ok_u)) is True
    assert summa_calls == [], "Unset budget collapsed gram_cap to floor and fell back to SUMMA!"

    # Explicit room_bytes=float('nan') also stays on the row-slab fast path
    @distrib_la.cuda_lhs_jit(mesh, out_shardings=(face, rep))
    def _qr_nan(y):
        return distrib_la.face_chol_qr2(
            y, mesh, fallback_eigh=False, return_ok=True, room_bytes=float("nan"),
        )

    _, ok_n = _qr_nan(y_d)
    assert bool(jax.device_get(ok_n)) is True
    assert summa_calls == []

    # Exhausted room_bytes=0 MUST still respect the floor and take SUMMA when gram > floor
    @distrib_la.cuda_lhs_jit(mesh, out_shardings=(face, rep))
    def _qr_zero_room(y):
        return distrib_la.face_chol_qr2(
            y, mesh, fallback_eigh=False, return_ok=True, room_bytes=0,
        )

    _, ok_z = _qr_zero_room(y_d)
    assert bool(jax.device_get(ok_z)) is True
    assert len(summa_calls) > 0, "Expected room_bytes=0 with gram > floor to take SUMMA fallback"


# ---------------------------------------------------------------------------
# 2. plan.py ELPA speed crossover & resolve.py nb >= P exemption
# ---------------------------------------------------------------------------


def test_w44_plan_elpa_crossover_and_decide_route(monkeypatch):
    """ELPA speed profile keeps nb=1 on local rocSOLVER up to n=11264 (P=4) / n=13312 (P=16)
    c128 and n=16384 (P=4) f64, keeps nb>=2 local at P=4, and still enforces HBM budget."""
    pm = importlib.import_module("distrib_la.plan")
    resolve = importlib.import_module("distrib_la.resolve")

    # P=4 (intra-node Frontier, per_node=8), nb=1
    pref_4_11k, u4, eta4_11k = pm._speed_prefers_distributed(
        1, 11264, 4, np.complex128, op="eigh", backend="elpa", per_node=8,
    )
    pref_4_12k, _, eta4_12k = pm._speed_prefers_distributed(
        1, 12288, 4, np.complex128, op="eigh", backend="elpa", per_node=8,
    )
    assert pref_4_11k is False and eta4_11k < u4
    assert pref_4_12k is True and eta4_12k > u4

    # P=4, nb=1, float64
    pref_4_f64_16k, _, _ = pm._speed_prefers_distributed(
        1, 16384, 4, np.float64, op="eigh", backend="elpa", per_node=8,
    )
    pref_4_f64_18k, _, _ = pm._speed_prefers_distributed(
        1, 18432, 4, np.float64, op="eigh", backend="elpa", per_node=8,
    )
    assert pref_4_f64_16k is False
    assert pref_4_f64_18k is True

    # P=16 (multi-node Frontier, per_node=8), nb=1
    pref_16_13k, u16, eta16_13k = pm._speed_prefers_distributed(
        1, 13312, 16, np.complex128, op="eigh", backend="elpa", per_node=8,
    )
    pref_16_14k, _, eta16_14k = pm._speed_prefers_distributed(
        1, 14336, 16, np.complex128, op="eigh", backend="elpa", per_node=8,
    )
    assert pref_16_13k is False and eta16_13k < u16
    assert pref_16_14k is True and eta16_14k > u16

    # P=4, nb >= 2: u_local >= 0.50 > eta0=0.45 -> always local while fitting HBM
    for n_big in (12288, 16384, 32768):
        pref_nb2, u2, eta2 = pm._speed_prefers_distributed(
            2, n_big, 4, np.complex128, op="eigh", backend="elpa", per_node=8,
        )
        assert pref_nb2 is False and u2 >= eta2

    # CUDA cuSOLVERMp profile remains untouched
    pref_cuda, _, _ = pm._speed_prefers_distributed(
        1, 8192, 4, np.complex128, op="eigh", backend="cusolvermp", per_node=4,
    )
    assert pref_cuda is True

    # decide_route on ROCM mesh auto-selects ELPA speed profile even when backend=None
    m4 = _fake_mesh(2, 2, "ROCM")
    monkeypatch.setattr(pm, "mesh_platform", lambda _m: "ROCM")
    monkeypatch.setattr(resolve, "mesh_platform", lambda _m: "ROCM")

    dec_8k = pm.decide_route(
        "eigh", nb=1, n=8192, dtype=np.complex128, mesh=m4,
        room=int(50 * _GB), per_node=8, whole_mesh_available=True, record=False,
    )
    assert dec_8k.local_batch is True

    dec_12k = pm.decide_route(
        "eigh", nb=1, n=12288, dtype=np.complex128, mesh=m4,
        room=int(50 * _GB), per_node=8, whole_mesh_available=True, record=False,
    )
    assert dec_12k.local_batch is False

    # Tight HBM room still forces distributed-face even below the speed crossover
    dec_tight = pm.decide_route(
        "eigh", nb=1, n=8192, dtype=np.complex128, mesh=m4,
        room=4 * _GIB, per_node=8, whole_mesh_available=True, record=False,
    )
    assert dec_tight.local_batch is False


def test_w44_resolve_nb_ge_p_exempt_from_one_device_ceiling(monkeypatch):
    """Full batches (nb >= P) are exempt from ONE_DEVICE_CEILING_BY_RANKS so parallel
    rocSOLVER runs whenever single_ws <= room, while HBM capacity and nb < P ceilings remain."""
    pm = importlib.import_module("distrib_la.plan")
    resolve = importlib.import_module("distrib_la.resolve")
    from lxkit import memory as lx_memory

    # Ceiling applies when nb is None or nb < P, and is exempt (None) when nb >= P
    assert resolve.one_device_ceiling_n("eigh", "ROCM", ranks=16) == 10240
    assert resolve.one_device_ceiling_n("eigh", "ROCM", ranks=16, nb=1) == 10240
    assert resolve.one_device_ceiling_n("eigh", "ROCM", ranks=16, nb=15) == 10240
    assert resolve.one_device_ceiling_n("eigh", "ROCM", ranks=16, nb=16) is None
    assert resolve.one_device_ceiling_n("eigh", "ROCM", ranks=16, nb=32) is None
    assert resolve.one_device_ceiling_n("eigh", "ROCM", ranks=64, nb=64) is None

    room_mi250x = int(51.94 * _GB)
    unit = pm.analytic_op_bytes("eigh", 1)
    expected_room_n = math.isqrt(room_mi250x // unit)
    assert expected_room_n > 16384
    assert resolve.one_device_max_n("eigh", "ROCM", room_mi250x, ranks=16, nb=1) == 10240
    assert resolve.one_device_max_n("eigh", "ROCM", room_mi250x, ranks=16, nb=16) == expected_room_n

    m16 = _fake_mesh(4, 4, "ROCM")
    monkeypatch.setattr(resolve, "mesh_platform", lambda _m: "ROCM")
    monkeypatch.setattr(pm, "mesh_platform", lambda _m: "ROCM")
    monkeypatch.setattr(resolve, "announce_once", lambda *a, **k: False)
    monkeypatch.setattr(lx_memory, "run", lambda: {"budget": room_mi250x})

    # nb=16, n=12288 on P=16 fits 51.94 GB (19.3 GiB) -> ONE_DEVICE (parallel rocSOLVER)
    assert resolve._size_route("eigh", m16, 12288, room=room_mi250x, nb=16) == resolve.ONE_DEVICE
    # nb=1 or nb=None at n=12288 on P=16 still routes to ELPA
    assert resolve._size_route("eigh", m16, 12288, room=room_mi250x, nb=1) is None
    assert resolve._size_route("eigh", m16, 12288, room=room_mi250x) is None
    # Tight 16 GiB room still forces ELPA even for nb=16 (19.3 GiB > 16 GiB)
    assert resolve._size_route("eigh", m16, 12288, room=16 * _GIB, nb=16) is None

    # _size_routed_library matches: nb=16 at n=12288 stays local; n=24576 (> 51.94 GB) uses ELPA
    assert pm._size_routed_library("eigh", "distributed", m16, 12288, "elpa", nb=16) is False
    assert pm._size_routed_library("eigh", "distributed", m16, 24576, "elpa", nb=16) is True
    assert pm._size_routed_library("eigh", "distributed", m16, 12288, "elpa") is True


# ---------------------------------------------------------------------------
# 3. _elpa._last_row_coupled lax.cond fast-path & parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [np.float64, np.complex128])
def test_w44_elpa_last_row_coupled_cond_fast_path_and_parity(dtype):
    """_last_row_coupled skips all 3 _swap calls via lax.cond when last row is coupled
    and preserves exact eigensolve parity on 2D and 3D (coupled, decoupled tail, diagonal)."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from distrib_la import _elpa as elpa

    mesh = _mesh_cpu(2, 2)
    is_cpx = np.dtype(dtype) == np.dtype(np.complex128)
    rng = np.random.default_rng(4430 + 10 * int(is_cpx))

    def _herm_mat(m: int):
        x = rng.standard_normal((m, m)) + (1j * rng.standard_normal((m, m)) if is_cpx else 0.0)
        return (0.5 * (x + x.conj().T)).astype(dtype)

    n = 12
    # 2D fully coupled -> no_swap fast path
    a_cpl = _herm_mat(n)
    a_cpl_sh = jax.device_put(a_cpl, NamedSharding(mesh, P("x", "y")))

    @jax.jit
    def _solve_2d(x):
        return elpa._last_row_coupled(jnp.linalg.eigh, mesh=mesh)(x)

    w_c, q_c = _solve_2d(a_cpl_sh)
    wc_h, qc_h = np.asarray(w_c), np.asarray(q_c)
    assert np.linalg.norm(a_cpl @ qc_h - qc_h * wc_h[None, :]) < 1e-12 * np.linalg.norm(a_cpl)
    assert np.linalg.norm(qc_h.conj().T @ qc_h - np.eye(n)) < 1e-12

    # Compiled HLO uses conditional (lax.cond) around swaps with a single solve
    hlo_2d = _solve_2d.lower(a_cpl_sh).compile().as_text()
    assert "conditional" in hlo_2d

    # 2D decoupled tail -> swap branch moves coupled row to last row before solve
    a_dec = np.zeros((n, n), dtype=dtype)
    a_dec[:8, :8] = _herm_mat(8)
    a_dec[8:, 8:] = np.diag([-5.0, -6.0, -7.0, -8.0]).astype(dtype)
    a_dec_sh = jax.device_put(a_dec, NamedSharding(mesh, P("x", "y")))

    seen_coupled = []

    def _mock_solve_2d(x):
        x_np = np.asarray(x)
        seen_coupled.append(bool(np.any(x_np[-1, :-1] != 0)))
        return jnp.linalg.eigh(x)

    w_d, q_d = elpa._last_row_coupled(_mock_solve_2d, mesh=mesh)(a_dec_sh)
    assert seen_coupled == [True]
    wd_h, qd_h = np.asarray(w_d), np.asarray(q_d)
    assert np.linalg.norm(a_dec @ qd_h - qd_h * wd_h[None, :]) < 1e-12 * np.linalg.norm(a_dec)
    assert np.linalg.norm(qd_h.conj().T @ qd_h - np.eye(n)) < 1e-12

    # 3D: all-coupled batch (fast path) and heterogeneous decoupled+coupled+diagonal batch
    a3_all_cpl = np.stack([_herm_mat(n) for _ in range(3)], axis=0)
    a3_het = np.zeros((3, n, n), dtype=dtype)
    a3_het[0] = a_dec
    a3_het[1] = _herm_mat(n)
    a3_het[2] = np.diag(np.linspace(-2.0, 5.0, n)).astype(dtype)

    @jax.jit
    def _solve_3d(x):
        return elpa._last_row_coupled(jnp.linalg.eigh, mesh=mesh)(x)

    face3 = NamedSharding(mesh, P(None, "x", "y"))
    for a3 in (a3_all_cpl, a3_het):
        w3, q3 = _solve_3d(jax.device_put(a3, face3))
        w3_h, q3_h = np.asarray(w3), np.asarray(q3)
        for qi in range(3):
            scale = max(1.0, float(np.linalg.norm(a3[qi])))
            assert np.linalg.norm(a3[qi] @ q3_h[qi] - q3_h[qi] * w3_h[qi][None, :]) < 1e-12 * scale
            assert np.linalg.norm(q3_h[qi].conj().T @ q3_h[qi] - np.eye(n)) < 1e-12


# ---------------------------------------------------------------------------
# 4. Frontier ELPA RCCL build, C++ FFI guards, and profile suite hygiene
# ---------------------------------------------------------------------------


def test_w44_elpa_rccl_build_ffi_and_profile_suite_hygiene():
    """Verify Frontier ELPA RCCL default, C++ FFI SmallSlab/readback/omp guard,
    and frontier_profile_suite.py budget init, working sets, and roofline metrics."""
    build_sh = (_REPO / "config/frontier/build_elpa_hip.sh").read_text(encoding="utf-8")
    assert 'OPENMP="${LORRAX_ELPA_OPENMP:-0}"' in build_sh
    assert "--enable-gpu-ccl=rccl" in build_sh
    assert "--disable-openmp" in build_sh
    assert "--enable-openmp" in build_sh  # opt-in LORRAX_ELPA_OPENMP=1 fallback retained

    ffi_cc = (_REPO / "src/ffi/cpp/elpa/eigh_ffi.cc").read_text(encoding="utf-8")
    assert "struct SmallSlab" in ffi_cc
    assert "slab_teardown_free" in ffi_cc
    assert 'elpa_get(h, "omp_threads"' in ffi_cc
    assert 'get_int_opt(h, "gpu_tridiag")' in ffi_cc
    assert 'get_int_opt(h, "gpu_solve_tridi")' in ffi_cc
    assert 'get_int_opt(h, "gpu_trans_ev")' in ffi_cc
    assert "H->small_slab.reclaim_pending()" in ffi_cc

    suite_src = (_REPO / "tools/frontier_profile_suite.py").read_text(encoding="utf-8")
    assert "resolve_device_budget_gb" in suite_src
    assert '("kdft_m7/4x4x4_ns2_single", "kdft Mode 7 (4×4×4 single)", (4, 4, 4), 2, 256, False)' in suite_src
    assert '("kdft_m7/4x4x4_ns1_wparent", "kdft Mode 7 (4×4×4 wparent)", (4, 4, 4), 1, 256, True)' in suite_src
    assert '("kdft_m11/4x4x4_ns2_m11q", "kdft Mode 11 m11q (4×4×4)", (4, 4, 4), 2, 256, 8)' in suite_src
    assert '"metric": "tflops"' in suite_src

    # Verify A100_REFERENCES kconv_outer_dec uses compute-bound TF/s within A100 19.5 TF/s peak
    import sys
    tools_dir = str(_REPO / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)
    import frontier_profile_suite as fps
    for key in ("kconv_outer/5x5x1_outer_dec", "kconv_outer/4x4x4_outer_dec"):
        ref = fps.A100_REFERENCES[key]
        assert ref["metric"] == "tflops"
        assert 0.0 < ref["value"] <= fps.HARDWARE_PEAKS["A100_SXM4_40GB"]["fp64_tflops"]
