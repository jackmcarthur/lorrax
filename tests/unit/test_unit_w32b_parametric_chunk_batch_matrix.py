"""Wave 32B Permanent 4-Corner Parametric Chunk/Batch/Tile Cliff-Validation Suite.

Permanent regression suite guarding all 20 Scout #1 findings, Scout #2 core
fixes, and the disk-spill tier across all 4 material corners:
  - C1: Dense-k TR-broken metal (Fe 20^3 / Cu 24^3)
  - C2: Giant 500-1k atom supercell (P = 16..576)
  - C3: Small molecule / primitive cell (P = 1..16)
  - C4: Prime / non-divisible dimensions (side*m + 1, Q = 641, P+1, P-1)

Test groups:
  - Group A (``test_a_monotonicity_and_no_starvation``): Monotonicity in
    ``budget_gb in (2, 8, 28, 56)`` and anti-starvation invariants across 10
    chunk/tile planners.
  - Group B (``test_b_no_oom_jumps_across_corners``): Zero OOM jumps across all
    4 corners + tight ``budget_gb = 2``, ``"relaxed"`` pole budget fraction, and
    ``LORRAX_DISK_Q_SPILL=1`` bank residence.
  - Group C (``test_c_remainder_tail_execution``): Real ``P=1 (1x1)`` and
    ``P=4 (2x2)`` remainder tail rounds (``Q=5, B=4 -> real=1``) across
    ``leading_response_directions``, 3D & 4D ``_randomized_right_singular_vectors``
    (both rSVD fast path and fallback), ``distrib_la.leading_eigenvectors``
    ``ValueError`` parity on ``P=1`` and ``P=4``, ``downfold_run`` ragged-tail
    compile-count gate (``<= 2`` compiles across 6 chunks), and
    ``common.q_sweep`` batch sizing & tail padding.
  - Group D (``test_d_cross_p_parity``): Synthetic non-divisible dimensions
    (``N_mu = 19, Q = 5, real = 1``) comparing ``P=1 (1x1)`` vs ``P=4 (2x2)``
    across ``tangential_directions`` (3D & 4D), ``plan_windows`` disjoint exact
    coverage of ``[0, L)``, and ``w_dyson.dyson_sym_sweep_1q`` fused rank-local
    ``b_q = P`` vs ``1-q`` face parity + preserved ``NamedSharding``.
"""
from __future__ import annotations

from dataclasses import dataclass
import inspect
import math
import os
from types import SimpleNamespace
from unittest.mock import patch

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

# Import runtime before numpy/jax (tools/lint/test_runtime_first.py).
import runtime
import jax
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

assert hasattr(runtime, "__name__")
jax.config.update("jax_enable_x64", True)

GIB = 1 << 30
MIB = 1 << 20
BUDGET_GBS = (2, 8, 28, 56)
ALL_P = (1, 4, 9, 16, 36, 144, 576)


@dataclass(frozen=True)
class CornerSpec:
    """One parametric material corner in the 4-corner cliff-validation grid."""

    name: str
    corner: str
    nk: int
    nq_irr: int
    nb: int
    n_mu: int
    ns: int
    ngkmax: int
    fft_grid: tuple[int, int, int]
    p_values: tuple[int, ...]
    trs_allowed: bool = True
    nk_trs: int | None = None


@dataclass(frozen=True)
class CornerGrid:
    """Permanent 4-corner material/mesh parameter grid (C1..C4)."""

    c1_fe20: CornerSpec
    c1_cu24: CornerSpec
    c2_supercell_500: CornerSpec
    c2_supercell_1k: CornerSpec
    c3_small_prim: CornerSpec
    c4_prime_nondiv: CornerSpec

    def __iter__(self):
        return iter((
            self.c1_fe20,
            self.c1_cu24,
            self.c2_supercell_500,
            self.c2_supercell_1k,
            self.c3_small_prim,
            self.c4_prime_nondiv,
        ))

    def __len__(self) -> int:
        return 6


CORNER_GRID = CornerGrid(
    c1_fe20=CornerSpec(
        name="C1_fe_20x20x20_tr_broken",
        corner="C1",
        nk=8000,
        nq_irr=641,
        nb=256,
        n_mu=1024,
        ns=2,
        ngkmax=16384,
        fft_grid=(48, 48, 48),
        p_values=(4, 16, 36, 64),
        trs_allowed=False,
        nk_trs=32000,
    ),
    c1_cu24=CornerSpec(
        name="C1_cu_24x24x24_tr_broken",
        corner="C1",
        nk=13824,
        nq_irr=1021,
        nb=320,
        n_mu=1536,
        ns=2,
        ngkmax=20000,
        fft_grid=(54, 54, 54),
        p_values=(4, 16, 36, 64),
        trs_allowed=False,
        nk_trs=32000,
    ),
    c2_supercell_500=CornerSpec(
        name="C2_supercell_500_atom",
        corner="C2",
        nk=9,
        nq_irr=5,
        nb=60000,
        n_mu=60000,
        ns=1,
        ngkmax=200000,
        fft_grid=(120, 120, 120),
        p_values=(16, 36, 144, 576),
        trs_allowed=True,
    ),
    c2_supercell_1k=CornerSpec(
        name="C2_supercell_1k_atom",
        corner="C2",
        nk=1,
        nq_irr=1,
        nb=60000,
        n_mu=200000,
        ns=1,
        ngkmax=200000,
        fft_grid=(160, 160, 160),
        p_values=(16, 36, 144, 576),
        trs_allowed=True,
    ),
    c3_small_prim=CornerSpec(
        name="C3_small_prim_mol",
        corner="C3",
        nk=1,
        nq_irr=1,
        nb=48,
        n_mu=192,
        ns=1,
        ngkmax=4096,
        fft_grid=(24, 24, 24),
        p_values=(1, 4, 9, 16),
        trs_allowed=True,
    ),
    c4_prime_nondiv=CornerSpec(
        name="C4_prime_nondiv",
        corner="C4",
        nk=641,
        nq_irr=641,
        nb=137,
        n_mu=1021,
        ns=2,
        ngkmax=8191,
        fft_grid=(36, 36, 36),
        p_values=(1, 4, 9, 16, 36, 64, 144, 576),
        trs_allowed=False,
    ),
)


def _square_side(p: int) -> int:
    side = math.isqrt(int(p))
    assert side * side == int(p), f"expected square processor count, got P={p}"
    return side


def _fake_mesh(px: int, py: int) -> SimpleNamespace:
    size = int(px) * int(py)
    return SimpleNamespace(
        shape={"x": int(px), "y": int(py)},
        size=size,
        axis_names=("x", "y"),
        devices=np.empty((int(px), int(py)), dtype=object),
        local_devices=tuple(range(min(size, 4))),
    )


def _mesh1x1() -> Mesh:
    devs = jax.devices()
    if len(devs) < 1:
        pytest.skip("requires >= 1 virtual CPU device")
    return Mesh(np.asarray(devs[:1]).reshape(1, 1), ("x", "y"))


def _mesh2x2() -> Mesh:
    devs = jax.devices()
    if len(devs) < 4:
        pytest.skip("requires 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))


def _pick_param(fn, names: tuple[str, ...]) -> str | None:
    params = inspect.signature(fn).parameters
    for name in names:
        if name in params:
            return name
    return None


def _make_hermitian_psd(rng: np.random.Generator, n: int, rank: int | None = None) -> np.ndarray:
    r = n if rank is None else min(int(rank), int(n))
    u, _ = np.linalg.qr(rng.normal(size=(n, r)) + 1j * rng.normal(size=(n, r)))
    evals = np.linspace(5.0, 0.5, r, dtype=np.float64)
    mat = (u * evals[None, :]) @ u.conj().T
    return (0.5 * (mat + mat.conj().T)).astype(np.complex128)


def _make_lowrank_complex(rng: np.random.Generator, n: int, svals: np.ndarray) -> np.ndarray:
    r = int(len(svals))
    u, _ = np.linalg.qr(rng.normal(size=(n, r)) + 1j * rng.normal(size=(n, r)))
    v, _ = np.linalg.qr(rng.normal(size=(n, r)) + 1j * rng.normal(size=(n, r)))
    return ((u * np.asarray(svals, dtype=np.float64)[None, :]) @ v.conj().T).astype(np.complex128)


def _pad_square_np(arr: np.ndarray, n_pad: int) -> np.ndarray:
    n = int(arr.shape[-1])
    pad = int(n_pad) - n
    if pad <= 0:
        return np.array(arr, copy=True)
    widths = [(0, 0)] * (arr.ndim - 2) + [(0, pad), (0, pad)]
    return np.pad(arr, widths, mode="constant", constant_values=0.0)


def _col_extent_for(mesh: Mesh):
    py = int(mesh.shape["y"])
    return lambda k: max(py, ((int(k) + py - 1) // py) * py)


# ===========================================================================
# Group A: Monotonicity in budget_gb (2, 8, 28, 56) & anti-starvation
# ===========================================================================


def _check_a1_cd_knot_chunk() -> None:
    from gw.cd.sigma import knot_chunk
    from runtime.tiles import tile_units

    # Explicit prime-nq_irr overshoot regressions: never 32 > 30, never 128 > 80.
    kc_30 = knot_chunk(30, 30, ndev=16, nq_irr=641)
    assert 1 <= kc_30 <= 30 and kc_30 == 16, f"32 > 30 regression: got {kc_30}"
    kc_30_of_100 = knot_chunk(30, 100, ndev=16, nq_irr=641)
    assert 1 <= kc_30_of_100 <= 30 and kc_30_of_100 == 16, f"32 > 30 regression: got {kc_30_of_100}"
    kc_80 = knot_chunk(80, 200, ndev=64, nq_irr=641)
    assert 1 <= kc_80 <= 80 and kc_80 == 64, f"128 > 80 regression: got {kc_80}"

    # Parametric sweep across all P, prime/non-divisible nq_irr, and budget_gb.
    for p in (1, 4, 9, 16, 36, 64, 144, 576):
        q_cases = sorted({1, 5, 641, p + 1, max(1, p - 1)})
        for nq_irr in q_cases:
            zq_mult = p // math.gcd(nq_irr, p)
            for count in (15, 30, 80, 200):
                seq = []
                for gb in BUDGET_GBS:
                    units = tile_units(70 * MIB, count, cap_bytes=gb * GIB)
                    kc = knot_chunk(units, count, ndev=p, nq_irr=nq_irr)
                    assert 1 <= kc <= count, (p, nq_irr, count, units, kc)
                    assert kc <= units, f"knot_chunk exceeded units: {(p, nq_irr, count, units, kc)}"
                    if min(units, count) >= zq_mult:
                        assert kc % zq_mult == 0 and kc >= zq_mult, (p, nq_irr, zq_mult, units, kc)
                    seq.append(kc)
                assert seq == sorted(seq), f"non-monotonic knot_chunk across budgets: {(p, nq_irr, count, seq)}"


def _check_a2_loader_band_chunk() -> None:
    from gw.gflat_memory_model import loader_band_chunk
    from runtime.padding import padded_axis

    room_kw = _pick_param(loader_band_chunk, ("room_bytes", "budget_bytes"))

    for p in ALL_P:
        side = _square_side(p)
        mesh = _fake_mesh(side, side)
        # Direct floor=64 regression trigger where raw tile < 64 < nb_pad.
        for p_band in sorted({side, p}):
            chunk_reg = loader_band_chunk(
                nb=2000, nk=64, ns=2, ngkmax=200000, n_rmu=60000,
                mesh_xy=mesh, p_band=p_band, floor=64,
            )
            assert chunk_reg % p_band == 0, (
                f"loader_band_chunk floor=64 broke p_band divisibility: P={p}, p_band={p_band}, chunk={chunk_reg}"
            )
            nb_pad = padded_axis(2000, p_band, name="loader_reg").carrier
            assert p_band <= chunk_reg <= nb_pad

        for corner in CORNER_GRID:
            for p_band in sorted({side, p}):
                nb_pad = padded_axis(corner.nb, p_band, name="loader_corner").carrier
                for floor in (1, 16, 64):
                    ch = loader_band_chunk(
                        nb=corner.nb, nk=corner.nk, ns=corner.ns,
                        ngkmax=corner.ngkmax, n_rmu=corner.n_mu,
                        mesh_xy=mesh, p_band=p_band, floor=floor,
                    )
                    assert ch % p_band == 0, (corner.name, p, p_band, floor, ch)
                    assert p_band <= ch <= nb_pad, (corner.name, p, p_band, floor, ch, nb_pad)
                if room_kw is not None:
                    seq = [
                        loader_band_chunk(
                            nb=corner.nb, nk=corner.nk, ns=corner.ns,
                            ngkmax=corner.ngkmax, n_rmu=corner.n_mu,
                            mesh_xy=mesh, p_band=p_band, floor=64,
                            **{room_kw: gb * GIB},
                        )
                        for gb in BUDGET_GBS
                    ]
                    assert all(v % p_band == 0 for v in seq)
                    assert seq == sorted(seq), f"non-monotonic loader_band_chunk: {(corner.name, p, seq)}"


def _check_a3_response_bank_parent_span() -> None:
    from gw.response_bank import parent_span

    # Prime Q=641, P=64 regression: old balanced rounding shrank 64 -> 59 < P.
    span_28 = parent_span(641, layer=64, parent_bytes=128 * MIB, fixed_bytes=0, room_bytes=28 * GIB)
    assert span_28 >= 64, f"parent_span shrank below P=64 on Q=641: got {span_28}"
    span_def = parent_span(641, layer=64, parent_bytes=10 * MIB, fixed_bytes=0, room_bytes=None)
    assert span_def >= 64, f"parent_span(room=None) shrank below P=64 on Q=641: got {span_def}"

    # Across P and prime/non-divisible n_q >= P when one layer fits in span_cap.
    for p in (4, 9, 16, 36, 64):
        for n_q in (p, p + 1, 2 * p + 1, 641):
            seq = [
                parent_span(n_q, layer=p, parent_bytes=2 * MIB, fixed_bytes=0, room_bytes=gb * GIB)
                for gb in BUDGET_GBS
            ]
            assert all(p <= s <= n_q for s in seq), (
                f"parent_span violated P <= span <= n_q: P={p}, n_q={n_q}, seq={seq}"
            )
            assert seq == sorted(seq), f"non-monotonic parent_span: {(p, n_q, seq)}"

    # Monotonic growth with budget_gb when room is the binding constraint.
    grow = [
        parent_span(64, layer=1, parent_bytes=512 * MIB, fixed_bytes=0, room_bytes=gb * GIB)
        for gb in BUDGET_GBS
    ]
    assert grow == sorted(grow) and grow[-1] > grow[0], f"parent_span failed to scale with room: {grow}"


def _check_a4_subtile_plan_windows_and_2d_grid() -> None:
    from gw.subtile_stream import plan_windows, select_subtile_2d_grid

    # 1. plan_windows: orbit floor <= tile_bytes (catches g=48, rows=72 -> 96 +33% overshoot).
    cuts_48 = lambda: tuple(range(48, 480, 48))
    r_72, win_72 = plan_windows(480, 1024, cuts_48, tile_bytes=72 * 1024)
    assert r_72 == 48 and r_72 * 1024 <= 72 * 1024, f"plan_windows +33% overshoot: R={r_72}, win={win_72}"

    r_sweep = []
    for rows_t in (48, 71, 72, 95, 96, 120, 143, 144, 240, 480):
        r_val, _ = plan_windows(480, 1024, cuts_48, tile_bytes=rows_t * 1024)
        assert r_val <= rows_t and r_val % 48 == 0, (rows_t, r_val)
        r_sweep.append(r_val)
    assert r_sweep == sorted(r_sweep), f"non-monotonic plan_windows: {r_sweep}"

    cuts_960 = lambda: tuple(range(48, 960, 48))
    r_budgets = []
    for gb in BUDGET_GBS:
        tile_b = gb * GIB
        row_b = 64 * MIB
        r_val, _ = plan_windows(960, row_b, cuts_960, tile_bytes=tile_b)
        if tile_b >= 48 * row_b:
            assert r_val * row_b <= tile_b, (gb, r_val)
        r_budgets.append(r_val)
    assert r_budgets == sorted(r_budgets), f"non-monotonic plan_windows across budgets: {r_budgets}"

    # 2. select_subtile_2d_grid: asymmetric max_r=2, max_c=8 returns valid grid.
    sel_asym = select_subtile_2d_grid(
        local_rows=512,
        local_cols=2048,
        need_bytes_fn=lambda sr, sc: 100.0 if sc > 512 else 50.0,
        room_bytes=80.0,
        safety=0.90,
        max_row_slabs=2,
        max_col_slabs=8,
        ns=1,
    )
    assert sel_asym is not None, "asymmetric max_r=2, max_c=8 must return a valid grid"
    n_r, n_c, s_mu, s_nu = sel_asym
    assert 1 <= n_r <= 2 and 4 <= n_c <= 8 and s_mu >= 128 and 128 <= s_nu <= 512, sel_asym

    # 3. select_subtile_2d_grid: prefers balanced 2x2 over 4x1 when S >= 128.
    sel_bal = select_subtile_2d_grid(
        local_rows=1024,
        local_cols=1024,
        need_bytes_fn=lambda sr, sc: float(sr * sc),
        room_bytes=float(512 * 512) / 0.85,
        safety=0.90,
        max_slabs=16,
        ns=1,
    )
    assert sel_bal == (2, 2, 512, 512), f"expected balanced 2x2 over 4x1, got {sel_bal}"

    # 4. Monotonicity of total sub-tile count across budget_gb in (2, 8, 28, 56).
    areas = []
    for gb in BUDGET_GBS:
        sel = select_subtile_2d_grid(
            local_rows=4096,
            local_cols=4096,
            need_bytes_fn=lambda sr, sc: 60.0 * GIB * (sr / 4096.0) * (sc / 4096.0),
            room_bytes=float(gb * GIB),
            safety=0.90,
            max_slabs=16,
            ns=1,
        )
        assert sel is not None, f"expected valid 2D subtile grid at {gb} GiB"
        areas.append(sel[0] * sel[1])
    assert areas == sorted(areas, reverse=True), f"non-monotonic subtile grid area: {areas}"


def _check_a5_prime_nk_k_tile() -> None:
    from common.mtxel_sweep import SweepGeometry, kinetic_operator, plan_sweep
    from gw.qsgw_density import plan_density_scan

    mesh16 = _fake_mesh(4, 4)

    # 1. common.mtxel_sweep on prime nk=641 (k_cap ~ 106 >= 16; must NOT collapse to 1).
    geom_prime = SweepGeometry(
        mesh=mesh16, fft_grid=(16, 16, 16), ngkmax=512, nb=64, ns=1, nk=641, cell_volume=100.0,
    )
    op_prime = kinetic_operator(geom_prime, np.eye(3, dtype=np.float64))
    plan_p = plan_sweep(geom_prime, op_prime, room_bytes=28 * GIB)
    assert 16 <= plan_p.k_tile <= 641, f"mtxel_sweep collapsed on prime nk=641: k_tile={plan_p.k_tile}"

    # Monotonicity across budget_gb where 0.25*room binds at 2 GiB (k_cap=15) and relaxes at 8..56 GiB (k_cap=18 >= 16).
    mesh64 = _fake_mesh(8, 8)
    geom_mono = SweepGeometry(
        mesh=mesh64, fft_grid=(16, 16, 16), ngkmax=4096, nb=1024, ns=1, nk=641, cell_volume=100.0,
    )
    op_mono = kinetic_operator(geom_mono, np.eye(3, dtype=np.float64))
    k_seq_m = [plan_sweep(geom_mono, op_mono, room_bytes=gb * GIB).k_tile for gb in BUDGET_GBS]
    assert k_seq_m == sorted(k_seq_m), f"non-monotonic mtxel_sweep k_tile: {k_seq_m}"
    assert k_seq_m[-1] >= 16, f"mtxel_sweep starved at 56 GiB on prime nk=641: {k_seq_m}"

    # 2. gw.qsgw_density on prime n_k=641 (k_cap ~ 142 >= 16; must NOT collapse to 1).
    dplan_p = plan_density_scan(
        mesh=mesh16, n_k=641, nb_carrier=64, n_active=32, ns=1, ngkmax=2048,
        n_grid=16 ** 3, have_U=True, budget_bytes=28 * GIB, room_bytes=28 * GIB,
    )
    assert dplan_p.route == "g_split"
    assert 16 <= dplan_p.k_tile <= 641, f"qsgw_density collapsed on prime n_k=641: k_tile={dplan_p.k_tile}"

    k_seq_d = [
        plan_density_scan(
            mesh=mesh16, n_k=641, nb_carrier=512, n_active=256, ns=1, ngkmax=4096,
            n_grid=32 ** 3, have_U=True, budget_bytes=56 * GIB, room_bytes=gb * GIB,
        ).k_tile
        for gb in BUDGET_GBS
    ]
    assert k_seq_d == sorted(k_seq_d), f"non-monotonic qsgw_density k_tile: {k_seq_d}"
    assert k_seq_d[-1] >= 16, f"qsgw_density starved at 56 GiB on prime n_k=641: {k_seq_d}"


def _check_a6_route_g_band_chunk_widths() -> None:
    from isdf.route_g import route_g_band_chunk_widths

    room_kw = _pick_param(route_g_band_chunk_widths, ("room_bytes", "budget_bytes"))
    assert room_kw is not None, "route_g_band_chunk_widths must accept room_bytes (or budget_bytes)"

    dev_widths = []
    for gb in BUDGET_GBS:
        w1, w2 = route_g_band_chunk_widths(
            n_pc=16, ns=2, b=1024, ngk_l=100000, nb_tot=512,
            psi_source="resident", **{room_kw: gb * GIB},
        )
        assert w1 == w2 and 1 <= w1 <= 512
        dev_widths.append(w1)

    assert dev_widths == sorted(dev_widths), f"non-monotonic route_g_band_chunk_widths: {dev_widths}"
    assert dev_widths[-1] > dev_widths[0], f"device route failed to scale with room_bytes: {dev_widths}"
    assert dev_widths[2] > 8 and dev_widths[3] > 8, (
        f"device route starved to 1..8 at 28..56 GiB: {dev_widths}"
    )

    # Host-streaming route stays conservatively bounded relative to device route.
    w_host, _ = route_g_band_chunk_widths(
        n_pc=16, ns=2, b=1024, ngk_l=100000, nb_tot=512,
        psi_source="host", **{room_kw: 56 * GIB},
    )
    assert 1 <= w_host <= dev_widths[-1]


def _check_a7_refine_face_subtile_allq() -> None:
    from centroid import refine_face as rf

    plan_fn = getattr(rf, "_subtile_plan_allq", None)
    for local_dim in (512, 1024, 2048):
        raw_subs = [
            rf._subtile_count_allq(local_dim, 2, 32000, 64, room_bytes=gb * GIB)
            for gb in BUDGET_GBS
        ]
        assert raw_subs == sorted(raw_subs, reverse=True), (
            f"non-monotonic _subtile_count_allq for local_dim={local_dim}: {raw_subs}"
        )
        if callable(plan_fn):
            plans = [
                plan_fn(local_dim, 2, 32000, 64, room_bytes=gb * GIB)
                for gb in BUDGET_GBS
            ]
            widths = [-(-local_dim // n_s) for n_s, _ in plans]
            k_blks = [k_b for _, k_b in plans]
            assert k_blks == sorted(k_blks), (
                f"non-monotonic _subtile_plan_allq k_blk for local_dim={local_dim}: {plans}"
            )
            assert all(w >= 128 for w in widths), (
                f"_subtile_plan_allq starved < 128 at nk_trs=32000, ns=2: local_dim={local_dim}, "
                f"plans={plans}, widths={widths}"
            )
            assert all(1 <= k_b < 32000 for k_b in k_blks), (
                f"expected k-blocking at nk_trs=32000, ns=2: {plans}"
            )
        else:
            widths = [-(-local_dim // n_s) for n_s in raw_subs]
            assert widths[2] >= 128 and widths[3] >= 128, (
                f"_subtile_count_allq starved < 128 at nk_trs=32000, ns=2: local_dim={local_dim}, "
                f"n_subs={raw_subs}, widths={widths}"
            )


def _check_a8_bse_plan_w_blocks() -> None:
    from bse.bse_stack_matvec import plan_w_blocks

    room_kw = _pick_param(plan_w_blocks, ("room_bytes", "budget_bytes"))
    assert room_kw is not None, "bse.bse_stack_matvec.plan_w_blocks must accept room_bytes"

    for nk in (13824, 32768):
        areas = []
        blocks = []
        for gb in BUDGET_GBS:
            (bm, nm), (bn, nn) = plan_w_blocks(
                "xla", nk=nk, ns=2, mu_loc=256, nu_loc=256, n_c=64, rank=32,
                **{room_kw: gb * GIB},
            )
            assert bm * nm >= 256 and bn * nn >= 256
            areas.append(bm * bn)
            blocks.append((bm, bn))
        assert areas == sorted(areas), f"non-monotonic plan_w_blocks area at nk={nk}: {blocks}"
        assert areas[-1] > areas[0], f"plan_w_blocks did not scale with room_bytes at nk={nk}: {blocks}"
        assert areas[2] > 64 and areas[3] > 64, (
            f"plan_w_blocks starved to 8x8 at nk={nk}, 28..56 GiB: {blocks}"
        )


def _check_a9_chi_row_bytes_direct_stream() -> None:
    from gw.chi0_kernels import _chi_row_bytes_for
    from gw.subtile_stream import plan_windows
    from runtime.tiles import tile_units

    params = inspect.signature(_chi_row_bytes_for).parameters
    assert "q_store" in params, "_chi_row_bytes_for must accept q_store"
    nq_kw = _pick_param(_chi_row_bytes_for, ("n_q_out", "nq_out", "n_q"))
    assert nq_kw is not None, "_chi_row_bytes_for must accept n_q_out"

    # Fe 20^3 dense-k geometry (nk=8000, nk_in=286, n_q_out=286, ns=2, n_out=16, nu=512).
    nk, nk_in, n_q_out, nb_full, ns, n_out, greens, nu = 8000, 286, 286, 256, 2, 16, 2, 512
    rb_direct = _chi_row_bytes_for(
        nk=nk, nk_in=nk_in, nb_full=nb_full, ns=ns, n_out=n_out,
        greens=greens, nu=nu, q_store=True, **{nq_kw: n_q_out},
    )
    rb_full = _chi_row_bytes_for(
        nk=nk, nk_in=nk_in, nb_full=nb_full, ns=ns, n_out=n_out,
        greens=greens, nu=nu, q_store=False, **{nq_kw: n_q_out},
    )
    expected_direct = 16 * (
        greens * nk_in * ns * ns * nu + 2 * n_q_out * nu + nk_in * ns * nb_full
    )
    expected_full = 16 * (
        greens * nk_in * ns * ns * nu + 2 * n_out * nk * nu + nk_in * ns * nb_full
    )
    assert rb_direct == expected_direct, f"direct stream row bytes mismatch: got {rb_direct}, want {expected_direct}"
    assert rb_full == expected_full, f"full stream row bytes mismatch: got {rb_full}, want {expected_full}"
    assert rb_direct < 0.1 * rb_full

    r_direct = tile_units(rb_direct, 512)
    assert r_direct >= 16, f"Fe 20^3 direct stream starved below R=16: R={r_direct}, row_bytes={rb_direct}"
    r_win, _ = plan_windows(512, rb_direct, lambda: tuple(range(16, 512, 16)))
    assert r_win >= 16, f"Fe 20^3 plan_windows starved below R=16: R={r_win}"


def test_a_monotonicity_and_no_starvation():
    """Group A: 4-corner monotonicity in budget_gb (2, 8, 28, 56) & anti-starvation."""
    assert len(CORNER_GRID) == 6
    _check_a1_cd_knot_chunk()
    _check_a2_loader_band_chunk()
    _check_a3_response_bank_parent_span()
    _check_a4_subtile_plan_windows_and_2d_grid()
    _check_a5_prime_nk_k_tile()
    _check_a6_route_g_band_chunk_widths()
    _check_a7_refine_face_subtile_allq()
    _check_a8_bse_plan_w_blocks()
    _check_a9_chi_row_bytes_direct_stream()


# ===========================================================================
# Group B: Zero OOM jumps across 4 corners + tight budget_gb = 2 & disk tier
# ===========================================================================



def _check_b2_distrib_la_panel_budget() -> None:
    from distrib_la.matmul import _PANEL_ROOM_CAP_MAX, _PANEL_ROOM_CAP_MIN, _panel_budget_bytes
    from lxkit import memory

    # Exact regression: out_tile = 4.44 GB vs room_cap = 512 MiB (P=144, N=200k, room=8 GiB).
    px = py = 12
    n_big = 200000
    out_tile = 16 * math.ceil(n_big / px) * math.ceil(n_big / py)
    room_8g = 8 * GIB
    room_cap_8g = memory.room_cap_bytes(
        0.10, floor=_PANEL_ROOM_CAP_MIN, ceil=_PANEL_ROOM_CAP_MAX, room_bytes=room_8g,
    )
    assert out_tile > 4 * GIB and room_cap_8g == 512 * MIB
    got_8g = _panel_budget_bytes(
        16, 1, (1, n_big, n_big), (1, n_big, n_big), n_big, n_big, px, py, room=room_8g,
    )
    assert got_8g <= room_cap_8g, (
        f"_panel_budget_bytes ignored room_cap when out_tile > room_cap: "
        f"got {got_8g / MIB:.1f} MiB > room_cap {room_cap_8g / MIB:.1f} MiB"
    )

    # All 4 corners + tight budget_gb = 2 strictly <= room_cap.
    for corner in CORNER_GRID:
        for p in corner.p_values[:2]:
            side = _square_side(p)
            for gb in (2, 8, 28, 56):
                room_b = gb * GIB
                rcap = memory.room_cap_bytes(
                    0.10, floor=_PANEL_ROOM_CAP_MIN, ceil=_PANEL_ROOM_CAP_MAX, room_bytes=room_b,
                )
                got = _panel_budget_bytes(
                    16, 1, (1, corner.n_mu, corner.n_mu), (1, corner.n_mu, corner.n_mu),
                    corner.n_mu, corner.n_mu, side, side, room=room_b,
                )
                assert 0 < got <= rcap, (corner.name, p, gb, got, rcap)

    # Regression for room=0 / negative / RoomExhausted OOM bug (must clamp to floor=64 MiB, NOT 2 GiB).
    from distrib_la import RoomExhausted, summa_panel_bytes
    assert summa_panel_bytes is _panel_budget_bytes
    for exhausted in (0, 0.0, -1, -1024.0, RoomExhausted("test", 1, 0)):
        pb = memory.panel_budget_bytes(
            0.10, floor=_PANEL_ROOM_CAP_MIN, ceil=_PANEL_ROOM_CAP_MAX, room_bytes=exhausted,
        )
        assert pb == _PANEL_ROOM_CAP_MIN, (exhausted, pb)
        got_ex = summa_panel_bytes(
            16, 1, (1, n_big, n_big), (1, n_big, n_big), n_big, n_big, px, py, room=exhausted,
        )
        assert got_ex == _PANEL_ROOM_CAP_MIN, (
            f"summa_panel_bytes expanded to {got_ex / MIB:.1f} MiB on room={exhausted!r}; "
            f"expected floor {_PANEL_ROOM_CAP_MIN / MIB:.1f} MiB"
        )
    # Invalid / non-finite room_bytes falls back safely to ceil without crashing.
    for invalid in (True, False, float("nan"), float("inf"), float("-inf")):
        pb_inv = memory.panel_budget_bytes(
            0.10, floor=_PANEL_ROOM_CAP_MIN, ceil=_PANEL_ROOM_CAP_MAX, room_bytes=invalid,
        )
        assert pb_inv == _PANEL_ROOM_CAP_MAX, (invalid, pb_inv)


def _check_b3_qsgw_head_wing_k_block() -> None:
    from gw import qsgw_head
    from runtime.tiles import TILE_BYTES

    fn = qsgw_head.head_wing_k_block

    # 1. Dense-k corner (Fe 20^3) under TILE_BYTES and tight cap (256 MiB).
    for cap in (int(TILE_BYTES), 256 * MIB):
        kb_fe = fn(nk=8000, nbx=200, nby=200, freq_block=2, n_vertex=3, tile_bytes=cap)
        assert 1 <= kb_fe <= 8000
        assert 4 * 2 * 3 * 16 * kb_fe * 200 * 200 <= cap

    # 2. Giant supercell N_b = 60k, P = 16 (px=4, py=4 -> nbx = nby = 15_000):
    #    head_wing_k_block clamps to 1 and head_wing_block_plan bounds (fb, k, bx, by) <= cap!
    nbx_60k = 60000 // 4
    nby_60k = 60000 // 4
    assert fn(nk=9, nbx=nbx_60k, nby=nby_60k, freq_block=2, n_vertex=3) == 1
    assert hasattr(qsgw_head, "head_wing_block_plan"), "gw.qsgw_head must expose head_wing_block_plan"
    for cap in (int(TILE_BYTES), 256 * MIB):
        fb_eff, k_blk, bx_t, by_t = qsgw_head.head_wing_block_plan(
            nk=9, nbx=nbx_60k, nby=nby_60k, freq_block=2, n_vertex=3, tile_bytes=cap,
        )
        assert fb_eff == 1 and k_blk == 1
        assert 1 <= bx_t <= nbx_60k and 1 <= by_t <= nby_60k
        peak_60k = 4 * fb_eff * 3 * 16 * k_blk * bx_t * by_t
        assert peak_60k <= cap, (
            f"head_wing_block_plan peak {peak_60k / MIB:.1f} MiB > cap {cap / MIB:.1f} MiB at Nb=60k, P=16"
        )


def _check_b4_sketch_select_room_and_basis_width() -> None:
    from centroid.sketch_select import _basis_width, sketch_block_columns

    # Tight room_bytes = 2 GiB must respect <= 0.15 * room_bytes (not old 1 GiB floor).
    tight = 2 * GIB
    for n_rows_pad in (4096, 16384, 65536):
        m_b = sketch_block_columns(n_rows_pad, room_bytes=tight)
        assert m_b >= 1
        col_bytes = 16 * n_rows_pad
        if col_bytes <= int(0.15 * tight):
            assert m_b * col_bytes <= int(0.15 * tight), (
                f"sketch_block_columns overshot 0.15 * 2 GiB: n_rows_pad={n_rows_pad}, "
                f"m_b={m_b}, bytes={m_b * col_bytes / MIB:.1f} MiB > {0.15 * tight / MIB:.1f} MiB"
            )
        bw_auto = _basis_width(m_b, n_rows_pad=n_rows_pad)
        assert 1 <= bw_auto <= m_b, (
            f"_basis_width rounded UP past m_b: n_rows_pad={n_rows_pad}, m_b={m_b}, bw={bw_auto}"
        )

    # Monotonicity across BUDGET_GBS.
    cols_by_gb = [sketch_block_columns(16384, room_bytes=gb * GIB) for gb in BUDGET_GBS]
    assert cols_by_gb == sorted(cols_by_gb) and cols_by_gb[0] < cols_by_gb[2], cols_by_gb

    # _basis_width explicitly floors down to a multiple of chunk whenever m_b >= chunk.
    for m_b, chunk in ((300, 256), (500, 256), (641, 128), (1000, 256), (256, 256)):
        bw = _basis_width(m_b, chunk=chunk)
        assert 1 <= bw <= m_b and bw % chunk == 0, (m_b, chunk, bw)
    assert _basis_width(100, chunk=256) == 256


def _check_b5_bse_vq_interp_q_chunk(monkeypatch) -> None:
    from bse import vq_interp
    from runtime.tiles import TILE_BYTES

    sig = inspect.signature(vq_interp._batched_vq_relF)
    assert sig.parameters["q_chunk"].default is None, (
        f"_batched_vq_relF must default q_chunk=None (never hardcoded 48), got {sig.parameters['q_chunk'].default!r}"
    )

    # 1. Giant corner: N_mu = 60_000, N_G = 200_000 (never hardcoded 48; G-chunked <= TILE_BYTES).
    qc_huge, gc_huge = vq_interp._vq_relF_chunk_plan(64, 60000, 200000)
    assert qc_huge == 1, f"vq_interp must collapse q_chunk to 1 at N_mu=60k, N_G=200k; got {qc_huge}"
    assert 1 <= gc_huge < 200000 and 16 * 60000 * gc_huge <= int(TILE_BYTES), (qc_huge, gc_huge)

    # 2. Mid-scale corner: N_mu = 1024, N_G = 4096 -> q_chunk * per_q <= TILE_BYTES and < 48.
    n_mu_m, n_g_m = 1024, 4096
    qc_mid, gc_mid = vq_interp._vq_relF_chunk_plan(64, n_mu_m, n_g_m)
    per_q_b = 16 * (n_mu_m * n_g_m + n_mu_m * n_mu_m)
    assert gc_mid == n_g_m
    assert 1 <= qc_mid < 48 and qc_mid * per_q_b <= int(TILE_BYTES), (qc_mid, gc_mid)

    # Exercise _batched_vq_relF directly with a small real array under a tight TILE_BYTES cap
    # so real np.asarray / np.pad / tail-padding paths are verified at zero RAM cost.
    from runtime import tiles as _tiles
    n_mu_s, n_g_s, nq_s = 16, 64, 19
    per_q_s = 16 * (n_mu_s * n_g_s + n_mu_s * n_mu_s)
    tight_tile = 5 * per_q_s
    monkeypatch.setattr(_tiles, "TILE_BYTES", tight_tile)

    seen_widths: list[int] = []

    def _spy_relf_chunk(zg_b, v_b, vd_b):
        del v_b, vd_b
        seen_widths.append(int(zg_b.shape[0]))
        return np.zeros(int(zg_b.shape[0]), dtype=np.float64)

    monkeypatch.setattr(vq_interp, "_vq_relF_chunk", _spy_relf_chunk)
    monkeypatch.setattr(vq_interp.jnp, "asarray", lambda x, *a, **k: x)
    monkeypatch.setattr(vq_interp.jax, "device_get", lambda x: x)

    out_mid = vq_interp._batched_vq_relF(
        np.zeros((nq_s, n_mu_s, n_g_s), dtype=np.complex128),
        np.zeros((nq_s, n_g_s), dtype=np.float64),
        np.zeros((nq_s, n_mu_s, n_mu_s), dtype=np.complex128),
    )
    assert len(out_mid) == nq_s
    assert set(seen_widths) == {5}, f"Expected constant padded width 5 across 4 chunks, got {seen_widths}"
    assert max(seen_widths) * per_q_s <= tight_tile


def _check_b6_tangential_recipe_relaxed_pole_budget() -> None:
    from gw.tangential_recipe import shared_real_pole_v1_r3b

    relaxed = shared_real_pole_v1_r3b["relaxed"]
    assert "pole_budget_fraction" in relaxed, '"relaxed" tier must define pole_budget_fraction'
    assert relaxed["pole_budget_fraction"] == pytest.approx(1.0)
    for tier in ("production", "compact", "compact_narrow", "relaxed"):
        frac = float(shared_real_pole_v1_r3b[tier]["pole_budget_fraction"])
        assert 0.0 < frac <= 1.0, (tier, frac)


def _check_b7_tangential_screening_disk_q_spill(tmp_path, monkeypatch) -> None:
    from gw import tangential_screening as ts
    from lxkit import memory

    mesh = _fake_mesh(2, 2)
    sym = SimpleNamespace(trs_allowed=True, q_irr_full_idx=np.arange(4, dtype=np.int32))
    config = SimpleNamespace(debug=SimpleNamespace(write_w=False))

    class _FakeLedger:
        def preview(self, *, resident_bytes_per_rank, workspace_bytes_per_rank, concurrent_with):
            del workspace_bytes_per_rank, concurrent_with
            return {
                "available_device_bytes_per_rank": 12 * GIB,
                "aggregate_bytes_per_rank": int(resident_bytes_per_rank),
            }

        def reserve(self, *args, **kwargs):
            return None

    meta = SimpleNamespace(
        tangential_capacity=_FakeLedger(),
        tangential_recipe={},
        mu_basis=SimpleNamespace(n_canonical=64),
    )

    monkeypatch.setattr(memory, "room", lambda *, bucketed=True: 128 * GIB)
    with patch("gw.tangential_directions.line_width_bounds", return_value=()), \
         patch("gw.tangential_constructor.constructor_route", return_value=("local", {})), \
         patch("common.gpu_utils.host_bytes_per_process", return_value=256 * GIB):
        # Bank spills off device (2 * 10 GiB > 6 GiB half-budget) while fitting comfortably
        # in host RAM (0.30 * 256 GiB = 76.8 GiB): LORRAX_DISK_Q_SPILL=1 forces memory_kind="file"!
        with patch("file_io.tangential_store.tangential_bank_payload_bytes", return_value=10 * GIB):
            monkeypatch.setenv("LORRAX_DISK_Q_SPILL", "1")
            payload_disk, receipt_disk = ts._bank_residence(
                meta, config, mesh_xy=mesh, sym=sym, root=tmp_path, label="disk_spill_on", photon=None,
            )
            assert payload_disk is not None, f"expected ResidentBankPayload under LORRAX_DISK_Q_SPILL=1: {receipt_disk}"
            assert payload_disk.memory_kind == "file", (
                f"LORRAX_DISK_Q_SPILL=1 must yield memory_kind=='file', got {payload_disk.memory_kind!r} ({receipt_disk})"
            )

            monkeypatch.delenv("LORRAX_DISK_Q_SPILL", raising=False)
            payload_host, receipt_host = ts._bank_residence(
                meta, config, mesh_xy=mesh, sym=sym, root=tmp_path, label="disk_spill_off_host", photon=None,
            )
            assert payload_host is not None
            assert payload_host.memory_kind == "host", (payload_host.memory_kind, receipt_host)

        # Tiny bank fitting on device stays device-resident when LORRAX_DISK_Q_SPILL is unset.
        with patch("file_io.tangential_store.tangential_bank_payload_bytes", return_value=16 * MIB):
            monkeypatch.delenv("LORRAX_DISK_Q_SPILL", raising=False)
            payload_dev, receipt_dev = ts._bank_residence(
                meta, config, mesh_xy=mesh, sym=sym, root=tmp_path, label="disk_spill_off_dev", photon=None,
            )
            assert payload_dev is not None
            assert payload_dev.memory_kind == "device", (payload_dev.memory_kind, receipt_dev)


def test_b_no_oom_jumps_across_corners(tmp_path, monkeypatch):
    """Group B: Zero OOM jumps across 4 corners + tight 2 GiB + relaxed cap + disk spill."""
    _check_b2_distrib_la_panel_budget()
    _check_b3_qsgw_head_wing_k_block()
    _check_b4_sketch_select_room_and_basis_width()
    _check_b5_bse_vq_interp_q_chunk(monkeypatch)
    _check_b6_tangential_recipe_relaxed_pole_budget()
    _check_b7_tangential_screening_disk_q_spill(tmp_path, monkeypatch)


# ===========================================================================
# Group C: Remainder tail execution (P=1 & P=4), compile gate, common.q_sweep
# ===========================================================================


def _assert_tail_zero_3d(q_arr, spectra, *, real: int, label: str) -> None:
    q_np = np.asarray(jax.device_get(q_arr))
    assert len(spectra) == q_np.shape[0], f"{label}: spectra len mismatch"
    for i in range(real):
        assert len(spectra[i]) >= 1, f"{label}: real slot {i} dropped all directions"
    for i in range(real, q_np.shape[0]):
        assert len(spectra[i]) == 0, f"{label}: synthetic tail slot {i} has count={len(spectra[i])} != 0"
        assert np.all(q_np[i] == 0.0), f"{label}: synthetic tail slot {i} has nonzero columns"


def _assert_tail_zero_4d(q_arr, spectra, *, real: int, label: str) -> None:
    q_np = np.asarray(jax.device_get(q_arr))
    assert len(spectra) == q_np.shape[0], f"{label}: 4D spectra outer len mismatch"
    for i in range(real):
        for j in range(q_np.shape[1]):
            assert len(spectra[i][j]) >= 1, f"{label}: real slot ({i},{j}) dropped all directions"
    for i in range(real, q_np.shape[0]):
        for j in range(q_np.shape[1]):
            assert len(spectra[i][j]) == 0, (
                f"{label}: synthetic 4D tail slot ({i},{j}) has count={len(spectra[i][j])} != 0"
            )
            assert np.all(q_np[i, j] == 0.0), f"{label}: synthetic 4D tail slot ({i},{j}) has nonzero columns"


def _check_c1_tangential_tail_rounds_p1_and_p4(monkeypatch) -> None:
    import distrib_la
    from common.collectives import device_put_process_local
    from gw import tangential_directions as td

    rng = np.random.default_rng(32001)
    # Tail round of Q = 5, B = 4 -> real = 1 real row + 3 synthetic tail rows (filled with
    # non-zero poison values so any leak of real_rows into tail slots is caught immediately).
    b_round, n_samp, real = 4, 2, 1

    # Small matrices (n=16 < _RSVD_MIN_N) for fallback & Hermitian leading directions.
    n_fb = 16
    a3_fb = np.stack([_make_hermitian_psd(rng, n_fb, rank=6) for _ in range(b_round)], axis=0)
    a4_fb = np.stack([
        np.stack([_make_hermitian_psd(rng, n_fb, rank=6) for _ in range(n_samp)], axis=0)
        for _ in range(b_round)
    ], axis=0)

    # Larger rank-4 matrices (n=80 >= _RSVD_MIN_N=64, max_rank=4 -> ell=36 < 40) for rSVD fast path.
    n_fast = 80
    svals4 = np.array([5.0, 3.0, 1.5, 0.8], dtype=np.float64)
    w3_fast = np.stack([_make_lowrank_complex(rng, n_fast, svals4) for _ in range(b_round)], axis=0)
    w4_fast = np.stack([
        np.stack([_make_lowrank_complex(rng, n_fast, svals4) for _ in range(n_samp)], axis=0)
        for _ in range(b_round)
    ], axis=0)

    for mesh_label, mesh in (("P1", _mesh1x1()), ("P4", _mesh2x2())):
        col_ext = _col_extent_for(mesh)
        ep_fb = distrib_la.plan("eigh", mesh, n=n_fb, backend="off")
        ep_fast = distrib_la.plan("eigh", mesh, n=n_fast, backend="off")

        face3 = NamedSharding(mesh, P(None, "x", "y"))
        face4 = NamedSharding(mesh, P(None, None, "x", "y"))
        batch3 = NamedSharding(mesh, P(("x", "y"), None, None))
        batch4 = NamedSharding(mesh, P(("x", "y"), None, None, None))

        a3_face = device_put_process_local(a3_fb, face3)
        a4_face = device_put_process_local(a4_fb, face4)
        a3_batch = device_put_process_local(a3_fb, batch3)
        a4_batch = device_put_process_local(a4_fb, batch4)

        # (iii) distrib_la.leading_eigenvectors(face_arr, ..., real_rows=1) MUST raise ValueError
        #       identically on BOTH P = 1 AND P = 4!
        with pytest.raises(ValueError):
            distrib_la.leading_eigenvectors(
                a3_face, 4, eigh_plan=ep_fb, column_extent=col_ext, real_rows=real,
            )

        # (i)-(ii) leading_response_directions on batch AND face (3D & 4D), real_rows=1.
        q_l3b, s_l3b = td.leading_response_directions(
            a3_batch, 4, eigh_plan=ep_fb, column_extent=col_ext, real_rows=real,
        )
        _assert_tail_zero_3d(q_l3b, s_l3b, real=real, label=f"{mesh_label}/lrd_3d_batch")

        q_l4b, s_l4b = td.leading_response_directions(
            a4_batch, 4, eigh_plan=ep_fb, column_extent=col_ext, real_rows=real,
        )
        _assert_tail_zero_4d(q_l4b, s_l4b, real=real, label=f"{mesh_label}/lrd_4d_batch")

        q_l3f, s_l3f = td.leading_response_directions(
            a3_face, 4, eigh_plan=ep_fb, column_extent=col_ext, real_rows=real,
        )
        _assert_tail_zero_3d(q_l3f, s_l3f, real=real, label=f"{mesh_label}/lrd_3d_face")

        q_l4f, s_l4f = td.leading_response_directions(
            a4_face, 4, eigh_plan=ep_fb, column_extent=col_ext, real_rows=real,
        )
        _assert_tail_zero_4d(q_l4f, s_l4f, real=real, label=f"{mesh_label}/lrd_4d_face")

        # _randomized_right_singular_vectors: fallback path (3D & 4D face, max_rank=None).
        fb_calls: list[tuple[int, int]] = []
        orig_rsv = distrib_la.right_singular_vectors

        def _spy_rsv(w_in, *args, **kwargs):
            fb_calls.append((int(w_in.ndim), int(w_in.shape[0])))
            return orig_rsv(w_in, *args, **kwargs)

        monkeypatch.setattr(distrib_la, "right_singular_vectors", _spy_rsv)
        try:
            fb_calls.clear()
            q_r3fb, s_r3fb = td._randomized_right_singular_vectors(
                a3_face, 1e-2, eigh_plan=ep_fb, column_extent=col_ext, real_rows=real, max_rank=None,
            )
            assert len(fb_calls) >= 1, f"{mesh_label}: expected fallback on 3D max_rank=None"
            _assert_tail_zero_3d(q_r3fb, s_r3fb, real=real, label=f"{mesh_label}/rsvd_3d_face_fallback")

            fb_calls.clear()
            q_r4fb, s_r4fb = td._randomized_right_singular_vectors(
                a4_face, 1e-2, eigh_plan=ep_fb, column_extent=col_ext, real_rows=real, max_rank=None,
            )
            assert len(fb_calls) >= 1, f"{mesh_label}: expected fallback on 4D max_rank=None"
            _assert_tail_zero_4d(q_r4fb, s_r4fb, real=real, label=f"{mesh_label}/rsvd_4d_face_fallback")

            # _randomized_right_singular_vectors: rSVD fast path (3D & 4D face + 3D batch, n=80, max_rank=4).
            w3_face = device_put_process_local(w3_fast, face3)
            w4_face = device_put_process_local(w4_fast, face4)
            w3_batch = device_put_process_local(w3_fast, batch3)

            fb_calls.clear()
            q_r3fast, s_r3fast = td._randomized_right_singular_vectors(
                w3_face, 1e-2, eigh_plan=ep_fast, column_extent=col_ext, real_rows=real, max_rank=4,
            )
            assert fb_calls == [], f"{mesh_label}: 3D face rSVD fast path unexpectedly fell back: {fb_calls}"
            _assert_tail_zero_3d(q_r3fast, s_r3fast, real=real, label=f"{mesh_label}/rsvd_3d_face_fast")
            np.testing.assert_allclose(s_r3fast[0], svals4, rtol=1e-10, atol=1e-11)

            fb_calls.clear()
            q_r3bfast, s_r3bfast = td._randomized_right_singular_vectors(
                w3_batch, 1e-2, eigh_plan=ep_fast, column_extent=col_ext, real_rows=real, max_rank=4,
            )
            assert fb_calls == [], f"{mesh_label}: 3D batch rSVD fast path unexpectedly fell back: {fb_calls}"
            _assert_tail_zero_3d(q_r3bfast, s_r3bfast, real=real, label=f"{mesh_label}/rsvd_3d_batch_fast")
            np.testing.assert_allclose(s_r3bfast[0], svals4, rtol=1e-10, atol=1e-11)

            q_r4fast, s_r4fast = td._randomized_right_singular_vectors(
                w4_face, 1e-2, eigh_plan=ep_fast, column_extent=col_ext, real_rows=real, max_rank=4,
            )
            _assert_tail_zero_4d(q_r4fast, s_r4fast, real=real, label=f"{mesh_label}/rsvd_4d_face_fast")
            for j in range(n_samp):
                np.testing.assert_allclose(s_r4fast[0][j], svals4, rtol=1e-10, atol=1e-11)
        finally:
            monkeypatch.setattr(distrib_la, "right_singular_vectors", orig_rsv)


def _check_c2_downfold_slice_band_window_compile_gate(monkeypatch) -> None:
    from common.collectives import device_put_process_local
    from gw import downfold_run

    mesh = _mesh2x2()
    fn_factory = downfold_run._slice_band_window_nmu_program
    for attr_name in dir(downfold_run):
        if "slice_band_window" in attr_name:
            cached = getattr(downfold_run, attr_name, None)
            if hasattr(cached, "cache_clear"):
                cached.cache_clear()

    rng = np.random.default_rng(32002)
    psi_np = (rng.normal(size=(2, 24, 1, 8)) + 1j * rng.normal(size=(2, 24, 1, 8))).astype(np.complex128)
    sh = NamedSharding(mesh, P(None, "x", None, "y"))
    rep = NamedSharding(mesh, P())
    psi_dev = device_put_process_local(psi_np, sh)

    # 6 distinct (start, stop) chunks: 5 full chunks of width 4 + 1 ragged tail chunk of width 2.
    chunks = ((0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 22))
    nb_pad = 4

    created_jits: list = []
    orig_jit = jax.jit

    def _spy_jit(*args, **kwargs):
        res = orig_jit(*args, **kwargs)
        if callable(res) and hasattr(res, "_cache_size"):
            created_jits.append(res)
            return res
        if callable(res):
            def _decorator(f):
                jitted = res(f)
                if hasattr(jitted, "_cache_size"):
                    created_jits.append(jitted)
                return jitted
            return _decorator
        return res

    params = list(inspect.signature(fn_factory).parameters)
    monkeypatch.setattr(jax, "jit", _spy_jit)
    try:
        for start, stop in chunks:
            n_live = stop - start
            if len(params) == 4 and params[1] == "start" and params[2] == "stop":
                prog = fn_factory(mesh, start, stop, nb_pad)
                out = prog(psi_dev)
            elif len(params) == 3:
                prog = fn_factory(mesh, n_live, nb_pad)
                out = prog(psi_dev, device_put_process_local(np.int32(start), rep))
            elif len(params) == 2:
                prog = fn_factory(mesh, nb_pad)
                prog_params = list(inspect.signature(prog).parameters)
                third = stop if (len(prog_params) >= 3 and "stop" in prog_params[2]) else n_live
                out = prog(
                    psi_dev,
                    device_put_process_local(np.int32(start), rep),
                    device_put_process_local(np.int32(third), rep),
                )
            else:
                prog = fn_factory(mesh, start, stop, nb_pad)
                out = prog(psi_dev)

            ref = np.zeros((2, nb_pad, 1, 8), dtype=np.complex128)
            ref[:, :n_live, :, :] = psi_np[:, start:stop, :, :]
            np.testing.assert_allclose(np.asarray(jax.device_get(out)), ref, rtol=1e-14, atol=1e-14)
            assert out.sharding.is_equivalent_to(sh, 4)
    finally:
        monkeypatch.setattr(jax, "jit", orig_jit)

    total_compiles = sum(int(j._cache_size()) for j in {id(x): x for x in created_jits}.values())
    assert 1 <= total_compiles <= 2, (
        f"downfold_run._slice_band_window_nmu_program compiled {total_compiles} times across "
        f"{len(chunks)} chunks (gate: <= 2)"
    )


def _check_c3_q_sweep_batch_width_and_tail_pad(monkeypatch) -> None:
    from common import q_sweep
    from common.collectives import device_put_process_local

    # 1. Q = 15, P = 16 allows b_q = 16 (no serial 1-q cliff).
    mesh16 = _fake_mesh(4, 4)
    bq_15 = q_sweep.choose_q_batch_width(15, 64, mesh16, 28 * GIB)
    assert bq_15 == 16, f"Q=15, P=16 collapsed to serial b_q={bq_15} (want 16)"
    assert q_sweep.choose_q_batch_width(15, 64, mesh16, 28 * GIB, force_1q=True) == 1
    assert q_sweep.choose_q_batch_width(65, 64, mesh16, 28 * GIB) >= 16

    # 2. Tail qn = 1 on b_q = 64, P = 16 pads to 16 (NOT 64).
    recorded_pads: list[tuple[int, int]] = []

    class _AnalyticSpanSrc:
        shape = (65, 16, 16)
        dtype = np.complex128
        is_resident = False

        def read_q_span(self, q0, q1, _mesh):
            return SimpleNamespace(shape=(int(q1) - int(q0), 16, 16), dtype=np.complex128)

    def _spy_pad(arr, target_b, _mesh, *, mode="zero"):
        del mode
        recorded_pads.append((int(arr.shape[0]), int(target_b)))
        return SimpleNamespace(shape=(int(target_b), 16, 16), dtype=np.complex128)

    monkeypatch.setattr(q_sweep, "pad_face_q", _spy_pad)
    seen_step_widths: list[int] = []
    q_sweep.staged_q_sweep(
        range(65),
        mesh_xy=mesh16,
        batch_q=64,
        inputs=(_AnalyticSpanSrc(),),
        step_fn=lambda chunk_in, q_chunk, pos_chunk, reload_fn: (
            seen_step_widths.append(int(chunk_in[0].shape[0])) or None
        ),
    )
    assert seen_step_widths == [64, 16], f"expected [64, 16] chunk widths, got {seen_step_widths}"
    assert recorded_pads == [(1, 16)], f"tail qn=1 on b_q=64, P=16 padded to {recorded_pads} instead of [(1, 16)]"
    monkeypatch.undo()

    # 3. Real 4-device (2, 2) pad_face_q, concat_face_q, and staged_q_sweep tail-to-P
    #    preserving exact NamedSharding(mesh, P(None, 'x', 'y')).
    mesh4 = _mesh2x2()
    face3 = NamedSharding(mesh4, P(None, "x", "y"))
    rng = np.random.default_rng(32003)
    arr_np = (rng.normal(size=(9, 8, 8)) + 1j * rng.normal(size=(9, 8, 8))).astype(np.complex128)
    arr_dev = device_put_process_local(arr_np, face3)

    # pad_face_q (zero & edge) + concat_face_q exact values & preserved sharding.
    p_zero = q_sweep.pad_face_q(q_sweep.slice_face_q(arr_dev, 8, 1, mesh4), 4, mesh4, mode="zero")
    assert p_zero.shape == (4, 8, 8) and p_zero.sharding.is_equivalent_to(face3, 3)
    pz_h = np.asarray(jax.device_get(p_zero))
    np.testing.assert_allclose(pz_h[:1], arr_np[8:9], rtol=1e-14, atol=1e-14)
    assert np.all(pz_h[1:] == 0.0)

    p_edge = q_sweep.pad_face_q(q_sweep.slice_face_q(arr_dev, 8, 1, mesh4), 4, mesh4, mode="edge")
    assert p_edge.shape == (4, 8, 8) and p_edge.sharding.is_equivalent_to(face3, 3)
    pe_h = np.asarray(jax.device_get(p_edge))
    for k in range(4):
        np.testing.assert_allclose(pe_h[k], arr_np[8], rtol=1e-14, atol=1e-14)

    cat = q_sweep.concat_face_q(
        [q_sweep.slice_face_q(arr_dev, 0, 5, mesh4), q_sweep.slice_face_q(arr_dev, 5, 4, mesh4)],
        mesh4,
        release_parts=True,
    )
    assert cat.shape == (9, 8, 8) and cat.sharding.is_equivalent_to(face3, 3)
    np.testing.assert_allclose(np.asarray(jax.device_get(cat)), arr_np, rtol=1e-14, atol=1e-14)

    # Real staged_q_sweep on P=4 with Q=9, batch_q=8 -> tail qn=1 pads to P=4 (NOT 8) & trims back to 1.
    real_step_shapes: list[int] = []
    collected: list[np.ndarray] = []

    def _step_double(chunk_in, q_chunk, pos_chunk, reload_fn):
        del q_chunk, pos_chunk, reload_fn
        x = chunk_in[0]
        assert x.sharding.is_equivalent_to(face3, 3)
        real_step_shapes.append(int(x.shape[0]))
        return 2.0 * x

    def _on_done(trimmed, q_chunk, pos_chunk):
        del q_chunk, pos_chunk
        assert trimmed.sharding.is_equivalent_to(face3, 3)
        collected.append(np.asarray(jax.device_get(trimmed)))

    q_sweep.staged_q_sweep(
        range(9),
        mesh_xy=mesh4,
        batch_q=8,
        inputs=(arr_dev,),
        step_fn=_step_double,
        on_chunk_done=_on_done,
    )
    assert real_step_shapes == [8, 4], f"expected [8, 4] on P=4 tail qn=1, got {real_step_shapes}"
    got_all = np.concatenate(collected, axis=0)
    np.testing.assert_allclose(got_all, 2.0 * arr_np, rtol=1e-14, atol=1e-14)


def test_c_remainder_tail_execution(monkeypatch):
    """Group C: Remainder tail rounds on P=1 & P=4, downfold compile gate, common.q_sweep."""
    _check_c1_tangential_tail_rounds_p1_and_p4(monkeypatch)
    _check_c2_downfold_slice_band_window_compile_gate(monkeypatch)
    _check_c3_q_sweep_batch_width_and_tail_pad(monkeypatch)


# ===========================================================================
# Group D: Cross-P parity (P=1 1x1 vs P=4 2x2) on non-divisible dims
# ===========================================================================


def _assert_subspace_parity(
    q_p1: np.ndarray,
    s_p1: np.ndarray,
    q_p4: np.ndarray,
    s_p4: np.ndarray,
    *,
    n_logical: int,
    label: str,
) -> None:
    np.testing.assert_allclose(s_p4, s_p1, rtol=1e-10, atol=1e-11, err_msg=f"{label}: spectrum mismatch")
    r = int(len(s_p1))
    if r == 0:
        assert np.all(q_p1 == 0.0) and np.all(q_p4 == 0.0), f"{label}: expected zero inactive columns"
        return
    v1 = q_p1[:n_logical, :r]
    v4 = q_p4[:n_logical, :r]
    np.testing.assert_allclose(v4 @ v4.conj().T, v1 @ v1.conj().T, rtol=1e-10, atol=1e-11,
                               err_msg=f"{label}: subspace projector mismatch")
    if q_p4.shape[0] > n_logical:
        np.testing.assert_allclose(q_p4[n_logical:, :r], 0.0, atol=1e-11,
                                   err_msg=f"{label}: pad rows leaked nonzero weight")


def _check_d1_tangential_directions_cross_p_parity() -> None:
    import distrib_la
    from common.collectives import device_put_process_local
    from gw import tangential_directions as td

    mesh1 = _mesh1x1()
    mesh4 = _mesh2x2()
    col_ext1 = _col_extent_for(mesh1)
    col_ext4 = _col_extent_for(mesh4)

    rng = np.random.default_rng(32004)
    # Non-divisible prime N_mu = 19, Q = 5 -> B = 4 tail round with real = 1.
    n_log = 19
    n_p4 = 20  # padded to lcm(2, 2) = 2 on 2x2 mesh
    b_round, n_samp, real = 4, 2, 1

    h3_log = np.stack([_make_hermitian_psd(rng, n_log, rank=6) for _ in range(b_round)], axis=0)
    h4_log = np.stack([
        np.stack([_make_hermitian_psd(rng, n_log, rank=6) for _ in range(n_samp)], axis=0)
        for _ in range(b_round)
    ], axis=0)
    h3_p4 = _pad_square_np(h3_log, n_p4)
    h4_p4 = _pad_square_np(h4_log, n_p4)

    ep1 = distrib_la.plan("eigh", mesh1, n=n_log, backend="off")
    ep4 = distrib_la.plan("eigh", mesh4, n=n_p4, backend="off")

    f3_1, f4_1 = NamedSharding(mesh1, P(None, "x", "y")), NamedSharding(mesh1, P(None, None, "x", "y"))
    f3_4, f4_4 = NamedSharding(mesh4, P(None, "x", "y")), NamedSharding(mesh4, P(None, None, "x", "y"))
    b3_1, b3_4 = NamedSharding(mesh1, P(("x", "y"), None, None)), NamedSharding(mesh4, P(("x", "y"), None, None))

    # 1. leading_response_directions (3D face & 3D batch & 4D face) P=1 vs P=4 parity.
    for tag, spec1, spec4, arr1, arr4 in (
        ("lrd_3d_face", f3_1, f3_4, h3_log, h3_p4),
        ("lrd_3d_batch", b3_1, b3_4, h3_log, h3_p4),
    ):
        q1, s1 = td.leading_response_directions(
            device_put_process_local(arr1, spec1), 4,
            eigh_plan=ep1, column_extent=col_ext1, real_rows=real,
        )
        q4, s4 = td.leading_response_directions(
            device_put_process_local(arr4, spec4), 4,
            eigh_plan=ep4, column_extent=col_ext4, real_rows=real,
        )
        q1_h, q4_h = np.asarray(jax.device_get(q1)), np.asarray(jax.device_get(q4))
        for i in range(b_round):
            _assert_subspace_parity(q1_h[i], s1[i], q4_h[i], s4[i], n_logical=n_log, label=f"{tag}[{i}]")

    q1_4d, s1_4d = td.leading_response_directions(
        device_put_process_local(h4_log, f4_1), 4,
        eigh_plan=ep1, column_extent=col_ext1, real_rows=real,
    )
    q4_4d, s4_4d = td.leading_response_directions(
        device_put_process_local(h4_p4, f4_4), 4,
        eigh_plan=ep4, column_extent=col_ext4, real_rows=real,
    )
    q1_4dh, q4_4dh = np.asarray(jax.device_get(q1_4d)), np.asarray(jax.device_get(q4_4d))
    for i in range(b_round):
        for j in range(n_samp):
            _assert_subspace_parity(
                q1_4dh[i, j], s1_4d[i][j], q4_4dh[i, j], s4_4d[i][j],
                n_logical=n_log, label=f"lrd_4d_face[{i},{j}]",
            )

    # 2. _randomized_right_singular_vectors (3D & 4D face, N_mu=19 fallback) P=1 vs P=4 parity.
    svals5 = np.array([5.0, 3.2, 1.9, 1.1, 0.4], dtype=np.float64)
    w3_log = np.stack([_make_lowrank_complex(rng, n_log, svals5) for _ in range(b_round)], axis=0)
    w4_log = np.stack([
        np.stack([_make_lowrank_complex(rng, n_log, svals5) for _ in range(n_samp)], axis=0)
        for _ in range(b_round)
    ], axis=0)
    w3_p4, w4_p4 = _pad_square_np(w3_log, n_p4), _pad_square_np(w4_log, n_p4)

    q1_r3, s1_r3 = td._randomized_right_singular_vectors(
        device_put_process_local(w3_log, f3_1), 1e-2,
        eigh_plan=ep1, column_extent=col_ext1, real_rows=real, max_rank=4,
    )
    q4_r3, s4_r3 = td._randomized_right_singular_vectors(
        device_put_process_local(w3_p4, f3_4), 1e-2,
        eigh_plan=ep4, column_extent=col_ext4, real_rows=real, max_rank=4,
    )
    q1_r3h, q4_r3h = np.asarray(jax.device_get(q1_r3)), np.asarray(jax.device_get(q4_r3))
    for i in range(b_round):
        _assert_subspace_parity(q1_r3h[i], s1_r3[i], q4_r3h[i], s4_r3[i], n_logical=n_log, label=f"rsvd_3d_n19[{i}]")

    q1_r4, s1_r4 = td._randomized_right_singular_vectors(
        device_put_process_local(w4_log, f4_1), 1e-2,
        eigh_plan=ep1, column_extent=col_ext1, real_rows=real, max_rank=4,
    )
    q4_r4, s4_r4 = td._randomized_right_singular_vectors(
        device_put_process_local(w4_p4, f4_4), 1e-2,
        eigh_plan=ep4, column_extent=col_ext4, real_rows=real, max_rank=4,
    )
    q1_r4h, q4_r4h = np.asarray(jax.device_get(q1_r4)), np.asarray(jax.device_get(q4_r4))
    for i in range(b_round):
        for j in range(n_samp):
            _assert_subspace_parity(
                q1_r4h[i, j], s1_r4[i][j], q4_r4h[i, j], s4_r4[i][j],
                n_logical=n_log, label=f"rsvd_4d_n19[{i},{j}]",
            )

    # 3. _randomized_right_singular_vectors (3D & 4D face, prime N_mu=79 -> rSVD fast path) P=1 vs P=4 parity.
    n_fast_log, n_fast_p4 = 79, 80
    svals4 = np.array([5.0, 3.0, 1.5, 0.8], dtype=np.float64)
    wf3_log = np.stack([_make_lowrank_complex(rng, n_fast_log, svals4) for _ in range(b_round)], axis=0)
    wf4_log = np.stack([
        np.stack([_make_lowrank_complex(rng, n_fast_log, svals4) for _ in range(n_samp)], axis=0)
        for _ in range(b_round)
    ], axis=0)
    wf3_p4, wf4_p4 = _pad_square_np(wf3_log, n_fast_p4), _pad_square_np(wf4_log, n_fast_p4)
    ep1_f = distrib_la.plan("eigh", mesh1, n=n_fast_log, backend="off")
    ep4_f = distrib_la.plan("eigh", mesh4, n=n_fast_p4, backend="off")

    qf1_3, sf1_3 = td._randomized_right_singular_vectors(
        device_put_process_local(wf3_log, f3_1), 1e-2,
        eigh_plan=ep1_f, column_extent=col_ext1, real_rows=real, max_rank=4,
    )
    qf4_3, sf4_3 = td._randomized_right_singular_vectors(
        device_put_process_local(wf3_p4, f3_4), 1e-2,
        eigh_plan=ep4_f, column_extent=col_ext4, real_rows=real, max_rank=4,
    )
    qf1_3h, qf4_3h = np.asarray(jax.device_get(qf1_3)), np.asarray(jax.device_get(qf4_3))
    for i in range(b_round):
        _assert_subspace_parity(
            qf1_3h[i], sf1_3[i], qf4_3h[i], sf4_3[i], n_logical=n_fast_log, label=f"rsvd_3d_fast_n79[{i}]",
        )

    qf1_4, sf1_4 = td._randomized_right_singular_vectors(
        device_put_process_local(wf4_log, f4_1), 1e-2,
        eigh_plan=ep1_f, column_extent=col_ext1, real_rows=real, max_rank=4,
    )
    qf4_4, sf4_4 = td._randomized_right_singular_vectors(
        device_put_process_local(wf4_p4, f4_4), 1e-2,
        eigh_plan=ep4_f, column_extent=col_ext4, real_rows=real, max_rank=4,
    )
    qf1_4h, qf4_4h = np.asarray(jax.device_get(qf1_4)), np.asarray(jax.device_get(qf4_4))
    for i in range(b_round):
        for j in range(n_samp):
            _assert_subspace_parity(
                qf1_4h[i, j], sf1_4[i][j], qf4_4h[i, j], sf4_4[i][j],
                n_logical=n_fast_log, label=f"rsvd_4d_fast_n79[{i},{j}]",
            )


def _check_d2_plan_windows_disjoint_coverage() -> None:
    from gw.subtile_stream import plan_windows

    g = 48
    for p in ALL_P:
        side = _square_side(p)
        # Include both exact orbit multiples and prime/non-divisible remainders (side*m + 1, 19).
        n_global_cases = (g * side * 6, g * side * 6 + 19 * side, max(19, side * 5 + 1) * side)
        for n_glob in n_global_cases:
            L = n_glob // side
            cuts = tuple(range(g, L, g))
            cut_set = set(cuts) | {0, L}
            for rows_t in (19, 48, 72, 96, 150, L):
                R, windows = plan_windows(L, 1024, lambda _c=cuts: _c, tile_bytes=rows_t * 1024)
                assert 1 <= R <= L, (p, L, rows_t, R)
                covered: list[int] = []
                for s, lo, hi in windows:
                    assert 0 <= s and s + R <= L, (p, L, R, (s, lo, hi))
                    assert 0 <= lo < hi <= R, (p, L, R, (s, lo, hi))
                    assert (s + lo) in cut_set and (s + hi) in cut_set, (p, L, (s, lo, hi), cut_set)
                    covered.extend(range(s + lo, s + hi))
                assert covered == list(range(L)), (
                    f"plan_windows failed disjoint exact coverage of [0, {L}): P={p}, rows_t={rows_t}, win={windows}"
                )


def _check_d3_w_dyson_sweep_fused_vs_1q_parity() -> None:
    from common.collectives import device_put_process_local
    from gw.w_dyson import dyson_sym_sweep_1q

    mesh1 = _mesh1x1()
    mesh4 = _mesh2x2()
    face1 = NamedSharding(mesh1, P(None, "x", "y"))
    face4 = NamedSharding(mesh4, P(None, "x", "y"))

    rng = np.random.default_rng(32005)
    nq, n_log, n_p4 = 5, 19, 20
    pref = -0.12

    # Construct well-conditioned Hermitian PSD H and Hermitian chi, dchi for Q = 5.
    h_log = np.stack([0.25 * _make_hermitian_psd(rng, n_log) + 0.1 * np.eye(n_log) for _ in range(nq)], axis=0)
    chi_log = np.stack([0.15 * _make_hermitian_psd(rng, n_log) for _ in range(nq)], axis=0)
    dchi_log = np.stack([0.10 * _make_hermitian_psd(rng, n_log) for _ in range(nq)], axis=0)
    h_p4 = _pad_square_np(h_log, n_p4)
    chi_p4 = _pad_square_np(chi_log, n_p4)
    dchi_p4 = _pad_square_np(dchi_log, n_p4)

    # Exact NumPy reference on logical 19x19 block.
    eye_log = np.eye(n_log, dtype=np.complex128)
    wc_ref = np.zeros((nq, n_log, n_log), dtype=np.complex128)
    dwc_ref = np.zeros((nq, n_log, n_log), dtype=np.complex128)
    for q in range(nq):
        hq, cq, dcq = h_log[q], chi_log[q], dchi_log[q]
        xq = pref * (hq @ cq @ hq)
        wc_q = hq @ np.linalg.solve(eye_log - xq, xq) @ hq
        w_q = wc_q + hq @ hq
        wc_ref[q] = wc_q
        dwc_ref[q] = w_q @ (pref * dcq) @ w_q

    h4_dev = device_put_process_local(h_p4, face4)
    # 1. Fused rank-local b_q = P = 4 sweep (Q = 5 -> round of 4 + tail round of 1 padded to 4).
    wc_fused, dwc_fused = dyson_sym_sweep_1q(
        h4_dev,
        lambda _pos, q: device_put_process_local(chi_p4[q:q + 1], face4),
        q_indices=range(nq),
        n=n_p4,
        pref=pref,
        mesh_xy=mesh4,
        dchi_1q_fn=lambda _pos, q: device_put_process_local(dchi_p4[q:q + 1], face4),
        backend="off",
        batched_route="auto",
        room=4 * GIB,
        donate_chi=False,
        donate_dchi=False,
    )
    assert wc_fused.shape == (nq, n_p4, n_p4) and wc_fused.sharding.is_equivalent_to(face4, 3)
    assert dwc_fused.shape == (nq, n_p4, n_p4) and dwc_fused.sharding.is_equivalent_to(face4, 3)

    # 2. Serial 1-q face sweep (room=0 forces b_q = 1).
    wc_1q, dwc_1q = dyson_sym_sweep_1q(
        h4_dev,
        lambda _pos, q: device_put_process_local(chi_p4[q:q + 1], face4),
        q_indices=range(nq),
        n=n_p4,
        pref=pref,
        mesh_xy=mesh4,
        dchi_1q_fn=lambda _pos, q: device_put_process_local(dchi_p4[q:q + 1], face4),
        backend="off",
        batched_route="auto",
        room=0,
        donate_chi=False,
        donate_dchi=False,
    )
    assert wc_1q.shape == (nq, n_p4, n_p4) and wc_1q.sharding.is_equivalent_to(face4, 3)
    assert dwc_1q.shape == (nq, n_p4, n_p4) and dwc_1q.sharding.is_equivalent_to(face4, 3)

    wc_f_h = np.asarray(jax.device_get(wc_fused))
    dwc_f_h = np.asarray(jax.device_get(dwc_fused))
    wc_1_h = np.asarray(jax.device_get(wc_1q))
    dwc_1_h = np.asarray(jax.device_get(dwc_1q))

    np.testing.assert_allclose(wc_f_h, wc_1_h, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(dwc_f_h, dwc_1_h, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(wc_f_h[:, :n_log, :n_log], wc_ref, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(dwc_f_h[:, :n_log, :n_log], dwc_ref, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(wc_f_h[:, n_log:, :], 0.0, atol=1e-12)
    np.testing.assert_allclose(wc_f_h[:, :, n_log:], 0.0, atol=1e-12)

    # 3. Cross-P parity against P = 1 (1x1) on prime unpadded N_mu = 19.
    h1_dev = device_put_process_local(h_log, face1)
    wc_p1, dwc_p1 = dyson_sym_sweep_1q(
        h1_dev,
        lambda _pos, q: device_put_process_local(chi_log[q:q + 1], face1),
        q_indices=range(nq),
        n=n_log,
        pref=pref,
        mesh_xy=mesh1,
        dchi_1q_fn=lambda _pos, q: device_put_process_local(dchi_log[q:q + 1], face1),
        backend="off",
        batched_route="auto",
        room=4 * GIB,
        donate_chi=False,
        donate_dchi=False,
    )
    assert wc_p1.shape == (nq, n_log, n_log) and wc_p1.sharding.is_equivalent_to(face1, 3)
    assert dwc_p1.shape == (nq, n_log, n_log) and dwc_p1.sharding.is_equivalent_to(face1, 3)
    np.testing.assert_allclose(
        wc_f_h[:, :n_log, :n_log], np.asarray(jax.device_get(wc_p1)), rtol=1e-11, atol=1e-12,
    )
    np.testing.assert_allclose(
        dwc_f_h[:, :n_log, :n_log], np.asarray(jax.device_get(dwc_p1)), rtol=1e-11, atol=1e-12,
    )


def test_d_cross_p_parity():
    """Group D: P=1 (1x1) vs P=4 (2x2) parity on non-divisible dims (N_mu=19, Q=5, real=1)."""
    _check_d1_tangential_directions_cross_p_parity()
    _check_d2_plan_windows_disjoint_coverage()
    _check_d3_w_dyson_sweep_fused_vs_1q_parity()


@pytest.mark.parametrize("make_mesh", [_mesh1x1, _mesh2x2])
def test_iter_device_shard_strips_of_a_jitted_face_on_one_and_four_devices(make_mesh):
    """Shards of a jitted ``P(None, None, 'x', 'y')`` array stream in several strips on any mesh.

    On a one-device mesh ``shard.data`` of a jit output is the global array itself, with the
    mesh's 4-D ``NamedSharding``; the rank-1 slice starts must not be placed with it.  (After a
    ``device_put`` ``shard.data`` is a single-device copy there, which hides the difference.)
    """
    from common.collectives import device_put_process_local
    from file_io._slab_io_contig import _dynamic_slice_strip_fn
    from file_io.slab_io import iter_device_shard_strips

    mesh = make_mesh()
    face = NamedSharding(mesh, P(None, None, "x", "y"))
    rng = np.random.default_rng(32102)
    ref = rng.standard_normal((3, 5, 6, 8)) + 1j * rng.standard_normal((3, 5, 6, 8))
    arr = jax.jit(lambda a: a + 0, out_shardings=face)(device_put_process_local(ref, face))
    tiles = [(shard.data, ref[shard.index]) for shard in arr.addressable_shards]
    if mesh.size == 1:
        tiles.append((arr, ref))  # what shard.data is today, whatever a later JAX returns
        assert arr.sharding == face

    _dynamic_slice_strip_fn.cache_clear()
    for tile, want in tiles:
        # Rows of axis 1 come two at a time: 3 * 3 strips, the last of each three clamped.
        cap = 2 * want[0, 0].nbytes
        out, seen = np.zeros_like(want), 0
        for c_idx, n_chunks, pos_t, sub_cnt, host_chunk in iter_device_shard_strips(
            tile, strip_cap_bytes=cap, dtype=np.complex128
        ):
            assert (c_idx, n_chunks) == (seen, 9)
            assert host_chunk.shape == sub_cnt and host_chunk.nbytes <= cap
            out[tuple(slice(p, p + n) for p, n in zip(pos_t, sub_cnt))] = host_chunk
            seen += 1
        assert seen == 9
        np.testing.assert_array_equal(out, want)
    assert _dynamic_slice_strip_fn.cache_info().currsize == 1


def test_w32_1_iter_device_shard_strips_and_hash_parity(monkeypatch):
    """Wave 32.1: rank-invariant shard strip streaming (Fe 20^3 63217209 deadlock fix).

    Verifies:
    1. ``iter_device_shard_strips`` reconstructs arbitrary 4D arrays bit-identically
       across multi-axis splits and non-divisible tail clamping, compiling at most ONE
       ``_dynamic_slice_strip_fn`` regardless of chunk count or tail remainder.
    2. ``_hash_factor_batch`` produces bit-identical SHA-256 row digests across
       single-strip vs forced multi-strip paths on non-divisible ``nmu=19, n_can=24, P=4``.
    3. ``tangential_constructor`` enables ``stream_to_file`` on ``execution == 'local'``
       whenever retained output exceeds half device room or ``LORRAX_DISK_Q_SPILL=1``.
    """
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local
    from file_io._slab_io_contig import _dynamic_slice_strip_fn
    from file_io.slab_io import iter_device_shard_strips
    from file_io import tangential_store

    rng = np.random.default_rng(32101)
    arr_np = (rng.standard_normal((7, 5, 1, 11)) + 1j * rng.standard_normal((7, 5, 1, 11))).astype(np.complex128)
    arr_dev = jnp.asarray(arr_np)

    # 1a. Fast path (full_bytes <= cap): zero dynamic_slice compiles, 1 strip, bit-exact.
    _dynamic_slice_strip_fn.cache_clear()
    fast_strips = list(iter_device_shard_strips(arr_dev, strip_cap_bytes=arr_np.nbytes + 16, dtype=np.complex128))
    assert len(fast_strips) == 1
    assert _dynamic_slice_strip_fn.cache_info().currsize == 0
    np.testing.assert_array_equal(fast_strips[0][4], arr_np)

    # 1b. Streamed path with non-divisible tail (7 % 2 == 1, 5 % 2 == 1): exact reconstruction, 1 cached fn.
    _dynamic_slice_strip_fn.cache_clear()
    cap_small = 2 * 2 * 1 * 11 * 16  # forces chunk_steps = (1, 2, 1, 11) -> 7 * 3 = 21 chunks with tail!
    out = np.zeros_like(arr_np)
    n_seen = 0
    for c_idx, n_chunks, pos_t, sub_cnt, host_chunk in iter_device_shard_strips(
        arr_dev, strip_cap_bytes=cap_small, dtype=np.complex128
    ):
        assert c_idx == n_seen
        n_seen += 1
        sl = tuple(slice(pos_t[d], pos_t[d] + sub_cnt[d]) for d in range(arr_np.ndim))
        assert host_chunk.shape == sub_cnt
        out[sl] = host_chunk
    assert n_seen == n_chunks and n_seen > 4
    assert _dynamic_slice_strip_fn.cache_info().currsize == 1
    np.testing.assert_array_equal(out, arr_np)

    # 2. _hash_factor_batch bit-exact parity on non-divisible nmu=19, n_can=24, P=4 (2x2).
    devs = jax.devices()[:4]
    if len(devs) >= 4:
        mesh4 = Mesh(np.array(devs).reshape(2, 2), ("x", "y"))
    else:
        mesh4 = Mesh(np.array(devs[:1]).reshape(1, 1), ("x", "y"))
    b_len, nmu, n_can, comp, k_cap = 7, 19, 24, 1, 10
    fac_np = (rng.standard_normal((b_len, n_can, comp, k_cap))
              + 1j * rng.standard_normal((b_len, n_can, comp, k_cap))).astype(np.complex128)
    fac_dev = device_put_process_local(fac_np, NamedSharding(mesh4, P(None, "x", None, "y")))

    for kmax in (9, 11):
        poles_np = np.sort(rng.uniform(0.1, 10.0, size=(b_len, kmax)), axis=1)
        monkeypatch.setattr(tangential_store, "_HASH_STRIP_BYTES", 256 << 20)
        rh_big, ph_big = tangential_store._hash_factor_batch(
            fac_dev, poles_np, nmu=nmu, components=comp, kmax=kmax, mesh=mesh4,
        )
        monkeypatch.setattr(tangential_store, "_HASH_STRIP_BYTES", 1024)
        rh_small, ph_small = tangential_store._hash_factor_batch(
            fac_dev, poles_np, nmu=nmu, components=comp, kmax=kmax, mesh=mesh4,
        )
        np.testing.assert_array_equal(rh_small, rh_big)
        np.testing.assert_array_equal(ph_small, ph_big)

    # 3. tangential_constructor enables stream_to_file on execution == 'local' (not face-only).
    import ast
    import textwrap
    from gw import tangential_constructor
    src = textwrap.dedent(inspect.getsource(tangential_constructor.construct_tangential_poles))
    tree = ast.parse(src)
    init_assigns = [
        ast.unparse(node.value)
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "stream_to_file" for t in node.targets)
        and not (isinstance(node.value, ast.Constant) and isinstance(node.value.value, bool))
    ]
    assert init_assigns, "Expected initial stream_to_file = ... assignment"
    assert all("execution == 'face'" not in expr and 'execution == "face"' not in expr for expr in init_assigns)
    assert "disk_q_spill_policy" in src
