"""Parametric scale-regression test suite (Wave 28E, Bug Class #6).

Pure-Python (zero GPU / zero heavy array allocations) regression gate running
chunk, subtile, and block-cyclic planners across:

- **80 Ry MoS2 production scale** (``P = 16``, ``4x4``, ``N_G = 724,500``, ``N_mu = 86,912``,
  ``N_b = 20,032``, ``N_occ = 832``, ``N_sig = 1,216``, ``n_k = 9``, ``n_q = 5``),
- **200k production scale** (``P = 64``, ``8x8``, ``N_G = 1,500,000``, ``N_mu = 200,000``,
  ``N_b = 30,000``, ``N_occ = 1,600``, ``N_sig = 2,400``, ``n_k = 9``, ``n_q = 5``),
- **Prime / rough local dimensions** (``local_dim = 10,002`` on ``6x6``, ``21,729`` on ``4x4``,
  ``2,053`` prime ``> 2048``, ``521`` prime ``> 512``),
- Both **scalar** (``ns = 1``) and **spinor/SOC** (``ns = 2``).

Asserts that:
1. No collective-loop chunk collapses to ``<= 3`` at 80 Ry or 200k;
2. No block-cyclic ``mb``/``nb`` collapses below ``128`` (or ``512`` for LU);
3. No subtile count explodes on rough/prime ``local_dim`` (``n_sub <= 64``);
4. No chunk formula exceeds ``0.5 * card_bytes`` per rank or PJRT ``256 MiB`` H2D caps.
"""
from __future__ import annotations

import math

import pytest

# Reference production scale points
SCALE_80RY = dict(
    name="80Ry_P16",
    P=16, px=4, py=4,
    ng=724_500, n_mu=86_912, local_dim=21_728,
    nb=20_032, n_occ=832, n_sig=1_216,
    nk=9, nq=5, m_r=5_830_000, m_r_af=12_000_000, ng_p=6_000_000,
    card_bytes=80e9, room_bytes=60e9,
)

SCALE_200K = dict(
    name="200k_P64",
    P=64, px=8, py=8,
    ng=1_500_000, n_mu=200_000, local_dim=25_000,
    nb=30_000, n_occ=1_600, n_sig=2_400,
    nk=9, nq=5, m_r=12_000_000, m_r_af=12_000_000, ng_p=8_000_000,
    card_bytes=80e9, room_bytes=60e9,
)

SCALES = [SCALE_80RY, SCALE_200K]
ROUGH_LOCAL_DIMS = [10_002, 21_729, 2_053, 521]


# ===========================================================================
# 1. distrib_la block-cyclic & rough-tile planners
# ===========================================================================


@pytest.mark.parametrize("local", [21_728, 25_000, 10_002, 21_729])
def test_cusolvermp_lu_relabeled_block_healthy(local):
    from distrib_la._cusolvermp import _lu_relabeled_tile_block

    tile, block = _lu_relabeled_tile_block(local)
    assert tile >= local
    assert tile % block == 0
    assert 512 <= block <= 1020, f"local={local}: LU block collapsed to {block}"
    assert (tile - local) < 128, f"local={local}: excessive LU padding {tile - local}"


@pytest.mark.parametrize("local,mult", [
    (21_728, 4), (25_000, 8), (10_002, 6), (21_729, 4), (2_053, 4),
])
def test_cusolvermp_potrf_padded_tile_healthy(local, mult):
    from distrib_la._cusolvermp import potrf_padded_tile, potrf_relabel_block

    padded = potrf_padded_tile(local, multiple=mult, min_block=128)
    assert padded >= local
    assert padded % mult == 0
    mb_eff = potrf_relabel_block(padded)
    assert mb_eff >= 128, f"local={local} -> padded={padded}: mb_eff collapsed to {mb_eff}"


@pytest.mark.parametrize("b_local,py", [
    (21_728, 4), (25_000, 8), (2_053, 4), (21_729, 4), (10_002, 6), (385, 4), (1_094, 2), (256, 4),
])
def test_cusolvermp_potrs_padded_rhs_never_collapses(b_local, py):
    from distrib_la._cusolvermp import potrs_padded_rhs

    mrhs = b_local * py
    mrhs_pad, b_pad, nb_b_eff = potrs_padded_rhs(mrhs, py, min_block=128)
    assert mrhs_pad >= mrhs
    assert mrhs_pad == b_pad * py
    assert nb_b_eff >= 128, f"b_local={b_local}, py={py}: nb_b_eff collapsed to {nb_b_eff}"
    # Padding overhead must be small (< 256 cols/rank)
    assert (b_pad - b_local) < 256, f"b_local={b_local}: excessive RHS padding {b_pad - b_local}"


@pytest.mark.parametrize("n,pr,pc", [
    (86_912, 4, 4),      # 80 Ry exact
    (200_000, 8, 8),     # 200k exact
    (86_916, 4, 4),      # rough tile = 21,729 = 3 * 7243
    (60_012, 6, 6),      # rough tile = 10,002 = 2 * 3 * 1667
    (1_042, 2, 2),       # prime tile = 521 > 512
])
def test_native2d_block_size_for_bounded_on_smooth_and_rough(n, pr, pc):
    from distrib_la._native2d import _CHOL_BLOCK_MAX, _CHOL_BLOCK_MIN, block_size_for

    b, j = block_size_for(n, pr, pc)
    assert _CHOL_BLOCK_MAX >= 512
    assert _CHOL_BLOCK_MIN <= b <= _CHOL_BLOCK_MAX, f"n={n} ({pr}x{pc}): b={b} outside bounds"
    assert b >= 128, f"n={n} ({pr}x{pc}): block b={b} < 128"
    assert j % pr == 0 and j % pc == 0
    assert b * j >= n
    # Must never return unbounded panel width (tile, lcm)
    assert b < (n // math.lcm(pr, pc))


# ===========================================================================
# 2. refine_face subtile, direct phase, contraction tile, and panel cap planners
# ===========================================================================


@pytest.mark.parametrize("local_dim", [21_728, 25_000, 10_002, 21_729, 2_053])
@pytest.mark.parametrize("ns", [1, 2])
def test_refine_face_subtile_counts_never_explode_on_rough_dims(local_dim, ns):
    from centroid.refine_face import _SUBTILE_BYTES, _subtile_count, _subtile_count_allq

    n_sub = _subtile_count(local_dim, ns)
    assert 1 <= n_sub <= 64, f"local_dim={local_dim}, ns={ns}: _subtile_count exploded to {n_sub}"
    sub = -(-local_dim // n_sub)
    assert sub * sub * ns * ns * 16 <= _SUBTILE_BYTES

    for nk_trs, n_q_grp in ((5, 5), (9, 5), (32, 8)):
        n_sub_aq = _subtile_count_allq(local_dim, ns, nk_trs, n_q_grp)
        assert 1 <= n_sub_aq <= 64, (
            f"local_dim={local_dim}, ns={ns}, nk_trs={nk_trs}, n_q={n_q_grp}: "
            f"_subtile_count_allq exploded to {n_sub_aq}"
        )


@pytest.mark.parametrize("sc", SCALES, ids=lambda s: s["name"])
def test_refine_face_direct_phase_and_contraction_and_panel_cap(sc):
    from centroid.refine_face import (
        _direct_point_chunk,
        _gram_panel_cap_bytes,
        _m_tile_size,
    )

    pc_val = _direct_point_chunk(sc["n_mu"], sc["ng"], bytes_per_g=16, card=sc["card_bytes"])
    pc_pull = _direct_point_chunk(sc["n_mu"], sc["ng"], bytes_per_g=32, card=sc["card_bytes"])
    assert pc_val >= 80, f"{sc['name']}: values-only pc={pc_val} too small"
    assert pc_pull >= 40, f"{sc['name']}: pullback pc={pc_pull} too small"
    assert pc_val * sc["ng"] * 16 <= 0.5 * sc["card_bytes"]

    n_loc = sc["n_mu"] // sc["P"]
    for ns in (1, 2):
        lb = _m_tile_size(sc["n_sig"], 128, ns, n_loc, card_bytes=sc["card_bytes"])
        assert lb >= 32, f"{sc['name']} ns={ns}: _m_tile_size collapsed to {lb}"

    cap = _gram_panel_cap_bytes(sc["card_bytes"], sc["room_bytes"])
    # 80 Ry (4.17 GB) and 200k (8.00 GB) TRS Gram panels must both fit!
    panels_bytes = 2 * 5 * min(2000, sc["n_sig"]) * 1 * sc["local_dim"] * 16
    assert panels_bytes <= cap, f"{sc['name']}: panels {panels_bytes / 1e9:.2f} GB > cap {cap / 1e9:.2f} GB"


# ===========================================================================
# 3. refine_probes sharded batching planner
# ===========================================================================


@pytest.mark.parametrize("sc", SCALES, ids=lambda s: s["name"])
@pytest.mark.parametrize("ns", [1, 2])
def test_refine_probes_sharded_batches_never_collapse(sc, ns):
    from centroid.refine_probes import _plan_sharded_probe_batches

    ng_pad = -(-sc["ng"] // sc["P"]) * sc["P"]
    for m_r in (sc["m_r"], sc["m_r_af"]):
        lb_loc, pb, nbt, xi_stage_p = _plan_sharded_probe_batches(
            nl=sc["n_sig"],
            nr=sc["n_occ"],
            n_p=32,
            n_s=ns,
            m_r=m_r,
            ng_pad=ng_pad,
            ng_p=sc["ng_p"],
            n_dev=sc["P"],
            budget=sc["card_bytes"],
        )
        assert lb_loc >= 4, f"{sc['name']} ns={ns} m_r={m_r}: lb_loc collapsed to {lb_loc}"
        assert pb >= 4, f"{sc['name']} ns={ns} m_r={m_r}: pb collapsed to {pb}"
        assert nbt * pb >= 32
        # PJRT H2D staging strip strictly <= 256 MiB
        assert xi_stage_p >= 1
        assert xi_stage_p * sc["ng_p"] * 16 <= (256 << 20)
        # FFT grid batch stays well inside 0.5 * card_bytes
        assert pb * lb_loc * ns * m_r * 16 <= 0.5 * sc["card_bytes"]


# ===========================================================================
# 4. refine_sketch, refine_objective, and sampling_metric planners
# ===========================================================================


@pytest.mark.parametrize("sc", SCALES, ids=lambda s: s["name"])
@pytest.mark.parametrize("ns", [1, 2])
def test_refine_sketch_and_objective_chunks_scale_cleanly(sc, ns):
    from centroid.refine_objective import _sketch_load_band_chunk
    from centroid.refine_sketch import (
        _HOST_STAGE_BYTES,
        _spread_mixed_row_step,
        keep_device_budget_bytes,
        keep_host_budget_bytes,
    )
    from centroid.sampling_metric import _psi_stash_cap_bytes

    nk_loc = max(1, -(-sc["nk"] // sc["P"]))
    step = _spread_mixed_row_step(sc["nk"], ns, sc["ng"], nk_loc, card_bytes=sc["card_bytes"])
    assert step >= 4, f"{sc['name']} ns={ns}: spread_mixed step collapsed to {step}"
    assert nk_loc * step * ns * sc["ng"] * 16 <= _HOST_STAGE_BYTES
    assert sc["nk"] * step * ns * sc["ng"] * 16 <= 0.5 * sc["card_bytes"]

    b_per_dev, b_chunk = _sketch_load_band_chunk(
        sc["nk"], ns, sc["ng"], sc["P"], sc["card_bytes"], mode="ng",
    )
    assert b_per_dev >= 8, f"{sc['name']} ns={ns}: b_per_dev collapsed to {b_per_dev}"
    assert b_chunk == b_per_dev * sc["P"]
    assert b_per_dev * sc["nk"] * ns * sc["ng"] * 16 <= 0.5 * sc["card_bytes"]

    # Dynamic host/device caps scale above old 12/16 GiB walls on 80 GB GPUs & 512 GB nodes
    assert keep_device_budget_bytes(sc["card_bytes"]) >= 18e9
    assert keep_host_budget_bytes(host_bytes=128e9) >= 30e9
    assert _psi_stash_cap_bytes(host_bytes=128e9) >= 30e9
