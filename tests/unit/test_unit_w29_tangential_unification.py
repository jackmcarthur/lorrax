"""Wave 29 Seam D unit & parity tests: Tangential 2D SubTile2DGrid "axis" Sigma_c
unification + unified ``common.memory_plan`` & ``gw.stage_inventory``.

Covers:
1. ``_tangential_subtile_realizer`` & ``_tangential_lg_cuts(..., axis='x'|'y')`` &
   ``_slice_tangential_col_factor_program`` bit-exact (< 1e-13) parity against
   ``project_little_group_operator`` across 2D ``(b, c)`` sub-tiles, dead row/col
   zeroing, TRS/non-TRS, and both ``axis`` and ``face`` factor layouts on P=4.
2. End-to-end Tangential ``Sigma_c`` parity (< 1e-12 Ry) across:
   - Resident ``1x1 axis`` vs forced ``2x2`` 2D sub-tile ``"axis"`` vs ``1D face``,
   - BOTH ``2x psi_parent`` and ``1x psi_parent`` (``psi_mun=None``),
   - BOTH TRS (``scalar-trs-even-s``) and non-TRS (``scalar-ordered-ph`` + ``keep_branches``),
   - On-shell ``OnShellRequest`` (``defer_finish=True`` + cross-slab amortization),
     ``omega_grid_ry``, and chunked pole columns (``chunked=True``),
   - ``materialize_left_face=False`` verification (zero ``+F`` left-face copy),
   - Clean under ``LORRAX_REDUCTION_GUARD=raise``.
3. ``choose_sigma_pole_slabs(..., is_tangential_synth=True)`` fast-path preservation
   (returns ``None`` when ``1x1 axis`` fits) vs tight 2D sub-tile selection + CPU guard.
4. Unified ``memory_plan.py`` & ``stage_inventory.py`` calibration across:
   - ``MoS2 4x4`` ``63.4 GB`` Resident Tangential (<= 22.0 GB, ``1x1 axis``),
   - ``MoS2 4x4`` ``3.2 GB`` Tight Tangential (Stages 3-5 <= 3.7 GB),
   - ``80 Ry 8x8`` ``60k`` Tangential ``16xA100`` ``251 GiB`` (<= 53.0 GB, ``min_P <= 16``),
   - ``80 Ry 8x8`` ``86.9k`` Tangential ``16xA100`` ``251 GiB`` (<= 53.5 GB, ``min_P <= 16``),
   - WBSE (``screening_diagrams="w_bse"``) & ``bispinor=True`` remain GPU-resident,
   - ``memory_plan_lines`` <= 92 cols and ``stage_inventory.stage_prices`` parity.
"""
from __future__ import annotations

from types import SimpleNamespace as NS
import warnings

# Import runtime before numpy/jax (tools/lint/test_runtime_first.py).
import runtime  # noqa: F401
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)


def _mesh4(shape=(2, 2)) -> Mesh:
    devs = np.asarray(jax.devices())
    if devs.size < 4:
        pytest.skip("requires 4 virtual CPU devices (XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(devs[:4].reshape(shape), ("x", "y"))


def _build_symmetric_tangential_fixture(
    mesh: Mesh,
    *,
    kgrid: tuple[int, int, int] = (2, 2, 1),
    include_non_trivial_lg: bool = True,
    trs_measured: bool = True,
    ordered: bool = False,
):
    """Build a synthetic P=4 tangential metadata/tables fixture with 4-element local orbits."""
    from symmetry_maps.maps import certify_endpoint_locality

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    m = 16
    assert m % px == 0 and m % py == 0
    kmax = 6
    nk = int(np.prod(kgrid))
    grid_arr = np.asarray(kgrid, dtype=np.int64)
    q_full_frac = (
        np.stack(np.unravel_index(np.arange(nk), kgrid), axis=1)
        / grid_arr[None, :].astype(np.float64)
    )

    # Spatial identity + optional 4-cycle inside every 4-centroid shard block.
    # For kgrid=(2,2,1), swap kx<->ky maps (0,0)->(0,0), (1,0)<->(0,1), (1,1)->(1,1).
    # For general kgrid with kx != ky (e.g. (3,2,1)), use mirror ky -> -ky (preserves grid).
    eye = np.eye(3, dtype=np.int64)
    if kgrid[0] == kgrid[1]:
        op1 = np.array([[0, 1, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int64)
    else:
        op1 = np.array([[1, 0, 0], [0, -1, 0], [0, 0, 1]], dtype=np.int64)

    if include_non_trivial_lg:
        # Spatial ops: [E, R1, E_cycle, E_cycle^2] so every q has a non-trivial stabilizer
        # with 4-element shard-local orbits -> cuts = (4,) inside L=8 on 2x2 mesh!
        rot_sp = np.stack([eye, op1, eye, eye], axis=0)
        nsp = 4
        perm_sp = np.zeros((nsp, m), dtype=np.int32)
        perm_sp[0] = np.arange(m, dtype=np.int32)
        for blk in range(0, m, 4):
            # Swap pairs inside each 4-block for op1 (involution)
            perm_sp[1, blk : blk + 4] = [blk + 1, blk + 0, blk + 3, blk + 2]
            # 4-cycle and its square inside each 4-block (both keep q invariant!)
            perm_sp[2, blk : blk + 4] = [blk + 1, blk + 2, blk + 3, blk + 0]
            perm_sp[3, blk : blk + 4] = [blk + 2, blk + 3, blk + 0, blk + 1]
        wraps_sp = np.zeros((nsp, m, 3), dtype=np.int32)
        wraps_sp[1, :, 0] = np.tile([0, 1, 0, -1], m // 4)
        wraps_sp[2, :, 1] = np.tile([0, 1, -1, 0], m // 4)
        wraps_sp[3, :, 1] = np.tile([1, 0, 0, -1], m // 4)
    else:
        rot_sp = eye[None, :, :]
        nsp = 1
        perm_sp = np.arange(m, dtype=np.int32)[None, :]
        wraps_sp = np.zeros((1, m, 3), dtype=np.int32)

    rotations = np.concatenate([rot_sp, -rot_sp], axis=0)
    perm = np.concatenate([perm_sp, perm_sp], axis=0)
    wraps = np.concatenate([wraps_sp, -wraps_sp], axis=0)
    canonical_rows = np.arange(2 * nsp, dtype=np.int32)
    auth_rows = (
        np.arange(2 * nsp, dtype=np.int32) if trs_measured
        else np.arange(nsp, dtype=np.int32)
    )

    # Build consistent IBZ q-wedge under authorized operations.
    denom = int(np.lcm.reduce(grid_arr))
    q_int = np.stack(np.unravel_index(np.arange(nk), kgrid), axis=1) * (denom // grid_arr)[None, :]
    q_map = {tuple(row): idx for idx, row in enumerate(q_int.tolist())}
    irr_idx_q = np.full(nk, -1, dtype=np.int32)
    sym_idx_q = np.zeros(nk, dtype=np.int32)
    q_irr_full_idx: list[int] = []
    for iq in range(nk):
        if irr_idx_q[iq] >= 0:
            continue
        p_id = len(q_irr_full_idx)
        q_irr_full_idx.append(iq)
        irr_idx_q[iq] = p_id
        sym_idx_q[iq] = 0
        for s_row in auth_rows:
            dst = tuple(((rotations[s_row] @ q_int[iq]) % denom).tolist())
            jq = q_map[dst]
            if irr_idx_q[jq] < 0:
                irr_idx_q[jq] = p_id
                sym_idx_q[jq] = int(s_row)

    q_irr_full_arr = np.asarray(q_irr_full_idx, dtype=np.int32)
    nq = int(q_irr_full_arr.size)
    q_irr_frac = q_full_frac[q_irr_full_arr]

    header = {
        "representation": "scalar-ordered-ph" if ordered else "scalar-trs-even-s",
        "grid": list(kgrid),
        "q_order": "canonical-full-flat",
        "q_shift": [0.0, 0.0, 0.0],
        "n_q_full": nk,
        "n_q_irr": nq,
        "q_irr_full_idx": q_irr_full_arr.tolist(),
        "n_mu_logical": m,
        "nspinor": 1,
        "Kmax": kmax,
        "K": [kmax] * nq,
        "factor_components": 1,
        "recipe": {
            "operator_realization": "little-group-reynolds-v1",
        },
        "qirr": {
            "irr_idx_q": irr_idx_q.tolist(),
            "sym_idx_q": sym_idx_q.tolist(),
            "q_irr_frac": q_irr_frac.tolist(),
            "n_sym_spatial": nsp,
            "sym_perm": perm.tolist(),
            "L_table": wraps.tolist(),
        },
        "operations": {
            "rows": canonical_rows.tolist(),
            "antiunitary": (canonical_rows >= nsp).tolist(),
            "trs_measured": bool(trs_measured),
            "trs_holds": bool(trs_measured),
            "typing_source": "synthetic-test-fixture",
            "rotation": rotations.tolist(),
            "authorized_rows": auth_rows.tolist(),
            "sym_perm": perm.tolist(),
            "L_table": wraps.tolist(),
        },
    }

    certs = {
        ax: certify_endpoint_locality(perm, mesh=mesh, mesh_axis=ax)
        for ax in ("x", "y")
    }
    policy = NS(
        trs_measured=bool(trs_measured),
        kgrid=kgrid,
        unfold_sym_idx=sym_idx_q,
    )
    tables = dict(
        parent_span=(0, nq),
        rows=np.arange(nk, dtype=np.int32),
        parent_rows=irr_idx_q,
        sym_rows=sym_idx_q,
        policy=policy,
        q_frac=q_irr_frac,
        packed_perm=perm,
        wraps=wraps,
        certificates=certs,
        n_sym_spatial=nsp,
    )
    identity_axis = NS(
        pack_permutations_host=lambda p, require_local=False: np.asarray(p, dtype=np.int32),
        pack_host=lambda a, axis=1, fill_value=0: np.asarray(a, dtype=np.int32),
    )
    meta = NS(
        nkx=kgrid[0], nky=kgrid[1], nkz=kgrid[2], nk_tot=nk, n_rmu=m, nspinor=1,
        mu_basis=NS(
            n_packed=m, n_logical=m, n_canonical=m, mesh_xy=mesh,
            is_identity=True,
            active_mask=np.ones(m, dtype=bool),
            layout=NS(axis=identity_axis),
        ),
    )
    return meta, header, tables


# ===========================================================================
# 1. _tangential_subtile_realizer & _tangential_lg_cuts(axis='x'|'y') parity
# ===========================================================================


def test_w29_1_tangential_subtile_realizer_2d_parity_and_lg_cuts():
    from common.collectives import device_put_process_local
    from distrib_la import gemm_plan
    from gw.mpa import sigma as mpa_sigma
    from gw.subtile_stream import build_subtile_2d_grid, plan_windows
    from symmetry_maps import project_little_group_operator

    mesh = _mesh4((2, 2))
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])

    cases = (
        (True, True, (False, True), ("axis", "face")),
        (True, False, (True,), ("axis",)),
        (False, True, (True,), ("axis",)),
        (False, False, (True,), ("axis",)),
    )
    for include_lg, trs_flag, traced_opts, layout_opts in cases:
        meta, header, tables = _build_symmetric_tangential_fixture(
            mesh, kgrid=(2, 2, 1), include_non_trivial_lg=include_lg, trs_measured=trs_flag,
        )
        nq = int(header["n_q_irr"])
        m = int(meta.mu_basis.n_packed)
        L_r, L_c = m // px, m // py
        kmax = int(header["Kmax"])

        row_cuts = mpa_sigma._tangential_lg_cuts(meta, header, (0, nq), mesh_xy=mesh, tables=tables, axis="x")
        col_cuts = mpa_sigma._tangential_lg_cuts(meta, header, (0, nq), mesh_xy=mesh, tables=tables, axis="y")
        expected_cuts = tuple(range(4, L_r, 4)) if include_lg else tuple(range(1, L_r))
        assert row_cuts == expected_cuts
        assert col_cuts == expected_cuts

        # Build a 2x2 orbit-aligned SubTile2DGrid (S_rows=4, S_cols=4, R=4).
        grid_2d = build_subtile_2d_grid(
            L_r, L_c,
            target_row_slabs=2, target_col_slabs=2,
            row_cuts=row_cuts, col_cuts=col_cuts,
            row_plan_fn=lambda s_c, c_fn: plan_windows(L_r, 16 * s_c, c_fn, tile_bytes=4 * 16 * s_c),
        )
        assert grid_2d is not None
        assert (grid_2d.n_row_slabs, grid_2d.n_col_slabs) == (2, 2)
        R, S_cols = int(grid_2d.R), int(grid_2d.S_cols)
        assert R == 4 and S_cols == 4

        rng = np.random.default_rng(2901 + int(include_lg) * 10 + int(trs_flag))
        b_np = (rng.normal(size=(nq, m, 1, kmax)) + 1j * rng.normal(size=(nq, m, 1, kmax))) / 4.0
        poles_np = (0.5 + np.arange(nq)[:, None] * 0.2 + np.arange(kmax)[None, :] * 0.15) ** 2
        intervals_np = np.array([[0, kmax], [1, kmax - 1], [0, kmax - 2], [2, kmax]][:nq], dtype=np.int32)
        e_ref_b, t_node = 0.17, 0.35 + 0.11j

        kgrid = tuple(header["grid"])
        qids = np.asarray(header["q_irr_full_idx"])
        qfrac = np.stack(np.unravel_index(qids, kgrid), axis=1) / np.asarray(kgrid, np.float64)[None, :]

        for traced_tables in traced_opts:
            sub_realize = mpa_sigma._tangential_subtile_realizer(
                meta, header, (0, nq), mesh_xy=mesh, R=R, S_nu=S_cols,
                tables=tables, traced_tables=traced_tables,
            )
            lg_dev = (
                tuple(
                    device_put_process_local(a, NamedSharding(mesh, sp))
                    for a, sp in zip(sub_realize.lg_tables_host, sub_realize.lg_tables_specs)
                )
                if traced_tables else None
            )

            for layout in layout_opts:
                specs = mpa_sigma._tangential_factor_specs(layout)
                b_x = device_put_process_local(b_np, NamedSharding(mesh, specs[0]))
                b_y = device_put_process_local(b_np, NamedSharding(mesh, specs[1]))
                poles_d = device_put_process_local(poles_np, NamedSharding(mesh, P()))
                iv_d = device_put_process_local(intervals_np, NamedSharding(mesh, P()))

                gemm_full = gemm_plan(
                    mesh, m=m, k=kmax, n=m, nq=nq, dtype=np.complex128,
                    layout=layout, enable_active_range=True, warmup=False,
                )
                plus_full, tr_full = mpa_sigma.synthesize_tangential_parents(
                    b_x, b_y, poles_d, iv_d, e_ref_b, t_node, mesh_xy=mesh,
                    gemm=gemm_full, layout=layout, active_range=True,
                )
                if include_lg or trs_flag:
                    w_ref, wt_ref = project_little_group_operator(
                        plus_full, transposed_partner=tr_full, q_full_idx=qids, q_irr_frac=qfrac,
                        sym_mats_k=np.asarray(header["operations"]["rotation"]),
                        sym_perm=np.asarray(tables["packed_perm"], dtype=np.int32),
                        L_table=np.asarray(tables["wraps"], dtype=np.int32),
                        active_symmetry_rows=np.asarray(header["operations"]["authorized_rows"], dtype=np.int32),
                        kgrid=kgrid, n_sym_spatial=int(header["qirr"]["n_sym_spatial"]),
                        mesh=mesh, active_mask=meta.mu_basis.active_mask,
                        fixed_q_trs=bool(trs_flag),
                    )
                else:
                    w_ref, wt_ref = plus_full, tr_full
                w_ref_np, wt_ref_np = np.asarray(w_ref), np.asarray(wt_ref)

                col_slicer = mpa_sigma._slice_tangential_col_factor_program(
                    mesh, S_cols, specs[1], 1,
                )
                gemm_sub = gemm_plan(
                    mesh, m=px * R, k=kmax, n=py * S_cols, nq=nq, dtype=np.complex128,
                    layout=layout, enable_active_range=True, warmup=False,
                )
                w_rec = np.zeros_like(w_ref_np)
                wt_rec = np.zeros_like(wt_ref_np)

                for c_idx in range(grid_2d.n_col_slabs):
                    cs = int(grid_2d.col_starts[c_idx])
                    clo, chi = (int(v) for v in grid_2d.col_spans[c_idx])
                    b_y_c = col_slicer(b_y, jnp.int32(cs))
                    try:
                        for b_idx in range(grid_2d.n_row_slabs):
                            for row_spec in grid_2d.row_windows[b_idx]:
                                s_full, _s_rel, lo, hi = (int(v) for v in row_spec)
                                if hi <= lo:
                                    continue
                                raw_p, raw_t = mpa_sigma.synthesize_tangential_row_window(
                                    b_x, b_y_c, poles_d, iv_d, e_ref_b, t_node, mesh_xy=mesh,
                                    gemm=gemm_sub, s=jnp.int32(s_full), R=R,
                                    layout=layout, active_range=True,
                                )
                                if traced_tables:
                                    wp, wtp = sub_realize(
                                        raw_p, raw_t, jnp.int32(s_full), jnp.int32(lo), jnp.int32(hi),
                                        jnp.int32(cs), jnp.int32(clo), jnp.int32(chi), lg_dev,
                                    )
                                else:
                                    wp, wtp = sub_realize(
                                        raw_p, raw_t, jnp.int32(s_full), jnp.int32(lo), jnp.int32(hi),
                                        jnp.int32(cs), jnp.int32(clo), jnp.int32(chi),
                                    )
                                wp_np, wtp_np = np.asarray(wp), np.asarray(wtp)
                                for x_r in range(px):
                                    for y_r in range(py):
                                        sw = wp_np[:, x_r * R : (x_r + 1) * R, y_r * S_cols : (y_r + 1) * S_cols]
                                        swt = wtp_np[:, x_r * R : (x_r + 1) * R, y_r * S_cols : (y_r + 1) * S_cols]
                                        dst_r = slice(x_r * L_r + s_full + lo, x_r * L_r + s_full + hi)
                                        dst_c = slice(y_r * L_c + cs + clo, y_r * L_c + cs + chi)
                                        w_rec[:, dst_r, dst_c] = sw[:, lo:hi, clo:chi]
                                        wt_rec[:, dst_r, dst_c] = swt[:, lo:hi, clo:chi]
                    finally:
                        if isinstance(b_y_c, jax.Array) and b_y_c is not b_y and not b_y_c.is_deleted():
                            b_y_c.delete()

                np.testing.assert_allclose(w_rec, w_ref_np, rtol=1e-13, atol=1e-13)
                np.testing.assert_allclose(wt_rec, wt_ref_np, rtol=1e-13, atol=1e-13)


# ===========================================================================
# 2. End-to-end Tangential Sigma_c parity:
#    Resident 1x1 axis vs forced 2x2 2D sub-tile axis vs 1D face,
#    2x & 1x psi_parent, TRS & non-TRS (ordered), OnShell + grid + chunked
# ===========================================================================


def _build_sigma_sweep_fixture(
    mesh: Mesh,
    *,
    trs_mode: str,
    single_face: bool,
    chunked: bool = False,
):
    """Build complete Wavefunctions + WSynthesis + sigma window plan on P=4 (2x2)."""
    from common.collectives import device_put_process_local
    from distrib_la import gemm_plan
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan
    from gw.mpa import sigma as mpa_sigma
    from gw.mpa.sector_sigma import hole_tables
    from gw.mpa.sigma_windows import (
        summarize_tangential_poles,
        tangential_frequencies,
        tangential_intervals,
    )
    from gw.ppm_sigma import on_shell_request
    from gw.wavefunction_bundle import BandSlices, ParentGreenCarrier, Wavefunctions
    RYD_TO_EV = mpa_sigma.RYD_TO_EV
    from symmetry_maps import QirrOperator, SymMaps, device_load_tables, project_little_group_operator

    is_trs = (trs_mode == "trs")
    ordered = not is_trs
    kgrid = (3, 2, 1)
    fft_grid = (4, 4, 2)
    nk = int(np.prod(kgrid))
    meta, header, tables = _build_symmetric_tangential_fixture(
        mesh, kgrid=kgrid, include_non_trivial_lg=True,
        trs_measured=is_trs, ordered=ordered,
    )
    nq = int(header["n_q_irr"])
    m = int(meta.mu_basis.n_packed)
    kmax = int(header["Kmax"])
    nb, nb_sig, ns = 6, 4, 1
    n_occ = 3

    kf = (
        np.stack(np.unravel_index(np.arange(nk), kgrid), axis=1)
        / np.asarray(kgrid, np.float64)[None, :]
    )
    wfn_stub = NS(
        trs_holds=is_trs,
        ntran=1,
        kgrid=np.asarray(kgrid, np.int32),
        nkpts=nk,
        kpoints=kf,
        sym_matrices=np.eye(3, dtype=np.int64)[None],
        shift=np.zeros(3, np.float64),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sym = SymMaps(wfn_stub)
    cidx = np.stack(np.unravel_index(np.arange(m), fft_grid), axis=1).astype(np.int32)
    k_unfold_plan = build_centroid_k_unfold_plan(sym, cidx, fft_grid, mesh, nspinor=ns, parent_k_frac=kf)
    n_kpar = int(k_unfold_plan.n_parent)

    rng = np.random.default_rng(2920 + int(is_trs) * 100 + int(single_face) * 10 + int(chunked))
    psi_parent = (rng.normal(size=(n_kpar, nb, ns, m)) + 1j * rng.normal(size=(n_kpar, nb, ns, m))) / 3.0
    psi_mun_np = np.transpose(psi_parent, (0, 2, 3, 1)).copy()
    psi_nmu_dev = device_put_process_local(psi_parent, NamedSharding(mesh, P(None, "x", None, "y")))
    psi_mun_dev = (
        None if single_face
        else device_put_process_local(psi_mun_np, NamedSharding(mesh, P(None, None, "x", "y")))
    )

    base_e = np.concatenate([np.linspace(-0.75, -0.25, n_occ), np.linspace(0.30, 1.15, nb - n_occ)])
    e_par = np.zeros((n_kpar, nb), dtype=np.float64)
    for ip in range(n_kpar):
        e_par[ip] = base_e + 0.05 * (ip + 1) * np.linspace(0.7, 1.3, nb)
    e_full = e_par[np.asarray(k_unfold_plan.irr_idx, dtype=np.int64)]
    occ_par = np.zeros_like(e_par)
    occ_par[:, :n_occ] = 1.0
    occ_full = occ_par[np.asarray(k_unfold_plan.irr_idx, dtype=np.int64)]

    carrier = ParentGreenCarrier(
        psi_nmu_dev, psi_mun_dev,
        device_put_process_local(e_par, NamedSharding(mesh, P())),
        device_put_process_local(occ_par, NamedSharding(mesh, P())),
        k_unfold_plan,
    )
    slices = BandSlices.from_band_edges(0, 0, n_occ, nb_sig, nb, b4_logical=nb)
    wfns = Wavefunctions(
        device_put_process_local(e_full, NamedSharding(mesh, P())),
        device_put_process_local(occ_full, NamedSharding(mesh, P())),
        slices,
        green_parent=carrier,
    )

    # Low-rank tangential factors b_X, b_Y and sorted positive squared poles.
    b_np = (rng.normal(size=(nq, m, 1, kmax)) + 1j * rng.normal(size=(nq, m, 1, kmax))) / 4.0
    poles_np = (0.45 + np.arange(nq)[:, None] * 0.12 + np.arange(kmax)[None, :] * 0.18) ** 2
    counts_np = np.full(nq, kmax, dtype=np.int64)
    freqs = tangential_frequencies(poles_np, counts_np)

    q_wedge = QirrOperator(
        values=None,
        irr_idx=np.asarray(header["qirr"]["irr_idx_q"], np.int32),
        sym_idx=np.asarray(header["qirr"]["sym_idx_q"], np.int32),
        sym_perm=np.asarray(tables["packed_perm"], np.int32),
        L_table=np.asarray(tables["wraps"], np.int32),
        q_irr_frac=np.asarray(header["qirr"]["q_irr_frac"], np.float64),
        n_sym_spatial=int(header["qirr"]["n_sym_spatial"]),
        full_rows=np.asarray(header["q_irr_full_idx"], np.int32),
        trs_rule="pair_transpose",
    )
    particle_tbl = q_wedge.load_tables(mesh)
    w_loads = (
        device_load_tables(particle_tbl, mesh),
        device_load_tables(hole_tables(particle_tbl, kgrid), mesh) if ordered else None,
    )
    branch_load = lambda sp: w_loads[1] if (ordered and sp == "val") else w_loads[0]

    specs = mpa_sigma._tangential_factor_specs("axis")
    if chunked:
        n_chunks, width = 2, kmax // 2
        b_ch = np.moveaxis(b_np.reshape(nq, m, 1, n_chunks, width), -2, 0)
        p_ch = np.moveaxis(poles_np.reshape(nq, n_chunks, width), -2, 0)
        b_x = device_put_process_local(b_ch, NamedSharding(mesh, P(None, *specs[0])))
        b_y = device_put_process_local(b_ch, NamedSharding(mesh, P(None, *specs[1])))
        poles_d = device_put_process_local(p_ch, NamedSharding(mesh, P()))
    else:
        n_chunks, width = 1, kmax
        b_x = device_put_process_local(b_np, NamedSharding(mesh, specs[0]))
        b_y = device_put_process_local(b_np, NamedSharding(mesh, specs[1]))
        poles_d = device_put_process_local(poles_np, NamedSharding(mesh, P()))

    qids = np.asarray(header["q_irr_full_idx"])
    qfrac = np.stack(np.unravel_index(qids, kgrid), axis=1) / np.asarray(kgrid, np.float64)[None, :]
    gemm_full = gemm_plan(
        mesh, m=m, k=width, n=m, nq=nq, dtype=np.complex128,
        layout="axis", enable_active_range=True, warmup=False,
    )

    def full_w_kernel(factors_by_panel, poles_by_panel, intervals, load, _lg_tables, e_ref, t_node):
        if not chunked:
            plus, tr = mpa_sigma.synthesize_tangential_parents(
                *factors_by_panel[0], poles_by_panel[0], jnp.clip(intervals, 0, width),
                e_ref, t_node, mesh_xy=mesh, gemm=gemm_full, layout="axis", active_range=True,
            )
        else:
            plus = jnp.zeros((nq, m, m), dtype=jnp.complex128)
            tr = jnp.zeros((nq, m, m), dtype=jnp.complex128)
            for j in range(n_chunks):
                sel = jnp.clip(intervals - j * width, 0, width)
                pj, tj = mpa_sigma.synthesize_tangential_parents(
                    factors_by_panel[0][0][j], factors_by_panel[0][1][j],
                    poles_by_panel[0][j], sel, e_ref, t_node,
                    mesh_xy=mesh, gemm=gemm_full, layout="axis", active_range=True,
                )
                plus = plus + pj
                tr = tr + tj
        w, wt = project_little_group_operator(
            plus, transposed_partner=tr, q_full_idx=qids, q_irr_frac=qfrac,
            sym_mats_k=np.asarray(header["operations"]["rotation"]),
            sym_perm=np.asarray(tables["packed_perm"], dtype=np.int32),
            L_table=np.asarray(tables["wraps"], dtype=np.int32),
            active_symmetry_rows=np.asarray(header["operations"]["authorized_rows"], dtype=np.int32),
            kgrid=kgrid, n_sym_spatial=int(header["qirr"]["n_sym_spatial"]),
            mesh=mesh, active_mask=meta.mu_basis.active_mask, fixed_q_trs=is_trs,
        )
        return w, wt, load

    def _make_synthesis(tag: str, *, with_row_synth: bool = False):
        syn = mpa_sigma.WSynthesis(
            full_w_kernel,
            lambda sp, iv: (((b_x, b_y),), (poles_d,), iv, branch_load(sp), ((),)),
            lambda: (((b_x, b_y),), (poles_d,)),
            lambda _r=None: None,
            0, (tag, trs_mode, single_face, chunked),
            tile_bytes=16 * nq * m * m // int(mesh.size),
            window_intervals=lambda idx, bnds: tangential_intervals(freqs, np.asarray(idx), np.asarray(bnds)),
        )
        syn.q_wedge = q_wedge
        syn.lg_tables = ((),)
        syn.branch_orientation = lambda _sp: "pair"
        syn.w_kernel_for = lambda _sp: full_w_kernel
        sub_spec = dict(
            header=header, layout="axis", width=width, n_chunks=n_chunks,
            chunked=chunked,
            panels=(dict(span=(0, nq), count=nq, tables=tables),),
            weights_fn=mpa_sigma._tangential_weights, nq=nq, m=m,
            factor_specs=specs,
        )
        syn._subtile_synth = sub_spec
        syn._row_synth = (
            dict(sub_spec, row_window=4, tile_bytes=16 * 4 * 400)
            if with_row_synth else None
        )
        return syn

    omega_grid_ry = np.array([-0.55, -0.10, 0.35, 0.85], dtype=np.float64)
    e_ev_full = e_full[:, :nb_sig] * RYD_TO_EV
    on_shell_req = on_shell_request(
        e_eval_rel_ev=e_ev_full,
        e_dft_rel_ev=e_ev_full,
        omega_range_ev=(float(e_ev_full.min()) - 2.0, float(e_ev_full.max()) + 2.0),
        out_of_grid="clamp",
        irr_idx=np.asarray(k_unfold_plan.irr_idx, dtype=np.int32),
        n_parent=n_kpar,
    )
    branches_grid = mpa_sigma._branches(wfns, omega_grid_ry, efermi_ry=0.0)
    branches_os = mpa_sigma._branches(
        wfns, np.asarray(on_shell_req.frequencies_ry, np.float64), efermi_ry=0.0,
    )
    summaries_grid = summarize_tangential_poles(
        poles_np, counts_np, branches_grid, regularization_width_ry=0.15, edge_factor=1.5,
    )
    summaries_os = summarize_tangential_poles(
        poles_np, counts_np, branches_os, regularization_width_ry=0.15, edge_factor=1.5,
    )
    plan_grid, geom_grid = mpa_sigma.plan_sigma_windows(
        summaries_grid, branches_grid, omega_grid_ry, 0.15, eps=5e-3, scope="box",
        print_fn=lambda *_a, **_k: None, edge_factor=1.5,
    )
    plan_os, geom_os = mpa_sigma.plan_sigma_windows(
        summaries_os, branches_os, np.asarray(on_shell_req.frequencies_ry, np.float64),
        0.15, eps=5e-3, scope="box", print_fn=lambda *_a, **_k: None, edge_factor=1.5,
    )
    return dict(
        wfns=wfns, meta=meta, header=header, tables=tables,
        q_wedge=q_wedge, k_unfold_plan=k_unfold_plan,
        make_synthesis=_make_synthesis,
        omega_grid_ry=omega_grid_ry, on_shell_req=on_shell_req,
        plan_grid=plan_grid, geom_grid=geom_grid,
        plan_os=plan_os, geom_os=geom_os,
    )


@pytest.mark.parametrize("trs_mode", ("trs", "ordered"))
@pytest.mark.parametrize("single_face", (False, True))
def test_w29_2_tangential_sigma_c_2d_subtile_axis_vs_resident_vs_face_parity(
    monkeypatch, trs_mode: str, single_face: bool,
):
    from ffi.fft import xla_reference
    from gw.mpa import sigma as mpa_sigma
    from gw import subtile_stream
    from lxkit import memory as lx_mem

    mesh = _mesh4((2, 2))
    fx = _build_sigma_sweep_fixture(mesh, trs_mode=trs_mode, single_face=single_face, chunked=False)

    # Intercept prepare_green_operands to verify materialize_left_face=False everywhere.
    mat_left_seen: list[bool] = []
    orig_pgo = subtile_stream.prepare_green_operands

    def _spy_pgo(*args, **kwargs):
        mat_left_seen.append(bool(kwargs.get("materialize_left_face", False)))
        return orig_pgo(*args, **kwargs)

    monkeypatch.setattr(subtile_stream, "prepare_green_operands", _spy_pgo)

    # Wrap choose_sigma_pole_slabs to verify 2x2 sub-tile plan was constructed.
    chosen_plans: list = []
    orig_choose = mpa_sigma.choose_sigma_pole_slabs

    def _spy_choose(*args, **kwargs):
        res = orig_choose(*args, **kwargs)
        chosen_plans.append(res)
        return res

    monkeypatch.setattr(mpa_sigma, "choose_sigma_pole_slabs", _spy_choose)

    with xla_reference():
        # --- (A) On-shell sweep (defer_finish=True + cross-slab amortization) ---
        syn_res_os = fx["make_synthesis"]("w29-res-os")
        res_os = mpa_sigma._integrate_sigma_batches(
            fx["wfns"], ((0, None, None, None),), 1, fx["plan_os"],
            fx["on_shell_req"], fx["meta"], mesh, pole_batch_size=1,
            w_synthesis=syn_res_os,
            tau_capacity=fx["geom_os"].get("sc_tau_capacity"),
            print_fn=lambda *_a, **_k: None,
        )

        chosen_plans.clear()
        syn_2d_os = fx["make_synthesis"]("w29-2d-os")
        sub22_os = mpa_sigma._integrate_sigma_batches(
            fx["wfns"], ((0, None, None, None),), 1, fx["plan_os"],
            fx["on_shell_req"], fx["meta"], mesh, pole_batch_size=1,
            w_synthesis=syn_2d_os,
            tau_capacity=fx["geom_os"].get("sc_tau_capacity"),
            print_fn=lambda *_a, **_k: None,
            _force_subtile_2d=(2, 2),
        )
        assert len(chosen_plans) == 1 and chosen_plans[0] is not None
        assert chosen_plans[0].is_2d_axis
        assert (chosen_plans[0].n_row_slabs, chosen_plans[0].n_col_slabs) == (2, 2)

        # Force 1D "face" fallback by reporting 0 bytes room to prepare_green_operands.
        with monkeypatch.context() as mc:
            mc.setattr(lx_mem, "room", lambda **_k: 0)
            syn_face_os = fx["make_synthesis"]("w29-face-os", with_row_synth=True)
            face_os = mpa_sigma._integrate_sigma_batches(
                fx["wfns"], ((0, None, None, None),), 1, fx["plan_os"],
                fx["on_shell_req"], fx["meta"], mesh, pole_batch_size=1,
                w_synthesis=syn_face_os,
                tau_capacity=fx["geom_os"].get("sc_tau_capacity"),
                print_fn=lambda *_a, **_k: None,
            )

        diag_name = fx["on_shell_req"].names[0]
        ref_diag = np.asarray(res_os.sigma_c_kij.diagonal(diag_name))
        sub_diag = np.asarray(sub22_os.sigma_c_kij.diagonal(diag_name))
        face_diag = np.asarray(face_os.sigma_c_kij.diagonal(diag_name))
        ref_pair = np.asarray(res_os.sigma_c_kij.pair)
        sub_pair = np.asarray(sub22_os.sigma_c_kij.pair)
        face_pair = np.asarray(face_os.sigma_c_kij.pair)
        ref_slots = np.asarray(res_os.sigma_c_kij.slots)
        sub_slots = np.asarray(sub22_os.sigma_c_kij.slots)
        face_slots = np.asarray(face_os.sigma_c_kij.slots)

        assert float(np.max(np.abs(sub_diag - ref_diag))) < 1e-12
        assert float(np.max(np.abs(sub_pair - ref_pair))) < 1e-12
        assert float(np.max(np.abs(sub_slots - ref_slots))) < 1e-12
        assert float(np.max(np.abs(face_diag - ref_diag))) < 1e-12
        assert float(np.max(np.abs(face_pair - ref_pair))) < 1e-12
        assert float(np.max(np.abs(face_slots - ref_slots))) < 1e-12

        # --- (B) Omega-grid sweep + keep_branches on non-TRS ordered ---
        if trs_mode == "ordered" and single_face:
            syn_res_g = fx["make_synthesis"]("w29-res-grid")
            res_g = mpa_sigma._integrate_sigma_batches(
                fx["wfns"], ((0, None, None, None),), 1, fx["plan_grid"],
                None, fx["meta"], mesh, pole_batch_size=1,
                w_synthesis=syn_res_g,
                tau_capacity=fx["geom_grid"].get("sc_tau_capacity"),
                omega_grid_ry=fx["omega_grid_ry"],
                keep_branches=True,
                print_fn=lambda *_a, **_k: None,
            )
            syn_2d_g = fx["make_synthesis"]("w29-2d-grid")
            sub22_g = mpa_sigma._integrate_sigma_batches(
                fx["wfns"], ((0, None, None, None),), 1, fx["plan_grid"],
                None, fx["meta"], mesh, pole_batch_size=1,
                w_synthesis=syn_2d_g,
                tau_capacity=fx["geom_grid"].get("sc_tau_capacity"),
                omega_grid_ry=fx["omega_grid_ry"],
                keep_branches=True,
                print_fn=lambda *_a, **_k: None,
                _force_subtile_2d=(2, 2),
            )
            assert float(np.max(np.abs(np.asarray(sub22_g.sigma_c_kij) - np.asarray(res_g.sigma_c_kij)))) < 1e-12
            for sp in ("cond", "val"):
                err_b = float(np.max(np.abs(
                    np.asarray(sub22_g.branches[sp]) - np.asarray(res_g.branches[sp])
                )))
                assert err_b < 1e-12, f"branch {sp} parity drift: {err_b}"

    # Verify materialize_left_face was ALWAYS False (zero redundant +F copy!).
    assert mat_left_seen and all(v is False for v in mat_left_seen)


def test_w29_2b_tangential_sigma_c_chunked_and_2x1_subtile_parity():
    """Verify chunked pole columns (n_chunks=2) and 2x1 sub-tile match Resident 1x1 to <1e-12."""
    from ffi.fft import xla_reference
    from gw.mpa import sigma as mpa_sigma

    mesh = _mesh4((2, 2))
    fx = _build_sigma_sweep_fixture(mesh, trs_mode="trs", single_face=True, chunked=True)
    with xla_reference():
        res_g = mpa_sigma._integrate_sigma_batches(
            fx["wfns"], ((0, None, None, None),), 1, fx["plan_grid"],
            None, fx["meta"], mesh, pole_batch_size=1,
            w_synthesis=fx["make_synthesis"]("w29-chk-res"),
            tau_capacity=fx["geom_grid"].get("sc_tau_capacity"),
            omega_grid_ry=fx["omega_grid_ry"],
            print_fn=lambda *_a, **_k: None,
        )
        sub22_g = mpa_sigma._integrate_sigma_batches(
            fx["wfns"], ((0, None, None, None),), 1, fx["plan_grid"],
            None, fx["meta"], mesh, pole_batch_size=1,
            w_synthesis=fx["make_synthesis"]("w29-chk-22"),
            tau_capacity=fx["geom_grid"].get("sc_tau_capacity"),
            omega_grid_ry=fx["omega_grid_ry"],
            print_fn=lambda *_a, **_k: None,
            _force_subtile_2d=(2, 2),
        )
        sub21_g = mpa_sigma._integrate_sigma_batches(
            fx["wfns"], ((0, None, None, None),), 1, fx["plan_grid"],
            None, fx["meta"], mesh, pole_batch_size=1,
            w_synthesis=fx["make_synthesis"]("w29-chk-21"),
            tau_capacity=fx["geom_grid"].get("sc_tau_capacity"),
            omega_grid_ry=fx["omega_grid_ry"],
            print_fn=lambda *_a, **_k: None,
            _force_subtile_2d=(2, 1),
        )
    ref_np = np.asarray(res_g.sigma_c_kij)
    assert float(np.max(np.abs(np.asarray(sub22_g.sigma_c_kij) - ref_np))) < 1e-12
    assert float(np.max(np.abs(np.asarray(sub21_g.sigma_c_kij) - ref_np))) < 1e-12


# ===========================================================================
# 3. choose_sigma_pole_slabs(..., is_tangential_synth=True) fast-path & tight
# ===========================================================================


def test_w29_3_choose_sigma_pole_slabs_tangential_fast_path_and_tight(monkeypatch):
    import distrib_la
    from common import fft_helpers
    from ffi import fft as ffi_fft
    from gw.mpa.sigma import choose_sigma_pole_slabs
    from tests.unit.test_unit_w27c_subtile_2d_axis import _make_scaling_planner_stubs

    # (a) Hard CPU guard: returns None on CPU without _force_subtile_2d.
    real_cpu_mesh = _mesh4((2, 2))
    m_cpu, kp_cpu, qw_cpu = _make_scaling_planner_stubs(
        px=2, py=2, n_rmu=11280, ns=1, n_parent=5, n_q_pole=5, nk=9, orbit_size=16,
    )
    assert choose_sigma_pole_slabs(
        mesh_xy=real_cpu_mesh, kgrid=(3, 3, 1), k_unfold_plan=kp_cpu, q_wedge=qw_cpu,
        face_shape=(5, 1264, 11280, 1), face_band_extent=304,
        n_q_pole=5, n_p_batch=1, has_odd=False, omega_is_complex=False,
        F_bytes=0.29e9, budget_bytes=3.2e9, is_tangential_synth=True,
    ) is None

    # Simulate CUDA + mathdx GPU environment for automatic 2D sub-tile selection.
    monkeypatch.setattr(distrib_la, "mesh_platform", lambda _m: "CUDA")
    monkeypatch.setattr(fft_helpers, "kconv_backend", lambda _m, _kg: "mathdx")
    monkeypatch.setattr(ffi_fft, "rocm_kbox_target", lambda _m, _kg, _op, _ns: None)

    # (b) MoS2 4x4 Resident (63.4 GB): returns None -> untouched 1x1 axis fast path!
    assert choose_sigma_pole_slabs(
        mesh_xy=m_cpu, kgrid=(3, 3, 1), k_unfold_plan=kp_cpu, q_wedge=qw_cpu,
        face_shape=(5, 1264, 11280, 1), face_band_extent=304,
        n_q_pole=5, n_p_batch=1, has_odd=False, omega_is_complex=False,
        F_bytes=0.30e9, budget_bytes=63.43e9,
        is_tangential_synth=True, tangential_has_row_window=True,
        tangential_row_w_extra_col=16.0 * 5, tangential_row_w_extra_const=16.0 * 5 * 8,
    ) is None

    # (c) MoS2 4x4 Tight (3.2 GB): selects 2D sub-tile "axis" automatically!
    plan_tight = choose_sigma_pole_slabs(
        mesh_xy=m_cpu, kgrid=(3, 3, 1), k_unfold_plan=kp_cpu, q_wedge=qw_cpu,
        face_shape=(5, 1264, 11280, 1), face_band_extent=304,
        n_q_pole=5, n_p_batch=1, has_odd=False, omega_is_complex=False,
        F_bytes=0.30e9, budget_bytes=3.2e9,
        is_tangential_synth=True, tangential_has_row_window=True,
        tangential_row_w_extra_col=16.0 * 5, tangential_row_w_extra_const=16.0 * 5 * 8,
    )
    assert plan_tight is not None and plan_tight.is_2d_axis
    assert plan_tight.n_slabs >= 2

    # (d) 80 Ry 8x8 86.9k (16xA100, 63.43 GB): selects 2x2 sub-tile "axis" (pole_bytes=0)!
    n_rmu_86 = 86912
    F_86 = 16.0 * 5 * 20032 * 1 * n_rmu_86 / 16.0
    m86, kp86, qw86 = _make_scaling_planner_stubs(
        px=4, py=4, n_rmu=n_rmu_86, ns=1, n_parent=5, n_q_pole=5, nk=9, orbit_size=16,
    )
    plan_86 = choose_sigma_pole_slabs(
        mesh_xy=m86, kgrid=(3, 3, 1), k_unfold_plan=kp86, q_wedge=qw86,
        face_shape=(5, 20032, n_rmu_86, 1), face_band_extent=1216,
        n_q_pole=5, n_p_batch=1, has_odd=False, omega_is_complex=False,
        F_bytes=F_86 + 0.03e9, budget_bytes=63.43e9,
        is_tangential_synth=True, tangential_has_row_window=True,
        tangential_row_w_extra_col=16.0 * 5, tangential_row_w_extra_const=16.0 * 5 * 8,
    )
    assert plan_86 is not None and plan_86.is_2d_axis
    assert (plan_86.n_row_slabs, plan_86.n_col_slabs) == (2, 2)


# ===========================================================================
# 4. Unified memory_plan.py & stage_inventory.py calibration & WBSE guard
# ===========================================================================


def test_w29_4_unified_memory_plan_and_stage_inventory_tangential(monkeypatch):
    from common.memory_plan import build_gw_memory_plan, memory_plan_lines
    from gw import stage_inventory as inv

    monkeypatch.delenv("LORRAX_DISK_Q_SPILL", raising=False)
    monkeypatch.delenv("LORRAX_TIER_PIN", raising=False)

    GB = 1e9
    RAM_251 = 251 * (1024 ** 3)
    BUDGET_A100 = 63.43 * GB

    def _stage_map(plan):
        return {s.name: s for s in plan.stages}

    # (1) MoS2 4x4 63.4 GB Resident Tangential (P=4): untouched fast path <= 22.0 GB!
    p_4x4_res = build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=304, nb_chi=1264, n_mu=11280, nspinor=1,
        mesh_shape=(2, 2), budget_bytes=BUDGET_A100, limit_bytes=75.0 * GB, total_bytes=85.0 * GB,
        linalg="distributed", backend="CUDA", ngkmax=25000, ng_zeta=25000,
        fft_grid=(64, 64, 128), kgrid=(3, 3, 1), trs_allowed=True, sys_dim=2,
        compute_mode="tangential", n_pole=8, persist_w0=True, write_zeta_file=True,
        restart=False, ranks_per_node=4, host_node_total_bytes=RAM_251,
    )
    st_res = _stage_map(p_4x4_res)
    assert p_4x4_res.peak_bytes <= 22.0 * GB
    assert st_res["4. Pole fit W(q,omega)"].peak_bytes <= 3.35 * GB
    assert "axis" in st_res["5. Self-energy Sigma"].bottleneck
    assert "sub-tiles" not in st_res["5. Self-energy Sigma"].bottleneck

    # (2) MoS2 4x4 3.2 GB Tight Tangential (P=4): Stages 3-5 <= 3.7 GB (down from 10.62 GB OOM)!
    p_4x4_tight = build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=304, nb_chi=1264, n_mu=11280, nspinor=1,
        mesh_shape=(2, 2), budget_bytes=3.2 * GB, limit_bytes=3.2 * GB, total_bytes=3.2 * GB,
        linalg="distributed", backend="CUDA", ngkmax=25000, ng_zeta=25000,
        fft_grid=(64, 64, 128), kgrid=(3, 3, 1), trs_allowed=True, sys_dim=2,
        compute_mode="tangential", n_pole=8, persist_w0=True, write_zeta_file=True,
        restart=False, ranks_per_node=4, host_node_total_bytes=RAM_251,
    )
    st_tight = _stage_map(p_4x4_tight)
    assert st_tight["1. Resident psi & V(q)"].peak_bytes <= 0.5 * GB
    assert "host-staged" in st_tight["1. Resident psi & V(q)"].bottleneck
    assert st_tight["3. Screening chi0 & W"].peak_bytes <= 3.7 * GB
    assert st_tight["4. Pole fit W(q,omega)"].peak_bytes <= 1.3 * GB
    assert st_tight["5. Self-energy Sigma"].peak_bytes <= 3.7 * GB
    assert "sub-tiles" in st_tight["5. Self-energy Sigma"].bottleneck

    # (3) 80 Ry 8x8 60k Tangential (16xA100, 251 GiB, Fresh & Restart): <= 53.0 GB, min_P <= 16!
    for restart in (False, True):
        p_60k = build_gw_memory_plan(
            nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=60000, nspinor=1,
            mesh_shape=(4, 4), budget_bytes=BUDGET_A100, limit_bytes=75.0 * GB, total_bytes=85.0 * GB,
            linalg="distributed", backend="CUDA", ngkmax=150000, ng_zeta=150000,
            fft_grid=(96, 96, 72), kgrid=(3, 3, 1), trs_allowed=True, sys_dim=2,
            compute_mode="tangential", n_pole=8, persist_w0=True, write_zeta_file=True,
            restart=restart, ranks_per_node=4, host_node_total_bytes=RAM_251,
        )
        st60 = _stage_map(p_60k)
        assert p_60k.peak_bytes <= 53.0 * GB
        assert p_60k.min_square_p is not None and p_60k.min_square_p <= 16
        assert st60["4. Pole fit W(q,omega)"].peak_bytes <= 13.0 * GB
        assert st60["5. Self-energy Sigma"].peak_bytes <= 46.5 * GB
        assert "sub-tiles" in st60["5. Self-energy Sigma"].bottleneck
        assert p_60k.host_peak_bytes <= p_60k.host_budget_bytes

    # (4) 80 Ry 8x8 86.9k Tangential (16xA100, 251 GiB, Fresh & Restart): <= 53.5 GB, min_P <= 16!
    for restart in (False, True):
        p_86k = build_gw_memory_plan(
            nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=86910, nspinor=1,
            mesh_shape=(4, 4), budget_bytes=BUDGET_A100, limit_bytes=75.0 * GB, total_bytes=85.0 * GB,
            linalg="distributed", backend="CUDA", ngkmax=150000, ng_zeta=150000,
            fft_grid=(96, 96, 72), kgrid=(3, 3, 1), trs_allowed=True, sys_dim=2,
            compute_mode="tangential", n_pole=8, persist_w0=True, write_zeta_file=True,
            restart=restart, ranks_per_node=4, host_node_total_bytes=RAM_251,
        )
        st86 = _stage_map(p_86k)
        assert p_86k.peak_bytes <= 53.5 * GB
        assert p_86k.min_square_p is not None and p_86k.min_square_p <= 16
        assert st86["4. Pole fit W(q,omega)"].peak_bytes <= 22.5 * GB
        assert st86["5. Self-energy Sigma"].peak_bytes <= 48.0 * GB
        assert "sub-tiles" in st86["5. Self-energy Sigma"].bottleneck
        assert p_86k.host_peak_bytes <= p_86k.host_budget_bytes

    # (5) WBSE (screening_diagrams="w_bse") & bispinor stay GPU-resident!
    p_wbse = build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=86910, nspinor=1,
        mesh_shape=(4, 4), budget_bytes=BUDGET_A100, limit_bytes=75.0 * GB, total_bytes=85.0 * GB,
        linalg="distributed", backend="CUDA", ngkmax=150000, ng_zeta=150000,
        fft_grid=(96, 96, 72), kgrid=(3, 3, 1), trs_allowed=True, sys_dim=2,
        compute_mode="tangential", screening_diagrams="w_bse", n_pole=8,
        persist_w0=True, write_zeta_file=True, restart=False,
        ranks_per_node=4, host_node_total_bytes=RAM_251,
    )
    st_wbse = _stage_map(p_wbse)
    assert st_wbse["1. Resident psi & V(q)"].peak_bytes > 40.0 * GB
    assert st_wbse["3. Screening chi0 & W"].peak_bytes > 150.0 * GB
    assert "host-staged" not in st_wbse["1. Resident psi & V(q)"].bottleneck

    p_bisp = build_gw_memory_plan(
        nk=9, n_parent=5, nq_irr=5, nb_sigma=1216, nb_chi=20032, n_mu=86910, nspinor=2,
        mesh_shape=(4, 4), budget_bytes=BUDGET_A100, limit_bytes=75.0 * GB, total_bytes=85.0 * GB,
        linalg="distributed", backend="CUDA", ngkmax=150000, ng_zeta=150000,
        fft_grid=(96, 96, 72), kgrid=(3, 3, 1), trs_allowed=True, sys_dim=2,
        compute_mode="tangential", bispinor=True, n_pole=8,
        persist_w0=True, write_zeta_file=True, restart=False,
        ranks_per_node=4, host_node_total_bytes=RAM_251,
    )
    assert _stage_map(p_bisp)["3. Screening chi0 & W"].peak_bytes > 200.0 * GB

    # (6) stage_inventory.stage_prices parity & memory_plan_lines <= 92 cols
    d86 = inv.Deck(
        nk=9, n_parent=5, nq=5, ns=1, nb=20032, nb_qp=1216, ng=150000, ng_zeta=150000,
        fft=(96, 96, 72), nmu=86910, kgrid=(3, 3, 1), trs=True, sys_dim=2,
        n_pole=8, compute_mode="tangential",
    )
    prices86 = inv.stage_prices(d86, 16, budget=BUDGET_A100, platform="CUDA", linalg="distributed")
    tan_sig_p = dict(prices86["Sigma tau sweep (tangential)"])["only"]
    assert tan_sig_p.bytes() <= 48.0 * GB
    assert "sub-tile" in tan_sig_p.xla.source

    for plan in (p_4x4_res, p_4x4_tight, p_60k, p_86k, p_wbse):
        for verbose in (False, True):
            for line in memory_plan_lines(plan, verbose=verbose):
                assert len(line) <= 92, f"line exceeds 92 cols ({len(line)}): {line!r}"
