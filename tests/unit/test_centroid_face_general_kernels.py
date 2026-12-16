"""General multi-GPU FACE kernel parity & scaling tests (arbitrary ns, nk, nq, nb, P).

Verifies exact FP64 parity (< 1e-11) for all 4 general L2 FACE kernel modules plus
real-TRIM Cholesky in ``_q_program`` and chunked multi-process D2H in ``_on_this_process``:
1. ``face_gram.gram_owner`` vs ``_gram_program``:
   - scalar ``ns=1`` and spinor ``ns=2`` (with exact Kramers TRS)
   - small ``nq`` (unrolled with barriers, ``nb=128`` and ``nb=192``) and large ``nq`` (``lax.scan`` over q)
   - ``P=1`` (1x1), ``P=4`` (2x2, ``triangular=True``), and ``P=9`` (3x3, ``local_upper=True``)
   - multi-tile ``ni > 1`` and bucketed compile-key stability under ``room`` perturbations
2. ``face_split.try_split`` vs ``_q_program`` (``j_v``, ``j_x``, ``gx`` < 1e-11):
   - Schedule A (remainder-1 real TRIM): ``n_q=5`` on ``P=4`` (``nb=128`` and spinor ``ns=2``),
     ``n_q=9`` on ``P=4``, and ``n_q=10`` on ``P=9`` (``n_probes < P``)
   - Schedule B (``P > n_q`` probe-parallel): ``n_q=5, n_probes=4`` on ``P=9`` (all 9 ranks active; ``ns=1`` & ``ns=2``)
   - Imaginary leakage fallback (``face[0]`` non-real)
3. ``face_projection.project_pair`` vs ``project_probes`` (< 1e-11):
   - scalar ``ns=1`` and spinor ``ns=2`` with exact Kramers TRS
   - ``nk=9, nq=5`` (``P=4``), arbitrary ``nk=7, nq=4`` (``P=4``), and ``P=9`` (``n_probes % P != 0``)
4. ``face_grid.sample`` / ``pull`` vs ``_orbitals_eval`` / ``_orbitals_pull`` (< 1e-11) for ``ns=1`` and ``ns=2``
5. Ordinary ``_q_program(..., real_trim=True)`` real-TRIM ``dpotrf`` parity on a 3D multi-TRIM grid
6. Chunked ``_on_this_process`` parity and ``--require-probe-rms`` empty-validation-window refusal.
"""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest


def _mesh(shape: tuple[int, int]):
    import jax
    from jax.sharding import Mesh

    devs = jax.devices("cpu")
    need = int(shape[0]) * int(shape[1])
    if len(devs) < need:
        pytest.skip(f"needs {need} virtual CPU devices (have {len(devs)})")
    return Mesh(np.array(devs[:need]).reshape(shape), ("x", "y"))


def _kgrid_and_q(kgrid: tuple[int, int, int], *, trs_reduce_q: bool = True, max_q: int | None = None):
    """Build exact fractional k-grid, full ``kq``, and TRS-reduced q selection with q=0 first."""
    gx, gy, gz = map(int, kgrid)
    pts = []
    for ix in range(gx):
        for iy in range(gy):
            for iz in range(gz):
                pts.append((ix / gx, iy / gy, iz / gz))
    kpts = np.asarray(pts, dtype=np.float64)
    nk = len(kpts)

    def _find(vec):
        diff = kpts - vec[None, :]
        diff -= np.rint(diff)
        idx = int(np.argmin(np.max(np.abs(diff), axis=1)))
        assert float(np.max(np.abs(diff[idx]))) < 1e-12
        return idx

    k_minus = np.array([_find(-kpts[i]) for i in range(nk)], dtype=np.int32)
    kq_all = np.empty((nk, nk), dtype=np.int32)
    for iq in range(nk):
        for ik in range(nk):
            kq_all[iq, ik] = _find(kpts[ik] + kpts[iq])

    if trs_reduce_q:
        qs, weights = [], []
        seen = set()
        for iq in range(nk):
            if iq in seen:
                continue
            jm = int(k_minus[iq])
            seen.add(iq)
            seen.add(jm)
            qs.append(iq)
            weights.append(1.0 if jm == iq else 2.0)
        qs = np.asarray(qs, dtype=np.int32)
        weights = np.asarray(weights, dtype=np.float64)
    else:
        qs = np.arange(nk, dtype=np.int32)
        weights = np.ones(nk, dtype=np.float64)

    if max_q is not None:
        qs = qs[:int(max_q)]
        weights = weights[:int(max_q)]
    return kpts, k_minus, kpts[qs], kq_all[qs], weights


def _synthetic_trs_system(
    kgrid: tuple[int, int, int],
    *,
    nb: int,
    left: tuple[int, int],
    right: tuple[int, int],
    n_occ: int,
    ns: int = 1,
    n_probes: int = 4,
    g_radius: float = 1.6,
    fft_grid: tuple[int, int, int] = (8, 8, 8),
    trs_k: bool = True,
    trs_reduce_q: bool = True,
    max_q: int | None = None,
    seed: int = 0,
):
    """Build a physically exact TRS-closed synthetic periodic system for scalar or spinor tests."""
    from centroid.face_projection import _trs_g_gather_map
    from centroid.refine_probes import RefineProblem

    rng = np.random.default_rng(seed)
    kpts, k_minus, qpts, kq, q_weight = _kgrid_and_q(kgrid, trs_reduce_q=trs_reduce_q, max_q=max_q)
    nk = len(kpts)

    # Physical kinetic-energy spheres |G + k|^2 <= g_radius^2 guarantee exact -k G-bijections
    # under G_dst = -G_src - round(k_src + k_dst) because G_dst + k_dst = -(G_src + k_src).
    lim = int(np.ceil(g_radius)) + 2
    grid_1d = np.arange(-lim, lim + 1, dtype=np.int32)
    gg = np.stack(np.meshgrid(grid_1d, grid_1d, grid_1d, indexing="ij"), axis=-1).reshape(-1, 3)
    per_k = []
    for ik in range(nk):
        norm2 = np.sum((gg + kpts[ik][None, :]) ** 2, axis=1)
        per_k.append(gg[norm2 <= g_radius * g_radius + 1e-12])
    ng_max = max(len(g) for g in per_k) + 1  # +1 dead tail slot exercises live masking
    miller = np.zeros((nk, ng_max, 3), dtype=np.int32)
    live = np.zeros((nk, ng_max), dtype=bool)
    for ik, g in enumerate(per_k):
        miller[ik, :len(g)] = g
        live[ik, :len(g)] = True

    parents_list = []
    pos = np.zeros(nk, dtype=np.int32)
    flip = np.zeros(nk, dtype=bool)
    parent_of = {}
    for ik in range(nk):
        jm = int(k_minus[ik])
        if jm < ik and trs_k:
            pos[ik] = parent_of[jm]
            flip[ik] = True
        else:
            slot = len(parents_list)
            parents_list.append(ik)
            parent_of[ik] = slot
            pos[ik] = slot
            flip[ik] = False

    def _apply_t_to_k(psi_src, src_k, dst_k):
        idx, valid, ok = _trs_g_gather_map(
            miller[src_k], live[src_k], kpts[src_k], miller[dst_k], live[dst_k], kpts[dst_k]
        )
        assert ok, f"TRS G-bijection failed for k={src_k} -> {dst_k}"
        g = np.take(psi_src, idx, axis=2)
        c = np.conj(g)
        if ns == 2:
            c = np.stack((c[:, 1, :], -c[:, 0, :]), axis=1)
        return np.where(valid[None, None, :], c, 0.0)

    # Construct TRS-exact wavefunctions (and Kramers-paired / real TRIM k-points so TRIM q Grams are real).
    psi = np.zeros((nk, nb, ns, ng_max), dtype=np.complex128)
    for ik in range(nk):
        jm = int(k_minus[ik])
        if jm < ik:
            psi[ik] = _apply_t_to_k(psi[jm], jm, ik)
            continue
        raw = rng.standard_normal((nb, ns, ng_max)) + 1j * rng.standard_normal((nb, ns, ng_max))
        raw = np.where(live[ik][None, None, :], raw, 0.0)
        if jm == ik:
            if ns == 1:
                raw = 0.5 * (raw + _apply_t_to_k(raw, ik, ik))
            else:
                assert nb % 2 == 0 and left[0] % 2 == 0 and left[1] % 2 == 0
                assert right[0] % 2 == 0 and right[1] % 2 == 0 and n_occ % 2 == 0
                t_raw = _apply_t_to_k(raw, ik, ik)
                for b in range(0, nb, 2):
                    raw[b + 1] = t_raw[b]
        norms = np.linalg.norm(raw.reshape(nb, -1), axis=1).clip(min=1e-12)
        psi[ik] = raw / norms[:, None, None]

    def read_psi_G(k_idx: int) -> np.ndarray:
        return psi[int(k_idx)].copy()

    read_psi_G.psi_shape = (nb, ns, ng_max)
    if trs_k:
        read_psi_G.trs_k_indices = tuple(parents_list)
        read_psi_G.trs_k_parent_pos = pos.copy()
        read_psi_G.trs_k_is_conj = flip.copy()

    nl, nr = left[1] - left[0], right[1] - right[0]
    couplings = (
        rng.standard_normal((len(qpts), n_probes, nk, nl, nr))
        + 1j * rng.standard_normal((len(qpts), n_probes, nk, nl, nr))
    ) / np.sqrt(nl * nr)

    problem = RefineProblem(
        read_psi_G=read_psi_G,
        miller=miller,
        live=live,
        kpts=kpts,
        kq=kq,
        couplings=couplings,
        q_weight=q_weight,
        left=left,
        right=right,
        n_occ=n_occ,
        ridge_rel=1e-6,
    )
    probe_miller = gg[np.sum(gg ** 2, axis=1) <= 2]
    return SimpleNamespace(
        problem=problem,
        psi=psi,
        kpts=kpts,
        k_minus=k_minus,
        qpts=qpts,
        kq=kq,
        q_weight=q_weight,
        probe_miller=probe_miller,
        fft_grid=fft_grid,
        parents=tuple(parents_list),
        pos=pos,
        flip=flip,
    )


def _eval_setup(sys_obj, rows, lattice, mesh, *, orbitals="direct", card: float = 8e9):
    """Build ``(src, t, u, x, x_stored, ridge_d)`` using exact ``refine_face`` setup helpers."""
    from centroid import refine_face as rf

    rf.release()
    n_log = int(len(rows))
    t = rf._q_tables(sys_obj.problem, mesh, n_log, for_mesh=False)
    src = rf._orbital_source(sys_obj.problem, mesh, orbitals, card)
    rep = rf.NamedSharding(mesh, rf.P())
    u = rf.device_put_process_local(
        rows.astype(np.float64) / np.asarray(lattice, dtype=np.float64)[None, :], rep
    )
    x, x_stored = rf._orbitals_eval(
        src, u, n_log, int(t["n_pad"]), mesh, orbitals, 64 << 20, point_sharded=False
    )
    ridge_d = rf.device_put_process_local(np.asarray(float(sys_obj.problem.ridge_rel), dtype=np.float64), rep)
    return src, t, u, x, x_stored, ridge_d


# ── 1. face_gram.gram_owner parity (ns=1/2, small/large nq, P=1/4/9, tiling & bucketed compile keys) ─────────────

@pytest.mark.parametrize(
    "mesh_shape,kgrid,max_q,ns,nb,left,right,n_pts,force_tile",
    [
        # Small nq, P=1, scalar
        ((1, 1), (3, 3, 1), None, 1, 12, (0, 8), (0, 12), 10, False),
        # Small nq (nq=5, nk=9), P=4 (triangular=True), scalar, non-192 nb=128 (K=32 regime!)
        ((2, 2), (3, 3, 1), None, 1, 128, (0, 32), (0, 128), 16, False),
        # Small nq (nq=5, nk=9), P=4 (triangular=True), scalar, nb=192, multi-tile ni > 1
        ((2, 2), (3, 3, 1), None, 1, 192, (0, 48), (0, 192), 20, True),
        # Small nq (nq=5, nk=9), P=4 (triangular=True), SPINOR ns=2 with Kramers TRS & ni > 1!
        ((2, 2), (3, 3, 1), None, 2, 16, (0, 8), (0, 16), 20, True),
        # Large nq (nq=12, nk=16 -> lax.scan over q!), P=4, scalar
        ((2, 2), (4, 4, 1), 12, 1, 12, (0, 6), (0, 12), 14, False),
        # Large nq (nq=12, nk=16 -> lax.scan over q!), P=4, SPINOR ns=2
        ((2, 2), (4, 4, 1), 12, 2, 12, (0, 6), (0, 12), 14, False),
        # Multi-node topology P=9 (3x3 -> triangular=False, local_upper=True!), scalar & spinor
        ((3, 3), (3, 3, 1), None, 1, 16, (0, 8), (0, 16), 24, True),
        ((3, 3), (3, 3, 1), None, 2, 16, (0, 8), (0, 16), 21, False),
    ],
)
def test_face_gram_owner_matches_reference_all_regimes(
    mesh_shape, kgrid, max_q, ns, nb, left, right, n_pts, force_tile
):
    """``face_gram.gram_owner`` matches ``_gram_program`` to < 1e-11 across ns, nq, nb, P, and tiling."""
    from centroid import face_gram, refine_face as rf

    mesh = _mesh(mesh_shape)
    sys_obj = _synthetic_trs_system(
        kgrid, nb=nb, left=left, right=right, n_occ=max(2, (left[1] // 2) * 2),
        ns=ns, g_radius=1.2, trs_k=True, trs_reduce_q=(max_q is None), max_q=max_q, seed=101,
    )
    rng = np.random.default_rng(7)
    rows = rng.integers(0, sys_obj.fft_grid[0], size=(n_pts, 3), dtype=np.int64)
    src, t, u, x, x_stored, ridge_d = _eval_setup(sys_obj, rows, sys_obj.fft_grid, mesh)

    n_q = int(t["n_q"])
    nk = int(x.shape[0])
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    li, lj = int(t["n_pad"]) // px, int(t["n_pad"]) // py
    npk = len(sys_obj.parents)
    scan_q = not (n_q <= 8 and nk * n_q <= 128)

    # Reference via exact _gram_program
    g_ref_arr = rf._gram_program(mesh, left, right, n_pts, stream=False)(
        x, t["kq"], t["idx_x"], t["idx_y"], ridge_d
    )
    g_ref = np.asarray(g_ref_arr)[:, :n_pts, :n_pts]

    if force_tile:
        # Pick room so _tile_plan chooses si < li (ni > 1), testing multi-tile scan + triangular/local_upper.
        ns2 = ns * ns
        proj_mult = (2 * npk + 3 * nk) * ns2 if scan_q else (2 * npk) * ns2
        a_coef = 16 * (proj_mult + 2 * n_q + 4)
        b_coef = 16 * (4 * npk * nb * ns)
        target_s = max(2, li // 2)
        cap_needed = a_coef * target_s * target_s + b_coef * target_s
        room = cap_needed / 0.12
        plan = face_gram._tile_plan(li, lj, npk, nk, n_q, nb, ns, room, scan_q=scan_q)
        assert plan is not None and plan[0] < li, f"Expected multi-tile plan, got {plan} for li={li}"
    else:
        room = 8e9

    face_gram._PROGRAMS.clear()
    g_got_arr = face_gram.gram_owner(
        mesh, left, right, n_pts, x, t, src, ridge_d, room=room, stream=False
    )
    g_got = np.asarray(g_got_arr)[:, :n_pts, :n_pts]

    rel = float(np.max(np.abs(g_got - g_ref))) / max(1.0, float(np.max(np.abs(g_ref))))
    assert rel < 1e-11, f"face_gram mismatch rel={rel:.3e} for mesh={mesh_shape}, ns={ns}, nq={n_q}, nb={nb}"

    # Verify expected small-nq vs large-nq scan path AND multi-node topology rule.
    expected_tag = "gram_owner_scan" if scan_q else "gram_owner"
    gram_keys = [k for k in face_gram._PROGRAMS if isinstance(k, tuple) and k[0] == expected_tag]
    assert gram_keys, f"Expected {expected_tag!r} program in _PROGRAMS"
    if px >= 3:
        assert all(k[-1] is False for k in gram_keys), f"px>=3 must set triangular=False: {gram_keys}"
    elif px == py == 2 and force_tile:
        assert all(k[-1] is True for k in gram_keys), f"2x2 multi-tile must set triangular=True: {gram_keys}"

    for a in (u, x, x_stored, ridge_d, g_ref_arr, g_got_arr):
        rf._safe_delete_arr(a)
    rf.release()


def test_face_gram_bucketed_compile_keys_stable_under_room_jitter():
    """Small allocator room fluctuations must NOT create duplicate entries in ``_PROGRAMS``."""
    from centroid import face_gram, face_grid, refine_face as rf

    mesh = _mesh((2, 2))
    sys_obj = _synthetic_trs_system((3, 3, 1), nb=16, left=(0, 8), right=(0, 16), n_occ=4, ns=1, g_radius=1.2, seed=3)
    rng = np.random.default_rng(4)
    n_pts = 16
    rows = rng.integers(0, 8, size=(n_pts, 3), dtype=np.int64)
    src, t, u, x, x_stored, ridge_d = _eval_setup(sys_obj, rows, sys_obj.fft_grid, mesh)

    face_grid._PROGRAMS.clear()
    for room in (4_000_000_000.0, 3_950_000_000.0, 3_880_000_000.0):
        g = face_gram.gram_owner(mesh, (0, 8), (0, 16), n_pts, x, t, src, ridge_d, room=room, stream=False)
        rf._safe_delete_arr(g)
    gram_keys = [k for k in face_grid._PROGRAMS if isinstance(k, tuple) and k[0] == "gram_owner"]
    assert len(gram_keys) == 1, f"Expected 1 bucketed compile key, got {len(gram_keys)}"

    rf.clear_refine_face_caches()
    assert len(face_grid._PROGRAMS) == 0
    for a in (u, x, x_stored, ridge_d):
        rf._safe_delete_arr(a)
    rf.release()


# ── 2. face_split.try_split parity (Schedule A & Schedule B + imag leakage fallback) ─────────────────────────────

@pytest.mark.parametrize(
    "mesh_shape,kgrid,max_q,ns,nb,left,right,n_occ,n_probes,n_pts,expected_schedule",
    [
        # Schedule A: n_q=5 on P=4, nb=128 (K=32, NOT 192!)
        ((2, 2), (3, 3, 1), None, 1, 128, (0, 32), (0, 128), 16, 4, 16, "A"),
        # Schedule A: n_q=9 on P=4 (q_per_rank=2)
        ((2, 2), (4, 4, 1), 9, 1, 12, (0, 6), (0, 12), 4, 4, 14, "A"),
        # Schedule A: SPINOR ns=2 with Kramers TRS on P=4
        ((2, 2), (3, 3, 1), None, 2, 16, (0, 8), (0, 16), 4, 4, 16, "A"),
        # Schedule A: n_q=10 on P=9 with n_probes=4 < P=9!
        ((3, 3), (4, 4, 1), None, 1, 12, (0, 6), (0, 12), 4, 4, 18, "A"),
        # Schedule B: P=9 > n_q=5 with n_probes=4 (all 9 ranks active!), scalar
        ((3, 3), (3, 3, 1), None, 1, 16, (0, 8), (0, 16), 4, 4, 18, "B"),
        # Schedule B: P=9 > n_q=5 with n_probes=4 (all 9 ranks active!), SPINOR ns=2
        ((3, 3), (3, 3, 1), None, 2, 16, (0, 8), (0, 16), 4, 4, 18, "B"),
    ],
)
def test_face_split_matches_q_program_schedules_a_and_b(
    mesh_shape, kgrid, max_q, ns, nb, left, right, n_occ, n_probes, n_pts, expected_schedule
):
    """``face_split.try_split`` matches ``_q_program`` to < 1e-11 for Schedules A and B across ns, nb, n_q, P."""
    from distrib_la import batch_layout
    from centroid import face_gram, face_split, refine_face as rf

    mesh = _mesh(mesh_shape)
    sys_obj = _synthetic_trs_system(
        kgrid, nb=nb, left=left, right=right, n_occ=n_occ, ns=ns, n_probes=n_probes,
        g_radius=1.2, trs_k=True, trs_reduce_q=True, max_q=max_q, seed=202,
    )
    rng = np.random.default_rng(19)
    rows = rng.integers(0, sys_obj.fft_grid[0], size=(n_pts, 3), dtype=np.int64)
    src, t, u, x, x_stored, ridge_d = _eval_setup(sys_obj, rows, sys_obj.fft_grid, mesh)

    n_q = int(t["n_q"])
    n_dev = int(mesh.devices.size)
    if expected_schedule == "A":
        assert n_q % n_dev == 1
    else:
        assert n_q < n_dev
        q_of_rank, p_lo, p_hi, _ = face_split._probe_parallel_plan(n_q, n_probes, n_dev, t["trim_h"])
        # For n_q=5, n_probes=4, P=9: all 9 devices participate with zero idle GPUs!
        assert int(np.count_nonzero(p_hi > p_lo)) == n_dev
        assert len(set(int(q) for q in q_of_rank)) == n_q

    g_face = face_gram.gram_owner(mesh, left, right, n_pts, x, t, src, ridge_d, room=8e9, stream=False)

    # Reference via _q_program (ordinary complex zpotrf)
    g_b = batch_layout(g_face, mesh)
    q_fn = rf._q_program(mesh, left, right, n_occ, n_pts, grad=True, real_trim=False)
    j_ref, gx_ref = q_fn(x, g_b, t["kq_b"], t["c_b"], t["wv_b"], t["wx_b"], t["real_b"], ridge_d)
    j_ref_np = np.asarray(j_ref.addressable_data(0), dtype=np.float64)
    gx_ref_np = np.asarray(gx_ref)

    # Test face_split.try_split
    got = face_split.try_split(
        sys_obj.problem, mesh, x, g_face, t, ridge_d, 8e9, n_pts, real_trim_q=True
    )
    assert got is not None, f"Expected Schedule {expected_schedule} to run"
    j_got, gx_got = got
    j_got_np = np.asarray(j_got.addressable_data(0), dtype=np.float64)
    gx_got_np = np.asarray(gx_got)

    np.testing.assert_allclose(j_got_np, j_ref_np, rtol=1e-11, atol=1e-12)
    gx_rel = float(np.max(np.abs(gx_got_np - gx_ref_np))) / max(1.0, float(np.max(np.abs(gx_ref_np))))
    assert gx_rel < 1e-11, f"Schedule {expected_schedule} gx mismatch rel={gx_rel:.3e}"

    for a in (u, x, x_stored, ridge_d, g_face, g_b, j_ref, gx_ref, j_got, gx_got):
        rf._safe_delete_arr(a)
    rf.release()


def test_face_split_fallback_on_non_real_trim_face():
    """Schedule A returns ``None`` when ``face[0]`` has imaginary leakage > 1e-13."""
    from centroid import face_gram, face_split, refine_face as rf

    mesh = _mesh((2, 2))
    sys_obj = _synthetic_trs_system((3, 3, 1), nb=12, left=(0, 6), right=(0, 12), n_occ=4, ns=1, g_radius=1.2, seed=77)
    rng = np.random.default_rng(78)
    n_pts = 12
    rows = rng.integers(0, 8, size=(n_pts, 3), dtype=np.int64)
    src, t, u, x, x_stored, ridge_d = _eval_setup(sys_obj, rows, sys_obj.fft_grid, mesh)
    g_face = face_gram.gram_owner(mesh, (0, 6), (0, 12), n_pts, x, t, src, ridge_d, room=8e9, stream=False)

    f_np = np.asarray(g_face).copy()
    skew = np.triu(np.ones((n_pts, n_pts)), 1)
    skew = skew - skew.T
    f_np[0, :n_pts, :n_pts] += 1e-6j * skew * float(np.max(np.abs(f_np[0, :n_pts, :n_pts].real)))
    face_bad = rf.device_put_process_local(f_np, g_face.sharding)

    out = face_split.try_split(
        sys_obj.problem, mesh, x, face_bad, t, ridge_d, 8e9, n_pts, real_trim_q=True
    )
    assert out is None, "Schedule A must cleanly return None on imaginary leakage > 1e-13"

    for a in (u, x, x_stored, ridge_d, g_face, face_bad):
        rf._safe_delete_arr(a)
    rf.release()


def test_face_split_schedule_b_handles_non_real_trim_face_exactly():
    """Schedule B falls back to complex solve on non-real TRIM ``face[0]`` and matches ``_q_program``."""
    from distrib_la import batch_layout
    from centroid import face_gram, face_split, refine_face as rf

    mesh = _mesh((3, 3))
    sys_obj = _synthetic_trs_system((3, 3, 1), nb=12, left=(0, 6), right=(0, 12), n_occ=4, ns=1, g_radius=1.2, seed=81)
    rng = np.random.default_rng(82)
    n_pts = 15
    rows = rng.integers(0, 8, size=(n_pts, 3), dtype=np.int64)
    src, t, u, x, x_stored, ridge_d = _eval_setup(sys_obj, rows, sys_obj.fft_grid, mesh)
    g_face = face_gram.gram_owner(mesh, (0, 6), (0, 12), n_pts, x, t, src, ridge_d, room=8e9, stream=False)

    f_np = np.asarray(g_face).copy()
    skew = np.triu(np.ones((n_pts, n_pts)), 1)
    skew = skew - skew.T
    f_np[0, :n_pts, :n_pts] += 1e-4j * skew * float(np.max(np.abs(f_np[0, :n_pts, :n_pts].real)))
    face_bad = rf.device_put_process_local(f_np, g_face.sharding)

    g_b = batch_layout(face_bad, mesh)
    q_fn = rf._q_program(mesh, (0, 6), (0, 12), 4, n_pts, grad=True, real_trim=False)
    j_ref, gx_ref = q_fn(x, g_b, t["kq_b"], t["c_b"], t["wv_b"], t["wx_b"], t["real_b"], ridge_d)

    got = face_split.try_split(
        sys_obj.problem, mesh, x, face_bad, t, ridge_d, 8e9, n_pts, real_trim_q=True
    )
    assert got is not None
    j_got, gx_got = got
    np.testing.assert_allclose(
        np.asarray(j_got.addressable_data(0)), np.asarray(j_ref.addressable_data(0)), rtol=1e-11, atol=1e-12
    )
    gx_rel = float(np.max(np.abs(np.asarray(gx_got) - np.asarray(gx_ref)))) / max(1.0, float(np.max(np.abs(np.asarray(gx_ref)))))
    assert gx_rel < 1e-11

    for a in (u, x, x_stored, ridge_d, g_face, face_bad, g_b, j_ref, gx_ref, j_got, gx_got):
        rf._safe_delete_arr(a)
    rf.release()


# ── 3. face_projection.project_pair parity (ns=1/2, nk=9/7, P=4/9, keep_padded=False/True) ───────────────────────

@pytest.mark.parametrize(
    "mesh_shape,kgrid,ns,nb,left,right,n_val,n_des,keep_padded",
    [
        # nk=9, nq=5, P=4, scalar
        ((2, 2), (3, 3, 1), 1, 12, (0, 6), (0, 12), 8, 4, False),
        # nk=9, nq=5, P=4, SPINOR ns=2 with exact Kramers TRS!
        ((2, 2), (3, 3, 1), 2, 12, (0, 6), (0, 12), 8, 4, False),
        # Arbitrary non-9 k-grid: nk=7, nq=4 on P=4, scalar & spinor
        ((2, 2), (7, 1, 1), 1, 10, (0, 6), (0, 10), 4, 4, False),
        ((2, 2), (7, 1, 1), 2, 10, (0, 6), (0, 10), 4, 4, False),
        # P=9 with n_probes % P != 0 (n_val=8, n_des=4 -> n_both=12), both keep_padded=False & True
        ((3, 3), (3, 3, 1), 1, 12, (0, 6), (0, 12), 8, 4, False),
        ((3, 3), (3, 3, 1), 1, 12, (0, 6), (0, 12), 8, 4, True),
        ((3, 3), (3, 3, 1), 2, 12, (0, 6), (0, 12), 4, 2, False),
    ],
)
def test_face_projection_matches_project_probes_all_regimes(
    mesh_shape, kgrid, ns, nb, left, right, n_val, n_des, keep_padded
):
    """``face_projection.project_pair`` matches ``project_probes`` to < 1e-11 for ns=1/2, nk=7/9, P=4/9."""
    from centroid import face_projection, refine_probes as rp

    mesh = _mesh(mesh_shape)
    sys_obj = _synthetic_trs_system(
        kgrid, nb=nb, left=left, right=right, n_occ=4, ns=ns,
        g_radius=1.2, fft_grid=(8, 8, 8), trs_k=True, trs_reduce_q=True, seed=303,
    )
    exact = sys_obj.problem._replace(left=(0, 4), right=(0, 4), n_occ=4, couplings=None)
    prob = sys_obj.problem._replace(couplings=None)
    rng = np.random.default_rng(304)
    nq = len(sys_obj.qpts)
    ngp = len(sys_obj.probe_miller)
    xi_val = rng.standard_normal((nq, n_val, ngp)) + 1j * rng.standard_normal((nq, n_val, ngp))
    xi_des = rng.standard_normal((nq, n_des, ngp)) + 1j * rng.standard_normal((nq, n_des, ngp))
    xi_both = np.concatenate([xi_val, xi_des], axis=1)

    rp.release_refine_caches()
    c_both_ref = rp.project_probes(
        prob, sys_obj.qpts, sys_obj.probe_miller, xi_both,
        fft_grid=sys_obj.fft_grid, mesh=mesh, keep_padded=keep_padded, card_bytes=8e9,
    )
    c_ex_ref = rp.project_probes(
        exact, sys_obj.qpts, sys_obj.probe_miller, xi_val,
        fft_grid=sys_obj.fft_grid, mesh=mesh, keep_padded=keep_padded, card_bytes=8e9,
    )

    pair = face_projection.project_pair(
        prob, exact, sys_obj.qpts, sys_obj.probe_miller, xi_both, xi_val,
        fft_grid=sys_obj.fft_grid, mesh=mesh, card_bytes=8e9, keep_padded=keep_padded,
        cache=rp._SHARDED_PROBE_CACHE,
    )
    assert pair is not None
    c_both_got, c_ex_got = pair

    assert c_both_got.shape == c_both_ref.shape
    assert c_ex_got.shape == c_ex_ref.shape

    both_rel = (float(np.max(np.abs(np.asarray(c_both_got)[:nq] - np.asarray(c_both_ref)[:nq])))
                / max(1.0, float(np.max(np.abs(np.asarray(c_both_ref)[:nq])))))
    ex_rel = (float(np.max(np.abs(np.asarray(c_ex_got)[:nq] - np.asarray(c_ex_ref)[:nq])))
              / max(1.0, float(np.max(np.abs(np.asarray(c_ex_ref)[:nq])))))
    assert both_rel < 1e-11, f"project_pair both mismatch rel={both_rel:.3e}"
    assert ex_rel < 1e-11, f"project_pair exact mismatch rel={ex_rel:.3e}"

    c_val_s, c_des_s = rp.split_probe_couplings(c_both_got, n_val, mesh, keep_padded=keep_padded)
    assert c_val_s.shape[1] == n_val and c_des_s.shape[1] == n_des
    np.testing.assert_allclose(np.asarray(c_val_s)[:nq], np.asarray(c_both_ref)[:nq, :n_val], rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(np.asarray(c_des_s)[:nq], np.asarray(c_both_ref)[:nq, n_val:], rtol=1e-11, atol=1e-12)

    assert any(isinstance(k, tuple) and k[0] == "face_band_projection" for k in rp._SHARDED_PROBE_CACHE)
    rp.release_refine_caches()
    assert len(rp._SHARDED_PROBE_CACHE) == 0


# ── 4. face_grid.sample / pull parity (ns=1 and ns=2, with TRS) ──────────────────────────────────────────────────

@pytest.mark.parametrize("ns,trs_k", [(1, False), (1, True), (2, False), (2, True)])
def test_face_grid_sample_and_pull_match_orbitals_eval_and_pull(ns, trs_k):
    """``face_grid.sample`` + ``pull`` match ``_orbitals_eval`` + ``_orbitals_pull`` to < 1e-11 for ns=1/2."""
    from centroid import face_grid, refine_face as rf

    mesh = _mesh((2, 2))
    sys_obj = _synthetic_trs_system(
        (3, 3, 1), nb=8, left=(0, 4), right=(0, 8), n_occ=4, ns=ns,
        g_radius=1.2, fft_grid=(8, 8, 8), trs_k=trs_k, seed=404,
    )
    rng = np.random.default_rng(405)
    n_pts = 14
    fine = (16, 16, 16)
    rows = rng.integers(0, fine[0], size=(n_pts, 3), dtype=np.int64)
    orbitals = (4, 1.5)

    src, t, u, x_ref, x_stored, ridge_d = _eval_setup(sys_obj, rows, fine, mesh, orbitals=orbitals, card=8e9)
    assert "u_grid" in src and "u_grid_spill" not in src

    # Single-pass face_grid.sample
    sampled = face_grid.sample(src, u, int(t["n_q"]), mesh, orbitals, 64 << 20, 8e9)
    assert sampled is not None
    x_got, dx_got = sampled

    x_rel = (float(np.max(np.abs(np.asarray(x_got) - np.asarray(x_ref))))
             / max(1.0, float(np.max(np.abs(np.asarray(x_ref))))))
    assert x_rel < 1e-11, f"face_grid.sample x mismatch rel={x_rel:.3e}"

    # Contraction pullback against _orbitals_pull
    gx_host = rng.standard_normal(x_got.shape) + 1j * rng.standard_normal(x_got.shape)
    gx_d = rf.device_put_process_local(gx_host, rf.NamedSharding(mesh, rf.P()))
    g_ref = rf._orbitals_pull(
        src, u, gx_d, x_stored, n_pts, mesh, orbitals, 64 << 20, point_sharded=False
    )
    g_got = face_grid.pull(src, gx_d, dx_got, mesh)
    np.testing.assert_allclose(g_got, g_ref, rtol=1e-11, atol=1e-12)

    # Tight room gate cleanly rejects caching dx without raising.
    assert face_grid.sample(src, u, int(t["n_q"]), mesh, orbitals, 64 << 20, 1.0) is None

    for a in (u, x_ref, x_stored, ridge_d, x_got, dx_got, gx_d):
        rf._safe_delete_arr(a)
    rf.release()


# ── 5. Ordinary _q_program real-TRIM dpotrf parity on a 3D multi-TRIM grid ───────────────────────────────────────

@pytest.mark.parametrize("grad,ns", [(True, 1), (False, 1), (True, 2)])
def test_q_program_real_trim_matches_complex_on_3d_multi_trim_grid(grad, ns):
    """``_q_program(..., real_trim=True)`` matches complex ``zpotrf`` to < 1e-11 on a 3D 2x2x2 multi-TRIM grid."""
    from distrib_la import batch_layout
    from centroid import face_gram, refine_face as rf

    mesh = _mesh((2, 2))
    # 2x2x2 grid has 8 q-points, ALL 8 are TRIM (0 or 0.5 along each axis)!
    sys_obj = _synthetic_trs_system(
        (2, 2, 2), nb=8, left=(0, 4), right=(0, 8), n_occ=4, ns=ns,
        g_radius=1.2, fft_grid=(8, 8, 8), trs_k=True, trs_reduce_q=False, seed=505,
    )
    rng = np.random.default_rng(506)
    n_pts = 12
    rows = rng.integers(0, 8, size=(n_pts, 3), dtype=np.int64)
    src, t, u, x, x_stored, ridge_d = _eval_setup(sys_obj, rows, sys_obj.fft_grid, mesh)
    assert int(t["n_q"]) == 8
    assert int(np.count_nonzero(t["trim_h"])) == 8

    g_face = face_gram.gram_owner(mesh, (0, 4), (0, 8), n_pts, x, t, src, ridge_d, room=8e9, stream=False)
    g_b = batch_layout(g_face, mesh)

    fn_cplx = rf._q_program(mesh, (0, 4), (0, 8), 4, n_pts, grad=grad, real_trim=False)
    fn_trim = rf._q_program(mesh, (0, 4), (0, 8), 4, n_pts, grad=grad, real_trim=True)

    out_cplx = fn_cplx(x, g_b, t["kq_b"], t["c_b"], t["wv_b"], t["wx_b"], t["real_b"], ridge_d)
    out_trim = fn_trim(x, g_b, t["kq_b"], t["c_b"], t["wv_b"], t["wx_b"], t["real_b"], t["trim_b"], ridge_d)

    j_c, aux_c = out_cplx
    j_t, aux_t = out_trim
    np.testing.assert_allclose(
        np.asarray(j_t.addressable_data(0)), np.asarray(j_c.addressable_data(0)), rtol=1e-11, atol=1e-12
    )
    aux_rel = (float(np.max(np.abs(np.asarray(aux_t) - np.asarray(aux_c))))
               / max(1.0, float(np.max(np.abs(np.asarray(aux_c))))))
    assert aux_rel < 1e-11, f"_q_program real_trim mismatch aux_rel={aux_rel:.3e} (grad={grad}, ns={ns})"

    for a in (u, x, x_stored, ridge_d, g_face, g_b, j_c, aux_c, j_t, aux_t):
        rf._safe_delete_arr(a)
    rf.release()


# ── 6. Chunked _on_this_process parity & --require-probe-rms refusal ─────────────────────────────────────────────

def test_on_this_process_strip_chunked_sharded_d2h(monkeypatch):
    """``_on_this_process`` handles strip-chunked D2H cleanly with cached gather and exact parity."""
    from centroid import refine_face as rf

    mesh = _mesh((2, 2))
    rng = np.random.default_rng(606)
    host = rng.standard_normal((8, 4, 6)) + 1j * rng.standard_normal((8, 4, 6))
    arr = rf.device_put_process_local(host, rf.NamedSharding(mesh, rf.P("x", "y")))

    monkeypatch.setattr(rf, "_HOST_STAGE_BYTES", 512)
    got = rf._on_this_process(arr, mesh)
    np.testing.assert_array_equal(got, host)

    arr_rep = rf._everywhere(mesh)(arr)
    np.testing.assert_array_equal(np.asarray(arr_rep), host)
    rf._safe_delete_arr(arr_rep)
    rf._safe_delete_arr(arr)
    rf.clear_refine_face_caches()


def test_require_probe_rms_refuses_empty_validation_window():
    """``--require-probe-rms`` refuses ``GATE refine_probe_rms`` when the validation window is empty."""
    from centroid import refine_stage

    mesh = _mesh((2, 2))
    args = SimpleNamespace(
        density_mode="scalar", seed=0, refine_iterations=5, refine_probes=4,
        refine_step="face", refine_face_route="auto", require_probe_rms=5.0,
    )
    fake_face = SimpleNamespace(n_judged=0, n_exact=0, use_trs=False)
    fake_ctx = SimpleNamespace(
        face=fake_face, Rinv=np.eye(3, dtype=np.int64)[None], tau=np.zeros((1, 3)),
        fine=(8, 8, 8), q_all=np.zeros((1, 3)), trs_allowed=False,
    )
    with pytest.raises(ValueError, match="GATE refine_probe_rms"):
        refine_stage._refine_selection_face(
            args, wfn=None, sym=None, rows=np.zeros((4, 3), dtype=np.int64),
            fft_grid=(8, 8, 8), ctx=fake_ctx, deck={}, mesh=mesh,
            log=SimpleNamespace(info=lambda *a, **k: None), accept_cap=False, t0=0.0,
        )
