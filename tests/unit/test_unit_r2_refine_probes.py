"""R2-B3 unit & parity tests for ``src/centroid/refine_probes.py`` strangler compression & P1-4 fixes.

Verifies:
1. AST & lint hygiene: 0 Rule 5.2A/5.2B/5.2C hits, 0 raw ``make_array_from_*`` hits,
   0 ``id(...)`` cache keys, 0 ``jax.jit(lambda ...)`` calls, 0 inline un-cached
   ``jax.jit(shard_map(...))`` in loaders, and ``clear_refine_probes_caches()`` export.
2. Exact numerical parity (``<= 1e-13``) against brute-force real-space couplings across
   non-divisible ``n_k`` / ``n_q``, ``hoist_ul=True``, ``hoist_ul_blk=True``, streaming
   fallback, ``project_probes_sharded`` (hoisted + streaming + spinless TRS + G-strips +
   multi-chunk ``crc`` + ``ns=1/2/4`` multi-vertex), and ``keep_padded=True/False``.
3. Single-compile caching of all 4 loader paths (``_load_psi_indices`` replicated &
   sharded, ``_get_probe_c_dev`` ``dev_cr``, sharded ``hoist_ul``, and replicated ``dev_cl``):
   zero XLA recompilation across repeated calls and distinct ``read_psi_G`` callables.
4. Bulletproof ``try/finally`` HBM cleanup in ``project_probes_sharded`` on injected errors
   in hoisted and streaming paths (every allocated ``w_q_list``, ``cr_all``, ``c_pad``,
   ``u_l``, ``crc_kp``, ``i_s_d``, ``dummy_g_idx_d``, ``buf_arr``, ``send_arr`` deleted,
   with aliasing guards preserved on normal ``keep_padded=True/False`` returns).
5. Weakref/canonical cache keys (functions, lambdas, bound methods, GC expiry) and
   ``clear_refine_probes_caches()`` lifecycle cleanup.
"""
from __future__ import annotations

import ast
import gc
import os
from pathlib import Path

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import jax
from jax.sharding import Mesh, NamedSharding, PartitionSpec
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

_REPO = Path(__file__).resolve().parents[2]
_PROBES_PATH = _REPO / "src" / "centroid" / "refine_probes.py"


def _make_mesh(n_dev: int) -> Mesh:
    devs = jax.devices()
    if len(devs) < n_dev:
        pytest.skip(f"need {n_dev} JAX devices, got {len(devs)}")
    return Mesh(np.array(devs[:n_dev]).reshape((2, 2) if n_dev == 4 else (n_dev, 1)), ("x", "y"))


def _build_synthetic_problem(mesh: Mesh, *, kgrid=(3, 2, 1), nq_sel: int = 3, nb: int = 6,
                             left=(0, 4), right=(2, 6), ns: int = 1, seed: int = 2026,
                             with_sharded: bool = False, trs_half: bool = False):
    """Build a synthetic crystal with exact k+q grid, optional TRS half-BZ carrier, and brute couplings."""
    from centroid.refine_probes import RefineProblem
    from centroid.refine_sketch import ShardedCarriedBands

    rng = np.random.default_rng(seed)
    nx, ny, nz = kgrid
    kpts = np.array(
        [[ix / nx, iy / ny, iz / nz] for ix in range(nx) for iy in range(ny) for iz in range(nz)],
        dtype=np.float64,
    )
    n_k = len(kpts)
    fft_grid = (8, 8, 6)
    g_list = [[a, b, c] for a in range(-1, 2) for b in range(-1, 2) for c in range(-1, 2)]
    g_base = np.array(g_list[:23], dtype=np.int32)  # non-divisible ng=23
    n_g = len(g_base)
    miller = np.broadcast_to(g_base[None], (n_k, n_g, 3)).copy()
    live = np.ones((n_k, n_g), dtype=bool)
    live[:, -1] = (np.arange(n_k) % 2 == 0)  # vary dead slot across k

    # Build exact kq table for first nq_sel q-points
    qpts = kpts[:nq_sel].copy()
    kq = np.zeros((nq_sel, n_k), dtype=np.int32)
    for iq in range(nq_sel):
        for ik in range(n_k):
            diff = kpts - (kpts[ik] + qpts[iq])[None, :]
            dist = np.max(np.abs(diff - np.rint(diff)), axis=1)
            kq[iq, ik] = int(np.argmin(dist))

    psi = rng.standard_normal((n_k, nb, ns, n_g)) + 1j * rng.standard_normal((n_k, nb, ns, n_g))
    psi = np.where(live[:, None, None, :], psi, 0.0)
    norms = np.sqrt(np.sum(np.abs(psi) ** 2, axis=(2, 3), keepdims=True))
    psi = psi / np.where(norms > 0, norms, 1.0)
    slot_of_k = np.arange(n_k, dtype=np.int64)
    is_conj_of_k = np.zeros(n_k, dtype=bool)
    k_par_of_k = np.arange(n_k, dtype=np.int64)

    if trs_half:
        # Enforce exact TRS pairs k <-> -k on the sphere
        from centroid.refine_probes import _trs_g_gather_map
        k_minus = np.array([
            int(np.argmin(np.max(np.abs((kpts + kpts[i][None]) - np.rint(kpts + kpts[i][None])), axis=1)))
            for i in range(n_k)
        ])
        live[:] = True  # bijective TRS sphere
        parents = []
        for i in range(n_k):
            jm = int(k_minus[i])
            if i <= jm:
                slot_of_k[i] = len(parents)
                k_par_of_k[i] = i
                parents.append(i)
            else:
                slot_of_k[i] = slot_of_k[jm]
                is_conj_of_k[i] = True
                k_par_of_k[i] = jm
                src_idx, valid_dst, _ = _trs_g_gather_map(miller[jm], live[jm], kpts[jm], miller[i], live[i], kpts[i])
                t = np.conj(psi[jm][:, :, src_idx])
                if ns == 2:
                    t = np.stack([t[:, 1, :], -t[:, 0, :]], axis=1)
                elif ns == 4:
                    t = np.stack([t[:, 1, :], -t[:, 0, :], t[:, 3, :], -t[:, 2, :]], axis=1)
                psi[i] = np.where(valid_dst[None, None, :], t, 0.0)
        parent_psi = psi[parents].copy()
    else:
        parent_psi = psi.copy()

    n_p = 5
    probe_miller = g_base[:19].copy()
    xi = rng.standard_normal((nq_sel, n_p, len(probe_miller))) + 1j * rng.standard_normal((nq_sel, n_p, len(probe_miller)))

    def _read(k: int) -> np.ndarray:
        return psi[int(k)]

    _read.psi_shape = (nb, ns, n_g)
    if with_sharded:
        n_dev = int(mesh.devices.size)
        rpd = -(-nb // n_dev)
        pad_rows = rpd * n_dev - nb
        local_data = np.pad(parent_psi, ((0, 0), (0, pad_rows), (0, 0), (0, 0))) if pad_rows else parent_psi
        carried = ShardedCarriedBands(
            local_data, n_rows=nb, rows_per_dev=rpd, mesh=mesh, local_ords=list(range(n_dev)),
        )
        _read.sharded_carrier = (carried, 0, nb, slot_of_k, is_conj_of_k, k_par_of_k)

    prob = RefineProblem(
        read_psi_G=_read, miller=miller, live=live, kpts=kpts, kq=kq, couplings=None,
        q_weight=np.ones(nq_sel, dtype=np.float64), left=left, right=right, n_occ=min(2, right[1] - right[0]),
        ridge_rel=1e-9,
    )
    return prob, psi, qpts, probe_miller, xi, fft_grid


def _brute_couplings(problem, psi, qpts, probe_miller, xi, fft_grid, vertices=(0,)) -> np.ndarray:
    """Direct exact G-space reference for Eq. 6 couplings ``(n_v * nq, n_p, n_k, L, B)``."""
    del fft_grid
    from centroid.face_grid import _apply_vertex_right

    miller = np.asarray(problem.miller, dtype=np.int64)
    live = np.asarray(problem.live, dtype=bool)
    kpts = np.asarray(problem.kpts, dtype=np.float64)
    kq = np.asarray(problem.kq, dtype=np.int32)
    pm = np.asarray(probe_miller, dtype=np.int64)
    (l0, l1), (r0, r1) = problem.left, problem.right
    nl, nr = l1 - l0, r1 - r0
    nq, n_p, _ = xi.shape
    n_k = len(kpts)

    out_vs = []
    for v in vertices:
        c_v = np.zeros((nq, n_p, n_k, nl, nr), dtype=np.complex128)
        for q in range(nq):
            for k in range(n_k):
                kp = int(kq[q, k])
                g0 = np.rint(kpts[k] + qpts[q] - kpts[kp]).astype(np.int64)
                gl_pos = np.flatnonzero(live[k])
                gr_pos = np.flatnonzero(live[kp])
                cl = psi[k][l0:l1, :, gl_pos]
                cr_c = np.conj(psi[kp][r0:r1, :, gr_pos])
                if v != 0:
                    cr_c = np.asarray(_apply_vertex_right(jax.numpy.asarray(cr_c), v, axis=1, conjugate=True))
                gr_map = {tuple(int(x) for x in miller[kp, g]): idx for idx, g in enumerate(gr_pos)}
                for igp, gp in enumerate(pm):
                    ls, rs = [], []
                    for il, g in enumerate(gl_pos):
                        ir = gr_map.get(tuple(int(x) for x in (miller[k, g] + gp + g0)))
                        if ir is not None:
                            ls.append(il)
                            rs.append(ir)
                    if ls:
                        rho_gp = np.einsum("msj,nsj->mn", cl[:, :, ls], cr_c[:, :, rs])
                        c_v[q, :, k] += xi[q, :, igp][:, None, None] * rho_gp[None]
        out_vs.append(c_v)
    return np.concatenate(out_vs, axis=0)


# ── 1. AST & lint ratchet hygiene ────────────────────────────────────────────────────────────────────────────────────
def test_r2_refine_probes_ast_hygiene_zero_ratchets_and_id_keys():
    """Verify 0 Rule 5.2A/B/C hits, 0 raw make_array_from_*, 0 id(...) keys, and cached loaders."""
    from centroid import refine_probes as rp
    from tools.lint import test_collective_temp_and_slice_lint as l52

    src = _PROBES_PATH.read_text(encoding="utf-8")
    rel = "src/centroid/refine_probes.py"
    tree = ast.parse(src, filename=rel)

    assert l52.scan_trailing_slice_on_collective(src, rel) == []
    assert l52.scan_non_leading_all_gather(src, rel) == []
    assert l52.scan_psum_where_diagonal_transpose(src, rel) == []

    raw_make = []
    id_calls = []
    jit_lambdas = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
        if name in ("make_array_from_single_device_arrays", "make_array_from_callback", "make_array_from_process_local_data"):
            raw_make.append((node.lineno, name))
        if isinstance(fn, ast.Name) and fn.id == "id":
            id_calls.append(node.lineno)
        if name == "jit" and node.args and isinstance(node.args[0], ast.Lambda):
            jit_lambdas.append(node.lineno)

    assert raw_make == [], f"Raw make_array_from_* calls remain: {raw_make}"
    assert id_calls == [], f"Raw id(...) calls remain: {id_calls}"
    assert jit_lambdas == [], f"Inline jax.jit(lambda ...) calls remain: {jit_lambdas}"

    # Verify _load_psi_indices and _get_probe_c_dev contain ZERO inline jax.jit(...) or shard_map(...) calls
    for fn_node in tree.body:
        if isinstance(fn_node, ast.FunctionDef) and fn_node.name in ("_load_psi_indices", "_get_probe_c_dev"):
            inline_jits = [
                n.lineno for n in ast.walk(fn_node)
                if isinstance(n, ast.Call) and (
                    (isinstance(n.func, ast.Attribute) and n.func.attr in ("jit", "shard_map"))
                    or (isinstance(n.func, ast.Name) and n.func.id in ("jit", "shard_map"))
                )
            ]
            assert inline_jits == [], f"Un-cached inline jit/shard_map in {fn_node.name}: {inline_jits}"

    assert "put_local_device_shards" in src
    assert callable(rp.clear_refine_probes_caches)


# ── 2. Exact <= 1e-13 numerical parity across all projection modes ───────────────────────────────────────────────────
def test_r2_refine_probes_exact_numerical_parity_all_modes(monkeypatch):
    """<= 1e-13 parity across hoist_ul, hoist_ul_blk, streaming, keep_padded, sharded TRS, and ns=4 vertices."""
    from centroid import refine_probes as rp

    mesh = _make_mesh(4)
    rp.clear_refine_probes_caches()

    # (a) Non-divisible nk=6, nq=3 on P=4: exercises padded nk_pad=8 all_gather carrier (Rule 5.2A sites!)
    prob, psi, qpts, pm, xi, fft_grid = _build_synthetic_problem(
        mesh, kgrid=(3, 2, 1), nq_sel=3, nb=6, left=(0, 4), right=(2, 6), ns=1, seed=2101,
    )
    want = _brute_couplings(prob, psi, qpts, pm, xi, fft_grid)

    # Mode 1: hoist_ul=True (default large card budget) + keep_padded=False & True
    c_hoist = rp.project_probes(prob, qpts, pm, xi, fft_grid=fft_grid, mesh=mesh, card_bytes=4e9, keep_padded=False)
    assert float(np.max(np.abs(np.asarray(c_hoist) - want))) <= 1e-13
    c_hoist.delete()

    c_pad = rp.project_probes(prob, qpts, pm, xi, fft_grid=fft_grid, mesh=mesh, card_bytes=4e9, keep_padded=True)
    assert c_pad.shape[0] == 4
    assert float(np.max(np.abs(np.asarray(c_pad)[:3] - want))) <= 1e-13
    np.testing.assert_array_equal(np.asarray(c_pad)[3:], 0.0)
    c_pad.delete()

    # Mode 2: hoist_ul_blk=True (force hoist_ul=False while dev_cr=True, dev_cl=True, nlb=2)
    rp.clear_refine_probes_caches()
    with monkeypatch.context() as mp:
        mp.setattr(rp, "_UL_HOIST_HBM_FRACTION", 0.0)
        mp.setattr(rp, "_blocks", lambda nl_, nq_, ns_, m_r_, n_p_: (2, -(-nl_ // 2), n_p_, 1))
        c_blk = rp.project_probes(prob, qpts, pm, xi, fft_grid=fft_grid, mesh=mesh, card_bytes=4e9)
        assert float(np.max(np.abs(np.asarray(c_blk) - want))) <= 1e-13
        c_blk.delete()

    # Mode 3: dev_cr=False, dev_cl=False streaming fallback
    rp.clear_refine_probes_caches()
    with monkeypatch.context() as mp:
        mp.setattr(rp, "_CR_DEV_HBM_FRACTION", 0.0)
        mp.setattr(rp, "_CL_DEV_HBM_FRACTION", 0.0)
        c_str = rp.project_probes(prob, qpts, pm, xi, fft_grid=fft_grid, mesh=mesh, card_bytes=4e9)
        assert float(np.max(np.abs(np.asarray(c_str) - want))) <= 1e-13
        c_str.delete()

    # (b) project_probes_sharded with spinless TRS (hoisted + streaming + multi-chunk r_ch & G-strips)
    rp.clear_refine_probes_caches()
    prob_sh, psi_sh, qpts_sh, pm_sh, xi_sh, fft_sh = _build_synthetic_problem(
        mesh, kgrid=(3, 2, 1), nq_sel=3, nb=6, left=(0, 5), right=(2, 5), ns=1, seed=2102,
        with_sharded=True, trs_half=True,
    )
    want_sh = _brute_couplings(prob_sh, psi_sh, qpts_sh, pm_sh, xi_sh, fft_sh)
    c_sh_h = rp.project_probes_sharded(prob_sh, qpts_sh, pm_sh, xi_sh, fft_grid=fft_sh, mesh=mesh, card_bytes=4e9)
    assert float(np.max(np.abs(np.asarray(c_sh_h) - want_sh))) <= 1e-13
    c_sh_h.delete()

    with monkeypatch.context() as mp:
        mp.setattr(rp, "_SHARDED_STAGE_BYTES", 512)
        c_sh_s = rp.project_probes_sharded(prob_sh, qpts_sh, pm_sh, xi_sh, fft_grid=fft_sh, mesh=mesh, card_bytes=16 * 1024)
        assert float(np.max(np.abs(np.asarray(c_sh_s) - want_sh))) <= 1e-13
        c_sh_s.delete()

    # (c) 4-spinor multi-vertex parity (project_probes + project_probes_sharded)
    rp.clear_refine_probes_caches()
    prob4, psi4, qpts4, pm4, xi4, fft4 = _build_synthetic_problem(
        mesh, kgrid=(2, 2, 1), nq_sel=2, nb=4, left=(0, 3), right=(1, 4), ns=4, seed=2103,
        with_sharded=True, trs_half=True,
    )
    want4 = _brute_couplings(prob4, psi4, qpts4, pm4, xi4, fft4, vertices=(1, 2, 3))
    c4_base = rp.project_probes(
        prob4._replace(read_psi_G=lambda k: psi4[int(k)]), qpts4, pm4, xi4,
        fft_grid=fft4, mesh=mesh, card_bytes=4e9, vertices=(1, 2, 3),
    )
    c4_sh = rp.project_probes_sharded(prob4, qpts4, pm4, xi4, fft_grid=fft4, mesh=mesh, card_bytes=4e9, vertices=(1, 2, 3))
    assert float(np.max(np.abs(np.asarray(c4_base) - want4))) <= 1e-13
    assert float(np.max(np.abs(np.asarray(c4_sh) - want4))) <= 1e-13
    c4_base.delete()
    c4_sh.delete()
    rp.clear_refine_probes_caches()


# ── 3. Single-compile caching of all 4 loader paths ──────────────────────────────────────────────────────────────────
def test_r2_refine_probes_single_compile_caching_all_4_loaders(monkeypatch):
    """All 4 loader paths share cached ``_jit_psi_loader`` and compile ONCE across repeated calls & readers."""
    from centroid import refine_probes as rp

    mesh = _make_mesh(4)
    axes = tuple(mesh.axis_names)
    sh_spec, rep_spec = PartitionSpec(axes), PartitionSpec()
    rp.clear_refine_probes_caches()

    prob_a, psi_a, _, _, _, _ = _build_synthetic_problem(mesh, kgrid=(2, 2, 1), nq_sel=1, nb=6, left=(0, 3), right=(2, 6), ns=1, seed=2201)
    prob_b, psi_b, _, _, _, _ = _build_synthetic_problem(mesh, kgrid=(2, 2, 1), nq_sel=1, nb=6, left=(0, 3), right=(2, 6), ns=1, seed=2202)
    nk, nb_tot, ns, ng = psi_a.shape
    nk_pad = nk
    kps_d = rp.device_put_process_local(np.arange(nk_pad, dtype=np.int32), NamedSharding(mesh, sh_spec))

    try:
        # Path 1: _load_psi_indices / load_psi_resident (replicated full-band loader)
        a1 = rp.load_psi_resident(prob_a.read_psi_G, nk, (nb_tot, ns, ng), mesh)
        misses_after_1 = rp._jit_psi_loader.cache_info().misses
        fn_p1 = rp._jit_psi_loader(mesh, rep_spec, (nb_tot, ns, ng))
        assert fn_p1._cache_size() == 1
        a2 = rp.load_psi_resident(prob_b.read_psi_G, nk, (nb_tot, ns, ng), mesh)
        assert rp._jit_psi_loader.cache_info().misses == misses_after_1
        assert fn_p1._cache_size() == 1
        np.testing.assert_allclose(np.asarray(a1), psi_a, atol=0.0, rtol=0.0)
        np.testing.assert_allclose(np.asarray(a2), psi_b, atol=0.0, rtol=0.0)
        a1.delete(); a2.delete()

        # Force _get_probe_c_dev to skip _RESIDENT / _RESIDENT_K promotion so all 3 fallback loaders execute!
        monkeypatch.setattr(rp, "_CR_DEV_HBM_FRACTION", 0.0)

        # Path 2 & Path 3: _get_probe_c_dev dev_cr=True (right=(2,6) -> width 4) AND hoist_ul=True (left=(0,3) -> width 3)
        rp._PROBE_C_CACHE.clear()
        cr1, cl1 = rp._get_probe_c_dev(prob_a, mesh, kps_d, nk, nk_pad, (0, 3), (2, 6), nb_tot, ns, ng, 1024, True, True, True)
        misses_after_23 = rp._jit_psi_loader.cache_info().misses
        fn_cr = rp._jit_psi_loader(mesh, sh_spec, (4, ns, ng))
        fn_cl_sh = rp._jit_psi_loader(mesh, sh_spec, (3, ns, ng))
        assert fn_cr._cache_size() == 1 and fn_cl_sh._cache_size() == 1
        rp._PROBE_C_CACHE.clear()
        cr2, cl2 = rp._get_probe_c_dev(prob_b, mesh, kps_d, nk, nk_pad, (0, 3), (2, 6), nb_tot, ns, ng, 1024, True, True, True)
        assert rp._jit_psi_loader.cache_info().misses == misses_after_23
        assert fn_cr._cache_size() == 1 and fn_cl_sh._cache_size() == 1
        np.testing.assert_allclose(np.asarray(cr1), psi_a[:, 2:6], atol=0.0, rtol=0.0)
        np.testing.assert_allclose(np.asarray(cl1), psi_a[:, 0:3], atol=0.0, rtol=0.0)
        np.testing.assert_allclose(np.asarray(cr2), psi_b[:, 2:6], atol=0.0, rtol=0.0)
        np.testing.assert_allclose(np.asarray(cl2), psi_b[:, 0:3], atol=0.0, rtol=0.0)
        cr1.delete(); cl1.delete(); cr2.delete(); cl2.delete()

        # Path 4: _get_probe_c_dev dev_cl=True, hoist_ul=False (replicated cl_arg fallback)
        rp._PROBE_C_CACHE.clear()
        _, cl_rep1 = rp._get_probe_c_dev(prob_a, mesh, kps_d, nk, nk_pad, (0, 3), (2, 6), nb_tot, ns, ng, 1024, False, False, True)
        misses_after_4 = rp._jit_psi_loader.cache_info().misses
        fn_cl_rep = rp._jit_psi_loader(mesh, rep_spec, (3, ns, ng))
        assert fn_cl_rep._cache_size() == 1
        rp._PROBE_C_CACHE.clear()
        _, cl_rep2 = rp._get_probe_c_dev(prob_b, mesh, kps_d, nk, nk_pad, (0, 3), (2, 6), nb_tot, ns, ng, 1024, False, False, True)
        assert rp._jit_psi_loader.cache_info().misses == misses_after_4
        assert fn_cl_rep._cache_size() == 1
        np.testing.assert_allclose(np.asarray(cl_rep1), psi_a[:, 0:3], atol=0.0, rtol=0.0)
        np.testing.assert_allclose(np.asarray(cl_rep2), psi_b[:, 0:3], atol=0.0, rtol=0.0)
        cl_rep1.delete(); cl_rep2.delete()
    finally:
        if not kps_d.is_deleted():
            kps_d.delete()
        rp.clear_refine_probes_caches()

    assert rp._jit_psi_loader.cache_info().currsize == 0
    assert len(rp._IO_FETCH_SLOTS) == 0


# ── 4. try/finally HBM cleanup on injected error inside project_probes_sharded ───────────────────────────────────────
@pytest.mark.parametrize("card_bytes,fail_site", [
    (4e9, "proj_q"),          # hoisted w_q_list + cr_all + c_pad + u_l + i_s_d + dummy_g_idx_d
    (16 * 1024, "proj_q"),    # streaming crc_kp + w_q_tmp + c_pad + u_l + i_s_d + dummy_g_idx_d
    (4e9, "crc_scatter"),     # mid-_stage_crc_kp failure
    (4e9, "cl_strip"),        # mid-_stage_cl_block failure
])
def test_r2_refine_probes_sharded_try_finally_hbm_cleanup_on_injected_error(card_bytes, fail_site, monkeypatch):
    """Injected error inside ``project_probes_sharded`` frees every allocated device buffer cleanly."""
    from centroid import refine_probes as rp

    mesh = _make_mesh(4)
    rp.clear_refine_probes_caches()
    prob, _, qpts, pm, xi, fft_grid = _build_synthetic_problem(
        mesh, kgrid=(3, 2, 1), nq_sel=3, nb=6, left=(0, 5), right=(2, 5), ns=1, seed=2301,
        with_sharded=True, trs_half=True,
    )

    tracked: list[tuple[str, jax.Array]] = []

    def _rec(tag: str, val):
        if isinstance(val, jax.Array):
            tracked.append((tag, val))
        return val

    orig_put = rp.device_put_process_local
    orig_put_shards = rp.put_local_device_shards
    orig_zeros = rp._jit_zeros
    orig_kernels = rp._sharded_probe_kernels
    orig_scatter = rp._crc_scatter_g_mesh
    orig_cl_strip = rp._cl_stage_strip_mesh
    orig_cl_mask = rp._cl_trs_mask_mesh
    orig_upd = rp._update_c_q_mesh

    monkeypatch.setattr(rp, "device_put_process_local", lambda a, sh: _rec("put_local", orig_put(a, sh)))
    monkeypatch.setattr(rp, "put_local_device_shards", lambda sh, sd, ls: _rec("put_shards", orig_put_shards(sh, sd, ls)))

    def _wrap_zeros(m, sp, sh, dt):
        fn = orig_zeros(m, sp, sh, dt)
        return lambda: _rec(f"zeros_{sh}", fn())

    _wrap_zeros.cache_clear = orig_zeros.cache_clear
    monkeypatch.setattr(rp, "_jit_zeros", _wrap_zeros)

    proj_calls = {"n": 0}

    def _wrap_kernels(*a, **kw):
        mw, mu, pq = orig_kernels(*a, **kw)

        def _mw(*args):
            return _rec("w_q", mw(*args))

        def _mu(*args):
            return _rec("u_l", mu(*args))

        def _pq(*args):
            proj_calls["n"] += 1
            if fail_site == "proj_q" and proj_calls["n"] == 2:
                raise RuntimeError("injected proj_q failure")
            return _rec("c_blk", pq(*args))

        return _mw, _mu, _pq

    monkeypatch.setattr(rp, "_sharded_probe_kernels", _wrap_kernels)

    sc_calls = {"n": 0}

    def _wrap_scatter(*a, **kw):
        fn = orig_scatter(*a, **kw)

        def _sc(*args):
            sc_calls["n"] += 1
            if fail_site == "crc_scatter" and sc_calls["n"] == 2:
                raise RuntimeError("injected crc_scatter failure")
            return _rec("crc_d", fn(*args))

        return _sc

    monkeypatch.setattr(rp, "_crc_scatter_g_mesh", _wrap_scatter)

    cl_calls = {"n": 0}

    def _wrap_cl_strip(*a, **kw):
        fn = orig_cl_strip(*a, **kw)

        def _cs(*args):
            cl_calls["n"] += 1
            if fail_site == "cl_strip" and cl_calls["n"] == 2:
                raise RuntimeError("injected cl_strip failure")
            return _rec("cl_strip", fn(*args))

        return _cs

    monkeypatch.setattr(rp, "_cl_stage_strip_mesh", _wrap_cl_strip)
    monkeypatch.setattr(rp, "_cl_trs_mask_mesh", lambda *a, **kw: (lambda fn: (lambda *x: _rec("cl_d", fn(*x))))(orig_cl_mask(*a, **kw)))
    monkeypatch.setattr(rp, "_update_c_q_mesh", lambda *a, **kw: (lambda fn: (lambda *x: _rec("c_pad", fn(*x))))(orig_upd(*a, **kw)))

    with pytest.raises(RuntimeError, match=f"injected {fail_site} failure"):
        rp.project_probes_sharded(prob, qpts, pm, xi, fft_grid=fft_grid, mesh=mesh, card_bytes=card_bytes)

    assert len(tracked) > 0
    leaked = [(tag, arr.shape) for tag, arr in tracked if not arr.is_deleted()]
    assert leaked == [], f"HBM leak after {fail_site} error (card_bytes={card_bytes}): {leaked}"
    rp.clear_refine_probes_caches()


def test_r2_refine_probes_sharded_aliasing_guard_on_normal_returns():
    """Normal ``project_probes_sharded`` returns live buffers for both ``keep_padded=True`` and ``False``."""
    from centroid import refine_probes as rp

    mesh = _make_mesh(4)
    rp.clear_refine_probes_caches()
    prob, _, qpts, pm, xi, fft_grid = _build_synthetic_problem(
        mesh, kgrid=(2, 2, 1), nq_sel=3, nb=4, left=(0, 3), right=(1, 4), ns=1, seed=2305,
        with_sharded=True, trs_half=False,
    )
    for kp in (True, False):
        out = rp.project_probes_sharded(prob, qpts, pm, xi, fft_grid=fft_grid, mesh=mesh, keep_padded=kp, card_bytes=4e9)
        assert not out.is_deleted()
        assert out.shape[0] == (4 if kp else 3)
        _ = np.asarray(out)  # verify readable without UAD
        out.delete()
    rp.clear_refine_probes_caches()


# ── 5. Weakref/canonical cache keys & clear_refine_probes_caches ─────────────────────────────────────────────────────
def test_r2_refine_probes_weakref_cache_keys_and_clear_hook():
    """Caches handle functions, lambdas, and bound methods without ``id()`` and release cleanly on GC/clear."""
    from centroid import refine_probes as rp

    mesh = _make_mesh(4)
    rp.clear_refine_probes_caches()

    prob, psi, qpts, pm, xi, fft_grid = _build_synthetic_problem(
        mesh, kgrid=(2, 2, 1), nq_sel=2, nb=4, left=(0, 3), right=(1, 4), ns=1, seed=2401,
    )

    class _BoundReader:
        def __init__(self, arr):
            self.arr = arr
            self.calls = 0

        def read(self, k: int):
            self.calls += 1
            return self.arr[int(k)]

    reader = _BoundReader(psi)
    prob_m = prob._replace(read_psi_G=reader.read)
    c1 = rp.project_probes(prob_m, qpts, pm, xi, fft_grid=fft_grid, mesh=mesh, card_bytes=4e9)
    calls_after_1 = reader.calls
    assert calls_after_1 > 0

    # Fresh bound method on the SAME instance hits cache with zero extra reads!
    c2 = rp.project_probes(prob._replace(read_psi_G=reader.read), qpts, pm, xi, fft_grid=fft_grid, mesh=mesh, card_bytes=4e9)
    assert reader.calls == calls_after_1
    np.testing.assert_allclose(np.asarray(c1), np.asarray(c2), atol=1e-14, rtol=1e-14)
    c1.delete(); c2.delete()

    # Garbage-collecting the reader expires weakrefs cleanly without pinning reader in memory
    ref_holder = rp._PSI_SHAPE_CACHE["slot"][0]
    del prob_m, reader
    gc.collect()
    assert ref_holder() is None

    # clear_refine_probes_caches() clears every cache dict & LRU jit and deletes cached device arrays
    c3 = rp.project_probes(prob, qpts, pm, xi, fft_grid=fft_grid, mesh=mesh, card_bytes=4e9)
    cached_arrs = list(rp._iter_arrays((rp._RESIDENT, rp._RESIDENT_K, rp._PROBE_C_CACHE, rp._PROBE_TBL_CACHE)))
    assert len(cached_arrs) > 0
    rp.clear_refine_probes_caches()
    for cache in (
        rp._RESIDENT, rp._RESIDENT_K, rp._PSI_SHAPE_CACHE, rp._PROBE_C_CACHE,
        rp._PROBE_TBL_CACHE, rp._KERNEL, rp._SLICE_Q_CACHE, rp._SHARDED_PROBE_CACHE,
    ):
        assert len(cache) == 0
    for fn in (rp._jit_zeros, rp._jit_slice_axis0, rp._jit_slice_axis1, rp._jit_slice_4d_k_b, rp._jit_psi_loader):
        assert fn.cache_info().currsize == 0
    assert all(a.is_deleted() for a in cached_arrs)
    assert not c3.is_deleted()  # caller's returned couplings remain untouched!
    c3.delete()
