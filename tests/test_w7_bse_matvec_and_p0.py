"""Wave 7 Lane 4 tests: BSE core matvec roofline, bse_densify output='R', P0 O(P) fixes & GW scaling.

Covers:
1. bse_stack_matvec: real float64 W_R auto-detection + explicit float64 W_R + inverted
   (nu_block, mu_block)-outer / trial-inner blocked W-term (all 3 routes, TDA both n_v<=n_c and
   n_c<n_v, pair, partner, trial-batch chunking) + transition-sharded D_head (zero all-gather HLO).
2. P0 O(P) replication fixes: exchange_path._hermitize / exchange_tiles (0 raw jax.device_put,
   ppermute HLO, 0 all-gather), qsgw_utils (_qsgw_build_kernel & _qsgw_on_shell_kernel ppermute
   HLO), and v_q_bispinor._cartesian_tt_rotate_kernel (ppermute HLO).
3. bse_densify: output='R' vs IFFT_ortho(output='k') exact parity (<= 1e-13) on arbitrary
   non-commensurate grids (3x3 -> 5x5, 5x5 -> 8x8, 2x2x2 -> 3x3x3) with and without Gamma head,
   _w_q0_from_w_r_fn, make_w_densifier LRU cache, and batched GPU _position_in_fine_states /
   _qp_window_mixing / _velocity_from_weighted.
4. Untouched GW scaling fixes: GPU batched _project_on_little_groups (sc_iteration),
   on-device sharded _downfold_zeta_kernels (downfold_run, 0 all-gather on T), and hoisted
   _weighted_stack in _head_wing_kernel_face (qsgw_head).
"""
from __future__ import annotations

import ast
import contextlib
import os
from pathlib import Path
from types import SimpleNamespace

import runtime
from runtime.source_closure import ensure_source_closure
ensure_source_closure()

_STACK = (runtime.initialize_communicator_stack()
          if int(os.environ.get("SLURM_NTASKS", "1")) > 1 else None)

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

jax.config.update("jax_enable_x64", True)

ROOT = Path(__file__).resolve().parents[1]


def _mesh_2x2() -> Mesh:
    if _STACK is not None:
        return _STACK.mesh
    if jax.device_count() < 4:
        pytest.skip("requires 4 devices for 2x2 mesh tests")
    return Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _put(mesh: Mesh, arr: np.ndarray, spec: P):
    from common.collectives import device_put_process_local
    a = np.asarray(arr)
    return device_put_process_local(np.ascontiguousarray(a) if a.ndim else a,
                                    NamedSharding(mesh, spec))


def _gather(arr) -> np.ndarray:
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _cgrand(rng, shape, scale=0.3):
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) * scale


def _rel(a, b) -> float:
    a, b = np.asarray(a), np.asarray(b)
    return float(np.max(np.abs(a - b)) / max(float(np.max(np.abs(b))), 1e-300))


@contextlib.contextmanager
def _patched(obj, **values):
    old = {k: getattr(obj, k) for k in values}
    for k, v in values.items():
        setattr(obj, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(obj, k, v)


# ===========================================================================
# 1. BSE Core Matvec Roofline: real W_R, inverted blocked loop, sharded D_head
# ===========================================================================

def _w_ref_A(X, pc, pv, W_R, kgrid):
    nk = int(np.prod(kgrid))
    T = np.einsum("kctM,kvsN,bcvk->bktMsN", pc, np.conj(pv), X)
    sh = T.shape
    TR = np.fft.ifftn(T.reshape((sh[0],) + tuple(kgrid) + sh[2:]), axes=(1, 2, 3), norm="ortho")
    W = np.moveaxis(W_R, (2, 3, 4), (0, 1, 2))
    U = np.fft.fftn(TR * W[None, :, :, :, None, :, None, :], axes=(1, 2, 3), norm="ortho")
    return np.einsum("kctM,kvsN,bktMsN->bcvk", np.conj(pc), pv, U.reshape(sh)) / np.sqrt(nk)


def _w_ref_B(Xb, pcX, pvX, pcY, pvY, W_R, kgrid):
    nk = int(np.prod(kgrid))
    T = np.einsum("kvtM,kcsN,bcvk->bktMsN", pvX, np.conj(pcY), Xb)
    sh = T.shape
    TR = np.fft.ifftn(T.reshape((sh[0],) + tuple(kgrid) + sh[2:]), axes=(1, 2, 3), norm="ortho")
    W = np.moveaxis(W_R, (2, 3, 4), (0, 1, 2))
    U = np.fft.fftn(TR * W[None, :, :, :, None, :, None, :], axes=(1, 2, 3), norm="ortho")
    return np.einsum("kctM,kvsN,bktMsN->bcvk", np.conj(pcX), pvY, U.reshape(sh)) / np.sqrt(nk)


@pytest.mark.parametrize("nc,nv,ns", [(6, 4, 2), (4, 6, 2), (4, 4, 1)])
@pytest.mark.parametrize("route", ["fused", "outer", "xla"])
@pytest.mark.parametrize("real_w", [True, False])
def test_bse_stack_matvec_real_wr_and_inverted_blocked_parity(nc, nv, ns, route, real_w):
    """Real float64 W_R auto-detection + inverted (nu, mu)-outer / trial-inner blocked W-term."""
    from bse import bse_stack_matvec as B
    from common.fft_helpers import make_local_kconv_klead_outer
    from ffi import fft as F
    from runtime import tiles

    mesh = _mesh_2x2()
    kgrid = (3, 2, 1)
    nk = int(np.prod(kgrid))
    n_mu = 24  # 12 per rank on 2x2: forces remainder blocks when block width is 8
    n_trials = 3
    rng = np.random.default_rng(7001 + nc * 17 + nv * 3 + ns * 5 + int(real_w))

    pc = _cgrand(rng, (nk, nc, ns, n_mu))
    pv = _cgrand(rng, (nk, nv, ns, n_mu))
    X = _cgrand(rng, (n_trials, nc, nv, nk))
    if real_w:
        W_real = rng.standard_normal((n_mu, n_mu) + kgrid) * 0.25
        # Tiny numerical imaginary noise (< 1e-12 relative) to test auto-detection.
        W_R_c = W_real + 1j * (1e-15 * rng.standard_normal(W_real.shape))
    else:
        W_R_c = _cgrand(rng, (n_mu, n_mu) + kgrid, scale=0.25)

    W_R_dev = _put(mesh, W_R_c, P("x", "y", None, None, None))
    W_eff = B.maybe_real_w_r(W_R_dev, mesh)
    if real_w:
        assert W_eff.dtype == jnp.float64
    else:
        assert W_eff.dtype == jnp.complex128

    ops_c = (
        _put(mesh, pc, P(None, None, None, "x")),
        _put(mesh, pc, P(None, None, None, "y")),
        _put(mesh, pv, P(None, None, None, "x")),
        _put(mesh, pv, P(None, None, None, "y")),
        _put(mesh, np.zeros((nk, nc)), P(None, None)),
        _put(mesh, np.zeros((nk, nv)), P(None, None)),
        W_R_dev,
        _put(mesh, np.zeros((n_mu, n_mu), np.complex128), P("x", "y")),
        _put(mesh, np.zeros((nk, nc, nv, n_mu), np.complex128), P(None, "x", "y", None)),
    )
    X_dev = _put(mesh, X, P(None, "x", "y", None))
    ref_tda = -_w_ref_A(X, pc, pv, W_R_c, kgrid)

    def _outer_stub(m, kg):
        conv = make_local_kconv_klead_outer(m, kg, norm="ortho")
        return lambda rank: conv

    forced = lambda *a, **k: "forced by test_w7"  # noqa: E731
    route_patch = {
        "fused": {"_make_outer_router": _outer_stub},
        "outer": {"_make_outer_router": _outer_stub, "klead_outer_decode_refusal": forced},
        "xla": {"klead_outer_refusal": forced},
    }[route]

    # Force multi-block (bm=8, bn=8 on 12x12 local tile -> 2x2 blocks) for every route.
    tile_patch = ({} if route == "fused"
                  else {"TILE_BYTES": 16 * nk * (ns * ns + 1) * 64})
    mod_patch = ({"_HANDLER_ELEMENTS": 800 if ns == 2 else 400} if route == "fused" else {})

    with F.xla_reference(), _patched(B, **route_patch, **mod_patch), _patched(tiles, **tile_patch):
        mv = B.build_bse_stack_matvec(mesh, *kgrid, kernel="bse")
        got = _gather(mv(X_dev, *ops_c))
        assert _rel(got, ref_tda) <= 1e-13

        # Also test explicit float64 W_R passed directly (and non-TDA pair).
        if real_w:
            W_R_f64 = _put(mesh, W_real, P("x", "y", None, None, None))
            ops_f = ops_c[:6] + (W_R_f64,) + ops_c[7:]
            got_f = _gather(mv(X_dev, *ops_f))
            assert _rel(got_f, -_w_ref_A(X, pc, pv, W_real, kgrid)) <= 1e-13

            s_np = np.array([1.0, -1.0, 1.0], dtype=np.complex128)
            pair = B.build_bse_stack_pair_matvec(mesh, *kgrid, kernel="bse")
            got_pair = _gather(pair(X_dev, _put(mesh, s_np, P()), *ops_f))
            ref_pair = -(_w_ref_A(X, pc, pv, W_real, kgrid)
                         + s_np[:, None, None, None] * _w_ref_B(X.conj(), pc, pv, pc, pv, W_real, kgrid))
            assert _rel(got_pair, ref_pair) <= 1e-13


def test_bse_stack_matvec_sharded_d_head_parity_and_hlo():
    """Transition-sharded D_head on P(None, 'x', 'y', None): exact parity + zero all-gather HLO."""
    from bse import bse_stack_matvec as B
    from bse.bse_preconditioner import exchange_spin_weight
    from ffi import fft as F

    mesh = _mesh_2x2()
    kgrid = (2, 2, 1)
    nk, nc, nv, ns, n_mu, b = 4, 4, 4, 2, 8, 3
    rng = np.random.default_rng(7020)

    pc = _cgrand(rng, (nk, nc, ns, n_mu))
    pv = _cgrand(rng, (nk, nv, ns, n_mu))
    X = _cgrand(rng, (b, nc, nv, nk))
    D_head = _cgrand(rng, (nk, nc, nv, 3), scale=0.1)
    Mh = rng.standard_normal((3, 3))
    M_head = Mh @ Mh.T + 0.3 * np.eye(3)

    ops = (
        _put(mesh, pc, P(None, None, None, "x")),
        _put(mesh, pc, P(None, None, None, "y")),
        _put(mesh, pv, P(None, None, None, "x")),
        _put(mesh, pv, P(None, None, None, "y")),
        _put(mesh, np.zeros((nk, nc)), P(None, None)),
        _put(mesh, np.zeros((nk, nv)), P(None, None)),
        _put(mesh, np.zeros((n_mu, n_mu) + kgrid, np.complex128), P("x", "y", None, None, None)),
        _put(mesh, np.zeros((n_mu, n_mu), np.complex128), P("x", "y")),
        _put(mesh, np.zeros((nk, nc, nv, n_mu), np.complex128), P(None, "x", "y", None)),
    )
    X_dev = _put(mesh, X, P(None, "x", "y", None))
    D_sh = _put(mesh, D_head, P(None, "x", "y", None))
    D_rep = _put(mesh, D_head, P())
    M_dev = _put(mesh, M_head, P())

    wx = exchange_spin_weight(ns, "singlet")
    Sh_tda = np.einsum("kcva,bcvk->ba", D_head.conj(), X) * (wx / np.sqrt(nk))
    ref_tda = np.einsum("kcva,ba->bcvk", D_head, Sh_tda @ M_head.T) / np.sqrt(nk)

    with F.xla_reference():
        rpa = B.build_bse_stack_matvec(mesh, *kgrid, kernel="rpa", head_tensor=True)
        got_sh = _gather(rpa(X_dev, *ops, D_sh, M_dev))
        got_rep = _gather(rpa(X_dev, *ops, D_rep, M_dev))
        assert _rel(got_sh, ref_tda) <= 1e-13
        assert _rel(got_rep, ref_tda) <= 1e-13

        hlo = rpa.lower(X_dev, *ops, D_sh, M_dev).compile().as_text()
        entry_line = [ln for ln in hlo.splitlines() if "ENTRY " in ln][0]
        # D_head local shard shape is (nk=4, nc/2=2, nv/2=2, 3), never replicated (4, 4, 4, 3).
        assert "[4,2,2,3]" in entry_line, entry_line
        assert "[4,4,4,3]" not in entry_line, entry_line
        # Head contraction issues all-reduce on (b=3, 3), never all-gather of D_head.
        assert "all-reduce(" in hlo and "c128[3,3]" in hlo, hlo

        # Coupling pair with transition-sharded D_head.
        s_np = np.array([1.0, -1.0, 1.0], dtype=np.complex128)
        pair = B.build_bse_stack_pair_matvec(mesh, *kgrid, kernel="rpa", head_tensor=True)
        got_pair = _gather(pair(X_dev, _put(mesh, s_np, P()), *ops, D_sh, M_dev))
        Sh_pair = (np.einsum("kcva,bcvk->ba", D_head.conj(), X)
                   + s_np[:, None] * np.einsum("kcva,bcvk->ba", D_head, X.conj())) * (wx / np.sqrt(nk))
        ref_pair = np.einsum("kcva,ba->bcvk", D_head, Sh_pair @ M_head.T) / np.sqrt(nk)
        assert _rel(got_pair, ref_pair) <= 1e-13


# ===========================================================================
# 2. P0 O(P) Replication Fixes: exchange_path, qsgw_utils, v_q_bispinor
# ===========================================================================

def test_exchange_path_ppermute_hermitize_zero_allgather_and_zero_device_put():
    """exchange_path._hermitize & exchange_tiles use ppermute (0 all-gather) and 0 raw jax.device_put."""
    from bse import exchange_path as EP

    # AST guard: zero raw jax.device_put calls in src/bse/exchange_path.py.
    tree = ast.parse((ROOT / "src/bse/exchange_path.py").read_text())
    raw_puts = [
        n.lineno for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "device_put"
    ]
    assert not raw_puts, f"Raw jax.device_put in exchange_path.py lines: {raw_puts}"

    mesh = _mesh_2x2()
    rng = np.random.default_rng(7031)
    n_mu = 8
    kgrid = (2, 2, 1)
    V_q0 = _cgrand(rng, (n_mu, n_mu))
    V_ongrid = _cgrand(rng, (n_mu, n_mu) + kgrid)
    V_q0_dev = _put(mesh, V_q0, P("x", "y"))
    V_on_dev = _put(mesh, V_ongrid, P("x", "y", None, None, None))

    got_h = _gather(EP._hermitize(V_q0_dev, mesh))
    ref_h = 0.5 * (V_q0 + V_q0.conj().T)
    assert _rel(got_h, ref_h) <= 1e-13

    hlo_h = EP._hermitize_xy_fn(mesh).lower(V_q0_dev).compile().as_text()
    assert "collective-permute" in hlo_h and "all-gather" not in hlo_h, hlo_h

    Qpath = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]])
    V_stack, M_stack, _, n_eval = EP.exchange_tiles(
        Qpath, route="ongrid", mesh_xy=mesh, V_q0=V_q0_dev, V_ongrid=V_on_dev,
        kgrid_vq=kgrid, n_rmu=n_mu, n_rmu_pad=n_mu, cert_idx=(1,),
    )
    assert M_stack is None and n_eval == 2
    got_stack = _gather(V_stack)
    ref_rows = [
        0.5 * (V_q0 + V_q0.conj().T),
        0.5 * (V_ongrid[:, :, 1, 0, 0] + V_ongrid[:, :, 1, 0, 0].conj().T),
        0.5 * (V_ongrid[:, :, 0, 1, 0] + V_ongrid[:, :, 0, 1, 0].conj().T),
        0.5 * (V_ongrid[:, :, 1, 0, 0] + V_ongrid[:, :, 1, 0, 0].conj().T),
    ]
    assert _rel(got_stack, np.stack(ref_rows, axis=0)) <= 1e-13


def test_qsgw_utils_and_vq_bispinor_zero_allgather_hermitize():
    """qsgw_utils and v_q_bispinor replace swapaxes all-gather with transpose_xy ppermute."""
    from gw import qsgw_utils as QU
    from gw import v_q_bispinor as VB

    mesh = _mesh_2x2()
    rng = np.random.default_rng(7041)
    nw, nk, nb = 5, 3, 8
    sig_w = _cgrand(rng, (nw, nk, nb, nb))
    sig_x = _cgrand(rng, (nk, nb, nb))
    pair = _cgrand(rng, (2, nk, nb, nb))
    ilo = rng.integers(0, nw - 1, size=(nk, nb), dtype=np.int32)
    ihi = ilo + 1
    wlo = rng.uniform(0.0, 1.0, size=(nk, nb)).astype(np.complex128)
    whi = 1.0 - wlo

    sig_w_dev = _put(mesh, sig_w, P(None, None, "x", "y"))
    sig_x_dev = _put(mesh, sig_x, P(None, "x", "y"))
    pair_dev = _put(mesh, pair, P(None, None, "x", "y"))
    ilo_dev = _put(mesh, ilo, P(None, None))
    ihi_dev = _put(mesh, ihi, P(None, None))
    wlo_dev = _put(mesh, wlo, P(None, None))
    whi_dev = _put(mesh, whi, P(None, None))

    # 1. _qsgw_build_kernel (replicated_output=False)
    k_grid = QU._qsgw_build_kernel(mesh, replicated_output=False)
    got_g = _gather(k_grid(sig_w_dev, sig_x_dev, ilo_dev, ihi_dev, wlo_dev, whi_dev))
    A_ref = np.empty((nk, nb, nb), np.complex128)
    B_ref = np.empty((nk, nb, nb), np.complex128)
    for k in range(nk):
        for m in range(nb):
            A_ref[k, m, :] = wlo[k, m] * sig_w[ilo[k, m], k, m, :] + whi[k, m] * sig_w[ihi[k, m], k, m, :]
        for n in range(nb):
            B_ref[k, :, n] = wlo[k, n] * sig_w[ilo[k, n], k, :, n] + whi[k, n] * sig_w[ihi[k, n], k, :, n]
    M_g = 0.5 * (A_ref + B_ref) + sig_x
    ref_g = 0.5 * (M_g + M_g.conj().swapaxes(-1, -2))
    assert _rel(got_g, ref_g) <= 1e-13
    hlo_g = k_grid.lower(sig_w_dev, sig_x_dev, ilo_dev, ihi_dev, wlo_dev, whi_dev).compile().as_text()
    assert "collective-permute" in hlo_g and "all-gather" not in hlo_g, hlo_g

    # 2. _qsgw_on_shell_kernel (replicated_output=False)
    k_os = QU._qsgw_on_shell_kernel(mesh, replicated_output=False)
    got_os = _gather(k_os(pair_dev, sig_x_dev))
    M_os = 0.5 * (pair[0] + pair[1]) + sig_x
    ref_os = 0.5 * (M_os + M_os.conj().swapaxes(-1, -2))
    assert _rel(got_os, ref_os) <= 1e-13
    hlo_os = k_os.lower(pair_dev, sig_x_dev).compile().as_text()
    assert "collective-permute" in hlo_os and "all-gather" not in hlo_os, hlo_os

    # 3. v_q_bispinor._cartesian_tt_results
    nq, n_mu = 2, 8
    raw_tiles = {}
    for a, b in VB.UNIQUE_TILES[1:]:
        arr = _cgrand(rng, (nq, n_mu, n_mu))
        if a == b:
            arr = 0.5 * (arr + arr.conj().swapaxes(-1, -2))
        raw_tiles[(a, b)] = arr
    q_mat, _ = np.linalg.qr(_cgrand(rng, (3, 3)))
    results_in = [(_put(mesh, raw_tiles[k], P(None, "x", "y")), None) for k in VB.UNIQUE_TILES[1:]]
    rot_out = VB._cartesian_tt_results(results_in, q_mat)

    full = {}
    for a in (1, 2, 3):
        for b in (1, 2, 3):
            full[(a, b)] = raw_tiles[(a, b)] if a <= b else raw_tiles[(b, a)].conj().swapaxes(-1, -2)
    for (v_got, _), (i, j) in zip(rot_out, VB.UNIQUE_TILES[1:]):
        ref_ij = sum(np.conj(q_mat[a - 1, i - 1]) * q_mat[b - 1, j - 1] * full[(a, b)]
                     for a in (1, 2, 3) for b in (1, 2, 3))
        assert _rel(_gather(v_got), ref_ij) <= 1e-13

    shardings = tuple(r[0].sharding for r in results_in)
    u_dev = _put(mesh, q_mat.astype(np.complex128), P())
    hlo_tt = VB._cartesian_tt_rotate_kernel(shardings).lower(
        u_dev, *(r[0] for r in results_in)).compile().as_text()
    assert "collective-permute" in hlo_tt and "all-gather" not in hlo_tt, hlo_tt


# ===========================================================================
# 3. bse_densify: output='R' non-commensurate grids, cache, batched GPU eigh
# ===========================================================================

@pytest.mark.parametrize("coarse,fine,dim", [
    ((3, 3, 1), (5, 5, 1), 2),
    ((5, 5, 1), (8, 8, 1), 2),
    ((2, 2, 2), (3, 3, 3), 3),
])
@pytest.mark.parametrize("with_gamma_head", [False, True])
def test_bse_densify_srlr_output_r_matches_ifft_output_k_noncommensurate(coarse, fine, dim, with_gamma_head):
    """densify_w_srlr(output='R') == IFFT_ortho(densify_w_srlr(output='k')) <= 1e-13 on non-commensurate grids."""
    from bse import bse_densify as BD
    from common.ws_images import pair_ws_images
    from ffi import fft as F
    from runtime import tiles

    mesh = _mesh_2x2()
    spec = P("x", "y", None, None, None)
    n_mu = 12
    n_L = 3 if dim == 2 else 1
    nk_c = int(np.prod(coarse))
    nk_f = int(np.prod(fine))
    rng = np.random.default_rng(7051 + nk_c * 7 + nk_f * 13 + int(with_gamma_head))

    lat = (np.array([[6.0, 0.0, 0.0], [-3.0, 5.196, 0.0], [0.0, 0.0, 20.0]])
           if dim == 2 else np.array([[0.0, 5.0, 5.0], [5.0, 0.0, 5.0], [5.0, 5.0, 0.0]]))
    bvec = 2.0 * np.pi * np.linalg.inv(lat).T
    pos = rng.random((n_mu, 3))
    emb = pair_ws_images(coarse, lat, pos, dim)

    W_c = _cgrand(rng, (n_mu, n_mu) + coarse, scale=0.4)
    A_c = _cgrand(rng, (nk_c, n_L, n_mu), scale=0.3)
    D_c = _cgrand(rng, (nk_c, n_L, n_L), scale=0.3)
    A_f = _cgrand(rng, (nk_f, n_L, n_mu), scale=0.3)
    D_f = _cgrand(rng, (nk_f, n_L, n_L), scale=0.3)
    g0 = _cgrand(rng, (n_mu,), scale=0.5)
    S_gamma = 2.75
    vol = float(abs(np.linalg.det(lat)))

    A_c_dev = _put(mesh, A_c, P(None, None, ("x", "y")))
    A_f_dev = _put(mesh, A_f, P(None, None, ("x", "y")))
    g0_X = _put(mesh, g0, P("x"))
    g0_Y = _put(mesh, g0, P("y"))
    gh_r = (g0_X, g0_Y, S_gamma, vol) if with_gamma_head else None
    gh_k = (g0_X, g0_Y, S_gamma, vol, pos, bvec) if with_gamma_head else None

    # Exercise both whole-tile and tiled R-space LR accumulation paths.
    for tile_bytes in (tiles.TILE_BYTES, 2 * 16 * nk_f * 6):
        with F.xla_reference(), _patched(tiles, TILE_BYTES=tile_bytes):
            W_R_got = BD.densify_w_srlr(
                _put(mesh, W_c, spec), A_c_dev, D_c, A_f_dev, D_f,
                mesh_xy=mesh, w_spec=spec, fine_grid=fine, embedding=emb,
                output="R", gamma_head=gh_r,
            )
            W_k_got = BD.densify_w_srlr(
                _put(mesh, W_c, spec), A_c_dev, D_c, A_f_dev, D_f,
                mesh_xy=mesh, w_spec=spec, fine_grid=fine, embedding=emb,
                output="k", gamma_head=gh_k,
            )
            W_R_host = _gather(W_R_got)
            W_k_host = _gather(W_k_got)
            W_R_ref = np.fft.ifftn(W_k_host, axes=(2, 3, 4), norm="ortho")
            assert _rel(W_R_host, W_R_ref) <= 1e-13

            # Verify exact q=0 preconditioner slice derived directly from W_R.
            W_q0_got = _gather(BD._w_q0_from_w_r_fn(mesh)(W_R_got))
            assert _rel(W_q0_got, W_k_host[:, :, 0, 0, 0]) <= 1e-13


def test_bse_densify_cache_and_batched_gpu_eigh_helpers():
    """make_w_densifier LRU cache hits and batched GPU eigh dipole helpers match NumPy to <= 1e-13."""
    from bse import bse_densify as BD
    from common.ws_images import pair_ws_images

    mesh = _mesh_2x2()
    spec = P("x", "y", None, None, None)
    rng = np.random.default_rng(7061)
    lat = np.diag([6.0, 6.0, 12.0])
    pos = rng.random((8, 3))
    emb = pair_ws_images((2, 2, 1), lat, pos, 2)

    BD.make_w_densifier.cache_clear()
    d1 = BD.make_w_densifier(mesh, spec, (3, 3, 1), output="R", embedding=emb)
    d2 = BD.make_w_densifier(mesh, spec, (3, 3, 1), output="R", embedding=dict(emb))
    assert d1 is d2
    assert BD.make_w_densifier.cache_info().hits >= 1

    # Batched GPU _position_in_fine_states, _qp_window_mixing, _velocity_from_weighted vs host NumPy.
    nq, nb, n_val = 15, 6, 3
    A = _cgrand(rng, (nq, nb, nb), scale=0.4)
    # Well-separated spectrum so eigenvectors are uniquely determined up to phase.
    f_win = 0.5 * (A + A.conj().swapaxes(-1, -2)) + np.diag(np.linspace(-2.0, 2.0, nb))[None]
    v_raw = _cgrand(rng, (3, nq, nb, nb), scale=0.5)
    v_win = 0.5 * (v_raw + v_raw.conj().swapaxes(-1, -2))
    newton = lambda phi: 0.9 * phi + 0.05 * phi ** 3  # noqa: E731

    for rule in ("mask", "cut", "cv"):
        r_got, eps_got, off_got, sum_got = BD._position_in_fine_states(
            v_win, f_win, n_val, newton, rule=rule, gap_ry=0.05, chunk=4)
        # Host NumPy reference
        phi_ref, w_ref = np.linalg.eigh(0.5 * (f_win + f_win.conj().swapaxes(-1, -2)))
        eps_ref = np.asarray(newton(phi_ref), dtype=np.float64)
        order = np.argsort(eps_ref, axis=1, kind="stable")
        eps_ref = np.take_along_axis(eps_ref, order, axis=1)
        w_ref = np.take_along_axis(w_ref, order[:, None, :], axis=2)
        vp_ref = np.einsum("qim,aqij,qjn->aqmn", w_ref.conj(), v_win, w_ref)
        rp_ref = BD._position_from_velocity_rule(vp_ref, eps_ref, n_val, rule=rule, gap_ry=0.05)
        r_ref = np.einsum("qim,aqmn,qjn->aqij", w_ref, rp_ref, w_ref.conj())
        sum_ref = float(np.sum(np.abs(rp_ref[:, :, n_val:, :n_val]) ** 2))
        off_ref = np.maximum(
            np.linalg.norm(w_ref[:, :n_val, n_val:], axis=(1, 2)),
            np.linalg.norm(w_ref[:, n_val:, :n_val], axis=(1, 2)),
        )
        assert _rel(r_got, r_ref) <= 1e-13
        assert _rel(eps_got, eps_ref) <= 1e-13
        assert _rel(off_got, off_ref) <= 1e-13
        assert abs(sum_got - sum_ref) <= 1e-13 * max(sum_ref, 1.0)

    mix_got, foff_got = BD._qp_window_mixing(f_win, n_val)
    w_q = np.linalg.eigh(0.5 * (f_win + f_win.conj().swapaxes(-1, -2)))[1]
    mix_ref = float(np.maximum(
        np.linalg.norm(w_q[:, :n_val, n_val:], axis=(1, 2)),
        np.linalg.norm(w_q[:, n_val:, :n_val], axis=(1, 2))).max())
    assert abs(mix_got - mix_ref) <= 1e-13 and foff_got >= 0.0

    g_of_f = lambda w: 0.5 + 0.5 / (1.0 + np.exp(0.2 * w))  # noqa: E731
    vw_got, fl_got = BD._velocity_from_weighted(v_win, f_win, g_of_f, where="test_w7")
    w_e, u_e = np.linalg.eigh(0.5 * (f_win + f_win.conj().swapaxes(-1, -2)))
    g_e = g_of_f(w_e)
    g_inv = np.einsum("qij,qj,qkj->qik", u_e, 1.0 / g_e, u_e.conj())
    vw_ref = np.einsum("qij,aqjk,qkl->aqil", g_inv, v_win, g_inv)
    fl_ref = float(np.min(g_e.min(axis=-1) / np.maximum(g_e.max(axis=-1), 1e-300)))
    assert _rel(vw_got, vw_ref) <= 1e-13
    assert abs(fl_got - fl_ref) <= 1e-14


# ===========================================================================
# 4. GW Scaling Fixes: _project_on_little_groups, downfold zeta, qsgw_head
# ===========================================================================

def test_sc_iteration_project_on_little_groups_gpu_parity(monkeypatch):
    """Batched GPU _project_on_little_groups matches exact NumPy reference across unitary & antiunitary ops."""
    from file_io import qp_wfn
    from gw import sc_iteration as SI
    from runtime import tiles

    rng = np.random.default_rng(7071)
    nk, nb = 6, 8
    n_spatial = 4

    def _rand_u():
        q, _ = np.linalg.qr(_cgrand(rng, (nb, nb)))
        return q

    # Parent little groups of sizes 1, 2, 4, 6 (with unitary & antiunitary ops).
    reps = {
        0: [(0, np.eye(nb, dtype=np.complex128), False)],
        1: [(0, np.eye(nb, dtype=np.complex128), False), (1, _rand_u(), True)],
        2: [(j, _rand_u(), bool(j % 2)) for j in range(4)],
        3: [(j, _rand_u(), bool(j >= 3)) for j in range(6)],
    }
    parents = np.array([0, 1, 2, 3, 2, 1], dtype=np.int32)
    sym_idx = np.array([0, 1, 5, 2, 6, 4], dtype=np.int32)  # >= n_spatial => conj_frame=True
    H_loop = _cgrand(rng, (nk, nb, nb))
    H_loop = 0.5 * (H_loop + H_loop.conj().swapaxes(-1, -2))

    monkeypatch.setattr(qp_wfn, "little_group_band_representations", lambda *a, **k: reps)
    inputs = SimpleNamespace(
        sym=SimpleNamespace(sym_matrices=np.zeros((n_spatial, 3, 3)), irr_idx_k=parents, sym_idx_k=sym_idx),
        band_slices=SimpleNamespace(sigma_range=(0, nb)),
        wfn=None,
        mesh_xy=None,
    )

    # Exact NumPy reference.
    ref_out = H_loop.copy()
    ref_moved = 0.0
    for i, (p, cf) in enumerate(zip(parents.tolist(), (sym_idx >= n_spatial).tolist())):
        grp = reps[p]
        if len(grp) == 1:
            continue
        tot = np.zeros_like(H_loop[i])
        for _, D, anti in grp:
            Dm = np.conj(D) if cf else D
            term = Dm.conj().T @ H_loop[i] @ Dm
            tot += np.conj(term) if anti else term
        ref_out[i] = tot / len(grp)
        ref_moved = max(ref_moved, float(np.max(np.abs(ref_out[i] - H_loop[i]))))

    # Test both single-chunk and multi-chunk execution.
    for tile_b in (tiles.TILE_BYTES, 3 * 16 * nb * nb * 4):
        with _patched(tiles, TILE_BYTES=tile_b):
            got_out, got_moved = SI._project_on_little_groups(inputs, H_loop, ks=None)
            assert _rel(got_out, ref_out) <= 1e-13
            assert abs(got_moved - ref_moved) <= 1e-13 * max(ref_moved, 1.0)


def test_downfold_zeta_on_device_sharded_contraction_and_zero_t_gather():
    """_downfold_zeta_kernels computes conj(T[q]) @ z_L on-device with zero all-gather of T."""
    from gw import downfold_run as DR

    mesh = _mesh_2x2()
    rng = np.random.default_rng(7081)
    n_q, mu_S, mu_S_pad, mu_L_file, mu_L_pad, ngk = 3, 5, 6, 7, 8, 11

    T_np = _cgrand(rng, (n_q, mu_S_pad, mu_L_pad))
    T_np[:, mu_S:, :] = 0.0
    z_L_np = _cgrand(rng, (n_q, mu_L_pad, ngk))
    z_L_np[:, mu_L_file:, :] = 0.0

    T_dev = _put(mesh, T_np, P(None, "x", "y"))
    contract_q, slice_g0 = DR._downfold_zeta_kernels(mesh, mu_L_file)
    rep = NamedSharding(mesh, P())

    for q in range(n_q):
        z_L_q_dev = _put(mesh, z_L_np[q:q + 1], P(None, "y", None))
        q_dev = _put(mesh, np.int32(q), P())
        z_S_q = contract_q(T_dev, q_dev, z_L_q_dev)
        got = _gather(z_S_q)[0, :mu_S]
        ref = np.conj(T_np[q, :mu_S, :mu_L_file]) @ z_L_np[q, :mu_L_file]
        assert _rel(got, ref) <= 1e-13
        g0_got = _gather(slice_g0(z_S_q))[:mu_S]
        assert _rel(g0_got, ref[:, 0]) <= 1e-13

    hlo = contract_q.lower(
        T_dev, _put(mesh, np.int32(0), P()), _put(mesh, z_L_np[:1], P(None, "y", None))
    ).compile().as_text()
    assert "all-gather" not in hlo, hlo


@pytest.mark.parametrize("classes,anti", [(0, False), (3, True)])
def test_qsgw_head_wing_kernel_face_hoisted_weighted_stack_parity(classes, anti):
    """Hoisted _weighted_stack in _head_wing_kernel_face matches dense reference across 2x2 ring & blocks."""
    from gw import qsgw_head as QH

    mesh = _mesh_2x2()
    rng = np.random.default_rng(7091 + classes)
    n_vertex, nk, ns, nb, n_mu, n_omega = 3, 2, 2, 6, 8, 5
    nb_logical = 5  # test logical pad mask too

    v = _cgrand(rng, (n_vertex, nk, nb, nb), scale=0.4)
    bra_mun = _cgrand(rng, (nk, ns, n_mu, nb), scale=0.3)
    ket_mun = _cgrand(rng, (nk, ns, n_mu, nb), scale=0.3)
    bra_nmu = _cgrand(rng, (nk, nb, ns, n_mu), scale=0.3)
    ket_nmu = _cgrand(rng, (nk, nb, ns, n_mu), scale=0.3)
    energies = np.sort(rng.uniform(-2.0, 2.0, size=(nk, nb)), axis=1)
    occupations = np.where(np.arange(nb)[None, :] < 3, 1.0, 0.0)
    surf_w = np.zeros((nk, nb), dtype=np.float64)
    omegas = np.array([0.0, 0.3, 0.8, 1.5, 2.4], dtype=np.float64)
    pref_inter = 0.75
    pref_surf = 0.0
    eta = 0.12

    extra_np = ()
    extra_dev = ()
    if classes:
        cu = rng.uniform(0.1, 1.0, size=(classes, nk))
        ca = rng.uniform(0.1, 1.0, size=(classes, nk))
        extra_np = (cu, ca)
        extra_dev = (_put(mesh, cu, P(None, None)), _put(mesh, ca, P(None, None)))

    # Use mu_block = 2 on mu_local = 4 -> 2 centroid blocks * 2 ring steps = 4 ring iterations!
    kernel = QH._head_wing_kernel_face(
        mesh, nb_logical=nb_logical, include_surface=False,
        mu_block=2, layout="face", classes=classes, anti=anti,
    )
    Y_dev, Z_dev = kernel(
        _put(mesh, v, P(None, None, "x", "y")),
        _put(mesh, bra_mun, P(None, None, "x", "y")),
        _put(mesh, ket_mun, P(None, None, "x", "y")),
        _put(mesh, bra_nmu, P(None, "x", None, "y")),
        _put(mesh, ket_nmu, P(None, "x", None, "y")),
        _put(mesh, energies, P(None, None)),
        _put(mesh, occupations, P(None, None)),
        _put(mesh, surf_w, P(None, None)),
        _put(mesh, omegas, P(None)),
        _put(mesh, np.float64(pref_inter), P()),
        _put(mesh, np.float64(pref_surf), P()),
        _put(mesh, np.float64(eta), P()),
        *extra_dev,
    )
    Y_got, Z_got = _gather(Y_dev), _gather(Z_dev)

    # Independent dense NumPy reference.
    dE = energies[:, :, None] - energies[:, None, :]
    f_diff = occupations[:, None, :] - occupations[:, :, None]
    logical2d = ((np.arange(nb)[:, None] < nb_logical) & (np.arange(nb)[None, :] < nb_logical))[None]
    transition = logical2d & (dE != 0.0)
    z = omegas + 1j * eta
    w_all = np.asarray(QH._head_wing_interband_weight(
        jnp.asarray(dE[None]), jnp.asarray(f_diff[None]),
        jnp.asarray(z[:, None, None, None]), pref_inter, jnp.asarray(transition[None]),
    ))  # (n_omega, nk, nb, nb)

    bra_z = np.transpose(bra_nmu, (0, 2, 3, 1))
    ket_z = np.transpose(ket_nmu, (0, 2, 3, 1))

    def _dense_wing(bra, ket, left):
        # Returns (n_omega, n_vertex, n_class_or_1, n_mu) or Z layout
        out_w = []
        for iw in range(n_omega):
            items = []
            for a in range(n_vertex):
                t = (np.conj(v[a]) if left else v[a]) * w_all[iw]
                bra_a = np.conj(bra) if left else bra
                ket_a = ket if left else np.conj(ket)
                u = np.einsum("ksmi,kij->ksmj", bra_a, t)
                if not classes:
                    val = np.einsum("ksmj,ksmj->m", u, ket_a)
                else:
                    cu, ca = extra_np
                    val = cu @ np.einsum("ksmj,ksmj->km", u, ket_a)
                    if anti:
                        t_anti = (v[a] if left else np.conj(v[a])) * w_all[iw]
                        u_anti = np.einsum("ksmi,kji->ksmj", bra_a, t_anti)
                        val = val + ca @ np.einsum("ksmj,ksmj->km", u_anti, ket_a)
                items.append(val)
            out_w.append(np.stack(items, axis=0 if left else -1))
        return np.stack(out_w, axis=0)

    Y_ref = _dense_wing(bra_mun, ket_mun, left=True)
    Z_ref = _dense_wing(bra_z, ket_z, left=False)
    assert _rel(Y_got, Y_ref) <= 1e-13
    assert _rel(Z_got, Z_ref) <= 1e-13
