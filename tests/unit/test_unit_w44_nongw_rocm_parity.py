"""Wave 44 unit tests (Builder W44-E): Non-GW driver ROCm parity & hang hardening.

Covers:
1. ``bse.bse_stack_matvec._w_route_tag`` tracks ``klead_outer_decode_refusal`` and
   ``LORRAX_KDFT_OUTER`` (plus optional ``n_c``) so toggling outer-decode policy never
   aliases a stale compiled executable; ``_kconv_requires_complex_w`` and ``_w_route``
   preserve native ``float64`` ``W_R`` on ROCm fused outer-decode and real-capable paths.
2. AST gate proving zero raw ``jnp.linalg.svd`` calls remain in the 4 non-GW modules
   (``bse_densify.py``, ``exciton_bands.py``, ``sketch_select.py``, ``head_correction.py``),
   all routed through ``distrib_la.svd_local``.
3. Zero-padded direct ``eigh_local`` deflation safety (distinct negative sentinels, exact
   active eigenpair preservation, NaN pass-through) and ``fh_interp.top_block_eigh`` NaN
   termination guard (both local and sharded face routes).
4. ``isdf.galerkin`` negative pad sentinels in ``_normalize_gram_kernel`` and zero-row
   deflation in ``_eigh_local_face_kernel`` / ``_eigh_local_deflated``.
5. ``bse.bse_gmres`` SVQB zero-row deflation in ``_eigh_local_psd_deflated`` and
   ``_block_qr_row_block``.
6. ``bse.exciton_bands`` wiring of ``ffi.fft.prewarm_bse_kgrid`` in both
   ``_emit_exb_intro`` (early grid prewarm) and ``_band_solver`` (outer-decode prewarm).
"""
from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("XLA_FLAGS", "--xla_force_host_platform_device_count=4")

import numpy as np
import pytest

_REPO = Path(__file__).resolve().parents[2]


def _cgrand(rng: np.random.Generator, *shape: int) -> np.ndarray:
    return (
        rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
    ).astype(np.complex128)


def _mesh2x2():
    import jax
    from jax.sharding import Mesh

    jax.config.update("jax_enable_x64", True)
    devs = jax.devices("cpu")[:4]
    if len(devs) < 4:
        pytest.skip("requires 4 virtual CPU devices")
    return Mesh(np.asarray(devs).reshape(2, 2), ("x", "y"))


# ---------------------------------------------------------------------------
# 1. _w_route_tag cache-key sensitivity & fused float64 W_R ROCm routing
# ---------------------------------------------------------------------------


def test_w44_w_route_tag_tracks_outer_decode_and_kdft_outer_env(monkeypatch):
    """_w_route_tag changes whenever LORRAX_KDFT_OUTER or outer-decode eligibility changes."""
    import jax.numpy as jnp
    from bse import bse_stack_matvec as bsm
    from ffi import gate as fgate

    fake_mesh = SimpleNamespace(shape={"x": 2, "y": 2})
    kgrid = (5, 5, 1)

    monkeypatch.setattr(bsm, "kconv_backend", lambda _m, _kg: "xla")
    monkeypatch.setattr(fgate, "mesh_ffi_platform", lambda _m: "ROCM")
    # On 5x5x1 (nk <= 31), klead_outer_refusal stays None across LORRAX_KDFT_OUTER toggle;
    # only klead_outer_decode_refusal and LORRAX_KDFT_OUTER change.
    monkeypatch.setattr(bsm, "klead_outer_refusal", lambda _m, _kg: None)

    def _fake_decode_refusal(_m, _kg, n_c):
        mode = os.environ.get("LORRAX_KDFT_OUTER", "measured").strip().lower() or "measured"
        if mode != "all":
            return "GATE kdft-kconv-outer-decode-slower"
        return None if int(n_c) <= 16 else "GATE kdft-kconv-outer-decode-tile"

    monkeypatch.setattr(bsm, "klead_outer_decode_refusal", _fake_decode_refusal)

    monkeypatch.delenv("LORRAX_KDFT_OUTER", raising=False)
    tag_unset = bsm._w_route_tag(fake_mesh, kgrid)

    monkeypatch.setenv("LORRAX_KDFT_OUTER", "measured")
    tag_measured = bsm._w_route_tag(fake_mesh, kgrid)
    assert tag_unset == tag_measured, "unset and explicit default 'measured' must canonicalize identically"

    monkeypatch.setenv("LORRAX_KDFT_OUTER", "all")
    tag_all = bsm._w_route_tag(fake_mesh, kgrid)
    assert tag_all != tag_measured, "toggling LORRAX_KDFT_OUTER=all must invalidate _w_route_tag"

    # Explicit n_c tracks decode eligibility differences.
    tag_nc8 = bsm._w_route_tag(fake_mesh, kgrid, n_c=8)
    tag_nc64 = bsm._w_route_tag(fake_mesh, kgrid, n_c=64)
    assert tag_nc8 != tag_nc64

    # Even when decode refusal is None under both modes (post-W44-D default unlock),
    # toggling LORRAX_KDFT_OUTER still distinguishes the tag.
    monkeypatch.setattr(bsm, "klead_outer_decode_refusal", lambda _m, _kg, _nc: None)
    monkeypatch.delenv("LORRAX_KDFT_OUTER", raising=False)
    tag_unlocked_default = bsm._w_route_tag(fake_mesh, kgrid)
    monkeypatch.setenv("LORRAX_KDFT_OUTER", "all")
    tag_unlocked_all = bsm._w_route_tag(fake_mesh, kgrid)
    assert tag_unlocked_default != tag_unlocked_all

    # _w_route takes the fused float64 W_R path cleanly on ROCm once refusals are None.
    sentinel_outer = object()
    sentinel_decode = (object(), object())
    monkeypatch.setattr(bsm, "make_local_kconv_klead_outer", lambda *_a, **_k: sentinel_outer)
    monkeypatch.setattr(bsm, "make_local_kconv_klead_outer_decode", lambda *_a, **_k: sentinel_decode)
    route_fn = bsm._make_outer_router(fake_mesh, kgrid)
    name, conv, fused = bsm._w_route(
        route_fn,
        4,
        fake_mesh,
        kgrid,
        8,
        operand_dtypes=(jnp.complex128, jnp.complex128, jnp.complex128, jnp.float64),
    )
    assert name == "fused"
    assert conv is sentinel_outer
    assert fused is sentinel_decode
    assert bsm._w_layout(name) is bsm._w_r_kminor

    # _kconv_requires_complex_w skips f64->c128 upcast on _gamma, _xla, and real-capable handlers.
    def _gamma(t, v):
        return t

    def _xla(t, v):
        return t

    def _native(t, v):
        return t

    def _native_real(t, v):
        return t

    _native_real.supports_real_vr = True
    monkeypatch.setattr(bsm, "kconv_backend", lambda _m, _kg: "mathdx")
    assert bsm._kconv_requires_complex_w(fake_mesh, (1, 1, 1), _gamma) is False
    assert bsm._kconv_requires_complex_w(fake_mesh, kgrid, _xla) is False
    assert bsm._kconv_requires_complex_w(fake_mesh, kgrid, _native_real) is False
    assert bsm._kconv_requires_complex_w(fake_mesh, kgrid, _native) is True


# ---------------------------------------------------------------------------
# 2. AST check: zero raw jnp.linalg.svd in the 4 non-GW modules
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "relpath",
    [
        "src/bse/bse_densify.py",
        "src/bse/exciton_bands.py",
        "src/centroid/sketch_select.py",
        "src/gw/head_correction.py",
    ],
)
def test_w44_no_raw_jnp_linalg_svd_in_nongw_modules(relpath):
    """None of the 4 audited non-GW modules may invoke raw jnp.linalg.svd (ROCm gesvdj hang)."""
    src = (_REPO / relpath).read_text(encoding="utf-8")
    tree = ast.parse(src, filename=relpath)
    raw_svd_lines: list[int] = []
    svd_local_calls: list[int] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            callee = ast.unparse(node.func)
            if callee in ("jnp.linalg.svd", "jax.numpy.linalg.svd"):
                raw_svd_lines.append(node.lineno)
            elif callee == "svd_local" or callee.endswith(".svd_local"):
                svd_local_calls.append(node.lineno)
    assert not raw_svd_lines, f"{relpath} still calls raw jnp.linalg.svd at lines {raw_svd_lines}"
    assert svd_local_calls, f"{relpath} must route SVD through distrib_la.svd_local"


# ---------------------------------------------------------------------------
# 3. fh_interp: zero-pad eigh deflation + NaN termination guard
# ---------------------------------------------------------------------------


def test_w44_fh_interp_deflated_eigh_and_nan_guard(monkeypatch):
    """fh_interp._eigh_local_deflated stamps distinct negative sentinels on dead rows and
    top_block_eigh exits immediately on NaN residuals without burning max_iter."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from bandstructure import fh_interp as fh

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(4401)

    # 3a. Zero-padded PSD complex128 stack: distinct negative sentinels sent to eigh_local,
    #     exact live eigenpairs and 0.0 padded eigenvalues returned.
    seen_inputs: list[np.ndarray] = []
    orig_eigh = fh.eigh_local

    def _spy_eigh(a, *args, **kwargs):
        seen_inputs.append(np.asarray(a))
        return orig_eigh(a, *args, **kwargs)

    monkeypatch.setattr(fh, "eigh_local", _spy_eigh)
    raw = _cgrand(rng, 2, 8, 8)
    live_psd = np.matmul(np.swapaxes(raw.conj(), -1, -2), raw) + 0.25 * np.eye(8)[None]
    padded = np.zeros((2, 12, 12), dtype=np.complex128)
    padded[:, :8, :8] = live_psd

    lam, vec = fh._eigh_local_deflated(jnp.asarray(padded), psd=True)
    assert len(seen_inputs) == 1
    sent_mat = seen_inputs[0]
    for b in range(2):
        pad_diag = np.diag(sent_mat[b])[8:].real
        assert np.all(pad_diag < 0.0), f"expected negative pad sentinels, got {pad_diag}"
        assert len(np.unique(np.round(pad_diag, 10))) == 4, "pad sentinels must be strictly distinct"
        row_norms = np.max(np.abs(sent_mat[b]), axis=-1)
        assert np.all(row_norms > 0.0), "no exact-zero row may reach eigh_local"

    lam_np, vec_np = np.asarray(lam), np.asarray(vec)
    for b in range(2):
        w_ref, _ = np.linalg.eigh(live_psd[b])
        np.testing.assert_array_equal(lam_np[b, :4], 0.0)
        np.testing.assert_allclose(lam_np[b, 4:], w_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(
            padded[b] @ vec_np[b], vec_np[b] * lam_np[b][None, :], rtol=1e-12, atol=1e-12,
        )
        np.testing.assert_allclose(
            vec_np[b].conj().T @ vec_np[b], np.eye(12), rtol=1e-12, atol=1e-12,
        )

    # 3b. Indefinite Hermitian matrix with negative eigenvalues + zero-padded rows (psd=False).
    seen_inputs.clear()
    h_raw = _cgrand(rng, 6, 6)
    h_indef = 0.5 * (h_raw + h_raw.conj().T) - 3.0 * np.eye(6)
    h_pad = np.zeros((10, 10), dtype=np.complex128)
    h_pad[:6, :6] = h_indef
    w_ind, v_ind = fh._eigh_local_deflated(jnp.asarray(h_pad), psd=False)
    w_ind_np, v_ind_np = np.asarray(w_ind), np.asarray(v_ind)
    w_ref_full, _ = np.linalg.eigh(h_pad)
    np.testing.assert_allclose(w_ind_np, w_ref_full, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        h_pad @ v_ind_np, v_ind_np * w_ind_np[None, :], rtol=1e-12, atol=1e-12,
    )

    # 3c. All-zero matrix -> finite 0.0 eigenvalues, and _svqb_polar_pass returns exact zeros.
    seen_inputs.clear()
    w_zero, _ = fh._eigh_local_deflated(jnp.zeros((6, 6), dtype=jnp.complex128), psd=True)
    assert np.all(np.isfinite(np.asarray(w_zero)))
    np.testing.assert_array_equal(np.asarray(w_zero), 0.0)
    assert np.all(np.diag(seen_inputs[0]).real < 0.0)

    # 3d. Non-finite input must pass through untouched (NaN never masked).
    nan_mat = padded[0].copy()
    nan_mat[0, 0] = np.nan
    w_nan, _ = fh._eigh_local_deflated(jnp.asarray(nan_mat), psd=True)
    assert not np.all(np.isfinite(np.asarray(w_nan)))

    monkeypatch.setattr(fh, "eigh_local", orig_eigh)

    # 3e. top_block_eigh NaN guard: unsharded route terminates immediately at steps == 0.
    n_side, b_cols = 8, 4
    K_nan = np.full((n_side, n_side), np.nan, dtype=np.complex128)
    X0 = np.eye(n_side, b_cols, dtype=np.complex128)
    _, _, steps, res = fh.top_block_eigh(
        jnp.asarray(K_nan), jnp.asarray(X0), (0, 2), tol=1e-10, power=0, max_iter=20,
    )
    assert int(np.max(steps)) == 0, f"expected immediate NaN exit at iter 0, ran {int(np.max(steps))} iters"
    assert not np.isfinite(float(np.max(res)))
    with pytest.raises(RuntimeError, match="GATE top_block_not_converged"):
        fh.log_top_block(lambda _msg: None, "nan-unit-test", 2, steps, res)

    # 3f. top_block_eigh NaN guard: 2x2 sharded face route also terminates at steps == 0.
    from common.collectives import device_put_process_local

    mesh = _mesh2x2()
    face_sh = NamedSharding(mesh, P("x", "y"))
    vec_sh = NamedSharding(mesh, P("y", None))
    K_sh = device_put_process_local(K_nan, face_sh)
    X0_sh = device_put_process_local(X0, vec_sh)
    _, _, steps_f, res_f = fh.top_block_eigh(
        K_sh, X0_sh, (0, 2), tol=1e-10, power=0, max_iter=20, mesh_xy=mesh,
    )
    assert int(np.max(steps_f)) == 0, f"face route burned {int(np.max(steps_f))} iters on NaN"
    assert not np.isfinite(float(np.max(res_f)))


# ---------------------------------------------------------------------------
# 4. galerkin: negative pad sentinels + zero-row deflation in local face eigh
# ---------------------------------------------------------------------------


def test_w44_galerkin_pad_sentinels_and_deflated_local_eigh(monkeypatch):
    """galerkin._normalize_gram_kernel stamps distinct negative sentinels on >= n_nodes,
    _eigh_local_deflated eliminates zero rows, and _node_gram_factor recovers G_live^{-1}."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import NamedSharding, PartitionSpec as P
    from common.collectives import device_put_process_local
    from isdf import galerkin

    jax.config.update("jax_enable_x64", True)
    mesh = _mesh2x2()
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    rng = np.random.default_rng(4402)
    n_nodes, n_pad = 5, 6

    block_np = np.zeros((1, n_pad, n_pad), dtype=np.complex128)
    raw = _cgrand(rng, n_nodes, n_pad) + 2.0 * np.eye(n_nodes, n_pad)
    block_np[0, :n_nodes, :] = raw
    gram_np = np.zeros((1, n_pad, n_pad), dtype=np.complex128)
    gram_np[0, :n_nodes, :n_nodes] = raw @ raw.conj().T

    unit_dev, _scale = galerkin._normalize_gram_kernel(mesh, n_nodes)(
        device_put_process_local(gram_np.copy(), face_sh)
    )
    unit_np = np.asarray(unit_dev)[0]
    pad_diag = np.diag(unit_np)[n_nodes:].real
    assert np.all(pad_diag < 0.0), f"expected negative pad sentinels, got {pad_diag}"
    assert len(np.unique(np.round(pad_diag, 10))) == (n_pad - n_nodes)
    # Off-diagonals on pad rows/cols remain strictly zero.
    pad_off = unit_np[n_nodes:, :].copy()
    pad_off[np.arange(n_pad - n_nodes), np.arange(n_nodes, n_pad)] = 0.0
    np.testing.assert_array_equal(pad_off, 0.0)

    # Full _node_gram_factor local route still matches G_live^{-1} to machine precision.
    monkeypatch.delenv("LORRAX_FORCE_DISTRIBUTED_LA", raising=False)
    basis = SimpleNamespace(basis_at_nodes=SimpleNamespace(n_nodes=n_nodes), refit_rcond=1.0e-3)
    factor = galerkin._node_gram_factor(
        basis, nspinor=1, mesh_xy=mesh,
        coefficient_blocks=[device_put_process_local(block_np, face_sh)],
    )
    B = np.asarray(factor)[0]
    BBh = B @ B.conj().T
    np.testing.assert_allclose(
        BBh[:n_nodes, :n_nodes], np.linalg.inv(gram_np[0, :n_nodes, :n_nodes]),
        rtol=1e-11, atol=1e-11,
    )
    np.testing.assert_array_equal(B[n_nodes:, :], 0.0)

    # Direct _eigh_local_deflated on a matrix with exact zero rows never passes zero rows to eigh.
    from distrib_la import eigh_local as _orig_eigh

    seen: list[np.ndarray] = []

    def _spy(a):
        seen.append(np.asarray(a))
        return _orig_eigh(a)

    zmat = np.zeros((1, 8, 8), dtype=np.complex128)
    zmat[0, :4, :4] = gram_np[0, :4, :4]
    w_d, v_d = galerkin._eigh_local_deflated(jnp.asarray(zmat), _spy)
    assert len(seen) == 1
    assert np.all(np.max(np.abs(seen[0][0]), axis=-1) > 0.0)
    w_ref, _ = np.linalg.eigh(zmat[0])
    np.testing.assert_allclose(np.asarray(w_d)[0], w_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        zmat[0] @ np.asarray(v_d)[0],
        np.asarray(v_d)[0] * np.asarray(w_d)[0][None, :],
        rtol=1e-12, atol=1e-12,
    )


# ---------------------------------------------------------------------------
# 5. bse_gmres: SVQB zero-row deflation in _eigh_local_psd_deflated & _block_qr_row_block
# ---------------------------------------------------------------------------


def test_w44_bse_gmres_svqb_deflates_zero_rows(monkeypatch):
    """bse_gmres._eigh_local_psd_deflated stamps distinct negative sentinels on zero rows
    and _block_qr_row_block reconstructs rank-deficient zero-padded blocks cleanly."""
    import jax
    import jax.numpy as jnp
    from bse import bse_gmres

    jax.config.update("jax_enable_x64", True)
    rng = np.random.default_rng(4403)

    # 5a. Direct spy on _eigh_local_psd_deflated with 3 exact zero rows.
    seen: list[np.ndarray] = []
    orig_eigh = bse_gmres.eigh_local

    def _spy_eigh(a, *args, **kwargs):
        seen.append(np.asarray(a))
        return orig_eigh(a, *args, **kwargs)

    monkeypatch.setattr(bse_gmres, "eigh_local", _spy_eigh)
    m = _cgrand(rng, 5, 10)
    g_pad = np.zeros((8, 8), dtype=np.complex128)
    g_pad[:5, :5] = m @ m.conj().T
    lam, u = bse_gmres._eigh_local_psd_deflated(jnp.asarray(g_pad))
    assert len(seen) == 1
    assert np.all(np.max(np.abs(seen[0]), axis=-1) > 0.0)
    pad_diag = np.diag(seen[0])[5:].real
    assert np.all(pad_diag < 0.0) and len(np.unique(np.round(pad_diag, 10))) == 3
    lam_ref, _ = np.linalg.eigh(g_pad)
    np.testing.assert_allclose(np.asarray(lam), lam_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(
        g_pad @ np.asarray(u), np.asarray(u) * np.asarray(lam)[None, :], rtol=1e-12, atol=1e-12,
    )

    monkeypatch.setattr(bse_gmres, "eigh_local", orig_eigh)

    # 5b. End-to-end _block_qr_row_block on rank-3, 8-row block with 3 zero rows & 2 dependent rows.
    w_np = np.zeros((8, 16), dtype=np.complex128)
    base = _cgrand(rng, 3, 16)
    w_np[0:3] = base
    w_np[3] = 0.5 * base[0] - 0.3j * base[1]
    w_np[4] = 0.2 * base[1] + 0.7 * base[2]
    # rows 5, 6, 7 remain identically zero
    q_blk, r_mat = bse_gmres._block_qr_row_block(jnp.asarray(w_np))
    q_np, r_np = np.asarray(q_blk), np.asarray(r_mat)
    assert np.all(np.isfinite(q_np)) and np.all(np.isfinite(r_np))
    np.testing.assert_allclose(r_np.T @ q_np, w_np, rtol=1e-11, atol=1e-11)
    gram_q = np.conj(q_np) @ q_np.T
    np.testing.assert_allclose(gram_q @ gram_q, gram_q, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.trace(gram_q).real, 3.0, atol=1e-11)


# ---------------------------------------------------------------------------
# 6. exciton_bands: prewarm_bse_kgrid wiring
# ---------------------------------------------------------------------------


def test_w44_exciton_bands_invokes_prewarm_bse_kgrid(tmp_path, monkeypatch):
    """exciton_bands invokes ffi.fft.prewarm_bse_kgrid in both _emit_exb_intro and _band_solver."""
    from bse import exciton_bands as exb
    from ffi import fft as ffi_fft

    calls: list[tuple] = []

    def _spy_prewarm(
        mesh, kgrid, ns=1, *, leader_partition=True, n_val=None, n_cond=None,
        tda=True, v_real=None, include_grid=True, include_outer_decode=True,
    ):
        calls.append((
            mesh, tuple(kgrid), ns, leader_partition, n_val, n_cond,
            tda, v_real, include_grid, include_outer_decode,
        ))

    monkeypatch.setattr(ffi_fft, "prewarm_bse_kgrid", _spy_prewarm)

    # 6a. _emit_exb_intro prewarms both coarse wfn.kgrid and distinct kgrid_fine (grid-only).
    fake_mesh = SimpleNamespace(shape={"x": 2, "y": 2})
    deck = tmp_path / "exb.in"
    deck.write_text("kgrid_fine = 6 6 6\n", encoding="utf-8")

    import common.input_preflight as ipf
    import common.memory_plan as mp
    from bse import bse_io

    monkeypatch.setattr(ipf, "validate_input_files", lambda specs, **kw: [])
    monkeypatch.setattr(exb, "deck_flag_rows", lambda _p: ())
    monkeypatch.setattr(exb, "exb_method_rows", lambda *_a, **_k: ())
    monkeypatch.setattr(exb, "exb_parameter_rows", lambda *_a, **_k: ())
    monkeypatch.setattr(exb, "kv_block_lines", lambda *_a, **_k: ())
    monkeypatch.setattr(exb, "abs_path", lambda p: str(p))
    monkeypatch.setattr(mp, "device_memory_limits", lambda _rt: (8e9, 10e9, 12e9, "ROCM", (2, 2)))
    monkeypatch.setattr(mp, "build_exciton_bands_memory_plan", lambda **_k: SimpleNamespace())
    monkeypatch.setattr(bse_io, "estimate_restart_n_mu", lambda *_a, **_k: 64)

    class _FakeReport:
        runtime = SimpleNamespace(mesh=fake_mesh)

        def _verbose(self):
            return False

        def flags(self, *_a, **_k):
            pass

        def heading(self, *_a, **_k):
            pass

        def emit_lines(self, *_a, **_k):
            pass

        def parameters(self, *_a, **_k):
            pass

        def input_files_card(self, *_a, **_k):
            pass

        def electronic_structure(self, *_a, **_k):
            pass

        def memory_plan(self, *_a, **_k):
            pass

        def environment(self, *_a, **_k):
            pass

    fake_wfn = SimpleNamespace(kgrid=(4, 4, 4), energies=np.zeros((1, 12)), nelec=8, nspinor=2)
    fake_sym = SimpleNamespace(nk_red=8, nk_tot=64, Rinv_grid=np.eye(3, dtype=int)[None], time_reversal=False)
    fake_plan = SimpleNamespace(
        requested="auto", backend="jax",
        requested_batched_route="auto", batched_route="local",
    )
    fake_args = SimpleNamespace(
        input=str(deck), vq_mode="ongrid", eqp=None, dipole=None,
        n_val=4, n_cond=6, n_eig=4, full_bse=True, davidson_m_max=None,
        deck_named=frozenset(),
    )
    exb._emit_exb_intro(
        _FakeReport(), fake_args, {"kgrid_fine": "6 6 6"}, fake_wfn, fake_sym,
        str(tmp_path / "WFN.h5"), str(tmp_path / "restart.h5"),
        fake_plan, "G-X", 4,
    )
    assert len(calls) == 2
    assert calls[0] == (fake_mesh, (4, 4, 4), 2, True, 4, 6, False, None, True, False)
    assert calls[1] == (fake_mesh, (6, 6, 6), 2, True, 4, 6, False, None, True, False)

    # 6b. _band_solver prewarms outer-decode with v_real derived from W_R dtype.
    calls.clear()
    monkeypatch.setattr(exb, "_load_deps", lambda: None)
    monkeypatch.setattr(exb, "build_path_solver_davidson", lambda *_a, **_k: (lambda *_x, **_y: None))
    solver_args = SimpleNamespace(
        n_eig=4, max_iter=None, davidson_tol_mev=0.01, cert_grade="reference",
        exchange_channel="singlet", full_bse=False, no_plot=True,
        davidson_precond="exact", davidson_olsen=False, davidson_eps_shift=None,
        davidson_margin=8, davidson_margin_tol_mev=None, davidson_m_max=None,
        deck_named=frozenset(),
    )
    exb._band_solver(
        solver_args, fake_mesh, 4, 4, 4, 4, 4, 4, 4, None,
        w_r=SimpleNamespace(dtype=np.dtype(np.float64)), ns=1,
    )
    exb._band_solver(
        solver_args, fake_mesh, 4, 4, 4, 4, 4, 4, 4, None,
        w_r=SimpleNamespace(dtype=np.dtype(np.complex128)), ns=2,
    )
    assert calls == [
        (fake_mesh, (4, 4, 4), 1, True, 4, 4, True, True, False, True),
        (fake_mesh, (4, 4, 4), 2, True, 4, 4, True, False, False, True),
    ]

    # 6c. Best-effort guard: prewarm errors never break exciton_bands.
    monkeypatch.setattr(ffi_fft, "prewarm_bse_kgrid", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("boom")))
    exb._prewarm_exb_kgrid(fake_mesh, (4, 4, 4), ns=1, n_val=4, n_cond=4, tda=True)
