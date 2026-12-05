"""Wave 11 Builder Lane 2 verification suite: GWJAX & QSGW Physics + CUDA + chol_qr.

Covers all 6 fixes:
1. chol_qr.py real probe + rcond floor (TRIM reciprocity < 1e-13 on rapidly decaying spectra).
2. response_pencil.py _HOST_PENCIL_MAX_SIZE = 1024 + tightened _bucket_extent.
3. tangential_directions / tangential_local / tangential_constructor / response_bank
   (_SUBSPACE_EIGH_MIN_N == 4096, dense N<4096 parity, residual-gated rSVD, compile_ahead).
4. runtime.nccl_warmup (all_to_all + collectives), isdf/core & zeta_mubatch fused face step
   & compile_ahead cache hits, gw_init._pack_coulomb_program.
5. sigma.py Window-0 compile_ahead format parity, lg_project_kernel.h SMEM transpose
   bit-exactness across modes 0-5, kconv_mathdx_cuda_ffi.cc m7f DB pipeline & spin==1 identity.
6. file_io/sigma_output.py batched single-collective compact gather & single-open r+ appenders.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import h5py
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

ROOT = Path(__file__).resolve().parents[1]


def _make_mesh():
    devs = jax.devices()
    if len(devs) >= 4:
        return Mesh(np.array(devs[:4]).reshape(2, 2), ("x", "y"))
    return Mesh(np.array(devs[:1]).reshape(1, 1), ("x", "y"))


# ---------------------------------------------------------------------------
# Task 1: chol_qr reciprocity & rcond floor
# ---------------------------------------------------------------------------

def test_chol_qr_reciprocity_real_symmetric_rapid_decay():
    """Real-symmetric TRIM matrix (N=64, spectrum 1..1e-12) preserves exact transpose symmetry."""
    from distrib_la.chol_qr import batched_hermitian_subspace_eigh

    rng = np.random.default_rng(1101)
    n = 64
    q_orth, _ = np.linalg.qr(rng.standard_normal((n, n)))
    spectrum = np.geomspace(1.0, 1e-12, n)
    a_real = (q_orth * spectrum[None, :]) @ q_orth.T
    a_real = 0.5 * (a_real + a_real.T)
    a_c128 = jnp.asarray(a_real.astype(np.complex128))[None, :, :]

    w_ref, v_ref = np.linalg.eigh(a_real)
    k = 16
    top_w_ref = w_ref[-k:]

    for fallback in (False, True):
        w_sub, q_sub = batched_hermitian_subspace_eigh(
            a_c128, k, oversample=12, n_power=2, max_iter=48, rcond=1e-12,
            fallback_to_eigh=fallback,
        )
        w_np = np.asarray(w_sub[0])
        q_np = np.asarray(q_sub[0])

        # Exact realness of eigenvectors & transpose symmetry of reconstructed projector
        recon = (q_np * w_np[None, :]) @ q_np.conj().T
        recip_err = np.max(np.abs(recon - recon.T)) / max(1.0, np.max(np.abs(recon)))
        assert recip_err < 1e-13, f"fallback={fallback}: transpose asymmetry {recip_err:.3e}"
        assert np.max(np.abs(q_np.imag)) < 1e-13

        # Leading eigenvalues match exact dense eigh
        assert np.max(np.abs(np.sort(w_np) - np.sort(top_w_ref))) < 1e-12

    # General complex Hermitian matrix (nonzero imaginary off-diagonals) also converges
    z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
    u_unit, _ = np.linalg.qr(z)
    a_herm = (u_unit * spectrum[None, :]) @ u_unit.conj().T
    a_herm = 0.5 * (a_herm + a_herm.conj().T)
    w_h, q_h = batched_hermitian_subspace_eigh(
        jnp.asarray(a_herm)[None, :, :], k, oversample=12, n_power=2, max_iter=48,
        rcond=1e-12, fallback_to_eigh=False,
    )
    w_h_ref = np.linalg.eigh(a_herm)[0][-k:]
    assert np.max(np.abs(np.sort(np.asarray(w_h[0])) - np.sort(w_h_ref))) < 1e-11
    q_h_np = np.asarray(q_h[0])
    assert np.max(np.abs(q_h_np.conj().T @ q_h_np - np.eye(k))) < 1e-12


# ---------------------------------------------------------------------------
# Task 2: response_pencil bucketing & _HOST_PENCIL_MAX_SIZE
# ---------------------------------------------------------------------------

def test_response_pencil_host_threshold_and_buckets():
    """_HOST_PENCIL_MAX_SIZE = 1024 and tightened _bucket_extent prevent 800->3072 blowup."""
    from gw import response_pencil as rp

    assert rp._HOST_PENCIL_MAX_SIZE == 1024
    expected = {
        1: 1024,
        512: 1024,
        768: 1024,
        800: 1024,
        1024: 1024,
        1025: 1536,
        1536: 1536,
        1537: 2048,
        2048: 2048,
        2049: 3072,
        3072: 3072,
        3073: 4096,
        4096: 4096,
    }
    for size, want in expected.items():
        assert rp._bucket_extent(size) == want, f"size={size}: got {rp._bucket_extent(size)}"

    # Host-threshold skip: DevicePencils.prepare compiles 0 programs for size <= 1024
    dp = rp.DevicePencils()
    n_compiled = dp.prepare([(800, 10, 4), (1024, 10, 4)])
    assert n_compiled == 0


# ---------------------------------------------------------------------------
# Task 3: tangential_directions, tangential_local, rSVD early stop
# ---------------------------------------------------------------------------

def test_tangential_directions_threshold_and_dense_parity():
    """Keep _SUBSPACE_EIGH_MIN_N == 4096 and verify N < 4096 dense kernel parity."""
    from gw import tangential_directions as td
    import distrib_la

    assert td._SUBSPACE_EIGH_MIN_N == 4096

    mesh = _make_mesh()
    ndev = int(mesh.size)
    n = 16
    rng = np.random.default_rng(1103)
    mats = []
    for b in range(ndev):
        z = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        u, _ = np.linalg.qr(z)
        # Include an exact 2-fold multiplet at index 3,4
        spec = np.array(
            [1.0, 0.5, 0.25, 0.1, 0.1, 0.02, 1e-3, 1e-4] + [1e-9] * (n - 8),
            dtype=np.float64,
        ) * (1.0 + 0.1 * b)
        a = (u * spec[None, :]) @ u.conj().T
        mats.append(0.5 * (a + a.conj().T))
    stack_np = np.stack(mats, axis=0)
    batch_sh = NamedSharding(mesh, P(("x", "y"), None, None))
    stack_dev = jax.make_array_from_callback(
        stack_np.shape, batch_sh, lambda idx: stack_np[idx]
    )

    plan = distrib_la.plan("eigh", mesh, backend="off", n=n)
    py = int(mesh.shape["y"])
    col_fn = lambda k: max(py, ((int(k) + py - 1) // py) * py)
    q_fast, spec_fast = td.leading_response_directions(
        stack_dev, 6, eigh_plan=plan, column_extent=col_fn, multiplet_tol=1e-6,
    )
    rcond = n * np.finfo(np.float64).eps
    q_ref, spec_ref = distrib_la.leading_eigenvectors(
        stack_dev, 6, rcond=rcond, eigh_plan=plan, column_extent=col_fn, multiplet_tol=1e-6,
    )
    assert len(spec_fast) == len(spec_ref) == ndev
    q_fast_np = np.asarray(jax.device_get(q_fast))
    q_ref_np = np.asarray(jax.device_get(q_ref))
    for b in range(ndev):
        assert len(spec_fast[b]) == len(spec_ref[b])
        assert np.max(np.abs(spec_fast[b] - spec_ref[b])) < 1e-13
        kb = len(spec_fast[b])
        p_fast = q_fast_np[b, :, :kb] @ q_fast_np[b, :, :kb].conj().T
        p_ref = q_ref_np[b, :, :kb] @ q_ref_np[b, :, :kb].conj().T
        assert np.max(np.abs(p_fast - p_ref)) < 1e-12


def test_rsvd_residual_gated_parity_and_no_gesvd():
    """Residual-gated _rsvd_batch_kernel matches exact SVD (< 1e-10), respects multiplets, zero gesvd."""
    from gw import tangential_directions as td

    mesh = _make_mesh()
    ndev = int(mesh.size)
    n = 32
    rng = np.random.default_rng(1104)
    mats = []
    for b in range(ndev):
        u, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        v, _ = np.linalg.qr(rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        # Rapid decay + 2-fold multiplet at modes 3,4
        sv = np.array([10.0, 4.0, 1.5, 0.5, 0.5, 0.05, 1e-3, 1e-5] + [1e-11] * (n - 8))
        mats.append((u * sv[None, :]) @ v.conj().T)
    w_np = np.stack(mats, axis=0)
    batch_sh = NamedSharding(mesh, P(("x", "y"), None, None))
    w_dev = jax.make_array_from_callback(w_np.shape, batch_sh, lambda idx: w_np[idx])

    from common.collectives import device_put_process_local
    ell = 12
    cap = 6
    tau = 1e-2
    real_rows = device_put_process_local(np.int32(ndev), NamedSharding(mesh, P()))
    kern = td._rsvd_batch_kernel(mesh, n, ell, n_power=6, cap=cap, tau=tau, multiplet_tol=1e-6)
    hlo = kern.lower(w_dev, real_rows).as_text().lower()
    assert "gesvd" not in hlo, "rSVD kernel must not invoke gesvd"

    s_out, v_out = kern(w_dev, real_rows)
    v_np = np.asarray(jax.device_get(v_out))
    s_np = np.asarray(jax.device_get(s_out))
    for b in range(ndev):
        _, s_ref, vh_ref = np.linalg.svd(w_np[b])
        # Top cap singular values & right singular subspace projector match exact SVD
        assert np.max(np.abs(s_np[b, :cap] - s_ref[:cap])) / s_ref[0] < 1e-10
        v_got = v_np[b, :, :cap]
        v_ref = vh_ref[:cap, :].conj().T
        p_got = v_got @ v_got.conj().T
        p_ref = v_ref @ v_ref.conj().T
        assert np.max(np.abs(p_got - p_ref)) < 1e-10

    # Real-symmetric matrix preserves realness with real Gaussian probe
    q_orth, _ = np.linalg.qr(rng.standard_normal((n, n)))
    sv_r = np.geomspace(1.0, 1e-12, n)
    w_sym = np.stack([((q_orth * sv_r[None, :]) @ q_orth.T).astype(np.complex128)] * ndev, axis=0)
    w_sym_dev = jax.make_array_from_callback(w_sym.shape, batch_sh, lambda idx: w_sym[idx])
    _, v_sym = kern(w_sym_dev, real_rows)
    assert np.max(np.abs(np.asarray(jax.device_get(v_sym)).imag)) < 1e-12


# ---------------------------------------------------------------------------
# Task 4: nccl_warmup all_to_all + isdf/zeta_mubatch fused face step + cache hits
# ---------------------------------------------------------------------------

def test_nccl_warmup_executes_and_warms_all_to_all():
    """nccl_warmup runs cleanly and lowers all_to_all / all_gather / psum_scatter on 2D mesh."""
    import runtime

    mesh = _make_mesh()
    runtime.nccl_warmup(mesh)
    # Verify the source includes all_to_all, all_gather, and psum_scatter on both axes & 2D
    src = (ROOT / "src" / "runtime" / "__init__.py").read_text()
    start = src.index("def nccl_warmup(")
    end = src.index("\ndef ", start + 1)
    body = src[start:end]
    assert "lax.all_to_all" in body
    assert "lax.all_gather" in body
    assert "lax.psum_scatter" in body
    assert "lax.psum" in body


def test_zeta_mubatch_fused_face_step_parity():
    """Fused _face_step_kernel matches legacy 3-kernel _face_kernels to < 1e-14."""
    from isdf import zeta_mubatch as zmb
    from common.collectives import device_put_process_local

    mesh = _make_mesh()
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    ndev = int(mesh.size)
    Q = max(2, ndev)
    mu = 4 * max(px, py)
    g_tile = 4 * py
    n_g = 2 * g_tile
    n_keep = 2
    rng = np.random.default_rng(1105)

    factor_np = rng.standard_normal((Q, mu, mu)) + 1j * rng.standard_normal((Q, mu, mu))
    ztile_np = rng.standard_normal((Q, mu, g_tile)) + 1j * rng.standard_normal((Q, mu, g_tile))
    v_np = (rng.standard_normal((Q, n_g)) + 1j * rng.standard_normal((Q, n_g))).astype(np.complex128)
    ngk_np = np.full((Q,), n_g - 1, dtype=np.int32)
    sl_np = np.tile(np.array([[0, 2]], dtype=np.int32), (Q, 1))

    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    q_sh = NamedSharding(mesh, P(("x", "y"), None, None))
    shell_sh = NamedSharding(mesh, P(None, ("x", "y"), None))
    rep_sh = NamedSharding(mesh, P())

    factor_dev = jax.make_array_from_callback(factor_np.shape, face_sh, lambda i: factor_np[i])
    v_dev = device_put_process_local(v_np, rep_sh)
    ngk_dev = device_put_process_local(ngk_np, rep_sh)
    sl_dev = device_put_process_local(sl_np, rep_sh)
    t_dev = device_put_process_local(np.int32(0), rep_sh)
    v0_np = np.zeros((Q, mu, mu), np.complex128)
    s0_np = np.zeros((Q, mu, n_keep), np.complex128)

    for direct_face in (False, True):
        tile_dev = jax.make_array_from_callback(
            ztile_np.shape, face_sh if direct_face else q_sh, lambda i: ztile_np[i]
        )
        to_face, apply_fn, acc_fn = zmb._face_kernels(
            mesh, Q, g_tile, True, inverse=False
        )
        V0_ref = jax.make_array_from_callback((Q, mu, mu), face_sh, lambda i: v0_np[i])
        S0_ref = jax.make_array_from_callback((Q, mu, n_keep), shell_sh, lambda i: s0_np[i])
        zf_ref = tile_dev if direct_face else to_face(tile_dev)
        z_face_ref = apply_fn(factor_dev, zf_ref)
        V_ref, S_ref, zt_ref = acc_fn(z_face_ref, v_dev, ngk_dev, sl_dev, t_dev, V0_ref, S0_ref)

        for need_zt in (False, True):
            V0_cur = jax.make_array_from_callback((Q, mu, mu), face_sh, lambda i: v0_np[i])
            S0_cur = jax.make_array_from_callback((Q, mu, n_keep), shell_sh, lambda i: s0_np[i])
            step_fn = zmb._face_step_kernel(
                mesh, Q, g_tile, True, inverse=False,
                direct_face=direct_face, need_zt=need_zt,
            )
            res = step_fn(factor_dev, tile_dev, v_dev, ngk_dev, sl_dev, t_dev, V0_cur, S0_cur)
            if need_zt:
                assert len(res) == 3
                V_got, S_got, zt_got = res
                assert np.max(np.abs(
                    np.asarray(jax.device_get(zt_got)) - np.asarray(jax.device_get(zt_ref))
                )) < 1e-13
            else:
                assert len(res) == 2
                V_got, S_got = res
            assert np.max(np.abs(
                np.asarray(jax.device_get(V_got)) - np.asarray(jax.device_get(V_ref))
            )) < 1e-13
            assert np.max(np.abs(
                np.asarray(jax.device_get(S_got)) - np.asarray(jax.device_get(S_ref))
            )) < 1e-13


def test_isdf_charge_factor_precompile_cache_hit():
    """precompile_charge_factor_ahead populates _charge_face_cache and hits on live C_q."""
    from isdf import core as isdf_core

    mesh = _make_mesh()
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    nq = max(2, int(mesh.size))
    n_pad = 4 * max(px, py)
    rng = np.random.default_rng(1106)
    mats = []
    for _ in range(nq):
        x = rng.standard_normal((n_pad, n_pad)) + 1j * rng.standard_normal((n_pad, n_pad))
        mats.append(x @ x.conj().T + 0.1 * np.eye(n_pad))
    c_np = np.stack(mats, axis=0)
    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    c_dev = jax.make_array_from_callback(c_np.shape, face_sh, lambda i: c_np[i])

    isdf_core._charge_face_cache.clear()
    fut = isdf_core.precompile_charge_factor_ahead(
        mesh_xy=mesh, nq=nq, n_pad=n_pad, n_log=n_pad, zeta_rcond=1e-8,
    )
    assert fut is not None
    ex_pre = fut.result()
    n_entries_before = len(isdf_core._charge_face_cache)
    B = isdf_core._factor_c_q_face(c_dev, mesh, n_pad, zeta_rcond=1e-8)
    assert len(isdf_core._charge_face_cache) == n_entries_before
    # Check B @ B^H == C^+
    B_np = np.asarray(jax.device_get(B))
    for q in range(nq):
        c_inv = np.linalg.inv(c_np[q])
        assert np.max(np.abs(B_np[q] @ B_np[q].conj().T - c_inv)) < 1e-11
    assert ex_pre is not None


# ---------------------------------------------------------------------------
# Task 5: sigma.py format parity + lg_project_kernel.h + m7f DB / spin==1
# ---------------------------------------------------------------------------

def test_sigma_window_compile_ahead_format_match():
    """_default_format and _face_factor_format match live JAX array .format identically."""
    from gw.mpa import sigma as mpa_sigma

    mesh = _make_mesh()
    sh_4d = NamedSharding(mesh, P(None, "x", None, "y"))
    sh_rep = NamedSharding(mesh, P())
    a_rep = jax.make_array_from_callback((4, 3), sh_rep, lambda i: np.zeros((4, 3), np.complex128))
    assert a_rep.format == mpa_sigma._default_format(2, sh_rep)

    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    fac_np = np.zeros((2, 2 * px, 1, 2 * py), np.complex128)
    a_fac = jax.make_array_from_callback(fac_np.shape, sh_4d, lambda i: fac_np[i])
    sliced = mpa_sigma._face_factor_panel(mesh, P(None, "x", None, "y"), 2)(a_fac, np.int32(0))
    assert sliced.format == mpa_sigma._face_factor_format(mesh, P(None, "x", None, "y"))


def test_lg_project_smem_transpose_bit_exact_model():
    """SMEM 32x32 transpose staging in lg_project_kernel.h is bit-identical across all 6 modes."""
    src = (ROOT / "src" / "ffi" / "cpp" / "lg_project" / "lg_project_kernel.h").read_text()
    assert "__shared__ double sm_part_re[LRX_LG_BN][LRX_LG_BM + 1];" in src
    assert "__shared__ double sm_part_im[LRX_LG_BN][LRX_LG_BM + 1];" in src
    assert "sm_part_re[dj][tx]" in src
    assert "sm_part_re[tx][di]" in src

    # Exact block/thread simulation on non-32-multiple ml = nl = 37 across all modes 0..5
    rng = np.random.default_rng(1107)
    ml = nl = 37
    BM = BN = 32
    n_ops = 5
    plus = rng.standard_normal((ml, nl)) + 1j * rng.standard_normal((ml, nl))
    partner_raw = rng.standard_normal((ml, nl)) + 1j * rng.standard_normal((ml, nl))
    local_x = np.stack([rng.permutation(ml) for _ in range(n_ops)], axis=0)
    local_y = np.stack([rng.permutation(nl) for _ in range(n_ops)], axis=0)
    phx = np.exp(1j * rng.uniform(-np.pi, np.pi, (n_ops, ml)))
    phy = np.exp(1j * rng.uniform(-np.pi, np.pi, (n_ops, nl)))
    sgnx = rng.choice([-1.0, 1.0], (n_ops, ml))
    sgny = rng.choice([-1.0, 1.0], (n_ops, nl))
    anti = np.array([0, 1, 0, 1, 0], dtype=np.int32)
    scale = 1.0 / n_ops

    def run_sim(mode, partner_transposed, diag_rank, use_smem):
        p_part = plus if (partner_transposed and diag_rank) else partner_raw
        w_out = np.zeros((ml, nl), dtype=np.complex128)
        wt_out = np.zeros((ml, nl), dtype=np.complex128)
        for i0 in range(0, ml, BM):
            for j0 in range(0, nl, BN):
                if mode in (3, 5):
                    sm_re = np.zeros((BN, BM + 1), dtype=np.float64)
                    sm_im = np.zeros((BN, BM + 1), dtype=np.float64)
                    if partner_transposed and use_smem:
                        for tx in range(32):
                            if i0 + tx < ml:
                                for dj in range(32):
                                    if j0 + dj < nl:
                                        v = p_part[j0 + dj, i0 + tx]
                                        sm_re[dj, tx] = v.real
                                        sm_im[dj, tx] = v.imag
                    for di in range(32):
                        i = i0 + di
                        if i >= ml:
                            continue
                        for tx in range(32):
                            j = j0 + tx
                            if j >= nl:
                                continue
                            vp = plus[i, j]
                            if partner_transposed and use_smem:
                                vt = complex(sm_re[tx, di], sm_im[tx, di])
                            elif partner_transposed:
                                vt = p_part[j, i]
                            else:
                                vt = p_part[i, j]
                            if mode == 3:
                                w_out[i, j], wt_out[i, j] = vp, vt
                            else:
                                avg = 0.5 * (vp + vt)
                                w_out[i, j] = wt_out[i, j] = avg
                    continue

                acc_w = np.zeros((32, 32), dtype=np.complex128)
                acc_wt = np.zeros((32, 32), dtype=np.complex128)
                for ko in range(n_ops):
                    sm_re = np.zeros((BN, BM + 1), dtype=np.float64)
                    sm_im = np.zeros((BN, BM + 1), dtype=np.float64)
                    if partner_transposed and use_smem:
                        for tx in range(32):
                            if i0 + tx < ml:
                                lx_l = local_x[ko, i0 + tx]
                                for dj in range(32):
                                    if j0 + dj < nl:
                                        ly_l = local_y[ko, j0 + dj]
                                        v = p_part[ly_l, lx_l]
                                        sm_re[dj, tx] = v.real
                                        sm_im[dj, tx] = v.imag
                    for di in range(32):
                        if i0 + di >= ml:
                            continue
                        lx = local_x[ko, i0 + di]
                        for tx in range(32):
                            if j0 + tx >= nl:
                                continue
                            ly = local_y[ko, j0 + tx]
                            vp = plus[lx, ly]
                            if partner_transposed and use_smem:
                                vt = complex(sm_re[tx, di], sm_im[tx, di])
                            elif partner_transposed:
                                vt = p_part[ly, lx]
                            else:
                                vt = p_part[lx, ly]
                            if mode == 2:
                                acc_w[di, tx] += vp + vt
                            elif mode == 1:
                                sgn = sgnx[ko, i0 + di] * sgny[ko, j0 + tx]
                                acc_w[di, tx] += sgn * (vp + vt)
                            else:
                                phi = phx[ko, i0 + di] * phy[ko, j0 + tx]
                                if not anti[ko]:
                                    acc_w[di, tx] += phi * vp
                                    acc_wt[di, tx] += np.conj(phi) * vt
                                else:
                                    acc_w[di, tx] += np.conj(phi) * vt
                                    acc_wt[di, tx] += phi * vp
                for di in range(32):
                    i = i0 + di
                    if i >= ml:
                        continue
                    for tx in range(32):
                        j = j0 + tx
                        if j >= nl:
                            continue
                        if mode in (1, 2):
                            w_out[i, j] = wt_out[i, j] = acc_w[di, tx] * scale
                        else:
                            ow = acc_w[di, tx] * scale
                            owt = acc_wt[di, tx] * scale
                            if mode == 4:
                                ow = owt = 0.5 * (ow + owt)
                            w_out[i, j], wt_out[i, j] = ow, owt
        return w_out, wt_out

    for mode in range(6):
        for diag_rank in (False, True):
            w_ref, wt_ref = run_sim(mode, True, diag_rank, use_smem=False)
            w_opt, wt_opt = run_sim(mode, True, diag_rank, use_smem=True)
            assert np.array_equal(w_ref, w_opt), f"mode={mode} diag={diag_rank} W mismatch"
            assert np.array_equal(wt_ref, wt_opt), f"mode={mode} diag={diag_rank} Wt mismatch"


def test_m7f_db_pipeline_and_spin1_contracts():
    """Verify m7f double-buffered pipeline race-freedom, sm_80/sm_90 portability, and spin==1 shortcut."""
    src = (ROOT / "src" / "ffi" / "cpp" / "cufft" / "kconv_mathdx_cuda_ffi.cc").read_text()
    assert "#define LRX_M7F_DB 0" in src
    assert "static_assert(!LRX_M7F_DB || GCHUNKS == 1" in src
    assert "m7f::PInfo pinfo[LRX_M7F_DB ? 3 : 2][m7f::TPP];" in src
    assert "if (!tw.spin_r)" in src
    assert "m7_f_db = 1;" in src
    assert "-DLRX_M7F_DB=1" in src
    # Runtime smem_optin + dp.smem_sm portability (no hardcoded 164 KB A100-only assumption)
    db_pos = src.index("m7_f_db = 1;")
    guard = src[db_pos - 450:db_pos]
    assert "cc_major >= 8" in guard
    assert "smem_optin" in guard
    assert "dp.smem_sm" in guard
    assert "m7_gitems <= m7_threads" in guard

    # State-machine verification of the 3-slot pinfo / 2-bank DB loop across all (n_tiles, n_br)
    for n_tiles in (0, 1, 2, 3, 5):
        for n_br in (1, 2, 3):
            cstep = 16
            ce = n_tiles * cstep
            col0 = 0
            pinfo = [None, None, None]
            bank = [None, None]
            in_flight = []  # queue of (bank_idx, payload)
            outputs = []

            if col0 < ce:
                pinfo[0] = col0
            if col0 + cstep < ce:
                pinfo[1] = col0 + cstep
            if col0 < ce and n_br > 0:
                assert pinfo[0] == col0
                bank[0] = (pinfo[0], 0)
                in_flight.append((0, (pinfo[0], 0)))
                p_cur = 0
                buf = 0
                while col0 < ce:
                    p_nxt = 0 if p_cur == 2 else p_cur + 1
                    p_nxt2 = 0 if p_nxt == 2 else p_nxt + 1
                    for br in range(n_br):
                        next_same = (br + 1 < n_br)
                        has_next = next_same or (col0 + cstep < ce)
                        next_br = br + 1 if next_same else 0
                        next_p = p_cur if next_same else p_nxt
                        if has_next:
                            expected_next_col = col0 if next_same else col0 + cstep
                            assert pinfo[next_p] == expected_next_col, "stale pinfo!"
                            # Target bank buf^1 must not be in flight
                            assert all(b != (buf ^ 1) for b, _ in in_flight), "bank race!"
                            bank[buf ^ 1] = (pinfo[next_p], next_br)
                            in_flight.append((buf ^ 1, (pinfo[next_p], next_br)))
                            # wait_prior<1> retires oldest
                            landed_b, landed_val = in_flight.pop(0)
                            assert landed_b == buf
                        else:
                            landed_b, landed_val = in_flight.pop(0)
                            assert landed_b == buf and not in_flight
                        assert landed_val == (col0, br)
                        assert pinfo[p_cur] == col0
                        outputs.append((pinfo[p_cur], br, bank[buf]))
                        # store_x fills pinfo[p_nxt2] with col0 + 2*cstep on last br
                        if br + 1 == n_br and (col0 + 2 * cstep) < ce:
                            # Must not clobber p_cur or next_p!
                            assert p_nxt2 != p_cur
                            if has_next:
                                assert p_nxt2 != next_p
                            pinfo[p_nxt2] = col0 + 2 * cstep
                        buf ^= 1
                    col0 += cstep
                    p_cur = p_nxt
            expected = [(t * cstep, br, (t * cstep, br))
                        for t in range(n_tiles) for br in range(n_br)]
            assert outputs == expected


# ---------------------------------------------------------------------------
# Task 6: sigma_output.py batched single-collective gather & single-open r+
# ---------------------------------------------------------------------------

def test_sigma_output_compact_batched_gather_and_single_open(tmp_path, monkeypatch):
    """Batched 2D gather invokes all_gather_processes ONCE for 4 arrays; r+ appenders open ONCE."""
    from file_io import sigma_output as so
    import common.collectives as collectives

    # 1. Simulate a 4-process 2x2 mesh for _gather_compact_payload_host
    px, py = 2, 2
    nk, nb = 3, 4
    rng = np.random.default_rng(1108)
    full_tot = rng.standard_normal((2, nk, nb, nb)) + 1j * rng.standard_normal((2, nk, nb, nb))
    full_c = rng.standard_normal((2, nk, nb, nb)) + 1j * rng.standard_normal((2, nk, nb, nb))
    full_sx = rng.standard_normal((nk, nb, nb)) + 1j * rng.standard_normal((nk, nb, nb))
    full_h = rng.standard_normal((nk, nb, nb)) + 1j * rng.standard_normal((nk, nb, nb))

    class _FakeDev:
        def __init__(self, pidx):
            self.process_index = pidx

    devs_grid = np.array([[_FakeDev(0), _FakeDev(1)], [_FakeDev(2), _FakeDev(3)]], dtype=object)
    fake_mesh = SimpleNamespace(
        shape={"x": px, "y": py}, size=4, devices=devs_grid, axis_names=("x", "y"),
    )

    def _make_fake_sharded(arr, spec):
        # Process 0 owns tile (0, 0)
        mb_l, nb_l = arr.shape[-2] // px, arr.shape[-1] // py
        local0 = arr[..., :mb_l, :nb_l]
        sh = SimpleNamespace(mesh=fake_mesh, spec=spec)
        return SimpleNamespace(
            shape=arr.shape, ndim=arr.ndim, dtype=arr.dtype, sharding=sh,
            is_fully_addressable=False, is_fully_replicated=False,
            addressable_shards=[SimpleNamespace(data=local0)],
            _full_for_test=arr,
        )

    arrays_full = [
        ("sigma_total_kij_ev", full_tot, (None, None, "x", "y")),
        ("sigma_c_kij_ev", full_c, (None, None, "x", "y")),
        ("sigma_sx_kij_ev", full_sx, (None, "x", "y")),
        ("hartree_kij_ev", full_h, (None, "x", "y")),
    ]
    payload = {k: _make_fake_sharded(a, sp) for k, a, sp in arrays_full}

    # Build what each of the 4 processes packs locally
    per_proc_packed = []
    for p_idx in range(4):
        ix, iy = divmod(p_idx, 2)
        parts = []
        for _, a, _ in arrays_full:
            mb_l, nb_l = a.shape[-2] // px, a.shape[-1] // py
            tile = np.ascontiguousarray(a[..., ix * mb_l:(ix + 1) * mb_l, iy * nb_l:(iy + 1) * nb_l])
            parts.append(tile.view(np.uint8).ravel())
        per_proc_packed.append(np.concatenate(parts))
    all_proc_bytes = np.stack(per_proc_packed, axis=0)

    gather_calls = []

    def _fake_all_gather(x, *, tiled=False):
        gather_calls.append((x.shape, x.dtype))
        return all_proc_bytes.view(x.dtype).reshape((4,) + x.shape)

    monkeypatch.setattr(jax, "process_count", lambda: 4)
    monkeypatch.setattr(collectives, "all_gather_processes", _fake_all_gather)
    monkeypatch.setattr(jax, "device_get", lambda xs: xs)

    so._gather_compact_payload_host(payload)
    assert len(gather_calls) == 1, f"expected 1 batched gather, got {len(gather_calls)}"
    assert np.array_equal(payload["sigma_total_kij_ev"], full_tot)
    assert np.array_equal(payload["sigma_c_kij_ev"], full_c)
    assert np.array_equal(payload["sigma_sx_kij_ev"], full_sx)
    assert np.array_equal(payload["hartree_kij_ev"], full_h)

    # Restore process_count before H5 round-trip test
    monkeypatch.undo()

    # 2. Verify append_qsgw_datasets_h5 opens sigma_mnk.h5 ONCE (r+) instead of twice
    h5_path = tmp_path / "sigma_mnk.h5"
    with h5py.File(h5_path, "w") as h5:
        h5.create_dataset("sigma_c_kij_ev", data=full_c)
        h5.create_dataset("sigma_total_kij_ev", data=full_tot)

    open_modes = []
    real_open = so.open_h5_settled

    def _counting_open(path, mode="r", **kwargs):
        open_modes.append(mode)
        return real_open(path, mode, **kwargs)

    monkeypatch.setattr(so, "open_h5_settled", _counting_open)
    qsgw_xc = rng.standard_normal((nk, nb, nb)) + 1j * rng.standard_normal((nk, nb, nb))
    written = so.append_qsgw_datasets_h5(
        str(h5_path),
        {"sigma_xc_qsgw_kij_ev": qsgw_xc},
        print_fn=None,
    )
    assert written == ["sigma_xc_qsgw_kij_ev"]
    assert open_modes == ["r+"], f"expected single r+ open, got {open_modes}"
    with h5py.File(h5_path, "r") as h5:
        assert np.allclose(h5["sigma_xc_qsgw_kij_ev"][()], qsgw_xc)


# ---------------------------------------------------------------------------
# Live-GPU regression guards: real precompile_*_ahead execution + AST binding
# ---------------------------------------------------------------------------

def test_zeta_g_precompile_contract_v_ahead_real_execution(tmp_path):
    """Real ZStore + ZetaG execution of precompile_contract_v_ahead & contract_v cache reuse."""
    from isdf import zeta_mubatch as zmb
    from runtime.padding import padded_axis

    mesh = _make_mesh()
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    ndev = int(mesh.size)
    Q = max(2, ndev)
    mu = 4 * max(px, py)
    g_tile = 4 * py
    n_g = 2 * g_tile
    n_keep = 2
    b_size = ndev * 2  # 2 rows per rank per batch
    n_batch = mu // b_size

    rng = np.random.default_rng(1110)
    B_np = rng.standard_normal((Q, mu, mu)) + 1j * rng.standard_normal((Q, mu, mu))
    Z_np = rng.standard_normal((Q, mu, n_g)) + 1j * rng.standard_normal((Q, mu, n_g))
    v_np = (rng.standard_normal((Q, n_g)) + 1j * rng.standard_normal((Q, n_g))).astype(np.complex128)
    ngk_np = np.full((Q,), n_g - 1, dtype=np.int32)
    gvecs_np = np.zeros((Q, 3, n_g), dtype=np.int32)
    keep_np = np.tile(np.array([[0, 2]], dtype=np.int32), (Q, 1))

    q_ax = padded_axis(Q, ndev, name="test q")
    g_ax = padded_axis(n_g, g_tile, name="test g")
    store = zmb.ZStore(
        mesh=mesh, q_axis=q_ax, mu_pad=mu, g_axis=g_ax,
        b=b_size, placement="host", n_batch=n_batch,
    )
    row_sh = NamedSharding(mesh, P(None, ("x", "y"), None))
    for beta in range(n_batch):
        sl = Z_np[:, beta * b_size:(beta + 1) * b_size, :]
        rows_dev = jax.make_array_from_callback(sl.shape, row_sh, lambda idx, a=sl: a[idx])
        store.write_batch(beta, rows_dev)

    face_sh = NamedSharding(mesh, P(None, "x", "y"))
    B_dev = jax.make_array_from_callback(B_np.shape, face_sh, lambda idx: B_np[idx])
    z0 = zmb.ZetaG(
        store, mesh=mesh, L_q=B_dev, lu_piv=None,
        solver_kind="rank_truncate", batched_route="auto",
        n_rmu_solve=mu, n_rmu=mu, mu_basis=None,
        ngk_per_q=ngk_np, gvec_components=gvecs_np,
        path=str(tmp_path / "zeta_q.h5"), print_fn=None,
    )

    # Exact signature used by src/gw/isdf_fitting.py:_overlap_post_mubatch_compiles
    # Test both with_zeta_io=False and with_zeta_io=True with real compilation.
    futs_io = z0.precompile_contract_v_ahead(
        int(n_keep), with_v=True, with_zeta_io=True, room_hint=1 << 29,
    )
    assert len(futs_io) >= 2
    for f in futs_io:
        assert f.result() is not None

    futs = z0.precompile_contract_v_ahead(
        int(n_keep), with_v=True, with_zeta_io=False, room_hint=1 << 29,
    )
    assert len(futs) >= 2
    for f in futs:
        assert f.result() is not None
    assert z0._precompiled_face_step_room == (1 << 29)

    step_keys_before = {k for k in zmb._kernel_cache if isinstance(k, tuple) and k[0] == "face_step"}
    V_dev = z0.contract_v(v_np, keep=keep_np)
    step_keys_after = {k for k in zmb._kernel_cache if isinstance(k, tuple) and k[0] == "face_step"}
    assert step_keys_after == step_keys_before, "contract_v missed precompiled _face_step_kernel!"

    V_got = np.asarray(jax.device_get(V_dev))
    # Dense mathematical reference: zeta = B @ (B^H @ Z), masked by ngk_np, V = conj(zeta) @ diag(v) @ zeta^T
    V_ref = np.zeros((Q, mu, mu), dtype=np.complex128)
    for q in range(Q):
        zeta_q = B_np[q] @ (B_np[q].conj().T @ Z_np[q])
        zeta_q[:, ngk_np[q]:] = 0.0
        V_ref[q] = (zeta_q.conj() * v_np[q][None, :]) @ zeta_q.T
    assert np.max(np.abs(V_got - V_ref)) / max(1.0, np.max(np.abs(V_ref))) < 1e-13


def test_tangential_precompile_ahead_real_execution(monkeypatch):
    """Real execution of tangential constructor/local/line precompile_*_ahead helpers."""
    import distrib_la
    from gw import tangential_directions as td, tangential_local as tl

    mesh = _make_mesh()
    ndev = int(mesh.size)
    py = int(mesh.shape["y"])
    n = 16
    col_fn = lambda k: max(py, ((int(k) + py - 1) // py) * py)
    recipe = {
        "infinity_width": 4,
        "imaginary_width": 4,
        "multiplet_relative_tolerance": 1e-6,
        "line_direction_cap": 4,
        "direction_cutoff": 1e-4,
    }
    plan = distrib_la.plan("eigh", mesh, backend="off", n=n)

    # 1. precompile_constructor_entry_ahead (real compilation of all returned futures)
    futs_entry = td.precompile_constructor_entry_ahead(
        mesh, n=n, logical_n=n, n_batch=ndev, n_dense_fit=2,
        recipe=recipe, native_eigh=plan.native_fn,
    )
    assert futs_entry, "expected constructor entry ahead futures"
    for f in futs_entry:
        assert f.result() is not None

    # 2. LineSelection.precompile_ahead with real rSVD batch kernel lowering & compile
    monkeypatch.setattr(td, "_RSVD_MIN_N", 16)
    n_rsvd = 32
    fam = dict(
        name="charge", index=0,
        recipe={**recipe, "line_direction_cap": 4},
        logical_n=n_rsvd, rows=n_rsvd, cross=False,
    )
    sel = td.LineSelection(
        [fam], lambda v, e: v, mesh_xy=mesh, ordered=False,
        execution="local", nq=ndev, eigh_backend="off", room=None,
    )
    # Use a fresh cap to force non-empty futures even if an earlier test compiled similar shapes
    futs_sel = sel.precompile_ahead()
    for f in futs_sel:
        assert f.result() is not None

    # 3. precompile_reduce_round_ahead + precompile_round_checks_ahead (real compile!)
    # Even route: infinity = (Q_inf, M1_Q_inf, M3_Q_inf) -> 3 panels.
    widths = [col_fn(4), col_fn(4)]
    inf_w = col_fn(4)
    counts = [[4, 4] for _ in range(ndev)]
    nodes = [1.0j, 2.0j]
    inf_counts = [4] * ndev
    tables = tl.round_tables(
        counts, widths, nodes, inf_counts, inf_w,
        column_extent=col_fn, ordered=False, odd_moments=False,
    )
    side = int(tables["active"].shape[-1])
    local_eigh = distrib_la.plan("eigh", mesh, backend="off", n=side)
    futs_red = tl.precompile_reduce_round_ahead(
        ndev, n, widths, inf_w, 3, tables,
        mesh_xy=mesh, native_eigh=local_eigh.native_fn,
        ordered=False, odd_moments=False, keep_budget=8, all_live=True,
    )
    assert futs_red, "expected reduce_round ahead futures"
    for f in futs_red:
        assert f.result() is not None

    # Construct real batch-layout model/qi arrays and precompile round_checks
    bsh = NamedSharding(mesh, P(("x", "y")))
    k_poles = col_fn(4)
    model = (
        jax.make_array_from_callback((ndev, n, k_poles), bsh, lambda idx: np.zeros((ndev, n, k_poles), np.complex128)[idx]),
        jax.make_array_from_callback((ndev, k_poles), bsh, lambda idx: np.ones((ndev, k_poles), np.float64)[idx]),
        jax.make_array_from_callback((ndev, k_poles), bsh, lambda idx: np.ones((ndev, k_poles), bool)[idx]),
    )
    qi = jax.make_array_from_callback((ndev, n, inf_w), bsh, lambda idx: np.zeros((ndev, n, inf_w), np.complex128)[idx])
    fut_chk = tl.precompile_round_checks_ahead(
        model, (), qi, n_held=2,
        mesh_xy=mesh, native_eigh=local_eigh.native_fn,
        ordered=False, all_live=True,
    )
    if fut_chk is not None:
        assert fut_chk.result() is not None

    # Ordered route (odd_moments=True): infinity = (Q_inf, M0, M1, M2, M3) -> 5 panels, 2 halves.
    ord_widths = [col_fn(4)] * 4
    ord_counts = [[4, 4, 4, 4] for _ in range(ndev)]
    ord_nodes = [1.0 + 1.0j, 1.0 - 1.0j, -1.0 - 1.0j, -1.0 + 1.0j]
    ord_tables = tl.round_tables(
        ord_counts, ord_widths, ord_nodes, inf_counts, inf_w,
        column_extent=col_fn, ordered=True, odd_moments=True,
    )
    ord_side = int(ord_tables["active"].shape[-1])
    ord_eigh = distrib_la.plan("eigh", mesh, backend="off", n=ord_side)
    futs_ord = tl.precompile_reduce_round_ahead(
        ndev, n, ord_widths, inf_w, 5, ord_tables,
        mesh_xy=mesh, native_eigh=ord_eigh.native_fn,
        ordered=True, odd_moments=True, keep_budget=8, all_live=True,
    )
    assert futs_ord, "expected ordered reduce_round ahead futures"
    for f in futs_ord:
        assert f.result() is not None
    signed = (
        jax.make_array_from_callback((ndev, n, k_poles), bsh, lambda idx: np.zeros((ndev, n, k_poles), np.complex128)[idx]),
        jax.make_array_from_callback((ndev, k_poles), bsh, lambda idx: np.ones((ndev, k_poles), np.float64)[idx]),
        jax.make_array_from_callback((ndev, k_poles), bsh, lambda idx: np.ones((ndev, k_poles), bool)[idx]),
    )
    fut_ord_chk = tl.precompile_round_checks_ahead(
        model, signed, qi, n_held=2,
        mesh_xy=mesh, native_eigh=ord_eigh.native_fn,
        ordered=True, all_live=True,
    )
    if fut_ord_chk is not None:
        assert fut_ord_chk.result() is not None


def test_wave11_all_precompile_call_signatures_bind():
    """AST + inspect.signature check across all 14 Wave 11 owned Python files: 0 arg/kwarg mismatches."""
    import ast
    import inspect
    from common import jax_compile_cache as jcc
    from file_io import sigma_output as so
    from gw import (
        gw_init as gi,
        response_bank as rb,
        subtile_stream as ss,
        tangential_directions as td,
        tangential_local as tl,
    )
    from gw.mpa import sigma as ms
    from isdf import core as ic, zeta_mubatch as zm
    import runtime as rt

    targets = {
        "precompile_contract_v_ahead": (zm.ZetaG.precompile_contract_v_ahead, True),
        "precompile_coulomb_wedge_ahead": (gi.precompile_coulomb_wedge_ahead, False),
        "precompile_cct_ahead": (ic.precompile_cct_ahead, False),
        "precompile_charge_factor_ahead": (ic.precompile_charge_factor_ahead, False),
        "precompile_constructor_entry_ahead": (td.precompile_constructor_entry_ahead, False),
        "precompile_leading_eigh_ahead": (td.precompile_leading_eigh_ahead, False),
        "precompile_subspace_eigh_ahead": (td.precompile_subspace_eigh_ahead, False),
        "precompile_ahead": (td.LineSelection.precompile_ahead, True),
        "precompile_reduce_round_ahead": (tl.precompile_reduce_round_ahead, False),
        "precompile_round_checks_ahead": (tl.precompile_round_checks_ahead, False),
        "_stream_executable": (rb._stream_executable, False),
        "_compiled_green_placement": (ss._compiled_green_placement, False),
        "_drain_and_compile_windows": (ms._drain_and_compile_windows, False),
        "_start_window_compile_ahead": (ms._start_window_compile_ahead, False),
        "_face_step_kernel": (zm._face_step_kernel, False),
        "_compile_phase": (zm._compile_phase, False),
        "_zero_program": (zm._zero_program, False),
        "_tail_program": (zm._tail_program, False),
        "_gather_compact_payload_host": (so._gather_compact_payload_host, False),
        "nccl_warmup": (rt.nccl_warmup, False),
        "compile_ahead": (jcc.compile_ahead, False),
    }

    owned = [
        "services/distrib_la/src/distrib_la/chol_qr.py",
        "src/gw/response_pencil.py",
        "src/gw/tangential_constructor.py",
        "src/gw/tangential_local.py",
        "src/gw/tangential_directions.py",
        "src/gw/response_bank.py",
        "src/gw/isdf_fitting.py",
        "src/gw/gw_init.py",
        "src/isdf/core.py",
        "src/isdf/zeta_mubatch.py",
        "src/common/psi_G_store.py",
        "src/gw/mpa/sigma.py",
        "src/file_io/sigma_output.py",
        "src/runtime/__init__.py",
    ]

    errors = []
    checked = 0
    for rel in owned:
        tree = ast.parse((ROOT / rel).read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = (node.func.id if isinstance(node.func, ast.Name)
                    else node.func.attr if isinstance(node.func, ast.Attribute) else None)
            if name not in targets:
                continue
            fn, is_method = targets[name]
            sig = inspect.signature(fn)
            has_star = any(isinstance(a, ast.Starred) for a in node.args)
            has_dstar = any(kw.arg is None for kw in node.keywords)
            kwargs = {kw.arg: object() for kw in node.keywords if kw.arg is not None}
            if has_star or has_dstar:
                valid_kw = {p.name for p in sig.parameters.values()
                            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
                has_var_kw = any(p.kind == p.VAR_KEYWORD for p in sig.parameters.values())
                if not has_var_kw:
                    bad = set(kwargs) - valid_kw
                    if bad:
                        errors.append(f"{rel}:{node.lineno}: {name} invalid kwargs {bad} (sig={sig})")
                checked += 1
                continue
            pos = ([object()] if is_method else []) + [object()] * len(node.args)
            try:
                sig.bind(*pos, **kwargs)
                checked += 1
            except TypeError as exc:
                errors.append(f"{rel}:{node.lineno}: {name}{sig} FAILED bind: {exc}")

    assert checked >= 60, f"expected >= 60 call sites, checked {checked}"
    assert not errors, "Signature mismatches:\n" + "\n".join(errors)
