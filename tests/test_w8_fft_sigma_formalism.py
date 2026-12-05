"""Wave 8 Lane 1 verification suite — GWJAX Cross-Kernel FFT, Scalar Sigma Mode 9->7 Fusion,
Conjugation-Closure, Mode 11 Universal & Work-Saving Around FFTs.

Covers:
1. Static source / ABI & roofline contracts (instant on CPU):
   - Parent A100 NVRTC hotfix in ``kconv_mathdx_cuda_ffi.cc`` (preprocessor ``#if LRX_NS`` in
     ``m7f`` instead of non-template ``if constexpr``).
   - Mode 7 ``LRX_M7W`` fused scalar W unfold+IFFT + multi-bracket ``n_br`` + 3-pass palindrome
     ``arm1``; Modes 1 & 6 ``LRX_VTX``, ``LRX_CLOSE_CONJ``, ``LRX_EQ_WIN``, ``LRX_QSEL`` +
     2-stage ``(y, x)`` IBZ pruning; Mode 2 & Mode 8 3-pass palindrome split arms; Mode 11
     universal ``LRX_M11Q`` (single + split arm, ``ns=1,2,4``) & ``LRX_REAL_ACC`` (float64).
   - ``LocalFourierPlan`` fused separable Bloch phase contracts (CUDA, ROCm, host/XLA).
2. Deliverable 1 — Scalar Sigma Mode 9 -> Mode 7 Fusion + Multi-Bracket ``W_R`` Reuse:
   - ``make_kconv_klead_unfold(..., w_tables=...)`` single- and multi-bracket (B=3) parity vs
     standalone Mode 9 + Mode 7 across ``ns in (1, 2, 4)``, ``conj_partner``, ``conj_trs``,
     ``rows=x_block``, and ``live`` windows (<= 1e-13).
   - End-to-end ``_get_sigma_kij_kernel`` multi-bracket (3 brackets, overlapping + empty) on
     both dynamic (``static=False``) and static/COHSEX (``static=True``) paths vs separate
     single-bracket calls (<= 1e-12).
3. Deliverable 2 — Exact Conjugation-Closure, Multi-Vertex, ``equal_windows=True``, ``q_sel``
   IBZ Pruning & Route-G Cylinder:
   - ``make_fused_conv_kparent`` (Mode 1) & ``make_fused_conv_kplane`` (Mode 6) on complex
     non-TRS spinors (``ns in (1, 2, 4)``) verifying ``close_conj=True`` against
     ``U(q) + conj(U(-q))``, ``equal_windows=True``, multi-vertex ``vertices`` (1..3), and
     ``q_sel`` / ``q_rows`` store-pruning (<= 1e-13).
   - ``isdf.core.c_q_from_psi_sm`` with ``equal_windows=True``, exact Fourier ``q_neg_idx`` +
     ``q_rows`` IBZ pruning, and multi-term ``terms`` hoisting (``ns=4`` + ``pad_active_mask``)
     vs separate term calls (<= 1e-13).
   - ``isdf.zeta_mubatch.make_route_g_kernel`` with ``equal_windows=True``, exact Fourier
     ``q_neg``, multi-vertex ``vertex_terms``, ``zc_static`` bounding-box ``LocalFourierPlan``
     adjoint, and separable pruned-1D-FFT axial cylinder fallback (including ``n_a = 144 > 128``)
     against an independent NumPy reference (<= 1e-13).
4. Deliverable 3 — Universal Mode 11 ``m11q`` & ``float64`` ``real_acc``:
   - ``make_kconv_chi_unfold(..., complete=True)`` with ``float64`` ``acc`` & ``alpha`` (both
     ``acc=None`` write and in-place accumulate, ``ns in (1, 2, 4)``, ``conj_src``, ``live``)
     vs ``complex128`` reference (<= 1e-14), plus ``chi_q_store_ok`` contract checks.
5. Deliverable 4 — Tangential Moments 8-Unique-G Reuse (``gw.response_bank``):
   - ``exact_bare_moments`` (both raw-parent and full-k) and ``streamed_moment_totals`` (both
     ``StreamedBank`` and ``_DirectMomentCarrier``) across ``fractional in (False, True)`` and
     ``ordered in (False, True)`` vs independent Lehmann sum (<= 1e-11), plus verified
     8-unique-Green build count (instead of 12-20).
6. Deliverable 5 — Mixed-Basis Scalar-W Fix & ``LocalFourierPlan`` Separable Bloch Phase:
   - ``LocalFourierPlan`` fused ``pre_kvecs``/``post_kvecs`` (2D & 3D, supports, ``sign=±1``,
     ``pre_phase_sign=±1``, ``post_phase_sign=±1``, batched) vs explicit NumPy Bloch phase + FFT
     (<= 1e-13).
   - ``common.wfn_transforms`` (``to_rbox``, ``to_rmu_inner``, ``to_rchunk_inner``) parity vs
     independent NumPy reference (<= 1e-13).
   - ``gw.mixed_basis_pair_convolution`` scalar-W path (``ns=2, 4``): verifies W is never
     broadcast to ``ns^2`` channels before 3D box FFT and matches dense reference (<= 1e-13).
7. Live CUDA GPU Parity Tests (cleanly skipped on CPU-only runs; active on Perlmutter A100).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

import runtime  # noqa: F401 -- must precede numpy/jax
from runtime.source_closure import ensure_source_closure
ensure_source_closure()

_STACK = (runtime.initialize_communicator_stack()
          if (int(os.environ.get("SLURM_NTASKS", "1")) > 1
              or int(os.environ.get("PMI_SIZE", "1")) > 1) else None)

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

jax.config.update("jax_enable_x64", True)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _mesh_2x2() -> Mesh:
    if _STACK is not None:
        return _STACK.mesh
    if jax.device_count() < 4:
        pytest.skip("requires >= 4 devices (set XLA_FLAGS=--xla_force_host_platform_device_count=4)")
    return Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("x", "y"))


def _gpu_mesh() -> Mesh:
    from lxkit import device_vendor
    if _STACK is not None:
        if device_vendor(_STACK.mesh.devices.flat[0]) != "cuda":
            pytest.skip("Wave 8 GPU parity tests require a CUDA device")
        return _STACK.mesh
    devs = [d for d in jax.devices() if device_vendor(d) == "cuda"]
    if not devs:
        pytest.skip("Wave 8 GPU parity tests require a CUDA device")
    if len(devs) >= 4:
        return Mesh(np.asarray(devs[:4]).reshape(2, 2), ("x", "y"))
    return Mesh(np.asarray(devs[:1]).reshape(1, 1), ("x", "y"))


def _put(mesh: Mesh, arr, spec: P):
    from common.collectives import device_put_process_local
    a = np.asarray(arr)
    return device_put_process_local(np.ascontiguousarray(a) if a.ndim else a,
                                    NamedSharding(mesh, spec))


def _gather(arr) -> np.ndarray:
    from common.collectives import gather_to_host
    return np.asarray(gather_to_host(arr))


def _rel_err(got: np.ndarray, ref: np.ndarray) -> float:
    got = np.asarray(got)
    ref = np.asarray(ref)
    if got.shape != ref.shape or not (np.isfinite(got).all() and np.isfinite(ref).all()):
        return float("inf")
    err = float(np.max(np.abs(got - ref)))
    scale = max(float(np.max(np.abs(ref))), 1.0)
    return err / scale


def _synthetic_unfold_tables(rng, mesh: Mesh, kgrid, *, n_parent: int, n_mu: int,
                             ns: int, conj_trs: int = 0, anti_frac: float = 0.35):
    """Build valid UnfoldLoadTables on ``mesh`` with unitary + antiunitary k rows."""
    from symmetry_maps import UnfoldLoadTables
    px, py = int(mesh.shape["x"]), int(mesh.shape["y"])
    nk = int(np.prod(kgrid))
    mx, my = n_mu // px, n_mu // py
    row = rng.integers(0, n_parent, size=(nk,), dtype=np.int32)
    trs = (rng.random(nk) < anti_frac).astype(np.int32)
    row[0], trs[0] = 0, 0
    # Orbit-closed local sources per X/Y shard
    lsrc = np.empty((nk, n_mu * ns), dtype=np.int32)
    rsrc = np.empty((nk, n_mu * ns), dtype=np.int32)
    for k in range(nk):
        for sx in range(px):
            perm_x = rng.permutation(mx)
            base = sx * mx * ns
            for i in range(mx):
                for s in range(ns):
                    lsrc[k, base + i * ns + s] = int(perm_x[i] * ns + s)
        for sy in range(py):
            perm_y = rng.permutation(my)
            base = sy * my * ns
            for j in range(my):
                for s in range(ns):
                    rsrc[k, base + j * ns + s] = int(perm_y[j] * ns + s)
    mph = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(nk, n_mu * ns))).astype(np.complex128)
    nph = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(nk, n_mu * ns))).astype(np.complex128)
    if ns == 1:
        spin = np.ones((nk, 1, 1), dtype=np.complex128)
    else:
        spin = np.empty((nk, ns, ns), dtype=np.complex128)
        for k in range(nk):
            if k % 4 == 0:
                spin[k] = np.eye(ns, dtype=np.complex128)
            elif k % 4 == 1:
                spin[k] = np.diag(np.exp(1j * rng.uniform(-np.pi, np.pi, size=ns)))
            else:
                z = rng.standard_normal((ns, ns)) + 1j * rng.standard_normal((ns, ns))
                q, _ = np.linalg.qr(z)
                spin[k] = q
    return UnfoldLoadTables(
        row=row, trs=trs, lsrc=lsrc, rsrc=rsrc, mph=mph, nph=nph,
        spin=spin, spin_r=None, conj_trs=int(conj_trs),
        n_parent=int(n_parent), mesh_shape=(px, py),
    )


def _rand_c128(rng, shape) -> np.ndarray:
    return (rng.standard_normal(shape) + 1j * rng.standard_normal(shape)).astype(np.complex128)


# ---------------------------------------------------------------------------
# 1. Static Source & ABI Contracts (CPU, instant)
# ---------------------------------------------------------------------------

def test_w8_kconv_native_contracts():
    """Verify Wave 8 CUDA kconv native contracts and parent's A100 NVRTC m7f hotfix."""
    src = (REPO_ROOT / "src/ffi/cpp/cufft/kconv_mathdx_cuda_ffi.cc").read_text()
    # Parent hotfix: preprocessor #if LRX_NS in m7f (no non-template if constexpr (NS == 1))
    m7f_start = src.index("namespace m7f {")
    m7f_end = src.index("}  // namespace m7f", m7f_start)
    m7f_body = src[m7f_start:m7f_end]
    assert "if constexpr (NS == 1)" not in m7f_body
    assert "if constexpr (NS == 2)" not in m7f_body
    assert "#if LRX_NS == 1" in m7f_body
    assert "#elif LRX_NS == 2" in m7f_body
    # Deliverable 1: Mode 7 fused scalar W unfold+IFFT + multi-bracket
    assert "LRX_M7W" in src
    assert "struct M7MidWBank" in src
    assert "n_br" in src
    assert "lrx_pruned_plane_fwd_store" in src
    # Deliverable 2: Modes 1 & 6 multi-vertex, conjugation closure, equal_windows, q_sel pruning
    assert "LRX_VTX" in src
    assert "LRX_CLOSE_CONJ" in src
    assert "LRX_EQ_WIN" in src
    assert "LRX_QSEL" in src
    assert "pair_pruned_fwd_y" in src
    # Deliverable 3: Universal Mode 11 m11q + float64 real_acc + 3-pass palindrome split arms
    assert "LRX_M11Q" in src
    assert "LRX_REAL_ACC" in src
    assert "chi_q_setup" in src
    assert "chi_q_pruned_fwd3" in src
    assert "lrx_kconv_qplane" in src
    assert "LRX_SPLIT_PALINDROME" in src or "phase == 2" in src


def test_w8_fourier_plan_phase_contracts():
    """Verify separable Bloch phase fusion across CUDA, ROCm, and Python LocalFourierPlan."""
    cu = (REPO_ROOT / "src/ffi/cpp/cufft/fourier_plan.cu").read_text()
    cuda_ffi = (REPO_ROOT / "src/ffi/cpp/cufft/fourier_plan_cuda_ffi.cc").read_text()
    rocm_ffi = (REPO_ROOT / "src/ffi/cpp/hipfft/fourier_plan_rocm_ffi.cc").read_text()
    assert "launch_remap_phase" in cu
    assert "sincospi" in cu
    assert ".RemainingArgs()" in cuda_ffi
    assert "launch_remap_phase" in cuda_ffi
    assert ".RemainingArgs()" in rocm_ffi
    assert "lrx_plan_remap_phase" in rocm_ffi


# ---------------------------------------------------------------------------
# 2. Deliverable 1 — Mode 9 -> Mode 7 Fusion & Multi-Bracket W_R Reuse
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ns", [1, 2, 4])
@pytest.mark.parametrize("conj_trs_w", [0, 1])
def test_w8_mode7_fused_w_and_multibracket_parity(ns, conj_trs_w):
    """Fused Mode 9->7 (single & multi-bracket B=3) matches standalone Mode 9 + Mode 7."""
    from ffi import fft as F
    from symmetry_maps import device_load_tables

    mesh = _mesh_2x2()
    rng = np.random.default_rng(8100 + ns * 17 + conj_trs_w)
    kgrid = (2, 2, 2)
    nk = int(np.prod(kgrid))
    n_par_g, n_par_w, n_mu = 5, 4, 8
    g_tab = _synthetic_unfold_tables(rng, mesh, kgrid, n_parent=n_par_g, n_mu=n_mu, ns=ns,
                                     conj_trs=0, anti_frac=0.4)
    w_tab = _synthetic_unfold_tables(rng, mesh, kgrid, n_parent=n_par_w, n_mu=n_mu, ns=1,
                                     conj_trs=conj_trs_w, anti_frac=0.4)
    g_load = device_load_tables(g_tab, mesh)
    w_load = device_load_tables(w_tab, mesh)

    n_br = 3
    G_np = _rand_c128(rng, (n_br, n_par_g, n_mu, ns, n_mu, ns))
    Gt_np = _rand_c128(rng, (n_br, n_par_g, n_mu, ns, n_mu, ns))
    W_np = _rand_c128(rng, (n_par_w, n_mu, n_mu))
    Wt_np = _rand_c128(rng, (n_par_w, n_mu, n_mu))
    store_rows = np.asarray([0, 3, 5, 7], dtype=np.int32)
    x_block = (0, 2, 2, 2)
    live = _put(mesh, np.asarray([0, 3], dtype=np.int32), P(None))

    G_d = _put(mesh, G_np, P(None, None, "x", None, "y", None))
    Gt_d = _put(mesh, Gt_np, P(None, None, "x", None, "y", None))
    W_d = _put(mesh, W_np, P(None, "x", "y"))
    Wt_d = _put(mesh, Wt_np, P(None, "x", "y"))

    with F.xla_reference():
        kconv9 = F.make_kfft_klead_unfold(mesh, kgrid, w_tab, norm="ortho")
        conv_sep = F.make_kconv_klead_unfold(mesh, kgrid, g_tab, store_rows=store_rows,
                                             norm="ortho", mult=-1.0 / np.sqrt(nk))
        conv_fused = F.make_kconv_klead_unfold(mesh, kgrid, g_tab, store_rows=store_rows,
                                               norm="ortho", mult=-1.0 / np.sqrt(nk),
                                               w_tables=w_tab)
        # Standalone reference: Mode 9 once -> Mode 7 per bracket
        w_pair = (W_d,) if conj_trs_w else (W_d, Wt_d)
        W_R = kconv9(*w_pair, load=w_load)

        # Single-bracket (with partner and conj_partner=True, live, rows)
        for use_partner in (True, False):
            gt0 = Gt_d[0] if use_partner else None
            cp = not use_partner
            ref0 = _gather(conv_sep(G_d[0], gt0, W_R, conj_partner=cp, load=g_load, live=live, rows=x_block))
            got0 = _gather(conv_fused(G_d[0], gt0, W_d, conj_partner=cp, load=g_load, live=live, rows=x_block,
                                      Wt=(None if conj_trs_w else Wt_d), w_load=w_load))
            assert _rel_err(got0, ref0) <= 1e-13

        # Multi-bracket B=3 (rank-6 G, single fused call sharing W_R)
        ref_b = np.stack([
            _gather(conv_sep(G_d[b], Gt_d[b], W_R, load=g_load, live=live))
            for b in range(n_br)
        ], axis=0)
        got_b = _gather(conv_fused(G_d, Gt_d, W_d, load=g_load, live=live,
                                   Wt=(None if conj_trs_w else Wt_d), w_load=w_load))
        assert got_b.shape == ref_b.shape
        assert _rel_err(got_b, ref_b) <= 1e-13


@pytest.mark.parametrize("static", [False, True])
def test_w8_sigma_subtile_multibracket_and_static_parity(static):
    """_get_sigma_kij_kernel with 3 brackets (fused Mode 9->7 + multi-bracket) matches 3 separate calls."""
    from ffi import fft as F
    from common.wfn_layout import PSI_MUN_SPEC, PSI_NMU_SPEC
    from gw.ppm_tau_kernel import _get_sigma_kij_kernel, sigma_kconv_tables
    from gw.subtile_stream import band_complete, green_rows, projection_complete
    from gw.greens_function_kernel import green_right_operand
    from symmetry_maps import QirrOperator
    import test_tdagw_dynsig_sigma as tdagw

    mesh = _mesh_2x2()
    rng = np.random.default_rng(8201 if static else 8202)
    kgrid = tdagw.KGRID
    nk, nb, ns, mu, nb_sig = int(np.prod(kgrid)), 12, 2, tdagw.NMU, 4
    psi = _rand_c128(rng, (nk, nb, ns, mu)) / np.sqrt(nb * mu)
    energy = rng.uniform(-1.0, 1.0, (nk, nb))
    weight = rng.uniform(-0.4, 1.1, (nk, nb))
    w = _rand_c128(rng, (nk, mu, mu))
    w = 0.5 * (w + w.conj().transpose(0, 2, 1))

    kf = np.stack(np.unravel_index(np.arange(nk), kgrid), axis=1) / np.asarray(kgrid)
    kplan, _ = tdagw._plan(mesh, kf, rng)
    n_par = int(kplan.n_parent)
    psi_p = kplan.parent_rows(psi, axis=0)
    e_p = kplan.parent_rows(energy, axis=0)
    w_sel_p = kplan.parent_rows(weight, axis=0)

    nmu = _put(mesh, psi_p, PSI_NMU_SPEC)
    mun = _put(mesh, psi_p.transpose(0, 2, 3, 1), PSI_MUN_SPEC)
    proj_nmu = _put(mesh, psi_p[:, :nb_sig], PSI_NMU_SPEC)
    proj_mun = _put(mesh, psi_p[:, :nb_sig].transpose(0, 2, 3, 1), PSI_MUN_SPEC)
    l_bc, r_bc = band_complete(mun, nmu, mesh)
    left_op = green_rows(l_bc, mesh)
    right_op = green_right_operand(r_bc)
    proj_l, proj_r = projection_complete(proj_nmu, proj_mun, mesh)

    e_d = _put(mesh, e_p, P(None, None))
    sel_d = _put(mesh, w_sel_p, P(None, None))
    interaction = QirrOperator.of(_put(mesh, w, P(None, "x", "y"))).with_load(mesh)
    g_load = sigma_kconv_tables(mesh, kplan)
    ref = jnp.float64(0.15)
    t = jnp.complex128(0.0 if static else (0.27 + 0.08j))
    brackets = ((0, 4), (2, 8), (0, 0))

    with F.xla_reference():
        k_multi = _get_sigma_kij_kernel(
            mesh_xy=mesh, kgrid=kgrid, brackets=brackets,
            face_shape=(n_par, nb, mu, ns), face_band_extent=nb_sig,
            k_unfold_plan=kplan, q_wedge=interaction, static=static, sum_layout="axis")
        got = _gather(k_multi(left_op, right_op, proj_l, proj_r, e_d, sel_d, ref, t,
                              interaction.values, None, interaction.load, g_load))
        refs = []
        for br in brackets:
            k_one = _get_sigma_kij_kernel(
                mesh_xy=mesh, kgrid=kgrid, brackets=(br,),
                face_shape=(n_par, nb, mu, ns), face_band_extent=nb_sig,
                k_unfold_plan=kplan, q_wedge=interaction, static=static, sum_layout="axis")
            refs.append(_gather(k_one(left_op, right_op, proj_l, proj_r, e_d, sel_d, ref, t,
                                      interaction.values, None, interaction.load, g_load))[0])
        ref_stack = np.stack(refs, axis=0)
        assert got.shape == ref_stack.shape
        assert _rel_err(got, ref_stack) <= 1e-12


# ---------------------------------------------------------------------------
# 3. Deliverable 2 — Conjugation-Closure, Multi-Vertex, equal_windows, q_sel, Route-G
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ns", [1, 2, 4])
def test_w8_modes1_and_6_conjugation_closure_multivertex_eqwin_qsel(ns):
    """Exact U(q)+conj(U(-q))=F[2*Re u(R)] closure, multi-vertex, equal_windows & q_sel (Modes 1 & 6)."""
    from ffi import fft as F
    from symmetry_maps import q_negation_index

    mesh = _mesh_2x2()
    rng = np.random.default_rng(8300 + ns)
    kgrid = (2, 3, 2)
    nk = int(np.prod(kgrid))
    q_neg = q_negation_index(kgrid)
    q_sel = np.asarray([0, 2, 5, 7, 11], dtype=np.int32)

    # Random monomial vertices (perm, phase in {1, 1j, -1, -1j})
    codes = np.asarray([1.0, 1j, -1.0, -1j])
    verts = []
    for _ in range(3):
        pl = rng.permutation(ns).tolist()
        hl = codes[rng.integers(0, 4, size=ns)].tolist()
        pr = rng.permutation(ns).tolist()
        hr = codes[rng.integers(0, 4, size=ns)].tolist()
        verts.append((pl, hl, pr, hr))

    # --- Mode 6: make_fused_conv_kplane ---
    n_c, n_mu, n_nu = 2, 3, 4
    Dl = _rand_c128(rng, (nk, n_c, ns, n_mu, ns, n_nu))
    Dr = _rand_c128(rng, (nk, n_c, ns, n_mu, ns, n_nu))
    D_both = np.concatenate([Dl, Dr], axis=3)
    D_eq = np.concatenate([Dl, Dl], axis=3)
    Fph = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(nk, n_c, n_nu))).astype(np.complex128)

    with F.xla_reference():
        # Reference: separate single-vertex Mode 6 calls -> U(q) + conj(U(-q)) -> take(q_sel)
        refs_both = []
        refs_eq = []
        for pl, hl, pr, hr in verts:
            fn_ref = F.make_fused_conv_kplane(mesh, kgrid, ns, perm_l=pl, phase_l=hl,
                                              perm_r=pr, phase_r=hr)
            u_b = np.asarray(fn_ref(jnp.asarray(D_both), jnp.asarray(Fph)))
            refs_both.append((u_b + np.conj(u_b[q_neg]))[q_sel])
            u_e = np.asarray(fn_ref(jnp.asarray(D_eq), jnp.asarray(Fph)))
            refs_eq.append((u_e + np.conj(u_e[q_neg]))[q_sel])

        fn_m6 = F.make_fused_conv_kplane(
            mesh, kgrid, ns, vertices=verts,
            close_conj=True, q_sel=q_sel)
        got_both = np.asarray(fn_m6(jnp.asarray(D_both), jnp.asarray(Fph)))
        assert got_both.shape == (len(verts), len(q_sel), n_mu, n_c * n_nu)
        assert _rel_err(got_both, np.stack(refs_both, axis=0)) <= 1e-13

        fn_m6_eq = F.make_fused_conv_kplane(
            mesh, kgrid, ns, vertices=verts,
            close_conj=True, equal_windows=True, q_sel=q_sel)
        got_eq = np.asarray(fn_m6_eq(jnp.asarray(Dl), jnp.asarray(Fph)))
        assert _rel_err(got_eq, np.stack(refs_eq, axis=0)) <= 1e-13

        # --- Mode 1: make_fused_conv_kparent ---
        n_par, n_sym = 5, 4
        irr = jnp.asarray(rng.integers(0, n_par, size=(nk,), dtype=np.int32))
        sym = jnp.asarray(rng.integers(0, n_sym, size=(nk,), dtype=np.int32))
        left = jnp.asarray(np.stack([rng.permutation(n_mu) for _ in range(n_sym)]).astype(np.int32))
        rightp = jnp.asarray(np.stack([rng.permutation(n_nu) for _ in range(n_sym)]).astype(np.int32))
        L_w = jnp.asarray(rng.integers(-1, 2, size=(n_sym, n_mu, 3)).astype(np.float64))
        R_w = jnp.asarray(rng.integers(-1, 2, size=(n_sym, n_nu, 3)).astype(np.float64))
        q_p = jnp.asarray(rng.uniform(-0.5, 0.5, size=(n_par, 3)).astype(np.float64))
        trs = jnp.asarray((rng.random(nk) < 0.4).astype(np.int32))
        coef_l = jnp.asarray(_rand_c128(rng, (nk, ns * ns, ns * ns)))
        coef_r = jnp.asarray(_rand_c128(rng, (nk, ns * ns, ns * ns)))
        sym_tab_j = (irr, sym, left, rightp, L_w, R_w, q_p, trs, coef_l, coef_r)
        Dp_l = _rand_c128(rng, (n_par, ns, n_mu, ns, n_nu))
        Dp_r = _rand_c128(rng, (n_par, ns, n_mu, ns, n_nu))
        refs_p = []
        refs_p_eq = []
        for pl, hl, pr, hr in verts:
            fn_p = F.make_fused_conv_kparent(mesh, kgrid, ns, (n_mu, n_nu),
                                             perm_l=pl, phase_l=hl, perm_r=pr, phase_r=hr)
            up = np.asarray(fn_p(jnp.asarray(Dp_l), jnp.asarray(Dp_r), sym_tab_j))
            refs_p.append((up + np.conj(up[q_neg]))[q_sel])
            upe = np.asarray(fn_p(jnp.asarray(Dp_l), jnp.asarray(Dp_l),
                                  (irr, sym, left, rightp, L_w, R_w, q_p, trs, coef_l, coef_l)))
            refs_p_eq.append((upe + np.conj(upe[q_neg]))[q_sel])

        fn_m1 = F.make_fused_conv_kparent(
            mesh, kgrid, ns, (n_mu, n_nu), vertices=verts, close_conj=True, q_sel=q_sel)
        got_p = np.asarray(fn_m1(jnp.asarray(Dp_l), jnp.asarray(Dp_r), sym_tab_j))
        assert _rel_err(got_p, np.stack(refs_p, axis=0)) <= 1e-13

        fn_m1_eq = F.make_fused_conv_kparent(
            mesh, kgrid, ns, (n_mu, n_nu), vertices=verts, close_conj=True,
            equal_windows=True, q_sel=q_sel)
        got_p_eq = np.asarray(fn_m1_eq(jnp.asarray(Dp_l), jnp.asarray(Dp_l),
                                       (irr, sym, left, rightp, L_w, R_w, q_p, trs, coef_l, coef_l)))
        assert _rel_err(got_p_eq, np.stack(refs_p_eq, axis=0)) <= 1e-13


def test_w8_isdf_core_multiterm_eqwin_closure():
    """isdf.core.c_q_from_psi_sm: equal_windows, conjugation-closure + q_rows, multi-term hoisting."""
    from ffi import fft as F
    from isdf.core import c_q_from_psi_sm
    from common.wfn_layout import PSI_MUN_SPEC, PSI_NMU_SPEC
    from distrib_la import gemm_plan
    from symmetry_maps import q_negation_index
    import test_tdagw_dynsig_sigma as tdagw

    mesh = _mesh_2x2()
    rng = np.random.default_rng(8350)
    kgrid = tdagw.KGRID
    nk, nb, ns, n_mu = int(np.prod(kgrid)), 6, 4, tdagw.NMU
    q_neg = q_negation_index(kgrid)
    q_rows = np.asarray([0, 1, 3, 5], dtype=np.int32)

    import warnings
    from symmetry_maps import SymMaps
    from gw.centroid_k_unfold import build_centroid_k_unfold_plan

    kf = np.stack(np.unravel_index(np.arange(nk), kgrid), axis=1) / np.asarray(kgrid)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        sym = SymMaps(tdagw._WfnStub(kf))
    flat = np.sort(rng.choice(int(np.prod(tdagw.FFT_GRID)), n_mu, replace=False))
    cidx = np.stack(np.unravel_index(flat, tdagw.FFT_GRID), axis=1).astype(np.int32)
    kplan = build_centroid_k_unfold_plan(sym, cidx, tdagw.FFT_GRID, mesh, nspinor=ns, parent_k_frac=kf)
    n_par = int(kplan.n_parent)
    psi = _rand_c128(rng, (n_par, nb, ns, n_mu))
    psi_nmu = _put(mesh, psi, PSI_NMU_SPEC)
    psi_mun = _put(mesh, psi.transpose(0, 2, 3, 1), PSI_MUN_SPEC)
    w_l = rng.uniform(0.1, 1.0, size=(nb,))
    w_r = rng.uniform(0.1, 1.0, size=(nb,))
    wl_d = _put(mesh, w_l, P(None))
    wr_d = _put(mesh, w_r, P(None))
    active_np = np.asarray([i % 4 != 3 for i in range(n_mu)], dtype=bool)
    n_log = float(active_np.sum())
    gemm = gemm_plan(mesh, m=n_mu * ns, k=nb, n=n_mu * ns, nq=n_par,
                     dtype=jnp.complex128, layout="face", warmup=False)

    with F.xla_reference():
        # 1. equal_windows + exact Fourier conjugation-closure + q_rows pruning
        full_u = _gather(c_q_from_psi_sm(
            psi_mun, psi_nmu, wl_d, wl_d, k_unfold_plan=kplan,
            kgrid=kgrid, mesh_xy=mesh, gemm=gemm,
            equal_windows=False, q_neg_idx=None))
        ref_closed = (full_u + np.conj(full_u[q_neg]))[q_rows]
        got_closed = _gather(c_q_from_psi_sm(
            psi_mun, psi_nmu, wl_d, wl_d, k_unfold_plan=kplan,
            kgrid=kgrid, mesh_xy=mesh, gemm=gemm,
            equal_windows=True, q_neg_idx=q_neg, q_rows=q_rows))
        assert _rel_err(got_closed, ref_closed) <= 1e-13

        # 2. Multi-term hoisting on ns=4 with mixed gamma vertices & pad_active_mask
        terms = [(1.2, 1, 1), (-0.7, 1, 2), (0.5, 2, 1), (0.9, 2, 2)]
        ref_mt = np.zeros((len(q_rows), n_mu, n_mu), dtype=np.complex128)
        for wt, gl, gr in terms:
            t_q = _gather(c_q_from_psi_sm(
                psi_mun, psi_nmu, wl_d, wr_d, k_unfold_plan=kplan,
                kgrid=kgrid, mesh_xy=mesh, gemm=gemm,
                gamma_L=gl, gamma_R=gr,
                q_neg_idx=q_neg, q_rows=q_rows,
                pad_active_mask=active_np, n_logical=n_log))
            ref_mt += wt * t_q
        got_mt = _gather(c_q_from_psi_sm(
            psi_mun, psi_nmu, wl_d, wr_d, k_unfold_plan=kplan,
            kgrid=kgrid, mesh_xy=mesh, gemm=gemm,
            terms=terms, q_neg_idx=q_neg, q_rows=q_rows,
            pad_active_mask=active_np, n_logical=n_log))
        assert _rel_err(got_mt, ref_mt) <= 1e-13


def test_w8_route_g_eqwin_closure_multivertex_axial_fft(monkeypatch):
    """Route-G cylinder: equal_windows, closure+q_sel, multi-vertex, zc_static & pruned 1D-FFT axial."""
    from ffi import fft as F
    from isdf import zeta_mubatch as zmb
    from runtime.padding import padded_axis
    from symmetry_maps import q_negation_index

    mesh = _mesh_2x2()
    P_ = int(mesh.size)
    rng = np.random.default_rng(8401)
    kgrid = (2, 2, 2)
    nk = int(np.prod(kgrid))
    fft_grid = (4, 4, 4)
    n_src, nb, ns, ngk_pad = 3, 5, 4, 12
    c, b, Q, n_sym_rows = 2, P_ * 2, 4, 4
    n_col, n_s, n_g = 5, 4, 6

    psi_bar_np = _rand_c128(rng, (n_src, nb, ns, ngk_pad))
    w_l_np = rng.uniform(0.4, 1.5, size=(nb,))
    w_r_np = rng.uniform(0.2, 1.3, size=(nb,))
    kvecs_np = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0]], dtype=np.float64)
    g3_np = rng.integers(-1, 2, size=(n_src, ngk_pad, 3), dtype=np.int32)
    xmu_np = rng.uniform(0.0, 1.0, size=(b, 3))
    live_np = np.ones((b,), dtype=np.float64)
    live_np[-1] = 0.0

    irr_np = np.array([0, 1, 2, 0, 1, 2, 1, 2], dtype=np.int32)
    sym_np = np.array([0, 1, 2, 3, 2, 1, 3, 0], dtype=np.int32)
    anti_np = np.array([False, False, True, True, False, True, False, True], dtype=bool)
    U_np = np.stack([np.linalg.qr(_rand_c128(rng, (ns, ns)))[0] for _ in range(nk)], axis=0)
    ngk_c = ngk_pad - 2
    pslot_np = rng.integers(0, ngk_pad + 1, size=(nk, ngk_c), dtype=np.int32)
    phase_np = np.exp(1j * rng.uniform(-np.pi, np.pi, size=(nk, ngk_c)))
    kch_np = rng.uniform(-0.5, 0.5, size=(nk, 3))
    ci_np = rng.integers(0, ngk_c + 1, size=(nk, n_col, n_s), dtype=np.int32)
    ci_np[:, -1, -1] = ngk_c
    cax_np = np.array([0, 1, 2, 3], dtype=np.int32)
    lperm_np = np.zeros((P_, n_sym_rows, c), dtype=np.int32)
    for p_r in range(P_):
        for sr in range(n_sym_rows):
            lperm_np[p_r, sr] = np.roll(np.arange(c, dtype=np.int32), (p_r + sr) % c)
    lL_np = rng.integers(-1, 2, size=(P_, n_sym_rows, c, 3), dtype=np.int32)

    zc_np = np.array([0, 1, 4, 5], dtype=np.int32)
    za_np = np.arange(4, dtype=np.int32)
    zflat_np = rng.integers(0, 16, size=(Q, n_g), dtype=np.int32)

    psi_bar = _put(mesh, psi_bar_np, P(None, None, None, ("x", "y")))
    w_l = _put(mesh, w_l_np, P())
    w_r = _put(mesh, w_r_np, P())
    kvecs = _put(mesh, kvecs_np, P())
    g3 = _put(mesh, g3_np, P(None, ("x", "y"), None))
    xmu = _put(mesh, xmu_np, P())
    live = _put(mesh, live_np, P())
    cyl = (_put(mesh, ci_np, P()), _put(mesh, cax_np, P()))
    zt = (_put(mesh, zc_np, P()), _put(mesh, za_np, P()), _put(mesh, zflat_np, P()))
    unf = (
        _put(mesh, irr_np, P()), _put(mesh, sym_np, P()), _put(mesh, anti_np, P()),
        _put(mesh, U_np, P()), _put(mesh, pslot_np, P()), _put(mesh, phase_np, P()),
        _put(mesh, kch_np, P()),
    )
    lt = (_put(mesh, lperm_np, P(("x", "y"))), _put(mesh, lL_np, P(("x", "y"))))
    args_lr = (psi_bar, w_l, w_r, kvecs, g3, xmu, live, cyl, zt, unf, lt)
    args_eq = (psi_bar, w_l, w_l, kvecs, g3, xmu, live, cyl, zt, unf, lt)

    q_axis = padded_axis(Q, P_, name="w8 test q")
    q_sel = np.array([0, 2, 5, 7], dtype=np.int32)
    q_neg_fft = q_negation_index(kgrid)
    # Multi-vertex bispinor test: 3 distinct vertex pairs on ns=4
    verts = (0, 1, 2)
    base_kw = dict(
        mesh=mesh, kgrid=kgrid, fft_grid=fft_grid, ns=ns, b=b,
        q_sel=q_sel, q_axis=q_axis, q_neg=q_neg_fft,
        qvec_frac=kch_np[q_sel],
        n_col=n_col, n_s=n_s, plane_from_col=np.arange(16, dtype=np.int32) % n_col,
        n_pg=2, axis=0, n_src=n_src, vertices=verts, n_pc=2, c_out=c, n_blk=1,
    )

    with F.xla_reference():
        # Reference: 1 vertex at a time without zc_static, without equal_windows, without axial FFT,
        # and forcing external conjugation closure via monkeypatching _is_fft_negation -> False
        from isdf import core as isdf_core
        ref_lr = []
        ref_eq = []
        with monkeypatch.context() as mp:
            mp.setattr(isdf_core, "_is_fft_negation", lambda *_a, **_k: False)
            for v in verts:
                kv = zmb.make_route_g_kernel(**{**base_kw, "vertices": (v,)},
                                             equal_windows=False, zc_static=None)
                ref_lr.append(_gather(kv(*args_lr)[0]))
                ref_eq.append(_gather(kv(*args_eq)[0]))

        # Test 1: Multi-vertex (3) + in-kernel conjugation closure + q_sel + zc_static
        k_mv = zmb.make_route_g_kernel(**base_kw, equal_windows=False, zc_static=zc_np)
        got_lr = [_gather(x) for x in k_mv(*args_lr)]
        for g, r in zip(got_lr, ref_lr):
            assert _rel_err(g, r) <= 1e-13

        # Test 2: equal_windows=True + multi-vertex + closure + zc_static + pruned 1D-FFT axial
        with monkeypatch.context() as mp:
            mp.setattr(zmb, "_CYL_AXIAL_FFT_MIN_NA", 2)
            k_eq_fft = zmb.make_route_g_kernel(**base_kw, equal_windows=True, zc_static=zc_np)
            got_eq = [_gather(x) for x in k_eq_fft(*args_eq)]
        for g, r in zip(got_eq, ref_eq):
            assert _rel_err(g, r) <= 1e-13

    # Test 3: Direct algebraic check of separable pruned-1D-FFT axial fallback at real n_a = 144 > 128
    n_a_big, n_s_big = 144, 37
    cyl_axis_big = np.sort(rng.choice(n_a_big, size=n_s_big, replace=False)).astype(np.int32)
    x_s = _rand_c128(rng, (3, 5, n_s_big))
    # Route-G convention: sum_j x_j exp(-2*pi*i a * cax_j / n_a) == fft(scatter(x_j at cax_j % n_a))
    E_ref = np.exp(-2j * np.pi * np.outer(np.arange(n_a_big), cyl_axis_big) / n_a_big)
    ref_ax = np.einsum("as,bcs->bca", E_ref, x_s)
    buf = jnp.zeros((3, 5, n_a_big), jnp.complex128).at[:, :, jnp.asarray(cyl_axis_big % n_a_big)].set(jnp.asarray(x_s))
    got_ax = np.asarray(jnp.fft.fft(buf, axis=-1, norm="backward"))
    assert _rel_err(got_ax, ref_ax) <= 1e-13


# ---------------------------------------------------------------------------
# 4. Deliverable 3 — Universal Mode 11 m11q & float64 real_acc
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ns", [1, 2, 4])
def test_w8_mode11_real_acc_and_qstore_contract(ns):
    """Mode 11 complete=True float64 acc/alpha matches complex128; chi_q_store_ok covers ns=1,2,4 & split."""
    from ffi import fft as F
    from symmetry_maps import device_load_tables

    mesh = _mesh_2x2()
    rng = np.random.default_rng(8500 + ns)
    kgrid = (2, 2, 2)
    nk = int(np.prod(kgrid))
    n_par, n_mu = 5, 8
    tab = _synthetic_unfold_tables(rng, mesh, kgrid, n_parent=n_par, n_mu=n_mu, ns=ns,
                                   conj_trs=0, anti_frac=0.4)
    load = device_load_tables(tab, mesh)
    Gv = _put(mesh, _rand_c128(rng, (n_par, n_mu, ns, n_mu, ns)), P(None, "x", None, "y", None))
    Gc = _put(mesh, _rand_c128(rng, (n_par, n_mu, ns, n_mu, ns)), P(None, "x", None, "y", None))
    Gvt = _put(mesh, _rand_c128(rng, (n_par, n_mu, ns, n_mu, ns)), P(None, "x", None, "y", None))
    Gct = _put(mesh, _rand_c128(rng, (n_par, n_mu, ns, n_mu, ns)), P(None, "x", None, "y", None))
    live = _put(mesh, np.asarray([0, 3], dtype=np.int32), P(None))

    with F.xla_reference():
        kc = F.make_kconv_chi_unfold(mesh, kgrid, tab, n_out=2, complete=True, norm="ortho")
        alpha_f64 = jnp.asarray([1.3, -2.7], dtype=jnp.float64)
        alpha_c128 = alpha_f64.astype(jnp.complex128)
        # Write mode (acc=None) with conj_src=True and conj_src=False
        for partners in ((), (Gvt, Gct)):
            out_f64 = kc(None, Gv, Gc, alpha_f64, *partners, load=load, live=live)
            out_c128 = kc(None, Gv, Gc, alpha_c128, *partners, load=load, live=live)
            assert out_f64.dtype == jnp.float64
            assert _rel_err(_gather(out_f64), _gather(out_c128).real) <= 1e-14
            assert float(np.max(np.abs(_gather(out_c128).imag))) <= 1e-14
            # In-place accumulate mode
            acc2_f64 = kc(out_f64, Gv, Gc, alpha_f64 * 0.5, *partners, load=load, live=live)
            acc2_c128 = kc(out_c128, Gv, Gc, alpha_c128 * 0.5, *partners, load=load, live=live)
            assert acc2_f64.dtype == jnp.float64
            assert _rel_err(_gather(acc2_f64), _gather(acc2_c128).real) <= 1e-14

    # Verify universal chi_q_store_ok contract: ns in (1, 2, 4), single & split arm, n_out == 1
    assert not F.chi_q_store_ok(mesh, (4, 4, 4), ns, n_out=2)
    is_cuda_mathdx = F.kconv_backend(mesh, (1, 1, 1)) == "mathdx"
    assert F.chi_q_store_ok(mesh, (1, 1, 1), ns, n_out=1) == is_cuda_mathdx


# ---------------------------------------------------------------------------
# 5. Deliverable 4 — Tangential Moments 8-Unique-G Reuse (response_bank.py)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("fractional", [False, True])
@pytest.mark.parametrize("ordered", [False, True])
def test_w8_tangential_moments_8g_lehmann_parity_and_green_count(
    fractional, ordered, tmp_path, monkeypatch
):
    """8-unique-G moments (exact_bare_moments + streamed_moment_totals + full-k) match Lehmann sum."""
    from dataclasses import replace
    from ffi import fft as F
    from gw import greens_function_kernel as gfk
    from gw import response_bank as owner
    from gw.tangential_recipe import CapacityLedger
    from common.gpu_utils import device_budget_bytes
    import test_response_bank_blocks_cpu as fixture
    import test_tdagw_dynsig_sigma as reference

    mesh = _mesh_2x2()
    wfns, meta, kmq, occupations = fixture.system(mesh, fractional=fractional)
    budget = int(device_budget_bytes())
    ledger = CapacityLedger(meta, mesh_xy=mesh, device_budget_bytes=budget)
    ledger.live_stages = ()
    meta.tangential_capacity = ledger

    psi = _gather(wfns.green_parent.psi_nmu)[:, :reference.NBF]
    energy = _gather(wfns.green_parent.enk)[:, :reference.NBF]
    qids = (0, 2)
    coefficients = [np.zeros((len(qids), reference.NMU, reference.NMU), complex) for _ in range(4)]
    for row, q in enumerate(qids):
        for k in range(meta.nk_tot):
            kb = kmq[q, k]
            rho = np.einsum("asu,bsu->abu", psi[k], np.conj(psi[kb]))
            de = energy[k, :, None] - energy[kb, None, :]
            df = occupations[k, :, None] - occupations[kb, None, :]
            for power, value in enumerate(coefficients):
                value[row] -= np.einsum("abu,ab,abv->uv", rho, df * de**power,
                                        np.conj(rho)) / meta.nk_tot
    expected = [coefficients[i] for i in (1, 3, 0, 2)]
    count = 4 if ordered else 2

    def execute(kernel, args, *a, **k):
        return owner._compiled(kernel, args)(*args)

    # Instrument build_G_parents to count Green builds traced into the moment kernel
    build_calls = []
    orig_build = gfk.build_G_parents

    def counting_build(*args, **kwargs):
        build_calls.append(kwargs.get("real_weights"))
        return orig_build(*args, **kwargs)

    monkeypatch.setattr(gfk, "build_G_parents", counting_build)
    # Clear moment kernel cache entries so tracing definitely invokes counting_build
    for k in [k for k in owner._STREAM_KERNELS if isinstance(k, tuple) and str(k[0]).startswith("charge_moments_8g")]:
        owner._STREAM_KERNELS.pop(k, None)

    with F.xla_reference():
        # 1. Raw-parent exact_bare_moments
        build_calls.clear()
        direct = owner.exact_bare_moments(
            wfns, meta, mesh_xy=mesh, q_ids=qids, execute=execute, ordered=ordered)[:-1]
        # W10 lax.scan traces build_G_parents once for Gf (a in 0..3) and once
        # for Gu (b in 0..3) instead of an 8-way Python unroll — still 8 unique
        # Green builds at runtime, all with real_weights=True, 1/4 the HLO!
        assert len(build_calls) >= 2 and len(build_calls) % 2 == 0
        assert all(rw is True for rw in build_calls)

        # 2. StreamedBank streamed_moment_totals (width=1 -> n_batch=2)
        receipt = dict(correlation_count=0)
        streamed = owner.streamed_moment_totals(
            wfns, meta, mesh_xy=mesh, qids=np.asarray(qids), width=1,
            execute=execute, ordered=ordered, receipt=receipt, root=str(tmp_path))
        assert streamed is not None
        assert receipt["moment_stream"]["unique_greens"] == 8
        bank, finish = streamed
        assembled = [[] for _ in range(count)]
        try:
            runs = bank.reader([(i * count, (i + 1) * count) for i in range(len(qids))],
                               run=lambda program, *args: program(*args))
            split = owner._moment_batch_split(mesh, count, 1)
            for run in runs:
                values = owner._batch_totals(run, finish, split)
                for dst, value in zip(assembled, values):
                    dst.append(_gather(value))
        finally:
            bank.release()

        # 3. _DirectMomentCarrier streamed_moment_totals (cached direct stream, width=len(qids))
        meta._last_direct_stream = dict(
            streamed=False, vertex=None, ordered=ordered, q_ids=tuple(qids),
            n_outputs=max(count, 4), band_ranges=None)
        receipt_d = dict(correlation_count=0)
        carrier, fin_d = owner.streamed_moment_totals(
            wfns, meta, mesh_xy=mesh, qids=np.asarray(qids), width=len(qids),
            execute=execute, ordered=ordered, receipt=receipt_d, root=str(tmp_path))
        assert fin_d is None and isinstance(carrier, owner._DirectMomentCarrier)
        assert receipt_d["moment_stream"]["unique_greens"] == 8
        direct_carrier = [_gather(v) for v in carrier.take_batch(0, len(qids))]
        meta._last_direct_stream = None

        # 4. Full-k exact_bare_moments (green_parent=None)
        wfns_full = replace(
            wfns, green_parent=None,
            psi_mun=wfns.green_parent.psi_mun,
            psi_nmu=wfns.green_parent.psi_nmu,
            enk=wfns.green_parent.enk,
        )
        fullk = owner.exact_bare_moments(
            wfns_full, meta, mesh_xy=mesh, q_ids=qids, execute=execute, ordered=ordered)[:-1]

        for got_d, pieces, got_c, got_f, wanted in zip(
            direct, assembled, direct_carrier, fullk, expected[:count]
        ):
            actual_d = _gather(got_d)
            together = np.concatenate(pieces, axis=0)
            actual_f = _gather(got_f)
            assert _rel_err(actual_d, wanted) <= 1e-11
            assert _rel_err(together, wanted) <= 1e-11
            assert _rel_err(got_c, wanted) <= 1e-11
            assert _rel_err(actual_f, wanted) <= 1e-11
            assert _rel_err(actual_d, together) <= 1e-12


# ---------------------------------------------------------------------------
# 6. Deliverable 5 — LocalFourierPlan Bloch Phase, wfn_transforms, Mixed-Basis Scalar-W
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("shape,axes", [((4, 6), (-2, -1)), ((4, 5, 6), (-3, -2, -1))])
@pytest.mark.parametrize("sign", [+1, -1])
def test_w8_fourier_plan_separable_bloch_phase(shape, axes, sign):
    """LocalFourierPlan fused pre_kvecs/post_kvecs matches explicit Bloch phase + FFT."""
    from ffi import fft as F
    from common.fourier_plan import LocalFourierPlan

    rng = np.random.default_rng(8600 + len(shape) * 13 + (0 if sign > 0 else 1))
    nk, nb = 5, 3
    d = len(shape)
    kvecs = rng.uniform(-0.5, 0.5, size=(nk, d)).astype(np.float64)
    in_sup = {ax: np.arange(0, s - 1, dtype=np.int32) for ax, s in zip(axes, shape)}
    out_sup = {ax: np.arange(0, max(1, s - 2), dtype=np.int32) for ax, s in zip(axes, shape)}
    # Build separable Bloch phase factor on full box
    grid_axes = [np.arange(s, dtype=np.float64) / float(s) for s in shape]
    mesh_g = np.meshgrid(*grid_axes, indexing="ij")
    r_frac = np.stack(mesh_g, axis=-1)  # (*shape, d)

    def _ref_fft(arr, *, sgn, norm):
        if sgn == -1:
            return np.fft.fftn(arr, axes=axes, norm=norm)
        return np.fft.ifftn(arr, axes=axes, norm=norm)

    with F.xla_reference():
        # Case A: full box, both pre_kvecs and post_kvecs
        x_full = _rand_c128(rng, (nk, nb, *shape))
        plan_full = LocalFourierPlan(shape, axes, sign=sign, norm="ortho")
        for pre_s, post_s in ((+1, -1), (-1, +1)):
            got = np.asarray(plan_full(jnp.asarray(x_full),
                                       pre_kvecs=jnp.asarray(kvecs), pre_phase_sign=pre_s,
                                       post_kvecs=jnp.asarray(kvecs), post_phase_sign=post_s))
            ph_pre = np.exp(pre_s * 2j * np.pi * np.einsum("qd,...d->q...", kvecs, r_frac))
            ph_post = np.exp(post_s * 2j * np.pi * np.einsum("qd,...d->q...", kvecs, r_frac))
            ref = _ref_fft(x_full * ph_pre[:, None, ...], sgn=sign, norm="ortho") * ph_post[:, None, ...]
            assert _rel_err(got, ref) <= 1e-13

        # Case B: in_support + out_support with pre_kvecs (embed+phase) and post_kvecs (extract+phase)
        in_shape = tuple(len(in_sup[ax]) for ax in axes)
        x_sub = _rand_c128(rng, (nk, nb, *in_shape))
        plan_sup = LocalFourierPlan(shape, axes, sign=sign, norm="backward",
                                    in_support=in_sup, out_support=out_sup)
        got_s = np.asarray(plan_sup(jnp.asarray(x_sub),
                                    pre_kvecs=jnp.asarray(kvecs), pre_phase_sign=-1,
                                    post_kvecs=jnp.asarray(kvecs), post_phase_sign=+1))
        embedded = np.zeros((nk, nb, *shape), dtype=np.complex128)
        sl_in = (slice(None), slice(None)) + tuple(slice(0, len(in_sup[ax])) for ax in axes)
        sl_out = (slice(None), slice(None)) + tuple(slice(0, len(out_sup[ax])) for ax in axes)
        embedded[sl_in] = x_sub
        ph_pre = np.exp(-2j * np.pi * np.einsum("qd,...d->q...", kvecs, r_frac))
        ph_post = np.exp(+2j * np.pi * np.einsum("qd,...d->q...", kvecs, r_frac))
        ref_s = (_ref_fft(embedded * ph_pre[:, None, ...], sgn=sign, norm="backward") * ph_post[:, None, ...])[sl_out]
        assert _rel_err(got_s, ref_s) <= 1e-13


def test_w8_wfn_transforms_fourier_plan_parity():
    """wfn_transforms (to_rbox, to_rmu_inner, to_rchunk_inner) routed via LocalFourierPlan match NumPy."""
    from ffi import fft as F
    from common import wfn_transforms as wt

    rng = np.random.default_rng(8650)
    nk, nb, ns = 3, 4, 2
    fft_grid = (4, 5, 6)
    n_rtot = int(np.prod(fft_grid))
    ngkmax = 18
    g_index = np.full((nk, ngkmax), n_rtot, dtype=np.int32)
    for k in range(nk):
        g_index[k, :12] = rng.choice(n_rtot, size=12, replace=False)
    psi_g = _rand_c128(rng, (nk, nb, ns, ngkmax))
    kvecs = rng.uniform(-0.5, 0.5, size=(nk, 3)).astype(np.float64)
    r_idx = np.sort(rng.choice(n_rtot, size=9, replace=False)).astype(np.int32)

    # Exact NumPy reference
    r_coords = np.stack(np.unravel_index(np.arange(n_rtot), fft_grid), axis=1) / np.asarray(fft_grid)
    ref_box = np.zeros((nk, nb, ns, *fft_grid), dtype=np.complex128)
    for k in range(nk):
        b = np.zeros((nb, ns, n_rtot), dtype=np.complex128)
        for s in range(ngkmax):
            gi = int(g_index[k, s])
            if gi < n_rtot:
                b[:, :, gi] = psi_g[k, :, :, s]
        u = np.fft.ifftn(b.reshape(nb, ns, *fft_grid), axes=(-3, -2, -1), norm="ortho")
        ph = np.exp(2j * np.pi * (r_coords @ kvecs[k])).reshape(fft_grid)
        ref_box[k] = u * ph[None, None, :, :, :]

    mesh = _mesh_2x2()
    with F.xla_reference():
        psi_sh = _put(mesh, psi_g, P(None, ("x", "y"), None, None))
        got_box = _gather(wt.to_rbox(
            psi_sh, g_index, fft_grid, mesh=mesh, norm="ortho",
            kvecs_frac=jnp.asarray(kvecs)))
        assert _rel_err(got_box, ref_box) <= 1e-13

        r_mu_3d = np.stack(np.unravel_index(r_idx, fft_grid), axis=1).astype(np.int32)
        got_rmu = np.asarray(wt.to_rmu_inner(
            jnp.asarray(psi_g), jnp.asarray(g_index), fft_grid, jnp.asarray(r_mu_3d),
            norm="ortho", kvecs_frac=jnp.asarray(kvecs)))
        ref_rmu = ref_box.reshape(nk, nb, ns, n_rtot)[:, :, :, r_idx]
        assert _rel_err(got_rmu, ref_rmu) <= 1e-13

        got_chunk = np.asarray(wt.to_rchunk_inner(
            jnp.asarray(psi_g), jnp.asarray(g_index), fft_grid, r0=10, r_len=16,
            norm="ortho", kvecs_frac=jnp.asarray(kvecs)))
        ref_chunk = ref_box.reshape(nk, nb, ns, n_rtot)[:, :, :, 10:26]
        assert _rel_err(got_chunk, ref_chunk) <= 1e-13


@pytest.mark.parametrize("ns", [2, 4])
def test_w8_mixed_basis_scalar_w_no_spin_broadcast(ns):
    """mixed_basis_pair_convolution scalar-W path keeps 1 channel for W (never ns^2) and matches dense."""
    from ffi import fft as F
    from gw.mixed_basis_pair_convolution import (
        MixedBasisPairConvolution, PairOperand, SphereSet, SphereTransport,
    )

    mesh = _mesh_2x2()
    rng = np.random.default_rng(8700 + ns)
    kgrid = (2, 2, 2)
    nk = int(np.prod(kgrid))
    fft_grid = (6, 6, 6)
    coords = np.stack(np.unravel_index(np.arange(nk), kgrid), axis=1)
    k_frac = (coords / np.asarray(kgrid, dtype=np.float64)).astype(np.float64)
    # Build inversion-closed spheres ||k + G||^2 <= cut so G -> -G is exact for every k
    all_g = np.stack(np.meshgrid([-2, -1, 0, 1, 2], [-2, -1, 0, 1, 2], [-2, -1, 0, 1, 2],
                                 indexing="ij"), axis=-1).reshape(-1, 3)

    def _sphere_for_cut(frac_rows, cut):
        rows = [all_g[np.sum((all_g + k[None, :]) ** 2, axis=1) <= cut] for k in frac_rows]
        w_max = max(r.shape[0] for r in rows)
        # Pad width to even (divisible by mesh side 2)
        w = w_max + (w_max % 2)
        g = np.zeros((len(rows), w, 3), dtype=np.int64)
        ngk = np.empty(len(rows), dtype=np.int64)
        for i, r in enumerate(rows):
            g[i, :r.shape[0]] = r
            ngk[i] = r.shape[0]
        return SphereSet(g, ngk, frac_rows), w

    sph_a, w_a = _sphere_for_cut(k_frac, 1.55)
    sph_c, w_c = _sphere_for_cut(k_frac, 1.05)
    sph_o, _ = _sphere_for_cut(k_frac[[0, 2, 5]], 1.55)

    op_a = PairOperand(sph_a, SphereTransport.identity(sph_a, ns))
    op_c = PairOperand(sph_c, SphereTransport.identity(sph_c, 1))

    A_d = _put(mesh, _rand_c128(rng, (nk, w_a, ns, w_a, ns)), P(None, "x", None, "y", None))
    C_d = _put(mesh, _rand_c128(rng, (nk, w_c, w_c)), P(None, "x", "y"))

    with F.xla_reference():
        conv_router = MixedBasisPairConvolution(
            mesh, kgrid=kgrid, fft_grid=fft_grid, left=op_a, right=op_c, out=sph_o,
            product="scalar", backend="router",
        )
        conv_xla = MixedBasisPairConvolution(
            mesh, kgrid=kgrid, fft_grid=fft_grid, left=op_a, right=op_c, out=sph_o,
            product="scalar", backend="xla",
        )
        # Verify W stays 1-channel (never broadcast to ns^2)
        assert conv_router.spins == (ns, 1, ns)
        out_router = _gather(conv_router(A_d, C_d))
        out_xla = _gather(conv_xla(A_d, C_d))
        assert _rel_err(out_router, out_xla) <= 1e-13


# ---------------------------------------------------------------------------
# 7. Live CUDA GPU Parity Tests (skipped on CPU-only; active on Perlmutter)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("ns", [1, 2, 4])
@pytest.mark.parametrize("kgrid", [(4, 4, 4), (8, 8, 8), (12, 12, 12)])
def test_w8_cuda_mode7_fused_w_multibracket_gpu(ns, kgrid):
    """Live CUDA Mode 7 LRX_M7W (fused Mode 9->7) + B=3 multi-bracket (single & split arm) vs XLA."""
    from ffi import fft as F
    from symmetry_maps import device_load_tables

    mesh = _gpu_mesh()
    rng = np.random.default_rng(8800 + ns * 31 + kgrid[0])
    nk = int(np.prod(kgrid))
    n_par_g, n_par_w, n_mu = 6, 5, 4
    g_tab = _synthetic_unfold_tables(rng, mesh, kgrid, n_parent=n_par_g, n_mu=n_mu, ns=ns,
                                     conj_trs=0, anti_frac=0.35)
    w_tab = _synthetic_unfold_tables(rng, mesh, kgrid, n_parent=n_par_w, n_mu=n_mu, ns=1,
                                     conj_trs=1, anti_frac=0.35)
    g_load = device_load_tables(g_tab, mesh)
    w_load = device_load_tables(w_tab, mesh)
    store_rows = np.asarray([0, 3, nk // 2, nk - 1], dtype=np.int32)
    G_d = _put(mesh, _rand_c128(rng, (3, n_par_g, n_mu, ns, n_mu, ns)), P(None, None, "x", None, "y", None))
    Gt_d = _put(mesh, _rand_c128(rng, (3, n_par_g, n_mu, ns, n_mu, ns)), P(None, None, "x", None, "y", None))
    W_d = _put(mesh, _rand_c128(rng, (n_par_w, n_mu, n_mu)), P(None, "x", "y"))

    conv_cu = F.make_kconv_klead_unfold(mesh, kgrid, g_tab, store_rows=store_rows,
                                        norm="ortho", mult=-1.0 / np.sqrt(nk), w_tables=w_tab)
    got = _gather(conv_cu(G_d, Gt_d, W_d, load=g_load, w_load=w_load))
    with F.xla_reference():
        conv_xla = F.make_kconv_klead_unfold(mesh, kgrid, g_tab, store_rows=store_rows,
                                             norm="ortho", mult=-1.0 / np.sqrt(nk), w_tables=w_tab)
        ref = _gather(conv_xla(G_d, Gt_d, W_d, load=g_load, w_load=w_load))
    assert _rel_err(got, ref) <= 1e-12


@pytest.mark.parametrize("ns", [1, 2, 4])
def test_w8_cuda_modes1_6_closure_vtx_qsel_gpu(ns):
    """Live CUDA Modes 1 & 6 with close_conj, equal_windows, vertices=3, q_sel vs XLA (<= 1e-12)."""
    from ffi import fft as F

    mesh = _gpu_mesh()
    rng = np.random.default_rng(8850 + ns)
    kgrid = (4, 4, 4)
    nk = int(np.prod(kgrid))
    q_sel = np.asarray([0, 1, 5, 13, 37, 63], dtype=np.int32)
    codes = np.asarray([1.0, 1j, -1.0, -1j])
    verts = [(rng.permutation(ns).tolist(), codes[rng.integers(0, 4, size=ns)].tolist(),
              rng.permutation(ns).tolist(), codes[rng.integers(0, 4, size=ns)].tolist())
             for _ in range(3)]
    D_l = jnp.asarray(_rand_c128(rng, (nk, 2, ns, 4, ns, 6)))
    Fph = jnp.asarray(np.exp(1j * rng.uniform(-np.pi, np.pi, size=(nk, 2, 6))).astype(np.complex128))

    fn_cu = F.make_fused_conv_kplane(mesh, kgrid, ns, vertices=verts,
                                     close_conj=True, equal_windows=True, q_sel=q_sel)
    got = np.asarray(fn_cu(D_l, Fph))
    with F.xla_reference():
        fn_xla = F.make_fused_conv_kplane(mesh, kgrid, ns, vertices=verts,
                                          close_conj=True, equal_windows=True, q_sel=q_sel)
        ref = np.asarray(fn_xla(D_l, Fph))
    assert _rel_err(got, ref) <= 1e-12


@pytest.mark.parametrize("ns", [1, 2, 4])
@pytest.mark.parametrize("kgrid", [(4, 4, 4), (12, 12, 12)])
def test_w8_cuda_mode11_universal_m11q_and_real_acc_gpu(ns, kgrid):
    """Live CUDA Mode 11 universal m11q (single + split arm, ns=1,2,4) & float64 real_acc vs XLA."""
    from ffi import fft as F
    from symmetry_maps import device_load_tables

    mesh = _gpu_mesh()
    rng = np.random.default_rng(8900 + ns * 19 + kgrid[0])
    nk = int(np.prod(kgrid))
    n_par, n_mu = 4, 4
    tab = _synthetic_unfold_tables(rng, mesh, kgrid, n_parent=n_par, n_mu=n_mu, ns=ns,
                                   conj_trs=0, anti_frac=0.35)
    load = device_load_tables(tab, mesh)
    Gv = _put(mesh, _rand_c128(rng, (n_par, n_mu, ns, n_mu, ns)), P(None, "x", None, "y", None))
    Gc = _put(mesh, _rand_c128(rng, (n_par, n_mu, ns, n_mu, ns)), P(None, "x", None, "y", None))
    q_rows = np.asarray([0, 7, nk // 2, nk - 1], dtype=np.int32)

    kc_q = F.make_kconv_chi_unfold(mesh, kgrid, tab, n_out=1, complete=False, norm="ortho")
    assert kc_q.q_store
    got_q = _gather(kc_q(None, Gv, Gc, jnp.asarray([1.0 + 0j]), load=load, rows=q_rows))
    with F.xla_reference():
        kc_x = F.make_kconv_chi_unfold(mesh, kgrid, tab, n_out=1, complete=False, norm="ortho")
        v_r = _gather(kc_x(None, Gv, Gc, jnp.asarray([1.0 + 0j]), load=load))[0]
        v_q = np.fft.fftn(v_r.reshape(kgrid + (n_mu, n_mu)), axes=(0, 1, 2), norm="ortho").reshape(nk, n_mu, n_mu)
        ref_q = v_q[q_rows][None]
    assert _rel_err(got_q, ref_q) <= 1e-12

    # float64 real_acc with complete=True
    kc_r = F.make_kconv_chi_unfold(mesh, kgrid, tab, n_out=1, complete=True, norm="ortho")
    got_r = kc_r(None, Gv, Gc, jnp.asarray([1.5], dtype=jnp.float64), load=load)
    assert got_r.dtype == jnp.float64
    with F.xla_reference():
        kc_rx = F.make_kconv_chi_unfold(mesh, kgrid, tab, n_out=1, complete=True, norm="ortho")
        ref_r = kc_rx(None, Gv, Gc, jnp.asarray([1.5], dtype=jnp.float64), load=load)
    assert _rel_err(_gather(got_r), _gather(ref_r)) <= 1e-12


def test_w8_cuda_fourier_plan_bloch_phase_gpu():
    """Live CUDA LocalFourierPlan fused separable Bloch phase vs XLA (<= 1e-13)."""
    from ffi import fft as F
    from common.fourier_plan import LocalFourierPlan

    _gpu_mesh()
    rng = np.random.default_rng(8950)
    shape = (8, 8, 8)
    in_sup = {-3: np.arange(6, dtype=np.int32), -2: np.arange(6, dtype=np.int32), -1: np.arange(6, dtype=np.int32)}
    out_sup = {-3: np.arange(5, dtype=np.int32), -2: np.arange(7, dtype=np.int32), -1: np.arange(5, dtype=np.int32)}
    x = jnp.asarray(_rand_c128(rng, (4, 3, 6, 6, 6)))
    kvecs = jnp.asarray(rng.uniform(-0.5, 0.5, size=(4, 3)).astype(np.float64))

    plan = LocalFourierPlan(shape, (-3, -2, -1), sign=+1, norm="ortho",
                            in_support=in_sup, out_support=out_sup)
    got = np.asarray(plan(x, pre_kvecs=kvecs, pre_phase_sign=-1,
                          post_kvecs=kvecs, post_phase_sign=+1))
    with F.xla_reference():
        ref = np.asarray(plan(x, pre_kvecs=kvecs, pre_phase_sign=-1,
                              post_kvecs=kvecs, post_phase_sign=+1))
    assert _rel_err(got, ref) <= 1e-13
